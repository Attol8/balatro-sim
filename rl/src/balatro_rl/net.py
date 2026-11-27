"""Entity-transformer policy and critic, shaped like the plan's network.

Stand-in for throughput work: the token layout is generic (a type id plus a
float feature vector per entity), not the final Balatro encoding.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NetConfig:
    n_tokens: int = 40  # hand, jokers, consumables, shop, hand levels, globals...
    n_types: int = 16  # entity kinds
    feat_dim: int = 32  # float features per entity
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    n_action_types: int = 16  # play, discard, buy, sell, use, reroll, skip, ...
    # Privileged tokens (critic only); 0 = none.
    n_priv_tokens: int = 0
    n_priv_types: int = 0
    priv_feat_dim: int = 0
    # Distributional critic (HL-Gauss); 0 = legacy scalar critic.
    n_value_bins: int = 0
    v_min: float = -0.1
    v_max: float = 2.0
    # Optional public-state value head on Policy (zero extra encoder cost; used by play-time search).
    pub_value: bool = False


class ValueHead(nn.Module):
    """Scalar MSE or HL-Gauss distributional value head."""

    def __init__(self, d_model: int, n_value_bins: int = 0, v_min: float = -0.1, v_max: float = 2.0):
        super().__init__()
        self.n_value_bins = n_value_bins
        self.v_min = v_min
        self.v_max = v_max
        if n_value_bins > 1:
            self.head = nn.Linear(d_model, n_value_bins)
            bw = (v_max - v_min) / (n_value_bins - 1)
            self.sigma = 0.75 * bw
            self.register_buffer("bins", torch.linspace(v_min, v_max, n_value_bins))
            self.register_buffer("edges", torch.linspace(v_min - 0.5 * bw, v_max + 0.5 * bw, n_value_bins + 1))
        else:
            self.head = nn.Linear(d_model, 1)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        out = self.head(g)
        return out if self.n_value_bins > 1 else out.squeeze(-1)

    def expected(self, out: torch.Tensor) -> torch.Tensor:
        if self.n_value_bins > 1:
            return (F.softmax(out.float(), dim=-1) * self.bins).sum(-1)
        return out.float()

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y) / (math.sqrt(2.0) * self.sigma)))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)

    def loss(self, out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.n_value_bins > 1:
            probs = self.target_probs(targets)
            return -(probs * F.log_softmax(out.float(), dim=-1)).sum(-1).mean()
        return 0.5 * (out.float() - targets.float()).pow(2).mean()


class Encoder(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.type_emb = nn.Embedding(cfg.n_types, cfg.d_model)
        self.feat_proj = nn.Linear(cfg.feat_dim, cfg.d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        if cfg.n_priv_tokens:
            self.priv_type_emb = nn.Embedding(cfg.n_priv_types, cfg.d_model)
            self.priv_feat_proj = nn.Linear(cfg.priv_feat_dim, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model,
            cfg.n_heads,
            cfg.d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, types, feats, pad, priv_types=None, priv_feats=None, priv_pad=None):
        """types [B,T] int, feats [B,T,F], pad [B,T] bool (True = empty slot);
        optional privileged tokens the same way, with their own embeddings.

        Returns the pooled summary [B,D] and per-token states [B,T,D] for the
        public tokens.
        """
        T = types.shape[1]
        x = self.type_emb(types) + self.feat_proj(feats)
        parts, pads = [self.cls.expand(x.shape[0], -1, -1), x], [F.pad(pad, (1, 0), value=False)]
        if priv_types is not None:
            parts.append(self.priv_type_emb(priv_types) + self.priv_feat_proj(priv_feats))
            pads.append(priv_pad)
        x = self.norm(self.layers(torch.cat(parts, 1), src_key_padding_mask=torch.cat(pads, 1)))
        return x[:, 0], x[:, 1 : T + 1]


class Policy(nn.Module):
    """Factored action head: action type, then a pointer over entity tokens,
    then (for selection types) one logit per token for a set of hand cards,
    conditioned on the type and the pointed-at token."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.enc = Encoder(cfg)
        self.type_head = nn.Linear(cfg.d_model, cfg.n_action_types)
        self.type_emb = nn.Embedding(cfg.n_action_types, cfg.d_model)
        self.query = nn.Linear(cfg.d_model, cfg.d_model)
        self.key = nn.Linear(cfg.d_model, cfg.d_model)
        self.sel_query = nn.Linear(cfg.d_model, cfg.d_model)
        self.sel_key = nn.Linear(cfg.d_model, cfg.d_model)
        self.sel_bias = nn.Linear(cfg.d_model, 1)
        # Correlated multi-modal DISCARD anchor projection (small init so warm-start has ~zero shock).
        self.discard_anchor = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.normal_(self.discard_anchor.weight, std=0.02)
        self.scale = cfg.d_model**-0.5
        self.pub_v = ValueHead(cfg.d_model, cfg.n_value_bins, cfg.v_min, cfg.v_max) if cfg.pub_value else None

    def _heads(self, g, tok, type_mask, ptr_mask, action_type=None, ptr=None, greedy=False):
        rows = torch.arange(len(g), device=g.device)
        type_logits = self.type_head(g).masked_fill(~type_mask, -1e9)
        if action_type is None:
            if greedy:
                action_type = type_logits.float().argmax(-1)
            else:
                action_type = torch.distributions.Categorical(logits=type_logits.float()).sample()
        if ptr_mask.dim() == 3:
            ptr_mask = ptr_mask[rows, action_type]
        ctx = g + self.type_emb(action_type)
        ptr_logits = torch.einsum("bd,btd->bt", self.query(ctx), self.key(tok)) * self.scale
        # A type without targets has an all-false row; keep it finite (ignored).
        ptr_logits = ptr_logits.masked_fill(~ptr_mask & ptr_mask.any(1, keepdim=True), -1e9)
        if ptr is None:
            if greedy:
                ptr = ptr_logits.float().argmax(-1)
            else:
                ptr = torch.distributions.Categorical(logits=ptr_logits.float()).sample()
        has_ptr = ptr_mask.any(1, keepdim=True).to(tok.dtype)
        ptr_tok = tok[rows, ptr]
        is_discard = (action_type == 1).unsqueeze(1).to(tok.dtype)
        cond = is_discard * self.discard_anchor(ptr_tok) + (1.0 - is_discard) * (ptr_tok * has_ptr)
        sel_ctx = ctx + cond
        sel_logits = torch.einsum("bd,btd->bt", self.sel_query(sel_ctx), self.sel_key(tok)) * self.scale
        sel_logits = sel_logits + self.sel_bias(tok).squeeze(-1)
        return action_type, ptr, type_logits, ptr_logits, sel_logits

    def forward(self, types, feats, pad, type_mask, ptr_mask, action_type=None, ptr=None, greedy=False):
        """Masks are True where legal; ptr_mask is [B,T] or per type [B,A,T].
        Missing action_type / ptr are sampled (or argmax when greedy=True).

        Returns (action_type, ptr, type_logits, ptr_logits, sel_logits).
        """
        g, tok = self.enc(types, feats, pad)
        return self._heads(g, tok, type_mask, ptr_mask, action_type=action_type, ptr=ptr, greedy=greedy)

    def forward_with_val(self, types, feats, pad, type_mask, ptr_mask, action_type=None, ptr=None, greedy=False):
        """Single encoder pass returning policy outputs plus public value raw logits/scalar.
        Detaches encoder output before pub_v so HL-Gauss value loss never swamps PPO policy gradients."""
        g, tok = self.enc(types, feats, pad)
        out = self._heads(g, tok, type_mask, ptr_mask, action_type=action_type, ptr=ptr, greedy=greedy)
        val = self.pub_v(g.detach()) if self.pub_v is not None else None
        return (*out, val)

    def pub_value_raw(self, types, feats, pad):
        g, _ = self.enc(types, feats, pad)
        return self.pub_v(g)

    def pub_value(self, types, feats, pad):
        return self.pub_v.expected(self.pub_value_raw(types, feats, pad))


class Critic(nn.Module):
    """Separate critic; at training time it also sees privileged tokens.
    Supports either scalar regression (n_value_bins == 0) or HL-Gauss
    distributional classification (n_value_bins > 1)."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.enc = Encoder(cfg)
        self.n_value_bins = cfg.n_value_bins
        self.v_min = cfg.v_min
        self.v_max = cfg.v_max
        if cfg.n_value_bins > 1:
            self.head = nn.Linear(cfg.d_model, cfg.n_value_bins)
            bw = (cfg.v_max - cfg.v_min) / (cfg.n_value_bins - 1)
            self.sigma = 0.75 * bw
            self.register_buffer("bins", torch.linspace(cfg.v_min, cfg.v_max, cfg.n_value_bins))
            self.register_buffer("edges", torch.linspace(cfg.v_min - 0.5 * bw, cfg.v_max + 0.5 * bw, cfg.n_value_bins + 1))
        else:
            self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, types, feats, pad, priv_types=None, priv_feats=None, priv_pad=None):
        g, _ = self.enc(types, feats, pad, priv_types, priv_feats, priv_pad)
        out = self.head(g)
        return out if self.n_value_bins > 1 else out.squeeze(-1)

    def expected(self, out: torch.Tensor) -> torch.Tensor:
        if self.n_value_bins > 1:
            return (F.softmax(out.float(), dim=-1) * self.bins).sum(-1)
        return out.float()

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y) / (math.sqrt(2.0) * self.sigma)))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)

    def value_loss(self, out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.n_value_bins > 1:
            probs = self.target_probs(targets)
            return -(probs * F.log_softmax(out.float(), dim=-1)).sum(-1).mean()
        return 0.5 * (out.float() - targets.float()).pow(2).mean()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def load_policy_state(policy: Policy, sd: dict, new_act_bias: float = -3.0):
    """Load policy state_dict, cleanly upgrading older checkpoints with fewer action types
    (e.g. A=14 -> A=15 when SWAP is added) with zero warm-start shock."""
    sd = dict(sd)
    resized = False
    n_new = policy.type_head.weight.shape[0]
    n_old = sd["type_head.weight"].shape[0]
    if n_old < n_new:
        resized = True
        w = torch.zeros_like(policy.type_head.weight)
        w[:n_old] = sd["type_head.weight"].to(w.device, w.dtype)
        b = torch.full_like(policy.type_head.bias, new_act_bias)
        b[:n_old] = sd["type_head.bias"].to(b.device, b.dtype)
        e = policy.type_emb.weight.detach().clone()
        e[:n_old] = sd["type_emb.weight"].to(e.device, e.dtype)
        if n_old >= 9:
            # Initialize SWAP embedding as blend of BUY (5) and SELL (8) embeddings.
            e[n_old:] = 0.5 * (e[5] + e[8])
        sd["type_head.weight"] = w
        sd["type_head.bias"] = b
        sd["type_emb.weight"] = e
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    return missing, unexpected, resized
