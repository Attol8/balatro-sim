"""Experiment harness and PPO trainer (CleanRL-style single loop).

One command per run:

    cd rl && uv run python -m balatro_rl.train ../experiments/configs/baseline.toml
    cd rl && uv run python -m balatro_rl.train CONFIG --run_dir ../runs/x --total_steps 2e6

The config is a flat TOML of `Args` fields (sections are flattened); command-line
`--key value` pairs override it. The run directory gets the resolved config,
`metrics.jsonl` (one line per iteration) and `ckpt.pt`; rerunning the same command
resumes from the checkpoint.

Policy: entity tokens, factored masked head (type, pointer, constrained set).
Critic: separate network that also reads the env's privileged tokens. GAE with
the env's per-step discount (gamma once per round) or a per-decision gamma.
"""

import json
import math
import os
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, fields

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # Triton 3.9 warns when unset

import torch

from balatro_rl import dist
from balatro_rl.net import Critic, NetConfig, Policy, load_policy_state, n_params
from balatro_rl.vecenv import VecEnv, selection_range


@dataclass
class Args:
    # Env.
    env: str = "balatro"  # balatro | toyenv
    deck: str = "b_red"
    stake: str = "stake_white"
    n_tokens: int = 32
    restart_frac: float = 0.3
    record_prob: float = 0.05
    blind_reward: float = 0.02
    skip_blind_reward: bool = True  # award blind_reward on Skip too (removes anti-skip bias)
    win_reward: float = 1.0
    endless: bool = False  # play on past the win
    endless_ante_reward: float = 0.1  # endless: per boss cleared after the win
    score_reward: float = 0.0  # endless: per +1.0 increase in episode max log10(hand_score) above 6.0
    max_ante: float = 12.0  # endless: the episode is truncated past this ante
    record_antes: str = "4,8"  # antes whose start states feed the restart pool
    # Deck/stake mix for fresh runs: "all" or comma-separated keys (b_red, stake_gold...);
    # both empty = deck and stake above. Pairs are weighted toward where the
    # policy is neither failing nor already winning (MixSampler).
    mix_decks: str = ""
    mix_stakes: str = ""
    min_high_stake_frac: float = 0.0  # floor on Purple/Orange/Gold share in MixSampler
    random_start_frac: float = 0.0  # fresh runs that start from a random build
    combo_start_frac: float = 0.0  # fresh Ante-8 runs starting from 12-archetype combo/pivot curriculum
    endless_start_frac: float = 0.0  # fresh endless runs starting from exponential-engine curriculum
    max_decisions: int = 3000
    budget: int = 24  # outcomes enumerated per candidate play, else that many samples
    max_rearranges: int = 1  # Joker moves per phase
    n_envs: int = 4096
    threads: int = 26
    # PPO.
    horizon: int = 32
    total_steps: float = 1e9
    minibatch: int = 16384
    grad_chunks: int = 1  # split each minibatch's backward to fit bigger networks in GPU memory
    epochs: int = 1
    lr: float = 3e-4
    warmup_iters: int = 0  # linear LR warmup from 0 -> lr (for warm-started / distilled large nets)
    gamma: float = 0.99
    lam: float = 0.95
    discount: str = "round"  # round: env's per-step discount; decision: gamma per decision
    clip: float = 0.2
    vf_coef: float = 0.5
    pub_vf_coef: float = 0.25
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    # Networks.
    d_model: int = 128
    layers: int = 2
    privileged_critic: bool = True
    pub_value: bool = False  # train a public-state value head on Policy for low-variance play-time search
    value_bins: int = 0  # 0 = scalar MSE critic; >1 (e.g. 51) = HL-Gauss distributional critic
    v_min: float = -0.1
    v_max: float = 2.0
    # Run.
    run_dir: str = ""
    seed: int = 0
    bf16: bool = True
    compile: bool = True
    device: str = "cuda"
    log_every: int = 1
    ckpt_minutes: float = 10.0
    max_minutes: float = 0.0  # stop after this long (0 = no limit); for smoke runs
    init_from: str = ""  # new run only: start from this checkpoint (weights, optimizer, restart pool)

    def env_config(self) -> str:
        if self.env == "toyenv":
            return "{}"
        return json.dumps({
            "deck": self.deck, "stake": self.stake, "n_tokens": self.n_tokens,
            "restart_frac": self.restart_frac, "record_prob": self.record_prob,
            "blind_reward": self.blind_reward, "skip_blind_reward": self.skip_blind_reward,
            "win_reward": self.win_reward,
            "max_decisions": self.max_decisions, "budget": self.budget,
            "max_rearranges": self.max_rearranges,
            "endless": self.endless, "endless_ante_reward": self.endless_ante_reward,
            "score_reward": self.score_reward, "max_ante": self.max_ante,
            "record_antes": [float(x) for x in self.record_antes.split(",")],
            "mix": self.mix(), "random_start_frac": self.random_start_frac,
            "combo_start_frac": self.combo_start_frac,
            "endless_start_frac": self.endless_start_frac,
        })

    def mix(self) -> list:
        if not self.mix_decks and not self.mix_stakes:
            return []
        decks = DECKS if self.mix_decks == "all" else (self.mix_decks or self.deck).split(",")
        stakes = STAKES if self.mix_stakes == "all" else (self.mix_stakes or self.stake).split(",")
        return [[d, s] for d in decks for s in stakes]


DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
STAKES = ["stake_white", "stake_red", "stake_green", "stake_black", "stake_blue", "stake_purple", "stake_orange",
          "stake_gold"]


class MixSampler:
    """Weights for the deck/stake mix. Per pair, q blends the fresh-run win
    rate with how far runs get (ante 1..9 -> 0..1), as decaying averages; the
    weight q(1-q) + 0.05 favours pairs the policy sometimes wins, without
    dropping hopeless or solved ones."""

    def __init__(self, pairs, decay=0.98, min_high_stake_frac=0.0):
        self.pairs = [tuple(p) for p in pairs]
        self.index = {p: i for i, p in enumerate(self.pairs)}
        self.decay = decay
        self.min_high_stake_frac = min_high_stake_frac
        self.high_mask = torch.tensor(
            [p[1] in ("stake_purple", "stake_orange", "stake_gold") for p in self.pairs], dtype=torch.bool
        )
        self.n = torch.zeros(len(pairs), dtype=torch.float64)
        self.wins = torch.zeros_like(self.n)
        self.progress = torch.zeros_like(self.n)

    def update(self, episodes):
        self.n *= self.decay
        self.wins *= self.decay
        self.progress *= self.decay
        for e in episodes:
            i = self.index.get((e["deck"], e["stake"]))
            if i is None or e["restart"] or e["random_start"]:
                continue
            self.n[i] += 1
            self.wins[i] += e["won"]
            self.progress[i] += min(max(e["ante"] - 1, 0) / 8, 1)

    def q(self):
        seen = self.n > 0.5
        q = 0.5 * (self.wins + self.progress) / self.n.clamp(min=1e-9)
        return torch.where(seen, q, torch.full_like(q, 0.5))  # unseen: as if mid-difficulty

    def weights(self):
        q = self.q()
        w = q * (1 - q) + 0.05
        if self.min_high_stake_frac > 0 and self.high_mask.any() and (~self.high_mask).any():
            hi = w[self.high_mask].sum()
            lo = w[~self.high_mask].sum()
            f = self.min_high_stake_frac
            if hi / (hi + lo) < f:
                w = torch.where(self.high_mask, w * (f * lo / ((1 - f) * hi.clamp(min=1e-9))), w)
        return w.tolist()

    def by_stake(self):
        """Win rate per stake over the decks seen, for the metrics row."""
        out = {}
        for s in dict.fromkeys(p[1] for p in self.pairs):
            idx = [i for i, p in enumerate(self.pairs) if p[1] == s]
            n = self.n[idx].sum().item()
            if n > 0.5:
                out[s.removeprefix("stake_")] = round(self.wins[idx].sum().item() / n, 3)
        return out


def load_env_cls(name):
    if name == "toyenv":
        import toyenv

        return toyenv.VecEnv
    if name == "balatro":
        import balatro_env

        return balatro_env.VecEnv
    raise ValueError(name)


def nets(spec, a: Args):
    common = dict(d_model=a.d_model, n_layers=a.layers, d_ff=4 * a.d_model, n_heads=max(1, a.d_model // 32))
    base = dict(n_tokens=spec["n_tokens"], n_types=spec["n_types"], feat_dim=spec["feat_dim"],
                n_action_types=spec["n_action_types"])
    vdist = dict(n_value_bins=a.value_bins, v_min=a.v_min, v_max=a.v_max)
    pcfg = NetConfig(**base, **vdist, pub_value=a.pub_value, **common)
    priv = dict(n_priv_tokens=spec["n_priv_tokens"], n_priv_types=spec["n_priv_types"],
                priv_feat_dim=spec["priv_feat_dim"]) if a.privileged_critic else {}
    return Policy(pcfg), Critic(NetConfig(**base, **priv, **vdist, **common))


def gae(rewards, values, next_value, dones, discounts, lams):
    """discounts[t], lams[t]: the factors applied between step t and t+1."""
    H = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(H)):
        nv = next_value if t == H - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + discounts[t] * nv * nonterm - values[t]
        last = delta + discounts[t] * lams[t] * nonterm * last
        adv[t] = last
    return adv, adv + values


class Agent:
    """Policy + critic over observation dicts (device tensors)."""

    def __init__(self, policy, critic, a: Args, has_select: bool):
        self.policy, self.critic, self.a, self.has_select = policy, critic, a, has_select
        self.fpolicy = torch.compile(policy) if a.compile else policy
        self.fcritic = torch.compile(critic) if a.compile else critic
        self.fpolicy_val = torch.compile(policy.forward_with_val) if (a.compile and policy.pub_v is not None) else policy.forward_with_val
        self.amp = torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.bf16 and a.device != "cpu")
        # Compiled for sampling only: compiling the 32-step loop under autograd takes minutes.
        self.sample_selection = torch.compile(dist.selection, dynamic=False) if a.compile else dist.selection

    @staticmethod
    def pub(o):
        return o["types"], o["feats"], o["types"] == 0, o["type_mask"], o["ptr_mask"]

    def value_raw(self, o):
        with self.amp:
            if self.a.privileged_critic:
                return self.fcritic(o["types"], o["feats"], o["types"] == 0, o["priv_types"], o["priv_feats"], o["priv_types"] == 0)
            return self.fcritic(o["types"], o["feats"], o["types"] == 0)

    def value(self, o):
        return self.critic.expected(self.value_raw(o))

    def pub_value(self, o):
        """Low-variance public-state value estimate (falls back to critic if pub_v disabled)."""
        if self.policy.pub_v is None:
            return self.value(o)
        with self.amp:
            out = self.policy.pub_value_raw(o["types"], o["feats"], o["types"] == 0)
        return self.policy.pub_v.expected(out)

    def value_loss(self, o, ret):
        return self.critic.value_loss(self.value_raw(o), ret)

    def act(self, o, a_type=None, ptr=None, sel=None, greedy=False, return_pub_val=False):
        """Sample (or score the given) action. Returns a_type, ptr, sel, logp, entropy
        (plus public value raw output when return_pub_val=True)."""
        with self.amp:
            if return_pub_val and self.policy.pub_v is not None:
                a_type, ptr, tl, pl, sl, pv = self.fpolicy_val(*self.pub(o), action_type=a_type, ptr=ptr, greedy=greedy)
            else:
                a_type, ptr, tl, pl, sl = self.fpolicy(*self.pub(o), action_type=a_type, ptr=ptr, greedy=greedy)
                pv = None
        rows = torch.arange(len(a_type), device=a_type.device)
        has_ptr = o["ptr_mask"][rows, a_type].any(-1).float()
        lp_t, h_t = dist.categorical(tl, a_type)
        lp_p, h_p = dist.categorical(pl, ptr)
        logp, ent = lp_t + has_ptr * lp_p, h_t + has_ptr * h_p
        if self.has_select:
            lo, hi = selection_range(o, a_type, ptr)
            smask = o["select_mask"][rows, a_type]
            logits = sl.float()
            if sel is None:
                if greedy:
                    sel, lp_s, h_s = dist.selection_greedy(logits, smask, o["select_force"], lo, hi)
                else:
                    sel, lp_s, h_s = self.sample_selection(logits, smask, o["select_force"], lo, hi)
            else:  # scoring a stored set: vectorized, no loop over slots
                sel, lp_s, h_s = dist.selection_score(logits, smask, o["select_force"], lo, hi, sel)
            logp, ent = logp + lp_s, ent + h_s
        if return_pub_val:
            return a_type, ptr, sel, logp, ent, pv
        return a_type, ptr, sel, logp, ent


def ppo_minibatch(agent, opt, params, a: Args, o, a_type, ptr, sel, old_logp, adv, ret):
    """One PPO minibatch step, its backward in a.grad_chunks pieces (same
    update, less GPU memory). Returns (pg_loss, v_loss, entropy, approx_kl,
    clipfrac) tensors."""
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    opt.zero_grad(set_to_none=True)
    n, k = len(adv), a.grad_chunks
    acc = []
    for c in range(k):
        j = slice(c * n // k, (c + 1) * n // k)
        oc = {key: v[j] for key, v in o.items()}
        _, _, _, logp, ent, pv = agent.act(oc, a_type[j], ptr[j], sel[j] if sel is not None else None, return_pub_val=True)
        logratio = logp - old_logp[j]
        ratio = logratio.exp()
        pg = torch.max(-adv[j] * ratio, -adv[j] * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
        vl = agent.value_loss(oc, ret[j])
        # Exclude MOVE_JOKER (action 13) from entropy bonus so large nets cannot
        # farm entropy by spamming meaningless Joker shuffles.
        ent_eff = torch.where(a_type[j] == 13, torch.zeros_like(ent), ent)
        loss = pg + a.vf_coef * vl - a.ent_coef * ent_eff.mean()
        if pv is not None:
            loss = loss + a.pub_vf_coef * agent.policy.pub_v.loss(pv, ret[j])
        (loss / k).backward()
        with torch.no_grad():
            kl = ((ratio - 1) - logratio).mean()
            clipfrac = ((ratio - 1).abs() > a.clip).float().mean()
        acc.append(torch.stack([pg.detach(), vl.detach(), ent.mean().detach(), kl, clipfrac]))
    # Clip policy, public value head, and privileged critic separately so an
    # HL-Gauss distributional critic's larger gradient norm never starves the policy.
    pol_params = [p for n, p in agent.policy.named_parameters() if not n.startswith("pub_v.")]
    torch.nn.utils.clip_grad_norm_(pol_params, a.max_grad_norm)
    if agent.policy.pub_v is not None:
        torch.nn.utils.clip_grad_norm_(agent.policy.pub_v.parameters(), a.max_grad_norm)
    torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), a.max_grad_norm)
    opt.step()
    return tuple(torch.stack(acc).mean(0).float())


def save_ckpt(path, agent, opt, state, env):
    tmp = path + ".tmp"
    pool = env.env.pool_export() if hasattr(env.env, "pool_export") else []
    torch.save({"policy": agent.policy.state_dict(), "critic": agent.critic.state_dict(), "opt": opt.state_dict(),
                "state": state, "pool": pool}, tmp)
    os.replace(tmp, path)


def train(a: Args):
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    dev = a.device
    run_dir = a.run_dir or os.path.join("..", "runs", time.strftime("train-%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    resume = torch.load(ckpt_path, weights_only=False) if os.path.exists(ckpt_path) else None
    init = torch.load(a.init_from, weights_only=False) if a.init_from and not resume else None
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(a), f, indent=1)

    gamma_env = a.gamma if a.discount == "round" else 1.0
    env = VecEnv(load_env_cls(a.env), a.n_envs, a.threads, a.seed + (resume["state"]["iteration"] if resume else 0),
                 gamma_env, a.env_config(), pin=dev != "cpu")
    spec, N, H = env.spec, a.n_envs, a.horizon
    policy, critic = (m.to(dev) for m in nets(spec, a))
    pol_only = [p for n, p in policy.named_parameters() if not n.startswith("pub_v.")]
    val_only = [p for n, p in policy.named_parameters() if n.startswith("pub_v.")] + list(critic.parameters())
    params = pol_only + val_only
    opt_groups = [{"params": pol_only, "lr": a.lr}, {"params": val_only, "lr": a.lr}] if a.warmup_iters > 0 else params
    opt = torch.optim.Adam(opt_groups, lr=a.lr, eps=1e-5)
    state = {"global_step": 0, "iteration": 0, "seconds": 0.0, "episodes": 0}
    if resume:
        missing, unexpected, resized = load_policy_state(policy, resume["policy"])
        assert not unexpected and all(k.startswith(("pub_v.", "discard_anchor.")) for k in missing), (missing, unexpected)
        critic.load_state_dict(resume["critic"])
        if resume["opt"] is not None and not missing and not resized:
            opt.load_state_dict(resume["opt"])
        state = resume["state"]
        if resume["pool"]:
            env.env.pool_import(resume["pool"])
    elif init:
        missing, unexpected, resized = load_policy_state(policy, init["policy"])
        assert not unexpected and all(k.startswith(("pub_v.", "discard_anchor.")) for k in missing), (missing, unexpected)
        # Allow upgrading critic value range/bins (e.g. Gold -> Endless branch with higher v_max).
        try:
            critic.load_state_dict(init["critic"])
            critic_matched = True
        except RuntimeError:
            c_sd = {k: v for k, v in init["critic"].items() if not k.startswith(("head.", "bins", "edges"))}
            critic.load_state_dict(c_sd, strict=False)
            critic_matched = False
        if init["opt"] is not None and not missing and not resized and critic_matched:
            try:
                opt.load_state_dict(init["opt"])
            except ValueError:
                pass
        if init["pool"] and not a.endless:
            env.env.pool_import(init["pool"])
    agent = Agent(policy, critic, a, env.has_select)
    mix = MixSampler(a.mix(), min_high_stake_frac=a.min_high_stake_frac) if a.mix() else None
    metrics = open(os.path.join(run_dir, "metrics.jsonl"), "a")
    header = dict(event="resume" if resume else "start", run_dir=run_dir, config=asdict(a), spec=spec,
                  policy_params=n_params(policy), critic_params=n_params(critic), **state)
    print(json.dumps(header), flush=True)
    metrics.write(json.dumps(header) + "\n")

    E = env.t  # pinned host tensors the env writes into
    obs_keys = env.obs_keys
    # Rollout storage on the device; slot H is the bootstrap observation and
    # becomes slot 0 of the next rollout.
    buf = {k: torch.zeros((H + 1, N, *E[k].shape[1:]), dtype=E[k].dtype, device=dev) for k in obs_keys}
    T = spec["n_tokens"]
    a_type_buf = torch.zeros((H, N), dtype=torch.long, device=dev)
    a_ptr_buf = torch.zeros((H, N), dtype=torch.long, device=dev)
    sel_buf = torch.zeros((H, N, T), dtype=torch.bool, device=dev)
    logp_buf = torch.zeros((H, N), device=dev)
    val_buf = torch.zeros((H, N), device=dev)
    rew_buf = torch.zeros((H, N), device=dev)
    done_buf = torch.zeros((H, N), device=dev)
    disc_buf = torch.zeros((H, N), device=dev)

    def obs_at(t):
        return {k: buf[k][t] for k in obs_keys}

    def store_obs(t):
        for k in obs_keys:
            buf[k][t].copy_(E[k], non_blocking=True)

    env.reset()
    store_obs(0)
    t_start = time.perf_counter() - state["seconds"]
    last_ckpt = time.perf_counter()
    lam_rounds = a.discount == "round" and a.gamma < 1

    while state["global_step"] < a.total_steps:
        state["iteration"] += 1
        if a.warmup_iters > 0:
            # Freeze policy for the first half of warmup while envs reach steady-state
            # Antes 1-8 and the critic calibrates on-policy, then ramp policy LR 0 -> lr.
            it_w = state["iteration"]
            freeze = min(5, max(1, a.warmup_iters // 2))
            if it_w <= freeze:
                pol_lr = 0.0
                val_lr = min(1.5e-4, a.lr * 4.0)
            else:
                ramp = max(1, a.warmup_iters - freeze)
                pol_lr = a.lr * min(1.0, (it_w - freeze) / float(ramp))
                val_lr = a.lr
            opt.param_groups[0]["lr"] = pol_lr
            opt.param_groups[1]["lr"] = val_lr
        t_iter = time.perf_counter()
        with torch.inference_mode():
            for t in range(H):
                o = obs_at(t)
                a_type, ptr, sel, logp, _ = agent.act(o)
                value = agent.value(o)
                a_type_buf[t], a_ptr_buf[t], logp_buf[t], val_buf[t] = a_type, ptr, logp, value
                if sel is not None:
                    sel_buf[t] = sel
                actions = torch.stack([a_type, ptr], 1).int().cpu()
                env.step(actions, sel.cpu() if sel is not None else None)
                rew_buf[t].copy_(E["rewards"], non_blocking=True)
                done_buf[t].copy_((E["terminals"] | E["truncations"]).float(), non_blocking=True)
                if a.discount == "round":
                    disc_buf[t].copy_(E["discounts"], non_blocking=True)
                else:
                    disc_buf[t].fill_(a.gamma)
                store_obs(t + 1)
            next_value = agent.value(obs_at(H))
            if lam_rounds:  # lambda on the same clock as gamma: once per round
                lams = a.lam ** (torch.log(disc_buf) / math.log(a.gamma))
            else:
                lams = torch.full_like(disc_buf, a.lam)
            adv, ret = gae(rew_buf, val_buf, next_value, done_buf, disc_buf, lams)
        torch.cuda.synchronize() if dev == "cuda" else None
        t_roll = time.perf_counter() - t_iter
        state["global_step"] += H * N

        t_upd = time.perf_counter()
        B = H * N
        flat = {k: v[:H].reshape(B, *v.shape[2:]) for k, v in buf.items()}
        f_type, f_ptr, f_sel = a_type_buf.reshape(B), a_ptr_buf.reshape(B), sel_buf.reshape(B, T)
        f_logp, f_adv, f_ret = logp_buf.reshape(B), adv.reshape(B), ret.reshape(B)
        # Per-stake advantage normalization on the full rollout batch so low-win-rate
        # high stakes (Purple/Orange/Gold) get full unit-variance gradient instead of
        # being drowned out 3-4x by White/Red/Black advantages.
        if a.env == "balatro" and flat["feats"].shape[-1] >= 58:
            stake_ids = flat["feats"][:, 0, 50:58].argmax(-1)
            norm_adv = f_adv.clone()
            for s_id in range(8):
                m = stake_ids == s_id
                if int(m.sum().item()) >= 64:
                    a_s = f_adv[m]
                    norm_adv[m] = (a_s - a_s.mean()) / (a_s.std() + 1e-6)
            f_adv = norm_adv
        kls, clipfracs, stats = [], [], {}
        for _ in range(a.epochs):
            perm = torch.randperm(B, device=dev)
            for s in range(0, B - a.minibatch + 1, a.minibatch):
                idx = perm[s : s + a.minibatch]
                o = {k: v[idx] for k, v in flat.items()}
                pg, vl, ent, kl, cf = ppo_minibatch(
                    agent, opt, params, a, o, f_type[idx], f_ptr[idx], f_sel[idx] if env.has_select else None,
                    f_logp[idx], f_adv[idx], f_ret[idx])
                kls.append(kl)
                clipfracs.append(cf)
                stats = dict(pg_loss=pg, v_loss=vl, entropy=ent)
        for k in obs_keys:
            buf[k][0].copy_(buf[k][H])
        torch.cuda.synchronize() if dev == "cuda" else None
        t_upd = time.perf_counter() - t_upd
        dt = time.perf_counter() - t_iter
        state["seconds"] = time.perf_counter() - t_start

        log = env.log()
        episodes = env.env.take_episodes() if hasattr(env.env, "take_episodes") else []
        if mix:
            mix.update(episodes)
            env.env.set_mix_weights(mix.weights())
        state["episodes"] += int(log["episodes"])
        if state["iteration"] % a.log_every == 0:
            fe = max(log.get("fresh_episodes", log["episodes"]), 1)
            e = max(log["episodes"], 1)
            row = dict(
                iteration=state["iteration"], step=state["global_step"], minutes=round(state["seconds"] / 60, 2),
                decisions_per_s=round(H * N / dt), games_per_s=round(log["episodes"] / dt, 1),
                rollout_s=round(t_roll, 3), update_s=round(t_upd, 3),
                episodes=int(log["episodes"]), ep_return=round(log["sum_return"] / e, 4),
                decisions_per_game=round(log.get("fresh_sum_length", log["sum_length"]) / fe, 1),
                ante=round(log.get("fresh_sum_ante", 0) / fe, 3),
                win_rate=round(log.get("fresh_wins", log["wins"]) / fe, 4),
                restarts=int(log.get("restarts", 0)), pool=int(log.get("pool", 0)), illegal=int(log["illegal"]),
                unported=int(log.get("unported", 0)),
                move_frac=round(log.get("moves", 0) / max(log.get("decisions", 0), 1), 3),
                swap_frac=round(log.get("swaps", 0) / max(log.get("decisions", 0), 1), 4),
                approx_kl=round(torch.stack(kls).mean().item(), 4) if kls else None,
                clipfrac=round(torch.stack(clipfracs).mean().item(), 3) if clipfracs else None,
                **{k: round(v.item(), 4) for k, v in stats.items()},
            )
            if mix:
                row["stake_win"] = mix.by_stake()
                row["random_starts"] = sum(e["random_start"] for e in episodes)
            if a.endless and episodes:
                scores = [e.get("max_log10_score", 0.0) for e in episodes if not e.get("restart")]
                if scores:
                    row["max_log10"] = round(max(scores), 2)
                    row["mean_log10"] = round(sum(scores) / len(scores), 2)
                    row["naneinf"] = sum(1 for e in episodes if e.get("hit_naneinf"))
            print(json.dumps(row), flush=True)
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
        out_of_time = a.max_minutes and state["seconds"] >= a.max_minutes * 60
        if time.perf_counter() - last_ckpt >= a.ckpt_minutes * 60 or out_of_time or state["global_step"] >= a.total_steps:
            save_ckpt(ckpt_path, agent, opt, state, env)
            last_ckpt = time.perf_counter()
        if out_of_time:
            break
    metrics.close()
    return agent


def parse(argv) -> Args:
    types = {f.name: f.type for f in fields(Args)}
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        print("fields:", ", ".join(f"{f.name}={f.default!r}" for f in fields(Args)))
        raise SystemExit(0)
    config = argv[0] if argv and not argv[0].startswith("--") else None
    rest = argv[1:] if config else list(argv)
    cfg = {}
    if config:
        with open(config, "rb") as f:
            raw = tomllib.load(f)
        for k, v in raw.items():
            if isinstance(v, dict):
                cfg.update(v)
            else:
                cfg[k] = v
    if len(rest) % 2:
        raise SystemExit("overrides come in --key value pairs")
    for k, v in zip(rest[::2], rest[1::2]):
        k = k.lstrip("-").replace("-", "_")
        if k not in types:
            raise SystemExit(f"unknown field {k}")
        cfg[k] = v
    out = {}
    for k, v in cfg.items():
        if k not in types:
            raise SystemExit(f"unknown config field {k}")
        t = types[k]
        if t == "bool" or t is bool:
            out[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        elif t == "int" or t is int:
            out[k] = int(float(v))
        elif t == "float" or t is float:
            out[k] = float(v)
        else:
            out[k] = str(v)
    return Args(**out)


if __name__ == "__main__":
    train(parse(sys.argv[1:]))
