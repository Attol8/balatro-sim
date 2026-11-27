"""Distributions over the factored action: type, pointer, and a constrained set."""

import torch
import torch.nn.functional as F


def categorical(logits, a):
    """Log-prob and entropy of a masked categorical (masked logits are -1e9)."""
    lp = F.log_softmax(logits.float(), -1)
    p = lp.exp()
    return lp.gather(-1, a.long().unsqueeze(-1)).squeeze(-1), -(p * lp.clamp(min=-1e4)).sum(-1)


def selection(logits, mask, force, lo, hi, sel=None):
    """A set of slots, sampled (sel=None) or scored (sel given), as a sequence of
    Bernoulli choices over the selectable slots in order. Forced slots are
    always in; a choice is made for the policy only while the count can still
    land in [lo, hi], otherwise it is forced, so log-probs are exact.

    logits [B,T]; mask, force [B,T] bool; lo, hi [B]. Rows with hi == 0 select
    nothing. Returns (selection [B,T] bool, log_prob [B], entropy [B]).
    """
    B, T = logits.shape
    logits = logits.float()
    mask = mask & (hi > 0).unsqueeze(1)
    force = force & mask
    free = mask & ~force
    # Number of forced / free slots strictly after each position.
    forced_after = force.flip(1).cumsum(1).flip(1) - force.int()
    free_after = free.flip(1).cumsum(1).flip(1) - free.int()
    count = torch.zeros(B, dtype=torch.long, device=logits.device)
    out = torch.zeros(B, T, dtype=torch.bool, device=logits.device)
    logp = torch.zeros(B, device=logits.device)
    ent = torch.zeros(B, device=logits.device)
    for j in range(T):
        l = logits[:, j]
        need = lo - count - forced_after[:, j]
        must = free[:, j] & (need > free_after[:, j])
        cant = free[:, j] & (count + forced_after[:, j] >= hi)
        decide = free[:, j] & ~must & ~cant
        if sel is None:
            take = torch.rand_like(l) < torch.sigmoid(l)
        else:
            take = sel[:, j]
        take = (take & decide) | must | force[:, j]
        lp = torch.where(take, F.logsigmoid(l), F.logsigmoid(-l))
        p = torch.sigmoid(l)
        h = -(p * F.logsigmoid(l) + (1 - p) * F.logsigmoid(-l))
        logp = logp + torch.where(decide, lp, torch.zeros_like(lp))
        ent = ent + torch.where(decide, h, torch.zeros_like(h))
        count = count + take.long()
        out[:, j] = take
    return out, logp, ent


def selection_score(logits, mask, force, lo, hi, sel):
    """Log-prob and entropy of a given set under `selection`'s distribution,
    vectorized (no loop over slots): with the set known, the count taken before
    each slot is a cumulative sum, so which choices were forced is known up front.
    Returns (selection [B,T] bool as `selection` would, log_prob [B], entropy [B])."""
    logits = logits.float()
    mask = mask & (hi > 0).unsqueeze(1)
    force = force & mask
    free = mask & ~force
    forced_after = force.flip(1).cumsum(1).flip(1) - force.int()
    free_after = free.flip(1).cumsum(1).flip(1) - free.int()
    lo, hi = lo.unsqueeze(1), hi.unsqueeze(1)
    # Replay the sequential rule on the given set, to know what was forced.
    take = (sel & free) | force
    count_before = take.long().cumsum(1) - take.long()
    need = lo - count_before - forced_after
    must = free & (need > free_after)
    cant = free & (count_before + forced_after >= hi)
    decide = free & ~must & ~cant
    out = (take & decide) | must | force
    lp = torch.where(out, F.logsigmoid(logits), F.logsigmoid(-logits))
    p = torch.sigmoid(logits)
    h = -(p * F.logsigmoid(logits) + (1 - p) * F.logsigmoid(-logits))
    zero = torch.zeros_like(lp)
    return out, torch.where(decide, lp, zero).sum(1), torch.where(decide, h, zero).sum(1)


def selection_greedy(logits, mask, force, lo, hi):
    """Greedy set selection: forced slots plus highest-logit free slots,
    taking all positive-logit free slots clamped to [lo, hi]."""
    logits = logits.float()
    mask = mask & (hi > 0).unsqueeze(1)
    force = force & mask
    free = mask & ~force
    n_force = force.sum(1)
    need_lo = (lo - n_force).clamp(min=0)
    need_hi = (hi - n_force).clamp(min=0)
    n_pos = (free & (logits > 0)).sum(1)
    k = n_pos.clamp(min=need_lo, max=need_hi)
    ranked = logits.masked_fill(~free, -1e9)
    order = ranked.argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(logits.shape[1], device=logits.device).unsqueeze(0).expand_as(order))
    sel = force | (free & (rank < k.unsqueeze(1)))
    return selection_score(logits, mask, force, lo, hi, sel)
