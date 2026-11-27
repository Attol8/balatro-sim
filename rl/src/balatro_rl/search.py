"""Play-time search with public information only, scored on held-out panels,
with optional Expert Iteration trace export.

    cd rl && uv run python -m balatro_rl.search --policy ../runs/m3-fast-d128 \
        --decks all --stakes stake_gold --n 32 --k 4 --m 8 --depth 25 \
        --strategic_only --force_strategic --save_traces ../runs/traces.pt

At searched decisions, the policy proposes up to k distinct actions (its greedy
pick plus samples; optionally forcing SKIP and NEXT_ROUND into the candidate
set). Each candidate is tried in m determinized copies of the game (public
information only: draw pile and future RNG resampled). Copies share the same m
samples (common random numbers) and are scored by discounted rewards plus the
critic's value. Active games are packed into fixed-size rollout batches so
strategic_only search does not waste compute on idle games.
"""

import argparse
import json
import os
import time
from collections import Counter

import torch

import balatro_env
from balatro_rl.eval import checkpoint_policy, panel, summarize
from balatro_rl.vecenv import VecEnv

SELECT_ACTION, SKIP_ACTION, REROLL_BOSS_ACTION, BUY_ACTION, REROLL_ACTION, NEXT_ROUND_ACTION, PACK_SKIP_ACTION, BUY_AND_USE_ACTION, SWAP_ACTION = 2, 3, 4, 5, 6, 7, 10, 12, 14
TRACE_OBS_KEYS = (
    "types", "feats", "type_mask", "ptr_mask", "select_mask", "select_force",
    "select_range", "ptr_select_range", "priv_types", "priv_feats",
)


def load_agent(run, ckpt, device, compile_net=False):
    from balatro_rl.net import load_policy_state
    from balatro_rl.train import Agent, nets

    a, ck = checkpoint_policy(run, "greedy", device, ckpt)
    a.compile = bool(compile_net)
    spec = dict(balatro_env.VecEnv.spec(a.env_config()))
    policy, critic = (m.to(device).eval() for m in nets(spec, a))
    load_policy_state(policy, ck["policy"], new_act_bias=-4.0)
    critic.load_state_dict(ck["critic"])
    cfg = json.loads(a.env_config())
    keep = ("n_tokens", "max_decisions", "budget", "max_rearranges", "blind_reward", "win_reward", "endless", "endless_ante_reward", "score_reward", "max_ante", "skip_blind_reward")
    return Agent(policy, critic, a, True), {k: cfg[k] for k in keep if k in cfg}, ck.get("state", {}).get("global_step")


def obs(env, device):
    return {k: env.t[k].to(device, non_blocking=True) for k in env.obs_keys}


def candidates(agent, o, k, tries, force_strategic=False, try_skip=False, try_swap=False, try_reroll=False, try_buy=False):
    """Per env, up to k distinct (type, ptr, sel) actions: greedy first, then samples.
    Properly canonicalizes pointerless/selectionless actions so identical actions with
    random masked-out pointers never occupy duplicate candidate slots.
    With try_skip/try_swap/try_reroll/try_buy, ensures those strategic options are tested
    when legal, never overwriting index 0 (greedy pick)."""
    acts = [agent.act(o, greedy=True)[:3]] + [agent.act(o)[:3] for _ in range(tries)]
    # Compute greedy-within-BUY, BUY_AND_USE, and SWAP so shop search compares buying/swapping vs holding.
    tmask = o["type_mask"]
    buy_act, buy_act2, bu_act = None, None, None
    if (force_strategic or try_buy) and tmask[:, BUY_ACTION].any():
        forced_buy = torch.where(tmask[:, BUY_ACTION], torch.full_like(acts[0][0], BUY_ACTION), acts[0][0])
        buy_act = agent.act(o, a_type=forced_buy, greedy=True)[:3]
        if try_buy and k >= 6:
            buy_act2 = agent.act(o, a_type=forced_buy, greedy=False)[:3]
    if (force_strategic or try_buy) and tmask.shape[1] > BUY_AND_USE_ACTION and tmask[:, BUY_AND_USE_ACTION].any():
        forced_bu = torch.where(tmask[:, BUY_AND_USE_ACTION], torch.full_like(acts[0][0], BUY_AND_USE_ACTION), acts[0][0])
        bu_act = agent.act(o, a_type=forced_bu, greedy=True)[:3]
    swap_act = None
    if (force_strategic or try_swap) and tmask.shape[1] > SWAP_ACTION and tmask[:, SWAP_ACTION].any():
        forced_swap = torch.where(tmask[:, SWAP_ACTION], torch.full_like(acts[0][0], SWAP_ACTION), acts[0][0])
        swap_act = agent.act(o, a_type=forced_swap, greedy=True)[:3]
    ty = torch.stack([a[0] for a in acts], 1).cpu()
    pt = torch.stack([a[1] for a in acts], 1).cpu()
    se = torch.stack([a[2] for a in acts], 1).cpu()
    buy_pt = buy_act[1].cpu() if buy_act is not None else None
    buy_se = buy_act[2].cpu() if buy_act is not None else None
    buy2_pt = buy_act2[1].cpu() if buy_act2 is not None else None
    buy2_se = buy_act2[2].cpu() if buy_act2 is not None else None
    bu_pt = bu_act[1].cpu() if bu_act is not None else None
    bu_se = bu_act[2].cpu() if bu_act is not None else None
    swap_pt = swap_act[1].cpu() if swap_act is not None else None
    swap_se = swap_act[2].cpu() if swap_act is not None else None
    tmask_cpu = tmask.cpu()
    has_ptr_cpu = o["ptr_mask"].any(-1).cpu()
    has_sel_cpu = o["select_mask"].any(-1).cpu()
    zero_sel = torch.zeros_like(se[0, 0])
    zero_sel_b = bytes(zero_sel.numpy())
    out = []
    for g in range(ty.shape[0]):
        seen, c = set(), []

        def make_key(a_t, p_t, s_t):
            # Canonicalize pointerless actions (SELECT/SKIP/REROLL/NEXT_ROUND/PACK_SKIP/REROLL_BOSS)
            # and DISCARD (latent anchor) so dummy pointers never create duplicate candidates.
            pk = 0 if (a_t == 1 or not bool(has_ptr_cpu[g, a_t])) else int(p_t)
            sk = zero_sel_b if not bool(has_sel_cpu[g, a_t]) else bytes(s_t.numpy())
            return (a_t, pk, sk)

        for j in range(ty.shape[1]):
            a_t = int(ty[g, j])
            key = make_key(a_t, pt[g, j], se[g, j])
            if key not in seen:
                seen.add(key)
                c.append((ty[g, j], pt[g, j], se[g, j]))
            if len(c) == k:
                break
        forced_list = []
        if try_skip and tmask_cpu[g, SKIP_ACTION]:
            forced_list.append((torch.tensor(SKIP_ACTION), torch.tensor(0), zero_sel.clone()))
        if try_reroll and tmask_cpu[g, REROLL_ACTION]:
            forced_list.append((torch.tensor(REROLL_ACTION), torch.tensor(0), zero_sel.clone()))
        if (try_buy or force_strategic) and buy_pt is not None and tmask_cpu[g, BUY_ACTION]:
            forced_list.append((torch.tensor(BUY_ACTION), buy_pt[g], buy_se[g]))
        if (try_buy or force_strategic) and bu_pt is not None and tmask_cpu[g, BUY_AND_USE_ACTION]:
            forced_list.append((torch.tensor(BUY_AND_USE_ACTION), bu_pt[g], bu_se[g]))
        if try_buy and buy2_pt is not None and tmask_cpu[g, BUY_ACTION]:
            forced_list.append((torch.tensor(BUY_ACTION), buy2_pt[g], buy2_se[g]))
        if (try_swap or force_strategic) and swap_pt is not None and tmask_cpu[g, SWAP_ACTION]:
            forced_list.append((torch.tensor(SWAP_ACTION), swap_pt[g], swap_se[g]))
        if force_strategic:
            for forced_ty in (SKIP_ACTION, REROLL_BOSS_ACTION, REROLL_ACTION, NEXT_ROUND_ACTION, PACK_SKIP_ACTION):
                if tmask_cpu[g, forced_ty]:
                    forced_list.append((torch.tensor(forced_ty), torch.tensor(0), zero_sel.clone()))
        # Insert forced candidates without duplicating existing ones or overwriting index 0 (greedy).
        replace_idx = k - 1
        for et, ep, es in forced_list:
            key = make_key(int(et), ep, es)
            if key not in seen:
                seen.add(key)
                if len(c) < k:
                    c.append((et, ep, es))
                elif replace_idx >= 1:
                    c[replace_idx] = (et, ep, es)
                    replace_idx -= 1
        out.append(c)
    return out


def _shop_ply_actions(agent, roll, roll2, alive, step_seed, dev, use_pub_v=False, k2=3):
    """Unbiased 1-step value lookahead for rollout slots still in Shop or Pack.
    Lets search see REROLL -> BUY/SWAP and BUY -> BUY chains without single-rollout
    optimizer's curse (evaluates 2nd-ply options by immediate reward + leaf value on
    freshly resampled roll2, then continues the CRN rollout from the chosen action)."""
    o = obs(roll, dev)
    ty, pt, se, _, _ = agent.act(o, greedy=True)
    in_shop = alive & ((roll.t["feats"][:, 0, 12] > 0.5) | (roll.t["feats"][:, 0, 14] > 0.5))
    idxs = torch.nonzero(in_shop, as_tuple=False).squeeze(-1).tolist()
    if not idxs:
        return ty, pt, se

    tmask = o["type_mask"]
    buy_act = None
    if tmask[:, BUY_ACTION].any():
        fb = torch.where(tmask[:, BUY_ACTION], torch.full_like(ty, BUY_ACTION), ty)
        buy_act = agent.act(o, a_type=fb, greedy=True)[:3]
    bu_act = None
    if tmask.shape[1] > BUY_AND_USE_ACTION and tmask[:, BUY_AND_USE_ACTION].any():
        fbu = torch.where(tmask[:, BUY_AND_USE_ACTION], torch.full_like(ty, BUY_AND_USE_ACTION), ty)
        bu_act = agent.act(o, a_type=fbu, greedy=True)[:3]
    swap_act = None
    if tmask.shape[1] > SWAP_ACTION and tmask[:, SWAP_ACTION].any():
        fs = torch.where(tmask[:, SWAP_ACTION], torch.full_like(ty, SWAP_ACTION), ty)
        swap_act = agent.act(o, a_type=fs, greedy=True)[:3]

    ty_c, pt_c, se_c = ty.cpu(), pt.cpu(), se.cpu()
    tmask_c = tmask.cpu()
    has_ptr_c = o["ptr_mask"].any(-1).cpu()
    has_sel_c = o["select_mask"].any(-1).cpu()
    zero_sel = torch.zeros_like(se_c[0])
    zero_sel_b = bytes(zero_sel.numpy())
    buy_pt = buy_act[1].cpu() if buy_act is not None else None
    buy_se = buy_act[2].cpu() if buy_act is not None else None
    bu_pt = bu_act[1].cpu() if bu_act is not None else None
    bu_se = bu_act[2].cpu() if bu_act is not None else None
    swap_pt = swap_act[1].cpu() if swap_act is not None else None
    swap_se = swap_act[2].cpu() if swap_act is not None else None

    multi_j, multi_cands = [], []
    for j in idxs:
        seen, opts = set(), []

        def add(a_t, p_t, s_t):
            if len(opts) >= k2:
                return
            ai = int(a_t)
            pk = 0 if (ai == 1 or not bool(has_ptr_c[j, ai])) else int(p_t)
            sk = zero_sel_b if not bool(has_sel_c[j, ai]) else bytes(s_t.numpy())
            key = (ai, pk, sk)
            if key not in seen:
                seen.add(key)
                opts.append((torch.tensor(ai), p_t if torch.is_tensor(p_t) else torch.tensor(int(p_t)), s_t))

        add(ty_c[j], pt_c[j], se_c[j])
        if buy_pt is not None and tmask_c[j, BUY_ACTION]:
            add(BUY_ACTION, buy_pt[j], buy_se[j])
        if swap_pt is not None and tmask_c[j, SWAP_ACTION]:
            add(SWAP_ACTION, swap_pt[j], swap_se[j])
        if bu_pt is not None and tmask_c[j, BUY_AND_USE_ACTION]:
            add(BUY_AND_USE_ACTION, bu_pt[j], bu_se[j])
        if tmask_c[j, NEXT_ROUND_ACTION]:
            add(NEXT_ROUND_ACTION, 0, zero_sel)
        if len(opts) >= 2:
            multi_j.append(j)
            multi_cands.append(opts)

    if not multi_j:
        return ty, pt, se

    B2 = roll2.n // k2
    T = se_c.shape[1]
    for off in range(0, len(multi_j), B2):
        sub_j = multi_j[off : off + B2]
        sub_c = multi_cands[off : off + B2]
        if len(sub_j) < B2:
            ty0, pt0, se0, _, _ = agent.act(obs(roll2, dev), greedy=True)
            a2, s2 = torch.stack([ty0, pt0], 1).int().cpu(), se0.cpu()
        else:
            a2 = torch.zeros((B2 * k2, 2), dtype=torch.int32)
            s2 = torch.zeros((B2 * k2, T), dtype=torch.bool)
        pairs2 = []
        valid2 = torch.zeros((B2, k2), dtype=torch.bool)
        for bi, (j, opts) in enumerate(zip(sub_j, sub_c)):
            for ci in range(k2):
                cc = opts[min(ci, len(opts) - 1)]
                valid2[bi, ci] = ci < len(opts)
                slot = bi * k2 + ci
                pairs2.append((j, slot, bi))
                a2[slot, 0], a2[slot, 1], s2[slot] = cc[0], cc[1], cc[2]
        roll2.env.copy_from(roll.env, pairs2, step_seed + off * 31)
        roll2.step(a2, s2)
        alive2 = ~(roll2.t["terminals"] | roll2.t["truncations"])
        v2 = agent.pub_value(obs(roll2, dev)).cpu() if use_pub_v else agent.value(obs(roll2, dev)).cpu()
        q2 = (roll2.t["rewards"] + roll2.t["discounts"] * alive2 * v2).view(B2, k2)
        q2 = q2.masked_fill(~valid2, -1e9)
        best2 = q2.argmax(-1)
        roll2.env.take_episodes()
        for bi, (j, opts) in enumerate(zip(sub_j, sub_c)):
            ci = int(best2[bi])
            if ci != 0:
                cc = opts[ci]
                ty_c[j], pt_c[j], se_c[j] = cc[0], cc[1], cc[2]
    return ty_c.to(dev), pt_c.to(dev), se_c.to(dev)


def _risk_gate_filter(agent, real, roll_gate, active_hand, cands, M_g, depth_g, step_seed, dev):
    """Return subset of active_hand games where greedy fails to clear the current blind in >=1 of M_g worlds."""
    B_g = roll_gate.n // M_g
    T = real.t["selection"].shape[1]
    risky = []
    for off in range(0, len(active_hand), B_g):
        chunk = active_hand[off : off + B_g]
        if len(chunk) < B_g:
            ty0, pt0, se0, _, _ = agent.act(obs(roll_gate, dev), greedy=True)
            r_act, r_sel = torch.stack([ty0, pt0], 1).int().cpu(), se0.cpu()
        else:
            r_act = torch.zeros((B_g * M_g, 2), dtype=torch.int32)
            r_sel = torch.zeros((B_g * M_g, T), dtype=torch.bool)
        pairs = []
        for bi, g in enumerate(chunk):
            cc = cands[g][0]
            for s in range(M_g):
                j = bi * M_g + s
                pairs.append((g, j, s))
                r_act[j, 0], r_act[j, 1], r_sel[j] = cc[0], cc[1], cc[2]
        roll_gate.env.copy_from(real.env, pairs, step_seed + off)
        roll_gate.step(r_act, r_sel)
        alive = ~(roll_gate.t["terminals"] | roll_gate.t["truncations"])
        cleared = (alive & (roll_gate.t["feats"][:, 0, 11] < 0.5)) | (roll_gate.t["rewards"] >= 0.5)
        still_playing = alive & (~cleared)
        for _ in range(depth_g):
            if not still_playing.any():
                break
            ty, pt, se, _, _ = agent.act(obs(roll_gate, dev), greedy=True)
            roll_gate.step(torch.stack([ty, pt], 1).int().cpu(), se.cpu())
            won_step = roll_gate.t["rewards"] >= 0.5
            alive &= ~(roll_gate.t["terminals"] | roll_gate.t["truncations"])
            cleared |= (alive & (roll_gate.t["feats"][:, 0, 11] < 0.5)) | won_step
            still_playing = alive & (~cleared)
        roll_gate.env.take_episodes()
        cl = cleared.view(B_g, M_g)
        for bi, g in enumerate(chunk):
            if not bool(cl[bi].all()):
                risky.append(g)
    return risky


def _eval_candidates(agent, real, roll, active, cands, K, M, depth, z, step_seed, dev, use_pub_v,
                     choice, best_val, cand_stats, want_stats, roll2=None, shop_ply=1, k2=3):
    """Score candidates for a subset of active games using CRN determinized rollouts."""
    B_roll = roll.n // (K * M)
    T = real.t["selection"].shape[1]
    n_searched, n_changed = 0, 0
    for off in range(0, len(active), B_roll):
        chunk = active[off : off + B_roll]
        if len(chunk) < B_roll:
            ty0, pt0, se0, _, _ = agent.act(obs(roll, dev), greedy=True)
            r_act, r_sel = torch.stack([ty0, pt0], 1).int().cpu(), se0.cpu()
        else:
            r_act = torch.zeros((B_roll * K * M, 2), dtype=torch.int32)
            r_sel = torch.zeros((B_roll * K * M, T), dtype=torch.bool)
        pairs = []
        valid = torch.zeros((B_roll, K), dtype=torch.bool)
        for bi, g in enumerate(chunk):
            c = cands[g]
            for ci in range(K):
                cc = c[min(ci, len(c) - 1)]
                valid[bi, ci] = ci < len(c)
                for s in range(M):
                    j = (bi * K + ci) * M + s
                    pairs.append((g, j, s))
                    r_act[j, 0], r_act[j, 1], r_sel[j] = cc[0], cc[1], cc[2]
        roll.env.copy_from(real.env, pairs, step_seed + off)
        roll.step(r_act, r_sel)
        ret = roll.t["rewards"].clone()
        disc = roll.t["discounts"].clone()
        alive = ~(roll.t["terminals"] | roll.t["truncations"])
        for d_step in range(depth):
            if not alive.any():
                break
            if roll2 is not None and d_step < shop_ply - 1:
                ty, pt, se = _shop_ply_actions(agent, roll, roll2, alive, step_seed + off * 97 + d_step * 7, dev, use_pub_v=use_pub_v, k2=k2)
            else:
                ty, pt, se, _, _ = agent.act(obs(roll, dev), greedy=True)
            roll.step(torch.stack([ty, pt], 1).int().cpu(), se.cpu())
            ret += disc * roll.t["rewards"] * alive
            disc *= roll.t["discounts"]
            alive &= ~(roll.t["terminals"] | roll.t["truncations"])
        leaf_v = agent.pub_value(obs(roll, dev)).cpu() if use_pub_v else agent.value(obs(roll, dev)).cpu()
        ret += disc * alive * leaf_v
        roll.env.take_episodes()
        r = ret.view(B_roll, K, M)
        diff = r - r[:, :1]
        se_r = diff.std(-1) / M**0.5
        score = diff.mean(-1) - z * se_r
        score = score.masked_fill(~valid, -1e9)
        score[:, 0] = 0.0
        best = score.argmax(-1)
        mean_r = r.mean(-1)
        for bi, g in enumerate(chunk):
            ci = int(best[bi])
            choice[g] = ci
            best_val[g] = float(mean_r[bi, ci])
            if want_stats:
                cand_stats[g] = (mean_r[bi].clone(), se_r[bi].clone(), valid[bi].clone())
            n_searched += 1
            n_changed += ci != 0
    return n_searched, n_changed


@torch.inference_mode()
def search_panel(agent, seeds, env_cfg, a, traces=None, pool_points=None):
    G, K, M, dev = len(seeds), a.k, a.m, a.device
    gamma = float(agent.a.gamma)
    B_roll = min(G, a.roll_batch) if a.roll_batch > 0 else G
    K_h = 1 if a.strategic_only else (a.hand_k or K)
    M_h = a.hand_m or M
    D_h = a.hand_depth or a.depth
    Z_h = a.z if a.hand_z < 0 else a.hand_z
    split_hand = (not a.strategic_only) and (K_h > 1) and (a.risk_gate or (K_h, M_h, D_h) != (K, M, a.depth))
    M_g = a.gate_m or M_h

    real = VecEnv(balatro_env.VecEnv, G, a.threads, 0, gamma, json.dumps(dict(env_cfg, seeds=seeds, restart_frac=0.0)))
    roll = VecEnv(balatro_env.VecEnv, B_roll * K * M, a.threads, 1, gamma, json.dumps(dict(env_cfg, restart_frac=0.0, record_prob=0.0)))
    roll_hand = VecEnv(balatro_env.VecEnv, B_roll * K_h * M_h, a.threads, 2, gamma, json.dumps(dict(env_cfg, restart_frac=0.0, record_prob=0.0))) if split_hand else None
    roll2 = VecEnv(balatro_env.VecEnv, 128 * a.k2, a.threads, 3, gamma, json.dumps(dict(env_cfg, restart_frac=0.0, record_prob=0.0))) if a.shop_ply > 1 else None
    roll_gate = VecEnv(balatro_env.VecEnv, min(G, 32) * M_g, a.threads, 4, gamma, json.dumps(dict(env_cfg, restart_frac=0.0, record_prob=0.0))) if (split_hand and a.risk_gate) else None
    real.reset()
    roll.reset()
    if roll_hand is not None:
        roll_hand.reset()
    if roll2 is not None:
        roll2.reset()
    if roll_gate is not None:
        roll_gate.reset()
    T = real.t["selection"].shape[1]
    use_pub_v = a.use_pub_value and (agent.policy.pub_v is not None)
    done, n_dec, n_searched, n_changed, n_gated, step = {}, 0, 0, 0, 0, 0
    per_game_traces = [[] for _ in range(G)] if traces is not None else None
    step_hist = [[] for _ in range(G)] if traces is not None else None
    recorded_antes = [set() for _ in range(G)]
    pending_pool = [[] for _ in range(G)]
    deck_name, stake_name = env_cfg.get("deck", "b_red"), env_cfg.get("stake", "stake_white")
    while len(done) < G and step < 20000:
        step += 1
        was_done = set(done)
        # Capture mid-run snapshots at Ante 2..8 (or 6..18 for endless) for search-seeded restart pools.
        if pool_points is not None:
            for g in range(G):
                if g in done:
                    continue
                ante = int(round(float(real.t["feats"][g, 0, 15].item()) * 8.0))
                lo_a, hi_a = (6, 18) if env_cfg.get("endless") else (2, 7)
                if lo_a <= ante <= hi_a and ante not in recorded_antes[g]:
                    recorded_antes[g].add(ante)
                    pending_pool[g].append((real.env.seed_of(g), real.env.history(g), deck_name, stake_name))
        o = obs(real, dev)
        # Global state f[11] == 1 indicates SelectingHand (in-blind tactical play/discard).
        in_blind = real.t["feats"][:, 0, 11] > 0.5
        skip_hand = a.strategic_only or (K_h <= 1)
        need_search = [g for g in range(G) if g not in done and not (skip_hand and bool(in_blind[g]))]
        if not need_search:
            # Fast path: every active game is in-blind and skipping hand search; single greedy pass.
            ty, pt, se, _, _ = agent.act(o, greedy=True)
            real.step(torch.stack([ty, pt], 1).int().cpu(), se.cpu())
            if step_hist is not None:
                for g in range(G):
                    if g not in was_done:
                        d_g = 0.0 if (real.t["terminals"][g] or real.t["truncations"][g]) else float(real.t["discounts"][g])
                        step_hist[g].append((None, float(real.t["rewards"][g]), d_g))
            n_dec += G - len(done)
            for e in real.env.take_episodes():
                done.setdefault(e["env"], e)
            continue

        cands = candidates(agent, o, max(K, K_h), a.tries, force_strategic=a.force_strategic,
                           try_skip=a.try_skip, try_swap=a.try_swap, try_reroll=a.try_reroll, try_buy=a.try_buy)
        choice = [0] * G
        best_val = {}
        cand_stats = {}
        active = []
        if split_hand:
            active_strat = [g for g in need_search if not bool(in_blind[g]) and len(cands[g]) >= 2]
            active_hand = [g for g in need_search if bool(in_blind[g]) and len(cands[g]) >= 2]
            if active_strat:
                c_strat = [c[:K] for c in cands]
                ns, nc = _eval_candidates(
                    agent, real, roll, active_strat, c_strat, K, M, a.depth, a.z, step * 1009, dev, use_pub_v,
                    choice, best_val, cand_stats, per_game_traces is not None, roll2=roll2, shop_ply=a.shop_ply, k2=a.k2,
                )
                n_searched += ns
                n_changed += nc
                active.extend(active_strat)
            if active_hand:
                if roll_gate is not None:
                    n_before = len(active_hand)
                    active_hand = _risk_gate_filter(agent, real, roll_gate, active_hand, cands, M_g, min(8, D_h), step * 1009 + 701, dev)
                    n_gated += n_before - len(active_hand)
                if active_hand:
                    c_hand = [c[:K_h] for c in cands]
                    ns, nc = _eval_candidates(
                        agent, real, roll_hand, active_hand, c_hand, K_h, M_h, D_h, Z_h, step * 1009 + 503, dev, use_pub_v,
                        choice, best_val, cand_stats, per_game_traces is not None, roll2=None, shop_ply=1,
                    )
                    n_searched += ns
                    n_changed += nc
                    active.extend(active_hand)
        else:
            active = [g for g in need_search if len(cands[g]) >= 2]
            if active:
                ns, nc = _eval_candidates(
                    agent, real, roll, active, [c[:K] for c in cands], K, M, a.depth, a.z, step * 1009, dev, use_pub_v,
                    choice, best_val, cand_stats, per_game_traces is not None, roll2=roll2, shop_ply=a.shop_ply, k2=a.k2,
                )
                n_searched += ns
                n_changed += nc

        act = torch.zeros((G, 2), dtype=torch.int32)
        sel = torch.zeros((G, T), dtype=torch.bool)
        for g, c in enumerate(cands):
            cc = c[choice[g]]
            act[g, 0], act[g, 1], sel[g] = cc[0], cc[1], cc[2]
        active_tr = {}
        if per_game_traces is not None and active:
            for g in active:
                row = {k: real.t[k][g].clone() for k in TRACE_OBS_KEYS}
                row["a_type"] = act[g, 0].long().clone()
                row["ptr"] = act[g, 1].long().clone()
                row["sel"] = sel[g].clone()
                row["value"] = torch.tensor(best_val[g], dtype=torch.float32)
                row["changed"] = torch.tensor(choice[g] != 0, dtype=torch.bool)
                # Pack all K CRN-evaluated candidates + their Q-values and paired SEs for Soft-Q ExIt.
                K_max = max(K, K_h)
                c_ty = torch.zeros(K_max, dtype=torch.long)
                c_pt = torch.zeros(K_max, dtype=torch.long)
                c_se = torch.zeros((K_max, T), dtype=torch.bool)
                q_pad = torch.zeros(K_max, dtype=torch.float32)
                se_pad = torch.zeros(K_max, dtype=torch.float32)
                v_pad = torch.zeros(K_max, dtype=torch.bool)
                q_g, se_g, v_g = cand_stats[g]
                k_g = q_g.shape[0]
                for ci, cc in enumerate(cands[g][:k_g]):
                    c_ty[ci] = cc[0].long()
                    c_pt[ci] = cc[1].long()
                    c_se[ci] = cc[2].bool()
                q_pad[:k_g], se_pad[:k_g], v_pad[:k_g] = q_g.float(), se_g.float(), v_g.bool()
                row["cand_type"] = c_ty
                row["cand_ptr"] = c_pt
                row["cand_sel"] = c_se
                row["cand_q"] = q_pad
                row["cand_se"] = se_pad
                row["cand_valid"] = v_pad
                active_tr[g] = len(per_game_traces[g])
                per_game_traces[g].append(row)
        real.step(act, sel)
        if step_hist is not None:
            for g in range(G):
                if g not in was_done:
                    d_g = 0.0 if (real.t["terminals"][g] or real.t["truncations"][g]) else float(real.t["discounts"][g])
                    step_hist[g].append((active_tr.get(g), float(real.t["rewards"][g]), d_g))
        n_dec += G - len(done)
        for e in real.env.take_episodes():
            done.setdefault(e["env"], e)
    # Backfill exact discounted return-to-go (rtg) and realized episode outcome into search traces.
    if traces is not None and per_game_traces is not None:
        for g in range(G):
            ep = done.get(g)
            ep_ret = float(ep["return"]) if ep else 0.0
            ep_won = bool(ep["won"]) if ep else False
            g_rtg = 0.0
            for ti, r_s, d_s in reversed(step_hist[g]):
                g_rtg = r_s + d_s * g_rtg
                if ti is not None:
                    per_game_traces[g][ti]["rtg"] = torch.tensor(g_rtg, dtype=torch.float32)
            for row in per_game_traces[g]:
                row.setdefault("rtg", row["value"].clone())
                row["ep_return"] = torch.tensor(ep_ret, dtype=torch.float32)
                row["ep_won"] = torch.tensor(ep_won, dtype=torch.bool)
                traces.append(row)
    if pool_points is not None:
        for g in range(G):
            ep = done.get(g)
            if ep and (ep["won"] or ep["ante"] >= (10.0 if env_cfg.get("endless") else 5.0)):
                pool_points.extend(pending_pool[g])
    eps = [done[i] for i in sorted(done)]
    return eps, real.env.take_unported(), dict(decisions=n_dec, searched=n_searched, changed=n_changed, gated=n_gated)


def save_traces(path, traces):
    if not traces:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = traces[0].keys()
    packed = {k: torch.stack([r[k] for r in traces]) for k in keys}
    torch.save(packed, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="a run directory")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--panel", default="dev")
    ap.add_argument("--decks", default="all")
    ap.add_argument("--stakes", default="stake_gold")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--k", type=int, default=4, help="candidate actions per decision")
    ap.add_argument("--m", type=int, default=8, help="determinized samples per candidate")
    ap.add_argument("--depth", type=int, default=30, help="greedy decisions per rollout before the critic")
    ap.add_argument("--tries", type=int, default=8, help="policy samples to find k distinct candidates")
    ap.add_argument("--z", type=float, default=1.0, help="override the policy only by this many standard errors")
    ap.add_argument("--strategic_only", action="store_true", help="only search BlindSelect/Shop/Pack decisions")
    ap.add_argument("--force_strategic", action="store_true", help="force diverse strategic candidates (SKIP/REROLL/BUY/NEXT_ROUND)")
    ap.add_argument("--try_skip", action="store_true", help="always include SKIP as a candidate at BlindSelect (use with full search, e.g. --k 5)")
    ap.add_argument("--try_swap", action="store_true", help="always include greedy-within-SWAP as a candidate in full-slot Shops")
    ap.add_argument("--try_reroll", action="store_true", help="always include REROLL as a candidate in Shops when affordable")
    ap.add_argument("--try_buy", action="store_true", help="always include greedy-within-BUY and BUY_AND_USE in Shops")
    ap.add_argument("--hand_k", type=int, default=0, help="adaptive budget: candidate count during SelectingHand (0=same as --k, 1=greedy)")
    ap.add_argument("--hand_m", type=int, default=0, help="adaptive budget: determinized samples during SelectingHand (0=same as --m)")
    ap.add_argument("--hand_depth", type=int, default=0, help="adaptive budget: rollout depth during SelectingHand (0=same as --depth)")
    ap.add_argument("--hand_z", type=float, default=-1.0, help="adaptive budget: z-threshold during SelectingHand (<0=same as --z)")
    ap.add_argument("--shop_ply", type=int, default=1, help="value-guided lookahead plies while remaining in Shop/Pack (>1 enables REROLL->BUY chains)")
    ap.add_argument("--k2", type=int, default=3, help="2nd-ply shop branch count when --shop_ply > 1")
    ap.add_argument("--risk_gate", action="store_true", help="skip in-blind search whenever greedy clears the current blind across all gate worlds")
    ap.add_argument("--gate_m", type=int, default=8, help="determinized worlds for --risk_gate screening")
    ap.add_argument("--use_pub_value", action="store_true", default=True, help="use policy public value head on leaves when present")
    ap.add_argument("--no_pub_value", action="store_false", dest="use_pub_value")
    ap.add_argument("--endless", action="store_true", help="run search in endless mode")
    ap.add_argument("--max_ante", type=float, default=0.0, help="override endless max_ante")
    ap.add_argument("--roll_batch", type=int, default=8, help="max games searched per rollout batch in strategic_only mode")
    ap.add_argument("--compile", action="store_true", help="torch.compile policy/critic for faster rollouts")
    ap.add_argument("--save_traces", default="", help="save searched (obs, action, value) traces for Expert Iteration")
    ap.add_argument("--save_pool", default="", help="save high-ante/won search mid-run states for PPO restart pool")
    ap.add_argument("--save_episodes", default="", help="optional JSON path to save per-seed episode outcomes")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    agent, env_cfg, step = load_agent(a.policy, a.ckpt, a.device, compile_net=a.compile)
    if a.endless:
        env_cfg["endless"] = True
        env_cfg["max_ante"] = a.max_ante or 39.0
        env_cfg["max_decisions"] = max(env_cfg.get("max_decisions", 3000), 8000)
    elif a.max_ante > 0:
        env_cfg["max_ante"] = a.max_ante
    from balatro_rl.train import DECKS

    decks = DECKS if a.decks == "all" else a.decks.split(",")
    stakes = a.stakes.split(",")
    t0, pairs, wins_jokers, totals = time.time(), {}, [], Counter()
    traces = [] if a.save_traces else None
    pool_points = [] if a.save_pool else None
    saved_eps = {} if a.save_episodes else None
    for d in decks:
        for s in stakes:
            seed_list = panel(a.panel, d, s, a.n)
            eps, unported, st = search_panel(
                agent, seed_list, dict(env_cfg, deck=d, stake=s), a,
                traces=traces, pool_points=pool_points,
            )
            if saved_eps is not None:
                saved_eps[f"{d}/{s}"] = [
                    dict(seed=sd, won=bool(e["won"]), ante=e["ante"], decisions=e["decisions"],
                         max_log10_score=e.get("max_log10_score", 0.0), hit_naneinf=bool(e.get("hit_naneinf")),
                         jokers=e.get("jokers", []))
                    for sd, e in zip(seed_list, eps)
                ]
            r = summarize(eps, unported)
            totals.update(st)
            pairs[f"{d}/{s}"] = dict(win_rate=r["win_rate"], mean_ante=r["mean_ante"], unported=r["unported"])
            if "max_log10_score" in r:
                pairs[f"{d}/{s}"]["max_log10_score"] = r["max_log10_score"]
                pairs[f"{d}/{s}"]["median_log10_score"] = r["median_log10_score"]
                pairs[f"{d}/{s}"]["naneinf"] = r["naneinf"]
            wins_jokers += [e["jokers"] for e in eps if e["won"]]
            extra = f"  log10 {r['median_log10_score']}/{r['max_log10_score']} (ni {r['naneinf']})" if "max_log10_score" in r else ""
            print(f"{d:<12} {s:<14} wins {r['win_rate']:.3f}  ante {r['mean_ante']:.2f}{extra}  "
                  f"searched {st['searched']}/{st['decisions']} changed {st['changed']}  {time.time() - t0:.0f}s", flush=True)

    if traces is not None:
        save_traces(a.save_traces, traces)
        print(f"saved {len(traces)} search traces to {a.save_traces}", flush=True)
    if pool_points is not None:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_pool)), exist_ok=True)
        torch.save(pool_points, a.save_pool)
        print(f"saved {len(pool_points)} search restart-pool states to {a.save_pool}", flush=True)
    if saved_eps is not None:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_episodes)), exist_ok=True)
        with open(a.save_episodes, "w") as f:
            json.dump(saved_eps, f, indent=1)
        print(f"saved per-seed episodes to {a.save_episodes}", flush=True)

    def mean(keys):
        return round(sum(pairs[k]["win_rate"] for k in keys) / max(len(keys), 1), 4)

    counts = Counter(j for js in wins_jokers for j in set(js))
    res = dict(policy=a.policy, ckpt=a.ckpt, step=step, mode="search", k=a.k, m=a.m, depth=a.depth, z=a.z,
               hand_k=a.hand_k, hand_m=a.hand_m, hand_depth=a.hand_depth, shop_ply=a.shop_ply, risk_gate=a.risk_gate,
               panel=a.panel, seeds_per_pair=a.n, seconds=round(time.time() - t0, 1), mean_win_rate=mean(list(pairs)),
               by_stake={s: mean([k for k in pairs if k.endswith("/" + s)]) for s in stakes},
               by_deck={d: mean([k for k in pairs if k.startswith(d + "/")]) for d in decks},
               distinct_win_jokers=len(counts), search=dict(totals), pairs=pairs)
    print(json.dumps(res))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
