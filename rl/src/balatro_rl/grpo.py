"""Same-Seed Full-Episode GRPO (Group Relative Policy Optimization) for Balatro.

Eliminates the two biggest bottlenecks of standard horizon-truncated PPO on Gold Stake:
  1. Seed-luck variance: runs G copies of the exact same Balatro seed in parallel and
     normalizes episode outcomes *within each seed group*, so seed luck cancels to 0.
  2. Horizon-64 critic bootstrap bias: plays complete episodes from Ante 1 to Ante 8
     (exact full-episode win/loss outcome, no critic bootstrap required).

Usage:
    cd rl && uv run python -m balatro_rl.grpo --init_from ../runs/m9-exit-g1/ckpt.pt \
        --init_cfg ../runs/m9-exit-g1/config.json --deck b_blue --stake stake_gold \
        --run_dir ../runs/grpo-blue-gold --max_minutes 45
"""

import argparse
import json
import os
import random
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

import balatro_env
from balatro_rl.eval import SEED_CHARS, panel, run_panel, summarize
from balatro_rl.net import load_policy_state, n_params
from balatro_rl.train import Agent, Args, nets
from balatro_rl.vecenv import VecEnv, selection_range

OBS_KEYS_PUB = (
    "types", "feats", "type_mask", "ptr_mask",
    "select_mask", "select_force", "select_range", "ptr_select_range",
)


def _kl_cat(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(p_logits.float(), dim=-1)
    lq = F.log_softmax(q_logits.float(), dim=-1)
    return (lp.exp() * (lp - lq).clamp(min=-1e4, max=1e4)).sum(-1)


def _kl_bern(p_logits: torch.Tensor, q_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(p_logits.float())
    kl = p * (F.logsigmoid(p_logits.float()) - F.logsigmoid(q_logits.float())) + (1.0 - p) * (
        F.logsigmoid(-p_logits.float()) - F.logsigmoid(-q_logits.float())
    )
    return (kl * mask.float()).sum(-1)


def make_seed_batch(rng: random.Random, n_seeds: int, group_size: int) -> list[str]:
    seeds = ["".join(rng.choice(SEED_CHARS) for _ in range(8)) for _ in range(n_seeds)]
    return [s for s in seeds for _ in range(group_size)]


def eval_deck_quick(agent: Agent, env_cfg: dict, deck: str, stakes: list[str], n: int, threads: int, dev: str):
    @torch.inference_mode()
    def fn(t):
        o = {k: t[k].to(dev) for k in OBS_KEYS_PUB}
        a_type, ptr, sel, _, _ = agent.act(o, greedy=True)
        return torch.stack([a_type, ptr], 1).int().cpu(), sel.cpu()

    out = {}
    for s in stakes:
        eps, unp = run_panel(fn, panel("dev", deck, s, n), dict(env_cfg, deck=deck, stake=s), threads)
        r = summarize(eps, unp)
        out[s.removeprefix("stake_")] = {"wr": r["win_rate"], "ante": r["mean_ante"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_from", required=True, help="starting checkpoint .pt")
    ap.add_argument("--init_cfg", required=True, help="starting run config.json")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--deck", default="b_blue")
    ap.add_argument("--stake", default="stake_gold")
    ap.add_argument("--mix_stakes", default="", help="optional comma-separated stakes for multi-stake specialist")
    ap.add_argument("--n_seeds", type=int, default=32, help="distinct seeds per GRPO batch")
    ap.add_argument("--group_size", type=int, default=16, help="parallel rollouts per seed")
    ap.add_argument("--max_steps_ep", type=int, default=600, help="max decision steps per batch rollout")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--grad_chunks", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.004)
    ap.add_argument("--kl_ref_coef", type=float, default=0.015, help="KL anchor to starting reference policy")
    ap.add_argument("--ante_tiebreak", type=float, default=0.0, help="optional tiny ante tiebreak ONLY when all G copies lose (0.0 = pure win/loss)")
    ap.add_argument("--swap_bias_floor", type=float, default=-1.5, help="min initial bias on SWAP (14) so groups actually explore swaps")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_every", type=int, default=15, help="run unseen dev eval every N GRPO batches")
    ap.add_argument("--eval_n", type=int, default=64, help="seeds per stake for unseen dev eval")
    ap.add_argument("--max_minutes", type=float, default=45.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    os.makedirs(a.run_dir, exist_ok=True)
    with open(a.init_cfg) as f:
        base_cfg = json.load(f)
    cfg = Args(**{**base_cfg, "deck": a.deck, "stake": a.stake, "device": a.device, "compile": True, "run_dir": a.run_dir})
    with open(os.path.join(a.run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=1)

    dev = a.device
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed + 99991)
    spec = dict(balatro_env.VecEnv.spec(cfg.env_config()))
    policy, critic = (m.to(dev) for m in nets(spec, cfg))
    ck = torch.load(a.init_from, map_location=dev, weights_only=False)
    load_policy_state(policy, ck["policy"], new_act_bias=a.swap_bias_floor)
    critic.load_state_dict(ck["critic"])

    # Optionally lift suppressed SWAP (14) logit bias so GRPO groups actually try swaps & learn which ones win.
    with torch.no_grad():
        if policy.type_head.bias.shape[0] > 14 and float(policy.type_head.bias[14]) < a.swap_bias_floor:
            old_b = float(policy.type_head.bias[14])
            policy.type_head.bias[14] = a.swap_bias_floor
            print(f"Lifted SWAP type_head.bias[14]: {old_b:.3f} -> {a.swap_bias_floor:.3f}", flush=True)

    ref_policy, _ = (m.to(dev).eval() for m in nets(spec, cfg))
    ref_policy.load_state_dict(policy.state_dict())
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    pol_params = [p for n, p in policy.named_parameters() if not n.startswith("pub_v.")]
    opt = torch.optim.Adam(pol_params, lr=a.lr, eps=1e-5)
    agent = Agent(policy, critic, cfg, True)

    ecfg_full = json.loads(cfg.env_config())
    keep = ("n_tokens", "max_decisions", "budget", "max_rearranges", "blind_reward", "win_reward", "skip_blind_reward")
    base_env_cfg = {k: ecfg_full[k] for k in keep if k in ecfg_full}

    stakes_cycle = [s.strip() for s in a.mix_stakes.split(",") if s.strip()] or [a.stake]
    eval_stakes = ["stake_white", "stake_black", "stake_purple", "stake_gold"]

    print(json.dumps(dict(
        event="grpo_start", run_dir=a.run_dir, deck=a.deck, stakes=stakes_cycle,
        n_seeds=a.n_seeds, group_size=a.group_size, n_envs=a.n_seeds * a.group_size,
        policy_params=n_params(policy), lr=a.lr, kl_ref_coef=a.kl_ref_coef, ent_coef=a.ent_coef,
    )), flush=True)

    # Initial unseen dev baseline before any GRPO updates.
    ev0 = eval_deck_quick(agent, base_env_cfg, a.deck, eval_stakes, a.eval_n, a.threads, dev)
    print(json.dumps(dict(event="grpo_eval", iter=0, minutes=0.0, **ev0)), flush=True)
    with open(os.path.join(a.run_dir, "eval.jsonl"), "a") as ef:
        ef.write(json.dumps(dict(iter=0, minutes=0.0, deck=a.deck, n=a.eval_n, **ev0)) + "\n")

    t0 = time.perf_counter()
    metrics_f = open(os.path.join(a.run_dir, "metrics.jsonl"), "a")
    N = a.n_seeds * a.group_size
    G = a.group_size
    S = a.n_seeds
    best_gold = ev0["gold"]["wr"]
    total_eps, total_steps, it = 0, 0, 0

    while (time.perf_counter() - t0) < a.max_minutes * 60.0:
        it += 1
        t_it = time.perf_counter()
        cur_stake = stakes_cycle[(it - 1) % len(stakes_cycle)]
        seeds = make_seed_batch(rng, S, G)
        env = VecEnv(
            balatro_env.VecEnv, N, a.threads, a.seed + it * 1009, cfg.gamma,
            json.dumps(dict(base_env_cfg, deck=a.deck, stake=cur_stake, seeds=seeds, restart_frac=0.0, record_prob=0.0)),
        )
        env.reset()

        # Collect complete episodes for all N = S * G envs (vectorized per-step snapshots).
        done = {}
        step_obs = {k: [] for k in OBS_KEYS_PUB}
        step_at, step_pt, step_se, step_lp, step_alive = [], [], [], [], []
        swaps_seen, moves_seen, decs_seen = 0, 0, 0
        with torch.inference_mode():
            for _ in range(a.max_steps_ep):
                if len(done) >= N:
                    break
                alive_t = torch.tensor([i not in done for i in range(N)], dtype=torch.bool)
                o = {k: env.t[k].to(dev, non_blocking=True) for k in OBS_KEYS_PUB}
                at, pt, se, lp, _ = agent.act(o)
                at_c, pt_c, se_c, lp_c = at.cpu(), pt.cpu(), se.cpu(), lp.cpu()
                for k in OBS_KEYS_PUB:
                    step_obs[k].append(env.t[k].clone())
                step_at.append(at_c)
                step_pt.append(pt_c)
                step_se.append(se_c)
                step_lp.append(lp_c)
                step_alive.append(alive_t)
                decs_seen += int(alive_t.sum().item())
                swaps_seen += int(((at_c == 14) & alive_t).sum().item())
                moves_seen += int(((at_c == 13) & alive_t).sum().item())
                env.step(torch.stack([at_c, pt_c], 1).int(), se_c)
                for e in env.env.take_episodes():
                    done.setdefault(e["env"], e)
        t_roll = time.perf_counter() - t_it

        # Compute exact Same-Seed Group-Relative Advantages across each group of G copies.
        wins_mat = torch.zeros((S, G), dtype=torch.float32)
        antes_mat = torch.zeros((S, G), dtype=torch.float32)
        for s_i in range(S):
            for g_i in range(G):
                ep = done.get(s_i * G + g_i)
                if ep:
                    wins_mat[s_i, g_i] = 1.0 if ep["won"] else 0.0
                    antes_mat[s_i, g_i] = float(ep["ante"])

        active_groups = 0
        adv_per_env = torch.zeros(N, dtype=torch.float32)
        for s_i in range(S):
            w_g = wins_mat[s_i]
            if 0.0 < w_g.sum().item() < G:
                # Pure Ante-8 Win/Loss GRPO: zero survival-shaping bias, exact seed-luck cancellation!
                adv_g = (w_g - w_g.mean()) / (w_g.std(unbiased=False) + 1e-6)
                adv_per_env[s_i * G : (s_i + 1) * G] = adv_g
                active_groups += 1
            elif a.ante_tiebreak > 0.0 and w_g.sum().item() == 0.0:
                a_g = antes_mat[s_i]
                if a_g.std(unbiased=False).item() > 1e-4:
                    adv_g = a.ante_tiebreak * (a_g - a_g.mean()) / (a_g.std(unbiased=False) + 1e-6)
                    adv_per_env[s_i * G : (s_i + 1) * G] = adv_g

        # Flatten only active transitions from envs with non-zero group advantage.
        # Dr. GRPO length normalization: scale each env's per-step advantage by (mean_len / ep_len)
        # so every episode in a seed group has EQUAL total gradient weight (sum_t adv = 0 exactly
        # per seed group, cancelling shared pre-divergence moves and preventing 220-step winners
        # from outweighing 60-step losers by 3.5x!).
        total_eps += len(done)
        total_steps += decs_seen
        if not step_alive:
            continue
        alive_mat = torch.stack(step_alive, dim=0)  # [T_steps, N]
        ep_lens = alive_mat.sum(dim=0).float().clamp(min=1.0)  # [N]
        active_env_mask = adv_per_env.abs() > 1e-6
        if not active_env_mask.any():
            continue
        mean_ep_len = ep_lens[active_env_mask].mean()
        step_adv_per_env = adv_per_env * (mean_ep_len / ep_lens)
        keep_mask = alive_mat & active_env_mask.unsqueeze(0)
        if not keep_mask.any():
            continue
        flat = {k: torch.stack(step_obs[k], dim=0)[keep_mask] for k in OBS_KEYS_PUB}
        f_at = torch.stack(step_at, dim=0)[keep_mask]
        f_pt = torch.stack(step_pt, dim=0)[keep_mask]
        f_se = torch.stack(step_se, dim=0)[keep_mask]
        f_lp = torch.stack(step_lp, dim=0)[keep_mask]
        f_adv = step_adv_per_env.unsqueeze(0).expand_as(alive_mat)[keep_mask]
        B = len(f_at)

        # Clipped GRPO update with KL anchor to starting reference policy.
        t_upd0 = time.perf_counter()
        pgs, kls, rkls, ents, cfs = [], [], [], [], []
        for _ in range(a.epochs):
            perm = torch.randperm(B)
            mb = min(a.minibatch, B)
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                if len(idx) < 64:
                    continue
                opt.zero_grad(set_to_none=True)
                n_sub, k_ch = len(idx), max(1, a.grad_chunks)
                for c in range(k_ch):
                    sub = idx[c * n_sub // k_ch : (c + 1) * n_sub // k_ch]
                    o = {k: flat[k][sub].to(dev, non_blocking=True) for k in OBS_KEYS_PUB}
                    at_b = f_at[sub].to(dev, non_blocking=True)
                    pt_b = f_pt[sub].to(dev, non_blocking=True)
                    se_b = f_se[sub].to(dev, non_blocking=True)
                    old_lp = f_lp[sub].to(dev, non_blocking=True)
                    adv_b = f_adv[sub].to(dev, non_blocking=True)

                    _, _, _, new_lp, ent = agent.act(o, at_b, pt_b, se_b)
                    logratio = new_lp - old_lp
                    ratio = logratio.exp()
                    pg = torch.max(-adv_b * ratio, -adv_b * ratio.clamp(1.0 - a.clip, 1.0 + a.clip)).mean()
                    ent_eff = torch.where(at_b == 13, torch.zeros_like(ent), ent)

                    ref_kl = torch.tensor(0.0, device=dev)
                    if a.kl_ref_coef > 0.0:
                        rows = torch.arange(len(at_b), device=dev)
                        has_ptr = o["ptr_mask"][rows, at_b].any(-1).float()
                        with torch.no_grad():
                            _, _, ref_tl, ref_pl, ref_sl = ref_policy(*agent.pub(o), action_type=at_b, ptr=pt_b)
                        with agent.amp:
                            _, _, cur_tl, cur_pl, cur_sl = policy(*agent.pub(o), action_type=at_b, ptr=pt_b)
                        _, hi = selection_range(o, at_b, pt_b)
                        smask = o["select_mask"][rows, at_b] & (hi > 0).unsqueeze(1) & ~o["select_force"]
                        ref_kl = (_kl_cat(ref_tl, cur_tl) + has_ptr * _kl_cat(ref_pl, cur_pl) + _kl_bern(ref_sl, cur_sl, smask)).mean()

                    loss = pg - a.ent_coef * ent_eff.mean() + a.kl_ref_coef * ref_kl
                    (loss / k_ch).backward()
                    with torch.no_grad():
                        pgs.append(pg.detach())
                        kls.append(((ratio - 1.0) - logratio).mean().detach())
                        rkls.append(ref_kl.detach())
                        ents.append(ent.mean().detach())
                        cfs.append(((ratio - 1.0).abs() > a.clip).float().mean().detach())
                torch.nn.utils.clip_grad_norm_(pol_params, cfg.max_grad_norm)
                opt.step()
        t_upd = time.perf_counter() - t_upd0

        wr = float(wins_mat.mean().item())
        seed_any = float((wins_mat.sum(dim=1) > 0).float().mean().item())
        mean_ante = float(antes_mat.mean().item())
        row = dict(
            iter=it, minutes=round((time.perf_counter() - t0) / 60.0, 2), stake=cur_stake.removeprefix("stake_"),
            episodes=total_eps, steps=total_steps, active_B=B, active_groups=f"{active_groups}/{S}",
            win_rate=round(wr, 4), seed_solved=round(seed_any, 3), mean_ante=round(mean_ante, 3),
            roll_s=round(t_roll, 1), upd_s=round(t_upd, 1),
            swap_frac=round(swaps_seen / max(decs_seen, 1), 4), move_frac=round(moves_seen / max(decs_seen, 1), 3),
            approx_kl=round(torch.stack(kls).mean().item(), 4), ref_kl=round(torch.stack(rkls).mean().item(), 4),
            clipfrac=round(torch.stack(cfs).mean().item(), 3), ent=round(torch.stack(ents).mean().item(), 3),
        )
        print(json.dumps(row), flush=True)
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()

        if it % a.eval_every == 0:
            ev = eval_deck_quick(agent, base_env_cfg, a.deck, eval_stakes, a.eval_n, a.threads, dev)
            mins = round((time.perf_counter() - t0) / 60.0, 2)
            print(json.dumps(dict(event="grpo_eval", iter=it, minutes=mins, **ev)), flush=True)
            with open(os.path.join(a.run_dir, "eval.jsonl"), "a") as ef:
                ef.write(json.dumps(dict(iter=it, minutes=mins, deck=a.deck, n=a.eval_n, **ev)) + "\n")
            out_ck = {
                "policy": policy.state_dict(), "critic": critic.state_dict(), "opt": None,
                "state": {"global_step": total_steps, "iteration": it, "seconds": time.perf_counter() - t0, "episodes": total_eps},
                "pool": ck.get("pool") or [],
            }
            torch.save(out_ck, os.path.join(a.run_dir, "ckpt.pt"))
            if ev["gold"]["wr"] >= best_gold:
                best_gold = ev["gold"]["wr"]
                torch.save(out_ck, os.path.join(a.run_dir, "ckpt_best.pt"))

    # Final eval & save.
    ev_f = eval_deck_quick(agent, base_env_cfg, a.deck, eval_stakes, a.eval_n, a.threads, dev)
    mins = round((time.perf_counter() - t0) / 60.0, 2)
    print(json.dumps(dict(event="grpo_final", iter=it, minutes=mins, **ev_f)), flush=True)
    with open(os.path.join(a.run_dir, "eval.jsonl"), "a") as ef:
        ef.write(json.dumps(dict(iter=it, minutes=mins, deck=a.deck, n=a.eval_n, final=True, **ev_f)) + "\n")
    out_ck = {
        "policy": policy.state_dict(), "critic": critic.state_dict(), "opt": None,
        "state": {"global_step": total_steps, "iteration": it, "seconds": time.perf_counter() - t0, "episodes": total_eps},
        "pool": ck.get("pool") or [],
    }
    torch.save(out_ck, os.path.join(a.run_dir, "ckpt.pt"))
    if ev_f["gold"]["wr"] >= best_gold:
        torch.save(out_ck, os.path.join(a.run_dir, "ckpt_best.pt"))
    metrics_f.close()


if __name__ == "__main__":
    main()
