"""Distil a trained run into a new (usually bigger) network, so it starts from
the teacher's play instead of from scratch.

    cd rl && uv run python -m balatro_rl.distill CONFIG --teacher ../runs/m1-base \
        --out ../runs/x/distilled.pt --minutes 25 [--key value overrides as in train]

CONFIG and the overrides describe the student (network size, env mix) exactly
as for train. DAgger-style: the env follows the teacher's action with
probability beta (1 -> 0.2 over the run), else the student's, and the student
learns the teacher's sampled action on every visited state (cross-entropy over
type, pointer and selection) and the teacher critic's value. The output is a
checkpoint without optimizer state, for train's --init_from.
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from balatro_rl.net import load_policy_state
from balatro_rl.train import Agent, Args, load_env_cls, nets, parse
from balatro_rl.vecenv import VecEnv, selection_range


def _kl_cat(t_logits: torch.Tensor, s_logits: torch.Tensor) -> torch.Tensor:
    """KL(softmax(t) || softmax(s)) per row; safe with -1e9 masks."""
    lt = F.log_softmax(t_logits.float(), dim=-1)
    ls = F.log_softmax(s_logits.float(), dim=-1)
    pt = lt.exp()
    return (pt * (lt - ls).clamp(min=-1e4, max=1e4)).sum(-1)


def _kl_bern(t_logits: torch.Tensor, s_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of per-slot Bernoulli KLs over masked selectable slots."""
    pt = torch.sigmoid(t_logits.float())
    kl = pt * (F.logsigmoid(t_logits.float()) - F.logsigmoid(s_logits.float())) + (1.0 - pt) * (
        F.logsigmoid(-t_logits.float()) - F.logsigmoid(-s_logits.float())
    )
    return (kl * mask.float()).sum(-1)


def teacher_agent(run_dir, spec, device):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    ta = Args(**{**cfg, "device": device, "compile": False})
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=device, weights_only=False)
    policy, critic = (m.to(device).eval() for m in nets(spec, ta))
    load_policy_state(policy, ck["policy"], new_act_bias=-4.0)
    critic.load_state_dict(ck["critic"])
    return Agent(policy, critic, ta, True), ck.get("pool") or []


def main(argv):
    opts = {"--teacher": "", "--out": "", "--minutes": "15", "--lr": "1e-3"}
    rest = []
    it = iter(argv)
    for x in it:
        if x in opts:
            opts[x] = next(it)
        else:
            rest.append(x)
    a = parse(rest)
    dev = a.device
    torch.manual_seed(a.seed)
    env = VecEnv(load_env_cls(a.env), a.n_envs, a.threads, a.seed + 12345, 1.0, a.env_config(), pin=dev != "cpu")
    spec, N, H, E = env.spec, a.n_envs, a.horizon, env.t
    teacher, pool = teacher_agent(opts["--teacher"], spec, dev)
    if pool:
        env.env.pool_import(pool)
    mix_pairs = a.mix()
    if mix_pairs and a.min_high_stake_frac > 0:
        hi_mask = [p[1] in ("stake_purple", "stake_orange", "stake_gold") for p in mix_pairs]
        n_hi = sum(hi_mask)
        n_lo = len(hi_mask) - n_hi
        if n_hi > 0 and n_lo > 0:
            f = a.min_high_stake_frac
            w = [f / n_hi if h else (1.0 - f) / n_lo for h in hi_mask]
            env.env.set_mix_weights(w)
    policy, critic = (m.to(dev) for m in nets(spec, a))
    if a.init_from:
        ck_s = torch.load(a.init_from, map_location=dev, weights_only=False)
        load_policy_state(policy, ck_s["policy"])
        critic.load_state_dict(ck_s["critic"])
        print(f"Resumed student weights from {a.init_from}", flush=True)
    student = Agent(policy, critic, a, env.has_select)
    pol_params = [p for n, p in policy.named_parameters() if not n.startswith("pub_v.")]
    params = list(policy.parameters()) + list(critic.parameters())
    lr0 = float(opts["--lr"])
    opt = torch.optim.Adam(params, lr=lr0, eps=1e-5)
    keys = env.obs_keys
    buf = {k: torch.zeros((H, *E[k].shape), dtype=E[k].dtype, device=dev) for k in keys}
    lab_type = torch.zeros((H, N), dtype=torch.long, device=dev)
    lab_ptr = torch.zeros_like(lab_type)
    lab_val = torch.zeros((H, N), device=dev)
    env.reset()
    t0, budget, it_n = time.perf_counter(), float(opts["--minutes"]) * 60, 0
    while (elapsed := time.perf_counter() - t0) < budget:
        it_n += 1
        frac = min(max(elapsed / max(budget, 1.0), 0.0), 1.0)
        cur_lr = lr0 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        beta = max(0.3, 1 - 0.7 * elapsed / (0.75 * budget))
        with torch.inference_mode():
            for t in range(H):
                o = {k: E[k].to(dev, non_blocking=True) for k in keys}
                for k in keys:
                    buf[k][t].copy_(o[k])
                ty, tp, ts, _, _ = teacher.act(o)
                lab_type[t], lab_ptr[t], lab_val[t] = ty, tp, teacher.value(o)
                sy, sp, ss, _, _ = student.act(o)
                use_t = torch.rand(N, device=dev) < beta
                act_t = torch.where(use_t, ty, sy)
                act_p = torch.where(use_t, tp, sp)
                act_s = torch.where(use_t.unsqueeze(1), ts, ss)
                env.step(torch.stack([act_t, act_p], 1).int().cpu(), act_s.cpu())
        B = H * N
        flat = {k: v.reshape(B, *v.shape[2:]) for k, v in buf.items()}
        ft, fp, fv = lab_type.reshape(B), lab_ptr.reshape(B), lab_val.reshape(B)
        perm = torch.randperm(B, device=dev)
        kls, vls = [], []
        for s in range(0, B - a.minibatch + 1, a.minibatch):
            idx = perm[s : s + a.minibatch]
            opt.zero_grad(set_to_none=True)
            k = max(1, a.grad_chunks)
            n = len(idx)
            kl_acc, vl_acc = [], []
            for c in range(k):
                sub = idx[c * n // k : (c + 1) * n // k]
                o = {key: v[sub] for key, v in flat.items()}
                at_s, pt_s = ft[sub], fp[sub]
                rows = torch.arange(len(at_s), device=dev)
                has_ptr = o["ptr_mask"][rows, at_s].any(-1).float()
                with torch.no_grad(), teacher.amp:
                    _, _, t_tl, t_pl, t_sl = teacher.policy(*teacher.pub(o), action_type=at_s, ptr=pt_s)
                with student.amp:
                    if policy.pub_v is not None:
                        _, _, s_tl, s_pl, s_sl, pv = student.fpolicy_val(*student.pub(o), action_type=at_s, ptr=pt_s)
                    else:
                        _, _, s_tl, s_pl, s_sl = student.fpolicy(*student.pub(o), action_type=at_s, ptr=pt_s)
                        pv = None
                kl_t = _kl_cat(t_tl, s_tl)
                kl_p = has_ptr * _kl_cat(t_pl, s_pl)
                kl_s = torch.zeros_like(kl_t)
                if env.has_select:
                    _, hi = selection_range(o, at_s, pt_s)
                    smask = o["select_mask"][rows, at_s] & (hi > 0).unsqueeze(1) & ~o["select_force"]
                    kl_s = _kl_bern(t_sl, s_sl, smask)
                kl = (kl_t + kl_p + kl_s).mean()
                vl = student.value_loss(o, fv[sub])
                loss = kl + vl
                if pv is not None:
                    loss = loss + 0.5 * policy.pub_v.loss(pv, fv[sub])
                (loss / k).backward()
                kl_acc.append(kl.detach())
                vl_acc.append(vl.detach())
            # Separate clipping so HL-Gauss critic grads never crush policy distillation grads.
            torch.nn.utils.clip_grad_norm_(pol_params, a.max_grad_norm)
            if policy.pub_v is not None:
                torch.nn.utils.clip_grad_norm_(policy.pub_v.parameters(), a.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad_norm)
            opt.step()
            kls.append(torch.stack(kl_acc).mean())
            vls.append(torch.stack(vl_acc).mean())
        log = env.log()
        fe = max(log.get("fresh_episodes", log["episodes"]), 1)
        env.env.take_episodes()
        print(json.dumps(dict(event="distill", iteration=it_n, minutes=round(elapsed / 60, 2), beta=round(beta, 3),
                              ce=round(torch.stack(kls).mean().item(), 4), v_mse=round(torch.stack(vls).mean().item(), 5),
                              ante=round(log.get("fresh_sum_ante", 0) / fe, 3),
                              win_rate=round(log.get("fresh_wins", 0) / fe, 4))), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(opts["--out"])), exist_ok=True)
    torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "opt": None,
                "state": {"global_step": 0, "iteration": 0, "seconds": 0.0, "episodes": 0}, "pool": pool},
               opts["--out"])
    print(json.dumps(dict(event="saved", out=opts["--out"], iterations=it_n)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
