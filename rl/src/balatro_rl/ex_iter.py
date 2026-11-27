"""Expert Iteration (ExIt): fine-tune a policy on strategic search traces.

    cd rl && uv run python -m balatro_rl.ex_iter --policy ../runs/m3-d256 \
        --traces ../runs/traces.pt --out ../runs/m3-d256/exit.pt \
        --epochs 4 --lr 1e-4 --changed_weight 2.0

Loads (obs, a_type, ptr, sel, value, changed) saved by `balatro_rl.search --save_traces`.
Optimizes weighted cross-entropy on the search-selected actions plus a small KL anchor
against the starting policy so unsearched (in-blind) behavior stays intact.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F

import balatro_env
from balatro_rl import dist
from balatro_rl.eval import checkpoint_policy
from balatro_rl.net import load_policy_state
from balatro_rl.search import TRACE_OBS_KEYS
from balatro_rl.train import Agent, nets
from balatro_rl.vecenv import selection_range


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


def load_traces(paths: list[str]) -> dict[str, torch.Tensor]:
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    keys = parts[0].keys()
    return {k: torch.cat([d[k] for d in parts], dim=0) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="run directory to fine-tune")
    ap.add_argument("--ckpt", default="", help="optional checkpoint path")
    ap.add_argument("--traces", required=True, nargs="+", help="one or more .pt trace files")
    ap.add_argument("--out", required=True, help="output checkpoint path for train --init_from")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--changed_weight", type=float, default=2.0, help="extra weight on decisions where search overrode policy (bc mode)")
    ap.add_argument("--win_weight", type=float, default=1.5, help="extra weight on traces from search-won episodes")
    ap.add_argument("--swap_weight", type=float, default=1.0, help="extra weight on SWAP (14) search overrides/wins")
    ap.add_argument("--mode", default="auto", choices=["auto", "bc", "softq"], help="bc: 1-hot CE; softq: Paired-CRN Listwise Soft-Q over all K candidates")
    ap.add_argument("--tau", type=float, default=0.04, help="Soft-Q Boltzmann temperature on denoised CRN deltas")
    ap.add_argument("--z_shrink", type=float, default=0.5, help="SE shrinkage threshold on paired CRN deltas in softq mode")
    ap.add_argument("--vf_coef", type=float, default=0.5, help="critic / public-value loss weight on search values")
    ap.add_argument("--rtg_blend", type=float, default=0.35, help="blend weight on exact discounted return-to-go (rtg) vs search value")
    ap.add_argument("--kl_coef", type=float, default=0.5, help="KL anchor to starting policy logits")
    ap.add_argument("--pool_files", nargs="*", default=[], help="optional search-discovered restart-pool .pt files to inject")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    cfg, ck = checkpoint_policy(a.policy, "greedy", a.device, a.ckpt)
    cfg.compile = False
    spec = dict(balatro_env.VecEnv.spec(cfg.env_config()))
    policy, critic = (m.to(a.device) for m in nets(spec, cfg))
    load_policy_state(policy, ck["policy"], new_act_bias=-1.5)
    critic.load_state_dict(ck["critic"])

    ref_policy, _ = (m.to(a.device).eval() for m in nets(spec, cfg))
    load_policy_state(ref_policy, ck["policy"], new_act_bias=-1.5)
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    agent = Agent(policy, critic, cfg, True)
    params = list(policy.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)

    data = load_traces(a.traces)
    N = len(data["a_type"])
    n_changed = int(data["changed"].sum().item())
    has_priv = "priv_types" in data and "priv_feats" in data
    has_rtg = "rtg" in data
    has_ep_won = "ep_won" in data
    has_cands = "cand_q" in data and "cand_type" in data
    use_softq = (a.mode == "softq") or (a.mode == "auto" and has_cands)
    if use_softq and not has_cands:
        raise ValueError("--mode softq requires cand_q/cand_type traces from updated search.py")
    obs_keys = [k for k in TRACE_OBS_KEYS if k in data]
    val_mean = float(data["value"].mean().item())
    rtg_str = f", rtg_mean={float(data['rtg'].mean().item()):.4f}" if has_rtg else ""
    print(f"Loaded {N} search traces ({n_changed} overrides, {100.0 * n_changed / max(N, 1):.1f}%, mode={'softq' if use_softq else 'bc'}, priv={has_priv}, val_mean={val_mean:.4f}{rtg_str})", flush=True)

    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(N)
        ce_sum, vl_sum, kl_sum, nb = 0.0, 0.0, 0.0, 0
        for s in range(0, N, a.batch_size):
            idx = perm[s : s + a.batch_size]
            o = {k: data[k][idx].to(a.device, non_blocking=True) for k in obs_keys}
            at = data["a_type"][idx].to(a.device, non_blocking=True)
            pt = data["ptr"][idx].to(a.device, non_blocking=True)
            se = data["sel"][idx].to(a.device, non_blocking=True)
            ch = data["changed"][idx].to(a.device, non_blocking=True)
            rows = torch.arange(len(at), device=a.device)

            val_tgt = data["value"][idx].to(a.device, non_blocking=True)
            if has_rtg and a.rtg_blend > 0.0:
                val_tgt = (1.0 - a.rtg_blend) * val_tgt + a.rtg_blend * data["rtg"][idx].to(a.device, non_blocking=True)

            if use_softq:
                c_ty = data["cand_type"][idx].to(a.device, non_blocking=True)
                c_pt = data["cand_ptr"][idx].to(a.device, non_blocking=True)
                c_se = data["cand_sel"][idx].to(a.device, non_blocking=True)
                c_q = data["cand_q"][idx].to(a.device, non_blocking=True)
                c_err = data["cand_se"][idx].to(a.device, non_blocking=True)
                c_val = data["cand_valid"][idx].to(a.device, non_blocking=True)
                K = c_ty.shape[1]

                # Statistically denoised paired CRN deltas relative to greedy candidate k=0.
                dq = c_q - c_q[:, :1]
                shrink = torch.sign(dq) * (dq.abs() - a.z_shrink * c_err).clamp(min=0.0)
                shrink = shrink.masked_fill(~c_val, 0.0)
                hi_d = shrink.masked_fill(~c_val, -1e9).max(dim=-1).values
                lo_d = shrink.masked_fill(~c_val, 1e9).min(dim=-1).values
                spread = (hi_d - lo_d).clamp(min=0.0, max=0.5)
                q_logits = (shrink / a.tau).masked_fill(~c_val, -1e9)
                log_q = F.log_softmax(q_logits, dim=-1)
                q_star = log_q.exp()

                # Single encoder pass, then score all K candidates cleanly through the factored head.
                with agent.amp:
                    g_enc, tok_enc = policy.enc(o["types"], o["feats"], o["types"] == 0)
                    pv = policy.pub_v(g_enc.detach()) if policy.pub_v is not None else None
                cand_lps = []
                cur_tl = cur_pl = cur_sl = None
                for k_i in range(K):
                    vk = c_val[:, k_i]
                    atk = torch.where(vk, c_ty[:, k_i], c_ty[:, 0])
                    ptk = torch.where(vk, c_pt[:, k_i], c_pt[:, 0])
                    sek = torch.where(vk.unsqueeze(1), c_se[:, k_i], c_se[:, 0])
                    with agent.amp:
                        _, _, tlk, plk, slk = policy._heads(g_enc, tok_enc, o["type_mask"], o["ptr_mask"], action_type=atk, ptr=ptk)
                    if k_i == 0:
                        cur_tl, cur_pl, cur_sl = tlk, plk, slk
                    hp_k = o["ptr_mask"][rows, atk].any(-1).float()
                    lp_t, _ = dist.categorical(tlk, atk)
                    lp_p, _ = dist.categorical(plk, ptk)
                    lo_k, hi_k = selection_range(o, atk, ptk)
                    sm_k = o["select_mask"][rows, atk]
                    _, lp_s, _ = dist.selection_score(slk.float(), sm_k, o["select_force"], lo_k, hi_k, sek)
                    cand_lps.append(lp_t + hp_k * lp_p + lp_s)
                lp_mat = torch.stack(cand_lps, dim=1).masked_fill(~c_val, -1e9)
                log_p_list = F.log_softmax(lp_mat, dim=-1)
                # Exact KL(q* || p_list) >= 0; zero gradient on statistically tied states (spread == 0).
                list_kl = (q_star * (log_q - log_p_list).clamp(min=-1e4, max=1e4)).sum(-1)
                w = spread
                if has_ep_won and a.win_weight != 1.0:
                    won = data["ep_won"][idx].to(a.device, non_blocking=True)
                    w = w * torch.where(won, a.win_weight, 1.0)
                if a.swap_weight != 1.0:
                    good_swap = ((c_ty == 14) & c_val & (shrink > 0.005)).any(-1)
                    w = w * torch.where(good_swap, a.swap_weight, 1.0)
                w = w / w.mean().clamp(min=1e-4)
                ce = (w * list_kl).mean()

                # KL anchor evaluated at greedy candidate k=0 (exact ref policy context).
                at_ref, pt_ref = c_ty[:, 0], c_pt[:, 0]
                has_ptr = o["ptr_mask"][rows, at_ref].any(-1).float()
                with torch.no_grad():
                    _, _, ref_tl, ref_pl, ref_sl = ref_policy(*agent.pub(o), action_type=at_ref, ptr=pt_ref)
                kl_t = _kl_cat(ref_tl, cur_tl)
                kl_p = has_ptr * _kl_cat(ref_pl, cur_pl)
                _, hi = selection_range(o, at_ref, pt_ref)
                smask = o["select_mask"][rows, at_ref] & (hi > 0).unsqueeze(1) & ~o["select_force"]
                kl_s = _kl_bern(ref_sl, cur_sl, smask)
                kl = (kl_t + kl_p + kl_s).mean()
            else:
                w = torch.where(ch, a.changed_weight, 1.0)
                if has_ep_won:
                    won = data["ep_won"][idx].to(a.device, non_blocking=True)
                    w = w * torch.where(won, a.win_weight, 1.0)
                if a.swap_weight != 1.0:
                    w = w * torch.where((at == 14) & ch, a.swap_weight, 1.0)
                w = w / w.mean()

                _, _, _, logp, _, pv = agent.act(o, at, pt, se, return_pub_val=True)
                ce = -(w * logp).mean()
                has_ptr = o["ptr_mask"][rows, at].any(-1).float()
                with torch.no_grad():
                    _, _, ref_tl, ref_pl, ref_sl = ref_policy(*agent.pub(o), action_type=at, ptr=pt)
                with agent.amp:
                    _, _, cur_tl, cur_pl, cur_sl = policy(*agent.pub(o), action_type=at, ptr=pt)
                kl_t = _kl_cat(ref_tl, cur_tl)
                kl_p = has_ptr * _kl_cat(ref_pl, cur_pl)
                _, hi = selection_range(o, at, pt)
                smask = o["select_mask"][rows, at] & (hi > 0).unsqueeze(1) & ~o["select_force"]
                kl_s = _kl_bern(ref_sl, cur_sl, smask)
                kl = (kl_t + kl_p + kl_s).mean()
            vl = torch.tensor(0.0, device=a.device)
            if a.vf_coef > 0:
                if has_priv or not cfg.privileged_critic:
                    vl = vl + agent.value_loss(o, val_tgt)
                if pv is not None:
                    vl = vl + 0.5 * policy.pub_v.loss(pv, val_tgt)
            loss = ce + a.vf_coef * vl + a.kl_coef * kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            pol_params = [p for n, p in policy.named_parameters() if not n.startswith("pub_v.")]
            torch.nn.utils.clip_grad_norm_(pol_params, cfg.max_grad_norm)
            if policy.pub_v is not None:
                torch.nn.utils.clip_grad_norm_(policy.pub_v.parameters(), cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt.step()
            ce_sum += float(ce.detach())
            vl_sum += float(vl.detach())
            kl_sum += float(kl.detach())
            nb += 1
        print(json.dumps(dict(event="ex_iter", epoch=ep, ce=round(ce_sum / nb, 4), vl=round(vl_sum / nb, 4), kl=round(kl_sum / nb, 5))), flush=True)

    pool = list(ck.get("pool") or [])
    for pf in a.pool_files:
        pts = torch.load(pf, map_location="cpu", weights_only=False)
        pool.extend(pts)
        print(f"merged {len(pts)} restart-pool states from {pf} (total {len(pool)})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out_ck = {
        "policy": policy.state_dict(),
        "critic": critic.state_dict(),
        "opt": None,
        "state": ck.get("state", {"global_step": 0, "iteration": 0, "seconds": 0.0, "episodes": 0}),
        "pool": pool,
    }
    torch.save(out_ck, a.out)
    print(f"saved Expert Iteration checkpoint to {a.out}", flush=True)


if __name__ == "__main__":
    main()
