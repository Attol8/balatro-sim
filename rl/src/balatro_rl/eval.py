"""Evaluation on fixed held-out seed panels.

    cd rl && uv run python -m balatro_rl.eval --policy random --panel dev
    cd rl && uv run python -m balatro_rl.eval --policy greedy --panel dev
    cd rl && uv run python -m balatro_rl.eval --policy ../runs/x --panel dev --mode greedy

A panel is a deterministic list of seeds per (deck, stake), derived from its
name; training draws its seeds from the env's own RNG, so panels are held out.
Each seed is played once from a fresh run (no restarts). Reports the win rate
with a 95% Wilson interval, the ante histogram and decisions per game.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import time

import torch

from balatro_rl.vecenv import VecEnv, random_legal

SEED_CHARS = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
PANELS = {"smoke": 64, "dev": 512, "test": 4096}
PLAY, SELECT, NEXT_ROUND, PACK_SKIP = 0, 2, 7, 10


def panel(name: str, deck: str = "b_red", stake: str = "stake_white", n: int | None = None) -> list[str]:
    n = n or PANELS[name]
    out = []
    for i in range(n):
        h = hashlib.sha256(f"{name}/{deck}/{stake}/{i}".encode()).digest()
        out.append("".join(SEED_CHARS[b % len(SEED_CHARS)] for b in h[:8]))
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def greedy_candidate(t: dict):
    """Baseline: play the top-EV candidate, never discard, select every blind,
    buy nothing, skip packs."""
    type_mask, ptr_mask = t["type_mask"], t["ptr_mask"]
    n = len(type_mask)
    a_type = torch.full((n,), -1, dtype=torch.long)
    for a in (PLAY, SELECT, NEXT_ROUND, PACK_SKIP):
        a_type = torch.where((a_type < 0) & type_mask[:, a], a, a_type)
    first_legal = type_mask.float().argmax(1)
    a_type = torch.where(a_type < 0, first_legal, a_type)
    rows = ptr_mask[torch.arange(n), a_type]
    ptr = rows.float().argmax(1)  # first legal slot: candidates are sorted by EV
    sel = torch.zeros_like(t["select_force"]) if "select_force" in t else None
    return torch.stack([a_type, ptr], 1).int(), sel


def checkpoint_policy(run_dir: str, mode: str, device: str, ckpt: str = ""):
    from balatro_rl.train import Args

    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    a = Args(**{**cfg, "compile": False, "device": device})
    ck = torch.load(ckpt or os.path.join(run_dir, "ckpt.pt"), map_location=device, weights_only=False)
    return a, ck


def run_panel(policy_fn, seeds, env_config: dict, threads: int = 26, max_steps: int = 20000):
    import balatro_env

    cfg = dict(env_config, seeds=seeds, restart_frac=0.0)
    env = VecEnv(balatro_env.VecEnv, len(seeds), threads, 0, 0.99, json.dumps(cfg))
    env.reset()
    done = {}
    for _ in range(max_steps):
        actions, sel = policy_fn(env.t)
        env.step(actions, sel)
        for e in env.env.take_episodes():
            done.setdefault(e["env"], e)
        if len(done) == len(seeds):
            break
    unported = env.env.take_unported()
    return [done[i] for i in sorted(done)], unported


def summarize(eps, unported=None):
    n = len(eps)
    wins = sum(e["won"] for e in eps)
    hist = {}
    for e in eps:
        k = "won" if e["won"] else str(int(e["ante"]))
        hist[k] = hist.get(k, 0) + 1
    lo, hi = wilson(wins, n)
    scores = sorted(e.get("max_log10_score", 0.0) for e in eps)
    naneinf = sum(1 for e in eps if e.get("hit_naneinf"))
    out = dict(
        games=n, wins=wins, win_rate=round(wins / max(n, 1), 4), win_ci95=[round(lo, 4), round(hi, 4)],
        mean_ante=round(sum(e["ante"] for e in eps) / max(n, 1), 3),
        decisions_per_game=round(sum(e["decisions"] for e in eps) / max(n, 1), 1),
        ante_hist=dict(sorted(hist.items(), key=lambda kv: (kv[0] == "won", int(kv[0]) if kv[0] != "won" else 99))),
        # Endless runs: the ante each won game reached before it ended.
        won_ante_hist={str(k): v for k, v in sorted(Counter(int(e["ante"]) for e in eps if e["won"]).items())},
        unported=unported or {},
    )
    if scores and scores[-1] > 0.0:
        out["median_log10_score"] = round(scores[len(scores) // 2], 2)
        out["max_log10_score"] = round(scores[-1], 2)
        out["naneinf"] = naneinf
    return out


def make_policy(name: str, mode: str, device: str, ckpt: str = ""):
    """(policy_fn, env_config) for a baseline name or a run directory (its
    ckpt.pt, or ckpt). policy_fn.step is the checkpoint's training step."""
    base = {"deck": "b_red", "stake": "stake_white"}
    if name == "random":
        return (lambda t: random_legal(t)), base
    if name == "greedy":
        return greedy_candidate, base
    from balatro_rl.train import Agent, nets

    a, ck = checkpoint_policy(name, mode, device, ckpt)
    import balatro_env

    spec = dict(balatro_env.VecEnv.spec(a.env_config()))
    # Checkpoints from before an action type was added: keep their head size
    # and show them only the action types they know.
    n_act = ck["policy"]["type_head.weight"].shape[0]
    spec["n_action_types"] = n_act
    policy, critic = (m.to(device).eval() for m in nets(spec, a))
    policy.load_state_dict(ck["policy"], strict=False)
    critic.load_state_dict(ck["critic"])
    agent = Agent(policy, critic, a, True)
    keys = ("types", "feats", "type_mask", "ptr_mask", "select_mask", "select_force", "select_range", "ptr_select_range")
    per_type = ("type_mask", "ptr_mask", "select_mask", "select_range")

    @torch.inference_mode()
    def fn(t):
        o = {k: (t[k][:, :n_act] if k in per_type else t[k]).to(device) for k in keys}
        a_type, ptr, sel, _, _ = agent.act(o, greedy=mode == "greedy")
        return torch.stack([a_type, ptr], 1).int().cpu(), sel.cpu()

    cfg = json.loads(a.env_config())
    keep = ("deck", "stake", "n_tokens", "max_decisions", "budget", "max_rearranges", "endless", "max_ante", "skip_blind_reward")
    fn.step = ck.get("state", {}).get("global_step")
    return fn, {k: cfg[k] for k in keep if k in cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="greedy", help="random | greedy | a run directory")
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
    ap.add_argument("--panel", default="dev")
    ap.add_argument("--n", type=int, default=0, help="override the panel size")
    ap.add_argument("--threads", type=int, default=26)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="", help="a checkpoint file instead of the run's ckpt.pt")
    ap.add_argument("--decks", default="", help="all | comma-separated keys: a deck x stake panel")
    ap.add_argument("--stakes", default="stake_white,stake_black,stake_purple,stake_gold")
    ap.add_argument("--endless", action="store_true", help="evaluate in endless mode past Ante 8")
    ap.add_argument("--max_ante", type=float, default=0.0, help="override endless max_ante (e.g. 39)")
    ap.add_argument("--save_episodes", default="", help="optional JSON path to save per-seed episode outcomes")
    a = ap.parse_args()
    fn, env_cfg = make_policy(a.policy, a.mode, a.device, a.ckpt)
    if a.endless:
        env_cfg["endless"] = True
        env_cfg["max_ante"] = a.max_ante or 39.0
        env_cfg["max_decisions"] = max(env_cfg.get("max_decisions", 3000), 8000)
    elif a.max_ante > 0:
        env_cfg["max_ante"] = a.max_ante
    step = getattr(fn, "step", None)
    if a.decks:
        return mixed(a, fn, env_cfg, step)
    seeds = panel(a.panel, env_cfg["deck"], env_cfg["stake"], a.n or None)
    t0 = time.time()
    eps, unported = run_panel(fn, seeds, env_cfg, a.threads)
    if a.save_episodes:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_episodes)), exist_ok=True)
        with open(a.save_episodes, "w") as f:
            json.dump([dict(seed=sd, won=bool(e["won"]), ante=e["ante"], decisions=e["decisions"],
                            max_log10_score=e.get("max_log10_score", 0.0), hit_naneinf=bool(e.get("hit_naneinf")),
                            jokers=e.get("jokers", [])) for sd, e in zip(seeds, eps)], f, indent=1)
    res = dict(policy=a.policy, ckpt=a.ckpt, step=step, mode=a.mode, panel=a.panel, deck=env_cfg["deck"], stake=env_cfg["stake"],
               seconds=round(time.time() - t0, 1), **summarize(eps, unported))
    print(json.dumps(res))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


def mixed(a, fn, env_cfg, step=None):
    """Every deck x stake pair on its own held-out seeds (--n per pair, default
    32). Reports the mean win rate over pairs, per stake and per deck, and
    build variety: distinct Jokers held at the end of won games, and the share
    of wins whose build contains the most common Joker."""
    from balatro_rl.train import DECKS

    decks = DECKS if a.decks == "all" else a.decks.split(",")
    stakes = a.stakes.split(",")
    t0, pairs, wins_jokers = time.time(), {}, []
    for d in decks:
        for s in stakes:
            seeds = panel(a.panel, d, s, a.n or 32)
            eps, unported = run_panel(fn, seeds, dict(env_cfg, deck=d, stake=s), a.threads)
            r = summarize(eps, unported)
            pairs[f"{d}/{s}"] = dict(win_rate=r["win_rate"], mean_ante=r["mean_ante"], unported=r["unported"])
            if "max_log10_score" in r:
                pairs[f"{d}/{s}"]["median_log10_score"] = r["median_log10_score"]
                pairs[f"{d}/{s}"]["max_log10_score"] = r["max_log10_score"]
                pairs[f"{d}/{s}"]["naneinf"] = r["naneinf"]
            wins_jokers += [e["jokers"] for e in eps if e["won"]]
            extra = f"  log10 {r['median_log10_score']}/{r['max_log10_score']} (naneinf {r['naneinf']})" if "max_log10_score" in r else ""
            print(f"{d:<12} {s:<14} wins {r['win_rate']:.3f}  ante {r['mean_ante']:.2f}{extra}", flush=True)

    def mean(keys):
        return round(sum(pairs[k]["win_rate"] for k in keys) / max(len(keys), 1), 4)

    counts = Counter(j for js in wins_jokers for j in set(js))
    top = counts.most_common(1)[0] if counts else ("-", 0)
    res = dict(policy=a.policy, ckpt=a.ckpt, step=step, mode=a.mode, panel=a.panel, seeds_per_pair=a.n or 32, seconds=round(time.time() - t0, 1),
               mean_win_rate=mean(list(pairs)),
               by_stake={s: mean([k for k in pairs if k.endswith("/" + s)]) for s in stakes},
               by_deck={d: mean([k for k in pairs if k.startswith(d + "/")]) for d in decks},
               distinct_win_jokers=len(counts), top_win_joker=[top[0], round(top[1] / max(len(wins_jokers), 1), 3)],
               top10_win_jokers=counts.most_common(10), pairs=pairs)
    print(json.dumps(res))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
