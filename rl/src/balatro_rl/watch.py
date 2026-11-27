"""Play a few games with a run's latest checkpoint and print what it does.

uv run python -m balatro_rl.watch ../runs/m1-base [--games 4] [--log 1]
Prints one summary line per game, and a turn-by-turn log for the first --log games.
"""
import argparse
import json
from collections import Counter

import balatro_env
from balatro_rl.eval import make_policy, panel
from balatro_rl.vecenv import VecEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--log", type=int, default=1)
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fn, cfg = make_policy(a.run, a.mode, a.device)
    seeds = panel("dev")[: a.games]
    env = VecEnv(balatro_env.VecEnv, len(seeds), 2, 0, 0.99, json.dumps(dict(cfg, seeds=seeds, restart_frac=0.0)))
    env.reset()
    done, logs, stats = {}, {i: [] for i in range(len(seeds))}, {i: Counter() for i in range(len(seeds))}
    jokers = {i: [] for i in range(len(seeds))}
    while len(done) < len(seeds):
        before = {i: env.env.summary(i) for i in range(len(seeds)) if i not in done}
        acts, sel = fn(env.t)
        env.step(acts, sel)
        for i, s in before.items():
            for name, params in env.env.last_actions(i):
                stats[i][name] += 1
                if name in ("cash_out", "next_round", "rearrange") or (name == "select" and s["state"] != "BLIND_SELECT"):
                    continue
                p = json.loads(params) if params else {}
                if name in ("play", "discard"):
                    idx = p.get("cards", [])
                    what = " ".join(s["hand"][k] for k in idx if k < len(s["hand"]))
                    line = f"{name:<8} {what}"
                else:
                    line = f"{name:<8} {params}"
                logs[i].append(f"  a{s['ante']} ${s['dollars']:<3} {line}")
            jk = env.env.summary(i)["jokers"]
            if jk:
                jokers[i] = jk
        for e in env.env.take_episodes():
            done.setdefault(e["env"], e)
    for i in range(len(seeds)):
        e = done[i]
        if i < a.log:
            print(f"--- game {i} ({seeds[i]}) ---")
            print("\n".join(logs[i]))
        st = stats[i]
        print(f"game {i}: {'WON' if e['won'] else 'lost at ante ' + str(int(e['ante']))}, {e['decisions']} decisions | "
              f"plays {st['play']} discards {st['discard']} buys {st['buy']} sells {st['sell']} rerolls {st['reroll']} "
              f"skips {st['skip']} uses {st['use']} packs {st['pack']} | jokers at end: {', '.join(jokers[i]) or '-'}")


if __name__ == "__main__":
    main()
