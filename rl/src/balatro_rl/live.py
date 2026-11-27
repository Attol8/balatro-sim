"""Play a checkpoint (or a baseline) in the real game through the live mod,
with the engine in lockstep.

    live/install.sh && live/launch.sh          # start the game (see live/SETUP.md)
    cd rl && uv run python -m balatro_rl.live --policy ../runs/x --seeds 3

For each seed the engine env and the real game start the same run. Every
engine action (the policy's and the env's automatic ones) is sent to the game,
and after each decision the game's public state must match the engine's: state,
ante, money, chips, hands and discards left, hand cards (face-down ones are
skipped) and Jokers. Any divergence stops that game. Wins are the engine env's
(the Ante 8 boss actually cleared), never the game's G.GAME.won, which is also
set when that boss is lost.
"""

import argparse
import json
import socket
import time

import balatro_env

from balatro_rl.eval import make_policy, panel, summarize
from balatro_rl.vecenv import VecEnv

VIEWS = {"run": False, "public": True, "hidden": False}


class Live:
    def __init__(self, port: int, timeout: float = 600, wait: float = 180):
        deadline = time.time() + wait
        while True:
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(1)
        self.f = self.s.makefile("rw", encoding="utf-8", newline="\n")
        self.ready = json.loads(self.f.readline())
        assert self.ready.get("ready"), self.ready

    def call(self, **req):
        self.f.write(json.dumps(req) + "\n")
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise RuntimeError("live game closed the connection")
        return json.loads(line)


def live_view(st: dict) -> dict:
    p = st["public"]
    hand = [c.get("card") if c.get("facing") != "back" else None for c in p["areas"]["hand"]["cards"]]
    return dict(state=st["state"], ante=st["ante"], money=p["money"], chips=p["round_chips"],
                hands_left=p["hands_left"], discards_left=p["discards_left"], hand=hand,
                jokers=[c["key"] for c in p["areas"]["jokers"]["cards"]])


def engine_view(s: dict) -> dict:
    return dict(state=s["state"], ante=s["ante"], money=s["dollars"], chips=s["chips"],
                hands_left=s["hands_left"], discards_left=s["discards_left"], hand=s["hand"], jokers=s["jokers"])


def diff(eng: dict, live: dict):
    for k in eng:
        a, b = eng[k], live[k]
        if k == "hand":
            if len(a) != len(b) or any(y is not None and x != y for x, y in zip(a, b)):
                return k, a, b
        elif a != b:
            return k, a, b
    return None


def play(policy_fn, env_cfg: dict, seed: str, live: Live, max_decisions: int = 5000, prefer_ordered: bool = False):
    cfg = dict(env_cfg, seeds=[seed], restart_frac=0.0)
    env = VecEnv(balatro_env.VecEnv, 1, 1, 0, 0.99, json.dumps(cfg))
    env.reset()
    r = live.call(cmd="new_run", seed=seed, deck=env_cfg["deck"], stake=env_cfg["stake"], **VIEWS)
    if not r.get("ok"):
        return dict(seed=seed, error=r)
    sent = 0
    counts = {}

    def send(actions):
        """Send a decision's engine actions; compare once all have been applied
        (the engine only exposes the state after the whole batch)."""
        nonlocal sent
        r = None
        for name, params in actions:
            r = live.call(cmd="step", action=name, params=json.loads(params), **VIEWS)
            sent += 1
            kind = name if name != "rearrange" else "rearrange_" + next(iter(json.loads(params)))
            counts[kind] = counts.get(kind, 0) + 1
            if not r.get("ok"):
                return dict(error=r, action=[name, params])
        if r is not None and not done:
            d = diff(engine_view(env.env.summary(0)), live_view(r["state"]))
            if d:
                return dict(mismatch=d, action=list(actions[-1]))
        return None

    done = False
    bad = send(env.env.history(0))  # the env's automatic opening moves
    decisions = 0
    while not bad and decisions < max_decisions:
        actions, sel = policy_fn(env.t)
        ordered = env.env.ordered_candidates(0) if prefer_ordered else []
        if ordered and bool(env.t["type_mask"][0, 0]):
            actions = actions.clone()
            actions[0, 0], actions[0, 1] = 0, ordered[0]  # test hook: play a candidate with a card order
        env.step(actions, sel)
        decisions += 1
        done = bool(env.t["terminals"][0] or env.t["truncations"][0])
        bad = send(env.env.last_actions(0))
        if done:
            break
    if bad:
        return dict(seed=seed, decisions=decisions, actions_sent=sent, actions=counts, **bad)
    eps = env.env.take_episodes()
    e = eps[0] if eps else {}
    final = live.call(cmd="state", **VIEWS)["state"]
    return dict(seed=seed, decisions=decisions, actions_sent=sent, ante=e.get("ante"), won=e.get("won"),
                live_state=final["state"], live_ante=final["ante"], actions=counts, ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="greedy", help="random | greedy | a run directory")
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", default="", help="play one specific seed string instead of a panel")
    ap.add_argument("--deck", default="", help="override checkpoint deck (e.g. b_plasma)")
    ap.add_argument("--stake", default="", help="override checkpoint stake (e.g. stake_white)")
    ap.add_argument("--endless", action="store_true", help="continue past Ante 8 into Endless mode")
    ap.add_argument("--max_ante", type=float, default=39.0)
    ap.add_argument("--panel", default="live")
    ap.add_argument("--port", type=int, default=12347)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefer-ordered", action="store_true",
                    help="test hook: play any candidate that carries a card order")
    a = ap.parse_args()
    fn, env_cfg = make_policy(a.policy, a.mode, a.device)
    if a.deck:
        env_cfg["deck"] = a.deck
    if a.stake:
        env_cfg["stake"] = a.stake
    if a.endless:
        env_cfg["endless"] = True
        env_cfg["max_ante"] = a.max_ante
        env_cfg["max_decisions"] = max(env_cfg.get("max_decisions", 3000), 8000)
    live = Live(a.port)
    results = []
    seed_list = [a.seed] if a.seed else panel(a.panel, env_cfg["deck"], env_cfg["stake"], a.seeds)
    for seed in seed_list:
        res = play(fn, env_cfg, seed, live, max_decisions=env_cfg.get("max_decisions", 5000), prefer_ordered=a.prefer_ordered)
        results.append(res)
        print(json.dumps(res), flush=True)
    ok = [r for r in results if r.get("ok")]
    summary = summarize([dict(won=bool(r["won"]), ante=r["ante"], decisions=r["decisions"]) for r in ok])
    print(json.dumps(dict(summary, seeds=len(results), in_lockstep=len(ok))))


if __name__ == "__main__":
    main()
