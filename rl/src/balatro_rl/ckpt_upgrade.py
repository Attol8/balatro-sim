"""Copy a run to a new run directory with the action head widened for action
types the env gained since (new rows start near zero, so the policy keeps its
behaviour until it learns them). The optimizer state is dropped.

    cd rl && uv run python -m balatro_rl.ckpt_upgrade ../runs/old ../runs/new [--set key=value ...]
"""

import argparse
import json
import os

import balatro_env
import torch

from balatro_rl.train import Args


def upgrade(src: str, dst: str, overrides: dict):
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    cfg.update(overrides)
    cfg["run_dir"] = dst
    a = Args(**cfg)
    spec = balatro_env.VecEnv.spec(a.env_config())
    ck = torch.load(os.path.join(src, "ckpt.pt"), map_location="cpu", weights_only=False)
    pol = ck["policy"]
    old, new = pol["type_head.weight"].shape[0], spec["n_action_types"]
    assert new >= old, (old, new)
    if new > old:
        d = pol["type_head.weight"].shape[1]
        pol["type_head.weight"] = torch.cat([pol["type_head.weight"], torch.zeros(new - old, d)])
        pol["type_head.bias"] = torch.cat([pol["type_head.bias"], torch.full((new - old,), pol["type_head.bias"].min().item())])
        pol["type_emb.weight"] = torch.cat([pol["type_emb.weight"], torch.randn(new - old, d) * 0.02])
    os.makedirs(dst, exist_ok=True)
    state = dict(ck["state"], upgraded_from=src)
    torch.save({"policy": pol, "critic": ck["critic"], "opt": None, "state": state, "pool": ck.get("pool", [])},
               os.path.join(dst, "ckpt.pt"))
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return old, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (JSON values)")
    a = ap.parse_args()
    overrides = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
    old, new = upgrade(a.src, a.dst, overrides)
    print(json.dumps(dict(src=a.src, dst=a.dst, action_types=[old, new], overrides=overrides)))


if __name__ == "__main__":
    main()
