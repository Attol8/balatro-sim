# rl

Python 3.12 + uv via mise. PyTorch 2.15 from the official ROCm 7.14 index,
which ships native gfx1151 (Radeon 8060S) kernels: no `HSA_OVERRIDE_GFX_VERSION`.
Only the gfx1151 device package is installed (see `override-dependencies`).

    cd rl && mise install && uv sync
    uv run python -c "import torch; print(torch.cuda.get_device_name())"

ROCm shows up as `torch.cuda` / device `"cuda"`.

## Layout

- `../pyenv/`: the Balatro env (Rust, PyO3 over the engine), module `balatro_env`;
  interface in `docs/contracts/env-abi.md`. After changing it or the engine:
  `uv sync --reinstall-package balatro-env`.
- `toyenv/`: Rust toy env (env-abi v1). After changing it: `uv sync --reinstall-package toyenv`.
- `src/balatro_rl/net.py`: entity transformer policy (type, pointer, set) and critic
  with privileged tokens.
- `src/balatro_rl/dist.py`: the factored action distribution (constrained set as
  sequential Bernoullis, exact log-probs).
- `src/balatro_rl/vecenv.py`: buffers and torch views for any env implementing the contract.
- `src/balatro_rl/train.py`: experiment harness and PPO. One command per run:
  `uv run python -m balatro_rl.train ../experiments/configs/baseline.toml --run_dir ../runs/NAME`
  (overrides as `--field value`; rerun to resume from `ckpt.pt`).
- `src/balatro_rl/eval.py`: held-out seed panels, random and greedy baselines,
  checkpoints (`--policy ../runs/NAME`).
- `src/balatro_rl/live.py`: plays a checkpoint in the real game through the live
  mod with the engine in lockstep.

Experiments: `experiments/PLAN.md`. Throughput: `bench/RESULTS.md`.
