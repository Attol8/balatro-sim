# Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/balatro-sim-paper.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Checkpoints](https://img.shields.io/badge/Release-v1.0--paper%20Checkpoints-0f766e.svg)](https://github.com/Attol8/balatro-sim/releases/tag/v1.0-paper)

Official reproducible research repository for **"Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling"** (*Jacopo Attolini, 2026*).

<p align="center">
  <img src="paper/figs/fig1_arch.svg" alt="Balatro-Sim method overview: asymmetric actor-critic training and risk-gated 2-ply information-set search" width="96%"/>
</p>

## Highlights & Key Results (Untouched `test` Panels)

- **Bit-exact Rust simulator (`engine/` + `pyenv/`):** Reimplements Balatro v1.0.1o mechanics (~8.5k–10.3k decisions/s end-to-end across 2,048 vectorized environments), reproducing LuaJIT `powi` scaling through Ante 39 (`NaN`). Verified by **24/24** parity & zero-leakage unit tests plus **367/367 live actions at 0 divergences** through Ante 12 Endless mode (`3.55e8`) on the unmodified Steam client.
- **Forensic diagnosis & controlled failure-mode ablations:** Compact `0.54M`-parameter generalist reaches **`90.8%`** White Stake across all 15 decks (`1,920` games), while exposing a `4.5×` Rental-economy cliff on Gold Stake (`77%` of greedy losses die in Antes 1–5 hoarding `$20.3` with `0.00%` `SWAP` usage). Isolates five reproducible RL & search pitfalls including the *survival-shaping trap* and *synthetic curriculum win dilution*.
- **Track A — Gold Stake Test-Time Search (`n=128` pooled untouched `test`):** Risk-gated 2-ply information-set search nearly doubles pooled Gold Stake win rate (**`9.38% → 17.19%`**, exact two-sided McNemar **$p = 0.0213$**; Blue Gold **`12.50% → 21.88%`**, Red Gold **`6.25% → 12.50%`**), outperforming un-gated deep search (`14.84%`) at **`2.13×` lower compute** (`7.7s` vs. `16.4s`/game) from models trained in just `16M–96M` steps on a single consumer GPU.
- **Track B — Endless Mode High-Score Scaling (`n=64` paired untouched `test`):** Using an 89-bin HL-Gauss distributional critic on Plasma Deck, 2-ply search lifts Ante-8 win rate (**`71.9% → 89.1%`**, **$p = 0.0127$**), boosts Ante 12+ runs **`3.6×`** (`7 → 25/64`, **$p = 4\times 10^{-5}$**), multiplies median hand score **`15.5×`**, and assembles `Blueprint` copier engines in **4/4 Ante-13 runs** (peaking at **`1.34e9`** on `test` and **`6.03e10`** greedy on `dev`).

| Benchmark (Untouched `test`) | Greedy Baseline | Best 2-Ply Search | Exact Paired Test / Gain |
| :--- | :---: | :---: | :--- |
| `random` / `greedy-EV` baselines (`n=128`) | `0.0%` (Ante `1.00–1.54`) | — | Confirms shop bottleneck |
| Red Deck Gold Stake (`n=64`) | `6.25%` (`0.03s/g`) | **`12.50%`** (`6.94s/g`, Med RG) | `2.0×` win rate; `17 → 28` win Jokers |
| Blue Deck Gold Stake (`n=64`) | `12.50%` (`0.04s/g`) | **`21.88%`** (`8.50s/g`, Med RG) | `1.75×` (`8` vs `2`); Deep T3 Ante `5.94` (`+1.05`) |
| **Pooled Gold Stake (`n=128`)** | `9.38%` `[5.4, 15.7]` | **`17.19%`** `[11.6, 24.7]` | **McNemar $p = 0.0213$** (`13` vs `3`), **`2.13×` faster** than Full Deep |
| **Plasma Endless (`n=64`, paired)** | `71.9%` Ante-8 (`7` Ante 12+) | **`89.1%`** Ante-8 (**`25`** Ante 12+) | **Ante-8 $p = 0.0127$**; **Ante 12+ $p = 4\times 10^{-5}$**; **`15.5×` med score** |

---

## Repository Layout

```text
.
├── engine/                 # Bit-exact Rust Balatro v1.0.1o simulator + parity unit tests
├── pyenv/                  # Zero-copy PyO3 VecEnv bindings + 24 public-info/parity tests
├── rl/                     # PyTorch entity transformer, asymmetric critic, HL-Gauss, PPO, ExIt, 2-ply CRN search
├── experiments/configs/    # Versioned TOML training configs for all paper specialists & generalists
├── live/                   # Optional Lovely TCP lockstep verifier for unmodified Steam Balatro
├── paper/                  # Complete LaTeX source (main.tex), references.bib, vector figs, raw test JSONL data, PDF
├── reproduce.sh            # One-command reproduction script for stats, figures, tests, and checkpoint evals
└── LICENSE                 # MIT License + clean-room notice
```

---

## Quick Start & Installation

### Prerequisites
- **Rust** (`rustup` / `cargo` stable, edition 2021)
- **Python 3.11 or 3.12** (with [`uv`](https://docs.astral.sh/uv/) or `pip` + `maturin`)
- **PyTorch 2.4+** (CUDA, CPU, or AMD ROCm)

### 1. Build the Rust Simulator & Install `balatro-rl`

**Option A — Using `uv` (recommended, Linux/macOS CPU or CUDA):**
```bash
git clone https://github.com/Attol8/balatro-sim.git
cd balatro-sim/rl
uv sync
```

**Option B — Using `pip` + `maturin` (custom PyTorch CUDA/ROCm environments):**
```bash
pip install maturin numpy torch
(cd pyenv && maturin develop --release)
pip install --no-deps -e rl/
```

---

## Reproducing Paper Results

### 1. Recompute All Statistics, Exact McNemar Tests, and Figures (< 5 seconds, Python stdlib only)
Every untouched `test` panel JSONL/JSON log reported in the paper is archived under `paper/data/`. Regenerate `paper/data/paper_stats_summary.json`, all four vector SVG figures (`paper/figs/*.svg`), and `paper/preview.html`:
```bash
./reproduce.sh stats
```

### 2. Run Parity & Zero-Leakage Unit Tests (24+ tests)
Verify simulator mechanics, LuaJIT `powi` Ante 1–39 scaling, action legality, and strict hidden-state isolation (`policy_view_has_no_hidden_information`):
```bash
./reproduce.sh tests
# Optional Python HL-Gauss distribution tests:
(cd rl && pytest tests/)
```

### 3. Download Pretrained Checkpoints & Re-Run Untouched `test` Evaluations
All five trained checkpoints from the paper are hosted in the [`v1.0-paper` GitHub Release](https://github.com/Attol8/balatro-sim/releases/tag/v1.0-paper) (`~116 MB` total):
```bash
# Download m9-exit-g1.pt, ppo-blue-gold.pt, ppo-red-gold-v2.pt, ppo-plasma-endless-{120m,180m}.pt
./reproduce.sh download-checkpoints

# Fast greedy & zero-learning baseline reproduction on untouched test panels (~1 min):
./reproduce.sh eval-quick

# Full paired 2-ply Risk-Gated Gold Stake & Plasma Endless search sweeps (~1.5 hrs on 1 GPU):
./reproduce.sh eval-full
```

Or run any single experiment directly, e.g., paired Blue Deck Gold Stake Med 2-Ply Risk-Gated Search (`21.88%`, `n=64` untouched `test`):
```bash
python3 -m balatro_rl.search \
  --policy checkpoints/ppo-blue-gold.pt \
  --panel test --decks b_blue --stakes stake_gold --seeds 64 \
  --k 6 --m 8 --depth 25 \
  --hand_k 4 --hand_m 6 --hand_depth 12 \
  --shop_ply 2 --try_reroll --try_buy --try_swap \
  --risk_gate --gate_m 4
```

### 4. Train Specialists From Scratch
Exact hyperparameters live in `experiments/configs/`:

- **Track A — Red Deck Gold Stake Real-Run Ladder (`red_gold_v2.toml`, ~3h on 1 consumer GPU, `95.9M` steps):**
  ```bash
  python3 -m balatro_rl.train \
    --config experiments/configs/red_gold_v2.toml \
    --init checkpoints/m9-exit-g1.pt \
    --run_dir runs/ppo-red-gold-v2
  ```
- **Track B — Plasma Endless 89-Bin HL-Gauss Specialist (`plasma_endless_specialist.toml`, ~3h on 1× L4 24GB GPU, `52.4M` steps):**
  ```bash
  python3 -m balatro_rl.train \
    --config experiments/configs/plasma_endless_specialist.toml \
    --init checkpoints/m9-exit-g1.pt \
    --run_dir runs/ppo-plasma-endless
  ```

### 5. Optional: Live Steam Client Zero-Divergence Verification
If you own a licensed copy of Balatro v1.0.1o on Steam, see [`live/SETUP.md`](live/SETUP.md) to install the isolated Lovely TCP bridge and verify lockstep parity:
```bash
BALATRO_SIM_GAMESPEED=4 ./live/launch.sh
python3 -m balatro_rl.live \
  --policy checkpoints/m9-exit-g1.pt \
  --deck b_plasma --stake stake_white --seed R972MZ7Y \
  --endless --max_ante 39 --device cpu
```

### 6. Compile the LaTeX Paper
```bash
cd paper
# All 4 figures are pre-exported as vector PDFs in paper/figs/fig{1..4}.pdf
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
Toggle `\anonymousfalse` / `\anonymoustrue` on line 17 of `paper/main.tex` to switch between the named arXiv preprint and double-blind TMLR submission.

---

## Citation

If you use **Balatro-Sim**, our evaluation panels, or our findings in your research, please cite:

```bibtex
@misc{attolini2026balatrosim,
  title        = {Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling},
  author       = {Attolini, Jacopo},
  year         = {2026},
  howpublished = {\url{https://github.com/Attol8/balatro-sim}}
}
```

## Clean-Room & Legal Notice

*Balatro* is a trademark of LocalThunk / Playstack. This repository is a clean-room academic research benchmark and **contains zero copyrighted game art, audio, text, binaries, or proprietary game files**.
