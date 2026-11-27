#!/usr/bin/env bash
# Reproduce all paper statistics, figures, unit tests, and checkpoint evaluations.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage: ./reproduce.sh [command]

Commands:
  stats                Recompute all Wilson CIs, exact McNemar p-values, and 4 SVG figures from paper/data/
  tests                Run Rust simulator + PyO3 zero-leakage & parity unit tests (24+ tests)
  download-checkpoints Download pretrained v1.0-paper checkpoints from GitHub Releases into checkpoints/
  eval-quick           Run fast untouched-test greedy & baseline checks using downloaded checkpoints (~1 min)
  eval-full            Re-run full untouched-test Gold Stake & Plasma Endless 2-ply search sweeps (~1.5 hrs GPU)
  all                  Run stats + tests
EOF
}

cmd="${1:-stats}"

case "$cmd" in
  stats)
    echo "==> Computing exact Wilson CIs, paired McNemar tests, and case studies..."
    python3 paper/build_stats.py
    echo "==> Regenerating all 4 vector SVG figures..."
    python3 paper/make_figs.py
    echo "==> Rebuilding self-contained HTML preview..."
    python3 paper/build_preview.py
    echo "Done! Outputs in paper/data/paper_stats_summary.json, paper/figs/, and paper/preview.html"
    ;;

  tests)
    echo "==> Running Rust engine unit & parity tests..."
    (cd engine && cargo test --release)
    echo "==> Running PyO3 VecEnv public-info & zero-leakage tests (24 tests)..."
    (cd pyenv && cargo test --release)
    echo "All Rust parity & zero-leakage tests passed!"
    ;;

  download-checkpoints)
    mkdir -p checkpoints
    BASE="https://github.com/Attol8/balatro-sim/releases/download/v1.0-paper"
    for f in m9-exit-g1.pt ppo-blue-gold.pt ppo-red-gold-v2.pt ppo-plasma-endless-180m.pt ppo-plasma-endless-120m.pt; do
      echo "==> Downloading $f..."
      curl -fL "$BASE/$f" -o "checkpoints/$f"
    done
    echo "Saved all 5 paper checkpoints to checkpoints/."
    ;;

  eval-quick)
    PY="${PYTHON:-python3}"
    mkdir -p repro_out
    echo "==> Zero-learning baselines (untouched test, n=128)..."
    "$PY" -m balatro_rl.eval --policy random --panel test --decks b_red,b_blue --stakes stake_white,stake_gold --seeds 128 --out repro_out/baselines.jsonl
    "$PY" -m balatro_rl.eval --policy greedy --panel test --decks b_red,b_blue --stakes stake_white,stake_gold --seeds 128 --out repro_out/baselines.jsonl
    echo "==> Greedy multi-stake eval for Red & Blue specialists (untouched test, n=128)..."
    "$PY" -m balatro_rl.eval --policy checkpoints/ppo-red-gold-v2.pt --panel test --decks b_red --stakes stake_white,stake_black,stake_purple,stake_orange,stake_gold --seeds 128 --out repro_out/red_greedy.jsonl
    "$PY" -m balatro_rl.eval --policy checkpoints/ppo-blue-gold.pt --panel test --decks b_blue --stakes stake_white,stake_black,stake_purple,stake_orange,stake_gold --seeds 128 --out repro_out/blue_greedy.jsonl
    echo "==> Plasma Endless greedy eval (untouched test, n=128)..."
    "$PY" -m balatro_rl.eval --policy checkpoints/ppo-plasma-endless-180m.pt --panel test --decks b_plasma --stakes stake_white --endless --max_ante 39 --seeds 128 --out repro_out/plasma_greedy.jsonl
    echo "Quick evaluation finished! Logs in repro_out/"
    ;;

  eval-full)
    PY="${PYTHON:-python3}"
    mkdir -p repro_out
    echo "==> Paired Red Gold Med 2-Ply Risk-Gated search (untouched test, n=64)..."
    "$PY" -m balatro_rl.search --policy checkpoints/ppo-red-gold-v2.pt --panel test --decks b_red --stakes stake_gold --seeds 64 --k 6 --m 8 --depth 25 --hand_k 4 --hand_m 6 --hand_depth 12 --shop_ply 2 --try_reroll --try_buy --try_swap --risk_gate --gate_m 4 --out repro_out/red_gold_med_rg.jsonl --save_episodes repro_out/red_gold_med_rg_eps.json
    echo "==> Paired Blue Gold Med 2-Ply Risk-Gated search (untouched test, n=64)..."
    "$PY" -m balatro_rl.search --policy checkpoints/ppo-blue-gold.pt --panel test --decks b_blue --stakes stake_gold --seeds 64 --k 6 --m 8 --depth 25 --hand_k 4 --hand_m 6 --hand_depth 12 --shop_ply 2 --try_reroll --try_buy --try_swap --risk_gate --gate_m 4 --out repro_out/blue_gold_med_rg.jsonl --save_episodes repro_out/blue_gold_med_rg_eps.json
    echo "==> Paired Plasma Endless 2-Ply search (untouched test, n=64)..."
    "$PY" -m balatro_rl.search --policy checkpoints/ppo-plasma-endless-180m.pt --panel test --decks b_plasma --stakes stake_white --endless --max_ante 39 --seeds 64 --k 6 --m 8 --depth 25 --hand_k 4 --hand_m 6 --hand_depth 14 --shop_ply 2 --try_reroll --try_buy --try_swap --out repro_out/plasma_endless_search.jsonl --save_episodes repro_out/plasma_endless_search_eps.json
    echo "Full test-panel search reproduction complete! Logs in repro_out/"
    ;;

  all)
    "$0" stats
    "$0" tests
    ;;

  *)
    usage
    exit 1
    ;;
esac
