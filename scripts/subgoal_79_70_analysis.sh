#!/bin/sh
# PLAN 79.70: print the whole analysis of each fixture position (rust/engine/tactics/tests/fixtures/subgoal_positions_79_70.txt) into artifacts/experiments/subgoal_79_70/analysis/<name>.txt
# Usage: scripts/subgoal_79_70_analysis.sh [k] [max means printed a goal]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
K=${1:-3}
MAX=${2:-5}
OUT="$ROOT/artifacts/experiments/subgoal_79_70/analysis"
mkdir -p "$OUT"
cd "$ROOT/rust/engine"
for n in $(cut -f1 tactics/tests/fixtures/subgoal_positions_79_70.txt); do
  cargo run --release --offline -p cs_tactics --example subgoal_print -- analysis tactics/tests/fixtures/subgoal_positions_79_70.txt "$n" "$K" --max "$MAX" 2>&1 | sed -n '/^POSITION/,$p' > "$OUT/$n.txt"
  echo "$n: $(wc -l < "$OUT/$n.txt") lines"
done
