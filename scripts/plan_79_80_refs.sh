#!/bin/sh
# PLAN 79.80 steps 1 and 6: the three reference commands; the output folder name is the first argument (before | after), under artifacts/experiments/plan_79_80 (untracked).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/experiments/plan_79_80/$1"
mkdir -p "$OUT"
cd "$ROOT/rust/engine" || exit 1
BIN=./target/release/examples
for name in two_strongest_lone_leader lone_leader_two_strong leader_with_a_spare_unit; do
  fen=$(grep "^$name	" tactics/tests/fixtures/subgoal_positions_79_71.txt | cut -f2)
  timeout 600 $BIN/subgoal_print analyse "$fen" 3 > "$OUT/analyse_$name.txt" 2>&1
done
timeout 900 $BIN/subgoal_drive_print drive "7K/8/8/3k4/8/8/8/R7 w - - 0 1" 3 --moves 4 --seconds 0.05 > "$OUT/drive_corner.txt" 2>&1
timeout 600 $BIN/picture_print "7K/8/8/3k4/8/8/8/R7 w - - 0 1" 3 --after a1a4 > "$OUT/picture.txt" 2>&1
