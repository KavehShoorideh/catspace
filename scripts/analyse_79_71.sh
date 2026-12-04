#!/bin/sh
# PLAN 79.71 E: the analysis of the two acceptance positions, written under artifacts/experiments/joint_79_71/prints (the folder catspace.io.paths gives; never staged).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/experiments/joint_79_71/prints"
mkdir -p "$OUT"
cd "$ROOT/rust/engine" || exit 1
cargo build --offline --release -p cs_tactics --example subgoal_print || exit 1
for name in two_strongest_lone_leader lone_leader_two_strong leader_with_a_spare_unit; do
  ./target/release/examples/subgoal_print analyse tactics/tests/fixtures/subgoal_positions_79_71.txt "$name" 3 > "$OUT/$name.txt" 2>&1
done
