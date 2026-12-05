#!/bin/sh
# PLAN 79.80: build the three print drivers (release, offline); the output name is the first argument.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/experiments/plan_79_80"
mkdir -p "$OUT"
cd "$ROOT/rust/engine" || exit 1
timeout 1700 cargo build --offline --release -p cs_tactics --example subgoal_print -p cs_decision --example subgoal_drive_print --example picture_print > "$OUT/$1" 2>&1
echo "exit $?" >> "$OUT/$1"
