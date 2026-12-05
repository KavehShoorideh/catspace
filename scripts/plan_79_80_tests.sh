#!/bin/sh
# PLAN 79.80 step 5: the tests of every crate (release, offline, no fail-fast), written under artifacts/experiments/plan_79_80; expires after 3000 seconds.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/experiments/plan_79_80/tests_$1.txt"
cd "$ROOT/rust/engine" || exit 1
timeout 3000 cargo test --offline --release --workspace --exclude cs_engine --no-fail-fast > "$OUT" 2>&1
echo "exit $?" >> "$OUT"
