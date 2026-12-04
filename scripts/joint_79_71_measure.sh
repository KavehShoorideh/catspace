#!/bin/sh
# PLAN 79.71 PART F: the short measure of the joint plan and the plan tree (a real script file, a Pool over the cores inside). Usage: LCP_DATA=<data dir> scripts/joint_79_71_measure.sh --game chess --games 1000 --tag short [--jobs J] [--other-per-shard C]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
exec env PYTHONHASHSEED=0 PYTHONPATH="$ROOT" .venv/bin/python -m catspace.incubator.analyst.discovery.joint_79_71_measure run "$@"
