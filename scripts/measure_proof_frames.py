"""PLAN 79.112 (4): THE MEASURE OF THE CANDIDATE FRAMES MINED FROM PROOFS (SYSTEM_SPEC 11 block "Abstractions mined from proofs"; ledger row 113; the sleep side).

A measure and a driver, read by no decision. It runs, in this order and each under a timeout:
  1. `proof_tree_print` (the decision crate's example) on the two fixtures files the plan names, under the assembly `with_proof_number`, writing the trees of the end
     of the game under artifacts/experiments/proof_frames/ (never staged);
  2. `proof_frames_print` (the learn crate's example): the mining on the records the hash of the name keeps for mining and the rank on the records it holds out.
It prints every line the programs print (the numbers are theirs: `OBS` lines) and, once, how long each step took. No number is computed here, no model and no network are used.

    .venv/bin/python scripts/measure_proof_frames.py [--top 10] [--threads 3] [--skip-trees]
"""
import argparse
import os
import subprocess
import time

from catspace.io import paths

FIXTURES = ("ends_in_one_79_82.json", "ends_in_two_79_83.json")
ENGINE = os.path.join(paths.REPO_ROOT, "rust", "engine")


def run(cmd, timeout_s, env=None):
    """One command under a timeout; its output is printed as it came."""
    t0 = time.time()
    done = subprocess.run(cmd, cwd=ENGINE, env=env, capture_output=True, text=True, timeout=timeout_s)
    for line in done.stdout.splitlines():
        print(line)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        raise SystemExit(f"{cmd[0]} {cmd[1]} failed with {done.returncode}")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--skip-trees", action="store_true", help="read the trees already written")
    a = ap.parse_args()
    out = [paths.experiment("proof_frames", f"trees_{name.rsplit('_', 2)[0]}.txt") for name in FIXTURES]
    env = dict(os.environ, RAYON_NUM_THREADS=str(a.threads))
    base = ["cargo", "run", "--offline", "--release", "-j", "6"]
    spent = {}
    if not a.skip_trees:
        for name, dest in zip(FIXTURES, out):
            fixture = os.path.join(ENGINE, "decision", "tests", "fixtures", name)
            spent[name] = run(base + ["-p", "cs_decision", "--example", "proof_tree_print", "--", fixture, dest], 3000, env)
    spent["mining"] = run(base + ["-p", "cs_learn", "--example", "proof_frames_print", "--", *out, "--top", str(a.top)], 600, env)
    print("OBS 79.112 (4) seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in spent.items()))


if __name__ == "__main__":
    main()
