"""Step 1 of the outside-engine pruning experiment: measure the headroom.

EXPERIMENT ONLY (docs/IDEAS.md, "When to stop reading replies"). The outside engine is used offline as a
reference; nothing in the engine reads this.

Runs the hooked build (see apply_headroom_hook.py) at a fixed depth on one thread per position, one process
per core, and prints as OBS lines how many of the positions it opened sit under moves a fact could in
principle have cut.

Usage:
  python headroom.py --engine <hooked binary> [--depth 20] [--limit N] [--suites WAC,STS] [--sts-step 5]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import chess

from catspace.io import paths

KEYS = ["nodes", "before_cut", "lost1", "lost2", "either", "k0", "k1", "k2", "k3", "n0", "n1", "n2", "n3", "own0", "own1"]
PER_POSITION_SECONDS = 180


def load_suite(name: str, step: int) -> list[tuple[str, str]]:
    out = []
    lines = [ln for ln in (Path(paths.assets_dir()) / "suites" / f"{name}.epd").read_text().splitlines() if ln.strip()]
    for i, line in enumerate(lines[::step]):
        board = chess.Board()
        board.set_epd(line)
        out.append((f"{name}:{i * step}", board.fen()))
    return out


def run_one(job: tuple[str, str, str, int, str, int]) -> dict:
    engine, tag, fen, depth, log_dir, floor = job
    t0 = time.time()
    env = dict(os.environ)
    if log_dir:
        env["HR_LOG"] = str(Path(log_dir) / (tag.replace(":", "_") + ".log"))
        env["HR_FLOOR"] = str(floor)
    proc = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    killer = threading.Timer(PER_POSITION_SECONDS, proc.kill)
    killer.start()
    row: dict = {"tag": tag, "fen": fen}
    try:
        proc.stdin.write(f"setoption name Threads value 1\nsetoption name Hash value 64\nposition fen {fen}\ngo depth {depth}\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("info string HR "):
                parts = line.split()[3:]
                row.update({parts[i]: int(parts[i + 1]) for i in range(0, len(parts), 2)})
            elif line.startswith("bestmove"):
                row["bestmove"] = line.split()[1]
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    except Exception as exc:  # a killed or broken process: the row says so
        row["error"] = repr(exc)
    finally:
        killer.cancel()
        if proc.poll() is None:
            proc.kill()
    row["seconds"] = round(time.time() - t0, 2)
    return row


def pct(a: float, b: float) -> float:
    return 100.0 * a / b if b else 0.0


def report(name: str, rows: list[dict]) -> dict:
    good = [r for r in rows if "nodes" in r and "bestmove" in r]
    tot = {k: sum(r[k] for r in good) for k in KEYS}
    n = tot["nodes"]
    print(f"OBS {name} positions_run {len(rows)} positions_counted {len(good)}")
    print(f"OBS {name} opened_total {n} positions")
    for key, words in [
        ("before_cut", "under moves tried before the move that cut"),
        ("lost1", "under failed moves at least 208 units below standing"),
        ("lost2", "under failed moves at least 781 units below standing"),
        ("either", "before_cut or lost1"),
    ]:
        shares = [pct(r[key], r["nodes"]) for r in good]
        print(f"OBS {name} {key} {tot[key]} positions = {pct(tot[key], n):.1f} percent of opened "
              f"(median per test position {statistics.median(shares):.1f} percent) [{words}]")
    seen = tot["k1"] + tot["k3"]
    unseen = tot["k0"] + tot["k2"]
    print(f"OBS {name} lost1_exchange_count_says_losing {seen} positions = {pct(seen, n):.1f} percent of opened")
    print(f"OBS {name} lost1_exchange_count_says_fine {unseen} positions = {pct(unseen, n):.1f} percent of opened")
    for k, words in [("k0", "capture, count fine"), ("k1", "capture, count losing"),
                     ("k2", "quiet, count fine"), ("k3", "quiet, count losing")]:
        moves = tot["n" + k[1]]
        print(f"OBS {name} lost1_{k} {tot[k]} positions = {pct(tot[k], n):.1f} percent of opened, "
              f"{moves} moves, {tot[k] / moves if moves else 0:.1f} positions per move [{words}]")
    own = tot["own0"] + tot["own1"]
    shares = [pct(r["own0"] + r["own1"], r["nodes"]) for r in good]
    print(f"OBS {name} own_loss {own} positions = {pct(own, n):.1f} percent of opened "
          f"(median per test position {statistics.median(shares):.1f} percent) "
          f"[lost1 only at places where some move holds]")
    print(f"OBS {name} own_loss_exchange_count_says_fine {tot['own0']} positions = {pct(tot['own0'], n):.1f} percent of opened")
    print(f"OBS {name} own_loss_exchange_count_says_losing {tot['own1']} positions = {pct(tot['own1'], n):.1f} percent of opened")
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--suites", default="WAC,STS")
    ap.add_argument("--sts-step", type=int, default=5)
    ap.add_argument("--out", default="headroom.json")
    ap.add_argument("--log-name", default="", help="write the move log under artifacts/experiments/sf_prune_headroom/<name>/")
    ap.add_argument("--floor", type=int, default=1000, help="least positions under a move for it to be logged")
    args = ap.parse_args()

    t0 = time.time()
    by_suite: dict[str, list[tuple[str, str]]] = {}
    for name in args.suites.split(","):
        items = load_suite(name, args.sts_step if name == "STS" else 1)
        by_suite[name] = items[: args.limit] if args.limit else items
    log_dir = ""
    if args.log_name:
        log_dir = str(Path(paths.experiment("sf_prune_headroom", args.log_name, "x")).parent)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        print(f"OBS log floor {args.floor} positions under a move, directory {log_dir}")
    jobs = [(args.engine, tag, fen, args.depth, log_dir, args.floor) for items in by_suite.values() for tag, fen in items]
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    print(f"OBS run depth {args.depth} plies, threads 1, hash 64 MB, {len(jobs)} test positions, "
          f"{time.time() - t0:.1f} seconds wall")
    errors = [r for r in rows if "error" in r or "nodes" not in r]
    print(f"OBS run rows_with_error {len(errors)}")
    totals = {}
    for name in by_suite:
        totals[name] = report(name, [r for r in rows if r["tag"].startswith(name + ":")])
    totals["ALL"] = report("ALL", rows)
    out = paths.experiment("sf_prune_headroom", args.out)
    Path(out).write_text(json.dumps({"args": vars(args), "totals": totals, "rows": rows}, indent=1))
    print(f"OBS wrote {out}")


if __name__ == "__main__":
    main()
