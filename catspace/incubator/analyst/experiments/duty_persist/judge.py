"""Is a quiet move that leaves a duty a bad move? An outside engine judges a sample.

EXPERIMENT ONLY. Reads the sample of positions duties.py wrote (positions with at least one quiet breaking
move). For each it asks the outside engine, at a fixed depth, for the score of its best move, of one quiet
breaking move (chosen at random), and of one other quiet move of the same position (chosen at random: no check,
no taking, not a breaking move). The loss of a move is the best score less its score, in the engine's
hundredths of a pawn; a forced end of the game counts as LOSS_CAP. The other quiet move is the base rate: the
cut is only worth something if breaking moves lose more than quiet moves do anyway.

Usage: python -m catspace.incubator.analyst.experiments.duty_persist.judge --run duties_5000.json --depth 14
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from multiprocessing import Pool

import chess
import chess.engine

from catspace.io import paths

LOSS_CAP = 2000         # hundredths of a pawn; a forced end of the game is scored at this
CUTS = [50, 100, 300]   # invented thresholds for the table, hundredths of a pawn
ENGINE = None
DEPTH = 14


def start(depth: int) -> None:
    global ENGINE, DEPTH
    ENGINE = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish"), timeout=30)
    ENGINE.configure({"Threads": 1, "Hash": 32})
    DEPTH = depth


def score(board: chess.Board, move: chess.Move | None) -> int:
    info = ENGINE.analyse(board, chess.engine.Limit(depth=DEPTH, time=20), root_moves=[move] if move else None)
    return max(-LOSS_CAP, min(LOSS_CAP, info["score"].pov(board.turn).score(mate_score=LOSS_CAP)))


def one(job: tuple[int, dict]) -> dict | None:
    index, s = job
    rng = random.Random(index)
    board = chess.Board(s["fen"])
    breaking = {u for u, _ in s["quiet"]}
    uci, group = rng.choice(sorted(s["quiet"]))
    others = [m for m in board.legal_moves
              if m.uci() not in breaking and not board.is_capture(m) and not board.gives_check(m)]
    if not others:
        return None
    other = rng.choice(sorted(others, key=lambda m: m.uci()))
    try:
        best = score(board, None)
        a = score(board, chess.Move.from_uci(uci))
        b = score(board, other)
    except chess.engine.EngineError:
        return None
    return {"group": group, "best": best, "breaking": max(0, best - a), "other": max(0, best - b),
            "played_breaking": s["played"] in breaking}


def table(name: str, losses: list[int]) -> None:
    n = len(losses)
    if not n:
        return
    srt = sorted(losses)
    print(f"OBS {name} moves {n} median loss {srt[n // 2]} mean loss {sum(losses) / n:.0f} "
          + " ".join(f"share losing at least {c} {sum(1 for x in losses if x >= c) / n:.4f}" for c in CUTS)
          + f" share losing under 20 {sum(1 for x in losses if x < 20) / n:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="duties_5000.json")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="judge.json")
    args = ap.parse_args()
    with open(paths.experiment("duty_persist", args.run)) as fh:
        samples = json.load(fh)["samples"]
    if args.limit:
        samples = samples[:args.limit]
    print(f"OBS sampled positions {len(samples)} depth {args.depth} plies, loss in hundredths of a pawn", flush=True)
    t0 = time.time()
    rows = []
    with Pool(os.cpu_count(), initializer=start, initargs=(args.depth,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, list(enumerate(samples)), chunksize=4), 1):
            if r:
                rows.append(r)
            if i % 500 == 0 or i == len(samples):
                print(f"progress {i} of {len(samples)} seconds {time.time() - t0:.0f}", flush=True)
    print(f"OBS judged {len(rows)} seconds {time.time() - t0:.0f}")
    for group in ("mate", "material"):
        sub = [r for r in rows if r["group"] == group]
        table(f"duty {group} quiet breaking", [r["breaking"] for r in sub])
        table(f"duty {group} other quiet, same positions", [r["other"] for r in sub])
    # the position is balanced enough to matter: the best move is within 300 either way
    live = [r for r in rows if abs(r["best"]) <= 300]
    for group in ("mate", "material"):
        sub = [r for r in live if r["group"] == group]
        table(f"undecided positions, duty {group} quiet breaking", [r["breaking"] for r in sub])
        table(f"undecided positions, duty {group} other quiet", [r["other"] for r in sub])
    with open(paths.experiment("duty_persist", args.out), "w") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh)


if __name__ == "__main__":
    main()
