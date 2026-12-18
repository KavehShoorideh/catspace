"""THE POSITIONS A MACRO STATE IS LEARNED FROM (branch `macro-states`, 2026-12-18; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS").

INTERFACE (written before the body).
  `main`       `python -m catspace.incubator.analyst.experiments.macro_states.corpus [games]`: reads human games (the pool named in `limits.py`), takes a
               few positions from each, and writes one file (`paths.experiment("macro_states", "corpus.npz")`) with, for each position: its facts
               (`facts.py`), the facts `FUTURE_PLIES` on in the same game, THE TWO TARGETS side by side (Kaveh 2026-12-18: "do it both side by side"):
               the result of the game for the mover (1, 0.5, 0) and the outside program's expected score for the mover; and the game's number in this
               file (the unit that is held out). OBS lines.
  `load()`     the file as a dict of arrays. Called by `cells.py`.
No player's name or id is read. It decides no move. Every worker has a time limit.
"""
from __future__ import annotations

import os
import random
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np
import pyarrow.parquet as pq

from catspace.incubator.analyst.experiments.macro_states import limits as L
from catspace.incubator.analyst.experiments.macro_states.facts import KEYS, facts
from catspace.io import paths

_ENGINE = None
FILE = ("macro_states", "corpus.npz")


def _start() -> None:
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(L.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 16})


def _one_game(job):
    number, result, moves = job
    rng = random.Random(L.SEED + number)
    moves = moves.split()
    last = len(moves) - 1   # a position is taken only where a move was still played from it
    if last < L.FIRST_PLY:
        return []
    plies = set(rng.sample(range(L.FIRST_PLY, last + 1), min(L.POSITIONS_A_GAME, last + 1 - L.FIRST_PLY)))
    want = plies | {p + L.FUTURE_PLIES for p in plies}
    b = chess.Board()
    read, expected = {}, {}
    for ply in range(len(moves) + 1):
        if ply in want:
            read[ply] = None if b.is_game_over() else facts(b)
        if ply in plies and read[ply] is not None:
            info = _ENGINE.analyse(b, chess.engine.Limit(depth=L.OUTSIDE_DEPTH))
            expected[ply] = info["score"].pov(b.turn).wdl(model="sf").expectation()
        if ply < len(moves):
            b.push(chess.Move.from_uci(moves[ply]))
    rows = []
    for ply in sorted(plies):
        if read[ply] is None:
            continue  # the game was over by the rules there (a repeat, the count of moves) though the players went on: no position to read
        white_moves = ply % 2 == 0
        score = (result if white_moves else -result) / 2 + 0.5
        future = read.get(ply + L.FUTURE_PLIES)
        rows.append((number, ply, score, expected[ply], read[ply], future))
    return rows


def load() -> dict:
    return dict(np.load(paths.experiment(*FILE)))


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else L.GAMES
    t = time.time()
    table = pq.read_table(paths.records(*L.RECORDS), columns=["result", "termination", "moves", "white_elo", "black_elo"])
    jobs, ratings = [], []
    for result, term, moves, we, be in zip(*(table.column(c).to_pylist() for c in ("result", "termination", "moves", "white_elo", "black_elo"))):
        if term != L.TERMINATION:
            continue
        jobs.append((len(jobs), result, moves))
        ratings.append((we + be) / 2)
        if len(jobs) == games:
            break
    print(f"OBS corpus: {len(jobs)} games read in {time.time() - t:.1f} s; the mean rating of a game {np.mean(ratings):.0f}, "
          f"from {np.percentile(ratings, 5):.0f} to {np.percentile(ratings, 95):.0f} (the middle 90 percent)")
    t = time.time()
    rows = []
    workers = os.cpu_count()
    with Pool(workers, initializer=_start) as pool:
        done = pool.map_async(_one_game, jobs, chunksize=8)
        for part in done.get(timeout=3600):   # THE EXPIRY of the workers: one hour
            rows.extend(part)
    secs = time.time() - t
    n = len(rows)
    X = np.array([r[4] for r in rows], dtype=np.int32)
    has_future = np.array([r[5] is not None for r in rows])
    Xf = np.array([r[5] if r[5] is not None else [0] * len(KEYS) for r in rows], dtype=np.int32)
    out = {"game": np.array([r[0] for r in rows]), "ply": np.array([r[1] for r in rows]), "result": np.array([r[2] for r in rows]),
           "expected": np.array([r[3] for r in rows]), "X": X, "Xf": Xf, "has_future": has_future}
    np.savez_compressed(paths.experiment(*FILE), **out)
    res = out["result"]
    print(f"OBS corpus: {n} positions of {len(jobs)} games, {workers} workers, {secs:.1f} s ({1000 * secs * workers / max(n, 1):.0f} ms of one core a position); "
          f"the outside program at depth {L.OUTSIDE_DEPTH}")
    print(f"OBS corpus: for the mover, by the result of the game: won {np.mean(res == 1):.3f}, drawn {np.mean(res == 0.5):.3f}, lost {np.mean(res == 0):.3f}, "
          f"mean {res.mean():.3f}; by the outside program the mean expected score {out['expected'].mean():.3f}; positions with a future {has_future.mean():.3f}")
    print(f"OBS corpus: written to {paths.experiment(*FILE)}")


if __name__ == "__main__":
    main()
