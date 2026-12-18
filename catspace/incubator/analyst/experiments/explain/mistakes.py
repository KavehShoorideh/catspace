"""THE MISTAKES TO EXPLAIN (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"; Kaveh: "I'm interested in the explainability of the
position"; "Go with your own rec").

A MISTAKE is a move after which the mover stands at least one class lower than before it, by the outside program (the crutch) and the classes of the
knowledge store (`threats/stores.Knowledge.class_of`): the expected score of the mover with the move, against the same after the move was played.

INTERFACE (written before the body).
  `main`      `python -m catspace.incubator.analyst.experiments.explain.mistakes`: looks through the games of the pool, keeps at most one mistake a game,
              writes `paths.experiment("explain", "mistakes.json")`: for each, the position before, the move, the class and the expected score before and
              after, the outside program's best move before, and its line after (the punishment). OBS lines.
  `load()`    the list. Called by `explain.py`.
No player's name or id is read. It decides no move. Every worker has a time limit.
"""
from __future__ import annotations

import glob
import json
import os
import random
import time
from multiprocessing import Pool

import chess
import chess.engine
import pyarrow.parquet as pq

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.macro_states import limits as ML
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths

_ENGINE = None
_K = Knowledge()


def file() -> str:
    return paths.experiment("explain", "mistakes.json")


def load() -> list:
    with open(file()) as f:
        return json.load(f)


def _start() -> None:
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 32})


def _expected(b: chess.Board, side: bool, depth: int, lines: int = 1):
    n = min(lines, max(1, b.legal_moves.count()))
    info = _ENGINE.analyse(b, chess.engine.Limit(depth=depth), multipv=n)[0]
    return info["score"].pov(side).wdl(model="sf").expectation(), info.get("pv", [])


def _one_game(job):
    number, moves = job
    rng = random.Random(L.SEED + number)
    moves = [chess.Move.from_uci(u) for u in moves.split()]
    b = chess.Board()
    boards, e = [], []
    for m in moves:
        boards.append(b.copy(stack=False))
        e.append(_expected(b, b.turn, L.SCAN_DEPTH)[0] if len(boards) > L.FIRST_PLY else None)
        b.push(m)
    looked = sum(1 for x in e if x is not None)
    found = [i for i in range(L.FIRST_PLY, len(moves) - 1) if _K.class_of(1 - e[i + 1]) < _K.class_of(e[i])]
    rng.shuffle(found)
    kept = []
    for i in found:
        before, after = boards[i], boards[i + 1]
        mover = before.turn
        e0, pv0 = _expected(before, mover, TL.OUTSIDE_DEPTH, TL.OUTSIDE_LINES)
        e1, pv1 = _expected(after, mover, TL.OUTSIDE_DEPTH, TL.OUTSIDE_LINES)
        c0, c1 = _K.class_of(e0), _K.class_of(e1)
        if c1 < c0 and pv0 and pv1 and pv0[0] != moves[i]:
            kept.append({"game": number, "ply": i, "fen": before.fen(), "move": moves[i].uci(), "said": before.san(moves[i]),
                         "expected_before": e0, "expected_after": e1, "class_before": int(c0), "class_after": int(c1),
                         "best_before": pv0[0].uci(), "punishment": [m.uci() for m in pv1[: L.LINE_PLIES]]})
            if len(kept) == L.MISTAKES_A_GAME:
                break
    return looked, len(found), kept


def main() -> None:
    t = time.time()
    jobs = []
    least = ML.POOLS[L.POOL]["least_rating"]
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet"))):
        table = pq.read_table(f, columns=["termination", "moves", "white_elo", "black_elo"],
                              filters=[("white_elo", ">=", least), ("black_elo", ">=", least), ("termination", "==", ML.TERMINATION)])
        for moves in table.column("moves").to_pylist():
            if len(jobs) < L.GAMES:
                jobs.append((len(jobs), moves))
        if len(jobs) == L.GAMES:
            break
    workers = os.cpu_count()
    with Pool(workers, initializer=_start) as p:
        out = p.map_async(_one_game, jobs, chunksize=2).get(timeout=3600)   # THE EXPIRY of the workers: one hour
    looked, found = sum(o[0] for o in out), sum(o[1] for o in out)
    kept = [k for o in out for k in o[2]]
    with open(file(), "w") as f:
        json.dump(kept, f)
    print(f"OBS mistakes: the pool `{L.POOL}`, {len(jobs)} games, {looked} moves looked at by the outside program at depth {L.SCAN_DEPTH}; a fall of a class "
          f"or more after {found} of them ({100 * found / max(looked, 1):.1f} percent); kept {len(kept)} (at most {L.MISTAKES_A_GAME} a game, the fall still "
          f"there at depth {TL.OUTSIDE_DEPTH} with {TL.OUTSIDE_LINES} lines); {time.time() - t:.1f} s on {workers} workers")
    falls = [k["class_before"] - k["class_after"] for k in kept]
    print(f"OBS mistakes: by how many classes the mover fell: " + ", ".join(f"{n} classes: {falls.count(n)}" for n in sorted(set(falls))))
    print(f"OBS mistakes: written to {file()}")


if __name__ == "__main__":
    main()
