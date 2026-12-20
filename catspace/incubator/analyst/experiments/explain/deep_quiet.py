"""THE LARGE QUIET LOSSES READ DEEPER: WHEN DO THE TWO LINES PART IN MATERIAL (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "TACTICS FIRST, GOAL
REGRESSION WHERE THERE IS NONE"; Kaveh: "Anytime there's something untraced and it seems like a big deal, go ahead and just trace it"). A trace in
sleep; it decides no move.

THE QUESTION. `missed.py` calls a lost class `quiet` when the outside lines of the move chosen and of the best move do not part in material within
the lines read at the depth of `quiet.py`. Many of them give up much expected score. Is that a tactic the reader should reach, or not? Each position
of the group that gives up at least `DEEP_GIVEN_UP` is asked of the outside program at `DEEP_DEPTH` for both moves, and the balance of material of
the mover is followed ply by ply down both lines: THE PLY FROM WHICH the best move's line stays at least a pawn above the other for good.

INTERFACE (written before the body).
  `python -m catspace.incubator.analyst.experiments.explain.deep_quiet [read | print]`   keeps `paths.experiment("explain", "deep_quiet_part.jsonl")`.
Who calls: nobody.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import missed as M
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.io import paths

_E = None


def _start() -> None:
    global _E
    _E = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM)
    _E.configure({"Threads": 1, "Hash": 64})


def _position(r: dict) -> dict:
    b = chess.Board(r["fen"])
    me, out = b.turn, {"game": r["game"], "ply": r["ply"], "fen": r["fen"], "given_up": r["given_up"]}
    for k in ("chosen", "best"):
        m = chess.Move.from_uci(r[k]["move"])
        info = _E.analyse(b, chess.engine.Limit(depth=L.DEEP_DEPTH, time=L.DEEP_SECONDS_MOST), root_moves=[m])
        x, at, line = b.copy(stack=False), T._balance(b, me), []
        for mv in info["pv"]:
            x.push(mv)
            line.append(T._balance(x, me) - at)
        s = info["score"].pov(me)
        out[k] = {"san": b.san(m), "balance": line, "mate": s.mate(), "pawns": s.score(mate_score=10000) / 100}
    return out


def kind(r: dict) -> str:
    ch, be = r["chosen"], r["best"]
    n = max(len(ch["balance"]), len(be["balance"]))
    d = [y - x for x, y in zip(ch["balance"] + [ch["balance"][-1]] * (n - len(ch["balance"])), be["balance"] + [be["balance"][-1]] * (n - len(be["balance"])))]
    if (ch["mate"] is not None and ch["mate"] < 0) or (be["mate"] is not None and be["mate"] > 0):
        return "a mate on one line"
    if be["pawns"] - ch["pawns"] < 1:
        return "read deeper, the two moves are within a pawn of each other"
    if d[-1] < 1:
        return "material does not part in the lines"
    first = next(i for i in range(n) if all(v >= 1 for v in d[i:])) + 1
    return "material parts for good by ply 6" if first <= 6 else "material parts for good by ply 7 to 12" if first <= 12 else "material parts for good only from ply 13 on"


def _tables(rows: list, secs: float) -> None:
    print(f"OBS deep_quiet: {len(rows)} positions of the group `quiet` that give up at least {L.DEEP_GIVEN_UP} of expected score, both moves asked of the "
          f"outside program at depth {L.DEEP_DEPTH} in {secs:.0f} s on {os.cpu_count()} workers; a line a median of "
          f"{np.median([len(r['chosen']['balance']) for r in rows]):.0f} plies")
    for k, v in Counter(kind(r) for r in rows).most_common():
        print(f"OBS deep_quiet: {v} of {len(rows)}: {k}")


def main() -> None:
    part = paths.experiment("explain", "deep_quiet_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "missed_part.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if M.group(r)[0] == "quiet" and r["given_up"] >= L.DEEP_GIVEN_UP]
    t, out = time.time(), []
    with Pool(os.cpu_count(), initializer=_start) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for _ in rows:
            out.append(it.next(timeout=300))   # THE EXPIRY: no one position may take five minutes
            keep.write(json.dumps(out[-1]) + "\n")
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
