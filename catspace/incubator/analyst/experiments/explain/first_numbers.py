"""THE FIRST NUMBERS OF AN UNREAD NODE, THE KINDS SIDE BY SIDE (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "THE FIRST NUMBERS OF AN UNREAD NODE ARE A
DOOR"; Kaveh 2026-12-18: "how do we know that this is where we need to keep searching?"; a sub-goal orders what is read and has no worth).

THE QUESTION: does the count of the unmet conditions of mate, given to the proof-number search as the first numbers of a node it has not read, find
mates in fewer positions than the method's own 1 and 1, and than the published numbers by mobility? THE POSITIONS: human games that ended in mate
(the pool `all`), the position so many plies before the mate with the mating side to move. Whether a mate is forced THERE is not assumed: a position
counts for a kind when that kind proves a mate within the fuse.

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.first_numbers`, OBS lines: for each count of plies before the mate and each kind,
how many positions were proven and the positions opened (the median over those every kind proved, and the sum); writes
`paths.experiment("explain", "first_numbers.json")`. No player is read. It decides no move. Workers expire. One sample: guides.
"""
from __future__ import annotations

import glob
import json
import os
import time
from multiprocessing import Pool

import chess
import cs_threats
import numpy as np
import pyarrow.parquet as pq

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.macro_states import limits as ML
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.io import paths


def _positions() -> list:
    out, games = [], 0
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet")))[:1]:
        table = pq.read_table(f, columns=["termination", "moves"], filters=[("termination", "==", ML.TERMINATION)])
        for moves in table.column("moves").to_pylist():
            moves = moves.split()
            if len(moves) < max(L.FIRST_PLIES_BEFORE) + 2:
                continue
            b = chess.Board()
            fens = []
            for u in moves:
                fens.append(b.fen())
                b.push(chess.Move.from_uci(u))
            if not b.is_checkmate():
                continue
            games += 1
            mater = not b.turn
            for k in L.FIRST_PLIES_BEFORE:      # `k` plies before the mate the mating side is to move (k is odd)
                out.append((games, k, fens[len(moves) - k], mater))
            if games == L.FIRST_GAMES:
                return out
    return out


def _work(job):
    game, k, fen, mater = job
    row = {"game": game, "plies": k, "fen": fen}
    for kind in L.FIRST_KINDS:
        t = time.time()
        verdict, line, opened = cs_threats.forced_mate(fen, mater, L.FIRST_FUSE, kind, moves=TL.PROOF_OWN_MOVES)
        row[kind] = {"verdict": verdict, "opened": opened, "plies": len(line), "seconds": time.time() - t}
    return row


def main() -> None:
    jobs = _positions()
    t = time.time()
    with Pool(os.cpu_count()) as p:
        rows = p.map_async(_work, jobs, chunksize=4).get(timeout=3600)   # THE EXPIRY: one hour
    print(f"OBS first numbers: {len(rows)} positions of {len({r['game'] for r in rows})} games that ended in mate; the fuse {L.FIRST_FUSE}, at most {TL.PROOF_OWN_MOVES} own moves; "
          f"{time.time() - t:.0f} s on {os.cpu_count()} workers")
    for k in L.FIRST_PLIES_BEFORE + (None,):
        here = [r for r in rows if k is None or r["plies"] == k]
        every = [r for r in here if all(r[kind]["verdict"] == "proven" for kind in L.FIRST_KINDS)]
        name = "every position" if k is None else f"{k} plies before the mate"
        for kind in L.FIRST_KINDS:
            proven = sum(r[kind]["verdict"] == "proven" for r in here)
            opened = [r[kind]["opened"] for r in every]
            print(f"OBS first numbers, {name}, `{kind}`: proven {proven} of {len(here)}; on the {len(every)} every kind proved: positions opened, "
                  f"the median {np.median(opened) if opened else 0:.0f}, the sum {sum(opened)}; seconds in all {sum(r[kind]['seconds'] for r in here):.1f}")
    with open(paths.experiment("explain", "first_numbers.json"), "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
