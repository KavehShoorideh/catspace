"""DOES THE RACE FOR A PAWN HELP TO CHOOSE A MOVE (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "GOAL REGRESSION FROM A QUIET GOAL"; ANALYST_PLAN, the
fourteenth piece, the cheap form of step S2; Kaveh to the exchange reading of the race: "Ok"). A measurement in sleep on the positions `goal_reach.py`
kept; the outside program is not asked again; it decides no move.

A WISH here is the one goal step S1 measured: a pawn of the other side that falls by the exchange once the units that can arrive within j moves bear
on it (`pawn_race.exchange`). For a side and a horizon j, THE WISHES NEAR are the count of such pawns. A quiet move is read for how it CHANGES them:
for each horizon 0 to `RACE_MOVES`, whether the mover's wishes rise or fall, and whether the other side's wishes (pawns of the mover that fall) rise
or fall. One reading for either side. These marks are scored with the claims by the same conditional logit (`claims_choose.fit`), learned on one half of
the games and asked on the other: no weight is set by hand.

THE QUESTION: is the move chosen NEAR the best more often with the marks of the race beside the claims than on the claims alone?

INTERFACE (written before the body).
  `wishes(b, side) -> list[int]`      for each horizon 0..RACE_MOVES, how many pawns of the other side fall by the exchange with the arrivals.
  `marks(b, move) -> list[int]`       the places among the 4 * (RACE_MOVES + 1) marks that the move sets (mover rises, mover falls, other rises, other falls; by horizon).
  `feat(names) -> (move -> array)`    what a move is scored on: `claims`, `race`, or both.
  `said(i) -> str`                    a mark in English.
  `python -m catspace.incubator.analyst.experiments.explain.wish_reach [read [n] | print]`   keeps `paths.experiment("explain", "wish_reach_part.jsonl")`.
Who calls: nobody yet; `marks` is what the player is to call if the table says the race helps.
NOT IN IT, named: any unit but a pawn as the target; a wish more than `RACE_MOVES` away; what blocks a wish; the wish kept across moves.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import claims_choose as K
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import pawn_race as P
from catspace.io import paths

H = L.RACE_MOVES + 1
N = 4 * H
FAMILIES = (("the claims", ("claims",)), ("the race", ("race",)), ("the claims and the race", ("claims", "race")))


def wishes(b: chess.Board, side: bool) -> list[int]:
    races = [P.race(b, sq) for sq in b.pieces(chess.PAWN, not side)]
    return [sum(1 for r in races if P.exchange(r, j) > 0) for j in range(H)]


def marks(b: chess.Board, move: chess.Move, before: tuple | None = None) -> list[int]:
    me = b.turn
    mine, theirs = before if before is not None else (wishes(b, me), wishes(b, not me))
    x = b.copy(stack=False)
    x.push(move)
    out = []
    for k, (was, now) in enumerate(((mine, wishes(x, me)), (theirs, wishes(x, not me)))):
        for j in range(H):
            if now[j] > was[j]:
                out.append(2 * k * H + j)
            elif now[j] < was[j]:
                out.append((2 * k + 1) * H + j)
    return out


def said(i: int) -> str:
    who, j = ("the mover", "the mover", "the other side", "the other side")[i // H], i % H
    way = ("rise", "fall", "rise", "fall")[i // H]
    return f"{who}: pawns that fall by the exchange {'now' if j == 0 else f'within {j}'}, {way}"


def feat(names: tuple):
    def f(m: dict) -> np.ndarray:
        parts = []
        for name in names:
            if name == "claims":
                parts.append(K.marks(m))
            else:
                v = np.zeros(N)
                v[np.array(m["race"], int)] = 1
                parts.append(v)
        return np.concatenate(parts)
    return f


def _position(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    before = (wishes(b, b.turn), wishes(b, not b.turn))
    moves = [{"move": m["move"], "expected": m["expected"], "at": m["at"], "race": marks(b, chess.Move.from_uci(m["move"]), before)} for m in r["moves"]]
    return {"game": r["game"], "ply": r["ply"], "fen": r["fen"], "best": r["best"], "played": r["played"], "moves": moves, "seconds_race": time.time() - t}


def _tables(rows: list, secs: float) -> None:
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    with_mark = np.mean([bool(m["race"]) for r in rows for m in r["moves"]])
    print(f"OBS wish_reach: {len(rows)} positions of the pool `{L.POOL}`, {sum(len(r['moves']) for r in rows)} quiet moves, {100 * with_mark:.1f} percent "
          f"of them change a wish; the races read in {secs:.0f} s on {os.cpu_count()} workers, a position a median of "
          f"{np.median([r['seconds_race'] for r in rows]):.2f} s of one core")
    for title, names in FAMILIES:
        t, f, parts, ws = time.time(), feat(names), [], []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            ws.append(w)
            parts.append(K.asked(halves[1 - h], lambda r: K.top(K.scores(r, w, f))))
        n, m = [a["positions"] for a in parts], [a["narrow_positions"] for a in parts]
        K._line(f"scored on `{title}`", {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                                         "narrow": float(np.average([a["narrow"] for a in parts], weights=m)),
                                         "lost": float(np.average([a["lost"] for a in parts], weights=n))})
        print(f"OBS wish_reach, scored on `{title}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} "
              f"percent; narrow {100 * parts[0]['narrow']:.1f} and {100 * parts[1]['narrow']:.1f} percent; fitted and asked in {time.time() - t:.1f} s")
        if names == ("race",):
            w = (ws[0] + ws[1]) / 2
            agree = np.sign(ws[0]) == np.sign(ws[1])
            print("OBS wish_reach, the weights of the race of one sign in both halves: "
                  + "; ".join(f"{said(i)} {w[i]:+.2f}" for i in sorted(range(N), key=lambda i: -abs(w[i])) if agree[i] and w[i] != 0))


def main() -> None:
    part = paths.experiment("explain", "wish_reach_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "goal_reach_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                keep.flush()
                print(f"wish_reach: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds_race'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
