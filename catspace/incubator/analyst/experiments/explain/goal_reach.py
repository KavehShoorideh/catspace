"""HOW A MOVE STANDS TO A GOAL: REACHES, THREATENS, ALLOWS, DENIES (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM IS A CONDITIONAL GOAL";
Kaveh: "claims basically become goals, conditional goals", and to handing them to the search: "Okay, sure. Go with the second one"). A measurement in
sleep on the positions `leads_to.py` kept; the outside program is not asked again.

A GOAL here is a change of a known concept that a claim names ("a rook of mine on an open file"). A SAFE QUIET move of a side that makes the change is
A WAY to the goal in one move. For one position and each quiet move of the mover, four readings, each over every goal:
  REACHES    the move makes the change (what `leads_to.py` kept).
  THREATENS  after the move, with the other side passing, the mover has a way to the goal in one move, and had none before the move.
  ALLOWS     after the move the other side has a way to a goal of its own in one move, and had none with the mover passing.
  DENIES     the other side had such a way with the mover passing, and has none after the move.
The reading of ways is one function asked for either side (`ways`): the same reasoning for us and for them. Passing is the null move; where the
mover is in check the other side's ways before the move cannot be read and the position is counted apart.

THE QUESTION, as in `claims_choose.py`: scored on these readings (the conditional logit, learned on one half of the games, asked on the other), is
the move chosen NEAR the best more often than on REACHES alone? The families stand side by side (`limits.REACH_FAMILIES`).

INTERFACE (written before the body).
  `ways(b) -> array`                 2F marks: the changes some safe quiet move of the side to move in `b` makes (its own side is "the mover").
  `stands(b, moves=None) -> list[dict]`   for each quiet move of `b` (or each of `moves`, of any kind): {"move", "at" (the changes it makes),
                                     "threat", "allows", "denies" (places among the 2F changes)}.
  `feat(names) -> (move -> array)`   what a move is scored on for a family.
  `said(family, i) -> str`           a weight in English.
  `python -m catspace.incubator.analyst.experiments.explain.goal_reach [read | print]`   `read` (the default) reads the positions, keeps them in
                                     `paths.experiment("explain", "goal_reach_part.jsonl")` and prints; `print` prints from what was kept.
Who calls: nobody yet; `ways` and `stands` are what a chooser of moves is to call.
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
from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.io import paths

F = T.F
KINDS = ("now", "threat", "allows", "denies")


def _quiet(b: chess.Board, m: chess.Move) -> bool:
    return not (b.is_capture(m) or b.gives_check(m) or m.promotion)


def ways(b: chess.Board) -> np.ndarray:
    out = np.zeros(2 * F)
    side, before = b.turn, T.vector(b, b.turn)
    for m in list(b.legal_moves):
        if not _quiet(b, m):
            continue
        b.push(m)
        ch = T.changes(before, T.vector(b, side))
        b.pop()
        if not any(c in T.UNSAFE for c in ch):
            out = np.maximum(out, T._marks(ch, 0))
    return out


def _passed(b: chess.Board) -> chess.Board | None:
    if b.is_check():
        return None
    x = b.copy(stack=False)
    x.push(chess.Move.null())
    return x


def stands(b: chess.Board, moves: list | None = None) -> list[dict]:
    mine = ways(b)
    p = _passed(b)
    theirs = ways(p) if p is not None else None
    before = T.vector(b, b.turn)
    out = []
    for m in (list(b.legal_moves) if moves is None else moves):
        if moves is None and not _quiet(b, m):
            continue
        x = b.copy(stack=False)
        x.push(m)
        if x.is_game_over():
            out.append({"move": m.uci(), "at": [], "threat": [], "allows": [], "denies": []})
            continue
        after_theirs = ways(x)
        q = _passed(x)
        after_mine = ways(q) if q is not None else mine
        row = {"move": m.uci(), "at": T.changes(before, T.vector(x, b.turn)), "threat": np.nonzero((after_mine > 0) & (mine == 0))[0].tolist(), "allows": [], "denies": []}
        if theirs is not None:
            row["allows"] = np.nonzero((after_theirs > 0) & (theirs == 0))[0].tolist()
            row["denies"] = np.nonzero((theirs > 0) & (after_theirs == 0))[0].tolist()
        out.append(row)
    return out


def _position(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    by = {s["move"]: s for s in stands(b)}
    moves = [{**m, **{k: by[m["move"]][k] for k in KINDS[1:]}} for m in r["moves"]]
    return {**r, "moves": moves, "seconds_reach": time.time() - t}


def feat(names: tuple):
    def f(m: dict) -> np.ndarray:
        out = np.zeros(2 * F * len(names))
        for k, name in enumerate(names):
            if name == "now":
                out[k * 2 * F:(k + 1) * 2 * F] = T._marks(m["at"], 0)
            else:
                out[k * 2 * F + np.array(m[name], int)] = 1
        return out
    return f


def said(name: str, i: int) -> str:
    s = T.said(i)
    if name in ("allows", "denies"):   # the goal is the other side's: its "mover" is the other side of the position
        s = s.replace("the mover:", "\0").replace("the other side:", "the mover:").replace("\0", "the other side:")
    return {"now": "reaches", "threat": "threatens", "allows": "allows", "denies": "denies"}[name] + f" `{s}`"


def _tables(rows: list, secs: float) -> None:
    t0 = time.time()
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    print(f"OBS goal_reach: {len(rows)} positions of the pool `{L.POOL}`, {sum(len(r['moves']) for r in rows)} quiet moves; the mover in check in "
          f"{sum(1 for r in rows if r['in_check'])} (allows and denies not read there); the ways read in {secs:.0f} s on {os.cpu_count()} workers, a "
          f"position a median of {np.median([r['seconds_reach'] for r in rows]):.2f} s of one core")
    K._line("a safe quiet move at random", K.asked(rows, K._safe))
    quiet = [r for r in rows if any(m["move"] == r["played"] for m in r["moves"])]
    K._line("the move the player made, where it was a quiet move", K.asked(quiet, lambda r: np.array([float(m["move"] == r["played"]) for m in r["moves"]])))
    for title, names in L.REACH_FAMILIES:
        t, f, parts, ws = time.time(), feat(names), [], []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            ws.append(w)
            parts.append(K.asked(halves[1 - h], lambda r: K.top(K.scores(r, w, f))))
        n, m = [a["positions"] for a in parts], [a["narrow_positions"] for a in parts]
        K._line(f"scored on `{title}`", {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                                         "narrow": float(np.average([a["narrow"] for a in parts], weights=m)),
                                         "lost": float(np.average([a["lost"] for a in parts], weights=n))})
        print(f"OBS goal_reach, scored on `{title}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} "
              f"percent; narrow {100 * parts[0]['narrow']:.1f} and {100 * parts[1]['narrow']:.1f} percent; fitted and asked in {time.time() - t:.1f} s")
        if len(names) == len(KINDS):
            w = (ws[0] + ws[1]) / 2
            agree = np.sign(ws[0]) == np.sign(ws[1])
            for k, name in enumerate(names):
                if name == "now":
                    continue
                seg = range(k * 2 * F, (k + 1) * 2 * F)
                order = sorted([i for i in seg if agree[i] and w[i] != 0], key=lambda i: -abs(w[i]))[:8]
                print(f"OBS goal_reach, the largest weights of `{name}` of one sign in both halves: "
                      + "; ".join(f"{said(name, i - k * 2 * F)} {w[i]:+.2f}" for i in order))
    print(f"OBS goal_reach: the tables took {time.time() - t0:.1f} s")


def main() -> None:
    part = paths.experiment("explain", "goal_reach_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "leads_to_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk at once
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 200 == 0:
                keep.flush()
                print(f"goal_reach: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds_reach'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
