"""A WISH AS A NAMED THING WITH ITS REASON, READ ON THE QUIET LOSSES ONE BY ONE (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "TACTICS FIRST, GOAL
REGRESSION WHERE THERE IS NONE" and "GOAL REGRESSION FROM A QUIET GOAL"; Kaveh: "These measurements are not how humans think though", to a count
over every pawn of every position, and "if we cant use tactics then do goal regression"). A reading in sleep; it decides no move.

A WISH is one named goal with its reason, the form a person holds: THE TARGET (a pawn of the other side), WITHIN how many moves it falls by the
exchange (`pawn_race.exchange` with the arrivals, the least horizon at which the attacker comes out ahead), WHO BEARS on it by then, WHO GUARDS it by
then, and WHO COMES TOO LATE (the guards that arrive only after that horizon: "their bishop cannot get there in the same number of moves").
A MOVE IS READ FOR WHAT IT DOES TO THE WISHES OF BOTH SIDES, each change named: a wish of the mover MADE or brought NEARER (it serves), put LATER or
LOST; a wish of the other side MET (lost or later: it serves) or ALLOWED (made or nearer).

THE QUESTION, on the positions where the player lost a class, no tactic stood and the reader was not at fault (`missed.py`, the group `quiet`): does the
best move serve a wish where the move chosen does not? Each case is told in words, to be read; the four counts stand above them.

INTERFACE (written before the body).
  `named(b, side, kinds=(PAWN,)) -> list[dict]`   the wishes of `side` on the units of those kinds: {"target", "kind", "within", "gain" (pawns),
                                       "bear": [(moves, kind)], "guard": [(moves, kind)], "late": [(moves, kind)]}.
  `told(w) -> str`                     a wish in words.
  `does(b, move) -> list[(str, str)]`  (what it does, the wish in words) for each wish of either side the move changes; the first word is one of
                                       `SERVES` or `HARMS`.
  `python -m catspace.incubator.analyst.experiments.explain.wish_cases [n]`   OBS lines; keeps nothing.
Who calls: nobody yet; `does` is what the quiet choice of the player is to be given if the cases say it names what the person saw.
NOT IN IT, named: any target but a pawn; who is to move; what blocks a wish (step S3); a wish kept across moves (step S4); the limits of
`pawn_race` (a unit behind another on one line, a pin, the other side blocking).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import missed as M
from catspace.incubator.analyst.experiments.explain import pawn_race as P
from catspace.io import paths

SERVES = ("a wish made", "a wish nearer", "their wish lost", "their wish later")
HARMS = ("a wish lost", "a wish later", "their wish made", "their wish nearer")
UNIT = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def named(b: chess.Board, side: bool, kinds: tuple = (chess.PAWN,)) -> list:
    out = []
    for kind in kinds:
        for sq in b.pieces(kind, not side):
            r = P.race(b, sq)
            gain, j = next(((g, j) for j in range(L.RACE_MOVES + 1) if (g := P.exchange(r, j, P.R.WORTH[kind])) > 0), (0, None))
            if j is not None:
                out.append({"target": sq, "kind": kind, "within": j, "gain": gain, "bear": [x for x in r["attack"] if x[0] <= j],
                            "guard": [x for x in r["guard"] if x[0] <= j], "late": [x for x in r["guard"] if x[0] > j]})
    return out


def _units(some: list) -> str:
    return ", ".join(f"the {UNIT[k]}" + ("" if t == 0 else f" in {t}") for t, k in some) or "nothing"


def told(w: dict) -> str:
    return (f"the {UNIT[w.get('kind', chess.PAWN)]} on {chess.square_name(w['target'])} falls {'now' if w['within'] == 0 else 'within ' + str(w['within'])}: {_units(w['bear'])} "
            f"bear on it, {_units(w['guard'])} guard it" + (f", too late: {_units(w['late'])}" if w["late"] else ""))


def does(b: chess.Board, move: chess.Move) -> list:
    me, x = b.turn, b.copy(stack=False)
    x.push(move)
    out = []
    for side, words in ((me, ("a wish made", "a wish nearer", "a wish later", "a wish lost")), (not me, ("their wish made", "their wish nearer", "their wish later", "their wish lost"))):
        was, now = {w["target"]: w for w in named(b, side)}, {w["target"]: w for w in named(x, side)}
        if move.from_square in was and side != me:   # the mover's own pawn that was a target has moved: it is followed
            was[move.to_square] = was.pop(move.from_square)
        for t, w in now.items():
            if t not in was:
                out.append((words[0], told(w)))
            elif w["within"] != was[t]["within"]:
                out.append((words[1] if w["within"] < was[t]["within"] else words[2], told(w) + f" (was within {was[t]['within']})"))
        for t, w in was.items():
            if t not in now and not (side == me and move.to_square == t):   # a target taken by the move is the reader's matter, not a wish lost
                out.append((words[3], told(w)))
    return out


def _case(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    return {**r, "does": {k: does(b, chess.Move.from_uci(r[k]["move"])) for k in ("chosen", "best")}, "seconds_wish": time.time() - t}


def main() -> None:
    with open(paths.experiment("explain", "missed_part.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if M.group(r)[0] == "quiet"]
    try:
        with open(paths.experiment("explain", "tactic_first_part.jsonl")) as f:
            fired = {(r["game"], r["ply"]) for r in map(json.loads, f) if r["line"] and r["stake"] - (r["theirs"] or 0) > r["best_safe"]}
    except FileNotFoundError:
        fired = set()
    rows = [r for r in rows if (r["game"], r["ply"]) not in fired]
    if len(sys.argv) > 1:
        rows = rows[:int(sys.argv[1])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p:
        it = p.imap_unordered(_case, rows, chunksize=1)
        for _ in rows:
            out.append(it.next(timeout=300))   # THE EXPIRY: no one case may take five minutes
    out.sort(key=lambda r: (r["game"], r["ply"]))

    def serves(r, k):
        return any(w in SERVES for w, _ in r["does"][k])

    def harms(r, k):
        return any(w in HARMS for w, _ in r["does"][k])
    print(f"OBS wish_cases: {len(out)} positions where the player lost a class, the reader was not at fault, the lines do not part in material and no "
          f"tactic of the mover stood; the wishes of both sides read before and after the best move and the move chosen (a pawn as the target, the "
          f"exchange with the arrivals within {L.RACE_MOVES} moves) in {time.time() - t:.0f} s on {os.cpu_count()} workers")
    by = Counter((serves(r, "best"), serves(r, "chosen")) for r in out)
    print(f"OBS wish_cases, a wish SERVED (made or nearer for the mover, lost or later for the other side): by the best move alone {by[(True, False)]}; "
          f"by the move chosen alone {by[(False, True)]}; by both {by[(True, True)]}; by neither {by[(False, False)]}")
    by = Counter((harms(r, "best"), harms(r, "chosen")) for r in out)
    print(f"OBS wish_cases, a wish HARMED (lost or later for the mover, made or nearer for the other side): by the best move alone {by[(True, False)]}; "
          f"by the move chosen alone {by[(False, True)]}; by both {by[(True, True)]}; by neither {by[(False, False)]}")
    words = Counter((k, w) for r in out for k in ("chosen", "best") for w in {w for w, _ in r["does"][k]})
    for w in SERVES + HARMS:
        print(f"OBS wish_cases, `{w}`: by the best move in {words[('best', w)]} positions, by the move chosen in {words[('chosen', w)]}")
    for r in out:
        if not (r["does"]["best"] or r["does"]["chosen"]):
            continue
        print(f"OBS wish_cases, as told: {r['fen']}: best {r['best']['san']} (expected {r['best']['outside']['expected']:.2f}): "
              + ("; ".join(f"{w}: {s}" for w, s in r["does"]["best"]) or "changes no wish")
              + f" | chosen {r['chosen']['san']} ({r['chosen']['outside']['expected']:.2f}): "
              + ("; ".join(f"{w}: {s}" for w, s in r["does"]["chosen"]) or "changes no wish"))


if __name__ == "__main__":
    main()
