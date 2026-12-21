"""THE PLAN OF EACH SIDE AND THE RACE OF THE TWO PLANS (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "THE PLAN OF EACH SIDE, AND THE QUIET CHOICE BY
THE RACE OF THE TWO PLANS"; Kaveh: "If there are no standing threats, we should ask for the plan of the opponent ... the opponent's plan is
effectively the threat ... what is the plan of the opponent, and then what is my plan", and "Build it"). It reads; the player asks it.

A WISH is `wish_cases.named` on every kind of unit but the king. THE PLAN of a side is its nearest wish, the greater gain first among equals: what it
obtains if the other side does nothing for that many moves (a slow threat). THE RACE at a position with `me` to move: `me` is FIRST when its plan
needs no more moves than the other side's (it moves first), the other side is first when its plan needs fewer; a side with no plan is not first.
A MOVE IS READ for what it does to the two plans: ADVANCES (the mover's plan is made, or needs fewer moves), DELAYS (lost, or more moves), MEETS
(the other side's plan is lost, or needs more moves), ALLOWS (made, or fewer). The count of moves is the low end (`pawn_race`): nobody arrives faster.

INTERFACE (written before the body).
  `KINDS`                              the kinds of unit a wish may have as its target.
  `plan(b, side) -> dict | None`       the plan of `side` (a wish of `wish_cases.named`), or None.
  `first(mine, theirs) -> str`         one of `STATES`: "mine first", "theirs first", "no plan", for the side to move.
  `does(b, move, before=None) -> dict` {"state" (before the move), "marks": the places among `N` marks (the four of `MARKS`, apart by the state),
                                       "words": [(mark, the plan in words)]}; `before`: `(plan of the mover, plan of the other side)` read once.
  `said(i) -> str`                     a mark in English.
  `kept_by_rule(states_marks) -> list[bool]`   THE RACE AS A RULE over the moves of one position (each a list of marks): where the mover is first
                                       only the moves that advance stay, where the other side is first only the moves that meet; all stay where
                                       none would.
Who calls: `plan_choose.py` (the table of the kinds), `claim_player.Player.choose` behind `limits.PLAYER_QUIET`.
NOT IN IT, named: a wish that is no unit; what blocks a wish; a plan kept across moves; the limits of `pawn_race` (a target that moves away, a
unit behind another on one line, a pin, the other side blocking).
"""
from __future__ import annotations

import chess

from catspace.incubator.analyst.experiments.explain import wish_cases as C

KINDS = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
MARKS = ("advances", "delays", "meets", "allows")
STATES = ("mine first", "theirs first", "no plan")
N = len(MARKS) * len(STATES)


def plan(b: chess.Board, side: bool):
    some = C.named(b, side, KINDS)
    return min(some, key=lambda w: (w["within"], -w["gain"], w["target"])) if some else None


def first(mine, theirs) -> str:
    if mine is not None and (theirs is None or mine["within"] <= theirs["within"]):
        return STATES[0]
    return STATES[1] if theirs is not None else STATES[2]


def _moved(was, now) -> int:
    """-1: the plan is lost or needs more moves; +1: made or needs fewer; 0: as it was"""
    a, c = (None if w is None else w["within"] for w in (was, now))
    if a == c:
        return 0
    return 1 if a is None or (c is not None and c < a) else -1


def does(b: chess.Board, move: chess.Move, before: tuple | None = None) -> dict:
    me = b.turn
    mine, theirs = before if before is not None else (plan(b, me), plan(b, not me))
    x = b.copy(stack=False)
    x.push(move)
    after_mine, after_theirs = plan(x, me), plan(x, not me)
    state = STATES.index(first(mine, theirs))
    got = []
    for way, mark_up, mark_down, was, now in ((_moved(mine, after_mine), 0, 1, mine, after_mine), (_moved(theirs, after_theirs), 3, 2, theirs, after_theirs)):
        if way:
            w = now if now is not None else was
            got.append((mark_up if way > 0 else mark_down, ("their plan: " if mark_up == 3 else "its plan: ") + C.told(w)))
    return {"state": STATES[state], "marks": [state * len(MARKS) + k for k, _ in got], "words": [(MARKS[k], s) for k, s in got]}


def said(i: int) -> str:
    return f"where {STATES[i // len(MARKS)]}: the move {MARKS[i % len(MARKS)]} " + ("the mover's plan" if i % len(MARKS) < 2 else "the other side's plan")


def kept_by_rule(moves: list) -> list:
    """`moves`: the marks of each move of one position (all read in one state)"""
    want = {0: 0, 1: 2, 2: 0}   # mine first: advances; theirs first: meets; no plan: makes one
    keep = [any(i % len(MARKS) == want[i // len(MARKS)] for i in m) for m in moves]
    return keep if any(keep) else [True] * len(moves)
