"""THE PLAN PROPOSER, AS A DOOR (2026-12-26, stage AT; SYSTEM_SPEC 9, 'DERIVED FACTS', (57); Kaveh: "in quiet positions, then we
basically make a plan, and so there's a plan proposer, and then ... an execution proposer").

What it is: the interface of the piece that NAMES A GOAL where the tactics proposer leaves more than one move standing, and its first
kind. The execution proposer, which orders the moves toward the goal and asks WHAT IF of each, is in the loop
(`catspace/engine/by_questions.py`, `Questions._execute`): it is the loop's own stage and calls this door.

A PLAN, said without the game: a goal a side reaches in a count of its own moves were the other side to do nothing (a slow threat).
THE MARGIN of a side at a position: the count of moves the other side's nearest plan needs, less the count its own nearest plan needs;
a side with no plan within the horizon counts one move past the horizon (`Planner.far`). A move SERVES the plan when the margin after
it is greater than the margin before: our plan came nearer, or theirs was put off. This one number is the race of the two plans, so
advancing ours and meeting theirs are one rule and not two.

THE PLAN ENTERS THE CHOICE AS AN ORDER AMONG MOVES THE TACTICS HOLD EQUAL, never as worth (AGENTS rule 7; spec 15).

INTERFACE (written before the body).
  `PLANNERS`                              the kinds behind the door: "none", "wishes".
  `Planner.read(board) -> dict`           the position with the side to move as `mine`:
                                          {"state": who is first, in words, "mine": [a plan in words], "theirs": [...], "margin": int, "text": str}.
                                          `board` carries the moves made where the game is known (a plan held from the move before).
  `Planner.margin(board, side) -> int`    the margin of `side` at `board`, whoever is to move there.
  `Planner.does(board, move, before) -> dict`   {"margin": the mover's margin after the move, "words": [(what it does, the plan in words)]}.
  `Planner.far`                           the count that stands for no plan.
  `planner(kind) -> Planner | None`       a kind by its name; None for "none"; a `Planner` given is returned as it is (a planner from outside).
Who calls: `Questions.read` in `catspace/engine/by_questions.py` (the stages `the plan` and `the execution`); `tests/test_plans.py`.

THE KIND `wishes`: the plan of a side is its nearest WISH, read by the piece that exists
(`catspace/incubator/analyst/experiments/explain/plan_wide.py`, the fifteenth and sixteenth pieces of 2026-12-20 and 21): a unit of the
other side that falls by the exchange once the units that can arrive bear on it, such a unit that cannot run, a square beside the
other king that more units bear on than guard. The count of moves is the low end (nobody arrives faster). REUSED, not written again.
SAID PLAINLY: that reader lives in a folder of experiments and is loaded here by name when the kind is asked, as the loop as built is
loaded in `interface.py`; before the engine ships with this kind on, the reader moves out of that folder. A battery (two units on one
line toward a place) is not a wish of its own: it is read only as two units that bear on one target.
NOT IN IT, named: a goal that is no unit and no square by the king (a pawn to queen, a file, a square for a knight); a plan of more
than one goal in a sequence (the steps of `rust/threats_reader/src/goals.rs` are not asked here); a learned setter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import chess

PLANNERS = ("none", "wishes")


class Planner(ABC):
    name: str = ""
    far: int = 0

    @abstractmethod
    def read(self, board: chess.Board) -> dict: ...

    @abstractmethod
    def margin(self, board: chess.Board, side: bool) -> int: ...

    @abstractmethod
    def does(self, board: chess.Board, move: chess.Move, before: dict) -> dict: ...


class Wishes(Planner):
    name = "wishes"

    def __init__(self):
        from catspace.incubator.analyst.experiments.explain import limits as L
        from catspace.incubator.analyst.experiments.explain import plan_wide as PW
        self._pw, self._kind, self.far = PW, PW.asked(), L.RACE_MOVES + 1

    def _near(self, board: chess.Board, side: bool):
        some = self._pw.named(board, side, self._kind.wishes)
        return min(some, key=lambda w: (w["within"], -w["gain"], w["target"])) if some else None

    def _margin(self, mine, theirs) -> int:
        return (self.far if theirs is None else theirs["within"]) - (self.far if mine is None else mine["within"])

    def margin(self, board: chess.Board, side: bool) -> int:
        return self._margin(self._near(board, side), self._near(board, not side))

    def read(self, board: chess.Board) -> dict:
        me = board.turn
        mine, theirs = self._near(board, me), self._near(board, not me)
        held = self._pw.read(board, self._kind)   # the reading with the plan held and their plan shown by their last move, for the words
        say = lambda w: "none within the horizon" if w is None else self._pw.told(w)
        return {"state": held["state"], "mine": [say(mine)], "theirs": [say(theirs)], "margin": self._margin(mine, theirs), "held": held,
                "text": f"our plan: {say(mine)}; their plan: {say(theirs)}; {held['state']}"}

    def does(self, board: chess.Board, move: chess.Move, before: dict) -> dict:
        x = board.copy()
        x.push(move)
        return {"margin": self.margin(x, board.turn), "words": self._pw.does(board, move, self._kind, before["held"])["words"]}


def planner(kind) -> Planner | None:
    if isinstance(kind, Planner):
        return kind
    if kind not in PLANNERS:
        raise ValueError(f"no planner `{kind}`: {PLANNERS}")
    return None if kind == "none" else Wishes()
