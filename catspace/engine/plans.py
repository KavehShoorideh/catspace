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
(`catspace/engine/explain/plan_wide.py`, the fifteenth and sixteenth pieces of 2026-12-20 and 21): a unit of the
other side that falls by the exchange once the units that can arrive bear on it, such a unit that cannot run, a square beside the
other king that more units bear on than guard. The count of moves is the low end (nobody arrives faster). REUSED, not written again.
That reader lived in a folder of experiments until 2026-12-27 (roadmap R2; (62)); it is loaded here by name when the kind is asked, as
the loop as built is loaded in `interface.py`. A battery (two units on one
line toward a place) is not a wish of its own: it is read only as two units that bear on one target.
THE KIND `advice` (2026-12-27, roadmap R5; SYSTEM_SPEC 9, 'DERIVED FACTS', (63)): THE FIRST READER OF THE KNOWLEDGE. The goals of a side
are the SAYINGS that speak to it at the position (`advised` of `rules/derived/chess_advice.gdl`, read through the knowledge door
`catspace/engine/explain/knowledge.py`), each with what it asks for (`seeks`: a way, whose units, a word of the knowledge files). REUSED,
not written again: the rule text and its door. A saying is READ here where its way is a count of rows: `more`, `fewer`, `hold`
(41 of the 51 sayings); the ways `attack`, `advance` and `nearer` are named and not read yet (`NOT_READ`). The plan is named once, at a
position, with the count of every such word there. A later position SERVES a saying where the count has moved the way the saying asks,
and HURTS it where it has moved the other way (for `hold`: fewer rows than were held). THE SAYINGS COUNTED at a later position are those
that spoke where the plan was named AND those that speak there: a move that makes a saying begin to speak (a knight put on the rim, a
unit left loose) has hurt it, by the same rule and with no case of its own. AFTER THEIR REPLY (`after_reply`) only the sayings the MOVE
moved are read again: the plan outlasts the reply where what the move did for the sayings still stands. What their reply does of its
own (their units come out, so they are less shut in) is theirs whichever move we make, and is not set against ours. THE MARGIN is the sayings
served less the sayings hurt, each saying one, whatever the number of rows (INVENTED: one saying one; no saying is weighed above
another, since none has been measured, roadmap R8). It is 0 where the plan is named; a move serves the plan where it is above 0 and
the plan outlasts their reply where it is still above 0 after it. An order among moves the tactics hold equal, never a worth (AGENTS
rule 7). WHY NOT `wishes` (kept behind the door): its goals are a unit that falls or a square by the king, so where nothing can be
won it names none. WHY NOT this kind alone, said: it reads no unit that falls; the two are not yet joined.
HELD STATE, said (the review of 2026-12-27): `margin`, `does` and `after_reply` are of the plan LAST NAMED by `read` (or by a
`margin` asked for the other side); the loop always names the plan first. They are not functions of the board alone.
NOT IN IT, named: the sayings of the other side as a plan to stop; a saying weighed by what it earns; a goal held across moves (R6).
NOT IN `wishes`, named: a goal that is no unit and no square by the king (a pawn to queen, a file, a square for a knight); a plan of more
than one goal in a sequence (the steps of `rust/threats_reader/src/goals.rs` are not asked here); a learned setter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import chess

PLANNERS = ("none", "wishes", "advice")
READ, NOT_READ = ("more", "fewer", "hold"), ("attack", "advance", "nearer")   # the ways of `seeks` (the head)


class Planner(ABC):
    name: str = ""
    far: int = 0

    @abstractmethod
    def read(self, board: chess.Board) -> dict: ...

    @abstractmethod
    def margin(self, board: chess.Board, side: bool) -> int: ...

    @abstractmethod
    def does(self, board: chess.Board, move: chess.Move, before: dict) -> dict: ...

    def after_reply(self, board: chess.Board, move: chess.Move, reply: chess.Move | None, before: dict) -> int:
        """The margin once they have replied to `move`, for the mover: the plan outlasts the reply where it is above the margin before.
        As every kind had it until 2026-12-27: the margin of the position reached. A kind may read it otherwise (`Advice`)."""
        x = board.copy()
        x.push(move)
        if reply is not None:
            x.push(reply)
        return self.margin(x, board.turn)


class Wishes(Planner):
    name = "wishes"

    def __init__(self):
        from catspace.engine.explain import limits as L
        from catspace.engine.explain import plan_wide as PW
        from catspace.incubator.analyst.discovery import graph as G
        self._pw, self._kind, self.far, self._g = PW, PW.asked(), L.RACE_MOVES + 1, G

    def _near(self, board: chess.Board, side: bool):
        some = self._pw.named(board, side, self._kind.wishes)
        return min(some, key=lambda w: (w["within"], -w["gain"], w["target"])) if some else None

    def _margin(self, mine, theirs) -> int:
        return (self.far if theirs is None else theirs["within"]) - (self.far if mine is None else mine["within"])

    def margin(self, board: chess.Board, side: bool) -> int:
        return self._margin(self._near(board, side), self._near(board, not side))

    def read(self, board: chess.Board) -> dict:
        # A NEW ROOT: the reader under this kind keeps what it worked out of every position in tables that are "per root question" and
        # are emptied by their owner's own call. Nothing called it from the engine until 2026-12-27, so a process that played many games
        # held every position it ever read (about 10 MiB a ply; a run across the cores filled the machine's memory). Found by R18.
        self._g.clear_caches()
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


class Advice(Planner):
    name = "advice"

    def __init__(self):
        from catspace.engine.explain import knowledge as K
        self._k, self._goals, self._side, self._base, self._all = K, [], None, {}, None

    @staticmethod
    def _name(side: bool) -> str:
        return "white" if side else "black"

    def goals(self, board: chess.Board, side: bool) -> list:
        """[(saying, way, whose, word)]: the sayings that speak to `side` here and whose way is read (`READ`)."""
        return [(a, way, whose, word) for s, a, way, whose, word in self._k.advice(board.fen()) if s == self._name(side) and way in READ]

    def every(self) -> list:
        """Every saying of the advice file whose way is read, speaking or not (the rows of `seeks`, the same at every position)."""
        if self._all is None:
            self._all = sorted(r for r in self._k.rows(chess.STARTING_FEN, ("seeks",), advice=True)["seeks"] if r[1] in READ)
        return self._all

    def counts(self, board: chess.Board, side: bool, goals: list) -> dict:
        """{saying: the rows of its word that are of the side it asks about} at the position."""
        # ONE LIST OF WORDS, the same at every call: the logic engine keeps what it made of each list of words it was ever asked with, and
        # never gives it back, so a list that changed with the goals grew by about 8 MiB a ply (found by R18's budget, 2026-12-27).
        got = self._k.rows(board.fen(), sorted({r[3] for r in self.every()}), advice=True)
        who = {"own": self._name(side), "theirs": self._name(not side)}
        return {a: sum(1 for r in got[word] if r[:1] == (who[whose],)) for a, way, whose, word in goals}

    @staticmethod
    def _moved(way: str, was: int, now: int) -> int:
        """+1 served, -1 hurt, 0 as it was."""
        d = now - was
        return 0 if d == 0 else (1 if d > 0 else -1) if way == "more" else (1 if d < 0 else -1) if way == "fewer" else (-1 if d < 0 else 0)

    def _set(self, board: chess.Board, side: bool) -> None:
        self._side, self._goals = side, self.goals(board, side)
        self._base = self.counts(board, side, self.every())

    def _each(self, board: chess.Board) -> list:
        speak = sorted(set(self._goals) | set(self.goals(board, self._side)))   # spoke where the plan was named, or speaks here (the head)
        now = self.counts(board, self._side, speak)
        return [(a, way, word, self._base[a], now[a], self._moved(way, self._base[a], now[a])) for a, way, whose, word in speak]

    def after_reply(self, board: chess.Board, move: chess.Move, reply: chess.Move | None, before: dict) -> int:
        x = board.copy()
        x.push(move)
        moved = {e[0] for e in self._each(x) if e[5]}
        if reply is not None:
            x.push(reply)
        return sum(e[5] for e in self._each(x) if e[0] in moved)

    def margin(self, board: chess.Board, side: bool) -> int:
        """Against the goals held since `read`; a side that holds none is read afresh, and its margin there is 0."""
        if side != self._side:
            self._set(board, side)
        return sum(x[5] for x in self._each(board))

    def read(self, board: chess.Board) -> dict:
        me = board.turn
        theirs = sorted({a for a, *_ in self.goals(board, not me)})
        self._set(board, me)
        mine = sorted(a for a, *_ in self._goals)
        say = lambda names: ", ".join(n.replace("_", " ") for n in names) or "no saying speaks"
        state = "sayings speak to us" if mine else "no saying speaks to us"
        return {"state": state, "mine": mine, "theirs": theirs, "margin": 0, "held": {"goals": list(self._goals), "base": {a: self._base[a] for a, *_ in self._goals}},
                "text": f"the sayings that speak to us: {say(mine)}; to them: {say(theirs)}"}

    def does(self, board: chess.Board, move: chess.Move, before: dict) -> dict:
        x = board.copy()
        x.push(move)
        each = self._each(x)
        return {"margin": sum(e[5] for e in each),
                "words": [(a.replace("_", " "), f"{'served' if m > 0 else 'hurt'}, {word} {was} to {now}") for a, way, word, was, now, m in each if m]}


def planner(kind) -> Planner | None:
    if isinstance(kind, Planner):
        return kind
    if kind not in PLANNERS:
        raise ValueError(f"no planner `{kind}`: {PLANNERS}")
    return None if kind == "none" else Advice() if kind == "advice" else Wishes()
