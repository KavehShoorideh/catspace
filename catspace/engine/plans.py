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
  `PLANNERS`                              the kinds behind the door: "none", "wishes", "advice", "held", "shown", "steps".
  `Planner.read(board) -> dict`           the position with the side to move as `mine`:
                                          {"state": who is first, in words, "mine": [a plan in words], "theirs": [...], "margin": int, "text": str}.
                                          `board` carries the moves made where the game is known (a plan held from the move before).
  `Planner.margin(board, side) -> int`    the margin of `side` at `board`, whoever is to move there.
  `Planner.does(board, move, before) -> dict`   {"margin": the mover's margin after the move, "words": [(what it does, the plan in words)]}.
  `Planner.far`                           the count that stands for no plan.
  `planner(kind) -> Planner | None`       a kind by its name; None for "none"; a `Planner` given is returned as it is (a planner from outside).
Who calls: `Questions.read` in `catspace/engine/by_questions.py` (the stages `the plan` and `the execution`); `tests/test_plans.py`.

THE DEFAULT OF THE ENGINE IS THE KIND `advice` since 2026-12-29 (Kaveh's word on ROADMAP D9; SYSTEM_SPEC 9, 'DERIVED FACTS', (76)): ahead of
`wishes` head to head over whole games, not told apart against the outside program, a small part of its time. `wishes`, the default
before, is KEPT behind the door; why not it: the head-to-head, and it is most of a decision's time (R21).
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
THE KIND `held` (2026-12-28, roadmap R6 step 1; SYSTEM_SPEC 9, 'DERIVED FACTS', (74)): THE PLAN OF `advice` CARRIED FROM MOVE TO MOVE AND
SAID. The plan held is A FUNCTION OF THE GAME'S RECORD (the moves `board` carries), not a state of the planner: so it is the same in a game
played and at one position given with its moves (the standing measure), and nothing has to be told that a move was made. At our turn each
saying that speaks is a goal HELD SINCE the first of our turns from which it has spoken without a break (read `HELD_TURNS` of our turns
back), with the count of its word there and now (served or hurt so far). A goal held at our turn before this one and held no more is
said with ITS REASON: `reached` (the count moved the way it asks), or what it rested on ended, with our own move or with theirs (which of
the two: whether it still spoke after our move). THE CHOICE IS `advice`'s, unchanged (the same goals, margin and replies): this kind adds
the record (`read()["record"]`) and its words, which is requirement A3's "says at each move which plan it holds and why it kept or
dropped it". WHY NOT a state kept in the planner: the measure reads one position of a game at a time and would see no plan held.
NOT IN `held`, named: a goal of more than one move (a step toward a saying's word; the sequence of R6's title); an order among goals
by how long they are held or by what they earn (R8, R9); a goal kept while its saying is silent for a turn.
THE KIND `shown` (2026-12-28, roadmap R9's first candidate; SYSTEM_SPEC 9, 'DERIVED FACTS', (75)): `held`, with THE MARGIN COUNTING ONLY
WHAT WAS SHOWN: a saying served counts where the moves that serve it were shown to lose less than the other moves of the same position,
and a saying hurt counts where the moves that hurt it were shown to lose more (by the outside program, in sleep, on games of people;
chosen on some games and read on games held out: `explain/sayings.py`, `choose`). The list is a file made by that program
(`SHOWN_FILE`), with the counts it rests on; the engine reads the list only, and no outside program is asked at play. WHY NOT `advice`
(kept): it counts every saying one, and some point the wrong way on the same measure. Still an order among moves the tactics hold equal.
NOT IN IT, named: the sayings of the other side as a plan to stop; a saying weighed by what it earns; a goal held across moves (R6).
THE KIND `steps` (2026-12-29, roadmap R6 step 3; SYSTEM_SPEC 9, 'DERIVED FACTS', (79)): A GOAL OF MORE THAN ONE MOVE, SERVED A STEP AT A
TIME. `held`, with the three ways of `seeks` that `advice` names and does not read (`NOT_READ`) read too. They are the sayings whose goal
is a road and not one move: a passed pawn pushed to the last rank, the king walked to the centre, more and more units brought to bear on
a weak pawn. What makes such a goal readable a move at a time is that its word carries A NUMBER THAT SAYS HOW FAR ALONG IT IS (Kaveh
2026-12-06: progress is a rank on the goal), read off the rows of the word by its way:
  `advance`   the ranks its units stand forward of their own first rank, summed (`side file rank` rows): to grow;
  `nearer`    the distance its row carries (`side distance`): to shrink;
  `attack`    the units of the side the saying speaks to that bear on the places of its rows (`bears`, the ties file): to grow.
A move SERVES the saying where the number moved its way and HURTS it where it moved the other way: the same rule as a count of rows
(`TOWARD`), so the margin, the reply read after it and the record of the plan held are `held`'s, unchanged. The record then reads as the
sequence of R6's title: the goal held since which turn, its number there and now. Where the places of a row are and which column is
its number is read from the word's own `signature` line (`knowledge.sorts`), not written here by word. CHESS IN IT, named: `forward`
(a side's ranks counted from its own first rank). WHY NOT `advice` or `held` (kept): they leave these goals unread, so a pawn's run or
a king's walk is ordered by nothing. NOT IN IT, named: a count saying that needs a move to make ready before the move that serves it
(castling behind a bishop still at home): one reading of the knowledge takes about 16 thousandths of a second, so asking every pair
of our moves is hundreds of readings a decision; a pawn that reaches the last rank leaves its word's rows, so the move that queens
reads as the number fallen (the tactics own that move: it wins material); which of the goals held is THE working goal.
NOT IN `wishes`, named: a goal that is no unit and no square by the king (a pawn to queen, a file, a square for a knight); a plan of more
than one goal in a sequence (the steps of `rust/threats_reader/src/goals.rs` are not asked here); a learned setter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import chess

PLANNERS = ("none", "wishes", "advice", "held", "shown", "steps")
READ, NOT_READ = ("more", "fewer", "hold"), ("attack", "advance", "nearer")   # the ways of `seeks` (the head); the kind `steps` reads all six
TOWARD = {"more": 1, "advance": 1, "attack": 1, "fewer": -1, "nearer": -1}   # which way the number of a way is to move (`hold`: not below what it was)
SAID = {"advance": " (ranks forward)", "nearer": " (the distance)", "attack": " (units bearing on it)"}   # what the number of a way is, in the words of a move
BEARS = "bears"   # the relation of the ties file the way `attack` counts: (side, file, rank, file, rank), a unit that bears on a place
SHOWN_FILE = "rules/derived/chess_advice_shown.json"   # the sayings shown good (the head, the kind `shown`); made by a program, never by hand
HELD_TURNS = 8      # INVENTED: how many of our own turns back the kind `held` reads to say since when a goal is held
HELD_KEPT = 400     # INVENTED: the positions whose sayings the kind `held` keeps, emptied when full (one game is well under it)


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
    ways = READ   # the ways of `seeks` this kind reads

    def __init__(self):
        from catspace.engine.explain import knowledge as K
        self._k, self._goals, self._side, self._base, self._all = K, [], None, {}, None

    @staticmethod
    def _name(side: bool) -> str:
        return "white" if side else "black"

    def goals(self, board: chess.Board, side: bool) -> list:
        """[(saying, way, whose, word)]: the sayings that speak to `side` here and whose way is read (`READ`)."""
        return [(a, way, whose, word) for s, a, way, whose, word in self._k.advice(board.fen()) if s == self._name(side) and way in self.ways]

    def every(self) -> list:
        """Every saying of the advice file whose way is read, speaking or not (the rows of `seeks`, the same at every position)."""
        if self._all is None:
            self._all = sorted(r for r in self._k.rows(chess.STARTING_FEN, ("seeks",), advice=True)["seeks"] if r[1] in self.ways)
        return self._all

    def _words(self) -> list:
        """The words asked of a position: one list, the same at every call (see `counts`)."""
        return sorted({r[3] for r in self.every()})

    def _number(self, way: str, got: dict, word: str, whom: str, us: str) -> int:
        """The number of the word for the side `whom`, as the way reads it; here every way is a count of rows."""
        return sum(1 for r in got[word] if r[:1] == (whom,))

    def counts(self, board: chess.Board, side: bool, goals: list) -> dict:
        """{saying: the rows of its word that are of the side it asks about} at the position."""
        # ONE LIST OF WORDS, the same at every call: the logic engine keeps what it made of each list of words it was ever asked with, and
        # never gives it back, so a list that changed with the goals grew by about 8 MiB a ply (found by R18's budget, 2026-12-27).
        got = self._k.rows(board.fen(), self._words(), advice=True)
        who = {"own": self._name(side), "theirs": self._name(not side)}
        return {a: self._number(way, got, word, who[whose], who["own"]) for a, way, whose, word in goals}

    @staticmethod
    def _moved(way: str, was: int, now: int) -> int:
        """+1 served, -1 hurt, 0 as it was."""
        d = now - was
        return 0 if d == 0 else (-1 if d < 0 else 0) if way == "hold" else (1 if d * TOWARD[way] > 0 else -1)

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
                "words": [(a.replace("_", " "), f"{'served' if m > 0 else 'hurt'}, {word}{SAID.get(way, '')} {was} to {now}") for a, way, word, was, now, m in each if m]}


class Held(Advice):
    """THE PLAN HELD FROM MOVE TO MOVE (the head, the kind `held`): the goals of `advice`, each with since when it is held and what became
    of the goals held a turn ago. The choice among moves is `advice`'s own; what is added is the record and its words."""
    name = "held"

    def __init__(self):
        super().__init__()
        self._spoke: dict = {}   # position as text -> {side name: {saying: (way, whose, word)}}; the positions of one game, read once
        self._counted: dict = {}  # (position as text, side) -> {saying: the rows of its word}, of every saying read; read once

    def _count(self, board: chess.Board, side: bool, a: str) -> int:
        key = (board.fen(), side)
        if key not in self._counted:
            if len(self._counted) >= HELD_KEPT:
                self._counted.clear()
            self._counted[key] = self.counts(board, side, self.every())
        return self._counted[key][a]

    def _speaks(self, board: chess.Board, side: bool) -> dict:
        key = board.fen()
        if key not in self._spoke:
            if len(self._spoke) >= HELD_KEPT:
                self._spoke.clear()
            got: dict = {}
            for s, a, way, whose, word in self._k.advice(key):
                if way in self.ways:
                    got.setdefault(s, {})[a] = (way, whose, word)
            self._spoke[key] = got
        return self._spoke[key].get(self._name(side), {})

    def record(self, board: chess.Board) -> dict:
        """{"plan": [{saying, since, turns, base, now, moved}], "gone": [{saying, why, turns}]} for the side to move, from the moves
        `board` carries. `since`: the ply the saying has spoken from without a break (as far back as `HELD_TURNS` own turns are read);
        `gone`: the goals held at our turn before this one that are held no more, each with its reason."""
        me, x, turns = board.turn, board.copy(), []
        while True:                                    # our turns, from this one back
            turns.append((len(x.move_stack), x.copy(stack=False), None))
            if len(turns) > HELD_TURNS or len(x.move_stack) < 2:
                break
            x.pop()
            turns[-1] = (*turns[-1][:2], x.copy(stack=False))   # the position after our move, before their reply
            x.pop()
        now = self._speaks(board, me)
        plan = []
        for a, (way, whose, word) in sorted(now.items()):
            k = 0
            while k + 1 < len(turns) and a in self._speaks(turns[k + 1][1], me):
                k += 1
            ply, at = turns[k][0], turns[k][1]
            base = self._count(at, me, a) if k else None
            cur = self._count(board, me, a)
            plan.append({"saying": a, "since": ply, "turns": k, "base": cur if base is None else base, "now": cur,
                         "moved": 0 if base is None else self._moved(way, base, cur)})
        gone = []
        if len(turns) > 1:
            before, between = turns[1][1], turns[0][2]   # our turn before this one; the position after the move we made there
            for a, (way, whose, word) in sorted(self._speaks(before, me).items()):
                if a in now:
                    continue
                was, cur = self._count(before, me, a), self._count(board, me, a)
                k = 1
                while k + 1 < len(turns) and a in self._speaks(turns[k + 1][1], me):
                    k += 1
                if self._moved(way, was, cur) > 0:
                    why = "reached"
                elif between is not None and a not in self._speaks(between, me):
                    why = "what it rested on ended with our own move"
                else:
                    why = "what it rested on ended with their move"
                gone.append({"saying": a, "why": why, "turns": k, "was": was, "now": cur})
        return {"plan": plan, "gone": gone}

    def read(self, board: chess.Board) -> dict:
        out = super().read(board)
        rec = self.record(board)
        say = lambda a: a.replace("_", " ")
        kept = [f"{say(g['saying'])} (held {g['turns']}{' or more' if g['turns'] >= HELD_TURNS else ''} of our turns" + (", served so far" if g["moved"] > 0 else ", hurt so far" if g["moved"] < 0 else "") + ")"
                for g in rec["plan"] if g["turns"]]
        new = [say(g["saying"]) for g in rec["plan"] if not g["turns"]]
        gone = [f"{say(g['saying'])} ({g['why']})" for g in rec["gone"]]
        out["record"] = rec
        out["text"] = ("the plan held: " + (", ".join(kept) or "nothing from before") + "; named now: " + (", ".join(new) or "nothing")
                       + "; held no more: " + (", ".join(gone) or "nothing") + ". " + out["text"])
        return out


class Shown(Held):
    """THE PLAN OF THE SAYINGS SHOWN GOOD (the head, the kind `shown`): `held`, with the margin counting a saying served only where serving
    it was shown to lose less, and a saying hurt only where hurting it was shown to lose more (`SHOWN_FILE`, made by
    `explain/sayings.py choose`). `kept`: {"served": [...], "hurt": [...]} given in place of the file (a test, a candidate from outside)."""
    name = "shown"

    def __init__(self, kept: dict | None = None):
        super().__init__()
        if kept is None:
            import json
            from catspace.io import paths
            with open(paths.REPO_ROOT / SHOWN_FILE) as f:
                kept = json.load(f)
        self.kept = {"served": frozenset(kept["served"]), "hurt": frozenset(kept["hurt"])}
        self._named = self.kept["served"] | self.kept["hurt"]

    def goals(self, board: chess.Board, side: bool) -> list:
        """The plan named is of the sayings shown only: a saying that was not told apart is no goal of this kind."""
        return [g for g in super().goals(board, side) if g[0] in self._named]

    def _speaks(self, board: chess.Board, side: bool) -> dict:
        return {a: v for a, v in super()._speaks(board, side).items() if a in self._named}

    def _each(self, board: chess.Board) -> list:
        out = []
        for a, way, word, was, now, m in super()._each(board):
            counted = (m > 0 and a in self.kept["served"]) or (m < 0 and a in self.kept["hurt"])
            out.append((a, way, word, was, now, m if counted else 0))
        return out


class Steps(Held):
    """A GOAL OF MORE THAN ONE MOVE, SERVED A STEP AT A TIME (the head, the kind `steps`): `held`, with the ways `advance`, `nearer` and
    `attack` read as a number that says how far along the goal is."""
    name = "steps"
    ways = READ + NOT_READ

    def _words(self) -> list:
        return sorted({r[3] for r in self.every()} | {BEARS})

    @staticmethod
    def forward(side: str, rank: str) -> int:
        """CHESS, named: the ranks a unit of `side` stands forward of its own first rank."""
        return int(rank) - 1 if side == "white" else 8 - int(rank)

    def places(self, word: str, row: tuple) -> list:
        """[(file, rank)] of a row of `word`, by its signature: every `file` column with the `rank` column that follows it (two files
        before one rank are two places of that rank: a pair of pawns abreast)."""
        out, files = [], []
        for sort, v in zip(self._k.sorts(word), row):
            if sort == "file":
                files.append(v)
            elif sort == "rank":
                out += [(f, v) for f in files]
                files = []
        return out

    def _number(self, way: str, got: dict, word: str, whom: str, us: str) -> int:
        rows = [r for r in got[word] if r[:1] == (whom,)]
        if way == "advance":
            return sum(self.forward(whom, r) for row in rows for f, r in self.places(word, row))
        if way == "nearer":   # the one number column of the row (`distance`: the letter d and a count)
            k = self._k.sorts(word).index("distance")
            return min((int(row[k].lstrip("d")) for row in rows), default=0)
        if way == "attack":
            at = {p for row in rows for p in self.places(word, row)}
            return sum(1 for b in got[BEARS] if b[0] == us and (b[3], b[4]) in at)
        return len(rows)


def planner(kind) -> Planner | None:
    if isinstance(kind, Planner):
        return kind
    if kind not in PLANNERS:
        raise ValueError(f"no planner `{kind}`: {PLANNERS}")
    return None if kind == "none" else Advice() if kind == "advice" else Held() if kind == "held" else Shown() if kind == "shown" else Steps() if kind == "steps" else Wishes()
