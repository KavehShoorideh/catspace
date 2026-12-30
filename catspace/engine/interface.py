"""THE ENGINE'S INTERFACE: `Engine`, `Session`, THE LOOP AS A DOOR, THE SLOTS (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47);
the head of `catspace/engine/__init__.py` says how it is called and that nothing else is the interface).

WHAT IT IS. Two things a caller can do with a position, and one object for doing them step by step:
  `Engine.analyse(fen, seconds=None, on_event=None, moves=()) -> record`   ANALYSIS MODE. `moves` (UCI) are first applied to `fen`, so
        that the position read comes WITH ITS PAST (stage AP: a position is given as a sequence of moves; the record says the past).
        The position is read (to its end where `seconds` is None, else
        for that long) and the record `reading/1` is given back; `on_event` gets each event as the reading goes on.
  `Engine.play(fen, against="self", seconds=5, most=200, engine_plays=None, on_event=None) -> record`   GAME MODE. The engine plays on from
        the position, `seconds` a move, until the rules end the game or `most` moves were made; the record `game/1`.
  `Engine.take(fen, moves=()) -> Session`   a position taken in with no knowledge of what came before; `session.apply(move)` applies a legal move of
        either side and carries what is known; `session.read(...)` reads the position now; `session.move(...)` reads it and plays the move.
  `session.ponder(seconds=None, on_event=None, stop=None) -> record`   WHILE THE OTHER SIDE IS TO MOVE (stage AQ; SYSTEM_SPEC 9, (54)): the
        position after each of its replies is read and kept; the record `conditionals/1` (if they play this, we play that). The reading
        after their move then asks nothing where it was read. In game mode this runs while the other side is asked (`ponder=True`).
What comes out is always the formats of `reading.py` and nothing else.

THE ENGINE IS AN ABSTRACT CLASS (stage AK; Kaveh 2026-12-25: "an engine should be an abstract kind of class"). `Engine` holds what every
engine does the same way (`take`, `analyse`, `play`) and leaves ONE thing to its kinds: `reader(fen)`, what reads a position and gives a
move. `engine(loop="by_questions", **options)` makes one by its name in `LOOPS`; `Engine` itself cannot be made.
THE LOOP IS A DOOR, `LOOPS`, each kind a class of `Engine`:
  `by_questions`  THE ENGINE, AND THE DEFAULT SINCE 2026-12-27 (roadmap item R1; SYSTEM_SPEC 9, 'DERIVED FACTS', (60)). Kaveh 2026-12-25:
                  "let's look at the threats ... the most immediate threats. And if we see a high value immediate threat, we focus on
                  that ... two decisions. One is ... what is the next question to ask, and then 2 is how deep to go on that question
                  ... 2 layers of proposers". BUILT (`by_questions.py`) with a first kind in every slot but `say`: it reads threats of
                  order 0 and 1 and no further, so it plays what is safe and finds no goal of ours more than two moves off. It is the
                  one `catspace/engine/measure.py` measures, and it plays a whole game to its end.
  `as_built`      the move loop as it was built (`catspace/engine/explain/move_loop.py`, `Analysis`): its stages in a fixed order, cheapest
                  first. KEPT BEHIND THE DOOR, the default until 2026-12-27. WHY NOT: nothing in it decides what to ask next or how far
                  to go, one stage of its ten is made from the table of facts (`tests/test_reading.py`), and stages AK to AT built and measured
                  the other loop, not this one. (It lived under a folder of experiments until 2026-12-27, roadmap R2.)

THE SLOTS of the loop by questions (`SLOTS`: what each takes and gives, and the kind in it; the loop itself is `by_questions.py`):
    topics = slot THREATS(position)              # the first look: both sides, orders 0 and 1; what is raised
    loop:
        words = slot PROPOSE(topics, the move in hand)     # EVERY topic its own word: spend, wait, or no with the reason
        none told spend: done thinking
        slot ASK(the topic told spend)           # its next question; what is learned is kept on the topic
    move = slot CHOOSE(what was read)            # with the topics it rests on
    where more than one move stands: slot PLAN(position) names the plan of each side; slot EXECUTE orders the standing moves
        that serve it and asks WHAT IF of each (the tactics on the move, their reply by our tactics reading, the plan after it)
    every step an event of `reading/1`; the words from slot SAY
A slot is filled by a KIND behind its own door; the kind before is kept with its why-not.
A SLOT WHOSE APPROACH IS NOT SETTLED HAS A WRITTEN CONTRACT AND TAKES A KIND FROM OUTSIDE (2026-12-28, roadmap R22; (69), (70); AGENTS.md
rule 14): `SLOTS[name]["contract"]` names the class a kind is an object of, `"kinds"` the kinds there are (the first is the one asked),
`"option"` the option of `engine(...)` that takes a name of them or such an object, `"given": True` that the loop calls the slot only
through the contract. So `engine(further=MyHowFar())` puts a learned rule of how far to read in the place of the fixed number, and the
loop is not touched. The contracts: `catspace/engine/slots.py` (where, how far, a position come back, which moves stand, the order
of their replies) and `catspace/engine/plans.py` (the plan). `given: False`: one kind, inside the loop; said of each.

Takes: a position as text (FEN), moves in the board's writing (UCI). Gives: dicts of plain values. Who calls: `__main__.py`, a front end,
`tests/test_engine.py`. THE OTHER SIDE in game mode is a door too, `AGAINST`: `self` (the engine plays both sides), `stdin` (a person types
a move), `stockfish` (the outside program, for measuring only; it never enters a decision of ours).
INVENTED numbers, named: 5 seconds a move and 200 moves at most in game mode, 0.2 s a move for the outside program.
"""
from __future__ import annotations

import sys
import threading
from abc import ABC, abstractmethod

import chess

from catspace.engine import reading as RD

SECONDS, MOST, OUTSIDE_SECONDS = 5.0, 200, 0.2   # INVENTED (the head)
PONDER_JOIN = 60.0   # INVENTED: the most the play waits for the pondering to stop once their move is in (one reply's reading, milliseconds)

# THE SLOTS (the head). `state`: EMPTY (no kind is slotted in the loop by questions), and the piece that exists for it and where it lives.
# `contract`, `kinds`, `option`, `given`: the head. The table is printed into `docs/ENGINE_INVENTORY.md` by `inventory.py`.
SLOTS = {
    "threats": {
        "takes": "a position, a side, an order (0: it obtains the goal in one move; 1: it threatens to, were the other side to pass)",
        "gives": "questions: (name, side, order, the most at stake), and the rows of the table already answered on the way",
        "state": "FILLED: lambda", "exists": "the lambda search standing alone: every threat of order 0 and 1, two own moves, both sides",
        "contract": None, "kinds": ("lambda",), "option": None, "given": False,
        "where": ["catspace/engine/lambda_search.py", "rust/threats_reader/src/lambda.rs", "rust/threats_reader/src/reader.rs"]},
    "propose": {
        "takes": "every topic raised, with what is known of each, and the move in hand",
        "gives": "for EVERY topic its own word: spend, wait, or no, with the reason; no topic told spend: the thinking is done",
        "state": "FILLED: bstar", "exists": "every move a claim with two bounds; prove best, disprove rest, separation ends the reading (B*, matched at the root); the kind before, `plain`, kept behind the door; `all` asks everything and `listed` replays a list, to judge another kind; the log of bets and the right trace, read by nothing yet",
        "contract": "catspace.engine.slots.Proposer", "kinds": ("bstar", "plain", "all", "listed"), "option": "proposer", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py", "catspace/engine/outcomes.py", "catspace/engine/hinges.py", "catspace/engine/right_trace.py"]},
    "ask": {
        "takes": "a topic and its next question",
        "gives": "what is learned, kept on the topic: the moves that meet a threat and what each gives up; what follows them; what a gain leaves",
        "state": "FILLED: lambda", "exists": "three questions answered by the lambda search after each move of ours; the one table of facts is not asked yet",
        "contract": None, "kinds": ("lambda",), "option": None, "given": False,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/lambda_search.py", "rust/threats_reader/src/facts.rs"]},
    "how_far": {
        "takes": "the reader (the position, the bounds of every move, what was read after a move) and a move of ours",
        "gives": "within how many own moves of the other side the move is asked what they force: at first, and once the reading stands on it (or that it is not asked again); and to how many of our own moves what a check or a threat of ours forces is read",
        "state": "FILLED: both_three", "exists": "fixed numbers: every move within two of their moves, the move the reading stands on within three, and what a check or a threat of ours forces within three of our own moves (roadmap R7; the default since 2026-12-29, Kaveh's word on D15); `hand_three`, our own forcing moves within two, the default before, kept; `two_moves`, no move asked further, kept; nothing here is learned, and a rule that says where the depth is worth its positions is another kind",
        "contract": "catspace.engine.slots.HowFar", "kinds": ("both_three", "hand_three", "two_moves"), "option": "further", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py", "catspace/engine/lambda_search.py"]},
    "keeps": {
        "takes": "the reader (the position), a move of ours, what the other side obtains at once after it and what it forces within its moves after it",
        "gives": "what the move keeps, in pawns: the lower bound the choice rests on",
        "state": "FILLED: taken", "exists": "what the move takes off the board less the larger of the two (roadmap R7 step 2); `taken_pure`, their taking by the exchange on its place alone, measured worse, kept; `taken_max`, the bounds of a move that threatens as they were, kept; `taken_sum`, less both, kept; `stake`, the reader's stake less both, the only kind until 2026-12-29, kept: it counted what they take back twice; nothing here is learned",
        "contract": "catspace.engine.slots.Keeps", "kinds": ("taken", "taken_pure", "taken_max", "taken_sum", "stake"), "option": "taking", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py", "catspace/engine/lambda_search.py"]},
    "choose": {
        "takes": "a position and what is known",
        "gives": "a move, what chose it, and the names of the rows it rests on",
        "state": "FILLED: from_topics", "exists": "of the moves read, the one that keeps most; its equals counted; the topics it rests on named",
        "contract": None, "kinds": ("from_topics",), "option": None, "given": False,
        "where": ["catspace/engine/by_questions.py"]},
    "again": {
        "takes": "the position with the moves of the game",
        "gives": "the legal moves whose promise is spent: after them a position stands that stood before in this game",
        "state": "FILLED: promise_spent", "exists": "the moves that bring a position back are found by the board's own count; what such a move threatens leaves its upper bound and a move that goes somewhere new is preferred (roadmap R16); `blind`, the past not read, kept",
        "contract": "catspace.engine.slots.Again", "kinds": ("promise_spent", "blind"), "option": "again", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py"]},
    "plan": {
        "takes": "a position where the tactics leave more than one move standing, with the moves made",
        "gives": "the plan of each side in words, who is first, and the margin: the moves their nearest plan needs less the moves ours needs",
        "state": "FILLED: advice", "exists": "the goals of a side named from the sayings of the advice file that speak, a move serving or hurting each (the default since 2026-12-29, Kaveh's word on D9: ahead of `wishes` head to head, not told apart against the outside program, a small part of its time); `wishes`, the nearest wish of a side (a unit that falls once the units that can arrive bear on it, such a unit that cannot run, a square by the king), the default before, kept behind the door; `held` and `shown` are `advice` with a record and with a learned list; a planner may be given from outside; `steps`, `held` with the goals of several moves read a step at a time (the ways `advance`, `nearer`, `attack`), behind the door, its reading still to be mended (roadmap R6 step 3)",
        "contract": "catspace.engine.plans.Planner", "kinds": ("advice", "none", "wishes", "held", "shown", "steps"), "option": "planner", "given": True,
        "where": ["catspace/engine/plans.py", "catspace/engine/explain/plan_wide.py"]},
    "standing": {
        "takes": "the legal moves in the rules' order, the two bounds of each, the move in hand, the moves whose promise is spent",
        "gives": "the moves the plan may pick among, the move in hand among them",
        "state": "FILLED: as_promising", "exists": "a move stands where it could keep as much as the move in hand could and is not shown to keep less; `not_shown_worse` kept",
        "contract": "catspace.engine.slots.Standing", "kinds": ("as_promising", "not_shown_worse"), "option": "standing", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py"]},
    "execute": {
        "takes": "the plan, the standing moves with their bounds",
        "gives": "the standing moves that serve the plan in order, and of each tried: what the tactics say of it, their reply, the margin after it, kept or dropped; the first kept is the move",
        "state": "FILLED: what_if", "exists": "the greater margin first, then the greater threat; the reply of the other side is our own tactics reading made for them; a move is kept where the plan outlasts the reply",
        "contract": None, "kinds": ("what_if",), "option": None, "given": False,
        "where": ["catspace/engine/by_questions.py"]},
    "replies": {
        "takes": "the position with the other side to move, while it thinks",
        "gives": "its legal moves, each once, in the order their answers are read ahead",
        "state": "FILLED: by_stake", "exists": "its own first look: what it obtains at once heaviest first, then what it threatens, its checks, the rest; the chance of a reply is held flat, a learned chance is another kind",
        "contract": "catspace.engine.slots.Replies", "kinds": ("by_stake",), "option": "replies", "given": True,
        "where": ["catspace/engine/by_questions.py", "catspace/engine/slots.py"]},
    "say": {
        "takes": "rows of the table",
        "gives": "the words a person knows for them and where each word is defined",
        "state": "EMPTY", "exists": "the table of words; 39 concepts and the king's frame as rule text",
        "contract": None, "kinds": (), "option": None, "given": False,
        "where": ["catspace/engine/explain/vocabulary.py", "rules/derived/chess_frame.gdl", "rules/derived/chess_concepts.gdl"]},
}


AGAINST = ("self", "stdin", "stockfish")


def ended(board: chess.Board):
    """THE END OF A GAME, ONE RULE FOR EVERY RUNNER (2026-12-27, roadmap R16; SYSTEM_SPEC 9, (65)): the outcome, or None while the game
    goes on. The ends the rules give by themselves (mate, stalemate, too little material, five times, seventy-five moves), and the two
    draws a player may claim ONCE THEY ARE ON THE BOARD: the position has stood three times; fifty moves are complete. NOT an end: a
    position from which some move WOULD bring the third time. Until this rule the runners asked the library whether a draw "may be
    claimed", which is already true there, so games were scored drawn before the side to move had chosen (found by the review of
    2026-12-27: in a match, all 26 games counted as drawn by repetition had no position standing three times)."""
    out = board.outcome(claim_draw=False)
    if out is not None:
        return out
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


class Session:
    """A POSITION TAKEN IN AND CARRIED. Made by `Engine.take`."""

    def __init__(self, reader):
        self._r = reader          # the kind of `LOOPS`: `.board`, `.apply(move)`, `.read(limit, on_event) -> turn` with `.record()` and `.move`

    @property
    def fen(self) -> str:
        return self._r.board.fen()

    @property
    def white_to_move(self) -> bool:
        return self._r.board.turn

    @property
    def over(self) -> bool:
        return ended(self._r.board) is not None

    @property
    def result(self) -> str:
        """`1-0`, `0-1`, `1/2-1/2`, or `*` while the game goes on (the one rule `ended`)."""
        out = ended(self._r.board)
        return "*" if out is None else out.result()

    def legal(self) -> list:
        return [m.uci() for m in self._r.board.legal_moves]

    def apply(self, move: str) -> dict:
        """A legal move of the side to move applied; what is known is carried. The move both ways. Not legal: ValueError."""
        mv = RD.move(self._r.board, move) if chess.Move.from_uci(move) in self._r.board.legal_moves else None
        self._r.apply(move)
        return mv

    def read(self, seconds: float | None = None, on_event=None) -> dict:
        """The reading of the position now, for the side to move: the record `reading/1`. `seconds` None: to its end."""
        return self._r.read(seconds, on_event).record()

    def move(self, seconds: float | None = SECONDS, on_event=None) -> dict:
        """The position read and the move played; the record of the reading. A game that is over: its record, nothing played."""
        turn = self._r.read(seconds, on_event)
        if turn.move:
            self._r.apply(turn.move)
        return turn.record()

    @property
    def ponders(self) -> bool:
        """Whether this kind of loop reads the other side's replies ahead (the loop by questions does; the loop as built does not)."""
        return hasattr(self._r, "ponder")

    def ponder(self, seconds: float | None = None, on_event=None, stop=None) -> dict:
        """WHILE THE OTHER SIDE IS TO MOVE (stage AQ; SYSTEM_SPEC 9, (54)): the position after each of its replies read, each given as
        a conditional (if they play this, we play that) and kept, so that the reading after their move asks nothing where it was
        read. To its end, or for `seconds`, or until `stop()` is true. The record `conditionals/1`. A kind with no memory: ValueError."""
        if not self.ponders:
            raise ValueError("this kind of loop reads nothing ahead")
        return self._r.ponder(seconds, on_event, stop)

    @property
    def foreseen(self) -> dict | None:
        """Of the last move applied, where its position was pondered on: was it read, its place in the order, of how many."""
        return getattr(self._r, "last_foreseen", None)


class Engine(ABC):
    """THE ENGINE (the head): abstract. A kind gives `reader`; everything a caller uses is here and is the same for every kind."""

    name = ""

    def __init__(self, **options):
        self.options = options

    @abstractmethod
    def reader(self, fen: str):
        """What reads a position, for this kind: an object with `.board`, `.apply(move)`, and `.read(limit, on_event)` giving a turn
        with `.move` and `.record()`."""

    def take(self, fen: str, moves=()) -> Session:
        """A position taken in; `moves` (UCI) are applied to it in order, so the session knows its past (stage AP; Kaveh 2026-12-25:
        "we can assume we'll always be working with sequences of moves so that we know what the past is")."""
        s = Session(self.reader(fen))
        for m in moves:
            s.apply(m)
        return s

    def analyse(self, fen: str, seconds: float | None = None, on_event=None, moves=()) -> dict:
        return self.take(fen, moves).read(seconds, on_event)

    def play(self, fen: str, against: str = "self", seconds: float = SECONDS, most: int = MOST, engine_plays: list | None = None, on_event=None, ask=None, ponder: bool = True) -> dict:
        """GAME MODE (the head). `engine_plays`: the sides the engine plays, by default both against `self`, else the side to move at
        the start. `ask(session) -> uci`: the other side's move, in place of the kind of `AGAINST` (a front end, a test).
        `ponder` (stage AQ): while the other side is asked for its move its replies are read ahead, where the kind of loop can
        (`Session.ponders`); the pondering is stopped when the move is in, and the `applied` event says whether it was foreseen."""
        if against not in AGAINST:
            raise ValueError(f"no other side `{against}`: {AGAINST}")
        s = self.take(fen)
        ours = engine_plays or (["white", "black"] if against == "self" and ask is None else ["white" if s.white_to_move else "black"])
        events, outside = [], None

        def emit(e: dict) -> None:
            events.append(e)
            if on_event is not None:
                on_event(e)

        def other() -> str:
            if not (ponder and s.ponders):
                return their_move()
            they_moved = threading.Event()
            # a board of its own: the session's is asked for the position by whoever gives their move
            th = threading.Thread(target=lambda: s.ponder(None, emit, they_moved.is_set), daemon=True)
            th.start()
            try:
                return their_move()
            finally:
                they_moved.set()
                th.join(PONDER_JOIN)   # one reply's reading at most is still going

        def their_move() -> str:
            nonlocal outside
            if ask is not None:
                return ask(s)
            if against == "stdin":
                while True:
                    typed = sys.stdin.readline()
                    if not typed:
                        raise EOFError("no move was typed")
                    if typed.strip() in s.legal():
                        return typed.strip()
                    print(f"not a legal move here; one of: {' '.join(s.legal())}", file=sys.stderr, flush=True)
            if against == "stockfish":
                import chess.engine
                outside = outside or chess.engine.SimpleEngine.popen_uci("stockfish")
                return outside.play(chess.Board(s.fen), chess.engine.Limit(time=OUTSIDE_SECONDS)).move.uci()
            raise ValueError("the engine plays one side against `self`: give `ask`, or let it play both")

        emit(RD.start(fen, ours, against))
        made, why = 0, "the rules"
        try:
            while not s.over:
                if made >= most:
                    why = f"{most} moves were made"
                    break
                if ("white" if s.white_to_move else "black") in ours:
                    rec = s.move(seconds, emit)
                    emit(RD.applied("engine", rec["move"], s.fen))
                else:
                    mv = s.apply(other())
                    emit(RD.applied("other", mv, s.fen, s.foreseen))
                made += 1
        finally:
            if outside is not None:
                outside.quit()
        emit(RD.over(s.result, why))
        return RD.fold_game(events)


class AsBuilt(Engine):
    """The move loop as it was built (the head, `as_built`; kept behind the door with its why-not). With no planner and no player unless they are given."""

    name = "as_built"

    def reader(self, fen: str):
        # the one place the engine reaches the move loop as it was built; it leaves when the loop by questions chooses its own move
        from catspace.engine.explain import move_loop as M
        return M.Analysis.take(fen, **{"planner": "none", **self.options})


class ByQuestions(Engine):
    """THE ENGINE: the loop by questions, as far as it is built (the head, `by_questions`; `by_questions.py`)."""

    name = "by_questions"

    def reader(self, fen: str):
        from catspace.engine.by_questions import Questions
        return Questions(fen, **self.options)


LOOPS = {"by_questions": ByQuestions, "as_built": AsBuilt}
DEFAULT = "by_questions"   # THE ENGINE (the head; roadmap item R1, 2026-12-27)


def engine(loop: str = DEFAULT, **options) -> Engine:
    """An engine by the name of its loop (`LOOPS`); with no name, THE engine (`DEFAULT`)."""
    if loop not in LOOPS:
        raise ValueError(f"no loop `{loop}`: {sorted(LOOPS)}")
    return LOOPS[loop](**options)
