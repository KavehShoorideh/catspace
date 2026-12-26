"""THE LOOP BY QUESTIONS, ITS FIRST STEP (2026-12-25, stage AK; SYSTEM_SPEC 9, 'DERIVED FACTS', (47), (48); Kaveh: "one iteration of the
engine should therefore start with the lambda search of order 0 and 1").

What it is: the kind `by_questions` of the engine's loop (`interface.py`, `LOOPS`), as far as it is built. ONE ITERATION today:
  (1) the slot `threats`, FILLED by the kind `lambda`: `lambda_search.look`, both sides, orders 0 and 1, two own moves. Said as one
      stage, `threats`, heaviest first: what must be met or is lost at once, what we obtain at once, what we threaten, what they threaten.
  (2..) the slots `next_question`, `how_deep`, `ask` are EMPTY: nothing is asked beyond the first look.
  (last) the slot `choose` is EMPTY: NOTHING CHOOSES. A move is always in hand, so the first legal move is given, and the record says in
      plain words that nothing chose it (`by`: `unchosen`). It is not a move to play; it is there so that the loop runs end to end.
Takes: a position (`Questions(fen)`), then `apply(move)` and `read(limit, on_event)` as every kind of `LOOPS`. Gives: what the engine's
`Session` needs: `.board`, and from `read` a turn with `.move` and `.record()` (the fold of the events of `reading/1`).
Who calls: `interface.ByQuestions`. NOT IN IT, said: the limit of time is not read (the first look takes milliseconds); nothing is
carried from move to move; the threats are not yet rows of the one table, so the stage says `not from the table`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

from catspace.engine import lambda_search as LS
from catspace.engine import reading as RD

NOT_READ = ["anything beyond the first look: threats of order 0 and 1, two own moves", "which move to play: the slot `choose` is empty",
            "a threat of an order above 1", "the count of fifty moves and a position come back"]
LISTS = (("must_meet", "must be met, or it is lost at once"), ("can_take", "we obtain at once"), ("can_threaten", "we threaten"), ("they_threaten", "they threaten, were we to pass"))


@dataclass
class Turn:
    move: chess.Move
    events: list = field(default_factory=list)

    def record(self) -> dict:
        return RD.fold(self.events)


class Questions:
    def __init__(self, fen: str):
        self.board = chess.Board(fen)

    def apply(self, move) -> "Questions":
        m = move if isinstance(move, chess.Move) else chess.Move.from_uci(move)
        if m not in self.board.legal_moves:
            raise ValueError(f"`{m.uci()}` is not a legal move of the position")
        self.board.push(m)
        return self

    def read(self, limit: float | None = None, on_event=None) -> Turn:
        b, ev, began = self.board, [], time.time()

        def emit(e: dict) -> None:
            ev.append(e)
            if on_event is not None:
                on_event(e)

        emit(RD.begin(b, limit, None, NOT_READ))
        if b.is_game_over():
            emit(RD.end(None, "over"))
            return Turn(chess.Move.null(), ev)
        # (1) THE SLOT `threats`, the kind `lambda`
        t = time.time()
        look = LS.look(b.fen())
        said = ("we are in check; " if look["in_check"] else "") + "; ".join(f"{words}: " + (", ".join(LS.said(r) for r in look[key]) or "nothing") for key, words in LISTS)
        emit(RD.stage("threats", time.time() - t, said, moves=[RD.move(b, r["move"]) for r in look["can_take"] + look["can_threaten"]],
                      slot="threats", kind="lambda", own_moves=look["moves"], **{k: look[k] for k in ("order", "in_check", "made", "fused", *[key for key, _ in LISTS])}))
        # (last) THE SLOT `choose` IS EMPTY: a move in hand that nothing chose
        first = next(iter(b.legal_moves))
        emit(RD.available(time.time() - began, RD.move(b, first), "the first legal move: no slot chooses yet"))
        emit(RD.stage("the choice", 0.0, f"{b.san(first)}, the first legal move: the slot `choose` is empty and nothing chose it", moves=[RD.move(b, first)], slot="choose", kind=None))
        emit(RD.end(RD.move(b, first), "unchosen"))
        return Turn(first, ev)
