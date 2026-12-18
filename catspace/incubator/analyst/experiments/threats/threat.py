"""THE DOOR OF A THREAT and what is written once over any kind of it (branch `threats`, 2026-12-18; SYSTEM_SPEC 9, "WHAT A THREAT IS: A FORCED CHANGE OF THE
EXPECTED SCORE"; Kaveh: "I want the threat to be like a class where we can slot in different definitions of threat").

INTERFACE (written before the bodies).
  `Class`        how a position stands for a side, the classes people use: lost, clearly worse, slightly worse, equal, slightly better, clearly better, winning.
  `Fall`         how far the standing of a side moves if a threat is not answered: `steps` classes down, and where the kind can say them the class before
                 and after and the expected score before and after. A kind says only what it can: a field it cannot say is None, never made up.
  `Threat`       one threat against a side: its fall, the line, why the line stops, the moves that answer it (None: this kind cannot say), the fact behind
                 it (None: not explained), and the kind that said it.
  `Context`      what a kind is handed: the position, its ply in the line, the knowledge store (read) and the analysis store (read). ALWAYS both stores;
                 an empty store is the case of none (one path, not two).
  `ThreatKind`   THE DOOR: `standing(ctx, against) -> list[Threat]`, the threats that stand against `against` now, that is, what the other side would do
                 with the move. A kind RETURNS threats and writes nowhere; the analysis is the one writer of its store.
WRITTEN ONCE, over any kind: `made_by` (the threats a move makes), `safe_moves`, `zugzwang`, `hardness`. A new kind has them for nothing.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Protocol

import chess


class Class(enum.IntEnum):
    LOST = -3
    CLEARLY_WORSE = -2
    SLIGHTLY_WORSE = -1
    EQUAL = 0
    SLIGHTLY_BETTER = 1
    CLEARLY_BETTER = 2
    WINNING = 3

    def said(self) -> str:
        return self.name.lower().replace("_", " ")


@dataclass(frozen=True)
class Fall:
    steps: int | None                 # how many classes down; None: the kind cannot say
    before: Class | None = None
    after: Class | None = None
    expected_before: float | None = None
    expected_after: float | None = None

    def size(self) -> int:
        return self.steps or 0

    def said(self) -> str:
        if self.before is not None and self.after is not None:
            e = "" if self.expected_before is None else f" (expected score {self.expected_before:.2f} to {self.expected_after:.2f})"
            return f"{self.before.said()} to {self.after.said()}{e}"
        return "cannot say" if self.steps is None else f"{self.steps} classes down" + (f", to {self.after.said()}" if self.after is not None else "")


class Stop(enum.Enum):
    GOAL = "the goal is obtained"
    NOTHING_ANSWERS = "the defender has no move that answers"
    NO_LONGER_FORCED = "the line is no longer forced"
    NOT_DECIDED = "not decided: a limit of cost was met"
    CANNOT_SAY = "this kind does not say why its line stops"


@dataclass(frozen=True)
class Threat:
    against: bool                     # the side it stands against (chess.WHITE or chess.BLACK)
    fall: Fall
    line: tuple[str, ...]             # the continuation, moves by name, the attacker first
    stops: Stop
    answers: tuple[str, ...] | None   # the moves of `against` that answer it; None: this kind cannot say (or it is not their move)
    because: str | None               # the fact behind it; None: not explained
    kind: str


@dataclass
class Context:
    board: chess.Board
    ply: int
    knowledge: object                 # stores.Knowledge, read only
    store: object                     # stores.AnalysisStore, read only for a kind
    parent: "Context | None" = None   # the position this one was reached from, where the line or a derived reading knows it

    def after(self, move: chess.Move) -> "Context":
        b = self.board.copy(stack=False)
        b.push(move)
        return Context(b, self.ply + 1, self.knowledge, self.store, self)


class ThreatKind(Protocol):
    name: str
    card: str   # what it reads, which numbers it uses, what it cannot see

    def standing(self, ctx: Context, against: bool) -> list[Threat] | None:
        """The threats that stand against `against` now. `[]`: nothing stands. `None`: THIS KIND CANNOT SAY here (never read as nothing)."""


# ------------------------------------------------------------------------------------------------------------ written once, over any kind

def greatest(threats: list[Threat] | None) -> int:
    return max((t.fall.size() for t in threats or []), default=0)


def made_by(kind: ThreatKind, ctx: Context, move: chess.Move) -> list[Threat]:
    """THE THREATS A MOVE MAKES: what stands against the other side after it and is greater than what stood before."""
    other = not ctx.board.turn
    before = greatest(kind.standing(ctx, other))
    return [t for t in kind.standing(ctx.after(move), other) or [] if t.fall.size() > before]


@dataclass
class MoveRead:
    move: str
    gained: int                       # the classes the move itself gained, by the knowledge store
    then: list[Threat] = field(default_factory=list)
    safe: bool | None = True          # None: the kind cannot say


def safe_moves(kind: ThreatKind, ctx: Context) -> list[MoveRead]:
    """THE SAFE MOVES of the side to move (Kaveh: "no safe moves left ... forcing the opponent to take a move that is bad for them"): after a safe move
    nothing stands against the mover with a greater fall than the move itself gained. Every real move is read; no pass is used."""
    me = ctx.board.turn
    rows = []
    for m in list(ctx.board.legal_moves):
        gained = ctx.knowledge.gain_of(ctx.board, m)
        after = ctx.after(m)
        if after.board.is_game_over():
            rows.append(MoveRead(ctx.board.san(m), gained, [], True))
            continue
        then = kind.standing(after, me)
        rows.append(MoveRead(ctx.board.san(m), gained, then or [], None if then is None else greatest(then) <= gained))
    return rows


def zugzwang(kind: ThreatKind, ctx: Context, rows: list[MoveRead] | None = None) -> str:
    """How the side to move stands for having to move: `zugzwang` (no safe move, and nothing would stand were a pass allowed), `a threat that stands`
    (no safe move, and a pass would not help), `has a safe move`, or `no legal move`."""
    rows = safe_moves(kind, ctx) if rows is None else rows
    if not rows:
        return "no legal move"
    if any(r.safe for r in rows):
        return "has a safe move"
    if any(r.safe is None for r in rows):
        return "cannot say"
    return "a threat that stands" if kind.standing(ctx, ctx.board.turn) else "zugzwang"


def hardness(threat: Threat, legal: int) -> float | None:
    """HOW HARD A THREAT IS TO ANSWER: the share of the side's moves that do NOT answer it. None: the kind cannot say."""
    if threat.answers is None or legal == 0:
        return None
    return 1.0 - len(threat.answers) / legal
