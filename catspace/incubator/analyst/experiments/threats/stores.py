"""THE TWO STORES (branch `threats`, 2026-12-18; Kaveh: "we should have two stores ... One is our store of general chess knowledge, and then the other is
the store of the analysis"; "I like keeping the things separate").

INTERFACE (written before the bodies).
  `Knowledge`       what is known of the game in general; it outlives an analysis. READ by every kind, through QUESTIONS (never its tables): `class_of`
                    (the class of an expected score), `fall_of` (what an event does: mate, material lost), `gain_of` (the classes a move itself gains).
                    WRITTEN BY LEARNING ONLY: an analysis never writes here. On day one its content is by hand and INVENTED (`limits.py`); a learned
                    store answers the same questions.
  `AnalysisStore`   one line of moves: the position at each ply and every threat found there. WRITTEN BY THE ANALYSIS ONLY (`put`); a kind may read it
                    (`at`). It also holds THE FACTS of each ply (`facts`): what the draw by having no move and the mate are made of
                    for each side there, a fact carried from the ply before where the move did not touch it. `history` says of each threat what the move then played did with it; that is the row the learning reads later.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.threat import Class, Fall, Threat


class Knowledge:
    """THE KNOWLEDGE STORE of day one: two small tables by hand, both INVENTED and named in `limits.py`."""

    card = "by hand, invented: the edges of the classes on the expected score, and how many classes an event moves a side"

    def class_of(self, expected: float) -> Class:
        """The class of an expected score in [0, 1] for a side."""
        for edge, cls in L.CLASS_EDGES:
            if expected >= edge:
                return Class(cls)
        return Class.LOST

    def fall_of(self, stake: int) -> Fall:
        """What it does to a side that the other side obtains `stake` (the reader's unit: `MATE`, or pawns of material)."""
        if stake >= R.MATE:
            return Fall(steps=len(Class) - 1, after=Class.LOST)
        for worth, steps in L.CLASSES_BY_MATERIAL:
            if stake >= worth:
                return Fall(steps=steps)
        return Fall(steps=0)

    def above_equal_by_material(self, board: chess.Board, side: bool) -> int:
        """How many classes above equal `side` stands, by material alone (material is evidence of the expected score, not the value)."""
        worth = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
        balance = sum(w * (len(board.pieces(p, side)) - len(board.pieces(p, not side))) for p, w in worth.items())
        return self.fall_of(balance).size() if balance > 0 else 0

    def gain_of(self, board: chess.Board, move: chess.Move) -> int:
        """The classes a move itself gains for its mover (what it takes and keeps, or mate)."""
        return self.fall_of(R.stake_of(board, move)).size()


@dataclass
class Row:
    ply: int
    kind: str
    threat: Threat


@dataclass
class AnalysisStore:
    positions: list[chess.Board] = field(default_factory=list)   # the position before each ply, and the last
    played: list[str] = field(default_factory=list)              # the move played at each ply, by name
    rows: list[Row] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)              # at each ply: what each change of state is made of there (`requirements.py`)
    carried: int = 0                                             # the facts that stayed from the ply before, not read again
    read_again: int = 0

    def put_facts(self, ply: int, facts: dict) -> None:
        """THE ONE WRITER is the analysis. `facts`: (`no move` or `mate`, side) -> the fact."""
        assert ply == len(self.facts)
        self.facts.append(facts)

    def put(self, ply: int, kind: str, threats: list[Threat]) -> None:
        """THE ONE WRITER is the analysis."""
        self.rows.extend(Row(ply, kind, t) for t in threats)

    def at(self, ply: int, kind: str | None = None, against: bool | None = None) -> list[Threat]:
        return [r.threat for r in self.rows if r.ply == ply and (kind is None or r.kind == kind) and (against is None or r.threat.against == against)]

    def history(self) -> list[tuple[Row, str]]:
        """Of each threat, what the move then played did with it: `answered` / `not answered` (the side it stood against moved), `carried out` / `not
        carried out` (the attacker moved), `cannot say` (the kind gave no answers), `the line ends here`."""
        out = []
        for r in self.rows:
            if r.ply >= len(self.played):
                out.append((r, "the line ends here"))
                continue
            move, mover = self.played[r.ply], self.positions[r.ply].turn
            if mover == r.threat.against:
                said = "cannot say" if r.threat.answers is None else ("answered" if move in r.threat.answers else "not answered")
            else:
                said = "carried out" if r.threat.line and r.threat.line[0] == move else "not carried out"
            out.append((r, said))
        return out
