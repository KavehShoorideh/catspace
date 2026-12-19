"""THE FACTS OF A POSITION that a macro state is made of (branch `macro-states`, 2026-12-18; Kaveh: "The minimum set of facts that are describable in
English that can represent the chances of the position"; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS").

INTERFACE (written before the body).
  `FACTS`               the facts in order, each (key, how it is said in English). Every fact is a whole number read by rule from the position alone.
  `facts(b, vocabulary=None) -> list`
                        the facts of `b`, in the order of `FACTS`, from the side of THE MOVER (the side to move) and THE OTHER side.
  `names(vocabulary) -> list`
                        THE VOCABULARY IS A DOOR (`limits.VOCABULARY`): "base" is the facts below; "concepts" joins the known concepts of chess
                        (`concepts.py`) after them, so the place of a base fact is the same in both. `FACTS` and `KEYS` are those of the kind set.
Who calls: `corpus.py` (many positions), `cells.py` (the names), and whatever asks the cell of a position.
Every fact comes from a piece that exists: the conditions of the draw by having no move and of mate (`threats/requirements.py`), what a move obtains at
once (`threats/threat_reader.stake_of`), the standard worths (`threats/limits.py`). The one fact read here is the passed pawn, by its definition: no pawn
of the other side ahead of it on its file or a file beside it.
NOT IN IT YET, named: the threats of order 1 and 2 by the lambda reader (seconds a position; here thousands of positions are read).
"""
from __future__ import annotations

import chess

from catspace.incubator.analyst.experiments.macro_states import concepts as C
from catspace.incubator.analyst.experiments.macro_states import limits as L
from catspace.incubator.analyst.experiments.threats import requirements as Q
from catspace.incubator.analyst.experiments.threats import threat_reader as R

NO_CHECK = 99       # `fewest answers to a check`: the side has no check
NO_PASSED = 9       # `steps to promotion`: the side has no passed pawn
CANNOT_SAY = -1     # the mover is in check, so the turn cannot be handed to the other side


def _per_side(who: str) -> list[tuple[str, str]]:
    return [(f"{who}_king_squares", f"squares the king of {who} can go to"),
            (f"{who}_free", f"units of {who} that can move"),
            (f"{who}_pawns_free", f"pawns of {who} that can move"),
            (f"{who}_checks", f"checks {who} has, with the move"),
            (f"{who}_answers", f"fewest answers to a check by {who} ({NO_CHECK}: no check; 0: mate)"),
            (f"{who}_takes", f"the most {who} takes at once, in pawns ({R.MATE}: mate)"),
            (f"{who}_to_promote", f"fewest steps to promotion of a passed pawn of {who} ({NO_PASSED}: none)")]


BASE: list[tuple[str, str]] = ([("material", "material, the mover less the other side, in pawns"),
                                 ("units", "the worth of the units that are not pawns or kings, both sides, in pawns"),
                                 ("in_check", "the mover is in check (1) or not (0)")]
                                + _per_side("the mover") + _per_side("the other side"))


def names(vocabulary: str) -> list[tuple[str, str]]:
    assert vocabulary in L.VOCABULARIES, vocabulary
    return BASE + (C.FACTS if vocabulary == "concepts" else [])


FACTS: list[tuple[str, str]] = names(L.VOCABULARY)
KEYS = [k for k, _ in FACTS]


def _passed_steps(b: chess.Board, side: bool) -> int:
    best = NO_PASSED
    theirs = b.pieces(chess.PAWN, not side)
    for sq in b.pieces(chess.PAWN, side):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        ahead = [t for t in theirs if abs(chess.square_file(t) - f) <= 1 and (chess.square_rank(t) > r if side else chess.square_rank(t) < r)]
        if not ahead:
            best = min(best, (7 - r) if side else r)
    return best


def _side(b: chess.Board, side: bool) -> list[int]:
    nm = Q.no_move(b, side)
    mt = Q.mate(b, side)
    if mt is None:
        checks, answers, takes = CANNOT_SAY, CANNOT_SAY, CANNOT_SAY
    else:
        checks, answers = len(mt.checks), (NO_CHECK if mt.missing is None else mt.missing)
        c = Q._to_move(b, side)
        takes = max((R.stake_of(c, m) for m in list(c.legal_moves)), default=0)
    if nm is None:   # the mover is in check: the other side's own moves cannot be read
        return [CANNOT_SAY, CANNOT_SAY, CANNOT_SAY, checks, answers, takes, _passed_steps(b, side)]
    return [len(nm.king_squares), nm.missing, len(nm.pawns), checks, answers, takes, _passed_steps(b, side)]


def facts(b: chess.Board, vocabulary: str | None = None) -> list[int]:
    me = b.turn
    worth = {p: w for p, w in R.WORTH.items() if p != chess.KING}
    mat = {s: sum(w * len(b.pieces(p, s)) for p, w in worth.items()) for s in (True, False)}
    units = sum(w * len(b.pieces(p, s)) for p, w in worth.items() if p != chess.PAWN for s in (True, False))
    base = [mat[me] - mat[not me], units, int(b.is_check())] + _side(b, me) + _side(b, not me)
    return base + (list(C.read(b).values()) if (vocabulary or L.VOCABULARY) == "concepts" else [])
