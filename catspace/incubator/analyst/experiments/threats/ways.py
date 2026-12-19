"""THE WAYS TO A GOAL AND WHAT EACH STILL NEEDS (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "A SUB-GOAL IS AN UNMET CONDITION OF A WAY TO A GOAL";
Kaveh: "I'm not sure I want a separate goal for promotion. We got to think of it as a sub-goal. So how do we break it into sub-goals?").

The goals stay two: mate and material. A goal is reached by a WAY; a way has CONDITIONS; a condition that does not hold is a SUB-GOAL. THE METHOD is
goal regression (Waldinger 1977) with the differences of means-ends analysis (Newell and Simon 1963); for chess the shape is that of PARADISE (Wilkins
1980). THIS FILE IS THE FIRST LAYER ONLY, for the goal MATERIAL: its two ways, their conditions, and for a taking each ONE change that would make it
hold. Nothing is searched and no move is decided: a sub-goal orders what is read and has no worth of its own.

THE TWO WAYS TO MATERIAL.
  TAKE a unit of the other side. Conditions: a unit of the attacker bears on its square; the exchange on that square (the piece that owns it:
      `threat_reader.exchange_gain`) leaves the attacker ahead.
  PROMOTE a pawn. Conditions, for every square on the pawn's file ahead of it up to the last rank: the square is FREE, and it is SAFE: the pawn standing
      there (a queen on the last rank), no taking of it leaves the other side ahead.

THE CHANGES THAT MAKE A CONDITION HOLD (the five; four are read here, the fifth, to GAIN A MOVE by a check or a threat, belongs to the reading):
  BEAR on a square, REMOVE A GUARD, FREE a square or a line, BLOCK a line.

INTERFACE (written before the body).
  `ways(b, attacker) -> list[Way]`   every way `attacker` has to material at `b`, whoever is to move. For each: `way` (TAKE or PROMOTE), `square` (where
        the unit to be taken, or the pawn, stands), `stake` in pawns, `steps` (moves of the attacker the way takes once every condition holds), `unmet`
        (the conditions that do not hold, each said in English), `fixes` (for TAKE: each ONE change that alone makes the way hold, with which of the
        changes above it is), and `missing`:
            TAKE      0: it holds; 1: one change makes it hold; 2: TWO OR MORE (not counted further).
            PROMOTE   the count of the conditions that do not hold (each needs at least one change; one change may serve two).
  `said(way) -> str`                 the way and what it still needs, in English.
Who calls: `explain/conditions.py` (beside the mistakes); later the reader, to order what it reads.
NOT IN IT, named: mate as a goal (its conditions are in `requirements.mate`); a pin (the exchange does not know one); the fixes of a pawn's path; a pawn
that promotes by a taking; who is nearer in a race (the count of steps is given, the other side's replies are not read); what the other side obtains
at once elsewhere (the race inside `stake_of`).
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.requirements import _NAME

TAKE, PROMOTE = "take", "promote"
BEAR, REMOVE_GUARD, FREE, BLOCK = "bear on a square", "remove a guard", "free a square or a line", "block a line"
TWO_OR_MORE = 2


@dataclass(frozen=True)
class Way:
    way: str
    square: int
    stake: int
    steps: int
    unmet: tuple[str, ...]
    fixes: tuple[tuple[str, str], ...]   # (which change, said)
    missing: int


def _unit(b: chess.Board, sq: int) -> str:
    return f"{_NAME[b.piece_type_at(sq)]} {chess.square_name(sq)}"


def _as(b: chess.Board, side: bool) -> chess.Board:
    """`b` with `side` to move: only what bears on what is read from it, so the turn is set and not handed over (a side in check stays readable)."""
    c = b.copy(stack=False)
    if c.turn != side:
        c.turn = side
        c.ep_square = None
    return c


def _gain(c: chess.Board, side: bool, sq: int):
    """the most the exchange on `sq` leaves `side` ahead by, `side` taking first (`c.turn == side`); None: nothing of `side` can take there"""
    best = None
    for f in c.attackers(side, sq):
        kind = c.piece_type_at(f)
        if kind == chess.KING and c.attackers(not side, sq):
            continue   # a king does not take onto a square still borne on
        promo = chess.QUEEN if kind == chess.PAWN and chess.square_rank(sq) in (0, 7) else None
        g = R.exchange_gain(c, chess.Move(f, sq, promotion=promo))
        best = g if best is None else max(best, g)
    return best


def _changes(c: chess.Board, attacker: bool) -> list:
    """every ONE change read here: a unit of the other side gone from the board, or one move of the attacker that takes nothing. -> (said, board, the
    square that changed, whether it is the attacker's move)"""
    out = []
    for g in chess.SquareSet(c.occupied_co[not attacker] & ~c.kings):
        x = c.copy(stack=False)
        x.remove_piece_at(g)
        out.append((f"the {_unit(c, g)} gone", x, g, False))
    for m in list(c.legal_moves):
        if c.is_capture(m) or c.is_castling(m) or m.promotion:
            continue
        x = c.copy(stack=False)
        x.push(m)
        x.turn, x.ep_square = attacker, None
        out.append((f"the {_unit(c, m.from_square)} to {chess.square_name(m.to_square)}", x, m.to_square, True))
    return out


def _which(c: chess.Board, x: chess.Board, attacker: bool, sq: int, changed: int, own_move: bool) -> str:
    """which of the changes it is, for the taking on `sq`"""
    if not own_move:
        return REMOVE_GUARD if changed in c.attackers(not attacker, sq) else FREE
    if changed in x.attackers(attacker, sq):
        return BEAR
    return FREE if len(x.attackers(attacker, sq)) > len(c.attackers(attacker, sq)) else BLOCK


def _take(c: chess.Board, attacker: bool, changes: list) -> list[Way]:
    out = []
    for sq in chess.SquareSet(c.occupied_co[not attacker] & ~c.kings):
        stake = R.WORTH[c.piece_type_at(sq)]
        g = _gain(c, attacker, sq)
        if g is not None and g > 0:
            out.append(Way(TAKE, sq, g, 1, (), (), 0))
            continue
        guards = ", ".join(_unit(c, f) for f in c.attackers(not attacker, sq)) or "nothing"
        if g is None:
            unmet = (f"nothing of the attacker can take on {chess.square_name(sq)}",)
        else:
            mine = ", ".join(_unit(c, f) for f in c.attackers(attacker, sq))
            unmet = (f"the exchange on {chess.square_name(sq)} does not leave the attacker ahead: borne on by {mine}; guarded by {guards}",)
        fixes = []
        for said, x, changed, own in changes:
            if changed == sq and not own:
                continue   # the unit itself gone is not a way to take it
            if x.piece_at(sq) is None or x.color_at(sq) == attacker:
                continue
            gx = _gain(x, attacker, sq)
            if gx is not None and gx > 0:
                fixes.append((_which(c, x, attacker, sq, changed, own), said))
        out.append(Way(TAKE, sq, stake, 1, unmet, tuple(fixes), 1 if fixes else TWO_OR_MORE))
    return out


def _promote(c: chess.Board, attacker: bool) -> list[Way]:
    out = []
    step = 8 if attacker else -8
    for s0 in c.pieces(chess.PAWN, attacker):
        path, q = [], s0 + step
        while 0 <= q < 64:
            path.append(q)
            q += step
        unmet = []
        for q in path:
            if c.piece_at(q) is not None:
                unmet.append(f"{chess.square_name(q)} is not free: the {_unit(c, q)} of {'the attacker' if c.color_at(q) == attacker else 'the other side'}")
            x = c.copy(stack=False)
            x.remove_piece_at(s0)
            x.set_piece_at(q, chess.Piece(chess.QUEEN if q == path[-1] else chess.PAWN, attacker))
            x.turn, x.ep_square = not attacker, None
            g = _gain(x, not attacker, q)
            if g is not None and g > 0:
                unmet.append(f"{chess.square_name(q)} is not safe: borne on by {', '.join(_unit(x, f) for f in x.attackers(not attacker, q))}")
        start = chess.square_rank(s0) == (1 if attacker else 6)
        out.append(Way(PROMOTE, s0, R.WORTH[chess.QUEEN] - R.WORTH[chess.PAWN], len(path) - (1 if start else 0), tuple(unmet), (), len(unmet)))
    return out


def ways(b: chess.Board, attacker: bool) -> list[Way]:
    c = _as(b, attacker)
    return _take(c, attacker, _changes(c, attacker)) + _promote(c, attacker)


def said(w: Way, b: chess.Board) -> str:
    head = f"{w.way} the {_unit(b, w.square)} ({w.stake} pawns, {w.steps} moves)"
    if w.missing == 0:
        return head + ": it holds"
    if w.way == TAKE:
        if not w.fixes:
            return head + f": {w.unmet[0]}; two or more changes are needed"
        return head + f": {w.unmet[0]}; one change makes it hold: " + " | ".join(f"{said} ({which})" for which, said in w.fixes)
    return head + f": missing {w.missing}: " + "; ".join(w.unmet)
