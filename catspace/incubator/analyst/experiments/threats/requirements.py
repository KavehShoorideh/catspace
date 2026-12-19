"""WHAT A CHANGE OF STATE IS MADE OF (branch `threats`, 2026-12-18; Kaveh: "every goal basically is some sort of a macro state transition ... What are the
requirements for the draw, given the fact that this is the position at hand? These are things that the draw calculation should calculate, and then those
become facts that stay on the board, so that as we search or as we loop, we search for these facts only and not for the entire draw loop"; SYSTEM_SPEC 9,
"A GOAL IS A CHANGE OF STATE, READ BY WHAT IS MISSING").

THE METHOD is goal regression (Waldinger 1977, "Achieving several goals simultaneously"): a goal is its conditions; work back from it to the conditions
that do not hold yet, and look for those only. The conditions of the two changes below are THE RULES OF THE GAME, so the lists are exact, not estimates.

INTERFACE (written before the bodies).
  `no_move(b, side) -> NoMove`        the draw by having no move, for `side`: the rules ask that no unit of `side` has a legal move and that its king is
                                      not in check. Says the king's squares, the pawns that can move, the other units that can move, whether in check, and
                                      MISSING: how many units can still move (0 with no check: the draw is there). None where it cannot
                                      say: the side to move is in check, so the turn cannot be handed over.
  `mate(b, attacker) -> Mate`         mate by `attacker` with the move: the rules ask a check with no answer. Says the other king's squares, each check
                                      `attacker` has with the count of answers to it, and MISSING: the fewest answers to any check (0: mate at once; None:
                                      there is no check). None where it cannot say: the side to move is in check, so the turn cannot be handed over.
  `king_flights(b, side) -> tuple`     the squares the king of `side` can go to, by name, whoever is to move.
  `stands_after(fact, b, m) -> bool`  A FACT STAYS ON THE BOARD until a move touches what it read. True: `fact`, read at `b`, is the same after `m`, with
                                      no reading again. False: read it again. It may say False where the fact did not change (it is careful), never True
                                      where it did; a test holds it to that against a fresh reading.
  `forced_no_move(b, side, mates) -> (line, why) | None`
                                      whether `side`, to move at `b`, forces the draw by having no move: ONLY THE MISSING CONDITIONS ARE LOOKED FOR. A move
                                      serves when after EVERY reply the game is drawn, or fewer units of `side` can move and the same holds again, or the
                                      reply is mated (`mates(b, side)`, asked of the reader). The depth needs no number: each step leaves fewer units that
                                      can move. `limits.NO_MOVE_FREE_MOST` is the cost limit: with more units free it is not looked for.
Who calls: the kind `kinds.DrawByWhatIsMissing` (`forced_no_move`), the analysis (`no_move`, `mate`, `stands_after`: the facts of each ply in its store).
It decides no move.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from catspace.incubator.analyst.experiments.threats import limits as L

_NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def _to_move(b: chess.Board, side: bool) -> chess.Board:
    """`b` with `side` to move (the turn handed over where it is not). Only the moves of `side` are read from it."""
    c = b.copy(stack=False)
    if c.turn != side:
        c.push(chess.Move.null())
    return c


def _reads(b: chess.Board, watch: int) -> int:
    """THE SQUARES A FACT READ, for the squares it watches: from each watched square along every line up to and with the first unit met, and every
    knight's jump from it. A move that leaves or lands on one of these may change what bears on a watched square."""
    reads = watch
    for w in chess.scan_forward(watch):
        reads |= chess.BB_KNIGHT_ATTACKS[w]
        reads |= chess.BB_DIAG_ATTACKS[w][chess.BB_DIAG_MASKS[w] & b.occupied]
        reads |= chess.BB_RANK_ATTACKS[w][chess.BB_RANK_MASKS[w] & b.occupied]
        reads |= chess.BB_FILE_ATTACKS[w][chess.BB_FILE_MASKS[w] & b.occupied]
    return reads


@dataclass(frozen=True)
class NoMove:
    side: bool
    king_squares: tuple[str, ...]     # where the king can go
    pawns: tuple[str, ...]            # the pawns that can move, by square
    others: tuple[str, ...]           # the other units that can move, as `rook h8`
    in_check: bool
    watch: int                        # the squares whose bearing decides the fact: the units of the side and the squares next to its king
    reads: int                        # every square the fact read (see `_reads`)

    @property
    def missing(self) -> int:
        """how many units can still move; the draw is there at 0 with no check"""
        return (1 if self.king_squares else 0) + len(self.pawns) + len(self.others)

    def said(self) -> str:
        parts = [f"the king has {len(self.king_squares)} squares" if self.king_squares else "the king has no square",
                 f"{len(self.pawns)} pawns can move" if self.pawns else "no pawn can move",
                 ("can move: " + ", ".join(self.others)) if self.others else "no other unit can move"]
        if self.in_check:
            parts.append("in check")
        return "; ".join(parts) + f"; missing {self.missing}"


def no_move(b: chess.Board, side: bool) -> NoMove | None:
    if b.turn != side and b.is_check():
        return None  # CANNOT SAY: the side to move is in check, so the turn cannot be handed to `side` (2026-12-18: it used to read a king that can be taken)
    c = _to_move(b, side)
    king = c.king(side)
    kings, pawns, others = [], [], {}
    for m in c.legal_moves:
        kind = c.piece_type_at(m.from_square)
        if kind == chess.KING:
            if not c.is_castling(m):
                kings.append(chess.square_name(m.to_square))
        elif kind == chess.PAWN:
            pawns.append(chess.square_name(m.from_square))
        else:
            others[m.from_square] = f"{_NAME[kind]} {chess.square_name(m.from_square)}"
    watch = c.occupied_co[side] | chess.BB_KING_ATTACKS[king]
    return NoMove(side, tuple(sorted(set(kings))), tuple(sorted(set(pawns))), tuple(others[s] for s in sorted(others)),
                  bool(c.attackers_mask(not side, king)), watch, _reads(c, watch))


@dataclass(frozen=True)
class Mate:
    attacker: bool
    king_squares: tuple[str, ...]            # where the other king can go, the attacker having the move
    checks: tuple[tuple[str, int], ...]      # each check of the attacker and how many moves answer it, fewest first
    watch: int
    reads: int

    @property
    def missing(self) -> int | None:
        """the fewest answers to any check: 0 is mate at once; None: there is no check"""
        return self.checks[0][1] if self.checks else None

    def said(self) -> str:
        k = f"the other king has {len(self.king_squares)} squares" if self.king_squares else "the other king has no square"
        if not self.checks:
            return f"{k}; no check"
        return f"{k}; {len(self.checks)} checks, the best {self.checks[0][0]} with {self.checks[0][1]} answers"


def king_flights(b: chess.Board, side: bool) -> tuple[str, ...]:
    """The squares the king of `side` can go to, read on the board itself whoever is to move: next to the king, not held by its own unit, not borne
    on by the other side once the king has left its square."""
    king = b.king(side)
    x = b.copy(stack=False)
    x.remove_piece_at(king)
    return tuple(sorted(chess.square_name(q) for q in chess.SquareSet(chess.BB_KING_ATTACKS[king])
                        if not (b.piece_at(q) and b.color_at(q) == side) and not x.is_attacked_by(not side, q)))


def mate(b: chess.Board, attacker: bool) -> Mate | None:
    if b.turn != attacker and b.is_check():
        return None  # CANNOT SAY: the side to move is in check, so the turn cannot be handed to `attacker`
    c = _to_move(b, attacker)
    checks = []
    for m in list(c.legal_moves):
        if c.gives_check(m):
            san = c.san(m)
            c.push(m)
            checks.append((san, c.legal_moves.count()))
            c.pop()
    checks.sort(key=lambda x: (x[1], x[0]))
    # the other king's squares, read on the board itself (the attacker may stand in check with the move, and then the turn cannot be handed over):
    # next to the king, not held by its own unit, not borne on once the king has left its square
    flights = king_flights(c, not attacker)
    # a check may come from any unit of the attacker to the king, and an answer from any unit of the other side: every unit is watched
    watch = c.occupied | chess.BB_KING_ATTACKS[c.king(not attacker)]
    return Mate(attacker, flights, tuple(checks), watch, _reads(c, watch))


def stands_after(fact, b: chess.Board, m: chess.Move) -> bool:
    """Whether `fact`, read at `b`, is the same after `m` (see the interface). ONE RULE: the fact stands when the move neither leaves nor lands on a
    square the fact read, and the unit moved does not bear, from where it lands, on a square the fact watches."""
    touched = chess.BB_SQUARES[m.from_square] | chess.BB_SQUARES[m.to_square]
    if b.is_en_passant(m) or b.is_castling(m) or m.promotion:
        return False  # more than two squares change, or the unit changes its kind: read again
    if touched & fact.reads:
        return False
    c = b.copy(stack=False)
    c.push(m)
    if c.ep_square is not None:
        return False  # a taking in passing became possible: a pawn's moves may have changed
    return not (c.attacks_mask(m.to_square) & fact.watch)


def forced_no_move(b: chess.Board, side: bool, mates, _free: int | None = None):
    """See the interface. -> (the line, why it stops) or None. `mates(b, side) -> bool`: whether `side`, to move at `b`, has a forced mate."""
    free = no_move(b, side).missing if _free is None else _free
    if free > L.NO_MOVE_FREE_MOST:
        return None
    for m in list(b.legal_moves):
        b.push(m)
        try:
            if b.is_checkmate():
                continue  # a mate is the business of the goal `win`
            if b.is_game_over():
                return [m], "the goal is obtained: a draw, the game ends by the rules"
            line, held = None, True
            for r in list(b.legal_moves):
                b.push(r)
                try:
                    if b.is_checkmate():
                        held = False
                    elif b.is_game_over():
                        line = line or [r]
                    else:
                        left = no_move(b, side).missing
                        deeper = forced_no_move(b, side, mates, left) if left < free else None
                        if deeper is not None:
                            if line is None or len(deeper[0]) + 1 > len(line):
                                line = [r] + deeper[0]
                        elif not mates(b, side):
                            held = False
                finally:
                    b.pop()
                if not held:
                    break
            if held and line is not None:
                return [m] + line, "the goal is obtained: a draw, after every reply there is no legal move, or the reply is mated"
        finally:
            b.pop()
    return None
