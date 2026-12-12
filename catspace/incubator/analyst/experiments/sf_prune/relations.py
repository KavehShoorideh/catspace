"""Base relations of one (position, move) unit, and the small statements built from them.

EXPERIMENT ONLY (docs/IDEAS.md, "When to stop reading replies"). Nothing in the engine reads this.

A unit is described after the move is made, the other side to reply. Nothing here looks further than one
reply: the exchange count on one square, and "the other side ends the game in one move".

The exchange count uses the outside engine's own unit worths (the experiment asks what that engine's count
misses, so it has to be that count); they are an assumption of this experiment, not of the engine.
"""
from __future__ import annotations

from itertools import combinations

import chess

WORTH = {chess.PAWN: 208, chess.KNIGHT: 781, chess.BISHOP: 825, chess.ROOK: 1276, chess.QUEEN: 2538, chess.KING: 100000}
RANK = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}

# Statements about one unit X of the side that moved, after the move.
OWN_PROPS = [
    "attacked",                 # 0  some unit of the other side attacks X
    "undefended",               # 1  no own unit defends X
    "more_attackers",           # 2  more attackers than defenders
    "attacked_by_lower",        # 3  an attacker is of a lower kind than X
    "is_moved",                 # 4  X is the unit that moved
    "lost_defender",            # 5  the moved unit defended X before and does not now
    "newly_attacked",           # 6  an attacker of X now did not attack it before
    "pinned",                   # 7  X cannot leave its line without exposing its own king
    "not_pawn",                 # 8
    "heavy",                    # 9  rook or queen
    "no_free_defender",         # 10 every defender of X is pinned (or there is none)
    "count_win",                # 11 the other side gains by the exchange count on X's square
    "count_win_new",            # 12 ... and did not before the move
]
# Statements about one unit Y of the other side, after the move.
ENEMY_PROPS = [
    "attacked",                 # 0
    "undefended",               # 1
    "more_attackers",           # 2
    "attacked_by_lower",        # 3
    "newly_attacked",           # 4  an attacker of Y now did not attack it before
    "is_king",                  # 5
    "not_pawn",                 # 6
    "heavy",                    # 7
    "count_win",                # 8  we would gain by the exchange count on Y's square, were it our move
]
# Statements about the move itself.
LITERALS = ["always", "capture", "not_capture", "count_ok", "count_not_ok", "ends_in_one", "not_ends_in_one",
            "attacks_king", "not_attacks_king"]


def conj_masks(n_props: int, max_size: int) -> list[int]:
    out = []
    for k in range(1, max_size + 1):
        for combo in combinations(range(n_props), k):
            out.append(sum(1 << i for i in combo))
    return out


OWN_CONJ = conj_masks(len(OWN_PROPS), 3)
ENEMY_CONJ = conj_masks(len(ENEMY_PROPS), 2)


def conj_name(mask: int, props: list[str]) -> str:
    return " and ".join(p for i, p in enumerate(props) if mask >> i & 1)


def _lva_capture(b: chess.Board, sq: int) -> chess.Move | None:
    for a in sorted(b.attackers(b.turn, sq), key=lambda s: WORTH[b.piece_type_at(s)]):
        promo = chess.QUEEN if b.piece_type_at(a) == chess.PAWN and chess.square_rank(sq) in (0, 7) else None
        m = chess.Move(a, sq, promotion=promo)
        if b.is_legal(m):
            return m
    return None


def _count_after(b: chess.Board, sq: int) -> int:
    m = _lva_capture(b, sq)
    if m is None:
        return 0
    victim = WORTH[b.piece_type_at(sq)]
    b.push(m)
    v = victim - _count_after(b, sq)
    b.pop()
    return max(0, v)


def capture_gain(b: chess.Board, sq: int) -> int | None:
    """The exchange count of the side to move taking on `sq` with its least unit; None if it cannot take."""
    m = _lva_capture(b, sq)
    if m is None:
        return None
    victim = WORTH[b.piece_type_at(sq)]
    b.push(m)
    v = victim - _count_after(b, sq)
    b.pop()
    return v


def _bucket(n: int) -> int:
    return min(n, 2)


def describe(fen: str, uci: str) -> dict:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    us, them = board.turn, not board.turn
    moved_type = board.piece_type_at(move.from_square)
    if board.is_en_passant(move):
        captured = chess.PAWN
    else:
        captured = board.piece_type_at(move.to_square) or 0
    after = board.copy(stack=False)
    after.push(move)
    to = move.to_square
    gives_check = after.is_check()

    before_them = board.copy(stack=False)
    before_them.turn = them
    before_them.ep_square = None

    own_masks = []
    for sq in chess.scan_forward(after.occupied_co[us] & ~after.kings):
        t = after.piece_type_at(sq)
        att = after.attackers(them, sq)
        dfn = after.attackers(us, sq)
        is_moved = sq == to
        sq_before = move.from_square if is_moved else sq
        m = 0
        if att:
            m |= 1 << 0
            if len(att) > len(dfn):
                m |= 1 << 2
            if min(RANK[after.piece_type_at(a)] for a in att) < RANK[t]:
                m |= 1 << 3
            if is_moved or (att & ~board.attackers(them, sq_before)):
                m |= 1 << 6
        if not dfn:
            m |= 1 << 1
        if is_moved:
            m |= 1 << 4
        elif move.from_square in board.attackers(us, sq) and to not in dfn:
            m |= 1 << 5
        if after.is_pinned(us, sq):
            m |= 1 << 7
        if t != chess.PAWN:
            m |= 1 << 8
        if t in (chess.ROOK, chess.QUEEN):
            m |= 1 << 9
        if all(after.is_pinned(us, d) for d in dfn):
            m |= 1 << 10
        if att:
            g = capture_gain(after, sq)
            if g is not None and g > 0:
                m |= 1 << 11
                if is_moved:
                    m |= 1 << 12
                else:
                    g0 = capture_gain(before_them, sq)
                    if g0 is None or g0 <= 0:
                        m |= 1 << 12
        own_masks.append(m)

    after_us = after.copy(stack=False)
    after_us.turn = us
    after_us.ep_square = None
    enemy_masks = []
    newly_types = set()
    for sq in chess.scan_forward(after.occupied_co[them]):
        t = after.piece_type_at(sq)
        att = after.attackers(us, sq)
        dfn = after.attackers(them, sq)
        m = 0
        if att:
            m |= 1 << 0
            if len(att) > len(dfn):
                m |= 1 << 2
            if min(RANK[after.piece_type_at(a)] for a in att) < RANK[t]:
                m |= 1 << 3
            if att & ~board.attackers(us, sq):
                m |= 1 << 4
            if to in att and (move.from_square not in board.attackers(us, sq)):
                newly_types.add(t)
            if t != chess.KING:
                g = capture_gain(after_us, sq)
                if g is not None and g > 0:
                    m |= 1 << 8
        if not dfn:
            m |= 1 << 1
        if t == chess.KING:
            m |= 1 << 5
        if t != chess.PAWN:
            m |= 1 << 6
        if t in (chess.ROOK, chess.QUEEN):
            m |= 1 << 7
        enemy_masks.append(m)

    ends_in_one = False
    escapes = -1
    replies = list(after.legal_moves)
    if gives_check:
        king = after.king(them)
        escapes = _bucket(sum(1 for r in replies if r.from_square == king))
    for r in replies:
        if after.gives_check(r):
            after.push(r)
            mate = after.is_checkmate()
            after.pop()
            if mate:
                ends_in_one = True
                break

    start = (
        moved_type,
        captured,
        int(gives_check),
        _bucket(len(after.attackers(them, to))),
        _bucket(len(after.attackers(us, to))),
        "".join(sorted(chess.piece_symbol(t) for t in newly_types)),
        escapes,
    )
    return {"start": start, "own": own_masks, "enemy": enemy_masks, "capture": int(captured != 0),
            "ends_in_one": int(ends_in_one), "attacks_king": int(gives_check)}
