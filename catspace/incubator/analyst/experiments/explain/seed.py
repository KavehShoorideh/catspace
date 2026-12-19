"""THE SEED FACTS (branch `explain`, 2026-12-18; Kaveh: "Should we kind of put some seed good facts in and then see how it grows?"; SYSTEM_SPEC 9,
"EXPLAINING IS THE MEASURE").

A short list of facts that the books of the game already use for a quiet position, each read by rule from the board for ONE side, each turned so that
MORE IS BETTER for that side. They are a seed: a fact stays only if it earns its place in the share explained. None is a value and none is weighed here.

INTERFACE (written before the body).
  `SEED`                 the facts in order, each (key, how it is said in English).
  `seed(b, side) -> list[int]`      the facts of `side`, in the order of `SEED`.
  `balance(b, side) -> list[int]`   `seed(b, side)` less `seed(b, not side)`: how `side` stands against the other side in each fact.
Who calls: `quiet.py`. It decides no move.
"""
from __future__ import annotations

import chess

from catspace.incubator.analyst.experiments.threats import threat_reader as R

SEED = [("material", "material, in pawns"),
        ("passed", "how far the foremost passed pawn has come, in ranks"),
        ("king_squares", "squares the king can go to"),
        ("king_free_of_attackers", "units of the other side bearing on the squares next to the king, fewer is better"),
        ("king_shield", "own pawns in front of the king, on its file and the files beside it, within two ranks"),
        ("reach", "squares the units that are not pawns or the king bear on and that hold no own unit"),
        ("not_hanging", "own units other than pawns that the other side bears on with a lesser unit or that nothing guards, fewer is better"),
        ("pawns_not_isolated", "pawns with no own pawn on a file beside them, fewer is better"),
        ("pawns_not_doubled", "pawns behind an own pawn on their file, fewer is better"),
        ("bishop_pair", "both bishops"),
        ("rooks_on_open_files", "rooks on a file with no own pawn"),
        ("on_the_seventh", "rooks and queens on the other side's second rank"),
        ("developed", "knights and bishops still on the first rank, fewer is better"),
        ("centre", "own pawns on the four centre squares and own bearings on them"),
        ("space", "own pawns beyond the fourth rank"),
        ("outposts", "knights guarded by a pawn that no pawn of the other side can ever attack")]
KEYS = [k for k, _ in SEED]


def _rank(sq: int, side: bool) -> int:
    """the rank of `sq` counted from `side`'s own first rank, 0 to 7"""
    return chess.square_rank(sq) if side else 7 - chess.square_rank(sq)


def _passed(b: chess.Board, side: bool, sq: int) -> bool:
    f, r = chess.square_file(sq), _rank(sq, side)
    return not any(abs(chess.square_file(t) - f) <= 1 and _rank(t, side) > r for t in b.pieces(chess.PAWN, not side))


def seed(b: chess.Board, side: bool) -> list[int]:
    own_pawns, their_pawns = b.pieces(chess.PAWN, side), b.pieces(chess.PAWN, not side)
    files = [chess.square_file(p) for p in own_pawns]
    king = b.king(side)
    zone = chess.BB_KING_ATTACKS[king]
    attackers = {a for q in chess.scan_forward(zone) for a in b.attackers(not side, q)}
    kf, kr = chess.square_file(king), _rank(king, side)
    shield = sum(1 for p in own_pawns if abs(chess.square_file(p) - kf) <= 1 and 1 <= _rank(p, side) - kr <= 2)
    units = [sq for kind in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for sq in b.pieces(kind, side)]
    reach = sum(chess.popcount(b.attacks_mask(sq) & ~b.occupied_co[side]) for sq in units)
    hanging = 0
    for sq in units:
        theirs = b.attackers(not side, sq)
        if theirs and (not b.attackers(side, sq) or min(R.WORTH[b.piece_type_at(a)] or 99 for a in theirs) < R.WORTH[b.piece_type_at(sq)]):
            hanging += 1
    isolated = sum(1 for f in files if (f - 1) not in files and (f + 1) not in files)
    doubled = len(files) - len(set(files))
    open_rooks = sum(1 for sq in b.pieces(chess.ROOK, side) if chess.square_file(sq) not in files)
    seventh = sum(1 for kind in (chess.ROOK, chess.QUEEN) for sq in b.pieces(kind, side) if _rank(sq, side) == 6)
    at_home = sum(1 for kind in (chess.KNIGHT, chess.BISHOP) for sq in b.pieces(kind, side) if _rank(sq, side) == 0)
    centre_squares = (chess.D4, chess.E4, chess.D5, chess.E5)
    centre = sum((1 if b.piece_type_at(q) == chess.PAWN and b.color_at(q) == side else 0) + len(b.attackers(side, q)) for q in centre_squares)
    outposts = 0
    for sq in b.pieces(chess.KNIGHT, side):
        f, r = chess.square_file(sq), _rank(sq, side)
        guarded = any(b.piece_type_at(a) == chess.PAWN for a in b.attackers(side, sq))
        chased = any(abs(chess.square_file(t) - f) == 1 and _rank(t, side) > r for t in their_pawns)
        if guarded and not chased and r >= 3:
            outposts += 1
    material = sum(w * len(b.pieces(p, side)) for p, w in R.WORTH.items())
    return [material,
            max((_rank(p, side) for p in own_pawns if _passed(b, side, p)), default=0),
            len([m for m in _king_moves(b, side)]),
            -len(attackers), shield, reach, -hanging, -isolated, -doubled,
            int(len(b.pieces(chess.BISHOP, side)) >= 2), open_rooks, seventh, -at_home, centre,
            sum(1 for p in own_pawns if _rank(p, side) >= 4), outposts]


def _king_moves(b: chess.Board, side: bool):
    return range(R.king_squares(b, side))


def balance(b: chess.Board, side: bool) -> list[int]:
    return [x - y for x, y in zip(seed(b, side), seed(b, not side))]
