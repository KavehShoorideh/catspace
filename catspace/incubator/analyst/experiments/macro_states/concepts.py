"""THE KNOWN CONCEPTS OF CHESS AS A VOCABULARY THE ENGINE CAN READ (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS"; Kaveh: "create
a definition of chess concepts from kind of beginner, intermediate, advanced ... with like a proper definition so that the engine can use it. And then
these become the vocabulary to start"; "Somebody who cannot see the board can evaluate the position based on these facts"; "it anchors the
interpretability into known expected language, as opposed to some code book that varies every time").

WHAT A CONCEPT IS HERE: a word people already use, with (1) how it is SAID, (2) an exact DEFINITION in English, (3) a RULE that reads a whole number
from the position alone, for one side or for the board. No concept is new and none is learned: this is the starting vocabulary. Which concepts matter,
and at which number, is for the learning (`cells.py` chooses the thresholds; nothing here has one). A concept says nothing about who is better.

WHERE THE DEFINITIONS COME FROM. Twelve are the structure facts of September (`catspace/incubator/analyst/structure.py`: isolated, doubled, passed and
backward pawns, pawn islands, rooks on open and half-open files, the outpost, the bishop pair, the bad bishop); they are CALLED, not written again.
The others follow the terms of the hand-written evaluation of the open-source engine Stockfish as it was before 2023 (space, the king's ring and its
attackers, mobility) and the usual textbook definitions; where a word has more than one usual definition, the one taken is said in `definition`.
THE CONVENTIONS used by several concepts are named once below (`CENTRE`, `CENTRE_FILES`, the wings); they are the conventions of the game's
literature, not numbers of ours.

INTERFACE (written before the body).
  `CONCEPTS`                      the list, in order: `Concept(key, level, said, definition, per_side, rule)`. `level` is BEGINNER, INTERMEDIATE or
                                  ADVANCED (when a player usually learns the word; a label only). `rule(b, side) -> int` (`side` ignored where
                                  `per_side` is False).
  `read(b) -> dict[str, int]`     every concept of `b`: `<key>` for a concept of the board, `<key>.mover` and `<key>.other` for a concept of a side
                                  (the side to move and the other side, as `facts.py` reads its facts).
  `FACTS`                         [(name as `read` gives it, how it is said in English)], in the order of `read`: what `facts.py` joins to its own.
  `told(b, side) -> list[str]`    the concepts that are not zero for `side` (True: White) and for the board, each in English: what could be said on
                                  the radio, before any choosing.
Who calls: `facts.py` (the facts of a position), the tests. It decides no move.
NOT IN IT, named: anything that needs a move read (a fork, a skewer, a discovered attack: the reader's business); zugzwang; the initiative; a plan.
HOW A GAP IN THIS VOCABULARY IS FOUND and a new word mined is not built (docs/IDEAS.md, 2026-12-19).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable

import chess

from catspace.incubator.analyst import structure as S
from catspace.incubator.analyst.experiments.threats import threat_reader as R

BEGINNER, INTERMEDIATE, ADVANCED = "beginner", "intermediate", "advanced"

# THE CONVENTIONS
CENTRE = (chess.D4, chess.E4, chess.D5, chess.E5)          # the four centre squares
CENTRE_FILES = (3, 4)                                      # the d and e files
WIDE_CENTRE_FILES = (2, 3, 4, 5)                           # the c to f files
QUEEN_SIDE, KING_SIDE = (0, 1, 2, 3), (4, 5, 6, 7)         # the two halves of the board by files: a to d, e to h
QUEEN_WING, KING_WING = (0, 1, 2), (5, 6, 7)               # where a king stands "on a wing": a to c, f to h
PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


@dataclass(frozen=True)
class Concept:
    key: str
    level: str
    said: str            # for a side: what is said of it, the number first ("2 isolated pawns" from "isolated pawns")
    definition: str
    per_side: bool
    rule: Callable[[chess.Board, bool], int]


def _rank(sq: int, side: bool) -> int:
    """the rank of `sq` counted from `side`'s own first rank, 0 to 7"""
    return chess.square_rank(sq) if side else 7 - chess.square_rank(sq)


def _fwd(side: bool) -> int:
    return 8 if side else -8


def _pawns(b: chess.Board, side: bool) -> chess.SquareSet:
    return b.pieces(chess.PAWN, side)


def _files(squares) -> set:
    return {chess.square_file(q) for q in (chess.SquareSet(squares) if isinstance(squares, int) else squares)}


def _worth(b: chess.Board, sq: int) -> int:
    return R.WORTH[b.piece_type_at(sq)]


@functools.lru_cache(maxsize=4)
def _structure(fen: str) -> tuple:
    b = chess.Board(fen)
    return tuple(S.pawn_facts(b) + S.file_facts(b) + S.piece_facts(b))


def _count(name: str) -> Callable:
    def rule(b: chess.Board, side: bool) -> int:
        return sum(1 for r in _structure(b.fen()) if r.name == name and r.owner == side)
    return rule


def _passed(b: chess.Board, side: bool) -> list:
    return [r.squares[0] for r in _structure(b.fen()) if r.name == "passed_pawn" and r.owner == side]


def _islands(b: chess.Board, side: bool) -> int:
    return next((int(r.tags[0]) for r in _structure(b.fen()) if r.name == "pawn_islands" and r.owner == side), 0)


# ------------------------------------------------------------------------------------------------------------------------------ beginner
def _hanging(b, side):
    return sum(1 for q in chess.SquareSet(b.occupied_co[side] & ~b.kings) if b.attackers(not side, q) and not b.attackers(side, q))


def _attacked_by_lesser(b, side):
    return sum(1 for q in chess.SquareSet(b.occupied_co[side] & ~b.kings)
               if any(b.piece_type_at(a) != chess.KING and _worth(b, a) < _worth(b, q) for a in b.attackers(not side, q)))


def _loose(b, side):
    return sum(1 for q in chess.SquareSet(b.occupied_co[side] & ~b.kings & ~b.pawns) if not b.attackers(side, q))


def _king_file(b, side):
    return chess.square_file(b.king(side))


def _castled(b, side):
    return int(_rank(b.king(side), side) == 0 and _king_file(b, side) in QUEEN_WING + KING_WING and not b.has_castling_rights(side))


def _undeveloped(b, side):
    return sum(1 for q in b.pieces(chess.KNIGHT, side) | b.pieces(chess.BISHOP, side) if _rank(q, side) == 0)


def _pinned(b, side):
    return sum(1 for q in chess.SquareSet(b.occupied_co[side] & ~b.kings) if b.is_pinned(side, q))


def _back_rank(b, side):
    k = b.king(side)
    if _rank(k, side) != 0 or not (b.pieces(chess.ROOK, not side) | b.pieces(chess.QUEEN, not side)):
        return 0
    ahead = [q for q in chess.SquareSet(chess.BB_KING_ATTACKS[k]) if _rank(q, side) == 1]
    return int(all(b.color_at(q) == side for q in ahead))


# ------------------------------------------------------------------------------------------------------------------------------ intermediate
def _outside_passed(b, side):
    out = 0
    for p in _passed(b, side):
        others = _files(chess.SquareSet(b.pawns) - chess.SquareSet([p]))
        half = QUEEN_SIDE if chess.square_file(p) in QUEEN_SIDE else KING_SIDE
        out += int(bool(others) and not (others & set(half)))
    return out


def _protected_passed(b, side):
    return sum(1 for p in _passed(b, side) if any(b.piece_type_at(a) == chess.PAWN for a in b.attackers(side, p)))


def _connected_passed(b, side):
    files = sorted(_files(_passed(b, side)))
    return sum(1 for f in files if f + 1 in files or f - 1 in files)


def _isolated_queen_pawn(b, side):
    return sum(1 for r in _structure(b.fen()) if r.name == "isolated_pawn" and r.owner == side and chess.square_file(r.squares[0]) == 3)


def _majority(files):
    def rule(b, side):
        return sum(1 for q in _pawns(b, side) if chess.square_file(q) in files) - sum(1 for q in _pawns(b, not side) if chess.square_file(q) in files)
    return rule


def _pawn_chain(b, side):
    return sum(1 for q in _pawns(b, side) if any(b.piece_type_at(a) == chess.PAWN for a in b.attackers(side, q)))


def _blocked_pawns(b, side):
    return sum(1 for q in _pawns(b, side) if b.piece_at(q + _fwd(side)) is not None)


def _pawn_takes_pawn(b, side, files=None):
    """the pairs (own pawn, enemy pawn it bears on), either of them on `files` where given"""
    return sum(1 for q in _pawns(b, side) for t in chess.SquareSet(chess.BB_PAWN_ATTACKS[side][q]) & _pawns(b, not side)
               if files is None or chess.square_file(q) in files or chess.square_file(t) in files)


def _rook_seventh(b, side):
    return sum(1 for q in b.pieces(chess.ROOK, side) if _rank(q, side) == 6)


def _doubled_rooks(b, side):
    rooks = list(b.pieces(chess.ROOK, side))
    return int(any(chess.square_file(x) == chess.square_file(y) and not (chess.SquareSet(chess.between(x, y)) & b.occupied)
                   for i, x in enumerate(rooks) for y in rooks[i + 1:]))


def _connected_rooks(b, side):
    rooks = list(b.pieces(chess.ROOK, side))
    return int(any(y in b.attacks(x) for i, x in enumerate(rooks) for y in rooks[i + 1:]))


def _open_files(b, side):
    return 8 - len(_files(b.pawns))


def _opposite_bishops(b, side):
    w, k = list(b.pieces(chess.BISHOP, True)), list(b.pieces(chess.BISHOP, False))
    colour = lambda q: (chess.square_file(q) + chess.square_rank(q)) % 2  # noqa: E731
    return int(len(w) == 1 and len(k) == 1 and colour(w[0]) != colour(k[0]))


def _knight_rim(b, side):
    return sum(1 for q in b.pieces(chess.KNIGHT, side) if chess.square_file(q) in (0, 7))


def _pawn_attacked(b, by: bool) -> int:
    bb = 0
    for q in _pawns(b, by):
        bb |= chess.BB_PAWN_ATTACKS[by][q]
    return bb


def _mobility(b, side):
    shut = b.occupied_co[side] | _pawn_attacked(b, not side)
    return sum(len(b.attacks(q) & ~chess.SquareSet(shut)) for kind in PIECES for q in b.pieces(kind, side))


def _central_pawns(b, side):
    return sum(1 for q in _pawns(b, side) if q in CENTRE)


def _centre_control(b, side):
    return sum(len(b.attackers(side, q)) for q in CENTRE)


def _centre_tension(b, side):
    return _pawn_takes_pawn(b, True, WIDE_CENTRE_FILES)


def _centre_pawns_all(b):
    return [q for q in chess.SquareSet(b.pawns) if chess.square_file(q) in CENTRE_FILES]


def _centre_blocked(b, side):
    centre = _centre_pawns_all(b)
    if not centre:
        return 0
    for q in centre:
        c = b.color_at(q)
        if b.piece_at(q + _fwd(c)) is None or chess.SquareSet(chess.BB_PAWN_ATTACKS[c][q]) & chess.SquareSet(b.occupied_co[not c]):
            return 0
    return 1


def _centre_open(b, side):
    return int(not _centre_pawns_all(b))


def _space(b, side):
    theirs = _pawn_attacked(b, not side)
    return sum(1 for q in chess.SQUARES if chess.square_file(q) in WIDE_CENTRE_FILES and 1 <= _rank(q, side) <= 3
               and not (chess.BB_SQUARES[q] & theirs) and q not in _pawns(b, side))


def _fianchetto(b, side):
    return sum(1 for q in b.pieces(chess.BISHOP, side) if _rank(q, side) == 1 and chess.square_file(q) in (1, 6))


# ------------------------------------------------------------------------------------------------------------------------------ advanced
def _king_files(b, side):
    f = _king_file(b, side)
    return [x for x in (f - 1, f, f + 1) if 0 <= x <= 7]


def _king_shield(b, side):
    k = b.king(side)
    return sum(1 for q in _pawns(b, side) if chess.square_file(q) in _king_files(b, side) and 1 <= _rank(q, side) - _rank(k, side) <= 2)


def _king_open_files(b, side):
    own = _files(_pawns(b, side))
    return sum(1 for f in _king_files(b, side) if f not in own)


def _ring(b, side) -> chess.SquareSet:
    k = b.king(side)
    return chess.SquareSet(chess.BB_KING_ATTACKS[k] | chess.BB_SQUARES[k])


def _king_attackers(b, side):
    """the units of the OTHER side, pawns and king left out, that bear on the ring of `side`'s king"""
    ring = _ring(b, side)
    return sum(1 for kind in PIECES for q in b.pieces(kind, not side) if b.attacks(q) & ring)


def _king_defenders(b, side):
    ring = _ring(b, side)
    return sum(1 for kind in PIECES for q in b.pieces(kind, side) if b.attacks(q) & ring)


def _pawn_storm(b, side):
    """the OTHER side's pawns on the files of `side`'s king that have crossed the middle of the board toward it"""
    return sum(1 for q in _pawns(b, not side) if chess.square_file(q) in _king_files(b, side) and _rank(q, not side) >= 4)


def _opposite_castling(b, side):
    w, k = _king_file(b, True), _king_file(b, False)
    return int((w in QUEEN_WING and k in KING_WING) or (w in KING_WING and k in QUEEN_WING))


def _king_centre_distance(b, side):
    return min(chess.square_distance(b.king(side), q) for q in CENTRE)


def _opposition(b, side):
    w, k = b.king(True), b.king(False)
    facing = (chess.square_file(w) == chess.square_file(k) or chess.square_rank(w) == chess.square_rank(k)) and chess.square_distance(w, k) == 2
    return int(facing and b.turn != side)


def _uncatchable(b, side):
    """own passed pawns the other king cannot catch by the rule of the square: the king's steps to the promotion square, less one where it is that
    king's side to move, are more than the pawn's steps (a pawn on its first square counts one step less: it may go two)"""
    out = 0
    for p in _passed(b, side):
        goal = chess.square(chess.square_file(p), 7 if side else 0)
        steps = 7 - _rank(p, side) - (1 if _rank(p, side) == 1 else 0)
        out += int(chess.square_distance(b.king(not side), goal) - (1 if b.turn != side else 0) > steps)
    return out


def _rook_behind_passed(b, side):
    return sum(1 for p in _passed(b, side) for r in b.pieces(chess.ROOK, side)
               if chess.square_file(r) == chess.square_file(p) and _rank(r, side) < _rank(p, side))


def _wrong_bishop(b, side):
    bishops = list(b.pieces(chess.BISHOP, side))
    if not bishops:
        return 0
    colours = {(chess.square_file(q) + chess.square_rank(q)) % 2 for q in bishops}
    out = 0
    for p in _pawns(b, side):
        f = chess.square_file(p)
        if f in (0, 7) and (f + (7 if side else 0)) % 2 not in colours:
            out += 1
    return out


def _holes(b, side):
    """squares on the c to f files on `side`'s third and fourth ranks that no pawn of `side` can ever bear on: no own pawn on a file beside it stands
    on a rank behind it"""
    out = 0
    for q in chess.SQUARES:
        if chess.square_file(q) in WIDE_CENTRE_FILES and _rank(q, side) in (2, 3):
            if not any(abs(chess.square_file(p) - chess.square_file(q)) == 1 and _rank(p, side) < _rank(q, side) for p in _pawns(b, side)):
                out += 1
    return out


def _free_squares(b, side, q):
    return len(b.attacks(q) & ~chess.SquareSet(b.occupied_co[side]))


def _stuck(b, side):
    return sum(1 for kind in PIECES for q in b.pieces(kind, side) if _free_squares(b, side, q) == 0)


def _one_square(b, side):
    return sum(1 for kind in PIECES for q in b.pieces(kind, side) if _free_squares(b, side, q) == 1)


def _queens_off(b, side):
    return int(not b.queens)


def _queens(b, side):
    return len(b.pieces(chess.QUEEN, side))


C = Concept
CONCEPTS: list[Concept] = [
    # ---------------------------------------------------------------------------------------------------------------------------- beginner
    C("queens_off", BEGINNER, "the queens are off", "neither side has a queen", False, _queens_off),
    C("queen", BEGINNER, "queens", "the side's queens", True, _queens),
    C("bishop_pair", BEGINNER, "the bishop pair", "the side has a bishop on each colour of square", True, _count("bishop_pair")),
    C("hanging", BEGINNER, "units hanging", "units of the side, the king left out, that the other side bears on and nothing of the side guards",
      True, _hanging),
    C("attacked_by_lesser", BEGINNER, "units attacked by a unit of less worth",
      "units of the side, the king left out, borne on by a unit of the other side of smaller standard worth (the king not counted as an attacker)",
      True, _attacked_by_lesser),
    C("loose", BEGINNER, "loose pieces", "pieces of the side (not pawns, not the king) that nothing of the side guards, attacked or not", True, _loose),
    C("castled", BEGINNER, "has castled",
      "the side's king stands on its first rank on a wing (files a to c or f to h) and the side has no right to castle left; a position does not "
      "hold whether castling was played, so this is the nearest thing that can be read from it", True, _castled),
    C("can_castle", BEGINNER, "may still castle", "the side still has a right to castle", True, lambda b, s: int(b.has_castling_rights(s))),
    C("king_in_centre", BEGINNER, "the king in the centre", "the side's king stands on the d or e file", True,
      lambda b, s: int(_king_file(b, s) in CENTRE_FILES)),
    C("undeveloped", BEGINNER, "minor pieces not developed", "knights and bishops of the side still on its first rank", True, _undeveloped),
    C("pinned", BEGINNER, "units pinned to the king", "units of the side that may not leave a line because the side's king stands behind them on it",
      True, _pinned),
    C("back_rank", BEGINNER, "a weak back rank",
      "the side's king is on its first rank, every square next to it on the second rank holds a unit of its own, and the other side has a rook or a "
      "queen", True, _back_rank),
    # ------------------------------------------------------------------------------------------------------------------------ intermediate
    C("passed", INTERMEDIATE, "passed pawns", "pawns of the side with no pawn of the other side ahead on their file or on a file beside it", True,
      lambda b, s: len(_passed(b, s))),
    C("outside_passed", INTERMEDIATE, "outside passed pawns",
      "passed pawns of the side with every other pawn of both sides on the other half of the board (the halves are the a to d and the e to h "
      "files); the word has no one agreed definition, this is the one taken", True, _outside_passed),
    C("protected_passed", INTERMEDIATE, "protected passed pawns", "passed pawns of the side guarded by a pawn of the side", True, _protected_passed),
    C("connected_passed", INTERMEDIATE, "connected passed pawns", "passed pawns of the side with another passed pawn of the side on a file beside",
      True, _connected_passed),
    C("isolated", INTERMEDIATE, "isolated pawns", "pawns of the side with no pawn of the side on a file beside", True, _count("isolated_pawn")),
    C("isolated_queen_pawn", INTERMEDIATE, "an isolated queen's pawn", "an isolated pawn of the side on the d file", True, _isolated_queen_pawn),
    C("doubled", INTERMEDIATE, "files with doubled pawns", "files that hold two or more pawns of the side", True, _count("doubled_pawns")),
    C("backward", INTERMEDIATE, "backward pawns",
      "pawns of the side with every pawn of the side on the files beside standing ahead of them, whose next square a pawn of the other side bears on",
      True, _count("backward_pawn")),
    C("islands", INTERMEDIATE, "pawn islands", "groups of files next to each other that hold pawns of the side", True, _islands),
    C("pawn_chain", INTERMEDIATE, "pawns guarded by a pawn", "pawns of the side that a pawn of the side guards", True, _pawn_chain),
    C("blocked_pawns", INTERMEDIATE, "blocked pawns", "pawns of the side with a unit on the square ahead of them", True, _blocked_pawns),
    C("pawn_tension", INTERMEDIATE, "pawns that can take a pawn", "pairs of a pawn of the side and a pawn of the other side it bears on", True,
      lambda b, s: _pawn_takes_pawn(b, s)),
    C("queen_side_majority", INTERMEDIATE, "more pawns on the queen side", "pawns of the side on the a to d files less those of the other side there",
      True, _majority(QUEEN_SIDE)),
    C("king_side_majority", INTERMEDIATE, "more pawns on the king side", "pawns of the side on the e to h files less those of the other side there",
      True, _majority(KING_SIDE)),
    C("open_files", INTERMEDIATE, "open files", "files with no pawn of either side", False, _open_files),
    C("rook_open_file", INTERMEDIATE, "rooks on an open file", "rooks of the side on a file with no pawn", True, _count("rook_on_open_file")),
    C("rook_half_open_file", INTERMEDIATE, "rooks on a half-open file", "rooks of the side on a file with a pawn of the other side and none of its own",
      True, _count("rook_on_half_open_file")),
    C("rook_seventh", INTERMEDIATE, "rooks on the seventh rank", "rooks of the side on the seventh rank counted from its own side", True, _rook_seventh),
    C("doubled_rooks", INTERMEDIATE, "doubled rooks", "two rooks of the side on one file with nothing between them", True, _doubled_rooks),
    C("connected_rooks", INTERMEDIATE, "connected rooks", "two rooks of the side that guard each other", True, _connected_rooks),
    C("bad_bishop", INTERMEDIATE, "bad bishops",
      "bishops of the side with two or more pawns of the side on the c to f files standing on the bishop's colour and blocked (the definition of "
      "`structure.py`)", True, _count("bad_bishop")),
    C("opposite_bishops", INTERMEDIATE, "bishops of opposite colours", "each side has exactly one bishop and they stand on different colours", False,
      _opposite_bishops),
    C("outpost", INTERMEDIATE, "outposts", "knights and bishops of the side in the other side's half, guarded by a pawn, that no pawn of the other side "
      "can ever bear on", True, _count("outpost")),
    C("knight_rim", INTERMEDIATE, "knights on the rim", "knights of the side on the a or h file", True, _knight_rim),
    C("mobility", INTERMEDIATE, "squares its pieces can go to",
      "the squares the side's knights, bishops, rooks and queens bear on that hold no unit of the side and that no pawn of the other side bears on, "
      "summed over the pieces", True, _mobility),
    C("central_pawns", INTERMEDIATE, "pawns in the centre", "pawns of the side on d4, e4, d5 or e5", True, _central_pawns),
    C("centre_control", INTERMEDIATE, "attacks on the centre", "how many times units of the side bear on d4, e4, d5 and e5, summed", True, _centre_control),
    C("centre_tension", INTERMEDIATE, "tension in the centre",
      "pairs of a white pawn and a black pawn it bears on (then each can take the other), where either stands on the c to f files", False, _centre_tension),
    C("centre_blocked", INTERMEDIATE, "the centre is blocked",
      "there is a pawn on the d or e file, and every pawn on those two files has a unit on the square ahead of it and bears on no unit of the other "
      "side", False, _centre_blocked),
    C("centre_open", INTERMEDIATE, "the centre is open", "there is no pawn on the d or e file", False, _centre_open),
    C("space", INTERMEDIATE, "space",
      "squares on the c to f files on the side's second to fourth ranks that hold no pawn of the side and that no pawn of the other side bears on",
      True, _space),
    C("fianchetto", INTERMEDIATE, "fianchettoed bishops", "bishops of the side on the b or g file of its second rank", True, _fianchetto),
    # ---------------------------------------------------------------------------------------------------------------------------- advanced
    C("king_shield", ADVANCED, "pawns sheltering the king", "pawns of the side on the king's file or a file beside, one or two ranks ahead of the king",
      True, _king_shield),
    C("king_open_files", ADVANCED, "open files by the king", "the king's file and the files beside it that hold no pawn of the side", True, _king_open_files),
    C("king_attackers", ADVANCED, "pieces attacking its king",
      "knights, bishops, rooks and queens of the OTHER side that bear on the side's king or a square next to it", True, _king_attackers),
    C("king_defenders", ADVANCED, "pieces by its king", "knights, bishops, rooks and queens of the side that bear on its king's square or a square next to it",
      True, _king_defenders),
    C("pawn_storm", ADVANCED, "pawns storming its king",
      "pawns of the OTHER side on the file of the side's king or a file beside it that have crossed the middle of the board", True, _pawn_storm),
    C("opposite_castling", ADVANCED, "the kings on opposite wings", "one king on the a to c files and the other on the f to h files", False, _opposite_castling),
    C("king_centre_distance", ADVANCED, "king's steps from the centre", "the fewest king steps from the side's king to d4, e4, d5 or e5", True,
      _king_centre_distance),
    C("opposition", ADVANCED, "has the opposition",
      "the kings stand on one file or rank with one square between them and it is the OTHER side's move", True, _opposition),
    C("uncatchable_passed", ADVANCED, "passed pawns the king cannot catch",
      "passed pawns of the side that the other side's king, alone, cannot catch by the rule of the square, the side to move counted", True, _uncatchable),
    C("rook_behind_passed", ADVANCED, "rooks behind a passed pawn", "rooks of the side on the file of a passed pawn of the side, behind it", True,
      _rook_behind_passed),
    C("wrong_bishop", ADVANCED, "rook's pawns with the wrong bishop",
      "pawns of the side on the a or h file whose promotion square is of a colour no bishop of the side stands on, the side having a bishop", True,
      _wrong_bishop),
    C("holes", ADVANCED, "holes",
      "squares on the c to f files on the side's third and fourth ranks that no pawn of the side can ever bear on (no pawn of the side on a file "
      "beside stands on a rank behind the square)", True, _holes),
    C("stuck", ADVANCED, "pieces that are stuck",
      "knights, bishops, rooks and queens of the side that bear on no square free of the side's own units (a pin is not counted here: see `pinned`)",
      True, _stuck),
    C("one_square", ADVANCED, "pieces with one square", "knights, bishops, rooks and queens of the side that bear on exactly one square free of the "
      "side's own units", True, _one_square),
]
KEYS = [c.key for c in CONCEPTS]
assert len(set(KEYS)) == len(KEYS)

FACTS: list[tuple[str, str]] = []
for _c in CONCEPTS:
    if _c.per_side:
        FACTS += [(f"{_c.key}.mover", f"the mover: {_c.said}"), (f"{_c.key}.other", f"the other side: {_c.said}")]
    else:
        FACTS.append((_c.key, _c.said))


def read(b: chess.Board) -> dict[str, int]:
    out = {}
    for c in CONCEPTS:
        if c.per_side:
            out[f"{c.key}.mover"] = int(c.rule(b, b.turn))
            out[f"{c.key}.other"] = int(c.rule(b, not b.turn))
        else:
            out[c.key] = int(c.rule(b, True))
    return out


def told(b: chess.Board, side: bool) -> list[str]:
    out = []
    for c in CONCEPTS:
        v = int(c.rule(b, side))
        if v:
            out.append(c.said if v == 1 and not c.per_side else f"{c.said}: {v}")
    return out
