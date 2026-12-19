"""Branch `explain` (SYSTEM_SPEC 9, "THE MATE QUESTION IS A DOOR: BY ORDER, AND BY PROOF NUMBER"): the kind by proof number, on the rook given up on b1
(Kaveh's position of 2026-12-18) and on small positions. No outside program is used here; the mate in ten is the outside program's own count."""
import chess
import cs_threats

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R

AFTER_THE_KING_TAKES = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 2"
AFTER_THE_ROOK_TAKES = "8/8/B6B/8/7K/p7/1pk5/bR6 b - - 0 1"


def _plays_to_mate(fen, line):
    b = chess.Board(fen)
    for u in line:
        b.push(b.parse_uci(u))
    return b.is_checkmate()


def test_the_mate_ten_moves_off_is_proven_and_its_line_mates():
    verdict, line, opened = cs_threats.forced_mate(AFTER_THE_KING_TAKES, True, L.MATE_PROOF_POSITIONS)
    assert verdict == "proven" and len(line) == 19 and _plays_to_mate(AFTER_THE_KING_TAKES, line)
    assert line[0] == "a6d3" and line[-1] == "b3c2"          # the bishop's check first, the bishop's mate on c2 last
    assert opened < 5000
    # the kind by order alone does not see it (the why-not of the kind kept)
    assert cs_threats.most_at_stake(AFTER_THE_KING_TAKES, True)[0] == 0
    assert cs_threats.most_at_stake(AFTER_THE_KING_TAKES, True, mate_proof=L.MATE_PROOF_POSITIONS)[:2] == (R.MATE, None)


def test_a_draw_by_having_no_move_is_a_disproof_and_a_small_fuse_is_not_decided():
    # king and queen against a king in the corner with no move and no check on it: the game is over, drawn; no mate
    assert cs_threats.forced_mate("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", True, 1000)[0] == "disproven"
    assert cs_threats.forced_mate("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", True, 1000)[:2] == ("proven", ["a1a8"])
    assert cs_threats.forced_mate(AFTER_THE_KING_TAKES, True, 500)[0] == "not decided"
    assert cs_threats.forced_mate(chess.STARTING_FEN, True, 2000)[0] == "not decided"


def test_taking_the_rook_is_not_safe_and_obtains_nothing():
    b = chess.Board(AFTER_THE_ROOK_TAKES)
    rows = {r[0]: r for r in R.safe_moves(b)}
    san, own, theirs, order, line, safe = rows["Kxb1"]
    assert own == 5 and theirs == R.MATE and order is None and not safe and line.endswith("Bc2#")
    # THE RACE AT THE END OF A LINE: Black's taking of the rook is set aside, since White then mates
    stake, order, line, why = R.most_at_stake(b, chess.BLACK)
    assert "set aside c2b1" in why and (not line or line[0] != chess.Move.from_uci("c2b1"))
