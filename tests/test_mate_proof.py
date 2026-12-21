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
    assert not line or line[0] != chess.Move.from_uci("c2b1")
    # with the floors of the units alone the floor of a rook is the first that finds anything, and the setting aside is said there; with every whole
    # amount asked a higher floor is met first by another line (the pawn that goes on), so the taking is never reached
    import pytest
    from catspace.incubator.analyst.experiments.threats import limits as TL
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TL, "FLOORS_KIND", "units")
        stake, order, line, why = R.most_at_stake(b, chess.BLACK)
        assert "set aside c2b1" in why and (not line or line[0] != chess.Move.from_uci("c2b1"))


BEFORE_THE_SACRIFICE = "8/8/B6B/8/7K/p7/1pk5/bn3R2 w - - 0 1"


def test_material_by_proof_number_counts_only_what_stands():
    fuse = L.MATERIAL_PROOF_POSITIONS
    # a loose knight is three pawns; a knight guarded by a pawn is nothing for a rook
    assert cs_threats.forced_material("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1", True, 3, fuse)[:2] == ("proven", ["d1d5"])
    assert cs_threats.forced_material("4k3/8/4p3/3n4/8/8/8/3RK3 w - - 0 1", True, 1, fuse)[0] == "not decided"
    # WHY NOT PLAIN STAND-PAT: the rook takes the knight on b1, and stands attacked with a pawn about to promote: nothing is won by that
    assert cs_threats.forced_material(BEFORE_THE_SACRIFICE, True, 1, fuse)[0] == "not decided"
    # after the rook takes, Black gets the rook for a pawn (three pawns' worth stands), not five: the queen made on b1 is lost to a check
    assert cs_threats.forced_material(AFTER_THE_ROOK_TAKES, False, 3, fuse)[0] == "proven"
    assert cs_threats.forced_material(AFTER_THE_ROOK_TAKES, False, 5, fuse)[0] == "not decided"
    # a mate is a proof of any stake
    assert cs_threats.forced_material(AFTER_THE_KING_TAKES, True, 9, fuse)[0] == "proven"


def test_the_two_kinds_of_material_behind_one_door():
    fen = "8/8/B6B/8/7K/p7/1pk5/b7 b - - 0 1"   # the pawn promotes at once: by order it is seen, by proof it is seen
    by_order = cs_threats.most_at_stake(fen, False)
    by_proof = cs_threats.most_at_stake(fen, False, material_proof=L.MATERIAL_PROOF_POSITIONS, by_order=False)
    both = cs_threats.most_at_stake(fen, False, material_proof=L.MATERIAL_PROOF_POSITIONS, by_order=True)
    assert by_order[0] >= 5 and by_order[1] is not None
    assert by_proof[0] >= 5 and by_proof[1] is None and "proven by proof number at a settled position" in by_proof[3]
    assert both[0] == max(by_order[0], by_proof[0])
    quiet = cs_threats.most_at_stake(chess.STARTING_FEN, True, material_proof=2000, by_order=False)
    assert quiet[0] == 0 and quiet[3] == "nothing proven within the fuse"
    # before the sacrifice the bishop's check on d3 is not safe: the king takes it, and the proof reads on past the knight taken back
    rows = {r[0]: r for r in R.safe_moves(chess.Board(BEFORE_THE_SACRIFICE))}
    assert not rows["Bd3+"][5] and rows["Bd3+"][2] >= 3


def test_the_proof_read_along_a_plan_proves_what_the_wide_one_proves_and_never_disproves():
    """SYSTEM_SPEC 9, "THE PLAN DIRECTS THE READING": the attacker's own moves are a door (`mate.rs: Own`); the defender keeps every move."""
    assert set(L.PROOF_OWN_KINDS) == {"all", "zone", "plan"} and L.PROOF_OWN == "all"
    for own in L.PROOF_OWN_KINDS:
        # THE WHY-NOT of the kinds that leave moves out: the mate ten moves off has moves that wait and a king that walks from afar; they follow
        # no plan by the rule, so only the wide kind proves it
        verdict, line, _ = cs_threats.forced_plan(AFTER_THE_KING_TAKES, True, 0, L.MATE_PROOF_POSITIONS, own, [chess.B1])
        assert (verdict == "proven" and _plays_to_mate(AFTER_THE_KING_TAKES, line)) if own == "all" else verdict == "not decided", own
        assert cs_threats.forced_plan("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", True, 0, 1000, own)[:2] == ("proven", ["a1a8"])
        # material: the rook takes a loose knight, 3 pawns at a settled position
        assert cs_threats.forced_plan("6k1/5ppp/8/8/8/8/n7/R5K1 w - - 0 1", True, 3, 1000, own, [chess.A2])[:2] == ("proven", ["a1a2"])
    # a draw by having no move: the wide kind disproves it by the rules; a kind that leaves moves out never says "disproven"
    assert cs_threats.forced_plan("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", True, 0, 1000, "all")[0] == "disproven"
    assert cs_threats.forced_plan("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", True, 0, 1000, "zone")[0] == "not decided"
    assert cs_threats.forced_plan("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", True, 0, 1000, "plan", [chess.G7])[0] == "not decided"
