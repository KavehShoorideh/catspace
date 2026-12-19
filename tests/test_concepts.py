"""Branch `explain` (SYSTEM_SPEC 9, "WHAT A MACRO STATE IS"): the known concepts of chess as rules. Each is held to a position made for it."""
import chess

from catspace.incubator.analyst.experiments.macro_states import concepts as C

RULE = {c.key: c for c in C.CONCEPTS}


def v(key, fen, side=True):
    return RULE[key].rule(chess.Board(fen), side)


def test_every_concept_has_a_level_a_saying_and_a_definition_and_reads_the_start():
    b = chess.Board()
    got = C.read(b)
    assert len(got) == len(C.FACTS) and list(got) == [k for k, _ in C.FACTS]
    for c in C.CONCEPTS:
        assert c.level in (C.BEGINNER, C.INTERMEDIATE, C.ADVANCED) and c.said and len(c.definition) > 15
    assert got["undeveloped.mover"] == 4 and got["can_castle.mover"] == 1 and got["queens_off"] == 0 and got["islands.mover"] == 1
    assert got["passed.mover"] == 0 and got["open_files"] == 0 and got["centre_open"] == 0 and got["stuck.mover"] == 5 and got["hanging.other"] == 0


def test_beginner():
    assert v("hanging", "4k3/8/8/3n4/8/8/8/3RK3 b - - 0 1", False) == 1 and v("hanging", "4k3/8/4p3/3n4/8/8/8/3RK3 b - - 0 1", False) == 0
    assert v("attacked_by_lesser", "4k3/8/8/3r4/4P3/8/8/4K3 b - - 0 1", False) == 1
    assert v("loose", "4k3/8/8/3n4/8/8/8/4K3 w - - 0 1", False) == 1
    assert v("castled", "4k3/8/8/8/8/8/5PPP/5RK1 w - - 0 1") == 1 and v("king_in_centre", "4k3/8/8/8/8/8/8/4K3 w - - 0 1") == 1
    assert v("pinned", "4k3/4r3/8/8/8/8/4N3/4K3 w - - 0 1") == 1
    assert v("back_rank", "3rk3/8/8/8/8/8/5PPP/6K1 w - - 0 1") == 1 and v("back_rank", "3rk3/8/8/8/8/7P/5PP1/6K1 w - - 0 1") == 0
    assert v("bishop_pair", "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1") == 1 and v("queens_off", "4k3/8/8/8/8/8/8/4K3 w - - 0 1") == 1


def test_pawns():
    assert v("passed", "4k3/8/8/8/8/8/P7/4K3 w - - 0 1") == 1
    assert v("outside_passed", "4k3/5ppp/8/8/8/8/P4PPP/4K3 w - - 0 1") == 1 and v("outside_passed", "4k3/8/8/8/3P4/8/P4PPP/4K3 w - - 0 1") == 0
    assert v("outside_passed", "4k3/ppp5/8/8/8/8/5PPP/4K3 w - - 0 1") == 0
    assert v("protected_passed", "4k3/8/8/3P4/2P5/8/8/4K3 w - - 0 1") == 1 and v("connected_passed", "4k3/8/8/2PP4/8/8/8/4K3 w - - 0 1") == 2
    assert v("isolated", "4k3/8/8/8/8/8/P1P5/4K3 w - - 0 1") == 2 and v("isolated_queen_pawn", "4k3/8/8/8/3P4/8/PP3PPP/4K3 w - - 0 1") == 1
    assert v("doubled", "4k3/8/8/8/2P5/2P5/8/4K3 w - - 0 1") == 1 and v("islands", "4k3/8/8/8/8/8/PP1P2PP/4K3 w - - 0 1") == 3
    assert v("backward", "4k3/8/8/2p5/2P1P3/3P4/8/4K3 w - - 0 1") == 1
    assert v("pawn_chain", "4k3/8/8/8/3P4/2P5/8/4K3 w - - 0 1") == 1 and v("blocked_pawns", "4k3/8/8/3p4/3P4/8/8/4K3 w - - 0 1") == 1
    assert v("pawn_tension", "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1") == 1 and v("queen_side_majority", "4k3/p7/8/8/8/8/PP6/4K3 w - - 0 1") == 1
    assert v("king_side_majority", "4k3/p7/8/8/8/8/PP6/4K3 w - - 0 1") == 0


def test_files_pieces_and_centre():
    assert v("open_files", "4k3/p7/8/8/8/8/PP6/4K3 w - - 0 1") == 6
    assert v("rook_open_file", "4k3/p7/8/8/8/8/P7/3RK3 w - - 0 1") == 1 and v("rook_half_open_file", "4k3/3p4/8/8/8/8/P7/3RK3 w - - 0 1") == 1
    assert v("rook_seventh", "4k3/R7/8/8/8/8/8/4K3 w - - 0 1") == 1
    assert v("doubled_rooks", "4k3/8/8/8/8/3R4/8/3RK3 w - - 0 1") == 1 and v("connected_rooks", "4k3/8/8/8/8/8/8/R2RK3 w - - 0 1") == 1
    assert v("opposite_bishops", "4kb2/8/8/8/8/8/8/4KB2 w - - 0 1") == 1 and v("opposite_bishops", "2b1k3/8/8/8/8/8/8/4KB2 w - - 0 1") == 0
    assert v("outpost", "4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1") == 1 and v("outpost", "4k3/2p5/8/3N4/4P3/8/8/4K3 w - - 0 1") == 0
    assert v("knight_rim", "4k3/8/8/8/N7/8/8/4K3 w - - 0 1") == 1
    assert v("mobility", "4k3/8/8/8/8/8/8/N3K3 w - - 0 1") == 2 and v("mobility", "4k3/8/8/8/2p5/8/8/N3K3 w - - 0 1") == 1
    assert v("central_pawns", "4k3/8/8/8/3PP3/8/8/4K3 w - - 0 1") == 2 and v("centre_control", "4k3/8/8/8/8/2N5/8/4K3 w - - 0 1") == 2
    assert v("centre_tension", "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1") == 1 and v("centre_tension", "4k3/8/8/p7/1P6/8/8/4K3 w - - 0 1") == 0
    assert v("centre_blocked", "4k3/8/3p4/3Pp3/4P3/8/8/4K3 w - - 0 1") == 1 and v("centre_blocked", "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1") == 0
    assert v("centre_open", "4k3/p7/8/8/8/8/P7/4K3 w - - 0 1") == 1
    assert v("space", "4k3/8/8/8/8/8/8/4K3 w - - 0 1") == 12 and v("space", "4k3/8/8/3p4/8/8/8/4K3 w - - 0 1") == 10
    assert v("fianchetto", "4k3/8/8/8/8/8/6B1/4K3 w - - 0 1") == 1


def test_the_king_and_the_ending():
    assert v("king_shield", "4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1") == 3 and v("king_open_files", "4k3/8/8/8/8/8/5P1P/6K1 w - - 0 1") == 1
    assert v("king_attackers", "4k3/8/8/8/8/5q2/8/6K1 w - - 0 1") == 1 and v("king_defenders", "4k3/8/8/8/8/5N2/8/6K1 w - - 0 1") == 1
    assert v("pawn_storm", "4k3/8/8/8/6p1/8/8/6K1 w - - 0 1") == 1 and v("pawn_storm", "4k3/6p1/8/8/8/8/8/6K1 w - - 0 1") == 0
    assert v("opposite_castling", "2k5/8/8/8/8/8/8/6K1 w - - 0 1") == 1 and v("king_centre_distance", "4k3/8/8/8/8/8/8/K7 w - - 0 1") == 3
    assert v("opposition", "8/8/4k3/8/4K3/8/8/8 b - - 0 1", True) == 1 and v("opposition", "8/8/4k3/8/4K3/8/8/8 b - - 0 1", False) == 0
    assert v("uncatchable_passed", "8/8/8/P7/8/8/8/4K2k w - - 0 1") == 1 and v("uncatchable_passed", "8/8/8/P2k4/8/8/8/4K3 w - - 0 1") == 0
    assert v("rook_behind_passed", "4k3/8/8/P7/8/8/8/R3K3 w - - 0 1") == 1
    assert v("wrong_bishop", "4k3/8/8/7P/8/8/8/4KB2 w - - 0 1") == 1 and v("wrong_bishop", "4k3/8/8/P7/8/8/8/4KB2 w - - 0 1") == 0
    assert v("holes", "4k3/8/8/8/8/8/8/4K3 w - - 0 1") == 8 and v("holes", "4k3/8/8/8/8/8/1PPPPPP1/4K3 w - - 0 1") == 0
    assert v("stuck", "4k3/8/8/8/8/8/PPP5/RK6 w - - 0 1") == 1 and v("one_square", "4k3/8/8/8/8/8/P1P5/RK6 w - - 0 1") == 0


def test_what_is_told_reads_as_english():
    said = C.told(chess.Board("4k3/5ppp/8/8/8/8/P4PPP/4K3 w - - 0 1"), True)
    assert "outside passed pawns: 1" in said and "the queens are off" in said
