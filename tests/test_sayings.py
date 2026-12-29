"""The sayings beside the outside program (`catspace/engine/explain/sayings.py`, roadmap R8): the marks of a move are those of the reader play
uses, and the table compares inside one position and counts only positions that hold both kinds of move."""
import chess

from catspace.engine.explain import sayings as S

FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8"


def test_a_move_that_develops_serves_the_saying_and_only_sayings_that_speak_are_marked():
    speak, got = S.marks(FEN, ["c1d2", "h2h3"])
    assert "develop" in speak
    assert got[0].get("develop") == 1 and "develop" not in got[1]
    assert all(a in speak for g in got for a in g)


def test_the_table_counts_only_positions_with_both_kinds_and_takes_the_difference_inside_one():
    rows = [
        {"game": 0, "speak": ["develop"], "loud_kept": False, "moves": [("quiet safe", 0.0, {"develop": 1}, True), ("quiet safe", 0.1, {}, False)]},
        {"game": 1, "speak": ["develop"], "loud_kept": False, "moves": [("quiet safe", 0.0, {"develop": 1}, False), ("quiet", 0.3, {}, True)]},
        {"game": 2, "speak": ["develop"], "loud_kept": False, "moves": [("quiet safe", 0.2, {}, True)]},
    ]
    t = S.table(rows)
    c = t[("develop", "served", "quiet")]
    assert c["speaks"] == 3 and c["positions"] == 2
    assert abs(c["mean"] - (-0.2)) < 1e-9 and c["half_positions"] == [1, 1]
    assert abs(c["played"] - 0.5) < 1e-9 and abs(c["by_chance"] - 0.5) < 1e-9
    assert t[("develop", "served", "quiet safe")]["positions"] == 1          # the second position's other move is not safe
    assert ("develop", "served", "all") not in t                              # no row kept its loud moves
    assert S.verdict(c) == "too few"


def test_a_goal_not_served_is_asked_again_at_the_same_sides_next_turn():
    moves = [chess.Move.from_uci(u) for u in "e2e4 e7e5 g1f3 b8c6 a2a3 a7a6 h2h3".split()]
    got = S.waits(moves, first=4)            # white's a3 at ply 4 develops nothing though a move could; at ply 6 a move still can
    assert ("develop", True, True) in got
    assert all(len(r) == 3 for r in got)
