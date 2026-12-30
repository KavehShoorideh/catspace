"""The sayings beside the outside program (`catspace/engine/explain/sayings.py`, roadmap R8): the marks of a move are those of the reader play
uses, and the table compares inside one position and counts only positions that hold both kinds of move."""
import chess
import pytest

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


def test_the_margin_counts_only_the_sayings_shown_and_the_order_is_read_inside_one_position():
    kept = {"served": ["develop"], "hurt": ["keep_the_shield"]}
    assert S.margin({"develop": 1, "castle": 1, "keep_the_shield": -1, "guard_the_loose": -1}, None) == 0
    assert S.margin({"develop": 1, "castle": 1, "keep_the_shield": -1, "guard_the_loose": -1}, kept) == 0
    assert S.margin({"castle": 1}, kept) == 0 and S.margin({"develop": 1}, kept) == 1 and S.margin({"guard_the_loose": -1}, kept) == 0
    rows = [{"game": g, "speak": ["develop"], "loud_kept": False,
             "moves": [("quiet safe", 0.0, {"develop": 1}, True), ("quiet safe", 0.1, {}, False), ("quiet safe", 0.3, {"castle": 1}, False)]} for g in (0, 1)]
    o = S.order_test(rows, kept)
    assert o["positions"] == 2 and abs(o["mean"] - (-0.2)) < 1e-9          # the developing move against the two others
    assert abs(S.order_test(rows, None)["mean"] - 0.05) < 1e-9              # every saying one: two moves share the greatest margin
    pk = S.pick_test(rows, kept)   # shown puts the developing move first (loss 0.0); every saying one puts it and the castling move (0.15)
    assert pk["positions"] == 2 and pk["same"] == 0 and abs(pk["mean"] - (-0.15)) < 1e-9
    w = {"served": ["develop", "castle"], "hurt": [], "weighed": True, "weight": {"develop": {"served": 0.01}, "castle": {"served": 0.05}}}
    assert S.margin({"develop": 1}, w) == 0.01 and abs(S.pick_test(rows, w)["mean"] - 0.15) < 1e-9   # by size the castling move alone is first


def test_the_marks_of_a_move_are_what_the_planner_counts_for_it():
    """The review of 2026-12-29: what is measured is what is played. For every legal move the sum of the marks is `Advice.does`'s margin,
    also where the move makes a saying speak that did not (a piece gone home)."""
    from catspace.engine import plans
    b = chess.Board()
    for u in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8e7", "e1g1", "g8f6", "d2d3", "e8g8", "c1e3"):
        b.push_uci(u)
    A = plans.Advice()
    before = A.read(b)
    legal = [m.uci() for m in b.legal_moves]
    speak, got = S.marks(b.fen(), legal)
    assert [sum(g.values()) for g in got] == [A.does(b, chess.Move.from_uci(u), before)["margin"] for u in legal]
    assert any(a not in speak for g in got for a in g)   # some move here makes a saying speak



def test_the_marks_are_those_of_the_kind_named_and_steps_reads_the_ways_advice_does_not():
    run = "8/8/8/8/n1p4P/5kP1/2K5/8 w - - 0 54"
    try:
        S._as("steps")
        speak, got = S.marks(run, ["h4h5", "c2d1"])
        assert "push_the_passed_pawn" in speak and got[0]["push_the_passed_pawn"] == 1 and got[1]["king_to_the_centre"] == -1
    finally:
        S._as("advice")
    speak, got = S.marks(run, ["h4h5"])
    assert "push_the_passed_pawn" not in speak and "push_the_passed_pawn" not in got[0]
    with pytest.raises(ValueError):
        S._as("wishes")
    S._as("advice")
