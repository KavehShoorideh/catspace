"""THE OTHER SIDE'S GOAL AND ITS REFUTATION FROM PYTHON (SYSTEM_SPEC 9, 'DERIVED FACTS', (18); docs/ANALYST_PLAN.md, the note of 2026-12-23,
stage J).

What it is: the door `cs_threats.frame_game` held on the queen sacrifice after the queen is taken (the rook's mate on the first rank is the threat;
the knight meets it by standing between; the guard from g3 is refused because it ends with Black left no move) and on the rook puzzle with the
white king on h7 (every step of the king is refused for the same reason). The judging of the piece is in the Rust tests of
`rust/threats_reader/src/frame_game.rs`; here the door.
Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import cs_threats

QUEEN_TAKEN = "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2"
KING_ON_H7 = "8/7K/7B/8/8/1B6/pp6/bk6 w - - 0 5"


def test_the_threat_is_named_and_each_move_says_how_it_meets_it_and_what_it_comes_to():
    g = cs_threats.frame_game(QUEEN_TAKEN, fuse=1500)
    assert g["threats"] == ["f8f1"]
    by = {m["uci"]: m for m in g["moves"]}
    assert by["h1f2"]["meets"] == [("f8f1", "stands between")]
    assert by["h1g3"]["meets"] == [("f8f1", "a guard comes")]
    assert "leaves the other side no move" in by["h1g3"]["comes_to"]
    assert by["d7d8n"]["comes_to"] == "not held: does not meet f8f1"
    assert g["chosen"] == "h1f2" and g["won_in"] is None
    assert any(r["comes_to"] == ["won in 1"] and "f8f5" in r["replies"] for r in g["replies"]), g["replies"]


def test_a_step_of_the_king_that_leaves_the_other_side_no_move_is_refused_with_that_reason():
    g = cs_threats.frame_game(KING_ON_H7, fuse=1500)
    assert g["threats"] == []
    by = {m["uci"]: m["comes_to"] for m in g["moves"]}
    for step in ("h7g6", "h7g7", "h7g8", "h7h8"):
        assert by[step] == "not held: leaves the other side no move", (step, by[step])


def test_goals_are_data_given_through_the_door_and_the_setter_by_hand_stands_where_none_are_given():
    hand = cs_threats.frame_game("1k6/pPpr2p1/P1P3P1/8/8/1p6/1P3N2/K7 w - - 0 4")
    assert hand["setter"] == "by hand" and hand["ours"][0] == "mate" and hand["their_goals"] == ["mate", "no move"]
    assert hand["won_in"] == 1 and hand["by"].startswith("gain") and hand["line"][0] == "c6d7"
    g = cs_threats.frame_game("1k5r/pPpP2p1/P1P3P1/8/5N2/1p6/1P6/K7 w - - 0 5", goals=["mate", "gain:3", "unit:f4:f6"])
    assert (g["setter"], g["won_in"], g["by"], g["verified"], g["scope"]) == ("given", 2, "unit:f4:f6", True, ["f4"])
    try:
        cs_threats.frame_game(QUEEN_TAKEN, goals=["win"])
    except ValueError as e:
        assert "none of" in str(e)
    else:
        raise AssertionError("a goal that is no goal was taken")


def test_the_proof_kind_brings_the_knight_to_f6_and_steps_are_read_in_their_order():
    g = cs_threats.frame_game(QUEEN_TAKEN, by="proof", scope="every", goals=["mate", "gain:3", "unit:h1:f6"], fuse=20000)
    assert g["opening"] == "proof" and g["won_in"] is not None and g["verified"] and g["chosen"] == "h1f2"
    late = cs_threats.frame_game("1k1r4/pPpP2P1/P1P5/8/8/1K6/1P6/8 w - - 0 1", by="proof", scope="every", goals=["mate"], steps=["unit:b2:b5", "unit:b3:f7"], moves=6, fuse=20000)
    assert late["steps"] == ["unit:b2:b5", "unit:b3:f7"] and late["won_in"] is not None and late["verified"]
    try:
        cs_threats.frame_game(QUEEN_TAKEN, steps=["gain:1"])
    except ValueError as e:
        assert "proof" in str(e)
    else:
        raise AssertionError("steps were taken by the opening that does not read them")


def test_the_steps_read_off_a_line_come_back_as_texts_and_mate_may_be_the_last_step_only():
    # stage N (SYSTEM_SPEC 9, 'DERIVED FACTS', (23)): the knight comes to f6 and is taken, the king walks and takes the pawn back
    line = "h1f2 f8h8 f2h3 h8f8 h3f4 f8h8 f4h5 h8f8 h5f6 g7f6 a1b1 f8h8 b1c1 f6f5 c1d1 f5f4 g6g7 h8g8 d1e2 g8d8 e2f3 d8g8 f3f4 g8d8".split()
    assert cs_threats.steps_of_line(QUEEN_TAKEN, line) == ["unit:h1:f6", "unit:g6:g7", "unit:a1:f3", "gain:1"]
    for bad, word in ((dict(fen=QUEEN_TAKEN, line=["h1h8"]), "not a move"),):
        try:
            cs_threats.steps_of_line(**bad)
        except ValueError as e:
            assert word in str(e)
        else:
            raise AssertionError("a line that cannot be played was taken")
    # a queen and the king: a mate in one given as the only step is the mate
    g = cs_threats.frame_game("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", by="proof", scope="every", goals=["mate"], steps=["mate"], moves=3, fuse=5000)
    assert g["steps"] == ["mate"] and g["verified"], g
    try:
        cs_threats.frame_game(QUEEN_TAKEN, by="proof", goals=["mate"], steps=["mate", "gain:1"])
    except ValueError as e:
        assert "the last may be `mate`" in str(e)
    else:
        raise AssertionError("mate was taken as a step that is not the last")


def test_the_other_side_holds_is_said_of_a_closed_set_walked_again_by_the_rules_and_a_reply_named_from_outside_only_orders_it():
    # stage R (SYSTEM_SPEC 9, 'DERIVED FACTS', (27)): king and rook pawn on the seventh, the other king in the corner
    h = cs_threats.holds("k7/P7/K7/8/8/8/8/8 w - - 0 1", their_goals=["mate", "no move", "gain:1"], fuse=5000)
    assert h["holds"] and h["verified"] and not h["fused"] and not h["broken"] and h["asked_of_replier"] == 0
    assert dict(h["answers"])["a6b6"] == "the other side has no move"
    asked = []
    again = cs_threats.holds("k7/P7/K7/8/8/8/8/8 w - - 0 1", their_goals=["mate", "no move", "gain:1"], fuse=5000, replier=lambda fen: asked.append(fen) or "a8a7")
    assert again["holds"] and again["verified"] and again["asked_of_replier"] == len(asked) > 0
    # a mate in one: the other side cannot hold, and nothing is called held
    won = cs_threats.holds("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", fuse=5000)
    assert won["broken"] and not won["holds"] and not won["verified"]
    g = cs_threats.frame_game("k7/P7/K7/8/8/8/8/8 w - - 0 1", by="hold", goals=["mate"], their_goals=["mate", "no move", "gain:1"])
    assert g["opening"] == "hold" and g["never"] and g["verified"]



def test_the_proof_counts_its_questions_by_step_and_by_the_question_that_asked():
    # stage W (SYSTEM_SPEC 9, 'DERIVED FACTS', (32)): a count, no part of any answer
    g = cs_threats.frame_game("8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1", by="proof", scope="every", goals=["mate"], steps=["unit:a6:b3", "unit:h4:d3", "mate"], fuse=20_000)
    assert g["won_in"] is not None and len(g["census_steps"]) == 3
    assert sum(r[0] for r in g["census_steps"]) == g["states"], "every time the children of a node were made is counted under its step"
    asked = dict(g["census_asked"])
    assert len(asked) == 6 and 0 < sum(asked.values()) <= g["positions"] and asked["other"] == 0
