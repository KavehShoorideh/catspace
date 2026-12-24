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
