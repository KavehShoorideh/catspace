"""THE CONTRAST FROM PYTHON (SYSTEM_SPEC 9, 'DERIVED FACTS', (24); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE CONTRAST").

What it is: the door `cs_threats.contrast` held on a move as the foil (the queen sacrifice after the queen is taken: the knight to f2 and not to
g3) and the wording by template of `experiments/explain/contrast.py` held to say what the data holds. The position as the foil (the rook puzzle,
the king on h4 and on h7) is judged in the Rust tests of `rust/threats_reader/src/contrast.rs`, where it takes ten seconds.
Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import cs_threats

from catspace.incubator.analyst.experiments.explain.contrast import plain

QUEEN_TAKEN = "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2"


def test_a_move_as_the_foil_says_how_each_meets_the_threat_and_what_the_foil_comes_to():
    c = cs_threats.contrast(QUEEN_TAKEN, foil_move="h1g3", fact_move="h1f2", fuse=1500)
    assert c["kind"] == "move" and c["fact"]["threats"] == ["f8f1"] and not c["fact"]["no_move"]
    assert c["key"]["meets"] == [("f8f1", "stands between")] and c["foil_move"]["meets"] == [("f8f1", "a guard comes")]
    assert "leaves the other side no move" in c["foil_move"]["comes_to"]
    said = plain(c)
    assert said[0] == "Were we to pass: the other side mates by Rf1#."
    assert said[1].startswith("Nf2 works") and "stands between" in said[1]
    assert said[2].startswith("Ng3 does not") and "a guard comes" in said[2] and "leaves the other side no move" in said[2]


def test_the_foil_is_one_of_a_position_and_a_move():
    for bad in (dict(), dict(foil_fen=QUEEN_TAKEN, foil_move="h1g3"), dict(foil_move="h1h8", fact_move="h1f2")):
        try:
            cs_threats.contrast(QUEEN_TAKEN, fuse=200, **bad)
        except ValueError:
            continue
        raise AssertionError(f"taken: {bad}")
