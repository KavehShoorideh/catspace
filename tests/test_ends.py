"""THE THREE ENDS READ OFF EACH KING'S FRAME (SYSTEM_SPEC 9, 'DERIVED FACTS', (33); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE THREE ENDS").

What it is: `cs_threats.ends` held on the queen sacrifice (our king's one free place and the rook's check along rank 1; their king's none, the two
checks that are mate but for the rook's taking; the rook their only mover; the rook tied to rank 8, leaving it with check alone) and the wording
of `experiments/explain/ends.py` held to say them. Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import cs_threats

from catspace.incubator.analyst.experiments.explain.ends import words

QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


def test_the_queen_sacrifice_is_read_off_the_two_frames():
    e = cs_threats.ends(QUEEN)
    ours, theirs = e["sides"]
    assert (ours["king"], ours["free"]) == ("a1", 1) and all(l["role"] == "rook" and l["line"] == "rank 1" for l in ours["landings"])
    assert [l["now"] for l in ours["landings"] if l["mate"] and l["now"]] == ["h8h1"]
    # the rook come to b1 is taken by the king, and that leaves the other side no move: the draw
    assert next(l for l in ours["landings"] if l["at"] == "b1")["answers"] == [("a1b1", "takes", "no move follows")]
    assert (theirs["free"], theirs["king_moves"], theirs["only_mover"]) == (0, 0, "h8")
    near = {l["now"]: l["answers"] for l in theirs["landings"] if l["now"]}
    assert near["a3f8"] == [("h8f8", "takes", "holds")] and near["d7d8q"] == [("h8d8", "takes", "holds")]
    tie = {t[0]: t for t in theirs["ties"]}["d7d8q"]
    assert tie[3] == ["h8h1"] and "h8g8" in tie[1] and all(u[2] == "h" for u in tie[2])
    said = " | ".join(words(QUEEN, e))
    assert "IT CAN BE PLAYED NOW AND IS MATE: h8h1" in said and "THE ROOK ON H8 IS ITS ONLY MOVER" in said and "1 leave with check (h8h1)" in said


def test_a_king_with_room_gives_no_landing():
    # the rook puzzle: no one check covers both free places of the king; the reading says nothing there, and that is its limit
    e = cs_threats.ends("8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1")
    assert [len(s["landings"]) for s in e["sides"]] == [0, 0] and e["sides"][1]["free"] == 2
