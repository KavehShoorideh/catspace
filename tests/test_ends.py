"""THE THREE ENDS READ OFF EACH KING'S FRAME (SYSTEM_SPEC 9, 'DERIVED FACTS', (33); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE THREE ENDS").

What it is: `cs_threats.ends` held on the queen sacrifice (our king's one free place and the rook's check along rank 1; their king's none, the two
checks that are mate but for the rook's taking; the rook their only mover; the rook tied to rank 8, leaving it with check alone) and the wording
of `experiments/explain/ends.py` held to say them. Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import cs_threats

from catspace.incubator.analyst.experiments.explain.ends import ahead, words

QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


def test_the_queen_sacrifice_is_read_off_the_two_frames():
    e = cs_threats.ends(QUEEN)
    ours, theirs = e["sides"]
    assert (ours["king"], ours["free"]) == ("a1", 1) and all(l["role"] == "rook" and l["line"] == "rank 1" for l in ours["landings"] if l["followed"] and not l["needs"])
    assert [l["now"] for l in ours["landings"] if l["mate"] and l["now"]] == ["h8h1"]
    # the rook come to b1 is taken by the king, and that leaves the other side no move: the draw
    assert next(l for l in ours["landings"] if l["at"] == "b1")["answers"] == [("a1b1", "takes", "no move follows")]
    assert (theirs["free"], theirs["king_moves"], theirs["only_mover"]) == (0, 0, "h8")
    near = {l["now"]: l["answers"] for l in theirs["landings"] if l["now"]}
    assert near["a3f8"] == [("h8f8", "takes", "holds")] and near["d7d8q"] == [("h8d8", "takes", "holds")]
    tie = {t[0]: t for t in theirs["ties"]}["d7d8q"]
    assert tie[3] == ["h8h1"] and "h8g8" in tie[1] and all(u[2] == "h" for u in tie[2])
    # stage Y: how limiting (9 of our 16 moves let the mate in, the knight's two come to no move), and every line a row of the log
    first = {t[0]: t for t in ours["ties"]}["h8h1"]
    assert (len(first[2]), first[4], tuple(ours["open"])) == (9, ["h1f2", "h1g3"], (5, 16)) and "a3f8" in first[3]
    assert all((l["chance"] > 0) == l["followed"] and l["came_to"] in ("mate", "answered", "needs can be met", "needs cannot be met", "set aside") for s in e["sides"] for l in s["landings"])
    assert all(not l["followed"] and l["came_to"] == "set aside" for s in cs_threats.ends(QUEEN, follow=0)["sides"] for l in s["landings"] if l["depth"] > 0)
    # stage Z: the signal is the line's own goal reached, not what it leads to
    assert first[5] is True and all(t[5] for t in theirs["ties"])
    assert {l["now"]: l["reached"] for l in theirs["landings"] if l["now"]} == {"a3f8": True, "d7d8q": True, "d7d8r": True}
    assert all(l["reached"] is None for s in e["sides"] for l in s["landings"] if not l["now"])
    said = " | ".join(words(QUEEN, e))
    assert "IT CAN BE PLAYED NOW AND IS MATE: h8h1" in said and "THE ROOK ON H8 IS ITS ONLY MOVER" in said and "1 leave with check (h8h1)" in said


def test_a_mate_that_needs_a_unit_is_asked_and_what_came_of_it_is_said():
    # the rook puzzle: no one check covers both free places of their king; a bishop's check leaves one open, a need of a second unit
    e = cs_threats.ends("8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1")
    theirs = e["sides"][1]
    assert theirs["free"] == 2 and not any(l["followed"] and not l["needs"] for l in theirs["landings"])
    l = next(l for l in theirs["landings"] if l["now"] == "a6d3")
    assert l["depth"] == 1 and [p for p, _ in l["needs"]] == ["a2"] and l["came_to"].startswith("needs")


def test_the_facts_of_the_positions_ahead_are_said_at_the_position_now():
    # stage Z (36): the queen taken; after the promotion is taken none of our moves stays open, and that is said here, with the path
    fen = "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2"
    said = ahead(fen, cs_threats.ends(fen), cs_threats.ENDS_FOLLOW)
    assert len(said) == 3 and said[0].startswith("after Nf2, 11 replies")
    assert any(line.startswith("after d8=Q+, 1 replies") and "d8d1 mates us at once; 0 of our 3 moves stay open" in line for line in said)


def test_the_harness_classes_every_move_and_counts_a_unit():
    # stage AA (37): `ends_bench.py`, on the queen sacrifice as one row of the puzzle file would give it (the other side's move first)
    from catspace.incubator.analyst.experiments.explain.ends_bench import CLASSES, classes, unit
    import chess
    cls, struck, read = classes(chess.Board(QUEEN), cs_threats.ENDS_FOLLOW)
    assert read and len(cls) == 16 and set(cls.values()) <= set(CLASSES) and cls["a3f8"] == "covers all, answered" and cls["h1f2"] == "nothing said"
    assert len(struck) == 11 and "a3f8" not in struck
    # a row: the other side's move first (the rook from h8 to h7), then the solver's
    row = ("1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/1K5N b - - 0 1", "h8h7 a3f8", cs_threats.ENDS_FOLLOW, "ends")
    (first, c), = unit(row)
    assert first and c["units"] == 1 and c["moves: BASE any move"] == sum(c["moves: " + k] for k in CLASSES) and c["sol struck"] == 0


def test_the_facts_are_questions_of_the_table_each_with_what_it_rests_on():
    # stage AB (38): `cs_threats.facts`; a derived fact rests on the facts it asked, the verifier refuses none, every question stands
    f = cs_threats.facts(QUEEN)
    rows = {r["name"]: r for r in f["rows"]}
    assert (f["rejected"], f["left"]) == (0, 0) and f["base"] > 0 and f["derived"] > 0 and all(r["stands"] for r in f["rows"])
    assert rows["opens()@0"]["least"] == 5 and len(rows["opens()@0"]["depends_on"]) == 16
    assert "tie(h8h1,a3f8)@0" in rows["open(a3f8)@0"]["depends_on"] and rows["open(h1g3)@0"]["least"] == 0
    assert rows["duties(h8)@1"]["least"] == 3 and rows["only_mover(h8)@1"]["verified"] is True
    # the harness by the facts: the same strikes as the reading, and the queen's check is on a guard of two duties
    from catspace.incubator.analyst.experiments.explain.ends_bench import classes, classes_by_facts
    import chess
    cls, struck, _, more = classes_by_facts(chess.Board(QUEEN), cs_threats.ENDS_FOLLOW)
    assert struck == classes(chess.Board(QUEEN), cs_threats.ENDS_FOLLOW)[1] and cls["a3f8"] == "on a guard of two duties" and more["facts: refused by the verifier"] == 0


def test_the_same_facts_through_the_games_own_interface_and_in_a_game_won_another_way():
    # stage AC (39): `cs_threats.facts(game=...)`, the base read through `cs_game::Game` alone
    chess_way = {r["name"]: r for r in cs_threats.facts(QUEEN)["rows"]}
    game_way = {r["name"]: r for r in cs_threats.facts(QUEEN, game="chess")["rows"]}
    for name in ("opens()@0", "open(a3f8)@0", "open(h1g3)@0", "forced(h8h1)@0", "forced(a3f8)@1", "forced(d7d8q)@1"):
        assert chess_way[name]["least"] == game_way[name]["least"], name
    # king of the hill: the king's step to the middle is a win at once, and is said by the same code
    hill = {r["name"]: r for r in cs_threats.facts("k7/8/8/8/8/4K3/8/7r w - - 0 1", game="kingofthehill")["rows"]}
    assert hill["landing(e3e4)@1"]["least"] == 2 and hill["forced(e3d4)@1"]["least"] == 1
    from catspace.incubator.analyst.experiments.explain.ends_bench import classes_by_game
    import chess
    cls, struck, _, more = classes_by_game(chess.Board(QUEEN), cs_threats.ENDS_FOLLOW)
    assert cls["a3f8"] == "a check, answered" and len(struck) == 11 and more["agree: the same moves struck"]
