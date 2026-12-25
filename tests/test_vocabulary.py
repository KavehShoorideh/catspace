"""THE VOCABULARY (SYSTEM_SPEC 9, 'DERIVED FACTS', (40); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE VOCABULARY AS RULE TEXT").

What it is: every kind of fact the code names is a word of `experiments/explain/vocabulary.py`; every word's reference resolves (a relation its
rule-text file gives a signature for, an operation its file holds); and THE RULE TEXT IS THE MEANING: the frame of each king read by
`rules/derived/chess_frame.gdl` equals what `rust/threats_reader/src/ends.rs` reads, on seeded random positions and the queen sacrifice.
Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import random

import chess
import cs_threats

from catspace.incubator.analyst.experiments.explain import vocabulary as V

QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


def positions(n_games=20, seed=7):
    rng, out = random.Random(seed), [QUEEN, "4k3/8/8/8/8/8/8/R3K3 b - - 0 1", "3rk3/8/8/8/8/8/8/3QK3 b - - 0 1"]
    for _ in range(n_games):
        b = chess.Board()
        for ply in range(140):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
            if ply % 5 == 2:
                out.append(b.fen())
    return out


def test_every_kind_of_fact_is_a_word_and_every_reference_resolves():
    assert V.unresolved() == []
    assert V.kinds_named() - {k for w in V.WORDS for k in w[3]} == set()
    assert all(w[1] in ("rule text", "operation") for w in V.WORDS)
    # the 58 concepts are rows of the same table; one written as rule text names a relation a rule-text file gives
    from catspace.incubator.analyst.experiments.macro_states import concepts as C
    rows = V.words()
    assert len(rows) == len(V.WORDS) + len(C.CONCEPTS) and all(w[1] in ("rule text", "operation", "python rule") for w in rows)
    assert set(V.CONCEPT_RULES) <= {c.key for c in C.CONCEPTS} and all(V.file_of(rel) for rel, _ in V.CONCEPT_RULES.values())
    assert {c.key for c in C.CONCEPTS if c.level == "beginner"} <= set(V.CONCEPT_RULES), "every beginner's concept is rule text"


def test_every_concept_written_as_rule_text_equals_its_python_rule():
    # stage AE (41): the Python rule of 2026-12-19 is the copy, the rule text the meaning; held equal on seeded positions and the queen sacrifice
    from catspace.incubator.analyst.experiments.macro_states import concepts as C
    by, seen = {c.key: c for c in C.CONCEPTS}, 0
    for fen in positions(n_games=12, seed=5):
        b, got = chess.Board(fen), V.numbers(fen)
        for (key, white), n in got.items():
            assert n == by[key].rule(b, white), (key, fen, white, n, by[key].rule(b, white))
            seen += n > 0
    assert seen > 2000, seen
    # the queen sacrifice: by its definition (the king's OWN units ahead of it) white's back rank is NOT weak, a2 being shut by their pawn; what
    # holds there is the word of the frame, `rank_bound`: the king has no room off its rank
    assert V.numbers(QUEEN)[("back_rank", True)] == 0 and ("white",) in V.frame_rows(QUEEN)["rank_bound"] and ("black",) in V.frame_rows(QUEEN)["rank_bound"]
    assert "units hanging: 1" in V.told(QUEEN, True)


def test_the_rule_text_of_the_frame_is_what_the_rust_reads():
    sq = lambda p: (p[0], p[1])
    seen = 0
    for fen in positions():
        rule, rust = V.frame_rows(fen), cs_threats.ends(fen)
        want = {r: set() for r in ("room", "shut_own", "shut_by")}
        for s in rust["sides"]:
            for place, free, why, by in s["frame"]:
                if free:
                    want["room"].add((s["framed"], *sq(place)))
                elif why == "its own unit stands there":
                    want["shut_own"].add((s["framed"], *sq(place)))
                else:
                    want["shut_by"] |= {(s["framed"], *sq(place), *sq(u)) for u in by}
        for r in want:
            assert rule[r] == want[r], (r, fen, sorted(rule[r] ^ want[r])[:6])
            seen += len(want[r])
        # `rank_bound`: every free place the Rust reads for the king lies on the king's own rank
        bound = {(s["framed"],) for s in rust["sides"] if all(place[1] == s["king"][1] for place, free, _, _ in s["frame"] if free)}
        assert rule["rank_bound"] == bound, (fen, rule["rank_bound"], bound)
        # the fact `bound` of the table is the same word (stage AF)
        said = {(("white", "black")[r["side"]],) for r in cs_threats.facts(fen)["rows"] if r["kind"] == "bound" and r["least"] == 1}
        assert said == rule["rank_bound"], (fen, said, rule["rank_bound"])
    assert seen > 1000, seen
    # the caveat of `flight` this closes: a king in check from a rook along the rank has no room on that rank behind it
    rows = V.frame_rows("4k3/8/8/8/8/8/8/R3K3 b - - 0 1".replace("R3K3", "4K3").replace("4k3/8", "R3k3/8"))
    assert ("black", "f", "8") in rows["swept"] and ("black", "f", "8") not in rows["room"]


def test_a_word_is_said_only_where_a_fact_rests_on_it():
    """Stage AF, (42): the door `SAY`. `support`: the mate on h1 is said with the frame it rests on, by the table's own record, and no concept
    is said (nothing read asks one); `all`, the kind before, still says every concept that holds."""
    rows = V.table(QUEEN)
    rests = {r["name"] for r in V.support(rows, "landing(h8h1)@0")}
    assert rests == {"beside(a2)@0", "beside(b1)@0", "beside(b2)@0", "covered(h8h1,b1)@0"}, rests
    said = V.in_words(QUEEN, True)
    assert said[0].startswith("h8h1 mates it: a check along its rank, the king has no room off its rank") and "a2 is borne on by b3" in said[0] and "b1 is then borne on by h1" in said[0]
    assert "against h8h1 9 let it in and 2 come to no move" in said[1]
    concepts = V.told(QUEEN, True)
    assert concepts and not any(c in line for c in concepts for line in said) and said[-1] == f"{len(concepts)} known concepts hold and nothing read rests on them"
    assert V.in_words(QUEEN, True, say="all")[2:] == concepts
    theirs = V.in_words(QUEEN, False)
    assert sum("mates but for the answer of the unit on h8 alone" in x for x in theirs) == 3 and "the unit on h8 is the only one with a move" in theirs
    # a position with no such check says so, and says no concept
    assert V.in_words(chess.STARTING_FEN, True)[0] == "no check on its king covers every free place now"


def test_material_is_said_from_the_questions_that_exist():
    """Stage AG, (43): the exchange and the unit put where it is lost are the questions of `ask.rs` in the same table; they are words of the
    vocabulary and are said of the side they are facts of."""
    rows = V.table(QUEEN)
    assert rows["exchange(b3)@0"]["least"] == 1 and rows["safe(a3,f8)@0"]["least"] == 9 and rows["exchange(h1)@1"]["least"] == 3
    said = V.in_words(QUEEN, True)
    assert "by taking it wins 1 on b3 (the exchange on that place alone)" in said and "by a taking it loses 3 on h1, were the other side to move" in said
    assert "3 of its 10 moves that take nothing put the unit where it is lost" in said
    assert {k for w in V.WORDS for k in w[3]} >= {"exchange", "safe", "gain"}
