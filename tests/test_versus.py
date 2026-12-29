"""TWO KINDS OF THE ENGINE AGAINST EACH OTHER (roadmap R18; SYSTEM_SPEC 9, 'DERIVED FACTS', (64)): `catspace/engine/versus.py`. Held here:
a kind is read from its words and a wrong option is refused; a kind against itself takes exactly a half of every opening (the games
are the same games every time); the lines count what the rows say, and the standard error is taken over the pairs of an opening.
Who runs it: pytest. No outside program is called."""
import pytest

from catspace.engine import versus as V

OPENING = ["e2e4", "e7e5", "g1f3", "b8c6"]


def test_a_kind_is_read_from_its_words_and_a_wrong_option_is_refused():
    assert V.kind("") == {} and V.kind("planner=advice,proposer=bstar") == {"planner": "advice", "proposer": "bstar"}
    with pytest.raises(ValueError):
        V.kind("depth=3")


def test_a_kind_against_itself_takes_exactly_a_half_of_an_opening():
    rows = V.play_pair((0, OPENING, {}, {}, 5.0, 16))
    assert [r["a_is"] for r in rows] == ["white", "black"] and all(r["error"] is None for r in rows)
    assert rows[0]["san"] == rows[1]["san"] and rows[0]["a_points"] + rows[1]["a_points"] == 1.0   # the same game twice
    assert rows[0]["plies"] == 16 and rows[0]["ended"] is None and rows[0]["questions_a"] == rows[1]["questions_b"]
    assert rows[0]["san"].startswith("1. e4 e5 2. Nf3 Nc6")


def test_two_kinds_play_a_game_each_with_its_own_planner():
    g = V.play_game(OPENING, {"planner": "advice"}, {"planner": "none"}, most=10)
    assert g["plies"] == 10 and len(g["questions_white"]) == 3 and len(g["questions_black"]) == 3 and g["white_points"] == 0.5


def test_the_lines_count_what_the_rows_say_and_the_error_is_over_the_pairs():
    row = lambda i, c, p, e="checkmate": {"opening": i, "a_is": c, "error": None, "a_points": p, "ended": e, "plies": 40, "questions_a": [4], "questions_b": [6], "slowest": 0.1}
    rows = [row(0, "white", 1.0), row(0, "black", 1.0), row(1, "white", 1.0), row(1, "black", 0.0), row(2, "white", 0.5, "threefold_repetition"), row(2, "black", 0.5, None),
            {"opening": 3, "a_is": "white", "error": "broken"}, row(3, "black", 1.0)]
    lines = V.lines(rows, "planner=advice", "")
    assert "4 openings" in lines[0] and "3 whole pairs, 1 left out" in lines[0] and "`the engine` (B)" in lines[0]
    # the pairs score 1, 0.5, 0.5: mean 0.667, their standard deviation 0.289 over the root of 3
    assert "SCORE OF A 0.667 of 6 games (won 3, drawn 2, lost 1); one standard error 0.167" in lines[1] and "a lead under 0.333" in lines[1]
    assert "A white: score 0.833 of 3" in lines[2] and "A black: score 0.500 of 3" in lines[3]
    assert "A took both games in 1, B both in 0, level in 2" in lines[4]
    assert "checkmate 4, not ended 1, threefold repetition 1" in lines[5] and "A median 4" in lines[6] and "B median 6" in lines[6]
    assert all(x.startswith("OBS ") for x in lines)


def test_a_game_that_ends_gives_each_kind_its_own_points_and_the_kind_asked_is_the_kind_made():
    """Added after the review of 2026-12-27: the tests before passed with the points of white given to A in both games, and with the kind ignored."""
    rows = V.play_pair((0, ["f2f3", "e7e5", "g2g4"], {}, {}, 5.0, 40))      # black mates at once in both games
    assert [r["ended"] for r in rows] == ["checkmate", "checkmate"] and [r["a_points"] for r in rows] == [0.0, 1.0]
    assert V._make({"planner": "none", "again": "blind"}).options == {"planner": "none", "again": "blind"}
    assert V._make({"loop": "as_built"}).name == "as_built" and V._make({}).name == "by_questions"


def test_what_the_plan_did_at_a_decision_is_read_from_the_last_asking_and_tells_a_changed_move_from_the_move_in_hand():
    from catspace.engine import versus as VS
    st = lambda *ds: {"stages": [{"data": d} for d in ds]}
    plan = {"slot": "plan", "hand": "e2e4", "standing": 3}
    assert VS.plan_use(st()) == "not reached"
    assert VS.plan_use(st({"slot": "plan", "named": False})) == "one move stands"
    assert VS.plan_use(st({"slot": "plan", "named": False, "why": "time"})) == "no time"
    assert VS.plan_use(st(plan, {"slot": "execute", "kept": False, "move": "g1f3"})) == "served nothing kept"
    assert VS.plan_use(st(plan, {"slot": "execute", "kept": True, "move": "g1f3"})) == "chose another move"
    assert VS.plan_use(st(plan, {"slot": "execute", "kept": True, "move": "e2e4"})) == "kept the move in hand"
    assert VS.plan_use(st(plan, {"slot": "execute", "kept": True, "move": "g1f3"}, {"slot": "plan", "named": False})) == "one move stands"   # the last asking

