"""THE STANDING MEASURE OF THE ENGINE (roadmap item R1; SYSTEM_SPEC 9, 'DERIVED FACTS', (60)): `catspace/engine/measure.py`. Held here:
the kind it names is what `engine()` makes with no option; a puzzle is scored right where every move of ours is the solution's or mates,
and wrong at the first move that is neither; the fixed set of puzzles is the same set twice; one game is played to its end with every
move legal; two runs are the same where every OBS line but those of time and of the match is equal; the lines of the match count
what its rows say (R11); what differs between two runs is said row by row, and a puzzle is solved by the kind named (R4). Who runs it: pytest. No outside program is called (the match itself is run by a person, not here);
the test of the fixed set is passed over where the puzzle file is not there."""
import pytest

from catspace.engine import engine
from catspace.engine import measure as M
from catspace.io import paths

BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
BEFORE = "6k1/5ppp/8/8/8/8/8/R4K2 b - - 0 1"   # a puzzle as the file writes one: their move first, then ours


def test_the_kind_measured_is_the_engine_with_no_option():
    assert M.default_kind() == M.KIND and engine().name == M.KIND["loop"]


def test_a_puzzle_is_right_where_our_move_is_the_solutions_or_mates():
    row = M.solve(("made_up", BEFORE, "g8h8 a1a8", 600, ["mate", "mateIn1"]))
    assert row["error"] is None and row["right"] and [d["move"] for d in row["decisions"]] == ["a1a8"]
    d = row["decisions"][0]
    assert d["says_mate"] and d["questions"] >= 0 and d["how"] and isinstance(d["settled"], bool)
    # the solution written as another move: ours mates, so it is right all the same (the file's own rule)
    assert M.solve(("made_up", BEFORE, "g8h8 a1a7", 600, ["mate"]))["right"]
    # a puzzle whose answer is a quiet move the engine does not play is wrong at that move, and nothing after it is asked
    wrong = M.solve(("made_up", BACK_RANK.replace(" w ", " b "), "h7h6 e1d1 g8h7 d1c1", 600, []))
    assert not wrong["right"] and len(wrong["decisions"]) == 1 and wrong["decisions"][0]["want"] == "e1d1"
    # a position that is not one is a row that says so
    assert M.solve(("made_up", "not a position", "e2e4 e7e5", 600, []))["error"]


def test_the_lines_of_the_puzzles_count_what_the_rows_say():
    rows = [M.solve(("a", BEFORE, "g8h8 a1a8", 600, ["mate"])), M.solve(("b", BACK_RANK.replace(" w ", " b "), "h7h6 e1d1", 1500, []))]
    lines = M.puzzle_lines(rows)
    assert "the whole line 1 of 2; the first move 1 of 2" in lines[1]
    assert "mate 1 of 1; no mate 0 of 1" in lines[2] and "under 1200 1 of 1; 1200 to 1799 0 of 1; 1800 and over 0 of 0" in lines[3]
    assert all(x.startswith("OBS ") for x in lines) and lines[-1].startswith("OBS TIME")


def test_the_fixed_set_of_puzzles_is_the_same_set_twice():
    if not (paths.assets_dir() / "lichess" / "lichess_db_puzzle.csv.zst").exists():
        pytest.skip("the puzzle file is not there")
    a, b = M.puzzle_rows(5), M.puzzle_rows(5)
    assert a == b and len(a) == 5 and len({r[0] for r in a}) == 5


def test_one_game_is_played_to_its_end_with_every_move_legal():
    lines = M.game(None, fen=BACK_RANK, seconds=3.0, most=10)
    assert "1 moves made, every move legal: True" in lines[0] and "the result 1-0" in lines[0] and "the end by the rules: checkmate" in lines[0]
    cut = M.game(None, seconds=3.0, most=2)
    assert "2 moves made, every move legal: True" in cut[0] and "2 moves were made" in cut[0] and "the game is not over" in cut[0]


def test_two_runs_are_the_same_where_every_line_but_those_of_time_is_equal():
    a = "OBS puzzles right: the whole line 3 of 4\nOBS TIME puzzles: 2.0 seconds\nnot a line of the measure\n"
    assert M.same(a, a.replace("2.0 seconds", "9.5 seconds")) == []
    assert M.same(a, a.replace("3 of 4", "2 of 4")) == ["- OBS puzzles right: the whole line 3 of 4", "+ OBS puzzles right: the whole line 2 of 4"]
    # the match is played against a player that plays by chance: its lines are not compared
    assert M.same(a + "OBS MATCH whole games: SCORE 0.300\n", a + "OBS MATCH whole games: SCORE 0.350\n") == []


def test_the_lines_of_the_match_count_what_the_rows_say():
    d = {"questions": 4, "positions": 100, "seconds": 0.01, "plan": 0.004}
    rows = [{"game": 0, "ours": "white", "decisions": [d, d], "error": None, "plies": 40, "ended": "checkmate", "points": 1.0},
            {"game": 1, "ours": "black", "decisions": [d], "error": None, "plies": 60, "ended": "checkmate", "points": 0.0},
            {"game": 2, "ours": "white", "decisions": [d], "error": None, "plies": 80, "ended": "threefold_repetition", "points": 0.5},
            {"game": 3, "ours": "black", "decisions": [d], "error": None, "plies": M.MATCH_MOST, "ended": None, "points": 0.5},
            {"game": 4, "ours": "white", "decisions": [], "error": "broken", "plies": 3, "ended": None, "points": 0.5}]
    lines = M.match_lines(rows)
    assert all(x.startswith("OBS MATCH") for x in lines)
    assert "3 ended by the rules, 1 not ended" in lines[0] and "1 broken" in lines[0]
    assert "SCORE 0.500 of 4 games (won 1, drawn 1, lost 1)" in lines[1]
    assert "differ by chance by up to about" in lines[1]   # R18: what one match can and cannot tell is said beside the score
    assert "ours white: score 0.750 of 2" in lines[2] and "ours black: score 0.250 of 2" in lines[3]
    assert "the plan and its execution took 40 in a hundred" in lines[4]
    assert "(5 decisions): questions asked median 4" in lines[4] and "checkmate 2, not ended 1, threefold repetition 1" in lines[5]


def test_what_changed_between_two_runs_is_said_row_by_row(tmp_path):
    import json
    d = lambda move, keeps: {"move": move, "want": "a1a8", "keeps": keeps}
    puzzle = lambda i, right, move: {"id": i, "fen": BEFORE, "moves": "g8h8 a1a8", "rating": 600, "right": right, "decisions": [d(move, 0)]}
    row = lambda fen, move, loss, kind, picked: {"fen": fen, "move": move, "san": move, "loss": loss, "bin": kind, "says_keeps": 0, "best": "x", "plan": {"picked": picked}}
    runs = {"a": ([puzzle("p1", True, "a1a8"), puzzle("p2", True, "a1a8")], [row("f1", "m1", 10, "fine", False), row("f2", "m2", 20, "fine", False), row("f3", "m3", 0, "fine", False)]),
            "b": ([puzzle("p1", True, "a1a8"), puzzle("p2", False, "a1a7")], [row("f1", "m1", 10, "fine", False), row("f2", "n2", 400, "declined", True), row("f3", "n3", 30, "fine", True)])}
    for name, (ps, rs) in runs.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "puzzles.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ps))
        (tmp_path / name / "positions_seed1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    got = M.changed(str(tmp_path / "a"), str(tmp_path / "b"))
    assert got[0] == "OBS CHANGED puzzles: 2 in both runs; right in both 1, wrong in both 0, right in the first alone 1, right in the second alone 0"
    assert "puzzle p2" in got[1] and "they part at decision 1: wanted a1a8; the first a1a8 (keeps 0), the second a1a7 (keeps 0)" in got[1]
    assert got[2] == "OBS CHANGED positions, seed 1: the move differs in 2 of 3; by the bin in the first and in the second: fine to declined 1, fine to fine 1"
    assert got[3] == "OBS CHANGED positions, seed 1: the loss differs by 150 centipawns or more in 1: the second loses more in 1, less in 0"
    assert "the first m2 (loss 20, fine, says it keeps 0, the move of the tactics); the second n2 (loss 400, declined, says it keeps 0, the plan picked it)" in got[4] and len(got) == 5
    assert M.changed(str(tmp_path), str(tmp_path)) == ["OBS CHANGED: the two folders hold no rows of the same part"]


def test_a_puzzle_is_solved_by_the_kind_named_and_by_the_engine_with_no_option_where_none_is():
    job = ("x", BEFORE, "g8h8 a1a8", 600, ["mate"])
    try:
        M._kind({"planner": "no_such_planner"})
        assert "no_such_planner" in (M.solve(job)["error"] or "")   # the kind named reaches the engine that solves
    finally:
        M._kind({})
    assert M.solve(job)["right"] and M.MATCH_KIND == {}


def test_the_positions_the_second_run_loses_are_sorted_by_whose_loss_each_is(tmp_path):
    import json
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    row = lambda move, san, loss, kind, line, picked: {"fen": fen, "move": move, "san": san, "loss": loss, "bin": kind, "line": line, "plan": {"picked": picked}}
    for name, r in (("a", row("g1f1", "Kf1", 0, "fine", "1. Kf1 h6", False)), ("quiet", row("h2h3", "h3", 200, "quiet", "1. h3 Kf8", True)),
                    ("falls", row("a1a7", "Ra7", 300, "declined", "1. Ra7 h6", True))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "positions_seed1.jsonl").write_text(json.dumps(r) + "\n" + json.dumps({"error": "a row with no position"}) + "\n")
    quiet = M.refuted(str(tmp_path / "a"), str(tmp_path / "quiet"))
    assert "no material falls on the line" in quiet[0] and quiet[1] == "OBS REFUTED: 1 positions where the second run loses 150 centipawns or more than the first"
    assert quiet[2] == "OBS REFUTED in sum: no material falls on the line 1; the plan picked the move 1"
    falls = M.refuted(str(tmp_path / "a"), str(tmp_path / "falls"))
    assert "the outside program replies h6, a quiet move, not in the reader's rows" in falls[0] and "material falls, their reply not in the reader's rows 1" in falls[2]
    # a row with no position is counted and left out by `changed`, and the same run twice loses nothing
    assert "rows left out (no position, or a position twice in the run): 1 of the first, 1 of the second" in M.changed(str(tmp_path / "a"), str(tmp_path / "falls"))[0]
    assert M.refuted(str(tmp_path / "a"), str(tmp_path / "a"))[0].startswith("OBS REFUTED: 0 positions")


def test_a_kind_named_is_refused_the_standing_folder():
    assert M.main(["run", "--parts", "puzzles", "--kind", "planner=wishes", "--to", M.folder()]) == 2
    assert M.main(["run", "--parts", "puzzles", "--kind", "planner=wishes"]) == 2 and M.main(["run", "--parts", "game", "--kind", "planner=wishes", "--to", "x"]) == 2
