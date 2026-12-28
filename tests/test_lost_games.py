"""WHERE THE GAMES AGAINST THE OUTSIDE PROGRAM ARE LOST (roadmap R20; SYSTEM_SPEC 9, 'DERIVED FACTS', (66)): `catspace/engine/lost_games.py`.
Held here: the decisions of a game are ours and leave out the plies drawn by chance; the first losing decision is the first loss
from a position not yet lost; the lines count what the rows say. Who runs it: pytest. No outside program is called (the sorting
itself is the right trace's, held by `tests/test_right_trace.py`)."""
from catspace.engine import lost_games as LG
from catspace.engine.measure import OPENING

GAME = {"game": 7, "ours": "black", "san": "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nd4 4. Nxe5 Qg5", "points": 0.0, "error": None}


def test_the_decisions_of_a_game_are_ours_and_leave_out_the_plies_drawn_by_chance():
    ds = LG.decisions(GAME)
    assert OPENING == 2 and [k for k, _ in ds] == [3, 5, 7]                      # black's moves, but not its first (a ply drawn by chance)
    assert ds[0][1] == ["e2e4", "e7e5", "g1f3"] and LG.moves_of(GAME)[3] == "b8c6"
    assert [k for k, _ in LG.decisions({**GAME, "ours": "white"})] == [2, 4, 6]


def row(game, ply, kind, before, loss=0, read="a", played="a"):
    return {"game": game, "ply": ply, "bin": kind, "before": before, "loss": loss, "read": read, "played": played, "error": None}


def test_the_first_losing_decision_is_the_first_loss_from_a_position_not_yet_lost():
    rows = [row(1, 2, "fine", 20), row(1, 4, "quiet", 30, 200), row(1, 6, "missed_gain", -400, 500)]
    assert LG.first_losing(rows)["ply"] == 4
    assert LG.first_losing([row(1, 2, "fine", 20), row(1, 4, "quiet", LG.LOST, 200)]) is None   # already lost there: not the first
    assert LG.first_losing([row(1, 2, "fine", 20)]) is None


def test_the_lines_count_what_the_rows_say():
    rows = [row(1, 2, "fine", 20), row(1, 4, "quiet", 30, 200), row(1, 6, "missed_gain", -400, 500),
            row(2, 3, "fine", 0, read="a", played="b"), row(2, 5, "too_shallow", -50, 2000), row(2, 7, "too_shallow", -900, 300),
            row(3, 2, "fine", 10), {"game": 3, "ply": 4, "bin": None, "error": "broken", "played": "a"}]
    lines = LG.lines(rows, 4)
    assert "4 games ours lost, 3 read; 8 decisions of ours read again, 7 judged, 1 not" in lines[0] and "the move of the game in 6 of 7" in lines[0]
    assert "every decision: fine 3, too_shallow 2, quiet 1, missed_gain 1" in lines[1]
    assert "found in 2 of 3 games; its bins: quiet 1, too_shallow 1" in lines[2]
    assert "ply median 4.5, the earliest 4" in lines[3] and "its loss median 600.0" in lines[3]
    assert "median 2, most 2; games with none 1, with one 0, with five or more 0" in lines[4]
    assert "AFTER the first of their game: 2; their bins: missed_gain 1, too_shallow 1" in lines[5]
    assert "not yet lost (above -300) 2, already lost 2" in lines[6]
    assert "the 2 losing decisions made from a position not yet lost: their bins: quiet 1, too_shallow 1" in lines[7]
    assert "to ply 20: 5, of them losing 2 (40 in a hundred)" in lines[8]
    assert all(x.startswith("OBS LOST GAMES") for x in lines)
