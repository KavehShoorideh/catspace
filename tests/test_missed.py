"""WHERE THE TACTICAL READING FAILS ON PUZZLES (roadmap R7 step 2; SYSTEM_SPEC 9, 'DERIVED FACTS', (80)): `catspace/engine/missed.py`.
Held here: a puzzle that is right is not sorted; a wrong one is sorted by what the threats reader says of the answer, with the moves
of ours the solution still needs and what the answer is; the lines count what the rows say. Who runs it: pytest. No outside program."""
from catspace.engine import measure as M
from catspace.engine import missed as X

BEFORE = "6k1/5ppp/8/8/8/8/8/R4K2 b - - 0 1"        # their move first, then ours: the rook mates on the back rank
QUEEN = "r3r1k1/3p1ppp/5n2/p3p3/4b3/4B3/P1B2PPP/1R1QR1K1 b - - 0 19"   # their queen comes to b4; the rook takes it and the pawn takes back


def test_a_right_puzzle_is_not_sorted_and_a_wrong_one_says_what_the_reader_sees_of_the_answer():
    right = M.solve(("made_up", BEFORE, "g8h8 a1a8", 600, ["mate"]))
    assert right["right"] and X.sort_one(right) is None
    wrong = {"id": "w", "fen": BEFORE, "moves": "g8h8 a1a8", "rating": 600, "right": False, "error": None,
             "decisions": [{"move": "f1e1", "want": "a1a8", "keeps": 0}]}
    got = X.sort_one(wrong)
    assert got["kind"] == "seen, not chosen" and got["ours_left"] == 1 and got["answer"] == "checks" and got["wins"] == "mate" and got["want"] == "Ra8#"


def test_a_taking_that_is_taken_back_is_worth_what_is_left_once():
    import chess
    b = chess.Board("r3r1k1/3p1ppp/5n2/p3p3/1q2b3/4B3/P1B2PPP/1R1QR1K1 w - - 0 20")
    w = X.worth_of(b, "b1b4")
    assert w["takes"] == 9 and w["they_take"] == 5 and w["worth"] == 4   # rook takes queen, pawn takes rook: 9 less 5, counted once


def test_the_lines_count_the_wrong_puzzles_by_kind():
    wrong = {"id": "w", "fen": BEFORE, "moves": "g8h8 a1a8", "rating": 600, "right": False, "error": None, "decisions": [{"move": "f1e1", "want": "a1a8", "keeps": 0}]}
    out = X.lines([wrong, {"id": "r", "right": True, "decisions": []}])
    assert out[0] == "OBS MISSED puzzles: 2 rows, 1 wrong and sorted; what our move forces read to 2 of our moves, what they force after it to 3 of theirs"
    assert out[2].startswith("OBS MISSED one move further (what the answer forces read to 3 of our moves): the answer is then worth more than it was and than the move played in 0")
    assert out[1].startswith("OBS MISSED by what the reader says of the answer: seen, not chosen 1; seen smaller 0;") and any("puzzle w" in x for x in out)
