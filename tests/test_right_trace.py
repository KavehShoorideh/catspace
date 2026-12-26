"""THE RIGHT TRACE (stage AR; SYSTEM_SPEC 9, 'DERIVED FACTS', (55)): the proposer kind that replays a list, the needed set in two
tiers, the punishing line walked against what the reading claimed, the bins, the summary. Who runs it: pytest. The outside program is
asked in one test only, with a cache in a temporary folder, and that test is passed over where the program is not installed."""
import shutil

import chess
import pytest

from catspace.engine import engine
from catspace.engine import right_trace as RT

START = chess.STARTING_FEN
AFTER_QH5 = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"]
FORK = "r4rk1/pb3pp1/np1q1n1p/2pPN3/8/3P2B1/PP2BPPP/R2QK2R b KQ - 0 13"   # 13...Bxd5 takes a pawn and 14.Ng6 then wins the exchange


def test_the_kind_listed_asks_the_list_and_nothing_else():
    full = RT.trace(engine("by_questions", proposer="all").analyse(START, moves=AFTER_QH5))
    assert RT.trace(engine("by_questions", proposer="listed", listed=full).analyse(START, moves=AFTER_QH5)) == full
    two = full[:2]
    assert RT.trace(engine("by_questions", proposer="listed", listed=two).analyse(START, moves=AFTER_QH5)) == two
    # a question whose topic has not been asked the one before it cannot be asked: it is passed over
    assert RT.trace(engine("by_questions", proposer="listed", listed=[("must_meet:h5f7", "returns")]).analyse(START, moves=AFTER_QH5)) == []
    assert RT.trace(engine("by_questions", proposer="listed").analyse(START, moves=AFTER_QH5)) == []


def test_the_needed_set_has_two_tiers_and_the_check_that_made_the_move_safe_is_in_the_second():
    n = RT.needed(START, AFTER_QH5)
    assert n["for_move"] == [("must_meet:h5f7", "answers")]
    assert ("must_meet:h5f7", "returns") in n["for_proof"]   # "there's only nothing because we checked"
    labels = {(x["topic"], x["question"]): x["label"] for x in n["labels"]}
    assert labels[("must_meet:h5f7", "answers")] == "for_move" and labels[("must_meet:h5f7", "returns")] == "for_proof"
    assert all(v == "wasted" for (t, _), v in labels.items() if t.startswith("we_threaten"))
    assert len(n["labels"]) == len(n["asked_plain"]) and len(n["labels"]) + len(n["declined"]) == len(n["asked_all"])
    assert {x["label"] for x in n["declined"]} <= {"should_have_been_asked", "rightly_declined"}


def test_the_line_is_walked_against_what_the_reading_claimed():
    b = chess.Board(FORK)
    line = ["e5g6", "d6d7", "g6f8", "a8f8"]
    w = RT.walk(b, chess.Move.from_uci("b7d5"), line, claimed_keeps=1)
    assert w["concrete"] and w["material_claimed"] == 0 and w["material_at_end"] == -2
    assert w["seen_at"] == 1 and w["seen"]["side"] == "theirs" and w["seen_at"] < w["falls_at"]
    # a line on which nothing falls is not concrete, and nothing is said seen
    quiet = RT.walk(chess.Board(), chess.Move.from_uci("g1f3"), ["g8f6", "b1c3", "b8c6"])
    assert not quiet["concrete"] and quiet["seen_at"] is None and quiet["falls_at"] is None
    # a mate on the line is concrete whatever the material
    m = RT.walk(chess.Board(), chess.Move.from_uci("f2f3"), ["e7e5", "g2g4", "d8h4"])
    assert m["concrete"] and m["steps"][-1].get("mate")


def test_the_summary_counts_the_bins():
    rows = [{"bin": "fine", "seconds_reading": 0.1}, {"bin": "quiet", "loss": 200, "seconds_reading": 0.1},
            {"bin": "too_shallow", "loss": 300, "walk": {"seen_at": 1}, "seconds_reading": 0.1}, {"bin": None}]
    out = RT.summary(rows)
    assert "4 positions, 3 judged" in out[0] and "too_shallow 1" in out[1] and "quiet 1" in out[1]
    assert "of 2 losses: 1 shown by a question we have" in out[2]
    assert set(RT.BINS) == {"fine", "declined", "too_shallow", "no_question", "missed_gain", "quiet"}


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="the outside program is not installed")
def test_one_position_is_sorted_with_the_outside_program(tmp_path):
    orc = RT.oracle(cache=str(tmp_path / "cache.sqlite"))
    try:
        row = RT.sort(FORK, (), orc)
    finally:
        orc.close()
    assert row["san"] == "Bxd5" and row["loss"] >= RT.LOSS and row["bin"] == "too_shallow" and row["walk"]["seen_at"] == 1
    assert "BIN: too_shallow" in RT.said(row)
