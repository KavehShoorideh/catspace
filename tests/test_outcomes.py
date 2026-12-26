"""The log of outcomes and the labels of a bet (`catspace/engine/outcomes.py`, `by_questions.contest`; SYSTEM_SPEC 9, 'DERIVED FACTS',
(52)). Every file written here is the test's own: the log under the experiments folder is not touched."""
from catspace.engine import engine
from catspace.engine import outcomes as O
from catspace.engine.by_questions import contest

QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


def test_the_contest_of_an_answer_is_read_off_its_table():
    assert contest(16, 12, True)["signal"] == "positive" and contest(16, 12, True)["narrow"] == 0.25      # some moves meet it and some do not
    assert contest(12, 1, True)["signal"] == "positive"          # an only move: clean because it was checked
    assert contest(12, 0, True)["signal"] == "positive"          # nothing saves and something was at stake
    assert contest(5, 5, True)["signal"] == "negative"           # every move does: it could not have been otherwise
    assert contest(5, 0, False)["signal"] == "negative"          # nothing at stake
    assert contest(None, None, False)["signal"] is None          # a single line, no table


def test_a_reading_becomes_rows_with_the_labels_and_a_declined_topic_is_labelled_by_the_shadow(tmp_path):
    rec = engine("by_questions", proposer="plain").analyse(QUEEN)
    shadow = engine("by_questions", proposer="all").analyse(QUEEN)
    file = str(tmp_path / "outcomes.jsonl")
    assert all(r["hinges"] is None or r["hinges"]["no_past"] for r in O.rows(rec, at=1.0))   # a position given alone: nothing to compare with
    got = O.append(rec, file, at=1.0, shadow=shadow)
    assert O.load(file) == got and all(r["format"] == O.FORMAT and r["position"] == QUEEN for r in got)
    asked = [r for r in got if r["asked"]]
    assert asked and all({"contest", "plies", "hinges", "hand_changed", "rests", "range_before", "range_after"} <= set(r) for r in asked)
    mate = next(r for r in asked if r["kind"] == "must_meet" and r["question"] == "answers")
    assert mate["contest"]["signal"] == "positive" and 0 < mate["contest"]["good"] < mate["contest"]["rows"]   # some of our moves meet the mate
    back = next(r for r in asked if r["kind"] == "must_meet" and r["question"] == "returns")
    assert back["contest"]["signal"] == "negative" and back["closed"]      # it closed the topic, and it could not have been otherwise
    only = [r for r in asked if r["kind"] == "we_threaten" and r["question"] == "holds" and r["range_after"] == [0, 0]]
    assert only and all(r["contest"]["signal"] == "positive" for r in only)   # a threat of ours that is met: found nothing, a contest all the same
    left = [r for r in got if not r["asked"]]
    assert left and all("shadow" in r and r["word"] in ("no", "wait") for r in left)
    assert any(r["shadow_signal"] == "positive" for r in left)   # the proposer declined a topic where the shadow found a contest
    assert all(r["played_by_all"] for r in got)
    # the shadow asks every question a topic has
    last = [s for s in shadow["stages"] if (s["data"] or {}).get("slot") == "propose"][-1]
    assert all(t["next"] is None for t in last["data"]["topics"])


def test_the_newest_reading_of_a_position_is_the_one_counted_and_the_summary_prints_observations(tmp_path):
    rec = engine("by_questions", proposer="plain").analyse(QUEEN)
    file = str(tmp_path / "outcomes.jsonl")
    O.append(rec, file, at=1.0, hinge=False)
    second = O.append(rec, file, at=2.0, hinge=False)
    assert len(O.load(file)) == 2 * len(second) and O.latest(O.load(file)) == second
    lines = O.summary(O.load(file))
    assert lines[0].startswith("OBS outcomes: 1 positions") and all(x.startswith("OBS ") for x in lines)


def test_a_record_of_another_loop_is_refused():
    try:
        O.rows({"position": {"fen": QUEEN}, "stages": [], "move": None})
    except ValueError:
        return
    raise AssertionError("a record with no proposer's stage was taken")


def test_a_reading_that_came_with_its_moves_is_compared_with_what_the_game_could_have_reached():
    moves = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"]
    rec = engine("by_questions", proposer="plain").analyse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", moves=moves)
    assert rec["position"]["past"]["moves"] == moves
    got = O.rows(rec, at=1.0)
    assert all(r["past"] == moves for r in got)
    mate = next(r for r in got if r["asked"] and r["kind"] == "must_meet" and r["stake"] >= 1000)
    assert mate["hinges"]["asked"] > 0 and mate["hinges"]["turned"] > 0 and not mate["hinges"]["no_past"]
