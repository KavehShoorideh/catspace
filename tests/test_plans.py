"""The plan proposer and the execution proposer of the loop by questions (SYSTEM_SPEC 9, 'DERIVED FACTS', (57), stage AT;
`catspace/engine/plans.py`, `catspace/engine/by_questions.py`): the plan orders only moves the tactics leave standing, a move is kept
only where the plan outlasts the reply our own tactics reading gives the other side, a planner may be given from outside, and
with no planner the move is the move of the tactics."""
import chess
import pytest

from catspace.engine import engine
from catspace.engine import plans as PLN
from catspace.engine.by_questions import STANDING, Questions

OPEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
FORK = "r4rk1/pb3pp1/np1q1n1p/2pPN3/8/3P2B1/PP2BPPP/R2QK2R b KQ - 0 13"
CENTRE = (chess.D4, chess.E4, chess.D5, chess.E5)


class Centre(PLN.Planner):
    """A planner given from outside: the plan is units on the four middle squares."""
    name, far = "centre", 0

    def margin(self, board, side):
        return sum((board.color_at(s) == side) - (board.color_at(s) == (not side)) for s in CENTRE)

    def read(self, board):
        return {"state": "given", "mine": ["the middle"], "theirs": ["the middle"], "margin": self.margin(board, board.turn), "text": "the middle squares"}

    def does(self, board, move, before):
        x = board.copy()
        x.push(move)
        return {"margin": self.margin(x, board.turn), "words": [("advances", "a unit comes to the middle")]}


def stages(rec, slot):
    return [s for s in rec["stages"] if s["data"].get("slot") == slot]


def choice(rec):
    return next(s["data"] for s in rec["stages"] if s["name"] == "the choice")


def test_the_doors_are_named_and_a_wrong_name_is_refused():
    assert PLN.PLANNERS == ("none", "wishes") and STANDING == ("as_promising", "not_shown_worse")
    assert PLN.planner("none") is None and isinstance(PLN.planner(Centre()), Centre)
    with pytest.raises(ValueError):
        PLN.planner("dreams")
    with pytest.raises(ValueError):
        Questions(OPEN, standing="any")


def test_with_no_planner_no_plan_is_named_and_the_move_is_the_tactics_move():
    rec = engine("by_questions", planner="none").analyse(OPEN)
    assert not stages(rec, "plan") and not stages(rec, "execute") and choice(rec)["plan"] is None


def test_a_planner_given_from_outside_orders_the_standing_moves_and_the_reply_is_read_by_our_tactics():
    rec = engine("by_questions", planner=Centre(), standing="not_shown_worse").analyse(OPEN)
    plan, tried = stages(rec, "plan"), [s["data"] for s in stages(rec, "execute") if "move" in s["data"]]
    assert len(plan) == 1 and plan[0]["data"]["kind"] == "centre" and plan[0]["data"]["standing"] >= 2
    assert tried and all(t["kind"] == "what_if" for t in tried)
    kept = [t for t in tried if t["kept"]]
    picked = choice(rec)["plan"]
    if kept:   # the first move kept is the move played, and its margin after their reply is above the margin before
        assert picked["move"] == kept[0]["move"] == rec["move"]["uci"] and kept[0]["margin"][2] > kept[0]["margin"][0] and kept[0]["reply"]
    else:
        assert picked is None
    # the plan adds no worth: what the move keeps is no less than what the tactics move keeps
    alone = choice(engine("by_questions", planner="none").analyse(OPEN))
    assert choice(rec)["net"] >= alone["net"]


def test_the_kind_wishes_names_a_plan_of_each_side_and_says_what_the_move_does():
    rec = engine("by_questions", standing="not_shown_worse").analyse(OPEN)
    plan = stages(rec, "plan")[0]
    assert stages(engine("by_questions").analyse(OPEN), "plan")[0]["data"]["kind"] == "wishes"   # the default names the planner wishes
    assert plan["data"]["kind"] == "wishes" and plan["data"]["mine"] and plan["data"]["theirs"] and "our plan:" in plan["text"]
    order = next(s["data"] for s in stages(rec, "execute") if "order" in s["data"])
    assert all(o["margin"] > order["margin"] for o in order["order"])


def test_where_the_tactics_separate_one_move_the_plan_does_not_pick_another():
    rec = engine("by_questions").analyse(FORK)
    assert rec["move"]["san"] == "Nxd5" and choice(rec)["plan"] is None


def test_under_as_promising_a_move_that_threatens_less_than_the_move_in_hand_does_not_stand():
    a = stages(engine("by_questions", standing="as_promising").analyse(OPEN), "plan")[0]["data"]["standing"]
    b = stages(engine("by_questions", standing="not_shown_worse").analyse(OPEN), "plan")[0]["data"]["standing"]
    assert a <= b
