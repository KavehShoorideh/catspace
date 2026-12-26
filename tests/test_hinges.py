"""What an answer hangs on in the position (`catspace/engine/hinges.py`; SYSTEM_SPEC 9, 'DERIVED FACTS', (52)): the nearby positions
of the door `Nearby` asked the same question by the lambda search. Positions made by hand."""
import cs_threats

from catspace.engine import hinges as H
from catspace.engine.lambda_search import MATE

BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"   # Ra8 mates: the three pawns hold the king in
FORK = "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1"


def test_the_nearby_positions_alone_keep_the_side_to_move_and_change_one_unit():
    step, off = cs_threats.nearby(BACK_RANK, "one_step"), cs_threats.nearby(BACK_RANK, "taken_off")
    assert step and all(n["to"] is not None and n["far"] >= 1 for n in step)
    assert {n["unit"] for n in off} == {"f7", "g7", "h7", "a1"} and all(n["to"] is None for n in off)   # never a king
    assert all(n["fen"].split()[1] == "w" for n in step + off)


def test_a_mate_on_the_back_rank_hangs_on_each_pawn_before_the_king():
    h = H.hinges(BACK_RANK, {"kind": "can_take", "move": "a1a8"}, "stands", kinds=H.ONE_UNIT)
    assert h["value"] == MATE and h["asked"] > 0 and not h["stable"]
    gone = {r["unit"] for r in h["by"] if r["to"] is None}
    assert gone == {"f7", "g7", "h7"}, gone          # each pawn taken off turns the mate; the rook is the mover and is left out
    assert all(r["unit"] != "a1" for r in h["by"])
    assert h["turned"] == len(h["by"]) and 0 < h["share"] <= 1 and h["most"] == MATE


def test_a_claim_that_names_no_move_asks_nothing_and_an_unknown_claim_is_refused():
    h = H.hinges(BACK_RANK, {"kind": "our_moves", "move": None}, "stands")
    assert h["value"] is None and h["asked"] == 0 and h["stable"] is None
    try:
        H.hinges(BACK_RANK, {"kind": "can_take", "move": "a1a8"}, "wins")
    except ValueError:
        return
    raise AssertionError("an unknown claim was taken")


def test_their_threat_were_we_to_pass_hangs_on_the_unit_it_pokes_at():
    # black, were white to pass, plays Ra5 and the knight is at stake: with the knight gone or elsewhere nothing is
    h = H.hinges(FORK, {"kind": "they_threaten", "move": "a8a5"}, "stands", kinds=H.ONE_UNIT)
    assert h["value"] == 3 and any(r["unit"] == "b5" and r["to"] is None and r["value"] == 0 for r in h["by"])


SCHOLAR = {"from": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "moves": ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"]}
AFTER = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"


def test_the_kind_in_use_compares_with_what_the_game_could_have_reached_by_one_choice_otherwise():
    near, left = H.branches(SCHOLAR)
    assert all(n["fen"].split()[1] == "b" for n in near)                       # the same side to move in every one
    theirs, ours = [n for n in near if n["changed"] == "their last"], [n for n in near if n["changed"] == "our last"]
    assert theirs and ours and all(n["played"] == "Qh5" for n in theirs) and all(n["played"] == "Nc6" for n in ours)
    assert not any(n["instead"] in ("Qh5", "Nc6") for n in near)
    # black's last move otherwise, the queen's move kept: where the queen's move is no longer legal the position is left out and counted
    assert left >= 0 and len(ours) + left == 28                                # black had 29 moves at its second turn; one was played
    h = H.hinges(AFTER, {"kind": "must_meet", "move": "h5f7"}, "stands", past=SCHOLAR)
    assert h["kinds"] == ["branches"] and h["value"] == MATE and h["asked"] == len(near) and h["left_out"] == left
    by = {(r["changed"], r["instead"]): r["value"] for r in h["by"]}
    assert by[("their last", "Nf3")] == H.GONE                                # the mate is there because of their last move
    assert by[("our last", "Qe7")] != MATE                                    # and because of ours: with the queen on e7 the place is guarded
    assert ("our last", "Nf6") not in by                                      # the knight on f6 can take the queen, and the mate stands all the same: not turned
    assert ("our last", "a6") not in by                                       # a move of ours that changes nothing about it does not turn it


def test_a_position_given_alone_has_no_past_and_that_is_said_and_a_false_past_is_refused():
    h = H.hinges(AFTER, {"kind": "must_meet", "move": "h5f7"}, "stands")
    assert h["no_past"] and h["asked"] == 0 and h["stable"] is None
    assert H.hinges(AFTER, {"kind": "must_meet", "move": "h5f7"}, "stands", kinds=H.ONE_UNIT)["asked"] > 0   # the kinds before still answer
    try:
        H.hinges(BACK_RANK, {"kind": "can_take", "move": "a1a8"}, "stands", past=SCHOLAR)
    except ValueError:
        return
    raise AssertionError("a past that does not lead to the position was taken")
