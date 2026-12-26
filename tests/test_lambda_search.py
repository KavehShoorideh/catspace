"""THE LAMBDA SEARCH STANDING ALONE (SYSTEM_SPEC 9, 'DERIVED FACTS', (48); stage AK): `catspace/engine/lambda_search.py` over
`rust/threats_reader/src/lambda.rs`. Held here: a mate at once is order 0 and stands against a side were it to pass; a quiet move that
threatens is order 1 with the replies that meet it; a threat the facts of one square cannot see (a quiet king's step before a pawn
queens) is found; the heaviest row agrees with the reader's own heaviest line by the trees alone; how far is counted in own moves."""
import chess
import cs_threats
import pytest

from catspace.engine import lambda_search as LS
from catspace.incubator.analyst.experiments.threats import limits as L

QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"
ROOK = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1"
LIFT = "6k1/5ppp/8/8/8/7R/8/4K3 w - - 0 1"


def test_what_must_be_met_is_the_other_sides_order_0_were_we_to_pass():
    look = LS.look(QUEEN)
    assert [(r["san"], r["order"], r["stake"]) for r in look["must_meet"]] == [("Rxh1#", 0, LS.MATE)]
    assert look["can_take"] == [] and not look["in_check"] and not look["fused"]
    assert LS.look("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")["in_check"]          # no pass in check: nothing is read against us


def test_a_quiet_move_that_threatens_and_the_replies_that_meet_it():
    # THE LOOK, without the replies: the move, what it pokes at, and nothing of what meets it
    named = {r["san"]: r for r in LS.threats(LIFT, True)["rows"]}["Ra3"]
    assert (named["order"], named["stake"], named["forced"], named["answers"], named["then_san"], named["target"]) == (1, LS.MATE, None, [], "Ra8#", "a8")
    # with the replies, the kind a topic asks
    rows = {r["san"]: r for r in LS.threats(LIFT, True, replies=True)["rows"]}
    lift = rows["Ra3"]
    assert (lift["order"], lift["stake"], lift["forced"], lift["check"]) == (1, LS.MATE, 0, False)
    assert "h7h6" in lift["answers"] and "g8h8" not in lift["answers"]
    assert "Rg3" not in rows
    assert LS.threats(LIFT, True, order=0, moves=1)["rows"] == []


def test_a_threat_that_begins_with_a_quiet_move_is_found():
    # the rook puzzle: the other side's king steps off b1 and the pawn then queens; no taking and no check begins it
    assert {r["san"]: (r["stake"], r["then_san"]) for r in LS.look(ROOK)["they_threaten"]} == {"Ka2": (8, "b1=Q"), "Kc2": (8, "b1=Q")}
    # with the replies: 8 is threatened (a queen made, less the pawn); 3 of it stands against every reply within the two own moves
    theirs = LS.look(ROOK, replies=True)["they_threaten"]
    assert theirs[0]["san"] == "Kc2" and (theirs[0]["order"], theirs[0]["stake"], theirs[0]["forced"]) == (1, 8, 3)
    assert LS.look(ROOK)["must_meet"] == []


@pytest.mark.parametrize("fen", [QUEEN, ROOK, LIFT, "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", chess.STARTING_FEN])
def test_the_heaviest_row_agrees_with_the_readers_own_heaviest_line(fen):
    # the same trees asked two ways: every threat (here), and the one heaviest line (`most_at_stake`, by order alone, no proof search)
    cs_threats.set_limits(1, [1, 3], L.DRAW_MATE_ORDER, L.DRAW_ORDER, L.NO_MOVE_FREE_MOST)
    cs_threats.set_floors(True)
    try:
        for white in (True, False):
            b = chess.Board(fen)
            if b.turn != white:
                b.push(chess.Move.null())
            stake = cs_threats.most_at_stake(b.fen(), white, since_root=True, mate_proof=0, material_proof=0, by_order=True)[0]
            rows = LS.threats(fen, white, replies=True)["rows"]
            assert max([max(r["forced"], r["stake"] if r["order"] == 0 else 0) for r in rows], default=0) == stake, (fen, white)
    finally:
        cs_threats.set_limits(L.MAX_ORDER, [L.DEPTH_OF_ORDER[n] for n in range(L.MAX_ORDER + 1)], L.DRAW_MATE_ORDER, L.DRAW_ORDER, L.NO_MOVE_FREE_MOST)


def test_a_pawn_pushed_pokes_at_a_knight_and_a_check_is_only_named():
    look = LS.look("4k3/8/5n2/8/4P3/8/8/4K3 w - - 0 1")
    assert [(r["san"], r["stake"], r["then_san"], r["target"]) for r in look["can_threaten"]] == [("e5", 3, "exf6", "f6")]
    assert [(r["san"], r["stake"]) for r in look["must_meet"]] == [("Nxe4", 1)]
    assert look["they_threaten"] == []          # the king's steps name nothing new: the pawn can be taken already
    fork = LS.look("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    assert [(r["san"], r["what"], r["forced"]) for r in fork["can_check"]] == [("Nc7+", "a check", None), ("Nd6+", "a check", None)] and fork["can_threaten"] == []


def test_how_far_is_counted_in_own_moves():
    assert LS.threats(QUEEN, True)["moves"] == 2
    with pytest.raises(ValueError):
        LS.threats(QUEEN, True, order=1, moves=1)
    with pytest.raises(ValueError):
        cs_threats.lambda_threats(QUEEN, True, order=2)


def test_a_quiet_move_names_nothing_new_where_the_most_on_that_place_already_stands():
    # after 1.e4 e5 2.Bc4 Nc6 3.Qh5 white takes on f7 two ways, the queen mating and the bishop winning a pawn: a quiet move of white
    # after which the same mate still stands names nothing new (found 2026-12-25: the lesser of the two had hidden the greater)
    from catspace.engine import lambda_search as LS
    look = LS.look("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    assert any(r["move"] == "h5f7" and r["stake"] >= LS.MATE for r in look["must_meet"])
    assert not any(r["stake"] >= LS.MATE for r in look["they_threaten"])
