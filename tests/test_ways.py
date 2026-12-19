"""Branch `explain` (SYSTEM_SPEC 9, "A SUB-GOAL IS AN UNMET CONDITION OF A WAY TO A GOAL"): the ways to material and what each still needs, and the
events beside a mistake. No outside program is used here."""
import chess

from catspace.incubator.analyst.experiments.explain import conditions as C
from catspace.incubator.analyst.experiments.threats import ways as W


def way(fen, side, kind, square):
    b = chess.Board(fen)
    return next(w for w in W.ways(b, side) if w.way == kind and w.square == chess.parse_square(square))


def test_a_taking_that_holds_and_one_that_needs_two_changes():
    fen = "4k3/2p5/8/3n4/8/8/8/3RK3 w - - 0 1"
    assert way(fen, True, W.TAKE, "d5").missing == 0 and way(fen, True, W.TAKE, "d5").stake == 3
    c7 = way(fen, True, W.TAKE, "c7")   # the rook can come to the c file, but the knight guards c7
    assert c7.missing == W.TWO_OR_MORE and not c7.fixes


def test_one_change_is_named_with_which_change_it_is():
    # the knight is borne on by the rook and guarded by the pawn: the pawn gone makes the taking hold
    fixes = way("4k3/8/4p3/3n4/8/8/8/3RK3 w - - 0 1", True, W.TAKE, "d5").fixes
    assert (W.REMOVE_GUARD, "the pawn e6 gone") in fixes
    # nothing bears on the loose knight: a move of the rook that bears on it makes the taking hold
    fixes = way("4k3/8/8/3n4/8/8/8/R3K3 w - - 0 1", True, W.TAKE, "d5").fixes
    assert (W.BEAR, "the rook a1 to d1") in fixes and (W.BEAR, "the rook a1 to a5") in fixes
    # the attacker's own bishop stands in the rook's line: its move frees the line
    fixes = way("4k3/8/8/3n4/8/3B4/8/3RK3 w - - 0 1", True, W.TAKE, "d5").fixes
    assert any(which == W.FREE for which, _ in fixes)


def test_the_path_of_a_pawn_free_and_safe():
    w = way("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", True, W.PROMOTE, "b7")
    assert w.missing == 1 and w.steps == 1 and w.unmet == ("b8 is not safe: borne on by rook a8",)
    w = way("4k3/8/8/8/8/1n6/1P6/4K3 w - - 0 1", True, W.PROMOTE, "b2")
    assert w.steps == 5 and w.unmet[0].startswith("b3 is not free")
    assert way("8/8/8/8/8/8/1P6/K6k w - - 0 1", True, W.PROMOTE, "b2").missing == 0


def test_a_side_in_check_can_still_be_read():
    assert W.ways(chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"), False) == []   # White has no unit but its king: no way to material for Black
    assert way("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", True, W.TAKE, "e2").missing == 0


def test_the_events_beside_a_mistake():
    # the rook leaves the knight's guard: after the move played the knight can be taken, after the best move it cannot
    row = {"game": 0, "ply": 0, "fen": "3rk3/8/8/3n4/8/8/8/3RK3 b - - 0 1", "move": "d8a8", "said": "Ra8", "best_before": "e8e7",
           "punishment": ["d1d5"]}
    ev = [e for e in C.events(row)["events"] if e["way"] == W.TAKE and e["side"] == "the other side" and e["stake"] == 3]
    assert len(ev) == 1 and ev[0]["sense"] == C.RIGHT and ev[0]["missing_played"] == 0 and ev[0]["borne_out"]
