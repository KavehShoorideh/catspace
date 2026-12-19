"""Branch `explain` (SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"): one mistake read by the reader, the outside program made up. No outside program is
used here."""
import chess

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.threats.kinds import ByOrder
from catspace.incubator.analyst.experiments.threats.stores import Knowledge

# White to move hangs the queen: Qd4 can be taken by the knight. Before: equal. After: lost.
HANGS = {"fen": "4k3/8/2n5/8/8/8/3Q4/4K3 w - - 0 1", "move": "d2d4", "said": "Qd4", "class_before": 3, "class_after": 0, "punishment": ["c6d4"]}


def test_a_queen_left_to_be_taken_is_explained_as_punished():
    def after_move(board, move, side):      # the made outside program: once the queen is taken White is not winning any more
        return 0.5 if board.is_capture(move) else 0.95
    out = E.explain_one(HANGS, ByOrder(), Knowledge(), after_move)
    assert out["verdict"] == E.PUNISHED and out["line"].startswith("Nxd4") and out["fact"].startswith("material, 9 pawns")
    assert out["stood_before"] is False and out["kind"] == "a taking first, material won in the line"


def test_a_fact_the_outside_program_does_not_bear_out_is_not_an_explanation():
    out = E.explain_one(HANGS, ByOrder(), Knowledge(), lambda board, move, side: 0.95)   # the made program says nothing was lost
    assert out["verdict"] == E.NOT_THE_REASON and out["fact"] is not None


def test_the_kind_of_a_mistake_is_read_from_the_line():
    b = chess.Board("4k3/8/2n5/8/3Q4/8/8/4K3 b - - 1 1")
    assert E.kind_of(b, ["e8e7"]) == "a quiet move first, no material won in the line"


def test_the_seed_facts_are_level_at_the_start_and_turn_with_the_side():
    from catspace.incubator.analyst.experiments.explain import seed as S
    assert S.balance(chess.Board(), chess.WHITE) == [0] * len(S.SEED) and len(set(S.KEYS)) == len(S.SEED)
    b = chess.Board("4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1")     # a knight on an outpost, a pawn guarding it
    got = dict(zip(S.KEYS, S.seed(b, chess.WHITE)))
    assert got["outposts"] == 1 and got["material"] == 4 and got["passed"] == 3
    assert S.balance(b, chess.BLACK) == [-x for x in S.balance(b, chess.WHITE)]
