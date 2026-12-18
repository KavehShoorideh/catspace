"""Branch `macro-states` (SYSTEM_SPEC 9, "WHAT A MACRO STATE IS"): the facts of a position and the questions asked of learned cells. No corpus and no
outside program is used here."""
import chess

from catspace.incubator.analyst.experiments.macro_states import facts as F
from catspace.incubator.analyst.experiments.macro_states.cells import Cells, _said

QUEEN_SACRIFICE = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"


def fact(b, key):
    return dict(zip(F.KEYS, F.facts(b)))[key]


def test_the_facts_are_read_from_the_mover_and_the_other_side():
    b = chess.Board(QUEEN_SACRIFICE)
    assert len(F.facts(b)) == len(F.FACTS) and len(set(F.KEYS)) == len(F.KEYS)
    assert fact(b, "material") == 9 + 3 + 6 - (5 + 4)                # queen, knight, six pawns against rook and four pawns
    assert fact(b, "the other side_king_squares") == 0 and fact(b, "the other side_free") == 1   # Black: boxed, only the rook moves
    assert fact(b, "the other side_answers") == 0 and fact(b, "the other side_takes") == 1000    # Black mates at once, were it its move
    assert fact(b, "the mover_to_promote") == 1                      # the pawns on the seventh rank
    assert fact(chess.Board(), "the mover_to_promote") == F.NO_PASSED and fact(chess.Board(), "the mover_answers") == F.NO_CHECK


def test_the_other_side_cannot_be_said_when_the_mover_is_in_check():
    b = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    assert fact(b, "in_check") == 1 and fact(b, "the other side_takes") == F.CANNOT_SAY


def test_the_questions_asked_of_learned_cells():
    # a made tree: one question on the first fact (material <= 0.5), two cells
    record = {"tree": {"feature": [0, -2, -2], "threshold": [0.5, -2.0, -2.0], "left": [1, -1, -1], "right": [2, -1, -1]},
              "cells": {"1": {"said": "behind or level", "held_out": {"result": 0.4}, "next": [(1, 0.9)]},
                        "2": {"said": "ahead", "held_out": {"result": 0.7}, "next": [(2, 0.8), (1, 0.2)]}}}
    c = Cells(record)
    assert c.cell_of([0] + [0] * 16) == 1 and c.cell_of([3] + [0] * 16) == 2
    assert c.chances_of(2)["result"] == 0.7 and c.next_cells(2)[0] == (2, 0.8) and c.said(1) == "behind or level"


def test_a_path_is_said_as_ranges_of_whole_numbers():
    assert _said({0: (1, None), 2: (0, 0)}) == f"{F.FACTS[0][1]}: 1 or more; {F.FACTS[2][1]}: 0"
    assert _said({}) == "every position"
