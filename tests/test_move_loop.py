"""THE MOVE LOOP AND THE STEPS CARRIED ACROSS MOVES (SYSTEM_SPEC 9, 'DERIVED FACTS', (28); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE MOVE
LOOP").

What it is: `cs_threats.steps_after` held on the rook puzzle's plan (a step met is dropped, the next is said from where its unit stands, the
step's own moves fall by one for a move that did not meet it), and the loop of `experiments/explain/move_loop.py` held on that puzzle with the
steps GIVEN (no teacher, no player): every stage is said, the plan's move is chosen, and the game against the one reply there is ends in mate.
Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import chess
import cs_threats

from catspace.incubator.analyst.experiments.explain.move_loop import Loop

AFTER_KING_TAKES = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1"
STEPS = ["unit:a6:b3", "unit:h4:d3", "mate"]


def test_the_steps_are_carried_across_the_moves_played():
    assert cs_threats.steps_after(AFTER_KING_TAKES, STEPS, []) == STEPS
    assert cs_threats.steps_after(AFTER_KING_TAKES, STEPS, ["a6d3", "b1a2"]) == ["unit:d3:b3", "unit:h4:d3", "mate"]
    assert cs_threats.steps_after(AFTER_KING_TAKES, STEPS, ["a6d3", "b1a2", "d3c4", "a2b1", "c4b3", "a3a2"]) == ["unit:h4:d3", "mate"]
    # the step's own moves: one fewer for a move of ours that did not meet it, never below one
    assert cs_threats.steps_after(AFTER_KING_TAKES, ["unit:a6:b3@3", "mate"], ["a6d3", "b1a2"]) == ["unit:d3:b3@2", "mate"]
    for bad in (["a6d3"], ["a6a1"]):
        try:
            cs_threats.steps_after(AFTER_KING_TAKES, STEPS, bad)
        except ValueError:
            continue
        raise AssertionError(f"taken: {bad}")


def test_the_loop_says_every_stage_holds_the_plan_from_move_to_move_and_mates():
    b, loop = chess.Board(AFTER_KING_TAKES), Loop("given", steps=STEPS, fuse=20_000)
    first = loop.turn(b)
    assert [s for s, _, _ in first.stages] == ["their move", "what stands", "their goal", "a strike of ours", "the plan", "the moves that meet it", "the choice"]
    assert first.by == "plan" and first.move.uci() == "a6d3" and "proven from here against every reply" in first.stages[4][1]
    own = 0
    while not b.is_game_over() and own < 20:
        t = loop.turn(b)
        assert t.by == "plan", t.stages
        b.push(t.move)
        own += 1
        if not b.is_game_over():
            b.push(next(iter(b.legal_moves)))   # the other side: the first legal move (it has one or two throughout)
    assert b.is_checkmate() and own <= 14, (own, b.fen())
