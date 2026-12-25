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

from catspace.incubator.analyst.experiments.explain.move_loop import Analysis, Loop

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
    assert [s for s, _, _ in first.stages] == ["their move", "in words", "what stands", "their goal", "a strike of ours", "the plan", "the moves that meet it", "the choice"]
    assert first.by == "plan" and first.move.uci() == "a6d3" and "proven from here against every reply" in first.stages[5][1]
    # stage AE, then AF: the first reading is said in the vocabulary's words, and a word only where a fact read rests on it
    assert "of them: a6d3 checks and leaves a2 free" in first.stages[1][1] and "known concepts hold and nothing read rests on them" in first.stages[1][1]
    own = 0
    while not b.is_game_over() and own < 20:
        t = loop.turn(b)
        assert t.by == "plan", t.stages
        b.push(t.move)
        own += 1
        if not b.is_game_over():
            b.push(next(iter(b.legal_moves)))   # the other side: the first legal move (it has one or two throughout)
    assert b.is_checkmate() and own <= 14, (own, b.fen())


def test_a_position_is_taken_in_and_a_legal_move_applied_and_the_rules_count_and_what_is_new_are_said():
    # stage T (SYSTEM_SPEC 9, 'DERIVED FACTS', (29)): the two functions
    a = Analysis.take(AFTER_KING_TAKES, planner="given", steps=STEPS, fuse=20_000)
    first = a.read()
    assert [s for s, _, _ in first.stages][:5] == ["the rules' count", "their move", "in words", "what stands", "what is new"]
    assert "0 moves of either side" in first.stages[0][1] and "are not known" in first.stages[0][1] and first.stages[4][1] == "nothing was read before"
    assert a.read() is first, "the reading of a position is made once"
    a.apply(first.move).apply("b1a2")
    second = a.read()
    assert "2 moves of either side" in second.stages[0][1] and "2 moves applied since" in second.stages[0][1]
    assert second.by == "plan" and second.move.uci() == "d3c4" and second.stages[4][0] == "what is new" and second.stages[4][1] != "nothing was read before"
    try:
        a.apply("h4h8")
    except ValueError as e:
        assert "not a legal move" in str(e)
    else:
        raise AssertionError("a move that is not legal was applied")
    # a position that comes back is the rules' own count once the moves are applied
    k = Analysis.take("7k/8/8/8/8/8/8/KR6 w - - 0 1", planner="none")
    for u in ("b1b2", "h8g8", "b2b1", "g8h8", "b1b2", "h8g8", "b2b1", "g8h8"):
        k.apply(u)
    assert "seen 3 times" in k.rules() and "A DRAW MAY BE CLAIMED NOW" in k.rules()


def test_a_move_is_in_hand_from_the_start_and_a_limit_of_time_keeps_the_plan_and_plays_what_is_in_hand():
    # stage U (SYSTEM_SPEC 9, 'DERIVED FACTS', (30))
    b = chess.Board(AFTER_KING_TAKES)
    free = Loop("given", steps=STEPS, fuse=20_000).turn(b)
    assert free.available[0][0] < 0.05 and "nothing read yet" in free.available[0][2]
    assert free.available[-1][1] == b.san(free.move) and [t for t, _, _ in free.available] == sorted(t for t, _, _ in free.available)
    # no time at all: the plan is not asked, it is kept, and the move in hand is played
    loop = Loop("given", steps=STEPS, fuse=20_000)
    hurried = loop.turn(b, limit=0.0)
    assert hurried.by != "plan" and hurried.move in b.legal_moves and loop.steps and "it is kept" in dict((n, w) for n, w, _ in hurried.stages)["the plan"]
    assert cs_threats.frame_game(AFTER_KING_TAKES, by="proof", scope="every", goals=["mate"], steps=STEPS, fuse=20_000, seconds=0.0)["fused"]



def test_the_plan_is_proven_in_parts_and_each_part_proven_puts_its_move_in_hand():
    # stage V (SYSTEM_SPEC 9, 'DERIVED FACTS', (31)): the door `HANDS`
    from catspace.incubator.analyst.experiments.explain.move_loop import ladder
    assert [ladder(n) for n in (1, 2, 3, 13)] == [[], [], [1], [1, 2, 4]]
    b = chess.Board(AFTER_KING_TAKES)
    parts = Loop("given", steps=STEPS, fuse=20_000).turn(b)
    said = lambda t: dict((n, w) for n, w, _ in t.stages)["the plan"]
    # (the move in hand here does not change: the reader's strike is the plan's move already, so the part is read off the stage's words)
    assert "the first 1 of 3 steps proven" in said(parts) and "proven from here against every reply" in said(parts) and parts.by == "plan"
    whole = Loop("given", steps=STEPS, fuse=20_000, hand="whole").turn(b)
    assert "steps proven at" not in said(whole) and whole.move == parts.move
    # no time for the whole: a part proven is played, said as a part
    part = Loop("given", steps=STEPS, fuse=20_000)
    got = part.held(b, until=__import__("time").time() + 0.3)
    assert got[0] is None and (got[2] is None or got[2][1:] == (1, 3))
    # a part proven and the rest refuted past every drop: the plan's move leaves the hand and the choice is not the plan's. (The proof is
    # stood in for here: on this board a plan of steps that cannot be met is still proven, by the mate, which ends any plan.)
    loop = Loop("given", steps=["unit:a6:b3", "unit:h6:f8", "unit:h4:g5", "mate"], fuse=20_000)
    loop.prove = lambda fen, steps, seconds=None: {"won_in": 1 if len(steps) == 1 and steps[0].startswith("unit:a6") else None, "chosen": "a6f1", "positions": 1, "fused": False, "refuted_why": "stood in"}
    bad = loop.turn(b)
    assert "the first 1 of 4 steps proven" in said(bad) and "the plan is lost" in said(bad) and bad.by not in ("plan", "plan in part")
    moves = [m for _, m, _ in bad.available]
    assert "Bf1" in moves and moves[-1] == b.san(bad.move) != "Bf1" and "refuted past the part proven" in bad.available[-1][2]
