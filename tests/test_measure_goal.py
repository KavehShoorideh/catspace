"""Branch `explain` (SYSTEM_SPEC 9, "A MEASURE OF PROGRESS BELONGS TO A CLASS"): the fall of a mined measure as a goal of the proof-number search, the
plan of a proof, and the falls chained to mate. No table and no outside program is used here: the other side plays every reply in turn."""
import chess

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import measure_goal as G
from catspace.incubator.analyst.experiments.threats import threat_reader as R

ONE = "[tuple region(1,1) axis(0,1,0,5,2) axis(0,1,1,1,3)]"   # the measure plan 79.17 mined for one rook against a bare king
FEN = "8/8/8/3k4/8/3K4/8/7R w - - 0 1"


def _follow(b: chess.Board, plan: dict, since: tuple, attacker: bool, done) -> int:
    """play the plan against EVERY reply; -> how many ends were reached; `done(board)` must hold at each"""
    if b.turn == attacker and since not in plan:
        assert done(b), (b.fen(), since)
        return 1
    if b.is_game_over():
        assert done(b), (b.fen(), since)
        return 1
    n = 0
    for m in ([b.parse_uci(plan[since])] if b.turn == attacker else list(b.legal_moves)):
        b.push(m)
        n += _follow(b, plan, since + (m.uci(),), attacker, done)
        b.pop()
    return n


def test_a_fall_is_proven_by_both_kinds_where_the_mate_is_not():
    now = G.value(FEN, True, ONE)
    assert R._rust().forced_mate(FEN, True, L.MATE_PROOF_POSITIONS, L.MATE_FIRST_NUMBERS, L.PROOF_OWN_MOVES)[0] == "not decided"
    for kind in ("depth", "proof"):
        f = G.fall(FEN, True, ONE, now, 3, kind)
        assert f is not None and f.line and not f.recovery and f.positions < 1000, (kind, f)


def test_the_plan_of_a_fall_reaches_below_the_value_against_every_reply():
    now = G.value(FEN, True, ONE)
    f = G.fall(FEN, True, ONE, now, 3, "proof")
    ends = _follow(chess.Board(FEN), f.plan, (), True, lambda b: b.is_checkmate() or G.value(b.fen(), True, ONE) < now)
    assert ends >= 2


def test_the_plan_of_a_mate_mates_against_every_reply():
    fen = "7k/8/5K2/8/8/8/8/R7 w - - 0 1"
    verdict, pairs, _ = R._rust().forced_mate_plan(fen, True, L.MATE_PROOF_POSITIONS, L.MATE_FIRST_NUMBERS, L.PROOF_OWN_MOVES)
    assert verdict == "proven"
    assert _follow(chess.Board(fen), G._plan(pairs), (), True, lambda b: b.is_checkmate()) >= 1


def test_the_falls_chained_reach_mate_whatever_the_other_side_plays():
    for pick in (0, -1):   # the other side plays its first legal move, and its last
        r = G.chain(FEN, True, ONE, 3, lambda b: sorted(b.legal_moves, key=lambda m: m.uci())[pick])
        assert r["ended"] == "mate", r
        assert any(s["asked"] == "a fall" for s in r["steps"])


def test_a_fall_is_said_by_its_first_number_that_changed():
    assert G.said(ONE, [41, 2, 2], [29, 1, 3]) == "the squares their king can still walk to: 41 to 29"
