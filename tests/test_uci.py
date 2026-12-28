"""THE ENGINE BEHIND UCI (roadmap item R11; SYSTEM_SPEC 9, 'DERIVED FACTS', (61)): `catspace/engine/uci.py`. Held here: the shell answers
the protocol's first words; a position is taken with its moves and `go` gives the engine's own move with the count of the decision
before it; a game that goes on is carried in the session held and a new one is taken afresh; a game that is over gives no move; the
line of the count is read back as it was written; the limit of time comes from the words of `go`. Who runs it: pytest; one test starts
the shell as a process and speaks to it through python-chess, as a match runner does. No outside program is called."""
import pytest
import sys

import chess
import chess.engine

from catspace.engine import engine
from catspace.engine import uci as U

BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"


def test_the_first_words_of_the_protocol():
    s = U.Shell()
    assert s.handle("uci")[-1] == "uciok" and s.handle("isready") == ["readyok"] and s.handle("") == [] and s.handle("another word") == []


def test_go_gives_the_engines_own_move_with_the_count_of_the_decision():
    s = U.Shell()
    assert s.handle(f"position fen {BACK_RANK}") == []
    info, best = s.handle("go movetime 2000")
    assert best == "bestmove a1a8" and best.split()[1] == engine().analyse(BACK_RANK)["move"]["uci"]
    d = U.read_info(info[len("info string "):])
    assert d["questions"] >= 0 and d["positions"] > 0 and d["seconds"] >= 0
    assert U.read_info(U.info_line(6, 1234, 0.25)[len("info string "):]) == {"questions": 6, "positions": 1234, "seconds": 0.25, "plan": 0.0}
    assert U.read_info(U.info_line(6, 1234, 0.25, 0.2)[len("info string "):])["plan"] == 0.2 and U.read_info("questions 6 positions 1234 seconds 0.25")["plan"] == 0.0
    assert U.read_info("something else") is None
    # the game is over after the move: no move is given
    s.handle(f"position fen {BACK_RANK} moves a1a8")
    assert s.handle("go") == ["bestmove 0000"]


def test_a_game_that_goes_on_is_carried_and_a_new_one_is_taken_afresh():
    s = U.Shell()
    s.handle("position startpos moves e2e4")
    held = s.session
    s.handle("position startpos moves e2e4 e7e5 g1f3")
    assert s.session is held and s.session.fen == chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2").fen()
    s.handle("position startpos moves d2d4")
    assert s.session is not held and s.moves == ["d2d4"]
    s.handle("ucinewgame")
    assert s.session is None


def test_the_limit_of_time_comes_from_the_words_of_go():
    s = U.Shell()
    s.handle("position startpos")
    assert s._limit(["movetime", "1500"]) == 1.5
    assert s._limit(["wtime", "60000", "btime", "30000", "winc", "1000", "binc", "0"]) == 60.0 / U.SHARE + 1.0
    from catspace.engine.interface import SECONDS
    assert s._limit([]) == SECONDS


def test_the_shell_as_a_process_plays_a_move_for_a_match_runner():
    with chess.engine.SimpleEngine.popen_uci([sys.executable, "-m", "catspace.engine.uci"], timeout=60) as e:
        assert e.id["name"] == U.NAME
        got = e.play(chess.Board(BACK_RANK), chess.engine.Limit(time=2.0), info=chess.engine.INFO_ALL)
        assert got.move == chess.Move.from_uci("a1a8") and U.read_info(got.info["string"]) is not None


def test_a_position_that_is_refused_leaves_nothing_held_and_a_go_after_it_gives_no_older_move():
    """Found by the review of 2026-12-27: after a refused `position` the shell answered for the position before it."""
    from catspace.engine import uci as U
    s = U.Shell()
    s.handle("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert s.handle("go movetime 2000")[-1] == "bestmove a1a8"
    with pytest.raises(ValueError):
        s.handle("position startpos moves e2e4 e7e5 e1e3")            # the king cannot go there
    assert s.session is None and s.moves == []
    with pytest.raises(ValueError):
        s.handle("go movetime 2000")                                   # nothing is held: no move of the older position
    # a move list that extends the held game and then breaks: the next good list is taken whole again
    s.handle("position startpos moves e2e4")
    with pytest.raises(ValueError):
        s.handle("position startpos moves e2e4 e7e5 e1e3")
    s.handle("position startpos moves e2e4 e7e5 g1f3")
    assert s.session.fen.startswith("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b")


def test_a_game_is_over_where_a_position_has_stood_three_times_and_not_where_a_move_would_bring_it():
    """Roadmap R16, the one rule `interface.ended`: until it, a game counted as drawn before the side to move had chosen."""
    import chess
    from catspace.engine import uci as U
    from catspace.engine.interface import ended
    b = chess.Board()
    for u in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():
        b.push_uci(u)
    assert b.is_game_over(claim_draw=True) and ended(b) is None       # a move WOULD bring the third time: the game goes on
    s = U.Shell()
    s.handle("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1")
    assert s.handle("go movetime 2000")[-1] != "bestmove 0000"
    b.push_uci("f6g8")
    assert ended(b).termination == chess.Termination.THREEFOLD_REPETITION and ended(b).result() == "1/2-1/2"
    assert ended(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")).termination == chess.Termination.STALEMATE
    assert ended(chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 100 80")).termination == chess.Termination.FIFTY_MOVES


def test_a_runner_names_a_kind_of_the_engine_and_a_wrong_one_is_refused():
    from catspace.engine import uci as U
    s = U.Shell()
    said = s.handle("uci")
    assert "option name again type combo default promise_spent var promise_spent var blind" in said and said[-1] == "uciok"
    s.handle("setoption name again value blind")
    s.handle("setoption name planner value none")
    s.handle("position startpos")
    assert s.engine.options == {"again": "blind", "planner": "none"} and s.handle("go movetime 2000")[-1].startswith("bestmove ")
    with pytest.raises(ValueError):
        s.handle("setoption name again value never")


HEAVY = "r1bq1rk1/p1ppnpbp/2p3p1/5P2/2B1P3/8/PPP3PP/RNBQ1RK1 b - - 0 9"


def test_a_reading_keeps_its_limit_of_time_and_gives_the_limit_back():
    """Roadmap R19; SYSTEM_SPEC 9, (68): the limit is kept inside the search (a number of positions) and by the plan (a piece of it
    is not begun where the time left is less than such a piece took before). Before it, 0.05 seconds asked took seconds."""
    import time
    from catspace.engine import lambda_search as LS
    from catspace.engine import uci as U
    s = U.Shell()
    s.handle("position fen " + HEAVY)
    s.handle("go movetime 3000")                       # the plan is named once, so the game knows what a piece of it takes
    s.handle("position fen " + HEAVY + " moves d7d5 c4d3")
    t0 = time.time()
    said = s.handle("go movetime 50")
    took = time.time() - t0
    assert said[-1].startswith("bestmove ") and said[-1] != "bestmove 0000" and took < 0.5   # loose: a loaded machine; it was seconds
    assert LS.LEFT[0] is None and LS.FUSED[0] is False                                     # the reading gave its limit back
    assert s.handle("go wtime 1500 btime 1500")[-1].startswith("bestmove ")
