"""THE ENGINE BEHIND UCI (roadmap item R11; SYSTEM_SPEC 9, 'DERIVED FACTS', (61)): `catspace/engine/uci.py`. Held here: the shell answers
the protocol's first words; a position is taken with its moves and `go` gives the engine's own move with the count of the decision
before it; a game that goes on is carried in the session held and a new one is taken afresh; a game that is over gives no move; the
line of the count is read back as it was written; the limit of time comes from the words of `go`. Who runs it: pytest; one test starts
the shell as a process and speaks to it through python-chess, as a match runner does. No outside program is called."""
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
    assert U.read_info(U.info_line(6, 1234, 0.25)[len("info string "):]) == {"questions": 6, "positions": 1234, "seconds": 0.25}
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
