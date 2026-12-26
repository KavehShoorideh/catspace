"""THE ENGINE'S ONE INTERFACE (SYSTEM_SPEC 9, 'DERIVED FACTS', (47); stage AJ): `catspace/engine`. Held here: a position is taken in and
analysed, and what comes back is the record `reading/1`; a position is taken in and played on from, and what comes back is the record
`game/1`, each move of the engine with the reading it came from; a session carries a position across moves applied by either side; the
events sent are the ones the record is folded from; the loop is a door whose aim says plainly that it is not built; every slot is written
with what it takes and gives and points at files that exist; the command line prints events as lines of JSON; the written inventory agrees
with the code. No outside program is called."""
import json
import subprocess
import sys

import pytest

from catspace.engine import LOOPS, SLOTS, Engine, engine
from catspace.engine import inventory as INV
from catspace.engine import reading as RD

BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
TWO = "6k1/5ppp/8/8/8/8/R7/4K3 b - - 0 1"   # black to move first, then the rook mates on the back rank unless black made room


def test_analysis_mode_a_position_in_the_record_out():
    sent = []
    rec = engine().analyse(BACK_RANK, on_event=sent.append)
    assert rec["format"] == RD.FORMAT and rec["mode"]["kind"] == "analysis" and rec["position"]["fen"] == BACK_RANK
    assert rec["move"]["san"] == "Ra8#" and rec == RD.fold(sent)
    assert engine().analyse(BACK_RANK, seconds=3.0)["mode"] == {"kind": "game", "limit_seconds": 3.0}


def test_game_mode_played_on_from_a_position_and_the_record_of_the_game():
    sent = []
    game = engine().play(BACK_RANK, against="self", seconds=3.0, on_event=sent.append)
    assert game == RD.fold_game(sent) and game["format"] == RD.GAME
    assert game["result"] == "1-0" and game["why"] == "the rules" and game["engine_plays"] == ["white", "black"]
    assert [m["move"]["san"] for m in game["moves"]] == ["Ra8#"] and game["moves"][0]["by"] == "engine"
    assert game["moves"][0]["reading"]["move"] == game["moves"][0]["move"]
    assert [e["event"] for e in sent if e["format"] == RD.GAME] == ["start", "applied", "over"]


def test_the_other_side_is_asked_for_its_move_and_a_limit_of_moves_stops_the_play():
    asked = []

    def other(session):
        asked.append(session.fen)
        return "h7h6"

    game = engine().play(TWO, seconds=3.0, most=2, engine_plays=["white"], ask=other)
    assert asked == [TWO] and [m["by"] for m in game["moves"]] == ["other", "engine"]
    assert game["moves"][0]["reading"] is None and game["moves"][1]["reading"] is not None
    assert game["why"] == "2 moves were made" and game["result"] == "*"


def test_a_session_carries_a_position_across_moves_of_either_side():
    s = engine().take(TWO)
    assert not s.white_to_move and "h7h6" in s.legal() and not s.over and s.result == "*"
    assert s.apply("h7h6") == {"uci": "h7h6", "san": "h6"}
    with pytest.raises(ValueError):
        s.apply("a2a2")                                 # not a move
    rec = s.read()
    assert rec["position"]["rules"]["moves_applied"] == 1 and rec["position"]["rules"]["history_known"] is False
    played = s.move(seconds=3.0)
    assert played["move"] and not s.white_to_move       # the move was applied


def test_the_engine_is_abstract_and_its_loop_a_door():
    assert set(LOOPS) == {"as_built", "by_questions"} and all(issubclass(k, Engine) for k in LOOPS.values())
    with pytest.raises(TypeError):
        Engine()                                         # abstract: a kind gives `reader`
    with pytest.raises(ValueError):
        engine(loop="another")
    assert engine().name == "as_built" and engine("by_questions").name == "by_questions"


def test_the_loop_by_questions_begins_with_the_threats_and_says_that_nothing_chooses():
    rec = engine("by_questions").analyse("1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1")
    assert [s["name"] for s in rec["stages"]] == ["threats", "the choice"] and rec["by"] == "unchosen"
    threats = rec["stages"][0]["data"]
    assert threats["slot"] == "threats" and threats["kind"] == "lambda" and threats["own_moves"] == 2
    assert [(r["san"], r["what"]) for r in threats["must_meet"]] == [("Rxh1#", "mate")]
    assert "must be met, or it is lost at once: Rxh1# (mate)" in rec["stages"][0]["text"]
    assert rec["stages"][1]["data"]["kind"] is None and "nothing chose it" in rec["stages"][1]["text"]
    # it runs end to end in game mode too, a move always in hand
    game = engine("by_questions").play(BACK_RANK, most=1)
    assert len(game["moves"]) == 1 and game["moves"][0]["reading"]["by"] == "unchosen"


def test_every_slot_is_written_and_points_at_files_that_exist():
    assert list(SLOTS) == ["threats", "next_question", "how_deep", "ask", "choose", "say"]
    assert {n: s["state"] for n, s in SLOTS.items() if s["state"] != "EMPTY"} == {"threats": "FILLED: lambda"}
    for name, s in SLOTS.items():
        assert s["takes"] and s["gives"] and s["exists"], name
        for path in s["where"]:
            assert (INV.ROOT / path).is_file(), (name, path)


def test_the_command_line_prints_the_events_as_lines():
    out = subprocess.run([sys.executable, "-m", "catspace.engine", "analyse", BACK_RANK, "--json"], capture_output=True, text=True, timeout=300)
    events = [json.loads(line) for line in out.stdout.splitlines()]
    assert out.returncode == 0 and events[0]["event"] == "begin" and RD.fold(events)["move"]["san"] == "Ra8#"
    assert subprocess.run([sys.executable, "-m", "catspace.engine", "nothing"], capture_output=True, timeout=60).returncode == 2


def test_the_written_inventory_agrees_with_the_code():
    assert INV.main(["check"]) == 0
