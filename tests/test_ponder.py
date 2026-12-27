"""THE OTHER SIDE'S REPLIES READ AHEAD, AND WHAT WAS READ NOT READ AGAIN (stage AQ; SYSTEM_SPEC 9, 'DERIVED FACTS', (54)).
What it tests: `Session.ponder` gives a conditional a reply in the format `conditionals/1`; a reading at a position that was pondered
asks nothing and is the reading a fresh engine gives; a reading cut by a limit is not kept; the memory knows nothing of the game; in
game mode the other side's move is said foreseen or not. Who runs it: pytest."""
import time

import chess
import pytest

from catspace.engine import engine
from catspace.engine import reading as RD
from catspace.engine.by_questions import order_replies
from catspace.engine.memory import Known

START = chess.STARTING_FEN
AFTER_QH5 = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"]   # black to move: the mate on f7 stands


def stages(rec):
    return [s["name"] for s in rec["stages"]]


def test_pondering_gives_a_conditional_for_every_reply():
    s = engine("by_questions").take(START, AFTER_QH5[:-1])   # white to move is the other side here
    got = s.ponder()
    assert got["format"] == RD.CONDITIONALS and got["done"] == "every reply was read"
    assert got["read"] == got["of"] == len(s.legal())
    assert got["position"]["past"]["moves"] == AFTER_QH5[:-1]
    assert sorted(c["if"]["uci"] for c in got["conditionals"]) == sorted(s.legal())
    for c in got["conditionals"]:
        assert c["then"] is not None and c["text"].startswith(f"if {c['if']['san']}, then ")
    by = {c["if"]["uci"]: c for c in got["conditionals"]}
    # if the queen comes to h5, black's move is the one shown to keep everything, and it rests on that move read as a claim
    assert any(t.startswith("candidate") for t in by["d1h5"]["rests_on"]) and by["d1h5"]["then"]["san"] == "g6"


def test_a_position_read_ahead_asks_nothing_and_is_the_reading_a_fresh_engine_gives():
    for moves, their in ((AFTER_QH5[:-1], "d1h5"), (["e2e4", "e7e5", "g1f3"], "b8c6"), (["d2d4", "d7d5", "c2c4"], "d5c4")):
        s = engine("by_questions").take(START, moves)
        s.ponder()
        s.apply(their)
        assert s.foreseen["read"] is True and 0 <= s.foreseen["rank"] < s.foreseen["of"]
        rec = s.read()
        fresh = engine("by_questions").analyse(START, moves=moves + [their])
        assert stages(rec)[0] == "carried" and "carried" not in stages(fresh)
        assert rec["stages"][0]["data"]["questions_asked_now"] == 0 and rec["stages"][0]["data"]["how_known"] == "pondered"
        assert rec["move"] == fresh["move"] and stages(rec)[1:] == stages(fresh)
        assert rec["position"] == fresh["position"]   # its own beginning: the past is the past of now


def test_a_reply_not_read_is_read_when_it_comes_and_a_limit_stops_the_pondering():
    s = engine("by_questions").take(START, ["e2e4"])
    n = 0

    def stop():
        nonlocal n
        n += 1
        return n > 3
    got = s.ponder(stop=stop)
    assert got["done"] == "they moved" and got["read"] == 3 < got["of"]
    last = [u for u in s.legal() if u not in [c["if"]["uci"] for c in got["conditionals"]]][-1]
    s.apply(last)
    assert s.foreseen["read"] is False
    assert "carried" not in stages(s.read())
    assert "carried" in stages(s.read())   # read once at our turn: known from then on
    assert engine("by_questions").take(START, ["e2e4"]).ponder(seconds=0.0)["done"] == "the limit of time"


def test_the_order_puts_what_they_obtain_at_once_first():
    b = chess.Board()
    for u in AFTER_QH5 + ["g8f6"]:
        b.push_uci(u)
    order = order_replies(b)
    assert order[0] == "h5f7" and sorted(order) == sorted(m.uci() for m in b.legal_moves)


def test_a_reading_cut_by_a_limit_is_not_kept_and_the_memory_knows_no_game():
    s = engine("by_questions").take(START, AFTER_QH5)
    s.read(seconds=0.0)
    assert "carried" not in stages(s.read())
    k = Known()
    k.put("a key", [{"event": "end"}], "read")
    assert k.get("a key")["read_set"] == "all" and k.get("another") is None
    assert k.counts() == {"entries": 1, "found_again": 1, "not_found": 1}
    with pytest.raises(ValueError):
        Known("narrow")


def test_the_loop_as_built_reads_nothing_ahead_and_says_so():
    s = engine("as_built").take(START)
    assert s.ponders is False
    with pytest.raises(ValueError):
        s.ponder()


def test_in_game_mode_their_move_is_said_foreseen_or_not():
    def ask(session):
        return session.legal()[0]   # at once: the pondering is stopped before it has read anything, or after little
    game = engine("by_questions").play(START, ask=ask, engine_plays=["white"], most=4, seconds=None)
    theirs = [m for m in game["moves"] if m["by"] == "other"]
    assert len(theirs) == 2 and all(m["foreseen"] is not None and m["foreseen"]["of"] > 0 for m in theirs)
    assert all(m["foreseen"] is None for m in game["moves"] if m["by"] == "engine")
    off = engine("by_questions").play(START, ask=ask, engine_plays=["white"], most=2, seconds=None, ponder=False)
    assert all(m["foreseen"] is None for m in off["moves"])


def test_in_game_mode_a_move_they_take_their_time_over_was_read_and_our_reading_after_it_asks_nothing():
    def ask(session):   # the other side thinks until every reply was read ahead (no longer than 60 s)
        end = time.time() + 60
        while time.time() < end:
            p = session._r.pondered
            if p is not None and p["fen"] == session.fen and len(p["read"]) == len(p["order"]):
                break
            time.sleep(0.01)
        return session.legal()[-1]
    seen = []
    game = engine("by_questions").play(START, ask=ask, engine_plays=["white"], most=3, seconds=None, on_event=seen.append)
    their = game["moves"][1]
    assert their["by"] == "other" and their["foreseen"]["read"] is True and their["foreseen"]["read_in_all"] == their["foreseen"]["of"]
    assert stages(game["moves"][2]["reading"])[0] == "carried"
    said = [e for e in seen if e["event"] == "conditional"]
    assert len(said) == their["foreseen"]["of"] and their["move"]["uci"] in [c["if"]["uci"] for c in said]
