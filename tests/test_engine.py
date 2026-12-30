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
from catspace.engine.interface import DEFAULT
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
    assert rec["position"]["past"] == {"from": TWO, "moves": ["h7h6"]}   # the engine (the loop by questions) says the past
    old = engine("as_built").take(TWO)                  # the loop as built says the rules' count
    old.apply("h7h6")
    rules = old.read()["position"]["rules"]
    assert rules["moves_applied"] == 1 and rules["history_known"] is False
    played = s.move(seconds=3.0)
    assert played["move"] and not s.white_to_move       # the move was applied


def test_the_engine_is_abstract_and_its_loop_a_door():
    assert set(LOOPS) == {"as_built", "by_questions"} and all(issubclass(k, Engine) for k in LOOPS.values())
    with pytest.raises(TypeError):
        Engine()                                         # abstract: a kind gives `reader`
    with pytest.raises(ValueError):
        engine(loop="another")
    # THE ENGINE is the loop by questions (roadmap item R1, 2026-12-27; SYSTEM_SPEC 9, 'DERIVED FACTS', (60)); the loop as built is kept behind the door
    assert DEFAULT == "by_questions" and engine().name == "by_questions" and engine("as_built").name == "as_built"


QUEEN = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"
ROOK = "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1"


def test_the_loop_by_questions_raises_topics_and_the_proposer_gives_every_topic_its_word():
    rec = engine("by_questions", proposer="plain").analyse(QUEEN)
    names = [s["name"] for s in rec["stages"]]
    assert names[0] == "threats" and names[-1] == "the choice" and names[1] == "round 1: the proposer"
    look = rec["stages"][0]["data"]
    assert look["slot"] == "threats" and look["kind"] == "lambda" and look["own_moves"] == 2
    assert [(r["san"], r["what"]) for r in look["must_meet"]] == [("Rxh1#", "mate")]
    # THE LOOK READS NO REPLIES: a threat is named with what it pokes at, a check is only named
    assert all(r["forced"] is None and r["answers"] == [] for r in look["can_threaten"] + look["they_threaten"] + look["can_check"])
    assert {r["san"]: r["then_san"] for r in look["can_threaten"]}["Ng3"] == "Qxb3" and [r["san"] for r in look["can_check"]] == ["Qf8+", "d8=Q+", "d8=R+"]
    assert [r["san"] for r in look["they_threaten"]] == ["Re8", "Rf8"]      # the rook's other moves name nothing new: the mate on h1 stands already
    # round 1: every topic has a word; the mate is the one told spend, the rest wait
    first = rec["stages"][1]["data"]
    assert set(first["verdicts"]) == {t["id"] for t in first["topics"]} and len(first["topics"]) == 11
    assert first["verdicts"]["must_meet:h8h1"]["word"] == "spend" and {w["word"] for k, w in first["verdicts"].items() if k != "must_meet:h8h1"} == {"wait"}
    # the mate topic is asked its two questions, then told no, with the reason
    asked = [s for s in rec["stages"] if s["data"].get("slot") == "ask" and s["data"]["topic"]["id"] == "must_meet:h8h1"]
    assert [s["data"]["question"] for s in asked] == ["answers", "returns"]
    assert asked[1]["data"]["topic"]["settled"] == "met, and nothing forced follows"
    # whether a reply meets a threat of ours is asked of the topic, not read by the look
    holds = {s["data"]["topic"]["about"]: s["data"]["topic"]["known"]["forced"] for s in rec["stages"] if s["data"].get("question") == "holds"}
    assert holds["Qd6"] == 0 and holds["Nf2"] == 1 and holds["Qf8+"] == 0
    # THE THINKING IS DONE WHEN NO TOPIC IS GIVEN ENERGY: the last word of every topic is no
    last = [s for s in rec["stages"] if s["data"].get("slot") == "propose"][-1]["data"]
    assert {w["word"] for w in last["verdicts"].values()} == {"no"} and all(w["why"] for w in last["verdicts"].values())
    choice = rec["stages"][-1]["data"]
    assert rec["by"] == "topics" and rec["move"]["san"] in ("Ng3", "Nf2")
    assert choice["done"] == "no topic is given energy" and "must_meet:h8h1" in choice["rests_on"] and choice["not_met"] == []


def test_a_topic_has_a_range_an_answer_its_witness_and_a_question_its_outcome():
    rec = engine("by_questions", proposer="plain").analyse(QUEEN)
    asks = [s["data"] for s in rec["stages"] if s["data"].get("slot") == "ask"]
    mate = [a for a in asks if a["topic"]["id"] == "must_meet:h8h1"]
    # A CLAIM OPEN, THEN CLOSED: the mate's range is 0 to mate until a move is read that meets it and leaves nothing forced
    assert mate[0]["outcome"]["range_before"] == [0, 1000] and mate[1]["outcome"]["range_after"] == [0, 0]
    assert (mate[1]["outcome"]["width_removed"], mate[1]["outcome"]["closed"], mate[1]["topic"]["open"]) == (1000, True, False)
    # THE WITNESS: every move of ours with what they then obtain and by which move, and whether it meets the threat
    table = {r["move"]: r for r in mate[0]["witness"]["table"]}
    assert len(table) == 16 and table["Ng3"] == {"move": "Ng3", "they_then_obtain": 0, "by": [], "meets": True}
    assert table["Qd6"]["by"][0] == "cxd6" and table["Qd6"]["they_then_obtain"] == 9 and not table["Kb1"]["meets"]
    assert {r["move"] for r in mate[1]["witness"]["table"]} == {"Ng3", "Nf2"}
    # a threat of ours that a reply meets: the replies that meet it are its witness
    qd6 = next(a for a in asks if a["topic"]["about"] == "Qd6")
    assert qd6["witness"]["replies"] == ["Rd8", "Rxh1+", "cxd6"] and qd6["outcome"]["range_after"] == [0, 0]
    # THE OUTCOME OF EVERY QUESTION, and their count at the choice
    assert all(set(a["outcome"]) >= {"range_before", "range_after", "width_removed", "closed", "hand_changed", "seconds"} for a in asks)
    assert mate[0]["outcome"]["hand_changed"] and not mate[1]["outcome"]["hand_changed"]
    choice = rec["stages"][-1]["data"]
    assert choice["outcomes"]["questions"] == len(asks) and choice["outcomes"]["changed_the_move"] == sum(a["outcome"]["hand_changed"] for a in asks)
    assert [c["topic"] for c in choice["because"]] == choice["rests_on"] and all(c["witness"] for c in choice["because"])
    # what was declined stays open, and is named
    assert set(choice["left_open"]) >= {"they_threaten:h8e8", "they_threaten:h8f8"}


def test_the_loop_by_questions_asks_whether_a_reply_meets_a_threat_before_it_looks_for_an_answer():
    rec = engine("by_questions", proposer="plain").analyse(ROOK)
    asked = [(s["data"]["topic"]["about"], s["data"]["question"]) for s in rec["stages"] if s["data"].get("slot") == "ask"]
    # the king's two steps both poke at the queening square; a reply meets one, none meets the other, and only that one is answered
    assert asked[:4] == [("Ka2", "holds"), ("Kc2", "holds"), ("Kc2", "answers"), ("Kc2", "returns")]
    topic = next(s["data"]["topic"] for s in rec["stages"] if s["data"].get("question") == "returns")
    assert rec["move"]["uci"] in topic["known"]["clear"] and rec["stages"][-1]["data"]["equal"] == len(topic["known"]["clear"])
    # a check of ours is a topic whose stake is not read by the look: the fork is found when the topic is asked
    fork = engine("by_questions", proposer="plain").analyse("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    assert fork["move"]["san"] == "Nc7+" and fork["stages"][-1]["data"]["forces"] == 5
    # in game mode it plays on, a move always in hand
    game = engine("by_questions").play(BACK_RANK, most=1)
    assert [m["move"]["san"] for m in game["moves"]] == ["Ra8#"] and game["result"] == "1-0"


def test_every_slot_is_written_and_points_at_files_that_exist():
    assert list(SLOTS) == ["threats", "propose", "ask", "how_far", "keeps", "choose", "again", "plan", "standing", "execute", "replies", "say"]
    assert {n: s["state"] for n, s in SLOTS.items()} == {"threats": "FILLED: lambda", "propose": "FILLED: bstar", "ask": "FILLED: lambda", "how_far": "FILLED: hand_three", "keeps": "FILLED: taken", "choose": "FILLED: from_topics",
                                                          "again": "FILLED: promise_spent", "plan": "FILLED: advice", "standing": "FILLED: as_promising", "execute": "FILLED: what_if", "replies": "FILLED: by_stake", "say": "EMPTY"}
    assert all(s["given"] == (s["contract"] is not None) == (s["option"] is not None) for s in SLOTS.values())   # roadmap R22: a contract, an option, or neither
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


def test_the_engine_imports_nothing_from_a_folder_named_experiments():
    """Roadmap R2, AGENTS rule 3: every Python file reached from `catspace/engine` by its imports, followed to the end (an import inside a
    function counts), lives outside every folder named experiments; and an old name of a moved piece gives the very module that moved."""
    called = INV.called()
    assert len(called) > 100 and [p for p in called if "experiments" in p.split("/")] == []
    # the inventory starts from the engine's own door; the runners beside it (the measure, the shell, versus, the right trace ...) are
    # followed here from EVERY file of the folder (added after the review of 2026-12-27)
    seen, edge = set(), [str(p.relative_to(INV.ROOT)) for p in (INV.ROOT / "catspace" / "engine").rglob("*.py")]
    assert len(edge) > 40
    while edge:
        f = edge.pop()
        if f in seen:
            continue
        seen.add(f)
        edge += [g for g in (INV.module_file(m) for m in INV.imports(f)) if g is not None]
    assert [f for f in seen if "experiments" in f.split("/")] == []
    import catspace.engine.explain.plan_wide as new
    import catspace.incubator.analyst.experiments.explain.plan_wide as old
    from catspace.incubator.analyst.experiments.threats import limits as old_limits
    import catspace.engine.threats.limits as new_limits
    assert old is new and old_limits is new_limits


def test_the_proposer_bstar_ends_by_separation_and_asks_the_move_what_follows_it():
    # SYSTEM_SPEC 9, (56): every move a claim with two bounds; prove best, disprove rest, separation
    rec = engine("by_questions").analyse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", moves=["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"])
    asks = [(s["data"]["topic"]["id"], s["data"]["question"]) for s in rec["stages"] if s["data"].get("slot") == "ask"]
    whys = [v["why"] for s in rec["stages"] if s["data"].get("slot") == "propose" for v in s["data"]["verdicts"].values() if v["word"] == "spend"]
    assert asks[0] == ("our_moves", "answers") and asks[1] == ("candidate:g7g6", "returns")
    assert whys[1].startswith("PROVE BEST") and any(w.startswith("DISPROVE REST") for w in whys)
    assert rec["move"]["san"] == "g6" and len(asks) < 6   # the kind before asked 15 and played the first of four equals
    choice = next(s for s in rec["stages"] if s["name"] == "the choice")["data"]
    assert "candidate:g7g6" in choice["rests_on"] and choice["net"] == 0
    # a move that allows mate is never asked what it threatens: its upper bound is below what is in hand
    assert not any(t.startswith("we_threaten:d8") for t, _ in asks)
    # the pawn that costs the exchange (13...Bxd5 14.Ng6): the move is asked what they force after it, and is not played
    fork = engine("by_questions").analyse("r4rk1/pb3pp1/np1q1n1p/2pPN3/8/3P2B1/PP2BPPP/R2QK2R b KQ - 0 13")
    took = next(s for s in fork["stages"] if s["data"].get("slot") == "ask" and s["data"]["topic"]["id"] == "candidate:b7d5")
    assert took["data"]["topic"]["known"]["returns"]["they_force"] >= 1 and fork["move"]["uci"] != "b7d5"
    # the kind before is kept behind the door
    assert engine("by_questions", proposer="plain").analyse("r4rk1/pb3pp1/np1q1n1p/2pPN3/8/3P2B1/PP2BPPP/R2QK2R b KQ - 0 13")["move"]["uci"] == "b7d5"


def test_this_file_is_of_the_set_engine_and_a_file_that_imports_nothing_of_the_engine_is_older(request, tmp_path):
    """The two named sets of `conftest.py` (roadmap R23): read off the file's imports, with the tests of the indexes named beside."""
    import conftest as C
    assert request.node.get_closest_marker("engine") and not request.node.get_closest_marker("older")
    (tmp_path / "test_x.py").write_text("import chess\n# catspace.engine is named in a comment only\n")
    (tmp_path / "test_y.py").write_text("import chess\nfrom catspace.engine import engine\n")
    assert C.which(str(tmp_path / "test_x.py")) == "older" and C.which(str(tmp_path / "test_y.py")) == "engine"
    assert C.which(str(tmp_path / C.ALSO[0])) == "engine"
