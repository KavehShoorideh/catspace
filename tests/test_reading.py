"""THE READING AS A RECORD, PIECE BY PIECE (SYSTEM_SPEC 9, 'DERIVED FACTS', (45), (46); stage AI): the format `reading/1` of
`catspace/incubator/analyst/experiments/explain/reading.py` as the move loop sends it. Held here: the events sent as the reading goes on are
the ones kept; their fold is the whole record and says the same stages in the same words as the reading did before; a stage made from the
one table names rows that are in the record with everything they rest on; every kind of fact in the record has its word and where the word
is defined; the format's fields are the ones written in the spec (a field added or dropped fails here: the format's name must change).
No outside program is called (the planner `none`, no player)."""
import json

import chess

from catspace.incubator.analyst.experiments.explain import move_loop as M
from catspace.incubator.analyst.experiments.explain import reading as RD
from catspace.incubator.analyst.experiments.explain import vocabulary as V

BACK_RANK = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
RECORD = {"format", "position", "mode", "move", "by", "available", "stages", "facts", "words", "not_read"}
STAGE = {"name", "seconds", "text", "moves", "places", "data", "facts", "how"}


def read(fen, limit=None, moves=()):
    sent = []
    a = M.Analysis.take(fen, planner="none")
    for m in moves:
        a.apply(m)
    return a.read(limit, sent.append), sent


def test_the_events_sent_are_the_events_kept_and_their_fold_is_the_reading():
    turn, sent = read(BACK_RANK)
    assert sent == turn.events and sent[0]["event"] == "begin" and sent[-1]["event"] == "end"
    assert all(e["format"] == RD.FORMAT for e in sent)
    rec = turn.record()
    assert json.loads(json.dumps(rec)) == rec                       # plain values only
    assert set(rec) == RECORD and all(set(s) == STAGE for s in rec["stages"])
    # the record says the stages the reading said, in its order and its words
    assert [(s["name"], s["text"]) for s in rec["stages"]] == [(n, w) for n, w, _ in turn.stages]
    assert rec["move"]["uci"] == turn.move.uci() and rec["by"] == turn.by
    assert [(a["move"]["san"], a["from"]) for a in rec["available"]] == [(m, why) for _, m, why in turn.available]
    assert rec["position"]["fen"] == BACK_RANK and rec["position"]["rules"]["history_known"] is False
    assert rec["mode"] == {"kind": "analysis", "limit_seconds": None} and rec["not_read"]


def test_a_stage_from_the_table_names_its_rows_and_the_rows_rest_on_rows_in_the_record():
    turn, _ = read(BACK_RANK)
    rec = turn.record()
    words = next(s for s in rec["stages"] if s["name"] == "in words")
    assert words["facts"] and words["how"] in RD.HOW[:3]
    assert "landing(a1a8)@1" in words["facts"] and "a8" in words["places"]
    # what is said of each side carries the names it was made from
    assert any("a1a8 mates it" in x["text"] and "landing(a1a8)@1" in x["facts"] for x in words["data"]["of_them"])
    for n in words["facts"]:
        assert n in rec["facts"], n
    for r in rec["facts"].values():
        for d in r["depends_on"]:
            assert d in rec["facts"], (r["name"], d)
    # the rows are the table's own, nothing reworded
    assert all(rec["facts"][n] == V.table(BACK_RANK)[n] for n in rec["facts"])


def test_every_kind_of_fact_in_the_record_has_a_word_and_where_it_is_defined():
    rec = read(BACK_RANK)[0].record()
    carried = {k for w in rec["words"] for k in w["kinds"]}
    assert {r["kind"] for r in rec["facts"].values()} <= carried
    for w in rec["words"]:
        assert w["word"] and w["defined"] in ("rule text", "operation", "python rule") and (V.ROOT / w["file"]).is_file(), w
        if w["defined"] == "rule text":
            assert w["file"].startswith("rules/") and f"(signature {w['name']}" in (V.ROOT / w["file"]).read_text()
    assert any(w["name"] == "rank_bound" and "bound" in w["kinds"] for w in rec["words"])


def test_the_stages_not_made_from_the_table_say_so():
    # THE STATE TODAY, held so that it is seen when it changes: only `in words` rests on the one table
    rec = read(BACK_RANK)[0].record()
    assert {s["name"] for s in rec["stages"] if s["how"] != RD.HOW[3]} == {"in words"}
    choice = next(s for s in rec["stages"] if s["name"] == "the choice")
    assert choice["moves"] == [rec["move"]]


def test_a_stage_said_again_replaces_it_where_it_stood():
    a, b = RD.stage("one", 0.0, "first"), RD.stage("two", 0.0, "second")
    rec = RD.fold([RD.begin(chess.Board(), None, None, []), a, b, RD.stage("one", 0.0, "again"), RD.end(None, "over")])
    assert [(s["name"], s["text"]) for s in rec["stages"]] == [("one", "again"), ("two", "second")]


def test_game_mode_and_a_game_that_is_over():
    turn, sent = read(BACK_RANK, limit=5.0)
    assert sent[0]["mode"] == {"kind": "game", "limit_seconds": 5.0}
    over, sent = read(BACK_RANK, moves=["a1a8"])
    rec = over.record()
    assert rec["by"] == "over" and rec["move"] is None and rec["position"]["rules"]["mated"] is True
    assert [e["event"] for e in sent] == ["begin", "stage", "end"]
