"""PLAN 79.60 (SYSTEM_SPEC 11 last block, "layer 3 offers several readings of the same thing, by name"; ledger rows 60, 30, 35; piece: the value and the measure of progress). Layer 3 only.
The Rust tests (rust/engine/value/tests/readings.rs) hold the readings; this file holds what only Python can say: the given record of the first game says GIVEN and holds 9, 5, 3, 3, 1 by kind name, the fixture the Rust test reads
agrees with the stored records it was made from, and no layer crate, test source of layer 3 or maker script's data holds the given numbers or a kind's name (a comment included)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALUE = ROOT / "rust" / "engine" / "value"
GIVEN = ROOT / "rules" / "learned" / "chess" / "worth_given.json"
FIXTURE = VALUE / "tests" / "fixtures" / "readings.fixture"
WORDS = r"\b(king\w*|queen\w*|rook\w*|bishop\w*|knight\w*|pawn\w*|castl\w*|promot\w*|en passant|checks?|mates?|stalemate|uci|fen|san|chess\w*|shakmaty|[a-h][1-8])\b"


def _sources() -> list:
    return sorted(list((VALUE / "src").rglob("*.rs")) + [VALUE / "tests" / "readings.rs"])


def test_79_60_the_given_record_says_given_and_holds_the_five_worths_by_kind_name():
    rec = json.loads(GIVEN.read_text())
    assert rec["origin"] == "GIVEN"
    kv = rec["heads"]["odds_effect"]["kind_values"]
    assert sorted(kv.values()) == [1, 3, 3, 5, 9]
    assert {"queen": 9, "rook": 5, "bishop": 3, "knight": 3, "pawn": 1} == kv
    print(f"OBS 79.60 given record {GIVEN.relative_to(ROOT)}: origin {rec['origin']}, worths {kv}")


def test_79_60_the_fixture_the_rust_test_reads_agrees_with_the_given_file_and_every_record_carries_an_origin():
    lines = [x.split("\t") for x in FIXTURE.read_text().splitlines()]
    games = [x[1] for x in lines if x[0] == "game"]
    assert len(games) == 7 and len(set(games)) == 7
    assert [x[1] for x in lines if x[0] == "given"] == [GIVEN.relative_to(ROOT).as_posix()]
    recs = {x[1]: json.loads(x[2]) for x in lines if x[0] == "record"}
    assert recs["given"]["origin"] == "GIVEN"
    assert sorted(recs["given"]["heads"]["odds_effect"]["kind_values"].values()) == [1, 3, 3, 5, 9]
    assert all(r["origin"].strip() for r in recs.values())
    assert [n for n in recs if n != "given"] and all(recs[n]["origin"].startswith("FITTED") for n in recs if n != "given")
    print(f"OBS 79.60 fixture: records {sorted(recs)} with origins {[r['origin'][:24] for r in recs.values()]}")


def test_79_60_no_layer_source_names_an_object_of_the_first_game_or_holds_the_given_numbers():
    seen = []
    for p in _sources():
        text = p.read_text()
        hit = re.search(WORDS, text, flags=re.I)
        assert hit is None, (p.relative_to(ROOT).as_posix(), hit.group(0) if hit else None)
        assert re.search(r"\b9\s*,\s*5\s*,\s*3\s*,\s*3\s*,\s*1\b", text) is None, p.name
        seen.append(p.name)
    assert {"readings.rs", "simple.rs", "lib.rs", "worth.rs"} <= set(seen)
    print(f"OBS 79.60 scan: {len(seen)} layer 3 sources, comments and strings included, name no object of the first game: {seen}")


def test_79_60_the_scan_sees_a_planted_word():
    assert re.search(WORDS, "// the rook on a1", flags=re.I)
    assert re.search(WORDS, 'let k = "knight";', flags=re.I)
    assert re.search(WORDS, "a table of worths by kind name", flags=re.I) is None


def test_79_60_the_maker_names_the_records_and_writes_what_the_stored_records_say(tmp_path):
    from catspace.incubator.analyst.discovery import layer3_readings_print as P
    from catspace.incubator.analyst.discovery import threat_concrete as TC
    assert P.main([str(tmp_path)]) == 0
    made = [x.split("\t") for x in (tmp_path / P.FIXTURE).read_text().splitlines()]
    recs = {x[1]: json.loads(x[2]) for x in made if x[0] == "record"}
    for name in P.FITTED:
        assert recs[name]["heads"]["odds_effect"]["kind_values"] == {k: int(v) for k, v in sorted(TC.Record.load(name).worth.items())}
    assert (tmp_path / P.FIXTURE).read_text() == FIXTURE.read_text(), "the committed fixture is what the maker writes"
