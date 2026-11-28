"""PLAN 79.60 PART E: THE MAKER OF THE DATA FOR LAYER 3'S LIST OF READINGS (SYSTEM_SPEC 11 last block, "layer 3 offers several readings of the same thing, by name"; ledger rows 60, 30, 35; piece: the value and the measure of progress).
A PRINTING SCRIPT (it may name the game's kinds because it only writes a data file). It writes rust/engine/value/tests/fixtures/readings.fixture, which the layer's test (rust/engine/value/tests/readings.rs) reads as opaque text:
  game     <name>                  a game of the seven the rules say (the walks of the units' count are made in each)
  control  <name>                  a game that is NOT one of the seven, walked only as a control (a game where units come back would break the count of units)
  given    <path>                  the record of the first game whose worths were GIVEN (9, 5, 3, 3, 1), a path under the repo root; the test reads it and its origin itself
  record   <name> <json>           each worth record the binding loads, with the kind words resolved to the game's own words for a unit (as threat_concrete.Record.load does for the wake) and an `origin` the loader requires:
                                   the given record (origin read from its file: GIVEN) and the fitted ones (human results, self-play results, odds games: origin FITTED, with the stored file they were read from). NOTHING IS FITTED HERE,
                                   no stored record is changed, no outside engine is asked, no human position is read here (the positions the test prints on are the fixture positions of layer 3's value.fixture).

  .venv/bin/python -m catspace.incubator.analyst.discovery.layer3_readings_print [OUT_DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from catspace.incubator.analyst.discovery import odds_measure as OM
from catspace.incubator.analyst.discovery import threat_concrete as TC
from catspace.io import paths

GAMES = ("chess", "kingofthehill", "3check", "chess960", "horde", "atomic", "antichess")
CONTROLS = ("crazyhouse",)
GIVEN = "rules/learned/chess/worth_given.json"
FITTED = {"human_78_59": "human results", "selfplay_78_58": "self-play results", "gen2": "odds games, generation 2"}
FIXTURE = "readings.fixture"
OUT = Path(__file__).resolve().parents[4] / "rust" / "engine" / "value" / "tests" / "fixtures"


def given_origin(path: Path) -> str:
    """The origin the given record says of itself; a record with none is refused here as the layer's loader refuses it."""
    origin = json.loads(path.read_text()).get("origin", "")
    if not str(origin).strip():
        raise SystemExit(f"{path}: a record with no origin is not loaded")
    return str(origin)


def resolved(worth: dict, origin: str) -> dict:
    return {"origin": origin, "heads": {"odds_effect": {"kind_values": {k: int(v) for k, v in sorted(worth.items())}}}}


def lines() -> list:
    root = Path(paths.REPO_ROOT)
    out = [f"game\t{g}" for g in GAMES] + [f"control\t{g}" for g in CONTROLS] + [f"given\t{GIVEN}"]
    gp = root / GIVEN
    words = OM.kernel_names()                                      # the record's name of a kind -> the game's word for it (as threat_concrete.Record.load does); the given record holds no band, so Record.load is not asked
    kv = json.loads(gp.read_text())["heads"]["odds_effect"]["kind_values"]
    out.append("record\tgiven\t" + json.dumps(resolved({words[k]: v for k, v in kv.items()}, given_origin(gp))))
    for name, what in FITTED.items():
        r = TC.Record.load(name)
        src = r.source.split("artifacts/experiments/", 1)[-1]
        out.append(f"record\t{name}\t" + json.dumps(resolved(r.worth, f"FITTED on {what}: {src}")))
    return out


def main(argv: "list | None" = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    out = Path(a[0]) if a else OUT
    out.mkdir(parents=True, exist_ok=True)
    ls = lines()
    (out / FIXTURE).write_text("\n".join(ls) + "\n")
    for x in ls:
        if x.startswith("record"):
            n, js = x.split("\t")[1:]
            print(f"OBS 79.60 record {n}: {json.loads(js)['origin']}; worths {json.loads(js)['heads']['odds_effect']['kind_values']}")
    print(f"OBS 79.60 readings fixture: {len(ls)} lines written to {out / FIXTURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
