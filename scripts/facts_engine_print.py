"""PLAN 79.61 (SYSTEM_SPEC 11 last block "A second engine beside the first: the fact engine"; ledger rows 61, 14, 50): THE COMMAND LINE of the first measurement of the fact engine, in sleep, on human games of the first game. A measurement: no player, nothing enters the wake.
This script names the game (a print script may); the modules it calls (catspace/incubator/analyst/discovery/fact_engine*.py) are game-free and are handed the spec built here.
  python scripts/facts_engine_print.py <stage> [--tag T] [--games N] [--stride S] [--sample2 M] [--stand A]
  stages, in the order of the plan:  sample | depths | stand | predict | misses | all
  sample   the games (a hash order of the games of data/records/lichess_2019-01 as plan 78.59 sampled them), the split by game, the patterns mined on FIND only, the facts of depth 0, the anchors, the coverage by units left.
  depths   depth 1 for every anchor, depth 2 for a sample (M anchors of each part), and the cost of each.
  stand    PART A: the exact predictor (the support rule of layer 2, rust/engine/game/tests/fact_stand.rs, with the instances matched on the python graph) against the move played, at 1 and 2 plies.
  predict  PARTS B, C, D (and the result): the counted predictors and the sparse fit, the depths, the facts that carry the prediction.
  misses   PART E: where the 2-ply prediction misses.
Output: OBS lines (also under artifacts/experiments/facts_79_61/<tag>/obs.txt, never staged). One run gives directions, not verdicts."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORTH = ROOT / "rules" / "given" / "chess" / "worth.json"
CARGO = ["cargo", "test", "--release", "--offline", "-j", "4", "--manifest-path", str(ROOT / "rust" / "engine" / "Cargo.toml"), "-p", "cs_game", "--test", "fact_stand", "--", "--ignored", "--nocapture", "stand"]


def stand_rust(games_file: str, anchors_file: str) -> list:
    r = subprocess.run(CARGO, env={**os.environ, "CS_FACTS_GAMES": games_file, "CS_FACTS_ANCHORS": anchors_file}, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("the rust side of part A failed")
    return [ln for ln in r.stdout.splitlines() if ln.startswith(("S ", "ASKED"))]


def spec() -> dict:
    from catspace.incubator.analyst.discovery import symbols_measure as SM
    rec = json.loads(WORTH.read_text())
    return {"game": "chess", "variant": "chess", "worth": rec["heads"]["odds_effect"]["kind_values"], "games": SM.all_games, "stand_rust": stand_rust,
            "label": "the human games of data/records/lichess_2019-01 (the kept games of plan 78.59's file, 20 to 200 plies, ended on the board)"}


def main(argv: list) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--tag", default="short")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--sample2", type=int, default=150)
    ap.add_argument("--stand", type=int, default=60)
    a = ap.parse_args(argv)
    from catspace.incubator.analyst.discovery import fact_engine_measure as FM
    from catspace.incubator.analyst.discovery import fact_engine_misses as FX
    from catspace.incubator.analyst.discovery import fact_engine_predict as FP
    root = FM.out_root(a.tag)
    sp = spec()
    stages = ["sample", "depths", "stand", "predict", "misses"] if a.stage == "all" else [a.stage]
    for st in stages:
        say = FM.Say(root, st)
        if st == "sample":
            FM.sample(sp, root, a.games, a.stride, say)
        elif st == "depths":
            FM.depths(sp, root, a.sample2, say)
        elif st == "stand":
            FM.stand(sp, root, a.stand, say)
        elif st == "predict":
            FP.predict(sp, root, say)
        elif st == "misses":
            FX.misses(sp, root, say)
        else:
            raise SystemExit(f"unknown stage {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
