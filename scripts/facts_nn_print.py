"""PLAN 79.63 (SYSTEM_SPEC 11 block "Frames and facts are one object", item (v); ledger rows 62, 61): THE COMMAND LINE of the graph network's measurement against the counted table of 79.61, on the same human games, split and anchors. Sleep only, no player.
This script names the game (a print script may); the modules it calls (catspace/incubator/analyst/discovery/fact_net*.py) are game-free and are handed the spec of scripts/facts_engine_print.py.
  python scripts/facts_nn_print.py <stage> [--tag T] [--input I] [--epochs E] [--limit N] [--games N] [--kept FILE]
  stages, in order:  sample | depth1 | baseline | graphs | claims | net | compare
  sample    79.61's own sample stage (facts_engine_print.py sample, the same games, patterns and anchors), written under artifacts/experiments/facts_79_63/<tag>
  depth1    79.61's depth 1 for every anchor (no depth 2)
  baseline  79.61's counted predictors and sparse fits regenerated (depth 0; depths 0 and 1) beside the kept OBS lines (--kept)
  graphs    the graph of every anchor;  claims   the instances of frames at the anchors (79.62's harness), --games the first N games (0: all)
  net       train the network on FIND, read CONFIRM once: --input direct | patterns | claims, --epochs, --limit (a short run: the first N anchors of each part)
  compare   the lines of parts A, B, C, D (--inputs direct,patterns,claims)
Output: OBS lines (also under artifacts/experiments/facts_79_63/<tag>/obs.txt, never staged). One run gives directions, not verdicts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORTH = Path(__file__).resolve().parents[1] / "rules" / "given" / "chess" / "worth.json"


def spec() -> dict:
    """The spec of scripts/facts_engine_print.py (the game, its variant, the given table of worths, the loader of the human games); the rust side of 79.61's part A is not used here."""
    from catspace.incubator.analyst.discovery import symbols_measure as SM
    rec = json.loads(WORTH.read_text())
    return {"game": "chess", "variant": "chess", "worth": rec["heads"]["odds_effect"]["kind_values"], "games": SM.all_games, "stand_rust": None,
            "label": "the human games of data/records/lichess_2019-01 (the kept games of plan 78.59's file, 20 to 200 plies, ended on the board)"}


def main(argv: list) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--tag", default="short")
    ap.add_argument("--input", default="direct")
    ap.add_argument("--inputs", default="direct,patterns")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--kept", default="")
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args(argv)
    from catspace.incubator.analyst.discovery import fact_net_measure as NM
    root = NM.out_root(a.tag)
    sp = spec()
    say = NM.Say(root, a.stage)
    if a.stage == "sample":
        from catspace.incubator.analyst.discovery import fact_engine_measure as FM
        FM.sample(sp, root, 4000 if not a.games else a.games, a.stride, FM.Say(root, "sample"))
    elif a.stage == "depth1":
        NM.depth1(sp, root, say)
    elif a.stage == "baseline":
        NM.baseline(sp, root, say, a.kept)
    elif a.stage == "graphs":
        NM.graphs(sp, root, say)
    elif a.stage == "claims":
        NM.claims(sp, root, say, a.games)
    elif a.stage == "net":
        NM.net(sp, root, say, a.input, a.epochs, a.limit, a.time_limit or None, a.suffix)
    elif a.stage == "compare":
        NM.compare(sp, root, say, a.inputs.split(","), a.suffix)
    else:
        raise SystemExit(f"unknown stage {a.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
