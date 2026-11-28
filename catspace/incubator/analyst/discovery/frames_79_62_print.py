"""PLAN 79.62 PART C, THE CASES TO SET ON A BOARD (SYSTEM_SPEC 11 "Frames and facts are one object"; ledger rows 62, 34): where the narrow support stood and the fresh answer differed from the instance. A printing script (it may name the game).
  python frames_79_62_print.py <tag>      prints the first twenty cases the run <tag> wrote (artifacts/experiments/frames_79_62/<tag>/cases.json), in game-and-ply order and not chosen, each as two positions in the usual one-line text and the moves played between them.
For each case: the position the instance was made at (set it on a board; the side to move is in the text), what the instance said (the first move and the units it won), the moves the game then played, the position at which the fresh question was asked, and what the fresh answer says.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from catspace.io import paths


def words(o: dict | None) -> str:
    if o is None:
        return "no gain by force within the budget"
    return f"first move {o['first']}, wins {o['won_kinds']}, loses {o['lost_kinds']}"


def main() -> int:
    tag = sys.argv[1]
    f = Path(paths.experiment("frames_79_62", tag, "cases.json"))
    d = json.loads(f.read_text())
    print(f"{d['count']} cases in all where the narrow support stood and the fresh answer differed; the first {len(d['cases'])}:")
    for i, c in enumerate(d["cases"], 1):
        print(f"\ncase {i}: game {c['game']}, ply {c['ply']}, asked again {c['j']} plies on (the wide support {'stood' if c['wide_up'] else 'had fallen'})")
        print(f"  position of the instance: {c['state']}")
        print(f"  the instance said:        {words(c['found'])}")
        print(f"  moves played since:       {' '.join(c['played'])}")
        print(f"  position of the question: {c['state_j']}")
        print(f"  the fresh answer says:    {words(c['fresh'])}")
        print(f"  the old first move asked by itself still wins the same units: {'yes' if c.get('forced_same') else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
