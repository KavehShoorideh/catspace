"""DERIVED FACTS FROM THE RULE TEXT: THE DOOR OF THE EXPERIMENT `explain` (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS"; ANALYST_PLAN
steps S1 and S2; Kaveh: "we want the ability to have derived facts, and we want the ability to follow logic", then "Do it").

WHAT IS REUSED, searched first (AGENTS.md rule 13): the logic engine that names no game (`rust/engine/gdl`), its Python door `cs_engine.facts`, the
game's rule text `rules/chess.gdl`, the concept rule text `rules/concepts/chess.gdl`, the given worths `rules/given/chess/worth.json` and the royal
kind `royal.json`. WHAT IS NEW: the rule text `rules/derived/chess_ties.gdl` (a guard that cannot guard) and this door. No chess is written here but
the names of the relations asked for; the one thing made here is the relation `outweighs`, data turned into rule text.

INTERFACE (written before the body).
  `RELATIONS`                    the derived relations asked for, in order.
  `text() -> str`                the composed rule text: the game, the concepts, `outweighs` from the given worths, the ties.
  `rows(fen) -> {relation: set of rows}`   the derived facts of a position, sides as `white` / `black`, a square as its file and its rank.
  `said(relation, row) -> str`   a row in words, its reason with it.
  `python -m catspace.incubator.analyst.experiments.explain.derived <fen>`   prints the facts of a position in words and the time.
Who calls: `tests/test_derived_ties.py`; the quiet choice and the reader's goals (steps S3 and S4, not built). NOT IN IT, named: any fact kept across
a move; a reason beyond the row's own arguments.
"""
from __future__ import annotations

import functools
import json
import sys
import time

import cs_engine as CE

from catspace.io import paths

RULES = paths.REPO_ROOT / "rules"
RELATIONS = ("tie", "tied_off", "false_cover", "en_prise", "sole_cover", "two_duties")
_VOCABULARY = json.dumps({"derived": list(RELATIONS), "delta": ["cell"], "units": None})


def outweighs_text() -> str:
    """`(outweighs k1 k2)` for every pair of kinds where the first is given more worth; the royal kind outweighs every other."""
    worth = json.loads((RULES / "given" / "chess" / "worth.json").read_text())["heads"]["odds_effect"]["kind_values"]
    royal = json.loads((RULES / "given" / "chess" / "royal.json").read_text())["royal"]
    out = [f"(outweighs {a} {b})" for a in worth for b in worth if worth[a] > worth[b]] + [f"(outweighs {royal} {b})" for b in worth]
    return "\n".join(out) + "\n"


@functools.lru_cache(maxsize=1)
def text() -> str:
    t = (RULES / "chess.gdl").read_text()
    for delta in ((RULES / "concepts" / "chess.gdl").read_text(), outweighs_text(), (RULES / "derived" / "chess_ties.gdl").read_text()):
        t = CE.compose(t, delta)
    return t


def rows(fen: str) -> dict:
    out = {r: set() for r in RELATIONS}
    for f in CE.facts("chess", text(), _VOCABULARY, fen, [], False):
        if f[0] in out:
            out[f[0]].add(tuple(f[1:]))
    return out


def said(relation: str, row: tuple) -> str:
    s, sq = row[0], [row[i] + row[i + 1] for i in range(1, len(row) - 1, 2)]
    return {"tie": lambda: f"{s}'s unit on {sq[0]} is tied on the {row[-1]} line: behind it {sq[1]}, before it the slider on {sq[2]}",
            "tied_off": lambda: f"{s}'s unit on {sq[0]} attacks {sq[1]} and cannot take there: it is tied",
            "false_cover": lambda: f"{sq[0]} only looks covered by {s}",
            "en_prise": lambda: f"{s}'s unit on {sq[0]} is to be taken: nothing of {s} bears on it",
            "sole_cover": lambda: f"{s}'s unit on {sq[0]} alone covers {sq[1]}",
            "two_duties": lambda: f"{s}'s unit on {sq[0]} alone covers two units"}[relation]()


def main() -> None:
    fen = " ".join(sys.argv[1:])
    rows(fen)
    t = time.time()
    got = rows(fen)
    ms = 1000 * (time.time() - t)
    for r in RELATIONS:
        for row in sorted(got[r]):
            print(f"{r}: {said(r, row)}")
    print(f"OBS derived: {sum(len(v) for v in got.values())} derived facts of {len(RELATIONS)} relations in {ms:.2f} ms")


if __name__ == "__main__":
    main()
