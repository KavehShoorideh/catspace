"""THE READER'S FALSE ALARMS, sorted (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"; Kaveh: "Yep" to the false alarms first).

Of the mistakes where the reader named a fact that is not the reason (`explain.NOT_THE_REASON`), each is asked one more thing of the outside program:
once the reader's first move is played, is the material the reader said WON in the outside program's line? That parts two cases:
  UNTRUE             the material is not won: the reader said something false. A defect of the reader, to be traced to a line.
  TRUE, NOT THE REASON   the material is won as said, and yet the mover does not fall for it: the fact is so and is not why the move was a mistake.

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.false_alarms`, OBS lines, reads `explained.json`. It decides no move. Workers expire.
"""
from __future__ import annotations

import collections
import json
import os
import re
from multiprocessing import Pool

import chess
import chess.engine

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths

_ENGINE = None


def _start() -> None:
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 32})


def _work(r):
    b0 = chess.Board(r["fen"])
    b1 = b0.copy(stack=False)
    b1.push(b0.parse_san(r["move"]))
    first = r["line"].split()[0]
    try:
        board, form = b1, "after the move"
        p = b1.parse_san(first)
    except ValueError:
        board, form = b0, "before the move"
        p = b0.parse_san(first)
    side = board.turn
    m = re.match(r"material, (\d+) pawns, at order (\d)", r["fact"] or "")
    said, order = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    start = E._material(board, side)
    c = board.copy(stack=False)
    c.push(p)
    line = [] if c.is_game_over() else _ENGINE.analyse(c, chess.engine.Limit(depth=TL.OUTSIDE_DEPTH)).get("pv", [])[: L.LINE_PLIES]
    for u in line:
        c.push(u)
    won = E._material(c, side) - start
    c2 = board.copy(stack=False)
    c2.push(p)
    return {**r, "form": form, "said": said, "order": order, "won": won, "first_is_taking": board.is_capture(p),
            "then": R.san_line(c2, line), "what": r["fact"].split(",")[0] if r["fact"] else "?"}


def main() -> None:
    with open(paths.experiment("explain", "explained.json")) as f:
        rows = [r for r in json.load(f) if r["verdict"] == E.NOT_THE_REASON]
    with Pool(os.cpu_count(), initializer=_start) as p:
        out = p.map_async(_work, rows, chunksize=2).get(timeout=1800)   # THE EXPIRY: half an hour
    print(f"OBS false alarms: {len(out)} mistakes where the reader named a fact that is not the reason")
    groups = collections.Counter()
    for r in out:
        if r["said"] is None:
            r["case"] = f"not material ({r['what']})"
        elif r["won"] >= r["said"]:
            r["case"] = "TRUE, NOT THE REASON: the material is won as said"
        elif r["won"] >= 1:
            r["case"] = "PARTLY: less material is won than said"
        else:
            r["case"] = "UNTRUE: no material is won"
        groups[(r["case"], f"order {r['order']}", r["form"])] += 1
    for (case, order, form), n in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"OBS false alarms: {n}: {case}; {order}; the fact stood {form}")
    by_case = collections.Counter(r["case"] for r in out)
    print("OBS false alarms, in all: " + "; ".join(f"{c}: {n}" for c, n in by_case.most_common()))
    for r in [r for r in out if r["case"].startswith("UNTRUE")][:14]:
        b = chess.Board(r["fen"])
        if r["form"] == "after the move":
            b.push(b.parse_san(r["move"]))
        print(f"OBS false alarms, untrue: {b.fen()} | the reader: {r['fact']}, {r['line']} | the outside program after {r['line'].split()[0]}: {r['then']} | material won {r['won']}")
    with open(paths.experiment("explain", "false_alarms.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
