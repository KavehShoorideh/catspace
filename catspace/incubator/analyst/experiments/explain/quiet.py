"""THE QUIET MISTAKES SORTED BY WHAT CHANGES (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE": the mining list).

A quiet mistake is one the outside program punishes with a quiet move and no material won in the first plies of its line. THE METHOD is a contrast:
the line the outside program gives after the mistake, against the line it gives after its own best move in the same position, both read to the same
number of plies. At the two ends the seed facts (`seed.py`) are read as a balance for the mover; WHAT THE MISTAKE COST is the difference. The fact
that fell most, measured against how much that fact differs over all the mistakes, names the kind. A mistake where no seed fact fell by one such
spread is of NO KIND: there the seed is silent.

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.quiet`, OBS lines; reads `explained.json` and `mistakes.json`; writes
`paths.experiment("explain", "quiet.json")`. It decides no move. Workers expire. One sample, and the ends of the outside program's lines at a modest
depth are not sure: guides.
"""
from __future__ import annotations

import collections
import json
import os
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import mistakes as M
from catspace.incubator.analyst.experiments.explain.seed import SEED, balance
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths

_ENGINE = None
QUIET = "a quiet move first, no material won in the line"


def _start() -> None:
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 32})


def _end(b: chess.Board, first: chess.Move, plies: int):
    """the position `plies` on along the outside program's line that starts with `first`, and the line"""
    c = b.copy(stack=False)
    c.push(first)
    line = [first]
    if plies > 1 and not c.is_game_over():
        for m in _ENGINE.analyse(c, chess.engine.Limit(depth=TL.OUTSIDE_DEPTH)).get("pv", [])[: plies - 1]:
            c.push(m)
            line.append(m)
    return c, line


def _work(row):
    b = chess.Board(row["fen"])
    mover = b.turn
    bad, bad_line = _end(b, chess.Move.from_uci(row["move"]), L.CONTRAST_PLIES)
    good, good_line = _end(b, chess.Move.from_uci(row["best_before"]), L.CONTRAST_PLIES)
    return {**row, "cost": [x - y for x, y in zip(balance(bad, mover), balance(good, mover))], "plies": (len(bad_line), len(good_line)),
            "bad_line": R.san_line(b, bad_line), "good_line": R.san_line(b, good_line)}


def main() -> None:
    with open(paths.experiment("explain", "explained.json")) as f:
        verdict = {(r["game"], r["ply"]): r for r in json.load(f)}
    rows = [m for m in M.load() if verdict[(m["game"], m["ply"])]["kind"] == QUIET]
    with Pool(os.cpu_count(), initializer=_start) as p:
        out = p.map_async(_work, rows, chunksize=2).get(timeout=1800)   # THE EXPIRY: half an hour
    full = [r for r in out if r["plies"] == (L.CONTRAST_PLIES, L.CONTRAST_PLIES)]
    cost = np.array([r["cost"] for r in full], dtype=float)
    spread = cost.std(0)
    spread[spread == 0] = 1.0
    z = cost / spread
    print(f"OBS quiet: {len(rows)} quiet mistakes; both lines ran the {L.CONTRAST_PLIES} plies in {len(full)}; {len(SEED)} seed facts")
    for j, (key, said) in enumerate(SEED):
        print(f"OBS quiet, the fact `{said}`: the mistake cost the mover {-cost[:, j].mean():.2f} on average (spread {spread[j]:.2f}); "
              f"it fell in {np.mean(cost[:, j] < 0):.2f} of the mistakes and rose in {np.mean(cost[:, j] > 0):.2f}")
    kinds = collections.defaultdict(list)
    for r, zr in zip(full, z):
        j = int(zr.argmin())
        r["kind_by_seed"] = SEED[j][1] if zr[j] <= -1.0 else "NO KIND: no seed fact fell by one spread"
        r["fell"] = float(zr[j])
        kinds[r["kind_by_seed"]].append(r)
    for k, rs in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        ex = sum(verdict[(r["game"], r["ply"])]["verdict"] in (E.PUNISHED, E.MISSED) for r in rs)
        print(f"OBS quiet, the kind `{k}`: {len(rs)} mistakes ({100 * len(rs) / len(full):.0f} percent); the reader explains {ex}")
        for r in sorted(rs, key=lambda r: r["fell"])[:2]:
            print(f"OBS quiet, example of `{k}`: {r['fen']} | played {r['said']}: {r['bad_line']} | best: {r['good_line']}")
    with open(paths.experiment("explain", "quiet.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
