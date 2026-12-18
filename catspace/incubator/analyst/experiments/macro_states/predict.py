"""HOW WELL THE CELLS SAY THE RESULT OF A GAME, beside plain yardsticks (branch `macro-states`, 2026-12-18; Kaveh: "how well do these statistics predict
the game result?"; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS").

INTERFACE: `python -m catspace.incubator.analyst.experiments.macro_states.predict [pool]`, OBS lines, on the games held out. For each way of guessing:
the share of the spread of the result it explains, and how often it calls the winner of a decided game. The ways: no knowledge, material alone, the
cells of each target, the outside program's score as it is and set to the pool (a rising curve fitted on the games learned on). One sample: guides.
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression

from catspace.incubator.analyst.experiments.macro_states import cells as C


def main() -> None:
    pool = sys.argv[1] if len(sys.argv) > 1 else "all"
    d = C.load(pool)
    train, test = C._split(d)
    y = d["result"]
    yt = y[test]
    dec = yt != 0.5
    print(f"OBS predict `{pool}`: held out {int(test.sum())} positions, of decided games {int(dec.sum())}")

    def report(name, pred):
        p = pred[test]
        r2 = 1 - np.mean((yt - p) ** 2) / np.var(yt)
        acc = np.mean(np.where(p[dec] == 0.5, 0.5, (p[dec] > 0.5) == (yt[dec] == 1)))
        print(f"OBS predict `{pool}`, {name}: of the spread of the result explained {r2:.3f}; the winner of a decided game called right {acc:.3f}")

    report("no knowledge, always the mean", np.full(len(y), y[train].mean()))
    report("material alone", IsotonicRegression(out_of_bounds="clip").fit(d["X"][train, 0], y[train]).predict(d["X"][:, 0]))
    for t in ("result", "expected"):
        rec = C.learn(t, d)
        pred = np.full(len(y), np.nan)
        pred[test] = C._by_cell(y, rec["leaf_all"], train, test)
        report(f"the cells learned on `{t}` ({len(rec['cells'])} cells)", pred)
    report("the outside program, set to the pool", IsotonicRegression(out_of_bounds="clip").fit(d["expected"][train], y[train]).predict(d["expected"]))
    report("the outside program, as it is", d["expected"])


if __name__ == "__main__":
    main()
