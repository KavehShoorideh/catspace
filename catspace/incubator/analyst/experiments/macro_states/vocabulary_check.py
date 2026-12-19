"""DOES A VOCABULARY HOLD WHAT A QUIET POSITION IS DECIDED BY? (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "THE VOCABULARY OF A MACRO STATE IS THE KNOWN
CONCEPTS OF THE GAME"). The cells of `cells.py` are one pruned tree: a short conjunction. This asks a learner that can ADD many small things (boosted
trees, scikit-learn's `HistGradientBoostingRegressor` as it comes) how much of each target the base facts explain on games held out, and how much the
base facts with the concepts do; on every position, and on THE EQUAL QUIET ONES alone: material equal, neither side takes anything at once, no check.
The learner is a MEASURE of what the facts hold. It is no part of a decision and not a model to keep.

INTERFACE: `python -m catspace.incubator.analyst.experiments.macro_states.vocabulary_check [pool]` prints OBS lines; reads the corpus made with the
vocabulary `concepts` (`corpus.py <pool> <games> concepts`). One sample: guides.
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from catspace.incubator.analyst.experiments.macro_states import cells as CE
from catspace.incubator.analyst.experiments.macro_states import corpus as C
from catspace.incubator.analyst.experiments.macro_states import facts as F


def _r2(y, p) -> float:
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def main() -> None:
    pool = sys.argv[1] if len(sys.argv) > 1 else "2500"
    d = C.load(pool, "concepts")
    train, test = CE._split(d)
    X, keys, base = d["X"], [k for k, _ in F.names("concepts")], len(F.BASE)
    quiet = (X[:, keys.index("material")] == 0) & (X[:, keys.index("the mover_takes")] <= 0) & (X[:, keys.index("the other side_takes")] <= 0) \
        & (X[:, keys.index("in_check")] == 0)
    print(f"OBS vocabulary check, pool `{pool}`: {len(X)} positions, {int(test.sum())} held out by game; equal and quiet (material equal, nothing to take "
          f"at once, no check): {int(quiet.sum())}, {int((quiet & test).sum())} held out")
    for target in ("expected", "result"):
        y = d[target]
        for label, cols in ((f"the base facts ({base})", slice(0, base)), (f"the base facts and the concepts ({len(keys)})", slice(0, None))):
            out = []
            for rows in (np.ones(len(X), bool), quiet):
                m = HistGradientBoostingRegressor(random_state=0).fit(X[train & rows][:, cols], y[train & rows])
                out.append(_r2(y[test & rows], m.predict(X[test & rows][:, cols])))
            print(f"OBS vocabulary check, target `{target}`, {label}: of its spread on the held-out games explained {out[0]:.3f}; on the equal quiet "
                  f"positions alone {out[1]:.3f}")


if __name__ == "__main__":
    main()
