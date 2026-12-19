"""FROM FACTS TO MACRO STATES (branch `macro-states`, 2026-12-18; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS"; Kaveh: "The minimum set of facts that are
describable in English that can represent the chances of the position"; the targets "both side by side").

A MACRO STATE is a CELL: a short conjunction of facts. The cells sought are the coarsest where, inside a cell, (1) the chances of the game are about the
same and (2) the chances of the next cell are about the same. THE METHOD is the standard one for each step: a regression tree over the facts (CART,
Breiman et al. 1984), each leaf a cell and its path the compound fact; cost-complexity pruning, how far chosen on folds held out BY GAME, which is
"minimum": a fact goes when the prediction does not suffer; and for (2) the test of a lumping of a Markov chain (Kemeny and Snell 1960): inside a cell
no fact the cell left out may say which cell comes next.

INTERFACE (written before the body).
  `learn(target) -> dict`    the cells for one target (`result`: the game's result for the mover; `expected`: the outside program's expected score), as a
                             plain record: the tree, and for each cell its conjunction in English, its count and its chances on the held-out games.
  `Cells(record)`            THE QUESTIONS the knowledge store is to answer from a learned record: `cell_of(facts) -> int`, `chances_of(cell) -> dict`,
                             `next_cells(cell) -> list[(cell, share)]`, `said(cell) -> str`.
  `main`                     `python -m catspace.incubator.analyst.experiments.macro_states.cells [pool] [vocabulary]`: both targets side by side, the test of futures, OBS
                             lines; writes `paths.experiment("macro_states", "cells_<pool>_<target>.json")`.
Who calls: `main`; later the knowledge store (`Cells`). It decides no move. One sample: every number is a guide.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from catspace.incubator.analyst.experiments.macro_states import limits as L
from catspace.incubator.analyst.experiments.macro_states.corpus import _kind, load
from catspace.incubator.analyst.experiments.macro_states.facts import names
from catspace.io import paths

NAMES = [said for _, said in names("concepts")]   # the base facts come first in every vocabulary, so one list of names serves both
TERMINAL = -1   # the game was over `FUTURE_PLIES` on


class Cells:
    """The questions asked of a learned record (a plain dict, as `learn` returns and the file holds)."""

    def __init__(self, record: dict):
        self.r = record
        self.tree = record["tree"]

    def cell_of(self, facts) -> int:
        node = 0
        while self.tree["feature"][node] >= 0:
            node = self.tree["left"][node] if facts[self.tree["feature"][node]] <= self.tree["threshold"][node] else self.tree["right"][node]
        return node

    def chances_of(self, cell: int) -> dict:
        return self.r["cells"][str(cell)]["held_out"]

    def next_cells(self, cell: int) -> list:
        return self.r["cells"][str(cell)]["next"]

    def said(self, cell: int) -> str:
        return self.r["cells"][str(cell)]["said"]


def _said(bounds: dict) -> str:
    """A path of the tree as English: for each fact on it, the range of whole numbers it allows."""
    parts = []
    for f in sorted(bounds):
        lo, hi = bounds[f]
        name = NAMES[f]
        if lo is not None and hi is not None:
            parts.append(f"{name}: {lo}" if lo == hi else f"{name}: {lo} to {hi}")
        elif lo is not None:
            parts.append(f"{name}: {lo} or more")
        else:
            parts.append(f"{name}: {hi} or less")
    return "; ".join(parts) or "every position"


def _paths(t) -> dict:
    out = {}

    def walk(node, bounds):
        if t.feature[node] < 0:
            out[node] = dict(bounds)
            return
        f, thr = int(t.feature[node]), t.threshold[node]
        lo, hi = bounds.get(f, (None, None))
        walk(t.children_left[node], {**bounds, f: (lo, int(np.floor(thr)))})    # whole numbers: `<= 2.5` is `2 or less`
        walk(t.children_right[node], {**bounds, f: (int(np.floor(thr)) + 1, hi)})
    walk(0, {})
    return out


def _split(d: dict):
    games = np.unique(d["game"])
    rng = np.random.default_rng(L.SEED)
    rng.shuffle(games)
    held = set(games[: int(len(games) * L.HELD_OUT)].tolist())
    test = np.array([g in held for g in d["game"]])
    return ~test, test


def _r2(y, pred) -> float:
    return 1 - np.mean((y - pred) ** 2) / np.var(y)


def learn(target: str, d: dict | None = None) -> dict:
    d = load() if d is None else d
    train, test = _split(d)
    X, y, groups = d["X"][train], d[target][train], d["game"][train]
    # HOW FAR TO PRUNE, chosen on folds held out by game: the strongest pruning whose error is within one standard error of the best (the published rule)
    alphas = np.unique(DecisionTreeRegressor(min_samples_leaf=L.LEAST_IN_A_CELL, random_state=0).cost_complexity_pruning_path(X, y).ccp_alphas)
    alphas = alphas[np.linspace(0, len(alphas) - 1, min(len(alphas), 40)).astype(int)]
    errs = np.zeros((len(alphas), L.FOLDS))
    for k, (a, b) in enumerate(GroupKFold(L.FOLDS).split(X, y, groups)):
        for i, alpha in enumerate(alphas):
            m = DecisionTreeRegressor(min_samples_leaf=L.LEAST_IN_A_CELL, ccp_alpha=alpha, random_state=0).fit(X[a], y[a])
            errs[i, k] = np.mean((m.predict(X[b]) - y[b]) ** 2)
    mean, se = errs.mean(1), errs.std(1) / np.sqrt(L.FOLDS)
    best = int(mean.argmin())
    alpha = float(alphas[[i for i in range(len(alphas)) if mean[i] <= mean[best] + se[best]][-1]])
    m = DecisionTreeRegressor(min_samples_leaf=L.LEAST_IN_A_CELL, ccp_alpha=alpha, random_state=0).fit(X, y)
    t = m.tree_
    leaf_all, leaf_future = m.apply(d["X"]), m.apply(d["Xf"])
    leaf_future[~d["has_future"]] = TERMINAL
    cells = {}
    for node, bounds in _paths(t).items():
        here_test, here_train = test & (leaf_all == node), train & (leaf_all == node)
        res = d["result"][here_test]
        nxt = leaf_future[leaf_all == node]
        ids, counts = np.unique(nxt, return_counts=True)
        order = np.argsort(-counts)
        cells[str(int(node))] = {
            "said": _said(bounds), "facts": len(bounds), "learned_on": int(here_train.sum()),
            "held_out": {"positions": int(here_test.sum()),
                         "won": float(np.mean(res == 1)) if len(res) else None, "drawn": float(np.mean(res == 0.5)) if len(res) else None,
                         "lost": float(np.mean(res == 0)) if len(res) else None,
                         "result": float(res.mean()) if len(res) else None,
                         "expected": float(d["expected"][here_test].mean()) if len(res) else None},
            "next": [(int(ids[i]), float(counts[i] / counts.sum())) for i in order[:4]]}
    pred = m.predict(d["X"][test])
    return {"target": target, "alpha": alpha, "tree": {"feature": [int(f) for f in t.feature], "threshold": [float(x) for x in t.threshold],
                                                      "left": [int(x) for x in t.children_left], "right": [int(x) for x in t.children_right]},
            "cells": cells, "leaf_all": leaf_all, "leaf_future": leaf_future, "train": train, "test": test,
            "explained_own": float(_r2(d[target][test], pred)),
            "explained_other": {o: float(_r2(d[o][test], _by_cell(d[o], leaf_all, train, test))) for o in ("result", "expected") if o != target}}


def _by_cell(y, leaf, train, test):
    """the prediction of `y` on the held-out games by the mean of `y` in each cell on the games learned on"""
    means = {c: y[train & (leaf == c)].mean() for c in np.unique(leaf[train])}
    return np.array([means.get(c, y[train].mean()) for c in leaf[test]])


def futures(rec: dict, d: dict) -> list:
    """THE TEST OF FUTURES, cell by cell: whether ONE fact, read inside the cell, says which cell comes next better than the cell alone does. For each
    cell: how often the commonest next cell is right on the held-out games, and how often a one-question tree over all the facts is. A cell where the
    question helps wants splitting on that fact."""
    out = []
    for c in sorted(int(k) for k in rec["cells"]):
        a, b = rec["train"] & (rec["leaf_all"] == c), rec["test"] & (rec["leaf_all"] == c)
        if a.sum() < 2 * L.LEAST_IN_A_CELL or b.sum() < L.LEAST_IN_A_CELL:
            continue
        ya, yb = rec["leaf_future"][a], rec["leaf_future"][b]
        ids, counts = np.unique(ya, return_counts=True)
        base = float(np.mean(yb == ids[counts.argmax()]))
        m = DecisionTreeClassifier(max_depth=1, min_samples_leaf=L.LEAST_IN_A_CELL // 2, random_state=0).fit(d["X"][a], ya)
        asked = int(m.tree_.feature[0])
        out.append((c, base, float(np.mean(m.predict(d["X"][b]) == yb)), NAMES[asked] if asked >= 0 else "none", float(np.mean(yb == c))))
    return out


def main() -> None:
    pool = sys.argv[1] if len(sys.argv) > 1 else "all"
    vocabulary = sys.argv[2] if len(sys.argv) > 2 else L.VOCABULARY
    FACTS = names(vocabulary)
    d = load(pool, vocabulary)
    print(f"OBS cells: the pool `{pool}`, the vocabulary `{vocabulary}`")
    train, test = _split(d)
    print(f"OBS cells: {len(d['game'])} positions of {len(np.unique(d['game']))} games; learned on {int(train.sum())}, held out by game {int(test.sum())}; "
          f"{len(FACTS)} facts; the least in a cell {L.LEAST_IN_A_CELL}")
    print(f"OBS cells: the two targets against each other on the held-out games: correlation {np.corrcoef(d['result'][test], d['expected'][test])[0, 1]:.3f}")
    for target in ("result", "expected"):
        t = time.time()
        rec = learn(target, d)
        other = next(iter(rec["explained_other"]))
        used = sorted({NAMES[f] for f in rec["tree"]["feature"] if f >= 0})
        print(f"OBS cells by `{target}`: {len(rec['cells'])} cells; of the spread of `{target}` on the held-out games they explain {rec['explained_own']:.3f}; "
              f"of the spread of `{other}` {rec['explained_other'][other]:.3f}; {len(used)} of {len(FACTS)} facts used; {time.time() - t:.1f} s")
        print(f"OBS cells by `{target}`, the facts used: {' | '.join(used)}")
        for c, cell in sorted(rec["cells"].items(), key=lambda kv: -(kv[1]["held_out"]["result"] or 0)):
            h = cell["held_out"]
            if not h["positions"]:
                continue
            nxt = ", ".join(f"{'the game is over' if i == TERMINAL else 'cell ' + str(i)} {s:.2f}" for i, s in cell["next"][:3])
            print(f"OBS cells by `{target}`, cell {c}: {cell['said']} || held out {h['positions']} positions: won {h['won']:.2f} drawn {h['drawn']:.2f} "
                  f"lost {h['lost']:.2f}, result {h['result']:.2f}, outside program {h['expected']:.2f} || next: {nxt}")
        rows = futures(rec, d)
        helped = [r for r in rows if r[2] > r[1] + 0.02]
        print(f"OBS cells by `{target}`, the test of futures: {len(rows)} cells asked; the commonest next cell is right {np.mean([r[1] for r in rows]):.3f} of the "
              f"time, one more fact makes it {np.mean([r[2] for r in rows]):.3f}; cells where one fact adds more than 0.02: {len(helped)}; "
              f"a position is in the same cell {L.FUTURE_PLIES} plies on {np.mean([r[4] for r in rows]):.3f} of the time")
        for c, base, better, fact, _ in sorted(helped, key=lambda r: r[1] - r[2])[:8]:
            print(f"OBS cells by `{target}`, futures, cell {c} wants the fact `{fact}`: {base:.2f} to {better:.2f}")
        keep = {k: v for k, v in rec.items() if k in ("target", "alpha", "tree", "cells", "explained_own", "explained_other")}
        with open(paths.experiment("macro_states", f"cells_{pool}{_kind(vocabulary)}_{target}.json"), "w") as f:
            json.dump(keep, f)


if __name__ == "__main__":
    main()
