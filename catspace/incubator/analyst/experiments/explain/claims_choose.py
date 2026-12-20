"""DO THE CLAIMS CHOOSE A MOVE: the stop-or-go test of `leads_to.py` (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM ABOUT THE FUTURE"; Kaveh:
"Do it"). A measurement in sleep on the positions `leads_to.py` kept; the outside program is not asked again; it decides no move of the engine.

THE QUESTION. A quiet move is scored by the claims that fire for it (the concepts it makes rise or fall) and the move with the highest score is
taken. How often is that move NEAR the best move of the position (`QUIET_NEAR[0]`), against a quiet move taken at random, a SAFE quiet move taken at
random (`leads_to.safe`), and the move the player made? The claims are learned on one half of the games and asked on the other, both ways.
THE KINDS of the scoring stand side by side behind `fit` (`limits.CHOOSER_KINDS`): `sum` and `logit`.
A TIE at the top is counted as the mean over the tied moves (a random choice among them, exactly).

INTERFACE (written before the body).
  `marks(move) -> array`                 the 2F changes of a move as 0 and 1 (rises, then falls; `leads_to.NAMES`).
  `fit(rows, kind, feat=marks) -> array` one weight a change, from the positions `rows` (`feat(move) -> array`: what a move is scored on; the kind
                                         `sum` knows `marks` only).
  `scores(row, w) -> array`              the score of every quiet move of a position.
  `asked(rows, pick) -> dict`            the measures over `rows` of a way of choosing: `pick(row) -> array` of the weight each move is chosen with.
  `python -m catspace.incubator.analyst.experiments.explain.claims_choose`   prints OBS lines.
Who calls: nobody. NOT IN IT, named: any context of a claim beyond what the weights of other changes give; captures and checks (the reader's).
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy.optimize import minimize

from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.io import paths

NEAR = L.QUIET_NEAR[0]


def marks(m: dict) -> np.ndarray:
    return T._marks(m["at"], 0)


def _near(r: dict) -> np.ndarray:
    return np.array([float(r["best"] - m["expected"] <= NEAR) for m in r["moves"]])


def _fit_sum(rows: list) -> np.ndarray:
    t = T.table([{**r, "game": 0} for r in rows])
    w, n, p = t.rates(0)
    return np.where(p >= L.LEADS_LEAST_POSITIONS, w[:, 1] - n[:, 1], 0.0)


def _fit_logit(rows: list, feat=marks) -> np.ndarray:
    data = [(np.array([feat(m) for m in r["moves"]]), _near(r)) for r in rows]
    data = [(x, y) for x, y in data if 0 < y.sum() < len(y)]

    def loss(w):
        total, grad = 0.5 * L.CHOOSER_PENALTY * w @ w, L.CHOOSER_PENALTY * w
        for x, y in data:
            s = x @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            good = p * y
            total -= np.log(good.sum())
            grad = grad + x.T @ (p - good / good.sum())
        return total, grad

    return minimize(loss, np.zeros(data[0][0].shape[1]), jac=True, method="L-BFGS-B").x


def fit(rows: list, kind: str, feat=marks) -> np.ndarray:
    assert kind in L.CHOOSER_KINDS, kind
    return _fit_sum(rows) if kind == "sum" else _fit_logit(rows, feat)


def scores(r: dict, w: np.ndarray, feat=marks) -> np.ndarray:
    return np.array([feat(m) @ w for m in r["moves"]])


def top(s: np.ndarray) -> np.ndarray:
    """the weight each move is chosen with when the highest score is taken and a tie is a random choice"""
    t = (s >= s.max() - 1e-12).astype(float)
    return t / t.sum()


def asked(rows: list, pick) -> dict:
    """over the positions with at least two quiet moves: the share of choices near the best, the same over the NARROW positions, and the mean
    expected score given up against the best move of the position"""
    near, narrow, lost = [], [], []
    for r in rows:
        if len(r["moves"]) < 2:
            continue
        y, p = _near(r), pick(r)
        near.append(p @ y)
        lost.append(p @ np.array([r["best"] - m["expected"] for m in r["moves"]]))
        if 0 < y.sum() <= L.CHOOSER_NARROW:
            narrow.append(p @ y)
    return {"positions": len(near), "near": float(np.mean(near)), "narrow_positions": len(narrow), "narrow": float(np.mean(narrow)),
            "lost": float(np.mean(lost))}


def _uniform(r: dict) -> np.ndarray:
    return np.full(len(r["moves"]), 1 / len(r["moves"]))


def _safe(r: dict) -> np.ndarray:
    s = np.array([float(T.safe(m)) for m in r["moves"]])
    return s / s.sum() if s.sum() else _uniform(r)


def _best(r: dict) -> np.ndarray:
    return top(np.array([m["expected"] for m in r["moves"]]))


def _line(name: str, a: dict) -> None:
    print(f"OBS claims_choose, {name}: near the best in {100 * a['near']:.1f} percent of {a['positions']} positions; in the narrow positions "
          f"{100 * a['narrow']:.1f} percent of {a['narrow_positions']}; expected score given up, mean {a['lost']:.3f}")


def main() -> None:
    t0 = time.time()
    with open(paths.experiment("explain", "leads_to_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    print(f"OBS claims_choose: {len(rows)} positions of the pool `{L.POOL}` kept by `leads_to.py`; a move is near the best within {NEAR} expected score "
          f"of the best move of the position (takings and checks counted for the best, never chosen here); narrow: 1 to {L.CHOOSER_NARROW} quiet moves "
          f"near the best; learned on one half of the games, asked on the other, both ways")
    _line("the best quiet move (the most any chooser of quiet moves can reach)", asked(rows, _best))
    _line("a quiet move at random", asked(rows, _uniform))
    _line("a safe quiet move at random", asked(rows, _safe))
    quiet = [r for r in rows if any(m["move"] == r["played"] for m in r["moves"])]
    _line("the move the player made, where it was a quiet move", asked(quiet, lambda r: np.array([float(m["move"] == r["played"]) for m in r["moves"]])))
    for kind in L.CHOOSER_KINDS:
        t, parts, ws = time.time(), [], []
        for h in (0, 1):
            w = fit(halves[h], kind)
            ws.append(w)
            parts.append(asked(halves[1 - h], lambda r: top(scores(r, w))))
        n = [a["positions"] for a in parts]
        m = [a["narrow_positions"] for a in parts]
        both = {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                "narrow": float(np.average([a["narrow"] for a in parts], weights=m)), "lost": float(np.average([a["lost"] for a in parts], weights=n))}
        _line(f"the kind `{kind}`", both)
        print(f"OBS claims_choose, the kind `{kind}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} "
              f"percent; narrow {100 * parts[0]['narrow']:.1f} and {100 * parts[1]['narrow']:.1f} percent; fitted and asked in {time.time() - t:.1f} s")
        w = (ws[0] + ws[1]) / 2
        agree = np.sign(ws[0]) == np.sign(ws[1])
        order = [i for i in np.argsort(-np.abs(w)) if agree[i] and w[i] != 0][:12]
        print(f"OBS claims_choose, the kind `{kind}`, the largest weights of one sign in both halves: "
              + "; ".join(f"{T.said(i)} {w[i]:+.2f}" for i in order))
    print(f"OBS claims_choose: {time.time() - t0:.1f} s in all")


if __name__ == "__main__":
    main()
