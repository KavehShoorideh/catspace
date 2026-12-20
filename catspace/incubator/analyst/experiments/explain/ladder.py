"""THE LADDER OF CLAIMS, AND THE CONTEXT OF A CLAIM (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM ABOUT THE FUTURE"; Kaveh: "claims
basically become goals, conditional goals, right?", and "Okay, do it"). A measurement in sleep on the positions `leads_to.py` kept; the outside
program is not asked again; it decides no move.

THE QUESTION. Is there a ladder in the data: a quiet fact whose coming leads to a fact whose coming leads to material won? And does a claim have a
CONTEXT, a fact of the position before the move under which it is stronger or weaker? If both, a claim is a conditional goal (context, the fact to
bring about, the fact that follows) and goals can be chained back from material.

THREE STEPS, each a standard one.
 (1) ITS OWN PART. One move changes several facts at once, so the plain difference of `leads_to.py` gives one cause to many facts. Here every future
     fact is fitted on all the changes of the move together, inside the position (the moves of a position less their mean: fixed effects), by ridge
     regression. A weight is the part of the future fact that goes with this change, the others held.
 (2) ONE EVENT. Two facts that change by the same moves are one event said twice (`LADDER_TIE`); a claim from a fact to a fact of its own event is
     dropped, and so is a fact to itself.
 (3) BACK FROM THE GOAL. Level 1: the changes whose weight on MATERIAL WON holds in both halves of the games. Level 2: the changes whose weight on
     a level-1 change coming LATER holds in both halves. And so on, `LADDER_WIDTH` wide. Beside every level stands the count of weights as large
     with the changes of each position dealt to its moves at random.
THE CONTEXT of a printed claim: for every fact of the position before the move, the positions are cut in two (the fact above nought; where it is
nearly always above nought, above its median) and the claim's difference inside a position is compared on the two sides; a context is kept where the
gap has one sign in both halves of the games. Beside it, the count of gaps as large with the positions dealt at random.
Only SAFE quiet moves are compared (`leads_to.safe`). Mate is not a target here: `leads_to.py` kept the expected score, not the mate.

INTERFACE (written before the body).
  `frame(rows) -> Frame`                       the safe quiet moves as arrays: changes, targets, the position of each move, the facts before.
  `parts(f, half, deal=None) -> array`         the weights (2F changes by targets) fitted on one half of the games.
  `events(f) -> list[set]`                     the facts that are one event.
  `held(w0, w1, f, groups) -> (size, sign)`    the smaller size of a weight over the halves where both agree, nought where dropped.
  `python -m catspace.incubator.analyst.experiments.explain.ladder`   prints OBS lines.
Who calls: nobody.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.io import paths

F = T.F
FIXED = len(T.FIXED)
WON = T.FIXED.index("won")


@dataclass
class Frame:
    x: np.ndarray        # moves by 2F: the changes at the move
    y: np.ndarray        # moves by FIXED + 2F: the targets
    pos: np.ndarray      # the position of each move
    half: np.ndarray     # of each position
    before: np.ndarray   # positions by F: the facts before the move


def frame(rows: list) -> Frame:
    x, y, pos, half, before = [], [], [], [], []
    for r in rows:
        ms = [m for m in r["moves"] if T.safe(m)]
        if len(ms) < 2:
            continue
        b = chess.Board(r["fen"])
        k = len(half)
        half.append(r["game"] % 2)
        before.append(T.vector(b, b.turn))
        for m in ms:
            x.append(T._marks(m["at"], 0))
            y.append([m["expected"], float(r["best"] - m["expected"] <= L.QUIET_NEAR[0]), float(m["material"] >= L.LEADS_MATERIAL),
                      float(m["material"] <= -L.LEADS_MATERIAL)] + list(T._marks(m["later"], 0)))
            pos.append(k)
    return Frame(np.array(x), np.array(y), np.array(pos), np.array(half), np.array(before))


def _less_mean(a: np.ndarray, pos: np.ndarray, n: int) -> np.ndarray:
    s = np.zeros((n, a.shape[1]))
    np.add.at(s, pos, a)
    return a - (s / np.maximum(np.bincount(pos, minlength=n), 1)[:, None])[pos]


def parts(f: Frame, half: int, deal: random.Random | None = None) -> np.ndarray:
    sel = f.half[f.pos] == half
    x, y, pos = f.x[sel], f.y[sel], f.pos[sel]
    if deal is not None:   # the changes of each position dealt to its moves at random
        order = np.arange(len(x))
        for k in np.unique(pos):
            i = np.nonzero(pos == k)[0]
            order[i] = deal.sample(list(i), len(i))
        x = x[order]
    n = len(f.half)
    xd, yd = _less_mean(x, pos, n), _less_mean(y, pos, n)
    return np.linalg.solve(xd.T @ xd + L.LADDER_PENALTY * np.eye(2 * F), xd.T @ yd)


def events(f: Frame) -> list[set]:
    c = np.maximum(f.x[:, :F], f.x[:, F:])   # the fact changes, either way
    both = c.T @ c
    either = c.sum(0)[:, None] + c.sum(0)[None, :] - both
    tied = (both / np.maximum(either, 1) >= L.LADDER_TIE)
    group = list(range(F))
    for i in range(F):
        for j in range(F):
            if tied[i, j] and group[i] != group[j]:
                a, b2 = group[i], group[j]
                group = [a if g == b2 else g for g in group]
    return [{i for i in range(F) if group[i] == g} for g in sorted(set(group))]


def _support(f: Frame) -> np.ndarray:
    """for each half and change: in how many positions some safe move makes the change and some does not"""
    n = len(f.half)
    some = np.zeros((n, 2 * F))
    np.add.at(some, f.pos, f.x)
    size = np.bincount(f.pos, minlength=n)[:, None]
    ok = (some > 0) & (some < size)
    return np.array([ok[f.half == h].sum(0) for h in (0, 1)])


def held(w0: np.ndarray, w1: np.ndarray, f: Frame, groups: list) -> tuple[np.ndarray, np.ndarray]:
    sup = _support(f)
    ok = ((sup[0] >= L.LEADS_LEAST_POSITIONS) & (sup[1] >= L.LEADS_LEAST_POSITIONS))[:, None] & (np.sign(w0) == np.sign(w1))
    size = np.where(ok, np.minimum(np.abs(w0), np.abs(w1)), 0.0)
    of = {i: g for g in groups for i in g}
    for i in range(2 * F):
        for j in range(2 * F):
            if (j % F) in of[i % F]:
                size[i, FIXED + j] = 0
    return size, np.sign(w0)


def _differences(f: Frame, pairs: list) -> tuple[np.ndarray, np.ndarray]:
    """for each position and each (change, target): the mean target of the moves with the change less that of the moves without; and whether the
    position holds both"""
    n = len(f.half)
    d, ok = np.zeros((n, len(pairs))), np.zeros((n, len(pairs)), bool)
    start = np.r_[0, np.cumsum(np.bincount(f.pos, minlength=n))]
    for k in range(n):
        x, y = f.x[start[k]:start[k + 1]], f.y[start[k]:start[k + 1]]
        for q, (i, c) in enumerate(pairs):
            w = x[:, i] > 0
            if 0 < w.sum() < len(w):
                d[k, q], ok[k, q] = y[w, c].mean() - y[~w, c].mean(), True
    return d, ok


def _cuts(f: Frame) -> tuple[np.ndarray, np.ndarray]:
    """each fact of the position before the move as a cut in two: above nought, or above its median where nought is rare"""
    above0 = (f.before > 0).mean(0)
    thr = np.where((above0 > 0.9) | (above0 < 0.1), np.median(f.before, 0), 0)
    return f.before > thr[None, :], thr


def _gaps(d, ok, cut, half) -> tuple[np.ndarray, np.ndarray]:
    """(claims by facts) the smaller gap of the two halves between the claim's difference where the cut holds and where it does not, nought where the
    halves disagree or a side is thin; and its sign"""
    out = []
    for h in (0, 1):
        m = (ok & (half == h)[:, None]).astype(float)
        dm = d * m
        inn, n_in = dm.T @ cut, m.T @ cut
        tot, n_tot = dm.sum(0)[:, None], m.sum(0)[:, None]
        n_out = n_tot - n_in
        gap = inn / np.maximum(n_in, 1) - (tot - inn) / np.maximum(n_out, 1)
        out.append((gap, (n_in >= L.LADDER_CONTEXT_LEAST) & (n_out >= L.LADDER_CONTEXT_LEAST)))
    (g0, k0), (g1, k1) = out
    good = k0 & k1 & (np.sign(g0) == np.sign(g1))
    return np.where(good, np.minimum(np.abs(g0), np.abs(g1)), 0.0), np.sign(g0)


def _target(c: int) -> str:
    return "material is won" if c == WON else f"`{T.said(c - FIXED)}` later"


def main() -> None:
    t0 = time.time()
    with open(paths.experiment("explain", "leads_to_part.jsonl")) as fh:
        rows = [json.loads(line) for line in fh]
    f = frame(rows)
    groups = events(f)
    print(f"OBS ladder: {len(f.half)} positions with two or more safe quiet moves, {len(f.x)} such moves (pool `{L.POOL}`, the outside program's line of "
          f"{L.LEADS_HORIZON} plies as the future); read in {time.time() - t0:.1f} s")
    print("OBS ladder, facts that are one event (changed by the same moves): "
          + "; ".join(" = ".join(T.NAMES[i][1] for i in sorted(g)) for g in groups if len(g) > 1))
    t1 = time.time()
    w = [parts(f, h) for h in (0, 1)]
    wd = [parts(f, h, random.Random(L.SEED + h)) for h in (0, 1)]
    size, sign = held(w[0], w[1], f, groups)
    dsize, _ = held(wd[0], wd[1], f, groups)
    print(f"OBS ladder: the weights fitted in {time.time() - t1:.1f} s")
    whole = T.table(rows, keep=T.safe)
    rw, rn, rp = whole.rates()

    printed, seen_levels = [], []

    def level(col: int, depth: int, chain: list) -> None:
        cand = [i for i in np.argsort(-size[:, col]) if size[i, col] > 0 and sign[i, col] > 0 and (i % F) not in {c % F for c in chain}]
        cand = cand[:L.LADDER_WIDTH[depth]]
        if depth == len(seen_levels):
            seen_levels.append([])
        for i in cand:
            seen_levels[depth].append(size[i, col])
            printed.append((i, col))
            print(f"OBS ladder, level {depth + 1}{' ' * (2 * depth)} when `{T.said(i)}` by a safe quiet move, then {_target(col)}: its own part "
                  f"{w[0][i, col]:+.3f} and {w[1][i, col]:+.3f} in the two halves; plainly {rw[i, col]:.3f} of the moves with it against "
                  f"{rn[i, col]:.3f} without, inside {int(rp[i])} positions")
            if depth + 1 < len(L.LADDER_WIDTH):
                level(FIXED + i, depth + 1, chain + [i])

    level(WON, 0, [])
    for depth, sizes in enumerate(seen_levels):
        if sizes:
            least = min(sizes)
            cols = [WON] if depth == 0 else list(range(FIXED, FIXED + 2 * F))
            print(f"OBS ladder, level {depth + 1} against chance: weights that hold in both halves at {least:.3f} or more (the smallest printed): "
                  f"{int((size[:, cols] >= least).sum())}; with the changes dealt at random: {int((dsize[:, cols] >= least).sum())}; of "
                  f"{2 * F * len(cols)} asked")

    t2 = time.time()
    pairs = list(dict.fromkeys(printed))
    d, ok = _differences(f, pairs)
    cut, thr = _cuts(f)
    gap, gsign = _gaps(d, ok, cut.astype(float), f.half)
    rng = np.random.default_rng(L.SEED)
    dealt = _gaps(d, ok, cut[rng.permutation(len(cut))].astype(float), f.half)[0]
    shown = []
    for q, (i, c) in enumerate(pairs):
        for j in [j for j in np.argsort(-gap[q]) if gap[q, j] > 0][:L.LADDER_CONTEXTS]:
            m = ok[:, q]
            inn, out = d[m & cut[:, j], q], d[m & ~cut[:, j], q]
            shown.append(gap[q, j])
            print(f"OBS ladder, context of `{T.said(i)}` then {_target(c)}: where `{T.NAMES[j][1]}` is more than {thr[j]:g} the difference is "
                  f"{inn.mean():+.3f} ({len(inn)} positions) against {out.mean():+.3f} where it is not ({len(out)}); the gap holds in both halves, at "
                  f"least {gap[q, j]:.3f}")
    if shown:
        least = float(np.median(shown))
        print(f"OBS ladder, the contexts against chance: gaps that hold in both halves at {least:.3f} or more (the median printed): "
              f"{int((gap >= least).sum())}; with the positions dealt at random: {int((dealt >= least).sum())}; at any size {int((gap > 0).sum())} against "
              f"{int((dealt > 0).sum())}; of {gap.size} asked; the contexts took {time.time() - t2:.1f} s")
    print(f"OBS ladder: {time.time() - t0:.1f} s in all")


if __name__ == "__main__":
    main()
