"""PLAN 79.61 (SYSTEM_SPEC 11 last block, "A second engine beside the first: the fact engine"; 7 the future-prediction channel, 9 the score, 10 the endings risk; ledger rows 61, 14, 50): THE FACT ENGINE, A FIRST MEASUREMENT IN SLEEP.
How well do the facts that hold now predict later facts and the result, with what fact depth, and where do the misses sit. A measurement: no player, nothing enters the wake, no layer crate is changed, nothing decides a move.
Game-free: a fact is a pattern of the layer-1 graph (plan 78.53's patterns, matched and counted in Rust, reached through symbols.Counter) said for the side to move at the anchor (S) or the other side (O), or one of four facts of another
kind; the game's model, variant, goal kind, the records and the table of worths are handed in by the print script (scripts/facts_engine_print.py). Nothing here names an object of any game.

WHAT A FACT IS. Pattern fact (k, side): the count of the pattern k for that side is above zero (it HOLDS). The sides are read at the ANCHOR t (the ply asked about): S is the side to move at t, O the other; at t + h the side to move is S when h is even.
Four facts of another kind, about the horizon h: UNITS_FALL (the number of units is lower at t + h than at t, layer 3's reading), MATERIAL_CHANGES (the material reading by the given record, ours less theirs, is another number at t + h), MATERIAL_SIGN
(its sign is another), END (the record of the game ends within h plies of t). And the RESULT (win, draw, loss for S), a separate target.
THREE FACT DEPTHS of an anchor. DEPTH 0: the pattern facts that hold now. DEPTH 1: for each pattern fact, whether it holds after SOME allowed move of S and whether after EVERY allowed move (the position after the move, the facts read for S and for O).
DEPTH 2 (on a sample, dear): the pattern facts S can make hold so that they outlast every reply: a move m such that after every reply r the pattern holds for S at the position (m, r) where S is to move again (layer 4's meaning of reached, plan 79.28, at two plies;
a move after which the other side has no reply counts when the pattern holds there).

INTERFACE (written before the bodies; every piece talks to the others only through these).
  part_of(ordinal) -> "find" | "confirm"            the split BY GAME, a stable hash of the game's ordinal and SALT; everything is chosen on find, confirm is read once.
  pick_games(games, n) -> list                       the first n games in a hash order (no player id is read: a game is its ordinal, its moves and its result).
  build_table(model, games, keys, goal_kind, worth, workers) -> Table     the facts of every ply MIN_PLY..n of every game (the counts of each pattern for each side, boolean) and per ply the units, the material reading, whether the position is open.
  Table.anchors(stride) -> Anchors                   the plies t >= MIN_PLY at which something is asked (every stride-th, a position where the game goes on).
  facts_now(tab, anc) -> uint8 [n, 2K]               depth 0 (S facts then O facts).      later(tab, anc, h) -> Later    the facts at t + h, the copy columns and the validity.
  depth1(counter, variant, anc_moves, workers) -> uint8 [n, 4K]    (any S, all S, any O, all O).      depth2(counter, variant, anc_moves, workers) -> uint8 [n, K]    (reached by S).
  base_rate / copy / single: the counted predictors (find only);   fit_sparse(X, Y, gid) -> Fit    the sparse penalised fit, one batch for every target, the penalty chosen inside find by games held out and the one-standard-error rule (the rule of
      symbols.fit_choice, plan 78.81); predict(Fit, X) -> probabilities;   fit_result(X, y, gid, pen) -> Fit   the same for the three classes of the result.
  loss_per_game(...) / bands: the paired bootstrap by games (symbols_measure.paired for the pooled lines; per target the same draws).
  instances(items, units, pattern, kinds) / stands(...): the exact predictor's python side (part A): the instances of a pattern bound to their units; they are matched by graph_layer2_match.match_binds (no matcher is written here).
Called by: fact_engine_measure.py (the stages); the tests (tests/test_plan79_61.py).
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass

import numpy as np

SALT = "facts79_61"
MIN_PLY = 8
HORIZONS = (1, 2, 4, 8)
FUSE = 30                       # patterns kept per size and level, the most supported on find (a budget of the fit's columns, the named fuse of plan 78.53)
SIZES = (1, 2)
LEVELS = (0, 1, 2, 3)
EPS = 1e-4                      # probabilities are clipped to [EPS, 1 - EPS] before a log
PRIOR = 0.5                     # the smoothing of a counted chance: (k + PRIOR) / (n + 2 PRIOR)
SPECIAL = ("units fall", "material changes", "material changes sign")     # the targets of another kind besides END; their copy is the same event over the last h plies


def part_of(ordinal: int) -> str:
    return "find" if int(hashlib.md5(f"{SALT}:{ordinal}".encode()).hexdigest(), 16) % 2 == 0 else "confirm"


def pick_games(games: list, n: int) -> list:
    """The first n games in the order of a hash of the ordinal; each keeps ord, moves, y (the first mover's result: 0 win, 1 draw, 2 loss) and part."""
    order = sorted(games, key=lambda g: hashlib.md5(f"{SALT}:pick:{g['ord']}".encode()).hexdigest())[:n]
    return [{"ord": g["ord"], "moves": g["moves"], "y": g["y"], "part": part_of(g["ord"])} for g in order]


def threads() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


# ------------------------------------------------------------------------------------------------------------------------------ the table of facts

@dataclass
class Table:
    keys: list                  # the patterns: {"key", "id", "size", "level", "support", "bytes"}
    games: list                 # {"ord", "n", "y", "part"}
    row_base: np.ndarray        # per game: the row of ply MIN_PLY in US / TH
    ply_base: np.ndarray        # per game: the index of ply 0 in the per-ply arrays
    US: object                  # csr bool [rows, K]: the pattern holds for the side to move at that ply
    TH: object                  # csr bool [rows, K]: it holds for the other side
    units: np.ndarray           # per ply (all plies 0..n of every game): the number of units
    matw: np.ndarray            # per ply: the material reading by the given record, WHITE-side-minus-BLACK-side form (the first mover less the other)
    open: np.ndarray            # per ply: the game goes on at that position (a side is to move)

    @property
    def K(self) -> int:
        return len(self.keys)

    def anchors(self, stride: int, part: "str | None" = None) -> "Anchors":
        g, t = [], []
        for gi, gm in enumerate(self.games):
            if part and gm["part"] != part:
                continue
            off = gm["ord"] % stride
            for p in range(MIN_PLY + off, gm["n"], stride):
                if self.open[self.ply_base[gi] + p]:
                    g.append(gi)
                    t.append(p)
        g, t = np.array(g, np.int64), np.array(t, np.int64)
        return Anchors(g, t, self.row_base[g] + (t - MIN_PLY), self.ply_base[g] + t)


@dataclass
class Anchors:
    game: np.ndarray            # index of the game in Table.games
    ply: np.ndarray
    row: np.ndarray             # row of the anchor in US / TH
    pidx: np.ndarray            # index of the anchor in the per-ply arrays

    def __len__(self) -> int:
        return len(self.game)

    def take(self, sel) -> "Anchors":
        return Anchors(self.game[sel], self.ply[sel], self.row[sel], self.pidx[sel])


def count_rows(counter, wires: list, rows: list, chunk: int = 60):
    """The boolean facts of the wanted rows: (us > 0, them > 0) as csr matrices, the rows in the order of `rows` across games."""
    from scipy import sparse
    us_l, th_l = [], []
    for i in range(0, len(wires), chunk):
        us, th = counter.count(wires[i:i + chunk], rows[i:i + chunk])
        us_l.append((us.tocsr() > 0).astype(np.uint8))
        th_l.append((th.tocsr() > 0).astype(np.uint8))
    if not us_l:
        return sparse.csr_matrix((0, len(counter.keys)), dtype=np.uint8), sparse.csr_matrix((0, len(counter.keys)), dtype=np.uint8)
    return sparse.vstack(us_l, format="csr"), sparse.vstack(th_l, format="csr")


def ply_arrays(model, games: list, worth: dict, workers: int):
    """Per ply of every game (plies 0..n): the number of units, the material reading (the first mover's side less the other's, by the table `worth`: kind word -> number), whether the position is open. The engine's position_table gives the
    kinds of the side to move and of the other side at each ply; a position with no side to move (the game over) takes the numbers of the ply before it."""
    names, raw = model.position_table([(None, g["moves"]) for g in games], workers)
    nk = len(names)
    w = np.array([worth.get(nm, 0) for nm in names], np.int64)
    flat = np.frombuffer(raw, dtype=np.int16)
    width = 2 + 2 * nk
    units, matw, opn, off = [], [], [], 0
    for g in games:
        n = len(g["moves"]) + 1
        t = flat[off:off + n * width].reshape(n, width).astype(np.int64)
        off += n * width
        u = t[:, 2:2 + nk].sum(axis=1) + t[:, 2 + nk:].sum(axis=1)
        m = (t[:, 2:2 + nk] - t[:, 2 + nk:]) @ w                 # the side to move's, less the other's
        sign = np.where(np.arange(n) % 2 == 0, 1, -1)             # the first mover moves at the even plies
        mw = m * sign
        o = t[:, 0] == 1
        for p in range(1, n):
            if not o[p]:
                u[p], mw[p] = u[p - 1], mw[p - 1]
        units.append(u)
        matw.append(mw)
        opn.append(o)
    return np.concatenate(units), np.concatenate(matw), np.concatenate(opn)


def build_table(model, games: list, keys: list, goal_kind, worth: dict, workers: int, log=print) -> Table:
    from catspace.incubator.analyst.discovery import symbols as SY
    counter = SY.Counter(model, [k["key"] for k in keys], goal_kind, max(SIZES), LEVELS, workers)
    t0 = time.perf_counter()
    wires = [(None, g["moves"]) for g in games]
    rows = [list(range(MIN_PLY, len(g["moves"]) + 1)) for g in games]
    US, TH = count_rows(counter, wires, rows)
    log(f"facts of depth 0 counted on {US.shape[0]} positions of {len(games)} games, {len(keys)} patterns, {time.perf_counter() - t0:.1f} s on {workers} threads")
    units, matw, opn = ply_arrays(model, games, worth, workers)
    ns = np.array([len(g["moves"]) for g in games], np.int64)
    row_base = np.concatenate([[0], np.cumsum(ns - MIN_PLY + 1)[:-1]])
    ply_base = np.concatenate([[0], np.cumsum(ns + 1)[:-1]])
    return Table(keys, [{"ord": g["ord"], "n": len(g["moves"]), "y": g["y"], "part": g["part"]} for g in games], row_base, ply_base, US, TH, units, matw, opn)


def facts_now(tab: Table, anc: Anchors) -> np.ndarray:
    return np.hstack([tab.US[anc.row].toarray(), tab.TH[anc.row].toarray()]).astype(np.uint8)


@dataclass
class Later:
    valid: np.ndarray           # [n] the position t + h exists in the record and the game goes on there
    Y: np.ndarray               # uint8 [n, 2K + 3]: the pattern facts for S then O at t + h, then the three facts of another kind
    C: np.ndarray               # uint8 [n, 2K + 3]: the copy column of each target (the same fact now; the same event over the last h plies)
    end: np.ndarray             # uint8 [n]: the record ends within h plies of the anchor


def later(tab: Table, anc: Anchors, h: int, now: "np.ndarray | None" = None) -> Later:
    n_g = np.array([tab.games[g]["n"] for g in anc.game])
    valid = (anc.ply + h <= n_g)
    pi = np.where(valid, anc.pidx + h, anc.pidx)
    valid &= tab.open[pi]
    rr = np.where(valid, anc.row + h, anc.row)
    us, th = tab.US[rr].toarray(), tab.TH[rr].toarray()
    s_hold, o_hold = (us, th) if h % 2 == 0 else (th, us)
    sgn = np.where(anc.ply % 2 == 0, 1, -1)
    m0, m1 = tab.matw[anc.pidx] * sgn, tab.matw[pi] * sgn
    mp = tab.matw[np.maximum(anc.pidx - h, tab.ply_base[anc.game])] * sgn
    u0, u1, up = tab.units[anc.pidx], tab.units[pi], tab.units[np.maximum(anc.pidx - h, tab.ply_base[anc.game])]
    sp = np.sign
    Y = np.hstack([s_hold, o_hold, (u1 < u0)[:, None], (m1 != m0)[:, None], (sp(m1) != sp(m0))[:, None]]).astype(np.uint8)
    X0 = now if now is not None else facts_now(tab, anc)
    C = np.hstack([X0, (u0 < up)[:, None], (m0 != mp)[:, None], (sp(m0) != sp(mp))[:, None]]).astype(np.uint8)
    return Later(valid, Y, C, ((n_g - anc.ply) <= h).astype(np.uint8))


def material_units(tab: Table, anc: Anchors):
    """(material ours less theirs, units) at the anchors: the readings of layer 3, the first by the given record."""
    sgn = np.where(anc.ply % 2 == 0, 1, -1)
    return tab.matw[anc.pidx] * sgn, tab.units[anc.pidx]


def result_of(tab: Table, anc: Anchors) -> np.ndarray:
    """The result for the side to move at the anchor: 0 win, 1 draw, 2 loss."""
    y = np.array([tab.games[g]["y"] for g in anc.game])
    return np.where(anc.ply % 2 == 0, y, 2 - y).astype(np.int64)


# ------------------------------------------------------------------------------------------------------------------------------ depths 1 and 2

def _legal(CE, variant: str, start, moves: list) -> "tuple[str, list]":
    st = CE.state(variant, start, list(moves))
    return st[0], (list(st[2]) if st[1] is not None and st[3] is None else [])


def depth1(counter, variant: str, anc_moves: list, workers: int, chunk: int = 150) -> np.ndarray:
    """uint8 [n, 4K]: for each anchor (its game's moves so far), per pattern: holds for S after some allowed move, after every allowed move, holds for O after some move, after every move. An anchor with no allowed move gets zeros."""
    import cs_engine as CE
    K = len(counter.keys)
    out = np.zeros((len(anc_moves), 4 * K), np.uint8)
    for c0 in range(0, len(anc_moves), chunk):
        wires, rows, seg = [], [], []
        for i in range(c0, min(c0 + chunk, len(anc_moves))):
            text, legal = _legal(CE, variant, None, anc_moves[i])
            seg.append((i, len(wires), len(legal)))
            for m in legal:
                wires.append((text, [m]))
                rows.append([1])
        if not wires:
            continue
        us, th = counter.count(wires, rows)
        us, th = (us.toarray() > 0).astype(np.uint8), (th.toarray() > 0).astype(np.uint8)       # the mover there is O: `them` is S's
        for i, a, k in seg:
            if k == 0:
                continue
            s_, o_ = th[a:a + k], us[a:a + k]
            out[i] = np.concatenate([s_.max(0), s_.min(0), o_.max(0), o_.min(0)])
    return out


def depth2(counter, variant: str, anc_moves: list, workers: int, chunk: int = 12) -> np.ndarray:
    """uint8 [n, K]: per pattern, S has a move m such that after every reply the pattern holds for S where S is to move again (a move that leaves no reply counts when the pattern holds for S there)."""
    import cs_engine as CE
    K = len(counter.keys)
    out = np.zeros((len(anc_moves), K), np.uint8)
    for c0 in range(0, len(anc_moves), chunk):
        wires, rows, plan = [], [], []
        for i in range(c0, min(c0 + chunk, len(anc_moves))):
            text, legal = _legal(CE, variant, None, anc_moves[i])
            per = []
            for m in legal:
                t2, replies = _legal(CE, variant, text, [m])
                if replies:
                    per.append((len(wires), len(replies), False))
                    for r in replies:
                        wires.append((text, [m, r]))
                        rows.append([2])
                else:
                    per.append((len(wires), 1, True))
                    wires.append((text, [m]))
                    rows.append([1])
            plan.append((i, per))
        if not wires:
            continue
        us, th = counter.count(wires, rows)
        us, th = (us.toarray() > 0).astype(np.uint8), (th.toarray() > 0).astype(np.uint8)
        for i, per in plan:
            held = np.zeros(K, np.uint8)
            for a, k, ended in per:
                held |= (th[a] if ended else us[a:a + k].min(0))     # the game over after m: S's pattern holds at that position (the other side is to move there); else it holds after every reply (S to move again)
            out[i] = held
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the counted predictors

def chance_tables(X: np.ndarray, Y: np.ndarray, valid: np.ndarray):
    """For every feature f and target j the counted chance of the target given the feature is on (p1) and off (p0), and the find log loss of that one-feature predictor: (p1 [F,T], p0 [F,T], loss [F,T]). Smoothed by PRIOR."""
    Xv, Yv = X[valid].astype(np.float32), Y[valid].astype(np.float32)
    n = len(Xv)
    n11 = Xv.T @ Yv
    nf = Xv.sum(0)[:, None]
    nt = Yv.sum(0)[None, :]
    p1 = (n11 + PRIOR) / (nf + 2 * PRIOR)
    p0 = ((nt - n11) + PRIOR) / ((n - nf) + 2 * PRIOR)
    ll = n11 * np.log(p1) + (nf - n11) * np.log(1 - p1) + (nt - n11) * np.log(p0) + ((n - nf) - (nt - n11)) * np.log(1 - p0)
    return p1, p0, -ll / max(n, 1)


def copy_chance(C: np.ndarray, Y: np.ndarray, valid: np.ndarray):
    """The chance of each target given its own copy column: (p1 [T], p0 [T]); a copy column that is never on gives p1 = PRIOR / (2 PRIOR) and p0 the base rate (never used)."""
    Cv, Yv = C[valid].astype(np.float32), Y[valid].astype(np.float32)
    n = len(Cv)
    n11 = (Cv * Yv).sum(0)
    nf, nt = Cv.sum(0), Yv.sum(0)
    return (n11 + PRIOR) / (nf + 2 * PRIOR), ((nt - n11) + PRIOR) / ((n - nf) + 2 * PRIOR)


def base_chance(Y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    Yv = Y[valid]
    return (Yv.sum(0) + PRIOR) / (len(Yv) + 2 * PRIOR)


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_game_sums(loss: np.ndarray, gid: np.ndarray, valid: np.ndarray, G: int):
    """(sum of loss by game [G, T], count of valid rows by game [G]) for the paired bootstrap."""
    v = valid.astype(np.float64)
    L = np.zeros((G, loss.shape[1]))
    np.add.at(L, gid, loss * v[:, None])
    N = np.bincount(gid, weights=v, minlength=G)
    return L, N


def boot_means(D: np.ndarray, N: np.ndarray, draws: int = 1000, seed: int = 7) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Per target the mean per row of D (a sum by game [G, T] of loss differences) over rows N [G], with a 90 pct band from games resampled: (mean, low, high), each [T]."""
    G = len(N)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (draws, G))
    est = np.stack([D[idx[i]].sum(0) / max(N[idx[i]].sum(), 1.0) for i in range(draws)])
    return D.sum(0) / max(N.sum(), 1.0), np.percentile(est, 5, axis=0), np.percentile(est, 95, axis=0)


def boot_pooled(D: np.ndarray, N: np.ndarray, draws: int = 1000, seed: int = 7) -> "tuple[float, float, float]":
    """The mean over targets of the per-target mean gain, with the band from games resampled (the same draws for every target)."""
    G = len(N)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (draws, G))
    est = np.array([float((D[idx[i]].sum(0) / max(N[idx[i]].sum(), 1.0)).mean()) for i in range(draws)])
    return float((D.sum(0) / max(N.sum(), 1.0)).mean()), float(np.percentile(est, 5)), float(np.percentile(est, 95))


# ------------------------------------------------------------------------------------------------------------------------------ the sparse fit

@dataclass
class Fit:
    W: np.ndarray               # [F + 1, T] the weights (the last row the intercept)
    lam_idx: np.ndarray         # per target the index of the chosen penalty in the grid
    grid: np.ndarray
    info: dict


def _torch():
    import torch
    torch.set_num_threads(threads())
    return torch


def _lipschitz(X1, torch, factor: float) -> float:
    v = torch.randn(X1.shape[1], generator=torch.Generator().manual_seed(0))
    for _ in range(30):
        v = X1.T @ (X1 @ v)
        v = v / (v.norm() + 1e-12)
    return float(factor * (X1 @ v).norm() ** 2 / X1.shape[0]) + 1e-9


def _fista(X1, grad_fn, W0, lam: float, pen, step: float, iters: int, tol: float, torch):
    """FISTA with the gradient restart on a mean loss + lam |W_pen|_1 (the intercept row is not penalised). `grad_fn(Z)` the gradient of the mean loss. Returns (W, iterations used)."""
    W, Z, t = W0.clone(), W0.clone(), 1.0
    for it in range(iters):
        Wn = Z - step * grad_fn(Z)
        Wn = torch.where(pen > 0, torch.sign(Wn) * torch.clamp(Wn.abs() - step * lam, min=0.0), Wn)
        if float((Wn - Z).abs().max()) / step < tol:
            return Wn, it + 1
        if float(((Z - Wn) * (Wn - W)).sum()) > 0:
            t = 1.0
        t2 = (1 + (1 + 4 * t * t) ** 0.5) / 2
        Z = Wn + ((t - 1) / t2) * (Wn - W)
        W, t = Wn, t2
    return W, iters


LAMBDAS = 6
ITERS = 300                      # FISTA iterations a penalty (a cap; the step stops earlier when the proximal mapping is below TOL): 80 left the fit short of its optimum on the short run (the gain over copy at one ply changed sign with 400)
TOL = 1e-4


def fit_sparse(X: np.ndarray, Y: np.ndarray, gid: np.ndarray, seed: int = 0) -> Fit:
    """THE SPARSE FIT of every binary target at once on dense features X [n, F] (0/1) and targets Y [n, T] (0/1), rows grouped by game `gid`: a logistic fit per target with an L1 penalty on the weights of the facts (not the intercept), mean log loss
    per target, the same penalty grid for all targets (a path of LAMBDAS from the smallest penalty that leaves every weight at zero down three decades, warm started). THE PENALTY IS CHOSEN INSIDE THE ROWS GIVEN (find): a third of the games are held out,
    the path is fitted on the rest, and per target the largest penalty whose held-out log loss is within one standard error (over the held-out games) of the best is kept; the final path is then fitted on all the rows given and each target takes its chosen
    penalty's weights. FISTA in torch, a standard framework."""
    torch = _torch()
    n, F = X.shape
    T = Y.shape[1]
    X1 = torch.from_numpy(np.hstack([X, np.ones((n, 1), np.uint8)]).astype(np.float32))
    Yt = torch.from_numpy(Y.astype(np.float32))
    pen = torch.ones(F + 1, T)
    pen[F] = 0.0
    games = np.unique(gid)
    rng = np.random.default_rng(seed)
    held_g = set(rng.permutation(games)[: max(1, len(games) // 3)].tolist())
    held = np.array([g in held_g for g in gid])
    p0 = Yt.mean(0).clamp(1e-4, 1 - 1e-4)
    W0 = torch.zeros(F + 1, T)
    W0[F] = torch.log(p0 / (1 - p0))
    lam_max = float(((X1[:, :F].T @ (Yt - p0)).abs() / n).max()) + 1e-12
    grid = np.array([lam_max * 10.0 ** (-3.0 * i / (LAMBDAS - 1)) for i in range(LAMBDAS)])

    def path(rows_mask) -> "tuple[list, int]":
        Xa, Ya = X1[torch.from_numpy(rows_mask)], Yt[torch.from_numpy(rows_mask)]
        step = 1.0 / _lipschitz(Xa, torch, 0.25)
        gfn = lambda Z: Xa.T @ (torch.sigmoid(Xa @ Z) - Ya) / Xa.shape[0]
        W, out, spent = W0.clone(), [], 0
        for lam in grid:
            W, used = _fista(Xa, gfn, W, float(lam), pen, step, ITERS, TOL, torch)
            spent += used
            out.append(W.clone())
        return out, spent

    Wtr, _s = path(~held)
    Xh, Yh = X1[torch.from_numpy(held)], Yt[torch.from_numpy(held)]
    gh = np.unique(gid[held], return_inverse=True)[1]
    Gh = int(gh.max()) + 1
    gh_t = torch.from_numpy(gh)
    nh = torch.bincount(gh_t, minlength=Gh).float()
    mean = np.zeros((LAMBDAS, T))
    se = np.zeros((LAMBDAS, T))
    for i, W in enumerate(Wtr):
        P = torch.sigmoid(Xh @ W).clamp(EPS, 1 - EPS)
        L = -(Yh * torch.log(P) + (1 - Yh) * torch.log(1 - P))
        S = torch.zeros(Gh, T).index_add_(0, gh_t, L)
        per_game = S / nh[:, None]
        mean[i] = (S.sum(0) / nh.sum()).numpy()
        se[i] = (per_game.std(0) / Gh ** 0.5).numpy()
    best = mean.argmin(0)
    cols = np.arange(T)
    ok = mean <= (mean[best, cols] + se[best, cols])[None, :]
    pick = ok.argmax(0)                                   # the first (largest) penalty within the band
    Wall, spent = path(np.ones(n, bool))
    Wst = torch.stack(Wall)                               # [L, F+1, T]
    W = Wst[torch.from_numpy(pick), :, torch.arange(T)].T.contiguous()
    return Fit(W.numpy(), pick, grid, {"iterations": spent, "n": n, "F": F, "T": T, "held_games": len(held_g)})


def predict(fit: Fit, X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    z = np.hstack([X.astype(np.float32), np.ones((n, 1), np.float32)]) @ fit.W
    return 1.0 / (1.0 + np.exp(-z))


def fit_result(X: np.ndarray, y: np.ndarray, gid: np.ndarray, pen_cols: np.ndarray, seed: int = 0) -> Fit:
    """The same for the three classes of the result (y in 0, 1, 2) on features X [n, F] (floats), `pen_cols` a 0/1 vector over the features (1: the L1 penalty applies). A small ridge on every weight. The penalty is chosen as in fit_sparse
    (a third of the games held out, the one-standard-error rule on the held-out log loss)."""
    torch = _torch()
    n, F = X.shape
    X1 = torch.from_numpy(np.hstack([X, np.ones((n, 1))]).astype(np.float32))
    Yt = torch.nn.functional.one_hot(torch.from_numpy(y), 3).float()
    pen = torch.zeros(F + 1, 3)
    pen[:F] = torch.from_numpy(pen_cols.astype(np.float32))[:, None]
    ridge = 1e-3
    games = np.unique(gid)
    rng = np.random.default_rng(seed)
    held_g = set(rng.permutation(games)[: max(1, len(games) // 3)].tolist())
    held = np.array([g in held_g for g in gid])
    prior = Yt.mean(0).clamp(1e-4, 1 - 1e-4)
    W0 = torch.zeros(F + 1, 3)
    W0[F] = torch.log(prior)

    def run(mask):
        Xa, Ya = X1[torch.from_numpy(mask)], Yt[torch.from_numpy(mask)]
        step = 1.0 / (_lipschitz(Xa, torch, 0.5) + ridge)
        gfn = lambda Z: Xa.T @ (torch.softmax(Xa @ Z, 1) - Ya) / Xa.shape[0] + ridge * Z
        lam_max = float(((Xa[:, :F].T @ (Ya - prior)).abs() / Xa.shape[0]).max()) + 1e-12
        grid = np.array([lam_max * 10.0 ** (-3.0 * i / (LAMBDAS - 1)) for i in range(LAMBDAS)])
        W, out = W0.clone(), []
        for lam in grid:
            W, _u = _fista(Xa, gfn, W, float(lam), pen, step, 200, TOL, torch)
            out.append(W.clone())
        return out, grid

    Wtr, grid = run(~held)
    Xh, Yh = X1[torch.from_numpy(held)], Yt[torch.from_numpy(held)]
    gh = np.unique(gid[held], return_inverse=True)[1]
    gh_t = torch.from_numpy(gh)
    Gh = int(gh.max()) + 1
    nh = torch.bincount(gh_t, minlength=Gh).float()
    mean, se = np.zeros(LAMBDAS), np.zeros(LAMBDAS)
    for i, W in enumerate(Wtr):
        L = -(Yh * torch.log_softmax(Xh @ W, 1)).sum(1)
        S = torch.zeros(Gh).index_add_(0, gh_t, L)
        mean[i] = float(S.sum() / nh.sum())
        se[i] = float((S / nh).std() / Gh ** 0.5)
    best = int(mean.argmin())
    pick = int(np.flatnonzero(mean <= mean[best] + se[best])[0])
    Wall, grid_all = run(np.ones(n, bool))
    return Fit(Wall[pick].numpy(), np.array([pick]), grid_all, {"n": n, "F": F, "nonzero": int((np.abs(Wall[pick].numpy()[:F]) > 0).any(1).sum()),
                                                                           "pattern_nonzero": int(((np.abs(Wall[pick].numpy()[:F]) > 0).any(1) & (pen_cols > 0)).sum())})


def predict_result(fit: Fit, X: np.ndarray) -> np.ndarray:
    z = np.hstack([X, np.ones((len(X), 1))]).astype(np.float32) @ fit.W
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------------------------------------------------------------------ the exact predictor, python side (part A)

def actors_of(pattern) -> list:
    """The unit variables of a pattern that act in some atom (the units whose answers its rows rest on), by variable number."""
    return sorted({a[1] for a in pattern.atoms})


def instances(match_binds, items: list, units: dict, pattern, kinds: list) -> "tuple[set, set]":
    """The instances of the pattern at a position, each the tuple of unit ids bound to its unit variables: (for the side to move, for the other side). `match_binds` is graph_layer2_match.match_binds."""
    a, b = match_binds(items, units, pattern, kinds)
    return {t for f in a for t in f}, {t for f in b for t in f}


def stand_counts(inst_now: "tuple[set, set]", inst_later: "tuple[set, set]", h: int, kept: set, actors: list, strip=lambda u: u) -> dict:
    """For one pattern at one anchor and one horizon h: the instances (for both sides) predicted to stand (every acting unit is among the units `kept`, written as `strip` turns a unit id), and those that stand (the same tuple is an instance
    at t + h for the same side; the side to move there is the other side when h is odd). -> counts {instances, predicted, stood, predicted_and_stood, wrong}, and the wrong tuples."""
    c = {"instances": 0, "predicted": 0, "stood": 0, "both": 0, "wrong": 0}
    wrong = []
    for side in (0, 1):
        later_side = side if h % 2 == 0 else 1 - side
        for tup in inst_now[side]:
            c["instances"] += 1
            pred = all(strip(tup[a]) in kept for a in actors)
            stood = tup in inst_later[later_side]
            c["predicted"] += pred
            c["stood"] += stood
            c["both"] += pred and stood
            if pred and not stood:
                c["wrong"] += 1
                wrong.append((side, tup))
    return c | {"wrong_tuples": wrong}
