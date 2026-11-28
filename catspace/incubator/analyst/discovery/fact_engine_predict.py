"""PLAN 79.61 PARTS B, C, D and the result (SYSTEM_SPEC 11 last block; 7 the future-prediction channel; 9 the score; ledger rows 61, 50): THE PREDICTOR FROM EXPERIENCE, THE MOVE NOT KNOWN. Game-free (see fact_engine_measure for the spec).
INTERFACE. predict(spec, root, say) -> None. Takes what the stages `sample` and `depths` wrote under `root`. FIND anchors fit, CONFIRM anchors are read once. The facts of now of a set are columns of 0/1; a column that does not vary on FIND, or is equal on FIND to
an earlier column, is dropped from the features AND from the later facts (the pattern facts that are the same fact in two words are one; the rule of symbols.drop_duplicates, plan 78.81, in its exact form). For each horizon h in 1, 2, 4, 8 and each set of facts of now
(depth 0; depth 0 and 1; and on a sample depth 0, 1 and 2), for each later fact: the BASE RATE, COPY (the counted chance given the same fact now; for a fact of another kind, given the same event over the last h plies), ONE FACT of now (the single fact whose counted chance
has the least log loss on FIND), and the SPARSE FIT (fact_engine.fit_sparse). Every loss is the mean log loss on CONFIRM; every gain is a difference of such means with a 90 pct band from games resampled. The RESULT (win, draw, loss for the side to move) by the material
reading alone, with the number of units, with the facts of depth 0, depth 1 (and depth 2 on the sample), each beside the base rate. PART D reads the fits: how many facts of now carry each later fact, the twenty that carry most, the positions where few facts carry it.
Called by scripts/facts_engine_print.py `predict`."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from catspace.incubator.analyst.discovery import fact_engine as FE
from catspace.incubator.analyst.discovery import fact_engine_measure as FM
from catspace.incubator.analyst.discovery import graph_layer1 as GL
from catspace.incubator.analyst.discovery import symbols_measure as SM

NSPEC = len(FE.SPECIAL)
TOPN = 10                       # the number of facts of a position kept when asking whether few facts give the whole prediction


def dedupe(X: np.ndarray) -> np.ndarray:
    """The indices of the columns that vary on the rows given and are the first of their kind (a column equal to an earlier one is dropped)."""
    seen, keep = {}, []
    n = len(X)
    for j in range(X.shape[1]):
        c = np.ascontiguousarray(X[:, j])
        s = int(c.sum())
        if s == 0 or s == n:
            continue
        b = c.tobytes()
        if b in seen:
            continue
        seen[b] = j
        keep.append(j)
    return np.array(keep, np.int64)


@dataclass
class Ctx:
    tab: FE.Table
    anc: FE.Anchors
    kinds: list
    K: int
    fp: np.ndarray
    af: FE.Anchors
    ac: FE.Anchors
    gid_f: np.ndarray
    gid_c: np.ndarray
    G_c: int
    keep0: np.ndarray           # the depth-0 columns kept (in the 2K space: S facts then O facts)
    keep1: np.ndarray           # the depth-1 columns kept (in the 4K space)
    X0f: np.ndarray
    X0c: np.ndarray
    X1f: np.ndarray
    X1c: np.ndarray


def fact_words(ctx: Ctx, j: int) -> str:
    """A pattern fact by its index among the kept pattern facts."""
    return FM.words(ctx.tab.keys, int(ctx.keep0[j]), ctx.K, ctx.kinds)


def depth1_words(ctx: Ctx, j: int) -> str:
    c = int(ctx.keep1[j])
    kind = ("holds after some allowed move for the side to move", "holds after every allowed move for the side to move", "holds after some allowed move for the other side", "holds after every allowed move for the other side")[c // ctx.K]
    k = ctx.tab.keys[c % ctx.K]
    from catspace.incubator.analyst.discovery import graph_layer2 as L2
    return f"{L2.plain_words(L2.decode(bytes.fromhex(k['bytes'])), ctx.kinds)} [{kind}]"


def prepare(spec: dict, root: Path, say) -> Ctx:
    tab = FM.load_table(root)
    anc = FM.anchors_of(root)
    kinds = FM.kinds_of(GL.model(spec["game"], spec["variant"]))
    K = tab.K
    fp = FM.parts_of(tab, anc)
    af, ac = anc.take(fp), anc.take(~fp)
    gid_f = np.unique(af.game, return_inverse=True)[1]
    gid_c = np.unique(ac.game, return_inverse=True)[1]
    F1 = np.load(root / "depth1.npy")
    X0f, X0c = FE.facts_now(tab, af), FE.facts_now(tab, ac)
    keep0 = dedupe(X0f)
    X1f, X1c = F1[fp], F1[~fp]
    keep1 = dedupe(X1f)
    say(f"PREDICT: FIND {len(af)} anchors in {len(np.unique(af.game))} games, CONFIRM {len(ac)} anchors in {int(gid_c.max()) + 1} games; the {K} patterns for the side to move and for the other make {2 * K} pattern facts of now, of which {len(keep0)} vary on FIND and are not the same fact "
        f"as an earlier one (kept: these are also the later pattern facts predicted); depth 1 adds {4 * K} columns, {len(keep1)} kept; later facts at {list(FE.HORIZONS)} plies: the {len(keep0)} pattern facts, {', '.join(FE.SPECIAL)}, and END; every line carries the base rate and the copy beside it")
    return Ctx(tab, anc, kinds, K, fp, af, ac, gid_f, gid_c, int(gid_c.max()) + 1, keep0, keep1, X0f[:, keep0], X0c[:, keep0], X1f[:, keep1], X1c[:, keep1])


def later_kept(tab: FE.Table, anc: FE.Anchors, h: int, X0_full: np.ndarray, keep0: np.ndarray, K: int) -> FE.Later:
    l = FE.later(tab, anc, h, X0_full)
    cols = np.concatenate([keep0, 2 * K + np.arange(NSPEC)])
    return FE.Later(l.valid, l.Y[:, cols], l.C[:, cols], l.end)


def one_horizon(Xf: np.ndarray, Xc: np.ndarray, lf, lc, gid_f: np.ndarray, gid_c: np.ndarray, G: int) -> dict:
    """All the predictors of the later facts at one horizon for one set of facts of now: counted (base, copy, one fact) and the sparse fit on find; their losses on confirm as sums by game [G, T], and the same split by whether the copy column is on."""
    T = lf.Y.shape[1]
    vf, vc = lf.valid, lc.valid
    base = FE.base_chance(lf.Y, vf)
    c1, c0 = FE.copy_chance(lf.C, lf.Y, vf)
    p1, p0, ll = FE.chance_tables(Xf, lf.Y, vf)
    best = ll.argmin(0)
    cols = np.arange(T)
    Yc = lc.Y[vc].astype(np.float32)
    n = len(Yc)
    fc = Xc[vc]
    pb = np.broadcast_to(base, Yc.shape)
    on = lc.C[vc] > 0
    pc = np.where(on, c1[None, :], c0[None, :])
    ps = np.where(fc[:, best] > 0, p1[best, cols][None, :], p0[best, cols][None, :])
    fit = FE.fit_sparse(Xf[vf], lf.Y[vf], gid_f[vf])
    pf = FE.predict(fit, fc)
    gv = gid_c[vc]
    out = {"fit": fit, "base": base, "copy1": c1, "copy0": c0, "best": best, "n": n, "L": {}}
    for name, p in (("base", pb), ("copy", pc), ("one", ps), ("sparse", pf)):
        out["L"][name], out["N"] = FE.per_game_sums(FE.logloss(p, Yc), gv, np.ones(n, bool), G)
    for tag, m in (("on", on), ("off", ~on)):
        for name, p in (("base", pb), ("copy", pc), ("sparse", pf)):
            Ls = np.zeros((G, T))
            np.add.at(Ls, gv, FE.logloss(p, Yc) * m)
            out[f"{name}_{tag}"] = Ls
        Nm = np.zeros((G, T))
        np.add.at(Nm, gv, m.astype(np.float64))
        out[f"N_{tag}"] = Nm
    return out


def end_horizon(Xf, Xc, lf, lc, gid_f, gid_c, G) -> dict:
    """END, one target on all the anchors (its copy is its base rate)."""
    class E:
        pass
    a, b = E(), E()
    a.Y, a.C, a.valid = lf.end[:, None], np.zeros((len(lf.end), 1), np.uint8), np.ones(len(lf.end), bool)
    b.Y, b.C, b.valid = lc.end[:, None], np.zeros((len(lc.end), 1), np.uint8), np.ones(len(lc.end), bool)
    return one_horizon(Xf, Xc, a, b, gid_f, gid_c, G)


def band(D: np.ndarray, N: np.ndarray, cols) -> str:
    m, lo, hi = FE.boot_pooled(D[:, cols], N)
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def mean_loss(L: np.ndarray, N: np.ndarray, cols) -> float:
    return float(L[:, cols].sum(0).mean() / N.sum())


def predict(spec: dict, root: Path, say) -> None:
    t_all = time.perf_counter()
    ctx = prepare(spec, root, say)
    tab, K = ctx.tab, ctx.K
    X0f_full, X0c_full = FE.facts_now(tab, ctx.af), FE.facts_now(tab, ctx.ac)
    res: dict = {}
    sets = {"d0": (ctx.X0f, ctx.X0c), "d01": (np.hstack([ctx.X0f, ctx.X1f]), np.hstack([ctx.X0c, ctx.X1c]))}
    for name, (Xf, Xc) in sets.items():
        for h in FE.HORIZONS:
            t0 = time.perf_counter()
            lf, lc = later_kept(tab, ctx.af, h, X0f_full, ctx.keep0, K), later_kept(tab, ctx.ac, h, X0c_full, ctx.keep0, K)
            r = one_horizon(Xf, Xc, lf, lc, ctx.gid_f, ctx.gid_c, ctx.G_c)
            re = end_horizon(Xf, Xc, lf, lc, ctx.gid_f, ctx.gid_c, ctx.G_c)
            res[(name, h)] = (r, re, lf, lc)
            say(f"fit {name} h={h}: {r['fit'].info['n']} FIND rows with the later position in the record, {r['fit'].info['F']} facts of now, {r['fit'].info['T']} later facts, {r['fit'].info['iterations']} iterations, {time.perf_counter() - t0:.0f} s")
    np.savez_compressed(root / "fits_d0.npz", **{f"W{h}": res[("d0", h)][0]["fit"].W for h in FE.HORIZONS}, **{f"lam{h}": res[("d0", h)][0]["fit"].lam_idx for h in FE.HORIZONS}, keep0=ctx.keep0)
    part_b(ctx, res, say)
    part_d(ctx, res, say)
    part_c(spec, ctx, res, root, say)
    result(ctx, root, say)
    say(f"total wall of the stage {time.perf_counter() - t_all:.0f} s")


def part_b(ctx: Ctx, res: dict, say) -> None:
    npat = len(ctx.keep0)
    pat, sp = np.arange(npat), npat + np.arange(NSPEC)
    for h in FE.HORIZONS:
        r, re, lf, lc = res[("d0", h)]
        L, N = r["L"], r["N"]
        say(f"B h={h} ({r['n']} CONFIRM rows with the later position in the record; copy = the counted chance given the same fact now): mean log loss over the {npat} pattern facts: base rate {mean_loss(L['base'], N, pat):.4f}, copy {mean_loss(L['copy'], N, pat):.4f}, "
            f"one fact of now {mean_loss(L['one'], N, pat):.4f}, sparse fit {mean_loss(L['sparse'], N, pat):.4f}")
        for ref, lab in (("base", "base rate"), ("copy", "copy"), ("one", "one fact")):
            say(f"B h={h} GAIN of the sparse fit over {lab}, pattern facts, mean over facts [90 pct band by games]: " + band(L[ref] - L["sparse"], N, pat))
        say(f"B h={h} GAIN of copy over the base rate: " + band(L["base"] - L["copy"], N, pat) + "; of one fact over copy: " + band(L["copy"] - L["one"], N, pat))
        for tag, lab in (("on", "it holds now (it may cease)"), ("off", "it does not hold now (it may come to hold)")):
            Nt = r[f"N_{tag}"]
            den = max(1.0, float(Nt[:, pat].sum(0).mean()))
            say(f"B h={h} when {lab}: share of rows {Nt[:, pat].sum() / (N.sum() * npat):.3f}; mean log loss base {r[f'base_{tag}'][:, pat].sum(0).mean() / den:.4f}, copy {r[f'copy_{tag}'][:, pat].sum(0).mean() / den:.4f}, sparse {r[f'sparse_{tag}'][:, pat].sum(0).mean() / den:.4f}")
        m, lo, hi = FE.boot_means(L["copy"] - L["sparse"], N)
        mb, lb, hb = FE.boot_means(L["base"] - L["sparse"], N)
        say(f"B h={h} later pattern facts whose band of gain over copy is above zero: {int((lo[pat] > 0).sum())} of {npat}; whose band is below zero (copy is better): {int((hi[pat] < 0).sum())}; whose band over the base rate is above zero: {int((lb[pat] > 0).sum())}; "
            f"facts whose sparse fit has no weight at all (it is the base rate): {int((np.abs(r['fit'].W[:-1, pat]).sum(0) == 0).sum())}")
        for j in np.argsort(-m[pat])[:5]:
            say(f"B h={h} beats copy most: {fact_words(ctx, int(j))} holds later: base rate {r['base'][j]:.3f}, copy chance {r['copy1'][j]:.3f} if it holds now else {r['copy0'][j]:.3f}; gain over copy {m[j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}], over base {mb[j]:+.4f}")
        for j in np.argsort(m[pat])[:3]:
            say(f"B h={h} copy beats the fit most: {fact_words(ctx, int(j))}: base rate {r['base'][j]:.3f}; gain over copy {m[j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}]")
        for si, j in enumerate(sp):
            say(f"B h={h} {FE.SPECIAL[si]}: base rate {r['base'][j]:.3f}; log loss base {L['base'][:, j].sum() / N.sum():.4f}, copy (the same event over the last {h} plies) {L['copy'][:, j].sum() / N.sum():.4f}, one fact {L['one'][:, j].sum() / N.sum():.4f}, "
                f"sparse {L['sparse'][:, j].sum() / N.sum():.4f}; gain over base {mb[j]:+.4f} [{lb[j]:+.4f}, {hb[j]:+.4f}], over copy {m[j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}]")
        Le, Ne = re["L"], re["N"]
        mbe, lbe, hbe = FE.boot_means(Le["base"] - Le["sparse"], Ne)
        say(f"B h={h} END (the record ends within {h} plies): base rate {re['base'][0]:.4f}; log loss base {Le['base'].sum() / Ne.sum():.4f}, sparse {Le['sparse'].sum() / Ne.sum():.4f}; gain over base {mbe[0]:+.4f} [{lbe[0]:+.4f}, {hbe[0]:+.4f}]")


def part_d(ctx: Ctx, res: dict, say) -> None:
    """PART D: which facts carry the prediction."""
    npat = len(ctx.keep0)
    pat = np.arange(npat)
    tot_abs, cnt = np.zeros(npat), np.zeros(npat)
    for h in FE.HORIZONS:
        r = res[("d0", h)][0]
        W = r["fit"].W[:npat, :]
        nz = np.abs(W) > 0
        per_t = nz[:, pat].sum(0)
        say(f"D h={h}: facts of now with a weight in the fit of a later pattern fact: per later fact mean {per_t.mean():.1f}, median {np.median(per_t):.0f}, 90th percentile {np.percentile(per_t, 90):.0f}, maximum {per_t.max()} (of {npat} facts of now); later facts carried by no fact of now {int((per_t == 0).sum())}")
        tot_abs += np.abs(W[:, pat]).sum(1)
        cnt += nz[:, pat].sum(1)
        X = ctx.X0c
        active_each = X.astype(np.float32) @ nz[:, pat].astype(np.float32)                 # [n, T]: the facts that hold and carry this later fact
        carry = nz.any(1)
        union = (X * carry[None, :]).sum(1)
        say(f"D h={h}: for a position and a later pattern fact, the facts of now that hold and carry it: median {np.median(active_each):.0f}, 10th percentile {np.percentile(active_each, 10):.0f}; share of (position, later fact) pairs carried by fewer than ten facts {100 * (active_each < 10).mean():.1f} pct; "
            f"positions where fewer than ten facts carry ANY later fact {100 * (union < 10).mean():.1f} pct (median {np.median(union):.0f} facts)")
        # the top ten facts of each position (by the weight they carry over all the later facts) against the whole prediction
        w_abs = np.abs(W[:, pat]).sum(1)
        contrib = X * w_abs[None, :]
        order = np.argsort(-contrib, axis=1)[:, :TOPN]
        mask = np.zeros_like(X)
        np.put_along_axis(mask, order, 1, axis=1)
        mask *= X
        P_full = FE.predict(r["fit"], X)
        P_top = FE.predict(r["fit"], mask)
        err = np.abs(P_full - P_top)[:, pat].mean(1)
        miss_full = np.abs(P_full - (res[("d0", h)][3].Y.astype(np.float32)))[:, pat].mean(1)
        v = res[("d0", h)][3].valid
        say(f"D h={h}: keeping only the {TOPN} facts of a position that carry most (of those that hold) changes the predicted chances of the later pattern facts by, on average over the facts, a median of {np.median(err):.4f} over positions (90th percentile {np.percentile(err, 90):.4f}); "
            f"for scale the full prediction's mean absolute error against what happened is {miss_full[v].mean():.4f}")
    for rank, f in enumerate(np.argsort(-tot_abs)[:20], 1):
        say(f"D TWENTY MOST CARRYING {rank}: {fact_words(ctx, int(f))}; total absolute weight {tot_abs[f]:.2f} over the later facts and the four horizons, a weight in {int(cnt[f])} of {npat * len(FE.HORIZONS)} fits")


def part_c(spec: dict, ctx: Ctx, res: dict, root: Path, say) -> None:
    """PART C: the same predictions with depth 0 only, then depths 0 and 1, and on the sample depth 0, 1 and 2."""
    npat = len(ctx.keep0)
    pat, sp = np.arange(npat), npat + np.arange(NSPEC)
    c0, c1 = json.loads((root / "cost0.json").read_text()), json.loads((root / "cost1.json").read_text())
    z2 = np.load(root / "depth2.npz")
    cost2 = 1000 * float(z2["wall"]) * int(z2["workers"]) / len(z2["index"])
    for h in FE.HORIZONS:
        a, b = res[("d0", h)][0], res[("d01", h)][0]
        N = a["N"]
        say(f"C h={h} depth 0: mean log loss over the pattern facts {mean_loss(a['L']['sparse'], N, pat):.4f}; gain over base {band(a['L']['base'] - a['L']['sparse'], N, pat)}, over copy {band(a['L']['copy'] - a['L']['sparse'], N, pat)}")
        say(f"C h={h} depth 0 and 1: mean log loss {mean_loss(b['L']['sparse'], N, pat):.4f}; gain over base {band(b['L']['base'] - b['L']['sparse'], N, pat)}, over copy {band(b['L']['copy'] - b['L']['sparse'], N, pat)}; "
            f"GAIN OF DEPTH 1 OVER DEPTH 0: pattern facts {band(a['L']['sparse'] - b['L']['sparse'], N, pat)}, the three facts of another kind {band(a['L']['sparse'] - b['L']['sparse'], N, sp)}")
    say(f"C COST of a position, in thread time: depth 0 {1000 * c0['wall'] * c0['workers'] / c0['n']:.1f} ms; depth 1 {1000 * c1['wall'] * c1['workers'] / c1['n']:.0f} ms; depth 2 {cost2:.0f} ms")
    idx = z2["index"]
    fps = ctx.fp[idx]
    F2 = z2["F2"]
    keep2 = np.array([k for k in ctx.keep0 if k < ctx.K], np.int64)
    af2, ac2 = ctx.anc.take(idx[fps]), ctx.anc.take(idx[~fps])
    gf2 = np.unique(af2.game, return_inverse=True)[1]
    gc2 = np.unique(ac2.game, return_inverse=True)[1]
    Gc2 = int(gc2.max()) + 1
    F1 = np.load(root / "depth1.npy")
    X0f2, X0c2 = FE.facts_now(ctx.tab, af2), FE.facts_now(ctx.tab, ac2)
    A0f, A0c = X0f2[:, ctx.keep0], X0c2[:, ctx.keep0]
    A1f, A1c = F1[idx[fps]][:, ctx.keep1], F1[idx[~fps]][:, ctx.keep1]
    A2f, A2c = F2[fps][:, keep2], F2[~fps][:, keep2]
    sets = {"d0": (A0f, A0c), "d01": (np.hstack([A0f, A1f]), np.hstack([A0c, A1c])), "d012": (np.hstack([A0f, A1f, A2f]), np.hstack([A0c, A1c, A2c]))}
    say(f"C SAMPLE for depth 2: FIND {len(af2)} anchors, CONFIRM {len(ac2)} anchors (the same anchors for the three depths; the fits are made again on this sample, {len(keep2)} depth-2 columns kept)")
    for h in FE.HORIZONS:
        lf, lc = later_kept(ctx.tab, af2, h, X0f2, ctx.keep0, ctx.K), later_kept(ctx.tab, ac2, h, X0c2, ctx.keep0, ctx.K)
        r = {nm: one_horizon(Xf, Xc, lf, lc, gf2, gc2, Gc2) for nm, (Xf, Xc) in sets.items()}
        N = r["d0"]["N"]
        for nm, prev in (("d0", None), ("d01", "d0"), ("d012", "d01")):
            L = r[nm]["L"]
            extra = "" if prev is None else f"; gain over the depth before: pattern facts {band(r[prev]['L']['sparse'] - L['sparse'], N, pat)}, other kinds {band(r[prev]['L']['sparse'] - L['sparse'], N, sp)}"
            say(f"C h={h} SAMPLE {nm}: mean log loss over the pattern facts, base {mean_loss(L['base'], N, pat):.4f}, copy {mean_loss(L['copy'], N, pat):.4f}, sparse {mean_loss(L['sparse'], N, pat):.4f}; "
                f"gain over base {band(L['base'] - L['sparse'], N, pat)}, over copy {band(L['copy'] - L['sparse'], N, pat)}{extra}")


def result(ctx: Ctx, root: Path, say) -> None:
    """The result (win, draw, loss for the side to move): the material reading alone, with the number of units, with the facts of depth 0, depth 1, each beside the base rate; then the same on the sample with depth 2."""
    tab = ctx.tab
    mf, uf = FE.material_units(tab, ctx.af)
    mc, uc = FE.material_units(tab, ctx.ac)
    yf, yc = FE.result_of(tab, ctx.af), FE.result_of(tab, ctx.ac)

    def mat(m):
        mm = np.clip(m, -9, 9)
        edges = [-5, -3, -1, 1, 3, 5]
        return np.hstack([(mm / 9.0)[:, None], np.stack([(np.digitize(mm, edges) == i) for i in range(len(edges) + 1)], 1).astype(np.float32)])

    def un(u):
        return np.hstack([(u / 32.0)[:, None], np.stack([((u >= lo) & (u <= hi)) for lo, hi in FM.BINS], 1).astype(np.float32)])

    def run(label, Xf, Xc, pen, yf, yc, gf, gc, prior_loss, prev):
        fit = FE.fit_result(Xf, yf, gf, pen)
        p = FE.predict_result(fit, Xc)
        loss = -np.log(np.clip(p[np.arange(len(yc)), yc], FE.EPS, 1))
        m, lo, hi = SM.paired(prior_loss, loss, gc, FM.SEED)
        m2, lo2, hi2 = SM.paired(prev, loss, gc, FM.SEED)
        say(f"RESULT {label}: mean log loss {loss.mean():.4f}; gain over the base rate {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; over the model before it {m2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]; pattern facts with a weight {fit.info['pattern_nonzero']}")
        return loss

    # one chain: material; + units; + depth 0; + depth 1
    Mf, Mc = mat(mf), mat(mc)
    Uf, Uc = un(uf), un(uc)
    prior = np.bincount(yf, minlength=3) / len(yf)
    base_loss = -np.log(np.clip(prior[yc], FE.EPS, 1))
    say(f"RESULT: win, draw, loss for the side to move; FIND rate {prior[0]:.3f}, {prior[1]:.3f}, {prior[2]:.3f}; CONFIRM {np.mean(yc == 0):.3f}, {np.mean(yc == 1):.3f}, {np.mean(yc == 2):.3f}; {len(yc)} CONFIRM anchors; mean log loss of the base rate {base_loss.mean():.4f}")
    base_f, base_c = np.hstack([Mf, Uf]), np.hstack([Mc, Uc])
    prev = base_loss
    steps = [("material", Mf, Mc, np.zeros(Mf.shape[1])), ("material and units", base_f, base_c, np.zeros(base_f.shape[1])),
             ("material, units, depth 0", np.hstack([base_f, ctx.X0f]), np.hstack([base_c, ctx.X0c]), np.concatenate([np.zeros(base_f.shape[1]), np.ones(ctx.X0f.shape[1])])),
             ("material, units, depth 0 and 1", np.hstack([base_f, ctx.X0f, ctx.X1f]), np.hstack([base_c, ctx.X0c, ctx.X1c]), np.concatenate([np.zeros(base_f.shape[1]), np.ones(ctx.X0f.shape[1] + ctx.X1f.shape[1])]))]
    for lab, Xf, Xc, pen in steps:
        prev = run(lab, Xf.astype(np.float32), Xc.astype(np.float32), pen, yf, yc, ctx.gid_f, ctx.gid_c, base_loss, prev)
    # the sample with depth 2 (the same chain on the sample's anchors, then depth 2 added)
    z2 = np.load(root / "depth2.npz")
    idx = z2["index"]
    fps = ctx.fp[idx]
    keep2 = np.array([k for k in ctx.keep0 if k < ctx.K], np.int64)
    F1 = np.load(root / "depth1.npy")
    af2, ac2 = ctx.anc.take(idx[fps]), ctx.anc.take(idx[~fps])
    gf2, gc2 = np.unique(af2.game, return_inverse=True)[1], np.unique(ac2.game, return_inverse=True)[1]
    yf2, yc2 = FE.result_of(tab, af2), FE.result_of(tab, ac2)
    m2f, u2f = FE.material_units(tab, af2)
    m2c, u2c = FE.material_units(tab, ac2)
    Bf, Bc = np.hstack([mat(m2f), un(u2f)]), np.hstack([mat(m2c), un(u2c)])
    A0f, A0c = FE.facts_now(tab, af2)[:, ctx.keep0], FE.facts_now(tab, ac2)[:, ctx.keep0]
    A1f, A1c = F1[idx[fps]][:, ctx.keep1], F1[idx[~fps]][:, ctx.keep1]
    A2f, A2c = z2["F2"][fps][:, keep2], z2["F2"][~fps][:, keep2]
    pr2 = np.bincount(yf2, minlength=3) / len(yf2)
    bl2 = -np.log(np.clip(pr2[yc2], FE.EPS, 1))
    say(f"RESULT SAMPLE (the anchors of the depth-2 sample): FIND {len(yf2)}, CONFIRM {len(yc2)} anchors; mean log loss of the base rate {bl2.mean():.4f}")
    prev = bl2
    zero = np.zeros(Bf.shape[1])
    for lab, Xf, Xc, pen in (("material and units", Bf, Bc, zero), ("material, units, depth 0", np.hstack([Bf, A0f]), np.hstack([Bc, A0c]), np.concatenate([zero, np.ones(A0f.shape[1])])),
                             ("material, units, depth 0 and 1", np.hstack([Bf, A0f, A1f]), np.hstack([Bc, A0c, A1c]), np.concatenate([zero, np.ones(A0f.shape[1] + A1f.shape[1])])),
                             ("material, units, depth 0, 1 and 2", np.hstack([Bf, A0f, A1f, A2f]), np.hstack([Bc, A0c, A1c, A2c]), np.concatenate([zero, np.ones(A0f.shape[1] + A1f.shape[1] + A2f.shape[1])]))):
        prev = run("SAMPLE " + lab, Xf.astype(np.float32), Xc.astype(np.float32), pen, yf2, yc2, gf2, gc2, bl2, prev)
