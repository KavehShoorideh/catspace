"""PLAN 79.63 (SYSTEM_SPEC 11 block "Frames and facts are one object", item (v); ledger rows 62, 61): THE STAGES of the graph network's measurement against the counted table of 79.61. Sleep only, no player; nothing here is wired into any decision; every output goes under
artifacts/experiments/facts_79_63/<tag>/ (never staged). Game-free: the game is handed in as a SPEC by scripts/facts_nn_print.py (the same spec as scripts/facts_engine_print.py).
The task is 79.61's, line for line: the same games, the same split by game (FIND / CONFIRM), the same anchors, later facts and result, the base rate, the copy and the sparse fit; the network is trained on FIND (less a share of the FIND games held out, which chooses the stopping epoch, never CONFIRM) and read once on CONFIRM, the same rows and the same targets as the sparse fit; every gain is a difference of mean log losses with a 90 pct band from games resampled (fact_engine.boot_pooled, the paired bootstrap).

INTERFACE (what each stage takes and writes; who calls it). Each stage prints OBS lines (also to obs.txt).
  depth1(spec, root, say)                 79.61's `depths` without depth 2: depth 1 for every anchor and its cost. Reads table.npz and anchors.npz (written by `facts_engine_print.py sample`), writes depth1.npy and cost1.json.
  baseline(spec, root, say, kept)         79.61's counted predictors and sparse fit, depth 0 and depth 0 and 1, regenerated (fact_engine_predict.one_horizon), and the result's chain; prints the lines beside the kept OBS lines of 79.61 (`kept` a file); writes base63.npz.
  graphs(spec, root, say)                 the graph of every anchor (fact_net.build_graphs) -> graphs.npz.   claims(spec, root, say, n_games)   the instances of frames (79.62's harness) at the anchors of a sample -> claims.jsonl.
  net(spec, root, say, name, ...)         train the network on FIND under input `name` (direct | patterns | claims), read the held-out FIND games for the epoch, predict CONFIRM -> net_<name>.npz and the cost.
  compare(spec, root, say)                PARTS A, B, C, D: the lines of every horizon and the result beside base rate, copy, the sparse fit; the split by miss group; the cost.
Called by scripts/facts_nn_print.py and tests/test_plan79_63.py.
"""
from __future__ import annotations

from catspace.incubator.analyst.discovery import tiebreak_measure as TM          # first: it sets one thread a process before numpy is loaded

import json
import os
import time
from pathlib import Path

import numpy as np

from catspace.incubator.analyst.discovery import fact_engine as FE
from catspace.incubator.analyst.discovery import fact_engine_measure as FM
from catspace.incubator.analyst.discovery import fact_engine_misses as FX
from catspace.incubator.analyst.discovery import fact_engine_predict as FP
from catspace.incubator.analyst.discovery import fact_net as FN
from catspace.incubator.analyst.discovery import graph_layer1 as GL
from catspace.incubator.analyst.discovery import graph_layer2_measure as G2M
from catspace.incubator.analyst.discovery import symbols_measure as SM
from catspace.io import paths

OUT = ("facts_79_63",)
SEED = 7963
HELD_SHARE = 0.15                 # the share of the FIND games held out to choose the stopping epoch (a stated choice, not tuned)
INPUTS = ("direct", "patterns", "claims")


def out_root(tag: str) -> Path:
    p = Path(paths.experiment(*OUT, tag))
    p.mkdir(parents=True, exist_ok=True)
    return p


class Say:
    def __init__(self, root: Path, stage: str):
        self.root, self.stage = root, stage

    def __call__(self, msg: str) -> None:
        line = f"OBS facts63 {self.stage}: {msg}"
        print(line, flush=True)
        with open(self.root / "obs.txt", "a") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------------------------------------------------------------------ depth 1 only

def depth1(spec: dict, root: Path, say) -> None:
    from catspace.incubator.analyst.discovery import symbols as SY
    workers = FE.threads()
    tab = FM.load_table(root)
    games = FM.load_games(root)
    anc = FM.anchors_of(root)
    model = GL.model(spec["game"], spec["variant"])
    goal = G2M.goal_kind_of(spec["variant"])
    counter = SY.Counter(model, [k["key"] for k in tab.keys], goal, max(FE.SIZES), FE.LEVELS, workers)
    mv = FM.moves_of(tab.games, games, anc)
    if not (root / "depth1.npy").exists():
        t0 = time.perf_counter()
        np.save(root / "depth1.npy", FE.depth1(counter, spec["variant"], mv, workers))
        (root / "cost1.json").write_text(json.dumps({"wall": time.perf_counter() - t0, "n": len(mv), "workers": workers}))
    c = json.loads((root / "cost1.json").read_text())
    c0 = json.loads((root / "cost0.json").read_text())
    say(f"DEPTH 1 cost: {c['n']} anchors in {c['wall']:.1f} s wall on {c['workers']} threads = {1000 * c['wall'] / c['n']:.1f} ms wall a position and about {1000 * c['wall'] * c['workers'] / c['n']:.0f} ms of thread time a position (every allowed move, one count each)")
    say(f"DEPTH 0 cost: {c0['n']} positions counted in {c0['wall']:.1f} s wall on {c0['workers']} threads = {1000 * c0['wall'] / c0['n']:.2f} ms wall a position and about {1000 * c0['wall'] * c0['workers'] / c0['n']:.1f} ms of thread time a position (one count of the patterns, no move made)")


# ------------------------------------------------------------------------------------------------------------------------------ the baseline, regenerated

def mat_feats(m: np.ndarray) -> np.ndarray:
    mm = np.clip(m, -9, 9)
    edges = [-5, -3, -1, 1, 3, 5]
    return np.hstack([(mm / 9.0)[:, None], np.stack([(np.digitize(mm, edges) == i) for i in range(len(edges) + 1)], 1).astype(np.float32)])


def unit_feats(u: np.ndarray) -> np.ndarray:
    return np.hstack([(u / 32.0)[:, None], np.stack([((u >= lo) & (u <= hi)) for lo, hi in FM.BINS], 1).astype(np.float32)])


def result_chain(ctx: FP.Ctx) -> dict:
    """79.61's chain for the result (fact_engine_predict.result): the base rate, material, material and units, with depth 0, with depth 0 and 1; the CONFIRM log loss of each anchor. Fitted on FIND, read on CONFIRM."""
    tab = ctx.tab
    mf, uf = FE.material_units(tab, ctx.af)
    mc, uc = FE.material_units(tab, ctx.ac)
    yf, yc = FE.result_of(tab, ctx.af), FE.result_of(tab, ctx.ac)
    Mf, Mc, Uf, Uc = mat_feats(mf), mat_feats(mc), unit_feats(uf), unit_feats(uc)
    prior = np.bincount(yf, minlength=3) / len(yf)
    out = {"base": -np.log(np.clip(prior[yc], FE.EPS, 1)), "prior": prior, "y": yc}
    bf, bc = np.hstack([Mf, Uf]), np.hstack([Mc, Uc])
    z = lambda k: np.zeros(k)
    steps = [("material", Mf, Mc, z(Mf.shape[1])), ("material and units", bf, bc, z(bf.shape[1])),
             ("material, units, depth 0", np.hstack([bf, ctx.X0f]), np.hstack([bc, ctx.X0c]), np.concatenate([z(bf.shape[1]), np.ones(ctx.X0f.shape[1])])),
             ("material, units, depth 0 and 1", np.hstack([bf, ctx.X0f, ctx.X1f]), np.hstack([bc, ctx.X0c, ctx.X1c]), np.concatenate([z(bf.shape[1]), np.ones(ctx.X0f.shape[1] + ctx.X1f.shape[1])]))]
    for lab, Xf, Xc, pen in steps:
        fit = FE.fit_result(Xf.astype(np.float32), yf, ctx.gid_f, pen)
        p = FE.predict_result(fit, Xc.astype(np.float32))
        out[lab] = -np.log(np.clip(p[np.arange(len(yc)), yc], FE.EPS, 1))
    return out


def kept_lines(path: str, needles: list) -> list:
    return [ln.split(": ", 1)[1].rstrip() if ": " in ln else ln.rstrip() for ln in Path(path).read_text().splitlines() if all(n in ln for n in needles)]


def baseline(spec: dict, root: Path, say, kept: str) -> None:
    """Regenerate 79.61's baseline (depth 0 and depth 0 and 1) and print it beside the kept OBS lines."""
    t_all = time.perf_counter()
    ctx = FP.prepare(spec, root, say)
    tab, K = ctx.tab, ctx.K
    npat = len(ctx.keep0)
    pat = np.arange(npat)
    X0f_full, X0c_full = FE.facts_now(tab, ctx.af), FE.facts_now(tab, ctx.ac)
    sets = {"d0": (ctx.X0f, ctx.X0c), "d01": (np.hstack([ctx.X0f, ctx.X1f]), np.hstack([ctx.X0c, ctx.X1c]))}
    save: dict = {}
    for nm, (Xf, Xc) in sets.items():
        for h in FE.HORIZONS:
            t0 = time.perf_counter()
            lf, lc = FP.later_kept(tab, ctx.af, h, X0f_full, ctx.keep0, K), FP.later_kept(tab, ctx.ac, h, X0c_full, ctx.keep0, K)
            r = FP.one_horizon(Xf, Xc, lf, lc, ctx.gid_f, ctx.gid_c, ctx.G_c)
            re = FP.end_horizon(Xf, Xc, lf, lc, ctx.gid_f, ctx.gid_c, ctx.G_c)
            save[f"{nm}_{h}_W"] = r["fit"].W
            for k in ("base", "copy", "one", "sparse"):
                save[f"{nm}_{h}_L_{k}"] = r["L"][k]
                save[f"{nm}_{h}_Le_{k}"] = re["L"][k]
            save[f"{nm}_{h}_N"] = r["N"]
            save[f"{nm}_{h}_Ne"] = re["N"]
            save[f"{nm}_{h}_base"], save[f"{nm}_{h}_copy1"], save[f"{nm}_{h}_copy0"] = r["base"], r["copy1"], r["copy0"]
            L, N = r["L"], r["N"]
            say(f"REGEN {nm} h={h}: {r['n']} CONFIRM rows with the later position in the record; mean log loss over the {npat} pattern facts: base rate {FP.mean_loss(L['base'], N, pat):.4f}, copy {FP.mean_loss(L['copy'], N, pat):.4f}, "
                f"one fact {FP.mean_loss(L['one'], N, pat):.4f}, sparse fit {FP.mean_loss(L['sparse'], N, pat):.4f}; sparse fit over copy {FP.band(L['copy'] - L['sparse'], N, pat)}; {time.perf_counter() - t0:.0f} s")
    np.savez_compressed(root / "base63.npz", keep0=ctx.keep0, keep1=ctx.keep1, **save)
    rc = result_chain(ctx)
    np.savez_compressed(root / "result_base63.npz", **{k: v for k, v in rc.items()})
    labs = ["material", "material and units", "material, units, depth 0", "material, units, depth 0 and 1"]
    keys = ["material", "material and units", "material, units, depth 0", "material, units, depth 0 and 1"]
    say(f"RESULT REGEN: CONFIRM {len(rc['y'])} anchors; mean log loss of the base rate {rc['base'].mean():.4f}; " + "; ".join(f"{lab} {rc[k].mean():.4f}" for lab, k in zip(labs, keys)))
    if kept and Path(kept).exists():
        for h in FE.HORIZONS:
            for ln in kept_lines(kept, [f"B h={h} (", "mean log loss over the"]):
                say(f"KEPT 79.61: {ln[:520]}")
        for ln in kept_lines(kept, ["RESULT "]):
            if "SAMPLE" not in ln and "mean log loss" in ln:
                say(f"KEPT 79.61: {ln[:420]}")
    say(f"baseline stage wall {time.perf_counter() - t_all:.0f} s")


# ------------------------------------------------------------------------------------------------------------------------------ the graphs

def graphs(spec: dict, root: Path, say) -> None:
    from catspace.incubator.analyst.discovery import fact_graph as FG
    tab = FM.load_table(root)
    games = FM.load_games(root)
    anc = FM.anchors_of(root)
    model = GL.model(spec["game"], spec["variant"])
    kinds = FM.kinds_of(model)
    goal = G2M.goal_kind_of(spec["variant"])
    vocabs = FN.vocabs_of(model.static_part()["nodes"], kinds)
    claims = {}
    if (root / "claims.jsonl").exists():
        for ln in (root / "claims.jsonl").read_text().splitlines():
            r = json.loads(ln)
            claims[(r["g"], r["ply"])] = [(FG.STANDINGS.index(c["standing"]), c["units"]) for c in r["claims"]]
    mv = FM.moves_of(tab.games, games, anc)
    jobs = [(m, claims.get((int(g), int(t)), [])) for m, g, t in zip(mv, anc.game, anc.ply)]
    t0 = time.perf_counter()
    gs = FN.build_graphs(spec["game"], spec["variant"], goal, kinds, vocabs, jobs, FE.threads())
    P = FN.pack(gs)
    P.save(str(root / "graphs.npz"))
    (root / "vocab63.json").write_text(json.dumps({k: v.to_json() for k, v in vocabs.items()}))
    nt = np.diff(P.ptr["tok"]), np.diff(P.ptr["rel"])
    say(f"GRAPHS: {P.n} anchor graphs in {time.perf_counter() - t0:.0f} s on {FE.threads()} processes; term nodes per graph on average {nt[0].mean():.0f}, fact nodes {nt[1].mean():.0f}, claim nodes at {sum(1 for g in gs if len(g['cstand']))} graphs "
        f"({int(sum(len(g['cstand']) for g in gs))} in all); term vocabulary {len(vocabs['term'])}, relations {len(vocabs['rel'])}")


def load_vocabs(root: Path) -> dict:
    from catspace.incubator.analyst.discovery import fact_graph as FG
    v = json.loads((root / "vocab63.json").read_text())
    return {k: FG.Vocab.from_json(x) for k, x in v.items()}


# ------------------------------------------------------------------------------------------------------------------------------ the claims (79.62's harness at the anchors)

def claims(spec: dict, root: Path, say, n_games: int, jobs: int = 0) -> None:
    """The instances of frames at the anchors of the first `n_games` games of the table (every game, FIND and CONFIRM, in the table's order): 79.62's harness, sharded by game (a real process each); the rows kept are one line a position that has claims: claims.jsonl.
    The harness samples a position every third ply from a first ply; the anchors of 79.61 are every third ply from ply 8 + (game ordinal mod 3), so the games are grouped by that offset and each group is run with its own first ply."""
    import subprocess
    from multiprocessing import Pool
    from catspace.incubator.analyst.discovery import frames_79_62_measure as FRM
    tab = FM.load_table(root)
    games = FM.load_games(root)
    anc = FM.anchors_of(root)
    gset = sorted({int(g) for g in anc.game})[:n_games] if n_games else sorted({int(g) for g in anc.game})
    stride = int(np.load(root / "anchors.npz")["stride"])
    exe = FRM.harness_binary()
    jobs = jobs or FE.threads()
    work, meta = [], []
    for off in range(stride):
        sub = [g for g in gset if games[g]["ord"] % stride == off]
        for s in range(jobs):
            part = sub[s::jobs]
            if not part:
                continue
            gf = root / f"claims_games_{off}_{s}.txt"
            gf.write_text("".join(f"{g}\t{' '.join(games[g]['moves'])}\n" for g in part))
            outf = root / f"claims_raw_{off}_{s}.jsonl"
            env = {"FR_MODE": "find", "FR_GAMES": str(gf), "FR_OUT": str(outf), "FR_FROM": str(FE.MIN_PLY + off), "FR_STEP": str(stride), "FR_CARRY": "0", "FR_FACTS": str(10 ** 9)}
            work.append((exe, env, "find"))
            meta.append(outf)
    t0 = time.perf_counter()
    with Pool(len(work)) as pool:
        res = pool.map(FRM._run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    n_pos, n_inst = 0, 0
    with open(root / "claims.jsonl", "w") as out:
        for f in meta:
            for ln in f.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r["t"] == "pos":
                    n_pos += 1
                    continue
                n_inst += 1
                units = []
                for row in r["claim_units"]:
                    units.append(f"unit:{row[1]}:{row[2]}:{row[3]}")
                for side, kind, place in r["won_units"]:
                    units.append(f"unit:{side}:{kind}:{place}")
                out.write(json.dumps({"g": r["g"], "ply": r["ply"], "claims": [{"standing": r["standing"], "units": sorted(set(units))}]}) + "\n")
            f.unlink()
    say(f"CLAIMS: the harness of 79.62 over {len(gset)} games ({len(work)} shards), {n_pos} positions sampled, {n_inst} instances (claim nodes), {time.perf_counter() - t0:.0f} s; only the units of each claim and its standing are kept")


# ------------------------------------------------------------------------------------------------------------------------------ the targets, the split, the network

def all_targets(ctx: FP.Ctx):
    """The targets of every anchor in the order FIND anchors then CONFIRM anchors (ctx.af, ctx.ac): Y [n, 4, 300], V [n, 4], R [n]."""
    tab, K = ctx.tab, ctx.K
    X0f_full, X0c_full = FE.facts_now(tab, ctx.af), FE.facts_now(tab, ctx.ac)
    Ys, Vs = [], []
    for h in FE.HORIZONS:
        lf, lc = FP.later_kept(tab, ctx.af, h, X0f_full, ctx.keep0, K), FP.later_kept(tab, ctx.ac, h, X0c_full, ctx.keep0, K)
        Ys.append(np.concatenate([np.hstack([lf.Y, lf.end[:, None]]), np.hstack([lc.Y, lc.end[:, None]])]).astype(np.uint8))
        Vs.append(np.concatenate([lf.valid, lc.valid]))
    R = np.concatenate([FE.result_of(tab, ctx.af), FE.result_of(tab, ctx.ac)])
    return FN.Targets(np.stack(Ys, 1), np.stack(Vs, 1), R)


def split_idx(ctx: FP.Ctx):
    """(fit rows, held-out rows, CONFIRM rows) as indices into the FIND-then-CONFIRM order; the held-out part is a fixed share of the FIND GAMES (never of positions)."""
    nf = len(ctx.af)
    games = np.unique(ctx.gid_f)
    rng = np.random.default_rng(SEED)
    held_g = set(rng.permutation(games)[: int(len(games) * HELD_SHARE)].tolist())
    held = np.array([g in held_g for g in ctx.gid_f])
    return np.flatnonzero(~held), np.flatnonzero(held), nf + np.arange(len(ctx.ac))


def order_to_global(ctx: FP.Ctx) -> np.ndarray:
    """The index into the table's anchors (graphs.npz order) of each row of the FIND-then-CONFIRM order."""
    return np.concatenate([np.flatnonzero(ctx.fp), np.flatnonzero(~ctx.fp)])


def net(spec: dict, root: Path, say, name: str, epochs: int, games_limit: int = 0, time_limit: "float | None" = None, tag: str = "") -> None:
    import torch
    if name not in INPUTS:
        raise SystemExit(f"input {name} unknown; one of {INPUTS}")
    ctx = FP.prepare(spec, root, say)
    tg = all_targets(ctx)
    P = FN.Packed.load(str(root / "graphs.npz"))
    vocabs = load_vocabs(root)
    glob = order_to_global(ctx)

    class Reordered:                                         # the packed store read in the FIND-then-CONFIRM order
        def __init__(self, p, order):
            self.p, self.order = p, order

        def batch(self, idx, pat=None, claims=False):
            b = self.p.batch(self.order[idx], None, claims)
            b.pat = pat[idx] if pat is not None else None             # the pattern vector is in the FIND-then-CONFIRM order
            return b

    R = Reordered(P, glob)
    fit_idx, held_idx, conf_idx = split_idx(ctx)
    if games_limit:                                           # a short run: the first games' anchors only, FIND and CONFIRM alike
        fit_idx, held_idx = fit_idx[:games_limit], held_idx[: max(1, games_limit // 5)]
        conf_idx = conf_idx[:games_limit]
    pat = np.vstack([ctx.X0f, ctx.X0c]).astype(np.float32) if name == "patterns" else None
    use_claims = name == "claims"
    dev = FN.device_of()
    ck = root / f"ckpt_{name}{tag}"
    ck.mkdir(exist_ok=True)
    say(f"NET input {name}: fit on {len(fit_idx)} FIND anchors, {len(held_idx)} held-out FIND anchors (games held out {int(HELD_SHARE * 100)} pct of the FIND games) choose the stopping epoch, {len(conf_idx)} CONFIRM anchors read once; device {dev}; up to {epochs} epochs; checkpoints in {ck.name}")
    t0 = time.perf_counter()
    model, hist, best = FN.train(R, tg, fit_idx, held_idx, vocabs, pat=pat, claims=use_claims, epochs=epochs, device=dev, ckpt_dir=ck, say=say, time_limit=time_limit)
    wall = time.perf_counter() - t0
    cnt = model.count()
    say(f"NET input {name}: best epoch {best} of {len(hist)} by the held-out FIND loss {min(h['held'] for h in hist):.4f}; training wall {wall:.0f} s; parameters {cnt['parameters']} (body {cnt['body']}, head {cnt['head']})")
    T = tg.Y.shape[2]
    t1 = time.perf_counter()
    Pn, Rn = FN.predict(model, R, conf_idx, pat, use_claims, T, dev)
    pred_wall = time.perf_counter() - t1
    # the time of one position: the graph as the network reads it, one at a time, on one thread of the processor (a position at a time, batch of one)
    cpu = torch.device("cpu")
    m1 = model.to(cpu)
    ts = []
    with torch.no_grad():
        m1.eval()
        for i in conf_idx[:200]:
            ta = time.perf_counter()
            m1(R.batch(np.array([i]), pat, use_claims).to(cpu))
            ts.append(time.perf_counter() - ta)
    np.savez_compressed(root / f"net_{name}{tag}.npz", P=Pn.astype(np.float32), R=Rn.astype(np.float32), conf_idx=conf_idx, hist=json.dumps(hist), best=best,
                        cost=json.dumps({"parameters": cnt, "train_wall": wall, "epochs_run": len(hist), "predict_wall": pred_wall, "n_predict": len(conf_idx), "one_position_ms": 1000 * float(np.median(ts)), "device": str(dev)}))
    say(f"NET input {name}: CONFIRM predicted in {pred_wall:.1f} s on {dev}; one position through the network alone, batch of one, on the processor: median {1000 * float(np.median(ts)):.1f} ms")


# ------------------------------------------------------------------------------------------------------------------------------ the comparison

def net_losses(Pn: np.ndarray, lc: FE.Later, keep: np.ndarray, gid_c: np.ndarray, G: int, h_i: int) -> tuple:
    """The network's CONFIRM losses of the later facts of one horizon in the layout of fact_engine_predict.one_horizon (sum by game [G, T]), and the END column's on the rows `keep`."""
    vc = lc.valid
    Yc = lc.Y[vc].astype(np.float32)
    p = Pn[vc][:, h_i, :-1]
    L, N = FE.per_game_sums(FE.logloss(p, Yc), gid_c[vc], np.ones(len(Yc), bool), G)
    pe = Pn[keep][:, h_i, -1:]
    Le, Ne = FE.per_game_sums(FE.logloss(pe, lc.end[keep][:, None].astype(np.float32)), gid_c[keep], np.ones(int(keep.sum()), bool), G)
    return L, N, Le, Ne


def compare(spec: dict, root: Path, say, names: list, tag: str = "") -> None:
    ctx = FP.prepare(spec, root, say)
    tab, K = ctx.tab, ctx.K
    npat = len(ctx.keep0)
    pat, sp = np.arange(npat), npat + np.arange(FP.NSPEC)
    z = np.load(root / "base63.npz")
    nets = {n: np.load(root / f"net_{n}{tag}.npz") for n in names}
    conf_n = {n: z_["conf_idx"] for n, z_ in nets.items()}
    nf = len(ctx.af)
    X0c_full = FE.facts_now(tab, ctx.ac)
    X1c = ctx.X1c
    sets = {"d0": ctx.X0c, "d01": np.hstack([ctx.X0c, ctx.X1c])}
    cost = {n: json.loads(str(nets[n]["cost"])) for n in names}
    # the rows each network was read on: all CONFIRM anchors unless the run was a short one; the baseline is cut to exactly those rows
    rows = {n: conf_n[n] - nf for n in names}
    for n in names:
        say(f"COMPARE input {n}: the network and the baselines are read on the same {len(rows[n])} of {len(ctx.ac)} CONFIRM anchors (the same rows, the same targets, the same bands by games)")
    lcs = {h: FP.later_kept(tab, ctx.ac, h, X0c_full, ctx.keep0, K) for h in FE.HORIZONS}
    gid_c = ctx.gid_c
    for n in names:
        sel = rows[n]
        for h_i, h in enumerate(FE.HORIZONS):
            lc_full = lcs[h]
            # the CONFIRM anchors of this run only: valid is cut to the rows the network was read on
            keep = np.zeros(len(ctx.ac), bool)
            keep[sel] = True
            lc = FE.Later(lc_full.valid & keep, lc_full.Y, lc_full.C, lc_full.end)
            Pn = np.zeros((len(ctx.ac),) + nets[n]["P"].shape[1:], np.float32)
            Pn[sel] = nets[n]["P"]
            vc = lc.valid
            Yc = lc.Y[vc].astype(np.float32)
            ngame = len(np.unique(gid_c[keep]))
            G = ctx.G_c
            gv = gid_c[vc]
            ones = np.ones(len(Yc), bool)
            base = z[f"d0_{h}_base"]
            c1, c0 = z[f"d0_{h}_copy1"], z[f"d0_{h}_copy0"]
            on = lc.C[vc] > 0
            L = {"base": FE.per_game_sums(FE.logloss(np.broadcast_to(base, Yc.shape), Yc), gv, ones, G)[0], "copy": FE.per_game_sums(FE.logloss(np.where(on, c1[None, :], c0[None, :]), Yc), gv, ones, G)[0]}
            Nn = FE.per_game_sums(FE.logloss(np.broadcast_to(base, Yc.shape), Yc), gv, ones, G)[1]
            for nm in ("d0", "d01"):
                fit = FE.Fit(z[f"{nm}_{h}_W"], np.zeros(1), np.zeros(1), {})
                L[f"sp_{nm}"] = FE.per_game_sums(FE.logloss(FE.predict(fit, sets[nm][vc]), Yc), gv, ones, G)[0]
            Ln, _Nn, Len, Nen = net_losses(Pn, lc, keep, gid_c, G, h_i)
            say(f"A/B input {n} h={h} ({int(vc.sum())} CONFIRM rows in {ngame} games): mean log loss over the {npat} pattern facts: base rate {FP.mean_loss(L['base'], Nn, pat):.4f}, copy {FP.mean_loss(L['copy'], Nn, pat):.4f}, "
                f"sparse fit depth 0 {FP.mean_loss(L['sp_d0'], Nn, pat):.4f}, sparse fit depths 0 and 1 {FP.mean_loss(L['sp_d01'], Nn, pat):.4f}, NETWORK {FP.mean_loss(Ln, Nn, pat):.4f}")
            say(f"A/B input {n} h={h} GAIN of the network over the sparse fit of depth 0, pattern facts [90 pct band by games]: {FP.band(L['sp_d0'] - Ln, Nn, pat)}; over the sparse fit of depths 0 and 1: {FP.band(L['sp_d01'] - Ln, Nn, pat)}; over copy: {FP.band(L['copy'] - Ln, Nn, pat)}; over the base rate: {FP.band(L['base'] - Ln, Nn, pat)}")
            for j, si in enumerate(sp):
                say(f"A/B input {n} h={h} {FE.SPECIAL[j]}: log loss base {L['base'][:, si].sum() / Nn.sum():.4f}, copy {L['copy'][:, si].sum() / Nn.sum():.4f}, sparse depth 0 {L['sp_d0'][:, si].sum() / Nn.sum():.4f}, network {Ln[:, si].sum() / Nn.sum():.4f}; gain over the sparse fit {FP.band(L['sp_d0'] - Ln, Nn, [si])}")
            Le_n = Len.sum() / max(Nen.sum(), 1)
            whole = int(Nen.sum()) == int(z[f"d0_{h}_Ne"].sum())
            say(f"A/B input {n} h={h} END (the record ends within {h} plies), {int(Nen.sum())} rows: network log loss {Le_n:.4f}" + (f"; sparse fit of depth 0 {z[f'd0_{h}_Le_sparse'].sum() / z[f'd0_{h}_Ne'].sum():.4f}, base rate {z[f'd0_{h}_Le_base'].sum() / z[f'd0_{h}_Ne'].sum():.4f}; "
                f"gain over the sparse fit {FE.boot_means(z[f'd0_{h}_Le_sparse'] - Len, Nen)[0][0]:+.4f} [{FE.boot_means(z[f'd0_{h}_Le_sparse'] - Len, Nen)[1][0]:+.4f}, {FE.boot_means(z[f'd0_{h}_Le_sparse'] - Len, Nen)[2][0]:+.4f}]" if whole else "; (a short run: no baseline END on these rows)"))
    result_compare(ctx, root, say, nets, rows)
    part_c(ctx, root, say, nets, rows, z, lcs)
    for n in names:
        c = cost[n]
        say(f"D COST input {n}: parameters {c['parameters']['parameters']} (body {c['parameters']['body']}, head {c['parameters']['head']}); training {c['train_wall']:.0f} s over {c['epochs_run']} epochs on {c['device']}; one position through the network alone (batch of one, processor) {c['one_position_ms']:.1f} ms; "
            f"the batch of {c['n_predict']} CONFIRM positions {c['predict_wall']:.1f} s on {c['device']}")
    c0, c1 = json.loads((root / "cost0.json").read_text()), json.loads((root / "cost1.json").read_text())
    gj = root / "graph_cost.json"
    gtxt = ""
    if gj.exists():
        g = json.loads(gj.read_text())
        gtxt = f"; the graph of one position {g['ms']:.2f} ms of one process"
    say(f"D COST of 79.61's counted table here: depth 0 {1000 * c0['wall'] * c0['workers'] / c0['n']:.1f} ms of thread time a position, depth 1 {1000 * c1['wall'] * c1['workers'] / c1['n']:.0f} ms (79.61 printed 4.2 ms and 127 ms){gtxt}")


def result_compare(ctx: FP.Ctx, root: Path, say, nets: dict, rows: dict) -> None:
    rc = np.load(root / "result_base63.npz")
    yc = rc["y"]
    for n, zn in nets.items():
        sel = rows[n]
        p = zn["R"]
        loss = -np.log(np.clip(p[np.arange(len(sel)), yc[sel]], FE.EPS, 1))
        gc = ctx.gid_c[sel]
        lab = {"material": "material", "material and units": "material and units", "material, units, depth 0": "material, units, depth 0", "material, units, depth 0 and 1": "material, units, depth 0 and 1"}
        pr = rc["prior"]
        say(f"RESULT input {n} ({len(sel)} CONFIRM anchors): base rate {rc['base'][sel].mean():.4f}; " + "; ".join(f"{l} (sparse) {rc[k][sel].mean():.4f}" for l, k in lab.items()) + f"; NETWORK {loss.mean():.4f}")
        for k in ("material, units, depth 0", "material, units, depth 0 and 1", "material and units"):
            m, lo, hi = SM.paired(rc[k][sel], loss, gc, FM.SEED)
            say(f"RESULT input {n} GAIN of the network over the sparse fit with {k}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        m, lo, hi = SM.paired(rc["base"][sel], loss, gc, FM.SEED)
        say(f"RESULT input {n} GAIN of the network over the base rate: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def part_c(ctx: FP.Ctx, root: Path, say, nets: dict, rows: dict, z, lcs: dict) -> None:
    """PART C: the gain of the network over the sparse fit of depth 0 split by the miss groups of 79.61 part E: a unit is taken within four plies or not; the goal unit borne on within four plies or not; and the high-miss tenth of the sparse fit at two plies."""
    tab = ctx.tab
    ac = ctx.ac
    npat = len(ctx.keep0)
    pat = np.arange(npat)
    n_g = np.array([tab.games[g]["n"] for g in ac.game])
    ok4 = ac.ply + 4 <= n_g
    u0, u4 = tab.units[ac.pidx], tab.units[np.where(ok4, ac.pidx + 4, ac.pidx)]
    taken = ok4 & (u4 < u0)
    ks = FX.goal_borne_patterns(tab)
    if ks:
        s_hit, o_hit = FX.within4(tab, ac, ks, True), FX.within4(tab, ac, ks, False)
        borne = s_hit | o_hit
    else:
        borne = None
    fit2 = FE.Fit(z["d0_2_W"], np.zeros(1), np.zeros(1), {})
    lc2 = lcs[2]
    P2 = FE.predict(fit2, ctx.X0c)
    miss = FE.logloss(P2[:, pat], lc2.Y[:, pat].astype(np.float32)).mean(1)
    thr = np.percentile(miss[lc2.valid], 90)
    high = lc2.valid & (miss >= thr)
    groups = [("a unit is taken within four plies", ok4 & taken), ("no unit is taken within four plies", ok4 & ~taken)]
    if borne is not None:
        groups += [("the goal unit of a side is borne on within four plies", ok4 & borne), ("the goal unit is not borne on within four plies", ok4 & ~borne)]
    groups += [("high-miss tenth of the sparse fit at two plies", high), ("the other nine tenths", lc2.valid & ~high)]
    for n, zn in nets.items():
        sel = rows[n]
        keep = np.zeros(len(ac), bool)
        keep[sel] = True
        Pn = np.zeros((len(ac),) + zn["P"].shape[1:], np.float32)
        Pn[sel] = zn["P"]
        for h_i, h in enumerate(FE.HORIZONS):
            lc = lcs[h]
            fit = FE.Fit(z[f"d0_{h}_W"], np.zeros(1), np.zeros(1), {})
            Psp = FE.predict(fit, ctx.X0c)
            Y = lc.Y[:, pat].astype(np.float32)
            m_sp = FE.logloss(Psp[:, pat], Y).mean(1)
            m_nn = FE.logloss(Pn[:, h_i, pat], Y).mean(1)
            for lab, g in groups:
                gsel = g & lc.valid & keep
                if gsel.sum() < 30:
                    say(f"C input {n} h={h} {lab}: {int(gsel.sum())} anchors, too few to read")
                    continue
                m, lo, hi = SM.paired(m_sp[gsel], m_nn[gsel], ctx.gid_c[gsel], FM.SEED)
                say(f"C input {n} h={h} {lab} ({int(gsel.sum())} anchors, {100 * gsel.sum() / max(1, (lc.valid & keep).sum()):.1f} pct of the rows): mean log loss over the pattern facts, sparse fit {m_sp[gsel].mean():.4f}, network {m_nn[gsel].mean():.4f}; GAIN of the network over the sparse fit {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
