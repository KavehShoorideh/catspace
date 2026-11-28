"""PLAN 79.61 (SYSTEM_SPEC 11 last block "A second engine beside the first: the fact engine"; ledger rows 61, 14, 50): THE STAGES of the first measurement in sleep. A sandbox: no player, nothing enters the wake, nothing is written to
rules/learned or data/derived; every output goes under artifacts/experiments/facts_79_61/<tag>/ (never staged). Game-free: the game is handed in as a SPEC by scripts/facts_engine_print.py (the game and variant names, the goal kind, the table of worths,
the function that loads the human games, the function that runs the exact predictor's Rust side); nothing here names an object of the game.

INTERFACE (what each stage takes and writes; who calls it). Each stage prints OBS lines (also to obs.txt) and saves its arrays; a stage that finds its output on disk reads it (a stage is re-run by removing its file).
  spec = {"game", "variant", "worth": {kind word: number}, "games": callable -> [{"ord", "moves", "y"}], "stand_rust": callable (games file, anchors file) -> [output lines], "label": text}
  sample(spec, root, n_games, stride, say)       the games (a hash order), the split by game, the patterns mined on FIND only (symbols.mine, then the fuse FUSE per size and level), the table of depth 0 (fact_engine.build_table), the anchors and the
                                                 endgame coverage by units left. Writes games.json, keys.json, table.npz, anchors.npz.
  depths(spec, root, n_sample2, say)             depth 1 for every anchor and depth 2 for a sample of anchors (the same sample size for each part), with the cost of each depth a position. Writes depth1.npy, depth2.npz.
  stand(spec, root, n_anchors, say)              PART A: the exact predictor with the move known, instances against the move played at 1 and 2 plies; the Rust side is the test file rust/engine/game/tests/fact_stand.rs.
  predict(spec, root, say)                       PARTS B, C, D: the predictors of each later fact at each horizon, the depths, the facts that carry the prediction; the result's models.
  misses(spec, root, say)                        PART E: where the 2-ply prediction misses.
  Called by: scripts/facts_engine_print.py (the command line) and tests/test_plan79_61.py (the small functions).
"""
from __future__ import annotations

from catspace.incubator.analyst.discovery import tiebreak_measure as TM          # first: it sets one thread a process before numpy is loaded

import json
import multiprocessing
import os
import time
from collections import Counter as Tally
from pathlib import Path

import numpy as np

from catspace.incubator.analyst.discovery import fact_engine as FE
from catspace.incubator.analyst.discovery import graph_layer1 as GL
from catspace.incubator.analyst.discovery import graph_layer2 as L2
from catspace.incubator.analyst.discovery import graph_layer2_match as GM
from catspace.incubator.analyst.discovery import graph_layer2_measure as G2M
from catspace.incubator.analyst.discovery import symbols as SY
from catspace.incubator.analyst.discovery import symbols_measure as SM
from catspace.io import paths

OUT = ("facts_79_61",)
MINE_FLOOR = 30
BINS = SM.BINS                                  # units left, the endings risk
SEED = 7961


def out_root(tag: str) -> Path:
    p = Path(paths.experiment(*OUT, tag))
    p.mkdir(parents=True, exist_ok=True)
    return p


class Say:
    def __init__(self, root: Path, stage: str):
        self.root, self.stage = root, stage

    def __call__(self, msg: str) -> None:
        line = f"OBS facts {self.stage}: {msg}"
        print(line, flush=True)
        with open(self.root / "obs.txt", "a") as f:
            f.write(line + "\n")


def kinds_of(model) -> list:
    return [n[len("kind:"):] for ty, n in model.static_part()["nodes"] if ty == "kind"]


def words(tab_keys: list, f: int, K: int, kinds: list) -> str:
    """A fact of the pattern facts' feature order (S facts then O facts) in words."""
    k = tab_keys[f % K]
    side = "for the side to move" if f < K else "for the other side"
    return f"{L2.plain_words(L2.decode(bytes.fromhex(k['bytes'])), kinds)} [{side}]"


def target_names(K: int) -> list:
    return [("S", k) for k in range(K)] + [("O", k) for k in range(K)] + [("X", i) for i in range(len(FE.SPECIAL))] + [("X", len(FE.SPECIAL))]


def bin_label(units: int) -> str:
    return SM.bin_of(int(units))


# ------------------------------------------------------------------------------------------------------------------------------ the sample

def save_table(root: Path, tab: FE.Table) -> None:
    from scipy import sparse
    sparse.save_npz(root / "US.npz", tab.US)
    sparse.save_npz(root / "TH.npz", tab.TH)
    np.savez_compressed(root / "table.npz", row_base=tab.row_base, ply_base=tab.ply_base, units=tab.units, matw=tab.matw, open=tab.open)
    (root / "games.json").write_text(json.dumps(tab.games))
    (root / "keys.json").write_text(json.dumps([{k: (v.hex() if k == "bytes" else (str(v) if k == "key" else v)) for k, v in key.items()} for key in tab.keys]))


def load_table(root: Path) -> FE.Table:
    from scipy import sparse
    z = np.load(root / "table.npz")
    keys = json.loads((root / "keys.json").read_text())
    for k in keys:
        k["key"] = int(k["key"])
    return FE.Table(keys, json.loads((root / "games.json").read_text()), z["row_base"], z["ply_base"], sparse.load_npz(root / "US.npz").tocsr(), sparse.load_npz(root / "TH.npz").tocsr(), z["units"], z["matw"], z["open"])


def load_games(root: Path) -> list:
    return json.loads((root / "sample_games.json").read_text())


def sample(spec: dict, root: Path, n_games: int, stride: int, say) -> None:
    workers = FE.threads()
    games = FE.pick_games(spec["games"](), n_games)
    (root / "sample_games.json").write_text(json.dumps(games))
    parts = Tally(g["part"] for g in games)
    say(f"SAMPLE: {len(games)} games of {spec['label']} in a hash order, split BY GAME: FIND {parts['find']}, CONFIRM {parts['confirm']}; plies per game on average {np.mean([len(g['moves']) for g in games]):.1f}; no player id is read or kept; "
        f"load average {os.getloadavg()[0]:.2f}, {workers} threads")
    model = GL.model(spec["game"], spec["variant"])
    goal = G2M.goal_kind_of(spec["variant"])
    find = [g for g in games if g["part"] == "find"]
    wires = [(None, g["moves"]) for g in find]
    rows = [list(range(FE.MIN_PLY, len(g["moves"]) + 1, 2)) for g in find]
    t0 = time.perf_counter()
    mined = SY.mine(model, wires, rows, goal, MINE_FLOOR, FE.SIZES, FE.LEVELS, workers)
    keys = []
    for s in FE.SIZES:
        for lv in FE.LEVELS:
            keys += sorted([k for k in mined if k["size"] == s and k["level"] == lv], key=lambda k: (-k["support"], k["key"]))[:FE.FUSE]
    say(f"PATTERNS mined on the FIND part's {sum(len(r) for r in rows)} rows (sizes {list(FE.SIZES)}, levels {list(FE.LEVELS)}, seen on at least {MINE_FLOOR} rows): {len(mined)}; kept by the fuse of {FE.FUSE} most supported per size and level: {len(keys)} "
        f"(" + ", ".join(f"({s},{lv}): {sum(1 for k in keys if k['size'] == s and k['level'] == lv)}" for s in FE.SIZES for lv in FE.LEVELS) + f"); {time.perf_counter() - t0:.1f} s")
    t_b = time.perf_counter()
    tab = FE.build_table(model, games, keys, goal, spec["worth"], workers, log=say)
    (root / "cost0.json").write_text(json.dumps({"wall": time.perf_counter() - t_b, "n": int(tab.US.shape[0]), "workers": workers}))
    save_table(root, tab)
    anc = tab.anchors(stride)
    np.savez_compressed(root / "anchors.npz", game=anc.game, ply=anc.ply, row=anc.row, pidx=anc.pidx, stride=stride)
    mats, units = FE.material_units(tab, anc)
    part = np.array([tab.games[g]["part"] for g in anc.game])
    say(f"ANCHORS: every {stride}th ply from {FE.MIN_PLY} where the game goes on: {len(anc)} (FIND {int((part == 'find').sum())}, CONFIRM {int((part == 'confirm').sum())})")
    bl = np.array([bin_label(u) for u in units])
    order = [bin_label(a) for a, _h in BINS]
    say("ENDGAME COVERAGE by units left on the board at the anchor (FIND / CONFIRM anchors): " + ", ".join(f"{b}: {int(((bl == b) & (part == 'find')).sum())} / {int(((bl == b) & (part == 'confirm')).sum())}" for b in order)
        + "; the games reaching 8 units or fewer from ply 8 on: " + f"{sum(1 for gi in range(len(tab.games)) if tab.units[tab.ply_base[gi] + FE.MIN_PLY: tab.ply_base[gi] + tab.games[gi]['n'] + 1].min() <= 8)} of {len(games)}")
    say("THIN: the bands with fewer than 300 CONFIRM anchors are " + (", ".join(b for b in order if int(((bl == b) & (part == 'confirm')).sum()) < 300) or "none") + "; no endgame is filled here (generated games are not used)")


def anchors_of(root: Path) -> FE.Anchors:
    z = np.load(root / "anchors.npz")
    return FE.Anchors(z["game"], z["ply"], z["row"], z["pidx"])


def moves_of(tab_games: list, games: list, anc: FE.Anchors) -> list:
    return [games[g]["moves"][:t] for g, t in zip(anc.game, anc.ply)]


def parts_of(tab: FE.Table, anc: FE.Anchors) -> np.ndarray:
    return np.array([tab.games[g]["part"] == "find" for g in anc.game])


def sample2_index(tab: FE.Table, anc: FE.Anchors, n_per_part: int) -> np.ndarray:
    """The anchors (indices) of the sample dear depths are computed on: n_per_part of each part, drawn by a fixed seed."""
    rng = np.random.default_rng(SEED)
    fp = parts_of(tab, anc)
    pick = []
    for want in (True, False):
        idx = np.flatnonzero(fp == want)
        pick += list(rng.choice(idx, min(n_per_part, len(idx)), replace=False))
    return np.array(sorted(pick))


# ------------------------------------------------------------------------------------------------------------------------------ the depths

def depths(spec: dict, root: Path, n_sample2: int, say) -> None:
    workers = FE.threads()
    tab = load_table(root)
    games = load_games(root)
    anc = anchors_of(root)
    model = GL.model(spec["game"], spec["variant"])
    goal = G2M.goal_kind_of(spec["variant"])
    counter = SY.Counter(model, [k["key"] for k in tab.keys], goal, max(FE.SIZES), FE.LEVELS, workers)
    mv = moves_of(tab.games, games, anc)
    t0 = time.perf_counter()
    if not (root / "depth1.npy").exists():
        F1 = FE.depth1(counter, spec["variant"], mv, workers)
        np.save(root / "depth1.npy", F1)
        c1 = time.perf_counter() - t0
        (root / "cost1.json").write_text(json.dumps({"wall": c1, "n": len(mv), "workers": workers}))
    c = json.loads((root / "cost1.json").read_text())
    say(f"DEPTH 1 cost: {c['n']} anchors in {c['wall']:.1f} s wall on {c['workers']} threads = {1000 * c['wall'] / c['n']:.1f} ms wall a position and about {1000 * c['wall'] * c['workers'] / c['n']:.0f} ms of thread time a position (every allowed move, one count each)")
    sel = sample2_index(tab, anc, n_sample2)
    if not (root / "depth2.npz").exists():
        t1 = time.perf_counter()
        F2 = FE.depth2(counter, spec["variant"], [mv[i] for i in sel], workers)
        wall = time.perf_counter() - t1
        np.savez_compressed(root / "depth2.npz", index=sel, F2=F2, wall=wall, workers=workers)
    z = np.load(root / "depth2.npz")
    fp = parts_of(tab, anc)[z["index"]]
    say(f"DEPTH 2 cost: {len(z['index'])} anchors (FIND {int(fp.sum())}, CONFIRM {int((~fp).sum())}) in {float(z['wall']):.1f} s wall on {int(z['workers'])} threads = {1000 * float(z['wall']) / len(z['index']):.0f} ms wall a position and about "
        f"{1000 * float(z['wall']) * int(z['workers']) / len(z['index']):.0f} ms of thread time a position (every allowed move and every reply, one count each)")
    c0 = json.loads((root / "cost0.json").read_text())
    say(f"DEPTH 0 cost: {c0['n']} positions counted in {c0['wall']:.1f} s wall on {c0['workers']} threads = {1000 * c0['wall'] / c0['n']:.2f} ms wall a position and about {1000 * c0['wall'] * c0['workers'] / c0['n']:.1f} ms of thread time a position (one count of the patterns, no move made)")


# ------------------------------------------------------------------------------------------------------------------------------ part A: the exact predictor

_W: dict = {}


def _stand_init(variant: str, game: str, goal, key_bytes: list, kinds: list) -> None:
    from catspace.incubator.analyst.discovery import symbols as SYm
    model = GL.model(game, variant)
    _W["env"] = SYm.Reach(model, variant, goal, kinds)
    _W["pats"] = [L2.decode(b) for b in key_bytes]
    _W["kinds"] = kinds


def _stand_job(job: tuple) -> dict:
    """One anchor: the instances of the patterns that hold now, at t, t + 1 and t + 2 (graph_layer2_match.match_binds), for the python side of part A. job = (index, moves, t, which patterns hold now, tokens kept per h)."""
    i, moves, t, which, kept = job
    env, pats, kinds = _W["env"], _W["pats"], _W["kinds"]
    texts = [env.text(moves[:t + h]) for h in range(3)]
    its = [env.items(x) for x in texts]
    out = {"i": i, "h": {}}
    inst_now = {k: FE.instances(GM.match_binds, its[0][0], its[0][1], pats[k], kinds) for k in which}
    for h in (1, 2):
        agg = {"instances": 0, "predicted": 0, "stood": 0, "both": 0, "wrong": 0}
        wrong = []
        for k in which:
            later = FE.instances(GM.match_binds, its[h][0], its[h][1], pats[k], kinds)
            c = FE.stand_counts(inst_now[k], later, h, kept[h], FE.actors_of(pats[k]), strip=lambda u: u.split(":", 1)[1])
            for key in agg:
                agg[key] += c[key]
            wrong += [(k, side, tup) for side, tup in c["wrong_tuples"]]
        items_h, units_h = its[h]
        goals = {u for u, un in units_h.items() if un["goal"] and un["mine"]}
        borne = any(it[0] == "bear" and it[2][0] == "u" and it[2][1] in goals and not units_h[it[1]]["mine"] for it in items_h)
        out["h"][h] = {"counts": agg, "wrong": wrong, "text": texts[0], "mover_borne": borne}
    return out


def stand(spec: dict, root: Path, n_anchors: int, say) -> None:
    workers = FE.threads()
    tab = load_table(root)
    games = load_games(root)
    anc = anchors_of(root)
    rng = np.random.default_rng(SEED + 1)
    conf = np.flatnonzero(~parts_of(tab, anc))
    sel = np.sort(rng.choice(conf, min(n_anchors, len(conf)), replace=False))
    gfile, afile = root / "stand_games.txt", root / "stand_anchors.txt"
    gids = sorted({int(anc.game[i]) for i in sel})
    local = {g: j for j, g in enumerate(gids)}
    gfile.write_text("\n".join(" ".join(games[g]["moves"]) for g in gids) + "\n")
    afile.write_text("\n".join(f"{local[int(anc.game[i])]} {int(anc.ply[i])}" for i in sel) + "\n")
    t0 = time.perf_counter()
    lines = spec["stand_rust"](str(gfile), str(afile))
    say(f"PART A rust side: the keeper of layer 2 walked under the support rule along {len(gids)} games, {len(sel)} anchors, {time.perf_counter() - t0:.1f} s")
    kept: dict = {}
    stood: dict = {}
    asked = None
    for ln in lines:
        if ln.startswith("S "):
            head, rest = ln.split(" ", 4)[:4], ln.split(" ", 4)[4]
            g, t, h = int(head[1]), int(head[2]), int(head[3])
            a, _sep, b = rest.partition(" | ")
            kept[(g, t, h)] = set(x for x in a.split(",") if x)
            stood[(g, t, h)] = set(x for x in b.strip().split(",") if x)
        elif ln.startswith("ASKED"):
            asked = [int(x) for x in ln.split()[1:]]
    # the units: the rows (what a unit bears on, where it may move) kept against stood
    n_units = int(sum(tab.units[anc.pidx[i]] for i in sel))
    for h in (1, 2):
        ks = [(k, v) for k, v in kept.items() if k[2] == h]
        n_alive = sum(len(stood[k]) for k, _ in ks)
        n_pred = sum(len(v) for _k, v in ks)
        n_wrong = sum(len(v - stood[k]) for k, v in ks)
        say(f"A UNITS {h} ply{'s' if h > 1 else ''}: of {n_units} units at the {len(sel)} anchors the support rule predicts the rows of {n_pred} ({100 * n_pred / max(1, n_units):.1f} pct) to stand; the rows of {n_alive} ({100 * n_alive / max(1, n_units):.1f} pct) stand in fact; "
            f"predicted and not standing (wrong): {n_wrong}")
    say(f"A keeper's own count of units asked again against the reading of the rule: {asked[2]} of {asked[1]} tempi differ over {asked[0]} games (must be none)")
    # the instances: matched on the python graph
    model = GL.model(spec["game"], spec["variant"])
    kinds = kinds_of(model)
    goal = G2M.goal_kind_of(spec["variant"])
    key_bytes = [bytes.fromhex(k["bytes"]) for k in tab.keys]
    jobs = []
    for j, i in enumerate(sel):
        g, t = int(anc.game[i]), int(anc.ply[i])
        which = [k for k in range(tab.K) if tab.US[anc.row[i], k] or tab.TH[anc.row[i], k]]
        loc = local[g]
        jobs.append((j, games[g]["moves"], t, which, {h: kept[(loc, t, h)] for h in (1, 2) if (loc, t, h) in kept}))
    jobs = [x for x in jobs if len(x[4]) == 2]
    closed = [x for x in jobs if not tab.open[anc.pidx[sel[x[0]]] + 2] or not tab.open[anc.pidx[sel[x[0]]] + 1]]
    jobs = [x for x in jobs if x not in closed]
    say(f"A the anchors whose position one or two plies on has no side to move (the game is over there: the engine's graph holds no relation of a side to move, the keeper's rows are not cleared) are left out of the instances: {len(closed)} of {len(closed) + len(jobs)}; "
        f"a first run that kept them found 120 instances predicted to stand that did not, all at one such anchor (the position two plies on was the game's end)")
    t1 = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_stand_init, initargs=(spec["variant"], spec["game"], goal, key_bytes, kinds)) as pool:
        res = pool.map(_stand_job, jobs, chunksize=2)
    say(f"PART A python side: the instances of the patterns that hold at {len(jobs)} anchors matched at t, t+1 and t+2 (graph_layer2_match.match_binds): {time.perf_counter() - t1:.1f} s")
    through = [any(a[0] == "through" for a in p.atoms) for p in (L2.decode(b) for b in key_bytes)]
    for h in (1, 2):
        tot = {k: sum(r["h"][h]["counts"][k] for r in res) for k in ("instances", "predicted", "stood", "both", "wrong")}
        wrong = [(r["h"][h]["text"], w) for r in res for w in r["h"][h]["wrong"]]
        by_through = Tally(through[w[0]] for _t, w in wrong)
        wrong_anchors = [r for r in res if r["h"][h]["wrong"]]
        in_borne = sum(len(r["h"][h]["wrong"]) for r in wrong_anchors if r["h"][h]["mover_borne"])
        say(f"A WRONG {h}: the {len(wrong)} wrong instances sit at {len(wrong_anchors)} of {len(res)} anchors; at {sum(1 for r in wrong_anchors if r['h'][h]['mover_borne'])} of them the goal unit of the side to move at t+{h} is borne on (instances there: {in_borne}); "
            f"anchors in all where it is borne on at t+{h}: {sum(1 for r in res if r['h'][h]['mover_borne'])}; distinct patterns among the wrong {len({w[0] for _t, w in wrong})}")
        say(f"A INSTANCES {h} ply{'s' if h > 1 else ''}: {tot['instances']} instances of patterns at {len(jobs)} anchors; predicted to stand {tot['predicted']} ({100 * tot['predicted'] / max(1, tot['instances']):.1f} pct); stand in fact {tot['stood']} "
            f"({100 * tot['stood'] / max(1, tot['instances']):.1f} pct); of the standing ones predicted {100 * tot['both'] / max(1, tot['stood']):.1f} pct; WRONG predictions (predicted to stand, did not): {tot['wrong']}; wrong where the pattern has a through atom {by_through[True]}, other {by_through[False]}")
        for txt, (k, side, tup) in wrong[:5]:
            say(f"A WRONG {h}: position text {txt}; pattern {tab.keys[k]['id']} ({L2.plain_words(key_bytes and L2.decode(key_bytes[k]), kinds)}) side {'to move' if side == 0 else 'other'} units {list(tup)}")
    (root / "stand_result.json").write_text(json.dumps({"anchors": len(jobs)}))
