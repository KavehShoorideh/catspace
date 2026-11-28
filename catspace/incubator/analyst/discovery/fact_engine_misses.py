"""PLAN 79.61 PART E (SYSTEM_SPEC 11 last block; ledger row 61): WHERE THE MISSES SIT. Game-free (the game is handed in as the spec of fact_engine_measure).
INTERFACE. misses(spec, root, say) -> None. Takes the table, the anchors, the depth-0 fits of part B (fits_d0.npz, written by fact_engine_measure.predict) and reads each CONFIRM anchor once. For each CONFIRM anchor whose position two plies on is in the record:
the MISS = the mean log loss, over the pattern facts, of the sparse fit's 2-ply prediction of those facts (the fit of depth 0 chosen on FIND). Prints the spread of the miss; two tables of the high-miss positions (the top tenth of the miss) against the rest and
against the base rate: (1) a unit is taken within the next four plies (the number of units is lower four plies on), (2) the goal unit of a side is borne on at some ply of the next four (read from the size-one pattern of the mined set whose unit is the goal unit
of its side and is borne on by a unit of the other side, if the mined set holds one); and forty positions, the twenty with the highest miss and the twenty with the lowest, each as the engine's own position text with the moves so far, what was predicted and what
happened. Called by scripts/facts_engine_print.py `misses`."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from catspace.incubator.analyst.discovery import fact_engine as FE
from catspace.incubator.analyst.discovery import fact_engine_measure as FM
from catspace.incubator.analyst.discovery import fact_engine_predict as FP
from catspace.incubator.analyst.discovery import graph_layer1 as GL
from catspace.incubator.analyst.discovery import graph_layer2 as L2

HIGH = 0.10                      # the share of positions called high-miss (the top tenth)
CASES = 20


def goal_borne_patterns(tab: FE.Table) -> list:
    """The mined size-one patterns of level 1 that say a unit of one side bears on the goal unit of the other, as (index, own): `own` True when the pattern is counted for the side whose goal unit is borne on (the pattern says 'a unit of theirs bears on my goal
    unit'), False when it is counted for the side that bears (a pattern and its mirror are one concept, so the mined one may stand either way)."""
    out = []
    for i, k in enumerate(tab.keys):
        p = L2.decode(bytes.fromhex(k["bytes"]))
        if p.size == 1 and p.level == 1 and p.atoms[0][0] == "bear" and p.atoms[0][2] == "u":
            a, t = p.atoms[0][1], p.atoms[0][3]
            if p.goal[t] and p.sides[t] != p.sides[a]:
                out.append((i, bool(p.sides[t])))
    return out


def within4(tab: FE.Table, anc: FE.Anchors, ks: list, side_of_anchor: bool) -> np.ndarray:
    """Whether, at some ply t+1..t+4 inside the record, the goal unit of S (side_of_anchor) or of O is borne on (a pattern of `ks` says so)."""
    n_g = np.array([tab.games[g]["n"] for g in anc.game])
    hit = np.zeros(len(anc), bool)
    for j in range(1, 5):
        ok = anc.ply + j <= n_g
        rr = np.where(ok, anc.row + j, anc.row)
        for idx, own in ks:
            us = np.asarray(tab.US[rr][:, idx].todense()).ravel() > 0
            th = np.asarray(tab.TH[rr][:, idx].todense()).ravel() > 0
            counted_for_S = us if j % 2 == 0 else th           # the pattern's count for S at t + j
            counted_for_O = th if j % 2 == 0 else us
            # S's goal is borne on: the pattern counted for S when it is `own`, for O when it is not
            s_goal = counted_for_S if own else counted_for_O
            o_goal = counted_for_O if own else counted_for_S
            hit |= ok & (s_goal if side_of_anchor else o_goal)
    return hit


def misses(spec: dict, root: Path, say) -> None:
    import cs_engine as CE
    tab = FM.load_table(root)
    games = FM.load_games(root)
    anc = FM.anchors_of(root)
    model = GL.model(spec["game"], spec["variant"])
    kinds = FM.kinds_of(model)
    K = tab.K
    fp = FM.parts_of(tab, anc)
    ac = anc.take(~fp)
    z = np.load(root / "fits_d0.npz")
    keep0 = z["keep0"]
    npat = len(keep0)
    fit = FE.Fit(z["W2"], z["lam2"], np.zeros(1), {})
    X0full = FE.facts_now(tab, ac)
    X0c = X0full[:, keep0]
    lc = FP.later_kept(tab, ac, 2, X0full, keep0, K)
    v = lc.valid
    P = FE.predict(fit, X0c)
    pat = np.arange(npat)
    loss = FE.logloss(P[:, pat], lc.Y[:, pat].astype(np.float32))
    miss = loss.mean(1)
    base = FE.base_chance(lc.Y[:, pat], v)
    base_miss = FE.logloss(np.broadcast_to(base, loss.shape), lc.Y[:, pat].astype(np.float32)).mean(1)
    mv = miss[v]
    q = np.percentile(mv, [0, 10, 25, 50, 75, 90, 99, 100])
    say(f"E MISS of the 2-ply prediction of the pattern facts (mean log loss over the {npat} facts, depth 0 fit of part B) on {int(v.sum())} CONFIRM anchors: minimum {q[0]:.4f}, 10th pct {q[1]:.4f}, quartiles {q[2]:.4f} {q[3]:.4f} {q[4]:.4f}, 90th pct {q[5]:.4f}, 99th pct {q[6]:.4f}, maximum {q[7]:.4f}; "
        f"the base rate's miss on the same anchors: mean {base_miss[v].mean():.4f}; the fit's mean {mv.mean():.4f}")
    thr = np.percentile(mv, 100 * (1 - HIGH))
    high = v & (miss >= thr)
    rest = v & ~high
    n_g = np.array([tab.games[g]["n"] for g in ac.game])
    ok4 = ac.ply + 4 <= n_g
    u0, u4 = tab.units[ac.pidx], tab.units[np.where(ok4, ac.pidx + 4, ac.pidx)]
    taken = ok4 & (u4 < u0)
    base_all = taken[v & ok4].mean()
    say(f"E TABLE 1, a unit is taken within the next four plies (the number of units falls): base rate over all {int((v & ok4).sum())} anchors {100 * base_all:.1f} pct; HIGH-miss anchors (top {int(100 * HIGH)} pct, {int((high & ok4).sum())}): "
        f"{100 * taken[high & ok4].mean():.1f} pct; the rest ({int((rest & ok4).sum())}): {100 * taken[rest & ok4].mean():.1f} pct; of the anchors where a unit is taken, {100 * taken[high & ok4].sum() / max(1, taken[v & ok4].sum()):.1f} pct are high-miss")
    ks = goal_borne_patterns(tab)
    if ks:
        s_hit, o_hit = within4(tab, ac, ks, True), within4(tab, ac, ks, False)
        for nm, hit in (("the goal unit of the side to move", s_hit), ("the goal unit of the other side", o_hit), ("the goal unit of either side", s_hit | o_hit)):
            say(f"E TABLE 2, {nm} is borne on at some ply of the next four (read from {len(ks)} mined pattern(s) of that form): base rate {100 * hit[v & ok4].mean():.1f} pct; HIGH-miss anchors {100 * hit[high & ok4].mean():.1f} pct; the rest {100 * hit[rest & ok4].mean():.1f} pct")
    else:
        say("E TABLE 2: the mined set holds no size-one pattern of the form 'a unit of the other side bears on the goal unit of the counted side' at level 1; not read")
    # the forty positions
    idx = np.flatnonzero(v)
    order = idx[np.argsort(miss[idx], kind="stable")]
    chosen = [("HIGHEST", i) for i in order[::-1][:CASES]] + [("LOWEST", i) for i in order[:CASES]]
    for rank, (lab, i) in enumerate(chosen, 1):
        g, t = int(ac.game[i]), int(ac.ply[i])
        gm = games[g]["moves"]
        text = CE.state(spec["variant"], None, gm[:t])[0]
        pi = P[i][:npat]
        y2 = lc.Y[i, pat]
        lo = loss[i]
        wrong = np.argsort(-lo)[:3]
        sure = np.argsort(np.abs(pi - 0.5))[::-1]
        sure = [j for j in sure if (pi[j] > 0.5) == bool(y2[j])][:2]
        pred_txt = "; ".join(f"{FM.words(tab.keys, int(keep0[j]), K, kinds)}: predicted {pi[j]:.2f}, " + ("held" if y2[j] else "did not hold") for j in wrong)
        ok_txt = "; ".join(f"{FM.words(tab.keys, int(keep0[j]), K, kinds)}: predicted {pi[j]:.2f}, " + ("held" if y2[j] else "did not hold") for j in sure)
        nxt = gm[t:t + 2]
        u_now, u_two = int(tab.units[ac.pidx[i]]), int(tab.units[ac.pidx[i] + 2])
        say(f"E CASE {lab} {rank if lab == 'HIGHEST' else rank - CASES}: miss {miss[i]:.4f} (the base rate's {base_miss[i]:.4f}); position text (the side to move first): {text}; moves so far, last six: {' '.join(gm[max(0, t - 6):t])}; "
            f"then played {' '.join(nxt)}; units {u_now} then {u_two}; the 2-ply prediction missed most: {pred_txt}; predicted well: {ok_txt}")
