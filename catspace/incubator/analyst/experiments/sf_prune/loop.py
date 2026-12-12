"""Step 4: the fact-inventing loop with no language model.

EXPERIMENT ONLY (docs/IDEAS.md, "When to stop reading replies"). Nothing in the engine reads this.

Each cycle: describe every logged move with the current facts; group moves with one description; find the
groups that hold both outcomes (a contradiction: the facts cannot tell these moves apart); for each of the
ten largest, try every small combination of the base relations as a new fact and keep the one that best
separates the group, if it also separates the group's held-out moves and changes at least three other
groups. Stop when a cycle keeps no fact.

A candidate fact is:  (some own unit has up to three of the own statements)
                      and (no unit of the other side has up to two of the enemy statements)   [optional]
                      and (one statement about the move)                                      [optional]

At the end the facts are read as cuts: a description is a cut where, on the fitting moves, at most a given
share of its moves mattered; the cuts are scored on the test positions only.

Usage: python -m catspace.incubator.analyst.experiments.sf_prune.loop --units units_d20.pkl --positive lost|failed
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from catspace.incubator.analyst.experiments.sf_prune import relations
from catspace.incubator.analyst.experiments.sf_prune.hand_facts import hand_facts
from catspace.incubator.analyst.experiments.sf_prune.score import ENEMY, MATTERED, OWN, Units, base_dir, print_score

MIN_SIDE = 5            # a contradiction needs this many moves of each outcome
GROUPS_PER_CYCLE = 10
TRIES_PER_GROUP = 5     # best candidates by train gain that go on to the held-out test
MIN_GAIN_SHARE = 0.05   # train gain as a share of the group's own uncertainty
CARRY_OVER = 0.5        # held-out gain as a share of the train gain
OTHER_GROUPS = 3
MAX_CYCLES = 30
GAIN_SAMPLE = 40000     # most train moves of one group used to rank the candidates
CUT_SUPPORT = 20        # least fitting moves in a description for it to be a cut
CUT_SHARES = [0.0, 0.02, 0.10]


def entropy(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Bits of the two-outcome label, times the count (so parts add)."""
    t = p + n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log2(t / p), 0.0)
        b = np.where(n > 0, n * np.log2(t / n), 0.0)
    return a + b


def gain(p1, n1, p, n):
    return entropy(p, n) - entropy(p1, n1) - entropy(p - p1, n - n1)


class Candidates:
    def __init__(self, u: Units):
        self.u = u
        t0 = time.time()
        self.own = np.stack([u.own_any(c) for c in relations.OWN_CONJ]).astype(np.uint8)
        self.enemy_free = np.stack([np.ones(u.n, bool)] + [~u.enemy_any(c) for c in relations.ENEMY_CONJ]).astype(np.uint8)
        self.lit = np.stack([u.literal(name) for name in relations.LITERALS]).astype(np.uint8)
        self.shape = (len(self.own), len(self.enemy_free), len(self.lit))
        print(f"OBS loop candidates {self.shape[0] * self.shape[1] * self.shape[2]} "
              f"(own {self.shape[0]} x enemy {self.shape[1]} x move {self.shape[2]}), tables in {time.time() - t0:.1f} seconds")

    def truth(self, cid: tuple[int, int, int], idx: np.ndarray | None = None) -> np.ndarray:
        i, j, k = cid
        if idx is None:
            return (self.own[i] & self.enemy_free[j] & self.lit[k]).astype(bool)
        return (self.own[i, idx] & self.enemy_free[j, idx] & self.lit[k, idx]).astype(bool)

    def name(self, cid: tuple[int, int, int]) -> str:
        i, j, k = cid
        s = "some own unit is " + relations.conj_name(relations.OWN_CONJ[i], OWN)
        if j:
            s += "; no unit of the other side is " + relations.conj_name(relations.ENEMY_CONJ[j - 1], ENEMY)
        if k:
            s += "; move is " + relations.LITERALS[k]
        return s

    def size(self, cid: tuple[int, int, int]) -> int:
        i, j, k = cid
        return bin(relations.OWN_CONJ[i]).count("1") + (bin(relations.ENEMY_CONJ[j - 1]).count("1") if j else 0) + (1 if k else 0)

    def gains(self, idx: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Train gain of every candidate on the moves `idx` (pos = 1 for the positive outcome)."""
        a = self.own[:, idx].astype(np.float32)
        m = (self.enemy_free[:, idx][:, None, :] & self.lit[:, idx][None, :, :]).reshape(-1, len(idx)).astype(np.float32)
        p1 = (a @ (m * pos.astype(np.float32)).T).astype(np.float64)
        n1 = (a @ (m * (1 - pos).astype(np.float32)).T).astype(np.float64)
        p, n = float(pos.sum()), float(len(pos) - pos.sum())
        return gain(p1, n1, p, n).reshape(self.shape)


def group_key(base: np.ndarray, facts: list[np.ndarray]) -> np.ndarray:
    key = base.copy()
    for f in facts:
        key = key * 2 + f.astype(np.int64)
    return np.unique(key, return_inverse=True)[1]


def measure(g: np.ndarray, pos: np.ndarray, learn: np.ndarray, where: np.ndarray) -> dict:
    sel = learn & where
    gs, ps = g[sel], pos[sel]
    ng = int(g.max()) + 1
    p = np.bincount(gs, weights=ps, minlength=ng)
    n = np.bincount(gs, weights=1 - ps, minlength=ng)
    mixed = (p > 0) & (n > 0)
    total = float(sel.sum())
    return {
        "contradiction_rate": float((p + n)[mixed].sum() / total),
        "uncertainty_bits": float(entropy(p, n).sum() / total),
        "groups": int(((p + n) > 0).sum()),
    }


def evaluate_cuts(u: Units, name: str, g: np.ndarray) -> list[dict]:
    fit = u.split < 2
    test = u.split == 2
    ng = int(g.max()) + 1
    n_all = np.bincount(g[fit], minlength=ng)
    n_mat = np.bincount(g[fit], weights=u.mattered[fit], minlength=ng)
    opened = u.opened(2)
    target_total = u.union(u.target & test)
    out = []
    for share in CUT_SHARES:
        cut = (n_all >= CUT_SUPPORT) & (n_mat <= share * n_all)
        sc = u.score(cut[g], test)
        sc.update({"vocabulary": name, "mattered_share_allowed": share, "cut_descriptions": int(cut.sum())})
        print(f"OBS cuts {name} allowed_mattered_share {share:.2f}: {int(cut.sum())} cut descriptions of {int((n_all > 0).sum())}")
        print_score(f"cuts {name} share {share:.2f} TEST", sc, opened, target_total)
        out.append(sc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="units_d20.pkl")
    ap.add_argument("--positive", choices=["lost", "failed"], default="lost")
    args = ap.parse_args()
    t0 = time.time()
    u = Units(args.units)
    tag = f"loop_{args.positive}"
    pos_mask = u.lost if args.positive == "lost" else ~u.mattered
    learn = pos_mask | u.mattered
    pos = pos_mask.astype(np.float64)
    train, val = u.split == 0, u.split == 1
    print(f"OBS {tag} moves {u.n}; learning moves {int(learn.sum())}: positive {int(pos_mask.sum())}, mattered {int(u.mattered.sum())}")

    start_id = np.unique(np.array([repr(s) for s in u.u["start_desc"]]), return_inverse=True)[1].astype(np.int64)
    base = start_id * 2 + u.count_ok.astype(np.int64)
    cands = Candidates(u)

    facts: list[np.ndarray] = []
    kept: list[dict] = []
    seen: set[tuple[int, int, int]] = set()
    log = []
    g = group_key(base, facts)
    m0 = measure(g, pos, learn, val)
    print(f"OBS {tag} cycle 0 facts 0: validation contradiction_rate {100 * m0['contradiction_rate']:.1f} percent, "
          f"uncertainty {m0['uncertainty_bits']:.4f} bits, groups {m0['groups']}")
    log.append({"cycle": 0, **m0, "facts": 0})

    for cycle in range(1, MAX_CYCLES + 1):
        ng = int(g.max()) + 1
        sel = learn & train
        p = np.bincount(g[sel], weights=pos[sel], minlength=ng)
        n = np.bincount(g[sel], weights=1 - pos[sel], minlength=ng)
        smaller = np.minimum(p, n)
        order = [int(x) for x in np.argsort(-smaller) if smaller[x] >= MIN_SIDE][:GROUPS_PER_CYCLE]
        added = 0
        tried = 0
        for gid in order:
            idx_tr = np.where(sel & (g == gid))[0]
            idx_va = np.where(learn & val & (g == gid))[0]
            h_tr = float(entropy(np.array(p[gid]), np.array(n[gid])))
            idx_g = idx_tr if len(idx_tr) <= GAIN_SAMPLE else np.random.default_rng(0).choice(idx_tr, GAIN_SAMPLE, replace=False)
            gains_tr = cands.gains(idx_g, pos[idx_g]) * (len(idx_tr) / len(idx_g))
            flat = np.argsort(-gains_tr, axis=None)[: TRIES_PER_GROUP * 20]
            best = None
            tries = 0
            for f in flat:
                cid = tuple(int(x) for x in np.unravel_index(f, cands.shape))
                if cid in seen:
                    continue
                g_tr = float(gains_tr[cid])
                if g_tr < MIN_GAIN_SHARE * h_tr or tries >= TRIES_PER_GROUP:
                    break
                tries += 1
                tried += 1
                tv = cands.truth(cid, idx_va)
                pv = pos[idx_va]
                g_va = float(gain(np.array(float((tv * pv).sum())), np.array(float((tv * (1 - pv)).sum())),
                                  float(pv.sum()), float(len(pv) - pv.sum()))) if len(idx_va) else 0.0
                # per move, so the two sets compare
                rate_tr, rate_va = g_tr / len(idx_tr), (g_va / len(idx_va) if len(idx_va) else 0.0)
                full = cands.truth(cid)
                ones = np.bincount(g[sel], weights=full[sel], minlength=ng)
                size = p + n
                others = int(((ones > 0) & (ones < size)).sum()) - 1
                ok = rate_va >= CARRY_OVER * rate_tr and others >= OTHER_GROUPS
                if ok and (best is None or (rate_va, -cands.size(cid)) > (best["rate_va"], -best["size"])):
                    best = {"cid": cid, "rate_tr": rate_tr, "rate_va": rate_va, "others": others, "size": cands.size(cid)}
            top = tuple(int(x) for x in np.unravel_index(flat[0], cands.shape))
            print(f"OBS {tag} cycle {cycle} group of {int(p[gid])} positive and {int(n[gid])} mattered train moves: best candidate "
                  f"[{cands.name(top)}] removes {100 * float(gains_tr[top]) / h_tr if h_tr else 0:.1f} percent of the group's uncertainty; "
                  f"{tries} candidates passed the train floor, kept {'one' if best is not None else 'none'}")
            if best is not None:
                cid = best["cid"]
                seen.add(cid)
                facts.append(cands.truth(cid))
                rec = {"cycle": cycle, "group": gid, "group_positive": int(p[gid]), "group_mattered": int(n[gid]),
                       "fact": cands.name(cid), "train_gain_bits_per_move": best["rate_tr"],
                       "validation_gain_bits_per_move": best["rate_va"], "other_groups_changed": best["others"],
                       "share_true": float(facts[-1].mean())}
                kept.append(rec)
                added += 1
                print(f"OBS {tag} cycle {cycle} KEPT [{rec['fact']}] from a group of {rec['group_positive']} positive and "
                      f"{rec['group_mattered']} mattered train moves: gain {rec['train_gain_bits_per_move']:.4f} bits per move on train, "
                      f"{rec['validation_gain_bits_per_move']:.4f} on validation, true for {100 * rec['share_true']:.1f} percent of moves")
        g = group_key(base, facts)
        m = measure(g, pos, learn, val)
        print(f"OBS {tag} cycle {cycle} facts {len(facts)} (kept {added} of {tried} tried in {len(order)} groups): validation "
              f"contradiction_rate {100 * m['contradiction_rate']:.1f} percent, uncertainty {m['uncertainty_bits']:.4f} bits, "
              f"groups {m['groups']}, {time.time() - t0:.0f} seconds so far")
        log.append({"cycle": cycle, **m, "facts": len(facts)})
        if not added:
            break

    print(f"OBS {tag} stopped after cycle {log[-1]['cycle']} with {len(facts)} facts")
    cuts = evaluate_cuts(u, f"{tag} start_only", group_key(base, []))
    cuts += evaluate_cuts(u, f"{tag} start_plus_hand", group_key(base, list(hand_facts(u).values())))
    cuts += evaluate_cuts(u, f"{tag} start_plus_loop", g)
    out = base_dir() / f"{tag}.json"
    out.write_text(json.dumps({"args": vars(args), "cycles": log, "kept": kept, "cuts": cuts}, indent=1))
    print(f"OBS wrote {out}; {time.time() - t0:.0f} seconds wall")


if __name__ == "__main__":
    main()
