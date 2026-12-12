"""Shared reading of the units: exact unions of subtrees, truth tables of statements, the score of a flag.

EXPERIMENT ONLY. A flag is a yes/no over the units: "this move would be cut before it is searched".
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from catspace.io import paths
from catspace.incubator.analyst.experiments.sf_prune import relations

LOST, MATTERED, NEITHER = 0, 1, 2


def base_dir() -> Path:
    return Path(paths.experiment("sf_prune_headroom", "x")).parent


class Units:
    def __init__(self, name: str):
        with open(base_dir() / name, "rb") as fh:
            u = pickle.load(fh)
        self.u = u
        off = u["root"] * 10**12
        self.s = u["start"] + off
        self.e = u["end"] + off
        self.cost = u["end"] - u["start"]
        self.label = u["label"]
        self.count_ok = u["count_ok"].astype(bool)
        self.split = u["split"]
        self.n = len(self.label)
        self.lost = self.label == LOST
        self.mattered = self.label == MATTERED
        # the target: lost moves whose outermost lost move the exchange count calls fine
        idx = np.where(self.lost)[0]
        o = idx[np.lexsort((-self.e[idx], self.s[idx]))]
        run = np.maximum.accumulate(self.e[o])
        outer = np.ones(len(o), bool)
        outer[1:] = self.s[o][1:] >= run[:-1]
        outer_id = np.maximum.accumulate(np.where(outer, np.arange(len(o)), 0))
        self.target = np.zeros(self.n, bool)
        self.target[o] = self.count_ok[o[outer_id]]

    def opened(self, split: int | None = None) -> int:
        rn = self.u["root_nodes"]
        return int(rn.sum() if split is None else rn[self.u["root_split"] == split].sum())

    def union(self, mask: np.ndarray) -> int:
        idx = np.where(mask)[0]
        if not len(idx):
            return 0
        o = idx[np.lexsort((-self.e[idx], self.s[idx]))]
        ss, ee = self.s[o], self.e[o]
        run = np.maximum.accumulate(ee)
        outer = np.ones(len(o), bool)
        outer[1:] = ss[1:] >= run[:-1]
        return int((ee[outer] - ss[outer]).sum())

    def _seg_any(self, hit: np.ndarray, off: np.ndarray) -> np.ndarray:
        lens = np.diff(off)
        r = np.logical_or.reduceat(np.append(hit, False), off[:-1])
        r[lens == 0] = False
        return r

    def own_any(self, want: int, forbid: int = 0) -> np.ndarray:
        m = self.u["own"]
        return self._seg_any(((m & want) == want) & ((m & forbid) == 0), self.u["own_off"])

    def enemy_any(self, want: int, forbid: int = 0) -> np.ndarray:
        m = self.u["enemy"]
        return self._seg_any(((m & want) == want) & ((m & forbid) == 0), self.u["enemy_off"])

    def literal(self, name: str) -> np.ndarray:
        u = self.u
        return {
            "always": np.ones(self.n, bool),
            "capture": u["capture"] == 1,
            "not_capture": u["capture"] == 0,
            "count_ok": u["count_ok"] == 1,
            "count_not_ok": u["count_ok"] == 0,
            "ends_in_one": u["ends_in_one"] == 1,
            "not_ends_in_one": u["ends_in_one"] == 0,
            "attacks_king": u["attacks_king"] == 1,
            "not_attacks_king": u["attacks_king"] == 0,
        }[name]

    def score(self, flag: np.ndarray, within: np.ndarray | None = None) -> dict:
        """What cutting the flagged moves would have done, counted on the moves in `within`."""
        f = flag if within is None else flag & within
        return {
            "flagged": int(f.sum()),
            "flagged_lost": int((f & self.lost).sum()),
            "flagged_neither": int((f & (self.label == NEITHER)).sum()),
            "flagged_mattered": int((f & self.mattered).sum()),
            "saved_target": self.union(f & self.target),
            "saved_lost": self.union(f & self.lost),
            "saved_failed": self.union(f & ~self.mattered),
            "under_wrong": self.union(f & self.mattered),
        }


def print_score(name: str, sc: dict, opened: int, target_total: int) -> None:
    fl = sc["flagged"]
    wrong = 100.0 * sc["flagged_mattered"] / fl if fl else 0.0
    print(f"OBS {name} flagged {fl} moves: lost {sc['flagged_lost']}, neither {sc['flagged_neither']}, "
          f"mattered {sc['flagged_mattered']} ({wrong:.1f} percent of flagged are wrong flags)")
    print(f"OBS {name} saved_target {sc['saved_target']} positions = {100.0 * sc['saved_target'] / opened:.2f} percent of opened "
          f"= {100.0 * sc['saved_target'] / target_total if target_total else 0:.1f} percent of the target")
    print(f"OBS {name} saved_any_failed_move {sc['saved_failed']} positions = {100.0 * sc['saved_failed'] / opened:.2f} percent of opened; "
          f"under_wrong_flags {sc['under_wrong']} positions = {100.0 * sc['under_wrong'] / opened:.2f} percent of opened")


def bits(props: list[str], names: list[str]) -> int:
    return sum(1 << props.index(n) for n in names)


OWN = relations.OWN_PROPS
ENEMY = relations.ENEMY_PROPS
