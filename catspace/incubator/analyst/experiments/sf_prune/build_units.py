"""Step 1 (second half): turn the move logs into described, labeled units.

EXPERIMENT ONLY. Reads the logs written by headroom.py --log-name, joins each move with its place's end
line, labels it from the search's own result, describes it with relations.describe, and writes one pickle.

Labels, from the search itself:
  lost      the move failed low, its bound is at least 208 units under the standing evaluation, the mover
            was not attacked, and some other move of the place holds
  mattered  the move beat the window it was searched with (it raised the bound or cut)
  neither   the move failed low without losing that much

Usage: python -m catspace.incubator.analyst.experiments.sf_prune.build_units --log-name logs_d20 --run log_d20.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from catspace.io import paths
from catspace.incubator.analyst.experiments.sf_prune import relations

LOST, MATTERED, NEITHER = 0, 1, 2


def one_root(job: tuple[str, str]) -> dict:
    tag, path = job
    moves, holds = [], {}
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if p[0] == "E":
                holds[int(p[1])] = int(p[2])
            elif p[0] == "M" and len(p) == 20:
                moves.append(p)
    cache: dict[tuple[str, str], dict] = {}
    rows = []
    for p in moves:
        seq = int(p[1])
        if seq not in holds:
            continue
        fen = " ".join(p[2:8])
        uci = p[8]
        start, end, value, alpha, _beta, standing = (int(x) for x in p[9:15])
        attacked, _capture, count_ok, depth, ply = (int(x) for x in p[15:20])
        if value > alpha:
            label = MATTERED
        elif not attacked and value <= standing - 208 and holds[seq]:
            label = LOST
        else:
            label = NEITHER
        key = (" ".join(p[2:6]), uci)
        d = cache.get(key)
        if d is None:
            d = cache[key] = relations.describe(fen, uci)
        rows.append((fen, uci, start, end, label, count_ok, depth, ply, d))
    return {"tag": tag, "rows": rows, "distinct": len(cache)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-name", required=True)
    ap.add_argument("--run", required=True, help="the json headroom.py wrote for the logging run")
    ap.add_argument("--out", default="units.pkl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    base = Path(paths.experiment("sf_prune_headroom", "x")).parent
    run = json.loads((base / args.run).read_text())
    by_tag = {r["tag"]: r for r in run["rows"]}
    jobs = [(tag, str(base / args.log_name / (tag.replace(":", "_") + ".log"))) for tag in sorted(by_tag)]
    if args.limit:
        jobs = jobs[: args.limit]
    with Pool(os.cpu_count()) as pool:
        parts = pool.map(one_root, jobs, chunksize=1)

    tags = [p["tag"] for p in parts]
    order = sorted(tags)
    random.Random(0).shuffle(order)
    n = len(order)
    split_of = {t: (0 if i < 0.6 * n else 1 if i < 0.8 * n else 2) for i, t in enumerate(order)}

    cols = {k: [] for k in ["root", "start", "end", "label", "count_ok", "depth", "ply", "capture", "ends_in_one",
                            "attacks_king", "split"]}
    fens, ucis, starts, own, own_off, enemy, enemy_off = [], [], [], [], [0], [], [0]
    for ri, p in enumerate(parts):
        for fen, uci, start, end, label, count_ok, depth, ply, d in p["rows"]:
            cols["root"].append(ri)
            cols["start"].append(start)
            cols["end"].append(end)
            cols["label"].append(label)
            cols["count_ok"].append(count_ok)
            cols["depth"].append(depth)
            cols["ply"].append(ply)
            cols["capture"].append(d["capture"])
            cols["ends_in_one"].append(d["ends_in_one"])
            cols["attacks_king"].append(d["attacks_king"])
            cols["split"].append(split_of[p["tag"]])
            fens.append(fen)
            ucis.append(uci)
            starts.append(d["start"])
            own.extend(d["own"])
            own_off.append(len(own))
            enemy.extend(d["enemy"])
            enemy_off.append(len(enemy))
    out = {k: np.array(v, dtype=np.int64) for k, v in cols.items()}
    out.update({
        "tags": tags, "fen": fens, "uci": ucis, "start_desc": starts,
        "own": np.array(own, dtype=np.int32), "own_off": np.array(own_off, dtype=np.int64),
        "enemy": np.array(enemy, dtype=np.int32), "enemy_off": np.array(enemy_off, dtype=np.int64),
        "root_nodes": np.array([by_tag[t]["nodes"] for t in tags], dtype=np.int64),
        "root_own0": np.array([by_tag[t]["own0"] for t in tags], dtype=np.int64),
        "root_own1": np.array([by_tag[t]["own1"] for t in tags], dtype=np.int64),
        "root_split": np.array([split_of[t] for t in tags], dtype=np.int64),
    })
    path = base / args.out
    with open(path, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    lab = out["label"]
    print(f"OBS units {len(lab)} moves from {len(tags)} test positions, {sum(p['distinct'] for p in parts)} distinct "
          f"(position, move) pairs, {time.time() - t0:.1f} seconds wall")
    for name, code in [("lost", LOST), ("mattered", MATTERED), ("neither", NEITHER)]:
        print(f"OBS units label {name} {int((lab == code).sum())} moves")
    print(f"OBS units lost_and_count_fine {int(((lab == LOST) & (out['count_ok'] == 1)).sum())} moves")
    for s, name in enumerate(["train", "validation", "test"]):
        print(f"OBS units split {name} {int((out['root_split'] == s).sum())} test positions, {int((out['split'] == s).sum())} moves")
    print(f"OBS wrote {path}")


if __name__ == "__main__":
    main()
