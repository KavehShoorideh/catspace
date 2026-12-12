"""Does a duty found at a position still stand two plies down its tree? A measurement.

EXPERIMENT ONLY. duties.py follows duties along the moves a game actually took. A reading visits every move, not
only the played one, so this asks the same thing over the tree: at a sampled position, for every legal move of the
side to move and REPLIES random replies to each, are the duties found at the root found again at the position
reached (the same side to move, not in check)? It also counts the duties there that were not at the root, which
is the finding that carrying does not save.

Usage: python -m catspace.incubator.analyst.experiments.duty_persist.tree --run duties_5000.json --positions 1500
"""
from __future__ import annotations

import argparse
import os
import json
import random
import time
from collections import Counter
from multiprocessing import Pool

import chess

from catspace.io import paths
from catspace.incubator.analyst.experiments.duty_persist.duties import KINDS, duties, step_ids

REPLIES = 3     # invented: random replies read to each move


def one(job: tuple[int, str]) -> Counter:
    index, fen = job
    rng = random.Random(index)
    board = chess.Board(fen)
    c = Counter()
    if board.is_check():
        return c
    root_ids = list(range(64))
    root, _, _ = duties(board, root_ids)
    if not root:
        return c
    c["positions"] += 1
    for m in list(board.legal_moves):
        moved = root_ids[m.from_square]
        ids1 = list(root_ids)
        step_ids(board, m, ids1)
        board.push(m)
        replies = sorted(board.legal_moves, key=lambda x: x.uci())
        rng.shuffle(replies)
        for r in replies[:REPLIES]:
            ids2 = list(ids1)
            step_ids(board, r, ids2)
            board.push(r)
            if not board.is_check() and not board.is_game_over():
                here, _, _ = duties(board, ids2)
                c["nodes"] += 1
                for key in root:
                    uid, kind, vid = key
                    who = "moved" if uid == moved or vid == moved else "stayed"
                    c[f"{kind}_{who}_asked"] += 1
                    c[f"{kind}_{who}_stands"] += 1 if key in here else 0
                for key in here:
                    c[f"{key[1]}_at_node"] += 1
                    c[f"{key[1]}_new_at_node"] += 0 if key in root else 1
            board.pop()
        board.pop()
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="duties_5000.json")
    ap.add_argument("--positions", type=int, default=1500)
    args = ap.parse_args()
    with open(paths.experiment("duty_persist", args.run)) as fh:
        fens = [s["fen"] for s in json.load(fh)["samples"]][:args.positions]
    print(f"OBS positions asked {len(fens)} replies read to each move {REPLIES}", flush=True)
    t0 = time.time()
    c = Counter()
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(one, list(enumerate(fens)), chunksize=4), 1):
            c.update(r)
            if i % 250 == 0 or i == len(fens):
                print(f"progress {i} of {len(fens)} seconds {time.time() - t0:.0f}", flush=True)
    print(f"OBS positions with a duty {c['positions']} positions reached two plies down {c['nodes']} seconds {time.time() - t0:.0f}")
    for k in KINDS:
        for who, text in (("stayed", "neither its unit nor the guarded unit made the move"), ("moved", "its unit or the guarded unit made the move")):
            a, s = c[f"{k}_{who}_asked"], c[f"{k}_{who}_stands"]
            if a:
                print(f"OBS kind {k} where {text}: asked {a} still stands {s} share {s / a:.4f}")
        a = c[f"{k}_stayed_asked"] + c[f"{k}_moved_asked"]
        s = c[f"{k}_stayed_stands"] + c[f"{k}_moved_stands"]
        n, new = c[f"{k}_at_node"], c[f"{k}_new_at_node"]
        if a and n:
            print(f"OBS kind {k} all moves: asked {a} still stands {s} share {s / a:.4f} ; duties at the positions reached {n} not at the root {new} share {new / n:.4f}")


if __name__ == "__main__":
    main()
