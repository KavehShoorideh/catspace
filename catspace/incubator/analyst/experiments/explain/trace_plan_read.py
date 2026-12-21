"""WHERE THE PRESENT PLAYER LOSES, AND WHETHER A PROOF READ ALONG THE PLAN FINDS MORE THAN THE WIDE ONE (branch `explain`, 2026-12-21; SYSTEM_SPEC 9,
"THE PLAN DIRECTS THE READING"; Kaveh: "Look at a trace of a position and compare with what a human would think", then "If you know what to do,
do it"). A trace in sleep; OBS lines; it keeps nothing and decides no move.

(1) The expected score the player gave up (`claim_player_part.jsonl` against every move scored in `quiet_part.jsonl`), apart by the step that chose
    the move: a tactic played, one move alone, the best move shut out by the reader, the best move among the equal moves.
(2) On the largest falls among the equal moves: the proof-number search (`cs_threats.forced_plan`) asked for the mover at the position and for the
    other side after the move played, in the three kinds of the attacker's own moves (`mate.rs: Own`): `all` (the kind kept), `zone` (the moves
    that follow the plan on the squares of the other king), `plan` (on the targets of the side's wishes, `plan_wide.named`), each at the fuse
    asked now and at ten times it. THE TABLE THAT SETS THE DOOR `threats/limits.PROOF_OWN`.

Run: python -m catspace.incubator.analyst.experiments.explain.trace_plan_read [how many falls]. Who calls: nobody."""
import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import plan_wide as W
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths

FUSES = (TL.MATE_PROOF_POSITIONS, 10 * TL.MATE_PROOF_POSITIONS)
FLOORS = (0, 9, 5, 3, 1)   # 0 asks mate


def ask(b: chess.Board, own: str, fuse: int):
    """-> (the most proven for the side to move: 1000 mate, pawns, 0 nothing; positions; seconds)"""
    cs = R._rust()
    squares, t, opened = sorted({w["target"] for w in W.named(b, b.turn)}) if own == "plan" else [], time.time(), 0
    for floor in FLOORS:
        v, _, o = cs.forced_plan(b.fen(), b.turn, floor, fuse, own, squares, TL.PROOF_OWN_MOVES)
        opened += o
        if v == "proven":
            return (R.MATE if floor == 0 else floor), opened, time.time() - t
    return 0, opened, time.time() - t


def _position(job):
    fen, played = job
    b = chess.Board(fen)
    x = b.copy(stack=False)
    x.push(chess.Move.from_uci(played))
    return {(who, own, fuse): ask(y, own, fuse) for who, y in (("the mover", b), ("the other side after the move played", x)) if not y.is_game_over()
            for own in TL.PROOF_OWN_KINDS for fuse in FUSES}


def main() -> None:
    with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
        q = {(r["game"], r["ply"]): r for r in map(json.loads, f) if r["set"] == "games"}
    with open(paths.experiment("explain", "claim_player_part.jsonl")) as f:
        ch = [json.loads(line) for line in f]
    groups, falls = {}, []
    for c in ch:
        ex = {m["move"]: m["expected"] for m in q[(c["game"], c["ply"])]["moves"]}
        best = max(ex.values())
        loss = best - ex[c["move"]]
        if c["equal"] == 1:
            k = "a tactic played" if c["tactic"][0] - c["tactic"][1] > 0 else "one move alone"
        else:
            k = "the best move among the equal" if any(best - ex[u] <= L.QUIET_NEAR[0] for u in c["equals"]) else "the best move shut out"
        groups.setdefault(k, []).append(loss)
        if k == "the best move among the equal":
            falls.append((loss, c["fen"], c["move"]))
    total = sum(sum(v) for v in groups.values())
    print(f"OBS trace_plan_read: the player on {len(ch)} positions gave up {total:.1f} of expected score in all; by the step that chose: "
          + "; ".join(f"{k}: {len(v)} positions, {sum(v):.1f} given up, {sum(x for x in v if x > 0.2):.1f} of it in {sum(1 for x in v if x > 0.2)} falls above 0.2"
                      for k, v in sorted(groups.items(), key=lambda kv: -sum(kv[1]))))
    falls = sorted(falls, reverse=True)[:int(sys.argv[1]) if len(sys.argv) > 1 else 24]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p:
        it = p.imap_unordered(_position, [(fen, mv) for _, fen, mv in falls], chunksize=1)
        for _ in falls:
            out.append(it.next(timeout=1200))   # THE EXPIRY
    print(f"OBS trace_plan_read: the {len(out)} largest falls among the equal moves (each {falls[-1][0]:.2f} or more of expected score), the proof asked for "
          f"mate and for {FLOORS[1:]} pawns, {TL.PROOF_OWN_MOVES} own moves at most, in {time.time() - t:.0f} s on {os.cpu_count()} workers")
    for who in ("the mover", "the other side after the move played"):
        for fuse in FUSES:
            for own in TL.PROOF_OWN_KINDS:
                got = [r[(who, own, fuse)] for r in out if (who, own, fuse) in r]
                print(f"OBS trace_plan_read, {who}, own moves `{own}`, fuse {fuse}: something proven in {sum(1 for g in got if g[0])} of {len(got)}; "
                      f"positions made, median {np.median([g[1] for g in got]):.0f}; seconds, median {np.median([g[2] for g in got]):.2f}, most {max(g[2] for g in got):.1f}")


if __name__ == "__main__":
    main()
