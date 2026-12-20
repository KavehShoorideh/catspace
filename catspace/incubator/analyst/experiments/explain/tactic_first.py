"""THE TACTIC FIRST: DOES THE MOVER'S OWN TREE OF THREATS CHOOSE BETTER THAN THE SAFE MOVES AND THE CLAIMS (branch `explain`, 2026-12-20; SYSTEM_SPEC 9,
"TACTICS FIRST, GOAL REGRESSION WHERE THERE IS NONE"; Kaveh: "we need to look for tactics and if we cant use tactics then do goal regression"). A
measurement in sleep on the choices `claim_player.py` kept; it decides no move.

THE QUESTION. On every position the player chose in, the reader is asked the most the side to move obtains by a tree of its own threats
(the two questions of `claim_player.tactic`, the step the player itself takes behind `limits.PLAYER_TACTIC`, kept here apart). Where that is above the best of the safe moves, the first move
of the line replaces the move kept. Read beside it: what the other side then obtains by its own tree after that first move (two trees that cannot both
hold are a defect of the reader, counted here). The moves are judged by the outside program's score of every legal move (`quiet_part.jsonl`), as the
player was: near the best, and a class or more lost. No position is read again by the safe moves.

INTERFACE (written before the body).
  `python -m catspace.incubator.analyst.experiments.explain.tactic_first [read [n] | print]`   keeps `paths.experiment("explain", "tactic_first_part.jsonl")`.
Who calls: nobody. NOT IN IT, named: any other move of the same worth as the first of the line; the claims asked among several such moves.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import missed as M
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths


def _position(c: dict) -> dict:
    t = time.time()
    b = chess.Board(c["fen"])
    best = c["tactic"][0] - c["tactic"][1]
    stake, n, line, why = R.most_at_stake(b.copy(stack=False), b.turn)
    out = {"game": c["game"], "ply": c["ply"], "fen": c["fen"], "kept": c["move"], "best_safe": best, "stake": stake, "order": n,
           "line": [m.uci() for m in line], "why": why, "theirs": None}
    if line and stake > best:
        x = b.copy(stack=False)
        x.push(line[0])
        out["theirs"] = 0 if x.is_game_over() else R.most_at_stake(x, x.turn)[0]
    out["seconds"] = time.time() - t
    return out


def _tables(rows: list, secs: float) -> None:
    with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
        asked = {(r["game"], r["ply"]): r for r in map(json.loads, f) if r["set"] == "games"}
    kn = Knowledge()
    with open(paths.experiment("explain", "missed_part.jsonl")) as f:
        was = {(r["game"], r["ply"]): M.group(r)[0] for r in map(json.loads, f)}
    fired = [r for r in rows if r["line"] and r["stake"] > r["best_safe"]]
    print(f"OBS tactic_first: {len(rows)} positions the player chose in; the mover's own tree asked of each in {secs:.0f} s on {os.cpu_count()} workers "
          f"(a position: the slowest {max(r['seconds'] for r in rows):.1f} s); the tree obtains more than the best of the safe moves in {len(fired)}")

    def judge(name, some, move):
        near = lost = 0
        for r in some:
            q = asked[(r["game"], r["ply"])]
            ex = {m["move"]: m["expected"] for m in q["moves"]}
            near += q["expected"] - ex[move(r)] <= L.QUIET_NEAR[0]
            lost += kn.class_of(ex[move(r)]) < kn.class_of(q["expected"])
        if some:
            print(f"OBS tactic_first, {name}: near the best in {100 * near / len(some):.1f} percent of {len(some)} positions; a class or more lost in "
                  f"{100 * lost / len(some):.1f} percent ({lost})")

    def chosen(r):
        return r["line"][0] if r in fired else r["kept"]
    judge("where the tree is above, the move kept (safe moves, then claims)", fired, lambda r: r["kept"])
    judge("where the tree is above, the first move of the tree", fired, lambda r: r["line"][0])
    judge("all positions, the move kept", rows, lambda r: r["kept"])
    judge("all positions, the tactic first", rows, chosen)
    same = sum(1 for r in fired if r["line"][0] == r["kept"])
    print(f"OBS tactic_first: where the tree is above, its first move is the move kept in {same}; by order of the tree: "
          + "; ".join(f"{o}: {v}" for o, v in sorted(Counter("by proof number" if r["order"] is None else f"order {r['order']}" for r in fired).items()))
          + "; by stake: " + "; ".join(f"{'mate' if s >= R.MATE else s}: {v}" for s, v in sorted(Counter(r["stake"] for r in fired).items())))
    both = [r for r in fired if r["theirs"]]
    print(f"OBS tactic_first: after the first move of the tree the other side has a tree of its own in {len(both)} of {len(fired)} (two trees that "
          f"cannot both hold), of them the other side's stake is at least the mover's in {sum(1 for r in both if r['theirs'] >= r['stake'])}")
    judge("where the other side has a tree after it, the first move of the tree", both, lambda r: r["line"][0])
    judge("where the other side has none after it, the first move of the tree", [r for r in fired if not r["theirs"]], lambda r: r["line"][0])
    net = [r for r in fired if r["stake"] - r["theirs"] > r["best_safe"]]
    judge("ONE ACCOUNT (the tree's stake less what the other side then obtains, above the best of the safe moves), the move kept", net, lambda r: r["kept"])
    judge("ONE ACCOUNT, the first move of the tree", net, lambda r: r["line"][0])
    judge("all positions, the tactic first by ONE ACCOUNT", rows, lambda r: r["line"][0] if r in net else r["kept"])
    by = Counter((was.get((r["game"], r["ply"]), "no class lost"), "above" if r in fired else "not above") for r in rows)
    for g in M.GROUPS + ("no class lost",):
        some = [r for r in fired if was.get((r["game"], r["ply"]), "no class lost") == g]
        print(f"OBS tactic_first, the positions that were `{g}`: the tree is above in {by[(g, 'above')]} of {by[(g, 'above')] + by[(g, 'not above')]}")
        judge(f"`{g}`, the first move of the tree", some, lambda r: r["line"][0])
    for r in sorted(fired, key=lambda r: (r["game"], r["ply"]))[:12]:
        b = chess.Board(r["fen"])
        q = asked[(r["game"], r["ply"])]
        ex = {m["move"]: m["expected"] for m in q["moves"]}
        print(f"OBS tactic_first, as told: {r['fen']}: the tree ({'by proof number' if r['order'] is None else 'order ' + str(r['order'])}) obtains {'mate' if r['stake'] >= R.MATE else r['stake']} by "
              f"{b.variation_san([chess.Move.from_uci(u) for u in r['line']])} (expected {ex[r['line'][0]]:.2f}); kept "
              f"{b.san(chess.Move.from_uci(r['kept']))} ({ex[r['kept']]:.2f}); best {b.san(chess.Move.from_uci(q['best']))} ({q['expected']:.2f}); "
              f"the other side then {r['theirs']}")


def main() -> None:
    part = paths.experiment("explain", "tactic_first_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "claim_player_part.jsonl")) as f:
        jobs = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, jobs, chunksize=1)
        for k in range(len(jobs)):
            r = it.next(timeout=600)   # THE EXPIRY: no one position may take ten minutes; every position done is on disk at once
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            keep.flush()
            if (k + 1) % 100 == 0:
                print(f"tactic_first: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
