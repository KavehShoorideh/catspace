"""WHAT WAS MISSED WHERE THE PLAYER LOST A CLASS (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM IS A CONDITIONAL GOAL, AND A PLAYER ON CLAIMS";
Kaveh: "Ok find what was missed, but its usually some fact about the position that wasnt read properly"). A measurement in sleep on the choices
`claim_player.py` kept; it decides no move.

THE QUESTION. In each position where the move of the player stands a class or more below the best move (`Knowledge.class_of` of the outside program's
expected score), which of the two layers erred, and on what? Read for the move chosen and for the best move:
  THE READER'S WORD     what the move obtains and what the other side then obtains, with its line (`threat_reader.safe_moves`, asked again).
  THE OUTSIDE LINE      the line the outside program gives after the move, the material of the mover at its end (`leads_to.future`: the horizon, and on
                        while the line takes), mate if it says mate, and the ply of the first taking.
THE GROUPS, each position in exactly one, asked in this order:
  `shut out`     the reader did not hold the best move equal to the best of its own: the VALUE erred. Parted by what the reader said: a loss by the
                 best move, a gain by the move chosen, both, or a smaller loss by the move chosen.
  The best move held equal, the two outside lines are set side by side (they PART when one ends in mate or the best move's line ends at least
  `LEADS_MATERIAL` above the other):
  `loss unseen`  they part and the line of the move chosen loses material against the position, or is mated: the reader read no loss there.
  `gain unseen`  they part and the move chosen loses nothing: the best move wins, a quiet move that wins, which the reader's `own` (what the move
                 obtains at once) cannot say.
  `quiet`        they do not part: nothing the reader's unit can say; the claims chose badly.

INTERFACE (written before the body).
  `outside_line(engine, b, move) -> dict`   {"line" (uci), "material", "read", "mate" (plies, signed for the mover, or None), "taking" (ply or None)}.
  `group(row) -> (str, str)`                the group and its part.
  `python -m catspace.incubator.analyst.experiments.explain.missed [read [n] | print]`   keeps `paths.experiment("explain", "missed_part.jsonl")`, OBS lines.
Who calls: nobody. NOT IN IT, named: why the reader said what it said (the trace to a code line is by hand, on the positions this prints).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import quiet as Q
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths

GROUPS = ("shut out", "loss unseen", "gain unseen", "quiet")


def outside_line(engine, b: chess.Board, move: chess.Move) -> dict:
    info = engine.analyse(b, chess.engine.Limit(depth=L.QUIET_DEPTH, time=L.QUIET_SECONDS_MOST), root_moves=[move])
    pv = info["pv"]
    _, _, material, read = T.future(b, move, pv[1:])
    x, taking = b.copy(stack=False), None
    for i, m in enumerate(pv):
        if taking is None and x.is_capture(m):
            taking = i
        x.push(m)
    return {"line": [m.uci() for m in pv], "material": material, "read": read, "mate": info["score"].pov(b.turn).mate(), "taking": taking,
            "expected": info["score"].pov(b.turn).wdl(model="sf").expectation()}


def _position(job: dict) -> dict:
    t = time.time()
    b = chess.Board(job["fen"])
    word = {b.parse_san(san).uci(): {"own": own, "theirs": theirs, "order": n, "line": line} for san, own, theirs, n, line, _ in
            R.safe_moves(b.copy(stack=False))}
    out = {**job, "seconds": time.time() - t}
    for k in ("chosen", "best"):
        m = chess.Move.from_uci(job[k])
        out[k] = {"move": job[k], "san": b.san(m), "reader": word[job[k]], "outside": outside_line(Q._ENGINE, b, m)}
    return out


def _mated(o: dict) -> bool:
    return o["mate"] is not None and o["mate"] < 0


def _mates(o: dict) -> bool:
    return o["mate"] is not None and o["mate"] > 0


def group(r: dict) -> tuple[str, str]:
    c, g = r["chosen"], r["best"]
    co, go = c["outside"], g["outside"]
    below = _mated(co) or _mates(go) or go["material"] - co["material"] >= L.LEADS_MATERIAL   # the two lines part in mate or material
    if not r["best_held_equal"]:
        loss = g["reader"]["theirs"] > g["reader"]["own"]
        gain = c["reader"]["own"] > c["reader"]["theirs"]
        return "shut out", {(True, True): "a loss said of the best move and a gain said of the move chosen", (True, False): "a loss said of the best move",
                            (False, True): "a gain said of the move chosen", (False, False): "a smaller loss said of the move chosen"}[(loss, gain)]
    if not below:
        return "quiet", ""
    if _mated(co) or co["material"] <= -L.LEADS_MATERIAL:
        return "loss unseen", "mate" if _mated(co) else f"the first taking at ply {co['taking']}"
    return "gain unseen", "mate" if _mates(go) else f"the first taking at ply {go['taking']}"


def _told(r: dict) -> str:
    b = chess.Board(r["fen"])

    def one(k):
        x, o = r[k], r[k]["outside"]
        c = b.copy(stack=False)
        return (f"{x['san']} (the reader: obtains {x['reader']['own']}, the other side then {x['reader']['theirs']}"
                + (f" by {x['reader']['line']}" if x["reader"]["theirs"] else "") + f"; the outside line {c.variation_san([chess.Move.from_uci(u) for u in o['line'][:9]])}"
                + f", material {o['material']:+d} pawns" + (f", mate in {o['mate']}" if o["mate"] is not None else "") + f", expected {o['expected']:.2f})")
    return f"{r['fen']}: chosen {one('chosen')}; best {one('best')}; equal moves {r['equal']}"


def _tables(rows: list, asked: int, secs: float) -> None:
    print(f"OBS missed: the player's move stood a class or more below the best move in {len(rows)} of {asked} positions; each read again by the reader "
          f"and the outside program at depth {L.QUIET_DEPTH} (a line read {L.LEADS_HORIZON} plies and on while it takes; material of at least "
          f"{L.LEADS_MATERIAL} pawn counts) in {secs:.0f} s on {os.cpu_count()} workers")
    by = Counter(group(r) for r in rows)
    for g in GROUPS:
        n = sum(v for (a, _), v in by.items() if a == g)
        parts = sorted(((p, v) for (a, p), v in by.items() if a == g and p), key=lambda x: -x[1])
        print(f"OBS missed, `{g}`: {n} positions, {100 * n / len(rows):.1f} percent" + ("; " + "; ".join(f"{p}: {v}" for p, v in parts) if parts else ""))
    one = [r for r in rows if r["equal"] == 1]
    print(f"OBS missed: the reader held one move alone in {len(one)} of them; of these by group: "
          + "; ".join(f"{g} {sum(1 for r in one if group(r)[0] == g)}" for g in GROUPS))
    orders = Counter((group(r)[0], str(r["best"]["reader"]["order"])) for r in rows if group(r)[0] == "shut out")
    print("OBS missed, `shut out`, the order of the tree the reader gave the other side after the best move: "
          + "; ".join(f"order {o}: {v}" for (_, o), v in sorted(orders.items(), key=lambda x: -x[1])))
    stakes = Counter((r["best"]["reader"]["own"], r["best"]["reader"]["theirs"], r["chosen"]["reader"]["own"], r["chosen"]["reader"]["theirs"])
                     for r in rows if group(r)[0] == "shut out")
    print("OBS missed, `shut out`, the reader's word (best obtains, then the other side; chosen obtains, then the other side), the most frequent: "
          + "; ".join(f"{k}: {v}" for k, v in stakes.most_common(10)))
    rng = random.Random(L.SEED)
    for g in GROUPS:
        some = [r for r in rows if group(r)[0] == g]
        for r in rng.sample(some, min(6, len(some))):
            print(f"OBS missed, `{g}` ({group(r)[1]}), as told: {_told(r)}")


def main() -> None:
    part = paths.experiment("explain", "missed_part.jsonl")
    with open(paths.experiment("explain", "claim_player_part.jsonl")) as f:
        chose = [json.loads(line) for line in f]
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], len(chose), 0.0)
    with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
        asked = {(r["game"], r["ply"]): r for r in map(json.loads, f) if r["set"] == "games"}
    kn, jobs = Knowledge(), []
    for c in chose:
        q = asked[(c["game"], c["ply"])]
        ex = {m["move"]: m["expected"] for m in q["moves"]}
        if kn.class_of(ex[c["move"]]) < kn.class_of(q["expected"]):
            jobs.append({"game": c["game"], "ply": c["ply"], "fen": c["fen"], "chosen": c["move"], "best": q["best"], "equal": c["equal"],
                         "best_held_equal": q["best"] in c["equals"], "given_up": q["expected"] - ex[c["move"]], "played": q["played"]})
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count(), initializer=Q._start) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, jobs, chunksize=1)
        for k in range(len(jobs)):
            r = it.next(timeout=600)   # THE EXPIRY: no one position may take ten minutes; every position done is on disk at once
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            keep.flush()
            if (k + 1) % 50 == 0:
                print(f"missed: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds'] for x in out):.1f} s", flush=True)
    _tables(out, len(chose), time.time() - t)


if __name__ == "__main__":
    main()
