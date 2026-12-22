"""WHAT THE DERIVED FACTS EARN IN THE QUIET CHOICE (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS"; ANALYST_PLAN step S3; Kaveh: "Do
it"). A measurement in sleep on the positions `plan_choose.py` kept; the outside program is not asked again; it decides no move. THE TABLE THAT SETS
whether `limits.PLAYER_QUIET` gets a kind that reads the derived facts.

REUSED, searched first (AGENTS.md rule 13): the positions and their marks (`plan_choose_part.jsonl`), the conditional logit and its measures
(`claims_choose`: `fit`, `asked`, `scores`, `top`), the form of `plan_wide_choose.py`, the door `derived.rows`.

A MOVE'S MARKS: for each derived relation of `derived.RELATIONS`, for the mover and for the other side, whether the count of its facts RISES or FALLS
by the move (`N` marks). THE READINGS side by side, each scored by one conditional logit, each half of the games asked by the weights of the other:
`claims`; `claims, plan` (the kind asked today, `plan_learned`); `claims, derived`; `claims, plan, derived`.

INTERFACE (written before the body).
  `N`                               the number of marks; `said(i) -> str` a mark in words.
  `marks(before, after, mover) -> list`   the places of the marks of a move, from the derived facts before and after it (`derived.rows`).
  `feat(name) -> (move -> array)`   what a move is scored on in the reading `name`.
  `python -m catspace.incubator.analyst.experiments.explain.derived_choose [read [n] | print]`   keeps `paths.experiment("explain", "derived_part.jsonl")`.
  `... derived_choose race [n]`     THE TABLE OF THE DOOR `limits.RACE_BEARING`: the plan of every kept position read again with the units tied off a
                                    square left out of its races, the marks of the plan by the two kinds side by side, in how many positions and
                                    moves they differ; keeps `paths.experiment("explain", "derived_race_part.jsonl")`. `... race print` prints from it.
Who calls: nobody yet. NOT IN IT, named: the player played with the reading the table names; a derived fact as a goal of the reader (step S4).
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import claims_choose as K
from catspace.incubator.analyst.experiments.explain import derived as D
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import plan as PL
from catspace.io import paths

N = 4 * len(D.RELATIONS)
READINGS = ("claims", "claims, plan", "claims, derived", "claims, plan, derived")
SIDE = {chess.WHITE: "white", chess.BLACK: "black"}


def said(i: int) -> str:
    r, who, way = D.RELATIONS[i // 4], ("the mover", "the other side")[(i % 4) // 2], ("rises", "falls")[i % 2]
    return f"{who}: `{r}` {way}"


def _count(rows: dict, side: str) -> list:
    return [sum(1 for x in rows[r] if x[0] == side) for r in D.RELATIONS]


def marks(before: dict, after: dict, mover: bool) -> list:
    out = []
    for w, side in enumerate((SIDE[mover], SIDE[not mover])):
        for k, (a, c) in enumerate(zip(_count(before, side), _count(after, side))):
            if c != a:
                out.append(4 * k + 2 * w + (0 if c > a else 1))
    return out


def feat(name: str):
    def f(m: dict) -> np.ndarray:
        parts = [K.marks(m)]
        if "plan" in name:
            v = np.zeros(PL.N)
            v[np.array(m["plan"], int)] = 1
            parts.append(v)
        if "derived" in name:
            v = np.zeros(N)
            v[np.array(m["derived"], int)] = 1
            parts.append(v)
        return np.concatenate(parts)
    return f


def _position(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    before = D.rows(r["fen"])
    for m in r["moves"]:
        b.push(chess.Move.from_uci(m["move"]))
        m["derived"] = marks(before, D.rows(b.fen()), not b.turn)
        b.pop()
    return {**r, "seconds_derived": time.time() - t}


def _tables(rows: list, secs: float) -> None:
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    moves = [m for r in rows for m in r["moves"]]
    print(f"OBS derived_choose: {len(rows)} positions of the pool `{L.POOL}`, {len(moves)} quiet moves; the derived facts read in {secs:.0f} s on "
          f"{os.cpu_count()} workers, a position a median of {1000 * np.median([r['seconds_derived'] for r in rows]):.1f} ms of one core; "
          f"{100 * np.mean([bool(m['derived']) for m in moves]):.1f} percent of the moves bear a mark")
    ws = {}
    for title in READINGS:
        t, f, parts = time.time(), feat(title), []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            ws.setdefault(title, []).append(w)
            parts.append(K.asked(halves[1 - h], lambda r: K.top(K.scores(r, w, f))))
        n, m = [a["positions"] for a in parts], [a["narrow_positions"] for a in parts]
        K._line(f"`{title}`", {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                               "narrow": float(np.average([a["narrow"] for a in parts], weights=m)),
                               "lost": float(np.average([a["lost"] for a in parts], weights=n))})
        print(f"OBS derived_choose, `{title}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} percent; "
              f"expected score given up {parts[0]['lost']:.4f} and {parts[1]['lost']:.4f}; fitted and asked in {time.time() - t:.1f} s")
    a, c = (w[-N:] for w in ws["claims, plan, derived"])
    fired = np.sum([feat("claims, derived")(x)[-N:] for x in moves], axis=0)
    print("OBS derived_choose, the weights of the derived marks in `claims, plan, derived`, the two halves (how many moves bear the mark): "
          + "; ".join(f"{said(i)} {a[i]:+.2f} and {c[i]:+.2f} ({int(fired[i])})" for i in sorted(range(N), key=lambda i: -abs(a[i] + c[i]))))
    print(f"OBS derived_choose: the two halves agree in sign on {sum(1 for i in range(N) if fired[i] >= 20 and a[i] * c[i] > 0)} of the "
          f"{sum(1 for i in range(N) if fired[i] >= 20)} marks borne by at least 20 moves")


def _bears() -> None:
    L.RACE_BEARING = "bears"


def _race_position(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    before = (PL.plan(b, b.turn), PL.plan(b, not b.turn))
    for m in r["moves"]:
        m["plan_bears"] = PL.does(b, chess.Move.from_uci(m["move"]), before)["marks"]
    return {**r, "seconds_race": time.time() - t}


def _race_tables(rows: list, secs: float) -> None:
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    moves = [m for r in rows for m in r["moves"]]
    apart = [sorted(m["plan"]) != sorted(m["plan_bears"]) for m in moves]
    print(f"OBS derived_choose race: {len(rows)} positions, {len(moves)} quiet moves; the plans read again with the tied units left out in {secs:.0f} s on "
          f"{os.cpu_count()} workers, a position a median of {np.median([r['seconds_race'] for r in rows]):.2f} s of one core; the marks of the plan differ "
          f"in {sum(apart)} moves ({100 * np.mean(apart):.2f} percent) of {sum(1 for r in rows if any(sorted(m['plan']) != sorted(m['plan_bears']) for m in r['moves']))} positions")
    for title, key in (("claims, plan by geometry", "plan"), ("claims, plan by bears", "plan_bears")):
        def f(m: dict, key=key) -> np.ndarray:
            v = np.zeros(PL.N)
            v[np.array(m[key], int)] = 1
            return np.concatenate([K.marks(m), v])
        parts = []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            parts.append(K.asked(halves[1 - h], lambda r: K.top(K.scores(r, w, f))))
        n = [a["positions"] for a in parts]
        print(f"OBS derived_choose race, `{title}`: near the best in {100 * float(np.average([a['near'] for a in parts], weights=n)):.2f} percent of {sum(n)} "
              f"positions (the halves {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f}); expected score given up "
              f"{float(np.average([a['lost'] for a in parts], weights=n)):.4f} (the halves {parts[0]['lost']:.4f} and {parts[1]['lost']:.4f})")


def _race() -> None:
    part = paths.experiment("explain", "derived_race_part.jsonl")
    if len(sys.argv) > 2 and sys.argv[2] == "print":
        with open(part) as f:
            return _race_tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "plan_choose_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count(), initializer=_bears) as p, open(part, "w") as keep:
        it = p.imap_unordered(_race_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=600)   # THE EXPIRY: no one position may take ten minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                keep.flush()
                print(f"derived_choose race: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s", flush=True)
    _race_tables(out, time.time() - t)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "race":
        return _race()
    part = paths.experiment("explain", "derived_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "plan_choose_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for _ in range(len(rows)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
