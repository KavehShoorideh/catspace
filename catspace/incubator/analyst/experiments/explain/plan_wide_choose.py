"""WHAT EACH OF THE THREE WIDENINGS OF THE PLAN EARNS IN THE QUIET CHOICE (branch `explain`, 2026-12-21; SYSTEM_SPEC 9, "THE PLAN WIDER, HELD AND
SHOWN"; Kaveh: "Ok fix these"). A measurement in sleep on the positions `goal_reach.py` kept; the outside program is not asked again; it decides no
move. THE TABLE THAT SETS THE DOORS `limits.PLAN_WISHES`, `limits.PLAN_HELD`, `limits.PLAN_SURE` and the kind of `limits.PLAYER_QUIET`.

THE READINGS (`READINGS`), side by side, each a `plan_wide.Kind`; the marks of each are scored with the claims by one conditional logit, each half of
the games asked by the weights of the other:
  `unit, nearest`       the kind before (`plan.py`), read again by the new piece: the line to be beaten.
  `wide`                the wishes `shut` and `king` beside `unit`.
  `held`                the plan held across moves. `held first`: held only while no wish of the side is nearer (after the trace of `held`).
  `shown`               the other side's plan said with certainty where its last move advanced it.
  `wide, held, shown`   the three together.
and THE LOOP AS A RULE on the three together (`plan_wide.kept_by_rule`), the claims choosing among the moves that stay.

INTERFACE (written before the body).
  `READINGS`                          the name of a reading -> its `plan_wide.Kind`.
  `feat(name) -> (move -> array)`     what a move is scored on: the claims and the marks of the reading `name`.
  `python -m catspace.incubator.analyst.experiments.explain.plan_wide_choose [read [n] | print]`   keeps `paths.experiment("explain", "plan_wide_part.jsonl")`.
Who calls: `claim_player` takes `feat`. NOT IN IT, named: the player played again with the reading the table names.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import claims_choose as K
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import plan_wide as W
from catspace.io import paths

READINGS = {"unit, nearest": W.Kind(), "wide": W.Kind(W.WISHES), "held": W.Kind(("unit",), "held"), "shown": W.Kind(("unit",), "nearest", "shown"),
            "wide, held, shown": W.Kind(W.WISHES, "held", "shown"), "held first": W.Kind(("unit",), "held_first"),
            "wide, held first, shown": W.Kind(W.WISHES, "held_first", "shown")}
ALL = "wide, held first, shown"


def name_of(kind: W.Kind) -> str:
    return next(k for k, v in READINGS.items() if v == kind)


def feat(name: str):
    size = W.n(READINGS[name])

    def f(m: dict) -> np.ndarray:
        v = np.zeros(size)
        v[np.array(m["wide"][name], int)] = 1
        return np.concatenate([K.marks(m), v])
    return f


def rule(r: dict, w: np.ndarray, name: str = ALL) -> np.ndarray:
    keep = np.array(W.kept_by_rule([m["wide"][name] for m in r["moves"]], r["state"][name], READINGS[name]))
    return K.top(np.where(keep, K.scores(r, w), -np.inf))


def _position(r: dict) -> dict:
    t = time.time()
    b = W.board(r["start"], r["back"])
    assert b.fen() == r["fen"], (b.fen(), r["fen"])
    before = {name: W.read(b, kind) for name, kind in READINGS.items()}
    moves = [{"move": m["move"], "expected": m["expected"], "at": m["at"],
              "wide": {name: W.does(b, chess.Move.from_uci(m["move"]), kind, before[name])["marks"] for name, kind in READINGS.items()}} for m in r["moves"]]
    plans = before[ALL]
    return {"game": r["game"], "ply": r["ply"], "fen": r["fen"], "start": r["start"], "back": r["back"], "best": r["best"], "played": r["played"], "moves": moves,
            "state": {name: before[name]["state"] for name in READINGS}, "shown": plans["shown"],
            "has": {who: [w for w, p in plans[who].items() if p] for who in ("mine", "theirs")}, "seconds_plan": time.time() - t}


def _tables(rows: list, secs: float) -> None:
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    moves = [m for r in rows for m in r["moves"]]
    print(f"OBS plan_wide_choose: {len(rows)} positions of the pool `{L.POOL}`, {len(moves)} quiet moves, each with the two moves before it; the plans "
          f"read in {len(READINGS)} readings (the arrivals within {L.RACE_MOVES} moves) in {secs:.0f} s on {os.cpu_count()} workers, a position a median of "
          f"{np.median([r['seconds_plan'] for r in rows]):.2f} s of one core")
    print(f"OBS plan_wide_choose, in the reading `{ALL}`: the other side's plan shown by its last move in {100 * np.mean([r['shown'] for r in rows]):.1f} percent "
          f"of the positions; the state before the move: " + "; ".join(f"{k} {v}" for k, v in Counter(r["state"][ALL] for r in rows).most_common())
          + "; a plan of the mover of the kind "
          + ", ".join(f"`{w}` in {100 * np.mean([w in r['has']['mine'] for r in rows]):.1f} percent" for w in W.WISHES) + "; of the other side "
          + ", ".join(f"`{w}` in {100 * np.mean([w in r['has']['theirs'] for r in rows]):.1f} percent" for w in W.WISHES))
    ws = {}
    for title in ["claims"] + list(READINGS) + ["the loop as a rule"]:
        t = time.time()
        f = K.marks if title in ("claims", "the loop as a rule") else feat(title)
        parts = []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            ws.setdefault(title, []).append(w)
            parts.append(K.asked(halves[1 - h], (lambda r: rule(r, w)) if title == "the loop as a rule" else (lambda r: K.top(K.scores(r, w, f)))))
        n, m = [a["positions"] for a in parts], [a["narrow_positions"] for a in parts]
        K._line(f"`{title}`", {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                               "narrow": float(np.average([a["narrow"] for a in parts], weights=m)),
                               "lost": float(np.average([a["lost"] for a in parts], weights=n))})
        print(f"OBS plan_wide_choose, `{title}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} percent; "
              f"narrow {100 * parts[0]['narrow']:.1f} and {100 * parts[1]['narrow']:.1f} percent; "
              f"{100 * np.mean([bool(x['wide'][title]) for x in moves]) if title in READINGS else 0:.1f} percent of the moves marked; fitted and asked in "
              f"{time.time() - t:.1f} s")
    kind, claims = READINGS[ALL], len(K.marks(moves[0]))
    a, c = (w[claims:] for w in ws[ALL])
    fired = np.sum([feat(ALL)(x)[claims:] for x in moves], axis=0)
    print(f"OBS plan_wide_choose, the weights of `{ALL}`, the two halves, the 16 largest (how many moves bear the mark): "
          + "; ".join(f"{W.said(i, kind)} {a[i]:+.2f} and {c[i]:+.2f} ({int(fired[i])})" for i in sorted(range(W.n(kind)), key=lambda i: -abs(a[i] + c[i]))[:16]))
    for w_i, wish in enumerate(kind.wishes):
        per = len(W.states(kind)) * len(W.MARKS)
        print(f"OBS plan_wide_choose, the wish `{wish}`: {int(fired[w_i * per:(w_i + 1) * per].sum())} marks on {len(moves)} moves; the two halves agree in sign on "
              f"{sum(1 for i in range(w_i * per, (w_i + 1) * per) if fired[i] >= 20 and a[i] * c[i] > 0)} of the "
              f"{sum(1 for i in range(w_i * per, (w_i + 1) * per) if fired[i] >= 20)} marks borne by at least 20 moves")


def main() -> None:
    part = paths.experiment("explain", "plan_wide_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "goal_reach_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t = time.time()
    back = W.stacked(rows)
    rows = [{**r, **back[(r["game"], r["ply"])]} for r in rows]
    print(f"plan_wide_choose: the two moves before each of {len(rows)} positions read from the records in {time.time() - t:.0f} s", flush=True)
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                keep.flush()
                print(f"plan_wide_choose: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds_plan'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
