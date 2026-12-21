"""DOES THE RACE OF THE TWO PLANS CHOOSE A QUIET MOVE BETTER THAN THE CLAIMS (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "THE PLAN OF EACH SIDE, AND
THE QUIET CHOICE BY THE RACE OF THE TWO PLANS"; Kaveh: "Build it"). A measurement in sleep on the positions `goal_reach.py` kept; the outside
program is not asked again; it decides no move. THE TABLE THAT SETS THE DOOR `limits.PLAYER_QUIET`.

THE KINDS, side by side, each asked on the half of the games it did not learn on:
  `claims`         the claims alone (the conditional logit on what a move reaches), the kind kept.
  `plan`           the marks of the race alone (`plan.does`: advances, delays, meets, allows, each apart by who is first).
  `plan_learned`   the claims and the marks of the race, one conditional logit: whether to advance or to meet is learned.
  `plan_rule`      the race as a rule (`plan.kept_by_rule`), the claims choosing among the moves that stay.
THEN THE TRACED POSITIONS (`deep_quiet.py`: quiet losses whose two moves part when read deeper): for the best move and the move the player chose,
which does each kind put above the other, the weights learned on the games the player learns on.

INTERFACE (written before the body).
  `feat(names) -> (move -> array)`   what a move is scored on: `claims`, `plan`, or both.
  `rule(r, w) -> array`              the weight each move of a kept position is chosen with by the kind `plan_rule`.
  `python -m catspace.incubator.analyst.experiments.explain.plan_choose [read [n] | print]`   keeps `paths.experiment("explain", "plan_choose_part.jsonl")`.
Who calls: `claim_player` takes `feat`. NOT IN IT, named: the player played again with the kind the table names.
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
from catspace.incubator.analyst.experiments.explain import deep_quiet as D
from catspace.incubator.analyst.experiments.explain import goal_reach as G
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import plan as PL
from catspace.incubator.analyst.experiments.explain import wish_cases as C
from catspace.io import paths

FAMILIES = (("claims", ("claims",)), ("plan", ("plan",)), ("plan_learned", ("claims", "plan")))


def feat(names: tuple):
    def f(m: dict) -> np.ndarray:
        parts = []
        for name in names:
            if name == "claims":
                parts.append(K.marks(m))
            else:
                v = np.zeros(PL.N)
                v[np.array(m["plan"], int)] = 1
                parts.append(v)
        return np.concatenate(parts)
    return f


def rule(r: dict, w: np.ndarray) -> np.ndarray:
    keep = np.array(PL.kept_by_rule([m["plan"] for m in r["moves"]]))
    return K.top(np.where(keep, K.scores(r, w), -np.inf))


def _position(r: dict) -> dict:
    t = time.time()
    b = chess.Board(r["fen"])
    before = (PL.plan(b, b.turn), PL.plan(b, not b.turn))
    moves = [{"move": m["move"], "expected": m["expected"], "at": m["at"], "plan": PL.does(b, chess.Move.from_uci(m["move"]), before)["marks"]} for m in r["moves"]]
    return {"game": r["game"], "ply": r["ply"], "fen": r["fen"], "best": r["best"], "played": r["played"], "moves": moves, "state": PL.first(*before),
            "mine": None if before[0] is None else C.told(before[0]), "theirs": None if before[1] is None else C.told(before[1]), "seconds_plan": time.time() - t}


def _traced(rows: list) -> None:
    try:
        with open(paths.experiment("explain", "deep_quiet_part.jsonl")) as f:
            deep = [r for r in map(json.loads, f) if D.kind(r).startswith("material")]
    except FileNotFoundError:
        return
    learned = [r for r in rows if r["game"] >= L.PLAYER_LEARNS_FROM_GAME]
    ws = {title: K.fit(learned, "logit", feat(names)) for title, names in FAMILIES}
    above, kept, states, told = Counter(), Counter(), Counter(), []
    for r in deep:
        b = chess.Board(r["fen"])
        before = (PL.plan(b, b.turn), PL.plan(b, not b.turn))
        two = {}
        for k in ("best", "chosen"):
            m = b.parse_san(r[k]["san"])
            d = PL.does(b, m, before)
            two[k] = {"at": G.stands(b, [m])[0]["at"], "plan": d["marks"], "words": d["words"]}
        states[PL.first(*before)] += 1
        for title, names in FAMILIES:
            s = {k: feat(names)(two[k]) @ ws[title] for k in two}
            above[(title, "best" if s["best"] > s["chosen"] + 1e-12 else "chosen" if s["chosen"] > s["best"] + 1e-12 else "level")] += 1
        keep = PL.kept_by_rule([two["best"]["plan"], two["chosen"]["plan"]])
        both = all(keep) and not (any(i % 4 == (0 if PL.first(*before) != "theirs first" else 2) for i in two["best"]["plan"]))
        kept["neither marked" if both else "both" if all(keep) else "the best move alone" if keep[0] else "the move chosen alone"] += 1
        told.append(f"{r['fen']}: {PL.first(*before)}; its plan: {C.told(before[0]) if before[0] else 'none'}; their plan: {C.told(before[1]) if before[1] else 'none'}; "
                    f"best {r['best']['san']}: {'; '.join(a + ' ' + s for a, s in two['best']['words']) or 'changes no plan'} | chosen {r['chosen']['san']}: "
                    f"{'; '.join(a + ' ' + s for a, s in two['chosen']['words']) or 'changes no plan'}")
    print(f"OBS plan_choose, the traced positions: {len(deep)} quiet losses whose two moves part in material when read deeper; the state before the "
          f"move: " + "; ".join(f"{k} {v}" for k, v in states.most_common()))
    for title, _ in FAMILIES:
        print(f"OBS plan_choose, the traced positions, `{title}` (learned on {len(learned)} positions of the other games): the best move above the move "
              f"chosen in {above[(title, 'best')]}, below in {above[(title, 'chosen')]}, level in {above[(title, 'level')]}")
    print("OBS plan_choose, the traced positions, `plan_rule`, the moves that stay: " + "; ".join(f"{k} {v}" for k, v in kept.most_common()))
    for s in told[:14]:
        print(f"OBS plan_choose, as told: {s}")


def _tables(rows: list, secs: float) -> None:
    halves = [[r for r in rows if r["game"] % 2 == h] for h in (0, 1)]
    moves = [m for r in rows for m in r["moves"]]
    print(f"OBS plan_choose: {len(rows)} positions of the pool `{L.POOL}`, {len(moves)} quiet moves; the plans read (a wish on any unit but the king, "
          f"the exchange with the arrivals within {L.RACE_MOVES} moves) in {secs:.0f} s on {os.cpu_count()} workers, a position a median of "
          f"{np.median([r['seconds_plan'] for r in rows]):.2f} s of one core; the state before the move: "
          + "; ".join(f"{k} {v}" for k, v in Counter(r["state"] for r in rows).most_common())
          + f"; {100 * np.mean([bool(m['plan']) for m in moves]):.1f} percent of the moves change a plan")
    ws = {}
    for title, names in FAMILIES + (("plan_rule", ("claims",)),):
        t, f, parts = time.time(), feat(names), []
        for h in (0, 1):
            w = K.fit(halves[h], "logit", f)
            ws.setdefault(title, []).append(w)
            parts.append(K.asked(halves[1 - h], (lambda r: rule(r, w)) if title == "plan_rule" else (lambda r: K.top(K.scores(r, w, f)))))
        n, m = [a["positions"] for a in parts], [a["narrow_positions"] for a in parts]
        K._line(f"`{title}`", {"positions": sum(n), "narrow_positions": sum(m), "near": float(np.average([a["near"] for a in parts], weights=n)),
                               "narrow": float(np.average([a["narrow"] for a in parts], weights=m)),
                               "lost": float(np.average([a["lost"] for a in parts], weights=n))})
        print(f"OBS plan_choose, `{title}`, the two halves apart: near the best {100 * parts[0]['near']:.1f} and {100 * parts[1]['near']:.1f} percent; narrow "
              f"{100 * parts[0]['narrow']:.1f} and {100 * parts[1]['narrow']:.1f} percent; fitted and asked in {time.time() - t:.1f} s")
    a, c = ws["plan"]
    print("OBS plan_choose, the weights of the race alone, the two halves: "
          + "; ".join(f"{PL.said(i)} {a[i]:+.2f} and {c[i]:+.2f}" for i in sorted(range(PL.N), key=lambda i: -abs(a[i] + c[i]))))
    for state in PL.STATES:
        some = [r for r in rows if r["state"] == state]
        for title, pick in (("claims", lambda r, h: K.top(K.scores(r, ws["claims"][h]))), ("plan_learned", lambda r, h: K.top(K.scores(r, ws["plan_learned"][h], feat(("claims", "plan"))))),
                            ("plan_rule", lambda r, h: rule(r, ws["plan_rule"][h]))):
            parts = [K.asked([r for r in some if r["game"] % 2 != h], lambda r: pick(r, h)) for h in (0, 1)]
            n = [p["positions"] for p in parts]
            print(f"OBS plan_choose, where `{state}`, `{title}`: near the best in {100 * np.average([p['near'] for p in parts], weights=n):.1f} percent of {sum(n)} positions")
    _traced(rows)


def main() -> None:
    part = paths.experiment("explain", "plan_choose_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "goal_reach_part.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(sys.argv) > 2:
        rows = rows[:int(sys.argv[2])]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                keep.flush()
                print(f"plan_choose: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds_plan'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
