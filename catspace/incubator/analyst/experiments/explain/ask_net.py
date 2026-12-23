"""WHAT THE REASONED WAY SAYS OF THE MOVES THE READER HELD EQUAL (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS", (12) to (14), and "A CLAIM
IS A CONDITIONAL GOAL", step (1) of the player; Kaveh: "Ok do it", to the player's exchange asked of the reasoning and the large falls replayed). A
measurement in sleep: the outside program is not asked again; nothing here decides a move yet.

THE ACCOUNT OF A MOVE BY THE REASONING (`net`): what the move takes at once, less `gain[]` of the other side after it, asked of the way `joint`
through the one door (`cs_threats.ask`): the reasoning names the scope, a search of takings inside it gives the value. In pawns.
WHAT IS MEASURED, on the positions the player was asked on (`claim_player_part.jsonl`, each with the moves the reader held equal, and
`quiet_part.jsonl`, every legal move scored by the outside program): among the reader's equal moves, those with the greatest `net` are KEPT.
  - one of the reader's equal moves at random, against one of the kept at random (the same measures as `claim_player`);
  - the player's own move: how often it is kept, and where it is not, what it gave up;
  - the LARGE FALLS (the player's move lost `limits.DEEP_GIVEN_UP` of expected score or more): in how many the reasoning drops the move played, and
    in how many it keeps the best move; and THE FALSE ALARMS: positions where the player's move was near the best and the reasoning drops it.

INTERFACE (written before the body).
  `net(b, move) -> int`                the account of a move, in pawns.
  `kept(b, moves) -> [bool]`           which of the moves have the greatest account.
  `python -m catspace.incubator.analyst.experiments.explain.ask_net [read | print]`   keeps `paths.experiment("explain", "ask_net_part.jsonl")`.
Who calls: a person; `claim_player` behind its door once the table says so. NOT IN IT, named: mate (the reader's own); a quiet threat.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import cs_threats as T
import numpy as np

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def net(b: chess.Board, m: chess.Move) -> int:
    took = 1 if b.is_en_passant(m) else WORTH.get(b.piece_type_at(m.to_square), 0) if b.is_capture(m) else 0
    took += WORTH[m.promotion] - 1 if m.promotion else 0
    x = b.copy(stack=False)
    x.push(m)
    if x.is_game_over():
        return took
    return took - T.ask(x.fen(), "gain", [], x.turn, [], ["joint"])["least"]


def kept(b: chess.Board, moves: list) -> list:
    nets = [net(b, m) for m in moves]
    return [n == max(nets) for n in nets]


def _position(c: dict) -> dict:
    t, b = time.time(), chess.Board(c["fen"])
    nets = {u: net(b, chess.Move.from_uci(u)) for u in c["equals"]}
    return {"game": c["game"], "ply": c["ply"], "fen": c["fen"], "move": c["move"], "equals": c["equals"], "net": nets, "seconds": time.time() - t}


def _tables(out: list, secs: float) -> None:
    with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
        quiet = {(r["game"], r["ply"]): r for r in map(json.loads, f) if r["set"] == "games"}
    kn, rows = Knowledge(), []
    for c in out:
        r = quiet[(c["game"], c["ply"])]
        ex = {m["move"]: m["expected"] for m in r["moves"]}
        top = max(c["net"].values())
        rows.append({"c": c, "ex": ex, "best": max(ex.values()), "kept": [u for u in c["equals"] if c["net"][u] == top]})
    print(f"OBS ask_net: {len(rows)} positions the player was asked on, the moves the reader held equal a median of {np.median([len(r['c']['equals']) for r in rows]):.0f}; "
          f"the account of each by `joint` in {secs:.0f} s on {os.cpu_count()} workers, a position a median of {np.median([r['c']['seconds'] for r in rows]):.3f} s; "
          f"the reasoning keeps every equal move in {100 * np.mean([len(r['kept']) == len(r['c']['equals']) for r in rows]):.1f} percent of the positions, and a "
          f"median of {np.median([len(r['kept']) for r in rows if len(r['kept']) < len(r['c']['equals'])] or [0]):.0f} where it drops some")

    def measure(name: str, part: list, pick) -> None:
        near, lost, fell = [], [], []
        for r in part:
            p = pick(r)
            near.append(sum(w for u, w in p.items() if r["best"] - r["ex"][u] <= L.QUIET_NEAR[0]))
            lost.append(sum(w * (r["best"] - r["ex"][u]) for u, w in p.items()))
            fell.append(sum(w for u, w in p.items() if kn.class_of(r["ex"][u]) < kn.class_of(r["best"])))
        print(f"OBS ask_net, {name}: near the best in {100 * np.mean(near):.1f} percent of {len(part)} positions; a class or more lost in "
              f"{100 * np.mean(fell):.1f} percent; expected score given up, mean {np.mean(lost):.3f}")
    several = [r for r in rows if len(r["c"]["equals"]) > 1]
    for name, part in (("every position", rows), ("where the reader held several moves equal", several),
                       ("where the reasoning drops some", [r for r in rows if len(r["kept"]) < len(r["c"]["equals"])])):
        measure(f"one of the reader's equal moves at random, {name}", part, lambda r: {u: 1 / len(r["c"]["equals"]) for u in r["c"]["equals"]})
        measure(f"one of those the reasoning keeps at random, {name}", part, lambda r: {u: 1 / len(r["kept"]) for u in r["kept"]})
        measure(f"the player's move, {name}", part, lambda r: {r["c"]["move"]: 1.0})
    gave = lambda r: r["best"] - r["ex"][r["c"]["move"]]
    falls = [r for r in rows if gave(r) >= L.DEEP_GIVEN_UP]
    fine = [r for r in rows if gave(r) <= L.QUIET_NEAR[0]]
    best_of = lambda r: max(r["c"]["equals"], key=lambda u: r["ex"][u])
    print(f"OBS ask_net, the large falls (the player's move gave up {L.DEEP_GIVEN_UP} of expected score or more): {len(falls)}; the reasoning DROPS the move played "
          f"in {sum(r['c']['move'] not in r['kept'] for r in falls)}; of those, it keeps the best of the reader's equal moves in "
          f"{sum(r['c']['move'] not in r['kept'] and best_of(r) in r['kept'] for r in falls)}; the best move by the outside program is among the reader's equal "
          f"moves in {sum(max(r['ex'], key=r['ex'].get) in r['c']['equals'] for r in falls)} of the {len(falls)}")
    print(f"OBS ask_net, the false alarms: of {len(fine)} positions where the player's move was near the best, the reasoning drops it in "
          f"{sum(r['c']['move'] not in r['kept'] for r in fine)}; in {sum(r['c']['move'] not in r['kept'] and all(r['best'] - r['ex'][u] > L.QUIET_NEAR[0] for u in r['kept']) for r in fine)} "
          f"of those no move it keeps is near the best")
    shown = sorted((r for r in falls if r["c"]["move"] not in r["kept"]), key=lambda r: -gave(r))[:8]
    print("OBS ask_net, falls the reasoning would have stopped (position, the move played and its account, a kept move and its account, given up): "
          + "; ".join(f"{r['c']['fen']} ({r['c']['move']} {r['c']['net'][r['c']['move']]}, {r['kept'][0]} {r['c']['net'][r['kept'][0]]}, {gave(r):.2f})" for r in shown))


def main() -> None:
    part = paths.experiment("explain", "ask_net_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    with open(paths.experiment("explain", "claim_player_part.jsonl")) as f:
        jobs = [json.loads(line) for line in f]
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, jobs, chunksize=1)
        for k in range(len(jobs)):
            r = it.next(timeout=L.JUDGE_TASK_SECONDS)   # THE EXPIRY: no one position may take longer; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 200 == 0:
                keep.flush()
                print(f"ask_net: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
