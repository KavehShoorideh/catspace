"""THE WAYS TO MATERIAL AND THEIR UNMET CONDITIONS, BESIDE THE MISTAKES (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "A SUB-GOAL IS AN UNMET CONDITION
OF A WAY TO A GOAL"; Kaveh, to the proposal to list them beside the 487 mistakes with no change of the search: "Sure lets try that").

THE QUESTION: does a mistake line up with a condition changing? THE METHOD is a contrast with the same side to move at both ends: the position after
the mistake against the position after the outside program's best move. For every way to material (`threats/ways.py`) of each side, `missing` is read
at both. An EVENT is a way whose `missing` differs:
  the other side's way NEARER after the mistake than after the best move      (lines up: "this move let the pawn's path open")
  the mover's own way FARTHER after the mistake than after the best move      (lines up: "the best move would have brought this nearer")
and THE CHECK ON ITSELF, the same two the wrong way round (the other side's way farther, the mover's own nearer). If the wrong way round is as common
as the right way, the conditions do not sort mistakes from good moves and nothing is found. An event of the other side is BORNE OUT when the outside
program's line after the mistake acts on it: takes that unit, or moves that pawn.

INTERFACE: `events(row) -> dict` one mistake (`mistakes.py`): its events. `python -m catspace.incubator.analyst.experiments.explain.conditions`: every
mistake on all cores, OBS lines; reads `mistakes.json` and `explained.json`; writes `paths.experiment("explain", "conditions.json")`.
It decides no move and changes no search. Workers expire. One sample: guides.
"""
from __future__ import annotations

import collections
import json
import os
import time
from multiprocessing import Pool

import chess

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain import mistakes as M
from catspace.incubator.analyst.experiments.threats import ways as W
from catspace.io import paths

RIGHT, WRONG = "lines up", "the wrong way round"


def _origin(b: chess.Board, m: chess.Move, sq: int) -> int:
    """the square, before `m` at `b`, of the unit that stands on `sq` after it"""
    if sq == m.to_square:
        return m.from_square
    if b.is_castling(m) and chess.square_rank(sq) == chess.square_rank(m.from_square) and chess.square_file(sq) in (3, 5):
        return chess.square(0 if chess.square_file(sq) == 3 else 7, chess.square_rank(sq))
    return sq


def _borne_out(after: chess.Board, line: list[str], way: W.Way) -> bool:
    """whether the outside program's line from `after` acts on the way: its side takes the unit of a TAKE, or moves the pawn of a PROMOTE"""
    b, sq, side = after.copy(stack=False), way.square, after.turn
    for u in line:
        m = chess.Move.from_uci(u)
        if b.turn == side:
            if way.way == W.TAKE and m.to_square == sq:
                return True
            if way.way == W.PROMOTE and m.from_square == sq:
                return True
        elif way.way == W.PROMOTE and m.to_square == sq:
            return False   # the pawn was taken
        if m.from_square == sq:
            sq = m.to_square
        b.push(m)
    return False


def events(row: dict) -> dict:
    b = chess.Board(row["fen"])
    mover = b.turn
    played, best = chess.Move.from_uci(row["move"]), chess.Move.from_uci(row["best_before"])
    ends = {}
    for name, m in (("played", played), ("best", best)):
        x = b.copy(stack=False)
        x.push(m)
        ends[name] = (x, {side: {(w.way, _origin(b, m, w.square)): w for w in W.ways(x, side)} for side in (True, False)})
    out = []
    after, at_played = ends["played"]
    after_best, at_best = ends["best"]
    for side in (not mover, mover):
        for key in at_played[side].keys() & at_best[side].keys():
            w1, w2 = at_played[side][key], at_best[side][key]
            if w1.missing == w2.missing:
                continue
            nearer = w1.missing < w2.missing
            out.append({"side": "the other side" if side != mover else "the mover", "way": w1.way, "stake": w1.stake,
                        "missing_played": w1.missing, "missing_best": w2.missing,
                        "sense": RIGHT if nearer == (side != mover) else WRONG,
                        "borne_out": bool(side != mover and nearer and _borne_out(after, row["punishment"], w1)),
                        "said_played": W.said(w1, after), "said_best": W.said(w2, after_best)})
    return {"game": row["game"], "ply": row["ply"], "fen": row["fen"], "said": row["said"], "best": b.san(best), "events": out}


def _near(e: dict) -> bool:
    """an event that ends NEAR: at most one condition missing at the nearer of its two ends"""
    return min(e["missing_played"], e["missing_best"]) <= 1


def _shares(rows: list, name: str) -> None:
    n = len(rows)
    if not n:
        return
    for who in ("the other side", "the mover"):
        for label, keep in (("any event", lambda e: True), ("an event that ends near", _near)):
            right = sum(any(e["side"] == who and e["sense"] == RIGHT and keep(e) for e in r["events"]) for r in rows)
            wrong = sum(any(e["side"] == who and e["sense"] == WRONG and keep(e) for e in r["events"]) for r in rows)
            only_r = sum(any(e["side"] == who and e["sense"] == RIGHT and keep(e) for e in r["events"])
                         and not any(e["side"] == who and e["sense"] == WRONG and keep(e) for e in r["events"]) for r in rows)
            only_w = sum(any(e["side"] == who and e["sense"] == WRONG and keep(e) for e in r["events"])
                         and not any(e["side"] == who and e["sense"] == RIGHT and keep(e) for e in r["events"]) for r in rows)
            print(f"OBS conditions, {name}, ways of {who}, {label}: of {n} mistakes, {RIGHT} in {right} ({100 * right / n:.0f} percent), "
                  f"{WRONG} in {wrong} ({100 * wrong / n:.0f} percent); only {RIGHT} {only_r}, only {WRONG} {only_w}")
    borne = sum(any(e["borne_out"] for e in r["events"]) for r in rows)
    print(f"OBS conditions, {name}: a way of the other side nearer after the mistake AND acted on in the outside program's line: {borne} of {n} "
          f"({100 * borne / n:.0f} percent)")


def main() -> None:
    with open(paths.experiment("explain", "explained.json")) as f:
        verdict = {(r["game"], r["ply"]): r for r in json.load(f)}
    rows = M.load()
    t = time.time()
    with Pool(os.cpu_count()) as p:
        out = p.map_async(events, rows, chunksize=4).get(timeout=1800)   # THE EXPIRY: half an hour
    secs = time.time() - t
    for r in out:
        v = verdict[(r["game"], r["ply"])]
        r["kind"], r["verdict"] = v["kind"], v["verdict"]
    n_events = sum(len(r["events"]) for r in out)
    print(f"OBS conditions: {len(out)} mistakes, {n_events} events ({n_events / len(out):.1f} a mistake), {os.cpu_count()} workers, {secs:.1f} s "
          f"({1000 * secs * os.cpu_count() / len(out):.0f} ms of one core a mistake)")
    by = collections.Counter((e["side"], e["way"], e["sense"]) for r in out for e in r["events"])
    for (who, way, sense), c in sorted(by.items()):
        print(f"OBS conditions, the events: ways of {who}, `{way}`, {sense}: {c}")
    _shares(out, "every mistake")
    explained = (E.PUNISHED, E.MISSED)
    _shares([r for r in out if r["verdict"] in explained], "the mistakes the reader explains")
    _shares([r for r in out if r["verdict"] not in explained], "the mistakes the reader does not explain")
    for kind, c in collections.Counter(r["kind"] for r in out).most_common():
        if c >= 30:
            _shares([r for r in out if r["kind"] == kind], f"the kind `{kind}`")
    shown = 0
    for r in out:
        if r["verdict"] in explained or shown >= 8:
            continue
        hit = [e for e in r["events"] if e["borne_out"]]
        if hit:
            shown += 1
            e = min(hit, key=lambda e: e["missing_played"])
            print(f"OBS conditions, example (not explained by the reader, `{r['kind']}`): {r['fen']} | played {r['said']}, best {r['best']} | "
                  f"after the move: {e['said_played']} || after the best move: {e['said_best']}")
    with open(paths.experiment("explain", "conditions.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
