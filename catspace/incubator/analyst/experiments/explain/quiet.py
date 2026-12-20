"""WHAT A QUIET POSITION IS, BY THE OUTSIDE PROGRAM (branch `explain`, 2026-12-19; Kaveh: "let's go to positions where Stockfish thinks it's quiet, and
then let's look at the move distribution ... the distribution of value across move ... is it concentrated in 1 move, or like 3 or 4 moves ... is a
quiet always kind of drawish? Is it equal? ... how far down is the next threat? Like, these are the questions I want to know at a quiet standpoint to
see really what do we need to fix in order to fix the quiet mistakes").

HOW QUIET IS READ. The outside program has no word "quiet"; what it has is its best line. A position is grouped by HOW MANY PLIES DOWN THAT LINE THE
FIRST EVENT COMES: a taking, a check or a promotion (0: the best move itself is one). No one threshold is chosen: every group is printed side by side
(`limits.QUIET_EDGES`). Beside it, how much the program's score moves between a look of depth 1 and its full look (a second reading of quiet: nothing
changes when it looks deeper).

WHAT IS READ at each position, every legal move scored at once (`limits.QUIET_DEPTH`, one line a move):
  the expected score of the mover after each move; how many moves are NEAR the best (`limits.QUIET_NEAR`); the gap from the best to the second;
  the share of moves that lose a class or more; the class of the position (`stores.Knowledge.class_of`: 0 is equal); the plies to the first event in
  the best line and in the game as played; whether the move the player made was near the best.
TWO SETS: positions drawn from human games of the pool (`limits.QUIET_GAMES`), and the positions of the 487 mistakes (`mistakes.json`) by their kind.

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.quiet [games | print]` prints OBS lines (`print`: the tables again from the positions the last run kept) and writes `paths.experiment("explain",
"quiet.json")`. No player's name or id is read. It decides no move. Workers expire. One sample: guides.
"""
from __future__ import annotations

import glob
import json
import os
import random
import statistics
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine
import pyarrow.parquet as pq

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import mistakes as M
from catspace.incubator.analyst.experiments.macro_states import limits as ML
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths

_ENGINE = None
_K = Knowledge()
NONE = 99   # no event in the line


def _start() -> None:
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 64})


def _first_event(b: chess.Board, line: list) -> dict:
    """plies down `line` from `b` to the first taking, check, promotion, and to the first of any (NONE: not in the line)"""
    x = b.copy(stack=False)
    out = {"taking": NONE, "check": NONE, "promotion": NONE}
    for i, m in enumerate(line):
        if x.is_capture(m) and out["taking"] == NONE:
            out["taking"] = i
        if m.promotion and out["promotion"] == NONE:
            out["promotion"] = i
        if x.gives_check(m) and out["check"] == NONE:
            out["check"] = i
        x.push(m)
    out["any"] = min(out.values())
    return out


def _position(job: dict) -> dict:
    b = chess.Board(job["fen"])
    mover, n = b.turn, b.legal_moves.count()
    shallow = _ENGINE.analyse(b, chess.engine.Limit(depth=1))["score"].pov(mover).score(mate_score=10000) / 100
    t = time.time()
    infos = _ENGINE.analyse(b, chess.engine.Limit(depth=L.QUIET_DEPTH, time=L.QUIET_SECONDS_MOST), multipv=n)
    moves = []
    for info in infos:
        sc = info["score"].pov(mover)
        m = info["pv"][0]
        moves.append({"move": m.uci(), "expected": sc.wdl(model="sf").expectation(), "pawns": sc.score(mate_score=10000) / 100,
                      "taking": b.is_capture(m), "check": b.gives_check(m)})
    moves.sort(key=lambda r: -r["expected"])
    best = moves[0]
    pv = infos[0]["pv"]
    out = {**job, "moves_legal": n, "moves": moves, "best": best["move"], "expected": best["expected"], "pawns": best["pawns"], "shallow": shallow,
           "class": int(_K.class_of(best["expected"])), "pv_plies": len(pv), "event": _first_event(b, pv), "in_check": b.is_check(),
           "seconds": time.time() - t, "depth": min(i.get("depth", 0) for i in infos)}
    if job.get("played"):
        out["played_drop"] = best["expected"] - next(r["expected"] for r in moves if r["move"] == job["played"])
    return out


def _group(plies: int) -> str:
    e = L.QUIET_EDGES
    for lo, hi in zip(e, e[1:]):
        if lo <= plies < hi:
            return f"{lo}" if hi == lo + 1 else f"{lo} to {hi - 1}"
    return f"{e[-1]} or more, or none"


def _row(name: str, rows: list) -> None:
    if not rows:
        return
    med = statistics.median
    near = {t: [sum(1 for m in r["moves"] if r["expected"] - m["expected"] <= t) for r in rows] for t in L.QUIET_NEAR}
    gap = [r["expected"] - r["moves"][1]["expected"] for r in rows if len(r["moves"]) > 1]
    lose = [sum(1 for m in r["moves"] if _K.class_of(m["expected"]) < r["class"]) / len(r["moves"]) for r in rows]
    one = {t: sum(1 for x in near[t] if x == 1) for t in L.QUIET_NEAR}
    equal = sum(1 for r in rows if r["class"] == 0)
    swing = [abs(r["pawns"] - r["shallow"]) for r in rows if abs(r["pawns"]) < 50 and abs(r["shallow"]) < 50]
    print(f"OBS quiet, {name}: {len(rows)} positions; legal moves median {med(r['moves_legal'] for r in rows)}; moves within "
          + ", ".join(f"{t} of the best: median {med(near[t])}, mean {sum(near[t]) / len(rows):.1f}, only one in {100 * one[t] / len(rows):.0f} percent" for t in L.QUIET_NEAR)
          + f"; the gap from the best to the second: median {med(gap):.3f}; moves that lose a class or more: mean {100 * sum(lose) / len(rows):.0f} percent; "
          f"class equal in {100 * equal / len(rows):.0f} percent, expected score of the mover median {med(r['expected'] for r in rows):.2f}, "
          f"the score in pawns, size, median {med(abs(r['pawns']) for r in rows):.2f}; the score moves by a median of {med(swing):.2f} pawns "
          f"from depth 1 to depth {L.QUIET_DEPTH}")
    played = [r["played_drop"] for r in rows if "played_drop" in r]
    if played:
        print(f"OBS quiet, {name}: the move played was within "
              + ", ".join(f"{t} of the best in {100 * sum(1 for d in played if d <= t) / len(played):.0f} percent" for t in L.QUIET_NEAR)
              + f" of {len(played)}; it lost a class or more in "
              f"{100 * sum(1 for r in rows if 'played_drop' in r and _K.class_of(r['expected'] - r['played_drop']) < r['class']) / len(played):.0f} percent")
        nxt = [r["game_event"] for r in rows if "game_event" in r]
        if nxt:
            print(f"OBS quiet, {name}: in the game as played the next taking, check or promotion came a median of {med(nxt)} plies on "
                  f"(none in the rest of the game counts as {NONE})")


def _jobs(games: int, after: int = 0) -> list:
    """`after`: how many moves of the game from the position on each job carries (`after`: uci), for a reading of what came"""
    jobs, taken = [], 0
    least = ML.POOLS[L.POOL]["least_rating"]
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet"))):
        table = pq.read_table(f, columns=["termination", "moves", "white_elo", "black_elo"],
                              filters=[("white_elo", ">=", least), ("black_elo", ">=", least), ("termination", "==", ML.TERMINATION)])
        for text in table.column("moves").to_pylist():
            if taken == games:
                return jobs
            moves = [chess.Move.from_uci(u) for u in text.split()]
            rng = random.Random(L.SEED + 7 * taken)
            pick = set(rng.sample(range(L.FIRST_PLY, len(moves)), min(L.QUIET_POSITIONS_A_GAME, max(0, len(moves) - L.FIRST_PLY))))
            b = chess.Board()
            for i, m in enumerate(moves):
                if i in pick:
                    jobs.append({"set": "games", "game": taken, "ply": i, "fen": b.fen(), "played": m.uci(), "game_event": _first_event(b, moves[i:])["any"],
                                 **({"after": [x.uci() for x in moves[i:i + after]]} if after else {})})
                b.push(m)
            taken += 1
    return jobs


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "print":   # the tables again from the positions a run kept, nothing asked again
        with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
            return _tables([json.loads(line) for line in f], L.QUIET_GAMES, 0.0)
    games = int(sys.argv[1]) if len(sys.argv) > 1 else L.QUIET_GAMES
    with open(paths.experiment("explain", "explained.json")) as f:
        kinds = {(r["game"], r["ply"]): r["kind"] for r in json.load(f)}
    jobs = _jobs(games) + [] if os.environ.get("QUIET_NO_MISTAKES") else _jobs(games) + [{"set": "mistakes", "game": r["game"], "ply": r["ply"], "fen": r["fen"], "played": r["move"], "kind": kinds[(r["game"], r["ply"])]}
                           for r in M.load()]
    t = time.time()
    out, part = [], paths.experiment("explain", "quiet_part.jsonl")
    with Pool(os.cpu_count(), initializer=_start) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, jobs, chunksize=1)
        for k in range(len(jobs)):
            r = it.next(timeout=120)   # THE EXPIRY: no one position may take two minutes; every position done is on disk at once
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 100 == 0:
                keep.flush()
                print(f"quiet: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds'] for x in out):.1f} s", flush=True)
    secs = time.time() - t
    _tables(out, games, secs)
    with open(paths.experiment("explain", "quiet.json"), "w") as f:
        json.dump(out, f)


def _tables(out: list, games: int, secs: float) -> None:
    cut = sum(1 for r in out if r["depth"] < L.QUIET_DEPTH)
    print(f"OBS quiet: {cut} of {len(out)} positions were cut at {L.QUIET_SECONDS_MOST} s before depth {L.QUIET_DEPTH}; a position took a median of "
          f"{statistics.median(r['seconds'] for r in out):.1f} s")
    print(f"OBS quiet: {len(out)} positions ({games} games of the pool `{L.POOL}`, {L.QUIET_POSITIONS_A_GAME} a game, and the mistakes), every legal move "
          f"scored at depth {L.QUIET_DEPTH}, {os.cpu_count()} workers, {secs:.0f} s ({secs * os.cpu_count() / len(out):.1f} s of one core a position)")
    g = [r for r in out if r["set"] == "games"]
    print(f"OBS quiet, the best line: median {statistics.median(r['pv_plies'] for r in g)} plies long; the first taking, check or promotion in it: "
          + ", ".join(f"{k} plies: {sum(1 for r in g if _group(r['event']['any']) == k)}" for k in dict.fromkeys(_group(x) for x in list(range(0, 12)))))
    _row("every position of the games", g)
    for k in dict.fromkeys(_group(x) for x in range(0, 12)):
        _row(f"the first event {k} plies down the best line", [r for r in g if _group(r["event"]["any"]) == k])
    m = [r for r in out if r["set"] == "mistakes"]
    _row("the positions of the mistakes, all", m)
    for kind in sorted({r["kind"] for r in m}, key=lambda k: -sum(1 for r in m if r["kind"] == k)):
        rows = [r for r in m if r["kind"] == kind]
        if len(rows) >= 30:
            _row(f"the mistakes of the kind `{kind}`", rows)
            print(f"OBS quiet, the mistakes of the kind `{kind}`: the first event in the best line BEFORE the mistake: "
                  + ", ".join(f"{k} plies: {sum(1 for r in rows if _group(r['event']['any']) == k)}" for k in dict.fromkeys(_group(x) for x in range(0, 12))))


if __name__ == "__main__":
    main()
