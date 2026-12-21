"""POSITIONS WHERE A PERSON'S CONCEPT DECIDES AND AN ENGINE'S SCORE IS KNOWN TO BE WRONG, KEPT FOR TESTING (branch `explain`, 2026-12-21; SYSTEM_SPEC 9;
Kaveh: "dig up a few examples and to keep in our back pocket for testing"). A measurement in sleep; it decides no move.

THE SUITE `assets/suites/ENGINE_BLIND.epd`: 24 positions from the Lc0 blog of 2018-10 ("Achilles heel of chess engines": fortresses, cages, a stalemate
trap, an underpromotion) and the Penrose position. Each line: `bm` the key move where the source names one, `c0` the result THE SOURCE CLAIMS (not proven
here, not by a tablebase), `c1` the source. This program prints what the outside program says of each today, so that the claim "the engine is blind here"
is a printed number and not a memory.

INTERFACE (written before the body).
  `load() -> [{"id", "fen", "claim", "key", "source"}]`   the suite; `key` is a move in UCI or "".
  `python -m catspace.incubator.analyst.experiments.explain.engine_blind`   prints one OBS line a position and the two counts.
  `... engine_blind deep`   THE VALIDATION (Kaveh 2026-12-21: "check if SF19 has these gaps still"): three questions a position, each on one thread
      at a fixed count of positions so that a run repeats: `think` (one long look: score and first move), `own` (the program plays both sides from the
      position), `key` (the same after the source's key move is made). Keeps `paths.experiment("explain", "engine_blind_part.jsonl")`.
  `... engine_blind print`  the table from the kept file.
  `gap(claim, think, own, key) -> {"score", "move", "play"}`   the three ways the program can be blind: its score contradicts the claim; its first
      move is not the key move; its own play from the position ends otherwise than the claim while the play after the key move ends as claimed.
Who calls: nobody yet. NOT IN IT, named: our reader and our player asked on these positions; the claimed results PROVEN (a game of the program against
itself after the key move is evidence for a claim, never a proof of it).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.io import paths


def load() -> list:
    out = []
    with open(paths.assets_dir() / "suites" / "ENGINE_BLIND.epd") as f:
        for line in f:
            b = chess.Board()
            ops = b.set_epd(line.strip())
            assert b.is_valid(), line
            out.append({"id": ops["id"], "fen": b.fen(), "claim": ops["c0"], "key": ops["bm"][0].uci() if ops.get("bm") else "", "source": ops["c1"]})
    return out


def main() -> None:
    rows, t0 = load(), time.time()
    off = same = keyed = draws = 0
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as e:
        e.configure({"Threads": L.BLIND_THREADS})
        name = e.id.get("name")
        for r in rows:
            b = chess.Board(r["fen"])
            i = e.analyse(b, chess.engine.Limit(time=L.BLIND_SECONDS))
            s, move = i["score"].white(), i["pv"][0]
            cp = s.score(mate_score=100000)
            if r["claim"] == "draw":
                draws += 1
                off += abs(cp) >= L.BLIND_OFF_LEVEL
            if r["key"]:
                keyed += 1
                same += move.uci() == r["key"]
            print(f"OBS engine_blind: {r['id']}: the source claims `{r['claim']}`, key move {b.san(chess.Move.from_uci(r['key'])) if r['key'] else 'none named'}; "
                  f"{name} in {L.BLIND_SECONDS:.0f} s on {L.BLIND_THREADS} threads, {i.get('nodes')} positions: score for White {s} (hundredths of a pawn), "
                  f"its move {b.san(move)}", flush=True)
    print(f"OBS engine_blind: {len(rows)} positions in {time.time() - t0:.0f} s; of the {draws} the source claims drawn, {name} scores {off} at least "
          f"{L.BLIND_OFF_LEVEL} hundredths of a pawn from level; of the {keyed} with a key move named, its first move is the key move in {same}")


def _side(claim: str) -> int:
    """+1 where the source claims White ahead, -1 Black, 0 a draw."""
    return 0 if claim.startswith("draw") else 1 if claim.startswith("white") else -1


def _task(a: tuple) -> dict:
    r, kind = a
    t, b = time.time(), chess.Board(r["fen"])
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as e:
        e.configure({"Threads": 1, "Hash": L.BLIND_HASH_MB})
        if kind == "think":
            i = e.analyse(b, chess.engine.Limit(nodes=L.BLIND_THINK_POSITIONS))
            return {"id": r["id"], "kind": kind, "cp": i["score"].white().score(mate_score=100000), "move": i["pv"][0].uci(), "depth": i.get("depth"),
                    "positions": i.get("nodes"), "seconds": time.time() - t}
        if kind == "key":
            b.push(chess.Move.from_uci(r["key"]))
        cp = None
        while b.outcome(claim_draw=True) is None and b.ply() - chess.Board(r["fen"]).ply() < L.BLIND_PLAY_PLIES:
            i = e.analyse(b, chess.engine.Limit(nodes=L.BLIND_PLAY_POSITIONS))
            cp = i["score"].white().score(mate_score=100000)
            b.push(i["pv"][0])
        o = b.outcome(claim_draw=True)
        return {"id": r["id"], "kind": kind, "result": o.result() if o else "unfinished", "how": o.termination.name if o else "", "last_cp": cp,
                "plies": b.ply() - chess.Board(r["fen"]).ply(), "seconds": time.time() - t}


def gap(claim: str, think: dict, own: dict, key: dict | None, key_move: str) -> dict:
    side, as_claimed = _side(claim), {0: "1/2-1/2", 1: "1-0", -1: "0-1"}[_side(claim)]
    score = abs(think["cp"]) >= L.BLIND_OFF_LEVEL if side == 0 else side * think["cp"] < L.BLIND_OFF_LEVEL
    return {"score": bool(score), "move": bool(key_move) and think["move"] != key_move,
            "play": own["result"] != as_claimed and key is not None and key["result"] == as_claimed,
            "claim_held_in_play": (key or own)["result"] == as_claimed}


def _table(got: list) -> None:
    rows, by = load(), {}
    for g in got:
        by.setdefault(g["id"], {})[g["kind"]] = g
    n = {"score": 0, "move": 0, "play": 0, "claim_held_in_play": 0, "any": 0}
    for r in rows:
        d = by[r["id"]]
        g = gap(r["claim"], d["think"], d["own"], d.get("key"), r["key"])
        for k in g:
            n[k] += g[k]
        n["any"] += g["score"] or g["play"]
        b = chess.Board(r["fen"])
        print(f"OBS engine_blind deep: {r['id']}: claim `{r['claim']}`, key {b.san(chess.Move.from_uci(r['key'])) if r['key'] else 'none'}; one look of "
              f"{d['think']['positions']} positions, depth {d['think']['depth']}, {d['think']['seconds']:.0f} s: score for White {d['think']['cp']} hundredths "
              f"of a pawn, first move {b.san(chess.Move.from_uci(d['think']['move']))}; its own play: {d['own']['result']} {d['own']['how']} in "
              f"{d['own']['plies']} plies; after the key move: " + (f"{d['key']['result']} {d['key']['how']} in {d['key']['plies']} plies" if "key" in d else "not asked")
              + f"; blind in score {g['score']}, in the first move {g['move']}, in play {g['play']}")
    keyed = sum(1 for r in rows if r["key"])
    print(f"OBS engine_blind deep: {len(rows)} positions, one thread a question, {L.BLIND_THINK_POSITIONS} positions the long look and "
          f"{L.BLIND_PLAY_POSITIONS} a move of a game of at most {L.BLIND_PLAY_PLIES} plies: the score contradicts the claim in {n['score']} of {len(rows)}; "
          f"the first move is not the key move in {n['move']} of {keyed}; its own play ends otherwise than claimed while the play after the key move ends "
          f"as claimed in {n['play']} of {keyed}; blind in score or in play in {n['any']} of {len(rows)}; the claim held in the program's play (after the "
          f"key move where one is named) in {n['claim_held_in_play']} of {len(rows)}")


def deep() -> None:
    part = paths.experiment("explain", "engine_blind_part.jsonl")
    rows = load()
    tasks = [(r, k) for k in ("own", "key", "think") for r in rows if k != "key" or r["key"]]
    t, got = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_task, tasks, chunksize=1)
        for k in range(len(tasks)):
            g = it.next(timeout=L.BLIND_TASK_SECONDS)   # THE EXPIRY
            got.append(g)
            keep.write(json.dumps(g) + "\n")
            keep.flush()
            print(f"engine_blind deep: {k + 1} of {len(tasks)}, {time.time() - t:.0f} s, {g['id']} {g['kind']} {g['seconds']:.0f} s", flush=True)
    _table(got)
    print(f"OBS engine_blind deep: {len(tasks)} questions in {time.time() - t:.0f} s on {os.cpu_count()} workers")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(paths.experiment("explain", "engine_blind_part.jsonl")) as f:
            _table([json.loads(x) for x in f])
    elif len(sys.argv) > 1 and sys.argv[1] == "deep":
        deep()
    else:
        main()
