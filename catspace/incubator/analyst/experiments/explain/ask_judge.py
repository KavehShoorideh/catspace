"""THE WAYS OF ANSWERING A TACTICAL QUESTION JUDGED ON POSITIONS OF GAMES (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS", the bones,
STAGE C; docs/ANALYST_PLAN.md, the note "STAGE A BUILT AND REPAIRED; STAGE B, what each question means"). A measurement in sleep: it decides no move.

WHAT IS JUDGED. At every position of the first `limits.JUDGE_GAMES` games of the pool `limits.POOL`, the question `gain[]` (and `loss[]`) of the side
to move, answered three ways behind the one door (`cs_threats.ask`, `cs_threats.ask_game`; `rust/threats_reader/src/ask.rs`):
  `takings`   THE REFEREE: the search of every legal taking and promotion with the right to stop. Counted only where it did not meet its fuse.
  `local`     the local game with charges, ONE table kept along the game (and, beside it, a fresh table at every position).
  `swap`      the plain capture game: the greatest `exchange[p]` by `swap` over the places the side bears on (composed here, `swap` asks no `gain`).
  `joint`     the reasoning names the scope of each exchange and one search of legal takings inside it gives the value (stage D); judged by being
              right, by the questions and readings a position needs, and by the positions it searches beside the referee's (not by its time).
THE TABLES: how often each way equals the referee, on which side it errs and by how much, split by what the answer SAID of itself (`forced` or
`estimate`) and by check; the largest disagreements kept for a trace; what a move marks in the kept table and what a position costs, kept and fresh.
NAMED: the referee's `loss` (the least over legal moves of what the other side then takes, less what the move took) and `local`'s (the fork, no
taking as a save) are two meanings; their table says how far apart, not which is right.

INTERFACE (written before the body).
  `game(job) -> [row]`     job = (game number, the moves in UCI); a row a position: the three answers, what each said, the counts, the costs.
  `python -m catspace.incubator.analyst.experiments.explain.ask_judge [read [games] | print]`   keeps `paths.experiment("explain", "ask_judge_part.jsonl")`.
Who calls: a person. NOT IN IT, named: the later ways (`trees`, `proof`, the outside program); the player.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess
import cs_threats as T
import numpy as np
import pyarrow.parquet as pq

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.macro_states import limits as ML
from catspace.io import paths

KINDS = ["gain", "loss"]
COUNTS = ("entries", "marked", "rounds", "rereadings", "changed", "cut", "units", "microseconds")


def _games(n: int) -> list:
    least, out = ML.POOLS[L.POOL]["least_rating"], []
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet"))):
        table = pq.read_table(f, columns=["termination", "moves", "white_elo", "black_elo"],
                              filters=[("white_elo", ">=", least), ("black_elo", ">=", least), ("termination", "==", ML.TERMINATION)])
        for text in table.column("moves").to_pylist():
            out.append((len(out), text.split()))
            if len(out) == n:
                return out
    return out


def _swap_gain(b: chess.Board) -> int:
    best = 0
    for sq in chess.SquareSet(b.occupied_co[not b.turn]):
        if b.piece_type_at(sq) != chess.KING and b.attackers(b.turn, sq):
            best = max(best, T.ask(b.fen(), "exchange", [chess.square_name(sq)], b.turn, [], ["swap"])["least"])
    return best


def game(job: tuple) -> list:
    number, moves = job
    start = chess.STARTING_FEN
    kept = T.ask_game(start, moves, KINDS, ["local"])
    ref = T.ask_game(start, moves, KINDS, ["takings"])
    joint = T.ask_game(start, moves, KINDS, ["joint"])
    b, out = chess.Board(), []
    for i in range(len(moves) + 1):
        fen, t = b.fen(), time.perf_counter()
        fresh = {k: T.ask(fen, k, [], b.turn, [], ["local"]) for k in KINDS}
        t_fresh = time.perf_counter() - t
        t = time.perf_counter()
        swap = _swap_gain(b)
        row = {"game": number, "ply": i, "fen": fen, "check": b.is_check(), "swap": swap, "swap_us": 1e6 * (time.perf_counter() - t), "fresh_us": 1e6 * t_fresh,
               "fresh_entries": sum(fresh[k]["counts"]["entries"] for k in KINDS), "fresh_rounds": sum(fresh[k]["counts"]["rounds"] for k in KINDS),
               "kept": {c: kept[i][c] for c in COUNTS}, "ref_us": ref[i]["microseconds"], "ref_spent": ref[i]["spent"],
               "joint": {**{c: joint[i][c] for c in COUNTS}, "spent": joint[i]["spent"], **{k: joint[i]["answers"][k]["least"] for k in KINDS},
                         "how": joint[i]["answers"]["gain"]["how"], "stands": all(joint[i]["answers"][k]["stands"] for k in KINDS)}}
        fresh_joint = T.ask(fen, "gain", [], b.turn, [], ["joint"])
        row["joint_fresh"] = {"gain": fresh_joint["least"], "entries": fresh_joint["counts"]["entries"], "rounds": fresh_joint["counts"]["rounds"], "spent": fresh_joint["spent"]}
        for k in KINDS:
            a, r, f = kept[i]["answers"][k], ref[i]["answers"][k], fresh[k]
            row[k] = {"local": a["least"], "local_most": a["most"], "how": a["how"], "stands": a["stands"], "why_not": a["why_not"],
                      "fresh": f["least"], "ref": r["least"], "ref_forced": r["how"] == "forced" and r["least"] == r["most"]}
        out.append(row)
        if i < len(moves):
            b.push_uci(moves[i])
    return out


def _judge(title: str, rows: list, got, kind: str) -> None:
    rs = [r for r in rows if r[kind]["ref_forced"]]
    d = np.array([got(r) - r[kind]["ref"] for r in rs])
    if not len(d):
        return
    print(f"OBS ask_judge, `{kind}` by {title}: {len(rs)} positions the referee settled; equal on {100 * np.mean(d == 0):.2f} percent; above the referee on "
          f"{100 * np.mean(d > 0):.2f} percent (a mean of {d[d > 0].mean() if (d > 0).any() else 0:.2f} pawns too many); below on {100 * np.mean(d < 0):.2f} percent "
          f"(a mean of {-d[d < 0].mean() if (d < 0).any() else 0:.2f} pawns too few); the referee not 0 on {100 * np.mean([r[kind]['ref'] != 0 for r in rs]):.1f} percent, "
          f"equal there on {100 * np.mean([got(r) == r[kind]['ref'] for r in rs if r[kind]['ref'] != 0] or [0]):.2f} percent")


def _tables(rows: list, secs: float) -> None:
    n = len(rows)
    print(f"OBS ask_judge: {n} positions of {len({r['game'] for r in rows})} games of the pool `{L.POOL}`, every position of each, in {secs:.0f} s on "
          f"{os.cpu_count()} workers; the side to move in check on {100 * np.mean([r['check'] for r in rows]):.1f} percent; the referee met its fuse on "
          + ", ".join(f"{100 * np.mean([not r[k]['ref_forced'] for r in rows]):.2f} percent (`{k}`)" for k in KINDS))
    for name, part in (("every position", rows), ("not in check", [r for r in rows if not r["check"]]), ("in check", [r for r in rows if r["check"]])):
        _judge(f"`local`, {name}", part, lambda r: r["gain"]["local"], "gain")
        _judge(f"`swap`, {name}", part, lambda r: r["swap"], "gain")
    for name, part in (("every position", rows), ("not in check", [r for r in rows if not r["check"]]), ("in check", [r for r in rows if r["check"]])):
        _judge(f"`joint`, {name}", part, lambda r: r["joint"]["gain"], "gain")
    _judge("`joint`, every position", rows, lambda r: r["joint"]["loss"], "loss")
    print(f"OBS ask_judge, `joint` (the reasoning names the scope, a search of takings inside it), means a position: the table kept along the game "
          + ", ".join(f"{c} {np.mean([r['joint'][c] for r in rows]):.1f}" for c in COUNTS) + f", positions searched {np.mean([r['joint']['spent'] for r in rows]):.1f} "
          f"(a median of {np.median([r['joint']['spent'] for r in rows]):.0f}, the most {max(r['joint']['spent'] for r in rows)}); a fresh table for `gain` alone: entries "
          f"{np.mean([r['joint_fresh']['entries'] for r in rows]):.1f}, rounds {np.mean([r['joint_fresh']['rounds'] for r in rows]):.1f}, positions searched "
          f"{np.mean([r['joint_fresh']['spent'] for r in rows]):.1f}; the referee searched {np.mean([r['ref_spent'] for r in rows]):.1f} positions for `gain` and `loss` "
          f"(a median of {np.median([r['ref_spent'] for r in rows]):.0f}, the most {max(r['ref_spent'] for r in rows)}); the kept table's `gain` differs from the fresh "
          f"one's on {sum(r['joint']['gain'] != r['joint_fresh']['gain'] for r in rows)} of {n} positions; every answer said to stand on {100 * np.mean([r['joint']['stands'] for r in rows]):.2f} percent")
    worst = sorted((r for r in rows if r["gain"]["ref_forced"] and not r["check"]), key=lambda r: -abs(r["joint"]["gain"] - r["gain"]["ref"]))[:L.JUDGE_SHOWN]
    print("OBS ask_judge, the largest disagreements of `joint` on `gain`, not in check (joint, local, swap, the referee): "
          + "; ".join(f"{r['fen']} ({r['joint']['gain']}, {r['gain']['local']}, {r['swap']}, {r['gain']['ref']})" for r in worst))
    _judge("`local`, every position", rows, lambda r: r["loss"]["local"], "loss")
    _judge("`local`, not in check", [r for r in rows if not r["check"]], lambda r: r["loss"]["local"], "loss")
    for k in KINDS:
        for how, c in Counter(r[k]["how"] for r in rows).most_common():
            part = [r for r in rows if r[k]["how"] == how and r[k]["ref_forced"]]
            print(f"OBS ask_judge, `{k}` by `local`, the answers that said `{how}` of themselves: {c} ({100 * c / n:.1f} percent of the positions); of the "
                  f"{len(part)} the referee settled, equal on {100 * np.mean([r[k]['local'] == r[k]['ref'] for r in part] or [0]):.2f} percent; said to stand on "
                  f"{100 * np.mean([r[k]['stands'] for r in rows if r[k]['how'] == how]):.1f} percent")
        print(f"OBS ask_judge, `{k}`: the kept table's answer differs from a fresh table's on {sum(r[k]['local'] != r[k]['fresh'] for r in rows)} of {n} positions; "
              f"the reasons `local` gave against its own answer: " + "; ".join(f"{w} {c}" for w, c in Counter(w for r in rows for w in r[k]["why_not"]).most_common(6)))
    print("OBS ask_judge, what a position costs in the table kept along the game, means a position: "
          + ", ".join(f"{c} {np.mean([r['kept'][c] for r in rows]):.1f}" for c in COUNTS)
          + f"; a fresh table at every position: entries {np.mean([r['fresh_entries'] for r in rows]):.1f}, rounds {np.mean([r['fresh_rounds'] for r in rows]):.1f}, "
          f"microseconds {np.mean([r['fresh_us'] for r in rows]):.1f}; the referee {np.mean([r['ref_us'] for r in rows]):.1f} microseconds (a median of "
          f"{np.median([r['ref_us'] for r in rows]):.1f}, the most {max(r['ref_us'] for r in rows):.0f}); `swap` over the places {np.mean([r['swap_us'] for r in rows]):.1f} microseconds")
    moved = [r for r in rows if r["ply"] > 0]
    print(f"OBS ask_judge, what a move disturbs in the kept table ({len(moved)} moves): of {np.mean([r['kept']['entries'] for r in moved]):.1f} entries a move marks "
          f"{np.mean([r['kept']['marked'] for r in moved]):.1f}, reads again {np.mean([r['kept']['rereadings'] for r in moved]):.1f}, of which "
          f"{np.mean([r['kept']['changed'] for r in moved]):.1f} changed and {np.mean([r['kept']['cut'] for r in moved]):.1f} were cut short; the entries by the "
          f"tenth of a game: " + ", ".join(f"{np.mean([r['kept']['entries'] for r in moved if 10 * (r['ply'] - 1) // max(1, r['plies']) == q] or [0]):.0f}" for q in range(10)))
    def at_hand(r: dict, what) -> bool:
        b = chess.Board(r["fen"])
        return any(what(b, m) for m in b.legal_moves)
    quiet = [r for r in rows if not r["check"] and r["gain"]["ref_forced"]]
    over = [r for r in quiet if r["swap"] > r["gain"]["ref"]]
    under = [r for r in quiet if r["gain"]["local"] < r["gain"]["ref"] <= r["swap"]]
    said = [r for r in rows if r["gain"]["how"] == "forced" and r["gain"]["ref_forced"] and r["gain"]["local"] != r["gain"]["ref"]]
    print(f"OBS ask_judge, what the charges do to `gain`, not in check: of the {len(over)} positions where `swap` is above the referee, `local` is equal on "
          f"{sum(r['gain']['local'] == r['gain']['ref'] for r in over)}; on {len(under)} positions `local` is below the referee where `swap` was not, "
          f"{sum(at_hand(r, lambda b, m: b.is_capture(m) and b.gives_check(m)) for r in under)} of them with a taking that gives check at hand")
    print(f"OBS ask_judge, the {len(said)} answers of `local` on `gain` that said `forced` and are not the referee's: {sum(r['check'] for r in said)} in check, "
          f"{sum(not r['check'] and at_hand(r, lambda b, m: bool(m.promotion)) for r in said)} with a promotion at hand, "
          f"{sum(not r['check'] and not at_hand(r, lambda b, m: bool(m.promotion)) for r in said)} neither")
    for k, got in (("gain", lambda r: r["gain"]["local"]),):
        worst = sorted((r for r in rows if r[k]["ref_forced"] and not r["check"]), key=lambda r: -abs(got(r) - r[k]["ref"]))[:L.JUDGE_SHOWN]
        print(f"OBS ask_judge, the largest disagreements of `local` on `{k}`, not in check (local, swap, the referee): "
              + "; ".join(f"{r['fen']} ({got(r)}, {r['swap']}, {r[k]['ref']})" for r in worst))


def main() -> None:
    part = paths.experiment("explain", "ask_judge_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    jobs = _games(int(sys.argv[2]) if len(sys.argv) > 2 else L.JUDGE_GAMES)
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(game, jobs, chunksize=1)
        for k in range(len(jobs)):
            rows = it.next(timeout=L.JUDGE_TASK_SECONDS)   # THE EXPIRY: no one game may take longer; every game done is on disk
            for r in rows:
                r["plies"] = len(rows) - 1
                keep.write(json.dumps(r) + "\n")
            out += rows
            keep.flush()
            if (k + 1) % 20 == 0:
                print(f"ask_judge: {k + 1} of {len(jobs)} games, {len(out)} positions, {time.time() - t:.0f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
