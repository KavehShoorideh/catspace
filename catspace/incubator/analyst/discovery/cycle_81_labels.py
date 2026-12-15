"""PLAN 81 piece 1, THE LABELLED GAMES (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE WHOLE CYCLE; ledger rows 122, 123; piece: the sleep, the door of
the labels). Human game records are read (only the number of plies and the moves: no player id is read or written), positions are sampled along each game, and the
teacher (Stockfish, Kaveh 2026-12-14) is asked for its best lines at a fixed depth. THE ACCEPTED MOVES of a position are the first moves of the lines whose score
equals the best line's score. TRAINING ONLY: nothing of a decision reads this file's output.

Output, one game a line: `<game number><TAB><moves, space separated><TAB><ply>:<move>,<move>;<ply>:<move>...` under artifacts/experiments/cycle_81/.
Every number is printed on a line starting `OBS 81 labels`. Timed: the wall seconds of the whole labelling and the positions per second.

Usage: python -m catspace.incubator.analyst.discovery.cycle_81_labels --games 400 --tag short
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

from catspace.io import paths

FOLDER = "lichess_2019-01"
ENGINE = "stockfish"

_engine = None
_args = None


def read_games(n: int, min_plies: int, skip: int) -> list[tuple[int, str]]:
    """Games `skip` to `skip + n` of those with at least `min_plies` plies, as (number, moves). Only the number of plies and the moves are read."""
    import pyarrow.parquet as pq
    out: list[tuple[int, str]] = []
    seen = 0
    for f in sorted((paths.records_dir() / FOLDER).glob("records_*.parquet")):
        t = pq.ParquetFile(f).read(columns=["n_plies", "moves"])
        for plies, moves in zip(t.column("n_plies").to_pylist(), t.column("moves").to_pylist()):
            if plies >= min_plies:
                if seen >= skip:
                    out.append((seen, moves.strip()))
                    if len(out) >= n:
                        return out
                seen += 1
    return out


def _start(args):
    global _engine, _args
    import chess.engine
    _args = args
    if args.no_teacher:
        return
    _engine = chess.engine.SimpleEngine.popen_uci(ENGINE)
    _engine.configure({"Threads": 1, "Hash": 16})


def _label(job):
    """One game: (number, moves, labels text, positions labelled, positions with few units, seconds in the engine)."""
    import chess
    import chess.engine
    number, moves = job
    board = chess.Board()
    names = moves.split()
    labels = []
    few = 0
    t0 = time.perf_counter()
    for ply, name in enumerate(names):
        if _args.no_teacher:
            # PLAN 82 part A: the positions are named and the teacher is not asked; a reader asks for a label when it first needs it
            if ply >= _args.first and (ply - _args.first) % _args.step == 0 and board.legal_moves.count() >= 2:
                labels.append(f"{ply}:")
        elif ply >= _args.first and (ply - _args.first) % _args.step == 0 and board.legal_moves.count() >= 2:
            lines = _engine.analyse(board, chess.engine.Limit(depth=_args.depth), multipv=_args.lines)
            best = lines[0]["score"].relative
            accepted = [board.uci(l["pv"][0]) for l in lines if l.get("pv") and l["score"].relative == best]
            if accepted:
                labels.append(f"{ply}:{','.join(accepted)}")
                if len(board.piece_map()) <= _args.few_units:
                    few += 1
        try:
            board.push_uci(name)
        except ValueError:
            break
    return number, moves, ";".join(labels), len(labels), few, time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--skip", type=int, default=0, help="games skipped from the start of the records")
    p.add_argument("--min-plies", type=int, default=30)
    p.add_argument("--first", type=int, default=10, help="the first ply sampled")
    p.add_argument("--step", type=int, default=6, help="every how many plies a position is sampled")
    p.add_argument("--depth", type=int, default=12, help="the teacher's depth")
    p.add_argument("--lines", type=int, default=3, help="the teacher's lines (multi-line mode)")
    p.add_argument("--few-units", type=int, default=12, help="a position with at most this many units is counted as a late one")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--tag", default="short")
    p.add_argument("--no-teacher", action="store_true", help="name the sampled positions and ask the teacher for nothing (labels are made later, when needed)")
    a = p.parse_args()
    t0 = time.perf_counter()
    games = read_games(a.games, a.min_plies, a.skip)
    t_read = time.perf_counter() - t0
    out = paths.experiment("cycle_81", f"labels_{a.tag}.tsv")
    t1 = time.perf_counter()
    done = positions = few = 0
    engine_s = 0.0
    with Pool(a.jobs, initializer=_start, initargs=(a,)) as pool, open(out, "w") as fh:
        for number, moves, labels, n, f, s in pool.imap_unordered(_label, games, chunksize=4):
            done += 1
            positions += n
            few += f
            engine_s += s
            if labels:
                fh.write(f"{number}\t{moves}\t{labels}\n")
            if done in (20, 100) or done % 1000 == 0:
                el = time.perf_counter() - t1
                print(f"OBS 81 labels progress: {done} of {len(games)} games, {positions} positions, {el:.1f} s", flush=True)
    wall = time.perf_counter() - t1
    print(f"OBS 81 labels {a.tag}: teacher {ENGINE} depth {a.depth}, {a.lines} lines, positions from ply {a.first} every {a.step} plies, games {a.skip} to {a.skip + len(games)}")
    print(f"OBS 81 labels {a.tag}: {len(games)} games, {positions} positions {"named (no teacher asked)" if a.no_teacher else "labelled"}, of which {few} with at most {a.few_units} units (the late game)")
    print(f"OBS 81 labels {a.tag}: reading the records {t_read:.1f} s; labelling {wall:.1f} s wall on {a.jobs} processes; {positions / max(wall, 1e-9):.0f} positions a second; {1000 * engine_s / max(positions, 1):.1f} ms of one core a position")
    print(f"OBS 81 labels {a.tag}: written {out}")


if __name__ == "__main__":
    main()
