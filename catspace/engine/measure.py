"""THE STANDING MEASURE OF THE ENGINE: THE SAME RUN EVERY TIME, IN THREE PARTS (2026-12-27, roadmap item R1; SYSTEM_SPEC 1, 'THE NORTH STAR
AND THE TWO MEASURES', and 9, 'DERIVED FACTS', (60); Kaveh: "human-like reasoning for puzzles, and then strength for the full game").

What it is: one command that measures THE engine (`engine()`, the default of `interface.LOOPS`) on fixed inputs and prints OBS lines.
It decides no move and nothing reads it into a decision. It is the half of the measure for SINGLE POSITIONS, with one whole game played
to show the engine can play one; the score of whole games against another player is not here (roadmap item R11).
  `puzzles`    PUZZLES WITH A KNOWN ANSWER: `PUZZLES` rows of the Lichess puzzle file, every `STRIDE`th of its first `ROWS` rows (the
               working rows of `ends_bench.py`; its held-out rows are not touched). The puzzle's first move is applied, then the engine is
               asked for each of our moves in turn, the puzzle's own reply applied between. RIGHT: every move of ours is the solution's,
               or mates (the file's own rule). Printed: right on the whole line and on the first move, by theme (mate or not) and by
               rating, the questions asked a decision, and HOW THE ANSWER STANDS: `settled` (the reading ended by itself and every
               topic the choice rests on has one value, not a range) or not, against right and wrong; and the mark `how` the record
               itself carries. Settled is settled WITHIN WHAT WAS READ (threats of order 0 and 1), not a proof of the puzzle.
  `positions`  POSITIONS OF HUMAN GAMES: the right trace (`right_trace.sample`, `summary`) on three fixed samples of `N` positions, the
               seeds of `SEEDS`. Seeds 1 and 2 were looked at while stages AS and AT were built; seed 3 was first run by this file.
               Printed: the bins, the losses, the questions asked, the plan, and the mean loss capped at `CAP` centipawns.
  `game`       ONE WHOLE GAME, the engine against itself from the first position, `GAME_SECONDS` a move, `GAME_MOST` moves at most:
               did it end by the rules, was every move legal (checked on a board of our own, not the session's), the slowest move.

    python -m catspace.engine.measure run [--parts puzzles,positions,game] [--to DIR]     the OBS lines, printed and written to DIR/obs.txt
    python -m catspace.engine.measure same FILE_A FILE_B                                  the OBS lines that differ (those of time left out)

`run(parts, to) -> lines`; `same(a, b) -> differences`: two runs are THE SAME where every OBS line but those beginning `OBS TIME` is equal.
Takes: nothing but the fixed inputs named here. Gives: OBS lines; rows under `paths.experiment("engine_measure", ...)`.
Who calls: a person after a change to the engine; `tests/test_measure.py`. The baseline is `docs/ENGINE_BASELINE.txt` (roadmap section 6).
THE KIND MEASURED is `KIND`, and a test holds that it is what `engine()` makes with no option.
THE OUTSIDE PROGRAM labels the positions of games (the door `right_trace.JUDGES`) and enters no decision; its answers are kept in the
cache of the right trace, so a second run asks it only where a move changed.
INVENTED, named: `PUZZLES`, `STRIDE`, `ROWS`, `N`, `SEEDS`, the plies 16 to 50, `CAP`, `GAME_SECONDS`, `GAME_MOST`, `EXPIRES`.
NOT IN IT, said: a mark of proved or estimated on the answer (the record of the loop by questions carries `how` = `not from the table`
on every stage, so `settled` is the nearest thing it says; roadmap item R12); a score of whole games (R11); any check that an
explanation is good; more than one run (one run of each part: directions, not verdicts).
"""
from __future__ import annotations

import csv
import inspect
import io
import json
import os
import statistics
import sys
import time
from collections import Counter

import chess

from catspace.engine import engine
from catspace.engine import lambda_search as LS
from catspace.engine import right_trace as RT
from catspace.engine.by_questions import ENDED_BY_ITSELF, Questions
from catspace.engine.interface import DEFAULT
from catspace.io import paths

PUZZLES, STRIDE, ROWS = 400, 500, 200000          # INVENTED (the head): 400 puzzles, every 500th of the first 200000 rows
N, SEEDS, FROM_PLY, TO_PLY, CAP = 400, (1, 2, 3), 16, 50, 1000   # INVENTED (the head)
GAME_SECONDS, GAME_MOST = 5.0, 400                # INVENTED (the head)
EXPIRES = 1800.0                                  # INVENTED: seconds after which a part stops and says so; what is done is kept
PARTS = ("puzzles", "positions", "game")
# THE KIND MEASURED: the options of the loop by questions as `engine()` makes it (`tests/test_measure.py` holds the two equal)
KIND = {"loop": "by_questions", "proposer": "bstar", "planner": "wishes", "standing": "as_promising"}
BANDS = ((0, 1200, "under 1200"), (1200, 1800, "1200 to 1799"), (1800, 9999, "1800 and over"))


def default_kind() -> dict:
    """What `engine()` makes with no option, read off the code: the loop's name and the loop's own defaults."""
    sig = inspect.signature(Questions.__init__).parameters
    return {"loop": DEFAULT, **{k: sig[k].default for k in ("proposer", "planner", "standing")}}


def folder() -> str:
    return os.path.dirname(paths.experiment("engine_measure", "obs.txt"))


# ---------------------------------------------------------------------------------------------------- puzzles
def puzzle_rows(n: int = PUZZLES, stride: int = STRIDE, rows: int = ROWS) -> list:
    """THE FIXED SET: (id, fen, moves, rating, themes) of every `stride`th row of the first `rows` rows of the puzzle file, `n` at most."""
    import zstandard
    path, out = paths.assets_dir() / "lichess" / "lichess_db_puzzle.csv.zst", []
    with open(path, "rb") as fh:
        rd = csv.reader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"))
        next(rd)
        for i, r in enumerate(rd):
            if i >= rows or len(out) >= n:
                break
            if i % stride == 0:
                out.append((r[0], r[1], r[2], int(r[3]), r[7].split()))
    return out


def decision(rec: dict) -> dict:
    """What one reading says of itself: its move, the questions asked, whether it is settled (the head), the marks `how` of its stages."""
    c = next((s["data"] for s in rec["stages"] if s["name"] == "the choice"), {})
    return {"move": (rec["move"] or {}).get("uci"), "questions": len(RT.trace(rec)), "keeps": c.get("net"),
            "settled": c.get("done") == ENDED_BY_ITSELF and all(x["range"][0] == x["range"][1] for x in c.get("because", [])), "says_mate": (c.get("net") or 0) >= LS.MATE,
            "how": sorted({s["how"] for s in rec["stages"]})}


def solve(job) -> dict:
    """ONE PUZZLE (the head): the row with each decision of ours and whether it was right. An error is a row that says so."""
    pid, fen, moves, rating, themes = job
    row = {"id": pid, "fen": fen, "moves": moves, "rating": rating, "themes": themes, "decisions": [], "right": False, "error": None}
    try:
        ms, t0 = moves.split(), time.time()
        s, b = engine().take(fen, ms[:1]), chess.Board(fen)
        b.push_uci(ms[0])
        for k in range(1, len(ms), 2):
            d = decision(s.read())
            got = chess.Move.from_uci(d["move"]) if d["move"] else None
            mates = False
            if got is not None and got in b.legal_moves:
                b.push(got)
                mates = b.is_checkmate()
                b.pop()
            d.update(want=ms[k], right=d["move"] == ms[k] or mates)
            row["decisions"].append(d)
            if not d["right"] or d["move"] != ms[k]:
                break
            for u in ms[k:k + 2]:   # the solution's move and the puzzle's reply
                s.apply(u)
                b.push_uci(u)
        row["right"] = all(d["right"] for d in row["decisions"]) and (len(row["decisions"]) == len(ms) // 2 or row["decisions"][-1]["move"] != row["decisions"][-1]["want"])
        row["seconds"] = round(time.time() - t0, 4)
    except Exception as e:   # counted, not hidden
        row["error"] = repr(e)[:200]
    return row


def of(k: int, n: int) -> str:
    return f"{k} of {n}"


def puzzle_lines(rows: list) -> list:
    ok = [r for r in rows if not r["error"] and r["decisions"]]
    out = [f"OBS puzzles: {len(rows)} of the Lichess puzzle file (every {STRIDE}th of its first {ROWS} rows); {len(ok)} read, {len(rows) - len(ok)} not (an error)"]
    if not ok:
        return out
    first = lambda r: r["decisions"][0]
    out.append(f"OBS puzzles right: the whole line {of(sum(r['right'] for r in ok), len(ok))}; the first move {of(sum(first(r)['right'] for r in ok), len(ok))}")
    mate = [r for r in ok if "mate" in r["themes"]]
    rest = [r for r in ok if "mate" not in r["themes"]]
    out.append(f"OBS puzzles right by theme, the whole line: mate {of(sum(r['right'] for r in mate), len(mate))}; no mate {of(sum(r['right'] for r in rest), len(rest))}")
    out.append("OBS puzzles right by the file's rating, the whole line: " + "; ".join(f"{name} {of(sum(r['right'] for r in ok if lo <= r['rating'] < hi), sum(lo <= r['rating'] < hi for r in ok))}" for lo, hi, name in BANDS))
    qs = [d["questions"] for r in ok for d in r["decisions"]]
    out.append(f"OBS puzzles questions asked a decision: median {statistics.median(qs)}, mean {statistics.mean(qs):.2f}, most {max(qs)}; in all {sum(qs)} over {len(qs)} decisions")
    c = Counter((("settled" if first(r)["settled"] else "not settled"), ("right" if first(r)["right"] else "wrong")) for r in ok)
    out.append("OBS puzzles, the first move, how the answer stands (settled: the reading ended by itself and every topic the choice rests on has one value, not a range): " + ", ".join(f"{a} and {w} {c[(a, w)]}" for a in ("settled", "not settled") for w in ("right", "wrong")))
    m = [first(r) for r in ok if first(r)["says_mate"]]
    out.append(f"OBS puzzles, the first move, where the reading says it mates: {len(m)}; right {sum(d['right'] for d in m)}")
    h = Counter(tuple(d["how"]) for r in ok for d in r["decisions"])
    out.append("OBS puzzles, the mark `how` the record carries on its stages, by decision: " + "; ".join(f"{' and '.join(k)} {v}" for k, v in sorted(h.items())))
    out.append(f"OBS TIME puzzles: seconds a puzzle median {statistics.median(r['seconds'] for r in ok):.3f}, in all {sum(r['seconds'] for r in ok):.1f} (summed over the workers)")
    return out


def puzzles(to: str, workers: int | None = None, seconds: float = EXPIRES) -> list:
    import multiprocessing as mp
    jobs, rows, end = puzzle_rows(), [], time.time() + seconds
    with mp.Pool(workers or mp.cpu_count()) as pool:
        for row in pool.imap(solve, jobs):
            rows.append(row)
            if time.time() > end:   # the part expires: what is done is kept, and the first line says how many were read
                pool.terminate()
                break
    with open(os.path.join(to, "puzzles.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return puzzle_lines(rows)


# ---------------------------------------------------------------------------------------------------- positions of games
def position_lines(seed: int, rows: list) -> list:
    """The lines of the right trace's own summary under the seed's name, the line of time marked as one, and the mean loss."""
    tag = f"positions of games, seed {seed}"
    out = []
    for line in RT.summary(rows):
        body = line[len("OBS "):]
        out.append(f"OBS TIME {tag}: {body}" if body.startswith("seconds") else f"OBS {tag}: {body}")
    ok = [r for r in rows if r.get("bin")]
    if ok:
        out.append(f"OBS {tag}: mean loss of the {len(ok)} judged, capped at {CAP} centipawns: {statistics.mean(min(r['loss'], CAP) for r in ok):.1f}")   # as stage AT counted it: a loss below 0 (the judge's own noise) is left as it is
    return out


def positions(to: str, seeds=SEEDS, n: int = N, workers: int | None = None, seconds: float = EXPIRES) -> list:
    out = []
    for seed in seeds:
        file = os.path.join(to, f"positions_seed{seed}.jsonl")
        if os.path.exists(file):
            os.remove(file)   # the sample appends; a run of the measure is whole
        RT.sample(n, FROM_PLY, TO_PLY, seed, file, workers, seconds, KIND["proposer"], KIND["planner"], KIND["standing"])
        out += position_lines(seed, RT.load(file))
    return out


# ---------------------------------------------------------------------------------------------------- one whole game
def game(to: str | None = None, fen: str = chess.STARTING_FEN, seconds: float = GAME_SECONDS, most: int = GAME_MOST) -> list:
    took, last = [], [time.time()]

    def on(e: dict) -> None:
        if e.get("event") == "applied":
            took.append(time.time() - last[0])
            last[0] = time.time()

    t0 = time.time()
    g = engine().play(fen, against="self", seconds=seconds, most=most, on_event=on)
    b, legal = chess.Board(fen), True
    for m in g["moves"]:   # a board of our own: the session's word is not taken for it
        mv = chess.Move.from_uci(m["move"]["uci"])
        if mv not in b.legal_moves:
            legal = False
            break
        b.push(mv)
    ended = b.outcome(claim_draw=True)
    san = chess.Board(fen).variation_san(b.move_stack)
    if to:
        with open(os.path.join(to, "game.json"), "w") as f:
            json.dump({"fen": fen, "san": san, "result": g["result"], "why": g["why"], "seconds_a_move": [round(x, 4) for x in took]}, f)
    return [f"OBS one whole game, the engine against itself from {'the first position' if fen == chess.STARTING_FEN else fen}, {seconds} seconds a move at most, {most} moves at most: "
            f"{len(g['moves'])} moves made, every move legal: {legal}; it stopped because: {g['why']}; the result {g['result']}; the end by the rules: {ended.termination.name.lower() if ended else 'none, the game is not over'}",
            f"OBS one whole game, its last position: {b.fen()}",
            f"OBS TIME one whole game: {time.time() - t0:.1f} seconds in all; the slowest move {max(took, default=0):.2f} seconds, inside the {seconds} stated: {max(took, default=0) <= seconds}"]


# ---------------------------------------------------------------------------------------------------- the run, and two runs compared
def run(parts=PARTS, to: str | None = None) -> list:
    to = to or folder()
    os.makedirs(to, exist_ok=True)
    kind = default_kind()
    lines = [f"OBS the engine measured: {', '.join(f'{k} {v}' for k, v in kind.items())}" + ("" if kind == KIND else f"; NOT the kind this file names ({KIND})")]
    for p in parts:
        t0 = time.time()
        got = {"puzzles": puzzles, "positions": positions, "game": game}[p](to)
        got.append(f"OBS TIME the part `{p}`: {time.time() - t0:.1f} seconds by the clock")
        for line in got:
            print(line, flush=True)
        lines += got
    print(lines[0], flush=True)
    with open(os.path.join(to, "obs.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def obs(text: str) -> list:
    """The OBS lines of a text that are not lines of time."""
    return [x.strip() for x in text.splitlines() if x.strip().startswith("OBS ") and not x.strip().startswith("OBS TIME")]


def same(a: str, b: str) -> list:
    """The differences of two runs given as texts: lines only in the first (`-`), lines only in the second (`+`). Empty: the same."""
    la, lb = obs(a), obs(b)
    return [f"- {x}" for x in la if x not in lb] + [f"+ {x}" for x in lb if x not in la]


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("run", "same"):
        print(__doc__)
        return 2
    if argv[0] == "same":
        if len(argv) != 3:
            print(__doc__)
            return 2
        with open(argv[1]) as fa, open(argv[2]) as fb:
            diff = same(fa.read(), fb.read())
        print("\n".join(diff) if diff else "THE SAME: every OBS line but those of time is equal")
        return 1 if diff else 0
    opt = {"--parts": ",".join(PARTS), "--to": ""}
    argv = argv[1:]
    while argv:
        if argv[0] not in opt or len(argv) < 2:
            print(__doc__)
            return 2
        opt[argv[0]], argv = argv[1], argv[2:]
    parts = opt["--parts"].split(",")
    if any(p not in PARTS for p in parts):
        print(f"no such part; the parts: {PARTS}")
        return 2
    run(parts, opt["--to"] or None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
