"""THE STANDING MEASURE OF THE ENGINE: THE SAME RUN EVERY TIME, IN FOUR PARTS (2026-12-27, roadmap items R1 and R11; SYSTEM_SPEC 1, 'THE
NORTH STAR AND THE TWO MEASURES', and 9, 'DERIVED FACTS', (60), (61); Kaveh: "human-like reasoning for puzzles, and then strength for the
full game").

What it is: one command that measures THE engine (`engine()`, the default of `interface.LOOPS`) on fixed inputs and prints OBS lines.
It decides no move and nothing reads it into a decision. The first three parts are the half of the measure for SINGLE POSITIONS, with
one whole game played to show the engine can play one; the part `match` is the other half, the score of WHOLE GAMES.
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

  `match`      WHOLE GAMES AGAINST ANOTHER PLAYER (R11): `GAMES` games against the outside program held to the rating `RATING` (its own
               setting `UCI_Elo`), `THEIR_SECONDS` a move for it, as the matches of 2026-12-17 were played; `OPENING` random plies first
               from the game's seed, colours in turn. OUR SIDE IS THE ENGINE BEHIND ITS UCI SHELL (`uci.py`), one process a worker, so
               the shell is what is measured. The engine reads each position TO ITS OWN END (`GAME_SECONDS` is a limit it does not
               meet); what a decision cost is printed beside the score: the questions asked and the positions the lambda search made
               (Kaveh 2026-12-17: strength at a small number of positions a decision). A game not ended at `MATCH_MOST` plies counts a
               half. THE OUTSIDE PROGRAM HELD TO A RATING PLAYS BY CHANCE, so this part differs from run to run: its lines begin
               `OBS MATCH`, carry one standard error, and are left out by `same`.

    python -m catspace.engine.measure run [--parts puzzles,positions,game,match] [--to DIR]     the OBS lines, printed and written to DIR/obs.txt
    python -m catspace.engine.measure same FILE_A FILE_B                                  the OBS lines that differ (those of time left out)
    python -m catspace.engine.measure run --parts puzzles,positions --kind planner=wishes --to DIR     ANOTHER KIND on the same inputs, its rows in DIR
    python -m catspace.engine.measure changed DIR_A DIR_B                                 the puzzles and positions where two runs differ, row by row

`changed(a, b) -> lines` (roadmap R4, 2026-12-29): WHAT A CHANGE MOVED, ROW BY ROW. Two folders of rows of this file (the baseline's and
another kind's, or before and after a change). Printed: the puzzles by right and wrong in each run, with every puzzle that is right in
one and wrong in the other (the decision where they part, the move of each, what each says it keeps); the positions where the move
differs, by the bin in each run, and every position whose loss differs by `LOSS` centipawns or more (the move of each, its loss and bin,
what the reading says the move keeps, whether the plan picked it). It reads rows and asks nothing: the reason of a row is found by
replaying the position (`python -m catspace.engine analyse`). A KIND NAMED (`--kind`) to the parts `puzzles` and `positions` needs `--to`
(the folder of the standing run holds the engine with no option, and is refused) and takes the options the right trace takes
(`TRACE_KINDS`). A row with no position (an error) and a position that is twice in a run are counted and left out, and said.
    python -m catspace.engine.measure refuted DIR_A DIR_B                                 the positions the second run loses, and whose loss each is

`refuted(a, b) -> lines` (R4, after its review): EVERY POSITION WHERE THE SECOND RUN LOSES `LOSS` CENTIPAWNS OR MORE THAN THE FIRST, sorted by
what kind of loss it is, so that none is left unread: by the bin of the second run and by whether the plan picked the move. Where the
loss is CONCRETE (the bins `declined`, `too_shallow`, `no_question`: material falls on the line) the outside program's reply, the
second move of the row's line, is put to the threats reader at the position after our move: is the reply in its rows, and with what
gain. Where it is NOT concrete (`quiet`, `missed_gain`) no reader of threats could have shown it: the order the plan gave is what lost.
It asks the threats reader and no outside program (the line is in the row).

`run(parts, to) -> lines`; `same(a, b) -> differences`: two runs are THE SAME where every OBS line but those beginning `OBS TIME` or
`OBS MATCH` is equal.
Takes: nothing but the fixed inputs named here. Gives: OBS lines; rows under `paths.experiment("engine_measure", ...)`.
Who calls: a person after a change to the engine; `tests/test_measure.py`. The baseline is `docs/ENGINE_BASELINE.txt` (roadmap section 6).
THE KIND MEASURED is `KIND`, and a test holds that it is what `engine()` makes with no option.
THE OUTSIDE PROGRAM labels the positions of games (the door `right_trace.JUDGES`) and enters no decision; its answers are kept in the
cache of the right trace, so a second run asks it only where a move changed.
INVENTED, named: `PUZZLES`, `STRIDE`, `ROWS`, `N`, `SEEDS`, the plies 16 to 50, `CAP`, `GAME_SECONDS`, `GAME_MOST`, `EXPIRES`, `GAMES`,
`RATING` (the lowest the outside program takes), `THEIR_SECONDS`, `OPENING`, `MATCH_MOST`, `MATCH_SEED`.
NOT IN IT, said: a mark of proved or estimated on the answer (the record of the loop by questions carries `how` = `not from the table`
on every stage, so `settled` is the nearest thing it says; roadmap item R12); a rating of the engine (one opponent at one setting
gives a score, not a rating); a limit on the positions of a decision (the loop has none: it stops by itself); any check that an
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

from catspace.engine import budget as BG
from catspace.engine import engine
from catspace.engine import lambda_search as LS
from catspace.engine import right_trace as RT
from catspace.engine.by_questions import ENDED_BY_ITSELF, Questions
from catspace.engine.interface import DEFAULT, ended
from catspace.io import paths

PUZZLES, STRIDE, ROWS = 400, 500, 200000          # INVENTED (the head): 400 puzzles, every 500th of the first 200000 rows
N, SEEDS, FROM_PLY, TO_PLY, CAP = 400, (1, 2, 3), 16, 50, 1000   # INVENTED (the head)
GAME_SECONDS, GAME_MOST = 5.0, 400                # INVENTED (the head)
EXPIRES = 1800.0                                  # INVENTED: seconds after which a part stops and says so; what is done is kept
GAMES, RATING, THEIR_SECONDS, OPENING, MATCH_MOST, MATCH_SEED = 200, 1320, 0.05, 2, 300, 110000   # INVENTED (the head); the first four as on 2026-12-17
PARTS = ("puzzles", "positions", "game", "match")
TRACE_KINDS = ("proposer", "planner", "standing", "taking", "further")   # the options a kind may name for the parts `puzzles` and `positions` (those `right_trace.sample` takes)
NOT_COMPARED = ("OBS TIME", "OBS MATCH")          # the lines `same` leaves out: of time, and of the match (the other player plays by chance)
# THE KIND MEASURED: the options of the loop by questions as `engine()` makes it (`tests/test_measure.py` holds the two equal)
KIND = {"loop": "by_questions", "proposer": "bstar", "planner": "advice", "standing": "as_promising", "again": "promise_spent", "further": "both_three", "taking": "taken"}
BANDS = ((0, 1200, "under 1200"), (1200, 1800, "1200 to 1799"), (1800, 9999, "1800 and over"))


def default_kind() -> dict:
    """What `engine()` makes with no option, read off the code: the loop's name and the loop's own defaults."""
    sig = inspect.signature(Questions.__init__).parameters
    return {"loop": DEFAULT, **{k: sig[k].default for k in ("proposer", "planner", "standing", "again", "further", "taking")}}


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
    BG.check("the puzzles")
    pid, fen, moves, rating, themes = job
    row = {"id": pid, "fen": fen, "moves": moves, "rating": rating, "themes": themes, "decisions": [], "right": False, "error": None}
    try:
        ms, t0 = moves.split(), time.time()
        s, b = engine(**MATCH_KIND).take(fen, ms[:1]), chess.Board(fen)   # with no kind named: the engine with no option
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


def puzzles(to: str, workers: int | None = None, seconds: float = EXPIRES, kind: dict | None = None) -> list:
    import multiprocessing as mp
    jobs, rows, end = puzzle_rows(), [], time.time() + seconds
    with mp.Pool(workers or BG.WORKERS, initializer=_kind, initargs=(kind or {},)) as pool:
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


def positions(to: str, seeds=SEEDS, n: int = N, workers: int | None = None, seconds: float = EXPIRES, kind: dict | None = None) -> list:
    out, k = [], {**KIND, **(kind or {})}
    for seed in seeds:
        file = os.path.join(to, f"positions_seed{seed}.jsonl")
        if os.path.exists(file):
            os.remove(file)   # the sample appends; a run of the measure is whole
        RT.sample(n, FROM_PLY, TO_PLY, seed, file, workers or BG.WORKERS, seconds, k["proposer"], k["planner"], k["standing"], {x: v for x, v in (kind or {}).items() if x not in ("proposer", "planner", "standing")})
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
    end = ended(b)
    san = chess.Board(fen).variation_san(b.move_stack)
    if to:
        with open(os.path.join(to, "game.json"), "w") as f:
            json.dump({"fen": fen, "san": san, "result": g["result"], "why": g["why"], "seconds_a_move": [round(x, 4) for x in took]}, f)
    return [f"OBS one whole game, the engine against itself from {'the first position' if fen == chess.STARTING_FEN else fen}, {seconds} seconds a move at most, {most} moves at most: "
            f"{len(g['moves'])} moves made, every move legal: {legal}; it stopped because: {g['why']}; the result {g['result']}; the end by the rules: {end.termination.name.lower() if end else 'none, the game is not over'}",
            f"OBS one whole game, its last position: {b.fen()}",
            f"OBS TIME one whole game: {time.time() - t0:.1f} seconds in all; the slowest move {max(took, default=0):.2f} seconds, inside the {seconds} stated: {max(took, default=0) <= seconds}"]


# ---------------------------------------------------------------------------------------------------- whole games against another player
_OURS = _THEIRS = None
MATCH_KIND: dict = {}   # the kinds named to our shell for the match (`--kind`); empty: the engine with no option


def _kind(kind: dict) -> None:
    MATCH_KIND.clear()
    MATCH_KIND.update(kind)


def _players():
    """One process of our engine behind its shell and one of the outside program, kept by the worker."""
    global _OURS, _THEIRS
    import chess.engine
    if _OURS is None:
        _OURS = chess.engine.SimpleEngine.popen_uci([sys.executable, "-m", "catspace.engine.uci"], timeout=60)
        if MATCH_KIND:
            _OURS.configure(MATCH_KIND)
        _THEIRS = chess.engine.SimpleEngine.popen_uci("stockfish")
        _THEIRS.configure({"UCI_LimitStrength": True, "UCI_Elo": RATING, "Threads": 1, "Hash": 16})
    return _OURS, _THEIRS


def play_one(i: int) -> dict:
    """ONE GAME of the match (the head): game `i`, ours white where `i` is even. The row with every decision of ours counted."""
    import random

    import chess.engine

    from catspace.engine import uci as UCI
    BG.check("the match")   # the worker's own memory; the shell checks its own (`uci.py`)
    row = {"game": i, "ours": "white" if i % 2 == 0 else "black", "decisions": [], "error": None}
    b = chess.Board()
    try:
        ours, theirs = _players()
        rng = random.Random(MATCH_SEED + i)
        for _ in range(OPENING):
            b.push(rng.choice(sorted(b.legal_moves, key=lambda m: m.uci())))
        while ended(b) is None and len(b.move_stack) < MATCH_MOST:
            if (b.turn == chess.WHITE) == (row["ours"] == "white"):
                got = ours.play(b, chess.engine.Limit(time=GAME_SECONDS), info=chess.engine.INFO_ALL)
                d = UCI.read_info(got.info.get("string", ""))
                if d is None:
                    raise ValueError(f"our engine gave no count: {got.info.get('string')!r}")
                row["decisions"].append(d)
            else:
                got = theirs.play(b, chess.engine.Limit(time=THEIR_SECONDS))
            if got.move is None:
                raise ValueError("no move was given")
            b.push(got.move)
    except Exception as e:   # counted, not hidden; the players are made again for the next game
        global _OURS, _THEIRS
        row["error"] = repr(e)[:200]
        for x in (_OURS, _THEIRS):
            try:
                x.quit()
            except Exception:
                pass
        _OURS = _THEIRS = None
    end = ended(b)
    us = row["ours"] == "white"
    row.update(material=RT.material(b, us), plies=len(b.move_stack), ended=end.termination.name.lower() if end else None,
               points=0.5 if end is None or end.winner is None else 1.0 if end.winner == us else 0.0, san=chess.Board().variation_san(b.move_stack))
    return row


def match_lines(rows: list) -> list:
    tag = "OBS MATCH whole games"
    ok = [r for r in rows if not r["error"]]
    out = [f"{tag}: {len(rows)} against the outside program held to the rating {RATING}, {THEIR_SECONDS} seconds a move for it, {OPENING} random plies first, colours in turn; "
           f"{sum(r['ended'] is not None for r in ok)} ended by the rules, {sum(r['ended'] is None for r in ok)} not ended at {MATCH_MOST} plies (each counted a half), {len(rows) - len(ok)} broken (an error, left out)"]
    if not ok:
        return out
    count = lambda rs: f"won {sum(r['points'] == 1.0 and r['ended'] is not None for r in rs)}, drawn {sum(r['points'] == 0.5 and r['ended'] is not None for r in rs)}, lost {sum(r['points'] == 0.0 for r in rs)}"
    pts = [r["points"] for r in ok]
    err = statistics.stdev(pts) / len(pts) ** 0.5 if len(pts) > 1 else 0.0
    out.append(f"{tag}: SCORE {statistics.mean(pts):.3f} of {len(ok)} games ({count(ok)}); one standard error {err:.3f}; two matches of this size differ by chance by up to about {2 * 2 ** 0.5 * err:.2f} (two standard errors of their difference)")
    for side in ("white", "black"):
        rs = [r for r in ok if r["ours"] == side]
        if rs:
            out.append(f"{tag}, ours {side}: score {statistics.mean(r['points'] for r in rs):.3f} of {len(rs)} ({count(rs)})")
    ds = [d for r in ok for d in r["decisions"]]
    if ds:
        q, p, t = [d["questions"] for d in ds], [d["positions"] for d in ds], [d["seconds"] for d in ds]
        out.append(f"{tag}, a decision of ours ({len(ds)} decisions): questions asked median {statistics.median(q)}, mean {statistics.mean(q):.2f}, most {max(q)}; "
                   f"positions made by the lambda search median {statistics.median(p)}, mean {statistics.mean(p):.0f}, most {max(p)}; seconds median {statistics.median(t):.3f}, most {max(t):.2f}; "
                   f"of all the seconds of our decisions, the plan and its execution took {100 * sum(d.get('plan', 0.0) for d in ds) / max(sum(t), 1e-9):.0f} in a hundred (its reader's positions are not in the count)")
    ends = Counter(r["ended"] or "not ended" for r in ok)
    out.append(f"{tag}, how the games ended: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(ends.items())) + f"; plies a game median {statistics.median(r['plies'] for r in ok)}")
    rep = [r for r in ok if r["ended"] in ("threefold_repetition", "fivefold_repetition") and "material" in r]
    if rep:
        out.append(f"{tag}, the {len(rep)} drawn by repetition, by the material at the end (ours less theirs, the standard worths): ours ahead by 3 or more {sum(r['material'] >= 3 for r in rep)}, "
                   f"within 2 either way {sum(abs(r['material']) <= 2 for r in rep)}, theirs ahead by 3 or more {sum(r['material'] <= -3 for r in rep)}")
    lost = [r for r in ok if r["points"] == 0.0]
    if lost:
        out.append(f"{tag}, the {len(lost)} lost: plies a game median {statistics.median(r['plies'] for r in lost)}, the shortest {min(r['plies'] for r in lost)}")
    return out


def match(to: str | None = None, games: int = GAMES, workers: int | None = None, seconds: float = EXPIRES, kind: dict | None = None) -> list:
    import multiprocessing as mp
    rows, end = [], time.time() + seconds
    with mp.Pool(workers or BG.WORKERS, initializer=_kind, initargs=(kind or {},)) as pool:
        for row in pool.imap(play_one, range(games)):
            rows.append(row)
            if time.time() > end:   # the part expires: what is done is kept, and the first line says how many were played
                break
        pool.terminate()   # the workers' players read the end of their input and stop
    if to:
        with open(os.path.join(to, "match.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return ([f"OBS MATCH whole games: OUR SIDE IS NOT THE ENGINE WITH NO OPTION but the kind {kind}"] if kind else []) + match_lines(rows)


# ---------------------------------------------------------------------------------------------------- the run, and two runs compared
def run(parts=PARTS, to: str | None = None, match_kind: dict | None = None) -> list:
    to = to or folder()
    os.makedirs(to, exist_ok=True)
    kind = default_kind()
    kind.update(match_kind or {})
    lines = [f"OBS the engine measured: {', '.join(f'{k} {v}' for k, v in kind.items())}" + ("" if kind == KIND else f"; NOT the kind this file names ({KIND})")]
    for p in parts:
        t0 = time.time()
        got = match(to, kind=match_kind) if p == "match" else game(to) if p == "game" else {"puzzles": puzzles, "positions": positions}[p](to, kind=match_kind)
        got.append(f"OBS TIME the part `{p}`: {time.time() - t0:.1f} seconds by the clock")
        for line in got:
            print(line, flush=True)
        lines += got
    print(lines[0], flush=True)
    with open(os.path.join(to, "obs.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def obs(text: str) -> list:
    """The OBS lines of a text that are compared: not those of time, not those of the match (`NOT_COMPARED`)."""
    return [x.strip() for x in text.splitlines() if x.strip().startswith("OBS ") and not x.strip().startswith(NOT_COMPARED)]


def same(a: str, b: str) -> list:
    """The differences of two runs given as texts: lines only in the first (`-`), lines only in the second (`+`). Empty: the same."""
    la, lb = obs(a), obs(b)
    return [f"- {x}" for x in la if x not in lb] + [f"+ {x}" for x in lb if x not in la]


def _rows(path: str) -> list:
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def _by_position(file: str) -> tuple:
    """({position: row}, the rows left out): a row with no position (an error) and every row of a position that is there twice."""
    rows = RT.load(file)
    n = Counter(r.get("fen") for r in rows)
    kept = {r["fen"]: r for r in rows if r.get("fen") and n[r["fen"]] == 1}
    return kept, len(rows) - len(kept)


CONCRETE = ("declined", "too_shallow", "no_question")   # the bins of the right trace where material falls on the line of our move


def refuted(a: str, b: str) -> list:
    """THE POSITIONS THE SECOND RUN LOSES, AND WHOSE LOSS EACH IS (the head). `a`, `b`: folders of rows of this file."""
    import re
    out, kinds, n = [], Counter(), 0
    for seed in SEEDS:
        fa, fb = (os.path.join(d, f"positions_seed{seed}.jsonl") for d in (a, b))
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        ra, rb = _by_position(fa)[0], _by_position(fb)[0]
        for f, r in rb.items():
            x = ra.get(f)
            if x is None or "loss" not in x or "loss" not in r or r["move"] == x["move"] or r["loss"] - x["loss"] < RT.LOSS:
                continue
            n += 1
            who = "the plan picked it" if (r.get("plan") or {}).get("picked") else "the move of the tactics"
            head = f"OBS REFUTED seed {seed}: {r['san']} (loss {r['loss']}, {r['bin']}, {who}) where the first has {x['san']} (loss {x['loss']}, {x['bin']})"
            if r["bin"] not in CONCRETE:
                kinds[(r["bin"], who, "no material falls on the line: no reader of threats shows it")] += 1
                out.append(f"{head}; no material falls on the line; line {r['line']}; {f}")
                continue
            board = chess.Board(f)
            us = board.turn
            board.push_uci(r["move"])
            reply = board.parse_san([t for t in r["line"].split() if not re.match(r"^\d+\.+$", t)][1])
            what = "a capture" if board.is_capture(reply) else "a check" if board.gives_check(reply) else "a quiet move"
            rows = [t for t in LS.threats(board.fen(), not us, order=1, moves=3, replies=True)["rows"] if t["move"] == reply.uci()]
            gain = max([max(t["stake"] if t["order"] == 0 else 0, t["forced"] or 0) for t in rows], default=0)
            seen = "not in the reader's rows" if not rows else "in the reader's rows with nothing obtained or forced" if not gain else f"in the reader's rows with a gain of {gain}"
            kinds[(r["bin"], who, f"their reply is {what}, {seen.split(' with a gain')[0] + (' with a gain' if gain else '')}")] += 1
            out.append(f"{head}; the outside program replies {board.san(reply)}, {what}, {seen}; line {r['line']}; {f}")
    out.append(f"OBS REFUTED: {n} positions where the second run loses {RT.LOSS} centipawns or more than the first")
    tot = Counter()
    for (which, who, why), k in kinds.items():
        tot["the plan picked the move" if who == "the plan picked it" else "the move is the tactics' own"] += k
        tot["no material falls on the line" if which not in CONCRETE else "material falls, their reply not in the reader's rows" if "not in the reader's rows" in why
            else "material falls, their reply in the rows with a gain" if "with a gain" in why else "material falls, their reply in the rows with nothing obtained or forced"] += k
    out.append("OBS REFUTED in sum: " + "; ".join(f"{w} {k}" for w, k in sorted(tot.items())))
    for (which, who, why), k in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])):
        out.append(f"OBS REFUTED by kind: {which}, {who}; {why}: {k}")
    return out


def changed(a: str, b: str) -> list:
    """WHAT DIFFERS BETWEEN TWO RUNS, ROW BY ROW (the head). `a`, `b`: folders holding `puzzles.jsonl` and `positions_seed*.jsonl`."""
    out, yes = [], lambda x: "right" if x else "wrong"
    pa, pb = (os.path.join(d, "puzzles.jsonl") for d in (a, b))
    if os.path.exists(pa) and os.path.exists(pb):
        ra, rb = ({r["id"]: r for r in _rows(p) if not r.get("error")} for p in (pa, pb))
        both = [i for i in ra if i in rb]
        c = Counter((ra[i]["right"], rb[i]["right"]) for i in both)
        out.append(f"OBS CHANGED puzzles: {len(both)} in both runs; right in both {c[True, True]}, wrong in both {c[False, False]}, right in the first alone {c[True, False]}, right in the second alone {c[False, True]}")
        for i in both:
            if ra[i]["right"] != rb[i]["right"]:
                k = next((k for k, (x, y) in enumerate(zip(ra[i]["decisions"], rb[i]["decisions"])) if x["move"] != y["move"]), None)
                x, y = (None, None) if k is None else (ra[i]["decisions"][k], rb[i]["decisions"][k])
                out.append(f"OBS CHANGED puzzle {i} (rating {ra[i]['rating']}): the first {yes(ra[i]['right'])}, the second {yes(rb[i]['right'])}; "
                           + ("no decision of the two differs" if k is None else f"they part at decision {k + 1}: wanted {x['want']}; the first {x['move']} (keeps {x['keeps']}), the second {y['move']} (keeps {y['keeps']})")
                           + f"; {ra[i]['fen']} after {ra[i]['moves'].split()[0]}")
        if len(both) != len(ra) or len(both) != len(rb):
            out.append(f"OBS CHANGED puzzles: in the first run alone {len(ra) - len(both)}, in the second alone {len(rb) - len(both)}")
    for seed in SEEDS:
        fa, fb = (os.path.join(d, f"positions_seed{seed}.jsonl") for d in (a, b))
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        (ra, la), (rb, lb) = _by_position(fa), _by_position(fb)
        if la or lb:
            out.append(f"OBS CHANGED positions, seed {seed}: rows left out (no position, or a position twice in the run): {la} of the first, {lb} of the second")
        diff = [f for f in ra if f in rb and ra[f]["move"] != rb[f]["move"]]
        bins = Counter((str(ra[f].get("bin")), str(rb[f].get("bin"))) for f in diff)
        out.append(f"OBS CHANGED positions, seed {seed}: the move differs in {len(diff)} of {sum(f in rb for f in ra)}; by the bin in the first and in the second: "
                   + ", ".join(f"{x} to {y} {n}" for (x, y), n in sorted(bins.items(), key=lambda kv: (-kv[1], kv[0]))))
        far = [f for f in diff if "loss" in ra[f] and "loss" in rb[f] and abs(ra[f]["loss"] - rb[f]["loss"]) >= RT.LOSS]
        worse = sum(rb[f]["loss"] > ra[f]["loss"] for f in far)
        out.append(f"OBS CHANGED positions, seed {seed}: the loss differs by {RT.LOSS} centipawns or more in {len(far)}: the second loses more in {worse}, less in {len(far) - worse}")
        say = lambda r: f"{r['san']} (loss {r['loss']}, {r['bin']}, says it keeps {r.get('says_keeps')}, {'the plan picked it' if (r.get('plan') or {}).get('picked') else 'the move of the tactics'})"
        for f in sorted(far, key=lambda f: ra[f]["loss"] - rb[f]["loss"]):
            out.append(f"OBS CHANGED position, seed {seed}: the first {say(ra[f])}; the second {say(rb[f])}; best {rb[f].get('best')}; {f}")
    return out or ["OBS CHANGED: the two folders hold no rows of the same part"]


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("run", "same", "changed", "refuted"):
        print(__doc__)
        return 2
    if argv[0] in ("changed", "refuted"):
        if len(argv) != 3:
            print(__doc__)
            return 2
        print("\n".join((changed if argv[0] == "changed" else refuted)(argv[1], argv[2])))
        return 0
    if argv[0] == "same":
        if len(argv) != 3:
            print(__doc__)
            return 2
        with open(argv[1]) as fa, open(argv[2]) as fb:
            diff = same(fa.read(), fb.read())
        print("\n".join(diff) if diff else "THE SAME: every OBS line but those of time and of the match is equal")
        return 1 if diff else 0
    opt = {"--parts": ",".join(PARTS), "--to": "", "--kind": ""}   # `--kind again=blind`: the match alone, with that kind named to our shell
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
    kind = dict(x.split("=", 1) for x in opt["--kind"].split(",") if x)
    if kind and parts != ["match"] and ("game" in parts or not opt["--to"] or os.path.abspath(opt["--to"]) == os.path.abspath(folder()) or any(k not in TRACE_KINDS for k in kind)):
        print(f"`--kind` beside the match: the parts `puzzles` and `positions`, with `--to` naming another folder than the standing one (it holds the engine with no option), and of the options {TRACE_KINDS}")
        return 2
    run(parts, opt["--to"] or None, kind or None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
