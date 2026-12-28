"""WHERE THE GAMES AGAINST THE OUTSIDE PROGRAM ARE LOST (2026-12-27, roadmap R20; SYSTEM_SPEC 9, 'DERIVED FACTS', (66); SYSTEM_SPEC 1, strength
over whole games).

    python -m catspace.engine.lost_games run [--from MATCH.jsonl] [--to FILE] [--games N]
    python -m catspace.engine.lost_games print [--from FILE]

WHY IT IS: the right trace sorts the engine's losses on positions of games PEOPLE played. The order of the work was set from that.
The games the engine itself loses may be lost elsewhere: this asks them.
What it is: for every game of a match file (`measure.py`, the part `match`: `match.jsonl`) that ours lost, EVERY decision of ours
is read again from the moves that led to it and sorted by the right trace (`right_trace.sort`, REUSED: its bins, its judge, its
kept answers), so nothing here judges or labels by itself. Then, a game at a time: THE FIRST LOSING DECISION, the first one whose
bin is not `fine` (a loss of 150 centipawns or more by the outside program at depth 14) made from a position the outside program
did not yet hold lost for us (`LOST`); how many losing decisions the game holds; what the outside program said of the position
before the first one.
What it prints (OBS lines): the bins of the first losing decisions; of all losing decisions; the ply of the first; how many a game;
the games with none (lost by many small steps, or from a position already lost after the opening's random plies); and how often
the decision read again is not the move the game holds (a reading the clock cut then, or a past the shell carried otherwise).
Takes: a match file. Gives: FILE, one row of JSON a decision; the OBS lines.
INTERFACE: `decisions(game) -> [(ply, moves before)]`; `one(job) -> rows`; `lines(rows, games) -> OBS lines`; `run(...)`.
Who calls: a person; `tests/test_lost_games.py`.
THE BUDGET (`budget.py`): every core but two; a worker holds one engine and one outside program (64 MiB of table); about 6000
decisions at a quarter of a second each. Disk: some MiB of rows, and the judge's kept answers grow by what is new.
WEAK, said: the judge is the outside program at depth 14, as in the right trace, and sees what it sees; a decision is read again
without the session the shell carried, so a few differ from the game; "the first" is the first by that judge, and a game may have
been lost in the judge's eyes by smaller steps before it. One match: directions.
NOT IN IT: any change to how the engine plays.
"""
from __future__ import annotations

import io
import json
import os
import statistics
import sys
import time
from collections import Counter

import chess
import chess.pgn

from catspace.engine import budget as BG
from catspace.engine import right_trace as RT
from catspace.io import paths

LOST = -300        # INVENTED: a position the judge holds at this or worse for us, in centipawns, is "already lost": a loss from there is not the first
EXPIRES = 3000.0
KIND = {"proposer": "bstar", "planner": "wishes", "standing": None}   # the engine with no option, as `right_trace.sort` is given it


def match_file() -> str:
    return str(paths.experiment("engine_measure", "match.jsonl"))


def default_file() -> str:
    return str(paths.experiment("engine_measure", "lost_games.jsonl"))


def moves_of(game: dict) -> list:
    return [m.uci() for m in chess.pgn.read_game(io.StringIO(game["san"])).mainline_moves()]


def decisions(game: dict) -> list:
    """[(ply, the moves before it)] for every move ours made in the game (the first plies of the match are drawn by chance: left out)."""
    from catspace.engine.measure import OPENING
    mv, white = moves_of(game), game["ours"] == "white"
    return [(k, mv[:k]) for k in range(OPENING, len(mv)) if (k % 2 == 0) == white]


_ORC = None


def one(game: dict) -> list:
    """Every decision of ours in one game, sorted. A decision that raised is a row that says so."""
    global _ORC
    BG.check("the lost games")
    if _ORC is None:
        _ORC = RT.oracle()
    mv, out = moves_of(game), []
    for k, before in decisions(game):
        try:
            r = RT.sort(chess.STARTING_FEN, before, _ORC, with_needed=False, **KIND)
            out.append({"game": game["game"], "ply": k, "played": mv[k], "read": r.get("move"), "bin": r.get("bin"), "loss": r.get("loss"), "before": r.get("before"),
                        "questions": r.get("questions"), "fen": r.get("fen"), "san": r.get("san"), "best": r.get("best"), "error": None})
        except Exception as e:   # counted, not hidden
            out.append({"game": game["game"], "ply": k, "played": mv[k], "bin": None, "error": repr(e)[:200]})
    return out


def first_losing(rows: list):
    """Of one game's rows in order: the first whose bin is a loss, made from a position not yet lost; None where there is none."""
    for r in rows:
        if r.get("bin") not in (None, "fine") and r.get("before") is not None and r["before"] > LOST:
            return r
    return None


def lines(rows: list, games: int) -> list:
    tag = "OBS LOST GAMES"
    by = {}
    for r in rows:
        by.setdefault(r["game"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["ply"])
    ok = [r for r in rows if r.get("bin")]
    same = sum(r["read"] == r["played"] for r in ok)
    out = [f"{tag}: {games} games ours lost, {len(by)} read; {len(rows)} decisions of ours read again, {len(ok)} judged, {len(rows) - len(ok)} not (an error, or no move); "
           f"the decision read again is the move of the game in {same} of {len(ok)}"]
    if not ok:
        return out
    bins = lambda rs: ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["bin"] for r in rs).items(), key=lambda x: -x[1]))
    losing = [r for r in ok if r["bin"] != "fine"]
    first = {g: first_losing(v) for g, v in by.items()}
    got = [r for r in first.values() if r is not None]
    out.append(f"{tag}, every decision: {bins(ok)}; a loss is {RT.LOSS} centipawns or more by the outside program at depth {RT.DEPTH}")
    out.append(f"{tag}, THE FIRST LOSING DECISION of a game (the first loss from a position the judge held above {LOST} for us): found in {len(got)} of {len(by)} games; its bins: {bins(got) if got else 'none'}")
    if got:
        out.append(f"{tag}, the first losing decision: ply median {statistics.median(r['ply'] for r in got)}, the earliest {min(r['ply'] for r in got)}; the judge's score before it, centipawns for us, median {statistics.median(r['before'] for r in got)}; "
                   f"its loss median {statistics.median(min(r['loss'], 1000) for r in got)} (capped at 1000)")
    per = [sum(1 for r in v if r.get("bin") not in (None, "fine")) for v in by.values()]
    out.append(f"{tag}, losing decisions a game: median {statistics.median(per)}, most {max(per)}; games with none {sum(p == 0 for p in per)}, with one {sum(p == 1 for p in per)}, with five or more {sum(p >= 5 for p in per)}")
    after = [r for g, v in by.items() if first[g] is not None for r in v if r["ply"] > first[g]["ply"] and r.get("bin") not in (None, "fine")]
    out.append(f"{tag}, the losing decisions AFTER the first of their game: {len(after)}; their bins: {bins(after) if after else 'none'}")
    out.append(f"{tag}, all {len(losing)} losing decisions by what the judge held before them: not yet lost (above {LOST}) {sum(r['before'] > LOST for r in losing)}, already lost {sum(r['before'] <= LOST for r in losing)}")
    open_ = [r for r in losing if r["before"] > LOST]
    out.append(f"{tag}, the {len(open_)} losing decisions made from a position not yet lost: their bins: {bins(open_) if open_ else 'none'}")
    for name, lo, hi in (("to ply 20", 0, 20), ("ply 21 to 60", 21, 60), ("after ply 60", 61, 10 ** 6)):
        band = [r for r in ok if lo <= r["ply"] <= hi and r["before"] > LOST]
        bad = [r for r in band if r["bin"] != "fine"]
        if band:
            out.append(f"{tag}, decisions from a position not yet lost, {name}: {len(band)}, of them losing {len(bad)} ({100 * len(bad) / len(band):.0f} in a hundred); their bins: {bins(bad) if bad else 'none'}")
    return out


def run(source: str | None = None, to: str | None = None, games: int | None = None, workers: int | None = None, seconds: float = EXPIRES) -> list:
    import multiprocessing as mp
    with open(source or match_file()) as f:
        lost = [g for g in (json.loads(x) for x in f if x.strip()) if not g.get("error") and g["points"] == 0.0]
    lost = lost[:games] if games else lost
    rows, end, t0 = [], time.time() + seconds, time.time()
    with mp.Pool(workers or BG.WORKERS, maxtasksperchild=BG.TASKS_A_WORKER) as pool:
        for got in pool.imap_unordered(one, lost):
            rows += got
            if time.time() > end:   # the run expires: what is done is kept
                break
        pool.terminate()
    to = to or default_file()
    os.makedirs(os.path.dirname(to) or ".", exist_ok=True)
    with open(to, "w") as f:
        f.write(json.dumps({"games": len(lost), "from": source or match_file()}) + "\n")
        f.writelines(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: (r["game"], r["ply"])))
    return lines(rows, len(lost)) + [f"OBS TIME lost games: {time.time() - t0:.1f} seconds by the clock"]


def main(argv: list) -> int:
    opt = {"--from": "", "--to": "", "--games": "0", "--workers": "0"}
    cmd, rest = (argv[0] if argv else ""), argv[1:]
    for k, v in zip(rest[::2], rest[1::2]):
        if k not in opt:
            print(__doc__)
            return 2
        opt[k] = v
    if cmd == "run":
        print("\n".join(run(opt["--from"] or None, opt["--to"] or None, int(opt["--games"]) or None, int(opt["--workers"]) or None)))
        return 0
    if cmd == "print":
        with open(opt["--from"] or default_file()) as f:
            head, *rows = [json.loads(x) for x in f if x.strip()]
        print("\n".join(lines(rows, head["games"])))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
