"""THE HARNESS OF THE FIRST READING: WHAT EACH THING THE READING SAYS OF A MOVE EARNS, AGAINST BASELINES, ON PUZZLES NOT STUDIED (branch
`explain`, 2026-12-24, stage AA; SYSTEM_SPEC 9, 'DERIVED FACTS', (37); Kaveh: "I feel like we don't have the proper harness to design this ...
how would we make sure that our search finds good facts? We need to label good facts", "I want it to be fact-based", "measure like 10 times and
cut once", then "Okay, do it").

What it is: a measurement of `cs_threats.ends` (`rust/threats_reader/src/ends.rs`) and of nothing else. THE UNIT is one turn of the solver in one
puzzle of the Lichess file (the row's first move is the other side's; the solver's are the second, the fourth, ...; the file's own rule is that
the solver's move is the only good one, but for a last move that mates). At each unit every legal move is put in ONE CLASS by what the reading
says of it:
  `mate` (a landing on their king playable now with no answer); `covers all, answered` (a check that covers every free place, answered);
  `needs` (a check that leaves a place open); `a check not named`; `nothing said` (no check).
and, beside the class, whether the reading STRIKES it (a tie of our own king: it lets a mate in, or comes to no move).
WHAT IS PRINTED, by theme and by first turn or later turn:
  THE GATE: of the solver's moves that mate by the rules, how many the reading calls `mate`. It must hold before anything else is read.
  SOUND: the solver's moves the reading strikes. Must be none.
  EACH CLASS: its moves, the solver's moves among them, the hit rate; beside THE BASELINES any move, any check, any taking. A class is said to
    EARN only where its hit rate is more than two standard errors from the baseline `any check` (the rule written before the held-out run;
    `any check` because the classes are kinds of check); else it is said to earn nothing.
  SILENT: the solver's moves in `nothing said`.
  THE COST: milliseconds a unit.
THE TWO SETS: `work`, the first `WORK_ROWS` rows of the file, looked at freely; `held`, the rows after them, run at milestones and never tuned
on. Each takes the first `--n` puzzles of each theme in its rows, so a run is the same run every time.
Takes: `python -m catspace.incubator.analyst.experiments.explain.ends_bench [--set work|held] [--n N] [--themes a,b,...] [--follow N]`.
Gives: OBS lines; it writes nothing. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines. All cores.
NOT IN IT, said: whether following an idea further finds the solution (no search reads these facts yet; the measure to add then is the
questions to the solution with and without a kind of fact); the themes are the file's labels of a whole puzzle, not of a move.
INVENTED numbers, an experiment's: 200000 rows for the working set, 400000 rows read of the held-out set, two standard errors.
"""
from __future__ import annotations

import csv
import io
import multiprocessing as mp
import sys
import time
from collections import Counter

import chess
import cs_threats
import zstandard

from catspace.io import paths

WORK_ROWS, HELD_ROWS, ERRORS = 200_000, 400_000, 2.0
THEMES = ["mateIn1", "mateIn2", "mateIn3", "backRankMate", "defensiveMove", "quietMove", "sacrifice", "deflection", "fork", "endgame", "middlegame"]
CLASSES = ["mate", "covers all, answered", "needs", "a check not named", "nothing said"]
FOLLOW = cs_threats.ENDS_FOLLOW


def classes(b: chess.Board, follow: int) -> tuple[dict, set, bool]:
    """Every legal move's class by the reading, the moves it strikes, and whether their king's frame was read."""
    e = cs_threats.ends(b.fen(), follow=follow)
    us, them = (e["sides"][0], e["sides"][1]) if b.turn else (e["sides"][1], e["sides"][0])
    said = {l["now"]: "mate" if l["mate"] else "needs" if l["needs"] else "covers all, answered" for l in them["landings"] if l["now"] and l["followed"]}
    out = {m.uci(): said.get(m.uci(), "a check not named" if b.gives_check(m) else "nothing said") for m in b.legal_moves}
    return out, {u for t in us["ties"] for u in t[2] + t[4]}, them["read"]


def unit(row: tuple) -> list:
    """One puzzle: for each turn of the solver, (first turn?, counts)."""
    fen, moves, follow = row
    b, ms, out = chess.Board(fen), moves.split(), []
    b.push_uci(ms[0])
    for i in range(1, len(ms), 2):
        t0 = time.perf_counter()
        cls, struck, read = classes(b, follow)
        spent = time.perf_counter() - t0
        c: Counter = Counter()
        sol = ms[i]
        solution = chess.Move.from_uci(sol)
        c["units"] += 1
        c["seconds"] += spent
        c["in check, their frame not read"] += not read
        for m in b.legal_moves:
            u = m.uci()
            for name in (cls[u], "BASE any move", *(["BASE any check"] if b.gives_check(m) else []), *(["BASE any taking"] if b.is_capture(m) else [])):
                c["moves: " + name] += 1
                c["sol: " + name] += u == sol
        c["sol struck"] += sol in struck
        c["struck"] += len(struck)
        after = b.copy(stack=False)
        after.push(solution)
        if after.is_checkmate():
            c["gate: mates by the rules"] += 1
            c["gate: said mate"] += cls[sol] == "mate"
            c["gate: missed, their frame not read"] += cls[sol] != "mate" and not read
            c["gate: missed, the king's own move"] += cls[sol] != "mate" and read and b.piece_type_at(solution.from_square) == chess.KING
        out.append((i == 1, c))
        b.push(solution)
        if i + 1 < len(ms):
            b.push_uci(ms[i + 1])
    return out


def rows_of(which: str, themes: list, n: int) -> dict:
    """The first `n` puzzles of each theme in the set's rows: {theme: [(fen, moves)]}."""
    path = paths.assets_dir() / "lichess" / "lichess_db_puzzle.csv.zst"
    lo, hi = (0, WORK_ROWS) if which == "work" else (WORK_ROWS, WORK_ROWS + HELD_ROWS)
    got: dict = {t: [] for t in themes}
    with open(path, "rb") as fh:
        rd = csv.reader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"))
        next(rd)
        for i, r in enumerate(rd):
            if i < lo:
                continue
            if i >= hi or all(len(v) >= n for v in got.values()):
                break
            for t in set(r[7].split()) & got.keys():
                if len(got[t]) < n:
                    got[t].append((r[1], r[2]))
    return got


def rate(k: int, n: int) -> str:
    return f"{100 * k / n:.1f} in 100" if n else "none"


def report(which: str, theme: str, turn: str, c: Counter) -> None:
    tag = f"OBS ends_bench {which} `{theme}`, {turn}"
    n = c["units"]
    print(f"{tag}: {n} units, {1000 * c['seconds'] / max(n, 1):.2f} ms a unit; their frame not read (we are in check) at {c['in check, their frame not read']}")
    if c["gate: mates by the rules"]:
        print(f"{tag}: THE GATE: of {c['gate: mates by the rules']} solver's moves that mate by the rules, {c['gate: said mate']} said `mate`")
    print(f"{tag}: SOUND: {c['sol struck']} solver's moves struck (of {c['struck']} moves struck, {rate(c['struck'], c['moves: BASE any move'])} of all moves)")
    bm, bs = c["moves: BASE any check"], c["sol: BASE any check"]
    base = bs / bm if bm else 0.0
    for name in ("BASE any move", "BASE any check", "BASE any taking"):
        print(f"{tag}: {name}: {c['moves: ' + name]} moves, {c['sol: ' + name]} of the solver's, hit rate {rate(c['sol: ' + name], c['moves: ' + name])}")
    for name in CLASSES:
        m, s = c["moves: " + name], c["sol: " + name]
        if not m:
            print(f"{tag}: class `{name}`: no move")
            continue
        p = s / m
        se = (base * (1 - base) / m) ** 0.5 if 0 < base < 1 else 0.0
        earns = "" if name == "nothing said" else ("; EARNS, above any check" if se and p - base > ERRORS * se else "; BELOW any check" if se and base - p > ERRORS * se else "; earns nothing over any check")
        print(f"{tag}: class `{name}`: {m} moves, {s} of the solver's, hit rate {rate(s, m)}{earns}")
    print(f"{tag}: SILENT: {c['sol: nothing said']} of {n} solver's moves have nothing said of them ({rate(c['sol: nothing said'], n)})")


def main(argv: list[str]) -> None:
    which, n, themes, follow = "work", 2000, THEMES, FOLLOW
    while argv and argv[0].startswith("--"):
        if argv[0] == "--set":
            which = argv[1]
        elif argv[0] == "--n":
            n = int(argv[1])
        elif argv[0] == "--themes":
            themes = argv[1].split(",")
        elif argv[0] == "--follow":
            follow = int(argv[1])
        argv = argv[2:]
    assert which in ("work", "held"), which
    t0 = time.time()
    got = rows_of(which, themes, n)
    print(f"OBS ends_bench {which}: {sum(map(len, got.values()))} puzzles of {len(themes)} themes read in {time.time() - t0:.1f} s (follow {follow}, at most {n} a theme)")
    whole: Counter = Counter()
    with mp.Pool() as pool:
        for theme in themes:
            t1 = time.time()
            sums = {True: Counter(), False: Counter()}
            for turns in pool.imap_unordered(unit, [(f, m, follow) for f, m in got[theme]], chunksize=64):
                for first, c in turns:
                    sums[first].update(c)
                    whole.update(c)
            report(which, theme, "the first turn", sums[True])
            if sums[False]["units"]:
                report(which, theme, "later turns", sums[False])
            print(f"OBS ends_bench {which} `{theme}`: {len(got[theme])} puzzles in {time.time() - t1:.1f} s")
    g, s = whole["gate: mates by the rules"], whole["gate: said mate"]
    print(f"OBS ends_bench {which} ALL THEMES (a puzzle of two themes is counted under each): {whole['units']} units; THE GATE {s} of {g} ({g - s} missed: {whole['gate: missed, their frame not read']} where we are in check and their frame is not read, {whole['gate: missed, the king\'s own move']} a move of the king itself, {g - s - whole['gate: missed, their frame not read'] - whole['gate: missed, the king\'s own move']} other); SOUND: {whole['sol struck']} solver's moves struck; {time.time() - t0:.1f} s in all")


if __name__ == "__main__":
    main(sys.argv[1:])
