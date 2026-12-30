"""TWO KINDS OF THE ENGINE AGAINST EACH OTHER OVER WHOLE GAMES (2026-12-27, roadmap R18; SYSTEM_SPEC 9, 'DERIVED FACTS', (64); SYSTEM_SPEC 1,
strength over whole games).

    python -m catspace.engine.versus run --a planner=advice --b planner=wishes [--openings 200] [--seed 1] [--plies 8] [--to FILE]
    python -m catspace.engine.versus print [--from FILE]

WHY IT IS: the match of the standing measure (`measure.py`, the part `match`) is played against the outside program held to a rating,
which plays by chance: four matches of one engine gave 0.240 to 0.320, so a change of the size one piece makes cannot be seen
there. A change is a choice between TWO KINDS of our own engine, and both read to their end by themselves: set against each other
from the same openings, the games are the same games every time. Nothing here is played by chance but the draw of the openings,
which the seed fixes.
What it is: `openings` openings, each the first `plies` plies of a game people played (the sampler of `right_trace.positions`); each
opening is played TWICE, the kind A white and then the kind B white, each side a session of its own that carries what it read. A
game ends by the one rule of `interface.ended` (the rules' own ends; a position that HAS stood three times; fifty moves complete) or at
`MOST` plies, which counts a half.
What it prints (OBS lines): the score of A with one standard error taken over the PAIRS of games of one opening (the two games of
an opening are not two draws from a hat), the games won, drawn and lost, by colour, how the games ended, what a decision of each kind
cost in questions, what the plan did at a decision (`plan_use`: chose another move than the tactics had in hand, kept the move in hand, served
nothing kept, one move stands, no time, not reached; added 2026-12-29, roadmap R9), the slowest decision against the limit, and the smallest lead it can tell from level (two standard errors).
Takes: two kinds as `option=value[,option=value]` (the options of `engine()`: loop, proposer, planner, standing, again; an empty word is the
engine with no option). Gives: the rows (one a game) in FILE as JSON lines, and the OBS lines.
INTERFACE: `plan_use(record) -> word`; `kind(text) -> options`; `play_pair(job) -> [row, row]`; `lines(rows, a, b) -> OBS lines`; `run(a, b, openings, seed, plies, to) -> OBS lines`.
Who calls: a person, after a change that is a kind behind a door; `tests/test_versus.py`.
WEAK, said: it says which of two kinds of OUR engine wins more against the other, not how either does against other players: both
share every blind spot, and a kind may beat its twin by something only the twin allows. The score against the outside program stays
the measure of strength; this is the sharper tool for one question. A decision the clock cuts (the limit `SECONDS`) is not the same
every time: the slowest is printed so that it is seen.
THE BUDGET (`budget.py`): every core but two, a worker replaced after some pairs, and a run that stops itself where one of its
processes has held more than it may. Disk: one row of text a game in FILE, some hundreds of KiB.
NOT IN IT: no outside program; no rating.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import Counter

import chess

from catspace.engine import budget as BG
from catspace.engine import engine
from catspace.engine import right_trace as RT
from catspace.engine.interface import ended
from catspace.io import paths

OPENINGS, SEED, PLIES, MOST, SECONDS, EXPIRES = 200, 1, 8, 300, 5.0, 3600.0   # INVENTED: the size of a run, the length of an opening, the limits
OPTIONS = ("loop", "proposer", "planner", "standing", "again", "further", "taking")


def default_file() -> str:
    return str(paths.experiment("engine_measure", "versus.jsonl"))


def kind(text: str) -> dict:
    """`planner=advice,proposer=bstar` -> {"planner": "advice", "proposer": "bstar"}; an option not of `OPTIONS`: ValueError."""
    out = dict(p.split("=", 1) for p in text.split(",") if p)
    if set(out) - set(OPTIONS):
        raise ValueError(f"no option {sorted(set(out) - set(OPTIONS))}: {OPTIONS}")
    return out


def _make(options: dict):
    o = dict(options)
    return engine(o.pop("loop"), **o) if "loop" in o else engine(**o)


PLAN_USE = ("chose another move", "kept the move in hand", "served nothing kept", "one move stands", "no time", "not reached")   # `plan_use`


def plan_use(rec: dict) -> str:
    """WHAT THE PLAN DID AT ONE DECISION, read from the record's stages (the slots `plan` and `execute` of the loop by questions), of the
    LAST time the plan was asked in the decision: a move that serves it was kept and it is `another move` than the tactics had in hand, or
    it is `the move in hand` itself (the plan agrees and changes nothing); it was named and `served nothing kept`; `one move stands` by
    the tactics so none was named; there was `no time` for it; or the stage of the plan was `not reached` (a mate in hand, a planner of
    the kind none, a reading the limit cut). MENDED 2026-12-29 after the review: before, a kept move that was the move in hand counted
    as chosen, and the first asking was read, not the last. SAID: a kept move the further asking of the move in hand then refuses
    still counts here; a plan cut by the time between its moves counts as `served nothing kept`."""
    st = [x["data"] for x in rec.get("stages", ())]
    at = max((i for i, d in enumerate(st) if d.get("slot") == "plan"), default=None)
    if at is None:
        return PLAN_USE[5]
    plan = st[at]
    if plan.get("named") is False:
        return PLAN_USE[4] if plan.get("why") == "time" else PLAN_USE[3]
    kept = next((d for d in st[at:] if d.get("slot") == "execute" and d.get("kept")), None)
    return PLAN_USE[2] if kept is None else PLAN_USE[1] if kept.get("move") == plan.get("hand") else PLAN_USE[0]


def play_game(opening: list, white: dict, black: dict, seconds: float = SECONDS, most: int = MOST) -> dict:
    """One game from the opening: `white` and `black` are options of `engine()`. The row: the result for white and what each side's decisions cost."""
    b = chess.Board()
    for u in opening:
        b.push_uci(u)
    side = {True: _make(white).take(chess.STARTING_FEN, opening), False: _make(black).take(chess.STARTING_FEN, opening)}
    cost, use, slow = {True: [], False: []}, {True: [], False: []}, 0.0
    while ended(b) is None and len(b.move_stack) < most:
        t0 = time.time()
        rec = side[b.turn].read(seconds)
        slow = max(slow, time.time() - t0)
        u = (rec["move"] or {}).get("uci")
        if u is None or chess.Move.from_uci(u) not in b.legal_moves:
            raise ValueError(f"no legal move was given at {b.fen()}: {u!r}")
        cost[b.turn].append(len(RT.trace(rec)))
        use[b.turn].append(PLAN_USE.index(plan_use(rec)))
        b.push_uci(u)
        for s in side.values():
            s.apply(u)
    end = ended(b)
    return {"plies": len(b.move_stack), "ended": end.termination.name.lower() if end else None,
            "white_points": 0.5 if end is None or end.winner is None else 1.0 if end.winner else 0.0,
            "questions_white": cost[True], "questions_black": cost[False], "plan_white": use[True], "plan_black": use[False], "slowest": round(slow, 3), "material_white": RT.material(b, True),
            "san": chess.Board().variation_san(b.move_stack)}


def play_pair(job) -> list:
    """The two games of one opening: A white, then B white. Each row says the points of A. An error is a row that says so."""
    i, opening, a, b, seconds, most = job
    rows = []
    for a_white in (True, False):
        row = {"opening": i, "a_is": "white" if a_white else "black", "error": None}
        try:
            g = play_game(opening, a if a_white else b, b if a_white else a, seconds, most)
            row.update(g, a_points=g["white_points"] if a_white else 1.0 - g["white_points"],
                       questions_a=g["questions_white" if a_white else "questions_black"], questions_b=g["questions_black" if a_white else "questions_white"],
                       plan_a=g["plan_white" if a_white else "plan_black"], plan_b=g["plan_black" if a_white else "plan_white"])
        except Exception as e:   # counted, not hidden
            row["error"] = repr(e)[:200]
        rows.append(row)
    BG.check("versus")   # outside the try: a process over its budget stops the run, it is not a row
    return rows


def lines(rows: list, a: str = "A", b: str = "B") -> list:
    tag = f"OBS VERSUS `{a or 'the engine'}` (A) against `{b or 'the engine'}` (B)"
    by = {}
    for r in rows:
        by.setdefault(r["opening"], []).append(r)
    pairs = [v for v in by.values() if len(v) == 2 and not any(r["error"] for r in v)]
    ok = [r for v in pairs for r in v]
    out = [f"{tag}: {len(by)} openings, each played twice with the colours changed; {len(pairs)} whole pairs, {len(by) - len(pairs)} left out (an error, or one game missing)"]
    if not pairs:
        return out
    pair_score = [sum(r["a_points"] for r in v) / 2 for v in pairs]
    err = statistics.stdev(pair_score) / len(pair_score) ** 0.5 if len(pair_score) > 1 else 0.0
    won, lost = sum(r["a_points"] == 1.0 for r in ok), sum(r["a_points"] == 0.0 for r in ok)
    out.append(f"{tag}: SCORE OF A {statistics.mean(pair_score):.3f} of {len(ok)} games (won {won}, drawn {len(ok) - won - lost}, lost {lost}); one standard error {err:.3f}, "
               f"taken over the pairs; a lead under {2 * err:.3f} is not told from level")
    for c in ("white", "black"):
        rs = [r for r in ok if r["a_is"] == c]
        out.append(f"{tag}, A {c}: score {statistics.mean(r['a_points'] for r in rs):.3f} of {len(rs)}")
    out.append(f"{tag}, the pairs: A took both games in {sum(s == 1.0 for s in pair_score)}, B both in {sum(s == 0.0 for s in pair_score)}, level in {sum(s == 0.5 for s in pair_score)}")
    ends = Counter(r["ended"] or "not ended" for r in ok)
    out.append(f"{tag}, how the games ended: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(ends.items())) + f"; plies a game median {statistics.median(r['plies'] for r in ok)}")
    qa, qb = [q for r in ok for q in r["questions_a"]], [q for r in ok for q in r["questions_b"]]
    if qa and qb:
        out.append(f"{tag}, questions asked a decision: A median {statistics.median(qa)}, mean {statistics.mean(qa):.2f} over {len(qa)}; B median {statistics.median(qb)}, mean {statistics.mean(qb):.2f} over {len(qb)}")
    for who, key in (("A", "plan_a"), ("B", "plan_b")):   # rows kept before 2026-12-29 carry no such mark and print no such line
        c = Counter(PLAN_USE[x] for r in ok for x in r.get(key, ()))
        if c:
            n = sum(c.values())
            out.append(f"{tag}, what the plan did at a decision of {who}: " + ", ".join(f"{k} {c[k] / n:.3f}" for k in PLAN_USE) + f"; of {n} decisions")
    out.append(f"OBS TIME versus: the slowest decision {max(r['slowest'] for r in ok):.2f} seconds")
    return out


def run(a: str, b: str, openings: int = OPENINGS, seed: int = SEED, plies: int = PLIES, to: str | None = None, workers: int | None = None,
        seconds: float = EXPIRES, a_move: float = SECONDS, most: int = MOST) -> list:
    import multiprocessing as mp
    ka, kb = kind(a), kind(b)
    jobs = [(i, o, ka, kb, a_move, most) for i, o in enumerate(RT.positions(openings, plies, plies, seed))]
    rows, end, t0, stopped = [], time.time() + seconds, time.time(), None
    with mp.Pool(workers or BG.WORKERS, maxtasksperchild=BG.TASKS_A_WORKER) as pool:
        try:
            for pair in pool.imap_unordered(play_pair, jobs):
                rows += pair
                if time.time() > end:   # the run expires: what is done is kept, and the first line says how many pairs are whole
                    break
        except MemoryError as e:   # a worker over its budget stops the run; the pairs that were whole are kept and written first
            stopped = e
        pool.terminate()
    rows.sort(key=lambda r: (r["opening"], r["a_is"] != "white"))
    if to:
        os.makedirs(os.path.dirname(to) or ".", exist_ok=True)
        with open(to, "w") as f:
            f.write(json.dumps({"a": a, "b": b, "openings": openings, "seed": seed, "plies": plies}) + "\n")
            f.writelines(json.dumps(r) + "\n" for r in rows)
    if stopped is not None:
        print("\n".join(lines(rows, a, b)), flush=True)
        raise stopped
    return lines(rows, a, b) + [f"OBS TIME versus: {time.time() - t0:.1f} seconds by the clock; the openings: the first {plies} plies of {openings} games people played, seed {seed}"]


def load(file: str) -> tuple:
    with open(file) as f:
        head, *rows = [json.loads(x) for x in f if x.strip()]
    return head, rows


def main(argv: list) -> int:
    opt = {"--a": "", "--b": "", "--openings": str(OPENINGS), "--seed": str(SEED), "--plies": str(PLIES), "--to": default_file(), "--from": default_file(),
           "--workers": "0", "--seconds": str(EXPIRES)}
    cmd, rest = (argv[0] if argv else ""), argv[1:]
    for k, v in zip(rest[::2], rest[1::2]):
        if k not in opt:
            print(__doc__)
            return 2
        opt[k] = v
    if cmd == "run":
        print("\n".join(run(opt["--a"], opt["--b"], int(opt["--openings"]), int(opt["--seed"]), int(opt["--plies"]), opt["--to"], int(opt["--workers"]) or None, float(opt["--seconds"]))))
        return 0
    if cmd == "print":
        head, rows = load(opt["--from"])
        print("\n".join(lines(rows, head["a"], head["b"])))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
