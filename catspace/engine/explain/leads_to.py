"""WHEN A FACT BECOMES TRUE, A FACT ABOUT THE FUTURE: the first measurement (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM ABOUT THE FUTURE";
Kaveh: "We need some way to claim 'if fact becomes true, then fact about the future'", and "Ok" to this step). A measurement in sleep; it decides no
move.

THE CLAIM MEASURED. WHEN: a known concept (`macro_states/concepts.py`) of the side that moves, of the other side or of the board RISES or FALLS by a
quiet move (no taking, no check, no promotion). THEN, one of: (1) the outside program's expected score of that move; (2) the move is NEAR the best
move of the position; (3) material is won, or lost, in the future of the move; (4) another concept rises or falls in the future of the move.
THE FUTURE of a move is the outside program's own line after it, `LEADS_HORIZON` plies, read on while the line goes on taking. So the pool of this
future is the outside program against itself at `QUIET_DEPTH`, and it is named in every line printed.
THE COMPARISON IS INSIDE ONE POSITION: the quiet moves that make the fact change against the quiet moves of the same position that do not. A position
with only one of the two says nothing and is not counted. This is what keeps "the side already winning makes the good facts true" out of the number.
THE CHECK AGAINST CHANCE: the games are cut in two halves by their number and a claim must hold in both; and the same tables are made once more with
the changes of each position dealt out to its moves at random, which says how many claims as strong come from nothing.

INTERFACE (written before the body).
  `NAMES`                      the facts in order, each (name, how it is said): a concept of a side twice ("the mover" is the side that makes the move).
  `vector(b, mover) -> list`   the facts of `b` in that order, `mover` a colour.
  `changes(a, c) -> list`      [(place, +1 or -1)] where the fact rises or falls from the vector `a` to the vector `c`.
  `future(b, move, line) -> (changes at the move, changes after it, material moved, plies read)`
  `table(rows, deal=None, keep=None) -> Table`   the counts over `rows` (what a worker returns); `deal`: a seeded random generator, the changes dealt
                               at random; `keep(move) -> bool`: THE CONTEXT, the moves compared (`safe`: the move leaves no more of its own units to be taken).
  `python -m catspace.engine.explain.leads_to [games [name] | print [name]]`   prints OBS lines; keeps every position in
                               `paths.experiment("explain", name)` (`leads_to_part.jsonl` where not given) as it comes, and goes on from what
                               that file holds (`print`: the tables again from what was kept). `kept(name) -> rows`.
Who calls: nobody yet. What a kept claim is used for (the prior, the sentence of an explanation) is not built.
NOT IN IT, named: a context beside the fact that changes (the claim is over every position); the future of a pool of people; a proved claim.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from catspace.engine import budget
from catspace.engine.explain import limits as L
from catspace.engine.explain import quiet as Q
from catspace.engine.macro_states import concepts as C
from catspace.engine.threats import threat_reader as R
from catspace.io import paths

NAMES: list[tuple[str, str]] = []
for _c in C.CONCEPTS:
    NAMES += ([(f"{_c.key}.mover", f"the mover: {_c.said}"), (f"{_c.key}.other", f"the other side: {_c.said}")] if _c.per_side
              else [(_c.key, f"the board: {_c.said}")])
F = len(NAMES)
FIXED = ["score", "near", "won", "lost"]   # the targets that are not facts, in the order of the columns


def vector(b: chess.Board, mover: bool) -> list[int]:
    out = []
    for c in C.CONCEPTS:
        out += [int(c.rule(b, mover)), int(c.rule(b, not mover))] if c.per_side else [int(c.rule(b, True))]
    return out


def changes(a: list[int], c: list[int]) -> list[tuple[int, int]]:
    return [(i, 1 if y > x else -1) for i, (x, y) in enumerate(zip(a, c)) if x != y]


def _balance(b: chess.Board, mover: bool) -> int:
    return sum(w * (len(b.pieces(p, mover)) - len(b.pieces(p, not mover))) for p, w in R.WORTH.items() if p != chess.KING)


def future(b: chess.Board, move: chess.Move, line: list) -> tuple[list, list, int, int]:
    """`line`: the moves that follow `move`. Read `LEADS_HORIZON` plies of it, and on while the next move of the line takes."""
    mover = b.turn
    before, bal = vector(b, mover), _balance(b, mover)
    x = b.copy(stack=False)
    x.push(move)
    after = vector(x, mover)
    read = 0
    for m in line:
        if read >= L.LEADS_HORIZON and not x.is_capture(m):
            break
        x.push(m)
        read += 1
    return changes(before, after), changes(after, vector(x, mover)), _balance(x, mover) - bal, read


def _position(job: dict) -> dict:
    b = chess.Board(job["fen"])
    mover, n, t = b.turn, b.legal_moves.count(), time.time()
    infos = Q._ENGINE.analyse(b, chess.engine.Limit(depth=L.QUIET_DEPTH, time=L.QUIET_SECONDS_MOST), multipv=n)
    best = max(i["score"].pov(mover).wdl(model="sf").expectation() for i in infos)
    moves, loud = [], []
    for info in infos:
        m = info["pv"][0]
        if b.is_capture(m) or b.gives_check(m) or m.promotion:
            loud.append({"move": m.uci(), "expected": info["score"].pov(mover).wdl(model="sf").expectation()})   # kept since 2026-12-28, read by `sayings.py`
            continue
        at, later, mat, read = future(b, m, info["pv"][1:])
        moves.append({"move": m.uci(), "expected": info["score"].pov(mover).wdl(model="sf").expectation(), "at": at, "later": later, "material": mat,
                      "read": read})
    return {**job, "moves_legal": n, "best": best, "moves": moves, "loud": loud, "in_check": b.is_check(), "seconds": time.time() - t,
            "depth": min(i.get("depth", 0) for i in infos)}


@dataclass
class Table:
    """for each half of the games: over the positions that hold both kinds of move, the sum of the mean target of the moves WITH a change and of the
    moves WITHOUT it; how many such positions; how many moves with the change. Rows: 2F changes (rises, then falls). Columns: FIXED, then 2F changes."""
    with_: np.ndarray
    without: np.ndarray
    positions: np.ndarray
    moves: np.ndarray

    def rates(self, half: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rate with, rate without, positions), of one half or of all"""
        s = [half] if half is not None else [0, 1]
        n = sum(self.positions[h] for h in s)
        d = np.maximum(n, 1)[:, None]
        return sum(self.with_[h] for h in s) / d, sum(self.without[h] for h in s) / d, n


def _marks(pairs: list, k: int) -> np.ndarray:
    out = np.zeros(2 * F)
    for i, s in pairs:
        out[i if s > 0 else F + i] = 1
    return out


KEY = {k: i for i, (k, _) in enumerate(NAMES)}
# THE CONTEXT `safe`: the move does not raise the mover's units hanging nor its units attacked by a unit of less worth. Two facts of the vocabulary,
# taken because the first tables showed them to be the largest changes of all (a move that leaves a unit to be taken); not a rule of play.
UNSAFE = {(KEY["hanging.mover"], 1), (KEY["attacked_by_lesser.mover"], 1)}


def safe(m: dict) -> bool:
    return not any((i, s) in UNSAFE for i, s in m["at"])


def table(rows: list, deal: random.Random | None = None, keep=None) -> Table:
    cols = len(FIXED) + 2 * F
    t = Table(np.zeros((2, 2 * F, cols)), np.zeros((2, 2 * F, cols)), np.zeros((2, 2 * F)), np.zeros((2, 2 * F)))
    for r in rows:
        ms = [m for m in r["moves"] if keep is None or keep(m)]
        if len(ms) < 2:
            continue
        ev = np.array([_marks(m["at"], 0) for m in ms])
        if deal is not None:
            ev = ev[deal.sample(range(len(ms)), len(ms))]
        tg = np.array([[m["expected"], float(r["best"] - m["expected"] <= L.QUIET_NEAR[0]), float(m["material"] >= L.LEADS_MATERIAL),
                        float(m["material"] <= -L.LEADS_MATERIAL)] + list(_marks(m["later"], 0)) for m in ms])
        nw = ev.sum(0)
        nn = len(ms) - nw
        ok = (nw > 0) & (nn > 0)
        sw = ev.T @ tg
        h = r["game"] % 2
        t.with_[h][ok] += sw[ok] / nw[ok, None]
        t.without[h][ok] += (tg.sum(0)[None, :] - sw[ok]) / nn[ok, None]
        t.positions[h] += ok
        t.moves[h] += nw
    return t


def said(i: int) -> str:
    return f"{NAMES[i % F][1]}, {'rises' if i < F else 'falls'}"


def _held(t: Table) -> tuple[np.ndarray, np.ndarray]:
    """for every (change, target): the smaller size of the difference over the two halves where both halves agree in sign and each holds enough
    positions (0 elsewhere), and the sign"""
    w0, n0, p0 = t.rates(0)
    w1, n1, p1 = t.rates(1)
    d0, d1 = w0 - n0, w1 - n1
    ok = ((p0 >= L.LEADS_LEAST_POSITIONS) & (p1 >= L.LEADS_LEAST_POSITIONS))[:, None] & (np.sign(d0) == np.sign(d1))
    return np.where(ok, np.minimum(np.abs(d0), np.abs(d1)), 0.0), np.sign(d0)


def _show(title: str, t: Table, dealt: Table, col: int | None, unit: str) -> None:
    """the strongest claims of one target (`col`) or of the fact-to-fact pairs (`col` None), and how many as strong the dealt table holds"""
    size, sign = _held(t)
    dsize, _ = _held(dealt)
    if col is None:
        size, dsize = size[:, len(FIXED):].copy(), dsize[:, len(FIXED):].copy()
        for i in range(2 * F):   # a fact is not a claim about itself
            for j in (i % F, F + i % F):
                size[i, j] = dsize[i, j] = 0
        sign = sign[:, len(FIXED):]
        off = len(FIXED)
    else:
        size, dsize, sign, off = size[:, [col]], dsize[:, [col]], sign[:, [col]], col
    order = sorted(zip(*np.nonzero(size)), key=lambda ij: -size[ij])[:L.LEADS_SHOWN]
    w, n, p = t.rates()
    w0, n0, _ = t.rates(0)
    w1, n1, _ = t.rates(1)
    for i, j in order:
        c = off + j
        then = f"then `{said(j)}` within {L.LEADS_HORIZON} plies" if col is None else title
        print(f"OBS leads_to, when `{said(i)}` by a quiet move, {then}: {w[i, c]:.3f} {unit} with it against {n[i, c]:.3f} without, inside "
              f"{int(p[i])} positions ({int(t.moves[0][i] + t.moves[1][i])} moves with it); the difference in the two halves {w0[i, c] - n0[i, c]:+.3f} "
              f"and {w1[i, c] - n1[i, c]:+.3f}")
    if order:
        least = size[order[-1]]
        print(f"OBS leads_to, {title if col is not None else 'fact to fact'}, against chance: {int((size >= least).sum())} claims hold in both halves with "
              f"a difference of at least {least:.3f}; with the changes of each position dealt to its moves at random, {int((dsize >= least).sum())}; "
              f"claims that hold in both halves at any size: {int((size > 0).sum())} against {int((dsize > 0).sum())} dealt, of {size.size} asked")


def _tables(rows: list, secs: float) -> None:
    t0 = time.time()
    moves = sum(len(r["moves"]) for r in rows)
    cut = sum(1 for r in rows if r["depth"] < L.QUIET_DEPTH)
    short = sum(1 for r in rows for m in r["moves"] if m["read"] < L.LEADS_HORIZON)
    print(f"OBS leads_to: {len(rows)} positions of {len({r['game'] for r in rows})} games of the pool `{L.POOL}`, {moves} quiet moves, every move scored "
          f"by the outside program at depth {L.QUIET_DEPTH} ({cut} positions cut at {L.QUIET_SECONDS_MOST} s); the future of a move is the outside "
          f"program's line, {L.LEADS_HORIZON} plies ({100 * short / max(moves, 1):.0f} percent of the lines were shorter); the positions took "
          f"{sum(r['seconds'] for r in rows):.0f} s of one core in all, this run {secs:.0f} s on {budget.WORKERS} workers; {F} facts, each rising and falling")
    t, dealt = table(rows), table(rows, random.Random(L.SEED))
    _show("the expected score of the move", t, dealt, 0, "expected score")
    _show(f"the move is within {L.QUIET_NEAR[0]} of the best", t, dealt, 1, "of the moves")
    _show("material is won in the future of the move", t, dealt, 2, "of the moves")
    _show("material is lost in the future of the move", t, dealt, 3, "of the moves")
    _show("", t, dealt, None, "of the moves")
    n = sum(1 for r in rows for m in r["moves"] if safe(m))
    print(f"OBS leads_to, THE CONTEXT `safe` (the move does not raise the mover's units hanging nor its units attacked by a unit of less worth): {n} of "
          f"{moves} quiet moves; the tables below compare these moves only")
    t, dealt = table(rows, keep=safe), table(rows, random.Random(L.SEED), keep=safe)
    _show("among safe moves, the expected score of the move", t, dealt, 0, "expected score")
    _show(f"among safe moves, the move is within {L.QUIET_NEAR[0]} of the best", t, dealt, 1, "of the moves")
    _show("among safe moves, material is won in the future of the move", t, dealt, 2, "of the moves")
    print(f"OBS leads_to: the tables took {time.time() - t0:.1f} s")


def kept(name: str = "leads_to_part.jsonl") -> list:
    """the positions a run kept under `name`, as rows; a last line cut short by a stop is left out"""
    part, rows = paths.experiment("explain", name), []
    if os.path.exists(part):
        with open(part) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def main() -> None:
    """`[games] [name]` or `print [name]`. `name`: the file of kept positions (2026-12-28, roadmap R8 step 2: a run of another size is kept beside
    the first and never over it). A run GOES ON from what its file holds: a position kept is not asked again."""
    a = sys.argv[1:]
    if a and a[0] == "print":
        return _tables(kept(*a[1:2]), 0.0)
    games, name = int(a[0]) if a else L.LEADS_GAMES, a[1] if len(a) > 1 else "leads_to_part.jsonl"
    part, out = paths.experiment("explain", name), kept(name)
    have, was = {(r["game"], r["ply"]) for r in out}, len(out)
    jobs = [j for j in Q._jobs(games) if (j["game"], j["ply"]) not in have]
    print(f"leads_to: {len(out)} positions kept in `{name}`, {len(jobs)} to ask, {budget.WORKERS} workers", flush=True)
    t = time.time()
    with open(part, "w") as keep:               # written whole again, so a line cut short by a stop does not stay in the middle of the file
        for r in out:
            keep.write(json.dumps(r) + "\n")
        keep.flush()
        del out   # THE ROWS ARE NOT HELD WHILE THE POOL WORKS: 3000 of them are about 300 MiB (measured 2026-12-28), and the file has them
        with Pool(budget.WORKERS, initializer=Q._start) as p:
            it = p.imap_unordered(_position, jobs, chunksize=1)
            for k in range(len(jobs)):
                r = it.next(timeout=120)   # THE EXPIRY: no one position may take two minutes; every position done is on disk at once
                keep.write(json.dumps(r) + "\n")
                if (k + 1) % 100 == 0:
                    keep.flush()
                    budget.check("leads_to")
                    print(f"leads_to: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s, held {budget.held_mib():.0f} MiB", flush=True)
    print(f"leads_to: {len(jobs)} positions asked now in {time.time() - t:.0f} s on {budget.WORKERS} workers ({was} were kept before)", flush=True)
    _tables(kept(name), time.time() - t)   # read again whole: one process, about 100 MiB a thousand positions


if __name__ == "__main__":
    main()
