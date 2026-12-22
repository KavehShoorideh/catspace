"""THE RACE FOR A PAWN: WHO CAN BEAR ON IT IN HOW MANY MOVES, AND WHO CAN GUARD IT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "GOAL REGRESSION FROM A
QUIET GOAL"; ANALYST_PLAN, the fourteenth piece, step S1; Kaveh: "one pawn that's the weakest and one pawn that we have a good way of attacking within
several moves ... their light square bishop is stuck somewhere else and cannot get there within the same number of moves in a race", and to the plan:
"Sure, go ahead. This is a good hypothesis to test"). A measurement in sleep; it decides no move.

WHAT IS READ, with no search of replies. For a pawn of one side and each unit of the other side, THE ARRIVAL: the fewest moves of its own in which the
unit comes to bear on the pawn's square at no cost in material (`discovery/regress.reach_price`, plan 72: the roll forward of one unit, the other
side's quiet moves passed, its landings safe by the exchange); 0 where it bears on it now. The same for each unit of the pawn's own side: the fewest
moves to GUARD it. One reading for either side. Nobody arrives faster than this: the counts are the low ends of the true arrivals.
THE MARGIN of a pawn at a horizon j (`MARGINS`, kinds side by side): the attackers that arrive within j moves less the guards that arrive within j.
`now` is j = 0, what bears on it and guards it on the board as it stands.

THE QUESTION, in the form of a claim (WHEN the margin of this pawn is the greatest among its side's pawns, THEN it is taken within `RACE_PLIES` plies of
the game), counted INSIDE ONE POSITION: the pawns of the greatest margin against all the pawns of that side there (the base rate), the margins dealt at
random among the pawns of the position beside, and the two halves of the games apart. TWO OUTCOMES: TAKEN (the pawn is taken), and WON (taken, and
the taker's balance of material at the end of the stretch, read on while the game takes, is above what it was).

INTERFACE (written before the body).
  `arrivals(b, side, square, k) -> list[(int, int)]`   for the units of `side`, (the fewest moves to bear on `square`, the kind of unit), those within `k`.
  `race(b, square, k) -> dict`                  for the pawn on `square`: {"attack": arrivals of the other side, "guard": arrivals of its own side}.
  `margin(race, j) -> int`                      attackers within j less guards within j.
  `exchange(race, j, on_place=1) -> int`        (`on_place`: the worth of the unit that stands there, a pawn's by default) what the exchange on the square leaves the attacker ahead by, in pawns, were the units that
                                                arrive within j all bearing on it (the swap algorithm on the two lists, each side may stop, the
                                                least unit takes first, a king takes only what nothing guards any more).
  `fate(b, after, square) -> (taken, won)`      what came of the pawn on `square` in the moves `after` of the game.
  `python -m catspace.incubator.analyst.experiments.explain.pawn_race [read [games] | print]`   keeps `paths.experiment("explain", "pawn_race_part.jsonl")`.
Who calls: nobody yet; `race` and `margin` are what the wish list (step S2) is to price a wish with.
NOT IN IT, named: the high end of an arrival (the other side blocking or chasing); a unit that must first be let through by another; who is to move;
in `margin`, the worth of the units that arrive (a pawn bearing on a pawn against a queen bearing on it): `exchange` reads it; in `exchange`, a
unit behind another on one line. A PIN IS READ SINCE 2026-12-22 behind the door `limits.RACE_BEARING` (the kind `bears`: a unit tied off the square,
`derived.rows`, does not bear on it).
"""
from __future__ import annotations

import functools
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.discovery import regress as RG
from catspace.incubator.analyst.experiments.explain import derived as DV
from catspace.incubator.analyst.experiments.explain import leads_to as T
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import quiet as Q
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths

MARGINS = ("now",) + tuple(f"within {j}" for j in range(1, L.RACE_MOVES + 1))


@functools.lru_cache(maxsize=4096)
def _tied_off(fen: str) -> frozenset:
    """the (unit, square) pairs of a position where the unit attacks the square and is tied off it (`derived.rows`, the relation `tied_off`)"""
    return frozenset((chess.parse_square(x[1] + x[2]), chess.parse_square(x[3] + x[4])) for x in DV.rows(fen)["tied_off"])


def arrivals(b: chess.Board, side: bool, square: int, k: int) -> list:
    assert L.RACE_BEARING in L.RACE_BEARING_KINDS, L.RACE_BEARING
    out, tied = [], _tied_off(b.fen()) if L.RACE_BEARING == "bears" else frozenset()
    for sq in chess.SquareSet(b.occupied_co[side]):
        if sq == square:
            continue
        if square in b.attacks(sq):
            if (sq, square) not in tied:   # a unit tied off the square does not bear on it, and is not read as arriving later (NAMED: the tie may end)
                out.append((0, b.piece_type_at(sq)))
            continue
        r = RG.reach_price(b, sq, square, k)
        if r is not None and r["material"] == 0:
            out.append((int(r["tempi"]), b.piece_type_at(sq)))
    return sorted(out)


def race(b: chess.Board, square: int, k: int = L.RACE_MOVES) -> dict:
    own = b.color_at(square)
    return {"attack": arrivals(b, not own, square, k), "guard": arrivals(b, own, square, k)}


def margin(r: dict, j: int) -> int:
    return sum(1 for t, _ in r["attack"] if t <= j) - sum(1 for t, _ in r["guard"] if t <= j)


def exchange(r: dict, j: int, on_place: int = R.WORTH[chess.PAWN]) -> int:
    sides = [sorted((R.WORTH[k] if k != chess.KING else R.MATE, k) for t, k in r[name] if t <= j) for name in ("attack", "guard")]
    gains, turn = [], 0
    while sides[turn]:
        worth, kind = sides[turn][0]
        if kind == chess.KING and sides[1 - turn]:
            break   # a king does not take what is still guarded
        sides[turn].pop(0)
        gains.append(on_place - (gains[-1] if gains else 0))
        on_place, turn = worth, 1 - turn
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = min(gains[i - 1], -gains[i])
    return max(0, gains[0]) if gains else 0


def fate(b: chess.Board, after: list, square: int) -> tuple[bool, bool]:
    """the pawn on `square` is followed as it moves; the stretch is `RACE_PLIES` plies, and on while the game takes"""
    x, at, own = b.copy(stack=False), square, b.color_at(square)
    before, taken = T._balance(b, not own), False
    for i, u in enumerate(after):
        m = chess.Move.from_uci(u)
        if i >= L.RACE_PLIES and not x.is_capture(m):
            break
        if at is not None:
            if m.from_square == at:
                at = None if m.promotion else m.to_square
            elif m.to_square == at or (x.is_en_passant(m) and chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square)) == at):
                taken, at = True, None
        x.push(m)
    return taken, taken and T._balance(x, not own) > before


def _position(job: dict) -> dict:
    t = time.time()
    b = chess.Board(job["fen"])
    pawns = []
    for sq in b.pieces(chess.PAWN, chess.WHITE) | b.pieces(chess.PAWN, chess.BLACK):
        r = race(b, sq)
        taken, won = fate(b, job["after"], sq)
        pawns.append({"square": sq, "white": bool(b.color_at(sq)), **r, "taken": taken, "won": won})
    return {"game": job["game"], "ply": job["ply"], "fen": job["fen"], "pawns": pawns, "seconds": time.time() - t}


def _groups(rows: list):
    """one group a position and side: the pawns of that side there, where it has at least two"""
    for r in rows:
        for white in (True, False):
            g = [p for p in r["pawns"] if p["white"] == white]
            if len(g) >= 2:
                yield r["game"], g


# WAYS OF RANKING THE PAWNS OF A SIDE, side by side: the margins, and what was asked once the margins were read (2026-12-19): does an arrival add to
# what stands on the board now
RANKS = {**{name: (lambda p, j=j: margin(p, j)) for j, name in enumerate(MARGINS)},
         "now, a tie by within 3": lambda p: (margin(p, 0), margin(p, L.RACE_MOVES)),
         "the attackers now alone": lambda p: sum(1 for t, _ in p["attack"] if t == 0),
         "the fewest guards within 3": lambda p: -len(p["guard"]),
         "the first attacker sooner than the first guard": lambda p: min((t for t, _ in p["guard"]), default=9) - min((t for t, _ in p["attack"]), default=9),
         **{f"the exchange {name}": (lambda p, j=j: exchange(p, j)) for j, name in enumerate(MARGINS)},
         "the exchange now, a tie by the exchange within 3": lambda p: (exchange(p, 0), exchange(p, L.RACE_MOVES)),
         "the exchange now, a tie by the attackers now": lambda p: (exchange(p, 0), sum(1 for t, _ in p["attack"] if t == 0))}


def _asked(groups: list, kind, what: str, deal: random.Random | None = None) -> tuple[float, float, int]:
    """-> (the rate among the pawns of the greatest margin, a tie its mean; the rate among all the pawns; the groups counted)"""
    top, base = [], []
    for _, g in groups:
        ms = [RANKS[kind](p) for p in g]
        if deal is not None:
            deal.shuffle(ms)
        if min(ms) == max(ms):
            continue   # no pawn stands out: the position says nothing
        y = [float(p[what]) for p in g]
        top.append(np.mean([v for v, m in zip(y, ms) if m == max(ms)]))
        base.append(np.mean(y))
    return float(np.mean(top)), float(np.mean(base)), len(top)


def _tables(rows: list, secs: float) -> None:
    groups = list(_groups(rows))
    n = sum(len(g) for _, g in groups)
    print(f"OBS pawn_race: {len(rows)} positions of the pool `{L.POOL}`, {len(groups)} sides with at least two pawns, {n} pawns; a unit rolled "
          f"{L.RACE_MOVES} moves of its own; a pawn watched {L.RACE_PLIES} plies and on while the game takes; taken {100 * np.mean([p['taken'] for _, g in groups for p in g]):.1f} "
          f"percent of the pawns, won {100 * np.mean([p['won'] for _, g in groups for p in g]):.1f} percent; read in {secs:.0f} s on {os.cpu_count()} workers, a "
          f"position a median of {np.median([r['seconds'] for r in rows]):.3f} s of one core")
    for what in ("taken", "won"):
        for name in RANKS:
            top, base, k = _asked(groups, name, what)
            dealt = _asked(groups, name, what, random.Random(L.SEED))[0]
            halves = [_asked([x for x in groups if x[0] % 2 == h], name, what)[0] for h in (0, 1)]
            print(f"OBS pawn_race, {what}, ranked by `{name}`: the pawns ranked first {100 * top:.1f} percent, all the pawns of the side "
                  f"{100 * base:.1f}, the ranks dealt at random {100 * dealt:.1f}; in {k} sides where a pawn stands out; the two halves of the games "
                  f"{100 * halves[0]:.1f} and {100 * halves[1]:.1f}")
    # THE RACE'S OWN QUESTION: where the exchange takes no pawn now, does the exchange with the arrivals name the pawn that falls
    quiet = [(g_, g) for g_, g in groups if all(exchange(p, 0) == 0 for p in g)]
    for what in ("taken", "won"):
        for j in range(1, len(MARGINS)):
            name = f"the exchange {MARGINS[j]}"
            top, base, k = _asked(quiet, name, what)
            dealt = _asked(quiet, name, what, random.Random(L.SEED))[0]
            halves = [_asked([x for x in quiet if x[0] % 2 == h], name, what)[0] for h in (0, 1)]
            print(f"OBS pawn_race, {what}, in the {len(quiet)} sides where the exchange takes no pawn now, ranked by `{name}`: the pawns ranked first "
                  f"{100 * top:.1f} percent, all the pawns of the side {100 * base:.1f}, the ranks dealt at random {100 * dealt:.1f}; in {k} sides where a "
                  f"pawn stands out; the two halves of the games {100 * halves[0]:.1f} and {100 * halves[1]:.1f}")
    j = len(MARGINS) - 1
    by = {}
    for _, g in groups:
        for p in g:
            by.setdefault(max(-3, min(3, margin(p, j))), []).append((p["taken"], p["won"]))
    print(f"OBS pawn_race, by the margin `{MARGINS[j]}` of a pawn (every pawn, not inside a position; -3 and 3 hold what is beyond): "
          + "; ".join(f"{m:+d}: {len(v)} pawns, taken {100 * np.mean([a for a, _ in v]):.1f}, won {100 * np.mean([c for _, c in v]):.1f} percent" for m, v in sorted(by.items())))


def main() -> None:
    part = paths.experiment("explain", "pawn_race_part.jsonl")
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        with open(part) as f:
            return _tables([json.loads(line) for line in f], 0.0)
    jobs = Q._jobs(int(sys.argv[2]) if len(sys.argv) > 2 else L.RACE_GAMES, after=4 * L.RACE_PLIES)
    t, out = time.time(), []
    with Pool(os.cpu_count()) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, jobs, chunksize=1)
        for k in range(len(jobs)):
            r = it.next(timeout=300)   # THE EXPIRY: no one position may take five minutes; every position done is on disk
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 500 == 0:
                keep.flush()
                print(f"pawn_race: {k + 1} of {len(jobs)} positions, {time.time() - t:.0f} s, the slowest so far {max(x['seconds'] for x in out):.1f} s", flush=True)
    _tables(out, time.time() - t)


if __name__ == "__main__":
    main()
