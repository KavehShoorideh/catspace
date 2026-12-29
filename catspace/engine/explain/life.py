"""HOW LONG A FACT LASTS, DEEP AND WIDE: the first measurement (2026-12-28; SYSTEM_SPEC 9, 'DERIVED FACTS', (71) c and d, (73); ROADMAP R8, step 1;
Kaveh: "how many plies does the fact last ... how wide does it survive ... regardless of where this game goes"). A measurement in sleep; it decides
no move and asks no outside program.

WHAT IS COUNTED, over whole games of people (the pool of `limits.POOL`, from `limits.FIRST_PLY` on). A FACT is a known concept
(`macro_states/concepts.py`) of white, of black, or of the board; its number is read at every position.
  AN EPISODE begins at the move by which the number rises (or falls) and stands while the number has not gone back past the level it reached;
              it ends at the first move that takes it back. A game that stops first leaves it standing (counted only as far as the game went).
  DEEP        `stood`: how many of the moves after its beginning it stood through. The share standing k plies on is taken among the episodes
              whose game went on k plies.
  WIDE        at the position where it has just begun the side that did not make the move is to move: the share of its legal replies after which
              the episode still stands (`wide`), the same among its SAFE replies (`wide_safe`: the reply raises neither its own units hanging
              nor its units attacked by a unit of less worth, the context of `leads_to.py`), and whether no reply at all ends it (`holds`).
              This is the share of branches one ply on. It is NOT what ending the fact costs, which needs a reading.
  WHO         begun by the fact's own side or by the other; ended by its own side or by the other.
REUSED, searched first (AGENTS rule 13): the concepts, the pool and its filter as `explain/quiet.py` reads them, the context `safe` of `leads_to.py`.
Found and not reused: `research/.../reach_probability/experiments/eval_survival.py` (2026-08-17, the survival of a learned encoder's concepts).

INTERFACE (written before the body).
  `FACTS`                              the facts in order, each (concept key, owner): owner True for white, False for black, None for the board.
  `values(b) -> list`                  the numbers of the facts at a board.
  `episodes(moves, first) -> list`     the episodes of one game: dicts `fact, way (+1, -1), by_owner, stood, ended, ended_by_owner, went, wide,
                                       wide_safe, holds` (`went`: how many plies the game went on after the beginning; `ended` False: left standing).
  `table(eps) -> {(key, way, by): row}`   the counts: `by` is "own", "other" or "board"; a row holds n, the shares standing, the wide shares.
  `python -m catspace.engine.explain.life [games] [one]`   prints OBS lines and writes `paths.experiment("explain", "life.json")`; `one`: in one
                                       process (the first run of a size, to watch the time and the memory). `print`: the table again from the file.
  `worth()`                            `... life worth`: the life beside the worth `leads_to.py` counted (its kept positions; nothing asked anew).
Who calls: nobody yet (R6 is to read the kept table; R9 is to pass it through the gate). NOT IN IT, named: the worth of a fact; the cost to end
one; conjunctions; the concepts written only as rule text (`rules/derived/chess_knowledge.gdl`), which the logic engine reads too slowly for this size.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import pyarrow.parquet as pq

from catspace.engine import budget
from catspace.engine.explain import limits as L
from catspace.engine.macro_states import concepts as C
from catspace.engine.macro_states import limits as ML
from catspace.io import paths

FACTS: list[tuple[str, bool | None]] = []
for _c in C.CONCEPTS:
    FACTS += [(_c.key, chess.WHITE), (_c.key, chess.BLACK)] if _c.per_side else [(_c.key, None)]
RULE = {c.key: c.rule for c in C.CONCEPTS}
SAID = {c.key: c.said for c in C.CONCEPTS}
UNSAFE = ("hanging", "attacked_by_lesser")


def _one(b: chess.Board, i: int) -> int:
    key, owner = FACTS[i]
    return int(RULE[key](b, chess.WHITE if owner is None else owner))


def values(b: chess.Board) -> list[int]:
    return [_one(b, i) for i in range(len(FACTS))]


def _back(way: int, level: int, now: int) -> bool:
    return now < level if way > 0 else now > level


def _wide(b: chess.Board, begun: list) -> list:
    """`begun`: [(fact, way, level)] at `b`, the side that did not make the move to move. For each: (wide, wide_safe or None, holds)."""
    side = b.turn
    risk = [int(RULE[k](b, side)) for k in UNSAFE]
    kept = [[0, 0] for _ in begun]                                         # over every reply, over the safe ones
    n = safe_n = 0
    for r in list(b.legal_moves):
        b.push(r)
        safe = all(int(RULE[k](b, side)) <= risk[j] for j, k in enumerate(UNSAFE))
        n += 1
        safe_n += safe
        for j, (i, way, level) in enumerate(begun):
            if not _back(way, level, _one(b, i)):
                kept[j][0] += 1
                kept[j][1] += safe
        b.pop()
    if not n:
        return [(None, None, None)] * len(begun)
    return [(k[0] / n, (k[1] / safe_n if safe_n else None), k[0] == n) for k in kept]


def episodes(moves: list, first: int = L.FIRST_PLY) -> list:
    b = chess.Board()
    for m in moves[:first]:
        b.push(m)
    before, open_, out = values(b), [], []
    for ply in range(first, len(moves)):
        mover = b.turn
        b.push(moves[ply])
        now = values(b)
        still = []
        for e in open_:
            if _back(e["way"], e["level"], now[e["fact"]]):
                owner = FACTS[e["fact"]][1]
                e.update(ended=True, stood=ply - e["at"] - 1, ended_by_owner=None if owner is None else mover == owner)
                out.append(e)
            else:
                still.append(e)
        open_ = still
        begun = [(i, 1 if y > x else -1, y) for i, (x, y) in enumerate(zip(before, now)) if x != y]
        if begun:
            for (i, way, level), (wide, wide_safe, holds) in zip(begun, _wide(b, begun)):
                owner = FACTS[i][1]
                open_.append({"fact": i, "way": way, "level": level, "at": ply, "by_owner": None if owner is None else mover == owner,
                              "wide": wide, "wide_safe": wide_safe, "holds": holds})
        before = now
    last = len(moves) - 1
    for e in open_:
        e.update(ended=False, stood=last - e["at"], ended_by_owner=None)
        out.append(e)
    for e in out:
        e["went"] = last - e.pop("at")
        del e["level"]
    return out


def _game(text: str) -> list:
    return episodes([chess.Move.from_uci(u) for u in text.split()])


def games(n: int) -> list:
    """The first `n` games of the pool, as the texts of their moves (the filter of `explain/quiet.py`)."""
    out, least = [], ML.POOLS[L.POOL]["least_rating"]
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet"))):
        t = pq.read_table(f, columns=["termination", "moves", "white_elo", "black_elo"],
                          filters=[("white_elo", ">=", least), ("black_elo", ">=", least), ("termination", "==", ML.TERMINATION)])
        for text in t.column("moves").to_pylist():
            if len(text.split()) > L.FIRST_PLY + 1:
                out.append(text)
            if len(out) == n:
                return out
    return out


def table(eps: list) -> dict:
    rows: dict = {}
    for e in eps:
        by = "board" if e["by_owner"] is None else "own" if e["by_owner"] else "other"
        r = rows.setdefault((FACTS[e["fact"]][0], e["way"], by), {"n": 0, "went": {k: 0 for k in L.LIFE_PLIES}, "stands": {k: 0 for k in L.LIFE_PLIES},
                                                                   "wide": [0.0, 0], "wide_safe": [0.0, 0], "holds": 0, "holds_of": 0, "ended": 0, "ended_by_owner": 0})
        r["n"] += 1
        for k in L.LIFE_PLIES:
            if e["went"] >= k:
                r["went"][k] += 1
                r["stands"][k] += e["stood"] >= k
        for w in ("wide", "wide_safe"):
            if e[w] is not None:
                r[w][0] += e[w]
                r[w][1] += 1
        if e["holds"] is not None:   # a move that leaves the other side no reply (mate, stalemate) says nothing of the replies (the review of 2026-12-28)
            r["holds"] += bool(e["holds"])
            r["holds_of"] += 1
        if e["ended"]:
            r["ended"] += 1
            r["ended_by_owner"] += bool(e["ended_by_owner"])
    return rows


def show(rows: dict, least: int = L.LIFE_LEAST) -> None:
    share = lambda a, n: f"{a / n:.3f}" if n else "  -  "
    head = " ".join(f"at {k:>2}" for k in L.LIFE_PLIES)
    print(f"OBS life, a row a fact, the way it changed and who moved (own: the fact's side); n episodes; the share standing k plies on ({head}); "
          f"wide: of the replies, of the safe replies, no reply ends it; ended by its own side (of those ended). Rows of {least} episodes or more, "
          f"the longest lived first (by the share at {L.LIFE_PLIES[-2]}).")
    order = sorted((k for k, r in rows.items() if r["n"] >= least), key=lambda k: -(rows[k]["stands"][L.LIFE_PLIES[-2]] / max(1, rows[k]["went"][L.LIFE_PLIES[-2]])))
    for key, way, by in order:
        r = rows[(key, way, by)]
        print(f"OBS life | {SAID[key]:<44} | {'rises' if way > 0 else 'falls':<5} | {by:<5} | {r['n']:>6} | "
              + " ".join(f"{share(r['stands'][k], r['went'][k]):>5}" for k in L.LIFE_PLIES)
              + f" | {share(*r['wide'])} {share(*r['wide_safe'])} {share(r['holds'], r.get('holds_of', r['n']))} | {share(r['ended_by_owner'], r['ended']) if by != 'board' else '  -  '}")


def main(argv: list) -> None:
    out = paths.experiment("explain", "life.json")
    if "worth" in argv:
        return worth(*[a for a in argv if a.endswith(".jsonl")][:1])
    if "print" in argv:
        with open(out) as f:
            show({tuple(json.loads(k)): r for k, r in ((k, _ints(r)) for k, r in json.load(f)["rows"].items())})
        return
    n = next((int(a) for a in argv if a.isdigit()), L.LIFE_GAMES)
    texts, t0, eps = games(n), time.time(), []
    if "one" in argv:
        for t in texts:
            eps += _game(t)
    else:
        budget.check("life")
        with Pool(budget.WORKERS) as p:
            for part in p.imap_unordered(_game, texts, chunksize=8):
                eps += part
    rows = table(eps)
    plies = sum(len(t.split()) - L.FIRST_PLY for t in texts)
    print(f"OBS life: {len(texts)} games of the pool `{L.POOL}`, {plies} positions from ply {L.FIRST_PLY} on, {len(eps)} episodes of {len(FACTS)} facts, "
          f"{time.time() - t0:.0f} s, {'one process' if 'one' in argv else str(budget.WORKERS) + ' workers'}, held {budget.held_mib():.0f} MiB")
    with open(out, "w") as f:
        json.dump({"games": len(texts), "positions": plies, "episodes": len(eps), "rows": {json.dumps(list(k)): r for k, r in rows.items()}}, f)
    show(rows)


def worth(name: str = "leads_to_part.jsonl", least_positions: int = 2 * L.LEADS_LEAST_POSITIONS) -> None:
    """THE LIFE BESIDE THE WORTH: for every change a quiet move makes (`leads_to.py`, its kept positions, the context `safe`), the difference it made
    to the move being near the best inside one position, beside how long such a change lasts here. Asks nothing new of the outside program."""
    from catspace.engine.explain import leads_to as T
    with open(paths.experiment("explain", "life.json")) as f:
        rows = {tuple(json.loads(k)): _ints(r) for k, r in json.load(f)["rows"].items()}
    kept = T.kept(name)   # `name`: the file `leads_to` kept its positions under (`... life worth <name>.jsonl`)
    t = T.table(kept, keep=T.safe)
    w, n, pos = t.rates()
    k8 = L.LIFE_PLIES[-2]
    out, seen = [], set()
    for i in range(2 * T.F):
        fact, way = T.NAMES[i % T.F][0], 1 if i < T.F else -1
        key, _, who = fact.partition(".")
        r = rows.get((key, way, {"mover": "own", "other": "other", "": "board"}[who]))
        if r is None or r["n"] < L.LIFE_LEAST or pos[i] < least_positions or not r["went"][k8]:
            continue
        # A CONCEPT THAT IS THE SAME COUNT FOR BOTH SIDES (a pawn bears on a pawn that bears on it) comes twice, as the mover's and as the
        # other side's, with the same numbers in both tables: it is one change and is counted once (the review of 2026-12-28).
        same = (key, way, r["n"], tuple(sorted(r["stands"].items())), int(pos[i]), round(float(w[i, 1] - n[i, 1]), 9))
        if same in seen:
            continue
        seen.add(same)
        out.append((w[i, 1] - n[i, 1], w[i, 2] - n[i, 2], r["stands"][k8] / r["went"][k8], r["holds"] / r.get("holds_of", r["n"]), int(pos[i]), T.said(i)))

    def rank(v):   # the mean place of equal values
        order = sorted(v)
        return [order.index(x) + (order.count(x) - 1) / 2 for x in v]

    def spearman(a, b):
        ra, rb = rank(a), rank(b)
        ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
        return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    near, won, s8, holds = ([o[j] for o in out] for j in range(4))
    print(f"OBS life beside worth: {len(out)} changes by a safe quiet move with {least_positions} positions or more ({len(kept)} positions kept by `leads_to` in `{name}`) "
          f"and {L.LIFE_LEAST} episodes or more. Rank correlation over the changes, of the share standing at {k8} plies with: the difference to near the best "
          f"{spearman(s8, near):+.2f}, its size {spearman(s8, [abs(x) for x in near]):+.2f}, material won {spearman(s8, won):+.2f}; of `no reply ends it` with: "
          f"near the best {spearman(holds, near):+.2f}, its size {spearman(holds, [abs(x) for x in near]):+.2f}, material won {spearman(holds, won):+.2f}")
    print("OBS life beside worth | the change | near the best, with less without | material won, with less without | standing at "
          f"{k8} | no reply ends it | positions")
    for d, m, s, h, p, said in sorted(out, key=lambda o: -o[0]):
        print(f"OBS life beside worth | {said:<62} | {d:+.3f} | {m:+.3f} | {s:.3f} | {h:.3f} | {p}")


def _ints(r: dict) -> dict:
    return {**r, "went": {int(k): v for k, v in r["went"].items()}, "stands": {int(k): v for k, v in r["stands"].items()}}


if __name__ == "__main__":
    main(sys.argv[1:])
