"""THE SHARE OF MISTAKES THE READER EXPLAINS (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE").

A mistake is EXPLAINED when the reader names a fact and the fact is the reason, checked against the outside program (the crutch), in one of two forms:
  PUNISHED   after the move a threat stands against the mover (the door `threats/threat.ThreatKind.standing`), and the first move of the reader's line,
             played, leaves the mover below the class it had before the mistake;
  MISSED     before the move the mover had a threat of its own, did not play its first move, and that move would have kept the mover's class.
Otherwise: A FACT THAT IS NOT THE REASON (the reader names something and the outside program does not bear it out), or NO FACT.

INTERFACE (written before the body).
  `explain_one(row, kind, knowledge, after_move) -> dict`
        `row`: one mistake (`mistakes.py`). `kind`: a kind of threat. `after_move(board, move, side) -> float`: the expected score of `side` once `move`
        is played on `board` (the outside program; a made one in the test). Returns the verdict, the fact, the reader's line, and the KIND of the
        mistake read from the outside program's line: what it wins and how it starts.
  `main`    `python -m catspace.incubator.analyst.experiments.explain.explain [how many]`: every mistake on all cores, the share explained, by verdict, by
            kind and by size of fall; examples of what is not explained; writes `paths.experiment("explain", "explained.json")`. OBS lines.
It decides no move. Every worker has a time limit. One sample: guides.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain.mistakes import load
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats import threat as T
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.kinds import ByOrder
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths

PUNISHED, MISSED, NOT_THE_REASON, NO_FACT = "PUNISHED", "MISSED", "A FACT THAT IS NOT THE REASON", "NO FACT"
_ENGINE = None


def _material(b: chess.Board, side: bool) -> int:
    return sum(w * (len(b.pieces(p, side)) - len(b.pieces(p, not side))) for p, w in R.WORTH.items())


def kind_of(after: chess.Board, line: list[str]) -> str:
    """THE KIND OF A MISTAKE, read from the outside program's line after it: how the line starts and whether it wins material within its plies."""
    b = after.copy(stack=False)
    punisher = b.turn
    start = _material(b, punisher)
    first = chess.Move.from_uci(line[0])
    how = "a taking" if b.is_capture(first) else ("a check" if b.gives_check(first) else "a quiet move")
    for u in line:
        b.push(chess.Move.from_uci(u))
        if b.is_checkmate():
            return f"{how} first, mate in the line"
    won = _material(b, punisher) - start
    return f"{how} first, " + ("material won in the line" if won >= 1 else "no material won in the line")


def explain_one(row: dict, kind, knowledge, after_move) -> dict:
    b0 = chess.Board(row["fen"])
    mover = b0.turn
    played = chess.Move.from_uci(row["move"])
    b1 = b0.copy(stack=False)
    b1.push(played)
    c0 = row["class_before"]
    out = {"kind": kind_of(b1, row["punishment"]), "fall": row["class_before"] - row["class_after"], "verdict": NO_FACT, "fact": None, "line": None,
           "harmed": row["class_after"] < 0}
    said = False
    # PUNISHED: what stands against the mover after the move
    for th in sorted(kind.standing(T.Context(b1, 1, knowledge, None), mover) or [], key=lambda t: -t.fall.size()):
        if not th.line:
            continue
        said = True
        if knowledge.class_of(after_move(b1, b1.parse_san(th.line[0]), mover)) < c0:
            stood = None
            if not b0.is_check():
                c = b0.copy(stack=False)
                c.push(chess.Move.null())
                stood = knowledge.fall_of(R.most_at_stake(c, not mover)[0]).size() >= th.fall.size()
            out.update(verdict=PUNISHED, fact=th.because, line=" ".join(th.line), stood_before=stood)
            return out
        out.update(fact=th.because, line=" ".join(th.line))
    # MISSED: what the mover had before the move
    for th in sorted(kind.standing(T.Context(b0, 0, knowledge, None), not mover) or [], key=lambda t: -t.fall.size()):
        if not th.line:
            continue
        first = b0.parse_san(th.line[0])
        said = True
        if first != played and knowledge.class_of(after_move(b0, first, mover)) >= c0:
            out.update(verdict=MISSED, fact=th.because, line=" ".join(th.line))
            return out
        if out["fact"] is None:
            out.update(fact=th.because, line=" ".join(th.line))
    if said:
        out["verdict"] = NOT_THE_REASON
    return out


def _start(fuse: int = L.FUSE_POSITIONS, depths: dict | None = None, settings: dict | None = None) -> None:
    global _ENGINE
    for name, value in (settings or {}).items():   # other numbers of the reader's limits file, by name (`kinds_table.py`)
        setattr(TL, name, value)
    TL.FUSE_POSITIONS = fuse   # the reader's fuse for this measure, named in this experiment's limits
    if depths is not None:     # a deeper reader, asked by `deeper.py`: the depth of each order, the highest order the last key
        TL.DEPTH_OF_ORDER = dict(depths)
        TL.MAX_ORDER = max(depths)
    _ENGINE = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    _ENGINE.configure({"Threads": 1, "Hash": 32})


def run(rows: list, fuse: int = L.FUSE_POSITIONS, depths: dict | None = None, settings: dict | None = None) -> list:
    """Every mistake of `rows` explained, on all cores, with the reader at `fuse` and `depths` (None: the reader's own) and `settings`."""
    with Pool(os.cpu_count(), initializer=_start, initargs=(fuse, depths, settings)) as p:
        return p.map_async(_work, rows, chunksize=1).get(timeout=3 * 3600)   # THE EXPIRY of the workers: three hours


def _after_move(board: chess.Board, move: chess.Move, side: bool) -> float:
    info = _ENGINE.analyse(board, chess.engine.Limit(depth=TL.OUTSIDE_DEPTH), root_moves=[move])
    return info["score"].pov(side).wdl(model="sf").expectation()


def _work(row):
    t = time.time()
    out = explain_one(row, ByOrder(), Knowledge(), _after_move)
    out.update(seconds=time.time() - t, fen=row["fen"], move=row["said"], punishment=row["punishment"], game=row["game"], ply=row["ply"])
    return out


def _table(rows, key, name):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ex = sum(r["verdict"] in (PUNISHED, MISSED) for r in rs)
        print(f"OBS explain, {name} `{g}`: {len(rs)} mistakes, explained {ex} ({100 * ex / len(rs):.0f} percent); "
              + "; ".join(f"{v}: {sum(r['verdict'] == v for r in rs)}" for v in (PUNISHED, MISSED, NOT_THE_REASON, NO_FACT)))


def main() -> None:
    rows = load()[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    t = time.time()
    workers = os.cpu_count()
    out = run(rows)
    with open(paths.experiment("explain", "explained.json"), "w") as f:
        json.dump(out, f)
    n = len(out)
    ex = sum(r["verdict"] in (PUNISHED, MISSED) for r in out)
    print(f"OBS explain: {n} mistakes of the pool `{L.POOL}`; the reader `{ByOrder.name}` with a fuse of {L.FUSE_POSITIONS} positions a question; "
          f"{time.time() - t:.0f} s on {workers} workers, {sum(r['seconds'] for r in out) / n:.1f} s of one core a mistake")
    print(f"OBS explain: THE SHARE EXPLAINED: {ex} of {n} ({100 * ex / n:.1f} percent); "
          + "; ".join(f"{v}: {sum(r['verdict'] == v for r in out)}" for v in (PUNISHED, MISSED, NOT_THE_REASON, NO_FACT)))
    stood = [r.get("stood_before") for r in out if r["verdict"] == PUNISHED]
    print(f"OBS explain: of the punished, the threat stood before the move and was not answered: {stood.count(True)}; the move let it in: {stood.count(False)}; "
          f"cannot say (the mover was in check): {stood.count(None)}")
    _table(out, "kind", "the kind")
    _table(out, "fall", "the fall in classes")
    _table(out, "harmed", "the mover ends below equal")
    for g in sorted({r["kind"] for r in out}):
        for r in [r for r in out if r["kind"] == g and r["verdict"] in (NO_FACT, NOT_THE_REASON)][:3]:
            b = chess.Board(r["fen"])
            b.push(b.parse_san(r["move"]))
            print(f"OBS explain, not explained, `{g}`: {r['fen']} | played {r['move']} | the outside program then: {R.san_line(b, [chess.Move.from_uci(u) for u in r['punishment']])} "
                  f"| the reader: {r['fact'] or 'nothing'}{', ' + r['line'] if r['line'] else ''}")


if __name__ == "__main__":
    main()
