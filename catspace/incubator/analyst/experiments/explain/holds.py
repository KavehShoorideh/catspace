"""THE OTHER SIDE HOLDS: NEVER WON, ASKED WITH A TEACHER NAMING THE REPLIES (branch `explain`, 2026-12-24, stage R; SYSTEM_SPEC 9, 'DERIVED
FACTS', (27); Kaveh, on what the engine lacks, "lets do the first": it could not say a position is not won, only that it found no win).

What it is: `cs_threats.holds` (`rust/threats_reader/src/frame_hold.rs`) grows a set of positions in which the other side has one reply to each
of our moves and its goal is never missed; closed, and walked again by the rules alone, it says the position is never won. WHO NAMES THE REPLY
TRIED FIRST IS A DOOR, `REPLIERS`: `order` (the piece's own order) or `outside` (the outside program's move, a teacher: it orders the reading
only; what is said rests on the closed set and its walk by the rules, not on the teacher).
Takes: `python -m catspace.incubator.analyst.experiments.explain.holds [--fuse N] [--replier order|outside] [--theirs mate,"no move",gain:1]
[--nodes N] [<name> "<fen>" ...]`; `--nodes` the outside program's nodes for a reply.
Gives: OBS lines; it writes nothing and decides no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
INVENTED numbers, an experiment's: the fuse of 200000 probes, 20000 nodes a reply, the other side's gain of 1.
"""
from __future__ import annotations

import sys
import time

import chess
import chess.engine
import cs_threats

GIVEN = [("the rook puzzle, the king on h7", "8/7K/7B/8/8/1B6/pp6/bk6 w - - 0 5"),
         ("the rook puzzle, the king on h4", "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4"),
         ("the rook puzzle, the king on h3", "8/8/7B/8/8/1B5K/pp6/bk6 w - - 0 4"),
         ("the rook puzzle, the bishop on d1", "8/8/7B/8/7K/8/pp6/bk1B4 w - - 0 4"),
         ("the rook puzzle, the bishop on g5", "8/8/8/6B1/7K/1B6/pp6/bk6 w - - 0 4")]


def main(argv: list[str]) -> None:
    fuse, replier, theirs, nodes = 200_000, "outside", ["mate", "no move", "gain:1"], 20_000
    while argv and argv[0].startswith("--"):
        if argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--replier":
            replier = argv[1]
        elif argv[0] == "--theirs":
            theirs = argv[1].split(",")
        elif argv[0] == "--nodes":
            nodes = int(argv[1])
        argv = argv[2:]
    eng = chess.engine.SimpleEngine.popen_uci("stockfish") if replier == "outside" else None

    def outside(fen: str) -> str | None:
        return eng.play(chess.Board(fen), chess.engine.Limit(nodes=nodes)).move.uci()

    try:
        for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
            t = time.time()
            h = cs_threats.holds(fen, their_goals=theirs, fuse=fuse, replier=outside if eng else None)
            what = "NEVER WON, the other side holds" if h["holds"] else "the other side cannot hold: we win" if h["broken"] else "nothing said, the fuse met"
            print(f"OBS holds `{name}` (their goals {theirs}, replies by {replier}, fuse {fuse}): {what}; walked again by the rules {h['verified']}; {h['ours']} positions of ours opened, {h['theirs']} of theirs, {h['probes']} probes, {h['asked_of_replier']} replies asked of the teacher, {time.time() - t:.1f} s")
            if h["holds"]:
                b = chess.Board(fen)
                by: dict[str, list[str]] = {}
                for u, why in h["answers"]:
                    if why.startswith("answered "):
                        c = b.copy()
                        c.push(chess.Move.from_uci(u))
                        why = "answered " + c.san(chess.Move.from_uci(why.split()[1]))
                    by.setdefault(why, []).append(b.san(chess.Move.from_uci(u)))
                print(f"OBS holds `{name}`: against each move of ours: " + "; ".join(f"{', '.join(v)}: {k}" for k, v in by.items()))
    finally:
        if eng:
            eng.quit()


if __name__ == "__main__":
    main(sys.argv[1:])
