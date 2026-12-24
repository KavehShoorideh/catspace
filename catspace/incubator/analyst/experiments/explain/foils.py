"""THE FOILS OF A POSITION, MADE BY A PROGRAM AND LOOKED AT BY A JUDGE FROM OUTSIDE (branch `explain`, 2026-12-24, stage P; SYSTEM_SPEC 9,
'DERIVED FACTS', (25); Kaveh: "what is the contrast question that the human would likely want to ask?", then "go on to step 2").

What it is: `cs_threats.foils` (`rust/threats_reader/src/foils.rs`) gives the things a person might have expected in place of the fact: the
other moves, and the positions one unit one step away with the same question asked of each. Here they are printed. WHO JUDGES A TURN IS A DOOR,
`JUDGES`: `none`, or `outside` (the outside program, a MEASUREMENT: it says of each position whether it is won, since our own search almost
never settles that a position is not won; no decision and no answer of the contrast reads it). With `--contrast N` the first N positions where
the answer turns and the judge agrees are answered by `cs_threats.contrast` and worded (`contrast.py`); they are taken in THE ORDER of `foils.rs` (the door `Expect`, kind `Near`: the answer turns, then the
smallest change; no model of people and no data is behind it).
Takes: `python -m catspace.incubator.analyst.experiments.explain.foils [--fuse N] [--moves N] [--judge none|outside] [--secs S] [--contrast N]
[<name> "<fen>" ...]`.
Gives: OBS lines; it writes nothing and decides no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
INVENTED numbers, an experiment's: the judge's 1 s a position; won means its score is a mate for the side to move or above 300 hundredths.
"""
from __future__ import annotations

import sys
import time

import chess
import chess.engine
import cs_threats

from catspace.incubator.analyst.experiments.explain.contrast import WORDERS, san

GIVEN = [("the rook puzzle, the king on h4", "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4"),
         ("the queen sacrifice after the queen is taken", "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2")]
WON_ABOVE = 300


def outside(fens: list[str], secs: float) -> list[bool]:
    """The outside program's word on each position: won for the side to move."""
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    try:
        eng.configure({"Threads": 8, "Hash": 256})
        out = []
        for f in fens:
            b = chess.Board(f)
            s = eng.analyse(b, chess.engine.Limit(time=secs))["score"].pov(b.turn)
            out.append(s.is_mate() and s.mate() > 0 or (s.score() is not None and s.score() > WON_ABOVE))
        return out
    finally:
        eng.quit()


JUDGES = {"none": None, "outside": outside}


def moved(fen: str, p: dict) -> str:
    piece = chess.Board(fen).piece_at(chess.parse_square(p["unit"]))
    return f"{'our' if p['ours'] else 'their'} {chess.piece_name(piece.piece_type)} on {p['to']} and not {p['unit']}"


def main(argv: list[str]) -> None:
    fuse, moves, judge, secs, answer = cs_threats.FRAME_GAME_FUSE, cs_threats.FRAME_PROOF_MOVES, "outside", 1.0, 2
    while argv and argv[0].startswith("--"):
        if argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--moves":
            moves = int(argv[1])
        elif argv[0] == "--judge":
            judge = argv[1]
        elif argv[0] == "--secs":
            secs = float(argv[1])
        elif argv[0] == "--contrast":
            answer = int(argv[1])
        argv = argv[2:]
    for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
        f = cs_threats.foils(fen, fuse=fuse, moves=moves)
        won = f["won_in"] is not None
        print(f"OBS foils `{name}` (fuse {fuse}, {moves} own moves): the fact is {'won in ' + str(f['won_in']) if won else 'not found won'}{'' if f['settled'] else ' (the fuse met)'}, the move {f['key'] and san(fen, f['key'])}; {f['probes']} probes, {f['microseconds'] / 1e6:.1f} s")
        refused = [m for m in f["moves"] if m["refused"]]
        print(f"OBS foils `{name}`: moves as foils {len(f['moves'])}, refused with a reason {len(refused)}, in the order (those that do something about what stands first, {sum(m['does'] > 0 for m in refused)}): {[san(fen, m['uci']) for m in refused]}")
        turned = [p for p in f["positions"] if p["turns"]]
        print(f"OBS foils `{name}`: positions one unit one step away {f['asked']}; the answer turns at {len(turned)}, of which our search settled {sum(p['settled'] for p in turned)}")
        if not turned:
            continue
        said = JUDGES[judge](([fen] + [p["fen"] for p in turned]), secs) if JUDGES[judge] else None
        if said is not None:
            agrees = [p for p, w in zip(turned, said[1:]) if w != said[0]]
            print(f"OBS foils `{name}`: the judge `{judge}` ({secs:.0f} s a position): the fact won {said[0]}; of the {len(turned)} turns it agrees with {len(agrees)}, in the order: {[moved(fen, p) for p in agrees]}; it does not agree with {[moved(fen, p) for p in turned if p not in agrees]}")
            turned = agrees
        for p in turned[:answer]:
            fact, foil = (fen, p["fen"]) if won else (p["fen"], fen)
            t = time.time()
            c = cs_threats.contrast(fact, foil_fen=foil, fuse=fuse, moves=moves)
            print(f"OBS foils `{name}`: the contrast with {moved(fen, p)} ({c['probes']} probes, {time.time() - t:.1f} s):")
            for line in WORDERS["plain"](c):
                print(f"OBS foils `{name}`:    {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
