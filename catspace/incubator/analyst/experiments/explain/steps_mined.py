"""THE STEPS OF A PLAN READ OFF A TEACHER'S LINE, AND THE ONES THE PROOF REFUTES DROPPED (branch `explain`, 2026-12-24, stage N; SYSTEM_SPEC 9,
'DERIVED FACTS', (23); Kaveh, on who names the steps: "Do it").

What it is: the first setter of steps that is not a person. The outside program is asked for ONE line from the position (the teacher, in the
learning; no decision reads it). `cs_threats.steps_of_line` cuts the line into steps (`goals.rs`: the places our units came to stand, then the
gain, at the end the mate). The steps are then PROVEN against every reply by the proof kind of the game under a frame (`frame_proof.rs`), with
the goals that end it `mate` and `gain:GAIN` counted from where a step began. ONE RULE OF REPAIR: a step the proof cannot force is dropped, and
the plan is asked again; the step is the one after the last the refuting line met, or, where the search met its fuse and so names none, the
first whose plan up to it is not proven.
Takes: `python -m catspace.incubator.analyst.experiments.explain.steps_mined [--secs S] [--fuse N] [--moves N] [--gain N] [<name> "<fen>" ...]`; `--secs`
the teacher's time for its line, `--fuse` the probes of one proof, `--moves` own moves a step at most, `--gain` the gain that ends a line (0: none, the plan is then held to its last step).
Gives: OBS lines; it writes nothing and decides no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
INVENTED numbers, an experiment's: the teacher's 20 s, the fuse of 150000 probes, 9 own moves a step, the gain of 3 that ends a line.
"""
from __future__ import annotations

import re
import sys
import time

import chess
import chess.engine
import cs_threats

GIVEN = [("the queen sacrifice from the first move", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"),
         ("the rook puzzle after the king takes", "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1")]
GAIN = 3


def teacher_line(fen: str, secs: float) -> tuple[str, list[str]]:
    """The outside program's one line from `fen` and its own word for the score."""
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    try:
        eng.configure({"Threads": 8, "Hash": 1024})
        info = eng.analyse(chess.Board(fen), chess.engine.Limit(time=secs))
    finally:
        eng.quit()
    return str(info["score"].white()), [m.uci() for m in info.get("pv", [])]


def prove(fen: str, steps: list[str], fuse: int, moves: int) -> tuple[dict, float]:
    t = time.time()
    g = cs_threats.frame_game(fen, fuse=fuse, scope="every", goals=["mate", f"gain:{GAIN}"] if GAIN else ["mate"], by="proof", moves=moves, steps=steps)
    return g, time.time() - t


def failing(fen: str, steps: list[str], g: dict, fuse: int, moves: int, name: str) -> int:
    """The index of the step to drop: the one after the last the refuting line met; where the fuse was met, the first whose plan is not proven."""
    met = re.search(r"\((\d+) steps met\)", g["refuted_why"] or "")
    if met and not g["fused"]:
        return min(int(met.group(1)), len(steps) - 1)
    for j in range(1, len(steps)):
        h, secs = prove(fen, steps[:j], fuse, moves)
        print(f"OBS steps_mined `{name}`: the plan up to step {j} ({steps[j - 1]}): proven {h['won_in'] is not None}, {h['positions']} probes, {secs:.1f} s")
        if h["won_in"] is None:
            return j - 1
    return len(steps) - 1


def main(argv: list[str]) -> None:
    global GAIN
    secs, fuse, moves = 20.0, 150_000, 9
    while argv and argv[0].startswith("--"):
        if argv[0] == "--secs":
            secs = float(argv[1])
        elif argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--moves":
            moves = int(argv[1])
        elif argv[0] == "--gain":
            GAIN = int(argv[1])
        argv = argv[2:]
    for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
        score, line = teacher_line(fen, secs)
        print(f"OBS steps_mined `{name}`: the teacher's line ({secs:.0f} s, its score {score}, {len(line)} moves): {chess.Board(fen).variation_san([chess.Move.from_uci(u) for u in line])}")
        steps = cs_threats.steps_of_line(fen, line)
        print(f"OBS steps_mined `{name}`: the steps read off it, {len(steps)}: {steps}")
        probes, whole, dropped, proofs = 0, 0.0, [], 0
        while True:
            g, t = prove(fen, steps, fuse, moves)
            probes, whole, proofs = probes + g["positions"], whole + t, proofs + 1
            won = g["won_in"] is not None
            print(f"OBS steps_mined `{name}`: proof {proofs}, {len(steps)} steps: proven {won}, verified {g['verified']}, fuse met {g['fused']}, {g['positions']} probes, {g['states']} nodes opened, {t:.1f} s" + ("" if won else f"; {g['refuted_why'] or 'no line that refutes'}"))
            if won or not steps:
                break
            k = failing(fen, steps, g, fuse, moves, name)
            dropped.append(steps[k])
            print(f"OBS steps_mined `{name}`: dropped step {k + 1}, {steps[k]}")
            steps = steps[:k] + steps[k + 1:]
        b = chess.Board(fen)
        first = b.san(chess.Move.from_uci(g["chosen"])) if g["chosen"] else None
        print(f"OBS steps_mined `{name}`: THE PLAN {'PROVEN' if won else 'NOT PROVEN'}: steps {steps}; dropped {dropped}; first move {first}, the teacher's {b.san(chess.Move.from_uci(line[0])) if line else None}; ends on `{g['by']}`, the longest defence {g['won_in']} own moves; {proofs} whole proofs, {probes} probes, {whole:.1f} s the gain that ends a line {GAIN}; (the proofs up to a step, where asked, are in their own lines)")
        if won:
            print(f"OBS steps_mined `{name}`: the line: {chess.Board(fen).variation_san([chess.Move.from_uci(u) for u in g['line']])}")


if __name__ == "__main__":
    main(sys.argv[1:])
