"""THE OTHER SIDE'S GOAL AND ITS REFUTATION, PRINTED (branch `explain`, 2026-12-23; SYSTEM_SPEC 9, 'DERIVED FACTS', (18); Kaveh, on the queen
sacrifice: "the opponent has a goal, and we refute that goal").

What it is: `cs_threats.frame_game` asked of the positions given (the queen sacrifice after the queen is taken, and the rook puzzle with the white
king on h7, where none is given): the other side's threat were we to pass, each move of ours with how it meets the threat and what it comes to,
the move chosen, the other side's replies grouped by the threat each makes, and the count of probes with the threat asked first and without.
Takes: `python -m catspace.incubator.analyst.experiments.explain.frame_game [--fuse N] [--scope meeting|every] [--goals mate,gain:3,unit:h1:f6]
[--by breadth|proof] [--moves N] [--steps unit:h1:f6,gain:1] [<name> "<fen>" ...]`. `--goals` hands our goals in as texts (`goals.rs`); with
none the setter by hand names them. `--by proof` asks the win of the proof-number solver (`frame_proof.rs`), `--moves` own moves a step at most,
`--steps` goals of ours in a sequence.
Gives: OBS lines; it writes nothing and decides no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
"""
from __future__ import annotations

import sys
import time

import chess
import cs_threats

GIVEN = [("the queen sacrifice after the queen is taken", "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2"),
         ("the rook puzzle after a2, the white king on h7", "8/7K/7B/8/8/1B6/pp6/bk6 w - - 0 5")]


def san(fen: str, u: str) -> str:
    b = chess.Board(fen)
    try:
        return b.san(chess.Move.from_uci(u))
    except Exception:
        return u


def san_line(fen: str, ucis: list[str]) -> str:
    b, out = chess.Board(fen), []
    for u in ucis:
        m = chess.Move.from_uci(u)
        out.append(b.san(m))
        b.push(m)
    return " ".join(out)


def main(argv: list[str]) -> None:
    fuse, scope, goals, by, moves, steps = cs_threats.FRAME_GAME_FUSE, "meeting", None, "breadth", cs_threats.FRAME_PROOF_MOVES, None
    while argv and argv[0].startswith("--"):
        if argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--scope":
            scope = argv[1]
        elif argv[0] == "--goals":
            goals = argv[1].split(",")
        elif argv[0] == "--by":
            by = argv[1]
        elif argv[0] == "--moves":
            moves = int(argv[1])
        elif argv[0] == "--steps":
            steps = argv[1].split(",")
        argv = argv[2:]
    given = list(zip(argv[0::2], argv[1::2])) or GIVEN
    for name, fen in given:
        t = time.time()
        g = cs_threats.frame_game(fen, fuse=fuse, scope=scope, goals=goals, by=by, moves=moves, steps=steps)
        secs = time.time() - t
        passed = chess.Board(fen)
        passed.turn = not passed.turn
        threats = [san(passed.fen(), u) for u in g["threats"]]
        print(f"OBS frame_game `{name}` (scope {scope}, fuse {fuse}): the other side's threat were we to pass: {threats or 'none'}; our units in the game: {g['scope']}")
        print(f"OBS frame_game `{name}`: the goals, set {g['setter']}: ours {g['ours']}, theirs {g['their_goals']}; the goal the line ends on: {g['by']}")
        print(f"OBS frame_game `{name}`: won in {g['won_in']} own moves, held {g['held']}, chosen {g['chosen'] and san(fen, g['chosen'])}; {g['positions']} probes, {g['states']} positions of ours, fuse met {g['fused']}, {secs:.2f} s")
        for m in g["moves"]:
            print(f"OBS frame_game `{name}`: {san(fen, m['uci'])}: meets {m['meets'] or 'no threat standing'}; {m['comes_to']}")
        if g["chosen"]:
            b = chess.Board(fen)
            b.push(chess.Move.from_uci(g["chosen"]))
            for r in g["replies"]:
                print(f"OBS frame_game `{name}`: after {san(fen, g['chosen'])}, replies {[san(b.fen(), u) for u in r['replies']]} threaten {r['threats'] or 'nothing'}; our answers {r['answers']}; {r['comes_to']}")
        if g["line"]:
            print(f"OBS frame_game `{name}`: the line, the longest defence: {san_line(fen, g['line'])}; the whole strategy played over by the rules: {g['verified']}")
        if by == "proof":
            print(f"OBS frame_game `{name}`: by proof number, {moves} own moves a step at most, the steps {g['steps']}; {g['states']} nodes opened")
            continue
        t = time.time()
        h = cs_threats.frame_game(fen, fuse=fuse, scope=scope, threats=False, goals=goals)
        print(f"OBS frame_game `{name}`: every move opened, no threat asked: {h['positions']} probes, {h['states']} positions of ours, won in {h['won_in']}, held {h['held']}, fuse met {h['fused']}, {time.time() - t:.2f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
