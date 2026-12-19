"""THE TWO KINDS OF THE DRAW GOAL SIDE BY SIDE (branch `threats`, 2026-12-18; SYSTEM_SPEC 9, "A GOAL IS A CHANGE OF STATE, READ BY WHAT IS MISSING"): on a
few fixed positions, what each kind says and what it costs, and the facts the conditions give. A table decides, nobody's word.

INTERFACE: `python -m catspace.incubator.analyst.experiments.threats.compare_draws`, OBS lines. No outside program. It decides no move.
"""
from __future__ import annotations

import random
import time

import chess

from catspace.incubator.analyst.experiments.threats import requirements as Q
from catspace.incubator.analyst.experiments.threats import threat as T
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.kinds import ByOrder, DrawBySearch, DrawByWhatIsMissing
from catspace.incubator.analyst.experiments.threats.stores import Knowledge

POSITIONS = [
    ("queen sacrifice, the start", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"),
    ("queen sacrifice, after Nf2", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P3N2/K7 b - - 1 1"),
    ("queen sacrifice, after Ng3", "1k5r/pPpP2p1/P1P3P1/8/8/Qp4N1/1P6/K7 b - - 1 1"),
    ("king and pawn, the pawn's push gives no move", "k7/8/PK6/8/8/8/8/8 w - - 0 1"),
    ("rook sacrifice, after the rook took", "8/8/B6B/8/7K/p7/1pk5/bR6 b - - 0 1"),
]


def side(s: bool) -> str:
    return "White" if s else "Black"


def stays(games: int = 40, plies: int = 60, seed: int = 7):
    """How often a fact stays on the board over random play, and whether `stands_after` ever said `stays` of a fact that changed."""
    rng = random.Random(seed)
    asked = stood = wrong = unchanged = 0
    for _ in range(games):
        b = chess.Board()
        for _ in range(plies):
            moves = list(b.legal_moves)
            if not moves:
                break
            m = rng.choice(moves)
            for s in (chess.WHITE, chess.BLACK):
                fact = Q.no_move(b, s)
                if fact is None:
                    continue
                says = Q.stands_after(fact, b, m)
                c = b.copy(stack=False)
                c.push(m)
                if c.is_game_over():
                    continue
                new = Q.no_move(c, s)
                if new is None:
                    continue
                asked += 1
                stood += says
                same = (new.king_squares, new.pawns, new.others, new.in_check) == (fact.king_squares, fact.pawns, fact.others, fact.in_check)
                wrong += says and not same
                unchanged += same
            b.push(m)
    return asked, stood, wrong, unchanged


def main() -> None:
    k = Knowledge()
    kinds = [DrawBySearch(), DrawByWhatIsMissing()]
    for name, fen in POSITIONS:
        board = chess.Board(fen)
        print(f"OBS draws position `{name}`: {fen}")
        for s in (chess.WHITE, chess.BLACK):
            nm, mt = Q.no_move(board, s), Q.mate(board, s)
            at_once = any(R.stake_of(Q._to_move(board, s), m) >= R.MATE for m in Q._to_move(board, s).legal_moves)
            print(f"OBS draws facts `{name}`, {side(s)}: no move: {nm.said() if nm else 'cannot say'}; mate by {side(s)}: {mt.said() if mt else 'cannot say'}; mate at once by the reader: {at_once}; "
                  f"the two agree: {mt is None or (mt.missing == 0) == at_once}")
        for against in (chess.WHITE, chess.BLACK):
            if board.turn != against and board.is_check():
                continue
            said = []
            for d in kinds:
                kind = ByOrder(d)
                ctx = T.Context(board, 0, k, None)
                b = board.copy(stack=False)
                if b.turn == against:
                    b.push(chess.Move.null())
                t = time.time()
                found = kind._draw(ctx, against, b)
                secs = time.time() - t
                if found:
                    th = found[0]
                    ans = "not their move" if th.answers is None else f"{len(th.answers)} answers: {' '.join(th.answers) or 'none'}"
                    said.append((th.line[:1], th.answers))
                    print(f"OBS draws `{name}`, against {side(against)}, `{d.name}`: line {' '.join(th.line)}; {ans}; {th.because}; {secs:.2f} s")
                else:
                    said.append(None)
                    print(f"OBS draws `{name}`, against {side(against)}, `{d.name}`: nothing; {secs:.2f} s")
            print(f"OBS draws `{name}`, against {side(against)}: the two kinds agree: {said[0] == said[1]}")
    # WHERE THE COST WAS: the safe moves of a side, every move read by the whole kind
    for name, fen in POSITIONS[:2]:
        safe = []
        for d in (DrawBySearch(), DrawByWhatIsMissing()):
            t = time.time()
            rows = T.safe_moves(ByOrder(d), T.Context(chess.Board(fen), 0, k, None))
            safe.append(sorted(r.move for r in rows if r.safe))
            print(f"OBS draws safe moves `{name}`, the kind by order with `{d.name}`: {len(safe[-1])} of {len(rows)} safe: {' '.join(safe[-1]) or 'none'}; {time.time() - t:.1f} s")
        print(f"OBS draws safe moves `{name}`: the two kinds agree: {safe[0] == safe[1]}")
    t = time.time()
    asked, stood, wrong, unchanged = stays()
    print(f"OBS draws facts that stay, random play from the start, 40 games of up to 60 plies: {asked} facts asked; {stood} stayed by the rule "
          f"({100 * stood / asked:.1f} percent); in truth unchanged {unchanged} ({100 * unchanged / asked:.1f} percent); said to stay and had changed: {wrong}; {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
