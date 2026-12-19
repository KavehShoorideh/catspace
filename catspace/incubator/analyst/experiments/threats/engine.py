"""THE ENGINE AND AN ANALYSIS (branch `threats`, 2026-12-18; Kaveh: "there's an overall engine class that is the instance of the engine that has access to
the knowledge store ... as opposed to this instance"; "on the init, we read the whole board, and we store everything").

INTERFACE (written before the bodies).
  `Engine(knowledge, kinds)`          one a run: the knowledge store and the kinds of threat. `analyse(start, moves) -> Analysis`.
  `Analysis(engine, start, moves)`    one a line of moves. On init it reads every position of the line: each kind is asked what stands against each side
                                      and THE ANALYSIS writes the answers into its own store (the one writer). It never writes the knowledge store.
        `.threats(ply, against, kind)`    what the store holds.
        `.store.facts[ply]`               what each change of state is made of at that ply (`requirements.py`), written by the analysis.
        `.safe_moves(ply, kind)`          the safe moves of the side to move there and how it stands for having to move (`threat.safe_moves`, `zugzwang`).
  `table(analysis)`                   the kinds side by side, the measure of the branch: both see a threat: EXPLAINED; only the outside program: A FACT IS
                                      MISSING; only the reader: NOT CONFIRMED; neither: quiet.
  `main`                              `python -m catspace.incubator.analyst.experiments.threats.engine "<fen>" [moves by name ...]`, OBS lines.
It decides no move.
"""
from __future__ import annotations

import sys
import time

import chess
import chess.engine

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import requirements as Q
from catspace.incubator.analyst.experiments.threats import threat as T
from catspace.incubator.analyst.experiments.threats.kinds import ByOrder, ByOutsideScore
from catspace.incubator.analyst.experiments.threats.stores import AnalysisStore, Knowledge


class Engine:
    def __init__(self, knowledge: Knowledge, kinds: list):
        self.knowledge = knowledge
        self.kinds = kinds

    def analyse(self, start: str, moves=()) -> "Analysis":
        return Analysis(self, start, moves)


class Analysis:
    def __init__(self, engine: Engine, start: str, moves=()):
        self.engine = engine
        self.store = AnalysisStore()
        self.seconds: dict[str, float] = {k.name: 0.0 for k in engine.kinds}
        self.cannot_say: set = set()   # (ply, kind, against) where a kind could not say
        b = chess.Board(start)
        self.store.positions.append(b.copy(stack=False))
        for name in moves:
            m = b.parse_san(name)
            self.store.played.append(b.san(m))
            b.push(m)
            self.store.positions.append(b.copy(stack=False))
        # THE FACTS of each ply: read at the first, then carried while the move played did not touch what a fact read (`requirements.stands_after`)
        for ply, pos in enumerate(self.store.positions):
            facts = {}
            for what, read in (("no move", Q.no_move), ("mate", Q.mate)):
                for s in (chess.WHITE, chess.BLACK):
                    old = self.store.facts[ply - 1][(what, s)] if ply else None
                    before = self.store.positions[ply - 1] if ply else None
                    if old is not None and Q.stands_after(old, before, before.parse_san(self.store.played[ply - 1])):
                        facts[(what, s)] = old
                        self.store.carried += 1
                    else:
                        facts[(what, s)] = read(pos, s)
                        self.store.read_again += 1
            self.store.put_facts(ply, facts)
        for ply in range(len(self.store.positions)):
            ctx = self.context(ply)
            if ctx.board.is_game_over():
                continue
            for kind in engine.kinds:
                t = time.time()
                for against in (ctx.board.turn, not ctx.board.turn):
                    found = kind.standing(ctx, against)
                    if found is None:
                        self.cannot_say.add((ply, kind.name, against))
                    else:
                        self.store.put(ply, kind.name, found)
                self.seconds[kind.name] += time.time() - t

    def context(self, ply: int) -> T.Context:
        parent = self.context(ply - 1) if ply > 0 else None
        return T.Context(self.store.positions[ply], ply, self.engine.knowledge, self.store, parent)

    def threats(self, ply: int, against: bool | None = None, kind: str | None = None) -> list[T.Threat]:
        return self.store.at(ply, kind, against)

    def safe_moves(self, ply: int, kind):
        ctx = self.context(ply)
        rows = T.safe_moves(kind, ctx)
        return rows, T.zugzwang(kind, ctx, rows)


def side(s: bool) -> str:
    return "White" if s else "Black"


def table(a: Analysis) -> list[str]:
    """THE KINDS SIDE BY SIDE, one line a ply and a side: what each kind says stands against that side, and the verdict."""
    out = []
    for ply, b in enumerate(a.store.positions):
        for against in (b.turn, not b.turn):
            reader = a.threats(ply, against, ByOrder.name)
            outside = a.threats(ply, against, ByOutsideScore.name)
            silent = [k for k in (ByOrder.name, ByOutsideScore.name) if (ply, k, against) in a.cannot_say]
            if silent:
                verdict = "CANNOT SAY (" + ", ".join(silent) + ")"
            elif reader and outside:
                same = reader[0].line[:1] == outside[0].line[:1]
                verdict = "EXPLAINED" if same else "BOTH SEE A THREAT, BY DIFFERENT LINES"
            elif outside:
                verdict = "A FACT IS MISSING"
            elif reader:
                verdict = "NOT CONFIRMED by the outside program"
            else:
                verdict = "quiet"
            r = "; ".join(f"{t.because}, {t.fall.said()}, line {' '.join(t.line) or '(none)'}, stops: {t.stops.value}" for t in reader) or "nothing"
            o = "; ".join(f"{t.fall.said()}, line {' '.join(t.line[:5])}" for t in outside) or "nothing"
            who = "to move" if b.turn == against else "not to move"
            out.append(f"ply {ply}, against {side(against)} ({who}): {verdict}; by order: {r}; by the outside program: {o}")
    return out


def main() -> None:
    fen, moves = sys.argv[1], sys.argv[2:]
    t = time.time()
    outside = chess.engine.SimpleEngine.popen_uci(L.OUTSIDE_PROGRAM)
    outside.configure({"Threads": L.OUTSIDE_THREADS})
    try:
        engine = Engine(Knowledge(), [ByOrder(), ByOutsideScore(outside)])
        a = engine.analyse(fen, moves)
        print(f"OBS analysis position: {fen}; the line: {' '.join(a.store.played) or '(none)'}")
        print(f"OBS analysis knowledge: {engine.knowledge.card}")
        for k in engine.kinds:
            print(f"OBS analysis kind `{k.name}`: {k.card}; {a.seconds[k.name]:.1f} s")
        for line in table(a):
            print(f"OBS analysis table: {line}")
        for ply, facts in enumerate(a.store.facts):
            for s in (chess.WHITE, chess.BLACK):
                print(f"OBS analysis facts: ply {ply}, {side(s)}: to have no move: {facts[('no move', s)].said() if facts[('no move', s)] else 'cannot say, the side to move is in check'}; to mate: {facts[('mate', s)].said() if facts[('mate', s)] else 'cannot say, the side to move is in check'}")
        print(f"OBS analysis facts: {a.store.carried} carried from the ply before, {a.store.read_again} read")
        for row, said in a.store.history():
            th = row.threat
            if row.ply < len(a.store.played):
                legal = a.store.positions[row.ply].legal_moves.count()
                h = T.hardness(th, legal) if a.store.positions[row.ply].turn == th.against else None
                hard = "" if h is None else f"; {len(th.answers)} of {legal} moves answer it"
                print(f"OBS analysis history: ply {row.ply}, `{row.kind}`, against {side(th.against)} ({th.because or 'not explained'}): {a.store.played[row.ply]} played: {said}{hard}")
        # the safe moves at the first position, by each kind
        for k in engine.kinds:
            t1 = time.time()
            rows, how = a.safe_moves(0, k)
            safe = [r.move for r in rows if r.safe]
            unsaid = [r.move for r in rows if r.safe is None]
            print(f"OBS analysis safe moves at ply 0, `{k.name}`: {len(safe)} of {len(rows)}: {', '.join(safe) or 'none'}; cannot say: {', '.join(unsaid) or 'none'}; the side to move: {how}; {time.time() - t1:.1f} s")
    finally:
        outside.quit()
    print(f"OBS analysis: {time.time() - t:.1f} s in all")


if __name__ == "__main__":
    main()
