"""THE KINDS OF THREAT there are (branch `threats`, 2026-12-18), each behind the door `threat.ThreatKind`. None is chosen by hand: a table prints them
side by side (`engine.table`).

  `ByOrder`          lambda search by Thomsen's definitions (the reader, `threat_reader.py`), the goal mate or material. It says the fact behind a threat,
                     the line, why the line stops and the moves that answer. WHY NOT alone: it sees only what is near (its orders and depths).
                     THE DRAW GOAL inside it is a door of its own: `DrawByWhatIsMissing` (the conditions of the draw, `requirements.py`) and
                     `DrawBySearch` (the kind kept, with its why-not).
  `ByOutsideScore`   the outside program's expected score with the threatened side to move against the same with the other side to move (the crutch:
                     Kaveh 2026-12-18). It sees a threat at any distance. WHY NOT alone: it gives no reason, and it is to be taken away.
"""
from __future__ import annotations

import chess
import chess.engine

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import requirements as Q
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.threat import Class, Context, Fall, Stop, Threat


def _with_the_move(board: chess.Board, side: bool) -> chess.Board | None:
    """The position with `side` to move: as it is, or the turn handed over. None where the turn cannot be handed over (the mover is in check)."""
    b = board.copy(stack=False)
    if b.turn != side:
        if b.is_check():
            return None
        b.push(chess.Move.null())
    return b


def _stop_of(why: str) -> Stop:
    if why.startswith("the goal is obtained"):
        return Stop.GOAL
    if why.startswith("the defender has no move"):
        return Stop.NOTHING_ANSWERS
    if "depth" in why or "fuse" in why:
        return Stop.NOT_DECIDED
    return Stop.NO_LONGER_FORCED


UNDECIDED = "not decided"   # a draw goal could not say within its fuse (never read as "no draw")


class DrawBySearch:
    """THE DRAW GOAL, the kind kept: the lambda trees are searched for the goal `draw` (`threat_reader.Trees(goal="draw")`). WHY NOT alone: it asks a
    mate question of every reply at every position of its tree and remembers nothing between questions (order 2 cost 78 s on one traced position),
    and it does not say what the draw is made of."""
    name = "the draw by search"

    def forced(self, b: chess.Board, side: bool):
        """`side` to move at `b` -> (line, why it stops, the fact) or None."""
        order, line, why, _, _ = R.lowest_order(b, side, goal="draw", highest=L.DRAW_ORDER)
        return None if order is None else (line, why, f"a draw by having no move, at order {order}")


class DrawByWhatIsMissing:
    """THE DRAW GOAL by its conditions (`requirements.py`; Kaveh 2026-12-18: "What are the requirements for the draw ... we search for these facts only
    and not for the entire draw loop"): the units of the side that can still move are counted, and only the giving up of those is looked for. It says
    what the draw is made of. WHAT IT DOES NOT SEE: a draw reached through a move that leaves as many units free as before (a check first, then the
    giving up), which the search sees at order 1; and it is not looked for with more than `limits.NO_MOVE_FREE_MOST` units free."""
    name = "the draw by what is missing"

    def __init__(self):
        self.mate_memo: dict = {}   # ONE MEMORY of the mate question, for as long as the kind lives: a position's answer does not change
        self.fused = False

    def _mates(self, b: chess.Board, side: bool) -> bool:
        k = (b._transposition_key(), side)
        if k not in self.mate_memo:
            order, _, why, _, _ = R.lowest_order(b, side, R.MATE, highest=L.DRAW_MATE_ORDER)
            if order is None and "fuse" in why:
                self.fused = True   # A MATE NOT DECIDED IS NOT "NO MATE": the answer of the whole question is then `UNDECIDED`, and it is not remembered
                return False
            self.mate_memo[k] = order is not None
        return self.mate_memo[k]

    def forced(self, b: chess.Board, side: bool):
        """-> (line, why, the fact), None (no such draw), or `UNDECIDED`."""
        req = Q.no_move(b, side)
        if L.READER == "rust":
            found = R._rust().forced_no_move(b.fen(), side, fuse=L.FUSE_POSITIONS)
            if found is not None and found[1].startswith("not decided"):
                return UNDECIDED
            found = None if found is None else ([chess.Move.from_uci(u) for u in found[0]], found[1])
        else:
            self.fused = False
            found = Q.forced_no_move(b, side, self._mates, req.missing)
            if found is None and self.fused:
                return UNDECIDED
        return None if found is None else (found[0], found[1], f"a draw by having no move ({req.said()})")


class ByOrder:
    name = "by order"

    def __init__(self, draw=None):
        self.draw = DrawByWhatIsMissing() if draw is None else draw   # the draw goal is a door: `DrawBySearch` is the kind kept
        self.card = (f"lambda search (Thomsen 2000, definitions 1 and 2), orders 0 to {L.MAX_ORDER}, depths {L.DEPTH_OF_ORDER} plies; the goal mate, or material by "
                     "the exchange on the place; the fall by the knowledge store. It sees only what is near; inside a tree a taking is not asked whether it was "
                     f"safe; the draw goal: {self.draw.name}")

    def standing(self, ctx: Context, against: bool) -> list[Threat] | None:
        b = _with_the_move(ctx.board, not against)
        if b is None:
            return None  # the side is in check: no pass can be given, and what the check itself threatens is not read by a pass
        if b.is_game_over():
            return []
        stake, order, line, why = R.most_at_stake(b, not against)
        draw = self._draw(ctx, against, b)
        if not stake:
            # NOT DECIDED IS NOT NOTHING: where the reader met its fuse and found nothing, or the draw goal could not say, this kind cannot say
            return None if why == R.NOT_DECIDED or draw is None else draw
        answers = None
        if ctx.board.turn == against:
            # the moves of the threatened side after which the other side obtains less than this threat (no pass: every real move is read)
            answers = tuple(san for san, own, theirs, _, _, _ in R.safe_moves(ctx.board.copy(stack=False)) if theirs < stake or theirs <= own)
        fact = f"{R.said(stake)}, at order {order}" + (", a higher stake not decided" if why.endswith(R.HIGHER_NOT_DECIDED) else "")
        return [Threat(against, ctx.knowledge.fall_of(stake), tuple(R.san_line(b, line).split()) if line else (), _stop_of(why), answers, fact, self.name)] + (draw or [])

    def _draw(self, ctx: Context, against: bool, b: chess.Board) -> list[Threat] | None:
        """THE DRAW BY HAVING NO MOVE, a threat against a side that stands above equal: the other side forces a position where it has no move and no
        check on it. How far `against` falls is how far above equal it stood, by material (the knowledge store's word). HOW it is looked for is the
        draw goal's (`self.draw`)."""
        steps = ctx.knowledge.above_equal_by_material(ctx.board, against)
        if steps <= 0:
            return []
        found = self.draw.forced(b, not against)
        if found == UNDECIDED:
            return None  # the draw goal could not say
        if found is None:
            return []
        line, why, fact = found
        answers = None
        if ctx.board.turn == against:
            held = []
            for m in list(ctx.board.legal_moves):
                c = ctx.board.copy(stack=False)
                c.push(m)
                if c.is_game_over():
                    if c.is_checkmate():
                        held.append(ctx.board.san(m))
                    continue
                if self.draw.forced(c, not against) is None:   # a move after which it is not decided is not counted as an answer
                    held.append(ctx.board.san(m))
            answers = tuple(held)
        return [Threat(against, Fall(steps, after=Class.EQUAL), tuple(R.san_line(b, line).split()) if line else (), _stop_of(why), answers, fact, self.name)]


class ByOutsideScore:
    name = "by the outside program"
    card = (f"the outside program at depth {L.OUTSIDE_DEPTH}, {L.OUTSIDE_LINES} lines (a modest fixed setting: Kaveh 2026-12-18, \"It doesn't have to see all the mates\"): the expected score of the side (its score turned into win, draw and loss chances by the "
            "program's own published model, as the library holds it) with that side to move, against the same with the other side to move; the classes by "
            f"the knowledge store; the answers at depth {L.OUTSIDE_DEPTH_ALL_MOVES}, every move at once. It gives no reason")

    def __init__(self, engine: chess.engine.SimpleEngine):
        self.engine = engine

    def _expected(self, b: chess.Board, side: bool, depth: int):
        # SEVERAL LINES, never one (Kaveh 2026-12-07: the outside program in its multi-line mode; 2026-12-18, traced: with one line it set a rook given
        # up aside for 125 million positions and found it with three lines in 8 million): the best of them is the answer
        lines = min(L.OUTSIDE_LINES, max(1, b.legal_moves.count()))
        info = self.engine.analyse(b, chess.engine.Limit(depth=depth), multipv=lines)[0]
        return info["score"].pov(side).wdl(model="sf").expectation(), info.get("pv", [])

    def standing(self, ctx: Context, against: bool) -> list[Threat] | None:
        theirs = _with_the_move(ctx.board, not against)
        mine = _with_the_move(ctx.board, against)
        if mine is None and ctx.parent is not None and ctx.parent.board.turn == against:
            # the other side is in check, so the turn cannot be handed to `against`: the standing before is the one `against` had with the move, one
            # ply back, where the line or a derived reading knows that position
            mine = ctx.parent.board.copy(stack=False)
        if theirs is None or mine is None:
            return None
        if theirs.is_game_over() or mine.is_game_over():
            return []
        e_before, _ = self._expected(mine, against, L.OUTSIDE_DEPTH)
        e_after, pv = self._expected(theirs, against, L.OUTSIDE_DEPTH)
        before, after = ctx.knowledge.class_of(e_before), ctx.knowledge.class_of(e_after)
        if after >= before:
            return []
        answers = None
        if ctx.board.turn == against:
            n = ctx.board.legal_moves.count()
            infos = self.engine.analyse(ctx.board, chess.engine.Limit(depth=L.OUTSIDE_DEPTH_ALL_MOVES), multipv=n)
            answers = tuple(ctx.board.san(i["pv"][0]) for i in infos
                            if ctx.knowledge.class_of(i["score"].pov(against).wdl(model="sf").expectation()) >= before)
        line = tuple(R.san_line(theirs, pv[:8]).split())
        return [Threat(against, Fall(before - after, before, after, e_before, e_after), line, Stop.CANNOT_SAY, answers, None, self.name)]
