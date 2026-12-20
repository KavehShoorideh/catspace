"""THE THREAT READER (branch `threats`, 2026-12-18; Kaveh: "I want basically first and second order threats ... the continuation of the threat until ...
how do we define where the forced line stops"; goals: "either mate or losing material"; the outside program is a crutch for now).

INTERFACE (written before the body).
  read(fen) -> dict     for each side as the ATTACKER: the lowest order (0, 1, 2) at which that side has a tree of value 1 for the goal, the forced line of
                        that tree, WHY THE LINE STOPS, and what the outside program says stands for that side. For the side to move also every move with the
                        order of the threat it makes. Called by `main` (one position, OBS lines) and by whatever comes next on this branch.
  It takes a position. It decides no move.

THE METHOD is lambda search as published: Thomsen, "Lambda-search in game trees - with application to Go", ICGA Journal 23(4), 2000, definitions 1 and 2, as
written into SYSTEM_SPEC 9 ("THE THREAT BY ORDER", 2026-12-15) from the paper's text:
  a tree of order 0 is ONE move of the attacker that obtains the goal;
  a move of the ATTACKER is of order n when, the defender passing, a tree of an order below n has value 1 (it threatens);
  a move of the DEFENDER is of order n when after it no tree of an order below n has value 1 (it answers the threat);
  a position with no such move is 1 with the defender to move (nothing answers) and 0 with the attacker to move (no threat left).
HOW FAR is two whole numbers: the order n and the depth d in plies (`limits.DEPTH_OF_ORDER`).
ORDER IS NOT DEPTH: the order says how much room the defender has (order 1: every attacker move threatens to obtain the goal next move; order 2: every
attacker move threatens an order 1 win); the depth says how many plies the line runs.
WHERE A FORCED LINE STOPS, the answer to Kaveh's question: (a) the goal is obtained; (b) the defender has no move that answers: the lower threat is carried
out; (c) the attacker has no move that threatens at this order: the line is no longer forced, the tree's value is 0; (d) the depth or the fuse is met: not
decided, and said so. No depth number defines "forced"; (d) is a cost limit only.
OURS, not the paper's (as on the card of `OfOrder`): where the game gives no pass (the defender is in check) the defender must answer and the threat
stands; a move that ends the game is read by its outcome (mate obtains the goal `mate`; a draw by the rules gives the attacker nothing).
THE PAPER'S OWN CAUTION: lambda search gives the minimax value only where a pass is allowed or zugzwang is not a motive. Where the defender's best is to
have no move (stalemate), a tree of value 1 here may be wrong; the outside program's word is printed beside it to show such a case.

THE GOAL (Kaveh 2026-12-18): MATE, or the other side LOSING MATERIAL. A move obtains it directly when it mates, or when it takes a unit or promotes and the
exchange on that place, both sides taking with their least unit and free to stop, leaves the attacker ahead by the standard worths (static exchange
evaluation, the classic swap algorithm; a named limit: pins and checks are not read by it).

THE OUTSIDE PROGRAM (the crutch): asked what stands for a side with that side to move (the other side passing when it is not the side's turn): its score,
its line, and the fall against the score with the turn as it is. It never enters a tree; it stands beside it in the print.
"""
from __future__ import annotations

import sys
import time

import chess
import chess.engine

from catspace.incubator.analyst.experiments.threats import limits as L

WORTH = {chess.PAWN: L.WORTH["p"], chess.KNIGHT: L.WORTH["n"], chess.BISHOP: L.WORTH["b"], chess.ROOK: L.WORTH["r"], chess.QUEEN: L.WORTH["q"], chess.KING: 0}


class Fuse(Exception):
    """the positions one question may make are spent"""


# ------------------------------------------------------------------------------------------------------------------------ the goal

def _least_attacker(b: chess.Board, side: bool, sq: int, occupied: int):
    """the least unit of `side` that bears on `sq` with only `occupied` on the board (lines open as units leave)"""
    best = None
    for kind in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        for f in b.pieces(kind, side):
            if not (occupied >> f) & 1:
                continue
            if kind in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                if chess.SquareSet(chess.between(f, sq)).mask & occupied:
                    continue
                if not (chess.BB_RAYS[f][sq]):
                    continue
                straight = chess.square_file(f) == chess.square_file(sq) or chess.square_rank(f) == chess.square_rank(sq)
                if (kind == chess.BISHOP and straight) or (kind == chess.ROOK and not straight):
                    continue
            elif not (b.attacks_mask(f) >> sq) & 1:
                continue
            return f, kind
        if best:
            break
    return None


def exchange_gain(b: chess.Board, m: chess.Move) -> int:
    """What the mover is ahead by, in pawns, after `m` and the exchange on its place (the swap algorithm; each side may stop)."""
    side = b.turn
    to = m.to_square
    taken = b.piece_type_at(to)
    gain0 = WORTH[taken] if taken else (1 if b.is_en_passant(m) else 0)
    moved = b.piece_type_at(m.from_square)
    if m.promotion:
        gain0 += WORTH[m.promotion] - 1
        moved = m.promotion
    gains = [gain0]
    occupied = b.occupied & ~chess.BB_SQUARES[m.from_square]
    if b.is_en_passant(m):
        occupied &= ~chess.BB_SQUARES[chess.square(chess.square_file(to), chess.square_rank(m.from_square))]
    on_place, turn = moved, not side
    last_rank = chess.square_rank(to) in (0, 7)
    while True:
        a = _least_attacker(b, turn, to, occupied)
        if a is None:
            break
        f, kind = a
        if kind == chess.KING and _least_attacker(b, not turn, to, occupied & ~chess.BB_SQUARES[f]) is not None:
            break  # A KING DOES NOT TAKE onto a square the other side still bears on (2026-12-18: the entry of the king's own taking used to stay)
        # a pawn that takes on the last rank becomes a queen: that is won with the taking, and a queen then stands on the place
        becomes = chess.QUEEN if kind == chess.PAWN and last_rank else kind
        gains.append(WORTH[on_place] + (WORTH[becomes] - WORTH[kind]) - gains[-1])
        occupied &= ~chess.BB_SQUARES[f]
        on_place, turn = becomes, not turn
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = min(gains[i - 1], -gains[i])
    return gains[0]


MATE = 1000  # the stake of mate, above any material there is (the sum of every unit's worth is far below it)


def stake_of(b: chess.Board, m: chess.Move) -> int:
    """WHAT `m` OBTAINS DIRECTLY, its stake in pawns: `MATE` for mate, what the exchange on its place leaves the mover ahead by for a taking or a
    promotion, else 0."""
    b.push(m)
    mate = b.is_checkmate()
    b.pop()
    if mate:
        return MATE
    if not (b.is_capture(m) or m.promotion):
        return 0
    gain = max(0, exchange_gain(b, m))
    if gain == 0:
        return 0
    # THE RACE, read inside every taking (2026-12-18, traced: a knight taken was counted though the reply mated): what the other side obtains AT ONCE,
    # by mate or by a taking on another place, is set against what this move took. A taking back on the same place is already in the exchange.
    b.push(m)
    try:
        back = 0
        for r in list(b.legal_moves):
            b.push(r)
            mated = b.is_checkmate()
            b.pop()
            if mated:
                return 0
            if r.to_square != m.to_square and (b.is_capture(r) or r.promotion):
                back = max(back, exchange_gain(b, r))
        return max(0, gain - back)
    finally:
        b.pop()


def king_squares(b: chess.Board, side: bool) -> int:
    """The squares the king of `side` can go to: next to it, not held by its own unit, not attacked once the king has left its square. 0: BOXED."""
    k = b.king(side)
    x = b.copy(stack=False)
    x.remove_piece_at(k)
    return sum(1 for q in chess.SquareSet(chess.BB_KING_ATTACKS[k]) if not (b.piece_at(q) and b.color_at(q) == side) and not x.is_attacked_by(not side, q))


def draws(b: chess.Board, m: chess.Move) -> str | None:
    """THE GOAL `draw by having no move` (Kaveh 2026-12-18: a side with no move and no check on it has drawn; "it's a double-edged thing"). `m` obtains
    it directly when the game ends drawn by the rules after it, or when after EVERY reply the mover has no legal move and is not in check, or mates."""
    b.push(m)
    try:
        if b.is_checkmate():
            return None
        if b.is_game_over():
            return "a draw: the game ends by the rules"
        # AT LEAST A DRAW: a reply that does not leave the mover without a move must lose to a mate the mover then has (several goals pursued at once:
        # what is certain is the outcome, not which goal is had; SYSTEM_SPEC 11, 2026-12-05). The mate is asked of the trees for the goal `win`.
        mover = not b.turn
        for r in list(b.legal_moves):
            b.push(r)
            try:
                if b.is_stalemate():
                    continue
                if b.is_game_over() or lowest_order(b, mover, MATE, highest=L.DRAW_MATE_ORDER)[0] is None:
                    return None
            finally:
                b.pop()
        return "a draw: after every reply there is no legal move, or the reply is mated"
    finally:
        b.pop()


def said(stake: int) -> str:
    return "mate" if stake >= MATE else f"material, {stake} pawns"


def how(order) -> str:
    """how a stake was found: at an order of the trees, or (no order) by the mate question's kind by proof number"""
    return "by proof number" if order is None else f"at order {order}"


def obtains(b: chess.Board, m: chess.Move, floor: int = 1) -> str | None:
    """Whether `m` obtains directly a goal of at least `floor` pawns at stake, and which."""
    g = stake_of(b, m)
    return said(g) if g >= floor and g > 0 else None


# the stakes there are, highest first: mate, then a unit's worth (a queen, a rook, a minor unit, a pawn)
FLOORS = [MATE, 9, 5, 3, 1]


def floors() -> list:
    """the floors asked, highest first: the door `limits.FLOORS_KIND`"""
    assert L.FLOORS_KIND in L.FLOORS_KINDS, L.FLOORS_KIND
    return [MATE] + list(range(9, 0, -1)) if L.FLOORS_KIND == "whole" else FLOORS


# ------------------------------------------------------------------------------------------------------------------------ the trees

class Trees:
    """The trees of one attacker at one root. `value(b, n, d)` -> (1 or 0, line, why the line stops)."""

    def __init__(self, attacker: bool, floor: int = 1, goal: str = "win", since_root: bool = True):
        self.attacker = attacker
        self.floor = floor
        self.goal = goal   # `win`: mate or material of at least `floor`; `draw`: the draw by having no move
        # HOW MATERIAL IS JUDGED, a door with two kinds. `since_root` (asked): a move obtains the goal when the attacker's balance of material SINCE THE
        # ROOT of the trees, with what this move takes and keeps, is at least `floor`: the goal is a state of the game, not a deed of one move. The
        # kind kept, `since_root=False`: the move alone is judged. WHY NOT (2026-12-18, traced on 75 of 99 untrue claims of the reader in strong
        # players' games): a line that gave up a knight and then took a pawn was read as "material, 1 pawn"; and a defender who took a unit was read as
        # not answering, because the attacker could still take something back.
        self.since_root = since_root
        self.base: int | None = None
        self.memo: dict = {}
        self.made = 0

    def _balance(self, b) -> int:
        return sum(w * (len(b.pieces(p, self.attacker)) - len(b.pieces(p, not self.attacker))) for p, w in WORTH.items())

    def _obtains(self, b, m):
        if self.goal != "win":
            return draws(b, m)
        if not self.since_root:
            return obtains(b, m, self.floor)
        g = stake_of(b, m)
        if g >= MATE:
            return said(g)
        net = self._balance(b) - self.base + g
        return said(net) if g > 0 and net >= self.floor else None

    def _key(self, b, n, d):
        return (b._transposition_key(), n, d)

    def value(self, b: chess.Board, n: int, d: int):
        if self.base is None:
            self.base = self._balance(b)   # the first position asked is the root of these trees
        k = self._key(b, n, d)
        if k in self.memo:
            return self.memo[k]
        self.made += 1
        if self.made > L.FUSE_POSITIONS:
            raise Fuse()
        r = self._attacker(b, n, d) if b.turn == self.attacker else self._defender(b, n, d)
        self.memo[k] = r
        return r

    def lower(self, b: chess.Board, n: int, d: int):
        """the lowest tree of an order below n with value 1 at `b` (attacker to move), or None"""
        for i in range(n):
            v, line, why = self.value(b, i, min(d, L.DEPTH_OF_ORDER[i]) if i == 0 else d)
            if v:
                return i, line, why
        return None

    def threatens(self, b: chess.Board, n: int, d: int):
        """`b` is after an attacker move: whether that move is of order n (the defender passing, a lower tree has value 1). In check there is no pass:
        the defender must answer and the threat stands (ours)."""
        if b.is_check():
            return ("check", [], "the defender is in check and must answer")
        b.push(chess.Move.null())
        try:
            low = self.lower(b, n, d)
        finally:
            b.pop()
        if low is not None or self.goal != "win" or king_squares(b, b.turn) > 0:
            return low
        # NO PASS AGAINST A BOXED KING (2026-12-18; the published form of the caution is the verified null move): a side whose king has no square would
        # gladly pass and cannot. Its real moves are read: the attacker's move threatens when EVERY one of them lets a lower tree through.
        moves = list(b.legal_moves)
        if not moves:
            return None
        worst = None
        for r in moves:
            b.push(r)
            try:
                low = None if b.is_game_over() else self.lower(b, n, d - 1)
            finally:
                b.pop()
            if low is None:
                return None
            worst = low
        return (worst[0], [], "zugzwang: a pass would hold, and every real move of the boxed side lets the lower threat through")

    def _attacker(self, b, n, d):
        if d <= 0:
            return (0, [], "the depth is met with the attacker to move: not decided")
        moves = list(b.legal_moves)
        for m in moves:
            g = self._obtains(b, m)
            if g:
                return (1, [m], f"the goal is obtained: {g}")
        if n == 0:
            return (0, [], "no move obtains the goal directly")
        last = "the attacker has no move that threatens at this order: the line is no longer forced"
        for m in moves:
            b.push(m)
            try:
                if b.is_game_over():
                    continue  # not mate (seen above): a draw by the rules gives the attacker nothing
                if self.threatens(b, n, d - 2) is None:
                    continue
                v, line, why = self.value(b, n, d - 1)
            finally:
                b.pop()
            if v:
                return (1, [m] + line, why)
            if "depth" in why:
                last = why
        return (0, [], last)

    def _defender(self, b, n, d):
        if d <= 0:
            return (0, [], "the depth is met with the defender to move: not decided")
        longest = None
        for m in list(b.legal_moves):
            b.push(m)
            try:
                if b.is_game_over():
                    if self.goal == "draw" and not b.is_checkmate():
                        continue  # the defender's move itself ends the game drawn: the attacker has its draw
                    return (0, [m], "the defender ends the game")
                if self.lower(b, n, d - 1) is not None:
                    continue  # it does not answer: a lower tree still has value 1
                v, line, why = self.value(b, n, d - 1)
            finally:
                b.pop()
            if not v:
                return (0, [m] + line, why)
            if longest is None or len(line) + 1 > len(longest[0]):
                longest = ([m] + line, why)
        if longest is None:
            # nothing answers: the lower threat is carried out; show it against the first move
            return (1, [], "the defender has no move that answers: the lower threat is carried out")
        return (1, longest[0], longest[1])


def _rust():
    """The Rust kind of the reader, its limits set from the limits file here (the owner of every number)."""
    import cs_threats
    cs_threats.set_limits(L.MAX_ORDER, [L.DEPTH_OF_ORDER[n] for n in range(L.MAX_ORDER + 1)], L.DRAW_MATE_ORDER, L.DRAW_ORDER, L.NO_MOVE_FREE_MOST)
    cs_threats.set_floors(L.FLOORS_KIND == "whole")
    return cs_threats


NOT_DECIDED = "not decided: the fuse was met and nothing was found"
HIGHER_NOT_DECIDED = "; a higher stake was not decided: the fuse was met"


def _uci(line) -> list:
    return [chess.Move.from_uci(u) for u in line]


def most_at_stake(b: chess.Board, attacker: bool, since_root: bool = True):
    if L.READER == "rust":
        cs_threats = _rust()
        stake, n, line, why = cs_threats.most_at_stake(b.fen(), attacker, since_root=since_root, fuse=L.FUSE_POSITIONS, mate_proof=L.MATE_PROOF_POSITIONS,
                                                             material_proof=L.MATERIAL_PROOF_POSITIONS, by_order=L.MATERIAL_BY_ORDER, proof_moves=L.PROOF_OWN_MOVES,
                                                             mate_first=L.MATE_FIRST_NUMBERS)
        return stake, n, _uci(line), why
    return _most_at_stake(b, attacker, since_root)


def _most_at_stake(b: chess.Board, attacker: bool, since_root: bool = True):
    """THE MOST `attacker`, to move at `b`, can obtain by a tree of value 1 up to the highest order: the floors are asked highest first.
    -> (floor or 0, order or None, line, why)"""
    undecided = False
    for floor in floors():
        n, line, why, _, _ = lowest_order(b, attacker, floor, since_root=since_root)
        if n is not None:
            # A STAKE NOT DECIDED IS SAID (2026-12-18: a fuse met at a higher stake used to be passed over in silence)
            return floor, n, line, why + (HIGHER_NOT_DECIDED if undecided else "")
        undecided = undecided or "fuse" in why
    return 0, None, [], (NOT_DECIDED if undecided else "nothing up to the highest order")


def taken(b: chess.Board, m: chess.Move) -> int:
    """WHAT `m` TAKES, WHOLE: `MATE` for mate, else the worth of the unit taken and of what a promotion adds; no taking back is counted."""
    b.push(m)
    mate = b.is_checkmate()
    b.pop()
    if mate:
        return MATE
    unit = b.piece_type_at(m.to_square)
    return (WORTH[unit] if unit else (1 if b.is_en_passant(m) else 0)) + (WORTH[m.promotion] - 1 if m.promotion else 0)


def _own(b: chess.Board, m: chess.Move) -> int:
    """what a move obtains, in the account of `safe_moves`: the door `limits.SAFE_OWN`"""
    assert L.SAFE_OWN in L.SAFE_OWN_KINDS, L.SAFE_OWN
    return taken(b, m) if L.SAFE_OWN == "taken" else stake_of(b, m)


def safe_moves(b: chess.Board):
    if L.READER == "rust":
        cs_threats = _rust()
        rows = []
        for uci, own, theirs, n, line, safe in cs_threats.safe_moves(b.fen(), fuse=L.FUSE_POSITIONS, mate_proof=L.MATE_PROOF_POSITIONS,
                                                                     material_proof=L.MATERIAL_PROOF_POSITIONS, by_order=L.MATERIAL_BY_ORDER, proof_moves=L.PROOF_OWN_MOVES,
                                                             mate_first=L.MATE_FIRST_NUMBERS):
            m = chess.Move.from_uci(uci)
            if L.SAFE_OWN != "exchange":   # the Rust counts `exchange`; the other kind is one sum over the move, made here
                own = _own(b, m)
                safe = theirs <= own
            c = b.copy(stack=False)
            c.push(m)
            said_line = ("the game ends" + ("" if own >= MATE else ": a draw")) if line is None else san_line(c, _uci(line))
            rows.append((b.san(m), own, theirs, n, said_line, safe))
        return rows
    return _safe_moves(b)


def _safe_moves(b: chess.Board):
    """THE SAFE MOVES of the side to move (Kaveh 2026-12-18: "what we really mean is that no safe moves left ... forcing the opponent to take a move that
    is bad for them"). A move is SAFE when what the other side can then obtain, by a tree of value 1 up to the highest order, is not more than what the
    move itself obtained (ONE ACCOUNT of the two, the door `limits.SAFE_OWN`). No pass is used: every real move is read, so a side whose every move is
    unsafe is seen though a pass would have saved it.
    A NAMED LIMIT: the race is read one level deep (what a move obtains against what the reply tree obtains); inside a tree a taking is not asked whether
    it was safe. -> rows (san, own stake, their stake, their order, their line, safe), and how the game stands if there is no legal move."""
    rows = []
    me = b.turn
    for m in list(b.legal_moves):
        own = _own(b, m)
        san = b.san(m)
        b.push(m)
        try:
            if b.is_game_over():
                rows.append((san, own, 0, None, "the game ends" + ("" if own >= MATE else ": a draw"), True))
                continue
            theirs, n, line, _ = _most_at_stake(b, not me)
            rows.append((san, own, theirs, n, san_line(b, line), theirs <= own))
        finally:
            b.pop()
    return rows


def lowest_order(b: chess.Board, attacker: bool, floor: int = 1, goal: str = "win", highest: int | None = None, since_root: bool = True):
    """The lowest order at which `attacker`, to move at `b`, has a tree of value 1 for a goal of at least `floor` pawns at stake.
    -> (order or None, line, why, positions made, seconds)"""
    t = time.time()
    if L.READER == "rust":
        cs_threats = _rust()
        n, line, why, made = cs_threats.lowest_order(b.fen(), attacker, floor=floor, goal=goal, highest=highest, since_root=since_root, fuse=L.FUSE_POSITIONS)
        return n, _uci(line), why, made, time.time() - t
    trees = Trees(attacker, floor, goal, since_root)
    why = ""
    for n in range((L.MAX_ORDER if highest is None else highest) + 1):
        try:
            v, line, why = trees.value(b, n, L.DEPTH_OF_ORDER[n])
        except Fuse:
            return (None, [], f"the fuse of {L.FUSE_POSITIONS} positions was met at order {n}: not decided", trees.made, time.time() - t)
        if v:
            return (n, line, why, trees.made, time.time() - t)
    top = L.MAX_ORDER if highest is None else highest
    return (None, [], f"no tree of value 1 up to order {top}; at the last order: {why}", trees.made, time.time() - t)


# ------------------------------------------------------------------------------------------------------------------------ the outside program

def _show(score) -> str:
    return f"mate in {score.mate()}" if score.is_mate() else f"{score.score() / 100:+.2f} pawns"


def outside(engine, b: chess.Board, side: bool):
    """What the outside program says stands for `side` with `side` to move. None where the turn cannot be handed over (check)."""
    c = b.copy(stack=False)
    if c.turn != side:
        if c.is_check():
            return None
        c.push(chess.Move.null())
    info = engine.analyse(c, chess.engine.Limit(depth=L.OUTSIDE_DEPTH))
    return info["score"].pov(side), c.variation_san(info.get("pv", [])[:7])


def san_line(b: chess.Board, line) -> str:
    c = b.copy(stack=False)
    out = []
    for m in line:
        out.append(c.san(m))
        c.push(m)
    return " ".join(out) if out else "(none)"


def read(fen: str, engine=None) -> dict:
    b = chess.Board(fen)
    out = {"fen": fen, "sides": {}, "moves": []}
    as_it_is = engine.analyse(b, chess.engine.Limit(depth=L.OUTSIDE_DEPTH))["score"] if engine else None
    for side in (b.turn, not b.turn):
        name = "White" if side else "Black"
        c = b.copy(stack=False)
        handed = c.turn != side
        if handed and c.is_check():
            out["sides"][name] = {"said": "the side to move is in check: the turn cannot be handed over"}
            continue
        if handed:
            c.push(chess.Move.null())
        n, line, why, made, secs = lowest_order(c, side)
        row = {"handed_the_turn": handed, "order": n, "line": san_line(c, line), "plies": len(line), "stops": why, "positions": made, "seconds": secs}
        if engine:
            o = outside(engine, b, side)
            if o:
                row["outside"] = _show(o[0])
                row["outside_line"] = o[1]
                now = as_it_is.pov(side)
                if not o[0].is_mate() and not now.is_mate():
                    row["outside_fall"] = (o[0].score() - now.score()) / 100
        out["sides"][name] = row
    # every move of the side to move: the order of the threat it makes (the other side passing), and whether it obtains the goal
    me = b.turn
    for m in list(b.legal_moves):
        g = obtains(b, m)
        san = b.san(m)
        b.push(m)
        try:
            if g:
                row = {"move": san, "makes": f"obtains the goal: {g}"}
            elif b.is_game_over():
                row = {"move": san, "makes": "ends the game with no goal obtained"}
            else:
                trees = Trees(me)
                try:
                    th = None
                    for n in range(1, L.MAX_ORDER + 1):
                        th = trees.threatens(b, n, L.DEPTH_OF_ORDER[n] - 2)
                        if th is not None:
                            break
                    if th is None:
                        row = {"move": san, "makes": f"no threat up to order {L.MAX_ORDER}"}
                    elif th[0] == "check":
                        row = {"move": san, "makes": "a check: the other side must answer"}
                    else:
                        c = b.copy(stack=False)
                        c.push(chess.Move.null())
                        row = {"move": san, "makes": f"a threat of order {th[0] + 1}", "threat_line": san_line(c, th[1]), "threat_stops": th[2]}
                except Fuse:
                    row = {"move": san, "makes": "not decided: the fuse was met"}
                # what the other side then has against us, at once
                n2, line2, why2, _, _ = lowest_order(b, not me)
                row["their_answer_order"] = n2
                row["their_answer_line"] = san_line(b, line2)
        finally:
            b.pop()
        out["moves"].append(row)
    return out


def main() -> None:
    fen = sys.argv[1]
    t = time.time()
    engine = chess.engine.SimpleEngine.popen_uci(L.OUTSIDE_PROGRAM)
    engine.configure({"Threads": L.OUTSIDE_THREADS})
    try:
        r = read(fen, engine)
    finally:
        engine.quit()
    print(f"OBS threats position: {fen}")
    print(f"OBS threats limits: orders 0 to {L.MAX_ORDER}; depths {L.DEPTH_OF_ORDER} plies; fuse {L.FUSE_POSITIONS} positions; the outside program at depth {L.OUTSIDE_DEPTH}")
    for name, row in r["sides"].items():
        if "said" in row:
            print(f"OBS threats {name}: {row['said']}")
            continue
        turn = "the other side passing" if row["handed_the_turn"] else "to move"
        order = "none found" if row["order"] is None else f"order {row['order']}"
        print(f"OBS threats {name} ({turn}): {order}; line {row['line']} ({row['plies']} plies); stops: {row['stops']}; {row['positions']} positions, {row['seconds']:.2f} s")
        if "outside" in row:
            fall = f"; against the position as it is {row['outside_fall']:+.2f} pawns" if "outside_fall" in row else ""
            print(f"OBS threats {name}, the outside program with {name} to move: {row['outside']}; line {row['outside_line']}{fall}")
    # THE SAFE MOVES of each side: the side to move as it is, and the other side were the turn handed over (zugzwang is seen there)
    b = chess.Board(fen)
    for handed in (False, True):
        c = b.copy(stack=False)
        if handed:
            if c.is_check():
                continue
            c.push(chess.Move.null())
        name = "White" if c.turn else "Black"
        t1 = time.time()
        rows = safe_moves(c)
        safe = [x for x in rows if x[5]]
        turn = "were it their move" if handed else "to move"
        if not rows:
            end = "mate" if c.is_check() else "a draw, no legal move"
            print(f"OBS threats safe moves, {name} ({turn}): no legal move: {end}")
            continue
        print(f"OBS threats safe moves, {name} ({turn}): {len(safe)} safe of {len(rows)} legal; safe: {', '.join(x[0] for x in safe) or 'none'}; {time.time() - t1:.1f} s")
        # WERE A PASS ALLOWED: what the other side would then obtain. It parts two cases a count of safe moves alone cannot: every move unsafe and the
        # pass safe is ZUGZWANG (having to move is the harm); every move unsafe and the pass unsafe too is A THREAT THAT STANDS.
        if not c.is_check():
            q = c.copy(stack=False)
            q.push(chess.Move.null())
            theirs, n, line, _ = most_at_stake(q, q.turn)
            passing = "nothing" if not theirs else f"{said(theirs)} {how(n)} by {san_line(q, line)}"
            kind = ""
            if not safe:
                kind = "; so: ZUGZWANG, having to move is the harm" if not theirs else "; so: a threat that stands, a pass would not help"
            print(f"OBS threats safe moves, {name} ({turn}), were a pass allowed the other side obtains: {passing}{kind}")
        for san, own, theirs, n, line, ok in rows:
            if not ok:
                print(f"OBS threats unsafe, {name}: {san} obtains {said(own) if own else 'nothing'}; then the other side obtains {said(theirs)} {how(n)} by {line}")
    for row in r["moves"]:
        extra = f"; its line {row['threat_line']}; stops: {row['threat_stops']}" if "threat_line" in row else ""
        if "their_answer_order" in row:
            a = row["their_answer_order"]
            extra += f"; the other side then: {'nothing up to order ' + str(L.MAX_ORDER) if a is None else 'order ' + str(a) + ', ' + row['their_answer_line']}"
        print(f"OBS threats move {row['move']}: {row['makes']}{extra}")
    print(f"OBS threats: {time.time() - t:.1f} s in all")


if __name__ == "__main__":
    main()
