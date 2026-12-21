"""THE PLAN OF EACH SIDE, WIDER: MORE KINDS OF WISH, A PLAN HELD ACROSS MOVES, AND A PLAN SHOWN BY THE MOVE JUST MADE (branch `explain`, 2026-12-21;
SYSTEM_SPEC 9, "THE PLAN WIDER, HELD AND SHOWN"; Kaveh, to the three things named missing from the loop: "Ok fix these"). It reads; the player asks
it. The kind before (`plan.py`: a wish on a unit, the nearest wish, read fresh each move) is kept; this is the new kind behind the doors of
`limits.PLAN_WISHES`, `limits.PLAN_HELD`, `limits.PLAN_SURE`.

THE KINDS OF WISH (`WISHES`), each with a count of moves, one reading for either side:
  `unit`   a unit of the other side falls by the exchange once the units that can arrive bear on it (`wish_cases.named`, as before).
  `shut`   a `unit` wish on a piece that CANNOT RUN (`discovery/regress.can_run`, plan 63.2: no safe square whose move keeps its duties): the wish
           the target cannot step away from. A move that takes its last square makes this wish.
  `king`   a square beside the other king that more units of the side bear on than the other side guards, the king counted among the guards, once
           the units that can arrive within that many moves bear on it (`pawn_race.arrivals`). A LINE OPENED TOWARD THE KING is this wish made or
           nearer (the unit behind the line now arrives); A KING KEPT SAFE is the other side's wish of this kind met.
THE PLAN OF A SIDE, one for each kind of wish: its nearest wish of that kind, the greater gain first.
HELD (`limits.PLAN_HELD = "held"`): the plan of a side is the plan it had when it was last to move (read on the board's own stack of moves), its
target followed through the moves made since, as long as a wish on that target still stands; otherwise its nearest wish. A move is then read for
what it does to THAT wish (the same target after the move), not for whichever wish is nearest after it.
HELD FIRST (`"held_first"`, 2026-12-21, after the trace of `held`): the held wish is the plan only while no wish of the side is NEARER; nobody keeps
to a slower plan when a faster one stands. WHY NOT `held` (traced, `_same` in `does`): a move that gave the other side a new and nearer wish (a
unit left to be taken) bore no mark `allows`, since only the held target was followed; and a side was read as after a wish one move off while
a unit of the other side fell now.
SHOWN (`limits.PLAN_SURE = "shown"`): the plan of the other side is SAID WITH CERTAINTY when the move it just made advanced a wish of its own (made
it, no wish stood on that target before, or brought it nearer): the nearest such wish is then its plan, whatever else is nearer. Otherwise its plan is a guess (its nearest or held wish). The state of
the race is apart by it: where their plan is first, shown or guessed.
THE RACE: the mover is first when its nearest plan of any kind needs no more moves than the other side's.

INTERFACE (written before the body).
  `Kind(wishes, held, sure)`                  which reading: a tuple of `WISHES`, "held" | "held_first" | "nearest", "shown" | "none". `asked()`: the one the doors name.
  `named(b, side, wishes) -> list[dict]`      the wishes: {"wish", "target", "within", "gain", "bear", "guard", "late"}.
  `read(b, kind) -> dict`                     the position before a move, read once: {"mine": {wish: plan | None}, "theirs": {...}, "shown": bool,
                                              "state": one of `states(kind)`}. `b` carries its stack of moves where the game is known.
  `does(b, move, kind, before=None) -> dict`  {"state", "marks": places among `n(kind)`, "words": [(mark, the plan in words)]}.
  `n(kind) -> int`, `said(i, kind) -> str`, `states(kind) -> tuple`
  `kept_by_rule(moves, state, kind) -> list[bool]`   THE LOOP AS A RULE: where their plan is first and shown only the moves that meet it stay;
                                              otherwise only the moves that advance the mover's; all stay where none would.
  `told(w) -> str`                            a wish in words.
  `stacked(rows) -> dict`                     (game, ply) -> {"fen", "start" (the position two plies before), "back" (the two moves made since)},
                                              from the records; `board(start, back)` is that position with the two moves on its stack.
Who calls: `plan_choose.py` (the table of the kinds), `claim_player.Player.choose` behind `limits.PLAYER_QUIET`.
NOT IN IT, named: a held plan older than one move of each side (the board's stack is read two plies back); what blocks a wish; a wish to shut a
unit in that no exchange yet prices; the limits of `pawn_race` (a unit behind another on one line, a pin, the other side blocking).
"""
from __future__ import annotations

import glob
from typing import NamedTuple

import chess
import pyarrow.parquet as pq

from catspace.incubator.analyst.discovery import regress as RG
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import pawn_race as P
from catspace.incubator.analyst.experiments.explain import plan as PL
from catspace.incubator.analyst.experiments.explain import wish_cases as C
from catspace.incubator.analyst.experiments.macro_states import limits as ML
from catspace.io import paths

WISHES = ("unit", "shut", "king")
MARKS = PL.MARKS


class Kind(NamedTuple):
    wishes: tuple = ("unit",)
    held: str = "nearest"
    sure: str = "none"


def asked() -> Kind:
    assert L.PLAN_HELD in L.PLAN_HELD_KINDS and L.PLAN_SURE in L.PLAN_SURE_KINDS and set(L.PLAN_WISHES) <= set(WISHES)
    return Kind(tuple(L.PLAN_WISHES), L.PLAN_HELD, L.PLAN_SURE)


def states(kind: Kind) -> tuple:
    if kind.sure == "none":
        return PL.STATES
    return ("mine first, theirs shown", "mine first", "theirs first, shown", "theirs first, guessed", "no plan")


def n(kind: Kind) -> int:
    return len(kind.wishes) * len(states(kind)) * len(MARKS)


def _king(b: chess.Board, side: bool) -> list:
    out, king = [], b.king(not side)
    if king is None:
        return out
    for sq in chess.SquareSet(chess.BB_KING_ATTACKS[king]):
        bear, guard = P.arrivals(b, side, sq, L.RACE_MOVES), P.arrivals(b, not side, sq, L.RACE_MOVES)
        for j in range(L.RACE_MOVES + 1):
            a, g = [x for x in bear if x[0] <= j], [x for x in guard if x[0] <= j]
            if len(a) > len(g):
                out.append({"wish": "king", "target": sq, "within": j, "gain": len(a) - len(g), "bear": a, "guard": g, "late": [x for x in guard if x[0] > j]})
                break
    return out


def named(b: chess.Board, side: bool, wishes: tuple = WISHES) -> list:
    out = []
    if "unit" in wishes or "shut" in wishes:
        units = C.named(b, side, PL.KINDS)
        if "unit" in wishes:
            out += [{**w, "wish": "unit"} for w in units]
        if "shut" in wishes:
            out += [{**w, "wish": "shut"} for w in units if w["kind"] != chess.PAWN and not RG.can_run(b, w["target"], not side)[0]]
    if "king" in wishes:
        out += _king(b, side)
    return out


def told(w: dict) -> str:
    if w["wish"] == "king":
        return (f"the square {chess.square_name(w['target'])} beside their king is won {'now' if w['within'] == 0 else 'within ' + str(w['within'])}: "
                f"{C._units(w['bear'])} bear on it, {C._units(w['guard'])} guard it")
    return C.told(w) + (", and it cannot run" if w["wish"] == "shut" else "")


def _key(w: dict):
    return (w["within"], -w["gain"], w["target"])


def _nearest(some: list, wish: str):
    some = [w for w in some if w["wish"] == wish]
    return min(some, key=_key) if some else None


def _same(some: list, wish: str, target):
    return next((w for w in some if w["wish"] == wish and w["target"] == target), None)


def _kept(some: list, wish: str, target, held: str):
    """the plan of the kind `wish` among `some` for a side that held a wish on `target`: `held`: that wish while it stands; `held_first`: that wish
    only while no wish is nearer (nobody keeps to a slower plan when a faster one stands); else the nearest"""
    near, same = _nearest(some, wish), _same(some, wish, target) if target is not None else None
    if same is None or held == "nearest" or (held == "held_first" and near["within"] < same["within"]):
        return near
    return same


def _follow(wish: str, target, move: chess.Move):
    """the target of a wish after `move`: a unit that moved is followed; a square beside the king stays the square"""
    return move.to_square if wish != "king" and target is not None and move.from_square == target else target


def _moved(was, now) -> int:
    a, c = (None if w is None else w["within"] for w in (was, now))
    if a == c:
        return 0
    return 1 if a is None or (c is not None and c < a) else -1


def read(b: chess.Board, kind: Kind) -> dict:
    me = b.turn
    now = {s: named(b, s, kind.wishes) for s in (me, not me)}
    mine = {w: _nearest(now[me], w) for w in kind.wishes}
    theirs = {w: _nearest(now[not me], w) for w in kind.wishes}
    shown = False
    stack = list(b.move_stack)
    if stack and (kind.held != "nearest" or kind.sure == "shown"):
        one = b.copy()
        last = one.pop()                         # the other side was to move here
        was = named(one, not me, kind.wishes)
        for w in kind.wishes:
            had = _nearest(was, w)
            still = _same(now[not me], w, _follow(w, had["target"], last)) if had else None
            if kind.held != "nearest" and had:
                theirs[w] = _kept(now[not me], w, _follow(w, had["target"], last), kind.held)
            if kind.sure == "shown":
                # the move just made advanced a wish of its side: a wish it made (no wish on that target before) or brought nearer
                had_at = {_follow(w, x["target"], last): x["within"] for x in was if x["wish"] == w}
                ups = [x for x in now[not me] if x["wish"] == w and (x["target"] not in had_at or x["within"] < had_at[x["target"]])]
                if ups:
                    theirs[w], shown = min(ups, key=_key), True
        if kind.held != "nearest" and len(stack) >= 2:
            before = one.pop()                   # the mover was to move here
            was = named(one, me, kind.wishes)
            for w in kind.wishes:
                had = _nearest(was, w)
                if had:
                    mine[w] = _kept(now[me], w, _follow(w, _follow(w, had["target"], before), last), kind.held)
    a = min((p["within"] for p in mine.values() if p), default=None)
    c = min((p["within"] for p in theirs.values() if p), default=None)
    first = PL.first(None if a is None else {"within": a}, None if c is None else {"within": c})
    if kind.sure == "none":
        state = first
    else:
        state = {"mine first": "mine first, theirs shown" if shown else "mine first", "theirs first": "theirs first, shown" if shown else "theirs first, guessed",
                 "no plan": "no plan"}[first]
    return {"mine": mine, "theirs": theirs, "shown": shown, "state": state}


def does(b: chess.Board, move: chess.Move, kind: Kind, before: dict | None = None) -> dict:
    me = b.turn
    before = before if before is not None else read(b, kind)
    x = b.copy(stack=False)
    x.push(move)
    after = {s: named(x, s, kind.wishes) for s in (me, not me)}
    sts = states(kind)
    state, got = sts.index(before["state"]), []
    for i, w in enumerate(kind.wishes):
        for who, side, up, down in (("mine", me, 0, 1), ("theirs", not me, 3, 2)):
            was = before[who][w]
            if kind.held != "nearest" and was is not None:
                if who == "mine" and move.to_square == was["target"]:
                    got.append((i, up, "its plan carried out: " + told(was)))   # the mover lands on the target
                    continue
                now = _same(after[side], w, _follow(w, was["target"], move)) if kind.held == "held" else _kept(after[side], w, _follow(w, was["target"], move), kind.held)
            else:
                now = _nearest(after[side], w)
            way = _moved(was, now)
            if way:
                got.append((i, up if way > 0 else down, ("their plan: " if who == "theirs" else "its plan: ") + told(now if now is not None else was)))
    return {"state": before["state"], "marks": [(i * len(sts) + state) * len(MARKS) + k for i, k, _ in got], "words": [(MARKS[k], s) for _, k, s in got]}


def said(i: int, kind: Kind) -> str:
    sts = states(kind)
    k, rest = i % len(MARKS), i // len(MARKS)
    return (f"where {sts[rest % len(sts)]}: the move {MARKS[k]} " + ("the mover's plan" if k < 2 else "the other side's plan")
            + f" of the kind `{kind.wishes[rest // len(sts)]}`")


def kept_by_rule(moves: list, state: str, kind: Kind) -> list:
    """`moves`: the marks of each move of one position, read in `state`"""
    want = 2 if state == "theirs first, shown" or (kind.sure == "none" and state == "theirs first") else 0
    keep = [any(i % len(MARKS) == want for i in m) for m in moves]
    return keep if any(keep) else [True] * len(moves)


def stacked(rows: list) -> dict:
    """the boards of the positions `quiet._jobs` drew (the same games in the same order), each with the two moves before it on its stack"""
    want, out, taken = {}, {}, 0
    for r in rows:
        want.setdefault(r["game"], []).append(r["ply"])
    least = ML.POOLS[L.POOL]["least_rating"]
    for f in sorted(glob.glob(paths.records(ML.RECORDS, "records_*.parquet"))):
        table = pq.read_table(f, columns=["termination", "moves", "white_elo", "black_elo"],
                              filters=[("white_elo", ">=", least), ("black_elo", ">=", least), ("termination", "==", ML.TERMINATION)])
        for text in table.column("moves").to_pylist():
            if taken > max(want):
                return out
            if taken in want:
                moves, b = [chess.Move.from_uci(u) for u in text.split()], chess.Board()
                fens = []
                for i, m in enumerate(moves):
                    fens.append(b.fen())
                    if i in want[taken]:
                        out[(taken, i)] = {"fen": fens[i], "start": fens[max(0, i - 2)], "back": [x.uci() for x in moves[max(0, i - 2):i]]}
                    b.push(m)
            taken += 1
    return out


def board(start: str, back: list) -> chess.Board:
    """the position reached from `start` by the moves `back` (uci), those moves on its stack"""
    b = chess.Board(start)
    for u in back:
        b.push(chess.Move.from_uci(u))
    return b
