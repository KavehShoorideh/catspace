"""THE FALL OF A MEASURE OF PROGRESS AS A GOAL, AND THE FALLS CHAINED TO THE END (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A MEASURE OF PROGRESS
BELONGS TO A CLASS"; Kaveh: "Okay, go ahead", to steps 1 and 2 of the plan in ANALYST_PLAN).

WHY: the proof-number search cannot reach a mate against a king that is free to run (king and rook against king: not decided). A MEASURE (October;
Lean `forced_by_measure`; plan 79.17) is a tuple of numbers of a position such that from every position of a class some play of ours of at most d moves
lowers it against every reply. A FALL is then a near goal a small search can prove, and the falls one after another reach where the mate is near.

NOTHING OF THE MEASURE IS WRITTEN HERE. The atoms, the terms and the mined terms are plan 79.17's (`cs_value::progress`; the mined terms in
`paths.experiment("whole_79_17", "full", "measures.json")`). The question of a fall is the layer's, in two kinds behind `limits.MEASURE_FALL_KIND`.

INTERFACE (written before the body).
  `mined(cls) -> (term, d)`                       the measure mined for a class of plan 79.17 ("one": one rook, "two": two rooks). THE CLASS IS HANDED IN
                                                  here; learning it is step 3 and not built.
  `value(fen, attacker, term) -> list[int]`       the tuple of a position, read for `attacker` (True: White).
  `fall(fen, attacker, term, lowest, d, kind=None) -> Fall | None`
                                                  `attacker` to move at `fen`: a line of at most d of its moves after which the term is below `lowest`
                                                  against every reply; where there is none and the value now is above `lowest`, a line below the value
                                                  now (a RECOVERY, plan 79.18). Fall: `plan` (the proving move against every reply: {moves played since
                                                  the position: the move}), `recovery`, `game_end`, `positions`, `decided`, `below` (what the plan goes
                                                  below). None: there is no such line; a Fall with no plan: not decided.
  `chain(fen, attacker, term, d, reply, kind=None) -> dict`
                                                  the falls played out: the fall is asked (it holds the game's end within d own moves), where there is
                                                  none the mate door by proof number; the plan of the answer is played to its end before anything is
                                                  asked again; `reply(board) -> move` plays the other side. Gives `ended`
                                                  ("mate", "draw", "no fall", "not decided", "plies"), `plies`, `positions` (every position opened by both
                                                  questions), `steps` (each own move: san, what was asked, the value before and after), `longest`
                                                  (the longest run of own moves with no new lowest value).
  `said(term, before, after) -> str`              a fall in English, by the atoms of the term.
WHO CALLS: `explain/measure_chain.py` (the table). It decides no move of the reader yet.
NOT IN IT, named: the class is handed in; the game's record is not given to the question (a position repeated in the GAME is not seen, one repeated
in the line read is); a measure is mined for two classes only.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass

import chess

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths


@functools.lru_cache(maxsize=None)
def _model():
    from catspace.incubator.analyst.discovery import game_store as GS
    gv, texts = GS.graph_vocabulary("chess"), GS.graph_spec_texts("chess")
    return R._rust().Measure("chess", texts["chess"], list(gv["static"]), [(n, list(p)) for n, p in (gv.get("objects") or {}).items()])


@functools.lru_cache(maxsize=None)
def mined(cls: str) -> tuple[str, int]:
    with open(paths.experiment("whole_79_17", "full", "measures.json")) as f:
        m = json.load(f)[cls]
    return m["term"], int(m["d"])


def _side(attacker: bool) -> int:
    return 0 if attacker else 1


def value(fen: str, attacker: bool, term: str) -> list[int]:
    return list(_model().value(fen, _side(attacker), term))


@dataclass(frozen=True)
class Fall:
    plan: dict                    # THE PLAN of the proof: {the moves played since the position asked (a tuple): the proving move there}, every reply
    recovery: bool
    game_end: bool
    positions: int
    decided: bool
    below: tuple[int, ...] = ()   # what the plan goes below: the lowest value held, or for a recovery the value at the position asked

    @property
    def line(self) -> tuple[str, ...]:
        """the first move of the plan (empty: nothing was found)"""
        return (self.plan[()],) if () in self.plan else ()


def _plan(pairs) -> dict:
    return {tuple(seq.split()): m for seq, m in pairs}


def _ask(fen: str, attacker: bool, term: str, below: list[int], d: int, kind: str | None) -> Fall | None:
    """ONE question: a line of at most d own moves after which the term is below `below` against every reply. None: there is none (read to its
    end); a Fall with no plan: not decided."""
    found, plan, end, decided, n = _model().lowers(fen, _side(attacker), term, list(below), d, kind or L.MEASURE_FALL_KIND, L.MEASURE_FALL_POSITIONS)
    if found:
        return Fall(_plan(plan), False, end, n, decided, tuple(below))
    return None if decided else Fall({}, False, False, n, False, tuple(below))


def fall(fen: str, attacker: bool, term: str, lowest: list[int], d: int, kind: str | None = None) -> Fall | None:
    f = _ask(fen, attacker, term, lowest, d, kind)
    if f is not None and f.line:
        return f
    # A RECOVERY is asked where no fall was FOUND, also where the first question was cut (2026-12-19, traced on three chains: the first question
    # met its fuse reading every line of three own moves to say "none", and a recovery of 863 positions was never asked). What a recovery
    # proves is true whatever the first question would have said.
    now = value(fen, attacker, term)
    g = _ask(fen, attacker, term, now, d, kind) if now > list(lowest) else None
    if g is not None and g.line:
        return Fall(g.plan, True, g.game_end, g.positions + (f.positions if f else 0), g.decided, g.below)
    return f or g


_ATOM = re.compile(r"(region|edge|corner|dist|span|axis|axisedge)\(([0-9,]+)\)")


def _atoms_said(term: str) -> list[str]:
    kinds = _model().kinds()

    def who(theirs: str, kind: str) -> str:
        return f"{'their' if theirs == '1' else 'our'} {kinds[int(kind)]}"

    out = []
    for name, args in _ATOM.findall(term):
        a = args.split(",")
        if name == "region":
            out.append(f"the squares {who(a[0], a[1])} can still walk to")
        elif name == "edge":
            out.append(f"the steps from {who(a[0], a[1])} to the edge")
        elif name == "corner":
            out.append(f"the steps from {who(a[0], a[1])} to a corner")
        elif name == "dist":
            out.append(f"the steps between {who(a[0], a[1])} and {who(a[2], a[3])}")
        elif name == "axis":
            out.append(f"the distance between {who(a[0], a[1])} and {who(a[2], a[3])} along line family {a[4]}")
        elif name == "span":
            out.append(f"the width of the squares {who(a[0], a[1])} can walk to along line family {a[2]}")
        else:
            out.append(f"the steps from {who(a[0], a[1])} to the end of line family {a[2]}")
    return out


def said(term: str, before: list[int], after: list[int]) -> str:
    """the first number of the tuple that changed, in English"""
    names = _atoms_said(term)
    for i, (x, y) in enumerate(zip(before, after)):
        if x != y:
            what = names[i] if i < len(names) else f"number {i + 1} of the measure"
            return f"{what}: {x} to {y}"
    return "the measure is the same"


def chain(fen: str, attacker: bool, term: str, d: int, reply, kind: str | None = None) -> dict:
    b = chess.Board(fen)
    lowest = value(fen, attacker, term)
    steps, positions, run, longest, ended, asked_falls, fall_positions, plan, since, asked = [], 0, 0, 0, "plies", 0, 0, {}, [], ""
    while len(b.move_stack) < L.MEASURE_CHAIN_PLIES:
        if b.is_checkmate():
            ended = "mate" if b.turn != attacker else "mated"
            break
        # a draw is claimed by the side to move: only the other side would claim one (the library also counts a claim the mover COULD make by its
        # next move; 2026-12-19, traced: eight chains ended as drawn with the attacker to move in the middle of a proven mate)
        if b.is_game_over(claim_draw=(b.turn != attacker)):
            ended = "draw"
            break
        if b.turn != attacker:
            r = reply(b)
            since.append(r.uci())
            b.push(r)
            continue
        now = value(b.fen(), attacker, term)
        if now < lowest:
            lowest, run = now, 0
        # A PROOF IS FOLLOWED, NOT ASKED AGAIN (2026-12-19, traced: 25 of 80 chains drawn by repetition, each move the first of a true proof
        # that led back to the position before; a proof found is not the shortest and knows nothing of the game played). The answer of a question
        # is THE PLAN of its proof, the proving move against every reply, and it is played to its end: what was proven is then reached. A new
        # question is asked only where the plan has ended. WHY NOT the shortest proof by asking with 1, 2, ... own moves: to say "none" within
        # few moves the search reads every line, which cost more than the proof (traced: 20000 positions against 863).
        if tuple(since) in plan:
            move = b.parse_uci(plan[tuple(since)])
        else:
            # THE FALL IS ASKED FIRST: it holds the game's end too (a line of at most d own moves to a won end is a fall found). Only where no
            # fall is found is the mate door asked.
            f = fall(b.fen(), attacker, term, lowest, d, kind)
            asked_falls += 1
            fall_positions += f.positions if f else 0
            positions += f.positions if f else 0
            if f is not None and f.plan:
                plan, asked = f.plan, ("the end of the game" if f.game_end else "a recovery" if f.recovery else "a fall")
            else:
                verdict, pairs, n = R._rust().forced_mate_plan(b.fen(), attacker, L.MATE_PROOF_POSITIONS, L.MATE_FIRST_NUMBERS, L.PROOF_OWN_MOVES)
                positions += n
                if verdict != "proven" or not pairs:
                    ended = "not decided" if f is not None else "no fall"
                    break
                plan, asked = _plan(pairs), "mate proven"
            since = []
            move = b.parse_uci(plan[()])
        san = b.san(move)
        b.push(move)
        since.append(move.uci())
        run += 1
        longest = max(longest, run)
        steps.append({"san": san, "asked": asked, "before": now, "lowest": list(lowest)})
    return {"ended": ended, "plies": len(b.move_stack), "positions": positions, "steps": steps, "longest": longest, "fen": b.fen(), "falls_asked": asked_falls, "fall_positions": fall_positions,
            "moves": [m.uci() for m in b.move_stack]}
