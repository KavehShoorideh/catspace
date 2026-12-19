"""A PROVEN MATE TOLD BY ITS CONDITIONS (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "THE MATE QUESTION IS A DOOR: BY ORDER, AND BY PROOF NUMBER" and
"A SUB-GOAL IS AN UNMET CONDITION OF A WAY TO A GOAL"; Kaveh 2026-12-08, docs/IDEAS.md: "this is the line that we need to do to punish it. And so
that's the explanation we're looking for").

The proof gives a line. THE TELLING says, for each move of the attacker in it, what the move did to the conditions of mate, all read by rule from the
board (`requirements.py`): whether it checks; which squares it took from the other king or gave it; what the other side can then move; how many of
the attacker's moves there would have ended the game drawn (the other side left with no move and no check on it); and how many other moves also mate
(the mate question asked of each, at the same fuse). Before the line: the other side's own ways to material and what blocks each (`ways.py`).

INTERFACE (written before the body).
  `tell(b, line) -> dict`   `b`: the attacker to move; `line`: a line that ends in mate. Returns `before` (the other side's ways, said) and `steps`:
        for each move of the attacker its `san`, the `reply`, `check`, `mate`, `replies` (the other side's legal moves after it), `closed` and `opened`
        (squares of the other king), `can_move` (the units of the other side that can then move), `moves` (how many the attacker had), `drawn_at_once`,
        `also_mate`, `fen` (the position before the move) and `said`, one sentence in English made by rule from those.
Who calls: `explain/puzzle.py`. It decides no move. The count `also_mate` needs the Rust reader (the kind by proof number).
"""
from __future__ import annotations

import chess

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import requirements as Q
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats import ways as W


def _listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _said(s: dict, other: str) -> str:
    if s["mate"]:
        return "mate: a check with no answer."
    parts = []
    if s["check"]:
        parts.append(f"check; {other} has {len(s['replies'])} answer{'s' if len(s['replies']) != 1 else ''} ({', '.join(s['replies'])})")
    else:
        parts.append(f"no check; {other} can then play only {_listed(s['replies'])}" if len(s["replies"]) <= 3 else f"no check; {other} then has {len(s['replies'])} moves")
    if s["closed"]:
        parts.append(f"it takes {_listed(s['closed'])} from the king")
    if s["opened"]:
        parts.append(f"it gives the king {_listed(s['opened'])}")
    if not s["check"]:
        parts.append(f"the units of {other} that can move: {_listed(s['can_move']) if s['can_move'] else 'none'}")
    if s["drawn_at_once"]:
        parts.append(f"{s['drawn_at_once']} of the {s['moves']} moves here would end the game drawn, {other} left with no move")
    parts.append("no other move here is proven to mate" if not s["also_mate"] else f"{s['also_mate']} other move{'s' if s['also_mate'] != 1 else ''} here also mate{'s' if s['also_mate'] == 1 else ''}")
    return "; ".join(parts) + "."


def tell(b: chess.Board, line: list) -> dict:
    b = b.copy(stack=False)
    attacker, other = b.turn, ("Black" if b.turn else "White")
    before = [W.said(w, b) for w in W.ways(b, not attacker)]
    steps = []
    for i in range(0, len(line), 2):
        m = line[i]
        s = {"fen": b.fen(), "san": b.san(m), "moves": b.legal_moves.count()}
        flights = set(Q.king_flights(b, not attacker))
        drawn, also = 0, 0
        for a in list(b.legal_moves):
            if a == m:
                continue
            b.push(a)
            if b.is_game_over() and not b.is_checkmate():
                drawn += 1
            elif b.is_checkmate() or R._rust().forced_mate(b.fen(), attacker, L.MATE_PROOF_POSITIONS, L.MATE_FIRST_NUMBERS, L.PROOF_OWN_MOVES)[0] == "proven":
                also += 1
            b.pop()
        b.push(m)
        after = set(Q.king_flights(b, not attacker))
        nm = Q.no_move(b, not attacker)
        s.update(check=b.is_check(), mate=b.is_checkmate(), replies=[b.san(r) for r in b.legal_moves], closed=sorted(flights - after),
                 opened=sorted(after - flights), drawn_at_once=drawn, also_mate=also,
                 can_move=(["the king"] if nm.king_squares else []) + [f"the pawn {p}" for p in nm.pawns] + [f"the {o}" for o in nm.others])
        s["reply"] = b.san(line[i + 1]) if i + 1 < len(line) else None
        s["said"] = _said(s, other)
        steps.append(s)
        if i + 1 < len(line):
            b.push(line[i + 1])
    return {"before": before, "steps": steps}
