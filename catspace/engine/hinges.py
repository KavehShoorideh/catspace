"""WHAT AN ANSWER HANGS ON IN THE POSITION: THE SAME QUESTION ASKED OF THE POSITIONS NEARBY (2026-12-25, stage AO; SYSTEM_SPEC 9,
'DERIVED FACTS', (52); Kaveh: "imagine different futures and see if those futures kind of modified slightly, precisely would they change
the result in a big way or not. And if not, then there's no point in searching there further").

THE KIND IN USE IS `branches` (stage AP; Kaveh 2026-12-25: "it shouldn't be like some arbitrary position. It should probably be like a
position if we had taken a different branch ... The knight could be ... on c3 or d2. Those are two different ways the game could go
... if a different move order had been taken, or like a piece had gone to a different square, not like just like some random change";
"we can assume we'll always be working with sequences of moves so that we know what the past is"). The positions compared are those
the GAME could have reached by ONE CHOICE MADE OTHERWISE, the same side to move:
    `their last`   the other side's last move played otherwise: every other legal move of theirs at that turn.
    `our last`     our own last move played otherwise, THEIR REPLY KEPT where it is still legal (where it is not, the position is left
                   out and counted in `left_out`: with another reply it would be two choices otherwise, not one).
They are made by playing legal moves from the past the caller gives (`past`: the position the moves are counted from and the moves; the
record of a reading holds it, `position.past`). With no past, or fewer moves than the kind needs, nothing is asked and that is said.
A choice otherwise at this position FORWARD (our other moves now, their other replies) is not here: it is THE CONTEST of an answer,
read off its own table (`by_questions.contest`). NOT BUILT: the same moves in another order (played back to this turn they give this
same position; the order matters for the positions on the way, which a reading from here does not hold).
THE KINDS BEFORE, kept behind the same door and not in use: `one_step`, `taken_off`, a single unit set elsewhere or taken off whatever
the game allows. WHY NOT: most such positions no game reaches (a pawn set back, a unit gone with nothing taking it), so an answer that
turns there says little; and they need no past, which is the one thing in their favour (a position given alone).

WHAT IT IS. An answer of the loop by questions is a number: what a threat has at stake, what it forces, what a move of ours leaves.
This piece changes the position by ONE UNIT (set one step off, or taken off: the door `Nearby` of `rust/threats_reader/src/foils.rs`,
through `cs_threats.nearby`; nothing here makes a position) and asks the same question there, by the same lambda search. Where the
number differs the answer TURNS, and the unit changed is a HINGE of the answer: something it rests on. An answer no change turns is
STABLE at this reach. The hinges are also the conditions a regression from a threat is to work on (not built).

THE CLAIMS that can be asked again (`CLAIMS`), each a number in pawns, `MATE` for mate:
    `stands`   the topic as raised: what its move has at stake (the lambda search without the replies); 0 where it names nothing.
    `holds`    what its move forces against every reply (with the replies).
    `answers`  after the move of ours that meets it at the least cost: what they obtain at once (a threat that must be met), or the
               most of that and what they then force (a threat of theirs were we to pass).
    `returns`  after that same move: what they then force within a move.
    `leaves`   after the topic's own move: what they obtain at once.
OF THE KINDS BY ONE UNIT, A CHANGE OF THE UNIT THAT MAKES THE MOVE ITSELF IS LEFT OUT: the claim is about that move, and with its unit
elsewhere it is another move. (Of the kind `branches` nothing is left out for that: that a threat is there only because of their last
move is what is asked.) A position where the move asked about is no longer legal turns the answer to `gone` and is counted.

    hinges(fen, topic, claim="stands", kinds=KINDS, past=None) -> {claim, value, asked, turned, gone, share, most, stable, by: [...], seconds}
        `turned`: the positions nearby where the number differs; `gone`: those of them where the move can no longer be played at all
        (a unit set in its way, a check that must be met first), the plainest kind of hinge; `stable`: none turned.
        `topic`: a topic as the record gives it (`Topic.plain()`: kind, move, known). `by`: the changes that turn it, the largest
        difference first, then the smallest change: {unit, to (None: taken off), ours, value, far}; of the kind `branches`:
        {changed (`their last`, `our last`), played, instead, ours, value}. `left_out`, `no_past`: see the kind `branches`.

WHAT IT IS NOT, said: every unit is changed, not only those the answer read, because the lambda trees keep no read set (the read set of
a proof was built for the search by proof number and is kept under the tag `archive/exp-proof-read-set`); so it costs one question a
nearby position, some tens of them. A changed position is IMAGINED: that the answer turns there says what it rests on, not that either
side can bring the change about. It reaches as far as the reading it repeats and no further. Two units changed at once: not asked.
PRIOR ART, as far as looked up: `docs/ANALYST_PLAN.md`, the note of stage AO.
Takes / gives: above. Who calls: `outcomes.py` (the labels of a bet), `tests/test_hinges.py`, a person:
    python -m catspace.engine.hinges "<fen>" --moves "e2e4 e7e5 ..." [--one-unit]     every topic of the first look after the moves,
                                                                                      its claim `stands`, one line each
"""
from __future__ import annotations

import sys
import time

import chess
import cs_threats

from catspace.engine import lambda_search as LS
from catspace.engine.by_questions import AGAINST_US, OURS, after_move

KINDS = ("branches",)                    # the kind in use (the head)
ONE_UNIT = ("one_step", "taken_off")     # the kinds before, kept (the head: why not)
CLAIMS = ("stands", "holds", "answers", "returns", "leaves")
GONE = "gone"


def value(fen: str, topic: dict, claim: str):
    """The claim's number at the position `fen` (the head); `GONE` where the move it is about is not legal there; None where the
    topic has no such claim (no move of ours met it, or the topic is not about one move)."""
    b = chess.Board(fen)
    move = topic.get("move")
    if claim in ("stands", "holds"):
        if move is None:
            return None
        white = b.turn if topic["kind"] in OURS else not b.turn
        rows = LS.threats(fen, white, replies=claim == "holds")["rows"]
        row = next((r for r in rows if r["move"] == move), None)
        if row is None:
            start = b.copy(stack=False)
            if topic["kind"] in AGAINST_US:
                start.push(chess.Move.null())
            return 0 if chess.Move.from_uci(move) in start.legal_moves else GONE
        return (row["forced"] or 0) if claim == "holds" else row["stake"]
    u = move if claim == "leaves" else (topic.get("known", {}).get("best") or [None])[0]
    if u is None:
        return None
    if chess.Move.from_uci(u) not in b.legal_moves:
        return GONE
    got = after_move(b, u, 0 if claim == "leaves" or (claim == "answers" and topic["kind"] == "must_meet") else 1)
    return got["lost"] if claim == "leaves" else got["forced"] if claim == "returns" else max(got["lost"], got.get("forced", 0))


def movers(topic: dict, claim: str) -> set:
    """The places of the units whose own move the claim is about (the head: a change of them is left out)."""
    ms = [topic.get("move")] + ((topic.get("known", {}).get("best") or [])[:1] if claim in ("answers", "returns") else [])
    return {m[:2] for m in ms if m}


def branches(past: dict) -> tuple:
    """THE KIND `branches` (the head): (the positions the game could have reached by one choice made otherwise, how many were left out
    because their reply was no longer legal). Each: {fen, changed, played, instead, ours}. `ours`: the choice was of the side to move."""
    start, moves = chess.Board(past["from"]), [chess.Move.from_uci(u) for u in past.get("moves", [])]
    out, left = [], 0
    if moves:
        b = start.copy(stack=False)
        for m in moves[:-1]:
            b.push(m)
        for alt in b.legal_moves:
            if alt != moves[-1]:
                x = b.copy(stack=False)
                x.push(alt)
                if not x.is_game_over():
                    out.append({"fen": x.fen(), "changed": "their last", "played": b.san(moves[-1]), "instead": b.san(alt), "ours": False})
    if len(moves) >= 2:
        b = start.copy(stack=False)
        for m in moves[:-2]:
            b.push(m)
        for alt in b.legal_moves:
            if alt != moves[-2]:
                x = b.copy(stack=False)
                x.push(alt)
                if moves[-1] not in x.legal_moves:
                    left += 1
                    continue
                x.push(moves[-1])
                if not x.is_game_over():
                    out.append({"fen": x.fen(), "changed": "our last", "played": b.san(moves[-2]), "instead": b.san(alt), "ours": True})
    return out, left


def hinges(fen: str, topic: dict, claim: str = "stands", kinds: tuple = KINDS, past: dict | None = None) -> dict:
    """What the claim hangs on in the position (the head)."""
    if claim not in CLAIMS:
        raise ValueError(f"no claim `{claim}`: {CLAIMS}")
    t0 = time.perf_counter()
    v0 = value(fen, topic, claim)
    out = {"claim": claim, "value": v0, "asked": 0, "turned": 0, "gone": 0, "share": None, "most": None, "stable": None, "by": [], "seconds": 0.0, "kinds": list(kinds), "left_out": 0, "no_past": False}
    if v0 is None or v0 == GONE:
        return out
    skip = movers(topic, claim)
    diff = lambda v: LS.MATE if v == GONE else abs(v - v0)
    for kind in kinds:
        if kind == "branches":
            if not past or not past.get("moves"):
                out["no_past"] = True
                continue
            if chess.Board(fen).board_fen() != _after(past):
                raise ValueError("the past does not lead to the position")
            near, out["left_out"] = branches(past)
            for n in near:
                v = value(n["fen"], topic, claim)
                out["asked"] += 1
                if v != v0:
                    out["by"].append({"changed": n["changed"], "played": n["played"], "instead": n["instead"], "ours": n["ours"], "value": v, "differs": diff(v)})
            continue
        for n in cs_threats.nearby(fen, kind):
            if n["unit"] in skip:
                continue
            v = value(n["fen"], topic, claim)
            out["asked"] += 1
            if v != v0:
                out["by"].append({"unit": n["unit"], "to": n["to"], "ours": n["ours"], "value": v, "far": n["far"], "differs": diff(v)})
    out["by"].sort(key=lambda r: (-r["differs"], r.get("to") is None, r.get("far", 0)))
    out["turned"] = len(out["by"])
    out["gone"] = sum(1 for r in out["by"] if r["value"] == GONE)
    if out["asked"]:
        out["share"] = round(out["turned"] / out["asked"], 4)
        out["most"] = max((r["differs"] for r in out["by"]), default=0)
        out["stable"] = out["turned"] == 0
    out["seconds"] = round(time.perf_counter() - t0, 6)
    return out


def _after(past: dict) -> str:
    b = chess.Board(past["from"])
    for u in past["moves"]:
        b.push(chess.Move.from_uci(u))
    return b.board_fen()


def said(fen: str, h: dict) -> str:
    """One answer's hinges as a line a person reads."""
    if h["value"] is None or not h["asked"]:
        return f"{h['claim']}: nothing to ask again" + (" (no past was given)" if h.get("no_past") else "")
    b = chess.Board(fen)
    name = lambda r: f"{r['changed']} {r['instead']} for {r['played']} ({r['value']})" if "changed" in r else (f"{'our' if r['ours'] else 'their'} {chess.piece_name(b.piece_at(chess.parse_square(r['unit'])).piece_type)} on {r['unit']} "
                      + ("gone" if r["to"] is None else f"on {r['to']}") + f" ({r['value']})")
    return (f"{h['claim']} = {h['value']}: {h['turned']} of {h['asked']} positions nearby turn it" + (f", the most by {h['most']}: " + "; ".join(name(r) for r in h["by"][:4]) if h["by"] else ": stable")
            + f" [{h['seconds'] * 1000:.1f} ms]")


def main(argv: list[str]) -> int:
    kinds, moves = KINDS, []
    if "--one-unit" in argv:
        kinds, argv = ONE_UNIT, [a for a in argv if a != "--one-unit"]
    if "--moves" in argv:
        i = argv.index("--moves")
        moves, argv = argv[i + 1].split(), argv[:i] + argv[i + 2:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    root = chess.Board(chess.STARTING_FEN if argv[0] == "start" else argv[0])
    past = {"from": root.fen(), "moves": moves}
    for u in moves:
        root.push(chess.Move.from_uci(u))
    fen = root.fen()
    look = LS.look(fen)
    for key, kind in (("must_meet", "must_meet"), ("they_threaten", "they_threaten"), ("can_take", "can_take"), ("can_threaten", "we_threaten")):
        for r in look[key]:
            print(f"OBS {kind} {r['san']} ({r['what']}): " + said(fen, hinges(fen, {"kind": kind, "move": r["move"]}, "stands", kinds, past)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
