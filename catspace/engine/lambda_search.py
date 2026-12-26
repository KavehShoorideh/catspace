"""THE LAMBDA SEARCH, STANDING ALONE: THE THREATS OF A POSITION BY ORDER (2026-12-25, stage AK; SYSTEM_SPEC 9, 'DERIVED FACTS', (48); Kaveh:
"a clean interface to the lambda search. So lambda search should be able to be standalone").

    from catspace.engine import lambda_search
    look = lambda_search.look(fen)                       # both sides, orders 0 and 1, the least depth: the first step of a reading
    rows = lambda_search.threats(fen, white=False)       # one side as the attacker

    python -m catspace.engine.lambda_search "<fen>" [--order 0|1] [--moves 2] [--json]

What it is: the published method (Thomsen, "Lambda-search in game trees", 2000; SYSTEM_SPEC 9, "THE THREAT BY ORDER"), asked for EVERY
threat and nothing else; the search is `rust/threats_reader/src/lambda.rs` (`cs_threats.lambda_threats`), whose head says exactly what a
row is. In short, a row is a first move of the attacker:
  order 0   it obtains the goal itself: mate, or material by the exchange on its place;
  order 1   it obtains nothing itself and, the other side passing, a move of order 0 follows. `stake`: the most that then follows;
            `forced`: the most that follows against every reply (0: some reply meets it); `answers`: the replies that meet it.
A stake is in pawns by the standard worths; `MATE` for mate.
HOW FAR, in the attacker's OWN MOVES (Kaveh 2026-12-25: "depth 2 is probably the most we want to go for this"): `moves` 1 is order 0 (one
move that obtains the goal); `moves` 2, the default and the least for order 1, is the threat and the move that carries it out, with every
reply between them read (the method counts this as 3 plies: the Rust takes plies, 2 * moves - 1). More own moves follow the line of
threats on and are not the first look. ORDER IS NOT DEPTH: the order says how much room the other side has, `moves` how long the line runs.
`threats(fen, white, order, moves)` takes a position and the attacker; where the attacker is not to move the side to move is PASSED, so
the rows are WHAT STANDS AGAINST IT WERE IT TO PASS (`passed`); a side in check has no pass (`no_pass`, no rows).
`look(fen, order, moves)` asks both sides and gives the four lists a reading begins with, each heaviest first:
  `must_meet`   the other side's order 0 were we to pass: what is lost at once unless it is met;
  `can_take`    our order 0: what we obtain at once;
  `can_threaten` our order 1; `they_threaten` the other side's order 1 were we to pass.
Takes: FEN. Gives: dicts of plain values, moves in the board's writing with the game's beside. Who calls: the loop by questions
(`interface.py`, the slot `threats`), a person, `tests/test_lambda_search.py`. It decides no move and calls no search by proof number.
"""
from __future__ import annotations

import json
import sys
import time

import chess
import cs_threats

MATE = cs_threats.MATE
MOVES = 2   # the attacker's own moves a threat of order 1 is read to: the least there is for order 1, and the most asked at first (the head)


def threats(fen: str, white: bool, order: int = 1, moves: int = MOVES) -> dict:
    """Every threat of the side `white` as the attacker (the head). The rows heaviest first."""
    if moves < 1 or (order == 1 and moves < 2):
        raise ValueError("order 0 is one own move; a threat of order 1 needs two")
    t = cs_threats.lambda_threats(fen, white, order=order, depth=2 * moves - 1 if order else 3)
    b = chess.Board(fen)
    if t["passed"]:
        b.push(chess.Move.null())
    for r in t["rows"]:
        r["san"] = b.san(chess.Move.from_uci(r["move"]))
        r["what"] = "mate" if max(r["stake"], r["forced"]) >= MATE else f"{r['stake']} at stake"
    return {"attacker": "white" if white else "black", "order": order, "moves": moves, **t}


def look(fen: str, order: int = 1, moves: int = MOVES) -> dict:
    """THE FIRST STEP OF A READING (the head): both sides, the four lists, and the seconds it took."""
    t0 = time.perf_counter()
    us = chess.Board(fen).turn
    ours, theirs = threats(fen, us, order, moves), threats(fen, not us, order, moves)
    pick = lambda t, n: [r for r in t["rows"] if r["order"] == n]
    return {"fen": fen, "side": "white" if us else "black", "order": order, "moves": moves, "in_check": theirs["no_pass"],
            "must_meet": pick(theirs, 0), "can_take": pick(ours, 0), "can_threaten": pick(ours, 1), "they_threaten": pick(theirs, 1),
            "made": ours["made"] + theirs["made"], "fused": ours["fused"] or theirs["fused"], "seconds": time.perf_counter() - t0}


def said(r: dict) -> str:
    won = "mate" if r["forced"] >= MATE else r["forced"]
    met = "" if r["order"] == 0 else f", {won} of it against every reply" if r["forced"] else f", met by {len(r['answers'])} replies"
    return f"{r['san']} ({'mate' if max(r['stake'], r['forced']) >= MATE else r['stake']}{', check' if r['check'] else ''}{met})"


def main(argv: list[str]) -> int:
    order, moves, as_json, rest = 1, MOVES, False, []
    while argv:
        if argv[0] == "--json":
            as_json, argv = True, argv[1:]
        elif argv[0] == "--order":
            order, argv = int(argv[1]), argv[2:]
        elif argv[0] == "--moves":
            moves, argv = int(argv[1]), argv[2:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    if len(rest) != 1:
        print(__doc__)
        return 2
    got = look(chess.STARTING_FEN if rest[0] == "start" else rest[0], order, 1 if order == 0 else moves)
    if as_json:
        print(json.dumps(got))
        return 0
    print(f"{got['side']} to move{', in check (no pass: what stands against it is the check)' if got['in_check'] else ''}; orders 0 to {order}, {got['moves']} own moves; {got['seconds'] * 1000:.2f} ms, {got['made']} positions")
    for key, words in (("must_meet", "must be met, or it is lost at once"), ("can_take", "we obtain at once"), ("can_threaten", "we threaten"), ("they_threaten", "they threaten, were we to pass")):
        print(f"   {words}: " + ("; ".join(said(r) for r in got[key]) or "nothing"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
