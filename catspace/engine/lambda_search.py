"""THE LAMBDA SEARCH, STANDING ALONE: THE THREATS OF A POSITION BY ORDER (2026-12-25, stage AK; SYSTEM_SPEC 9, 'DERIVED FACTS', (48); Kaveh:
"a clean interface to the lambda search. So lambda search should be able to be standalone").

    from catspace.engine import lambda_search
    look = lambda_search.look(fen)                       # both sides, orders 0 and 1, the least depth: the first step of a reading
    rows = lambda_search.threats(fen, white=False)       # one side as the attacker

    python -m catspace.engine.lambda_search "<fen>" [--order 0|1] [--moves 2] [--replies] [--json]

What it is: the published method (Thomsen, "Lambda-search in game trees", 2000; SYSTEM_SPEC 9, "THE THREAT BY ORDER"), asked for EVERY
threat and nothing else; the search is `rust/threats_reader/src/lambda.rs` (`cs_threats.lambda_threats`), whose head says exactly what a
row is. In short, a row is a first move of the attacker:
  order 0   it obtains the goal itself: mate, or material by the exchange on its place;
  order 1   it obtains nothing itself and, the other side passing, a move of order 0 follows: it POKES AT something. `stake`: the most
            that then follows; `then`: the move that would carry it out, and `target` the place it lands on. A check is a row too
            (`check`), with nothing at stake said: the checked side has no pass, so what a check wins is known only from the replies.
THE REPLIES ARE NOT READ BY THE LOOK (Kaveh 2026-12-25: "Why does the Lambda search have the responses? ... the Lambda search just should
identify the most immediate threats. Like ... what can capture what"; "what can go where and poke at what ... what can go where and give
a check ... a pawn can be pushed and attack my knight"). With `replies=True`, the kind before, kept and asked by a topic that was given
energy: `forced`, the most that follows against every reply (0: some reply meets it), and `answers`, the replies that meet it; a check
is then a row only by what it forces. Without them `forced` is None: not read.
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
MADE = [0]   # THE COUNT of positions made by every search asked since the process began: read before and after a decision by who measures it (`uci.py`); it enters no decision
# THE POSITIONS A READING MAY STILL MAKE (2026-12-27, roadmap R19; SYSTEM_SPEC 9, (68)). `LEFT[0]` None: no limit, each search has
# the fuse of the Rust (`limits.rs`). A number: every search is given what is left as its fuse and what it made is taken off; a
# search the fuse stopped sets `FUSED[0]`, and its rows are what it had found by then. Set and cleared by the reading that owns the
# limit (`Questions.read`); one reading at a time owns it. `RATE`: positions a second a reading is trusted to make, by which a limit
# of time becomes a number of positions. INVENTED and low on purpose: the search alone made about a million a second in one
# process on the day; a decision also words its rows, and a match runs a process a core.
LEFT, FUSED, RATE = [None], [False], 300_000
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}   # the standard worths, in pawns, as the reader's stakes are counted


def taken(board: chess.Board, move: chess.Move) -> int:
    """WHAT THE MOVE ITSELF TAKES OFF THE BOARD, in pawns by the standard worths: the unit taken (a pawn taken in passing counts), and
    for a promotion the new unit less the pawn. Nothing of what follows the move is in it. Who calls: `by_questions.Taken`."""
    v = 1 if board.is_en_passant(move) else WORTH.get(board.piece_type_at(move.to_square), 0) if board.is_capture(move) else 0
    return v + (WORTH[move.promotion] - 1 if move.promotion else 0)


def exchange(board: chess.Board, move: chess.Move) -> int:
    """WHAT THE EXCHANGE ON ITS PLACE LEAVES THE MOVER of a taking or a promotion (`cs_threats.exchange_gain`, never below nothing):
    the unit taken and every taking back on that place, and nothing of what happens elsewhere. Who calls: `by_questions.after_move`."""
    return max(0, cs_threats.exchange_gain(board.fen(), move.uci()))


MOVES = 2   # the attacker's own moves a threat of order 1 is read to: the least there is for order 1, and the most asked at first (the head)


def threats(fen: str, white: bool, order: int = 1, moves: int = MOVES, replies: bool = False) -> dict:
    """Every threat of the side `white` as the attacker (the head). The rows heaviest first."""
    if moves < 1 or (order == 1 and moves < 2):
        raise ValueError("order 0 is one own move; a threat of order 1 needs two")
    if LEFT[0] is None:
        t = cs_threats.lambda_threats(fen, white, order=order, depth=2 * moves - 1 if order else 3, replies=replies)
    else:
        t = cs_threats.lambda_threats(fen, white, order=order, depth=2 * moves - 1 if order else 3, replies=replies, fuse=max(1, int(LEFT[0])))
        LEFT[0] -= t["made"]
        FUSED[0] = FUSED[0] or bool(t["fused"])
    MADE[0] += t["made"]
    b = chess.Board(fen)
    if t["passed"]:
        b.push(chess.Move.null())
    for r in t["rows"]:
        m = chess.Move.from_uci(r["move"])
        r["san"] = b.san(m)
        r["what"] = "a check" if r["check"] and not replies else "mate" if max(r["stake"], r["forced"] or 0) >= MATE else f"{r['stake']} at stake"
        r["then"] = r["line"][1] if r["order"] == 1 and not replies and len(r["line"]) > 1 else None
        r["target"] = chess.square_name(m.to_square) if r["order"] == 0 else r["then"][2:4] if r["then"] else None
        if r["then"]:
            x = b.copy(stack=False)
            x.push(m)
            x.push(chess.Move.null())
            r["then_san"] = x.san(chess.Move.from_uci(r["then"]))
    # A NEW THREAT: a move of order 1 after which only what stood already still stands (the same place, no more at stake) names nothing
    # new; it is kept in the rows, marked, and left out of the look's lists
    stands: dict = {}
    for r in t["rows"]:
        if r["order"] == 0:   # the MOST that stands on a place: two moves may take there (a queen that mates, a bishop that wins a pawn)
            stands[r["target"]] = max(stands.get(r["target"], 0), r["stake"])
    for r in t["rows"]:
        r["new"] = not (r["order"] == 1 and r["target"] in stands and stands[r["target"]] >= r["stake"])
    return {"attacker": "white" if white else "black", "order": order, "moves": moves, "replies": replies, **t}


def look(fen: str, order: int = 1, moves: int = MOVES, replies: bool = False) -> dict:
    """THE FIRST STEP OF A READING (the head): both sides, the lists, and the seconds it took. Without the replies a check is in a list
    of its own (`can_check`, `they_check`): it is named, and what it wins is not read."""
    t0 = time.perf_counter()
    us = chess.Board(fen).turn
    ours, theirs = threats(fen, us, order, moves, replies), threats(fen, not us, order, moves, replies)
    named = lambda r: r["check"] and not replies
    pick = lambda t, n: [r for r in t["rows"] if r["order"] == n and not named(r) and r["new"]]
    return {"fen": fen, "side": "white" if us else "black", "order": order, "moves": moves, "replies": replies, "in_check": theirs["no_pass"],
            "must_meet": pick(theirs, 0), "can_take": pick(ours, 0), "can_threaten": pick(ours, 1), "they_threaten": pick(theirs, 1),
            "can_check": [r for r in ours["rows"] if named(r)], "they_check": [r for r in theirs["rows"] if named(r)],
            "made": ours["made"] + theirs["made"], "fused": ours["fused"] or theirs["fused"], "seconds": time.perf_counter() - t0}


def said(r: dict) -> str:
    if r["forced"] is None:   # the look without the replies: the move and what it pokes at
        if r["check"]:
            return f"{r['san']} (a check)"
        return f"{r['san']} ({'mate' if r['stake'] >= MATE else r['stake']}" + (f", then {r['then_san']}" if r.get("then") else "") + ")"
    won = "mate" if r["forced"] >= MATE else r["forced"]
    met = "" if r["order"] == 0 else f", {won} of it against every reply" if r["forced"] else f", met by {len(r['answers'])} replies"
    return f"{r['san']} ({'mate' if max(r['stake'], r['forced']) >= MATE else r['stake']}{', check' if r['check'] else ''}{met})"


def main(argv: list[str]) -> int:
    order, moves, as_json, replies, rest = 1, MOVES, False, False, []
    while argv:
        if argv[0] == "--json":
            as_json, argv = True, argv[1:]
        elif argv[0] == "--replies":
            replies, argv = True, argv[1:]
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
    got = look(chess.STARTING_FEN if rest[0] == "start" else rest[0], order, 1 if order == 0 else moves, replies)
    if as_json:
        print(json.dumps(got))
        return 0
    print(f"{got['side']} to move{', in check (no pass: what stands against it is the check)' if got['in_check'] else ''}; orders 0 to {order}, {got['moves']} own moves; {got['seconds'] * 1000:.2f} ms, {got['made']} positions")
    for key, words in (("must_meet", "must be met, or it is lost at once"), ("can_take", "we obtain at once"), ("can_threaten", "we threaten"), ("can_check", "we can check"),
                       ("they_threaten", "they threaten, were we to pass"), ("they_check", "they can check, were we to pass")):
        print(f"   {words}: " + ("; ".join(said(r) for r in got[key]) or "nothing"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
