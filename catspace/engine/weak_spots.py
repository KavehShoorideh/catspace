"""THE WEAK SPOTS OF A POSITION: EVERY THREAT OF A SIDE BY ITS ORDER, THE OTHER SIDE ONLY PASSING (2026-12-31; SYSTEM_SPEC 9,
'DERIVED FACTS', (82); Kaveh: "if I passed like 3 times, they would hop, and hit ... the place that I am weakest, because that's the
place where they would get the most based on the static exchange evaluation. So these should immediately identify my weak parts";
"for now, let's see if we can list out all the threats ... and then we can see if we can find in plans what we need").

    from catspace.engine import weak_spots
    spots = weak_spots.read(fen, white=True)        # what white can hit: the weak spots of black
    both = weak_spots.look(fen)                     # both sides, and the seconds it took

    asked = weak_spots.answers(fen, white=True)     # the same rows, each asked whether it can be met and by when

    python -m catspace.engine.weak_spots "<fen>" [--order 3] [--meet] [--json]

What it is: a LIST, and nothing more. The order of a threat is how many times the other side must pass for it to land (Thomsen,
"Lambda-search in game trees", 2000; SYSTEM_SPEC 9, "THE THREAT BY ORDER"): order 0 wins by the move itself, order 1 wins next move
were the other side to pass, order n after n passes, so in n + 1 own moves of the attacker. ONE RULE FOR EVERY ORDER: the attacker
is given n FREE MOVES one after another, the other side passing each time, and then the lambda search is asked its rows of order 0
(`cs_threats.lambda_threats`, order 0: mate, or material by the exchange on the place), which is not written again. So order 0 is
the reader's own list, and an order above it is THE METHOD WITH ONE HALF LEFT OUT: no reply is read at any order, so NOTHING HERE IS
A THREAT THAT STANDS. A row says a place can be reached and what the exchange on it would win, were nothing done about it. Whether
it can be met (and by when, and at what cost) is the question asked of a row afterwards (`meet`, below).
NOT THE READER'S ORDER 1 (the first writing used it where the free moves end, and its review found why not): a row of the reader's
order 1 names ONE place a first move, counts what that first move took into the stake, and is not given for a first move that
itself wins; so places were missing and a stake was not the exchange on the place.

A ROW is a place and an order:
  `target`   the place the last move lands on; `unit` the unit standing there when it lands (the pawn taken, for a taking in
             passing; None: an empty place, as where a mate or a pawn made a queen lands); `mate` the stake is mate;
  `order`    the passes it needs; `stake` the most obtained there at that order: the reader's order 0 of the last move, in pawns by
             the standard worths (the exchange on the place, so a queen at most, or mate). What a free move itself took is NOT counted;
  `line`     the attacker's own moves, the free ones first, the hit last; `quiet`: no free move of the line takes anything. A line
             that is not quiet passes through a taking the other side would answer, and is the first to doubt. Of two lines to one
             place for the same stake at the same order the quiet one is kept.
One row a place and an order: the heaviest stake. A row is LEFT OUT where the same place has as much at stake at a lower order (a
move wasted and then the same threat names nothing new).

WHAT THE PASSING HIDES, said so that no reader takes a row for more than it is: the other side may take the unit on its way; the
target may step away; a line whose free move gives check is not read at all (the checked side has no pass; what a check forces is
the loop's own question). A weak spot in the eyes of a player that loses no material at any order read (a hole, a pawn that has
left its king) is not in the list: the goals are material and mate only.

ORDER BY ORDER: the walk finishes an order before it begins the next, each position once whatever the order of the moves that reach
it (`walked`; the reader is asked once a position, `made` the positions it made). `POSITIONS` is the most walked for one side;
where it is met, or the reader's own fuse is, `fused` is said and `done` is the highest order that was read whole (-1: none): the
rows of the orders up to `done` are all there are, those above it are what was found by then. The reader's count `LS.MADE` is
added to; a caller's limit `LS.LEFT` is not spent.

THE QUESTION ASKED OF A ROW: CAN IT BE MET, AND BY WHEN (`meet`, `answers`; Kaveh: "the question is now, can I defend my weak parts?
And then if the answer is yes, then there's no threat. If the answer is no, then there is a threat"). The attacker plays the row's
line; the other side has a MOMENT before each move of it that follows a move of the line, and one at the start where it is the
side to move: n moments for a row of order n of the side to move, n + 1 for a row against it. A reply at a moment
MEETS the row when, after it, the attacker's list read again to the orders it has left holds no mate, nothing on that place worth
the stake (the unit asked where it stands, had it stepped away), and nothing taken at once worth the stake; what the reply itself
gained by taking (or by making a queen) is set against what still lands, so taking the unit that came is a way to meet it. The moments are asked THE LAST FIRST, and
the answer is one of `ANSWERS`:
  `met when it lands`   a reply at the last moment meets it: nothing need be done about it before; NO THREAT YET;
  `must be met early`   only a reply at an earlier moment meets it (`latest`): a move must be spent on it by then; IT TIES DOWN;
  `not met`             no reply at any moment of its line meets it: A THREAT, of that order;
  `lands now`           an order 0 row of the side to move: there is no moment; it is what that side can take.
`by`: the replies that meet it at the latest moment. WHAT THE ANSWER DOES NOT SAY, each a half of the method still left out: the
attacker keeps to the row's ONE line up to the moment asked (after the reply every line it has is read, before it only this one);
a reply is one move (two replies that together meet it are not tried); two rows that are each met when they land may not both be;
a reply that meets it is not asked what else it gives up beyond what is taken at once. `ASK` is the highest order asked by default.

Who calls: `python -m catspace.engine.weak_spots`, `tests/test_weak_spots.py`. It decides no move and nothing in the loop reads it.
"""
from __future__ import annotations

import json
import sys
import time

import chess
import cs_threats

from catspace.engine import lambda_search as LS

ORDER = 3            # the highest order asked where none is named: four own moves of the attacker. INVENTED: the cost was profiled at 2, 3 and 4 (the roadmap, R25)
ASK = 2              # the highest order whose rows are asked whether they can be met, where none is named. INVENTED: the order at which the listing itself is a tenth of a second a position (the roadmap, R25); the asking was measured at 2 and 3
POSITIONS = 50_000   # the most positions walked for one side before the list is cut and says so. INVENTED: above what order 4 walked on the positions profiled


def _key(b: chess.Board) -> tuple:
    return (b.board_fen(), b.turn, b.castling_rights)


def read(fen: str, white: bool, order: int = ORDER, positions: int = POSITIONS) -> dict:
    """Every place the side `white` can hit within `order` passes of the other side (the head). The rows heaviest first."""
    if order < 0:
        raise ValueError("an order is 0 or more")
    t0 = time.perf_counter()
    root = chess.Board(fen)
    out = {"attacker": "white" if white else "black", "order": order, "no_pass": False, "rows": [], "walked": 0, "made": 0, "fused": False, "done": -1}
    if root.turn != white:
        if root.is_check():
            return {**out, "no_pass": True, "seconds": time.perf_counter() - t0}
        root.push(chess.Move.null())
    best: dict = {}   # (target, order) -> row

    level, seen = [(root, [], True)], {_key(root)}   # the positions after j free moves: the board (the attacker to move), the free moves, none of them a taking
    for j in range(order + 1):
        nxt, whole = [], not out["fused"]   # this order's positions are all here unless the walk was cut before it
        for b, free, quiet in level:
            out["walked"] += 1
            t = cs_threats.lambda_threats(b.fen(), white, order=0, depth=3, replies=False)
            out["made"] += t["made"]
            if t["fused"]:
                out["fused"], whole = True, False
            for r in t["rows"]:
                if r["order"] != 0 or r["stake"] <= 0:
                    continue
                m = chess.Move.from_uci(r["move"])
                target = chess.square_name(m.to_square)
                old = best.get((target, j))
                if old is None or r["stake"] > old["stake"] or (r["stake"] == old["stake"] and quiet and not old["quiet"]):
                    p = b.piece_at(m.to_square)
                    unit = p.symbol() if p is not None else ("p" if white else "P") if b.is_en_passant(m) else None
                    best[(target, j)] = {"target": target, "order": j, "stake": r["stake"], "line": free + [r["move"]], "quiet": quiet,
                                         "unit": unit, "mate": r["stake"] >= LS.MATE}
            if j >= order or out["fused"]:
                continue
            for m in b.legal_moves:
                c = b.copy(stack=False)
                took = b.is_capture(m)
                c.push(m)
                if c.is_check() or c.is_game_over():   # no pass after a check; a game ended is a row of the reader already
                    continue
                c.push(chess.Move.null())
                k = _key(c)
                if k in seen:
                    continue
                if len(seen) >= positions:
                    out["fused"] = True
                    break
                seen.add(k)
                nxt.append((c, free + [m.uci()], quiet and not took))
        if whole:
            out["done"] = j
        level = nxt
    rows = []
    for (target, n), r in best.items():
        if any(best[(target, k)]["stake"] >= r["stake"] for k in range(n) if (target, k) in best):
            continue   # the same place, as much at stake, at a lower order: nothing new
        rows.append(r)
    rows.sort(key=lambda r: (-r["stake"], r["order"], r["target"]))
    LS.MADE[0] += out["made"]
    return {**out, "rows": rows, "seconds": time.perf_counter() - t0}


def look(fen: str, order: int = ORDER, positions: int = POSITIONS) -> dict:
    """Both sides: `ours` what the side to move can hit, `theirs` what the other side can hit were we to pass (our weak spots)."""
    us = chess.Board(fen).turn
    ours, theirs = read(fen, us, order, positions), read(fen, not us, order, positions)
    return {"fen": fen, "side": "white" if us else "black", "order": order, "in_check": theirs["no_pass"], "ours": ours, "theirs": theirs,
            "made": ours["made"] + theirs["made"], "walked": ours["walked"] + theirs["walked"], "fused": ours["fused"] or theirs["fused"],
            "seconds": ours["seconds"] + theirs["seconds"]}


def _stands(b: chess.Board, d: chess.Move, place: int) -> int:
    """Where the unit on `place` stands after the move `d`: its landing place where it is the unit moved, the rook's where the move castles with it."""
    if d.from_square == place:
        return d.to_square
    if b.is_castling(d):
        short = chess.square_file(d.to_square) > chess.square_file(d.from_square)
        rank = chess.square_rank(d.from_square)
        rook = next((q for q in b.pieces(chess.ROOK, b.turn) if chess.square_rank(q) == rank and b.castling_rights & chess.BB_SQUARES[q]
                     and (chess.square_file(q) > chess.square_file(d.from_square)) == short), None)
        if rook == place:
            return chess.square(5 if short else 3, rank)
    return place


ANSWERS = ("met when it lands", "must be met early", "not met", "lands now")


def _asked(cache: dict, b: chess.Board, white: bool, order: int, positions: int) -> dict:
    """The attacker's list at a position, read once a position: a list read to a higher order holds every lower one."""
    k = (_key(b), b.ep_square)
    if k not in cache or cache[k]["order"] < order:
        cache[k] = read(b.fen(), white, order, positions)
    return cache[k]


def meet(fen: str, white: bool, row: dict, positions: int = POSITIONS, cache: dict | None = None) -> dict:
    """CAN THE ROW BE MET, AND BY WHEN (the head, "THE QUESTION ASKED OF A ROW"). `white` is the attacker whose row it is."""
    cache = {} if cache is None else cache
    n, stake, mate, target = row["order"], row["stake"], row["mate"], chess.parse_square(row["target"])
    b, moments = chess.Board(fen), {}
    if b.turn != white:
        moments[0] = b.copy(stack=False)     # the other side is to move before the first free move
        b.push(chess.Move.null())
    for i, u in enumerate(row["line"][:-1], 1):
        b.push_uci(u)
        moments[i] = b.copy(stack=False)     # after the i-th free move: its move
        b.push(chess.Move.null())
    out = {**row, "moments": sorted(moments), "latest": None, "by": [], "fused": False}
    for i in sorted(moments, reverse=True):
        at, by = moments[i], []
        for d in at.legal_moves:
            c = at.copy(stack=False)
            c.push(d)
            if c.is_game_over():
                by.append(d.uci())           # the game is ended by the reply: nothing lands
                continue
            place = chess.square_name(_stands(at, d, target) if not mate else target)   # the unit stepped away: it is asked where it stands now
            got = _asked(cache, c, white, n - i, positions)
            out["fused"] = out["fused"] or got["fused"]
            took = LS.taken(at, d)         # what the reply itself gains by taking or by making a queen is set against what still lands: taking the unit that came is a way to meet it
            still = any(r["order"] <= n - i and (r["mate"] or (not mate and r["stake"] - took >= stake and (r["target"] == place or r["order"] == 0)))
                        for r in got["rows"])
            if not still:
                by.append(d.uci())
        if by:
            out["latest"], out["by"] = i, by
            break
    out["answer"] = "lands now" if not moments else "not met" if out["latest"] is None else "met when it lands" if out["latest"] == n else "must be met early"
    return out


def answers(fen: str, white: bool, order: int = ASK, positions: int = POSITIONS) -> dict:
    """The list of the side `white` as the attacker, every row asked whether it can be met (`meet`), and the seconds both took."""
    t0, cache = time.perf_counter(), {}
    got = read(fen, white, order, positions)
    rows = [meet(fen, white, r, positions, cache) for r in got["rows"]]
    return {**got, "rows": rows, "fused": got["fused"] or any(r["fused"] for r in rows), "seconds": time.perf_counter() - t0}


def said(r: dict) -> str:
    """One row asked, in a line."""
    what = "mate" if r["mate"] else f"{r['stake']}"
    how = {"lands now": "it is the attacker's move: it lands now",
           "not met": "no move at any moment of its line meets it",
           "met when it lands": f"can wait until the last moment; then {len(r['by'])} moves meet it ({' '.join(r['by'][:4])}{' ...' if len(r['by']) > 4 else ''})",
           "must be met early": f"must be met at moment {r['latest']}, with {r['order'] - (r['latest'] or 0) + 1} moves of its line still to come; {len(r['by'])} moves meet it ({' '.join(r['by'][:4])}{' ...' if len(r['by']) > 4 else ''})"}[r["answer"]]
    return f"  {r['target']} {r['unit'] or '-'} order {r['order']} {what}{'' if r['quiet'] else '*'} [{' '.join(r['line'])}]: {r['answer'].upper()}; {how}"


def table(got: dict) -> list[str]:
    """One side's rows as a table: a place a line, an order a column; a cell is the stake and the line (a star: the line is not quiet)."""
    if got["no_pass"]:
        return [f"{got['attacker']}: the other side is in check and has no pass; nothing is read"]
    places: dict = {}
    for r in got["rows"]:
        places.setdefault(r["target"], {})[r["order"]] = r
    out = [f"what {got['attacker']} can hit, the other side passing; orders 0 to {got['order']}; {got['walked']} positions walked, {got['made']} made by the reader, "
           f"{got['seconds']:.3f} s{'; CUT at the limit: whole to order ' + str(got['done']) if got['fused'] else ''}"]
    for target, by in sorted(places.items(), key=lambda kv: (-max(r["stake"] for r in kv[1].values()), kv[0])):
        unit = next(iter(by.values()))["unit"] or "-"
        cells = []
        for n in range(got["order"] + 1):
            r = by.get(n)
            cells.append(f"{n}: -" if r is None else f"{n}: {'mate' if r['mate'] else r['stake']}{'' if r['quiet'] else '*'} [{' '.join(r['line'])}]")
        out.append(f"  {target} {unit} | " + " | ".join(cells))
    return out


def main(argv: list[str]) -> int:
    order, as_json, asked, rest = None, False, False, []
    while argv:
        if argv[0] == "--order":
            order, argv = int(argv[1]), argv[2:]
        elif argv[0] == "--meet":
            asked, argv = True, argv[1:]
        elif argv[0] == "--json":
            as_json, argv = True, argv[1:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    if len(rest) != 1:
        print(__doc__)
        return 2
    fen = chess.STARTING_FEN if rest[0] == "start" else rest[0]
    if asked:
        us = chess.Board(fen).turn
        sides = [answers(fen, w, ASK if order is None else order) for w in (us, not us)]
        if as_json:
            print(json.dumps(sides))
            return 0
        print(fen)
        for g in sides:
            print(f"what {g['attacker']} can hit, each row asked whether it can be met; orders 0 to {g['order']}; {g['seconds']:.3f} s{'; CUT at a limit' if g['fused'] else ''}")
            print("\n".join(said(r) for r in g["rows"]) or "  nothing")
        return 0
    got = look(fen, ORDER if order is None else order)
    if as_json:
        print(json.dumps(got))
        return 0
    print(f"{got['fen']}\n{got['side']} to move")
    for side in ("ours", "theirs"):
        print("\n".join(table(got[side])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
