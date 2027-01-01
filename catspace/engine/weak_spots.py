"""THE WEAK SPOTS OF A POSITION: EVERY THREAT OF A SIDE BY ITS ORDER, THE OTHER SIDE ONLY PASSING (2026-12-31; SYSTEM_SPEC 9,
'DERIVED FACTS', (82); Kaveh: "if I passed like 3 times, they would hop, and hit ... the place that I am weakest, because that's the
place where they would get the most based on the static exchange evaluation. So these should immediately identify my weak parts";
"for now, let's see if we can list out all the threats ... and then we can see if we can find in plans what we need").

    from catspace.engine import weak_spots
    spots = weak_spots.read(fen, white=True)        # what white can hit: the weak spots of black
    both = weak_spots.look(fen)                     # both sides, and the seconds it took

    asked = weak_spots.answers(fen, white=True)     # the same rows, each asked whether it can be met and by when
    joint = weak_spots.groups(fen, white=True)      # the rows that land together asked together: the double threat

    python -m catspace.engine.weak_spots "<fen>" [--order 3] [--meet | --groups] [--json]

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
             the standard worths, or mate. It is the reader's (`reader::stake_of`): the exchange on the place (a pawn made a queen by
             the taking counted), LESS what the other side then takes at once on another place, so a hit the other side out-takes
             elsewhere is no row. What a free move itself took is NOT counted;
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
a reply is one move (two replies that together meet it are not tried); two rows that are each met when they land may not both be
(that is the group's question, below);
a reply that meets it is not asked what else it gives up beyond what is taken at once. `ASK` is the highest order asked by default.
A REPLY THAT GIVES CHECK (2027-01-01; found by the plainest fork, which the first writing called met by a check): the attacker in
check takes nothing at once, so the list read after such a reply is empty and says nothing. It is followed instead: it meets the
row where, after every way out of the check, the other side again has a reply that does; the same for a group, by the loss, what
the way out took and what is taken back carried signed (a check that offers a guarded trade is a trade, not a unit lost). It is
followed only where no reply that does not give check is enough, so `by` names the checks only where they are the whole defence;
`CHECKS` such in a row, beyond it `fused`.

THE ROWS THAT LAND TOGETHER, ASKED TOGETHER: THE DOUBLE THREAT (`groups`; 2027-01-01; Kaveh: "we have to group the threats by the
sequence of moves. And if two threats share the same sequence of moves, then that is a double threat"; "2 different knight hops that
end up in the same position should not be 2 different groups"). A GROUP is a POSITION, not a line: the one the other side is to move
in after the free moves of a row (its last moment), whatever the order of the moves that reached it. Its `hits` are EVERY place the
attacker can hit there, read again at that position (the list's rows are not enough: a prong of a fork that could be hit an order
sooner was left out of the list as nothing new, and it still stands), and with them the hits the reader leaves out for the race
(`raced`, an `r` in the line: a taking that wins by the exchange on its place where the other side takes as much elsewhere at
once; it is no row, and the reply must still reckon with it: a queen hit beside two such rooks is a fork, not one hit).
A GROUP EXISTS ONLY WHERE A ROW OF THE LIST LEADS: the list keeps one line a place and an order, so a position that hits the same
places for no more by other moves is no group, and a double threat there is not found (the roadmap, R25, next). The group is asked BY WHAT IS LOST, not by yes and no: for
each reply, the heaviest thing still to be taken at once after it, less what the reply itself took; `loss` is the least of these
over the replies (the other side's best), `by` the replies that lose no more. A yes-and-no meeting of each hit, and the replies
common to all, would call a queen and a pawn hit together unmet where the queen is saved and a pawn is lost: the loss says a pawn.
`count` says HOW MANY AT ONCE: the fewest hits no one CLEAN reply clears together. A hit is cleared by a reply after which nothing
is left to take on its place above what the reply took (the unit asked where it stands, had it stepped away); a reply is clean
where it lays nothing new open: all that is still to be taken after it is on the place of a hit that stood (a unit put in the way
and lost there is not a clean reply to the hit it covered). 1: a hit no clean reply clears; 2: A DOUBLE THREAT (each hit has its
clean reply, none has both); 3: a triple one; tried up to `COUNT` together, then the whole group; None where nothing is lost, or
no reply is clean. A reply that gives check counts here only where, followed, it loses nothing (it then clears all); one that
loses something is left out of the count, its cleared places not worked out through the way out. `answer` is one of `ANSWERS`: `met when it lands` where the loss is nothing;
otherwise the row's own question is used for the earlier moments: `must be met early` where a row of the group worth no more than
the loss is itself met early (`latest`, `early`: the replies that meet that row, worth `below`, by the row's question; not asked of the
group's other hits), else `not met`. `more`: something is lost and it is
above `base`, what the other side loses at best to what stands at once already (a later group mostly still holds the hits that
stand now; one that loses no more than they do names nothing new). NOT IN IT: the earlier moments are asked along the one line the list kept
to a position and by the row's question, not by the loss; the loss is what is taken AT ONCE after the reply (one exchange on one
place: a fork that wins both prongs in turn is counted as its heavier one; and the reader's stake sets a taking elsewhere against
it at its face worth, so a reply named in `by` may lose more on the board than another); a reply that clears nothing and threatens
more itself.

Who calls: `python -m catspace.engine.weak_spots`, `tests/test_weak_spots.py`. It decides no move and nothing in the loop reads it.
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import chess
import cs_threats

from catspace.engine import lambda_search as LS

ORDER = 3            # the highest order asked where none is named: four own moves of the attacker. INVENTED: the cost was profiled at 2, 3 and 4 (the roadmap, R25)
ASK = 2              # the highest order whose rows are asked whether they can be met, where none is named. INVENTED: the order at which the listing itself is a tenth of a second a position (the roadmap, R25); the asking was measured at 2 and 3
CHECKS = 2           # the most replies giving check followed one after another before the asking stops and says so (`fused`). INVENTED
COUNT = 3            # the most hits tried together for the fewest that no one reply clears, before the whole group is tried as one. INVENTED: a triple threat is the most named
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
    k = (_key(b), b.ep_square, white)
    if k not in cache or cache[k]["order"] < order:
        cache[k] = read(b.fen(), white, order, positions)
    return cache[k]


def _met_at(at: chess.Board, white: bool, target: int, stake: int, mate: bool, left: int, credit: int, positions: int, cache: dict, checks: int, out: dict) -> list[str]:
    """The replies in `at` (the other side to move) that meet a row: `target` its place, `left` the orders the attacker has left after
    the reply, `credit` what the other side has gained on the way less what the attacker took getting out of a check. A REPLY THAT
    GIVES CHECK is not believed by the list read after it (the attacker in check takes nothing at once, and that is a move gained,
    not a threat met): where no other reply meets the row, it is followed: it meets the row where, after every way out of the
    check, the other side again has a reply that does (`checks`: how many such in a row are followed; beyond it `out['fused']`)."""
    by, later = [], []
    for d in at.legal_moves:
        c = at.copy(stack=False)
        c.push(d)
        if c.is_game_over():
            by.append(d.uci())           # the game is ended by the reply: nothing lands
            continue
        if c.is_check():
            later.append(d)
            continue
        place = chess.square_name(_stands(at, d, target) if not mate else target)   # the unit stepped away: it is asked where it stands now
        got = _asked(cache, c, white, left, positions)
        out["fused"] = out["fused"] or got["fused"]
        took = credit + LS.taken(at, d)    # what the reply itself gains by taking or by making a queen is set against what still lands: taking the unit that came is a way to meet it
        still = any(r["order"] <= left and (r["mate"] or (not mate and r["stake"] - took >= stake and (r["target"] == place or r["order"] == 0)))
                    for r in got["rows"])
        still = still or (not mate and -took >= stake)   # what a way out of a check took and was not taken back is lost as surely
        if not still:
            by.append(d.uci())
    if by or not later:
        return by
    if checks <= 0:
        out["fused"] = True
        return by
    for d in later:
        c = at.copy(stack=False)
        c.push(d)
        took, place, holds = credit + LS.taken(at, d), target if mate else _stands(at, d, target), True
        for e in c.legal_moves:          # every way out of the check
            x = c.copy(stack=False)
            x.push(e)
            if x.is_game_over():
                holds = holds and not x.is_checkmate()
            else:                        # what the way out took is carried against the other side, which may take back
                holds = bool(_met_at(x, white, place, stake, mate, left, took - LS.taken(c, e), positions, cache, checks - 1, out))
            if not holds:
                break
        if holds:
            by.append(d.uci())
    return by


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
        by = _met_at(moments[i], white, target, stake, mate, n - i, 0, positions, cache, CHECKS, out)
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


def _moment(fen: str, white: bool, row: dict) -> chess.Board | None:
    """The row's last moment: the position the other side is to move in after the row's free moves (None: it has none, the row lands now)."""
    b, at = chess.Board(fen), None
    if b.turn != white:
        at = b.copy(stack=False)
        b.push(chess.Move.null())
    for u in row["line"][:-1]:
        b.push_uci(u)
        at = b.copy(stack=False)
        b.push(chess.Move.null())
    return at


def _fewest(clears: list, n: int) -> int | None:
    """The fewest of `n` hits that no one of the replies clears together (`clears`: for each clean reply, the hits it clears): sets of
    up to `COUNT` hits are tried, then all `n` as one. None: there is no hit, no clean reply, or some reply clears them all."""
    sets = set(clears)
    if not n or not sets:
        return None
    for k in list(range(1, min(COUNT, n) + 1)) + ([n] if n > COUNT else []):
        if any(not any(set(some) <= clear for clear in sets) for some in itertools.combinations(range(n), k)):
            return k
    return None


def _out_of_check(c: chess.Board, white: bool, positions: int, cache: dict, checks: int, out: dict) -> int:
    """The attacker `white` is in check in `c`: the most the other side loses after a way out of it (what the way out took, and what the
    hits that then stand take when asked together again, the other side to move once more)."""
    worst = None
    for e in c.legal_moves:
        x = c.copy(stack=False)
        x.push(e)
        if x.is_game_over():
            if x.is_checkmate():
                return LS.MATE
            worst = LS.taken(c, e) if worst is None else max(worst, LS.taken(c, e))
            continue
        t = together(x, white, positions, cache, checks - 1, nested=True)   # inside a check followed every check is followed: a taking back with check is how a trade ends
        out["fused"] = out["fused"] or t["fused"]
        v = LS.MATE if t["mate"] else LS.taken(c, e) + t["net"]   # signed: what the way out took, and what the other side then loses or wins back
        worst = v if worst is None else max(worst, v)
    return 0 if worst is None else worst


def together(at: chess.Board, white: bool, positions: int = POSITIONS, cache: dict | None = None, checks: int | None = None, nested: bool = False) -> dict:
    """EVERYTHING THE SIDE `white` CAN HIT AT ONCE IN `at` (the other side to move), ASKED TOGETHER (the head, "THE ROWS THAT LAND
    TOGETHER"): `hits`, `loss` (what the other side loses at best, mate: `LS.MATE`), `net` (the same signed: below nothing where its
    best reply comes out ahead), `by` (its replies that lose no more), `count`."""
    cache = {} if cache is None else cache
    checks = CHECKS if checks is None else checks
    here = _asked(cache, at, white, 0, positions)   # a list the cache holds read further has the rows of order 0 whole: only they are what lands at once
    hits = [{"target": r["target"], "unit": r["unit"], "stake": r["stake"], "mate": r["mate"], "move": r["line"][-1], "raced": False} for r in here["rows"] if r["order"] == 0]
    if not at.is_check():   # A HIT THE READER LEAVES OUT: a taking that wins by the exchange on its place where the other side takes as much elsewhere at once (the race). It is no row, and it is a hit a reply must still reckon with
        passed, named, raced = at.copy(stack=False), {h["target"] for h in hits}, {}
        passed.push(chess.Move.null())
        for m in passed.legal_moves:
            place = chess.square_name(m.to_square)
            if passed.is_capture(m) and place not in named:
                v = LS.exchange(passed, m)
                if v > raced.get(place, (0,))[0]:
                    p = passed.piece_at(m.to_square)
                    raced[place] = (v, {"target": place, "unit": p.symbol() if p is not None else ("p" if white else "P"), "stake": v, "mate": False, "move": m.uci(), "raced": True})
        hits += [h for _, h in sorted(raced.values(), key=lambda x: (-x[0], x[1]["target"]))]
    out = {"hits": hits, "loss": 0, "net": 0, "mate": False, "by": [], "count": None, "fused": here["fused"]}
    replies, later = [], []   # (reply, what it loses, the hits it clears, whether it is clean); the replies that give check
    for d in at.legal_moves:
        c = at.copy(stack=False)
        c.push(d)
        if c.is_game_over():
            replies.append((d.uci(), 0, frozenset(range(len(hits))), True))
            continue
        if c.is_check():
            later.append((d, c))
            continue
        got = _asked(cache, c, white, 0, positions)
        out["fused"] = out["fused"] or got["fused"]
        took = LS.taken(at, d)
        left = [r for r in got["rows"] if r["order"] == 0]
        mated = any(r["mate"] for r in left)
        lost = LS.MATE if mated else max([0] + [r["stake"] for r in left]) - took   # signed: a reply that takes more than is left to take is ahead
        clear, places = set(), set()
        for i, h in enumerate(hits):
            place = h["target"] if h["mate"] else chess.square_name(_stands(at, d, chess.parse_square(h["target"])))
            places.add(place)
            if not ((h["mate"] and mated) or any(r["target"] == place and (r["mate"] or r["stake"] - took > 0) for r in left)):
                clear.add(i)
        # a reply is CLEAN where it lays nothing new open: all that is still to be taken after it is on the place of a hit that stood
        clean = not any((r["mate"] and not any(h["mate"] for h in hits)) or (not r["mate"] and r["stake"] - took > 0 and r["target"] not in places) for r in left)
        replies.append((d.uci(), lost, frozenset(clear), clean))
    # A REPLY THAT GIVES CHECK is not believed by the list read after it (the attacker in check takes nothing at once): it is followed
    # through every way out of the check, and only where every other reply loses something (none can lose less than nothing)
    if later and (nested or not any(lost <= 0 for _, lost, _, _ in replies)):
        if checks <= 0:
            out["fused"] = True
        for d, c in later if checks > 0 else []:
            through = _out_of_check(c, white, positions, cache, checks, out)
            lost = LS.MATE if through >= LS.MATE else through - LS.taken(at, d)
            replies.append((d.uci(), lost, frozenset(range(len(hits))) if lost <= 0 else frozenset(), lost <= 0))
    if not replies:   # every reply gives check and none was followed: what stands is what is lost, and `fused` says it was not read
        out["loss"] = max([0] + [h["stake"] for h in hits])
        out["mate"] = out["loss"] >= LS.MATE
        return out
    out["net"] = min(lost for _, lost, _, _ in replies)
    out["loss"] = max(0, out["net"])
    out["mate"] = out["loss"] >= LS.MATE
    out["by"] = [u for u, lost, _, _ in replies if max(0, lost) == out["loss"]]
    if out["loss"] > 0:
        out["count"] = _fewest([clear for _, _, clear, clean in replies if clean], len(hits))
    return out


def groups(fen: str, white: bool, order: int = ASK, positions: int = POSITIONS) -> dict:
    """The rows of the side `white` asked (`answers`), and THE GROUPS they land in, each asked together (the head). The groups that
    lose the most first; `base`: what the other side loses at best to what stands at once already (None: it is not to move)."""
    t0, cache = time.perf_counter(), {}
    got = read(fen, white, order, positions)
    rows = [meet(fen, white, r, positions, cache) for r in got["rows"]]
    found: dict = {}
    for r in rows:
        at = _moment(fen, white, r)
        k = None if at is None else (_key(at), at.ep_square)
        found.setdefault(k, {"at": at, "rows": []})["rows"].append(r)
    root = chess.Board(fen)
    base = None if root.turn == white or root.is_check() else together(root, white, positions, cache)["loss"]
    out = []
    for g in found.values():
        at, mine = g["at"], g["rows"]
        first = mine[0]
        if at is None:   # the attacker is to move and these stand: there is no reply; it takes the heaviest
            loss = max(r["stake"] for r in mine)
            one = {"hits": [{"target": r["target"], "unit": r["unit"], "stake": r["stake"], "mate": r["mate"], "move": r["line"][-1], "raced": False} for r in mine],
                   "loss": loss, "net": loss, "mate": loss >= LS.MATE, "by": [], "count": None, "fused": False, "answer": "lands now", "latest": None, "early": [], "below": None}
        else:
            one = together(at, white, positions, cache)
            one.update({"latest": None, "early": [], "below": None})
            if one["loss"] <= 0:
                one["answer"], one["latest"] = "met when it lands", first["order"]
            else:
                soon = sorted((r for r in mine if r["answer"] == "must be met early" and r["stake"] <= one["loss"]), key=lambda r: r["stake"])
                one["answer"] = "must be met early" if soon else "not met"
                if soon:
                    one["latest"], one["early"], one["below"] = soon[0]["latest"], soon[0]["by"], soon[0]["stake"]
        one.update({"order": first["order"], "free": first["line"][:-1], "fen": None if at is None else at.fen(), "rows": [r["target"] for r in mine],
                    "more": one["loss"] > 0 and (base is None or at is None or first["order"] == 0 or one["loss"] > base)})
        out.append(one)
    out.sort(key=lambda g: (-g["loss"], g["order"], g["free"]))
    return {**got, "rows": rows, "groups": out, "base": base, "fused": got["fused"] or any(r["fused"] for r in rows) or any(g["fused"] for g in out),
            "seconds": time.perf_counter() - t0}


def said_group(g: dict) -> str:
    """One group, in a line."""
    hits = " ".join(f"{h['target']}:{'mate' if h['mate'] else h['stake']}{'r' if h['raced'] else ''}" for h in g["hits"])
    loss = "mate" if g["mate"] else f"{g['loss']}"
    kind = {None: "", 1: "; one hit no clean reply clears", 2: "; A DOUBLE THREAT", 3: "; A TRIPLE THREAT"}.get(g["count"], f"; {g['count']} hits no one clean reply clears")
    how = {"lands now": f"it is the attacker's move: it takes {loss}",
           "met when it lands": f"nothing is lost; {len(g['by'])} replies ({' '.join(g['by'][:4])}{' ...' if len(g['by']) > 4 else ''})",
           "must be met early": f"loses {loss} when it lands{kind}; a reply at moment {g['latest']} meets its row worth {g['below']} ({' '.join(g['early'][:4])}{' ...' if len(g['early']) > 4 else ''})",
           "not met": f"loses {loss} at best{kind}; best {' '.join(g['by'][:4])}{' ...' if len(g['by']) > 4 else ''}"}[g["answer"]]
    return (f"  order {g['order']} after [{' '.join(g['free']) or '-'}] hits {hits or '-'}: {g['answer'].upper()}; {how}"
            f"{'' if g['more'] or g['loss'] <= 0 else '; no more than what stands already'}")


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
    order, as_json, asked, joint, rest = None, False, False, False, []
    while argv:
        if argv[0] == "--order":
            order, argv = int(argv[1]), argv[2:]
        elif argv[0] == "--meet":
            asked, argv = True, argv[1:]
        elif argv[0] == "--groups":
            joint, argv = True, argv[1:]
        elif argv[0] == "--json":
            as_json, argv = True, argv[1:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    if len(rest) != 1:
        print(__doc__)
        return 2
    fen = chess.STARTING_FEN if rest[0] == "start" else rest[0]
    if joint:
        us = chess.Board(fen).turn
        sides = [groups(fen, w, ASK if order is None else order) for w in (us, not us)]
        if as_json:
            print(json.dumps(sides))
            return 0
        print(fen)
        for g in sides:
            base = "" if g["base"] is None else f"; what stands already loses {'mate' if g['base'] >= LS.MATE else g['base']} at best"
            print(f"what {g['attacker']} can hit, the hits that land together asked together; orders 0 to {g['order']}; {g['seconds']:.3f} s{base}{'; CUT at a limit' if g['fused'] else ''}")
            print("\n".join(said_group(x) for x in g["groups"]) or "  nothing")
        return 0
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
