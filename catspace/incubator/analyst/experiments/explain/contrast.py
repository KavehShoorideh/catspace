"""THE CONTRAST, WORDED: WHY THIS AND NOT THAT (branch `explain`, 2026-12-24, stage O; SYSTEM_SPEC 9, 'DERIVED FACTS', (24); Kaveh, on the rook
puzzle won with the king on h4 and drawn with it on h7: "can our engine explain the difference between these two positions?", then "the
interface, and then with modular pieces that can be varied").

What it is: `cs_threats.contrast` (`rust/threats_reader/src/contrast.rs`) gives the contrast as data; here it is put into sentences. WHO WORDS IT
IS A DOOR, `WORDERS`: `plain` is a template written by hand, every clause one field of the data; a language model as a second kind is not built
(it would be handed the same data and may say nothing the data does not hold).
Takes: `python -m catspace.incubator.analyst.experiments.explain.contrast [--fuse N] [--moves N] [--words plain]`; the cases are those given below
unless `<name> "<fact fen>" position "<foil fen>"` or `<name> "<fact fen>" move <fact move uci> <foil move uci>` follow.
Gives: OBS lines; it writes nothing and decides no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
"""
from __future__ import annotations

import sys
import time

import chess
import cs_threats

GIVEN = [("the rook puzzle, the king on h4 and not on h7", "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 4", "position", None, "8/7K/7B/8/8/1B6/pp6/bk6 w - - 0 5"),
         ("the queen sacrifice, the knight to f2 and not to g3", "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2", "move", "h1f2", "h1g3")]


def san(fen: str, u: str) -> str:
    b = chess.Board(fen)
    try:
        return b.san(chess.Move.from_uci(u))
    except Exception:
        return u


def their(fen: str, u: str) -> str:
    """A move of the other side, were we to pass, in its own writing."""
    b = chess.Board(fen)
    b.turn = not b.turn
    try:
        return b.san(chess.Move.from_uci(u))
    except Exception:
        return u


def unit(fen: str, place: str) -> str:
    p = chess.Board(fen).piece_at(chess.parse_square(place))
    return f"the {chess.piece_name(p.piece_type)} on {place}" if p else f"the unit on {place}"


def about(fen: str, d: dict) -> str:
    """What one move does about what stands, in a clause."""
    parts = [f"it meets {their(fen, t)} ({how})" for t, how in d["meets"]]
    for l in d["lifts"]:
        way = {"stands between": f"it stands between {unit(fen, l['bearer'])} and {l['to']}" if l["bearer"] else "it stands between",
               "the bearer leaves": f"{unit(fen, l['bearer'])} no longer bears on {l['to']}" if l["bearer"] else "the bearer leaves"}.get(l["how"], l["how"])
        parts.append(f"it gives the other side the move {l['from']} to {l['to']}, refused before because {l['was']}: {way}")
    return "; ".join(parts) or "it does nothing about what stands"


def plain(c: dict) -> list[str]:
    fact, foil, key = c["fact"]["fen"], c["foil"]["fen"], c["key"]
    stands = [f"the other side mates by {their(fact, t)}" for t in c["fact"]["threats"]] + (["the other side would have no move, a draw"] if c["fact"]["no_move"] else [])
    out = [f"Were we to pass: {'; '.join(stands) or 'nothing stands against us'}."]
    won = f"mate within {c['won_in']} own moves" if c["won_in"] else key["comes_to"]
    out.append(f"{san(fact, key['uci'])} works ({won}): {about(fact, key)}.")
    if c["kind"] == "move":
        f = c["foil_move"]
        out.append(f"{san(fact, f['uci'])} does not: {about(fact, f)}; but {f['comes_to']}.")
        return out
    if c["same_way"]:
        out.append("In the other position the same is done by " + ", ".join(f"{san(foil, d['uci'])} ({d['comes_to']})" for d in c["same_way"]) + ".")
    else:
        out.append("In the other position no move does this in that way.")
    for n in c["nearest"]:
        out.append(f"There {unit(foil, n['unit'])} is {n['moves']} moves from such a place ({n['to']}, by {' '.join(n['path'][1:])}) against {c['near_fact']} here, and its first step {san(foil, n['first'])} is {n['first_comes_to']}.")
    if c["other_ways"]:
        out.append("Done another way there: " + "; ".join(f"{san(foil, d['uci'])} ({about(foil, d)}), which is {d['comes_to']}" for d in c["other_ways"]) + ".")
    pt = c.get("parting")
    if pt and pt["after"]:
        b = chess.Board(foil)
        played = b.variation_san([chess.Move.from_uci(u) for u in pt["after"]])
        for u in pt["after"]:
            b.push(chess.Move.from_uci(u))
        if pt["not_there"]:
            out.append(f"Following the winning line there, after {played} its next move {pt['not_there']} is not there.")
        else:
            also = [f"{b.san(chess.Move.from_uci(u))}" + (f", which takes our unit on {x}" if x else "") for u, x in pt["also"]]
            out.append(f"Following the winning line there, after {played} the other side" + (f" has also {'; '.join(also)}" if also else "") + (f" lacks {', '.join(pt['lacks'])}" if pt["lacks"] else "") + ".")
    if c["rest"]:
        out.append("The rest there: " + "; ".join(f"{len(v)} moves {what} ({', '.join(san(foil, u) for u in v)})" for what, v in c["rest"]) + ".")
    return out


WORDERS = {"plain": plain}


def main(argv: list[str]) -> None:
    fuse, moves, words = cs_threats.FRAME_GAME_FUSE, cs_threats.FRAME_PROOF_MOVES, "plain"
    while argv and argv[0].startswith("--"):
        if argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--moves":
            moves = int(argv[1])
        elif argv[0] == "--words":
            words = argv[1]
        argv = argv[2:]
    cases = []
    while argv:
        if argv[2] == "position":
            cases.append((argv[0], argv[1], "position", None, argv[3]))
            argv = argv[4:]
        else:
            cases.append((argv[0], argv[1], "move", argv[3], argv[4]))
            argv = argv[5:]
    for name, fact, kind, fact_move, foil in cases or GIVEN:
        t = time.time()
        c = cs_threats.contrast(fact, foil_fen=foil, fuse=fuse, moves=moves) if kind == "position" else cs_threats.contrast(fact, foil_move=foil, fact_move=fact_move, fuse=fuse, moves=moves)
        print(f"OBS contrast `{name}` ({kind}, fuse {fuse}, worded {words}): {c['probes']} probes, {time.time() - t:.2f} s")
        for line in WORDERS[words](c):
            print(f"OBS contrast `{name}`: {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
