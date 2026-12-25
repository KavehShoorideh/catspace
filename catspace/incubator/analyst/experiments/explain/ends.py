"""THE THREE ENDS, WORDED: THEIR MATE, OUR MATE, THE DRAW BY NO MOVE, READ OFF EACH KING'S FRAME (branch `explain`, 2026-12-24, stage X;
SYSTEM_SPEC 9, 'DERIVED FACTS', (33); Kaveh: "analyzing the frame of the king will tell you that a check from this side is mate", then "threats
to their king ... threats to our king ... and also threats to draw").

What it is: `cs_threats.ends` (`rust/threats_reader/src/ends.rs`) gives the reading as data; here it is put into sentences, every clause one
field of the data. No search is made and nothing is decided.
Takes: `python -m catspace.incubator.analyst.experiments.explain.ends [<name> "<fen>" ...]`; the two puzzles are read where none is given.
Gives: OBS lines; it writes nothing. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
"""
from __future__ import annotations

import sys
import time

import chess
import cs_threats

GIVEN = [("the queen sacrifice", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1"),
         ("the queen sacrifice, the queen taken", "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2"),
         ("the rook puzzle after the king takes", "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1")]


def unit(fen: str, place: str) -> str:
    p = chess.Board(fen).piece_at(chess.parse_square(place))
    return f"the {chess.piece_name(p.piece_type)} on {place}" if p else f"the unit on {place}"


def words(fen: str, e: dict) -> list[str]:
    out = []
    for s in e["sides"]:
        who = f"the {s['framed']} king on {s['king']}"
        if not s["read"]:
            out.append(f"{who}: not read (the other side is in check)")
            continue
        free = [p for p, f, _, _ in s["frame"] if f]
        shut = [f"{p} ({why}" + (f": {', '.join(unit(fen, b) for b in by)}" if by else "") + ")" for p, f, why, by in s["frame"] if not f]
        out.append(f"{who}: free places {free or 'none'}; refused: {'; '.join(shut) or 'none'}")
        # the landings, by the unit and the line
        groups: dict = {}
        for l in s["landings"]:
            groups.setdefault((l["unit"], l["role"], l["line"]), []).append(l)
        for (u, role, line), ls in groups.items():
            ls.sort(key=lambda l: (l["far"], l["at"]))
            mates = [l for l in ls if l["mate"]]
            said = f"{who}: a check by {unit(fen, u)}" + (f" as a {role}" if chess.Board(fen).piece_at(chess.parse_square(u)).piece_type == chess.PAWN and role != "pawn" else "") + f" on {line} covers every free place: from " + ", ".join(f"{l['at']} ({l['far']} move{'s' if l['far'] > 1 else ''}{', MATE' if l['mate'] else ''})" for l in ls)
            out.append(said + (f"; with no answer on {len(mates)} of {len(ls)}" if mates else ""))
            for l in ls:
                if l["now"] and l["mate"]:
                    out.append(f"{who}: IT CAN BE PLAYED NOW AND IS MATE: {l['now']}")
                elif l["now"]:
                    out.append(f"{who}: {l['now']} can be played now and is mate but for: " + "; ".join(f"{a} {how}, {then}" for a, how, then in l["answers"]))
            notable = {}
            for l in ls:
                for a, how, then in l["answers"]:
                    if not l["now"]:
                        notable.setdefault((how, then), set()).add(f"{unit(fen, a[:2])} on {l['at']}")
            for (how, then), v in notable.items():
                out.append(f"{who}: not yet playable; answered where {how}, {then}: {', '.join(sorted(v))}")
        out.append(f"{who}: its side's units with a move: {', '.join(f'{unit(fen, p)} ({n})' for p, n in s['movers']) or 'none'}; the king's moves: {s['king_moves']}" + (f"; {unit(fen, s['only_mover']).upper()} IS ITS ONLY MOVER: taken or shut in, the side has no move" if s["only_mover"] else ""))
        for land, keeps, lets, checks in s["ties"]:
            out.append(f"{who}: against {land}, its side's moves: {len(keeps)} keep it answered ({', '.join(keeps)}); {len(lets)} let the mate in ({', '.join(lets)}); {len(checks)} leave with check ({', '.join(checks)})")
    return out


def main(argv: list[str]) -> None:
    for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
        t = time.time()
        e = cs_threats.ends(fen)
        print(f"OBS ends `{name}`: read in {(time.time() - t) * 1000:.1f} ms, {sum(len(s['landings']) for s in e['sides'])} landings")
        for line in words(fen, e):
            print(f"OBS ends `{name}`: {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
