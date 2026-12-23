"""THE FORCED LINE AND THE WALK UNDER A FRAME, PRINTED (branch `explain`, 2026-12-23; SYSTEM_SPEC 9, 'DERIVED FACTS', (15) to (17); Kaveh, on the
rook puzzle: "black is looping ... we basically should have the result cached").

What it is: `cs_threats.forced_line` asked of the positions given (the rook puzzle after the king takes where none is given), its line in chess
notation, what the reasoning named (the blow one condition short, the unmet condition, the scope), the proof by proof number beside it for the
count of positions, and THE LINE ASKED AGAIN OF A FRESH TABLE a position at a time: how many questions a way read and how many were answered
without a reading, so that what the loop costs the second time is seen.
Takes: `python -m catspace.incubator.analyst.experiments.explain.frame_walk [<name> "<fen>" ...]`. Gives: OBS lines; it writes nothing and decides
no move. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
"""
from __future__ import annotations

import sys
import time

import chess
import cs_threats

ROOK = [("the rook puzzle after the king takes", "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 2"),
        ("after a2, the white king on h4", "8/8/7B/8/7K/1B6/pp6/bk6 w - - 0 5"),
        ("after a2, the white king on g4", "8/8/7B/8/6K1/1B6/pp6/bk6 w - - 0 5"),
        ("after a2, the white king on e2", "8/8/7B/8/8/1B6/pp2K3/bk6 w - - 0 5")]


def san_line(fen: str, ucis: list[str]) -> str:
    b, out = chess.Board(fen), []
    for u in ucis:
        m = chess.Move.from_uci(u)
        out.append(b.san(m))
        b.push(m)
    return " ".join(out)


def main(argv: list[str]) -> None:
    given = list(zip(argv[0::2], argv[1::2])) or ROOK
    for name, fen in given:
        t = time.time()
        r = cs_threats.forced_line(fen)
        secs = time.time() - t
        if not r["won"]:
            print(f"OBS frame_walk `{name}`: no forced line found ({r['positions']} probes, fuse met: {r['fused']}; {secs:.2f} s)")
            continue
        read = sum(v[0] for v in r["work"].values())
        cut = sum(v[1] for v in r["work"].values())
        print(f"OBS frame_walk `{name}`: mate in {(len(r['moves']) + 1) // 2} own moves, played over by the rules: {r['verified']}; {san_line(fen, r['moves'])}")
        print(f"OBS frame_walk `{name}`: the walk from ply {r['walk_from']}, the blow {r['blow']}, the unmet condition {r['unmet']}, the scope {r['scope']}")
        print(f"OBS frame_walk `{name}`: the search: {r['positions']} probes, {read} questions read by a way, {cut} answered without a reading, {r['entries']} entries, {secs:.3f} s")
        verdict, _, opened = cs_threats.forced_mate(fen, chess.Board(fen).turn, 200000, "conditions")
        print(f"OBS frame_walk `{name}`: beside it, the mate by proof number: {verdict}, {opened} positions")
        b = chess.Board(fen)
        for k, u in enumerate(r["moves"]):
            m = chess.Move.from_uci(u)
            said = b.san(m)
            b.push(m)
            a = next((x for x in r["along"] if x["ply"] == k + 1), None)
            if a is None:
                continue
            kinds = ", ".join(f"{kind} {v[0]} read {v[1]} not" for kind, v in sorted(a["work"].items()))
            print(f"OBS frame_walk `{name}`: after {said}: Black has {a['options']} move(s), check {a['check']}; {len(a['read'])} questions read by a way, {len(a['cut'])} answered without a reading ({kinds})")


if __name__ == "__main__":
    main(sys.argv[1:])
