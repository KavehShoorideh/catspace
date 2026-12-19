"""ONE POSITION READ AND TOLD (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE" and "THE MATE QUESTION IS A DOOR"; Kaveh: "go
autonomous until that rook puzzle looks right").

For one position: what each side can obtain (the reader: mate or material, how, its line); every move of the side to move with what it obtains, what
the other side then obtains, and so whether it is SAFE; beside each the outside program's word (the crutch) and whether the two agree; every proven
mate told move by move by its conditions (`threats/tell.py`); each side's ways to material and what each still needs (`threats/ways.py`).

THE TWO ARE NOT THE SAME QUESTION (safe: nothing more is lost by what the reader reads, mate or material; the outside program: the whole game's
chances, as a class), so only THE HARD CONFLICTS are marked DIFFER: the reader says the other side then mates and the outside program does not; the
reader calls a move not safe and it is among the best moves of a position that is not lost; the reader calls a move safe and it ends clearly worse
or lost where a better move was there. A move the reader calls not safe for a pawn that the outside program calls equal is not marked: material lost
and a game still drawn can both be true.

INTERFACE: `read(fen) -> dict`; `python -m catspace.incubator.analyst.experiments.explain.puzzle <name> "<fen>" [<name> "<fen>" ...]`: OBS lines and
one page of every position given, `paths.experiment("explain", "puzzle_<the first name>.html")`. It decides no move. The outside program has a time limit for each move.
"""
from __future__ import annotations

import html
import sys
import time

import chess
import chess.engine
import chess.svg

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.threats import limits as TL
from catspace.incubator.analyst.experiments.threats import tell as T
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats import ways as W
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.incubator.analyst.experiments.threats.threat import Class
from catspace.io import paths


def _name(side: bool) -> str:
    return "White" if side else "Black"


def _stake(b: chess.Board, side: bool) -> dict | None:
    """what `side` can obtain at `b`, the turn handed over where it is not its move (None: the side to move is in check)"""
    c = b.copy(stack=False)
    if c.turn != side:
        if c.is_check():
            return None
        c.push(chess.Move.null())
    t = time.time()
    stake, order, line, why = R.most_at_stake(c, side)
    out = {"stake": stake, "said": R.said(stake) if stake else "nothing", "how": R.how(order) if stake else "", "line": R.san_line(c, line), "why": why,
           "seconds": time.time() - t, "handed": b.turn != side}
    if stake >= R.MATE and line:
        out["telling"] = T.tell(c, line)
    return out


def read(fen: str, engine=None) -> dict:
    b = chess.Board(fen)
    me, know = b.turn, Knowledge()
    out = {"fen": fen, "mover": _name(me), "sides": {_name(s): _stake(b, s) for s in (me, not me)},
           "ways": {_name(s): [W.said(w, b) for w in W.ways(b, s)] for s in (me, not me)}, "moves": []}
    t = time.time()
    rows = R.safe_moves(b.copy(stack=False))
    out["safe_seconds"] = time.time() - t
    for (san, own, theirs, order, line, safe), m in zip(rows, list(b.legal_moves)):
        row = {"san": san, "uci": m.uci(), "own": own, "theirs": theirs, "how": R.how(order) if theirs else "", "line": line, "safe": safe}
        if theirs >= R.MATE and not line.startswith("the game"):
            c = b.copy(stack=False)
            c.push(m)
            row["telling"] = T.tell(c, _moves(c, line))
        if engine is not None:
            info = engine.analyse(b, chess.engine.Limit(time=L.PUZZLE_SECONDS_A_MOVE), root_moves=[m])
            sc = info["score"].pov(me)
            row["outside"] = f"mate in {sc.mate()}" if sc.is_mate() and sc.mate() > 0 else (f"mated in {-sc.mate()}" if sc.is_mate() else f"{sc.score() / 100:+.2f} pawns")
            row["expected"] = sc.wdl(model="sf").expectation()
            row["class"] = know.class_of(row["expected"])
        out["moves"].append(row)
    if engine is not None and out["moves"]:
        best = max(r["class"] for r in out["moves"])
        for r in out["moves"]:
            r["keeps"] = r["class"] == best
            if r["theirs"] >= R.MATE:
                r["agree"] = r["outside"].startswith("mated")          # the reader says the other side then mates: the outside program must say so too
            elif not r["safe"]:
                r["agree"] = not r["keeps"] or r["class"] <= Class.CLEARLY_WORSE   # called not safe, and it is among the best moves of a position not lost
            else:
                r["agree"] = r["keeps"] or r["class"] > Class.CLEARLY_WORSE        # called safe, and it loses where a better move was there
        out["best_class"] = best.said()
    return out


def _moves(b: chess.Board, line: str) -> list:
    c, out = b.copy(stack=False), []
    for x in line.split():
        out.append(c.parse_san(x))
        c.push(out[-1])
    return out


def _telling_html(t: dict, attacker: str) -> str:
    cards = []
    for i, s in enumerate(t["steps"], 1):
        b = chess.Board(s["fen"])
        m = b.parse_san(s["san"])
        board = chess.svg.board(b, size=220, arrows=[chess.svg.Arrow(m.from_square, m.to_square, color="#1e8449")])
        cards.append(f'<div class="step"><div class="sb">{board}</div><div class="st"><b>{i}. {html.escape(s["san"])}'
                     f'{" " + html.escape(s["reply"]) if s["reply"] else ""}</b><br>{html.escape(s["said"])}</div></div>')
    blocked = "".join(f"<li>{html.escape(x)}</li>" for x in t["before"])
    return f'<p>Before the line, the other side\'s own ways to material and what each still needs:</p><ul>{blocked}</ul>{"".join(cards)}'


def body(r: dict, name: str) -> str:
    b = chess.Board(r["fen"])
    rows, tellings = [], []
    for s, st in r["sides"].items():
        if st and "telling" in st:
            tellings.append((f"{s} mates{' (were it its move)' if st['handed'] else ''}: {st['line']}", st["telling"], s))
    for m in r["moves"]:
        mark = "DIFFER" if not m.get("agree", True) else ""
        reader = ("safe" if m["safe"] else "not safe") + (f": obtains {R.said(m['own'])}" if m["own"] else "")
        then = "nothing" if not m["theirs"] else f"{R.said(m['theirs'])} {m['how']}: {m['line']}"
        outside = f"{m.get('outside', '')} ({m['class'].said()})" if "class" in m else ""
        rows.append(f'<tr class="{"ok" if m["safe"] else "no"}"><td><b>{html.escape(m["san"])}</b></td><td>{html.escape(reader)}</td>'
                    f'<td>{html.escape(then)}</td><td>{html.escape(outside)}</td><td class="{mark.lower()}">{mark}</td></tr>')
        if "telling" in m:
            tellings.append((f"After {m['san']}, {_name(not b.turn)} mates: {m['line']}", m["telling"], _name(not b.turn)))
    sides = "".join(f"<li><b>{s}</b>{' (were it its move)' if st and st['handed'] else ''}: "
                    + (html.escape(f"{st['said']} {st['how']}: {st['line']}. {st['why']}") if st else "cannot say, the side to move is in check") + "</li>"
                    for s, st in r["sides"].items())
    ways = "".join(f"<h3>{s}</h3><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in ws)}</ul>" for s, ws in r["ways"].items())
    agree = sum(m.get("agree", False) for m in r["moves"])
    told = "".join(f"<h2>{html.escape(h)}</h2>{_telling_html(t, s)}" for h, t, s in tellings)
    return f"""<article><h1>{html.escape(name.replace('_', ' '))}: {r['mover']} to move</h1>
<div class="top"><div>{chess.svg.board(b, size=360)}<p class="fen">{html.escape(r['fen'])}</p></div>
<div><h3>What each side can obtain, by our reader</h3><ul>{sides}</ul>
<p>Every move below is read by our reader with no outside program. The outside program's word stands beside it as a check
({L.PUZZLE_SECONDS_A_MOVE:.0f} s a move). Hard conflicts between the two: {len(r['moves']) - agree} of {len(r['moves'])} moves, marked DIFFER.</p></div></div>
<h2>Every move of {r['mover']}</h2><div class="tw"><table><tr><th>Move</th><th>Our reader</th><th>The other side then obtains</th><th>Outside program</th><th></th></tr>
{''.join(rows)}</table></div>{told}
<h2>Each side's ways to material, and what each still needs</h2>{ways}</article>"""


def page(bodies: list, title: str) -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
:root{{--bg:#faf9f6;--fg:#222;--mute:#777;--line:#ddd;--good:#1e8449;--bad:#c0392b}}
@media (prefers-color-scheme: dark){{:root{{--bg:#1b1b1d;--fg:#e8e6e1;--mute:#999;--line:#3a3a3d;--good:#58c483;--bad:#ef7b6c}}}}
body{{font:15px/1.5 -apple-system,Helvetica,Arial,sans-serif;margin:0 auto;padding:20px 16px;background:var(--bg);color:var(--fg);max-width:980px}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:28px;border-top:1px solid var(--line);padding-top:16px}} h3{{font-size:15px;margin:10px 0 2px}}
.top{{display:flex;flex-wrap:wrap;gap:20px}} .top>div{{flex:1 1 320px;min-width:0}} svg{{max-width:100%;height:auto}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}}
tr.no td:nth-child(2){{color:var(--bad)}} tr.ok td:nth-child(2){{color:var(--good)}} td.differ{{color:var(--bad);font-weight:600}} td.agree{{color:var(--mute)}}
.step{{display:flex;flex-wrap:wrap;gap:14px;padding:10px 0;border-top:1px solid var(--line)}} .sb{{flex:0 0 220px;max-width:100%}} .st{{flex:1 1 260px;min-width:0}}
.fen{{font:12px ui-monospace,Menlo,monospace;color:var(--mute);word-break:break-all}} li{{margin:3px 0}}
article+article{{margin-top:48px;border-top:3px solid var(--line);padding-top:8px}}
</style></head><body>{''.join(bodies)}</body></html>"""


def main() -> None:
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
    t = time.time()
    engine = chess.engine.SimpleEngine.popen_uci(TL.OUTSIDE_PROGRAM, timeout=30)
    engine.configure({"Threads": TL.OUTSIDE_THREADS, "Hash": 128})
    bodies = []
    try:
        for name, fen in pairs:
            r = read(fen, engine)
            bodies.append(body(r, name))
            print(f"OBS puzzle `{name}`: {fen}; proofs at a fuse of {TL.MATE_PROOF_POSITIONS} and at most {TL.PROOF_OWN_MOVES} own moves; the reader's fuse {TL.FUSE_POSITIONS}")
            for s, st in r["sides"].items():
                if st:
                    print(f"OBS puzzle `{name}`, {s}{' (were it its move)' if st['handed'] else ''} can obtain: {st['said']} {st['how']}; line {st['line']}; {st['why']}; {st['seconds']:.2f} s")
            agree = [m for m in r["moves"] if m["agree"]]
            print(f"OBS puzzle `{name}`: {len(r['moves'])} moves, {sum(m['safe'] for m in r['moves'])} safe by the reader ({r['safe_seconds']:.2f} s); the outside program "
                  f"keeps {sum(m['keeps'] for m in r['moves'])} at the class `{r['best_class']}`; hard conflicts {len(r['moves']) - len(agree)}")
            for m in r["moves"]:
                then = "nothing" if not m["theirs"] else f"{R.said(m['theirs'])} {m['how']} by {m['line']}"
                print(f"OBS puzzle `{name}`, move {m['san']}: the reader: {'safe' if m['safe'] else 'NOT safe'}, obtains {R.said(m['own']) if m['own'] else 'nothing'}, then the "
                      f"other side {then} | the outside program: {m['outside']}, {m['class'].said()} | {'' if m['agree'] else 'DIFFER'}")
    finally:
        engine.quit()
    out = paths.experiment("explain", f"puzzle_{pairs[0][0]}.html")
    with open(out, "w") as f:
        f.write(page(bodies, pairs[0][0].replace("_", " ")))
    print(f"OBS puzzle: {len(pairs)} positions, {time.time() - t:.1f} s in all; written to {out}")


if __name__ == "__main__":
    main()
