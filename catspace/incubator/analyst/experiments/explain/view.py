"""THE QUIET MISTAKES TO LOOK AT (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"; Kaveh: "Yes" to looking at twenty or thirty of
them together before anything is built).

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.view [how many]` writes one page of boards,
`paths.experiment("explain", "quiet_view.html")`: the quiet mistakes the reader does not explain, the largest falls first, one a game. On each board
the move played (red) and the outside program's best move (green), seen from the mover's side; beside it the fall, the outside program's line after the
mistake and its line after its best move, and what the reader said. No player is named. It decides no move.
"""
from __future__ import annotations

import html
import json
import sys

import chess
import chess.svg

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain.quiet import QUIET
from catspace.io import paths

CLASSES = {-3: "lost", -2: "clearly worse", -1: "slightly worse", 0: "equal", 1: "slightly better", 2: "clearly better", 3: "winning"}


def main() -> None:
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    with open(paths.experiment("explain", "explained.json")) as f:
        verdict = {(r["game"], r["ply"]): r for r in json.load(f)}
    with open(paths.experiment("explain", "quiet.json")) as f:
        rows = [r for r in json.load(f) if verdict[(r["game"], r["ply"])]["kind"] == QUIET
                and verdict[(r["game"], r["ply"])]["verdict"] in (E.NO_FACT, E.NOT_THE_REASON)]
    rows.sort(key=lambda r: r["expected_after"] - r["expected_before"])
    cards = []
    for i, r in enumerate(rows[:many], 1):
        b = chess.Board(r["fen"])
        played, best = chess.Move.from_uci(r["move"]), chess.Move.from_uci(r["best_before"])
        board = chess.svg.board(b, size=340, orientation=b.turn, arrows=[chess.svg.Arrow(played.from_square, played.to_square, color="#c0392b"),
                                                                          chess.svg.Arrow(best.from_square, best.to_square, color="#1e8449")])
        v = verdict[(r["game"], r["ply"])]
        reader = "nothing" if v["verdict"] == E.NO_FACT else f"{v['fact']} ({v['line']}), which is not the reason"
        cards.append(f"""<section><div class="b">{board}</div><div class="t">
<h2>{i}. {'White' if b.turn else 'Black'} played {html.escape(r['said'])} <span>move {b.fullmove_number}</span></h2>
<p><b>Fall:</b> {CLASSES[r['class_before']]} to {CLASSES[r['class_after']]} (expected score {r['expected_before']:.2f} to {r['expected_after']:.2f})</p>
<p class="bad"><b>After it:</b> {html.escape(r['bad_line'])}</p>
<p class="good"><b>Best was:</b> {html.escape(r['good_line'])}</p>
<p><b>Our reader:</b> {html.escape(reader)}</p>
<p class="fen">{html.escape(r['fen'])}</p></div></section>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quiet mistakes</title><style>
body{{font:15px/1.5 -apple-system,Helvetica,Arial,sans-serif;margin:0;padding:24px;background:#faf9f6;color:#222;max-width:980px;margin:auto}}
h1{{font-size:22px}} h2{{font-size:17px;margin:0 0 8px}} h2 span{{font-weight:400;color:#777;font-size:14px}}
section{{display:flex;flex-wrap:wrap;gap:20px;padding:18px 0;border-top:1px solid #ddd}} .b{{flex:0 0 340px;max-width:100%}} .b svg{{max-width:100%;height:auto}}
.t{{flex:1 1 320px;min-width:0}} p{{margin:6px 0}} .bad b{{color:#c0392b}} .good b{{color:#1e8449}} .fen{{font:12px ui-monospace,Menlo,monospace;color:#888;word-break:break-all}}
</style></head><body><h1>Quiet mistakes our reader does not explain</h1>
<p>{len(cards)} of {len(rows)}, the largest falls first, one a game, from games between players rated 2500 or more. Each board is seen from the side of
the player who erred. Red arrow: the move played. Green arrow: the outside program's best move. A quiet mistake is one the outside program punishes
with a quiet move, with no material won in the first six plies of its line.</p>{''.join(cards)}</body></html>"""
    out = paths.experiment("explain", "quiet_view.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"OBS view: {len(cards)} of {len(rows)} quiet mistakes not explained, written to {out}")


if __name__ == "__main__":
    main()
