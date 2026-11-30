"""PLAN 79.65 PRINT SCRIPT (a printing script: it may name the game). Prints, in words and as a board to set up, (D) the hand cases of the fixture, asked through the engine, and (E) the ten needs of a measure run read in hindsight.

  python scripts/need_79_65_print.py hand            the need, each way of arrival with its count and price, the answer of part C with the line or the stopping reply, for every hand case
  python scripts/need_79_65_print.py run <tag>       the ten needs written by need_79_65_measure.py (artifacts/experiments/needs_79_65/<tag>/cases.json): the position to set on a board, the position it was read back from, the rows
Nothing is judged here; the reader judges the reasoning against the board. Cargo runs offline.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import chess

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"


def board_text(fen: str) -> str:
    b = chess.Board(fen)
    rows = []
    for r in range(7, -1, -1):
        rows.append(f"  {r + 1} " + " ".join((b.piece_at(chess.square(f, r)).symbol() if b.piece_at(chess.square(f, r)) else ".") for f in range(8)))
    rows.append("    a b c d e f g h")
    return "\n".join(rows) + f"\n  {fen}"


def verdict_text(v: dict) -> str:
    k = v["kind"]
    if k == "by_force":
        return f"ARRIVES BY FORCE: line {' '.join(v['line'])} ({v['plies']} plies)"
    if k == "if_left_alone":
        stop = v.get("stop")
        return f"ARRIVES IF LEFT ALONE: way {' '.join(v['way'] or [])}; " + (f"the reply that stops it: {stop} (line to where it binds: {' '.join(v['line'])})" if stop else "no stopping reply is named")
    if k == "cannot_arrive":
        return f"CANNOT ARRIVE within {v['k']} own moves and {v['depth']} plies read in full"
    return f"GAP: {v.get('why')}"


def hand() -> None:
    out = Path(paths.experiment("needs_79_65", "hand", "hand.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "need_79_65", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    exe = next(json.loads(x)["executable"] for x in res.stdout.splitlines() if x.startswith("{") and json.loads(x).get("reason") == "compiler-artifact" and json.loads(x).get("target", {}).get("name") == "need_79_65" and json.loads(x).get("executable"))
    env = dict(os.environ, NEED_OUT=str(out))
    subprocess.run([exe, "--ignored", "--exact", "hand_cases_to_file"], cwd=ENGINE / "tactics", env=env, check=True, capture_output=True)
    fixture = {c["name"]: c["text"] for c in json.loads((ENGINE / "tactics" / "tests" / "fixtures" / "needs_79_65.json").read_text())}
    for line in out.read_text().splitlines():
        c = json.loads(line)
        print("=" * 100)
        print(f"{c['name']}: {fixture.get(c['name'], '')}")
        print(board_text(c["fen"]))
        print(f"  the need: {c['outcome']}")
        print(f"    holds now: {'; '.join(c['met'])}")
        print(f"    lacks: {'; '.join(c['unmet'])}")
        for a in c["arrivals"]:
            print(f"  arrival for {a['row']} within {c['k']} own moves, the other side passing: {a['n_ways']} way(s), {a['nodes']} positions read")
            for w in a["ways"]:
                print(f"    {w['kind']} {w['from']} -> {w['lands']}: {len(w['moves'])} move(s) {' '.join(w['moves'])}, price {w['price']}, one unit {w['one_unit']}")
            if not a["ways"]:
                print(f"    {a['said']}")
        print(f"  asked of the sound reading ({c['depth']} plies): {verdict_text(c['verdict'])}")
        print(f"    cause: {c['cause']}; nodes {c['nodes_ordered']} with the order of arrival, {c['nodes_plain']} without; same answers {c['same']}")


def run(tag: str) -> None:
    f = Path(paths.experiment("needs_79_65", tag, "cases.json"))
    for i, c in enumerate(json.loads(f.read_text()), 1):
        print("=" * 100)
        print(f"case {i}: game {c['g']}, the frame held at ply {c['ply']}; read back {c['back']} plies, the same side to move ({'white' if c['side'] == 0 else 'black'}); k = {c['k']} own moves")
        print("the position read back from (set this on a board):")
        print(board_text(c["state"]))
        print("the position where the frame held:")
        print(board_text(c["state_later"]))
        print(f"  rows that hold at both: {'; '.join(c['met']) or 'none'}")
        print(f"  rows the frame has later and this position lacks: {'; '.join(c['rows'])}")
        for a, row in zip(c["arrival"], c["rows"]):
            print(f"  arrival for {row}: {a['said']}, ways {a['n_ways']}, cheapest {a['moves']} move(s) at price {a['price']}")
        print(f"  arrival for the rows at once: {c['joint']['said']}, ways {c['joint']['n_ways']}, cheapest {c['joint']['moves']} move(s) at price {c['joint']['price']}")
        print(f"  all first moves of the joint ways: {' '.join(c['all_first'])}; cheapest first: {c['cheapest_first']}; the move the player made: {c['played']} ({c['n_legal']} legal moves)")
        print(f"  asked of the sound reading: {verdict_text(c['verdict'])}")
        print(f"    cause: {c['cause']}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "hand":
        hand()
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        print(__doc__)
