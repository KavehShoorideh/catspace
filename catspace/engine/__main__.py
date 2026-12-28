"""THE ENGINE'S COMMAND LINE (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); the head of `catspace/engine/__init__.py`).

    python -m catspace.engine analyse "<fen>" [--moves "e2e4 e7e5 ..."] [--loop by_questions|as_built] [--seconds S] [--json]
    python -m catspace.engine play "<fen>" [--loop ...] [--against self|stdin|stockfish] [--seconds S] [--most N] [--json]
    python -m catspace.engine ponder "<fen>" [--moves "..."] [--seconds S] [--json]     the side to move is the OTHER side: its replies read ahead
    python -m catspace.engine slots

Takes: a position (FEN; `start` is the game's own first position), and with `--moves` the moves played from it, so that the position read
is the one after them and its past is known. Gives: by default lines a person reads, one a stage, a change of the
move in hand, a move applied; with `--json` every event as one line of JSON as it comes (`reading/1`, `game/1`), and nothing else.
With no `--loop` the engine is the loop by questions (`interface.DEFAULT`). `slots` prints the slots of the loop by questions and what exists for each. Against `stdin` a move is typed in the board's writing (e2e4).
It calls `Engine` and nothing else. Who calls: a person, a front end that reads the lines.
"""
from __future__ import annotations

import json
import sys

import chess

from catspace.engine import SLOTS, engine
from catspace.engine.interface import DEFAULT, MOST, SECONDS


def said(e: dict) -> str | None:
    """One event as a line a person reads."""
    k = e["event"]
    if k == "begin":
        return f"-- {e['position']['side']} to move, {e['mode']['kind']} mode: {e['position']['fen']}"
    if k == "stage":
        return f"   {e['name']}: {e['text']}" + (f"   [{e['how']}, {len(e['facts'])} facts]" if e["facts"] else "") + (f" [{e['seconds']:.1f} s]" if e["seconds"] >= 0.1 else "")
    if k == "available":
        return f"   .. in hand at {e['seconds']:.2f} s: {e['move']['san']} ({e['from']})"
    if k == "end":
        return f"=> {e['move']['san'] if e['move'] else 'no move'} ({e['by']})"
    if k == "start":
        return f"GAME from {e['fen']}; the engine plays {' and '.join(e['engine_plays'])}, against {e['against']}"
    if k == "applied":
        f = e.get("foreseen")
        return f"## {e['by']} played {e['move']['san']}" + ("" if not f else f"   [{'read ahead' if f['read'] else 'not read ahead'}: place {f['rank'] + 1} of {f['of']}]")
    if k == "conditional":
        return f"   ?? {e['text']}" + ("   [known already]" if e["known_before"] else f"   [{e['questions']} questions]")
    if k == "over":
        return f"GAME OVER: {e['result']} ({e['why']})"
    return None


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("analyse", "play", "slots", "ponder"):
        print(__doc__)
        return 2
    what, argv = argv[0], argv[1:]
    if what == "slots":
        for name, s in SLOTS.items():
            print(f"{name}: {s['state']}\n   takes: {s['takes']}\n   gives: {s['gives']}\n   exists: {s['exists']}\n   kinds: {', '.join(s['kinds']) or 'none'}\n   "
                  + (f"a kind from outside: the option `{s['option']}`, an object of `{s['contract']}`" if s["given"] else "a kind from outside: not yet, one kind inside the loop")
                  + f"\n   where: {', '.join(s['where'])}")
        return 0
    opt = {"--seconds": None, "--against": "self", "--most": str(MOST), "--loop": DEFAULT, "--moves": ""}
    as_json, rest = False, []
    while argv:
        if argv[0] == "--json":
            as_json, argv = True, argv[1:]
        elif argv[0] in opt:
            opt[argv[0]], argv = argv[1], argv[2:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    if len(rest) != 1:
        print(__doc__)
        return 2
    fen = chess.STARTING_FEN if rest[0] == "start" else rest[0]
    chess.Board(fen)   # a position that is not one fails here, before anything is read

    def out(e: dict) -> None:
        line = json.dumps(e) if as_json else said(e)
        if line is not None:
            print(line, flush=True)

    seconds = None if opt["--seconds"] is None else float(opt["--seconds"])
    if what == "analyse":
        engine(opt["--loop"]).analyse(fen, seconds, out, moves=opt["--moves"].split())
    elif what == "ponder":   # the side to move is the OTHER side: its replies read ahead (the loop by questions)
        got = engine("by_questions").take(fen, opt["--moves"].split()).ponder(seconds, out)
        if not as_json:
            print(f"== {got['read']} of {got['of']} replies read in {got['seconds']:.2f} s ({got['done']})")
    else:
        engine(opt["--loop"]).play(fen, opt["--against"], SECONDS if seconds is None else seconds, int(opt["--most"]), on_event=out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
