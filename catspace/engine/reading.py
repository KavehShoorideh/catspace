"""THE READING AS A RECORD, SENT PIECE BY PIECE (2026-12-25, stage AI; moved here from experiments/explain the same day, stage AJ: the format
is the engine's, `catspace/engine/__init__.py`; SYSTEM_SPEC 9, 'DERIVED FACTS', (45), (46); Kaveh:
"do we output some sort of a structured output that can be used by some sort of a front-end UI properly?", then "piece by piece", then
"we should expect chess knowledge/vocab to be formalized in gdl or something, so we have some mapping between human concepts and machine
concepts").

What it is: the FORMAT `reading/1` and nothing else. A reading of one position by the move loop (`move_loop.Loop.turn`,
`move_loop.Analysis.read`) is a run of EVENTS, each a dict of plain values (one line of JSON each), sent as the reading goes on:
  `begin`      the position (fen, the side to move, the rules' count as fields where it is known, and `past`: the position the moves
               were counted from with the moves played since, empty where a position was given alone), the mode (analysis, or game with its
               limit in seconds), and what the reading says it does not read;
  `stage`      one stage as it ends: `name`, `seconds`, `text` (the sentence a person reads, as before), `moves` and `places` it speaks of,
               `data` (the stage's own fields), `facts` (the NAMES of the rows of the one table it was made from), `rows` (those rows and
               everything they rest on, by name, as the table holds them, nothing reworded), `words` (THE MAPPING for the kinds of fact in
               `rows`: the word a person knows, the kinds of fact that carry it, where it is defined: rule text, an operation, a Python rule)
               and `how`: `forced`, `estimate`, `both`, or `not from the table`;
  `available`  the move in hand changed: seconds since the reading began, the move, what gave it;
  `end`        the move and what chose it.
THE ONE RULE OF THE WHOLE: `fold(events)` is the record of the whole reading, and it is the only way the whole is made (`Turn.record()`
calls it), so a front end that folds the events as they come holds at the end what a reader of the whole record holds. A stage said AGAIN
under a name already said REPLACES it where it stood (the rules' count, once the plan is known to be proven); `facts` and `words` of the
record are the union over its stages.
Takes: values; `fold` a list of events. Gives: dicts. Who calls: `move_loop.py` (every stage; `--json`), `tests/test_reading.py`.
It reads no position, asks nothing and decides no move. A move is said both ways: in the board's writing (`uci`) and the game's (`san`).
Beside it, lower in the file: `game/1` (a game) and `conditionals/1` (the other side's replies read ahead, stage AQ).
NOT IN IT, said: a protocol for other programs; a server; a move in a listener's words; a stage sent before it ends (a long proof is one
event at its end, its parts seen only as changes of the move in hand).
"""
from __future__ import annotations

import re

import chess

FORMAT = "reading/1"
HOW = ("forced", "estimate", "both", "not from the table")


def move(b: chess.Board, m) -> dict:
    """A move both ways; `b` is the position it is played from."""
    m = m if isinstance(m, chess.Move) else chess.Move.from_uci(m)
    return {"uci": m.uci(), "san": b.san(m) if m and m in b.legal_moves else m.uci()}


def begin(b: chess.Board, limit: float | None, rules: dict | None, not_read: list) -> dict:
    # THE PAST (stage AP): the position the moves were counted from and the moves played since, where the board holds them; a position
    # given alone has none. What a reading is compared with had a move been played otherwise (`catspace/engine/hinges.py`) comes from here.
    past = {"from": b.root().fen(), "moves": [m.uci() for m in b.move_stack]}
    return {"format": FORMAT, "event": "begin", "position": {"fen": b.fen(), "side": "white" if b.turn else "black", "rules": rules, "past": past},
            "mode": {"kind": "analysis" if limit is None else "game", "limit_seconds": limit}, "not_read": list(not_read)}


def stage(name: str, seconds: float, text: str, moves=(), facts=(), rows: dict | None = None, words=(), **data) -> dict:
    rows = rows or {}
    hows = {rows[n]["how"] for n in facts if n in rows}
    how = HOW[3] if not hows else HOW[0] if hows == {"forced"} else HOW[2] if "forced" in hows else HOW[1]
    places = sorted({sq for n in facts if n in rows for a in rows[n]["args"] for sq in re.findall(r"[a-h][1-8]", a)})
    return {"format": FORMAT, "event": "stage", "name": name, "seconds": round(seconds, 4), "text": text, "moves": list(moves), "places": places,
            "data": data, "facts": list(facts), "rows": rows, "words": list(words), "how": how}


def available(seconds: float, mv: dict, by: str) -> dict:
    return {"format": FORMAT, "event": "available", "seconds": round(seconds, 4), "move": mv, "from": by}


def end(mv: dict | None, by: str) -> dict:
    return {"format": FORMAT, "event": "end", "move": mv, "by": by}


def fold(events: list) -> dict:
    """THE WHOLE RECORD from the events in the order they came (the head: the one rule of the whole)."""
    rec = {"format": FORMAT, "position": None, "mode": None, "move": None, "by": None, "available": [], "stages": [], "facts": {}, "words": [], "not_read": []}
    at = {}
    for e in events:
        assert e["format"] == FORMAT, e["format"]
        if e["event"] == "begin":
            rec.update(position=e["position"], mode=e["mode"], not_read=e["not_read"])
        elif e["event"] == "available":
            rec["available"].append({k: e[k] for k in ("seconds", "move", "from")})
        elif e["event"] == "stage":
            s = {k: e[k] for k in ("name", "seconds", "text", "moves", "places", "data", "facts", "how")}
            if e["name"] in at:
                rec["stages"][at[e["name"]]] = s
            else:
                at[e["name"]] = len(rec["stages"])
                rec["stages"].append(s)
            rec["facts"].update(e["rows"])
            rec["words"] += [w for w in e["words"] if w not in rec["words"]]
        elif e["event"] == "end":
            rec.update(move=e["move"], by=e["by"])
    return rec


# ---- A GAME (stage AJ): the format `game/1`. A game played on from a position is a run of lines: the events of each reading as they are
# (`reading/1`, unchanged), and between them three events of the game: `start` (the position taken in, who plays which side), `applied`
# (a legal move applied: whose, the move both ways, the position after) and `over` (the result by the rules, and why the play stopped).
GAME = "game/1"


def start(fen: str, engine_plays: list, against: str) -> dict:
    return {"format": GAME, "event": "start", "fen": fen, "engine_plays": list(engine_plays), "against": against}


def applied(by: str, mv: dict, fen_after: str, foreseen: dict | None = None) -> dict:
    """`foreseen` (stage AQ), of a move of the other side where its replies were pondered on: was it read, its place in the order."""
    return {"format": GAME, "event": "applied", "by": by, "move": mv, "fen": fen_after, "foreseen": foreseen}


def over(result: str, why: str) -> dict:
    return {"format": GAME, "event": "over", "result": result, "why": why}


def fold_game(events: list) -> dict:
    """THE WHOLE GAME from its lines in the order they came: the moves, each move of the engine with the record of the reading it came
    from (`fold` of the reading's events), the result. Made no other way (`Engine.play` gives this)."""
    rec = {"format": GAME, "fen": None, "engine_plays": [], "against": None, "moves": [], "result": None, "why": None}
    held = []
    for e in events:
        if e["format"] == FORMAT:
            held.append(e)
        elif e["event"] == "start":
            rec.update(fen=e["fen"], engine_plays=e["engine_plays"], against=e["against"])
        elif e["event"] == "applied":
            rec["moves"].append({"by": e["by"], "move": e["move"], "fen": e["fen"], "reading": fold(held) if held and e["by"] == "engine" else None, "foreseen": e.get("foreseen")})
            held = []
        elif e["event"] == "over":
            rec.update(result=e["result"], why=e["why"])
    return rec


# ---- CONDITIONALS (stage AQ; SYSTEM_SPEC 9, 'DERIVED FACTS', (54)): the format `conditionals/1`. While the other side is to move, the
# position after each of its replies is read; each is an event `conditional` as it is read: `rank` (its place in the order the replies
# were read), `if` (their move both ways), `then` (our move there, or None with `over` where the game ends), `keeps` (what our move
# keeps by what was read, in pawns), `rests_on` (the topics of that reading), `questions` (asked now: 0 where the position was known),
# `known_before`, `seconds`, `fen` (the position after their move) and `text`. The whole is made by `fold_conditionals` and no other way.
CONDITIONALS = "conditionals/1"


def conditional(rank: int, if_mv: dict, then_mv: dict | None, over: str | None, keeps, rests_on: list, questions: int, known_before: bool, seconds: float, fen: str) -> dict:
    text = f"if {if_mv['san']}, " + (f"the game is over ({over})" if then_mv is None else f"then {then_mv['san']}" + ("" if keeps is None else f" (it keeps {keeps})"))
    return {"format": CONDITIONALS, "event": "conditional", "rank": rank, "if": if_mv, "then": then_mv, "over": over, "keeps": keeps, "rests_on": list(rests_on),
            "questions": questions, "known_before": known_before, "seconds": round(seconds, 4), "fen": fen, "text": text}


def fold_conditionals(b: chess.Board, order: str, conditionals: list, of: int, done: str, seconds: float) -> dict:
    return {"format": CONDITIONALS, "position": {"fen": b.fen(), "side": "white" if b.turn else "black", "past": {"from": b.root().fen(), "moves": [m.uci() for m in b.move_stack]}},
            "order": order, "conditionals": list(conditionals), "read": len(conditionals), "of": of, "done": done, "seconds": round(seconds, 4)}
