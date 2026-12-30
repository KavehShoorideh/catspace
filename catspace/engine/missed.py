"""WHERE THE TACTICAL READING FAILS ON PUZZLES: EVERY PUZZLE THE ENGINE GETS WRONG, SORTED BY WHAT THE THREATS READER SAYS OF THE ANSWER
(2026-12-29, roadmap R7 step 2; SYSTEM_SPEC 9, 'DERIVED FACTS', (80); Kaveh: "When there are tactics, if we do good, that's a good place").

What it is: a reading of the rows the standing measure keeps (`measure.py`, `puzzles.jsonl`). It decides no move and nothing reads it
into a decision. For every puzzle that is wrong, at the decision where our move first parts from the solution, the answer (the solution's
move there) is put to the pieces the engine itself decides with, and the puzzle is sorted by what they say (`KINDS`, in this order):
  `seen, not chosen`        the reader gives the answer a worth at least that of the move the engine played: the reading had it and
                            the choice went elsewhere. THE WORTH is counted as the loop's kind `taken` counts it (`by_questions.Taken`):
                            what the move takes off the board and what it forces, less the larger of what they obtain at once after
                            it and what they force after it;
  `seen smaller`            the reader gives the answer a worth above nothing, below the move played;
  `a threat a reply meets`  the answer is in the reader's rows as a threat (order 1), with nothing forced: some reply meets it, in its eyes;
  `loses, in its eyes`      after the answer the reader has them obtain or force more than the answer wins: a sacrifice it does not see through;
  `not a threat`            the answer is in no row of the reader and it has nothing follow it: a quiet move, to this reader.
HOW FAR THE READER IS ASKED HERE IS HOW FAR THE LOOP ASKS IT (mended after the review of 2026-12-29, which found the first table asked
a move further than the loop does and so said `seen` of answers the reading never had): what a move of ours forces is read to
as many of our own moves as the default of the slot `how_far` says (`OURS`; the question `holds`), and what they force after it to `THEIRS` of theirs (two, as the loop
asks every move it reads; the move in hand alone is asked three, and an answer is not asked so here). Beside the kind, ONE MOVE FURTHER: whether the answer is worth more where what it forces is read
to `FURTHER` of our own moves (the line `OBS MISSED one move further`): what a deeper question of our own forcing moves would add.
Also: HOW LONG THE SOLUTION STILL IS at that decision (our moves left, the answer counted), whether the answer takes, checks or is
quiet, and what the whole line wins in material (by the standard worths; `mate` where it mates). A solution longer than
`FURTHER` of our moves is past any of these readings.

    python -m catspace.engine.missed [DIR]      OBS lines; DIR holds `puzzles.jsonl` (the folder of the standing measure where none is given)

`sort_one(row) -> dict | None`; `lines(rows) -> [str]`. Takes: the rows of the measure. Gives: OBS lines, and one line a puzzle.
Who calls: a person, after the measure; `tests/test_missed.py`. Asks the threats reader (`lambda_search.threats`, `by_questions.after_move`);
no outside program.
INVENTED, named: `THEIRS` (their own moves read after our move, as the loop asks a move it reads: two); `FURTHER` (our own moves
of the deeper question tried beside: one more than the loop asks).
NOT IN IT, said: why the choice went elsewhere where the answer was seen (the record of that reading says; replay the position with
`python -m catspace.engine analyse`); a second run (one run: directions, not verdicts).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import chess

from catspace.engine import lambda_search as LS
from catspace.engine import measure as M
from catspace.engine import right_trace as RT
from catspace.engine.by_questions import after_move

from catspace.engine import by_questions as BQ

OURS = BQ.FURTHER_KINDS[BQ.FURTHER[0]]().ours(None)   # our own moves the loop reads what a forcing move of ours forces to: the default of the slot `how_far`
THEIRS, FURTHER = 2, OURS + 1   # INVENTED (the head): `FURTHER` one more than the loop asks
KINDS = ("seen, not chosen", "seen smaller", "a threat a reply meets", "loses, in its eyes", "not a threat")


def worth_of(board: chess.Board, uci: str, ours: int = OURS) -> dict:
    """What the reader says of our move `uci` at `board`, what it forces read to `ours` of our own moves:
    {"takes", "at_once", "forced", "stake", "in_rows", "they_take", "worth"} (the head)."""
    rows = [r for r in LS.threats(board.fen(), board.turn, order=1, moves=ours, replies=True)["rows"] if r["move"] == uci]
    at_once = max([r["stake"] for r in rows if r["order"] == 0], default=0)
    forced = max([r["forced"] or 0 for r in rows if r["order"] == 1], default=0)
    stake = max([r["stake"] for r in rows if r["order"] == 1], default=0)
    a = after_move(board, uci, 1, THEIRS)
    back = 0 if a["mates"] else max(a["lost"], a.get("forced", 0))
    takes = LS.taken(board, chess.Move.from_uci(uci))
    # as `by_questions.Taken`: what it keeps, and beside it (never added) what it was shown to force, the larger
    keeps = takes - back
    worth = LS.MATE if a["mates"] or forced >= LS.MATE else max(keeps, forced) if forced > 0 else keeps
    return {"takes": takes, "at_once": at_once, "forced": forced, "stake": stake, "in_rows": bool(rows), "they_take": back, "worth": worth}


def sort_one(row: dict) -> dict | None:
    """One wrong puzzle of the measure's rows, sorted (the head); None where it is right, an error, or has no decision."""
    if row.get("right") or row.get("error") or not row.get("decisions"):
        return None
    ms, k = row["moves"].split(), len(row["decisions"]) - 1
    b = chess.Board(row["fen"])
    for u in ms[:1 + 2 * k]:
        b.push_uci(u)
    d = row["decisions"][k]
    want, got = d["want"], d["move"]
    us, start = b.turn, RT.material(b, b.turn)
    w, g = worth_of(b, want), (worth_of(b, got) if got else {"worth": 0})
    deeper = worth_of(b, want, FURTHER)["worth"]
    m = chess.Move.from_uci(want)
    what = "takes" if b.is_capture(m) else "checks" if b.gives_check(m) else "quiet"
    end = b.copy()
    for u in ms[1 + 2 * k:]:
        end.push_uci(u)
    wins = "mate" if end.is_checkmate() else RT.material(end, us) - start
    kind = ("seen, not chosen" if w["worth"] > 0 and w["worth"] >= g["worth"] else "seen smaller" if w["worth"] > 0
            else "loses, in its eyes" if w["worth"] < 0 else "a threat a reply meets" if w["in_rows"] else "not a threat")
    return {"id": row["id"], "rating": row["rating"], "kind": kind, "ours_left": (len(ms) - 1 - 2 * k + 1) // 2, "answer": what, "wins": wins,
            "want": b.san(m), "got": b.san(chess.Move.from_uci(got)) if got else None, "reader": w, "played_worth": g["worth"], "further": deeper, "more_further": deeper > max(w["worth"], g["worth"]), "fen": b.fen(), "decision": k + 1}


def lines(rows: list) -> list:
    got = [x for x in (sort_one(r) for r in rows) if x]
    out = [f"OBS MISSED puzzles: {len(rows)} rows, {len(got)} wrong and sorted; what our move forces read to {OURS} of our moves, what they force after it to {THEIRS} of theirs"]
    kinds = Counter(x["kind"] for x in got)
    out.append("OBS MISSED by what the reader says of the answer: " + "; ".join(f"{k} {kinds[k]}" for k in KINDS))
    more = Counter(x["kind"] for x in got if x["more_further"])
    out.append(f"OBS MISSED one move further (what the answer forces read to {FURTHER} of our moves): the answer is then worth more than it was and than the move played in {sum(more.values())}: "
               + "; ".join(f"{k} {more[k]}" for k in KINDS))
    far = lambda x: f"within {OURS} of our moves" if x["ours_left"] <= OURS else f"within {FURTHER}" if x["ours_left"] <= FURTHER else f"longer than {FURTHER}"
    for name, key in (("by the moves of ours the solution still needs", lambda x: f"{min(x['ours_left'], 4)}{' or more' if x['ours_left'] >= 4 else ''}"),
                      ("by what the answer is", lambda x: x["answer"]), ("by the length of the solution", far)):
        c = Counter((key(x), x["kind"]) for x in got)
        for v in sorted({a for a, _ in c}):
            out.append(f"OBS MISSED {name}, {v}: " + "; ".join(f"{k} {c[v, k]}" for k in KINDS) + f"; in all {sum(c[v, k] for k in KINDS)}")
    c = Counter(("mate" if x["wins"] == "mate" else "3 or more" if x["wins"] >= 3 else "1 or 2" if x["wins"] >= 1 else "nothing or less", x["kind"]) for x in got)
    for v in ("mate", "3 or more", "1 or 2", "nothing or less"):
        out.append(f"OBS MISSED by the material the whole line wins, {v}: " + "; ".join(f"{k} {c[v, k]}" for k in KINDS) + f"; in all {sum(c[v, k] for k in KINDS)}")
    for x in sorted(got, key=lambda x: (KINDS.index(x["kind"]), x["ours_left"], x["rating"])):
        r = x["reader"]
        out.append(f"OBS MISSED puzzle {x['id']} (rating {x['rating']}), decision {x['decision']}: {x['kind']}; the answer {x['want']} ({x['answer']}; {x['ours_left']} of our moves left; the line wins {x['wins']}); "
                   f"the reader: it takes {r['takes']}, forces {r['forced']}, at stake {r['stake']}, they get back {r['they_take']}, worth {r['worth']} (one move further {x['further']}); played {x['got']} (worth {x['played_worth']}); {x['fen']}")
    return out


def main(argv: list) -> int:
    folder = argv[0] if argv else M.folder()
    with open(os.path.join(folder, "puzzles.jsonl")) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    print("\n".join(lines(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
