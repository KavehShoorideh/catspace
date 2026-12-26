"""THE LOG OF OUTCOMES: EVERY QUESTION THE LOOP BY QUESTIONS ASKED AND WHAT CAME OF IT, KEPT IN A FILE (2026-12-25, stage AO;
SYSTEM_SPEC 9, 'DERIVED FACTS', (52); Kaveh: "how do we confirm that it actually was worth looking at ... how do we feed that back
into the proposer", and his yes to a log file under the experiments folder).

WHAT IT IS. The record `reading/1` of the loop by questions already holds, for each question asked, its OUTCOME (spec (51)): the
range of the topic before and after, the width removed, whether the topic closed, whether the move in hand changed, the seconds.
A record is of one position and is gone when the caller drops it. This piece turns a record into ROWS and appends them to one file,
so that what the proposer bet and what came of it accumulates across positions. It is the data a proposer is to be judged by and
later fitted to. NOTHING READS IT INTO A DECISION: the loop does not open this file, and the plain proposer does not use it.

A ROW (`outcomes/1`, one line of JSON):
    asked=True    one question asked: at, position, proposer, round, topic, kind, about, stake (as it stood when the topic was given
                  energy; -1 not read), why (the proposer's reason for spend), question, range_before, range_after, width_removed,
                  learned_the_stake, closed, settled, hand_changed, seconds, played (the move the reading ended on), rests (whether
                  that move rests on the topic).
    asked=False   one topic the proposer never gave energy after its last question, or at all: its last word (wait, no) and the
                  reason, its range as left. This is the bet NOT to ask; no outcome stands against it, because nothing was asked.
                  Checking those bets needs a reading that asks every topic (not built).
THE LABELS OF A BET (stage AO; SYSTEM_SPEC 9, (52); Kaveh 2026-12-25: "the proper thing we need to do is label the bets; also how near
or how far something was found"). A bet is labelled by FOUR things kept apart, never merged into one word:
    found      what the answer was: range_after, closed (already there).
    contest    how the answer hung on the MOVE played (`by_questions.contest`, read off the answer's own table): rows, good, narrow,
               and the signal: positive where there was something to find whichever way it came out, negative where it could not
               have been otherwise. A clean answer that held narrowly is positive: it is clean because it was checked.
    hinges     how the answer hangs on the PAST (`hinges.py`, the kind `branches`): of the positions the game could have reached by
               one choice made otherwise, how many turn it and by how much. A position given with no moves has no past: nothing asked.
    plies      how far the reading behind it looked, and how far off the thing found is. Stable and clean at 3 plies says nothing of 5.
and beside them what the answer did HERE: hand_changed, rests (whether the move played rests on the topic). "Real" and "mattered
here" are two facts (his words: "whether it was useful in this position to search further", and "did we find something generally
useful, even if not here").
A TOPIC NOT ASKED has no answer of its own. Its label comes from a SHADOW reading of the same position by the proposer `all`, which
asks everything: `shadow`, the outcomes of the questions that were declined, `shadow_signal` (positive where one of them is), and at
the level of the position `played_by_all`, the move the shadow reading ends on. With no shadow given these are absent.
The same position read again is appended again; `latest(rows)` keeps the newest reading of each (position, proposer).

    python -m catspace.engine.outcomes read "<fen>" ["<fen>" ...] [--moves "e2e4 e7e5 ..."] [--to FILE]     read each by the loop by questions and by its shadow, append the rows
    python -m catspace.engine.outcomes summary [--from FILE]                       OBS lines: by kind of topic and question

Takes: a record of `reading/1` made by the loop by questions (`rows`), a file (`append`, `load`). Gives: rows as dicts; `summary`
prints. The file by default: `paths.experiment("engine_outcomes.jsonl")`. Who calls: a person, `tests/test_outcomes.py`.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import chess

from catspace.io import paths

FORMAT = "outcomes/1"


def default_file() -> str:
    return paths.experiment("engine_outcomes.jsonl")


def _hinge(fen: str, topic: dict, claim: str, past: dict | None) -> dict | None:
    from catspace.engine import hinges as H
    if topic.get("move") is None:
        return None
    h = H.hinges(fen, topic, claim, past=past)
    return {**h, "by": h["by"][:6]}


def rows(record: dict, at: float | None = None, shadow: dict | None = None, hinge: bool = True) -> list:
    """The rows of one record of the loop by questions (the head). `shadow`: the record of the same position read by the proposer
    `all`. `hinge` False: the positions nearby are not asked. A record of another loop: ValueError."""
    stages = record["stages"]
    slot = lambda s: (s.get("data") or {}).get("slot")
    choice = next((s for s in stages if slot(s) == "choose"), None)
    proposals = [s for s in stages if slot(s) == "propose"]
    if choice is None or not proposals:
        raise ValueError("not a record of the loop by questions: it has no proposer's stage or no choice")
    at = time.time() if at is None else at
    kind = proposals[0]["how"] if isinstance(proposals[0].get("how"), str) else None
    base = {"format": FORMAT, "at": round(at, 3), "position": record["position"]["fen"], "proposer": proposals[0]["data"].get("kind", kind),
            "played": (record.get("move") or {}).get("uci")}
    rests = set(choice["data"].get("rests_on", []))
    fen, past = record["position"]["fen"], record["position"].get("past")
    base["past"] = (past or {}).get("moves", [])
    shadowed = defaultdict(list)   # topic -> the outcomes of the shadow reading, in the order asked
    if shadow is not None:
        if shadow["position"]["fen"] != fen:
            raise ValueError("the shadow reading is of another position")
        base["played_by_all"] = (shadow.get("move") or {}).get("uci")
        for s in shadow["stages"]:
            if slot(s) == "ask":
                shadowed[s["data"]["topic"]["id"]].append(s["data"]["outcome"])
    out, verdicts, before, n = [], {}, {}, 0
    for s in stages:
        d = s.get("data") or {}
        if d.get("slot") == "propose":
            n += 1
            verdicts = d["verdicts"]
            before = {t["id"]: t for t in d["topics"]}
        elif d.get("slot") == "ask":
            o, t = d["outcome"], d["topic"]
            was = before.get(t["id"], t)
            out.append({**base, "asked": True, "round": n, "topic": t["id"], "kind": t["kind"], "about": t["about"], "stake": was["stake"],
                        "why": verdicts.get(t["id"], {}).get("why"), **{k: o[k] for k in ("question", "range_before", "range_after", "width_removed", "learned_the_stake",
                                                                                           "closed", "settled", "hand_changed", "seconds", "contest", "plies")},
                        "rests": t["id"] in rests, "hinges": _hinge(fen, t, o["question"], past) if hinge else None})
    for tid, t in before.items():   # as the topics stood at the last word of the proposer: what it declined to go on with
        if t["next"] is not None or not t["asked"]:
            v = verdicts.get(tid, {})
            out.append(row := {**base, "asked": False, "round": n, "topic": tid, "kind": t["kind"], "about": t["about"], "stake": t["stake"], "word": v.get("word"), "why": v.get("why"),
                        "questions_before": len(t["asked"]), "range": t["range"], "rests": tid in rests, "hinges": _hinge(fen, t, "stands", past) if hinge else None})
            if shadow is not None:
                more = [o for o in shadowed.get(tid, []) if o["question"] not in t["asked"]]
                signals = [(o["contest"] or {}).get("signal") for o in more]
                row["shadow"] = [{k: o[k] for k in ("question", "range_after", "closed", "contest", "plies")} for o in more]
                row["shadow_signal"] = "positive" if "positive" in signals else "negative" if "negative" in signals else None
    return out


def append(record: dict, file: str | None = None, at: float | None = None, shadow: dict | None = None, hinge: bool = True) -> list:
    """The rows of a record appended to the file; the rows."""
    got = rows(record, at, shadow, hinge)
    with open(file or default_file(), "a") as f:
        for r in got:
            f.write(json.dumps(r) + "\n")
    return got


def load(file: str | None = None) -> list:
    p = Path(file or default_file())
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def latest(got: list) -> list:
    """Of every (position, proposer), the rows of its newest reading only."""
    newest = {}
    for r in got:
        k = (r["position"], r["proposer"])
        newest[k] = max(newest.get(k, 0.0), r["at"])
    return [r for r in got if r["at"] == newest[(r["position"], r["proposer"])]]


def summary(got: list) -> list:
    """Lines to print: what was asked and what came of it, by kind of topic and question; what was declined, by kind and word."""
    got = latest(got)
    asked, declined = defaultdict(list), defaultdict(int)
    for r in got:
        if r["asked"]:
            asked[(r["kind"], r["question"])].append(r)
        else:
            declined[(r["kind"], r["word"])] += 1
    lines = [f"OBS outcomes: {len({r['position'] for r in got})} positions, {sum(r['asked'] for r in got)} questions asked, {sum(not r['asked'] for r in got)} topics left with a question not asked"]
    for (kind, q), rs in sorted(asked.items()):
        w = [r["width_removed"] for r in rs if r["width_removed"] is not None]
        sig = [(r.get("contest") or {}).get("signal") for r in rs]
        hs = [r["hinges"] for r in rs if r.get("hinges") and r["hinges"]["asked"]]
        lines.append(f"OBS asked {kind} / {q}: {len(rs)} questions, {sum(r['closed'] for r in rs)} closed the topic, {sum(r['hand_changed'] for r in rs)} changed the move in hand, "
                     f"{sum(r['learned_the_stake'] for r in rs)} learned the stake, {sum(1 for x in w if x > 0)} of {len(w)} narrowed the range, "
                     f"{sum(1 for r in rs if not r['closed'] and not r['hand_changed'] and not r['learned_the_stake'] and not (r['width_removed'] or 0))} did none of these, "
                     f"{sum(r['seconds'] for r in rs) * 1000:.2f} ms in all; THE CONTEST: {sig.count('positive')} positive, {sig.count('negative')} negative, {sig.count(None)} with no table; "
                     f"of the {sig.count(None) + sig.count('negative')} not positive {sum(1 for r, x in zip(rs, sig) if x != 'positive' and r['hand_changed'])} changed the move in hand; "
                     f"THE POSITION: {sum(1 for h in hs if h['stable'])} of {len(hs)} answers stable under every change of one unit")
    for (kind, word), k in sorted(declined.items()):
        mine = [r for r in got if not r["asked"] and r["kind"] == kind and r["word"] == word]
        sh = [r.get("shadow_signal") for r in mine if "shadow" in r]
        lines.append(f"OBS not asked {kind} / told {word}: {k} topics" + (f"; by the shadow reading that asks everything: {sh.count('positive')} positive, {sh.count('negative')} negative, {sh.count(None)} with no table" if sh else ""))
    both = {(r["position"], r["played"], r["played_by_all"]) for r in got if "played_by_all" in r}
    if both:
        lines.append(f"OBS the move played: {sum(1 for _, a, b in both if a == b)} of {len(both)} positions end on the same move as the reading that asks everything")
    return lines


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("read", "summary"):
        print(__doc__)
        return 2
    what, argv = argv[0], argv[1:]
    file, rest = None, []
    while argv:
        if argv[0] in ("--to", "--from"):
            file, argv = argv[1], argv[2:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    moves = []
    if "--moves" in rest:
        i = rest.index("--moves")
        moves, rest = rest[i + 1].split(), rest[:i] + rest[i + 2:]
    if what == "summary":
        print("\n".join(summary(load(file))))
        return 0
    if not rest:
        print(__doc__)
        return 2
    from catspace.engine import engine
    e = engine("by_questions", proposer="plain")
    everything = engine("by_questions", proposer="all")
    for fen in rest:
        fen = chess.STARTING_FEN if fen == "start" else fen
        rec = e.analyse(fen, moves=moves)
        got = append(rec, file, shadow=everything.analyse(fen, moves=moves))
        print(f"OBS {rec['position']['fen']}: {sum(r['asked'] for r in got)} questions and {sum(not r['asked'] for r in got)} topics not asked appended to {file or default_file()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
