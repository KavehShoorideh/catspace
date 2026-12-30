"""IS THE ADVICE GOOD: EACH SAYING BESIDE WHAT THE OUTSIDE PROGRAM SAYS OF THE MOVES THAT FOLLOW IT (2026-12-28, roadmap R8, its first `done
when`; SYSTEM_SPEC 9, 'DERIVED FACTS', (73) and (74); requirement of (58): "the advice shown true by nothing"). A measurement in sleep; it decides
no move.

WHAT IS MEASURED. A saying of `rules/derived/chess_advice.gdl` SPEAKS to the side to move at a position (`advised`) and asks for a word to be more,
fewer or held (`seeks`). A move SERVES it, HURTS it or leaves it as it was (`plans.Advice._moved`, the reader play uses, not written again). THE
LOSS of a move is the best expected score of the position less the move's, by the outside program (`leads_to.py`'s kept rows; nothing is asked
anew). THE COMPARISON IS INSIDE ONE POSITION, as in `leads_to.py`: the moves that serve the saying against the moves of the same position that do
not (and, apart, the moves that hurt it against those that do not); a position with only one of the two says nothing and is not counted. One number
a position (the mean loss of the one less the mean loss of the other), the mean of that over positions, its standard error with the game as the unit, and the
same in each half of the games (by the game's number): a line is read as LOWER LOSS or HIGHER LOSS only where the mean is past `SAYINGS_ERRORS`
standard errors and of one sign in both halves; otherwise it is NOT TOLD APART.
THREE SETS OF MOVES: `quiet` (no taking, no check, no promotion: the rows of `leads_to.py`), `quiet safe` (those that leave no more of the mover's
units to be taken: `leads_to.safe`), and `all` (with the loud moves, where the kept rows hold them: rows since 2026-12-28).
BESIDE IT: how often the move the person played serves the saying, against the share of the position's moves that do (do strong players follow it).

REUSED, searched first (AGENTS rule 13; `piece_index search saying good harm calibration served`: nothing measured a saying): `plans.Advice` (the
sayings that speak, the count of a word's rows, served or hurt), `leads_to.kept` and `leads_to.safe`, `budget`.
INTERFACE (written before the body).
  `marks(fen, moves) -> (speak, [{saying: +1 or -1}])`   the sayings that speak to the side to move at `fen`, and for each move (uci) those it serves
                                        or hurts, AS THE PLANNER COUNTS IT (a saying that speaks there, or that the move
                                        makes speak: mended 2026-12-29 after the review; before, only those that speak there).
  `table(rows) -> {(saying, kind, set): {...}}`   `rows`: what `_position` gives; `kind` in `served`, `hurt`; `set` in `SETS`.
  `verdict(cell) -> str`                `lower loss`, `higher loss`, `not told apart`, or `too few`.
  `shown(table) -> {"served": [...], "hurt": [...]}`   the sayings told apart the good way. `margin(marks, kept)`; `order_test(rows, kept, set)`:
                                        inside one position, the moves of the greatest margin against the others. `... sayings choose [cut]`: the
                                        sayings shown on the games numbered below `cut`, the order they give read on the games held out,
                                        written to `SHOWN_FILE` (`rules/derived/chess_advice_shown.json`, which `plans.Shown` reads at play).
                                        `pick_test(rows, kept, set)`: the moves `kept` puts first less the moves every saying counted one puts
                                        first, the same position. `weighed(table)`: `shown` with each saying's size as its weight (a candidate).
                                        `... sayings again`: the table again from the marks kept (`MARKS`).
  `waits(moves) -> [(saying, still, speaks)]`   CAN A GOAL WAIT: over one game, a saying a move could have served and the move played did not: is
                                        it still served by some move at the side's next turn. `... sayings wait [games]` prints the table and keeps
                                        it in `paths.experiment("explain", "sayings_wait.json")`. Needs no outside program.
  `python -m catspace.engine.explain.sayings [name]`   reads the positions `leads_to` kept under `name`, prints OBS lines and the table, keeps it in
                                        `paths.experiment("explain", "sayings.json")`; `print` shows it again.
Takes: the kept rows of `leads_to.py`. Gives: a table, saying by saying, with the count of positions each line rests on. Who calls: a person;
the list `choose` writes (`SHOWN_FILE`, under `rules/derived/`) is read by `plans.Shown` at play. Else writes only under `artifacts/`.
`--planner steps` (roadmap R6 step 3): the same table with the sayings read as the kind `steps` reads them, so with the three ways
`plans.Advice` does not read (`attack`, `advance`, `nearer`); kept beside the first as `sayings_steps.json` and `sayings_marks_steps.jsonl`.
NOT IN IT, named: `choose` and the list of sayings shown are of `advice`'s reading alone; a saying followed over several moves (one move is
read: a saying whose word cannot move in one move is never served here); a context beside the saying speaking; the worth over whole games.
"""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool

import chess

from catspace.engine import budget, plans
from catspace.engine.explain import leads_to as LT
from catspace.engine.explain import limits as L
from catspace.io import paths

SHOWN_FILE = "rules/derived/chess_advice_shown.json"   # THE SAYINGS SHOWN GOOD, made by `choose`; read by `plans.Shown`
MARKS = "sayings_marks.jsonl"   # under `paths.experiment("explain", ...)`: one line a position, what `_position` gives
SETS = ("quiet", "quiet safe", "all")
KINDS = ("served", "hurt")
_ADVICE = None
PLANNER = "advice"   # the kind whose reading of a saying is measured (`--planner steps`: with the ways `advance`, `nearer`, `attack`)


def _as(kind: str) -> None:
    """The kind of the planner whose marks are read, set in this process (a worker's first call)."""
    global PLANNER, _ADVICE
    if kind not in ("advice", "steps"):
        raise ValueError(f"the sayings are read by `advice` or by `steps`, not `{kind}`")
    PLANNER, _ADVICE = kind, None


def _advice() -> plans.Advice:
    global _ADVICE
    if _ADVICE is None:
        _ADVICE = plans.planner(PLANNER)
    return _ADVICE


def marks(fen: str, moves: list) -> tuple[list, list]:
    a, b = _advice(), chess.Board(fen)
    a._set(b, b.turn)
    speak = sorted(g[0] for g in a._goals)
    out = []
    for u in moves:
        x = b.copy(stack=False)
        x.push(chess.Move.from_uci(u))
        out.append({e[0]: e[5] for e in a._each(x) if e[5]})   # as the planner counts (`Advice._each`): also a saying the move makes speak
    return speak, out


def _position(r) -> dict:
    """One kept row of `leads_to.py` (or its line of text) to: the sayings that speak, and each move as (set it is in, loss, {saying: +1 or -1},
    is it the move played)."""
    if isinstance(r, str):
        r = json.loads(r)
    quiet, loud = r["moves"], r.get("loud", [])
    speak, got = marks(r["fen"], [m["move"] for m in quiet + loud])
    moves = [("quiet safe" if LT.safe(m) else "quiet") if i < len(quiet) else "all" for i, m in enumerate(quiet + loud)]
    return {"game": r["game"], "speak": speak, "loud_kept": "loud" in r,
            "moves": [(s, r["best"] - m["expected"], g, m["move"] == r["played"]) for s, m, g in zip(moves, quiet + loud, got)]}


def _in(which: str, of: str) -> bool:
    """is a move of the set `of` among the moves the set `which` compares"""
    return of == "quiet safe" or (which != "quiet safe" and of == "quiet") or which == "all"


def table(rows: list) -> dict:
    cells: dict = {}
    for r in rows:
        for which in SETS:
            if which == "all" and not r["loud_kept"]:
                continue
            ms = [m for m in r["moves"] if _in(which, m[0])]
            # a saying that speaks here, or that some move here makes speak (the planner counts both: `Advice._each`; the review of 2026-12-29)
            for a in sorted(set(r["speak"]) | {x for m in ms for x in m[2]}):
                for kind, sign in zip(KINDS, (1, -1)):
                    c = cells.setdefault((a, kind, which), {"speaks": 0, "diffs": [[], []], "by_game": {}, "near": [0.0, 0.0], "played": 0, "played_of": 0, "share": 0.0})
                    c["speaks"] += a in r["speak"]
                    yes = [m for m in ms if m[2].get(a) == sign]
                    no = [m for m in ms if m[2].get(a) != sign]
                    if not yes or not no:
                        continue
                    c["diffs"][r["game"] % 2].append(sum(m[1] for m in yes) / len(yes) - sum(m[1] for m in no) / len(no))
                    c["by_game"].setdefault(r["game"], []).append(c["diffs"][r["game"] % 2][-1])
                    c["near"][0] += sum(m[1] <= L.QUIET_NEAR[0] for m in yes) / len(yes)
                    c["near"][1] += sum(m[1] <= L.QUIET_NEAR[0] for m in no) / len(no)
                    if any(m[3] for m in ms):
                        c["played_of"] += 1
                        c["played"] += any(m[3] for m in yes)
                        c["share"] += len(yes) / len(ms)
    out = {}
    for key, c in cells.items():
        d = c["diffs"][0] + c["diffs"][1]
        n = len(d)
        mean = sum(d) / n if n else 0.0
        # THE GAME IS THE UNIT (the review of 2026-12-28; the gate's rule): the positions of one game are not independent cases, so the error
        # is taken over the games' sums of differences from the mean, not over positions.
        g = len(c["by_game"])
        se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in v) ** 2 for v in c["by_game"].values())) / n if g > 1 else 0.0
        half = [sum(h) / len(h) if h else 0.0 for h in c["diffs"]]
        out[key] = {"speaks": c["speaks"], "positions": n, "mean": mean, "se": se, "halves": half, "half_positions": [len(h) for h in c["diffs"]], "games": g,
                    "near_yes": c["near"][0] / n if n else 0.0, "near_no": c["near"][1] / n if n else 0.0,
                    "played": c["played"] / c["played_of"] if c["played_of"] else 0.0, "by_chance": c["share"] / c["played_of"] if c["played_of"] else 0.0,
                    "played_of": c["played_of"]}
    return out


def verdict(c: dict) -> str:
    if c["positions"] < L.SAYINGS_LEAST:
        return "too few"
    told = abs(c["mean"]) > L.SAYINGS_ERRORS * c["se"] and c["halves"][0] * c["halves"][1] > 0
    return "not told apart" if not told else "lower loss" if c["mean"] < 0 else "higher loss"


def show(t: dict) -> None:
    for which in SETS:
        for kind in KINDS:
            got = sorted(((a, c) for (a, k, w), c in t.items() if k == kind and w == which), key=lambda x: x[1]["mean"])
            if not got:
                continue
            print(f"\nOBS sayings, the moves that have {kind} the saying against the other moves of the same position, among `{which}` moves. Loss in "
                  f"hundredths of expected score; a line is told apart past {L.SAYINGS_ERRORS} standard errors with one sign in both halves; at least "
                  f"{L.SAYINGS_LEAST} positions")
            print(f"  {'saying':36} {'speaks':>7} {'both':>6} {'loss diff':>9} {'se':>5} {'half 0':>7} {'half 1':>7} {'near yes':>8} {'near no':>8} "
                  f"{'played':>7} {'chance':>7}  reading")
            for a, c in got:
                print(f"  {a:36} {c['speaks']:7d} {c['positions']:6d} {100 * c['mean']:+9.2f} {100 * c['se']:5.2f} {100 * c['halves'][0]:+7.2f} "
                      f"{100 * c['halves'][1]:+7.2f} {c['near_yes']:8.3f} {c['near_no']:8.3f} {c['played']:7.3f} {c['by_chance']:7.3f}  {verdict(c)}")


def shown(tb: dict, which: str = "quiet safe") -> dict:
    """THE SAYINGS SHOWN GOOD, from a table: {"served": [sayings whose serving moves lose less], "hurt": [sayings whose hurting moves lose more]},
    each told apart by `verdict`, among the moves of the set `which`."""
    return {"served": sorted(a for (a, k, w), c in tb.items() if k == "served" and w == which and verdict(c) == "lower loss"),
            "hurt": sorted(a for (a, k, w), c in tb.items() if k == "hurt" and w == which and verdict(c) == "higher loss")}


def margin(g: dict, kept: dict | None) -> float:
    """The margin of a move from its marks `g` ({saying: +1 or -1}): the sayings served less the sayings hurt, each one (`plans.Advice`); with
    `kept` (what `shown` gives) only a saying shown good where served counts as served, and only one shown bad where hurt counts as hurt."""
    if kept is None:
        return sum(g.values())
    w = kept.get("weight") if kept.get("weighed") else None   # {saying: {"served": size, "hurt": size}}: the size of the loss told apart, in place of one (`weighed`)
    return (sum(w[a]["served"] if w else 1 for a, d in g.items() if d > 0 and a in kept["served"])
            - sum(w[a]["hurt"] if w else 1 for a, d in g.items() if d < 0 and a in kept["hurt"]))


def weighed(tb: dict, which: str = "quiet safe") -> dict:
    """THE SAYINGS SHOWN, EACH WITH THE SIZE IT WAS SHOWN AT: what `shown` gives and, as its weight, the size of the mean loss difference of the
    same table (served: how much less the serving moves lose; hurt: how much more the hurting moves lose). A candidate, measured beside `shown`."""
    k = shown(tb, which)
    return {**k, "weighed": True, "weight": {a: {x: abs(tb[(a, x, which)]["mean"]) for x in KINDS if a in k[x]} for a in set(k["served"]) | set(k["hurt"])}}


def order_test(rows: list, kept: dict | None, which: str = "quiet safe") -> dict:
    """DOES THE MARGIN ORDER MOVES WELL: inside one position, the mean loss of the moves of the greatest margin less the mean loss of the others
    (a position whose moves all have one margin says nothing). The game is the unit of the error."""
    by_game, near, n = {}, [0.0, 0.0], 0
    for r in rows:
        ms = [(margin(m[2], kept), m[1]) for m in r["moves"] if _in(which, m[0])]
        if not ms:
            continue
        top = max(x[0] for x in ms)
        yes, no = [x[1] for x in ms if x[0] == top], [x[1] for x in ms if x[0] != top]
        if not no:
            continue
        by_game.setdefault(r["game"], []).append(sum(yes) / len(yes) - sum(no) / len(no))
        near[0] += sum(x <= L.QUIET_NEAR[0] for x in yes) / len(yes)
        near[1] += sum(x <= L.QUIET_NEAR[0] for x in no) / len(no)
        n += 1
    d = [x for v in by_game.values() for x in v]
    mean, g = (sum(d) / n if n else 0.0), len(by_game)
    se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in v) ** 2 for v in by_game.values())) / n if g > 1 else 0.0
    return {"positions": n, "of": len(rows), "games": g, "mean": mean, "se": se, "near_top": near[0] / n if n else 0.0, "near_rest": near[1] / n if n else 0.0}


def pick_test(rows: list, kept: dict, which: str = "quiet safe") -> dict:
    """ONE ORDER AGAINST THE OTHER, POSITION BY POSITION: the mean loss of the moves of the greatest margin by the sayings `kept`, less that of
    the moves of the greatest margin by every saying counted one, inside the same position (where all moves have one margin, all are the
    greatest). Below zero: `kept` picks moves that lose less. The game is the unit of the error."""
    by_game, n, same = {}, 0, 0
    for r in rows:
        ms = [(margin(m[2], kept), margin(m[2], None), m[1]) for m in r["moves"] if _in(which, m[0])]
        if not ms:
            continue
        ta, tb = max(x[0] for x in ms), max(x[1] for x in ms)
        a, b = [x[2] for x in ms if x[0] == ta], [x[2] for x in ms if x[1] == tb]
        same += [x[0] == ta for x in ms] == [x[1] == tb for x in ms]
        by_game.setdefault(r["game"], []).append(sum(a) / len(a) - sum(b) / len(b))
        n += 1
    mean, g = (sum(x for v in by_game.values() for x in v) / n if n else 0.0), len(by_game)
    se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in v) ** 2 for v in by_game.values())) / n if g > 1 else 0.0
    return {"positions": n, "same": same, "games": g, "mean": mean, "se": se}


def choose(cut: int) -> None:
    """`... sayings choose [cut]`: the sayings shown good on THE CHOOSING GAMES (the games numbered below `cut`), and the order they give among
    moves read on the games held out (the rest; how many times they were read is said where the numbers are written), beside the order of every saying counted one. Writes `SHOWN_FILE`."""
    with open(paths.experiment("explain", MARKS)) as f:
        rows = [json.loads(line) for line in f]
    fit, held = [r for r in rows if r["game"] < cut], [r for r in rows if r["game"] >= cut]
    tb = table(fit)
    kept, by_size = shown(tb), weighed(tb)
    print(f"OBS sayings choose: {len(fit)} positions of {len({r['game'] for r in fit})} choosing games (numbered below {cut}), {len(held)} positions of "
          f"{len({r['game'] for r in held})} games held out; told apart among `quiet safe` moves on the choosing games, past {L.SAYINGS_ERRORS} standard "
          f"errors (the game the unit) with one sign in both halves and {L.SAYINGS_LEAST} positions or more")
    print(f"OBS sayings choose: SERVED and shown to lose less, {len(kept['served'])}: {', '.join(kept['served'])}")
    print(f"OBS sayings choose: HURT and shown to lose more, {len(kept['hurt'])}: {', '.join(kept['hurt'])}")
    against = sorted(a for (a, k, w), c in tb.items() if k == "served" and w == "quiet safe" and verdict(c) == "higher loss")
    print(f"OBS sayings choose: SERVED and shown to lose MORE (left out, and marked), {len(against)}: {', '.join(against)}")
    for label, rs in (("the choosing games", fit), ("THE GAMES HELD OUT", held)):
        for which in SETS:
            for kind, k in (("every saying one (`advice`)", None), ("the sayings shown (`shown`)", kept), ("shown, by size (`weighed`)", by_size)):
                o = order_test(rs, k, which)
                print(f"OBS sayings order | {label} | {which:10} | {kind:28} | positions {o['positions']} of {o['of']} | the moves of the greatest margin less "
                      f"the others, loss in hundredths {100 * o['mean']:+.2f} (se {100 * o['se']:.2f}, {o['games']} games) | near the best {o['near_top']:.3f} "
                      f"against {o['near_rest']:.3f}")
        for which in SETS:
            for name, k in (("shown", kept), ("weighed", by_size)):
                o = pick_test(rs, k, which)
                print(f"OBS sayings pick | {label} | {which:10} | the moves `{name}` puts first less the moves `advice` puts first, the same position: loss in "
                      f"hundredths {100 * o['mean']:+.2f} (se {100 * o['se']:.2f}, {o['games']} games, {o['positions']} positions; in {o['same']} the two put the same moves first)")
    with open(paths.REPO_ROOT / SHOWN_FILE, "w") as f:
        json.dump({"made_by": "python -m catspace.engine.explain.sayings choose", "choosing_games_below": cut, "choosing_positions": len(fit),
                   "set": "quiet safe", "errors": L.SAYINGS_ERRORS, "least": L.SAYINGS_LEAST, "served": kept["served"], "hurt": kept["hurt"],
                   "served_against": against, "weight": by_size["weight"],
                   "rows": {f"{a}|{k}": {x: c[x] for x in ("positions", "games", "mean", "se", "halves")} for (a, k, w), c in sorted(tb.items()) if w == "quiet safe"}},
                  f, indent=1)
        f.write("\n")


def waits(moves: list, first: int = L.FIRST_PLY) -> list:
    """CAN A GOAL WAIT (roadmap R6, what (74) left to test). Over one game: at a turn where a saying speaks, some legal move serves it and
    the move played does not, is it still served by some move at the same side's next turn. Gives [(saying, still served by some move
    there, still speaks there)]."""
    b, at, out = chess.Board(), {}, []   # at[ply] = (the sayings that speak, those some legal move serves, those the move played serves)
    for i, m in enumerate(moves):
        if i >= first:
            legal = [x.uci() for x in b.legal_moves]
            speak, got = marks(b.fen(), legal)
            can = {a for g in got for a, d in g.items() if d > 0}
            did = {a for a, d in got[legal.index(m.uci())].items() if d > 0}
            if i - 2 in at:
                _, was_can, was_did = at.pop(i - 2)
                out += [(a, a in can, a in speak) for a in sorted(was_can - was_did)]
            at[i] = (speak, can, did)
        b.push(m)
    return out


def _waits(text: str) -> list:
    return waits([chess.Move.from_uci(u) for u in text.split()])


def wait_table(games: int) -> None:
    from catspace.engine.explain import life as LF
    texts, t, n = LF.games(games), time.time(), {}
    with Pool(budget.WORKERS, maxtasksperchild=budget.TASKS_A_WORKER) as p:
        for k, rows in enumerate(p.imap_unordered(_waits, texts, chunksize=1)):
            for a, still, speaks in rows:
                c = n.setdefault(a, [0, 0, 0])
                c[0] += 1
                c[1] += still
                c[2] += speaks
            if (k + 1) % 50 == 0:
                budget.check("sayings wait")
                print(f"sayings wait: {k + 1} of {len(texts)} games, {time.time() - t:.0f} s", flush=True)
    print(f"OBS sayings wait: {len(texts)} games of the pool `{L.POOL}` from ply {L.FIRST_PLY} on; a case: a saying speaks to the side to move, some legal "
          f"move serves it, and the move played does not; {sum(c[0] for c in n.values())} cases of {len(n)} sayings; {time.time() - t:.0f} s, "
          f"{budget.WORKERS} workers, this process held {budget.held_mib():.0f} MiB")
    print(f"  {'saying':36} {'cases':>7} {'still served by a move a turn on':>32} {'still speaks':>13}")
    for a, c in sorted(n.items(), key=lambda x: -x[1][1] / x[1][0]):
        if c[0] >= L.SAYINGS_LEAST:
            print(f"  {a:36} {c[0]:7d} {c[1] / c[0]:32.3f} {c[2] / c[0]:13.3f}")
    with open(paths.experiment("explain", "sayings_wait.json"), "w") as f:
        json.dump({"games": len(texts), "rows": n}, f)


def main(argv: list) -> None:
    argv, kind = list(argv), "advice"
    if "--planner" in argv:   # the table of another reader of the sayings, kept beside the first under its own names
        k = argv.index("--planner")
        kind = argv[k + 1]
        del argv[k:k + 2]
        _as(kind)
    tail = "" if kind == "advice" else f"_{kind}"
    kept, marks_file = paths.experiment("explain", f"sayings{tail}.json"), MARKS.replace(".jsonl", f"{tail}.jsonl")
    if kind != "advice" and argv and argv[0] in ("choose", "wait"):   # found by the review of 2026-12-29: both read `advice`'s marks whatever was named
        raise SystemExit(f"`{argv[0]}` is of the planner `advice` alone: the list of sayings shown and the waiting table are not made for `{kind}`")
    if argv and argv[0] == "choose":
        return choose(int(argv[1]) if len(argv) > 1 else L.SAYINGS_CHOOSING_GAMES)
    if argv and argv[0] == "wait":
        return wait_table(int(argv[1]) if len(argv) > 1 else L.SAYINGS_WAIT_GAMES)
    if argv and argv[0] == "print":
        with open(kept) as f:
            return show({tuple(k.split("|")): v for k, v in json.load(f).items()})
    if argv and argv[0] == "again":          # the table again from the marks kept, nothing read anew
        with open(paths.experiment("explain", marks_file)) as f:
            out = [json.loads(line) for line in f]
        tb = table(out)
        show(tb)
        with open(kept, "w") as f:
            json.dump({"|".join(k): v for k, v in tb.items()}, f)
        return
    name = argv[0] if argv else "leads_to_part.jsonl"
    t, out = time.time(), []
    # THE KEPT ROWS ARE NOT HELD HERE: a thousand of them are about 100 MiB; each line of the file goes to a worker as text, and what comes
    # back (the marks of each move) is small and is kept in `MARKS` as it comes, so the table can be made again without reading anew.
    with open(paths.experiment("explain", name)) as lines, open(paths.experiment("explain", marks_file), "w") as keep, \
            Pool(budget.WORKERS, maxtasksperchild=4 * budget.TASKS_A_WORKER, initializer=_as, initargs=(kind,)) as p:
        for k, r in enumerate(p.imap_unordered(_position, lines, chunksize=8)):
            out.append(r)
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 2000 == 0:
                budget.check("sayings")
                print(f"sayings: {k + 1} positions, {time.time() - t:.0f} s, held {budget.held_mib():.0f} MiB", flush=True)
    tb = table(out)
    said = {a for a, _, _ in tb}
    print(f"OBS sayings, as the planner `{kind}` reads them: {len(out)} positions of {len({r['game'] for r in out})} games kept by `leads_to` in `{name}` (the pool `{L.POOL}`, the outside "
          f"program at depth {L.QUIET_DEPTH}), {sum(len(r['moves']) for r in out)} moves read, the loud moves kept in "
          f"{sum(r['loud_kept'] for r in out)} positions; {len(said)} sayings spoke of the {len(_advice().every())} read; {time.time() - t:.0f} s, "
          f"{budget.WORKERS} workers, this process held {budget.held_mib():.0f} MiB")
    show(tb)
    with open(kept, "w") as f:
        json.dump({"|".join(k): v for k, v in tb.items()}, f)


if __name__ == "__main__":
    main(sys.argv[1:])
