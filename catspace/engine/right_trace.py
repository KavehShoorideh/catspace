"""THE RIGHT TRACE: WHICH QUESTIONS WERE NEEDED, WHETHER THE READING STOPPED SHORT, AND WHERE (2026-12-26, stage AR; SYSTEM_SPEC 9,
'DERIVED FACTS', (55); Kaveh: "How do we get signal that we stopped short? The signal should be, did we find the best move ... how do we
figure out where did we stop short?"; "what should have been the right trace?"; "how do we know if we have the right vocabulary").

What it is: the judge of a reading by the loop by questions, afterward. It decides no move and nothing reads it into a decision.
  `needed(fen, moves)`   THE NEEDED SET. The position is read by the proposer that asks everything; then one question at a time, the
        last asked first, is LEFT OUT and the position read again by the kind `listed`. Two tiers: `for_move` (without it another move is
        chosen) and `for_proof` (the same move, but what it keeps, what it forces, or the range of a topic the choice rests on is not as
        it was). Every question the plain proposer asked gets its label (`for_move`, `for_proof`, `wasted`), and every question it
        declined gets one (`should_have_been_asked`, `rightly_declined`). One of several possible sets: the order of leaving out fixes it.
  `judge(board, move, oracle)`   THE LOSS of a move against the best move, in centipawns, by the outside program, and the line that
        punishes it. The outside program is a door, `JUDGES`; the kind `stockfish` is the adapter that exists (`analyst/engine.py`).
  `walk(board, move, line)`   THE PUNISHING LINE WALKED: is the loss CONCRETE (the material falls along the line and is still fallen
        at its end, or it is mate), at which ply it falls, and at which ply the reading that asks everything, made for the side to
        move there, first SEES it (the material that stands there with what that reading says is kept or won, against the material
        before the move).
  `sort(fen, moves, oracle)`   ONE ROW: the position, the trace, the labels, the loss, and its BIN (`BINS`):
        `fine`         the move loses less than `LOSS`;
        `declined`     the reading that asks everything chooses, at the position itself, a move that does not lose: a question we have;
        `too_shallow`  the loss is seen on the line before the material falls: a question we have, `seen_at` plies on;
        `no_question`  it is not seen before the material has fallen: nothing in the list of questions shows it;
        `missed_gain`  no fall on our line, but the line of the best move ends with material won (or mates): a goal of ours the
                       reading did not raise or did not follow;
        `quiet`        a loss with no concrete line either way: nothing in the list orders such moves.
        The share of the last three is the measure of the vocabulary. A fall, and what a reading on the line says, are measured
        against THE MATERIAL THE READING CLAIMED: what stood before the move with what it said the move keeps.

    python -m catspace.engine.right_trace one "<fen>" [--moves "..."] [--proposer plain|bstar] [--planner none|wishes|advice] [--standing as_promising|not_shown_worse]            one position, printed
    python -m catspace.engine.right_trace sample [--n 200] [--from-ply 16] [--to-ply 50] [--seed 1] [--to FILE] [--proposer plain|bstar] [--planner none|wishes|advice] [--standing ...]    positions of human games
    python -m catspace.engine.right_trace summary [--from FILE]                  the counts as OBS lines

Takes: a position with its moves. Gives: dicts of plain values; rows to `paths.experiment("engine_right_trace.jsonl")`.
Who calls: a person; `tests/test_right_trace.py`. The games read are the human games (`paths.records`): their moves only, no player.
INVENTED, named: `LOSS` 150 centipawns (the loss that counts), `DEPTH` 14 (the outside program), `WALK` 10 plies of the line, `FALL` 1
pawn of material. NOT IN IT, said: a line that ends in the middle of an exchange is not told from one that ends settled (so `concrete`
errs both ways at the edge); the questions of the punishing line written out as a trace to imitate; whether the reading that asks
everything gives the move played a lower worth at the position itself where it still chooses it; anything trained.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time

import chess

from catspace.engine import engine
from catspace.engine import lambda_search as LS
from catspace.io import paths

FORMAT = "right_trace/1"
LOSS, DEPTH, WALK, FALL = 150, 14, 10, 1   # INVENTED (the head)
BINS = ("fine", "declined", "too_shallow", "no_question", "missed_gain", "quiet")
JUDGES = ("stockfish",)
WORTH = LS.WORTH   # the standard worths (one owner: `lambda_search.WORTH`)


def default_file() -> str:
    return paths.experiment("engine_right_trace.jsonl")


# ---------------------------------------------------------------------------------------------------- the needed set
def trace(record: dict) -> list:
    """The questions a reading asked, in order: (topic, question)."""
    return [(s["data"]["topic"]["id"], s["data"]["question"]) for s in record["stages"] if s["data"].get("slot") == "ask"]


def chose(record: dict) -> dict:
    """What a reading chose and what it says of it: the move, what it keeps and forces, and the range of every topic it rests on."""
    c = next((s["data"] for s in record["stages"] if s["name"] == "the choice"), {})
    return {"move": (record["move"] or {}).get("uci"), "keeps": c.get("net"), "forces": c.get("forces"), "rests": {b["topic"]: b["range"] for b in c.get("because", [])}}


_MORE: dict = {}   # the other options of the loop named to `sort` (`more`: `taking`); every reading of one row is made with them


def _keeps():
    """The piece of the slot `keeps` the readings of this row are made with (`_MORE`; the default of the loop where none is named)."""
    from catspace.engine import by_questions as BQ
    from catspace.engine import slots as SL
    return SL.kind(SL.Keeps, BQ.TAKING_KINDS, _MORE.get("taking", BQ.TAKING[0]), "kind of counting what a move keeps")


def needed(fen: str, moves=()) -> dict:
    full = engine("by_questions", proposer="all", **_MORE).analyse(fen, moves=moves)
    plain = engine("by_questions", proposer="plain", **_MORE).analyse(fen, moves=moves)
    asked_all, asked_plain, want = trace(full), trace(plain), chose(full)

    def again(listed):
        return chose(engine("by_questions", proposer="listed", listed=listed, **_MORE).analyse(fen, moves=moves))

    def keep_while(same) -> list:
        keep = list(asked_all)
        for item in reversed(asked_all):
            less = [x for x in keep if x != item]
            if same(again(less)):
                keep = less
        return keep
    for_move = keep_while(lambda got: got["move"] == want["move"])
    proof = keep_while(lambda got: got["move"] == want["move"] and got["keeps"] == want["keeps"] and got["forces"] == want["forces"]
                       and all(got["rests"].get(t) == r for t, r in want["rests"].items()))
    label = lambda q: "for_move" if q in for_move else "for_proof" if q in proof else "wasted"
    return {"asked_all": asked_all, "asked_plain": asked_plain, "for_move": for_move, "for_proof": [q for q in proof if q not in for_move],
            "labels": [{"topic": q[0], "question": q[1], "label": label(q)} for q in asked_plain],
            "declined": [{"topic": q[0], "question": q[1], "label": "should_have_been_asked" if label(q) != "wasted" else "rightly_declined"} for q in asked_all if q not in asked_plain],
            "chose_plain": chose(plain), "chose_all": want}


# ---------------------------------------------------------------------------------------------------- the outside judge
def oracle(kind: str = "stockfish", depth: int = DEPTH, cache: str | None = None):
    """THE DOOR `JUDGES`: the outside program, for measuring only. The adapter that exists, with a cache of its own under the experiments folder."""
    if kind not in JUDGES:
        raise ValueError(f"no judge `{kind}`: {JUDGES}")
    from catspace.incubator.analyst.engine import Engine as Outside
    return Outside(threads=1, hash_mb=64, depth=depth, cache_path=cache or paths.experiment("engine_right_trace_cache.sqlite"))


def judge(board: chess.Board, move: chess.Move, orc) -> dict:
    """The loss of `move` at `board` against the best move, centipawns of the side to move, and the line that follows the move."""
    best, mine = orc.best(board), orc.eval_move(board, move)
    return {"best": best.move, "before": best.cp, "after": mine.cp, "loss": best.cp - mine.cp, "line": list(mine.pv[1:]), "mated_in": mine.mate if mine.mate is not None and mine.mate < 0 else None}


# ---------------------------------------------------------------------------------------------------- the punishing line walked
def material(b: chess.Board, white: bool) -> int:
    return sum(w * (len(b.pieces(k, white)) - len(b.pieces(k, not white))) for k, w in WORTH.items())


def walk(board: chess.Board, move: chess.Move, line: list, mated: bool = False, claimed_keeps: int = 0) -> dict:
    """`claimed_keeps`: what the reading that chose the move said it keeps. Everything is measured against THE MATERIAL THE READING
    CLAIMED (what stood before the move, with that): a fall is a fall below the claim, and a reading on the line sees the loss where
    it says less than the claim (found by reading cases: measured against what merely stood, a loss the reading had itself
    admitted counted as seen, and a gain it had claimed and lost again did not count as a fall)."""
    us = board.turn
    was = material(board, us) + (claimed_keeps if abs(claimed_keeps) < LS.MATE else 0)
    b = board.copy(stack=False)
    b.push(move)
    steps, falls_at, seen_at, seen = [], None, None, None
    for j, u in enumerate([None, *line[:WALK]], start=1):   # position j: after j plies from the position (1: after our move)
        if u is not None:
            m = chess.Move.from_uci(u)
            if m not in b.legal_moves:
                break
            b.push(m)
        stands = material(b, us)
        if b.is_checkmate():
            falls_at = falls_at or (j if b.turn == us else None)
            steps.append({"ply": j, "material": stands, "mate": True})
            break
        if b.is_game_over(claim_draw=False):
            break
        if stands <= was - FALL and falls_at is None:
            falls_at = j
        if stands > was - FALL:
            falls_at = None   # it came back: not fallen yet
        c = chose(engine("by_questions", proposer="all", **_MORE).analyse(b.fen()))
        keeps, forces = c["keeps"] or 0, c["forces"] or 0
        # theirs: what they obtain and what they force, joined as the kind of the slot `keeps` says (`Keeps.gains`)
        both = _keeps().gains(keeps, forces)   # asked of the slot `keeps`: the kind knows whether what it keeps holds what it forces
        gain = keeps if b.turn == us else both if max(keeps, forces) < LS.MATE else LS.MATE
        says = -LS.MATE if (keeps <= -LS.MATE if b.turn == us else gain >= LS.MATE) else stands + (keeps if b.turn == us else -gain)
        steps.append({"ply": j, "side": "ours" if b.turn == us else "theirs", "material": stands, "reading_keeps": keeps, "says": says})
        if seen_at is None and says <= was - FALL and stands > was - FALL:
            seen_at, seen = j, {"side": steps[-1]["side"], "move": c["move"], "keeps": keeps, "rests_on": sorted(c["rests"])}
    end = steps[-1]["material"] if steps else was
    concrete = mated or any(s.get("mate") for s in steps) or (falls_at is not None and end <= was - FALL)
    return {"concrete": concrete, "material_claimed": was, "material_at_end": end, "falls_at": falls_at if concrete else None,
            "seen_at": seen_at if concrete and (falls_at is None or (seen_at or 99) < falls_at) else None, "seen": seen, "steps": steps}


# ---------------------------------------------------------------------------------------------------- one row
def sort(fen: str, moves=(), orc=None, with_needed: bool = True, proposer: str = "plain", planner: str = "none", standing: str | None = None, more: dict | None = None) -> dict:
    """`proposer`: the kind whose move is judged. The needed set is made for the kind `plain` only (its questions are among those
    the kind that asks everything asks); for another kind the row carries the count of its questions and no labels."""
    own = orc is None
    orc = orc or oracle()
    _MORE.clear()
    _MORE.update(more or {})
    try:
        b = chess.Board(fen)
        for u in moves:
            b.push_uci(u)
        t0 = time.time()
        n = needed(fen, moves) if with_needed and proposer == "plain" else None
        mine = None if n else engine("by_questions", proposer=proposer, planner=planner, **({"standing": standing} if standing else {}), **_MORE).analyse(fen, moves=moves)
        ex = [s["data"] for s in (mine or {}).get("stages", []) if s["data"].get("slot") == "execute" and "move" in s["data"]]
        pl = next((s["data"] for s in (mine or {}).get("stages", []) if s["name"] == "the choice"), {}).get("plan")
        plain = n["chose_plain"] if n else chose(mine)
        full = n["chose_all"] if n else chose(engine("by_questions", proposer="all", **_MORE).analyse(fen, moves=moves))
        row = {"format": FORMAT, "fen": b.fen(), "past": {"from": fen, "moves": list(moves)}, "side": "white" if b.turn else "black", "move": plain["move"],
               "says_keeps": plain["keeps"], "move_by_all": full["move"], "needed": n, "proposer": proposer, "questions": len(n["asked_plain"]) if n else len(trace(mine)), "planner": planner, "standing": standing,
               "plan": None if n or planner == "none" else {"picked": pl is not None, "tried": len(ex), "their_questions": sum(e["questions"] for e in ex), "margin": pl["margin"] if pl else None}, "seconds_reading": round(time.time() - t0, 4)}
        if plain["move"] is None:
            return {**row, "bin": None}
        move = chess.Move.from_uci(plain["move"])
        t0 = time.time()
        j = judge(b, move, orc)
        row.update(san=b.san(move), best=b.san(chess.Move.from_uci(j["best"])), before=j["before"], after=j["after"], loss=j["loss"], line=chess.Board(b.fen()).variation_san([move, *[chess.Move.from_uci(u) for u in j["line"][:WALK]]]))
        if j["loss"] < LOSS:
            return {**row, "bin": "fine", "seconds_judging": round(time.time() - t0, 4)}
        w = walk(b, move, j["line"], j["mated_in"] is not None, plain["keeps"] or 0)
        row["walk"] = w
        if not w["concrete"]:
            # no fall on the line of our move: was there a gain on the line of the best move that ours did not make?
            best, t = orc.best(b), b.copy(stack=False)
            for u in best.pv[:WALK + 1]:
                t.push_uci(u)
            row["best_line_ends_at"] = material(t, b.turn)
            which = "missed_gain" if (best.mate or 0) > 0 or row["best_line_ends_at"] >= w["material_claimed"] + FALL else "quiet"
        elif full["move"] != plain["move"] and judge(b, chess.Move.from_uci(full["move"]), orc)["loss"] < LOSS:
            which = "declined"
        elif w["seen_at"] is not None:
            which = "too_shallow"
        else:
            which = "no_question"
        return {**row, "bin": which, "seconds_judging": round(time.time() - t0, 4)}
    finally:
        if own:
            orc.close()


# ---------------------------------------------------------------------------------------------------- many positions
_ORC = None


def _one(job):
    global _ORC
    if _ORC is None:
        _ORC = oracle()
    job, proposer, planner, standing, more = job
    from catspace.engine import budget as BG
    BG.check("the right trace")
    try:
        return sort(chess.STARTING_FEN, job, _ORC, proposer=proposer, planner=planner, standing=standing, more=more)
    except Exception as e:   # a position the outside program will not take, a line it gave none for: counted, not hidden
        return {"format": FORMAT, "past": {"from": chess.STARTING_FEN, "moves": list(job)}, "bin": None, "proposer": proposer, "error": repr(e)[:200]}


def positions(n: int, lo: int, hi: int, seed: int) -> list:
    """`n` positions of human games, one a game, at a ply drawn between `lo` and `hi`: each the moves that lead to it. No player is read."""
    import pyarrow.parquet as pq
    t = pq.ParquetFile(paths.records("lichess_2019-01", "records_00000.parquet")).read_row_group(0, columns=["moves"]).column("moves").to_pylist()
    rng, out = random.Random(seed), []
    for i in rng.sample(range(len(t)), min(len(t), 8 * n)):
        mv = t[i].split()
        if len(mv) > hi:
            out.append(mv[:rng.randint(lo, hi)])
        if len(out) == n:
            break
    return out


def sample(n: int, lo: int, hi: int, seed: int, to: str, workers: int | None = None, seconds: float = 1800.0, proposer: str = "plain", planner: str = "none", standing: str | None = None, more: dict | None = None) -> int:
    import multiprocessing as mp
    jobs, done, end = [(j, proposer, planner, standing, more) for j in positions(n, lo, hi, seed)], 0, time.time() + seconds
    from catspace.engine import budget as BG
    with mp.Pool(workers or BG.WORKERS) as pool, open(to, "a") as f:
        for row in pool.imap_unordered(_one, jobs):
            f.write(json.dumps(row) + "\n")
            done += 1
            if time.time() > end:   # the run expires: what is done is kept
                pool.terminate()
                break
    return done


def load(file: str) -> list:
    with open(file) as f:
        return [json.loads(x) for x in f if x.strip()]


def summary(rows: list) -> list:
    ok = [r for r in rows if r.get("bin")]
    kinds = sorted({r.get("proposer", "plain") for r in rows})
    out = [f"OBS right trace, the proposer {' and '.join(kinds)}: {len(rows)} positions, {len(ok)} judged, {len(rows) - len(ok)} not (no move, or the outside program gave no line)"]
    if not ok:
        return out
    out.append("OBS bins: " + ", ".join(f"{k} {sum(r['bin'] == k for r in ok)}" for k in BINS) + f"; a loss is {LOSS} centipawns or more by the outside program at depth {DEPTH}")
    lost = [r for r in ok if r["bin"] != "fine"]
    if lost:
        have = sum(r["bin"] in ("declined", "too_shallow") for r in lost)
        out.append(f"OBS of {len(lost)} losses: {have} shown by a question we have (declined or too shallow), {len(lost) - have} by none (no question, a missed gain, or quiet); loss in centipawns median {statistics.median(r['loss'] for r in lost)}")
    sh = [r["walk"]["seen_at"] for r in ok if r["bin"] == "too_shallow"]
    if sh:
        out.append(f"OBS too shallow: seen at plies on, {sorted(sh)}")
    qs = [r["questions"] for r in ok if r.get("questions") is not None]
    if qs:
        out.append(f"OBS questions asked a position: median {statistics.median(qs)}, mean {statistics.mean(qs):.2f}, most {max(qs)}; in all {sum(qs)}")
    pl = [r["plan"] for r in ok if r.get("plan")]
    if pl:
        out.append(f"OBS the plan (the planner {' and '.join(sorted({r.get('planner', 'none') for r in ok}))}): asked in {len(pl)} positions, "
                   f"picked the move in {sum(p['picked'] for p in pl)}; moves tried {sum(p['tried'] for p in pl)}; questions of their side's readings {sum(p['their_questions'] for p in pl)}")
    nd = [r["needed"] for r in ok if r.get("needed")]
    if nd:
        lab = [x["label"] for n in nd for x in n["labels"]]
        dec = [x["label"] for n in nd for x in n["declined"]]
        out.append(f"OBS questions the plain proposer asked: {len(lab)}; needed for the move {lab.count('for_move')}, needed for the proof {lab.count('for_proof')}, wasted {lab.count('wasted')}; a position median {statistics.median(len(n['labels']) for n in nd)} asked")
        out.append(f"OBS questions it declined: {len(dec)}; should have been asked {dec.count('should_have_been_asked')}, rightly declined {dec.count('rightly_declined')}")
        out.append(f"OBS the same move as the reading that asks everything: {sum(r['move'] == r['move_by_all'] for r in ok)} of {len(ok)}")
    out.append(f"OBS seconds a position: reading and the needed set median {statistics.median(r['seconds_reading'] for r in ok):.3f}, judging median {statistics.median(r.get('seconds_judging', 0) for r in ok):.3f}")
    return out


def said(row: dict) -> str:
    out = [f"{row['fen']}  ({row['side']} to move)"]
    if row.get("bin") is None:
        return out[0] + "\n   not judged"
    n = row.get("needed")
    if n:
        out.append(f"   asked {len(n['labels'])} of the {len(n['asked_all'])} questions there are: " + "; ".join(f"{x['topic']} {x['question']}: {x['label'].upper()}" for x in n["labels"]))
        if n["declined"]:
            out.append("   declined: " + "; ".join(f"{x['topic']} {x['question']}: {x['label']}" for x in n["declined"]))
    out.append(f"   played {row['san']} (it says it keeps {row['says_keeps']}); the outside program: best {row['best']}, {row['before']} before and {row['after']} after, a loss of {row['loss']} centipawns")
    out.append(f"   the line: {row['line']}")
    w = row.get("walk")
    if w:
        out.append(f"   concrete: {w['concrete']}; material claimed {w['material_claimed']}, {w['material_at_end']} at the end of the line; falls at ply {w['falls_at']}; seen at ply {w['seen_at']}" + (f" by the reading for {w['seen']['side']} ({w['seen']['move']}, keeps {w['seen']['keeps']})" if w["seen_at"] else ""))
        for s in w["steps"]:
            out.append(f"      ply {s['ply']}: material {s['material']}" + (" MATE" if s.get("mate") else f"; the reading for {s['side']} keeps {s['reading_keeps']}; so it says {s['says']}"))
    out.append(f"   BIN: {row['bin']}")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("one", "sample", "summary"):
        print(__doc__)
        return 2
    what, argv = argv[0], argv[1:]
    opt = {"--moves": "", "--n": "200", "--from-ply": "16", "--to-ply": "50", "--seed": "1", "--to": default_file(), "--from": default_file(), "--workers": "0", "--seconds": "1800", "--proposer": "plain", "--planner": "none", "--standing": ""}
    rest = []
    while argv:
        if argv[0] in opt:
            opt[argv[0]], argv = argv[1], argv[2:]
        else:
            rest.append(argv[0])
            argv = argv[1:]
    if what == "one":
        fen = chess.STARTING_FEN if not rest or rest[0] == "start" else rest[0]
        print(said(sort(fen, opt["--moves"].split(), proposer=opt["--proposer"], planner=opt["--planner"], standing=opt["--standing"] or None)))
    elif what == "sample":
        n = sample(int(opt["--n"]), int(opt["--from-ply"]), int(opt["--to-ply"]), int(opt["--seed"]), opt["--to"], int(opt["--workers"]) or None, float(opt["--seconds"]), opt["--proposer"], opt["--planner"], opt["--standing"] or None)
        print(f"OBS sample: {n} rows appended to {opt['--to']}")
    else:
        print("\n".join(summary(load(opt["--from"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
