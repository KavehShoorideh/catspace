"""PLAN 79.65 PART E (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (ii); ledger rows 65, 50, 14; sleep only, no player, no outside engine, no outside model).
THE MEASURE IN SLEEP: NEEDS READ IN HINDSIGHT. This is a STAND-IN FOR THE IMAGINING, said so in every line it prints, and it is never given to the wake. From the positions of human games with a proved outcome (the frame of plan 79.64: an amount of the reading reached, with its proof tree and the rows
its support holds), at the position 2, 4 and 6 plies earlier in the same game (the same side to move), the rows of the frame that the asker owns and that do not hold there are the need (the rows that hold there are the met rows). Drives the Rust harness (rust/engine/tactics/tests/need_79_65.rs, test `harness`) through a
process pool of real processes and tallies. Every number is printed as an OBS line; nothing is quoted from here that a line did not print. Names no object of the game: a game is its moves as the outside library wrote them, only the number of plies and the moves are read, no player id.

  python need_79_65_measure.py run --games N --tag T [--jobs J] [--start S] [--step K] [--depth D] [--ask A] [--back 2,4,6]
Files under artifacts/experiments/needs_79_65/<tag>/ through catspace.io.paths (never staged); cases.json holds ten needs for `scripts/need_79_65_print.py`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "rust" / "engine"
FOLDER = "lichess_2019-01"
MIN_PLIES = 40
NAME = "needs_79_65"
STAND_IN = "stand-in for the imagining (needs read in hindsight, sleep only, never given to the wake)"


def read_games(n: int) -> list[tuple[int, str]]:
    """The first n games of at least MIN_PLIES plies, as (number, moves). Only the number of plies and the moves are read."""
    import pyarrow.parquet as pq
    out: list[tuple[int, str]] = []
    for f in sorted((paths.records_dir() / FOLDER).glob("records_*.parquet")):
        t = pq.ParquetFile(f).read(columns=["n_plies", "moves"])
        for plies, moves in zip(t.column("n_plies").to_pylist(), t.column("moves").to_pylist()):
            if plies >= MIN_PLIES:
                out.append((len(out), moves.strip()))
                if len(out) >= n:
                    return out
    return out


def harness_binary() -> str:
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "need_79_65", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-600:]}")
    for line in res.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "need_79_65" and m.get("executable"):
            return m["executable"]
    raise SystemExit("no test binary of need_79_65")


def _run(job):
    exe, env = job
    e = dict(os.environ)
    e.update(env)
    res = subprocess.run([exe, "--ignored", "--nocapture", "--exact", "harness"], cwd=ENGINE / "tactics", env=e, capture_output=True, text=True)
    return res.returncode, res.stderr[-400:] if res.returncode else ""


def run_shards(games, out_dir: Path, jobs: int, extra: dict) -> list[dict]:
    exe = harness_binary()
    work = []
    for i in range(jobs):
        sh = games[i::jobs]
        if not sh:
            continue
        gf = out_dir / f"games_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"NEED_GAMES": str(gf), "NEED_OUT": str(out_dir / f"rows_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env in work:
        rows += [json.loads(x) for x in Path(env["NEED_OUT"]).read_text().splitlines() if x.strip()]
    return rows


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def report(rows: list, tag: str, out_dir: Path, a) -> None:
    pos = [r for r in rows if r["t"] == "pos"]
    frames = [r for r in rows if r["t"] == "frame"]
    needs = [r for r in rows if r["t"] == "need"]
    L = f"[{STAND_IN}]"
    print(f"OBS 79.65 E {L}: {len(pos)} positions sampled along {len({r['g'] for r in pos})} games, {len(frames)} with a proved outcome (the frame of 79.64, depth {a.depth} plies, {a.nodes} nodes); needs read back {a.back} plies: {len(needs)}")
    if not needs:
        return
    hist = collections.Counter(r["n_unmet"] for r in needs)
    withrows = [r for r in needs if r["n_unmet"] > 0]
    print(f"OBS 79.65 E {L}: rows a need has: unmet per need histogram {dict(sorted(hist.items()))}; needs with at least one unmet row {len(withrows)} of {len(needs)} ({pct(len(withrows), len(needs))} pct); unmet rows mean {mean(r['n_unmet'] for r in withrows):.2f}, met rows mean {mean(r['n_met'] for r in withrows):.2f} over those")
    for d in sorted({r["back"] for r in needs}):
        sub = [r for r in withrows if r["back"] == d]
        print(f"OBS 79.65 E {L}: {d} plies back: {len([r for r in needs if r['back'] == d])} needs, {len(sub)} with unmet rows")
    # part B
    ar = [(r, x) for r in withrows for x in r["arrival"]]
    said = collections.Counter(x["said"] for _, x in ar)
    print(f"OBS 79.65 E B {L}: arrival for {len(ar)} unmet rows at k = plies back / 2 own moves: {dict(said)}; a way found for {pct(said['ways'], len(ar))} pct of rows")
    for d in sorted({r["back"] for r in withrows}):
        sub = [x for r, x in ar if r["back"] == d]
        s = collections.Counter(x["said"] for x in sub)
        mv = collections.Counter(x["moves"] for x in sub if x["said"] == "ways")
        pr = collections.Counter(("nought" if x["price"] == 0 else "priced") for x in sub if x["said"] == "ways")
        print(f"OBS 79.65 E B {L}: k {d // 2}: rows {len(sub)}, ways {s['ways']}, no way {s['no_way']}, not said {s['not_said']}; moves of the cheapest way {dict(sorted(mv.items()))}; price of the cheapest {dict(pr)}")
    allw = sum(1 for r in withrows if all(x["said"] == "ways" for x in r["arrival"]))
    anyw = sum(1 for r in withrows if any(x["said"] == "ways" for x in r["arrival"]))
    print(f"OBS 79.65 E B {L}: needs with a way for every unmet row alone {allw}, for some row {anyw}, for none {len(withrows) - anyw} of {len(withrows)}")
    js = collections.Counter(r["joint"]["said"] for r in withrows)
    jm = collections.Counter(r["joint"]["moves"] for r in withrows if r["joint"]["said"] == "ways" and r["joint"]["n_ways"])
    jp = collections.Counter(("nought" if r["joint"]["price"] == 0 else "priced") for r in withrows if r["joint"]["said"] == "ways" and r["joint"]["n_ways"])
    held = sum(1 for r in withrows if r["joint"]["held_already"])
    print(f"OBS 79.65 E B {L}: arrival for the unmet rows AT ONCE (every row held together at the end): {dict(js)}, of which with at least one move {sum(jm.values())} (moves of the cheapest way {dict(sorted(jm.items()))}, price {dict(jp)}); rows already all held {held}")
    # part C
    vk = collections.Counter(r["verdict"]["kind"] for r in withrows)
    print(f"OBS 79.65 E C {L}: the need asked of the sound reading (the unmet rows, then the whole), budget {a.ask} nodes, depth = plies back: {dict(vk)} (gap = cut by the budget, never counted as an answer)")
    for d in sorted({r["back"] for r in withrows}):
        print(f"OBS 79.65 E C {L}: {d} plies back: {dict(collections.Counter(r['verdict']['kind'] for r in withrows if r['back'] == d))}")
    full = [r for r in withrows if r["verdict"]["kind"] != "gap"]
    no, np_ = sum(r["nodes_ordered"] for r in full), sum(r["nodes_plain"] for r in full)
    same = sum(1 for r in full if r["same"])
    print(f"OBS 79.65 E C {L}: nodes of the reading over {len(full)} needs read in full: {no} with the order of arrival, {np_} without; same answers {same} of {len(full)}")
    # the first move
    withway = [r for r in withrows if r["cheapest_first"]]
    hit = sum(1 for r in withway if r["cheapest_first"] == r["played"])
    exp = sum(1.0 / r["n_legal"] for r in withway)
    inset = sum(1 for r in withway if r["played"] in r["all_first"])
    expset = sum(len(r["all_first"]) / r["n_legal"] for r in withway)
    print(f"OBS 79.65 E {L}: first move of the cheapest way is the move the player made: {hit} of {len(withway)} needs with a way; a move drawn evenly from the allowed moves would match {exp:.1f} in expectation (the sum of 1 over the allowed moves)")
    print(f"OBS 79.65 E {L}: the move the player made is the first move of some way: {inset} of {len(withway)}; a move drawn evenly would be among those first moves {expset:.1f} in expectation")
    for d in sorted({r["back"] for r in withway}):
        sub = [r for r in withway if r["back"] == d]
        print(f"OBS 79.65 E {L}: {d} plies back: cheapest-first matches {sum(1 for r in sub if r['cheapest_first'] == r['played'])} of {len(sub)} (even draw {sum(1.0 / r['n_legal'] for r in sub):.1f}); among the first moves of some way {sum(1 for r in sub if r['played'] in r['all_first'])} (even draw {sum(len(r['all_first']) / r['n_legal'] for r in sub):.1f})")
    # ten cases for the print script: every nth need that has a way, not chosen by outcome
    step = max(1, len(withway) // 10)
    cases = withway[::step][:10]
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"OBS 79.65 E {L}: ten needs (every {step}th with a way, not chosen) are in {out_dir / 'cases.json'}; print them with scripts/need_79_65_print.py {tag}")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games)
    print(f"OBS 79.65 E {STAND_IN}: {len(games)} games of at least {MIN_PLIES} plies read from {FOLDER}")
    extra = {"NEED_FROM": a.start, "NEED_STEP": a.step, "NEED_DEPTH": a.depth, "NEED_NODES": a.nodes, "NEED_ASK": a.ask, "NEED_BACK": a.back}
    rows = run_shards(games, out_dir, a.jobs, extra)
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(rows, a.tag, out_dir, a)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--games", type=int, default=100)
    r.add_argument("--tag", default="short")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--start", type=int, default=8)
    r.add_argument("--step", type=int, default=8)
    r.add_argument("--depth", type=int, default=4)
    r.add_argument("--nodes", type=int, default=20000)
    r.add_argument("--ask", type=int, default=20000)
    r.add_argument("--back", default="2,4,6")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
