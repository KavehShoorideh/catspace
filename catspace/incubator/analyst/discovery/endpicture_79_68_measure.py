"""PLAN 79.68 PARTS D AND E (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", the tests named to him; ledger rows 68, 67, 66, 65; sleep only, no player, no outside engine, no outside model).
THE PRIOR AND THE TEST IN HINDSIGHT. Reads people's games from data/records/lichess_2019-01 that the rules say ended by the leader (the kind GIVEN in rules/given/<game>/royal.json); counts the last picture of the leader FREE OF PLACE (the absent places and the places its own side holds,
under the board's symmetries, with the kind that bears on it) from one half of those games; asks the imagination layer (cs_tactics::endpicture) at the positions 1, 3 and 5 plies before the end in the other half, with and without that prior. Names no game: the game's name is an argument,
the layer and the harness (rust/engine/tactics/tests/endpicture_harness_79_68.rs) read the rules. Every number is an OBS line. Players' ids are never read: the columns read are the number of plies, the result and the moves. A Pool of real processes over all cores, launched from this file.

  endpicture_79_68_measure.py run --game <name> --games N --tag T [--offset O] [--jobs J] [--plies 1,3,5] [--k K] [--nodes N]
Files under artifacts/experiments/endpicture_79_68/<tag>/ through catspace.io.paths (never staged): prior.json (the counts), count_rows.jsonl, ask_rows.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import subprocess
from multiprocessing import Pool
from pathlib import Path

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "rust" / "engine"
FOLDER = "lichess_2019-01"
MIN_PLIES = 6
NAME = "endpicture_79_68"
TEST = "endpicture_harness_79_68"


def read_games(n: int, offset: int) -> list[tuple[int, str]]:
    """Games with a result (not drawn) of at least MIN_PLIES plies, numbered in the order read, from `offset`; only the plies, the result and the moves are read."""
    import pyarrow.parquet as pq
    out: list[tuple[int, str]] = []
    seen = 0
    for f in sorted((paths.records_dir() / FOLDER).glob("records_*.parquet")):
        t = pq.ParquetFile(f).read(columns=["n_plies", "result", "moves"])
        for plies, result, moves in zip(t.column("n_plies").to_pylist(), t.column("result").to_pylist(), t.column("moves").to_pylist()):
            if result == 0 or plies < MIN_PLIES:
                continue
            seen += 1
            if seen <= offset:
                continue
            out.append((len(out), moves.strip()))
            if len(out) >= n:
                return out
    return out


def harness_binary() -> str:
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", TEST, "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-600:]}")
    for line in res.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == TEST and m.get("executable"):
            return m["executable"]
    raise SystemExit(f"no test binary of {TEST}")


def _run(job):
    exe, env = job
    e = dict(os.environ)
    e.update(env)
    res = subprocess.run([exe, "--ignored", "--nocapture", "--exact", "harness"], cwd=ENGINE / "tactics", env=e, capture_output=True, text=True)
    return res.returncode, res.stderr[-600:] if res.returncode else ""


def run_shards(exe: str, games, out_dir: Path, jobs: int, mode: str, extra: dict) -> list[dict]:
    work = []
    for i in range(jobs):
        # by the number halved, so that the odd and the even games (the two halves of the sample) spread over every process
        sh = [g for g in games if (g[0] // 2) % jobs == i]
        if not sh:
            continue
        gf = out_dir / f"games_{mode}_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"EP_MODE": mode, "EP_GAMES": str(gf), "EP_OUT": str(out_dir / f"rows_{mode}_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env in work:
        rows += [json.loads(x) for x in Path(env["EP_OUT"]).read_text().splitlines() if x.strip()]
    return rows


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def coverage_and_prior(rows: list[dict], out_dir: Path, tag: str) -> Path:
    done = [r for r in rows if r["t"] == "done"]
    ends = [r for r in rows if r["t"] == "end"]
    print(f"OBS 79.68 D {tag}: games read {sum(d['games_read'] for d in done)}, replayed whole {sum(d['replayed'] for d in done)}, ended by the leader (the rules say the game is over, the leader borne on, no place free) {len(ends)}")
    if not ends:
        raise SystemExit("no game ended by the leader")
    plies = [r["plies"] for r in ends]
    print(f"OBS 79.68 D {tag}: ENDGAME COVERAGE of the sample: plies at the end min {min(plies)}, median {statistics.median(plies)}, max {max(plies)}")
    units = [len(r["left"]) for r in ends]
    buckets = collections.Counter("<=4" if u <= 4 else "5-8" if u <= 8 else "9-16" if u <= 16 else "17+" for u in units)
    print(f"OBS 79.68 D {tag}: units left on the board at the end (both sides): {dict(sorted(buckets.items()))}; median {statistics.median(units)}; games with at most six units left {sum(1 for u in units if u <= 6)} of {len(ends)}")
    nonleader = collections.Counter()
    for r in ends:
        for k in set(r["left"]):
            nonleader[k] += 1
    print(f"OBS 79.68 D {tag}: games in which a kind is still on the board at the end (games): {dict(sorted(nonleader.items()))}")
    bearing = collections.Counter(tuple(sorted(r["kinds"])) for r in ends)
    print(f"OBS 79.68 D {tag}: the kinds that bear on the leader at the end: {dict(bearing.most_common())}")
    edge = sum(1 for r in ends if r["absent"] != 0)
    print(f"OBS 79.68 D {tag}: the leader's last place has an absent place (edge or corner) in {edge} of {len(ends)} games ({pct(edge, len(ends))} pct)")
    # the prior: one half of the games (even numbers), free of place, under the board's symmetries
    half = [r for r in ends if r["g"] % 2 == 0]
    counts: collections.Counter = collections.Counter()
    by_kind: collections.Counter = collections.Counter()
    for r in half:
        counts[(r["absent"], r["own"])] += 1
        by_kind[(r["absent"], r["own"], ",".join(sorted(r["kinds"])))] += 1
    prior = {"counts": [[a, o, n] for (a, o), n in sorted(counts.items())], "total": sum(counts.values()),
             "by_kind": [[a, o, k, n] for (a, o, k), n in sorted(by_kind.items())]}
    path = out_dir / "prior.json"
    path.write_text(json.dumps(prior))
    top = counts.most_common(5)
    print(f"OBS 79.68 D {tag}: the prior counted from {len(half)} games (even numbers): {len(counts)} distinct pictures free of place ({len(by_kind)} with the kind that bears); the five most common (absent mask, own mask, games, places absent, places held): "
          f"{[(a, o, n, bin(a).count('1'), bin(o).count('1')) for (a, o), n in top]}")
    return path


def hindsight(rows: list[dict], plies: list[int], tag: str, k: int) -> None:
    pos = [r for r in rows if r["t"] == "pos"]
    done = [r for r in rows if r["t"] == "done"]
    asked_games = sum(d["ended_by_leader"] for d in done)
    print(f"OBS 79.68 E {tag}: the asked half: {asked_games} games ended by the leader; positions asked {len({(r['g'], r['n']) for r in pos})} (winning side to move; {plies} plies before the end); arrival k {k} own moves a position")
    for n in plies:
        for use_prior in (False, True):
            ps = [r for r in pos if r["n"] == n and r["prior"] == use_prior]
            if not ps:
                continue
            N = len(ps)
            label = f"{n} plies before the end, {'with' if use_prior else 'without'} the prior"

            def rank_share(key: str) -> str:
                first = sum(1 for r in ps if r[key] == 0)
                top3 = sum(1 for r in ps if r[key] is not None and r[key] < 3)
                anyr = sum(1 for r in ps if r[key] is not None)
                return f"first {first} ({pct(first, N)} pct), among the first three {top3} ({pct(top3, N)} pct), among all listed {anyr} ({pct(anyr, N)} pct), not listed {N - anyr} ({pct(N - anyr, N)} pct)"

            print(f"OBS 79.68 E {label}: {N} positions; the real last PLACE of the leader: {rank_share('place_rank')}")
            print(f"OBS 79.68 E {label}: the real last PICTURE (that place with the same absent and own places): {rank_share('pic_rank')}")
            print(f"OBS 79.68 E {label}: the real last picture FREE OF PLACE (the masks under the symmetries, at any place): {rank_share('free_rank')}")
            cause = collections.Counter(r["cause"] for r in ps if r["place_rank"] is None)
            print(f"OBS 79.68 E {label}: real place not listed, by cause: {dict(cause)}")
            with_first = [r for r in ps if r["listed"] > 0]
            hit = sum(1 for r in with_first if r["hit_first"])
            anyhit = sum(1 for r in with_first if r["hit_any"])
            even = mean(1.0 / r["nmoves"] for r in with_first)
            print(f"OBS 79.68 E {label}: positions with an imagined end {len(with_first)} of {N}; the move played is a first move of a way of the FIRST imagined end in {hit} ({pct(hit, len(with_first))} pct); of a way of ANY listed end {anyhit} ({pct(anyhit, len(with_first))} pct); the even draw (one over the allowed moves) {100.0 * even:.1f} pct")
            safe = sum(1 for r in with_first if r["hit_first_safe"])
            safe_any = sum(1 for r in with_first if r["hit_any_safe"])
            print(f"OBS 79.68 E {label}: counting only the ways whose landing the other side does not win by the exchange (arrival's price nought): the move played is a first move of such a way of the FIRST imagined end in {safe} ({pct(safe, len(with_first))} pct); of ANY listed end {safe_any} ({pct(safe_any, len(with_first))} pct)")
            print(f"OBS 79.68 E {label}: ends listed a position mean {mean(r['listed'] for r in ps):.2f} (of {mean(r['made'] for r in ps):.2f} made; left out {mean(r['left'] for r in ps):.2f}); arrival's positions (steps) a position mean {mean(r['nodes'] for r in ps):.0f}; wall a position mean {mean(r['ms'] for r in ps):.1f} ms (max {max(r['ms'] for r in ps):.0f})")
            unread = sum(1 for r in ps if r["unread"])
            if unread:
                print(f"OBS 79.68 E {label}: pictures not read {unread}")
    pa = [r for r in rows if r["t"] == "a"]
    if pa:
        unread = collections.Counter(r["unread"] for r in pa if "unread" in r)
        readable = [r for r in pa if "unread" not in r]
        for label, key in (("rows as the graph stands (no general rule)", "plain"), ("rows with the general rule (a line runs on through the leader's place)", "xray")):
            causes = collections.Counter(c for r in readable for c in r[key])
            differ = sum(1 for r in readable if r[key])
            print(f"OBS 79.68 A {tag}: the losing side's picture as if the turn were theirs at {len(pa)} positions of the run: read {len(readable)}, not read {dict(unread)}; {label}: positions that differ from the rules' picture {differ} of {len(readable)}; by cause {dict(causes)}")
    for n in (1, 3):
        ps = [r for r in pos if r["n"] == n and r["prior"] and "answer" in r]
        if not ps:
            continue
        ans = collections.Counter(r["answer"] for r in ps)
        ruled = collections.Counter(str(r["ruled_end"]) for r in ps)
        by = collections.defaultdict(collections.Counter)
        for r in ps:
            by[r["answer"]][str(r["ruled_end"])] += 1
        print(f"OBS 79.68 E {n} plies before the end: the FIRST imagined end asked (ask_need_carried): {len(ps)} asked; by answer {dict(ans)}; the rules say the end at the end of the line the answer names {dict(ruled)}; by answer then rules {({a: dict(c) for a, c in by.items()})}; the reading's positions a need mean {mean(r['answer_nodes'] for r in ps):.0f}")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games, a.offset)
    exe = harness_binary()
    plies = [int(x) for x in a.plies.split(",")]
    base = {"EP_GAME": a.game, "EP_PLIES": a.plies, "EP_K": a.k, "EP_NODES": a.nodes, "EP_ASK_NODES": a.ask_nodes, "EP_ASK_DEPTH": a.ask_depth}
    tag = f"[{a.game}, {len(games)} games of {FOLDER}]"
    rows = run_shards(exe, games, out_dir, a.jobs, "count", base)
    (out_dir / "count_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    prior = coverage_and_prior(rows, out_dir, tag)
    ask = run_shards(exe, games, out_dir, a.jobs, "ask", dict(base, EP_PRIOR=str(prior), EP_ONLY="odd"))
    (out_dir / "ask_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ask))
    hindsight(ask, plies, tag, a.k)
    print(f"OBS 79.68 E {tag}: rows are in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--game", required=True)
    r.add_argument("--games", type=int, default=20000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--tag", default="short")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--plies", default="1,3,5")
    r.add_argument("--k", type=int, default=2)
    r.add_argument("--nodes", type=int, default=200000)
    r.add_argument("--ask-nodes", type=int, default=5000)
    r.add_argument("--ask-depth", type=int, default=4)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
