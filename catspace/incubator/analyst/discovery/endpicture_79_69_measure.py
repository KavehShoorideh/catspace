"""PLAN 79.69 PARTS A, B AND E (SYSTEM_SPEC 11 block "Three additions to the imagination layer"; ledger rows 69, 68, 39; sleep only, no player, no outside engine, no outside model).
THE CARRIED IMAGINING, THE CUT READING AND THE COUNT OF ENDS IMAGINED THAT NEVER CAME. Reads people's games from data/records/lichess_2019-01 (only the plies, the result and the moves; no player's id is read); the harness
(rust/engine/tactics/tests/endpicture_harness_79_69.rs) asks the layer (cs_tactics::endpicture, cs_tactics::cutread, cs_tactics::needask) at positions of those games. Names no game: the game's name is an argument. Every number is an OBS line.
A Pool of real processes over all cores, launched from this file.

  endpicture_79_69_measure.py run --game <name> --mode carry|cut|rate --games N --tag T [--offset O] [--jobs J] [--plies 9,7,5,3,1] [--k K]
Files under artifacts/experiments/endpicture_79_69/<tag>/ through catspace.io.paths (never staged): the games each process read and its rows (rows_<mode>_<i>.jsonl).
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
NAME = "endpicture_79_69"
TEST = "endpicture_harness_79_69"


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
        sh = [g for g in games if g[0] % jobs == i]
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


def carry_report(rows: list[dict], tag: str) -> None:
    done = [r for r in rows if r["t"] == "done"]
    cs = [r for r in rows if r["t"] == "carry"]
    print(f"OBS 79.69 A {tag}: games read {sum(d['games_read'] for d in done)}, ended by the leader {sum(d['ended_by_leader'] for d in done)}; positions imagined afresh and carried {len(cs)}")
    unread = sum(1 for r in cs if r["unread"])
    later = [r for r in cs if not r["first"] and not r["unread"]]
    firsts = [r for r in cs if r["first"]]
    differ = [r for r in cs if r["diffs"]]
    print(f"OBS 79.69 A {tag}: lists that differ between the carried and the one made afresh: {len(differ)} of {len(cs)} positions ({len(firsts)} are the first of their line, where nothing is carried; {unread} pictures not read)")
    for r in differ[:5]:
        print(f"OBS 79.69 A {tag}: a difference (game {r['g']}, {r['n']} plies before the end): {r['diffs'][:3]}")
    if later:
        kept = sum(r["kept"] for r in later)
        remade = sum(r["remade"] for r in later)
        new = sum(r["new"] for r in later)
        tot = kept + remade + new
        print(f"OBS 79.69 A {tag}: over the {len(later)} positions that follow another of their line: candidate ends kept {kept} ({pct(kept, tot)} pct), remade {remade} ({pct(remade, tot)} pct), new {new} ({pct(new, tot)} pct); places changed a step mean {mean(r['changed'] for r in later):.1f}")
        print(f"OBS 79.69 A {tag}: arrival's positions a position, afresh {mean(r['nodes_fresh'] for r in later):.0f}, carried {mean(r['nodes_carried'] for r in later):.0f}; wall a position, afresh {mean(r['ms_fresh'] for r in later):.1f} ms, carried {mean(r['ms_carried'] for r in later):.1f} ms (ten processes at once, directional)")
        nk, nr, nn = sum(r["nkept"] for r in later), sum(r["nremade"] for r in later), sum(r["nnew"] for r in later)
        nd = [r for r in cs if r["ndiffs"]]
        print(f"OBS 79.69 A {tag}: THE NARROW READ SET (the picture and the places of the cheapest ways, not the whole walk of arrival; not sound): candidate ends kept {nk} ({pct(nk, nk + nr + nn)} pct), remade {nr}, new {nn}; arrival's positions a position {mean(r['nodes_narrow'] for r in later):.0f}, wall {mean(r['ms_narrow'] for r in later):.1f} ms; lists that differ from the one made afresh {len(nd)} of {len(cs)} positions")
        for r in nd[:5]:
            print(f"OBS 79.69 A {tag}: a difference of the narrow carry (game {r['g']}, {r['n']} plies before the end): {r['ndiffs'][:3]}")
        for n in sorted({r['n'] for r in later}, reverse=True):
            ps = [r for r in later if r["n"] == n]
            print(f"OBS 79.69 A {tag}: {n} plies before the end: {len(ps)} positions; afresh {mean(r['nodes_fresh'] for r in ps):.0f} steps {mean(r['ms_fresh'] for r in ps):.1f} ms, carried {mean(r['nodes_carried'] for r in ps):.0f} steps {mean(r['ms_carried'] for r in ps):.1f} ms; ends kept {pct(sum(r['kept'] for r in ps), sum(r['kept'] + r['remade'] + r['new'] for r in ps))} pct")
    print(f"OBS 79.69 A {tag}: for the first of each line, afresh {mean(r['nodes_fresh'] for r in firsts):.0f} steps {mean(r['ms_fresh'] for r in firsts):.1f} ms")


def cut_report(rows: list[dict], tag: str) -> None:
    cs = [r for r in rows if r["t"] == "cut" and r.get("listed")]
    for n in (1, 3):
        ps = [r for r in cs if r["n"] == n]
        if not ps:
            continue
        N = len(ps)
        same_word = sum(1 for r in ps if r["unc"] == "by_force" and r["cut"] == "by_force")
        unc_bf = [r for r in ps if r["unc"] == "by_force"]
        cut_bf = [r for r in ps if r["cut"] == "by_force"]
        both_first = sum(1 for r in ps if r["unc"] == "by_force" and r["cut"] == "by_force" and r["unc_first"] == r["cut_first"])
        print(f"OBS 79.69 B {tag}: {n} plies before the end: {N} positions with an imagined end asked; the sound reading says by force {len(unc_bf)} ({pct(len(unc_bf), N)} pct), the cut reading says by force {len(cut_bf)} ({pct(len(cut_bf), N)} pct); both by force {same_word}, with the same first move {both_first}; "
              f"by force by the sound reading and not by the cut {sum(1 for r in ps if r['unc'] == 'by_force' and r['cut'] != 'by_force')}; by the cut and not by the sound {sum(1 for r in ps if r['unc'] != 'by_force' and r['cut'] == 'by_force')}; cut gaps {sum(1 for r in ps if r['cut'] == 'gap')}, sound gaps {sum(1 for r in ps if r['unc'] == 'gap')}")
        by_unc = collections.Counter(r["unc"] for r in ps)
        by_cut = collections.Counter(r["cut"] for r in ps)
        print(f"OBS 79.69 B {tag}: {n} plies: the sound reading's words {dict(by_unc)}; the cut reading's words {dict(by_cut)}")
        ru = collections.Counter(str(r["unc_ruled"]) for r in unc_bf)
        rc = collections.Counter(str(r["cut_ruled"]) for r in cut_bf)
        print(f"OBS 79.69 B {tag}: {n} plies: for the answers by force, the rules say the end at the end of the line: sound reading {dict(ru)}, cut reading {dict(rc)}")
        print(f"OBS 79.69 B {tag}: {n} plies: positions read a question (the reading's own count), sound {mean(r['unc_nodes'] for r in ps):.0f}, cut {mean(r['cut_nodes'] for r in ps):.0f} (the two count different things: the sound reading's tree and arrival's, the cut reading's tree and the arrivals of its price tests); "
              f"wall a question, sound {mean(r['unc_ms'] for r in ps):.1f} ms, cut {mean(r['cut_ms'] for r in ps):.1f} ms; the cut reading's moves of the asker read {sum(r['own_read'] for r in ps)} cut {sum(r['own_cut'] for r in ps)}; replies read {sum(r['replies_read'] for r in ps)} cut {sum(r['replies_cut'] for r in ps)}, passed over by a pass {sum(r['passed'] for r in ps)}")


def rate_report(rows: list[dict], tag: str, k: int) -> None:
    rs = [r for r in rows if r["t"] == "rate"]
    done = [r for r in rows if r["t"] == "done"]
    print(f"OBS 79.69 E {tag}: games replayed {sum(d['replayed'] for d in done)}, ended by the leader {sum(d['ended_by_leader'] for d in done)}; positions asked {len(rs)} (the side to move 1, 3 and 5 plies before the last position); arrival k {k} own moves")
    for ended in (True, False):
        for n in (1, 3, 5):
            ps = [r for r in rs if r["ended"] == ended and r["n"] == n and not r["unread"]]
            if not ps:
                continue
            N = len(ps)
            listed = [r for r in ps if r["listed"] > 0]
            price = collections.Counter(r["price"] for r in listed)
            ans = collections.Counter(r.get("answer") for r in listed)
            safe = sum(1 for r in listed if r["safe"])
            print(f"OBS 79.69 E {tag}: {'games that ENDED by the leader' if ended else 'games that did NOT end by the leader'}, {n} plies before the last position: {N} positions; an end imagined in {len(listed)} ({pct(len(listed), N)} pct); price of the first {dict(sorted(price.items()))}; first end has a safe way {safe}; "
                  f"the sound reading's answer to the first end {dict(ans)}; by force {ans.get('by_force', 0)} ({pct(ans.get('by_force', 0), N)} pct of positions); arrival's positions a position mean {mean(r['nodes'] for r in ps):.0f}; wall a position mean {mean(r['ms'] for r in ps):.1f} ms (the machine shared by the pool, directional)")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games, a.offset)
    exe = harness_binary()
    base = {"EP_GAME": a.game, "EP_PLIES": a.plies, "EP_K": a.k, "EP_NODES": a.nodes, "EP_ASK_NODES": a.ask_nodes, "EP_ASK_DEPTH": a.ask_depth, "EP_CUT_NODES": a.cut_nodes}
    tag = f"[{a.game}, {len(games)} games of {FOLDER}, {a.mode}]"
    rows = run_shards(exe, games, out_dir, a.jobs, a.mode, base)
    (out_dir / f"rows_{a.mode}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    {"carry": lambda: carry_report(rows, tag), "cut": lambda: cut_report(rows, tag), "rate": lambda: rate_report(rows, tag, a.k)}[a.mode]()
    print(f"OBS 79.69 {tag}: rows are in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--game", required=True)
    r.add_argument("--mode", required=True, choices=["carry", "cut", "rate"])
    r.add_argument("--games", type=int, default=2000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--tag", default="short")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--plies", default="9,7,5,3,1")
    r.add_argument("--k", type=int, default=2)
    r.add_argument("--nodes", type=int, default=200000)
    r.add_argument("--ask-nodes", type=int, default=5000)
    r.add_argument("--ask-depth", type=int, default=4)
    r.add_argument("--cut-nodes", type=int, default=400000)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
