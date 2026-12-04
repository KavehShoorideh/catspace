"""PLAN 79.71 PART F (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The progress of a subgoal is read from the form of the goal"; ledger rows 70, 74; sleep only, no player, no outside engine, no outside model).
THE SHORT MEASURE of the joint plan and the plan tree, on the positions 1, 3 and 5 plies before the end of people's games from data/records/lichess_2019-01 (the same positions as plan 79.70's measure: games the rules say ended by the leader given in
rules/given/<game>/royal.json, and other games). Names no game: the game's name is an argument; the harness (rust/engine/tactics/tests/joint_harness_79_71.rs) reads the rules. Every number is an OBS line. Players' ids are never read.

  joint_79_71_measure.py run --game <name> --games N --tag T [--offset O] [--jobs J] [--plies 1,3,5] [--k K] [--pt-k K] [--other-per-shard C]
Files under artifacts/experiments/joint_79_71/<tag>/ through catspace.io.paths (never staged): rows_*.jsonl (the harness's), pos_rows.jsonl (one row a position, small).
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
MIN_PLIES = 6
NAME = "joint_79_71"
TEST = "joint_harness_79_71"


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


def run_shards(exe: str, games, out_dir: Path, jobs: int, extra: dict) -> list[dict]:
    work = []
    for i in range(jobs):
        sh = [g for g in games if g[0] % jobs == i]
        if not sh:
            continue
        gf = out_dir / f"games_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"SG_GAMES": str(gf), "SG_OUT": str(out_dir / f"rows_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env in work:
        rows += [json.loads(x) for x in Path(env["SG_OUT"]).read_text().splitlines() if x.strip()]
    return rows


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def report(rows: list[dict], tag: str, plies: list[int], k: int, pt_k: int) -> None:
    done = [r for r in rows if r["t"] == "done"]
    pos = [r for r in rows if r["t"] == "pos"]
    print(f"OBS 79.71 F {tag}: games read {sum(d['games_read'] for d in done)}, replayed whole {sum(d['replayed'] for d in done)}, ended by the leader {sum(d['ended_by_leader'] for d in done)}, other games taken {sum(d['other_taken'] for d in done)}; positions {len(pos)}; own moves k {k}, plan tree k {pt_k}")
    for kind in ("ended", "other"):
        for n in plies:
            ps = [r for r in pos if r["kind"] == kind and r["n"] == n]
            if not ps:
                continue
            label = f"[{kind} games, {n} plies before the end]"
            withend = [r for r in ps if r["listed"] > 0]
            plain = [r for r in withend if r["plain"] and r["plain"] == r["lacks"]]
            joint = [r for r in plain if r["j_plans"] > 0]
            print(f"OBS 79.71 F {label}: positions {len(ps)}; with an imagined end {len(withend)}; with every lack a plain bear row {len(plain)}")
            # (1) the tree of each lack, its plan replayed (the 79.70 count beside, from its own printed file)
            plans = sum(r["df_plans"] for r in withend)
            diff = sum(r["df_diff"] for r in withend)
            unp = sum(r["df_unplayable"] for r in withend)
            print(f"OBS 79.71 F {label} (1) the tree of each lack after part A: plans {plans}, replayed with a difference {diff} ({pct(diff, plans)} pct), not playable {unp}; means read again and refused {sum(r['df_reread_no'] for r in withend)}; two-step means made {sum(r['df_far'] for r in withend)}; goals expanded {sum(r['df_goals'] for r in withend)}; wall {sum(r['df_ms'] for r in withend):.0f} ms in all")
            # (2) the joint plan
            named = [r for r in plain if r["j_first"]]
            hit_j = sum(1 for r in named if r["hit_joint"])
            hit_a = sum(1 for r in withend if r["hit_arrival"])
            print(f"OBS 79.71 F {label} (2) an end gets a joint plan in {len(joint)} of {len(plain)} ends read ({pct(len(joint), len(plain))} pct); two-step means needed in {sum(1 for r in plain if r['j_far'])}; the joint plan's first move is the move played in {hit_j} of {len(named)} ({pct(hit_j, len(named))} pct); the first end's ways of 79.68: {hit_a} of {len(withend)} ({pct(hit_a, len(withend))} pct); the even draw (one over the allowed moves) {100.0 * mean(1.0 / r['nmoves'] for r in ps):.1f} pct")
            print(f"OBS 79.71 F {label} (2) joint plan: assignments read mean {mean(r['j_assign'] for r in plain):.1f}, refused mean {mean(r['j_refused'] for r in plain):.1f}, plans held mean {mean(r['j_plans'] for r in plain):.2f}, wall mean {mean(r['j_ms'] for r in plain):.2f} ms; own moves of the first plan {dict(collections.Counter(r['j_cost'] for r in joint))}")
            # (3) the plan tree
            reached = sum(1 for r in ps if r["pt_reached"])
            print(f"OBS 79.71 F {label} (3) the plan tree reaches an end the rules declare on some line in {reached} of {len(ps)} positions ({pct(reached, len(ps))} pct); its root step is the move played in {sum(1 for r in ps if r['pt_hit_first'])} ({pct(sum(1 for r in ps if r['pt_hit_first']), sum(1 for r in ps if r['pt_first']))} pct of {sum(1 for r in ps if r['pt_first'])} with a step)")
            print(f"OBS 79.71 F {label} (3) plan tree: nodes mean {mean(r['pt_nodes'] for r in ps):.1f}, wall mean {mean(r['pt_ms'] for r in ps):.1f} ms (max {max(r['pt_ms'] for r in ps):.0f}); legal replies {sum(r['pt_legal'] for r in ps)}, named {sum(r['pt_named'] for r in ps)}, do not touch {sum(r['pt_not_touch'] for r in ps)}, not read {sum(r['pt_not_read'] for r in ps)}; spirals {sum(r['pt_spirals'] for r in ps)}; lines with no plan {sum(r['pt_no_plan'] for r in ps)}, at the limit {sum(r['pt_limit'] for r in ps)}, at the budget {sum(r['pt_budget'] for r in ps)}, not built {sum(r['pt_not_built'] for r in ps)}")
    allp = pos
    if allp:
        print(f"OBS 79.71 F {tag} all positions: the plan tree root leaf words {dict(collections.Counter((r['pt_root_leaf'] or 'a step').split(':')[0] for r in allp))}")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games, a.offset)
    exe = harness_binary()
    plies = [int(x) for x in a.plies.split(",")]
    base = {"SG_GAME": a.game, "SG_PLIES": a.plies, "SG_K": a.k, "SG_NODES": a.nodes, "SG_TREE_NODES": a.tree_nodes, "SG_OTHER_CAP": a.other_per_shard, "SG_PT_K": a.pt_k, "SG_PT_NODES": a.pt_nodes, "SG_PT_END_NODES": a.pt_end_nodes}
    tag = f"[{a.game}, {len(games)} games of {FOLDER}]"
    rows = run_shards(exe, games, out_dir, a.jobs, base)
    (out_dir / "pos_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["t"] == "pos"))
    report(rows, tag, plies, a.k, a.pt_k)
    print(f"OBS 79.71 F {tag}: rows are in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--game", required=True)
    r.add_argument("--games", type=int, default=1000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--tag", default="short")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--plies", default="1,3,5")
    r.add_argument("--k", type=int, default=2)
    r.add_argument("--pt-k", type=int, default=3)
    r.add_argument("--nodes", type=int, default=200000)
    r.add_argument("--tree-nodes", type=int, default=2000)
    r.add_argument("--pt-nodes", type=int, default=60)
    r.add_argument("--pt-end-nodes", type=int, default=50000)
    r.add_argument("--other-per-shard", type=int, default=15)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
