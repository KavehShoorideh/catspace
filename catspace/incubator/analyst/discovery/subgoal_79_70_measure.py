"""PLAN 79.70 PART F (SYSTEM_SPEC 11 block "The reading under a need is a means-ends search over defects"; ledger rows 70, 68, 65; sleep only, no player, no outside engine, no outside model).
THE MEASURE OF THE TREE OVER DEFECTS. On the positions 1, 3 and 5 plies before the end of people's games from data/records/lichess_2019-01 -- games the rules say ended by the leader (the kind GIVEN in rules/given/<game>/royal.json), and games that did not end so, at the same distances --
the first imagined end of the asker is made (cs_tactics::endpicture) and each of its lacks is a goal of the tree (cs_tactics::subgoal). Beside the tree stand (a) the sound reading (needask::ask_need), the REFEREE, never called inside the tree, (b) arrival's least count, (c) the move played, (d) what the game itself then showed.
Names no game: the game's name is an argument, the layers and the harness (rust/engine/tactics/tests/subgoal_harness_79_70.rs) read the rules. Every number is an OBS line. Players' ids are never read: the columns read are the number of plies, the result and the moves. A Pool of real processes over all cores, launched from this file.

  subgoal_79_70_measure.py run --game <name> --games N --tag T [--offset O] [--jobs J] [--plies 1,3,5] [--k K] [--other-per-shard C]
Files under artifacts/experiments/subgoal_79_70/<tag>/ through catspace.io.paths (never staged): rows_*.jsonl (the harness's), goal_rows.jsonl, pos_rows.jsonl, records.jsonl (one record for every goal the trees expanded; the referee's word and what the game showed on the root of each).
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
NAME = "subgoal_79_70"
TEST = "subgoal_harness_79_70"
TREE_WORDS = ["holds", "one_move", "needs", "no", "cut"]
REF_WORDS = ["by_force", "if_left_alone", "cannot_arrive", "gap"]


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


def report(rows: list[dict], tag: str, plies: list[int], k: int) -> None:
    done = [r for r in rows if r["t"] == "done"]
    pos = [r for r in rows if r["t"] == "pos"]
    goals = [r for r in rows if r["t"] == "goal"]
    print(f"OBS 79.70 F {tag}: games read {sum(d['games_read'] for d in done)}, replayed whole {sum(d['replayed'] for d in done)}, ended by the leader {sum(d['ended_by_leader'] for d in done)}, other games taken {sum(d['other_taken'] for d in done)}; positions {len(pos)}, goals (lacks read) {len(goals)}; own moves k {k}")
    for kind in ("ended", "other"):
        for n in plies:
            ps = [r for r in pos if r["kind"] == kind and r["n"] == n]
            gs = [r for r in goals if r["kind"] == kind and r["n"] == n]
            if not ps:
                continue
            label = f"[{kind} games, {n} plies before the end]"
            withend = [r for r in ps if r["listed"] > 0]
            print(f"OBS 79.70 F {label}: positions {len(ps)}; with an imagined end {len(withend)}; goals read {len(gs)} (lacks of the first end, mean {mean(r['goals_read'] for r in withend):.2f} a position; run-on rows not read {sum(r['skipped_variant'] for r in withend)})")
            # (1) the tree's verdict beside the referee's
            table = collections.Counter((r["tree"], r["referee"]) for r in gs)
            print(f"OBS 79.70 F {label} (1) tree verdict by referee word (counts): " + "; ".join(f"{t}: " + ", ".join(f"{w} {table[(t, w)]}" for w in REF_WORDS if table[(t, w)]) for t in TREE_WORDS if any(table[(t, w)] for w in REF_WORDS)))
            # (2) the first move the tree names against the move played
            named = [r for r in withend if r["tree_firsts"]]
            hit_any = sum(1 for r in named if r["hit_tree_any"])
            hit_first = sum(1 for r in named if r["hit_tree_first_goal"])
            arr = [r for r in withend if r["hit_arrival_first_end"] is not None]
            hit_arr = sum(1 for r in arr if r["hit_arrival_first_end"])
            print(f"OBS 79.70 F {label} (2) positions where the tree names a first move {len(named)} of {len(withend)}: the move played is the tree's first move of ANY lack {hit_any} ({pct(hit_any, len(named))} pct), of the FIRST lack {hit_first} ({pct(hit_first, len(named))} pct); "
                  f"79.68's own rate (a first move of the first end's ways) on the positions with an end {hit_arr} of {len(arr)} ({pct(hit_arr, len(arr))} pct); the even draw (one over the allowed moves) {100.0 * mean(1.0 / r['nmoves'] for r in named):.1f} pct, matched to the number of first moves the tree named {100.0 * mean(min(1.0, len(r['tree_firsts']) / r['nmoves']) for r in named):.1f} pct")
            # (3) where the referee says it cannot arrive
            cant = [r for r in gs if r["referee"] == "cannot_arrive"]
            said = collections.Counter(r["tree"] for r in cant)
            causes = collections.Counter(r["cause"] for r in cant if r["tree"] == "no")
            print(f"OBS 79.70 F {label} (3) referee says cannot arrive in {len(cant)} goals: the tree says {dict(said)}; of the tree's no, the cause named {dict(causes.most_common())} (no cause named: {sum(1 for r in cant if r['tree'] == 'no' and not r['cause'])})")
            other = [r for r in gs if r["referee"] in ("by_force", "if_left_alone")]
            print(f"OBS 79.70 F {label} (3) the other way: referee says by force or if left alone in {len(other)} goals: the tree says {dict(collections.Counter(r['tree'] for r in other))}")
            # (4) nodes and wall
            if gs:
                print(f"OBS 79.70 F {label} (4) a GOAL: tree goals expanded mean {mean(r['tree_goals'] for r in gs):.1f} (max {max(r['tree_goals'] for r in gs)}), wall mean {mean(r['tree_ms'] for r in gs):.2f} ms (max {max(r['tree_ms'] for r in gs):.1f}); arrival's positions mean {mean(r['arr_nodes'] for r in gs):.0f}, wall mean {mean(r['arr_ms'] for r in gs):.2f} ms (max {max(r['arr_ms'] for r in gs):.1f}); the referee's nodes mean {mean(r['referee_nodes'] for r in gs):.0f}, wall mean {mean(r['referee_ms'] for r in gs):.1f} ms")
            if withend:
                print(f"OBS 79.70 F {label} (4) a POSITION: the tree over the lacks of the first end: wall mean {mean(r['tree_ms'] for r in withend):.2f} ms, goals expanded mean {mean(r['tree_goals'] for r in withend):.1f}; 79.68's imagination (arrival over every end, the same positions): wall mean {mean(r['ms_imagine'] for r in withend):.1f} ms, positions mean {mean(r['imagine_nodes'] for r in withend):.0f}")
    gs = goals
    if not gs:
        return
    print(f"OBS 79.70 F {tag} verdicts of all goals: {dict(collections.Counter(r['tree'] for r in gs))}; referee words {dict(collections.Counter(r['referee'] for r in gs))}")
    cut = collections.Counter(r["cause"] for r in gs if r["tree"] == "cut")
    print(f"OBS 79.70 F {tag} the tree cut (counted, never a no): {dict(cut)}; goals with a cut inside the tree {sum(1 for r in gs if r['tree_stats'][3] or r['tree_stats'][4])} of {len(gs)}; loops met {sum(r['tree_stats'][5] for r in gs)}")
    said = [r for r in gs if r["tree"] in ("one_move", "needs")]
    # arrival and the tree: the two counts of own moves
    agree = sum(1 for r in said if r["arr_least"] == r["tree_cost"])
    arr_fewer = sum(1 for r in said if r["arr_least"] is not None and r["arr_least"] < r["tree_cost"])
    arr_more = sum(1 for r in said if r["arr_least"] is not None and r["arr_least"] > r["tree_cost"])
    arr_none = sum(1 for r in said if r["arr_least"] is None)
    print(f"OBS 79.70 F {tag} own moves, the tree beside arrival (a cross-reading, the other side passing) on the {len(said)} goals the tree says one move or needs: the counts agree {agree}, arrival says fewer {arr_fewer}, arrival says more {arr_more}, arrival finds no way within k {arr_none}")
    notree = [r for r in gs if r["tree"] in ("no", "cut")]
    print(f"OBS 79.70 F {tag} on the {len(notree)} goals the tree says no or cut: arrival finds a way within k in {sum(1 for r in notree if r['arr_least'] is not None)}")
    # mended is not assumed
    rp = [r for r in said if r["replay_playable"] is not None]
    bad = [r for r in rp if r["replay_diff"]]
    print(f"OBS 79.70 F {tag} the plan replayed on the counterfactual boards: {len(rp)} plans, every step made and every defect read again clean in {len(rp) - len(bad)}; with a difference {len(bad)} (not playable {sum(1 for r in rp if not r['replay_playable'])}, the goal's row not holding at the end {sum(1 for r in rp if r['replay_goal_holds'] is False)}); differences counted {sum(r['replay_diff'] for r in rp)}")
    print(f"OBS 79.70 F {tag} what the game itself then showed (the goal's row held at a later position of the game within the plies read): all goals {sum(1 for r in gs if r['showed'])} of {len(gs)} ({pct(sum(1 for r in gs if r['showed']), len(gs))} pct); where the tree said one move or needs {sum(1 for r in said if r['showed'])} of {len(said)} ({pct(sum(1 for r in said if r['showed']), len(said))} pct); where it said no {sum(1 for r in gs if r['tree'] == 'no' and r['showed'])} of {sum(1 for r in gs if r['tree'] == 'no')}")
    # the other side
    withv = [r for r in said if r["vetoes"]]
    print(f"OBS 79.70 F {tag} the other side's vetoes on the {len(said)} goals with a plan: no veto found {len(said) - len(withv)}, vetoes found {len(withv)} (mean {mean(r['vetoes'] for r in withv):.1f} a goal; the tree has an answer to {sum(r['vetoes_answered'] for r in withv)} of {sum(r['vetoes'] for r in withv)}); rows read mean {mean(r['veto_rows'] for r in said):.1f}; wall mean {mean(r['veto_ms'] for r in said):.2f} ms")
    # the records
    recs = [rec for r in gs for rec in r["records"]]
    by_def: collections.Counter = collections.Counter()
    for rec in recs:
        for kind, n in rec["defects"]:
            by_def[kind] += n
    print(f"OBS 79.70 F {tag} the records: {len(recs)} (one for every goal the trees expanded); by verdict {dict(collections.Counter(r['verdict'] for r in recs))}; defects by kind {dict(by_def.most_common())}; by relation {dict(collections.Counter(r['relation'] + ('(neg)' if r['neg'] else '') for r in recs))}")


def agrees(tree_word: str, ref: str) -> bool:
    """The tree and the referee say the same kind of thing: a plan (holds, one move, needs) beside by force or if left alone; no beside cannot arrive. A cut or a gap agrees with nothing."""
    return (tree_word in ("holds", "one_move", "needs") and ref in ("by_force", "if_left_alone")) or (tree_word == "no" and ref == "cannot_arrive")


def report_modes(rows: list[dict], tag: str, plies: list[int]) -> None:
    """Best first beside depth first at an equal budget of goals (the same goals of the first imagined end; depth first has the budget for each goal, best first the sum for all of them from one heap); and part G (the roots of both sides)."""
    goals = [r for r in rows if r["t"] == "goal" and r.get("bf") is not None]
    for kind in ("ended", "other"):
        gs = [r for r in goals if r["kind"] == kind]
        if not gs:
            continue
        label = f"[{kind} games, all distances]"
        df_cut = sum(1 for r in gs if r["tree"] == "cut")
        bf_cut = sum(1 for r in gs if r["bf"] == "cut")
        dfp = [r["df_first_plan"] for r in gs if r["df_first_plan"] is not None]
        bfp = [r["bf_first_plan"] for r in gs if r["bf_first_plan"] is not None]
        both = [r for r in gs if r["tree_cost"] is not None and r["bf_cost"] is not None]
        print(f"OBS 79.70 F modes {label}: {len(gs)} goals. A verdict other than cut: depth first {len(gs) - df_cut} ({pct(len(gs) - df_cut, len(gs))} pct), best first {len(gs) - bf_cut} ({pct(len(gs) - bf_cut, len(gs))} pct)")
        print(f"OBS 79.70 F modes {label}: goals expanded to the first plan (where one was found): depth first mean {mean(dfp):.1f} over {len(dfp)} goals, best first mean {mean(bfp):.1f} over {len(bfp)} goals; goals made a goal asked: depth first mean {mean(r['tree_goals'] for r in gs):.1f}, best first mean {mean(r['bf_goals'] / max(1, r['bf_n_goals']) for r in gs):.1f}; wall a goal: depth first {mean(r['tree_ms'] for r in gs):.2f} ms, best first {mean(r['bf_ms'] / max(1, r['bf_n_goals']) for r in gs):.2f} ms")
        print(f"OBS 79.70 F modes {label}: agreement with the referee (a plan beside by force or if left alone, no beside cannot arrive): depth first {sum(1 for r in gs if agrees(r['tree'], r['referee']))} of {len(gs)}, best first {sum(1 for r in gs if agrees(r['bf'], r['referee']))} of {len(gs)}; the two modes' own moves equal where both say a plan {sum(1 for r in both if r['tree_cost'] == r['bf_cost'])} of {len(both)}; best first read {sum(r['bf_read'] for r in gs)} defects, dropped as no better than a plan found {sum(r['bf_pruned'] for r in gs)}, left in the heap unread {sum(r['bf_heap_left'] for r in gs)} (counted once for each goal of an end)")
    ro = [r for r in rows if r["t"] == "roots"]
    for kind in ("ended", "other"):
        for n in plies:
            rs = [r for r in ro if r["kind"] == kind and r["n"] == n]
            if not rs:
                continue
            fm = [r for r in rs if r["first_move"]]
            hit = sum(1 for r in fm if r["hit_first_root"])
            label = f"[{kind} games, {n} plies before the end]"
            print(f"OBS 79.70 G {label}: positions {len(rs)}; roots a position mean {mean(r['roots'] for r in rs):.1f} (ticked at once {mean(r['ticked'] for r in rs):.1f}, with a plan {mean(r['with_plan'] for r in rs):.1f}); goals made mean {mean(r['goals'] for r in rs):.0f}, defects read {mean(r['read'] for r in rs):.0f}, left in the heap {mean(r['heap_left'] for r in rs):.0f}; wall a position {mean(r['wall_ms'] for r in rs):.1f} ms (max {max(r['wall_ms'] for r in rs):.0f}) against {mean(r['leader_only_ms'] for r in rs):.1f} ms for the leader's end alone (imagination and trees)")
            print(f"OBS 79.70 G {label}: the first root not ticked with a plan, by kind {dict(collections.Counter(r['first_root_kind'] for r in rs))}; our own leader is asked (not ticked) in {sum(1 for r in rs if r['own_leader_open'])} positions; the move played is the first move of the first root's cheapest plan in {hit} of {len(fm)} positions ({pct(hit, len(fm))} pct); the even draw {100.0 * mean(1.0 / r['nmoves'] for r in fm):.1f} pct")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games, a.offset)
    exe = harness_binary()
    plies = [int(x) for x in a.plies.split(",")]
    base = {"SG_GAME": a.game, "SG_PLIES": a.plies, "SG_K": a.k, "SG_NODES": a.nodes, "SG_TREE_NODES": a.tree_nodes, "SG_ASK_NODES": a.ask_nodes, "SG_ASK_DEPTH": a.ask_depth, "SG_OTHER_CAP": a.other_per_shard, "SG_ROOT_NODES": a.root_nodes}
    tag = f"[{a.game}, {len(games)} games of {FOLDER}]"
    rows = run_shards(exe, games, out_dir, a.jobs, base)
    (out_dir / "goal_rows.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "records"}) + "\n" for r in rows if r["t"] == "goal"))
    (out_dir / "pos_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["t"] == "pos"))
    with (out_dir / "records.jsonl").open("w") as f:
        for r in rows:
            if r["t"] == "goal":
                for rec in r["records"]:
                    if not rec["means"]:
                        continue  # a goal that held, or was cut before its means were listed, is counted in the report and not written
                    f.write(json.dumps(dict(rec, kind_of_game=r["kind"], plies_before_end=r["n"])) + "\n")
    report(rows, tag, plies, a.k)
    report_modes(rows, tag, plies)
    print(f"OBS 79.70 F {tag}: rows are in {out_dir}")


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
    r.add_argument("--tree-nodes", type=int, default=2000)
    r.add_argument("--ask-nodes", type=int, default=5000)
    r.add_argument("--ask-depth", type=int, default=4)
    r.add_argument("--root-nodes", type=int, default=6000)
    r.add_argument("--other-per-shard", type=int, default=1000000)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
