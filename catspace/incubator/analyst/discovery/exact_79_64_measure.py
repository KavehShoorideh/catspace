"""PLAN 79.64 (SYSTEM_SPEC 11 block "An exact frame is read off a proof"; ledger rows 64, 63, 62; piece: the fact engine's exact frames over layer 4's sound reading; sleep only, no player, no outside engine, no outside model).
Drives the Rust harness (rust/engine/tactics/tests/exact_79_64.rs) over human games through a process pool of real processes, and tallies. Every number is printed as an OBS line; nothing is quoted from here that a line did not print.
Names no object of the game: a game is its moves as the outside library wrote them, only the number of plies and the moves are read, no player id.

  python exact_79_64_measure.py find --games N --tag T [--jobs J] [--start S] [--step K] [--depth D]     parts A, B, C and F on the FIND split (even game numbers):
        A the outcome as a goal of the sound reading (how many positions have a proved outcome, at what depth read in full, how many gaps), C the support read off the tree beside 79.62's, F the judge (1 inside the tree, 2 beside it, 3 along the game);
        the wrong cases of F(1) and ten reached frames are written to cases.json for `exact_79_64_print.py`.
Files under artifacts/experiments/exact_79_64/<tag>/ through catspace.io.paths (never staged).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "rust" / "engine"
FOLDER = "lichess_2019-01"
MIN_PLIES = 40
NAME = "exact_79_64"
OLD_RUN = "frames_79_62"


def read_games(n: int) -> list[tuple[int, str]]:
    """The first n games of at least MIN_PLIES plies, as (number, moves); the number is the position in this list. Only the number of plies and the moves are read."""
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
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "exact_79_64", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-600:]}")
    for line in res.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "exact_79_64" and m.get("executable"):
            return m["executable"]
    raise SystemExit("no test binary of exact_79_64")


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
        gf = out_dir / f"find_games_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"EX_GAMES": str(gf), "EX_OUT": str(out_dir / f"find_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env in work:
        rows += [json.loads(x) for x in Path(env["EX_OUT"]).read_text().splitlines() if x.strip()]
    return rows


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def old_support_rows() -> tuple[float, float] | None:
    """79.62's kept run: the mean rows of the narrow and of the wide support, printed beside ours (read from the file, not typed)."""
    f = Path(paths.experiment(OLD_RUN, "long", "instances.jsonl"))
    if not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return mean(r["n_narrow"] for r in rows), mean(r["n_wide"] for r in rows)


def report(rows: list, tag: str, out_dir: Path, a) -> None:
    pos = [r for r in rows if r["t"] == "pos"]
    games = len({r["g"] for r in pos})
    ans = collections.Counter(r["answer"] for r in pos)
    reached = [r for r in pos if r["answer"] == "reached"]
    outs = [r for r in pos if r["answer"] == "out"]
    print(f"OBS 79.64 A: {len(pos)} positions sampled along {games} games, depth {a.depth} plies, {a.nodes} nodes for the reading; answers {dict(ans)}")
    print(f"OBS 79.64 A: a proved outcome (an amount of the record reached, with its proof tree) at {len(reached)} positions ({pct(len(reached), len(pos))} pct); out of reach at the depth read in full {len(outs)} (depth read {dict(collections.Counter(r['depth'] for r in outs))}); gaps: the budget cut the reading {ans['unsettled']}, the tree not completed {ans['gap']}")
    if not reached:
        return
    print(f"OBS 79.64 A: amounts reached {dict(sorted(collections.Counter(r['amount'] for r in reached).items()))}; plies of the proof {dict(sorted(collections.Counter(r['plies'] for r in reached).items()))}; nodes of the reading, mean {mean(r['nodes'] for r in reached):.0f}")
    old = old_support_rows()
    olds = f"; 79.62 of the kept run read narrow {old[0]:.1f} and wide {old[1]:.1f} rows" if old else ""
    print(f"OBS 79.64 C: support of the frame, rows (the units and moves, what stands on the places moved to and through): mean {mean(r['support']['rows'] for r in reached):.1f}, largest {max(r['support']['rows'] for r in reached)}, with the counts of units read at the leaves in {sum(1 for r in reached if r['support']['counts'])} of {len(reached)}{olds}")
    t = lambda k: sum(r["replies"][k] for r in reached)
    pp = sum(r["replies"]["positions"] for r in reached)
    print(f"OBS 79.64 C: the trees hold {pp} reply positions ({mean(r['tree']['reply_positions'] for r in reached):.1f} a tree) and {sum(r['tree']['replies'] for r in reached)} replies; generic {t('generic')}, special {t('special')} ({pct(t('special'), t('generic') + t('special'))} pct special); per reply position generic {t('generic') / pp:.1f}, special {t('special') / pp:.1f}; positions with no shared proof {t('unshared')}")
    print(f"OBS 79.64 C: units of the other side per reply position: present (a special reply is theirs) {t('present') / pp:.2f}, absent {t('absent') / pp:.2f}")
    tops = [r["top"] for r in reached if "top" in r]
    print(f"OBS 79.64 C: first reply position of each frame ({len(tops)}): replies {mean(x['replies'] for x in tops):.1f}, generic {mean(x['generic'] for x in tops):.1f}, special {mean(x['special'] for x in tops):.1f}, present {mean(len(x['present']) for x in tops):.1f}, absent {mean(len(x['absent']) for x in tops):.1f}")
    S = lambda k, sub: sum(r[k][sub] if k != "j_beside" else 0 for r in reached)
    jin = {k: sum(r["j_in"][k] for r in reached) for k in ("stood", "wrong", "gap")}
    print(f"OBS 79.64 F(1) inside the tree (every generic reply asked fresh): stood {jin['stood']}, wrong {jin['wrong']}, gaps {jin['gap']}; frames with a wrong case {sum(1 for r in reached if r['j_in']['wrong'])} of {len(reached)}")
    jin_deep = {k: sum(r["j_in_deep"][k] for r in reached) for k in ("stood", "wrong", "gap")}
    print(f"OBS 79.64 F(1) of those, the replies after which the proof still has plies to go (the goal does not already hold there): stood {jin_deep['stood']}, wrong {jin_deep['wrong']}, gaps {jin_deep['gap']}; the others hold at once because the reply changed no count the goal reads")
    for which in ("claim", "all"):
        jbeside = {k: sum(r["j_beside"][which][k] for r in reached) for k in ("stood", "wrong", "gap")}
        what = "the reply also meets nothing in the support" if which == "claim" else "any reply"
        print(f"OBS 79.64 F(2) beside the tree (another first move that meets nothing in the support, then {what}): stood {jbeside['stood']}, wrong {jbeside['wrong']}, gaps {jbeside['gap']}; other first moves tried {sum(r['j_beside']['other_moves'] for r in reached)}")
    jalong = {k: sum(r["j_along"]["tally"][k] for r in reached) for k in ("stood", "wrong", "gap")}
    fell = collections.Counter(r["j_along"]["fell_at"] for r in reached)
    print(f"OBS 79.64 F(3) along the game (the support carried while no move meets it, asked fresh at each position of the asker): stood {jalong['stood']}, wrong {jalong['wrong']}, gaps {jalong['gap']}; the support was met at move {dict(sorted((str(k), v) for k, v in fell.items()))}")
    jbeside_cases = [dict(c, game=r["g"], ply=r["ply"], state=r["state"], first=r["first"], amount=r["amount"]) for r in reached for c in r["j_beside_cases"]]
    illegal = sum(1 for c in jbeside_cases if not c["first_legal"])
    print(f"OBS 79.64 F(2) the claim's wrong cases kept ({len(jbeside_cases)} of the first four per frame): the frame's first move is no longer legal after the two moves in {illegal}, still legal and the proof fails otherwise in {len(jbeside_cases) - illegal}")
    wrong = []
    for r in reached:
        for c in r["wrong_cases"]:
            wrong.append({"game": r["g"], "ply": r["ply"], "amount": r["amount"], "first": r["first"], "state": r["state"], "support_rows": r["support_rows"], "top": r.get("top"), **c})
    frames = [{"game": r["g"], "ply": r["ply"], "amount": r["amount"], "plies": r["plies"], "first": r["first"], "state": r["state"], "support_rows": r["support_rows"], "top": r.get("top"), "j_in": r["j_in"]} for r in reached[:: max(1, len(reached) // 10)][:10]]
    (out_dir / "cases.json").write_text(json.dumps({"wrong_total": jin["wrong"], "wrong": wrong[:10], "beside_wrong": jbeside_cases[:20], "frames": frames}, indent=1))
    print(f"OBS 79.64 F(1) the first wrong cases ({min(10, len(wrong))} of {jin['wrong']}) and ten frames (every {max(1, len(reached) // 10)}th reached, not chosen) are in {out_dir / 'cases.json'}; print them with discovery/exact_79_64_print.py {tag}")


def cmd_find(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games)
    mine = [g for g in games if g[0] % 2 == 0]
    print(f"OBS 79.64 find: {len(games)} games of at least {MIN_PLIES} plies read from {FOLDER}; find split {len(mine)} games (even numbers)")
    extra = {"EX_FROM": a.start, "EX_STEP": a.step, "EX_CARRY": 6, "EX_DEPTH": a.depth, "EX_NODES": a.nodes, "EX_TREE": a.tree, "EX_FRESH": a.fresh, "EX_BESIDE_MOVES": a.beside_moves, "EX_BESIDE_REPLIES": a.beside_replies}
    rows = run_shards(mine, out_dir, a.jobs, extra)
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(rows, a.tag, out_dir, a)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--games", type=int, required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    f.add_argument("--start", type=int, default=8)
    f.add_argument("--step", type=int, default=8)
    f.add_argument("--depth", type=int, default=4)
    f.add_argument("--nodes", type=int, default=20000)
    f.add_argument("--tree", type=int, default=20000)
    f.add_argument("--fresh", type=int, default=20000)
    f.add_argument("--beside_moves", type=int, default=3)
    f.add_argument("--beside_replies", type=int, default=3)
    a = ap.parse_args()
    {"find": cmd_find}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
