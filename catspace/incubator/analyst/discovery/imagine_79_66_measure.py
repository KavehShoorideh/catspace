"""PLAN 79.66 PART D (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in"; ledger rows 66, 65, 39; sleep only, no player, no outside engine, no outside model).
THE COUNTS OF THE PLAIN IMAGINING OVER POSITIONS OF HUMAN GAMES. The imagining is a STAND-IN (its design comes later) and every line says so. For positions sampled along human games, the frames of a file the caller names are read through the wake's own door
(cs_decision::need_door::read_imagined, with no clock cut, so only counts): needs made, frames that hold now, the answer of each need, the nodes spent, and every Nth sampled position in full (the needs, their ways with the binding they reached, whether the
rows left out still hold where a way ends, whether the form's absent part is true there, the answer and the names given to the search). Drives the Rust harness (rust/engine/decision/tests/imagine_harness_79_66.rs) in a process pool of real processes and tallies.
Every number is printed as an OBS line; nothing is quoted from here that a line did not print. Names no object of the game: a game is its moves as the outside library wrote them, only the number of plies and the moves are read, no player id is read or written.
Human games are read from data/records/lichess_2019-01 only.

  imagine_79_66_measure.py run --games N --tag T --frames PATH [--jobs J] [--start S] [--step K] [--detail-every D] [--k K] [--nodes N] [--depth P] [--steps M]
Files under artifacts/experiments/imagine_79_66/<tag>/ through catspace.io.paths (never staged); cases.json holds twenty positions taken evenly, for `scripts/imagine_79_66_print.py run <tag>`.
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
NAME = "imagine_79_66"
STAND_IN = "stand-in: the plain imagining, design later"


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
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_decision", "--test", "imagine_harness_79_66", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-600:]}")
    for line in res.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "imagine_harness_79_66" and m.get("executable"):
            return m["executable"]
    raise SystemExit("no test binary of imagine_harness_79_66")


def _run(job):
    exe, env = job
    e = dict(os.environ)
    e.update(env)
    res = subprocess.run([exe, "--ignored", "--nocapture", "--exact", "harness"], cwd=ENGINE / "decision", env=e, capture_output=True, text=True)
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
        env = {"IMG_GAMES": str(gf), "IMG_OUT": str(out_dir / f"rows_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env in work:
        rows += [json.loads(x) for x in Path(env["IMG_OUT"]).read_text().splitlines() if x.strip()]
    return rows


def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def report(rows: list, out_dir: Path, a) -> None:
    pos = [r for r in rows if r["t"] == "pos"]
    L = f"[{STAND_IN}]"
    n = len(pos)
    frames_n = None
    print(f"OBS 79.66 D {L}: {n} positions sampled along {len({r['g'] for r in pos})} games (from ply {a.start}, every {a.step}th), frames from {a.frames}; arrival k {a.k} own moves, the reading {a.nodes} nodes and {a.depth} plies a need, the imagining {a.steps} matcher steps a position")
    if not n:
        return
    made = [r["made"] for r in pos]
    hist = collections.Counter(min(m, 10) for m in made)
    print(f"OBS 79.66 D {L}: needs a position: mean {mean(made):.2f}, positions with none {sum(1 for m in made if m == 0)} of {n}, histogram (10 = ten or more) {dict(sorted(hist.items()))}")
    holds = [r["holds_now"] for r in pos]
    print(f"OBS 79.66 D {L}: frames that hold now: mean {mean(holds):.2f} a position, positions with at least one {sum(1 for h in holds if h)} of {n} ({pct(sum(1 for h in holds if h), n)} pct)")
    print(f"OBS 79.66 D {L}: bindings left out: whose unmet rows already bind with another assignment {sum(r['elsewhere'] for r in pos)}; where every row holds but the form's absent part does not {sum(r['absent_false'] for r in pos)}; frames whose unit rows do not bind (summed over positions) {sum(r['unbound'] for r in pos)}")
    kinds = collections.Counter(x["verdict"] for r in pos for x in r["needs"] if x["verdict"] != "holds_now")
    print(f"OBS 79.66 D {L}: answers by kind over {sum(kinds.values())} needs: {dict(kinds)} (gap = cut by the budget, never counted as an answer)")
    byf = collections.defaultdict(collections.Counter)
    for r in pos:
        for x in r["needs"]:
            byf[x["frame"]][x["verdict"]] += 1
    for f, c in sorted(byf.items()):
        print(f"OBS 79.66 D {L}: frame {f.split(':')[-1]}: {dict(c)}")
    print(f"OBS 79.66 D {L}: nodes a position: the reading of the needs mean {mean(r['nodes'] for r in pos):.1f} (max {max(r['nodes'] for r in pos)}); matcher steps of the imagining mean {mean(r['steps'] for r in pos):.1f} (max {max(r['steps'] for r in pos)}); imagining cut by its budget at {sum(1 for r in pos if r['cut'])} positions")
    print(f"OBS 79.66 D {L}: the door's rule (IMG_STRICT, default strict): needs made {sum(r['made'] for r in pos)}, needs with a way that stands where it ends {sum(r['passing'] for r in pos)}, skipped before the reading {sum(r['skipped'] for r in pos)} (no way of one unit {sum(r['no_way'] for r in pos)}, a left-out row {sum(r['fail_left_out'] for r in pos)}, the absent part {sum(r['fail_absent'] for r in pos)}, a price {sum(r['fail_price'] for r in pos)}); asked needs answered cannot arrive and so naming nothing {sum(r['cannot_unnamed'] for r in pos)}")
    print(f"OBS 79.66 D {L}: needs asked a position mean {mean(r['asked'] for r in pos):.2f}; names the door gives the search a position mean {mean(r['n_names'] for r in pos):.2f}, positions where the door names a first move {sum(1 for r in pos if r['first'])} of {n}")
    det = [r["detail"] for r in pos if "detail" in r]
    dn = [x for d in det for x in d["needs"]]
    if dn:
        withway = [x for x in dn if x["ways"]]
        fit = [x for x in withway if any(w["dropped_hold"] and w["absent_after"] for w in x["ways"])]
        print(f"OBS 79.66 D {L}: in full at {len(det)} positions: {len(dn)} needs; the form's absent part is true at the position for {sum(1 for x in dn if x['absent_now'])}; needs with at least one way {len(withway)}; with a way whose left-out rows hold and whose absent part is true where it ends {len(fit)}")
    detailed = [r for r in pos if "detail" in r and r["detail"]["needs"] or "detail" in r and r["detail"]["holds"]]
    step = max(1, len(detailed) // 20)
    cases = detailed[::step][:20]
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"OBS 79.66 D {L}: twenty positions taken evenly (every {step}th of {len(detailed)} in full with a need or a frame that holds) are in {out_dir / 'cases.json'}; print them with scripts/imagine_79_66_print.py run {a.tag}")


def cmd_run(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    games = read_games(a.games)
    print(f"OBS 79.66 D {STAND_IN}: {len(games)} games of at least {MIN_PLIES} plies read from {FOLDER}")
    extra = {"IMG_FROM": a.start, "IMG_STEP": a.step, "IMG_FRAMES": a.frames, "IMG_K": a.k, "IMG_NODES": a.nodes, "IMG_DEPTH": a.depth, "IMG_STEPS": a.steps, "IMG_DETAIL_EVERY": a.detail_every}
    rows = run_shards(games, out_dir, a.jobs, extra)
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(rows, out_dir, a)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--games", type=int, default=100)
    r.add_argument("--tag", default="short")
    r.add_argument("--frames", required=True)
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--start", type=int, default=8)
    r.add_argument("--step", type=int, default=8)
    r.add_argument("--detail-every", type=int, default=5)
    r.add_argument("--k", type=int, default=2)
    r.add_argument("--nodes", type=int, default=2000)
    r.add_argument("--depth", type=int, default=4)
    r.add_argument("--steps", type=int, default=200000)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
