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
    res = subprocess.run([exe, "--ignored", "--nocapture", "--exact", env["EX_TEST"]], cwd=ENGINE / "tactics", env=e, capture_output=True, text=True)
    return res.returncode, res.stderr[-400:] if res.returncode else ""


def run_shards(games, out_dir: Path, jobs: int, extra: dict, mode: str = "find") -> list[dict]:
    exe = harness_binary()
    work = []
    for i in range(jobs):
        sh = games[i::jobs]
        if not sh:
            continue
        gf = out_dir / f"{mode}_games_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"EX_GAMES": str(gf), "EX_OUT": str(out_dir / f"{mode}_{i}.jsonl"), "EX_TEST": "harness" if mode == "find" else "match_harness"}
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
    forms_report(reached, out_dir)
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
    (out_dir / "games.json").write_text(json.dumps({"n": a.games, "start": a.start, "step": a.step}))
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(rows, a.tag, out_dir, a)


ENOUGH = 10                  # a form is read on the confirm split only with at least this many fresh answers (a count, as the plan says "enough matches")


def fkey(r: dict) -> str:
    """A form with its claim: the canonical key of the frame, the amount the goal asks for and the plies it has."""
    return f"{r['form']['key']}:{r['form']['amount']:g}:{r['form']['plies']}"


def forms_report(reached: list, out_dir: Path) -> None:
    forms: dict = {}
    for r in reached:
        e = forms.setdefault(fkey(r), {"key": fkey(r), "games": set(), "count": 0, "row": r["form"]})
        e["games"].add(r["g"])
        e["count"] += 1
    n = len(reached)
    hist = collections.Counter(len(f["games"]) for f in forms.values())
    back = sum(f["count"] for f in forms.values() if len(f["games"]) >= 2)
    print(f"OBS 79.64 D find: {n} instances, {len(forms)} distinct forms (places anonymous, directions from the owner's side, the hand mirrored, edges kept where a run ends at the board's end); forms seen in 3 or more games {sum(1 for f in forms.values() if len(f['games']) >= 3)}")
    print(f"OBS 79.64 D find: instances whose form came back in another game: {back} of {n} ({pct(back, n)} pct); games-per-form histogram (games: forms) {dict(sorted(hist.items()))}; places per frame, mean {mean(len(f['row']['places']) for f in forms.values()):.1f}")
    own = sum(1 for r in reached if r["form"]["own_absent_ok"])
    print(f"OBS 79.64 D find: the absent part (no unit of the other side outside the frame bears on a frame place or may move onto one or onto a unit of the owner's side) is true at the instance's own position in {own} of {n} ({pct(own, n)} pct)")
    for f in sorted(forms.values(), key=lambda f: -len(f["games"]))[:5]:
        print(f"OBS 79.64 D find top: {f['count']} instances in {len(f['games'])} games, {len(f['row']['places'])} places, {len(f['row']['unit_places'])} units, key {f['key']}")
    (out_dir / "forms.jsonl").write_text("".join(json.dumps({"key": k, "games": sorted(f["games"]), "count": f["count"], **f["row"]}) + "\n" for k, f in forms.items()))


def old_hold_range():
    """79.62's kept run: the share of fresh answers in which a form's outcome held, per form with at least ENOUGH answers (read from the file, not typed)."""
    base = Path(paths.experiment(OLD_RUN, "long", "x")).parent
    per: dict = collections.defaultdict(lambda: [0, 0])
    for f in sorted(base.glob("match_[0-9].jsonl")):
        for x in f.read_text().splitlines():
            r = json.loads(x)
            if r["t"] == "match":
                per[r["form"]][0] += r["asked"]
                per[r["form"]][1] += r["holds"]
    shares = [100.0 * h / a for a, h in per.values() if a >= ENOUGH]
    return (min(shares), max(shares), len(shares)) if shares else None


def cmd_confirm(a) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    meta = json.loads((out_dir / "games.json").read_text())
    games = read_games(meta["n"])
    theirs = [g for g in games if g[0] % 2 == 1]
    forms = [json.loads(x) for x in (out_dir / "forms.jsonl").read_text().splitlines() if x.strip()]
    cand = [f for f in forms if len(f["games"]) >= a.min_games]
    print(f"OBS 79.64 E confirm: {len(forms)} forms from the find split, {len(cand)} of them seen in {a.min_games} or more find games, read over {len(theirs)} confirm games")
    if not cand:
        return
    ff = out_dir / "forms_for_match.jsonl"
    ff.write_text("".join(json.dumps({"key": f["key"], "pattern": f["pattern"], "places": f["places"], "unit_places": f["unit_places"], "empty": f["empty"], "first": f["first"], "us": f["us"], "amount": f["amount"], "plies": f["plies"]}) + "\n" for f in cand))
    rows = run_shards(theirs, out_dir, a.jobs, {"EX_FROM": meta["start"], "EX_STEP": meta["step"], "EX_CARRY": 6, "EX_FORMS": ff, "EX_PER": a.per}, mode="match")
    positions = sum(r["positions"] for r in rows if r["t"] == "end")
    M = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["t"] != "match":
            continue
        m = M[r["form"]]
        for k in ("bindings", "cut", "absent_ok", "no_move", "held", "wrong", "gap"):
            m[k] += r[k]
        m["positions"] += 1
    asked = lambda m: m["held"] + m["wrong"] + m["gap"]
    matched = [k for k in M if M[k]["bindings"] > 0]
    with_absent = [k for k in matched if M[k]["absent_ok"] > 0]
    answered = [k for k in M if M[k]["held"] + M[k]["wrong"] > 0]
    enough = [k for k in answered if M[k]["held"] + M[k]["wrong"] >= ENOUGH]
    every = [k for k in enough if M[k]["wrong"] == 0]
    tot = lambda f: sum(f(M[k]) for k in M)
    print(f"OBS 79.64 E confirm: {positions} confirm positions; forms that matched somewhere {len(matched)}, with the absent part also true {len(with_absent)}, asked fresh (the first move made, the goal read from there) {len(answered)}; with at least {ENOUGH} fresh answers {len(enough)}; of those that held every time {len(every)}; join cut by its fuse {tot(lambda m: m['cut'])} times")
    print(f"OBS 79.64 E confirm: over all forms, matches {tot(lambda m: m['bindings'])} bindings at {tot(lambda m: m['positions'])} position-form pairs; absent part true {tot(lambda m: m['absent_ok'])}; the first move not legal {tot(lambda m: m['no_move'])}; fresh answers: held {tot(lambda m: m['held'])}, wrong {tot(lambda m: m['wrong'])}, gaps {tot(lambda m: m['gap'])}; held {pct(tot(lambda m: m['held']), tot(lambda m: m['held'] + m['wrong']))} pct of the answered")
    old = old_hold_range()
    if old:
        print(f"OBS 79.64 E confirm: beside 79.62's kept run, where the share of fresh answers in which a form's outcome held was {old[0]:.1f} to {old[1]:.1f} pct over its {old[2]} forms with at least {ENOUGH} answers")
    for k in sorted(enough, key=lambda k: -asked(M[k]))[:10]:
        m = M[k]
        print(f"OBS 79.64 E confirm form {k}: matched at {m['positions']} positions, {m['bindings']} bindings, absent part true {m['absent_ok']}, answered {m['held'] + m['wrong']}, held {m['held']} ({pct(m['held'], m['held'] + m['wrong'])} pct), gaps {m['gap']}")
    by_key = {f["key"]: f for f in cand}
    cands = []
    for k in enough:
        m = M[k]
        n = m["held"] + m["wrong"]
        standing = {"kind": "conjecture", "sample": f"confirm split, {n} fresh answers at {m['positions']} positions: the goal held every time"} if m["wrong"] == 0 else {"kind": "belief", "probability": m["held"] / n, "count": n}
        cands.append({"id": f"form79_64:{k}", "pattern": by_key[k]["pattern"], "standing": standing, "outcome": {"amount": by_key[k]["amount"], "plies": by_key[k]["plies"], "first": by_key[k]["first"]}})
    (out_dir / "candidates.json").write_text(json.dumps(cands, indent=1))
    print(f"OBS 79.64 E confirm: {len(cands)} candidates written to {out_dir / 'candidates.json'} (a run file; nothing is written to a store); {sum(1 for c in cands if c['standing']['kind'] == 'conjecture')} with standing conjecture, {sum(1 for c in cands if c['standing']['kind'] == 'belief')} with standing belief")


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
    c = sub.add_parser("confirm")
    c.add_argument("--tag", required=True)
    c.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    c.add_argument("--min-games", type=int, default=3)
    c.add_argument("--per", type=int, default=4)
    a = ap.parse_args()
    {"find": cmd_find, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
