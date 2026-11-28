"""PLAN 79.62 (SYSTEM_SPEC 11 blocks "A second engine beside the first: the fact engine" and "Frames and facts are one object"; ledger rows 62, 61, 34; piece: the fact engine's record over layers 0 to 3; sleep only, no player, no outside engine, no outside model).
Drives the Rust harness (rust/engine/tactics/tests/frames_79_62.rs) over human games through a process pool of real processes, and tallies. Every number is printed as an OBS line; nothing is quoted from here that a line did not print. Names no object of the game.

  python frames_79_62_measure.py find    --games N --tag T [--jobs J] [--facts K]   parts B, C and E on the FIND split (even game numbers): instances, falling, how often the outcome is the same, the reply kept apart; the twenty cases; the general forms (part D, the find half)
  python frames_79_62_measure.py confirm --tag T [--jobs J] [--min-games M]         part D, the confirm half, on the odd game numbers: each form that came back in M games, matched over every sampled position, asked fresh; the candidates file
Files under artifacts/experiments/frames_79_62/<tag>/ through catspace.io.paths (never staged): find_*.jsonl, forms.jsonl, confirm_*.jsonl, cases.json, candidates.json. No player id is read: only the number of plies and the moves of a game.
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

from catspace.incubator.analyst.discovery import fact_graph as FG
from catspace.io import paths

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "rust" / "engine"
FOLDER = "lichess_2019-01"
MIN_PLIES = 40
VOCAB = {"derived": ["bear", "may_move"]}
ENOUGH = 10                  # a form is read on the confirm split only with at least this many fresh answers (a count, as the plan says "enough matches")


# ---------------------------------------------------------------------------------------------------------------- the games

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


def split(games, part: int):
    """The find split is the even game numbers, the confirm split the odd ones."""
    return [g for g in games if g[0] % 2 == part]


def harness_binary() -> str:
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "frames_79_62", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-600:]}")
    for line in res.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "frames_79_62" and m.get("executable"):
            return m["executable"]
    raise SystemExit("no test binary of frames_79_62")


def _run(job):
    exe, env, tag = job
    e = dict(os.environ)
    e.update(env)
    res = subprocess.run([exe, "--ignored", "--nocapture", "--exact", "harness"], cwd=ENGINE / "tactics", env=e, capture_output=True, text=True)
    return res.returncode, res.stderr[-400:] if res.returncode else ""


def run_shards(mode: str, games, out_dir: Path, jobs: int, extra: dict) -> list[dict]:
    exe = harness_binary()
    shards = [games[i::jobs] for i in range(jobs)]
    work = []
    for i, sh in enumerate(shards):
        if not sh:
            continue
        gf = out_dir / f"{mode}_games_{i}.txt"
        gf.write_text("".join(f"{n}\t{m}\n" for n, m in sh))
        env = {"FR_MODE": mode, "FR_GAMES": str(gf), "FR_OUT": str(out_dir / f"{mode}_{i}.jsonl")}
        env.update({k: str(v) for k, v in extra.items()})
        work.append((exe, env, mode))
    with Pool(len(work)) as pool:
        res = pool.map(_run, work)
    bad = [r for r in res if r[0]]
    if bad:
        raise SystemExit(f"a shard failed: {bad[0][1]}")
    rows = []
    for _exe, env, _t in work:
        rows += [json.loads(x) for x in Path(env["FR_OUT"]).read_text().splitlines() if x.strip()]
    return rows


# ---------------------------------------------------------------------------------------------------------------- the general form (part D)

def _word(a: str) -> str:
    """A hole's argument as the hash reads it: a side keeps its relative name, a place stays a hole (marked by '?p'), a kind is itself."""
    if a.startswith("?p"):
        return a
    return a[1:] if a.startswith("?") else a


def form_rows(pattern: list, first: list, won: list, lost: list) -> list:
    """The rows a form is hashed from: the pattern's rows (the differ literal is not a row), the first move's two holes joined, and the outcome's kinds."""
    rows = [[l["relation"]] + [_word(a) for a in l["args"]] for l in pattern if l["relation"] != "differ" and not l["neg"]]
    rows.append(["first", first[0], first[1]])
    rows += [["won", f"{w}#{i}"] for i, w in enumerate(sorted(won))]
    rows += [["lost", f"{w}#{i}"] for i, w in enumerate(sorted(lost))]
    return rows


def form_key(pattern: list, first: list, won: list, lost: list) -> str:
    """THE CANONICAL FORM of an instance: the Weisfeiler-Lehman hash of its rows with the places anonymous (fact_graph.graph_hash, no new matcher)."""
    return FG.graph_hash(form_rows(pattern, first, won, lost), VOCAB, anonymous=lambda c: c.startswith("?p"))


# ---------------------------------------------------------------------------------------------------------------- tallies

def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}" if b else "n/a"


def report_b(rows: list) -> None:
    pos = [r for r in rows if r["t"] == "pos"]
    inst = [r for r in rows if r["t"] == "inst"]
    print(f"OBS 79.62 B: {len(pos)} positions sampled along {len({r['g'] for r in pos})} games; an instance (the side to move wins a unit by force within the budget) at {len(inst)} ({pct(len(inst), len(pos))} pct)")
    if not inst:
        return
    menus = collections.Counter(len(r["menu"]) for r in inst)
    print(f"OBS 79.62 B: menu sizes (outcomes a frame offers for the free unit) {dict(sorted(menus.items()))}")
    mean = lambda xs: sum(xs) / len(xs)
    print(f"OBS 79.62 B: reads of a finished search: {mean([r['reads']['states'] for r in inst]):.0f} positions and {mean([r['reads']['units'] for r in inst]):.0f} distinct units on average; support rows narrow {mean([r['n_narrow'] for r in inst]):.1f}, reach {mean([r['n_reach'] for r in inst]):.1f}, wide {mean([r['n_wide'] for r in inst]):.1f} on average")
    sizes = collections.Counter(len(r["pattern"]) for r in inst)
    print(f"OBS 79.62 B: literals in a frame's pattern: {dict(sorted(sizes.items()))}")
    kinds = collections.Counter(tuple(r["found"]["won_kinds"]) for r in inst)
    print(f"OBS 79.62 B: the outcomes found by kind won (first ten): {kinds.most_common(10)}")
    lost = sum(1 for r in inst if r["found"]["lost"])
    print(f"OBS 79.62 B: instances whose line also loses a unit: {lost} of {len(inst)}")


def report_e(rows: list) -> None:
    inst = [r for r in rows if r["t"] == "inst"]
    if not inst:
        return
    n = len(inst)
    fl = [r["replies"]["floor"] for r in inst if r["replies"]["floor"] is not None]
    ex = [r["replies"]["expected"] for r in inst if r["replies"]["expected"] is not None]
    allgain = sum(1 for r in inst if r["replies"]["gaining"] == r["replies"]["read"])
    neg = sum(1 for r in inst if r["replies"]["floor"] is not None and r["replies"]["floor"] <= 0)
    print(f"OBS 79.62 E: {n} instances; replies read per instance {sum(r['replies']['read'] for r in inst) / n:.1f} on average; floor (worst reply, by the reading 'material') mean {sum(fl) / len(fl):.2f}, expected under an even reply mean {sum(ex) / len(ex):.2f}; "
          f"{allgain} of {n} leave a gain on every reply read, {neg} have a floor at or under nought")
    for r in inst[:5]:
        print(f"OBS 79.62 E example: game {r['g']} ply {r['ply']}: first {r['found']['first']}, won {r['found']['won_kinds']}, replies read {r['replies']['read']}, floor {r['replies']['floor']}, expected {r['replies']['expected']:.2f}, replies that gain {r['replies']['gaining']}")


def report_c(rows: list, tag: str, out_dir: Path) -> None:
    inst = [r for r in rows if r["t"] == "inst"]
    T = collections.defaultdict(lambda: collections.Counter())
    for r in inst:
        for c in r["carried"]:
            for w in ("narrow", "reach", "wide"):
                up = c[f"{w}_up"]
                k = (w, "stands" if up else "fell")
                T[k]["n"] += 1
                T[k]["same_found"] += c["same_found"]
                T[k]["same_menu"] += c["same_menu"]
                T[k]["fresh"] += c["fresh"]
                T[k]["first_same"] += c["first_same"]
                T[k]["forced_same"] += c["forced_same"]
                T[k]["forced_gain"] += c["forced_gain"]
                T[k]["legal"] += c["legal"]
    tot = sum(1 for r in inst for _c in r["carried"])
    print(f"OBS 79.62 C: {len(inst)} instances carried; {tot} fresh answers asked at the plies where the same side is to move again (2, 4, 6 plies on)")
    for w in ("narrow", "reach", "wide"):
        for st in ("stands", "fell"):
            t = T[(w, st)]
            print(f"OBS 79.62 C: {w} {st}: {t['n']} answers; a fresh answer exists in {pct(t['fresh'], t['n'])} pct; the found outcome is the same units in {pct(t['same_found'], t['n'])} pct; the whole menu the same in {pct(t['same_menu'], t['n'])} pct; the same first move in {pct(t['first_same'], t['n'])} pct; the old first move asked by itself is still legal in {pct(t['legal'], t['n'])} pct, still wins the same units in {pct(t['forced_same'], t['n'])} pct, is still a gain in {pct(t['forced_gain'], t['n'])} pct")
    for j in (2, 4, 6):
        sel = [(r, c) for r in inst for c in r["carried"] if c["j"] == j]
        if not sel:
            continue
        line = []
        for w in ("narrow", "reach", "wide"):
            up = [c for _r, c in sel if c[f"{w}_up"]]
            line.append(f"{w} stands {len(up)} of {len(sel)}, same when it stands {pct(sum(c['same_found'] for c in up), len(up))} pct, same when it fell {pct(sum(c['same_found'] for _r, c in sel if not c[f'{w}_up']), len(sel) - len(up))} pct; the old first move still wins the same units: when it stands {pct(sum(c['forced_same'] for c in up), len(up))} pct, when it fell {pct(sum(c['forced_same'] for _r, c in sel if not c[f'{w}_up']), len(sel) - len(up))} pct")
        print(f"OBS 79.62 C at {j} plies on: " + "; ".join(line))
    print("OBS 79.62 C beside 78.72 (artifacts/experiments/threats_78_72/carry_obs.txt, printed there at two plies on, a claim's read set of a whole way): read set UNCHANGED 1031 of 5863 claims, the carried verdict the fresh one in 44.33 pct; read set CHANGED 4832 claims, the same in 11.80 pct")
    cases = []
    for r in inst:
        for c in r["carried"]:
            if c.get("case") and c["narrow_up"] and not c["same_found"]:
                cases.append({"game": r["g"], "ply": r["ply"], "j": c["j"], "state": r["state"], "found": r["found"], "wide_up": c["wide_up"], **c["case"]})
    cases.sort(key=lambda x: (x["game"], x["ply"], x["j"]))
    keep = cases[:20]
    (out_dir / "cases.json").write_text(json.dumps({"count": len(cases), "cases": keep}, indent=1))
    print(f"OBS 79.62 C: where narrow stands and the fresh answer differs: {len(cases)} cases; the first twenty (by game and ply, not chosen) are in {out_dir / 'cases.json'}; print them with discovery/frames_79_62_print.py {tag}")


def forms_of(inst: list) -> dict:
    forms: dict = {}
    for r in inst:
        f = r["found"]
        key = form_key(r["pattern"], r["first"], f["won_kinds"], f["lost_kinds"])
        e = forms.setdefault(key, {"key": key, "pattern": r["pattern"], "first": r["first"], "won": f["won_kinds"], "lost": f["lost_kinds"], "games": set(), "count": 0})
        e["games"].add(r["g"])
        e["count"] += 1
    return forms


def report_d_find(inst: list, forms: dict) -> None:
    n = len(inst)
    if not n:
        return
    games = collections.Counter(len(f["games"]) for f in forms.values())
    back = sum(f["count"] for f in forms.values() if len(f["games"]) >= 2)
    print(f"OBS 79.62 D find: {n} instances, {len(forms)} distinct general forms (places replaced by the rows among the units, canonical by the hash with anonymous places); forms seen in 2 or more games {sum(1 for f in forms.values() if len(f['games']) >= 2)}, in 5 or more {sum(1 for f in forms.values() if len(f['games']) >= 5)}, in 10 or more {sum(1 for f in forms.values() if len(f['games']) >= 10)}")
    print(f"OBS 79.62 D find: instances whose form came back in another game: {back} of {n} ({pct(back, n)} pct); games-per-form histogram (games: forms) {dict(sorted(games.items()))}")
    top = sorted(forms.values(), key=lambda f: -f["count"])[:5]
    for f in top:
        print(f"OBS 79.62 D find top: {f['count']} instances in {len(f['games'])} games, outcome won {f['won']} lost {f['lost']}, {len([l for l in f['pattern'] if l['relation'] not in ('differ', 'tempo')])} rows, key {f['key']}")


def cmd_find(a) -> None:
    out_dir = Path(paths.experiment("frames_79_62", a.tag, "x")).parent
    games = read_games(a.games)
    mine = split(games, 0)
    print(f"OBS 79.62 find: {len(games)} games of at least {MIN_PLIES} plies read from {FOLDER}; find split {len(mine)} games (even numbers), confirm split {len(split(games, 1))} (odd)")
    rows = run_shards("find", mine, out_dir, a.jobs, {"FR_FROM": a.start, "FR_STEP": a.step, "FR_CARRY": 6, "FR_FACTS": a.facts // a.jobs + 1 if a.facts else 0})
    report_b(rows)
    report_e(rows)
    report_c(rows, a.tag, out_dir)
    inst = [r for r in rows if r["t"] == "inst"]
    forms = forms_of(inst)
    report_d_find(inst, forms)
    (out_dir / "forms.jsonl").write_text("".join(json.dumps({"key": k, "pattern": f["pattern"], "first": f["first"], "won": f["won"], "lost": f["lost"], "games": sorted(f["games"]), "count": f["count"]}) + "\n" for k, f in forms.items()))
    (out_dir / "games.json").write_text(json.dumps({"n": a.games, "start": a.start, "step": a.step}))
    (out_dir / "instances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inst))


def statement_json(key: str, pattern: list, standing: dict) -> dict:
    return {"id": f"form:{key}", "pattern": pattern, "says": {"kind": "holds"}, "standing": standing, "holder": "ours", "also": []}


def cmd_confirm(a) -> None:
    out_dir = Path(paths.experiment("frames_79_62", a.tag, "x")).parent
    meta = json.loads((out_dir / "games.json").read_text())
    games = read_games(meta["n"])
    theirs = split(games, 1)[:a.confirm_games] if a.confirm_games else split(games, 1)
    forms = [json.loads(x) for x in (out_dir / "forms.jsonl").read_text().splitlines() if x.strip()]
    cand = [f for f in forms if len(f["games"]) >= a.min_games]
    print(f"OBS 79.62 D confirm: {len(forms)} forms from the find split, {len(cand)} of them seen in {a.min_games} or more find games, read over {len(theirs)} confirm games")
    if not cand:
        return
    ff = out_dir / "forms_for_match.jsonl"
    ff.write_text("".join(json.dumps({"id": f["key"], "statement": statement_json(f["key"], f["pattern"], {"kind": "conjecture", "sample": "find split"}), "first": f["first"], "won": f["won"], "lost": f["lost"]}) + "\n" for f in cand))
    rows = run_shards("match", theirs, out_dir, a.jobs, {"FR_FROM": meta["start"], "FR_STEP": meta["step"], "FR_CARRY": 6, "FR_FORMS": ff, "FR_PER": a.per})
    positions = sum(r["positions"] for r in rows if r["t"] == "end")
    M = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["t"] != "match":
            continue
        m = M[r["form"]]
        m["positions"] += 1
        m["bindings"] += r["bindings"]
        m["asked"] += r["asked"]
        m["holds"] += r["holds"]
        m["gain"] += r["gain"]
        m["no_move"] += r["no_move"]
    matched = [k for k in M if M[k]["asked"] > 0]
    enough = [k for k in matched if M[k]["asked"] >= ENOUGH]
    every = [k for k in enough if M[k]["holds"] == M[k]["asked"]]
    print(f"OBS 79.62 D confirm: {positions} confirm positions; forms that matched somewhere and were asked fresh {len(matched)}; with at least {ENOUGH} fresh answers {len(enough)}; of those that held every time {len(every)}")
    for k in sorted(enough, key=lambda k: -M[k]["asked"])[:10]:
        m = M[k]
        print(f"OBS 79.62 D confirm form {k}: matched at {m['positions']} positions, {m['bindings']} bindings, asked {m['asked']}, the outcome held {m['holds']} ({pct(m['holds'], m['asked'])} pct), a gain by force after the first move in {m['gain']} ({pct(m['gain'], m['asked'])} pct)")
    by_key = {f["key"]: f for f in cand}
    cands = []
    for k in enough:
        m = M[k]
        standing = {"kind": "conjecture", "sample": f"confirm split, {m['asked']} fresh answers at {m['positions']} positions: the outcome held every time"} if m["holds"] == m["asked"] else {"kind": "belief", "probability": m["holds"] / m["asked"], "count": m["asked"]}
        cands.append(statement_json(by_key[k]["key"], by_key[k]["pattern"], standing) | {"outcome": {"won": by_key[k]["won"], "lost": by_key[k]["lost"], "first": by_key[k]["first"]}})
    (out_dir / "candidates.json").write_text(json.dumps(cands, indent=1))
    print(f"OBS 79.62 D confirm: {len(cands)} candidates written to {out_dir / 'candidates.json'} (a run file; nothing is written to a store); {sum(1 for c in cands if c['standing']['kind'] == 'conjecture')} with standing conjecture, {sum(1 for c in cands if c['standing']['kind'] == 'belief')} with standing belief")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--games", type=int, required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--jobs", type=int, default=5)
    f.add_argument("--facts", type=int, default=0)
    f.add_argument("--start", type=int, default=8)
    f.add_argument("--step", type=int, default=6)
    c = sub.add_parser("confirm")
    c.add_argument("--tag", required=True)
    c.add_argument("--jobs", type=int, default=5)
    c.add_argument("--min-games", type=int, default=2)
    c.add_argument("--confirm-games", type=int, default=0)
    c.add_argument("--per", type=int, default=4)
    a = ap.parse_args()
    {"find": cmd_find, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
