"""PLAN 79.77 STEP 6 adds `chain`: the test as a CHAIN (drops played one after another against the plain search's replies, how many positions reach the floor), through the same binary. PLAN 79.76 STEP 4 (SYSTEM_SPEC 11 block "A technique is a stretch of moves that ends nearer the goal"; ledger rows 83, 35): THE MINER IN SLEEP. Names no game: the units come from the command line, the numbers a measure is composed of are what the binary reports a goal and its maker hold.
A technique is a MEASURE and a DEPTH such that every position of a sample is either at the FLOOR (the end had whole within the limit by the tree) or admits a DROP: a strategy of ours of at most d own moves, against every legal reply, after which the measure is strictly lower (October, plans 73.5 and 73.5b; Lean `Ideas.Forced.forced_by_measure`).
The binary (rust/engine/decision/examples/drop_mine.rs, one graph of a position read once, `cs_tactics::subgoal::Probe`) makes the sample as 79.68's generator does and answers, for every candidate (the atoms, the sum and the product of every two, the lexicographic tuples of two and three distinct atoms), the fewest own moves of a drop with the target the measure's own value at the position.
THIS SCRIPT decides, as October's miner did: simplest first, d = 1, 2, 3 and ranks 1, 2, 3; the FIRST (d, rank) where some candidate has ZERO failures is the technique (among those the fewest atoms, then the shorter term); written with its sample as a CONJECTURE under artifacts (never the real store). If none has no failure, the best and its failing positions are printed and the best is written marked with its failure count: a result.
  drop_79_76_measure.py mine --units a,b --n 60 --seed 76 --k 3 --depth 2 --tag T [--atoms unmet,parts,own_needed,region,dist] [--ranks 3] [--budget 4000]
Files under artifacts/experiments/drop_79_76/<tag>/ through catspace.io.paths (never staged): rows.jsonl (one line a position), table.json, technique.json. Every number is an OBS line.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
from pathlib import Path

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "rust" / "engine"
NAME = "drop_79_76"
EXAMPLE = "drop_mine"
STAND_IN = ("region", "dist")          # the nearest, in the numbers a maker holds, to October's area of the leader's region plus a distance


def binary() -> Path:
    res = subprocess.run(["cargo", "build", "--release", "--offline", "-p", "cs_decision", "--example", EXAMPLE], cwd=ENGINE, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"the build failed: {res.stderr[-800:]}")
    return ENGINE / "target" / "release" / "examples" / EXAMPLE


def rank_of(term: str) -> int:
    """The rank of a candidate term: an atom, a sum or a product is rank 1; a tuple of k atoms is rank k."""
    return len(term.strip("()").split()) - 1 if term.startswith("(lex") else 1


def simplicity(term: str) -> tuple:
    return (len(term.replace("(", " ").replace(")", " ").split()) - 1, len(term), term)


def table(rows: list[dict], depth: int) -> dict:
    """failures[(d, term)] over the positions asked: no drop within d (an answer 'none', 'spent' or 'unreadable' is a failure; 'spent' is counted apart too)."""
    asked = [r for r in rows if r["class"] == "ask"]
    out: dict = {"asked": len(asked), "by": {}, "spent": collections.Counter(), "unreadable": collections.Counter()}
    for r in asked:
        for term, word in r["answers"]:
            for d in range(1, depth + 1):
                ok = word.isdigit() and int(word) <= d
                out["by"].setdefault((d, term), []).append(None if ok else r["text"])
            if word == "spent":
                out["spent"][term] += 1
            if word == "unreadable":
                out["unreadable"][term] += 1
    return out


def choose(tab: dict, depth: int, ranks: int) -> tuple:
    """October's order: d major, ranks minor; the first level with a zero-failure candidate; else the best over the last level."""
    terms = sorted({t for (_, t) in tab["by"]}, key=simplicity)
    fails = {k: [x for x in v if x is not None] for k, v in tab["by"].items()}
    for d in range(1, depth + 1):
        for rk in range(1, ranks + 1):
            zero = [t for t in terms if rank_of(t) == rk and not fails[(d, t)]]
            if zero:
                return (d, rk, min(zero, key=simplicity), zero, fails)
    best = min(terms, key=lambda t: (len(fails[(depth, t)]), simplicity(t)))
    return (depth, rank_of(best), best, [], fails)


def mine(a: argparse.Namespace) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    rows_path = out_dir / "rows.jsonl"
    cmd = [str(binary()), "--units", a.units, "--n", str(a.n), "--seed", str(a.seed), "--k", str(a.k), "--depth", str(a.depth), "--atoms", a.atoms, "--ranks", str(a.ranks), "--budget", str(a.budget), "--out", str(rows_path)]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode:
        raise SystemExit(f"the miner binary failed: {res.stderr[-800:]}")
    rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
    cls = collections.Counter(r["class"] for r in rows)
    print(f"OBS 79.76 miner: classes {dict(cls)}")
    tab = table(rows, a.depth)
    if not tab["asked"]:
        print("OBS 79.76 miner: no position was asked (every position at the floor or without a goal): nothing to mine")
        return
    d, rk, pick, zero, fails = choose(tab, a.depth, a.ranks)
    terms = sorted({t for (_, t) in tab["by"]}, key=simplicity)
    for dd in range(1, a.depth + 1):
        for r_ in range(1, a.ranks + 1):
            lv = sorted((t for t in terms if rank_of(t) == r_), key=lambda t: (len(fails[(dd, t)]), simplicity(t)))
            print(f"OBS 79.76 miner level d={dd} ranks={r_}: candidates {len(lv)}, positions asked {tab['asked']}, best: " + "; ".join(f"{t} {len(fails[(dd, t)])}" for t in lv[:5]) + f"; zero-failure candidates {sum(1 for t in lv if not fails[(dd, t)])}")
    for t in (STAND_IN[0], f"(sum {STAND_IN[0]} {STAND_IN[1]})"):
        if (a.depth, t) in fails:
            print(f"OBS 79.76 miner October's measure beside it: October's was the area the lone leader can still reach plus the distance between the two leaders; today's numbers hold the leader's region size and its steps to the set but NOT the distance between the leaders, so it cannot be said; the nearest in today's numbers, {t}, fails " + ", ".join(f"{len(fails[(dd, t)])} at d={dd}" for dd in range(1, a.depth + 1)) + f" of {tab['asked']}")
    for dd in range(1, a.depth + 1):
        for t in ("(lex unmet own_needed)",):
            if (dd, t) in fails:
                print(f"OBS 79.76 miner the plain measure {t} fails {len(fails[(dd, t)])} at d={dd} of {tab['asked']}")
    units_key = next((r["units_key"] for r in rows if r.get("units_key")), [])
    sample = {"units": a.units, "positions": len(rows), "asked": tab["asked"], "seed": a.seed, "k": a.k, "classes": dict(cls)}
    standing = "conjecture" if zero else f"conjecture: the best of the library, {len(fails[(d, pick)])} failures of {tab['asked']} on the sample (no composition had none)"
    tech = {"goal_kind": "drive", "units": units_key, "measure": pick, "depth": d, "standing": standing, "sample": sample, "tied_zero_failure": zero}
    (out_dir / "technique.json").write_text(json.dumps(tech, indent=1) + "\n")
    (out_dir / "table.json").write_text(json.dumps({"asked": tab["asked"], "failures": {f"{k[0]}|{k[1]}": len(v) for k, v in fails.items()}, "spent": dict(tab["spent"]), "unreadable": dict(tab["unreadable"])}, indent=1) + "\n")
    if zero:
        print(f"OBS 79.76 miner CHOICE: {pick}; d {d}, ranks {rk}; zero failures on the {tab['asked']} positions asked ({sum(1 for r in rows if r['class'] == 'floor')} at the floor); {len(zero)} composition(s) tie at this level, simplest first: {', '.join(sorted(zero, key=simplicity)[:8])}; written as a conjecture: {out_dir / 'technique.json'}")
    else:
        bad = fails[(d, pick)]
        print(f"OBS 79.76 miner BEYOND THE LIBRARY at d <= {d}, ranks <= {a.ranks}: no composition has zero failures; the best {pick} fails {len(bad)} of {tab['asked']} at d={d}; failing positions: " + "; ".join(bad[:12]) + ("; ..." if len(bad) > 12 else "") + f"; written marked as the best only: {out_dir / 'technique.json'}")
    print(f"OBS 79.76 miner: undecided (budget spent) by candidate, the most: {tab['spent'].most_common(3)}; unreadable: {tab['unreadable'].most_common(3)}")


def chain_table(rows: list[dict]) -> dict:
    """By candidate and depth (`term@dD`): the positions from which the played line reached the floor and those from which it did not, with where each stopped."""
    out: dict = {}
    for r in rows:
        if r["class"] != "chain":
            continue
        for key, word, moves in r["answers"]:
            e = out.setdefault(key, {"reach": [], "not": []})
            (e["reach"] if word in ("ended", "floor") else e["not"]).append((r["text"], word, moves))
    return out


def chain(a: argparse.Namespace) -> None:
    out_dir = Path(paths.experiment(NAME, a.tag, "x")).parent
    rows_path = out_dir / "chain_rows.jsonl"
    cmd = [str(binary()), "--units", a.units, "--n", str(a.n), "--seed", str(a.seed), "--k", str(a.k), "--depth", str(a.depth), "--atoms", a.atoms, "--ranks", str(a.ranks), "--chain", str(a.cap), "--drop-nodes", str(a.drop_nodes), "--out", str(rows_path)]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode:
        raise SystemExit(f"the miner binary failed: {res.stderr[-800:]}")
    rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
    tab = chain_table(rows)
    n = len(rows)
    for key in sorted(tab, key=lambda k: (-len(tab[k]["reach"]), simplicity(k.split("@")[0]), k)):
        e = tab[key]
        print(f"OBS 79.77 chain {key}: reach the floor {len(e['reach'])} of {n}; do not reach it {len(e['not'])}")
    best = min(tab, key=lambda k: (len(tab[k]["not"]), simplicity(k.split("@")[0]), k)) if tab else None
    if best:
        print(f"OBS 79.77 chain BEST {best}: do not reach the floor from {len(tab[best]['not'])} of {n}: " + "; ".join(f"{t} [{w}, {m} moves]" for t, w, m in tab[best]["not"][:20]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--units", required=True)
    m.add_argument("--n", type=int, default=60)
    m.add_argument("--seed", type=int, default=76)
    m.add_argument("--k", type=int, default=3)
    m.add_argument("--depth", type=int, default=2)
    m.add_argument("--ranks", type=int, default=3)
    m.add_argument("--budget", type=int, default=4000)
    m.add_argument("--atoms", default="unmet,parts,own_needed,region,dist")
    m.add_argument("--tag", required=True)
    c = sub.add_parser("chain")
    c.add_argument("--units", required=True)
    c.add_argument("--n", type=int, default=40)
    c.add_argument("--seed", type=int, default=77)
    c.add_argument("--k", type=int, default=3)
    c.add_argument("--depth", type=int, default=2)
    c.add_argument("--ranks", type=int, default=2)
    c.add_argument("--cap", type=int, default=12, help="own moves a line at most")
    c.add_argument("--drop-nodes", dest="drop_nodes", type=int, default=1500)
    c.add_argument("--atoms", default="ours,farthest,total")
    c.add_argument("--tag", required=True)
    a = ap.parse_args()
    chain(a) if a.cmd == "chain" else mine(a)


if __name__ == "__main__":
    main()
