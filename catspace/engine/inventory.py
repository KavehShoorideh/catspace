"""THE INVENTORY: WHAT THE ENGINE CALLS TODAY AND WHAT IT DOES NOT (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); Kaveh: "move
everything else that is not used into some archive ... mark the inventory such that you don't lose it, because these are the pieces that
we're going to use later", then "let's iterate on it and let's not kind of take an axe to it").

    python -m catspace.engine.inventory          writes docs/ENGINE_INVENTORY.md and prints its counts as OBS lines
    python -m catspace.engine.inventory check    fails when the written file is behind the code

What it is: a count made by a program, not a judgment. CALLED is every Python file reached from `catspace/engine` by its imports, followed
to the end (an import inside a function counts); the Rust crates the reader's manifest names, followed through their manifests; the tests
whose every `catspace` import is a called file. NOT CALLED is every other tracked Python file, by folder. It moves nothing.
A file not called is not lost: `docs/PIECE_INDEX.md` holds its head and `docs/PIECE_MAP.md` its capability, searched by
`python -m catspace.incubator.analyst.piece_index search <one word>`.
NOT READ, said: a module loaded by a name made at run time; data and rule files a called file opens; scripts.
Who calls: a person; `tests/test_engine.py` (check).
"""
from __future__ import annotations

import ast
import collections
import re
import subprocess
import sys

from catspace.io import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "docs" / "ENGINE_INVENTORY.md"
READER = "rust/threats_reader"


def tracked(pattern: str) -> list:
    return [p for p in subprocess.run(["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True).stdout.split("\n") if p]


def module_file(m: str):
    for p in (m.replace(".", "/") + ".py", m.replace(".", "/") + "/__init__.py"):
        if (ROOT / p).is_file():
            return p
    return None


def imports(path: str) -> set:
    out, pkg = set(), path[:-3].split("/")[:-1]
    for n in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = ".".join(pkg[:len(pkg) - n.level + 1] + ([n.module] if n.module else [])) if n.level else (n.module or "")
            out |= {base} | {f"{base}.{a.name}" for a in n.names}
    return {m for m in out if m.startswith("catspace")}


def called() -> dict:
    """{file: the module name} of every Python file reached from the engine."""
    seen, edge = {}, ["catspace.engine", "catspace.engine.__main__", "catspace.engine.inventory"]
    while edge:
        m = edge.pop()
        p = module_file(m)
        if p is None or p in seen:
            continue
        seen[p] = m
        parts = m.split(".")
        edge += [".".join(parts[:i]) for i in range(1, len(parts))] + sorted(imports(p))
    return seen


def crates() -> list:
    seen, edge = [], [READER]
    while edge:
        c = edge.pop()
        if c in seen:
            continue
        seen.append(c)
        text = (ROOT / c / "Cargo.toml").read_text()
        for rel in re.findall(r'path\s*=\s*"([^"]+)"', text.split("[dependencies]")[-1].split("\n[")[0]):
            edge.append(str((ROOT / c / rel).resolve().relative_to(ROOT)))
    return sorted(seen)


def head_line(path: str) -> str:
    try:
        doc = ast.get_docstring(ast.parse((ROOT / path).read_text()))
    except SyntaxError:
        doc = None
    return re.sub(r"\s+", " ", (doc or "").strip().split("\n\n")[0])[:150]


def text() -> tuple[str, list]:
    use = called()
    py = [p for p in tracked("*.py") if not p.startswith("tests/")]
    rest = [p for p in py if p not in use]
    tests = tracked("tests/*.py")
    kept = [t for t in tests if (ms := {module_file(m) for m in imports(t)} - {None}) and ms <= set(use)]
    cr = crates()
    all_crates = sorted({str(p.parent.relative_to(ROOT)) for p in (ROOT / "rust").glob("*/Cargo.toml")} | {str(p.parent.relative_to(ROOT)) for p in (ROOT / "rust/engine").glob("*/Cargo.toml")})
    by_use = collections.Counter(p.rsplit("/", 1)[0] for p in use)
    top = lambda p: "/".join(p.split("/")[:4]) if p.startswith("catspace/incubator/analyst/") else "/".join(p.split("/")[:2])
    by_rest = collections.Counter(top(p) for p in rest)
    via_old = sorted(p for p in use if "/discovery/" in p or p.count("/") == 3 and p.startswith("catspace/incubator/analyst/"))
    obs = [f"OBS inventory: Python files called by the engine {len(use)}, not called {len(rest)}",
           f"OBS inventory: tests of called files only {len(kept)} of {len(tests)}",
           f"OBS inventory: Rust crates called {len(cr)} of {len(all_crates)}",
           f"OBS inventory: called files of the older analyst (its top folder and discovery) {len(via_old)}"]
    from catspace.engine.interface import SLOTS
    cell = lambda s: str(s).replace("|", "/")
    slot_rows = [f"| `{n}` | {cell(s['takes'])} | {cell(s['gives'])} | {', '.join(f'`{k}`' for k in s['kinds']) or 'none'} | "
                 + (f"yes: the option `{s['option']}`, an object of `{s['contract']}`" if s["given"] else "not yet: one kind, inside the loop") + " |" for n, s in SLOTS.items()]
    obs.append(f"OBS inventory: slots of the loop by questions {len(SLOTS)}, a kind given from outside in {sum(s['given'] for s in SLOTS.values())}")
    L = ["# ENGINE INVENTORY: what the engine calls today, and what it does not", "",
         "Written by `python -m catspace.engine.inventory`; do not edit by hand. A count by a program, not a judgment: its head says how it is",
         "made and what it does not read. Nothing was moved. A file not called keeps its head in `docs/PIECE_INDEX.md` and its capability in",
         "`docs/PIECE_MAP.md`.", "", *obs, "",
         "## The slots of the loop by questions: what can be replaced, and by what", "",
         "From `SLOTS` of `catspace/engine/interface.py`. A slot with a contract takes a kind by its name or as an object of the contract's",
         "class given from outside, through the option named; the loop is not touched. The first kind is the one the engine asks.", "",
         "| Slot | Takes | Gives | Kinds | A kind from outside |", "|---|---|---|---|---|", *slot_rows, "", "## Called, by folder", "", "| Files | Folder |", "|---|---|",
         *[f"| {n} | `{d}` |" for d, n in sorted(by_use.items())], "", "## Called, every file", ""]
    L += [f"- `{p}`: {head_line(p)}" for p in sorted(use)]
    L += ["", "## Rust crates", "", "| Crate | Called |", "|---|---|", *[f"| `{c}` | {'yes' if c in cr else 'no'} |" for c in all_crates],
          "", "## Tests whose every import is a called file", "", *[f"- `{t}`" for t in sorted(kept)],
          "", "## Not called, by folder", "", "| Files | Folder |", "|---|---|", *[f"| {n} | `{d}` |" for d, n in sorted(by_rest.items(), key=lambda x: -x[1])], ""]
    return "\n".join(L), obs


def slots_behind() -> list:
    """What `interface.SLOTS` does not say of the code: a contract of `slots.py` with no slot, a slot whose contract or kinds are not
    those of the loop. Empty where the written slots are the code's."""
    import importlib

    from catspace.engine import by_questions as BQ
    from catspace.engine import slots as SL
    from catspace.engine.interface import SLOTS
    out = [f"the contract `{c.__name__}` of slots.py is the slot `{n}`, which SLOTS does not hold as given" for n, c in SL.CONTRACTS.items() if not SLOTS.get(n, {}).get("given")]
    for n, s in SLOTS.items():
        if not s["given"]:
            continue
        mod, cls = s["contract"].rsplit(".", 1)
        if not hasattr(importlib.import_module(mod), cls):
            out.append(f"the slot `{n}` names the contract `{s['contract']}`, which is not there")
        if n in BQ.KINDS and (sorted(BQ.KINDS[n]) != sorted(s["kinds"]) or next(iter(s["kinds"])) != s["state"].split(": ")[-1]):
            out.append(f"the slot `{n}` lists the kinds {s['kinds']} and the state `{s['state']}`; the loop has {tuple(BQ.KINDS[n])}")
    return out


def main(argv: list[str]) -> int:
    body, obs = text()
    behind = slots_behind()
    if behind:
        print("inventory: `SLOTS` of catspace/engine/interface.py is behind the code: " + "; ".join(behind))
        return 1
    if argv[:1] == ["check"]:
        if not OUT.is_file() or OUT.read_text() != body:
            print("inventory: docs/ENGINE_INVENTORY.md is behind the code; run `python -m catspace.engine.inventory`")
            return 1
        print("inventory: the written inventory agrees with the code")
        return 0
    OUT.write_text(body)
    print("\n".join(obs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
