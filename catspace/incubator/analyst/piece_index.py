"""THE PIECE INDEX: what exists, searchable (Kaveh 2026-12-22: "Make it a standing rule to always check what exists or to maintain an index. So whenever
you build something, you add it to the index so that we know what exists"; the lesson: a plan for derived facts written without knowing that the
translator from rule text to Rust, the keeper, the pass that tags every read with its reason and a "fake guard" already existed). The sister of
`lean_index.py` (what is proved); this one is what is BUILT.

TWO PARTS, because each fails in a different way.
  THE INDEX, MADE BY THE PROGRAM (`docs/PIECE_INDEX.md`): one line a source file under git (Python, Rust, rule text), read from the file's OWN HEAD (the
      module's docstring, the leading `//!` or `//` lines, the leading `;` lines): its path, the first sentence of the head, the names it gives. It cannot
      be forgotten, and it is only as good as the heads. A file with no head is listed as such.
  THE MAP, KEPT BY HAND (`docs/PIECE_MAP.md`): one line a CAPABILITY in the words a person would ask with, and the other words for it (compiler and
      translator; reason, provenance and support), the paths that give it, and its state (asked on the trunk; kept, not called; older system). The head of
      a file says what the file calls itself; the map says what one would look for. A new piece gets its line in the commit that adds it.
SEARCH reads the files as they stand (never the written index, so it cannot be stale) and the map first.

INTERFACE (written before the body).
  `pieces() -> [{"path", "kind", "title", "head", "names"}]`   every indexed file as it stands.
  `search(words, limit) -> [(score, where, line)]`             map lines first, then pieces; a word matches by its stem.
  `python -m catspace.incubator.analyst.piece_index search <words>`   BEFORE BUILDING ANYTHING (AGENTS.md rule 13).
  `python -m catspace.incubator.analyst.piece_index build`            writes `docs/PIECE_INDEX.md`.
  `python -m catspace.incubator.analyst.piece_index check`            fails when the written index is not what `build` would write, or a map path is gone.
Who calls: a person or an agent before a build; nothing in the engine. NOT IN IT, named: the docs (ANALYST_PLAN, JOURNAL: grep them), the Lean theorems
(`lean_index`), whether a piece is called by anything (the map's state is written by hand).
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INDEX, MAP = ROOT / "docs" / "PIECE_INDEX.md", ROOT / "docs" / "PIECE_MAP.md"
PATTERNS = ["catspace/*.py", "scripts/*.py", "tests/*.py", "rust/*.rs", "rules/*.gdl"]
SKIP = ("/target/", "/tests/generated", "/generated_mined", "__init__.py")
TITLE, NAMES = 230, 10


def _files() -> list:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", *PATTERNS], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    return sorted(p for p in out if p and not any(s in p for s in SKIP))


def _head(path: str, text: str) -> tuple:
    """(the head of a file as one text, the names it gives)."""
    if path.endswith(".py"):
        try:
            tree = ast.parse(text)
            head = ast.get_docstring(tree) or ""
            names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
        except SyntaxError:
            head, names = "", []
        return head, names
    mark = ";" if path.endswith(".gdl") else "//"
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith(mark):
            lines.append(s.lstrip(";/! ").rstrip())
        elif s and not s.startswith("#!["):
            break
    if path.endswith(".gdl"):
        names = sorted(set(re.findall(r"^\(<= \(?([a-z_0-9]+)", text, re.M)))
    else:
        names = re.findall(r"^\s*pub (?:fn|struct|enum|trait) ([A-Za-z_0-9]+)", text, re.M)
    return "\n".join(lines), names


def _title(head: str) -> str:
    one = " ".join(head.split())
    cut = re.search(r"(?<=[a-z0-9\)`'\"])[.:] (?=[A-Z(`])", one[40:])
    one = one[:40 + cut.start() + 1] if cut else one
    return one[:TITLE] + ("..." if len(one) > TITLE else "")


def pieces() -> list:
    out = []
    for p in _files():
        try:
            text = (ROOT / p).read_text(errors="replace")
        except OSError:
            continue
        head, names = _head(p, text)
        out.append({"path": p, "kind": p.rsplit(".", 1)[-1], "title": _title(head), "head": head, "names": names})
    return out


def _map_lines() -> list:
    return [x for x in MAP.read_text().split("\n") if x.startswith("- ")] if MAP.exists() else []


def _stem(w: str) -> str:
    w = w.lower()
    for end in ("ing", "ed", "es", "s"):
        if len(w) > len(end) + 3 and w.endswith(end):
            return w[:-len(end)]
    return w


def search(words: list, limit: int = 20) -> list:
    stems = [_stem(w) for w in words]
    out = []
    for line in _map_lines():
        low = line.lower()
        hit = sum(s in low for s in stems)
        if hit:
            out.append((100 * hit, "MAP", line))
    for p in pieces():
        where = [(p["path"].lower(), 3), (p["title"].lower(), 3), (" ".join(p["names"]).lower(), 2), (p["head"].lower(), 1)]
        hit = [max((w for text, w in where if s in text), default=0) for s in stems]
        if any(hit):
            out.append((10 * sum(1 for h in hit if h) + sum(hit), p["path"], p["title"] or "(NO HEAD) " + ", ".join(p["names"][:NAMES])))
    out.sort(key=lambda x: -x[0])
    return out[:limit]


def _written() -> str:
    ps = pieces()
    bare = [p for p in ps if not p["head"]]
    out = ["# THE PIECE INDEX: what exists", "",
           "MADE BY `python -m catspace.incubator.analyst.piece_index build`; never edited by hand. One line a source file under git, read from the file's own",
           "head. Search it with `... piece_index search <words>` (which reads the files as they stand, and `docs/PIECE_MAP.md` first). The capabilities in the",
           "words one would ask with are in `docs/PIECE_MAP.md`, kept by hand. AGENTS.md rule 13.", "",
           f"{len(ps)} files; {len(bare)} have no head and are listed by the names they give.", ""]
    folder = None
    for p in ps:
        f = p["path"].rsplit("/", 1)[0]
        if f != folder:
            folder = f
            out += ["", f"## {f}", ""]
        name = p["path"].rsplit("/", 1)[1]
        said = p["title"] or "(NO HEAD)"
        gives = (" GIVES: " + ", ".join(p["names"][:NAMES]) + (", ..." if len(p["names"]) > NAMES else "")) if p["names"] else ""
        out.append(f"- `{name}` {said}{gives}")
    return "\n".join(out) + "\n"


def check() -> list:
    bad = []
    if not INDEX.exists() or INDEX.read_text() != _written():
        bad.append(f"{INDEX.relative_to(ROOT)} is not what `build` would write: run `piece_index build`")
    for line in _map_lines():
        for path in re.findall(r"`([A-Za-z_0-9./-]+/[A-Za-z_0-9./-]+)`", line):
            if not (ROOT / path).exists():
                bad.append(f"{MAP.relative_to(ROOT)} names `{path}`, which is gone")
    return bad


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        INDEX.write_text(_written())
        print(f"piece_index: {INDEX.relative_to(ROOT)} written, {len(pieces())} files, {len(_map_lines())} lines of the map")
    elif cmd == "check":
        bad = check()
        print("\n".join(bad) if bad else "piece_index: the written index and the map agree with the files")
        sys.exit(1 if bad else 0)
    elif cmd == "search" and len(sys.argv) > 2:
        for score, where, line in search(sys.argv[2:]):
            print(f"{where}\n    {line}" if where != "MAP" else f"MAP  {line}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
