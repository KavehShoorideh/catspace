"""THE VOCABULARY: EVERY WORD AN EXPLANATION MAY USE, AND WHERE IT IS DEFINED (branch `explain`, 2026-12-24, stage AD; SYSTEM_SPEC 9, 'DERIVED
FACTS', (40); Kaveh: "we should have a GDL file describing all of our chess vocabulary so that interpretability actually is well defined, and then
we can reference those GDL definitions", and "Ok" to: the words of the tree stay the fixed operations of the game-free reading, the words of one
position go in rule text).

What it is: ONE TABLE, `WORDS`. A word is defined in one of two places and nowhere else:
  `rule text`   a relation of a file under `rules/` (the logic engine that names no game reads it): the words of ONE POSITION, which are the chess
                vocabulary. The relation's own comment in that file is its meaning.
  `operation`   a function of the game-free reading (`rust/threats_reader/src/game_ends.rs`) or of the operations on facts (`facts.rs`): the words
                of THE TREE (what holds after a move), the same in every game.
A word may ALSO be read by a fast copy in Rust (`copy`); the copy is held equal to the definition by a test, or is SAID not to be (`held`).
Takes: `frame_rows(fen)` the relations of `rules/derived/chess_frame.gdl` at a position; `python -m ...vocabulary [<fen>]` prints the table, and
the frame of a position where one is given. Gives: OBS lines; it writes nothing. Who calls: `tests/test_vocabulary.py` (every kind of fact the code
names is a word here; every reference resolves; the Rust copy of the frame equals the rule text); a person.
NOT IN IT, said: the words of `rules/learned` (a learned vocabulary, held to an older commit); words nobody has defined yet (a gain of material).
"""
from __future__ import annotations

import functools
import json
import re
import sys

import cs_engine as CE

from catspace.io import paths

ROOT = paths.REPO_ROOT
RULES = ROOT / "rules"
FRAME = ("swept_by", "swept", "room", "shut_own", "shut_by")
GAME, FACTS, ENDS = "rust/threats_reader/src/game_ends.rs", "rust/threats_reader/src/facts.rs", "rust/threats_reader/src/ends.rs"

# (the word as an explanation says it, where, (file, relation or function), the kinds of fact of `facts.rs` that carry it, the fast copy and whether held equal)
WORDS = [
    # ---- the words of one position: rule text
    ("a free place of the king", "rule text", ("rules/derived/chess_frame.gdl", "room"), [], (ENDS, "Beside::free", "held equal: tests/test_vocabulary.py")),
    ("a place behind the king on a slider's line", "rule text", ("rules/derived/chess_frame.gdl", "swept"), [], None),
    ("its own unit stands there", "rule text", ("rules/derived/chess_frame.gdl", "shut_own"), [], (ENDS, "Beside::why", "held equal: tests/test_vocabulary.py")),
    ("the place is borne on, and by which unit", "rule text", ("rules/derived/chess_frame.gdl", "shut_by"), [], (ENDS, "Beside::by", "held equal: tests/test_vocabulary.py")),
    ("a flight of the king, by geometry alone", "rule text", ("rules/concepts/chess_units.gdl", "flight"), [], None),
    ("a unit attacks a place", "rule text", ("rules/chess.gdl", "attack"), [], None),
    ("a side is in check", "rule text", ("rules/chess.gdl", "check"), [], None),
    ("a unit of a kind on a place would bear on another", "rule text", ("rules/concepts/chess_scenario.gdl", "strike"), [], None),
    ("how far a unit is: within two moves, within three", "rule text", ("rules/concepts/chess_scenario.gdl", "go_within3"), [], (ENDS, "far", "NOT held equal: the Rust reads up to four moves and takes the unit off its place first")),
    ("a unit is tied to a line", "rule text", ("rules/derived/chess_ties.gdl", "tie"), [], None),
    ("a place only looks covered", "rule text", ("rules/derived/chess_ties.gdl", "false_cover"), [], None),
    ("a unit is to be taken", "rule text", ("rules/derived/chess_ties.gdl", "en_prise"), [], None),
    ("a unit alone covers another", "rule text", ("rules/derived/chess_ties.gdl", "sole_cover"), [], None),
    ("a unit alone covers two units", "rule text", ("rules/derived/chess_ties.gdl", "two_duties"), [], None),
    ("defended, hanging, pinned to the king, a fork", "rule text", ("rules/concepts/chess.gdl", "fork"), [], None),
    # ---- the words of the tree: the fixed operations, the same in every game
    ("a win at once; a threat (it must be answered, or a pass loses at once)", "operation", (GAME, "ends_by_game"), ["landing"], None),
    ("an answer to a threat: it holds, mate follows, no move follows", "operation", (GAME, "then_of"), ["answer"], None),
    ("a move against a threat: keeps it answered, leaves with check, comes to no move, lets it in", "operation", (GAME, "ends_by_game"), ["tie"], None),
    ("mate within two: every answer is met by mate", "operation", (FACTS, "FORCED"), ["forced"], None),
    ("the one unit that answers a threat; how many threats it alone answers", "operation", (FACTS, "GUARD"), ["guard", "duties"], None),
    ("a move still open: it keeps every threat answered; how many are", "operation", (FACTS, "OPEN"), ["open", "opens"], None),
    ("the ways out a guard has: its moves that leave with check", "operation", (FACTS, "EXITS"), ["exits"], None),
    ("how many moves a unit has; the only unit with a move; it can be taken, the side left no move", "operation", (FACTS, "ONLY_MOVER"), ["mover", "only_mover", "takable", "starve"], None),
    ("a place a second unit must cover, and how long the nearest is", "operation", (FACTS, "SUPPLY"), ["need", "supply"], (ENDS, "suppliers", "chess only: geometry; no rule-text definition yet")),
]


def kinds_named() -> set:
    """Every kind of fact `facts.rs` names (its constants)."""
    text = (ROOT / FACTS).read_text()
    block = text[text.index("pub const LANDING"):text.index("/// The kinds of each way")]
    return set(re.findall(r'pub const [A-Z_]+: &str = "([a-z_]+)";', block)) - {"ends", "derive"}


def unresolved() -> list:
    """The words whose reference does not resolve: a rule-text relation its file gives no signature for, an operation its file does not hold."""
    bad = []
    for word, where, (path, name), _, _ in WORDS:
        text = (ROOT / path).read_text() if (ROOT / path).exists() else ""
        ok = re.search(rf"\(signature {re.escape(name)} ", text) if where == "rule text" else name in text
        if not ok:
            bad.append((word, path, name))
    return bad


@functools.lru_cache(maxsize=1)
def frame_text() -> str:
    t = (RULES / "chess.gdl").read_text()
    for delta in ("concepts/chess.gdl", "concepts/chess_units.gdl", "derived/chess_frame.gdl"):
        t = CE.compose(t, (RULES / delta).read_text())
    return t


def frame_rows(fen: str) -> dict:
    """The frame of each king at a position, by the rule text: {relation: set of rows}, a square as its file and its rank."""
    out = {r: set() for r in FRAME}
    for f in CE.facts("chess", frame_text(), json.dumps({"derived": list(FRAME), "delta": ["cell"], "units": None}), fen, [], False):
        if f[0] in out:
            out[f[0]].add(tuple(f[1:]))
    return out


def main(argv: list[str]) -> None:
    for word, where, (path, name), kinds, copy in WORDS:
        print(f"OBS vocabulary: `{word}`: {where}, `{name}` of {path}" + (f"; the facts {kinds}" if kinds else "") + (f"; a copy at {copy[0]} `{copy[1]}`, {copy[2]}" if copy else ""))
    print(f"OBS vocabulary: {len(WORDS)} words, {sum(w[1] == 'rule text' for w in WORDS)} of one position in rule text, {sum(w[1] == 'operation' for w in WORDS)} of the tree as operations; {len(unresolved())} references that do not resolve; kinds of fact named in the code and not a word here: {sorted(kinds_named() - {k for w in WORDS for k in w[3]})}")
    if argv:
        for r, rows in frame_rows(" ".join(argv)).items():
            print(f"OBS vocabulary, the frame by the rule text: {r}: {sorted(rows)}")


if __name__ == "__main__":
    main(sys.argv[1:])
