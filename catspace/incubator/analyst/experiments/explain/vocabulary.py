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
THE 58 KNOWN CONCEPTS (stage AE; (41); Kaveh: "check what we did about vocab before ... the vocab contents were good"): the concepts of
`experiments/macro_states/concepts.py` (2026-12-19: how each is said, its definition in English, its level, a rule in Python) are rows of the
same table (`words()`), none written again. A concept whose rule is written as rule text (`CONCEPT_RULES`: the relation, and how its number is
read off the relation's rows) is `rule text`, its Python rule the COPY held equal by the test; one not yet written is `python rule`, a third
place a word may live UNTIL it is written, and the table says so. `numbers(fen)` reads every concept written as rule text from the rule text;
`told(fen, side)` says them in the concepts' own words; `in_words(fen, side)` is what the rule text says of a side, its king's frame first
(who calls: `ends.py`, and the move loop's stage `in words`).
Takes: `frame_rows(fen)` the relations of `rules/derived/chess_frame.gdl` at a position; `python -m ...vocabulary [<fen>]` prints the table, and
the frame of a position where one is given. Gives: OBS lines; it writes nothing. Who calls: `tests/test_vocabulary.py` (every kind of fact the code
names is a word here; every reference resolves; the Rust copy of the frame equals the rule text); a person.
NOT IN IT, said: the words of `rules/learned` (a learned vocabulary, held to an older commit); words nobody has defined yet (a gain of material);
the concepts still in Python only (`words()` lists them).
"""
from __future__ import annotations

import functools
import json
import re
import sys

import cs_engine as CE

from catspace.io import paths

from catspace.incubator.analyst.experiments.explain import derived as D
from catspace.incubator.analyst.experiments.macro_states import concepts as C

ROOT = paths.REPO_ROOT
RULES = ROOT / "rules"
FRAME = ("swept_by", "swept", "room", "shut_own", "shut_by", "room_off_rank", "rank_bound")
GAME, FACTS, ENDS = "rust/threats_reader/src/game_ends.rs", "rust/threats_reader/src/facts.rs", "rust/threats_reader/src/ends.rs"

# (the word as an explanation says it, where, (file, relation or function), the kinds of fact of `facts.rs` that carry it, the fast copy and whether held equal)
WORDS = [
    # ---- the words of one position: rule text
    ("a free place of the king", "rule text", ("rules/derived/chess_frame.gdl", "room"), [], (ENDS, "Beside::free", "held equal: tests/test_vocabulary.py")),
    ("a place behind the king on a slider's line", "rule text", ("rules/derived/chess_frame.gdl", "swept"), [], None),
    ("its own unit stands there", "rule text", ("rules/derived/chess_frame.gdl", "shut_own"), [], (ENDS, "Beside::why", "held equal: tests/test_vocabulary.py")),
    ("the place is borne on, and by which unit", "rule text", ("rules/derived/chess_frame.gdl", "shut_by"), [], (ENDS, "Beside::by", "held equal: tests/test_vocabulary.py")),
    ("the king has no room off its rank (a check along the rank covers every free place)", "rule text", ("rules/derived/chess_frame.gdl", "rank_bound"), [], None),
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


CONCEPTS_PY = "catspace/incubator/analyst/experiments/macro_states/concepts.py"
CONCEPT_FILES = ("rules/derived/chess_concepts.gdl", "rules/concepts/chess.gdl", "rules/concepts/chess_units.gdl")
# a concept written as rule text: its relation, and how its number is read off the relation's rows: `rows` the rows of the side; `flag` 1 where the
# side has a row; `files` the distinct files of the side's rows; `rows0`, `flag0` the same of a relation with no side
CONCEPT_RULES = {
    "queens_off": ("queens_off", "flag0"), "queen": ("queen_of", "rows"), "bishop_pair": ("bishop_pair", "flag"), "hanging": ("hanging", "rows"),
    "attacked_by_lesser": ("lesser_hit", "rows"), "loose": ("loose", "rows"), "castled": ("has_castled", "flag"), "can_castle": ("may_castle", "flag"),
    "king_in_centre": ("king_central", "flag"), "undeveloped": ("undeveloped", "rows"), "pinned": ("pinned", "rows"), "back_rank": ("weak_back_rank", "flag"),
    "passed": ("passed_pawn", "rows"), "isolated": ("isolated_pawn", "rows"), "doubled": ("doubled_pawn", "files"), "open_files": ("open_file", "rows0"),
    "protected_passed": ("guarded_passed", "rows"), "isolated_queen_pawn": ("queen_pawn_isolated", "rows"), "pawn_chain": ("pawn_guarded", "rows"),
    "blocked_pawns": ("pawn_stopped", "rows"), "rook_open_file": ("rook_open", "rows"), "rook_half_open_file": ("rook_half_open", "rows"),
    "rook_seventh": ("rook_seventh", "rows"), "knight_rim": ("knight_rim", "rows"), "central_pawns": ("central_pawn", "rows"),
    "centre_open": ("centre_open", "flag0"), "fianchetto": ("fianchetto", "rows"),
    "connected_passed": ("passed_beside", "files"), "pawn_tension": ("pawn_takes", "rows"), "centre_tension": ("centre_takes", "rows0"),
    "centre_control": ("centre_hit", "rows"), "doubled_rooks": ("rooks_doubled", "flag"), "connected_rooks": ("rooks_linked", "flag"),
    "opposite_bishops": ("bishops_opposite", "flag0"), "opposite_castling": ("kings_opposite_wings", "flag0"), "rook_behind_passed": ("rook_behind", "rows"),
    "king_open_files": ("king_file_bare", "rows"), "king_shield": ("king_shield", "rows"), "pawn_storm": ("storming", "rows"),
}


def file_of(relation: str) -> str:
    """The rule-text file that gives the relation its signature."""
    return next((f for f in CONCEPT_FILES if re.search(rf"\(signature {re.escape(relation)}[ )]", (ROOT / f).read_text())), "")


def concept_words() -> list:
    """The 58 concepts as rows of the table, in the concepts' own order (the head)."""
    out = []
    for c in C.CONCEPTS:
        if c.key in CONCEPT_RULES:
            rel = CONCEPT_RULES[c.key][0]
            out.append((c.said, "rule text", (file_of(rel), rel), [], (CONCEPTS_PY, c.key, "held equal: tests/test_vocabulary.py")))
        else:
            out.append((c.said, "python rule", (CONCEPTS_PY, f'"{c.key}"'), [], None))
    return out


def words() -> list:
    """THE WHOLE TABLE: the words of the reading, then the 58 concepts."""
    return WORDS + concept_words()


@functools.lru_cache(maxsize=1)
def concept_text() -> str:
    t = (RULES / "chess.gdl").read_text()
    for delta in ((RULES / "concepts" / "chess.gdl").read_text(), (RULES / "concepts" / "chess_units.gdl").read_text(), D.outweighs_text(), (RULES / "derived" / "chess_concepts.gdl").read_text()):
        t = CE.compose(t, delta)
    return t


def number(how: str, rows: set, white: bool) -> int:
    """A concept's number read off its relation's rows (`CONCEPT_RULES`)."""
    if how in ("flag0", "rows0"):
        return int(bool(rows)) if how == "flag0" else len(rows)
    mine = [r for r in rows if r[0] == ("white" if white else "black")]
    return int(bool(mine)) if how == "flag" else len({r[1] for r in mine}) if how == "files" else len(mine)


def numbers(fen: str) -> dict:
    """Every concept written as rule text, read from the rule text: {(key, white?): number}; a concept of the board under white only."""
    rels = sorted({r for r, _ in CONCEPT_RULES.values()})
    rows = {r: set() for r in rels}
    for f in CE.facts("chess", concept_text(), json.dumps({"derived": rels, "delta": ["cell"], "units": None}), fen, [], False):
        if f[0] in rows:
            rows[f[0]].add(tuple(f[1:]))
    by = {c.key: c for c in C.CONCEPTS}
    return {(k, w): number(how, rows[rel], w) for k, (rel, how) in CONCEPT_RULES.items() for w in ((True, False) if by[k].per_side else (True,))}


def told(fen: str, white: bool) -> list:
    """The concepts written as rule text that are not zero for the side and for the board, each in the concept's own words (as `concepts.told`)."""
    got, out = numbers(fen), []
    for c in C.CONCEPTS:
        n = got.get((c.key, white if c.per_side else True))
        if n:
            out.append(c.said if n == 1 and not c.per_side else f"{c.said}: {n}")   # the wording of `concepts.told`
    return out


def in_words(fen: str, white: bool) -> list:
    """What the rule text says of a side at a position, the king's frame first, then the concepts: the words an explanation starts from."""
    f = frame_rows(fen)
    s = "white" if white else "black"
    rooms = sorted(r[1] + r[2] for r in f["room"] if r[0] == s)
    out = [f"its king has {len(rooms)} free place{'' if len(rooms) == 1 else 's'}" + (f" ({', '.join(rooms)})" if rooms else "")]
    if (s,) in f["rank_bound"]:
        out.append("its king has no room off its rank: a check along the rank covers every free place")
    return out + told(fen, white)


def kinds_named() -> set:
    """Every kind of fact `facts.rs` names (its constants)."""
    text = (ROOT / FACTS).read_text()
    block = text[text.index("pub const LANDING"):text.index("/// The kinds of each way")]
    return set(re.findall(r'pub const [A-Z_]+: &str = "([a-z_]+)";', block)) - {"ends", "derive"}


def unresolved() -> list:
    """The words whose reference does not resolve: a rule-text relation its file gives no signature for, an operation its file does not hold."""
    bad = []
    for word, where, (path, name), _, _ in words():
        text = (ROOT / path).read_text() if path and (ROOT / path).is_file() else ""
        ok = re.search(rf"\(signature {re.escape(name)}[ )]", text) if where == "rule text" else name in text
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
    for word, where, (path, name), kinds, copy in words():
        print(f"OBS vocabulary: `{word}`: {where}, `{name}` of {path}" + (f"; the facts {kinds}" if kinds else "") + (f"; a copy at {copy[0]} `{copy[1]}`, {copy[2]}" if copy else ""))
    all_words = words()
    print(f"OBS vocabulary: {len(all_words)} words: {sum(w[1] == 'rule text' for w in all_words)} of one position in rule text, {sum(w[1] == 'operation' for w in all_words)} of the tree as operations, {sum(w[1] == 'python rule' for w in all_words)} concepts still a Python rule only; of the {len(C.CONCEPTS)} concepts {len(CONCEPT_RULES)} are rule text; {len(unresolved())} references that do not resolve; kinds of fact named in the code and not a word here: {sorted(kinds_named() - {k for w in WORDS for k in w[3]})}")
    if argv:
        fen = " ".join(argv)
        for r, rows in frame_rows(fen).items():
            print(f"OBS vocabulary, the frame by the rule text: {r}: {sorted(rows)}")
        for white in (True, False):
            print(f"OBS vocabulary, said of {'white' if white else 'black'} by the rule text: {'; '.join(told(fen, white)) or 'nothing'}")


if __name__ == "__main__":
    main(sys.argv[1:])
