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
WHICH WORDS ARE SAID, A DOOR, `SAY` (stage AF; (42); the weakness of stage AE: everything that held was said, the one line that mattered
beside "has castled"): `support`, the kind now, says A WORD ONLY WHERE A FACT OF THE READING RESTS ON IT. The facts are the questions of the one
table (`cs_threats.facts`); what a fact rests on is the table's own record (`depends_on`), followed to its end (`support`); each kind of fact is
said in the word of this table that carries it (`because`). A known concept no fact asks is NOT said, and how many hold unsaid is said. `all`,
the kind before, kept: the frame and every concept that holds (why not: it chooses nothing).
NOT IN IT, said: the words of `rules/learned` (a learned vocabulary, held to an older commit); words nobody has defined yet (a gain of material);
the concepts still in Python only (`words()` lists them).
"""
from __future__ import annotations

import functools
import json
import re
import sys
from collections import Counter

import cs_engine as CE
import cs_threats

from catspace.io import paths

from catspace.incubator.analyst.experiments.explain import derived as D
from catspace.incubator.analyst.experiments.macro_states import concepts as C

ROOT = paths.REPO_ROOT
RULES = ROOT / "rules"
FRAME = ("swept_by", "swept", "room", "shut_own", "shut_by", "room_off_rank", "rank_bound")
ASK = "rust/threats_reader/src/ask.rs"
GAME, FACTS, ENDS = "rust/threats_reader/src/game_ends.rs", "rust/threats_reader/src/facts.rs", "rust/threats_reader/src/ends.rs"

# (the word as an explanation says it, where, (file, relation or function), the kinds of fact of `facts.rs` that carry it, the fast copy and whether held equal)
WORDS = [
    # ---- the words of one position: rule text
    ("a free place of the king", "rule text", ("rules/derived/chess_frame.gdl", "room"), ["beside"], (ENDS, "Beside::free", "held equal: tests/test_vocabulary.py")),
    ("a place behind the king on a slider's line", "rule text", ("rules/derived/chess_frame.gdl", "swept"), [], None),
    ("its own unit stands there", "rule text", ("rules/derived/chess_frame.gdl", "shut_own"), ["beside"], (ENDS, "Beside::why", "held equal: tests/test_vocabulary.py")),
    ("the place is borne on, and by which unit (now, or once a unit has landed)", "rule text", ("rules/derived/chess_frame.gdl", "shut_by"), ["beside", "covered"], (ENDS, "Beside::by", "held equal: tests/test_vocabulary.py")),
    ("the king has no room off its rank (a check along the rank covers every free place)", "rule text", ("rules/derived/chess_frame.gdl", "rank_bound"), ["bound"], (FACTS, "BOUND", "held equal: tests/test_vocabulary.py")),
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
    ("a check along the rank of a king with a free place and no room off its rank: the general form of the mate on the back rank", "operation", (FACTS, "RANK_CHECK"), ["rank_check"], None),
    ("what a taking wins on a place, both sides taking on (the exchange); the most a side wins by one", "operation", (ASK, "EXCHANGE"), ["exchange", "single", "charge", "gain"], None),
    ("a unit put where it is lost: what the other side wins on the place it goes to", "operation", (ASK, "SAFE"), ["safe"], None),
    ("a place a second unit must cover, and how long the nearest is", "operation", (FACTS, "SUPPLY"), ["need", "supply"], (ENDS, "suppliers", "chess only: geometry; no rule-text definition yet")),
]


CONCEPTS_PY = "catspace/incubator/analyst/experiments/macro_states/concepts.py"
CONCEPT_FILES = ("rules/derived/chess_concepts.gdl", "rules/concepts/chess.gdl", "rules/concepts/chess_units.gdl", "rules/derived/chess_knowledge.gdl")
# a concept written as rule text: its relation, and how its number is read off the relation's rows: `rows` the rows of the side; `flag` 1 where the
# side has a row; `files` the distinct files of the side's rows; `rows0`, `flag0` the same of a relation with no side; `lead` the rows of the side
# less the rows of the other side; `dist` the distance the side's one row names (stage AU, the concepts of `rules/derived/chess_knowledge.gdl`)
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
    "outside_passed": ("outside_passed", "rows"), "backward": ("backward_pawn", "rows"), "islands": ("island_start", "rows"),
    "queen_side_majority": ("queen_half_pawn", "lead"), "king_side_majority": ("king_half_pawn", "lead"), "bad_bishop": ("bad_bishop", "rows"),
    "outpost": ("outpost", "rows"), "mobility": ("mobile", "rows"), "centre_blocked": ("centre_blocked", "flag0"), "space": ("space_square", "rows"),
    "king_attackers": ("king_attacker", "rows"), "king_defenders": ("king_defender", "rows"), "king_centre_distance": ("king_centre", "dist"),
    "opposition": ("holds_opposition", "flag"), "uncatchable_passed": ("uncatchable", "rows"), "wrong_bishop": ("wrong_bishop", "rows"),
    "holes": ("hole", "rows"), "stuck": ("stuck", "rows"), "one_square": ("one_square", "rows"),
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
    from catspace.incubator.analyst.experiments.explain import knowledge as K
    return K.text()   # the one place that composes the files of what a player knows (stage AU)


def number(how: str, rows: set, white: bool) -> int:
    """A concept's number read off its relation's rows (`CONCEPT_RULES`)."""
    if how in ("flag0", "rows0"):
        return int(bool(rows)) if how == "flag0" else len(rows)
    mine = [r for r in rows if r[0] == ("white" if white else "black")]
    if how == "lead":
        return 2 * len(mine) - len(rows)
    if how == "dist":
        return int(mine[0][1][1:])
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


SAY = ("support", "all")


@functools.lru_cache(maxsize=64)
def table(fen: str) -> dict:
    """The facts of a position by their names (`cs_threats.facts`: the one table of questions, run to its fixed point)."""
    return {r["name"]: r for r in cs_threats.facts(fen)["rows"]}


def support(rows: dict, name: str) -> list:
    """Everything the fact rests on, to the end of the chain, by the table's own record; the fact itself left out."""
    seen, edge = [], [name]
    while edge:
        for d in rows.get(edge.pop(), {}).get("depends_on", []):
            if d not in seen and d != name:
                seen.append(d)
                edge.append(d)
    return [rows[d] for d in sorted(seen) if d in rows]


def because(rows: dict, name: str) -> list:
    """What the fact rests on, each kind of fact in the word that carries it (`WORDS`); the many of one kind as a count."""
    sup, out = support(rows, name), []
    if any(r["kind"] == "bound" and r["least"] == 1 for r in sup):
        out.append("the king has no room off its rank")
    for r in sup:
        k, a, why = r["kind"], r["args"], ", ".join(r["why_not"])
        if k == "beside":
            out.append(f"{a[0]} is free" if r["least"] == 2 else f"{a[0]} is borne on by {why}" if r["least"] == 1 else f"its own unit stands on {a[0]}")
        elif k == "covered":
            out.append(f"{a[1]} is then borne on by {why}")
        elif k == "answer":
            out.append(f"{a[1]} answers ({why})")
        elif k == "mover":
            out.append(f"the unit on {a[0]} has {r['least']} move{'' if r['least'] == 1 else 's'}")
        elif k == "takable" and r["least"]:
            out.append(f"the unit on {a[0]} can be taken")
    ties = Counter((r["args"][0], r["least"]) for r in sup if r["kind"] == "tie")
    for land in sorted({l for l, _ in ties}):
        parts = [f"{ties[(land, v)]} {w}" for v, w in ((0, "let it in"), (1, "come to no move")) if ties[(land, v)]]
        if parts:
            out.append(f"against {land} {' and '.join(parts)}")
    return out


def said_with(fen: str, white: bool) -> list:
    """THE KIND `support` (the head): the facts read of the side's king, each with what it rests on, and how many known concepts hold unsaid.
    Each thing said with the NAMES of the rows of the table it was made from (stage AI, the record `reading.py`): (the words, [names])."""
    rows, s = table(fen), 0 if white else 1
    mine = [r for r in rows.values() if r["side"] == s]
    now = lambda r: "-" not in r["args"][0]
    out = []
    for r in mine:
        if r["kind"] != "landing" or not now(r) or r["least"] == 0:
            continue
        land = r["args"][0]
        rank = rows.get(f"rank_check({land})@{s}", {}).get("least") == 1
        guard = [g["args"][1] for g in mine if g["kind"] == "guard" and g["args"][0] == land and g["least"] == 1]
        head = (f"{land} mates it" if r["least"] == 2 else f"{land} mates within two" if rows.get(f"forced({land})@{s}", {}).get("least") == 1
                else f"{land} mates but for the answer of the unit on {guard[0]} alone" if guard else None)
        if head is None:
            continue
        forced = because(rows, f"forced({land})@{s}") if r["least"] == 1 and not guard else []
        why = because(rows, f"guard({land},{guard[0]})@{s}") if guard and r["least"] == 1 else forced
        why = (["a check along its rank"] if rank else []) + ([w for w in because(rows, f"rank_check({land})@{s}") if "rank" in w] if rank else []) + because(rows, r["name"]) + why
        used = [r["name"]] + ([f"rank_check({land})@{s}"] if rank else []) + ([f"guard({land},{guard[0]})@{s}"] if guard and r["least"] == 1 else [f"forced({land})@{s}"] if r["least"] == 1 and not guard else [])
        out.append((head + (": " + ", ".join(dict.fromkeys(why)) if why else ""), used))
    for r in mine:
        # a check playable now that leaves a place free: what it needs, and how far the nearest unit that could bear on that place is
        if r["kind"] == "supply" and now(r):
            needs = [n for n in mine if n["kind"] == "need" and n["args"][0] == r["args"][0]]
            out.append((f"{r['args'][0]} checks and leaves {', '.join(n['args'][1] for n in needs)} free: " + "; ".join(f"{n['args'][1]} " + (f"could be borne on by {', '.join(n['why_not'])} moves" if n["least"] else "by no unit within reach") for n in needs), [r["name"]] + [n["name"] for n in needs]))
    opens = rows.get(f"opens()@{s}")
    if opens and opens["why_not"] and opens["least"] < int(opens["why_not"][0].split()[-1]):
        out.append((f"{opens['least']} of its {opens['why_not'][0].split()[-1]} moves are not shown to lose or to draw: " + ", ".join(w for w in because(rows, opens["name"]) if w.startswith("against")), [opens["name"]]))
    for r in mine:
        if r["kind"] == "only_mover" and r["least"] == 1:
            starve = rows.get(f"starve()@{s}", {}).get("least") == 1
            out.append((f"the unit on {r['args'][0]} is the only one with a move" + (", and it can be taken: the side is then left no move" if starve else ""), [r["name"]] + ([f"starve()@{s}"] if starve else [])))
    # MATERIAL (stage AG): the questions of `ask.rs` in the same table; values in pawns by the standard worths
    wins = sorted((r for r in mine if r["kind"] == "exchange" and r["least"] > 0), key=lambda r: -r["least"])
    if wins:
        out.append(("by taking it wins " + ", ".join(f"{r['least']} on {r['args'][0]}" for r in wins) + " (the exchange on that place alone)", [r["name"] for r in wins]))
    lost = sorted((r for r in rows.values() if r["side"] != s and r["kind"] == "exchange" and r["least"] > 0), key=lambda r: -r["least"])
    if lost:
        out.append(("by a taking it loses " + ", ".join(f"{r['least']} on {r['args'][0]}" for r in lost) + ", were the other side to move", [r["name"] for r in lost]))
    safe = [r for r in mine if r["kind"] == "safe"]
    bad = [r for r in safe if r["least"] > 0]
    if bad:
        out.append((f"{len(bad)} of its {len(safe)} moves that take nothing put the unit where it is lost", [r["name"] for r in bad]))
    silent = len(told(fen, white))
    return (out or [("no check on its king covers every free place now", [])]) + ([(f"{silent} known concepts hold and nothing read rests on them", [])] if silent else [])


def said_of(fen: str, white: bool) -> list:
    """The words of `said_with` alone."""
    return [w for w, _ in said_with(fen, white)]


def rows_under(fen: str, names: list) -> dict:
    """The rows named and everything they rest on, by name, as the table holds them (the record's `facts`)."""
    rows, out = table(fen), {}
    for n in names:
        for r in ([rows[n]] if n in rows else []) + support(rows, n):
            out[r["name"]] = r
    return out


def words_for(kinds) -> list:
    """THE MAPPING for the kinds of fact given: each word a person knows, the kinds of fact that carry it, and where it is defined
    (rule text, an operation, a Python rule), with the fast copy and whether it is held equal to the definition."""
    return [{"word": w, "kinds": ks, "defined": where, "file": path, "name": name, "copy": None if copy is None else {"file": copy[0], "name": copy[1], "held": copy[2]}}
            for w, where, (path, name), ks, copy in WORDS if set(ks) & set(kinds)]


def in_words(fen: str, white: bool, say: str = SAY[0]) -> list:
    """What is said of a side at a position, by the door `SAY` (the head): `support` the facts read and what each rests on; `all` the king's
    frame then every concept that holds."""
    if say == "support":
        return said_of(fen, white)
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
