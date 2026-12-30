"""THE DOOR OF THE CHESS KNOWLEDGE WRITTEN AS RULE TEXT (2026-12-26, stage AU; SYSTEM_SPEC 9, 'DERIVED FACTS', (58); Kaveh: "a GDL file that defines all
of the human chess knowledge, like pins and things like that ... aside from the rules").

What it is: the one place that composes every rule-text file of what a player knows (the facts) and of what a player is taught (the advice), reads
their rows at a position, reads the motifs a move makes as the difference of the rows, and writes the index of every word and the file that defines it.
REUSED, searched first (AGENTS rule 13): the logic engine that names no game through `cs_engine`, `outweighs_text` of
`catspace/engine/explain/derived.py`, the rule text of `rules/concepts` and `rules/derived` that existed. NEW: the rule text
`rules/derived/chess_knowledge.gdl` and `rules/derived/chess_advice.gdl`, and this door. No chess is written here but the names of the relations.

INTERFACE (written before the body).
  `FILES`                               the rule-text files in the order they are composed onto the game; `ADVICE_FILE` the advice, composed last.
  `PARTS`                               the words of `rules/derived/chess_knowledge.gdl` by its seven parts (its helpers left out).
  `text(advice=False) -> str`           the composed rule text.
  `rows(fen, names) -> {name: set}`     the rows of the relations asked for at a position; sides as white / black, a square as its file and its rank.
  `made(fen, uci, names) -> (begun, ended)`   THE MOTIF OF A MOVE: the rows that hold after it and not before, and those that held and hold no more.
  `advice(fen) -> [(side, saying, way, whose, word)]`   the sayings that speak to each side there and what each asks for.
  `sorts(name) -> (sort, ...)`          the sorts of a relation's columns, as its `signature` line writes them (where its places and its number are).
  `every_move(fen, names) -> set`       ZUGZWANG ONE MOVE DEEP (stage AV, (59)): the relations in which every move of the side to move begins a row of
                                        that side (by default a unit left to be taken). `worth_text()` the worth of a kind as data for the count.
  `index() -> str`                      every relation of every file with the sentence its file gives it; `python -m ...knowledge index` writes it to
                                        `rules/derived/chess_knowledge_index.md`, and `tests/test_chess_knowledge.py` fails when it is behind.
  `python -m catspace.engine.explain.knowledge <fen>`   the facts of the three parts and the advice at a position, and the time.
Who calls: `catspace/engine/explain/vocabulary.py` (the composed text, for the concepts), `tests/test_chess_knowledge.py`.
NOT IN IT, named: any reader of these facts in the engine (the plan proposer does not read them yet); whether a saying is good.
"""
from __future__ import annotations

import functools
import json
import re
import sys
import time

import chess
import cs_engine as CE

from catspace.engine.explain import derived as D
from catspace.io import paths

RULES = paths.REPO_ROOT / "rules"
FILES = ("rules/chess.gdl", "rules/concepts/chess.gdl", "rules/concepts/chess_units.gdl", "rules/derived/chess_concepts.gdl",
         "rules/derived/chess_ties.gdl", "rules/derived/chess_knowledge.gdl")
ADVICE_FILE = "rules/derived/chess_advice.gdl"
INDEXED = FILES[1:] + ("rules/derived/chess_frame.gdl", ADVICE_FILE)
INDEX_FILE = "rules/derived/chess_knowledge_index.md"
PARTS = {
    "lines and guards": ("through", "skewer", "battery", "discovery", "discovery_check", "double_check", "target", "double_attack", "guard_hit",
                         "haven", "shut_in", "trapped", "smothered"),
    "concepts": ("backward_pawn", "island_start", "queen_half_pawn", "king_half_pawn", "outside_passed", "bad_bishop", "outpost", "hole", "mobile",
                 "centre_blocked", "space_square", "king_ring", "king_attacker", "king_defender", "king_centre", "holds_opposition", "uncatchable",
                 "wrong_bishop", "stuck", "one_square"),
    "structures": ("phalanx", "hanging_pawns", "chain_base", "chain_head", "blockaded", "maroczy_bind", "stonewall", "carlsbad", "hedgehog"),
    # stage AV (SYSTEM_SPEC (59)): the count written in the rule text, and what it lets a player say
    "counting and material": ("scores", "total", "lead_in", "level", "material", "material_lead", "material_level", "pawn_lead", "officer_lead",
                              "exchange_up", "development_lead", "space_lead", "queen_majority", "king_majority", "initiative", "piece_unit",
                              "pawn_ending", "rook_ending", "minor_ending", "queen_ending", "opposite_bishop_ending", "lone_king"),
    "the squeeze and the tempo": ("safe_move", "squeezed", "spare_move", "trebuchet", "distant_opposition"),
    "endings": ("key_square", "king_on_key", "cut_off", "lucena", "philidor"),
    "more shapes": ("lever", "weak_pawn", "two_weaknesses", "dark_weak", "light_weak", "two_rooks_seventh", "heavy_tripled", "knight_over_bishop",
                    "desperado", "queen_early"),
}
QUIET = ("through", "haven", "mobile", "king_ring", "space_square", "target", "queen_half_pawn", "king_half_pawn", "scores", "total", "lead_in",
         "level", "piece_unit", "safe_move", "spare_move", "key_square", "weak_pawn")   # wide relations, not printed by the command line
LOSSES = ("hanging", "en_prise", "trapped")   # the words `every_move` is asked with when none is given: a unit of the mover left to be taken


def worth_text() -> str:
    """`(worth k n)`: the worth given to every kind but the royal one (`rules/given/chess/worth.json`), as data the count of material reads."""
    worth = json.loads((RULES / "given" / "chess" / "worth.json").read_text())["heads"]["odds_effect"]["kind_values"]
    return "\n".join(f"(worth {k} {v})" for k, v in worth.items()) + "\n"


@functools.lru_cache(maxsize=2)
def text(advice: bool = False) -> str:
    t = (paths.REPO_ROOT / FILES[0]).read_text()
    for f in FILES[1:] + ((ADVICE_FILE,) if advice else ()):
        if f == "rules/derived/chess_concepts.gdl":
            t = CE.compose(t, D.outweighs_text())
        if f == "rules/derived/chess_knowledge.gdl":
            t = CE.compose(t, worth_text())
        t = CE.compose(t, (paths.REPO_ROOT / f).read_text())
    return t


def rows(fen: str, names, advice: bool = False) -> dict:
    out = {n: set() for n in names}
    for f in CE.facts("chess", text(advice), json.dumps({"derived": sorted(out), "delta": ["cell"], "units": None}), fen, [], False):
        if f[0] in out:
            out[f[0]].add(tuple(f[1:]))
    return out


def made(fen: str, uci: str, names) -> tuple:
    b = chess.Board(fen)
    before = rows(fen, names)
    b.push(chess.Move.from_uci(uci))
    after = rows(b.fen(), names)
    return ({n: after[n] - before[n] for n in names if after[n] - before[n]}, {n: before[n] - after[n] for n in names if before[n] - after[n]})


def every_move(fen: str, names=LOSSES) -> set:
    """ZUGZWANG ONE MOVE DEEP, BY THE FACTS: the relations of `names` in which EVERY legal move of the side to move begins a row of that side. Empty
    where it has no move, is in check, or some move begins none. No worth is read and nothing past one move: the word itself is the engine's reading."""
    b = chess.Board(fen)
    if b.is_check():
        return set()
    side, out = ("white" if b.turn else "black"), None
    for m in list(b.legal_moves):
        begun, _ = made(fen, m.uci(), names)
        hit = {n for n, rows_ in begun.items() if any(r[:1] == (side,) for r in rows_)}
        out = hit if out is None else out & hit
        if not out:
            return set()
    return out or set()


def advice(fen: str) -> list:
    got = rows(fen, ("advised", "seeks"), advice=True)
    asks = {r[0]: r[1:] for r in got["seeks"]}
    return sorted((s, a, *asks[a]) for s, a in got["advised"])


def signatures(path: str) -> list:
    return re.findall(r"\(signature (\w+)[ )]", (paths.REPO_ROOT / path).read_text())


@functools.lru_cache(maxsize=1)
def _sorts() -> dict:
    out: dict = {}
    for f in FILES + (ADVICE_FILE,):
        for name, sorts in re.findall(r"\(signature (\w+)((?: \w+)*)\)", (paths.REPO_ROOT / f).read_text()):
            out.setdefault(name, tuple(sorts.split()))
    return out


def sorts(name: str) -> tuple:
    """The sorts of the columns of the relation `name`, as its file's `signature` line writes them (`side file rank`, `side distance`).
    Who calls: `catspace/engine/plans.py` (`Steps`: where the places of a word's rows are, and its number)."""
    return _sorts()[name]


def meaning(path: str, name: str) -> str:
    """The sentence the file's head gives the relation, or `a helper` where it gives none."""
    head = "\n".join(line for line in (paths.REPO_ROOT / path).read_text().split("\n") if line.startswith(";;;"))
    m = re.search(rf"\({re.escape(name)}(?: \?\w+)*\) +(.+?)(?:\s{{3,}}\(|\n|$)", head)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else "a helper"


def index() -> str:
    out = ["# The chess knowledge written as rule text: every word and the file that defines it", "",
           "Made by the program; do not edit by hand. Rebuild: python -m catspace.engine.explain.knowledge index", ""]
    for f in INDEXED:
        names = signatures(f)
        out += [f"## {f}", ""] + [f"- {n}: {meaning(f, n)}" for n in names] + [""]
    return "\n".join(out)


def main(argv: list) -> None:
    if argv[:1] == ["index"]:
        (paths.REPO_ROOT / INDEX_FILE).write_text(index())
        print(f"OBS knowledge index: {sum(len(signatures(f)) for f in INDEXED)} relations of {len(INDEXED)} files written to {INDEX_FILE}")
        return
    fen = " ".join(argv) or chess.STARTING_FEN
    names = [n for part in PARTS.values() for n in part]
    rows(fen, names)
    t = time.time()
    got = rows(fen, names)
    ms = 1000 * (time.time() - t)
    for part, words in PARTS.items():
        for n in words:
            if got[n] and n not in QUIET:
                print(f"{part}: {n}: {sorted(' '.join(r) for r in got[n])}")
    for s, a, way, whose, word in advice(fen):
        print(f"advice to {s}: {a} ({way} {whose} {word})")
    print(f"OBS knowledge: {sum(len(v) for v in got.values())} rows of {len(names)} relations in {ms:.2f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
