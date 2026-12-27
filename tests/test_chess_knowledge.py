"""The chess knowledge written as rule text (SYSTEM_SPEC 9, 'DERIVED FACTS', (58); stage AU): `rules/derived/chess_knowledge.gdl` and
`rules/derived/chess_advice.gdl` through their door `catspace/incubator/analyst/experiments/explain/knowledge.py`.

What it is: every word of the parts LINES AND GUARDS and STRUCTURES equals an independent python-chess oracle of the sentence the file gives it, on
seeded positions and on one named position each; every concept of the part CONCEPTS equals the Python rule of 2026-12-19 on a sample that reaches
endings; a motif of a move is the difference of the rows; the advice reads, and every word it asks for is a relation that exists; the index is the
one the program makes. The relations `bears`, `en_prise` and `sole_cover` under three of the words are the ties', tested in `tests/test_derived_ties.py`
and read here from the rule text. Takes: nothing. Gives: assertions. Who calls: pytest.
"""
from __future__ import annotations

import json
import random
import re

import chess

from catspace.incubator.analyst.experiments.explain import knowledge as K
from catspace.io import paths

SIDE = {chess.WHITE: "white", chess.BLACK: "black"}
WORTH = json.loads((paths.REPO_ROOT / "rules" / "given" / "chess" / "worth.json").read_text())["heads"]["odds_effect"]["kind_values"]
VAL = {chess.KING: 10 ** 6, **{getattr(chess, k.upper()): v for k, v in WORTH.items()}}
OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
STEPS = {chess.ROOK: ((0, 1), (0, -1), (1, 0), (-1, 0)), chess.BISHOP: ((1, 1), (1, -1), (-1, 1), (-1, -1))}
STEPS[chess.QUEEN] = STEPS[chess.ROOK] + STEPS[chess.BISHOP]
NAMED = {
    "skewer": ("4r1k1/8/8/4q3/8/8/8/4R1K1 w - - 0 1", ("black", "e", "5", "e", "8", "e", "1")),
    "battery": ("6k1/8/8/8/8/8/3Q4/3R2K1 w - - 0 1", ("white", "d", "1", "d", "2", "vertical")),
    "discovery_check": ("4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1", ("white", "e", "4", "e", "1")),
    "double_check": ("4k3/8/5N2/8/8/8/8/4R1K1 b - - 0 1", ("black",)),
    "trapped": ("N7/1k6/8/8/8/8/8/K7 w - - 0 1", ("white", "a", "8")),
    "smothered": ("6rk/6pp/8/8/8/8/8/K7 w - - 0 1", ("black",)),
    "maroczy_bind": ("r1bqkb1r/pp1ppp1p/2n2np1/8/2P1P3/2N5/PP2NPPP/R1BQKB1R w KQkq - 0 1", ("white",)),
    "hanging_pawns": ("6k1/pp3ppp/4p3/8/2PP4/8/P4PPP/6K1 w - - 0 1", ("white", "c", "d", "4")),
    "stonewall": ("6k1/ppp2ppp/8/8/3P1P2/4P3/PP4PP/6K1 w - - 0 1", ("white",)),
    "carlsbad": ("6k1/pp3ppp/2p5/3p4/3P4/4P3/PP3PPP/6K1 w - - 0 1", ("white",)),
    "hedgehog": ("6k1/5ppp/pp1pp3/8/2P1P3/8/PP3PPP/6K1 w - - 0 1", ("black",)),
    "blockaded": ("6k1/8/8/3n4/3P4/8/8/6K1 w - - 0 1", ("white", "d", "4")),
}


def sq(s):
    return chess.FILE_NAMES[chess.square_file(s)], str(chess.square_rank(s) + 1)


def positions(n_games=24, seed=3, plies=220, every=5):
    """Seeded games that take about half the time a taking is there, so that endings and open lines are reached."""
    rng, out = random.Random(seed), [fen for fen, _ in NAMED.values()]
    for _ in range(n_games):
        b = chess.Board()
        for ply in range(plies):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            takes = [m for m in moves if b.is_capture(m)]
            b.push(rng.choice(takes) if takes and rng.random() < 0.5 else rng.choice(moves))
            if ply % every == 2:
                out.append(b.fen())
    return out


def lines(b):
    """(the slider, the first unit on its line, every square past it up to and with the next unit), for every slider and line."""
    units = b.piece_map()
    for a, p in units.items():
        for df, dr in STEPS.get(p.piece_type, ()):
            f, r, mid = chess.square_file(a) + df, chess.square_rank(a) + dr, None
            while 0 <= f <= 7 and 0 <= r <= 7:
                t = chess.square(f, r)
                if mid is not None:
                    yield a, mid, t, (df, dr)
                if t in units:
                    if mid is not None:
                        break
                    mid = t
                f, r = f + df, r + dr


def rank(s, side):
    return chess.square_rank(s) + 1 if side else 8 - chess.square_rank(s)


def oracle(b, ties):
    units, out = b.piece_map(), {n: set() for n in K.PARTS["lines and guards"] + K.PARTS["structures"]}
    side = lambda s: SIDE[units[s].color]
    axis = {(0, 1): "vertical", (0, -1): "vertical", (1, 0): "horizontal", (-1, 0): "horizontal", (1, 1): "rising", (-1, -1): "rising", (1, -1): "falling", (-1, 1): "falling"}
    for a, m, t, d in lines(b):
        out["through"].add((side(a), *sq(a), *sq(m), *sq(t)))
        if t not in units:
            continue
        if units[m].color != units[a].color and units[t].color == units[m].color and VAL[units[m].piece_type] > VAL[units[t].piece_type]:
            out["skewer"].add((side(m), *sq(m), *sq(t), *sq(a)))
        if units[m].color == units[a].color and units[t].color != units[a].color:
            out["discovery"].add((side(a), *sq(m), *sq(a), *sq(t)))
            if units[t].piece_type == chess.KING:
                out["discovery_check"].add((side(a), *sq(m), *sq(a)))
    for a, p in units.items():
        for df, dr in STEPS.get(p.piece_type, ()):
            if (df, dr) not in ((0, 1), (1, 0), (1, 1), (1, -1)):
                continue
            f, r = chess.square_file(a) + df, chess.square_rank(a) + dr
            while 0 <= f <= 7 and 0 <= r <= 7:
                t = chess.square(f, r)
                if t in units:
                    if units[t].color == p.color and (df, dr) in STEPS.get(units[t].piece_type, ()):
                        out["battery"].add((side(a), *sq(a), *sq(t), axis[(df, dr)]))
                    break
                f, r = f + df, r + dr
    for c in (chess.WHITE, chess.BLACK):
        k = b.king(c)
        if len(b.attackers(not c, k)) >= 2:
            out["double_check"].add((SIDE[c],))
        if all(b.color_at(t) == c for t in chess.SquareSet(chess.BB_KING_ATTACKS[k])):
            out["smothered"].add((SIDE[c],))
    for q, p in units.items():
        if p.piece_type not in OFFICERS:
            continue
        havens = [t for t in b.attacks(q) if b.color_at(t) != p.color and b.piece_type_at(t) != chess.KING and not b.attackers(not p.color, t)]
        out["haven"] |= {(side(q), *sq(q), *sq(t)) for t in havens}
        if not havens:
            out["shut_in"].add((side(q), *sq(q)))
            hanging = b.attackers(not p.color, q) and not b.attackers(p.color, q)
            lesser = any(b.piece_type_at(a) != chess.KING and VAL[b.piece_type_at(a)] < VAL[p.piece_type] for a in b.attackers(not p.color, q))
            if hanging or lesser:
                out["trapped"].add((side(q), *sq(q)))
    # the three words that stand on the ties: the same sentences, the ties' rows taken as given
    for row in ties["bears"]:
        s, x, t = row[0], chess.parse_square(row[1] + row[2]), chess.parse_square(row[3] + row[4])
        if t in units and SIDE[units[t].color] != s and (units[t].piece_type == chess.KING or VAL[units[t].piece_type] > VAL[units[x].piece_type]
                                                         or (SIDE[units[t].color], *sq(t)) in ties["en_prise"]):
            out["target"].add(row)
    seen = {}
    for row in out["target"]:
        seen.setdefault(row[:3], set()).add(row[3:])
    out["double_attack"] = {k for k, v in seen.items() if len(v) >= 2}
    borne = {(r[0], r[3], r[4]) for r in ties["bears"]}
    out["guard_hit"] = {r for r in ties["sole_cover"] if (("black" if r[0] == "white" else "white"), r[1], r[2]) in borne}
    # the structures
    for c in (chess.WHITE, chess.BLACK):
        s, own, theirs = SIDE[c], b.pieces(chess.PAWN, c), b.pieces(chess.PAWN, not c)
        files, their_files = {chess.square_file(p) for p in own}, {chess.square_file(p) for p in theirs}
        on = lambda f, n, who=None, c=c: any(chess.square_file(p) == f and rank(p, c if who is None else who) == n for p in (own if who is None else theirs))
        guards = lambda p, c=c: any(t in own for t in chess.SquareSet(chess.BB_PAWN_ATTACKS[c][p]))
        guarded = lambda p, c=c: any(b.piece_type_at(a) == chess.PAWN for a in b.attackers(c, p))
        for p in own:
            f, r = chess.square_file(p), chess.square_rank(p)
            if f < 7 and chess.square(f + 1, r) in own:
                out["phalanx"].add((s, chess.FILE_NAMES[f], chess.FILE_NAMES[f + 1], str(r + 1)))
                if f - 1 not in files and f + 2 not in files and f not in their_files and f + 1 not in their_files:
                    out["hanging_pawns"].add((s, chess.FILE_NAMES[f], chess.FILE_NAMES[f + 1], str(r + 1)))
            if guards(p) and not guarded(p):
                out["chain_base"].add((s, *sq(p)))
            if guarded(p) and not guards(p):
                out["chain_head"].add((s, *sq(p)))
            ahead = [t for t in theirs if abs(chess.square_file(t) - f) <= 1 and rank(t, c) > rank(p, c)]
            if not ahead and b.color_at(p + (8 if c else -8)) == (not c):
                out["blockaded"].add((s, *sq(p)))
        if on(2, 4) and on(4, 4) and 3 not in files and 2 not in their_files:
            out["maroczy_bind"].add((s,))
        if on(3, 4) and on(5, 4) and on(4, 3):
            out["stonewall"].add((s,))
        if on(3, 4) and 4 in files and 2 not in files and on(3, 4, not c) and on(2, 3, not c) and 4 not in their_files:
            out["carlsbad"].add((s,))
        if all(on(f, 3) for f in (0, 1, 3, 4)) and 2 not in files:
            out["hedgehog"].add((s,))
    return out


def test_every_word_of_lines_guards_and_structures_equals_its_sentence():
    names = K.PARTS["lines and guards"] + K.PARTS["structures"]
    seen = {n: 0 for n in names}
    for fen in positions():
        got = K.rows(fen, names + ("bears", "en_prise", "sole_cover"))
        want = oracle(chess.Board(fen), got)
        for n in names:
            assert got[n] == want[n], (n, fen, sorted(got[n] ^ want[n])[:6])
            seen[n] += len(got[n])
    assert all(seen.values()), {n: v for n, v in seen.items() if not v}
    for n, (fen, row) in NAMED.items():
        assert row in K.rows(fen, (n,))[n], (n, fen)
    # the Maroczy bind is the side with the pawns on c4 and e4 only, and a pawn back on the d file ends it
    assert K.rows(chess.STARTING_FEN, ("maroczy_bind", "stonewall", "carlsbad", "hedgehog", "double_check")) == {n: set() for n in ("maroczy_bind", "stonewall", "carlsbad", "hedgehog", "double_check")}


def test_every_concept_is_rule_text_and_equals_its_python_rule_where_endings_are_reached():
    from catspace.incubator.analyst.experiments.explain import vocabulary as V
    from catspace.incubator.analyst.experiments.macro_states import concepts as C
    by = {c.key: c for c in C.CONCEPTS}
    assert set(V.CONCEPT_RULES) == set(by), "no concept is a Python rule only"
    relations = {r for r, _ in V.CONCEPT_RULES.values()}
    assert set(K.PARTS["concepts"]) - {"king_ring"} <= relations
    seen = {k: 0 for k in by}
    bad_bishop = "6k1/8/8/3p1p2/3P1P2/8/8/2B3K1 w - - 0 1"   # the bishop on c1 and its pawns on d4 and f4, each with a pawn ahead
    assert V.numbers(bad_bishop)[("bad_bishop", True)] == 1
    for fen in positions(n_games=16, seed=8, plies=260, every=6) + [bad_bishop]:
        b = chess.Board(fen)
        for (key, white), n in V.numbers(fen).items():
            assert n == by[key].rule(b, white), (key, fen, white, n, by[key].rule(b, white))
            seen[key] += n != 0
    assert all(seen.values()), [k for k, v in seen.items() if not v]


def test_a_motif_of_a_move_is_the_difference_of_the_rows():
    names = ("skewer", "discovery_check", "double_check")
    begun, ended = K.made("4r1k1/8/8/4q3/8/8/8/R5K1 w - - 0 1", "a1e1", names)
    assert begun == {"skewer": {("black", "e", "5", "e", "8", "e", "1")}} and ended == {}
    # the knight leaves the line with check: the discovery that stood is played, and the king is in a double check
    begun, ended = K.made("4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1", "e4f6", names)
    assert begun == {"double_check": {("black",)}} and ended == {"discovery_check": {("white", "e", "4", "e", "1")}}


def test_the_advice_reads_and_asks_only_for_words_that_exist():
    text = (paths.REPO_ROOT / K.ADVICE_FILE).read_text()
    sayings = re.search(r"\(sort advice ([^)]*)\)", text).group(1).split()
    got = K.rows(chess.STARTING_FEN, ("seeks", "advised"), advice=True)
    assert sorted(r[0] for r in got["seeks"]) == sorted(sayings), "one row of what it asks for a saying"
    known = set(re.findall(r"\(signature (\w+)[ )]", K.text()))
    assert {r[3] for r in got["seeks"]} <= known, sorted({r[3] for r in got["seeks"]} - known)
    assert all(re.search(rf"\(<= \(advised \?s {s}\)", text) for s in sayings), "a rule of when it speaks for every saying"
    start = K.advice(chess.STARTING_FEN)
    assert ("white", "develop", "fewer", "own", "undeveloped") in start and ("black", "castle", "more", "own", "has_castled") in start
    assert not any(a == "king_to_the_centre" for _, a, *_ in start)
    late = K.advice("8/5k2/8/8/2PP4/8/8/4K3 w - - 0 1")
    assert ("white", "king_to_the_centre", "nearer", "own", "king_centre") in late and ("white", "take_the_opposition", "more", "own", "holds_opposition") in late
    assert ("white", "minority_attack", "advance", "own", "queen_half_pawn") in K.advice(NAMED["carlsbad"][0])
    assert ("white", "keep_the_bind", "hold", "own", "maroczy_bind") in K.advice(NAMED["maroczy_bind"][0])


def test_the_index_is_the_one_the_program_makes():
    assert (paths.REPO_ROOT / K.INDEX_FILE).read_text() == K.index(), "run: python -m catspace.incubator.analyst.experiments.explain.knowledge index"
    for part in K.PARTS.values():
        for n in part:
            assert K.meaning("rules/derived/chess_knowledge.gdl", n) != "a helper", n
