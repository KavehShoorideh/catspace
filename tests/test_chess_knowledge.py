"""The chess knowledge written as rule text (SYSTEM_SPEC 9, 'DERIVED FACTS', (58); stage AU): `rules/derived/chess_knowledge.gdl` and
`rules/derived/chess_advice.gdl` through their door `catspace/incubator/analyst/experiments/explain/knowledge.py`.

Stage AV, (59): the count, the squeeze, the endings and the further shapes (PART 4 to PART 7) each equal a python-chess reading of their sentence, and
zugzwang one move deep is read off the moves. What it is: every word of the parts LINES AND GUARDS and STRUCTURES equals an independent python-chess oracle of the sentence the file gives it, on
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


NAMED_AV = {
    "trebuchet": ("8/8/8/2Kp4/3Pk3/8/8/8 w - - 0 1", ("d", "4")),
    "lucena": ("1K6/1P1k4/8/8/8/8/r7/2R5 w - - 0 1", ("white",)),
    "philidor": ("8/8/8/4k3/4p3/R7/7r/4K3 w - - 0 1", ("white",)),
    "squeezed": ("7k/5K2/p5P1/8/1P6/8/8/8 b - - 0 1", ("black",)),
    "heavy_tripled": ("6k1/8/8/8/3R4/3R4/3Q4/6K1 w - - 0 1", ("white", "d")),
    "desperado": ("N7/1kp5/8/8/8/8/8/K7 w - - 0 1", ("white", "a", "8", "c", "7")),
    "opposite_bishop_ending": ("6k1/5b2/8/8/8/2B5/8/6K1 w - - 0 1", ()),
    "exchange_up": ("6k1/5b2/8/8/8/8/8/R5K1 w - - 0 1", ("white",)),
    "two_rooks_seventh": ("6k1/RR6/8/8/8/8/8/6K1 w - - 0 1", ("white",)),
    "knight_over_bishop": ("6k1/4n3/8/3p1p2/3P1P2/8/8/2B3K1 w - - 0 1", ("black",)),
    "king_on_key": ("4k3/8/8/3K4/8/3P4/8/8 w - - 0 1", ("white", "d", "3")),
    "queen_ending": ("6k1/8/8/8/8/8/8/Q5K1 w - - 0 1", ()),
    "distant_opposition": ("4k3/8/8/8/4K3/8/8/8 w - - 0 1", ()),
    "material_lead": ("6k1/8/8/8/8/8/8/Q5K1 w - - 0 1", ("white", "9")),
}
MEASURES = ("worth", "pawns", "minors", "rooks", "officers", "lag", "threats", "room", "queen_wing", "king_wing")
REUSED_AV = ("target", "undeveloped", "space_square", "bishops_opposite", "isolated_pawn", "backward_pawn", "hole", "rook_seventh", "bad_bishop", "trapped")


def oracle_av(b, got):
    """python-chess readings of the sentences of PART 4 to PART 7; `got` gives the rows of the older words those sentences are written over."""
    w = {n: set() for part in ("counting and material", "the squeeze and the tempo", "endings", "more shapes") for n in K.PARTS[part]}
    cols, flag = (chess.WHITE, chess.BLACK), lambda yes: {()} if yes else set()
    n_of = lambda c, *kinds: sum(len(b.pieces(k, c)) for k in kinds)
    side_rows = lambda name, c: {r for r in got[name] if r[0] == SIDE[c]}
    pawn_files = lambda c: [chess.square_file(s) for s in b.pieces(chess.PAWN, c)]
    num = {}
    for c in cols:
        num["worth", c] = sum(WORTH[chess.piece_name(p.piece_type)] for p in b.piece_map().values() if p.color == c and p.piece_type != chess.KING)
        num["pawns", c], num["minors", c], num["rooks", c] = n_of(c, chess.PAWN), n_of(c, chess.KNIGHT, chess.BISHOP), n_of(c, chess.ROOK)
        num["officers", c], num["lag", c] = n_of(c, *OFFICERS), len(side_rows("undeveloped", c))
        num["threats", c], num["room", c] = len({r[:3] for r in side_rows("target", c)}), len(side_rows("space_square", c))
        num["queen_wing", c], num["king_wing", c] = sum(f < 4 for f in pawn_files(c)), sum(f >= 4 for f in pawn_files(c))
    for s, p in b.piece_map().items():
        c, k = SIDE[p.color], p.piece_type
        vals = {"worth": WORTH.get(chess.piece_name(k)), "pawns": k == chess.PAWN, "minors": k in (chess.KNIGHT, chess.BISHOP), "rooks": k == chess.ROOK,
                "officers": k in OFFICERS, "lag": (c, *sq(s)) in got["undeveloped"], "threats": any(r[:3] == (c, *sq(s)) for r in got["target"]),
                "queen_wing": k == chess.PAWN and chess.square_file(s) < 4, "king_wing": k == chess.PAWN and chess.square_file(s) >= 4}
        w["scores"] |= {(m, c, *sq(s), str(int(v))) for m, v in vals.items() if v}
        if k in OFFICERS:
            w["piece_unit"].add((c, *sq(s)))
    w["scores"] |= {("room", *r, "1") for r in got["space_square"]}
    lead = lambda m, c: num[m, c] - num[m, not c]
    for m in MEASURES:
        w["total"] |= {(m, SIDE[c], str(num[m, c])) for c in cols}
        w["lead_in"] |= {(m, SIDE[c], str(lead(m, c))) for c in cols if lead(m, c) > 0}
        w["level"] |= {(m,)} if not lead(m, True) else set()
    w["material_level"] = flag(not lead("worth", True))
    for c in cols:
        s, o = SIDE[c], not c
        w["material"].add((s, str(num["worth", c])))
        for name, m, who in (("material_lead", "worth", c), ("pawn_lead", "pawns", c), ("officer_lead", "officers", c), ("space_lead", "room", c), ("development_lead", "lag", o)):
            if lead(m, who) > 0:
                w[name].add((s, str(lead(m, who))))
        for name, yes in (("exchange_up", lead("rooks", c) > 0 and lead("minors", o) > 0), ("queen_majority", lead("queen_wing", c) > 0),
                          ("king_majority", lead("king_wing", c) > 0), ("initiative", lead("threats", c) > 0 and not (b.turn == c and b.is_check())),
                          ("lone_king", not num["officers", c] and not num["pawns", c])):
            if yes:
                w[name].add((s,))
    any_of = lambda *kinds: any(n_of(c, *kinds) for c in cols)
    w["pawn_ending"] = flag(not any_of(*OFFICERS))
    w["rook_ending"] = flag(not any_of(chess.QUEEN, chess.BISHOP, chess.KNIGHT) and any_of(chess.ROOK))
    w["minor_ending"] = flag(not any_of(chess.QUEEN, chess.ROOK) and any_of(chess.BISHOP, chess.KNIGHT))
    w["queen_ending"] = flag(not any_of(chess.ROOK, chess.BISHOP, chess.KNIGHT) and any_of(chess.QUEEN))
    w["opposite_bishop_ending"] = flag(bool(got["bishops_opposite"]) and not any_of(chess.QUEEN, chess.ROOK, chess.KNIGHT))
    # the squeeze and the tempo
    mover = SIDE[b.turn]
    for m in b.legal_moves:
        if b.piece_type_at(m.from_square) == chess.KING or not b.is_attacked_by(not b.turn, m.to_square):
            w["safe_move"].add((mover, *sq(m.from_square), *sq(m.to_square)))
    if not b.is_check() and any(b.legal_moves) and not w["safe_move"]:
        w["squeezed"].add((mover,))
    kings = {c: b.king(c) for c in cols}
    kf, kr = {c: chess.square_file(kings[c]) for c in cols}, {c: chess.square_rank(kings[c]) for c in cols}
    for c in cols:
        s, o, d = SIDE[c], not c, (1 if c else -1)
        for p in b.pieces(chess.PAWN, c):
            f, r = chess.square_file(p), chess.square_rank(p)
            ahead_ok = 0 <= r + d <= 7
            if ahead_ok and b.piece_at(chess.square(f, r + d)) is None:
                if not (b.attackers(o, chess.square(f, r + d)) & b.pieces(chess.PAWN, o)):
                    w["spare_move"].add((s, *sq(p)))
                for df in (-1, 1):
                    if 0 <= f + df <= 7 and 0 <= r + 2 * d <= 7 and b.piece_at(chess.square(f + df, r + 2 * d)) == chess.Piece(chess.PAWN, o):
                        w["lever"].add((s, *sq(p), *sq(chess.square(f + df, r + 2 * d))))
            rr = r if c else 7 - r
            if f not in (0, 7):
                for step in ((2,) if rr not in (4, 5) else (1, 2)):
                    for f2 in (f - 1, f, f + 1):
                        if 0 <= r + step * d <= 7:
                            key = chess.square(f2, r + step * d)
                            w["key_square"].add((s, *sq(p), *sq(key)))
                            if kings[c] == key:
                                w["king_on_key"].add((s, *sq(p)))
        for rook in b.pieces(chess.ROOK, o):
            fc = chess.square_file(rook)
            if any(min(kf[c], fp) < fc < max(kf[c], fp) for fp in pawn_files(o)):
                w["cut_off"].add((s, chess.FILE_NAMES[fc]))
    if w["pawn_ending"]:
        for p in b.pieces(chess.PAWN, chess.WHITE):
            f, r = chess.square_file(p), chess.square_rank(p)
            if r < 7 and b.piece_at(chess.square(f, r + 1)) == chess.Piece(chess.PAWN, chess.BLACK) and kr[True] == r + 1 and abs(kf[True] - f) == 1 \
                    and kr[False] == r and abs(kf[False] - f) == 1:
                w["trebuchet"].add(sq(p))
    gap = (kr[True] - kr[False]) if kf[True] == kf[False] else (kf[True] - kf[False]) if kr[True] == kr[False] else 0
    w["distant_opposition"] = flag(abs(gap) in (4, 6))
    for c in cols:
        s, o = SIDE[c], not c
        last = 7 if c else 0
        for p in b.pieces(chess.PAWN, c):
            f, r = chess.square_file(p), chess.square_rank(p)
            if w["rook_ending"] and (r if c else 7 - r) == 6 and f not in (0, 7) and kings[c] == chess.square(f, last) and any(x[0] == SIDE[o] for x in w["cut_off"]):
                w["lucena"].add((s,))
        r3, o_last = (2 if c else 5), (7 if o else 0)
        short = lambda r: r < r3 if o else r > r3          # short of the rank r3, as the other side counts forward
        if w["rook_ending"] and kr[c] == o_last and short(kr[o]) and any(chess.square_rank(x) == r3 for x in b.pieces(chess.ROOK, c)) \
                and any(abs(kf[c] - chess.square_file(p)) <= 1 and short(chess.square_rank(p)) for p in b.pieces(chess.PAWN, o)):
            w["philidor"].add((s,))
        # more shapes
        w["weak_pawn"] |= side_rows("isolated_pawn", c) | side_rows("backward_pawn", c)
        files = {r[1] for r in w["weak_pawn"] if r[0] == s}
        if files & set("abcd") and files & set("efgh"):
            w["two_weaknesses"].add((s,))
        for name, mask in (("dark_weak", chess.BB_DARK_SQUARES), ("light_weak", chess.BB_LIGHT_SQUARES)):
            holes = any(chess.BB_SQUARES[chess.parse_square(r[1] + r[2])] & mask for r in side_rows("hole", c))
            if holes and not (b.pieces(chess.BISHOP, c) & mask) and (b.pieces(chess.BISHOP, o) & mask):
                w[name].add((s,))
        if len({r[1] for r in side_rows("rook_seventh", c)}) >= 2:
            w["two_rooks_seventh"].add((s,))
        for f in range(8):
            on = [b.piece_at(chess.square(f, r)) for r in range(8) if b.piece_at(chess.square(f, r))]
            heavy = [p.color == c and p.piece_type in (chess.ROOK, chess.QUEEN) for p in on]
            if any(all(heavy[i:i + 3]) for i in range(len(heavy) - 2)):
                w["heavy_tripled"].add((s, chess.FILE_NAMES[f]))
        if n_of(c, chess.KNIGHT) and not n_of(c, chess.BISHOP) and side_rows("bad_bishop", o) and not n_of(o, chess.KNIGHT):
            w["knight_over_bishop"].add((s,))
        for row in side_rows("trapped", c):
            for to in b.attacks(chess.parse_square(row[1] + row[2])):
                if b.color_at(to) == o:
                    w["desperado"].add((*row, *sq(to)))
        if any(chess.square_rank(q) != (0 if c else 7) for q in b.pieces(chess.QUEEN, c)) and side_rows("undeveloped", c):
            w["queen_early"].add((s,))
    return w


def test_the_count_the_squeeze_the_endings_and_the_shapes_equal_their_sentences():
    """Stage AV, SYSTEM_SPEC (59): every word of PART 4 to PART 7 equals a python-chess reading of its sentence, on seeded and on named positions."""
    names = tuple(n for part in ("counting and material", "the squeeze and the tempo", "endings", "more shapes") for n in K.PARTS[part])
    seen = {n: 0 for n in names}
    for fen in positions(n_games=14, seed=5, plies=260, every=6) + [fen for fen, _ in NAMED_AV.values()]:
        got = K.rows(fen, names + REUSED_AV)
        want = oracle_av(chess.Board(fen), got)
        for n in names:
            assert got[n] == want[n], (n, fen, sorted(got[n] ^ want[n])[:6])
            seen[n] += len(got[n])
    assert all(seen.values()), {n: v for n, v in seen.items() if not v}
    for n, (fen, row) in NAMED_AV.items():
        assert row in K.rows(fen, (n,))[n], (n, fen)
    assert K.rows(chess.STARTING_FEN, ("material",))["material"] == {("white", "39"), ("black", "39")}


def test_zugzwang_one_move_deep_is_read_off_the_moves():
    fen = NAMED_AV["trebuchet"][0]
    assert K.every_move(fen) >= {"hanging"}, "whoever moves in the trebuchet leaves its pawn to be taken"
    assert K.every_move(fen.replace(" w ", " b ")) >= {"hanging"}
    assert K.every_move(chess.STARTING_FEN) == set()
    late = K.advice(fen)
    assert ("white", "king_to_the_key_square", "more", "own", "king_on_key") in late and ("white", "put_them_in_zugzwang", "more", "theirs", "squeezed") in late
    ahead = K.advice(NAMED_AV["material_lead"][0])
    assert ("white", "trade_pieces_when_ahead", "fewer", "theirs", "piece_unit") in ahead and ("black", "trade_pawns_when_behind", "fewer", "theirs", "pawn_at") in ahead
    assert ("white", "build_the_bridge", "advance", "own", "passed_pawn") in K.advice(NAMED_AV["lucena"][0])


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
