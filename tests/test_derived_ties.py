"""The derived facts of rules/derived/chess_ties.gdl (SYSTEM_SPEC 9, "DERIVED FACTS"; ANALYST_PLAN step S1): every relation equals an independent
python-chess oracle of its stated definition on seeded random positions and on the two positions the piece was asked for; the tie to the king is the
absolute pin; the worths are the given ones. In the manner of tests/test_plan78_21_concepts.py."""
import json
import random

import chess
import pytest

from catspace.incubator.analyst.experiments.explain import derived as D
from catspace.io import paths

SIDE = {chess.WHITE: "white", chess.BLACK: "black"}
WORTH = json.loads((paths.REPO_ROOT / "rules" / "given" / "chess" / "worth.json").read_text())["heads"]["odds_effect"]["kind_values"]
VAL = {chess.KING: 10 ** 6, **{getattr(chess, k.upper()): v for k, v in WORTH.items()}}
AS_PLAYED = "r5k1/2p2pp1/3p1n2/2p4p/1p2PP2/3Q2P1/r1PR3P/6K1 b - - 0 1"
SWITCHED = "r5k1/2p2pp1/3p1n2/2p4p/1p2PP2/3R2P1/r1PQ3P/6K1 b - - 0 1"


def sq(s):
    return chess.FILE_NAMES[chess.square_file(s)], str(chess.square_rank(s) + 1)


def positions(n_games=30, seed=11):
    rng, out = random.Random(seed), [AS_PLAYED, SWITCHED, "4k3/4r3/8/8/8/8/4B3/4K3 w - - 0 1", "6k1/8/8/8/8/2n1b3/3R4/3QK3 b - - 0 1"]
    for _ in range(n_games):
        b = chess.Board()
        for ply in range(160):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
            if ply % 4 == 1:
                out.append(b.fen())
    return out


def axis(a, c):
    df, dr = chess.square_file(c) - chess.square_file(a), chess.square_rank(c) - chess.square_rank(a)
    return "vertical" if df == 0 else "horizontal" if dr == 0 else "rising" if df * dr > 0 else "falling"


def slides(kind, a, c):
    straight = chess.square_file(a) == chess.square_file(c) or chess.square_rank(a) == chess.square_rank(c)
    return kind == chess.QUEEN or (kind == chess.ROOK and straight) or (kind == chess.BISHOP and not straight)


def oracle(b):
    units = b.piece_map()
    ties = []                                                     # (X, B, A): X lifted, A bears on B; B at stake
    for a, pa in units.items():
        if pa.piece_type not in (chess.QUEEN, chess.ROOK, chess.BISHOP):
            continue
        for bsq, pb in units.items():
            if pb.color == pa.color or not chess.ray(a, bsq) or not slides(pa.piece_type, a, bsq):
                continue
            between = [s for s in chess.SquareSet(chess.between(a, bsq)) if s in units]
            if len(between) != 1 or units[between[0]].color != pb.color or units[between[0]].piece_type == chess.KING:
                continue
            x = between[0]
            if VAL[pb.piece_type] > VAL[pa.piece_type] or not (set(b.attackers(pb.color, bsq)) - {x}):
                ties.append((x, bsq, a))
    off = {(x, t) for x, bsq, a in ties for t in b.attacks(x) if t not in chess.SquareSet(chess.ray(a, bsq))}
    bears = {(x, t) for x in units for t in b.attacks(x) if (x, t) not in off}
    backed = {(units[x].color, t) for x, t in bears}
    out = {r: set() for r in D.RELATIONS}
    out["tie"] = {(SIDE[units[x].color], *sq(x), *sq(bsq), *sq(a), axis(a, bsq)) for x, bsq, a in ties}
    out["tied_off"] = {(SIDE[units[x].color], *sq(x), *sq(t)) for x, t in off}
    for t in chess.SQUARES:
        for c in (chess.WHITE, chess.BLACK):
            if b.attackers(c, t) and (c, t) not in backed:
                out["false_cover"].add((SIDE[c], *sq(t)))
    sole = set()
    for t, p in units.items():
        if p.piece_type == chess.KING:
            continue
        if (not p.color, t) in backed and (p.color, t) not in backed:
            out["en_prise"].add((SIDE[p.color], *sq(t)))
        mine = [x for x, tt in bears if tt == t and units[x].color == p.color]
        if (not p.color, t) in backed and len(mine) == 1:
            sole.add((mine[0], t))
    out["sole_cover"] = {(SIDE[units[x].color], *sq(x), *sq(t)) for x, t in sole}
    out["two_duties"] = {(SIDE[units[x].color], *sq(x)) for x in {x for x, _ in sole} if sum(1 for y, _ in sole if y == x) >= 2}
    return out


POS = positions()
GOT = {fen: (D.rows(fen), oracle(chess.Board(fen))) for fen in POS}


@pytest.mark.parametrize("relation", D.RELATIONS)
def test_each_derived_relation_equals_its_definition_asked_of_python_chess(relation):
    seen = 0
    for fen, (rows, want) in GOT.items():
        assert rows[relation] == want[relation], (relation, fen, sorted(rows[relation] ^ want[relation])[:6])
        seen += len(want[relation])
    print(f"OBS derived ties: `{relation}` equal on {len(POS)} positions, {seen} facts in all")
    assert seen > 0, relation


def test_the_tie_to_the_king_is_the_absolute_pin_and_the_chain_of_the_position_it_was_asked_for():
    for fen in POS:
        b = chess.Board(fen)
        king_ties = {(r[0], r[1], r[2]) for r in GOT[fen][0]["tie"] if b.piece_at(chess.parse_square(r[3] + r[4])).piece_type == chess.KING}
        pinned = {(SIDE[p.color], *sq(s)) for s, p in b.piece_map().items() if p.piece_type != chess.KING and b.is_pinned(p.color, s)}
        assert king_ties == pinned, fen
    got = D.rows(SWITCHED)
    assert ("white", "c", "2", "d", "2", "a", "2", "horizontal") in got["tie"]          # the pawn is tied to the queen by the rook
    assert ("white", "c", "2", "b", "3") in got["tied_off"]                               # so it cannot take on b3
    assert ("white", "e", "4") in got["en_prise"] and not D.rows(AS_PLAYED)["tie"]        # and with the queen in front there is no tie


def test_outweighs_is_the_given_worths_and_the_royal_kind():
    t = D.outweighs_text()
    assert "(outweighs queen rook)" in t and "(outweighs king queen)" in t and "(outweighs bishop knight)" not in t and "(outweighs pawn" not in t


def test_a_unit_tied_off_a_square_is_left_out_of_the_race_by_the_kind_bears_and_counted_by_geometry():
    from catspace.incubator.analyst.experiments.explain import limits as L
    from catspace.incubator.analyst.experiments.explain import pawn_race as P
    b, kept = chess.Board(SWITCHED), L.RACE_BEARING
    try:
        L.RACE_BEARING = "geometry"
        assert P.arrivals(b, chess.WHITE, chess.D3, 0) == [(0, chess.PAWN), (0, chess.QUEEN)]      # the pawn on c2 and the queen guard the rook
        L.RACE_BEARING = "bears"
        assert P.arrivals(b, chess.WHITE, chess.D3, 0) == [(0, chess.QUEEN)]                       # the pawn is tied to the queen: it does not
        assert P.arrivals(chess.Board(AS_PLAYED), chess.WHITE, chess.D3, 0) == [(0, chess.PAWN), (0, chess.ROOK)]   # no tie, nothing left out
    finally:
        L.RACE_BEARING = kept
    assert kept in L.RACE_BEARING_KINDS
