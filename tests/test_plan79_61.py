"""PLAN 79.61 (SYSTEM_SPEC 11 last block; ledger row 61): loose, fast tests of the fact engine's measurement. The numbers themselves are the OBS lines of scripts/facts_engine_print.py; these tests hold the small parts to account: the game-free
modules name nothing of the first game, the split is by game and stable, the counted predictors are what a hand count gives, the sparse fit finds a planted fact, the indexing of later facts is right, and the exact predictor's counting."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from catspace.incubator.analyst.discovery import fact_engine as FE
from catspace.incubator.analyst.discovery import fact_engine_predict as FP

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "catspace" / "incubator" / "analyst" / "discovery"
MODULES = ["fact_engine.py", "fact_engine_measure.py", "fact_engine_predict.py", "fact_engine_misses.py"]
WORDS = re.compile(r"\b(king\w*|queen|rook|bishop|knight|pawn|castl\w*|promot\w*|en passant|check|mate|stalemate|uci|fen|san|chess\w*|shakmaty)\b", re.I)
SQUARE = re.compile(r"[\"'][a-h][1-8][\"']|\b[a-h][1-8]\b(?=[^\n]*#)")


def test_the_game_free_modules_name_nothing_of_the_first_game():
    for m in MODULES:
        text = (DISC / m).read_text()
        assert not WORDS.findall(text), (m, WORDS.findall(text)[:5])
        assert not re.findall(r"[\"'][a-h][1-8][\"']", text), m


def test_the_split_is_by_game_and_stable():
    parts = [FE.part_of(i) for i in range(400)]
    assert parts == [FE.part_of(i) for i in range(400)]
    assert 120 < parts.count("find") < 280
    games = [{"ord": i, "moves": ["a"] * 30, "y": i % 3} for i in range(50)]
    a, b = FE.pick_games(games, 20), FE.pick_games(list(reversed(games)), 20)
    assert [g["ord"] for g in a] == [g["ord"] for g in b]
    assert all(g["part"] == FE.part_of(g["ord"]) for g in a)


def test_the_counted_chances_are_the_hand_counts():
    X = np.array([[1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [0, 0]], np.uint8)
    Y = np.array([[1], [1], [0], [0], [1], [0]], np.uint8)
    valid = np.ones(6, bool)
    p1, p0, loss = FE.chance_tables(X, Y, valid)
    assert abs(p1[0, 0] - (3 + FE.PRIOR) / (3 + 2 * FE.PRIOR)) < 1e-6          # the first fact is on in rows 0, 1, 4: all three have the target
    assert abs(p0[0, 0] - (0 + FE.PRIOR) / (3 + 2 * FE.PRIOR)) < 1e-6
    assert loss[0, 0] < loss[1, 0]
    assert abs(FE.base_chance(Y, valid)[0] - (3 + FE.PRIOR) / (6 + 2 * FE.PRIOR)) < 1e-9
    c1, c0 = FE.copy_chance(X[:, :1], Y, valid)
    assert abs(c1[0] - p1[0, 0]) < 1e-6 and abs(c0[0] - p0[0, 0]) < 1e-6


def test_the_bootstrap_band_holds_the_mean_and_is_by_games():
    rng = np.random.default_rng(0)
    G = 40
    D = rng.normal(0.1, 0.05, (G, 3))
    N = np.full(G, 10.0)
    m, lo, hi = FE.boot_means(D, N, draws=300)
    assert np.all(lo < m) and np.all(m < hi) and np.all(lo > 0)
    pm, plo, phi = FE.boot_pooled(D, N, draws=300)
    assert abs(pm - m.mean()) < 1e-12 and plo < pm < phi


def test_dedupe_drops_constant_and_repeated_columns():
    X = np.array([[1, 1, 0, 1, 0], [0, 0, 0, 1, 1], [1, 1, 0, 1, 0], [0, 0, 0, 1, 1]], np.uint8)
    assert list(FP.dedupe(X)) == [0, 4] or list(FP.dedupe(X)) == [0, 4][:2]
    assert list(FP.dedupe(X)) == [0, 4]


def test_the_sparse_fit_finds_a_planted_fact_and_ignores_noise():
    rng = np.random.default_rng(1)
    n, F = 1500, 12
    X = (rng.random((n, F)) < 0.4).astype(np.uint8)
    p = 1 / (1 + np.exp(-(3.0 * X[:, 2] - 1.5)))
    Y = (rng.random(n) < p).astype(np.uint8)[:, None]
    gid = rng.integers(0, 60, n)
    fit = FE.fit_sparse(X, Y, gid)
    w = fit.W[:F, 0]
    assert abs(w[2]) > 1.0 and np.abs(np.delete(w, 2)).max() < 0.5 * abs(w[2])
    pr = FE.predict(fit, X)[:, 0]
    assert 0.68 < pr[X[:, 2] == 1].mean() < 0.9 and pr[X[:, 2] == 0].mean() < 0.4


def test_the_result_fit_separates_a_planted_class():
    rng = np.random.default_rng(2)
    n = 900
    X = rng.normal(size=(n, 3)).astype(np.float32)
    y = np.where(X[:, 0] > 0.5, 0, np.where(X[:, 0] < -0.5, 2, 1)).astype(np.int64)
    fit = FE.fit_result(X, y, rng.integers(0, 40, n), np.array([0, 1, 1]))
    p = FE.predict_result(fit, X)
    assert (p.argmax(1) == y).mean() > 0.75 and abs(p.sum(1) - 1).max() < 1e-5
    assert fit.info["pattern_nonzero"] <= 1


def _toy_table() -> FE.Table:
    from scipy import sparse
    # one game of 12 plies, MIN_PLY 8: rows for plies 8..12 (five rows), one pattern
    n = 12
    US = sparse.csr_matrix(np.array([[1], [0], [1], [1], [0]], np.uint8))
    TH = sparse.csr_matrix(np.array([[0], [1], [1], [0], [0]], np.uint8))
    units = np.array([32, 32, 32, 32, 32, 32, 32, 32, 31, 31, 31, 30, 30])
    matw = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2])
    opn = np.ones(13, bool)
    return FE.Table([{"key": 1, "id": "x", "size": 1, "level": 0, "support": 1, "bytes": b""}], [{"ord": 0, "n": n, "y": 0, "part": "find"}], np.array([0]), np.array([0]), US, TH, units, matw, opn)


def test_later_facts_flip_sides_with_the_parity_of_the_horizon_and_copy_is_the_same_fact_now():
    tab = _toy_table()
    anc = tab.anchors(1)
    assert list(anc.ply) == [8, 9, 10, 11]
    l1 = FE.later(tab, anc, 1)
    # S at ply 8 is the first mover; at ply 9 the side to move is the other, so S's fact at 9 is the `other` count there
    assert l1.Y[0, 0] == TH_at(tab, 9) and l1.Y[0, 1] == US_at(tab, 9)
    l2 = FE.later(tab, anc, 2)
    assert l2.Y[0, 0] == US_at(tab, 10) and l2.Y[0, 1] == TH_at(tab, 10)
    assert l1.C[0, 0] == US_at(tab, 8)
    assert list(l1.valid) == [True, True, True, True]
    assert list(FE.later(tab, anc, 2).valid) == [True, True, True, False]
    assert list(l1.end) == [0, 0, 0, 0] or l1.end[3] == 1
    assert l1.Y[0, 2] == 0 and l1.Y[2, 2] == 1                               # the number of units falls from ply 10 to 11, not from 8 to 9


def US_at(tab, ply):
    return int(tab.US[ply - FE.MIN_PLY, 0])


def TH_at(tab, ply):
    return int(tab.TH[ply - FE.MIN_PLY, 0])


def test_the_exact_predictor_counts_predicted_standing_and_wrong():
    now = ({("u:a",), ("u:b",)}, {("u:c",)})
    later = ({("u:a",)}, {("u:c",)})
    kept = {"a", "c"}
    c = FE.stand_counts(now, later, 2, kept, [0], strip=lambda u: u.split(":", 1)[1])
    assert (c["instances"], c["predicted"], c["stood"], c["both"], c["wrong"]) == (3, 2, 2, 2, 0)
    c = FE.stand_counts(now, ({("u:a",)}, set()), 2, kept, [0], strip=lambda u: u.split(":", 1)[1])
    assert c["wrong"] == 1 and c["wrong_tuples"] == [(1, ("u:c",))]
    c = FE.stand_counts(now, later, 1, kept, [0], strip=lambda u: u.split(":", 1)[1])        # after one tempo the sides swap: the side to move's instance must be found for the other side
    assert c["both"] == 0


def test_the_rust_side_of_part_a_is_a_test_file_only():
    f = ROOT / "rust" / "engine" / "game" / "tests" / "fact_stand.rs"
    text = f.read_text()
    assert "#[ignore" in text and "fn stand()" in text and "make_supported" in text


def test_depths_one_and_two_on_the_engine_are_consistent():
    """Depth 1: a fact that holds after every allowed move holds after some; the number of anchors and columns is right. Depth 2: a fact reached (after every reply) at depth 2 needs a move: an anchor with no allowed move has none."""
    from catspace.incubator.analyst.discovery import graph_layer1 as GL
    from catspace.incubator.analyst.discovery import graph_layer2_measure as G2M
    from catspace.incubator.analyst.discovery import symbols as SY
    model = GL.model("chess", "chess")
    goal = G2M.goal_kind_of("chess")
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]
    keys = SY.mine(model, [(None, moves)], [[2, 3, 4, 5, 6]], goal, 2, (1,), (0, 1), 1)[:8]
    ctr = SY.Counter(model, [k["key"] for k in keys], goal, 1, (0, 1), 1)
    K = len(keys)
    anchors = [moves[:4], moves[:6]]
    d1 = FE.depth1(ctr, "chess", anchors, 1)
    assert d1.shape == (2, 4 * K)
    assert np.all(d1[:, :K] >= d1[:, K:2 * K]) and np.all(d1[:, 2 * K:3 * K] >= d1[:, 3 * K:])
    d2 = FE.depth2(ctr, "chess", anchors[:1], 1)
    assert d2.shape == (1, K) and set(np.unique(d2)) <= {0, 1}
