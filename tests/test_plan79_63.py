"""PLAN 79.63 (SYSTEM_SPEC 11 block "Frames and facts are one object", item (v); ledger rows 62, 61): loose, fast tests of the graph network of the fact engine. The numbers are the OBS lines of scripts/facts_nn_print.py; these tests hold the parts to account: the game-free
modules name nothing of the first game, a graph is what the items say, the batch offsets are right, the loss ignores what the record does not hold, a PLANTED target is learned and a SHUFFLED one is not (the loss tested before any number is trusted), and a held-out part chooses the epoch."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from catspace.incubator.analyst.discovery import fact_net as FN

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "catspace" / "incubator" / "analyst" / "discovery"
MODULES = ["fact_net.py", "fact_net_measure.py"]
WORDS = re.compile(r"\b(king\w*|queen|rook|bishop|knight|pawn|castl\w*|promot\w*|en passant|check|mate|stalemate|uci|fen|san|chess\w*|shakmaty)\b", re.I)

KINDS = ["a", "b", "c"]
PLACES = [f"place:{i}" for i in range(12)]
LINES = [f"line:{i}" for i in range(4)]
STATIC = [("place", p) for p in PLACES] + [("line", ln) for ln in LINES]


def vocabs():
    return FN.vocabs_of(STATIC, KINDS)


def position(rng, n_mine: int, n_theirs: int):
    """A synthetic position in the shape of graph_layer2_match.graph_items: units with side, kind and place, and 'bear' / 'move' / 'shut' items."""
    places = list(rng.permutation(PLACES))
    units = {}
    for i in range(n_mine + n_theirs):
        mine = i < n_mine
        units[f"unit:{'x' if mine else 'y'}:{KINDS[i % 3]}:{places[i]}"] = {"mine": mine, "kind": KINDS[i % 3], "edge": False, "goal": False, "place": places[i], "side": "x" if mine else "y"}
    uids = sorted(units)
    items = []
    for u in uids:
        for _ in range(3):
            ty = ["bear", "move", "shut"][int(rng.integers(0, 3))]
            tgt = ("p", PLACES[int(rng.integers(0, 12))]) if rng.random() < 0.6 else ("u", uids[int(rng.integers(0, len(uids)))])
            items.append((ty, u, tgt, LINES[int(rng.integers(0, 4))], PLACES[int(rng.integers(0, 12))] if ty == "shut" else None))
    return items, units


def test_the_game_free_modules_name_nothing_of_the_first_game():
    for m in MODULES:
        text = (DISC / m).read_text()
        assert not WORDS.findall(text), (m, WORDS.findall(text)[:5])
        assert not re.findall(r"[\"'][a-h][1-8][\"']", text), m


def test_a_graph_is_what_the_items_say():
    rng = np.random.default_rng(0)
    items, units = position(rng, 3, 2)
    v = vocabs()
    g = FN.graph_arrays(items, units, v, claims=[(1, [sorted(units)[0], sorted(units)[1], "no such unit"])])
    assert len(g["rel"]) == 2 * len(units) + len(items)                      # a unit row and an on row for each unit, a row for each item
    assert len(g["e0"]) == len(g["rel"]) and len(g["e1"]) == len(g["rel"]) - len(units)     # every row has an actor; the unit rows have no second argument
    assert g["tok"].max() < len(v["term"]) and (g["tok"] > 0).all()           # every term has a token that is not UNK
    assert list(g["cstand"]) == [1] and g["cbind"].tolist() == [[0, 0], [0, 1]]   # the claim binds the unit rows of the units that exist; the others are dropped
    mine = [t for t in g["tok"][:len(units)] if t in (v["term"].id("mine:a"), v["term"].id("mine:b"), v["term"].id("mine:c"))]
    assert len(mine) == 3


def test_the_batch_offsets_are_right_and_the_claims_are_left_out_when_not_asked():
    rng = np.random.default_rng(1)
    v = vocabs()
    gs = [FN.graph_arrays(*position(rng, 2 + i % 2, 2), v, claims=[(0, [])]) for i in range(5)]
    P = FN.pack(gs)
    b = P.batch(np.array([3, 1, 4]), None, claims=True)
    assert b.n == 3 and len(b.tok) == sum(len(gs[i]["tok"]) for i in (3, 1, 4)) and len(b.rel) == sum(len(gs[i]["rel"]) for i in (3, 1, 4))
    assert b.edges[0][0].max() < len(b.rel) and b.edges[0][1].max() < len(b.tok)
    assert (b.batch_f == np.repeat([0, 1, 2], [len(gs[i]["rel"]) for i in (3, 1, 4)])).all()
    assert len(b.cstand) == 3 and list(b.batch_c) == [0, 1, 2]
    assert len(P.batch(np.array([0, 1]), None, claims=False).cstand) == 0


def test_the_loss_ignores_what_the_record_does_not_hold():
    B, H, T = 4, 4, 5
    Y = torch.zeros(B, H, T)
    V = torch.ones(B, H)
    R = torch.zeros(B, dtype=torch.long)
    z = torch.zeros(B, H * T + 3)
    base = FN.loss_of(z, Y, V, R)
    V2 = V.clone()
    V2[:, 1:] = 0
    z2 = z.clone()
    for h in range(1, H):
        z2[:, h * T:h * T + T - 1] = 30.0                                  # wildly wrong outputs where the later position is not in the record (END, the last column, is valid everywhere and is left alone)
    assert abs(float(FN.loss_of(z2, Y, V2, R)) - float(FN.loss_of(z, Y, V2, R))) < 1e-5
    assert float(base) > 0


def _fit(P, tg, vocabs_, labels, epochs=12):
    n = P.n
    fit_idx, held_idx = np.arange(0, int(n * 0.7)), np.arange(int(n * 0.7), n)
    tgl = FN.Targets(labels, tg.V, tg.R)
    net, hist, best = FN.train(P, tgl, fit_idx, held_idx, vocabs_, epochs=epochs, lr=3e-3, batch_size=32, device=torch.device("cpu"), say=lambda *_: None, dim=16, layers=2)
    return net, hist, best, tgl, held_idx


def test_a_planted_target_is_learned_and_a_shuffled_one_is_not():
    rng = np.random.default_rng(2)
    v = vocabs()
    n = 300
    mine = rng.integers(1, 6, n)
    gs = [FN.graph_arrays(*position(rng, int(m), 3), v) for m in mine]
    P = FN.pack(gs)
    T = 2
    planted = np.zeros((n, 4, T), np.uint8)
    planted[:, :, 0] = (mine >= 4)[:, None]                                # a fact that holds when the side has at least four units: the graph shows it
    planted[:, :, 1] = rng.random((n, 4)) < 0.5                            # noise (END's column is the last one: it is noise here)
    tg = FN.Targets(planted, np.ones((n, 4), np.uint8), (mine % 3).astype(np.int64))
    net, hist, best, tgl, held = _fit(P, tg, v, planted)
    base = planted[:int(n * 0.7), :, 0].mean()
    p = FN.predict(net, P, held, None, False, T, torch.device("cpu"))[0][:, :, 0]
    held_loss = float(-(planted[held, :, 0] * np.log(np.clip(p, 1e-4, 1)) + (1 - planted[held, :, 0]) * np.log(np.clip(1 - p, 1e-4, 1))).mean())
    base_loss = float(-(planted[held, :, 0] * np.log(base) + (1 - planted[held, :, 0]) * np.log(1 - base)).mean())
    assert held_loss < 0.6 * base_loss, (held_loss, base_loss)             # planted: learned
    shuffled = planted.copy()
    shuffled[:, :, 0] = shuffled[rng.permutation(n), :, 0]
    net2, hist2, best2, _t, held2 = _fit(P, tg, v, shuffled)
    p2 = FN.predict(net2, P, held2, None, False, T, torch.device("cpu"))[0][:, :, 0]
    base2 = shuffled[:int(n * 0.7), :, 0].mean()
    y2 = shuffled[held2, :, 0]
    held2_loss = float(-(y2 * np.log(np.clip(p2, 1e-4, 1)) + (1 - y2) * np.log(np.clip(1 - p2, 1e-4, 1))).mean())
    base2_loss = float(-(y2 * np.log(base2) + (1 - y2) * np.log(1 - base2)).mean())
    assert held2_loss > base2_loss - 0.03, (held2_loss, base2_loss)        # shuffled: no gain on the held-out part
    assert hist[best - 1]["held"] == min(h["held"] for h in hist)          # the held-out part chose the epoch
