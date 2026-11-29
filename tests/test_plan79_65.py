"""PLAN 79.65 (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks"; ledger rows 65, 50, 14): THE GATE. A Python test file: it may name the game.
It (1) regenerates, on request (`python tests/test_plan79_65.py --make-old-fixture`), the fixture of the OLD WORD's answers (`regress.reach_price`, plan 72.1) that the Rust test of arrival reads: it is a fixture file, made once and committed, never read by the engine;
(2) runs the Rust gate of the plan (rust/engine/tactics/tests/need_79_65.rs: the need record, arrival, the need as a goal, the order that never changes an answer, `ask` unchanged at a fixed count of nodes) and the decision crate's gate of the door (rust/engine/decision/tests/need_door_79_65.rs: with no need
given, the decision is what it was; with a need given, the moves on the ways are named and the value is untouched); (3) scans the plan's sources for the rules of naming (no object of a game in a layer crate, in the measure, in the binding files).
Needs `LCP_DATA` in a worktree (the brief). Cargo is run offline."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"
FIXTURE = ENGINE / "tactics" / "tests" / "fixtures" / "reach_old_79_65.jsonl"
GOALS = ENGINE / "tactics" / "tests" / "fixtures" / "goals.fixture"

BANNED = ("fen", "san", "uci", "check", "mate", "promotion", "king", "queen", "rook", "bishop", "knight", "pawn", "castle", "castling", "chess")
LAYER_FILES = [
    ENGINE / "tactics" / "src" / "need.rs", ENGINE / "tactics" / "src" / "arrival.rs", ENGINE / "tactics" / "src" / "needask.rs", ENGINE / "decision" / "src" / "need_door.rs",
    ROOT / "catspace" / "incubator" / "analyst" / "discovery" / "need_79_65_measure.py",
]


def make_old_fixture(n_positions: int = 60) -> int:
    """For the first positions of the goals fixture: up to two units of the side to move (not a king or a pawn) and up to two units of the other side as targets; the old word's answer for each pair at k = 2."""
    import chess
    from catspace.incubator.analyst.discovery import regress as R
    rows = []
    games = 0
    for line in GOALS.read_text().splitlines():
        f = line.split("\t")
        if f[0] == "game":
            games = 1 if f[1] == "chess" else 0
        if f[0] != "pos" or not games:
            continue
        fen = f[2]
        b = chess.Board(fen)
        me = b.turn
        own = [s for s in chess.SQUARES if (p := b.piece_at(s)) and p.color == me and p.piece_type not in (chess.KING, chess.PAWN)][:2]
        foe = [s for s in chess.SQUARES if (p := b.piece_at(s)) and p.color != me][:3]
        for sq in own:
            for t in foe:
                got = R.reach_price(b, sq, t, 2)
                rows.append({"fen": fen, "sq": chess.square_name(sq), "target": chess.square_name(t), "k": 2,
                             "old": None if got is None else {"material": got["material"], "tempi": got["tempi"], "first": got["first"]}})
        if len({r["fen"] for r in rows}) >= n_positions:
            break
    FIXTURE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def test_the_plans_sources_name_no_game_object():
    for f in LAYER_FILES:
        if not f.exists():
            continue
        text = f.read_text().lower()
        assert not re.search(r"\b[a-h][1-8]\b", text), f
        assert "sys.path.insert" not in text, f
        for w in BANNED:
            assert not re.search(rf"\b{w}\b", text), (f, w)


def _cargo(*args) -> str:
    env = dict(os.environ)
    out = subprocess.run(["cargo", *args], cwd=ENGINE, capture_output=True, text=True, env=env, timeout=3000)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def test_the_tactics_gate_of_the_need():
    _cargo("test", "--release", "--offline", "-p", "cs_tactics", "--test", "need_79_65")


def test_the_decision_gate_of_the_door():
    _cargo("test", "--release", "--offline", "-p", "cs_decision", "--test", "need_door_79_65")


if __name__ == "__main__":
    if "--make-old-fixture" in sys.argv:
        print("rows", make_old_fixture())
