"""PLAN 79.66 (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in"; ledger rows 66, 65, 39): THE GATE. A Python test file: it may name the game.
It (1) scans the plan's new sources for the rules of naming (no object of a game, no square-like token, none of the banned words, in a layer crate, in the measure, in the binding script, in comments, names and strings; no sys.path.insert); (2) runs the Rust gates of the plan: the tactics gate (a place left open, the need
carrying its frame and outcome, the plain imagining, the hand cases) and the decision gate (the door on; with no frames given the decision is what it was) and the gates of 79.65 that must stay green; (3) checks that the config of the measure of the whole is the old config with the door added and nothing else, and that a player with no
frames given has no trace of the door in its spec. Needs `LCP_DATA` in a worktree (the brief). Cargo is run offline."""
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"

BANNED = ("fen", "san", "uci", "check", "mate", "promotion", "king", "queen", "rook", "bishop", "knight", "pawn", "castle", "castling", "chess")
NEW_FILES = [
    ENGINE / "tactics" / "src" / "imagine.rs", ENGINE / "tactics" / "src" / "carried.rs", ENGINE / "decision" / "src" / "need_door.rs",
    ROOT / "catspace" / "incubator" / "analyst" / "discovery" / "imagine_79_66_measure.py", ROOT / "scripts" / "imagine_79_66_binding.sh",
]


def test_the_plans_sources_name_no_game_object():
    for f in NEW_FILES:
        assert f.exists(), f
        text = f.read_text().lower()
        assert not re.search(r"\b[a-h][1-8]\b", text), f
        assert "sys.path.insert" not in text, f
        for w in BANNED:
            assert not re.search(rf"\b{w}\b", text), (f, w)


def test_the_imagining_names_no_relation_in_source():
    """Which rows are unit rows comes from layer 1's own mark (`cs_rep::fact::UNIT`); the relation words of the game's graph are not written in the imagining."""
    text = (ENGINE / "tactics" / "src" / "imagine.rs").read_text()
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))
    for word in ('"bear"', '"may_move"', '"unit"', '"on_line"'):
        assert word not in code, word
    assert "cs_rep::fact::UNIT" in code


def test_the_layers_below_are_untouched():
    out = subprocess.run(["git", "diff", "--name-only", "f041c8f1", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for locked in ("rust/engine/base/", "rust/engine/rep/", "rust/engine/game/", "rust/engine/value/", "rust/engine/gdl/src/lib.rs", "rust/engine/tactics/src/ledger.rs", "rust/engine/tactics/src/kernel.rs"):
        assert not [x for x in out if x.startswith(locked)], locked
    assert "rust/engine/Cargo.lock" not in out


def _cargo(*args) -> str:
    out = subprocess.run(["cargo", *args], cwd=ENGINE, capture_output=True, text=True, env=dict(os.environ), timeout=3000)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def test_the_tactics_gate_of_the_imagining():
    _cargo("test", "--release", "--offline", "-p", "cs_tactics", "--test", "imagine_79_66", "--test", "need_79_65")


def test_the_decision_gate_of_the_door_on():
    _cargo("test", "--release", "--offline", "-p", "cs_decision", "--test", "need_door_79_66", "--test", "need_door_79_65")


def test_the_config_of_the_measure_of_the_whole_adds_the_door_and_nothing_else(monkeypatch):
    from catspace.incubator.analyst.discovery import whole_79_16 as W16
    from catspace.incubator.analyst.discovery import whole_play as WP
    assert W16.CONFIGS["abcd_need"] == W16.CONFIGS["abcd"]
    monkeypatch.delenv("IMAGINE_79_66_FRAMES", raising=False)
    assert W16.imagine_for("abcd") is None and W16.imagine_for("abc") is None
    monkeypatch.setenv("IMAGINE_79_66_FRAMES", "/x/frames.json")
    assert W16.imagine_for("abcd_need") == ("/x/frames.json", W16.IMAGINE_SHARE)
    # a player with no frames given has no trace of the door; with frames given the spec carries them for the wake only
    assert "imagine" not in WP.player_spec("wake", 0.2, None, None, W16.CONFIGS["abcd"], 1.0)
    assert WP.player_spec("wake", 0.2, None, None, W16.CONFIGS["abcd_need"], 1.0, ("/x/frames.json", 0.15))["imagine"] == ["/x/frames.json", 0.15]
    assert "imagine" not in WP.player_spec("old", 0.2, None, None, None, None, ("/x/frames.json", 0.15))
