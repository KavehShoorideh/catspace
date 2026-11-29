"""PLAN 79.64 (SYSTEM_SPEC 11 block "An exact frame is read off a proof" and "A frame's form is free of where it stands on the board, except for the edges"; ledger rows 64, 63, 62; piece: the fact engine's exact frames over layer 4). THE GATE, fast.
The Rust half is rust/engine/tactics/tests/exact_79_64.rs (`ask` and the old goals answer as before at a fixed node count, by a digest printed on main's sources; the new goal on fixtures: an amount reached, one out of reach, a line that wins a unit and gives
one back counted at its worth; the proof tree holds every reply at each reply position; generic and special told apart on a fixture; part D's form equal for two instances shifted along the board, mirrored and with the sides swapped, different when an edge
distance a unit can use differs): this file runs it and reads its OBS lines. The Python half: no layer source, measure script or shipped file of this plan names an object of the game (a comment included)."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"
WORDS = r"\b(king\w*|queen\w*|rook\w*|bishop\w*|knight\w*|pawn\w*|castl\w*|promot\w*|en passant|checks?|mates?|stalemate|uci|fen|san|chess\w*|shakmaty|[a-h][1-8])\b"
SHIPPED = [ENGINE / "tactics" / "src" / "proof.rs", ENGINE / "tactics" / "src" / "exact.rs", ENGINE / "tactics" / "src" / "form.rs", ENGINE / "tactics" / "src" / "reach.rs",
           ROOT / "catspace" / "incubator" / "analyst" / "discovery" / "exact_79_64_measure.py"]


def test_79_64_the_rust_gate_passes_and_prints_its_observations():
    res = subprocess.run(["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "exact_79_64", "--", "--nocapture"], cwd=ENGINE, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    obs = [x for x in res.stdout.splitlines() if x.startswith("OBS 79.64")]
    assert len(obs) >= 6, obs
    assert re.search(r"test result: ok\. \d+ passed; 0 failed", res.stdout)
    for x in obs:
        print(x)


def test_79_64_no_shipped_source_of_the_plan_names_an_object_of_the_first_game():
    seen = []
    for p in SHIPPED:
        if not p.exists():
            continue
        hit = re.search(WORDS, p.read_text(), flags=re.I)
        assert hit is None, (p.name, hit.group(0) if hit else None)
        seen.append(p.name)
    assert "proof.rs" in seen and "exact.rs" in seen
    print(f"OBS 79.64 name scan: {len(seen)} sources free of the game's words and of square-like tokens, comments included: {', '.join(seen)}")
