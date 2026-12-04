"""PLAN 79.76 (SYSTEM_SPEC 11 block "A technique is a stretch of moves that ends nearer the goal"; ledger row 83): the miner's script names no game, and the one-design script still passes with the drop inside the one module. Loose, as the phase allows."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = r"\b(king|queen|rook|bishop|knight|pawn|castl\w*|promot\w*|check|mate|stalemate|uci|fen|san|chess\w*|shakmaty|[a-h][1-8])\b"


def test_the_miner_script_names_no_game():
    text = (ROOT / "catspace/incubator/analyst/discovery/drop_79_76_measure.py").read_text()
    assert re.search(WORDS, text, flags=re.I) is None, re.search(WORDS, text, flags=re.I).group(0)


def test_the_candidates_are_ordered_simplest_first_and_ranked_as_octobers():
    from catspace.incubator.analyst.discovery import drop_79_76_measure as M
    assert M.rank_of("(lex a b c)") == 3 and M.rank_of("(sum a b)") == 1 and M.rank_of("a") == 1
    assert sorted(["(lex a b)", "a", "(sum a b)"], key=M.simplicity)[0] == "a"
    rows = [{"class": "ask", "text": "p1", "answers": [["a", "1"], ["(sum a b)", "none"]]}, {"class": "ask", "text": "p2", "answers": [["a", "2"], ["(sum a b)", "1"]]}, {"class": "floor", "text": "p3"}]
    tab = M.table(rows, 2)
    d, rk, pick, zero, fails = M.choose(tab, 2, 3)
    assert (d, rk, pick) == (1, 1, "a") or (d, rk, pick) == (2, 1, "a"), (d, rk, pick)


def test_the_one_design_script_passes_with_the_drop():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_analysis_one_design.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-1500:]
    assert "the drop lives in the one module" in r.stdout
