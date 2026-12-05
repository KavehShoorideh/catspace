"""PLAN 79.77 (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end"; ledger row 84): the one-design script passes with the checks of the distance to a picture, and the chain miner's table is read right. Loose, as the phase allows."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_one_design_script_passes_with_the_picture_checks():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_analysis_one_design.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-1500:]
    assert "one assignment of units to stops" in r.stdout and "the held picture is asked of the memory" in r.stdout


def test_the_chain_table_counts_reach_and_not():
    from catspace.incubator.analyst.discovery import drop_79_76_measure as M
    rows = [{"class": "chain", "text": "p1", "answers": [["total@d1", "ended", 5], ["ours@d1", "noplan: x", 2]]},
            {"class": "chain", "text": "p2", "answers": [["total@d1", "floor", 3], ["ours@d1", "floor", 4]]}]
    t = M.chain_table(rows)
    assert len(t["total@d1"]["reach"]) == 2 and len(t["ours@d1"]["not"]) == 1
