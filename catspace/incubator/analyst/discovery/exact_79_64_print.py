"""PLAN 79.64, THE CASES TO SET ON A BOARD (SYSTEM_SPEC 11 "An exact frame is read off a proof"; ledger row 64).
  python exact_79_64_print.py <tag>      prints what the run <tag> wrote to artifacts/experiments/exact_79_64/<tag>/cases.json: up to ten wrong cases of part F(1) (a generic reply after which the proof, asked fresh, does not hold),
                                          then ten frames (every k-th reached position, not chosen) with their support, the special replies and the absent things said in words.
Each position is a text a board can be set from; the side to move is in the text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from catspace.io import paths


def main() -> int:
    tag = sys.argv[1]
    d = json.loads(Path(paths.experiment("exact_79_64", tag, "cases.json")).read_text())
    print(f"F(1) wrong cases in all: {d['wrong_total']}; the first {len(d['wrong'])}:")
    for i, c in enumerate(d["wrong"], 1):
        print(f"\nwrong case {i}: game {c['game']}, ply {c['ply']}; the frame says: the first move {c['first']} makes the material rise by at least {c['amount']}")
        print(f"  position of the frame:              {c['state']}")
        print(f"  position where the other side replies: {c['before']}")
        print(f"  the generic reply:                  {c['reply']}")
        print(f"  position after it (the asker to move, {c['plies']} plies of proof left): {c['after']}")
        print(f"  asked fresh: not reached within {c['plies']} plies, every line of that depth read")
        print(f"  support of the frame ({len(c['support_rows'])} rows): {', '.join(c['support_rows'])}")
    print(f"\nF(2) wrong cases kept (another first move and a reply that meet nothing in the support, after which the frame's goal is not reached; first ten of {len(d.get('beside_wrong', []))}):")
    for i, c in enumerate(d.get("beside_wrong", [])[:10], 1):
        print(f"\nbeside case {i}: game {c['game']}, ply {c['ply']}; frame at {c['state']}, first move {c['first']}, amount {c['amount']}")
        print(f"  the other first move {c['mprime']} (changes {', '.join(c['m_change'][:6])})")
        print(f"  the reply {c['rprime']} (changes {', '.join(c['r_change'][:6])})")
        print(f"  position of the question: {c['s2']}; the frame's first move is {'still' if c['first_legal'] else 'no longer'} legal there")
    print(f"\nten frames:")
    for i, f in enumerate(d["frames"], 1):
        print(f"\nframe {i}: game {f['game']}, ply {f['ply']}, position {f['state']}")
        print(f"  the first move {f['first']} makes the material rise by at least {f['amount']} within {f['plies']} plies, whatever the other side replies")
        print(f"  support ({len(f['support_rows'])} rows, and the count of units by side and kind at the end of the line): {', '.join(f['support_rows'])}")
        t = f.get("top")
        if t:
            print(f"  after the first move the other side has {t['replies']} replies: {t['generic']} touch nothing the proof rests on (the proof covers them without reading them), {t['special']} touch it and are read by themselves: {', '.join(t['special_names']) or 'none'}")
            print(f"  units of the other side with a reply that touches it: {', '.join(t['present']) or 'none'}")
            print(f"  units of the other side with no reply that touches it (absent): {', '.join(t['absent']) or 'none'}")
        print(f"  asked fresh after each generic reply: {f['j_in']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
