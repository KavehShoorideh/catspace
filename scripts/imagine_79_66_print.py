"""PLAN 79.66 PRINT SCRIPT (a printing script: it may name the game). THE STAND-IN IMAGINING IN WORDS AND AS BOARDS TO SET UP (part D).

  python scripts/imagine_79_66_print.py frames            writes the frames file of the run (artifacts/experiments/imagine_79_66/frames.json): the six candidates of the 79.64 run with the bare position the symmetries need
  python scripts/imagine_79_66_print.py hand             the hand cases: the rook case with the place open, and the plain imagining on four positions: each need (its rows, the place left open, the rows left out), its ways of arrival with the binding they reached, the
                                                         answer (the rows; the outcome apart), the move the door would put first
  python scripts/imagine_79_66_print.py run <tag>        twenty positions of human games taken evenly (artifacts/experiments/imagine_79_66/<tag>/cases.json, written by imagine_79_66_measure.py): the position to set on a board, the game's moves, the needs, the ways, the answers, the door's first move
Nothing is judged here; the reader judges the reasoning against the board. This is a stand-in for the imagining; its design comes later. Cargo runs offline.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import chess

from catspace.io import paths

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"
BARE = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"


def board_text(fen: str) -> str:
    b = chess.Board(fen)
    rows = []
    for r in range(7, -1, -1):
        rows.append(f"  {r + 1} " + " ".join((b.piece_at(chess.square(f, r)).symbol() if b.piece_at(chess.square(f, r)) else ".") for f in range(8)))
    rows.append("    a b c d e f g h")
    return "\n".join(rows) + f"\n  {fen}"


def frames_path() -> Path:
    return Path(paths.experiment("imagine_79_66", "frames.json"))


def write_frames() -> Path:
    cand = json.loads(Path(paths.experiment("exact_79_64", "long2", "candidates.json")).read_text())
    out = frames_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"bare": BARE, "frames": cand}, indent=1))
    print(f"OBS 79.66 D frames: {len(cand)} candidates of the 79.64 run written to {out} with the bare position the symmetries need")
    return out


def standing_text(s) -> str:
    if not s:
        return "none"
    if s.get("kind") == "belief":
        return f"belief {s['probability']:.2f} on {s['count']}"
    return s.get("kind", "?")


def need_text(n: dict, k: int) -> None:
    print(f"  need {n['id'].split(':')[-1]} (standing {standing_text(n.get('standing'))}; the outcome asked: {n.get('rises')})")
    print(f"    holds now: {'; '.join(n['met']) or 'nothing'}")
    print(f"    lacks (place left open: {', '.join('?' + x for x in n['open']) or 'none'}): {'; '.join(n['unmet'])}")
    if n.get("dropped"):
        print(f"    rows left out of the need (the graph has no such relation; read against the way's binding): {'; '.join(n['dropped'])}")
    if "absent_now" in n:
        print(f"    the form's absent part true at the position: {n['absent_now']}")
    for w in n.get("ways", []):
        extra = ""
        if w.get("dropped_hold") is not None:
            extra = f"; the rows left out hold there: {w['dropped_hold']}; the absent part where it ends: {w.get('absent_after')}"
        print(f"    way: {w['kind']} {w['from']} -> {w['lands']}, {len(w['moves'])} move(s) {' '.join(w['moves'])}, price {w['price']}, binding {dict(w['binding'])}{extra}")
    a = n.get("answer")
    if a:
        print(f"    answer, the rows: {a['rows']} ({a['cause']})")
        print(f"    answer, the outcome of the frame from the position reached after {a['reached']}: {a['outcome_detail']}")
        print(f"    the move the door would put first: {a['order'][0] if a['order'] else 'none'}; the order: {' '.join(a['order'])}")
    elif n.get("verdict"):
        print(f"    answer, the rows: {n['verdict']} ({n['cause']})")
        print(f"    the move the door would put first: {n['order'][0] if n.get('order') else 'none'}; the order: {' '.join(n.get('order', []))}")


def hand() -> None:
    out = Path(paths.experiment("imagine_79_66", "hand", "hand.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "imagine_79_66", "--no-run", "--message-format=json"]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    exe = next(json.loads(x)["executable"] for x in res.stdout.splitlines() if x.startswith("{") and json.loads(x).get("reason") == "compiler-artifact" and json.loads(x).get("target", {}).get("name") == "imagine_79_66" and json.loads(x).get("executable"))
    env = dict(os.environ, IMG_OUT=str(out))
    subprocess.run([exe, "--ignored", "--exact", "hand_cases_to_file"], cwd=ENGINE / "tactics", env=env, check=True, capture_output=True)
    for line in out.read_text().splitlines():
        c = json.loads(line)
        print("=" * 100)
        print(f"{c['name']}: {c['text']}")
        print(board_text(c["fen"]))
        for h in c["holds"]:
            print(f"  a frame that HOLDS NOW (not a need): {h['frame'].split(':')[-1]}; its first move: {h['first']}; the absent part true: {h['absent_ok']}")
        if "made_total" in c:
            print(f"  needs made {c['made_total']} (first {len(c['needs'])} shown), frames holding now {c['holds_total']}, bindings left out as holding with another assignment {c['elsewhere']}, frames whose unit rows do not bind {c['unbound']}")
        for n in c["needs"]:
            need_text(n, c["k"])


def run(tag: str) -> None:
    f = Path(paths.experiment("imagine_79_66", tag, "cases.json"))
    for i, c in enumerate(json.loads(f.read_text()), 1):
        d = c["detail"]
        print("=" * 100)
        print(f"case {i}: game {c['g']}, ply {c['ply']}, {'white' if c['side'] == 0 else 'black'} to move; the player played {c.get('moves_played_next')} here")
        print(board_text(c["state"]))
        print(f"  needs made {c['made']}, frames holding now {c['holds_now']}, the door names {c['n_names']} moves to the search, first {c['first']}")
        for h in d["holds"]:
            print(f"  a frame that HOLDS NOW: {h['frame'].split(':')[-1]}; its first move: {h['first']}; the absent part true: {h['absent_ok']}")
        for n in d["needs"][:6]:
            need_text(n, 0)
        if len(d["needs"]) > 6:
            print(f"  ... {len(d['needs']) - 6} more needs not shown")


def log(tag: str) -> None:
    """PART F, the smoke: what the wake's logs of a run of the measure of the whole hold of the door (artifacts/experiments/whole_79_16/<tag>/logs). Counts only, no clock."""
    import collections
    import glob
    import gzip
    fs = sorted(glob.glob(str(Path(paths.experiment("whole_79_16", tag)) / "logs" / "*" / "*.jsonl.gz")))
    dec = img = 0
    tot = collections.Counter()
    verdicts: collections.Counter = collections.Counter()
    in_names = first_names = 0
    for f in fs:
        for line in gzip.open(f, "rt"):
            d = json.loads(line)
            if d.get("kind") != "decision":
                continue
            dec += 1
            lg = d["wake"]["log"]
            im = lg.get("imagined")
            if not im:
                continue
            img += 1
            for k in ("made", "holds_now", "asked", "unasked_clock", "unread", "nodes", "steps", "passing", "skipped"):
                tot[k] += im[k]
            tot["cut"] += int(im["cut"])
            verdicts.update(n["verdict"] for n in lg.get("needs", []))
            names = d["wake"]["named_mine"]
            named = [n for x in lg.get("needs", []) for n in x["named"]]
            if named:
                first_names += 1
                in_names += int(d["played"] in named)
    print(f"OBS 79.66 F smoke {tag}: {len(fs)} game logs, {dec} decisions of the wake, {img} with the door's log; frames supposed to need: made {tot['made']} needs, {tot['holds_now']} frames holding now, asked {tot['asked']}, with a way that stands where it ends {tot['passing']}, skipped before the reading {tot['skipped']}, left unasked by the share of the clock {tot['unasked_clock']}, frames not reached {tot['unread']}, imagining cut at {tot['cut']} decisions; reading nodes {tot['nodes']}, matcher steps {tot['steps']}")
    print(f"OBS 79.66 F smoke {tag}: answers in the logs {dict(verdicts)}; decisions where the door named a move {first_names}, of which the move played was one of them {in_names}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "log":
        log(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "frames":
        write_frames()
    elif len(sys.argv) >= 2 and sys.argv[1] == "hand":
        hand()
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        print(__doc__)
