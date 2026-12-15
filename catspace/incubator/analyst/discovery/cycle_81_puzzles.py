"""PLAN 81, A SAMPLE OF PUZZLES AS A MEASURE ONLY (SYSTEM_SPEC 10: puzzles are a measure only; SYSTEM_SPEC 9, THE WHOLE CYCLE). Reads the public puzzle file under
assets/ and writes a sample, one a line: `<id><TAB><position><TAB><moves><TAB><rating>`. The first move is the one that sets the puzzle; the second is the answer.
The sample is the puzzles whose id's hash falls in one class, so no order of the file decides it. Nothing of a decision or of the learning reads the output.

Usage: python -m catspace.incubator.analyst.discovery.cycle_81_puzzles --count 2000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

from catspace.io import paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--one-in", type=int, default=50)
    a = p.parse_args()
    src = Path(paths.experiment("x")).parents[2] / "assets" / "lichess" / "lichess_db_puzzle.csv.zst"
    out = paths.experiment("cycle_81", "puzzles.tsv")
    proc = subprocess.Popen(["zstd", "-dc", str(src)], stdout=subprocess.PIPE)
    n = 0
    ratings = []
    with open(out, "w") as fh:
        for row in csv.DictReader(io.TextIOWrapper(proc.stdout, encoding="utf-8")):
            if int(hashlib.md5(row["PuzzleId"].encode()).hexdigest(), 16) % a.one_in:
                continue
            fh.write(f"{row['PuzzleId']}\t{row['FEN']}\t{row['Moves']}\t{row['Rating']}\n")
            ratings.append(int(row["Rating"]))
            n += 1
            if n >= a.count:
                break
    proc.kill()
    ratings.sort()
    print(f"OBS 81 puzzles: {n} puzzles written {out}; ratings least {ratings[0]}, median {ratings[len(ratings) // 2]}, greatest {ratings[-1]}")


if __name__ == "__main__":
    main()
