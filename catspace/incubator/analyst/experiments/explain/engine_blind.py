"""POSITIONS WHERE A PERSON'S CONCEPT DECIDES AND AN ENGINE'S SCORE IS KNOWN TO BE WRONG, KEPT FOR TESTING (branch `explain`, 2026-12-21; SYSTEM_SPEC 9;
Kaveh: "dig up a few examples and to keep in our back pocket for testing"). A measurement in sleep; it decides no move.

THE SUITE `assets/suites/ENGINE_BLIND.epd`: 24 positions from the Lc0 blog of 2018-10 ("Achilles heel of chess engines": fortresses, cages, a stalemate
trap, an underpromotion) and the Penrose position. Each line: `bm` the key move where the source names one, `c0` the result THE SOURCE CLAIMS (not proven
here, not by a tablebase), `c1` the source. This program prints what the outside program says of each today, so that the claim "the engine is blind here"
is a printed number and not a memory.

INTERFACE (written before the body).
  `load() -> [{"id", "fen", "claim", "key", "source"}]`   the suite; `key` is a move in UCI or "".
  `python -m catspace.incubator.analyst.experiments.explain.engine_blind`   prints one OBS line a position and the two counts.
Who calls: nobody yet. NOT IN IT, named: our reader and our player asked on these positions; the claimed results proven.
"""
from __future__ import annotations

import shutil
import time

import chess
import chess.engine

from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.io import paths


def load() -> list:
    out = []
    with open(paths.assets_dir() / "suites" / "ENGINE_BLIND.epd") as f:
        for line in f:
            b = chess.Board()
            ops = b.set_epd(line.strip())
            assert b.is_valid(), line
            out.append({"id": ops["id"], "fen": b.fen(), "claim": ops["c0"], "key": ops["bm"][0].uci() if ops.get("bm") else "", "source": ops["c1"]})
    return out


def main() -> None:
    rows, t0 = load(), time.time()
    off = same = keyed = draws = 0
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as e:
        e.configure({"Threads": L.BLIND_THREADS})
        name = e.id.get("name")
        for r in rows:
            b = chess.Board(r["fen"])
            i = e.analyse(b, chess.engine.Limit(time=L.BLIND_SECONDS))
            s, move = i["score"].white(), i["pv"][0]
            cp = s.score(mate_score=100000)
            if r["claim"] == "draw":
                draws += 1
                off += abs(cp) >= L.BLIND_OFF_LEVEL
            if r["key"]:
                keyed += 1
                same += move.uci() == r["key"]
            print(f"OBS engine_blind: {r['id']}: the source claims `{r['claim']}`, key move {b.san(chess.Move.from_uci(r['key'])) if r['key'] else 'none named'}; "
                  f"{name} in {L.BLIND_SECONDS:.0f} s on {L.BLIND_THREADS} threads, {i.get('nodes')} positions: score for White {s} (hundredths of a pawn), "
                  f"its move {b.san(move)}", flush=True)
    print(f"OBS engine_blind: {len(rows)} positions in {time.time() - t0:.0f} s; of the {draws} the source claims drawn, {name} scores {off} at least "
          f"{L.BLIND_OFF_LEVEL} hundredths of a pawn from level; of the {keyed} with a key move named, its first move is the key move in {same}")


if __name__ == "__main__":
    main()
