"""THE FALLS OF A MINED MEASURE CHAINED TO MATE, BESIDE THE MATE PROOF ALONE (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A MEASURE OF PROGRESS BELONGS
TO A CLASS"; steps 1 and 2 of the plan Kaveh said "Okay, go ahead" to).

THE QUESTION: where the proof-number search does not reach a mate (a king free to run), does a chain of small proofs of "the measure is lower" reach
it, and at what cost? THE SAMPLE: won positions of the two classes plan 79.17 mined a measure for (one rook, two rooks against a bare king), the
stronger side to move, both colours (`measure_oracle_79_17.sample_starts`); the other side is played by the endgame table's longest defence
(`defender_reply`: the table is the measure's oracle and the defender only; the questions never read it).

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.measure_chain [positions a class] [seed]` prints OBS lines: for each class and each
kind of the fall question (`depth`, `proof`) how many chains end in mate, the plies, the positions opened, the seconds; and for the mate proof alone
at the start how many are proven at two fuses. Writes `paths.experiment("explain", "measure_chain.json")`. Workers expire. One sample: guides.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from multiprocessing import Pool

import chess

from catspace.incubator.analyst.experiments.threats import limits as L
from catspace.incubator.analyst.experiments.threats import measure_goal as G
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths

SEED = 1912
KINDS = ("depth", "proof")
MATE_ALONE_FUSES = (20_000, 200_000)


def _reply(b: chess.Board) -> chess.Move:
    from catspace.incubator.analyst.discovery import measure_oracle_79_17 as MO
    return chess.Move.from_uci(MO.defender_reply(b.fen(), [], [m.uci() for m in b.legal_moves]))


def _one(job: tuple) -> dict:
    start, what = job
    term, d = G.mined(start["class"])
    t = time.time()
    if what in KINDS:
        r = G.chain(start["text"], start["attacker_white"], term, d, _reply, what)
        r.pop("steps")
    else:
        verdict, line, n = R._rust().forced_mate(start["text"], start["attacker_white"], what, L.MATE_FIRST_NUMBERS, L.PROOF_OWN_MOVES)
        r = {"ended": verdict, "positions": n, "plies": len(line)}
    return {"class": start["class"], "what": what, "text": start["text"], "dtz": start["dtz"], "seconds": time.time() - t, **r}


def main() -> None:
    from catspace.incubator.analyst.discovery import measure_oracle_79_17 as MO
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
    starts = [s for cls in ("one", "two") for s in MO.sample_starts(cls, n, seed)]
    jobs = [(s, what) for s in starts for what in KINDS + MATE_ALONE_FUSES]
    t = time.time()
    with Pool(os.cpu_count()) as p:
        out = p.map_async(_one, jobs, chunksize=2).get(timeout=1800)   # THE EXPIRY: half an hour
    print(f"OBS measure chain: seed {seed}, {len(starts)} positions, {len(jobs)} runs, {os.cpu_count()} workers, {time.time() - t:.1f} s; the fall may open "
          f"{L.MEASURE_FALL_POSITIONS} positions, the mate proof {L.MATE_PROOF_POSITIONS} with {L.PROOF_OWN_MOVES} own moves")
    for cls in ("one", "two"):
        term, d = G.mined(cls)
        rows = [r for r in out if r["class"] == cls]
        print(f"OBS measure chain, class `{cls}`: the measure {term} within {d} own moves; the table's distance at the start: median "
              f"{statistics.median(r['dtz'] for r in rows)} plies")
        for what in KINDS:
            k = [r for r in rows if r["what"] == what]
            won = [r for r in k if r["ended"] == "mate"]
            ends = {e: sum(r["ended"] == e for r in k) for e in sorted({r["ended"] for r in k})}
            print(f"OBS measure chain, class `{cls}`, the fall by `{what}`: mate in {len(won)} of {len(k)} (ends: {ends}); of those mated: median "
                  f"{statistics.median(r['plies'] for r in won) if won else 0} plies, median {statistics.median(r['positions'] for r in won) if won else 0} "
                  f"positions a game, of them {statistics.median(r['fall_positions'] for r in won) if won else 0} by the falls "
                  f"({statistics.median(r['fall_positions'] / max(1, r['falls_asked']) for r in won) if won else 0:.0f} a question); longest run of own "
                  f"moves with no new lowest value: {max((r['longest'] for r in won), default=0)}; {sum(r['seconds'] for r in k) / len(k):.2f} s a game")
        for fuse in MATE_ALONE_FUSES:
            k = [r for r in rows if r["what"] == fuse]
            print(f"OBS measure chain, class `{cls}`, the mate proof alone at the start, {fuse} positions: proven {sum(r['ended'] == 'proven' for r in k)} "
                  f"of {len(k)}, median {statistics.median(r['positions'] for r in k)} positions, {sum(r['seconds'] for r in k) / len(k):.2f} s a position")
    with open(paths.experiment("explain", "measure_chain.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
