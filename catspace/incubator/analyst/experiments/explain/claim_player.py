"""A PLAYER ON CLAIMS: THE READER DECIDES WHAT IS FORCED, THE CLAIMS CHOOSE AMONG WHAT IS LEFT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM
IS A CONDITIONAL GOAL"; Kaveh: "Okay, sure. Go with the second one", to goals that come from claims and are handed to the search, kept at until it
plays moves). The first thing on this trunk that chooses a move.

HOW A MOVE IS CHOSEN, two steps and no more.
 (1) THE READER (`threats/threat_reader.safe_moves`, mate and material by its own search): for every legal move what it obtains and what the other
     side then obtains. The moves with the greatest difference are THE EQUAL MOVES in the tactical sense. This is the value; the claims never touch it.
 (2) THE CLAIMS, among the equal moves only (the prior, SYSTEM_SPEC 15: "subgoals enter through the prior, never the value"): each equal move is read
     for how it stands to the goals the claims name (`goal_reach.stands`: reaches, threatens, allows, denies) and scored by the learned weights; the
     highest is played. THE REASONS said with it are the claims that fired with the largest weights, in the words of the vocabulary.
The weights are learned by `claims_choose.fit` (the conditional logit) from the positions `goal_reach.py` kept.

INTERFACE (written before the body).
  `learn(rows, family) -> array`                    the weights.
  `Player(weights, family)`
      `.choose(b) -> Choice`                        `Choice(move, equal, reasons, tactic, seconds, equals)`: the move, how many moves the reader held equal,
                                                    the claims said, what the reader said of the move (obtains, the other side then obtains), the
                                                    seconds of the reader and of the claims.
  `python -m catspace.incubator.analyst.experiments.explain.claim_player [positions | "<fen>"]`
                                                    the player asked on the positions of `quiet.py` (every legal move scored by the outside program),
                                                    OBS lines; with a position, its choice and reasons.
Who calls: nobody yet. NOT IN IT, named: any reading deeper than the reader's own; the other side's reply to a quiet move beyond `allows`; a draw
by repetition; the clock.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool

import chess
import numpy as np

from catspace.incubator.analyst.experiments.explain import claims_choose as K
from catspace.incubator.analyst.experiments.explain import goal_reach as G
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths


def learn(rows: list, family: tuple) -> np.ndarray:
    return K.fit(rows, "logit", G.feat(family))


@dataclass
class Choice:
    move: chess.Move
    equal: int
    reasons: list
    tactic: tuple
    seconds: tuple
    equals: list


class Player:
    def __init__(self, weights: np.ndarray, family: tuple = L.PLAYER_FAMILY):
        self.w, self.family, self.feat = weights, family, G.feat(family)

    def said(self, i: int) -> str:
        return G.said(self.family[i // (2 * G.F)], i % (2 * G.F))

    def choose(self, b: chess.Board) -> Choice:
        t0 = time.time()
        rows = R.safe_moves(b.copy(stack=False))
        best = max(own - theirs for _, own, theirs, *_ in rows)
        equal = [(b.parse_san(san), own, theirs) for san, own, theirs, *_ in rows if own - theirs == best]
        t1 = time.time()
        if len(equal) == 1:
            return Choice(equal[0][0], 1, [], equal[0][1:], (t1 - t0, 0.0), [equal[0][0].uci()])
        read = G.stands(b, [m for m, _, _ in equal])
        x = np.array([self.feat(r) for r in read])
        k = int(np.argmax(x @ self.w))
        fired = sorted(np.nonzero(x[k])[0], key=lambda i: -abs(self.w[i]))[:L.PLAYER_REASONS]
        return Choice(equal[k][0], len(equal), [(self.said(i), float(self.w[i])) for i in fired], equal[k][1:], (t1 - t0, time.time() - t1),
                      [m.uci() for m, _, _ in equal])


_PLAYER = None


def _start(weights) -> None:
    global _PLAYER
    _PLAYER = Player(np.array(weights))


def _position(r: dict) -> dict:
    b = chess.Board(r["fen"])
    c = _PLAYER.choose(b)
    return {"game": r["game"], "ply": r["ply"], "fen": r["fen"], "move": c.move.uci(), "equal": c.equal, "reasons": c.reasons, "tactic": list(c.tactic),
            "seconds": list(c.seconds), "equals": c.equals}


def _measure(name: str, rows: list, pick, knowledge: Knowledge) -> None:
    """`pick(row) -> {uci: weight}`: the moves chosen with their weights (a random choice is its mean)"""
    near, narrow, lost, fell = [], [], [], []
    for r in rows:
        p = pick(r)
        if not p:
            continue
        ex = {m["move"]: m["expected"] for m in r["moves"]}
        best = max(ex.values())
        good = sum(1 for v in ex.values() if best - v <= L.QUIET_NEAR[0])
        n = sum(w for u, w in p.items() if best - ex[u] <= L.QUIET_NEAR[0])
        near.append(n)
        lost.append(sum(w * (best - ex[u]) for u, w in p.items()))
        fell.append(sum(w for u, w in p.items() if knowledge.class_of(ex[u]) < knowledge.class_of(best)))
        if good <= L.CHOOSER_NARROW:
            narrow.append(n)
    print(f"OBS claim_player, {name}: near the best in {100 * np.mean(near):.1f} percent of {len(near)} positions; in the narrow positions "
          f"{100 * np.mean(narrow):.1f} percent of {len(narrow)}; a class or more lost in {100 * np.mean(fell):.1f} percent; expected score given up, mean "
          f"{np.mean(lost):.3f}")


def main() -> None:
    with open(paths.experiment("explain", "goal_reach_part.jsonl")) as f:
        learned = [r for r in map(json.loads, f) if r["game"] >= L.PLAYER_LEARNS_FROM_GAME]
    t = time.time()
    w = learn(learned, L.PLAYER_FAMILY)
    fit_s = time.time() - t
    if len(sys.argv) > 1 and "/" in sys.argv[1]:
        b = chess.Board(sys.argv[1])
        c = Player(w).choose(b)
        print(f"OBS claim_player: {b.san(c.move)}; the reader held {c.equal} moves equal (the move obtains {c.tactic[0]}, the other side then {c.tactic[1]}); "
              + "; ".join(f"{s} {v:+.2f}" for s, v in c.reasons) + f"; the reader {c.seconds[0]:.1f} s, the claims {c.seconds[1]:.1f} s")
        return
    with open(paths.experiment("explain", "quiet_part.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if r["set"] == "games" and r["game"] < L.PLAYER_LEARNS_FROM_GAME]
    if len(sys.argv) > 1:
        rows = rows[:int(sys.argv[1])]
    part, out, t = paths.experiment("explain", "claim_player_part.jsonl"), {}, time.time()
    with Pool(os.cpu_count(), initializer=_start, initargs=(w.tolist(),)) as p, open(part, "w") as keep:
        it = p.imap_unordered(_position, rows, chunksize=1)
        for k in range(len(rows)):
            r = it.next(timeout=600)   # THE EXPIRY: no one position may take ten minutes; every position done is on disk at once
            out[(r["game"], r["ply"])] = r
            keep.write(json.dumps(r) + "\n")
            if (k + 1) % 100 == 0:
                keep.flush()
                print(f"claim_player: {k + 1} of {len(rows)} positions, {time.time() - t:.0f} s, the slowest so far "
                      f"{max(sum(x['seconds']) for x in out.values()):.1f} s", flush=True)
    secs = time.time() - t
    kn = Knowledge()
    ch = [out[(r["game"], r["ply"])] for r in rows]
    print(f"OBS claim_player: {len(rows)} positions of the first {L.PLAYER_LEARNS_FROM_GAME} games of the pool `{L.POOL}`, every legal move scored by the "
          f"outside program at depth {L.QUIET_DEPTH}; the claims learned on {len(learned)} positions of the other games in {fit_s:.1f} s, scored on "
          f"{L.PLAYER_FAMILY}; near: within {L.QUIET_NEAR[0]} of the best; narrow: at most {L.CHOOSER_NARROW} legal moves near the best; {secs:.0f} s on "
          f"{os.cpu_count()} workers; a position: the reader a median of {np.median([c['seconds'][0] for c in ch]):.1f} s, the claims "
          f"{np.median([c['seconds'][1] for c in ch]):.1f} s")
    print(f"OBS claim_player: the reader held one move alone in {sum(1 for c in ch if c['equal'] == 1)} positions; where it held several, a median of "
          f"{np.median([c['equal'] for c in ch if c['equal'] > 1]):.0f}")
    _measure("a legal move at random", rows, lambda r: {m["move"]: 1 / len(r["moves"]) for m in r["moves"]}, kn)
    _measure("the reader alone, one of its equal moves at random", rows,
             lambda r: {u: 1 / len(out[(r["game"], r["ply"])]["equals"]) for u in out[(r["game"], r["ply"])]["equals"]}, kn)
    _measure("the player (the reader, then the claims)", rows, lambda r: {out[(r["game"], r["ply"])]["move"]: 1.0}, kn)
    several = [r for r in rows if out[(r["game"], r["ply"])]["equal"] > 1]
    alone = [r for r in rows if out[(r["game"], r["ply"])]["equal"] == 1]
    _measure("the player, where the reader held one move alone", alone, lambda r: {out[(r["game"], r["ply"])]["move"]: 1.0}, kn)
    _measure("the reader alone, where the claims chose", several,
             lambda r: {u: 1 / len(out[(r["game"], r["ply"])]["equals"]) for u in out[(r["game"], r["ply"])]["equals"]}, kn)
    _measure("the player, where the claims chose", several, lambda r: {out[(r["game"], r["ply"])]["move"]: 1.0}, kn)
    _measure("the move the person made", rows, lambda r: {r["played"]: 1.0}, kn)
    _measure("the move the person made, where the claims chose", several, lambda r: {r["played"]: 1.0}, kn)
    rng = random.Random(L.SEED)
    for c in rng.sample([c for c in ch if c["reasons"]], min(5, len(ch))):
        b = chess.Board(c["fen"])
        print(f"OBS claim_player, a choice as told: {c['fen']}: {b.san(chess.Move.from_uci(c['move']))}, of {c['equal']} equal moves; "
              + "; ".join(f"{s} {v:+.2f}" for s, v in c["reasons"]))


if __name__ == "__main__":
    main()
