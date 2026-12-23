"""A PLAYER ON CLAIMS: THE READER DECIDES WHAT IS FORCED, THE CLAIMS CHOOSE AMONG WHAT IS LEFT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM
IS A CONDITIONAL GOAL"; Kaveh: "Okay, sure. Go with the second one", to goals that come from claims and are handed to the search, kept at until it
plays moves). The first thing on this trunk that chooses a move.

HOW A MOVE IS CHOSEN.
 (0) THE TACTIC FIRST (2026-12-20, Kaveh: "we need to look for tactics and if we cant use tactics then do goal regression"; the door
     `limits.PLAYER_TACTIC`): the reader is asked the most the side to move can obtain by a tree of its own threats (`threat_reader.most_at_stake`,
     the same question step (1) asks for the other side after every move). Where that, less what the other side then obtains after the first move of its line, is more than the best of step (1), that move
     is played and the line is the reason. Step (1) alone counts for the mover only what a move takes at once.
 (1) THE READER (`threats/threat_reader.safe_moves`, mate and material by its own search): for every legal move what it obtains and what the other
     side then obtains. The moves with the greatest difference are THE EQUAL MOVES in the tactical sense. This is the value; the claims never touch it.
     THE DOOR `limits.PLAYER_EQUAL` (2026-12-22): of them, those with the greatest account by the reasoning (`ask_net.kept`: what the move takes
     less the other side's `gain` after it, by the way `joint`).
 (2) THE CLAIMS, among the equal moves only (the prior, SYSTEM_SPEC 15: "subgoals enter through the prior, never the value"): each equal move is read
     for how it stands to the goals the claims name (`goal_reach.stands`: reaches, threatens, allows, denies) and scored by the learned weights; the
     highest is played. THE REASONS said with it are the claims that fired with the largest weights, in the words of the vocabulary.
     THE QUIET CHOICE IS A DOOR (`limits.PLAYER_QUIET`, 2026-12-20; SYSTEM_SPEC 9, "THE PLAN OF EACH SIDE, AND THE QUIET CHOICE BY THE RACE OF THE TWO
     PLANS"): `claims` as above; `plan_learned`: each equal move is read too for what it does to the plan of the mover and of the other side
     (`plan.does`) and these marks are scored with the claims; `plan_rule`: the race decides which moves stay and the claims choose among them;
     `plan_wide` (2026-12-21; SYSTEM_SPEC 9, "THE PLAN WIDER, HELD AND SHOWN"): as `plan_learned` on the reading of `plan_wide.py` the doors
     `limits.PLAN_WISHES`, `PLAN_HELD`, `PLAN_SURE` name (more kinds of wish, the plan held across moves on the board's own stack, the other
     side's plan shown by its last move); `plan_wide_rule`: the loop as a rule on that reading (`plan_wide.kept_by_rule`).
The weights are learned by `claims_choose.fit` (the conditional logit) from the positions `goal_reach.py` kept (with the marks of the race, from
those `plan_choose.py` kept).

INTERFACE (written before the body).
  `learn(rows, family) -> array`                    the weights.
  `tactic(b, best) -> (move, stake, order, line, theirs) | None`   the tree of the side to move, where its stake less what the other side then obtains
                                                    is more than `best` (the best of step (1)).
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

from catspace.incubator.analyst.experiments.explain import ask_net as N
from catspace.incubator.analyst.experiments.explain import claims_choose as K
from catspace.incubator.analyst.experiments.explain import goal_reach as G
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import plan as PL
from catspace.incubator.analyst.experiments.explain import plan_wide as W
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths


def _feat(family: tuple):
    """what a move is scored on: the claims by `family`, and the marks of the race where the door asks for them"""
    assert L.PLAYER_QUIET in L.PLAYER_QUIET_KINDS, L.PLAYER_QUIET
    f = G.feat(family)
    if L.PLAYER_QUIET == "plan_wide":
        size = W.n(W.asked())

        def wide(m: dict) -> np.ndarray:
            v = np.zeros(size)
            v[np.array(m["wide"][_reading()], int)] = 1
            return np.concatenate([f(m), v])
        return wide
    if L.PLAYER_QUIET != "plan_learned":
        return f

    def both(m: dict) -> np.ndarray:
        v = np.zeros(PL.N)
        v[np.array(m["plan"], int)] = 1
        return np.concatenate([f(m), v])
    return both


def _reading() -> str:
    """the name the rows of `plan_wide_choose.py` keep the marks of the asked reading under"""
    from catspace.incubator.analyst.experiments.explain import plan_wide_choose as PW
    return PW.name_of(W.asked())


def learn(rows: list, family: tuple) -> np.ndarray:
    return K.fit(rows, "logit", _feat(family))


def learning_rows() -> list:
    """the positions the weights are learned on: those kept with the marks of the race where the door asks for them"""
    name = {"claims": "goal_reach_part.jsonl", "plan_wide": "plan_wide_part.jsonl"}.get(L.PLAYER_QUIET, "plan_choose_part.jsonl")
    with open(paths.experiment("explain", name)) as f:
        return [r for r in map(json.loads, f) if r["game"] >= L.PLAYER_LEARNS_FROM_GAME]


@dataclass
class Choice:
    move: chess.Move
    equal: int
    reasons: list
    tactic: tuple
    seconds: tuple
    equals: list
    forced: tuple | None = None   # (stake, order, line) where the move is the first of the mover's own tree


def tactic(b: chess.Board, best: int):
    """ONE ACCOUNT, as for the safe moves: the stake of the mover's tree less what the other side then obtains by a tree of its own after the first
    move of the line; given only where that is above `best`. (Two trees that both stand cannot both hold: counted by `tactic_first.py`.)"""
    assert L.PLAYER_TACTIC in L.PLAYER_TACTIC_KINDS, L.PLAYER_TACTIC
    if L.PLAYER_TACTIC == "none":
        return None
    stake, n, line, _ = R.most_at_stake(b.copy(stack=False), b.turn)
    if not line or stake <= best:
        return None
    x = b.copy(stack=False)
    x.push(line[0])
    theirs = 0 if x.is_game_over() else R.most_at_stake(x, x.turn)[0]
    return (line[0], stake, n, line, theirs) if stake - theirs > best else None


class Player:
    def __init__(self, weights: np.ndarray, family: tuple = L.PLAYER_FAMILY):
        self.w, self.family, self.feat = weights, family, _feat(family)

    def said(self, i: int) -> str:
        claims = 2 * G.F * len(self.family)
        if i >= claims and L.PLAYER_QUIET == "plan_wide":
            return W.said(i - claims, W.asked())
        return PL.said(i - claims) if i >= claims else G.said(self.family[i // (2 * G.F)], i % (2 * G.F))

    def choose(self, b: chess.Board) -> Choice:
        t0 = time.time()
        rows = R.safe_moves(b.copy(stack=False))
        best = max(own - theirs for _, own, theirs, *_ in rows)
        equal = [(b.parse_san(san), own, theirs) for san, own, theirs, *_ in rows if own - theirs == best]
        assert L.PLAYER_EQUAL in L.PLAYER_EQUAL_KINDS, L.PLAYER_EQUAL
        if L.PLAYER_EQUAL == "reader_then_ask" and len(equal) > 1:   # the reasoning's account of each (the door `limits.PLAYER_EQUAL`)
            equal = [e for e, k in zip(equal, N.kept(b, [m for m, _, _ in equal])) if k]
        got = tactic(b, best)
        t1 = time.time()
        if got:
            return Choice(got[0], 1, [], (got[1], got[4]), (t1 - t0, 0.0), [got[0].uci()], (got[1], got[2], [m.uci() for m in got[3]]))
        if len(equal) == 1:
            return Choice(equal[0][0], 1, [], equal[0][1:], (t1 - t0, 0.0), [equal[0][0].uci()])
        read = G.stands(b, [m for m, _, _ in equal])
        keep = [True] * len(read)
        if L.PLAYER_QUIET in ("plan_wide", "plan_wide_rule"):   # `b` carries its stack of moves: the plan held and the plan shown are read on it
            kind, name = W.asked(), _reading()
            before = W.read(b, kind)
            for r, (m, _, _) in zip(read, equal):
                r["wide"] = {name: W.does(b, m, kind, before)["marks"]}
            if L.PLAYER_QUIET == "plan_wide_rule":
                keep = W.kept_by_rule([r["wide"][name] for r in read], before["state"], kind)
        elif L.PLAYER_QUIET != "claims":
            before = (PL.plan(b, b.turn), PL.plan(b, not b.turn))
            for r, (m, _, _) in zip(read, equal):
                r["plan"] = PL.does(b, m, before)["marks"]
            if L.PLAYER_QUIET == "plan_rule":
                keep = PL.kept_by_rule([r["plan"] for r in read])
        x = np.array([self.feat(r) for r in read])
        k = int(np.argmax(np.where(keep, x @ self.w, -np.inf)))
        fired = sorted(np.nonzero(x[k])[0], key=lambda i: -abs(self.w[i]))[:L.PLAYER_REASONS]
        return Choice(equal[k][0], len(equal), [(self.said(i), float(self.w[i])) for i in fired], equal[k][1:], (t1 - t0, time.time() - t1),
                      [m.uci() for m, _, _ in equal])


_PLAYER = None


def _start(weights) -> None:
    global _PLAYER
    _PLAYER = Player(np.array(weights))


def _position(r: dict) -> dict:
    b = W.board(r["start"], r["back"]) if "start" in r else chess.Board(r["fen"])
    assert b.fen() == r["fen"]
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
    learned = learning_rows()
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
    back = W.stacked(rows)   # the two moves before each position, for the plan held and the plan shown
    rows = [{**r, **back[(r["game"], r["ply"])]} for r in rows]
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
