"""How long does a duty stand in a game? A measurement on human game records.

EXPERIMENT ONLY (docs/IDEAS.md, "Duties: a unit bound by a threat, kept across the moves of a game"). Nothing in
the engine reads this. It asks one thing before anything is built: if the engine kept, across the moves of a game,
the statement "this unit is bound, it holds something", how many moves would such a statement stay true?

A DUTY of a unit U of the side to move S, at a position where S is not in check, is found by taking U off the
board and giving the other side O the move:
  shield   O could then take S's leader (U is pinned to it). The rules already refuse U's moves off the line.
  mate     O then has a forced end of the game in one move, or in two with every O move a check, and has none with
           U on the board and S passing.
  guard    O then gains at least MIN_GAIN by the exchange count on the place of another unit V of S, gains less
           with U on the board and S passing, and U defends V's place.
  block    the same, where U does not defend V's place (it stands in the way of an attacker).
The exchange count and its unit worths are those of the sf_prune experiment (an outside engine's worths): an
assumption of this experiment, not of the engine. MIN_GAIN is an invented number and lives here only.

A SPELL is a run of consecutive turns of S at which the same duty (same unit, same kind, same guarded unit) is
found. Units are followed through the game by an id given at the start. A turn at which S is in check is not
observed; a spell runs across it.

A move of S BREAKS a duty of the unit it moves when, after the move, the thing the duty held off is there (the
mate, or the gain on V's place). Breaking moves are split by whether they give check, take something, or neither
(quiet). Quiet breaking moves are what a cut "do not read a move that leaves a duty" would remove.

Player ids are never read. Usage:
  python -m catspace.incubator.analyst.experiments.duty_persist.duties --games 200 --out short.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from multiprocessing import Pool

import chess
import pyarrow.parquet as pq

from catspace.io import paths
from catspace.incubator.analyst.experiments.sf_prune.relations import capture_gain

MIN_GAIN = 208          # invented: a gain counts from one pawn of the outside engine's worths
MAX_LEN = 40            # spell lengths are counted up to this many own moves, longer ones in the last cell
KINDS = ["shield", "mate", "guard", "block"]
PIECE = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen"}


def mate_depth(b: chess.Board) -> int:
    """1 if the side to move ends the game in one move; 2 if it does in two with a check first; else 0."""
    checks = [m for m in b.legal_moves if b.gives_check(m)]
    for m in checks:
        b.push(m)
        done = b.is_checkmate()
        b.pop()
        if done:
            return 1
    for m in checks:
        b.push(m)
        forced = True
        for r in list(b.legal_moves):
            b.push(r)
            found = False
            for m2 in list(b.legal_moves):
                if b.gives_check(m2):
                    b.push(m2)
                    found = b.is_checkmate()
                    b.pop()
                    if found:
                        break
            b.pop()
            if not found:
                forced = False
                break
        b.pop()
        if forced:
            return 2
    return 0


def passed(board: chess.Board) -> chess.Board:
    b = board.copy(stack=False)
    b.push(chess.Move.null())
    return b


def duties(board: chess.Board, ids: list[int]):
    """The duties of the side to move (not in check). Returns (set of (unit id, kind, guarded id or -1),
    {unit square: [(kind, guarded square or -1)]}, whether O has a mate with S passing)."""
    us, them = board.turn, not board.turn
    b0 = passed(board)
    mate0 = mate_depth(b0)
    own = [sq for sq in chess.scan_forward(board.occupied_co[us] & ~board.kings)]
    gain0 = {}
    for v in own:
        g = capture_gain(b0, v)
        gain0[v] = g if g is not None else 0
    king = board.king(us)
    found, by_sq = set(), {}
    for u in own:
        b = board.copy(stack=False)
        b.remove_piece_at(u)
        b.turn = them
        b.ep_square = None
        here = []
        if b.is_attacked_by(them, king):
            here.append(("shield", -1))
        else:
            if not mate0 and mate_depth(b):
                here.append(("mate", -1))
            defended = board.attacks_mask(u)
            for v in own:
                if v == u or gain0[v] >= MIN_GAIN:
                    continue
                g = capture_gain(b, v)
                if g is not None and g >= MIN_GAIN:
                    here.append(("guard" if defended >> v & 1 else "block", v))
        if here:
            by_sq[u] = here
            for kind, v in here:
                found.add((ids[u], kind, ids[v] if v >= 0 else -1))
    return found, by_sq, mate0


def breaking_moves(board: chess.Board, by_sq: dict) -> dict:
    """{move: (class, set of kinds broken)} over the legal moves of bound units that break a duty of theirs."""
    out = {}
    for m in board.legal_moves:
        held = by_sq.get(m.from_square)
        if not held:
            continue
        after = board.copy(stack=False)
        after.push(m)
        broken = set()
        mate_known = None
        for kind, v in held:
            if kind == "shield":
                continue
            if kind == "mate":
                if mate_known is None:
                    mate_known = mate_depth(after) > 0
                if mate_known:
                    broken.add("mate")
            else:
                g = capture_gain(after, v)
                if g is not None and g >= MIN_GAIN:
                    broken.add(kind)
        if broken:
            cls = "check" if board.gives_check(m) else "capture" if board.is_capture(m) else "quiet"
            out[m] = (cls, broken)
    return out


def step_ids(board: chess.Board, m: chess.Move, ids: list[int]) -> None:
    f, t = m.from_square, m.to_square
    if board.is_en_passant(m):
        ids[t + (-8 if board.turn == chess.WHITE else 8)] = -1
    if board.is_castling(m):
        rank = chess.square_rank(f)
        if chess.square_file(t) > chess.square_file(f):
            rf, rt = chess.square(7, rank), chess.square(5, rank)
        else:
            rf, rt = chess.square(0, rank), chess.square(3, rank)
        ids[rt] = ids[rf]
        ids[rf] = -1
    ids[t] = ids[f]
    ids[f] = -1


def one_game(job: tuple[int, str]) -> dict:
    index, moves = job
    rng = random.Random(index)
    board = chess.Board()
    ids = [-1] * 64
    for sq in chess.scan_forward(board.occupied):
        ids[sq] = sq
    kind_of_id = {sq: board.piece_type_at(sq) for sq in chess.scan_forward(board.occupied)}
    c = Counter()
    lengths = {k: Counter() for k in KINDS}
    censored = {k: Counter() for k in KINDS}
    reasons = {k: Counter() for k in KINDS}
    by_piece = Counter()
    active = {chess.WHITE: {}, chess.BLACK: {}}
    last_moved = {chess.WHITE: -1, chess.BLACK: -1}
    samples = []
    for uci in moves.split():
        m = chess.Move.from_uci(uci)
        us = board.turn
        if board.is_check():
            c["turns_in_check"] += 1
        else:
            found, by_sq, mate0 = duties(board, ids)
            c["turns"] += 1
            c["turns_standing_mate"] += 1 if mate0 else 0
            kinds_here = {k for _, k, _ in found}
            for k in kinds_here:
                c["turns_with_" + k] += 1
            if kinds_here - {"shield"}:
                c["turns_with_any"] += 1
            act = active[us]
            alive = set(ids)
            for key in list(act):
                if key in found:
                    continue
                uid, kind, vid = key
                n = act.pop(key)
                lengths[kind][min(n, MAX_LEN)] += 1
                by_piece[(kind, PIECE[kind_of_id[uid]], "spells")] += 1
                by_piece[(kind, PIECE[kind_of_id[uid]], "turns")] += n
                if uid not in alive:
                    why = "bound unit taken"
                elif vid >= 0 and vid not in alive:
                    why = "guarded unit taken"
                elif last_moved[us] == uid:
                    why = "bound unit moved"
                elif vid >= 0 and last_moved[us] == vid:
                    why = "guarded unit moved"
                else:
                    why = "another change"
                reasons[kind][why] += 1
            for key in found:
                kind = key[1]
                c["seen_" + kind] += 1
                if key in act:
                    c["carried_" + kind] += 1
                act[key] = act.get(key, 0) + 1
            n_legal = board.legal_moves.count()
            c["legal_moves"] += n_legal
            brk = breaking_moves(board, by_sq) if by_sq else {}
            quiet = []
            for mv, (cls, broken) in brk.items():
                group = "mate" if "mate" in broken else "material"
                c[f"breaking_{cls}_{group}"] += 1
                if cls == "quiet":
                    quiet.append((mv.uci(), group))
            if quiet:
                c["turns_with_quiet_breaking"] += 1
            if m in brk:
                cls, broken = brk[m]
                c[f"played_breaking_{cls}_{'mate' if 'mate' in broken else 'material'}"] += 1
            if quiet and rng.random() < 0.05:
                samples.append({"fen": board.fen(), "played": uci, "quiet": quiet})
        last_moved[us] = ids[m.from_square]
        step_ids(board, m, ids)
        board.push(m)
    for side in (chess.WHITE, chess.BLACK):
        for (uid, kind, vid), n in active[side].items():
            censored[kind][min(n, MAX_LEN)] += 1
    c["games"] += 1
    return {"c": c, "lengths": lengths, "censored": censored, "reasons": reasons, "by_piece": by_piece,
            "samples": samples[:2]}


def load_games(shard: int, n: int, min_elo: int, min_plies: int) -> list[str]:
    path = paths.records("lichess_2019-01", f"records_{shard:05d}.parquet")
    table = pq.read_table(path, columns=["white_elo", "black_elo", "n_plies", "moves"])
    out = []
    for w, b, p, mv in zip(table["white_elo"].to_pylist(), table["black_elo"].to_pylist(),
                           table["n_plies"].to_pylist(), table["moves"].to_pylist()):
        if w >= min_elo and b >= min_elo and p >= min_plies:
            out.append(mv)
            if len(out) == n:
                break
    return out


def share_at_least(cnt: Counter, k: int) -> float:
    total = sum(cnt.values())
    return sum(v for n, v in cnt.items() if n >= k) / total if total else 0.0


def median(cnt: Counter) -> int:
    total, run = sum(cnt.values()), 0
    for n in sorted(cnt):
        run += cnt[n]
        if run * 2 >= total:
            return n
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--min-plies", type=int, default=40)
    ap.add_argument("--out", default="duties.json")
    args = ap.parse_args()

    games = load_games(args.shard, args.games, args.min_elo, args.min_plies)
    print(f"OBS games {len(games)} shard {args.shard} both ratings at least {args.min_elo} plies at least {args.min_plies}", flush=True)
    t0 = time.time()
    c = Counter()
    lengths = {k: Counter() for k in KINDS}
    censored = {k: Counter() for k in KINDS}
    reasons = {k: Counter() for k in KINDS}
    by_piece = Counter()
    samples = []
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(one_game, list(enumerate(games)), chunksize=2), 1):
            c.update(r["c"])
            by_piece.update(r["by_piece"])
            samples.extend(r["samples"])
            for k in KINDS:
                lengths[k].update(r["lengths"][k])
                censored[k].update(r["censored"][k])
                reasons[k].update(r["reasons"][k])
            if i % 50 == 0 or i == len(games):
                print(f"progress games {i} of {len(games)} seconds {time.time() - t0:.0f}", flush=True)

    turns = c["turns"]
    print(f"OBS turns observed {turns} turns in check not observed {c['turns_in_check']} seconds {time.time() - t0:.0f}")
    print(f"OBS turns where the other side has a mate if we pass {c['turns_standing_mate']} share {c['turns_standing_mate'] / turns:.4f}")
    print(f"OBS turns with a duty other than shield {c['turns_with_any']} share {c['turns_with_any'] / turns:.4f}")
    for k in KINDS:
        seen, carried = c["seen_" + k], c["carried_" + k]
        ended = lengths[k]
        every = ended + censored[k]
        n_end, n_all = sum(ended.values()), sum(every.values())
        print(f"OBS kind {k} turns with one {c['turns_with_' + k]} share of turns {c['turns_with_' + k] / turns:.4f} "
              f"duties seen {seen} per turn {seen / turns:.3f} carried from the turn before {carried} share {carried / seen if seen else 0:.4f}")
        print(f"OBS kind {k} spells {n_all} ended {n_end} cut by the game's end {n_all - n_end} "
              f"mean own moves {sum(n * v for n, v in every.items()) / n_all if n_all else 0:.2f} median {median(every)} "
              f"share at least 2 {share_at_least(every, 2):.4f} at least 3 {share_at_least(every, 3):.4f} "
              f"at least 5 {share_at_least(every, 5):.4f} at least 10 {share_at_least(every, 10):.4f}")
        tot = sum(reasons[k].values())
        if tot:
            print(f"OBS kind {k} ended by " + " ; ".join(f"{w} {v / tot:.4f}" for w, v in reasons[k].most_common()))
    for k in ("mate", "guard", "block"):
        for p in PIECE.values():
            s, t = by_piece[(k, p, "spells")], by_piece[(k, p, "turns")]
            if s:
                print(f"OBS kind {k} bound unit {p} ended spells {s} mean own moves {t / s:.2f}")
    legal = c["legal_moves"]
    print(f"OBS legal moves {legal} per turn {legal / turns:.2f}")
    for group in ("mate", "material"):
        for cls in ("quiet", "check", "capture"):
            n, played = c[f"breaking_{cls}_{group}"], c[f"played_breaking_{cls}_{group}"]
            print(f"OBS breaking moves {group} {cls} {n} share of legal moves {n / legal:.5f} played {played} "
                  f"share of turns {played / turns:.5f}")
    print(f"OBS turns with a quiet breaking move {c['turns_with_quiet_breaking']} share {c['turns_with_quiet_breaking'] / turns:.4f}")

    out = paths.experiment("duty_persist", args.out)
    with open(out, "w") as fh:
        json.dump({"args": vars(args), "counts": dict(c),
                   "lengths": {k: dict(v) for k, v in lengths.items()},
                   "censored": {k: dict(v) for k, v in censored.items()},
                   "reasons": {k: dict(v) for k, v in reasons.items()},
                   "by_piece": {" ".join(k): v for k, v in by_piece.items()},
                   "samples": samples}, fh)
    print(f"wrote {out} samples {len(samples)}")


if __name__ == "__main__":
    main()
