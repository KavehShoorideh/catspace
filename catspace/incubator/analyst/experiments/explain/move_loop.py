"""THE MOVE LOOP: THEIR MOVE, WHAT STANDS, A STRIKE, THE PLAN HELD, THE MOVES THAT MEET IT, THE CHOICE (branch `explain`, 2026-12-24, stage S;
SYSTEM_SPEC 9, 'DERIVED FACTS', (28); Kaveh: "assessing my opponent's immediate move, make a belief about their goals, then check the threats
they made, then check for opportunities to strike that just opened up, update my own plans, then look through responses to their threats, and
pick one that advances my plans too, then make the best move", then "do it").

What it is: a second KIND of the player. The kind before it (`claim_player.Player`, kept and called here) reads a strike of its own, then the
safe moves, and lets a plan break ties among equal moves; it carries almost nothing from move to move and a plan can never give a unit up.
This kind goes in the order Kaveh said, each stage a piece that exists, and says each stage in words:
  (1) THEIR MOVE: what the other side just played (a taking, a check). Then IN WORDS (stage AE, 2026-12-24): what the vocabulary's rule text says
      of each side and the ends read off the two kings' frames, said before anything is searched.
  (2) WHAT STANDS AGAINST US, were we to pass: its mates at once (`cs_threats.frame_game`), and the most it wins by a tree of its own threats
      (the reader, `threat_reader.most_at_stake`, asked with the move passed).
  (3) THEIR GOAL, A BELIEF: the heaviest of (2). Nothing further of its plan is read here.
  (4) A STRIKE OF OURS: the reader's tree for us where it is worth more than the best safe move (`claim_player.tactic`).
  (5) THE PLAN HELD: the steps set at an earlier move are carried across the two moves played since (`cs_threats.steps_after`) and PROVEN AGAIN
      from here against every reply (`frame_game(by="proof")`); the step now asked carries its own moves left, one fewer after every move of
      ours that did not meet it, so that waiting is not "still won". Not proven: the step now asked is dropped and it is asked again (at most
      `DROPS` times), else the plan is lost and WHO SETS A PLAN is asked: THE DOOR `PLANNERS`: `none`; `given` (steps handed in at the start);
      `outside` (one line of the outside program cut into steps, `steps_of_line`; a teacher: the steps are proven by us or not held).
  (6) THE MOVES THAT MEET WHAT STANDS: each move by how it meets each mate that stands, and the ones refused with the reason.
  (7) THE CHOICE: the move of a plan that is PROVEN from here (it is forced against every reply, so it is played even where the reader counts
      it as giving a unit up, and that is said); else the choice of the kind before (its strike, else its quiet choice).
THE TWO FUNCTIONS (2026-12-24, stage T; SYSTEM_SPEC 9, 'DERIVED FACTS', (29); Kaveh: "let's have our analysis have basically two functions. One
function is to take a position in, the other function is to apply a legal move to a position ... we would have to know things about like 50
move rules"): `Analysis.take(fen)` takes a position in WITH NO KNOWLEDGE OF WHAT CAME BEFORE (the count of moves since a taking or a pawn's
move is the position's own; the positions seen before are not known, and that is said); `analysis.apply(move)` applies a legal move of either
side and CARRIES what is known: the moves played, so the count of fifty moves and a position come back are the rules' own; the plan each side
holds; what stood against a side at its last turn, so that what is NEW since is said. `analysis.read()` is the reading of the position now
(the stages above for the side to move), with two stages more: THE RULES' COUNT and WHAT IS NEW.
A MOVE IS ALWAYS AVAILABLE, AND THE TIME IS A LIMIT (2026-12-24, stage U; SYSTEM_SPEC 9, 'DERIVED FACTS', (30); Kaveh: "we should always have
some move available ... plot the move that is available versus time ... every 100 milliseconds we log what is the best move, and see how
quickly do we switch to the actual best move ... a good debug switch ... a time limit of some sort, either imposed by our opponent's move or
by the analysis of the clock ... analysis mode or game mode"). The stages are run cheapest first and each may REPLACE the move in hand: the
reader's best safe move, then a strike, then the choice of the kind before, then the move of a plan proven. `Turn.available` is every change:
(seconds since the reading began, the move, what gave it). `turn(b, limit=S)` is GAME MODE: the plan's proof is given what is left of S
seconds and stops there (a plan not proven in the time is KEPT, not dropped), and the move in hand is played; with no limit it is ANALYSIS
MODE and every stage runs to its end. THE DEBUG SWITCH `--trace MS` prints the move in hand at every MS milliseconds (read off the changes).
THE PLAN PROVEN IN PARTS (2026-12-24, stage V; SYSTEM_SPEC 9, 'DERIVED FACTS', (31); the trace of stage U: the proof was all or nothing, a
drawing move in hand for two minutes; Kaveh: "do it"). HOW THE PLAN COMES INTO THE HAND IS A DOOR, `HANDS`: `whole` is the kind before (the move
of the plan in hand only when every step is proven; kept; why not: nothing of the plan is in hand until the whole proof ends); `steps`, the kind
asked, proves the FIRST k steps for k = 1, 2, 4, ... (`ladder`) and then all of them, each a proof of its own by the same door
(`frame_game(by="proof", steps=steps[:k])`), and the move of each part proven goes into the hand at once, said as "k of n steps proven". A PART
PROVEN IS NOT A WIN PROVEN: it says the first k steps are forced against every reply and nothing of what follows; played at a limit of time it
rests on whoever set the plan for the rest, and that is said in the choice (`Turn.by` is `plan in part`). A part refuted, or the whole refuted,
takes the plan's move out of the hand again. The parts are proven afresh, nothing of one proof is kept for the next (the price is measured in
the plan note).
Takes: `python -m catspace.incubator.analyst.experiments.explain.move_loop [--planner outside|none] [--secs S] [--fuse N] [--moves N]
[--most N] [--limit S] [--trace MS] [--hand steps|whole] [--json] [<name> "<fen>" ...]`: the loop plays the side to move against the outside program (0.2 s a move) for
`--most` own moves at most; `--limit` seconds a move (game mode).
Gives: OBS lines, the stages of every move; it writes nothing. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
INVENTED numbers, an experiment's: the fuse of 400 probes for what stands, 150000 for a proof, 9 own moves a step, 2 drops, the teacher's 10 s,
the gain of 3 that ends a line, the ladder of parts (1, 2, 4, ... below half the steps).
THE READING AS A RECORD, PIECE BY PIECE (2026-12-25, stage AI; SYSTEM_SPEC 9, 'DERIVED FACTS', (45), (46); Kaveh: "piece by piece"): every
stage, as it ends, and every change of the move in hand is also an EVENT of the format `reading/1` (`reading.py`, the format's one home):
`turn(b, limit, on_event=f)` calls `f(event)` as the reading goes on, `Turn.events` keeps them, `Turn.record()` is their fold, the whole
record. `--json` prints each event as one line of JSON as it comes, and no OBS lines. The sentences are as before and are one field of a
stage; beside them the stage's moves, its own fields, and, where it was made from the one table, the names of the rows it rests on, the rows
and the words. TODAY ONLY THE STAGE `in words` IS MADE FROM THE TABLE; the others say `not from the table`, and that is what the record shows.
NOT IN IT, said: a belief about their goal beyond what stands at once; a plan of our own making; what is new since the last move (each stage
is read whole again); a plan kept after it is lost.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field

import chess
import chess.engine
import cs_threats
import numpy as np

from catspace.incubator.analyst.experiments.explain import claim_player as CP
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain import reading as RD
from catspace.incubator.analyst.experiments.explain import vocabulary as V
from catspace.incubator.analyst.experiments.threats import threat_reader as R

GIVEN = [("the rook puzzle after the king takes", "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1"),
         ("the queen sacrifice from the first move", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1")]
STANDS_FUSE, PROOF_FUSE, MOVES, DROPS, GAIN = 400, 150_000, 9, 2, 3
PLANNERS = ("outside", "given", "none")
HANDS = ("steps", "whole")
NOT_READ = ["a belief about their goal beyond what stands at once", "a plan of our own making (the steps come from a teacher's line or are given)",
            "what a quiet move does to the exchanges after it", "whether a king's step in a frame is a legal move as the turn stands; castling",
            "the count of fifty moves and a position come back, inside a proof"]


def ladder(n: int) -> list:
    """The parts of a plan of `n` steps proven before the whole: the first 1, 2, 4, ... steps, below half of them (INVENTED, the head)."""
    out, k = [], 1
    while 2 * k < n:
        out.append(k)
        k *= 2
    return out


@dataclass
class Turn:
    move: chess.Move
    stages: list = field(default_factory=list)   # (name, words, seconds)
    by: str = ""                                 # "plan", "plan in part", "strike", "quiet"
    available: list = field(default_factory=list)   # (seconds since the reading began, the move in its own writing, what gave it)
    events: list = field(default_factory=list)   # the same reading as events of `reading/1`, in the order they were sent

    def record(self) -> dict:
        """The whole record: the fold of the events (`reading.fold`, the one rule of the whole)."""
        return RD.fold(self.events)


def san_line(b: chess.Board, ucis: list) -> str:
    try:
        return b.variation_san([chess.Move.from_uci(u) if isinstance(u, str) else u for u in ucis])
    except Exception:
        return " ".join(map(str, ucis))


class Loop:
    """THE LOOP. `turn(b)` gives the move for the side to move of `b` and the stages said; the plan is held between calls."""

    def __init__(self, planner: str = "outside", steps: list | None = None, player: CP.Player | None = None, eng=None, secs: float = 10.0, fuse: int = PROOF_FUSE, moves: int = MOVES, hand: str = "steps"):
        assert planner in PLANNERS, planner
        assert hand in HANDS, hand
        self.hand = hand
        self.planner, self.player, self.eng, self.secs, self.fuse, self.moves = planner, player, eng, secs, fuse, moves
        self.steps: list = list(steps or [])   # the plan held, said for the position `self.root`
        self.root: str | None = None           # the position the steps are said for, and how many moves the board had then
        self.at = 0
        self.asked = False                     # a planner is asked once after a plan is lost, not at every move

    def prove(self, fen: str, steps: list, seconds: float | None = None) -> dict:
        return cs_threats.frame_game(fen, fuse=self.fuse, scope="every", goals=["mate", f"gain:{GAIN}"], by="proof", moves=self.moves, steps=steps, seconds=seconds)

    def held(self, b: chess.Board, until: float | None = None, on_part=None) -> tuple[dict | None, str, tuple | None]:
        """(5): the plan carried and proven again; (the proof of the whole, the words, the part proven where the whole is not: (move, k, n)).
        `until`: the time by the clock past which nothing more is begun. `on_part(move, k, n)` is called as each part is proven (the kind
        `steps` of `HANDS`); a part is given back only where nothing refuted the plan past it (the time ran out)."""
        fen, words, part = b.fen(), [], None
        left = lambda: None if until is None else until - time.time()
        if self.steps and self.root:
            try:
                self.steps = cs_threats.steps_after(self.root, self.steps, [m.uci() for m in b.move_stack[self.at:]])
            except ValueError as e:
                words.append(f"the plan is lost: {e}")
                self.steps = []
            self.root, self.at = fen, len(b.move_stack)
        if not self.steps and self.planner == "given" and self.root is None:
            words.append("no steps were given")
        if not self.steps and self.planner == "outside" and not self.asked and self.eng is not None and until is not None and left() < 2 * self.secs:
            words.append(f"no time to ask for a plan ({max(left(), 0):.1f} s left, the teacher takes {self.secs:.0f} s)")
        elif not self.steps and self.planner == "outside" and not self.asked and self.eng is not None:
            self.asked = True
            info = self.eng.analyse(b, chess.engine.Limit(time=self.secs))
            line = [m.uci() for m in info.get("pv", [])]
            self.steps = cs_threats.steps_of_line(fen, line)
            self.root, self.at = fen, len(b.move_stack)
            words.append(f"a plan asked of the teacher ({self.secs:.0f} s, its line {len(line)} moves, cut into {len(self.steps)} steps): {self.steps}")
        if self.root is None:
            self.root, self.at = fen, len(b.move_stack)
        for drop in range(DROPS + 1):
            if not self.steps:
                return None, "; ".join(words) or "no plan is held", None
            # THE COUNT FALLS (traced on the first game played, the rook puzzle: a proof found afresh at each move has its whole count again, so
            # a waiting move stayed "proven" and the position came back for ever): the step now asked carries its own moves left, set when
            # it is first asked and one fewer after every move of ours that did not meet it (`steps_after`)
            if "@" not in self.steps[0]:
                self.steps[0] = f"{self.steps[0]}@{self.moves}"
            if until is not None and left() <= 0:
                return None, "; ".join(words + ["no time left to prove the plan; it is kept"]), part
            # THE PARTS (the kind `steps`): the first k steps proven, the move of each into the hand; a part not proven ends the ladder and
            # the whole is asked, which says why and drops
            n, t0 = len(self.steps), time.time()
            for k in ladder(n) if self.hand == "steps" and drop == 0 else []:
                g = self.prove(fen, self.steps[:k], left())
                if g["won_in"] is None:
                    if until is not None and left() <= 0:
                        return None, "; ".join(words + [f"the first {k} of {n} steps were not proven in the time given ({g['positions']} probes); the plan is kept"]), part
                    part = None
                    break
                part = (chess.Move.from_uci(g["chosen"]), k, n)
                words.append(f"the first {k} of {n} steps proven at {time.time() - t0:.1f} s, by {b.san(part[0])} ({g['positions']} probes)")
                if on_part is not None:
                    on_part(*part)
                if until is not None and left() <= 0:
                    return None, "; ".join(words + ["no time left for the rest; the plan is kept"]), part
            g = self.prove(fen, self.steps, left())
            if g["won_in"] is None and until is not None and left() <= 0:
                return None, "; ".join(words + [f"the plan was not proven in the time given ({g['positions']} probes); it is kept"]), part
            if g["won_in"] is not None:
                self.asked = False
                words.append(f"the plan stands, {len(self.steps)} steps left, the one now asked `{self.steps[0]}`: proven from here against every reply, the end within {g['won_in']} own moves ({g['positions']} probes)")
                return g, "; ".join(words), None
            part = None
            words.append(f"`{self.steps[0]}` is not forced from here ({'the fuse met' if g['fused'] else g['refuted_why']})" + (", dropped" if drop < DROPS else ""))
            self.steps = self.steps[1:] if drop < DROPS else []
        words.append("the plan is lost")
        return None, "; ".join(words), None

    def turn(self, b: chess.Board, limit: float | None = None, on_event=None, around=None, rules: dict | None = None) -> Turn:
        """`on_event(event)`: called with each event of `reading/1` as it is made. `around(event) -> [events]`: a caller that says stages of
        its own beside these (`Analysis.read`) gives the events to send in place of one. `rules`: the rules' count as fields, where known."""
        fen, out, began, avail, ev = b.fen(), [], time.time(), [], []
        until = None if limit is None else began + limit

        def emit(e: dict) -> None:
            for x in (around(e) if around is not None else [e]):
                ev.append(x)
                if on_event is not None:
                    on_event(x)

        def have(move: chess.Move, by: str) -> None:
            if not avail or avail[-1][1] != b.san(move):
                avail.append((time.time() - began, b.san(move), by))
                emit(RD.available(avail[-1][0], RD.move(b, move), by))

        def stage(name, t0, said, /, **more):
            out.append((name, said, time.time() - t0))
            emit(RD.stage(name, out[-1][2], said, **more))

        def done(move: chess.Move, by: str) -> Turn:
            emit(RD.end(RD.move(b, move), by))
            return Turn(move, out, by, avail, ev)

        emit(RD.begin(b, limit, rules, NOT_READ))

        # (1) their move
        t = time.time()
        if b.move_stack:
            last = b.pop()
            what, mv, took = b.san(last) + (", a taking" if b.is_capture(last) else ""), RD.move(b, last), b.is_capture(last)
            b.push(last)
            stage("their move", t, what + (", a check" if b.is_check() else ""), moves=[mv], taking=took, check=b.is_check())
        else:
            stage("their move", t, "none yet")
        # (1b) IN WORDS (stage AE, then AF; SYSTEM_SPEC 9, 'DERIVED FACTS', (41), (42)): the first reading, before anything is searched, said by
        # the door `vocabulary.SAY`: of each side, the facts read of its king (the one table of questions, `cs_threats.facts`) and what each
        # rests on, in the words of the vocabulary; a known concept is said only where a fact rests on it. Said; nothing is chosen by it yet.
        t = time.time()
        us, them = V.said_with(fen, b.turn), V.said_with(fen, not b.turn)
        names = list(dict.fromkeys(n for _, ns in us + them for n in ns))
        under = V.rows_under(fen, names)
        stage("in words", t, f"of us: {'; '.join(w for w, _ in us)} | of them: {'; '.join(w for w, _ in them)}", facts=names, rows=under,
              words=V.words_for({r["kind"] for r in under.values()}), of_us=[{"text": w, "facts": ns} for w, ns in us], of_them=[{"text": w, "facts": ns} for w, ns in them])
        # A MOVE IN HAND FROM THE START: any legal move, before anything is read; then the reader's best safe move
        have(next(iter(b.legal_moves)), "the first legal move, nothing read yet")
        rows = R.safe_moves(b.copy(stack=False))
        best = max(own - theirs for _, own, theirs, *_ in rows)
        have(b.parse_san(max(rows, key=lambda r: r[1] - r[2])[0]), "the reader's best safe move")
        # (2) what stands against us, were we to pass
        t = time.time()
        g = cs_threats.frame_game(fen, fuse=STANDS_FUSE, scope="every")
        passed = b.copy(stack=False)
        mates, stake, line = [], 0, []
        if not b.is_check():
            passed.push(chess.Move.null())
            mates = [passed.san(chess.Move.from_uci(u)) for u in g["threats"]]
            stake, _, line, _ = R.most_at_stake(passed.copy(stack=False), passed.turn)
        stands = ([f"it mates by {', '.join(mates)}"] if mates else []) + ([f"it wins {stake} by {san_line(passed, line)}"] if stake > 0 and not mates else [])
        stage("what stands", t, "we are in check" if b.is_check() else "; ".join(stands) or "nothing at once", moves=[] if b.is_check() else [RD.move(passed, u) for u in g["threats"]],
              in_check=b.is_check(), stake=stake, line=[str(u) for u in line])
        # (3) their goal, a belief
        stage("their goal", time.time(), "to mate" if mates else f"to win {stake}" if stake > 0 else "none read (only what stands at once is read)", goal="mate" if mates else "gain" if stake > 0 else None, stake=stake)
        # (4) a strike of ours
        t = time.time()
        got = CP.tactic(b, best)
        stage("a strike of ours", t, f"{b.san(got[0])} wins {got[1]} by {san_line(b, got[3])}" if got else "none above the best safe move",
              moves=[RD.move(b, got[0])] if got else [], gain=got[1] if got else 0, line=[str(u) for u in got[3]] if got else [], best_safe=best)
        if got:
            have(got[0], "a strike of ours")
        # the choice of the kind before, in hand before the plan is asked (the plan's proof is the long stage)
        c = self.player.choose(b) if self.player is not None else None
        if c is not None:
            have(c.move, "the kind before: " + ("its strike" if c.forced else "its quiet choice"))
        # (5) the plan held
        t = time.time()
        before = avail[-1]
        proof, words, part = self.held(b, until, lambda m, k, n: have(m, f"the plan, {k} of {n} steps proven"))
        stage("the plan", t, words, steps=list(self.steps), proven="whole" if proof is not None else "part" if part is not None else "none",
              part=None if part is None else {"steps_proven": part[1], "steps": part[2]})
        if proof is None and part is None and avail[-1][1] != before[1]:
            # a part was in hand and the plan was refuted past it: the plan's move leaves the hand
            avail.append((time.time() - began, before[1], "the plan refuted past the part proven; back to " + before[2]))
            emit(RD.available(avail[-1][0], RD.move(b, b.parse_san(before[1])), avail[-1][2]))
        # (6) the moves that meet what stands
        t = time.time()
        meets, refused = {}, {}
        for m in g["moves"]:
            s = b.san(chess.Move.from_uci(m["uci"]))
            for _, how in m["meets"]:
                meets.setdefault(how, []).append(s)
            if m["comes_to"].startswith("not held"):
                refused.setdefault(m["comes_to"][10:].split(";")[0], []).append(s)
        said = [f"{', '.join(v)} ({how})" for how, v in meets.items()] + [f"refused, {why}: {', '.join(v)}" for why, v in refused.items()]
        stage("the moves that meet it", t, "; ".join(said) or "nothing stands, every move is open", meets=meets, refused=refused)
        # (7) the choice
        t = time.time()
        if proof is not None:
            move = chess.Move.from_uci(proof["chosen"])
            row = next(((own, theirs) for s, own, theirs, *_ in rows if b.parse_san(s) == move), None)
            short = "" if row is None or row[0] - row[1] >= best else f"; the reader alone counts it {best - (row[0] - row[1])} below its best move, and the proof overrides that"
            stage("the choice", t, f"{b.san(move)}, the move of the plan{short}", moves=[RD.move(b, move)])
            have(move, "the plan, proven")
            return done(move, "plan")
        if part is not None:
            move, k, n = part
            stage("the choice", t, f"{b.san(move)}, the move of the plan IN PART: the first {k} of its {n} steps are proven against every reply, the rest is not proven and rests on who set the plan", moves=[RD.move(b, move)])
            return done(move, "plan in part")
        if c is not None:
            why = f"the strike, {c.forced[0]} at stake" if c.forced else "the one best safe move" if c.equal == 1 else f"among {c.equal} equal moves by {[r for r, _ in c.reasons]}"
            stage("the choice", t, f"{b.san(c.move)}, by the kind before: {why}", moves=[RD.move(b, c.move)], equal=c.equal)
            return done(c.move, "strike" if c.forced else "quiet")
        if got:
            # no player was given: the strike in hand is the move played (the move played is always the move in hand)
            stage("the choice", t, f"{b.san(got[0])}, the strike (no player was given)", moves=[RD.move(b, got[0])])
            return done(got[0], "strike")
        san, own, theirs, *_ = max(rows, key=lambda r: r[1] - r[2])
        stage("the choice", t, f"{san}, the first of the reader's best safe moves (no player was given)", moves=[RD.move(b, b.parse_san(san))])
        return done(b.parse_san(san), "quiet")


class Analysis:
    """THE TWO FUNCTIONS (the head): `take` a position in, `apply` a legal move to it; `read` says the position now."""

    def __init__(self, board: chess.Board, known: bool, **loop):
        self.board, self.known, self.args = board, known, loop
        self.loops: dict = {}     # the loop of each side, with the plan it holds
        self.stood: dict = {}     # what stood against each side at its last turn
        self.now: Turn | None = None

    @classmethod
    def take(cls, fen: str, **loop) -> "Analysis":
        """FUNCTION ONE: a position, with no knowledge of what came before it."""
        return cls(chess.Board(fen), False, **loop)

    def apply(self, move: chess.Move | str) -> "Analysis":
        """FUNCTION TWO: a legal move of the side to move applied; what is known is carried."""
        m = move if isinstance(move, chess.Move) else chess.Move.from_uci(move)
        if m not in self.board.legal_moves:
            raise ValueError(f"`{m.uci()}` is not a legal move of the position")
        self.board.push(m)
        self.now = None
        return self

    def counts(self) -> dict:
        """The rules' count as fields (the record's `position.rules`)."""
        b = self.board
        return {"moves_since_taking_or_pawn_move": b.halfmove_clock, "times_seen": 3 if b.is_repetition(3) else 2 if b.is_repetition(2) else 1, "history_known": self.known,
                "moves_applied": len(b.move_stack), "mated": b.is_checkmate(), "no_move_draw": b.is_stalemate(), "draw_claimable": bool(b.can_claim_fifty_moves() or b.is_repetition(3))}

    def rules(self) -> str:
        b = self.board
        seen = 3 if b.is_repetition(3) else 2 if b.is_repetition(2) else 1
        said = [f"{b.halfmove_clock} moves of either side since a taking or a pawn's move, a draw may be claimed at 100", f"this position seen {seen} time{'s' if seen > 1 else ''}"]
        if not self.known:
            said.append(f"the positions before the one taken in are not known ({len(b.move_stack)} moves applied since)")
        if b.is_checkmate():
            said.append("the side to move is mated")
        elif b.is_stalemate():
            said.append("the side to move has no move, a draw")
        elif b.can_claim_fifty_moves() or b.is_repetition(3):
            said.append("A DRAW MAY BE CLAIMED NOW")
        return "; ".join(said)

    def read(self, limit: float | None = None, on_event=None) -> Turn:
        """The reading of the position now, for the side to move; `limit` seconds: game mode (the head). `on_event`: each event of
        `reading/1` as it is made; the two stages said here (the rules' count, what is new) are sent in their places."""
        if self.now is not None:
            return self.now
        b, side = self.board, self.board.turn
        counts = self.counts()
        if b.is_game_over():
            ev = [RD.begin(b, limit, counts, NOT_READ), RD.stage("the rules' count", 0.0, self.rules(), **counts), RD.end(None, "over")]
            for e in ev:
                if on_event is not None:
                    on_event(e)
            self.now = Turn(chess.Move.null(), [("the rules' count", self.rules(), 0.0)], "over", [], ev)
            return self.now
        loop = self.loops.setdefault(side, Loop(**self.args))
        before, late = self.stood.get(side), {}
        new_of = lambda stands: "nothing was read before" if before is None else "nothing" if stands == before else f"{stands} (at our last turn: {before})"
        unread = "; the plan's proof does not read this count"

        def around(e: dict) -> list:
            # the two stages of the analysis, sent where they stand: the count first, what is new after what stands; the count said again
            # (a stage said again replaces, `reading.py`) once the plan is known to be proven, since the proof does not read it
            if e["event"] == "begin":
                return [e, RD.stage("the rules' count", 0.0, self.rules(), **counts)]
            if e["event"] == "stage" and e["name"] == "what stands":
                return [e, RD.stage("what is new", 0.0, new_of(e["text"]), since_our_last_turn=before)]
            if e["event"] == "stage" and e["name"] == "the plan" and "proven from here" in e["text"]:
                late["count"] = RD.stage("the rules' count", 0.0, self.rules() + unread, **counts)
            if e["event"] == "end" and late:
                return [late["count"], e]
            return [e]

        turn = loop.turn(b, limit, on_event, around, counts)
        stands = next(w for n, w, _ in turn.stages if n == "what stands")
        new = new_of(stands)
        self.stood[side] = stands
        # the proof does not read the count of fifty moves: said where the end it proves may fall past it
        plan = next(w for n, w, _ in turn.stages if n == "the plan")
        at = next(i for i, (n, _, _) in enumerate(turn.stages) if n == "what stands") + 1
        turn.stages = [("the rules' count", self.rules() + ("; the plan's proof does not read this count" if "proven from here" in plan else ""), 0.0), *turn.stages[:at], ("what is new", new, 0.0), *turn.stages[at:]]
        self.now = turn
        return turn


def main(argv: list[str]) -> None:
    planner, secs, fuse, moves, most, limit, trace, hand, as_json = "outside", 10.0, PROOF_FUSE, MOVES, 60, None, None, "steps", False
    while argv and argv[0].startswith("--"):
        if argv[0] == "--json":
            as_json, argv = True, argv[1:]
            continue
        if argv[0] == "--planner":
            planner = argv[1]
        elif argv[0] == "--secs":
            secs = float(argv[1])
        elif argv[0] == "--fuse":
            fuse = int(argv[1])
        elif argv[0] == "--moves":
            moves = int(argv[1])
        elif argv[0] == "--most":
            most = int(argv[1])
        elif argv[0] == "--limit":
            limit = float(argv[1])
        elif argv[0] == "--trace":
            trace = int(argv[1])
        elif argv[0] == "--hand":
            hand = argv[1]
        argv = argv[2:]
    player = CP.Player(np.array(CP.learn(CP.learning_rows(), L.PLAYER_FAMILY)))
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    try:
        eng.configure({"Threads": 8, "Hash": 512})
        for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
            a, t0, by = Analysis.take(fen, planner=planner, player=player, eng=eng, secs=secs, fuse=fuse, moves=moves, hand=hand), time.time(), {}
            b = a.board
            for n in range(1, most + 1):
                if b.is_game_over():
                    break
                turn = a.read(limit, (lambda e: print(json.dumps(e), flush=True)) if as_json else None)
                by[turn.by] = by.get(turn.by, 0) + 1
                if as_json:
                    a.apply(turn.move)
                    if not b.is_game_over():
                        a.apply(eng.play(b, chess.engine.Limit(time=0.2)).move)
                    continue
                print(f"OBS move_loop `{name}`, own move {n}: {b.san(turn.move)} ({sum(s for _, _, s in turn.stages):.1f} s)")
                print(f"OBS move_loop `{name}`, own move {n}:    the move in hand over time: " + "; ".join(f"from {t:.1f} s {m} ({why})" for t, m, why in turn.available))
                if trace:
                    # THE DEBUG SWITCH: the move in hand at every `trace` milliseconds, read off the changes
                    total, at, i, runs = sum(s for _, _, s in turn.stages), 0.0, -1, []
                    while at <= total + 1e-9:
                        while i + 1 < len(turn.available) and turn.available[i + 1][0] <= at:
                            i += 1
                        m = turn.available[i][1] if i >= 0 else "none"
                        if runs and runs[-1][0] == m:
                            runs[-1][1] += 1
                        else:
                            runs.append([m, 1])
                        at += trace / 1000
                    print(f"OBS move_loop `{name}`, own move {n}:    sampled every {trace} ms: " + ", ".join(f"{m} x{k}" for m, k in runs) + f"; the move played in hand for good from {turn.available[-1][0]:.1f} s")
                for stage, words, s in turn.stages:
                    print(f"OBS move_loop `{name}`, own move {n}:    {stage}: {words}" + (f" [{s:.1f} s]" if s >= 0.1 else ""))
                a.apply(turn.move)
                if b.is_game_over():
                    break
                a.apply(eng.play(b, chess.engine.Limit(time=0.2)).move)
            if as_json:
                continue
            print(f"OBS move_loop `{name}` (planner {planner}, hand {hand}, {'analysis mode' if limit is None else f'game mode, {limit:.0f} s a move'}): {b.result(claim_draw=True)} after {(len(b.move_stack) + 1) // 2} own moves, {'mate' if b.is_checkmate() else 'no mate'}; moves chosen by {by}; {time.time() - t0:.1f} s; the game: {chess.Board(fen).variation_san(b.move_stack)}")
    finally:
        eng.quit()


if __name__ == "__main__":
    main(sys.argv[1:])
