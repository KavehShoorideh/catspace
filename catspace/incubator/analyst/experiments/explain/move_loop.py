"""THE MOVE LOOP: THEIR MOVE, WHAT STANDS, A STRIKE, THE PLAN HELD, THE MOVES THAT MEET IT, THE CHOICE (branch `explain`, 2026-12-24, stage S;
SYSTEM_SPEC 9, 'DERIVED FACTS', (28); Kaveh: "assessing my opponent's immediate move, make a belief about their goals, then check the threats
they made, then check for opportunities to strike that just opened up, update my own plans, then look through responses to their threats, and
pick one that advances my plans too, then make the best move", then "do it").

What it is: a second KIND of the player. The kind before it (`claim_player.Player`, kept and called here) reads a strike of its own, then the
safe moves, and lets a plan break ties among equal moves; it carries almost nothing from move to move and a plan can never give a unit up.
This kind goes in the order Kaveh said, each stage a piece that exists, and says each stage in words:
  (1) THEIR MOVE: what the other side just played (a taking, a check).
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
Takes: `python -m catspace.incubator.analyst.experiments.explain.move_loop [--planner outside|none] [--secs S] [--fuse N] [--moves N]
[--most N] [<name> "<fen>" ...]`: the loop plays the side to move against the outside program (0.2 s a move) for `--most` own moves at most.
Gives: OBS lines, the stages of every move; it writes nothing. Who calls: a person; `docs/ANALYST_PLAN.md` quotes its lines.
INVENTED numbers, an experiment's: the fuse of 400 probes for what stands, 150000 for a proof, 9 own moves a step, 2 drops, the teacher's 10 s,
the gain of 3 that ends a line.
NOT IN IT, said: a belief about their goal beyond what stands at once; a plan of our own making; what is new since the last move (each stage
is read whole again); a plan kept after it is lost.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import chess
import chess.engine
import cs_threats
import numpy as np

from catspace.incubator.analyst.experiments.explain import claim_player as CP
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R

GIVEN = [("the rook puzzle after the king takes", "8/8/B6B/8/7K/p7/1p6/bk6 w - - 0 1"),
         ("the queen sacrifice from the first move", "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1")]
STANDS_FUSE, PROOF_FUSE, MOVES, DROPS, GAIN = 400, 150_000, 9, 2, 3
PLANNERS = ("outside", "given", "none")


@dataclass
class Turn:
    move: chess.Move
    stages: list = field(default_factory=list)   # (name, words, seconds)
    by: str = ""                                 # "plan", "strike", "quiet"


def san_line(b: chess.Board, ucis: list) -> str:
    try:
        return b.variation_san([chess.Move.from_uci(u) if isinstance(u, str) else u for u in ucis])
    except Exception:
        return " ".join(map(str, ucis))


class Loop:
    """THE LOOP. `turn(b)` gives the move for the side to move of `b` and the stages said; the plan is held between calls."""

    def __init__(self, planner: str = "outside", steps: list | None = None, player: CP.Player | None = None, eng=None, secs: float = 10.0, fuse: int = PROOF_FUSE, moves: int = MOVES):
        assert planner in PLANNERS, planner
        self.planner, self.player, self.eng, self.secs, self.fuse, self.moves = planner, player, eng, secs, fuse, moves
        self.steps: list = list(steps or [])   # the plan held, said for the position `self.root`
        self.root: str | None = None           # the position the steps are said for, and how many moves the board had then
        self.at = 0
        self.asked = False                     # a planner is asked once after a plan is lost, not at every move

    def prove(self, fen: str, steps: list) -> dict:
        return cs_threats.frame_game(fen, fuse=self.fuse, scope="every", goals=["mate", f"gain:{GAIN}"], by="proof", moves=self.moves, steps=steps)

    def held(self, b: chess.Board) -> tuple[dict | None, str]:
        """(5): the plan carried and proven again; (the proof, the words)."""
        fen, words = b.fen(), []
        if self.steps and self.root:
            try:
                self.steps = cs_threats.steps_after(self.root, self.steps, [m.uci() for m in b.move_stack[self.at:]])
            except ValueError as e:
                words.append(f"the plan is lost: {e}")
                self.steps = []
            self.root, self.at = fen, len(b.move_stack)
        if not self.steps and self.planner == "given" and self.root is None:
            words.append("no steps were given")
        if not self.steps and self.planner == "outside" and not self.asked and self.eng is not None:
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
                return None, "; ".join(words) or "no plan is held"
            # THE COUNT FALLS (traced on the first game played, the rook puzzle: a proof found afresh at each move has its whole count again, so
            # a waiting move stayed "proven" and the position came back for ever): the step now asked carries its own moves left, set when
            # it is first asked and one fewer after every move of ours that did not meet it (`steps_after`)
            if "@" not in self.steps[0]:
                self.steps[0] = f"{self.steps[0]}@{self.moves}"
            g = self.prove(fen, self.steps)
            if g["won_in"] is not None:
                self.asked = False
                words.append(f"the plan stands, {len(self.steps)} steps left, the one now asked `{self.steps[0]}`: proven from here against every reply, the end within {g['won_in']} own moves ({g['positions']} probes)")
                return g, "; ".join(words)
            words.append(f"`{self.steps[0]}` is not forced from here ({'the fuse met' if g['fused'] else g['refuted_why']})" + (", dropped" if drop < DROPS else ""))
            self.steps = self.steps[1:] if drop < DROPS else []
        words.append("the plan is lost")
        return None, "; ".join(words)

    def turn(self, b: chess.Board) -> Turn:
        fen, out = b.fen(), []

        def stage(name, t0, words):
            out.append((name, words, time.time() - t0))

        # (1) their move
        t = time.time()
        if b.move_stack:
            last = b.pop()
            what = b.san(last) + (", a taking" if b.is_capture(last) else "")
            b.push(last)
            stage("their move", t, what + (", a check" if b.is_check() else ""))
        else:
            stage("their move", t, "none yet")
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
        stage("what stands", t, "we are in check" if b.is_check() else "; ".join(stands) or "nothing at once")
        # (3) their goal, a belief
        stage("their goal", time.time(), "to mate" if mates else f"to win {stake}" if stake > 0 else "none read (only what stands at once is read)")
        # (4) a strike of ours
        t = time.time()
        rows = R.safe_moves(b.copy(stack=False))
        best = max(own - theirs for _, own, theirs, *_ in rows)
        got = CP.tactic(b, best)
        stage("a strike of ours", t, f"{b.san(got[0])} wins {got[1]} by {san_line(b, got[3])}" if got else "none above the best safe move")
        # (5) the plan held
        t = time.time()
        proof, words = self.held(b)
        stage("the plan", t, words)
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
        stage("the moves that meet it", t, "; ".join(said) or "nothing stands, every move is open")
        # (7) the choice
        t = time.time()
        if proof is not None:
            move = chess.Move.from_uci(proof["chosen"])
            row = next(((own, theirs) for s, own, theirs, *_ in rows if b.parse_san(s) == move), None)
            short = "" if row is None or row[0] - row[1] >= best else f"; the reader alone counts it {best - (row[0] - row[1])} below its best move, and the proof overrides that"
            stage("the choice", t, f"{b.san(move)}, the move of the plan{short}")
            return Turn(move, out, "plan")
        if self.player is not None:
            c = self.player.choose(b)
            why = f"the strike, {c.forced[0]} at stake" if c.forced else "the one best safe move" if c.equal == 1 else f"among {c.equal} equal moves by {[r for r, _ in c.reasons]}"
            stage("the choice", t, f"{b.san(c.move)}, by the kind before: {why}")
            return Turn(c.move, out, "strike" if c.forced else "quiet")
        san, own, theirs, *_ = max(rows, key=lambda r: r[1] - r[2])
        stage("the choice", t, f"{san}, the first of the reader's best safe moves (no player was given)")
        return Turn(b.parse_san(san), out, "quiet")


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

    def read(self) -> Turn:
        """The reading of the position now, for the side to move."""
        if self.now is not None:
            return self.now
        b, side = self.board, self.board.turn
        if b.is_game_over():
            self.now = Turn(chess.Move.null(), [("the rules' count", self.rules(), 0.0)], "over")
            return self.now
        loop = self.loops.setdefault(side, Loop(**self.args))
        turn = loop.turn(b)
        stands = next(w for n, w, _ in turn.stages if n == "what stands")
        before = self.stood.get(side)
        new = "nothing was read before" if before is None else "nothing" if stands == before else f"{stands} (at our last turn: {before})"
        self.stood[side] = stands
        # the proof does not read the count of fifty moves: said where the end it proves may fall past it
        plan = next(w for n, w, _ in turn.stages if n == "the plan")
        turn.stages = [("the rules' count", self.rules() + ("; the plan's proof does not read this count" if "proven from here" in plan else ""), 0.0), *turn.stages[:2], ("what is new", new, 0.0), *turn.stages[2:]]
        self.now = turn
        return turn


def main(argv: list[str]) -> None:
    planner, secs, fuse, moves, most = "outside", 10.0, PROOF_FUSE, MOVES, 60
    while argv and argv[0].startswith("--"):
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
        argv = argv[2:]
    player = CP.Player(np.array(CP.learn(CP.learning_rows(), L.PLAYER_FAMILY)))
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    try:
        eng.configure({"Threads": 8, "Hash": 512})
        for name, fen in list(zip(argv[0::2], argv[1::2])) or GIVEN:
            a, t0, by = Analysis.take(fen, planner=planner, player=player, eng=eng, secs=secs, fuse=fuse, moves=moves), time.time(), {}
            b = a.board
            for n in range(1, most + 1):
                if b.is_game_over():
                    break
                turn = a.read()
                by[turn.by] = by.get(turn.by, 0) + 1
                print(f"OBS move_loop `{name}`, own move {n}: {b.san(turn.move)} ({sum(s for _, _, s in turn.stages):.1f} s)")
                for stage, words, s in turn.stages:
                    print(f"OBS move_loop `{name}`, own move {n}:    {stage}: {words}" + (f" [{s:.1f} s]" if s >= 0.1 else ""))
                a.apply(turn.move)
                if b.is_game_over():
                    break
                a.apply(eng.play(b, chess.engine.Limit(time=0.2)).move)
            print(f"OBS move_loop `{name}` (planner {planner}): {b.result(claim_draw=True)} after {(len(b.move_stack) + 1) // 2} own moves, {'mate' if b.is_checkmate() else 'no mate'}; moves chosen by {by}; {time.time() - t0:.1f} s; the game: {chess.Board(fen).variation_san(b.move_stack)}")
    finally:
        eng.quit()


if __name__ == "__main__":
    main(sys.argv[1:])
