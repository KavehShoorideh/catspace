"""THE ENGINE BEHIND UCI (2026-12-27, roadmap item R11; SYSTEM_SPEC 1, 'THE NORTH STAR AND THE TWO MEASURES': strength is measured over
whole games; 9, 'DERIVED FACTS', (61)).

What it is: a shell that speaks the protocol other chess programs and match runners speak, around THE engine (`engine()`), and nothing
else: it calls `Engine.take`, `Session.apply` and `Session.read`. It decides nothing itself.

    python -m catspace.engine.uci            then, on its input: uci, isready, ucinewgame, position, go, quit

  `position startpos|fen <fen> [moves ...]`   the position with its past. Where the moves given continue the game the shell holds, the
        new moves are applied to the session it holds, so that what was read is carried; else the position is taken in afresh.
  `go [movetime MS] [wtime MS btime MS winc MS binc MS]`   one reading, then `bestmove`. The reading ENDS BY ITSELF; the time is only a
        limit: `movetime`, else a share of the clock (`SHARE` of what is left, with the increment), else `interface.SECONDS`.
  Before `bestmove`, one line `info string questions Q positions P seconds S`: the questions the reading asked, the positions the lambda
        search made for it, the seconds it took. A match runner reads the count of a decision from that line (`measure.py`, the part `match`).
  A position where the game is over, or a reading that gives no move: `bestmove 0000`.
Takes: lines of the protocol on its input. Gives: lines on its output; everything else the engine prints goes to the error stream.
Who calls: a match runner or a front end (`measure.py` through python-chess); `tests/test_uci.py`.
NOT THIS FILE: `catspace/deployment/server/uci_engine.py` (the script `catspace-uci`) is the shell of the older engine of the summer
(the field and its search, the end-to-end approach `bootstrap_mate`) and of its container; it is left as it is.
INVENTED, named: `SHARE`, one thirtieth of the clock a move. NOT IN IT, said: pondering, options, `stop` during a reading (a reading is
well under a second), the count of positions the planner's own reading makes.
"""
from __future__ import annotations

import sys
import time

import chess

NAME = "catspace engine (the loop by questions)"
SHARE = 30   # INVENTED (the head)


def info_line(questions: int, positions: int, seconds: float, plan: float = 0.0) -> str:
    """`plan`: the seconds of the decision that were the plan and its execution (roadmap R21: the planner's own reading makes
    positions the count of the lambda search does not hold, so its share of the time is said beside it)."""
    return f"info string questions {questions} positions {positions} seconds {seconds:.4f} plan {plan:.4f}"


def read_info(text: str) -> dict | None:
    """The counts of a decision from the line `info_line` wrote (a match runner's side of it). Not such a line: None."""
    w = text.split()
    if len(w) in (6, 8) and w[0] == "questions" and w[2] == "positions" and w[4] == "seconds" and (len(w) == 6 or w[6] == "plan"):
        return {"questions": int(w[1]), "positions": int(w[3]), "seconds": float(w[5]), "plan": float(w[7]) if len(w) == 8 else 0.0}
    return None


# THE KINDS A RUNNER MAY NAME (`setoption`): the option of `engine()` and its kinds, the first the one asked with no option.
KINDS = {"planner": ("advice", "none", "wishes", "held", "shown", "steps"), "again": ("promise_spent", "blind"), "further": ("hand_three", "two_moves", "both_three"), "taking": ("taken", "taken_pure", "taken_max", "taken_sum", "stake"), "standing": ("as_promising", "not_shown_worse")}


class Shell:
    """The state of the shell: the engine, the session it holds and the moves that led to it. `handle(line) -> lines to say`."""

    def __init__(self):
        self.engine, self.session, self.root, self.moves, self.refused = None, None, chess.STARTING_FEN, [], False
        self.options: dict = {}   # the kinds named by `setoption`; none: the engine with no option

    def _option(self, words: list) -> None:
        """`setoption name <option> value <kind>`: a kind of the engine named by the runner (R18's leftover, done 2026-12-27). The
        engine is made again and the session dropped; a wrong option or kind is an error said on the stream."""
        from catspace.engine import engine
        from catspace.engine.interface import DEFAULT
        name, value = words[words.index("name") + 1].lower(), words[words.index("value") + 1]
        if name not in KINDS or value not in KINDS[name]:
            raise ValueError(f"no option `{name}` with the kind `{value}`: {KINDS}")
        self.options[name] = value
        self.engine, self.session, self.moves = engine(DEFAULT, **self.options), None, []

    def _position(self, words: list) -> None:
        from catspace.engine import engine
        from catspace.engine.interface import DEFAULT
        self.engine = self.engine or engine(DEFAULT, **self.options)
        if words[:1] == ["startpos"]:
            root, rest = chess.STARTING_FEN, words[1:]
        elif words[:1] == ["fen"]:
            cut = words.index("moves") if "moves" in words else len(words)
            root, rest = " ".join(words[1:cut]), words[cut:]
        else:
            raise ValueError("position startpos|fen <fen> [moves ...]")
        moves = rest[1:] if rest[:1] == ["moves"] else []
        try:
            if self.session is not None and root == self.root and moves[:len(self.moves)] == self.moves:
                for u in moves[len(self.moves):]:   # the game goes on: what was read is carried
                    self.session.apply(u)
            else:
                self.session = self.engine.take(root, moves)
        except Exception:   # a position that cannot be taken (a move not legal, a FEN not one): nothing is held, so that the next
            self.session, self.root, self.moves, self.refused = None, chess.STARTING_FEN, [], True   # `go` cannot answer for an older position
            raise
        self.root, self.moves, self.refused = root, list(moves), False

    def _limit(self, words: list) -> float:
        from catspace.engine.interface import SECONDS
        num = lambda k: float(words[words.index(k) + 1]) / 1000.0 if k in words else None
        if num("movetime") is not None:
            return num("movetime")
        side = "w" if self.session.white_to_move else "b"
        if num(side + "time") is not None:
            return max(0.05, num(side + "time") / SHARE + (num(side + "inc") or 0.0))
        return SECONDS

    def _go(self, words: list) -> list:
        from catspace.engine import lambda_search as LS
        from catspace.engine import right_trace as RT
        if self.session is None and self.refused:
            raise ValueError("no position is held: the last `position` was refused")
        if self.session is None:
            self._position(["startpos"])
        if self.session.over:
            return ["bestmove 0000"]
        from catspace.engine import budget as BG
        BG.check("the shell")   # a shell that has grown past its budget stops; the runner sees its engine gone and counts the game broken
        made, t0 = LS.MADE[0], time.time()
        rec = self.session.read(self._limit(words))
        move = (rec["move"] or {}).get("uci")
        plan = sum(s["seconds"] for s in rec["stages"] if s["data"].get("slot") in ("plan", "execute"))
        return [info_line(len(RT.trace(rec)), LS.MADE[0] - made, time.time() - t0, plan), f"bestmove {move or '0000'}"]

    def handle(self, line: str) -> list:
        words = line.split()
        if not words:
            return []
        if words[0] == "uci":
            return [f"id name {NAME}", "id author catspace"] + [f"option name {k} type combo default {v[0]} " + " ".join(f"var {x}" for x in v) for k, v in KINDS.items()] + ["uciok"]
        if words[0] == "isready":
            return ["readyok"]
        if words[0] == "ucinewgame":
            self.session, self.moves, self.refused = None, [], False
            return []
        if words[0] == "setoption":
            self._option(words[1:])
            return []
        if words[0] == "position":
            self._position(words[1:])
            return []
        if words[0] == "go":
            return self._go(words[1:])
        return []   # anything else of the protocol is passed over, as the protocol asks


def main() -> int:
    out, sys.stdout = sys.stdout, sys.stderr   # what the engine prints must not enter the protocol's stream
    shell = Shell()
    for line in sys.stdin:
        if line.strip() == "quit":
            break
        try:
            said = shell.handle(line)
        except MemoryError as e:   # over the budget (`budget.py`): said, and the shell ends, so the runner sees its engine gone
            out.write(f"info string error {repr(e)[:200]}\n")
            out.flush()
            return 1
        except Exception as e:   # said, not hidden; a `go` is still answered, with no move, so that a runner does not wait for ever
            said = [f"info string error {repr(e)[:200]}"] + (["bestmove 0000"] if line.split()[:1] == ["go"] else [])
        for s in said:
            out.write(s + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
