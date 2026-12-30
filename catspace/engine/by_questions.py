"""THE LOOP BY QUESTIONS: TOPICS RAISED, A PROPOSER THAT GIVES OR WITHHOLDS ENERGY TOPIC BY TOPIC, A CHOICE (2026-12-25, stages AK, AL;
SYSTEM_SPEC 9, 'DERIVED FACTS', (47), (48), (49); Kaveh: "one iteration of the engine should therefore start with the lambda search of
order 0 and 1"; "the proposer should see all of the things that was raised, and then decide to spend its energy on whichever one ... or
decide not to spend any more energy"; "the not spending energy has to be on a per topic basis. So when none of the topics get any
energy at all, then we're done thinking").

What it is: the kind `by_questions` of the engine's loop (`interface.py`, `LOOPS`). ONE READING:
  (1) RAISE (the slot `threats`, kind `lambda`): the first look, `lambda_search.look`: both sides, orders 0 and 1, two own moves. Every
      row becomes a TOPIC: what must be met at once (`must_meet`), a move of theirs that pokes at something (`they_threaten`), a check
      of theirs (`they_check`), what we obtain at once (`can_take`), a move of ours that pokes at something (`we_threaten`), a check of
      ours (`we_check`); and one topic always: `our_moves`, what each move of ours gives up at once, which the choice needs.
      THE LOOK READS NO REPLIES (stage AM): a threat is only named, with what it pokes at; a check's stake is not read.
  (2) ROUNDS. Each round THE PROPOSER (the slot `propose`, a door `PROPOSERS`) gives EVERY topic its own word: `spend`, `wait`, or `no`
      with the reason. Then the topic told `spend` is asked its next question (the slot `ask`) and what was learned is kept on it.
      WHEN NO TOPIC IS TOLD `spend`, THE THINKING IS DONE. (A limit of time ends it too, and that is said.)
  (3) CHOOSE (the slot `choose`, kind `from_topics`): of the moves read, the one that keeps most: what it obtains at once, less what it
      gives up at once, less what they then force within a move where that was read; among equals what it forces; and how many moves
      are still its equals is said, since nothing read tells them apart. The topics it rests on are named. A move not read is not chosen.
THE QUESTIONS A TOPIC CAN BE ASKED, in order (`QUESTIONS`):
  what must be met:     `answers` (which of our legal moves meet it, and what each gives up at once); `returns` (after the moves that
                        meet it at the least cost: what they then force within a move). Settled when a move meets it and leaves nothing
                        forced. NOT BUILT, the question that follows where no legal move meets it: a regression from the threat's own
                        conditions to a move that removes one (Kaveh 2026-12-25: "either have an immediate reply in the legal moves that
                        we have, or ... a goal regression on how to address that threat").
  a threat or a check of theirs, were we to pass:  `holds` first (does a reply meet it once it is played: the lambda search WITH the
                        replies, asked here and not in the look). A reply meets it: settled, it can wait. Else `answers`, `returns`.
  a gain of ours:       `leaves` (after it: what they obtain at once). A threat or a check of ours: `holds` first, then `leaves`.
  `our_moves`:          `answers` over every move. Settled then.
THE PROPOSER, kind `plain` (a rule, the first kind; KEPT behind the door and no longer the default since stage AS. WHY NOT: it
  disproves and never proves; three questions of four it asks are wasted and the move it plays is not asked what follows it,
  SYSTEM_SPEC 9, (55), (56)). Topic by topic:
  `no`     it has no question left; or WHAT IS IN HAND ALREADY KEEPS AT LEAST WHAT IS AT STAKE ON IT (the stop rule of the older agenda,
           `discovery/agenda.py`: "the best claim's value is at least the stake of every open question"): for a gain, the move in hand
           nets as much; for a threat, the move in hand meets it and nothing forced follows.
  `spend`  it is the heaviest topic not told `no` (a threat against us before a gain of the same weight).
  `wait`   a heavier topic is open.
THE PROPOSER, kind `all` (stage AO): every topic is asked every question it has, the heaviest first; it tells `no` only where no
  question is left. NOT A WAY TO PLAY: it is the reading against which the bets of another kind are checked, since it holds the answer
  to every question that kind declined (`outcomes.py`). Why it is not the kind in use: it spends on everything, which is what a proposer
  is there to avoid.
THE PROPOSER, kind `listed` (stage AR; SYSTEM_SPEC 9, (55)): it is given a list of (topic, question) and asks exactly those, in that
  order, and nothing else; one that cannot be asked (no such topic, or its topic's next question is another) is passed over. NOT A WAY
  TO PLAY: it is how a reading is made again with one question left out, to find which questions were needed (`right_trace.py`).
THE PROPOSER, kind `bstar`, THE DEFAULT (stage AS; SYSTEM_SPEC 9, (56); Berliner 1979, read in a secondary summary only). EVERY MOVE OF OURS IS A
  CLAIM WITH TWO BOUNDS (`Questions.bounds`): the UPPER, what it obtains at once less what it gives up at once, less what they force
  after it where read, plus what it threatens were they to pass (a check not read: mate), brought down to what it forces once `holds`
  is asked; the LOWER, open until what they force after it is read (`returns`, asked of the move as a topic of its own, the kind
  `candidate`), then what it obtains less what it gives up less what they force. The first question gives every move what it gives up
  at once. Then, each round: SEPARATION (the lower bound of one move at least the upper bound of every other) ends the reading and
  that move is chosen; else PROVE BEST (the move with the highest upper bound is asked its next question) until its lower bound is
  the highest lower bound; then DISPROVE REST (the move with the next-highest upper bound still above is asked a question that brings
  it down). Which of the two is applied when is OUR rule (the paper is said to give none): the place a learned proposer enters. The
  topics of threats against us are not asked: what they obtain or force after a move is read on the move. WHERE IT DIFFERS from B*:
  no tree below the root, bounds by a probe of fixed length, so a closed bound is closed within the horizon only.
THE PLAN AND THE EXECUTION (stage AT; SYSTEM_SPEC 9, (57)). Where the tactics proposer ends with more than one move standing (no move
  shown worse than the move in hand), THE PLAN PROPOSER (`catspace/engine/plans.py`, the door `PLANNERS`) names the plan of each side,
  and THE EXECUTION PROPOSER (`Questions._execute`, the door `EXECUTORS`) orders the standing moves that serve it: the greater margin
  first, then the move that threatens more (its upper bound), then the order of the rules. Of each in that order it asks WHAT IF:
  (1) the tactics proposer on the move (`returns`, where its lower bound is open: a move that keeps less than the move in hand is
  dropped); (2) the other side's reply, by OUR OWN TACTICS READING MADE FOR THEM at the position after the move (no plan in it; kept
  in a memory of its own, since it is not the reading of that position); (3) the margin after their reply: the move is KEPT when the
  margin is still greater than before the move (the plan outlasts the reply). The first move kept is played; none kept: the move of
  the tactics stands. The plan orders moves the tactics hold equal and adds no worth. WHICH MOVES STAND is a door (`STANDING`):
  `as_promising` (asked): no lower bound below that of the move in hand AND an upper bound at least its upper bound, so a move that
  threatens is never given up for one that does not; `not_shown_worse` (the first kind, kept): the lower bound alone. WHY NOT the
  first kind: in its one run it replaced a check or a threat of the tactics with a quiet move in several of the positions it broke. A reading cut by a limit, or one that mates,
  is not planned.
A POSITION COME BACK (2026-12-27, roadmap R16; SYSTEM_SPEC 9, (65); the door `AGAIN`). A move of ours after which the position has
stood before in this game is a FACT the choice reads (`_back`, from the moves the reader was given). The kind `promise_spent` (asked):
(1) what such a move PROMISES is not counted: its upper bound is its lower bound, since what it threatens was threatened when the
position stood before and the game came back here; (2) among moves the bounds do not tell apart, one that reaches a new position is
before one that brings a position back; (3) a plan is not served by going back: such a move does not stand for the plan. It keeps
what it keeps; where every move brings a position back, or the others keep less, it is still played. The kind `blind` (kept): the
past is not read. WHY NOT: traced in three games (plan note "ROADMAP R16"), a side ahead by a queen checked back and forth until the
draw, because the check's promise put it alone above every other move at each turn; with itself the engine drew 328 of 400 games so.
NOT IN IT, named: a side that is behind and should want the draw (nothing here says who is ahead: the bounds are of what a move
changes); a position their reply brings back; the fifty-move count.
WHAT A MOVE KEEPS, EACH THING COUNTED ONCE (2026-12-29, roadmap R7 step 2; SYSTEM_SPEC 9, (80); the door `TAKING`, the slot `keeps`).
The kind `taken`: what the move takes off the board, less the larger of what they obtain at once after it and what they force
after it. The kind `stake` (kept; the only kind until today): the reader's stake of the move less both. WHY NOT, twice over: the
stake is ALREADY less what they take back, so the taking back was counted twice (rook takes queen, pawn takes rook: 9 - 5 = 4 read
as 4 - 5 = -1); and what they obtain at once and what they force are read from one position, so a unit left to be taken is in
both. The kind `taken_sum` (kept) mends the first alone, so that each mend can be measured by itself. AND WHAT A MOVE WAS SHOWN TO
FORCE IS KEPT: where the question `holds` found that no reply meets a threat or a check of ours, what it forces was in the move's
upper bound alone, so a move shown to force mate stood below a move that takes a pawn (it was chosen before only where every
lower bound was nothing and the upper bound broke the tie). Under `taken` the move's bounds are then the LARGER of what it keeps
and what it was shown to force (`Keeps.shown`): the reader's count of a forced line holds what the move takes and their reply
already, so the two are never added (the review of 2026-12-29 found a pawn counted twice where they were).
THE MOVE IN HAND ASKED FURTHER (2026-12-27, roadmap R7; SYSTEM_SPEC 9, (67); the door `FURTHER`). The reading asks of a move what the
other side obtains at once and what it forces WITHIN A MOVE: their threat, our reply, its carrying out (two own moves of theirs, the
depth of the first look). The kind `hand_three` (asked): once the reading has ended by itself and a move is in hand, THAT move alone
is asked what they force within THREE own moves of theirs (the same lambda search, order 1, one own move further; `after_move(...,
moves=3)`), one question more. Where that is more than was known, the move keeps less by it, the choice is made again among the
moves read, and the new move in hand is asked the same; it ends where a move in hand has been asked and stands. No count limits
it: a move is asked once, so it ends within the moves read. This is the verification of the choice of B* taken one step further for the one move that is to be played,
never for every move. The kind `two_moves` (kept): nothing is asked further. WHY NOT: in the engine's own lost games the largest
bin of losses is `too shallow`, the reading seeing the loss two or three plies after the move (roadmap R20); asked three moves on
after the move played, the lambda search says they force something in 25 of 71 such decisions of the baseline samples, against 5.
NOT IN IT, named: the moves not in hand (a move that looks worse by two moves and is better by three is not found); four moves on.
THE CONTEST OF AN ANSWER (stage AO; SYSTEM_SPEC 9, (52); `contest`): every answer with a table says over how many moves it was read and
how many of them are well for the side that answers; from that, how narrowly it held and the SIGNAL, positive where the answer hung on
the move played (whichever way it came out), negative where it could not have been otherwise. With it how far the reading looked and
how far off the thing found is, in plies (`plies`). Both are in the outcome of the question. What the answer hangs on in the POSITION
(stage AP: what the game could have reached had the last move of either side been played otherwise) is asked by `hinges.py`, apart,
because it costs a question a position compared and needs the moves that led here.
A CLAIM, A TOPIC, A BET (stage AN; SYSTEM_SPEC 9, (51)). A CLAIM is a statement about the position: what it says, the RANGE of what it
comes to (worst to best, in pawns), and its WITNESS (the line, or the table of every move read, that shows it). A TOPIC is an open claim
with something at stake: `Topic.range`, closed when its two ends meet. What the proposer gives is not a claim but a BET, that asking
will close a range the choice depends on; every question asked therefore leaves its OUTCOME beside its answer: the range before and
after, the width removed, whether the topic closed, whether the move in hand changed, the seconds. The choice names the topics it rests
on with their witnesses (`because`) and counts the outcomes. Nothing reads the outcomes into a decision yet; they are what a learned
proposer is to be taught from. The reading itself writes no file: `outcomes.py` turns a record into rows of a log (stage AO).
WHAT WAS READ IS NOT READ AGAIN, AND THE OTHER SIDE'S REPLIES ARE READ AHEAD (stage AQ; SYSTEM_SPEC 9, (54)). A reading that ended by
itself is kept in the memory of the game at hand (`memory.Known`, by the position: its read set is the whole position); `read` at a
position that is known asks nothing and gives the reading again under a first stage `carried`. `ponder`, called while the other side is
to move, reads the position after each of their replies, in the order of a door `BRANCH_ORDER` (the kind `by_stake`: their first look,
what they obtain at once heaviest first, then what they threaten, their checks, the rest as the rules list them), and gives each as a
CONDITIONAL (`conditionals/1`): if they play this, we play that, what it keeps, the topics it rests on. When their move is applied
`last_foreseen` says whether it was read and its place in the order: the label of that bet.
What it reads and nothing more: the trees of the lambda search at orders 0 and 1 (`lambda_search.py`). No search by proof number, no
table of facts yet; a reading does not yet outlive a move that does not touch it (no read set narrower than the position).
Takes: a position (`Questions(fen)`), then `apply(move)` and `read(limit, on_event)` as every kind of `LOOPS`; and
`ponder(limit, on_event, stop)`, which this kind has and the loop as built has not. Gives: what the engine's
`Session` needs: `.board`, and from `read` a turn with `.move` and `.record()` (the fold of the events of `reading/1`).
Who calls: `interface.ByQuestions`.
NOT IN IT, said: a goal of ours more than two own moves off (a sacrifice for a pawn that queens: nothing here raises it, so nothing here
finds it); a threat of an order above 1; the reasons under a threat (the table's local reads); what a topic costs to ask, which the
proposer does not weigh yet; a topic reopened by a later fact. INVENTED, named: `MOST_ROUNDS`, a guard against a loop that does not end.
THE LOOP'S OWN CHOICES ARE SLOTS (2026-12-28, roadmap R22; (69), (70)): which topic is asked next, how far a move is read, which moves
bring a position back, which moves the plan may pick among, the order of their replies. The loop calls each only through its contract
in `catspace/engine/slots.py`; the kinds named above are classes at the foot of this file (`Plain`, `All`, `Listed`, `BStar`;
`HandThree`, `TwoMoves`; `PromiseSpent`, `Blind`; `AsPromising`, `NotShownWorse`; `ByStake`), and an option of `Questions` takes the name
of a kind or a piece of the contract's class given from outside. The reader keeps the name of each for the record (`.proposer`,
`.further`, `.again`, `.standing`) and the piece itself (`.slot_propose`, `.slot_far`, `.slot_again`, `.slot_standing`, `.slot_replies`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

from catspace.engine import lambda_search as LS
from catspace.engine import reading as RD
from catspace.engine import plans as PLN
from catspace.engine import slots as SL
from catspace.engine.memory import Known

MOST_ROUNDS = SL.MOST_ROUNDS   # INVENTED (`slots.py`)
PROPOSERS = ("plain", "all", "listed", "bstar")
BRANCH_ORDER = ("by_stake",)   # which reply of theirs is read first while they think (the head; SYSTEM_SPEC 9, (54) (d))
EXECUTORS = ("what_if",)   # how the moves toward a plan are ordered and tried (the head; SYSTEM_SPEC 9, (57))
FURTHER = ("both_three", "hand_three", "two_moves")   # how far the move in hand is asked what they force, and our own forcing moves what they force (the head, R7)
FURTHER_MOVES = 3                        # INVENTED (the head): their own moves in the further question
TAKING = ("taken", "taken_pure", "taken_max", "taken_sum", "stake")  # what a move of ours keeps, from what it takes and what they get after it (the head, roadmap R7 step 2)
AGAIN = ("promise_spent", "blind")   # what the choice makes of a move that brings back a position of this game (the head, R16)
STANDING = ("as_promising", "not_shown_worse")   # which moves the plan may pick among (the head); the first is the one asked
ENDED_BY_ITSELF = "no topic is given energy"
QUESTIONS = {"must_meet": ("answers", "returns"), "they_threaten": ("holds", "answers", "returns"), "they_check": ("holds", "answers", "returns"),
             "can_take": ("leaves",), "we_threaten": ("holds", "leaves"), "we_check": ("holds", "leaves"), "our_moves": ("answers",),
             "candidate": ("returns",)}   # a move of ours as a claim (the kind `bstar`): what they force after it
AGAINST_US = ("must_meet", "they_threaten", "they_check")
OURS = ("can_take", "we_threaten", "we_check")
UNKNOWN = -1   # the stake of a check before its replies are read
NOT_READ = ["a goal of ours more than two own moves off", "a threat of an order above 1", "the reasons under a threat",
            "what a topic costs to ask", "the count of fifty moves and a position come back"]
LISTS = (("must_meet", "must be met, or it is lost at once"), ("can_take", "we obtain at once"), ("can_threaten", "we threaten"), ("can_check", "we can check"),
         ("they_threaten", "they threaten, were we to pass"), ("they_check", "they can check, were we to pass"))


def san_line(start: chess.Board, ucis: list) -> list:
    """A line in the game's writing from `start`; a pass between two moves of one side is put in where the line needs it."""
    b, out = start.copy(stack=False), []
    for u in ucis:
        m = chess.Move.from_uci(u)
        if m not in b.legal_moves:
            b.push(chess.Move.null())
            if m not in b.legal_moves:
                return out + [u]
            out.append("(pass)")
        out.append(b.san(m))
        b.push(m)
    return out


def worth(x: int) -> str:
    return "mate" if x >= LS.MATE else "not read" if x == UNKNOWN else f"{x}"


def after_move(board: chess.Board, uci: str, order: int, moves: int = 2) -> dict:
    """After the move `uci` of the side to move on `board`: what the other side obtains at once (`lost`, by `by`), and, asked with
    order 1, what it forces within a move (`forced`, by `forced_by`); `mates` where the move mates. Who calls: `Questions.after`,
    `hinges.py` (the same question asked of a position nearby)."""
    b = board.copy(stack=False)
    us = b.turn
    b.push(chess.Move.from_uci(uci))
    if b.is_checkmate():
        return {"lost": 0, "taken_back": 0, "forced": 0, "by": [], "mates": True}
    if b.is_game_over(claim_draw=False):
        return {"lost": 0, "taken_back": 0, "forced": 0, "by": [], "mates": False}
    rows = LS.threats(b.fen(), not us, order=order, moves=moves if order else 1, replies=bool(order))["rows"]
    got = {"mates": False, "lost": max([r["stake"] for r in rows if r["order"] == 0], default=0), "by": [r["san"] for r in rows if r["order"] == 0][:3]}
    # WHAT THE EXCHANGE ON ITS PLACE LEAVES THEM, of their best taking, and nothing else (`lost` is that LESS what we then take
    # elsewhere: the reader's stake); mate where a move of theirs mates. Read by the kind `taken` of the slot `keeps`.
    got["taken_back"] = LS.MATE if got["lost"] >= LS.MATE else max([LS.exchange(b, m) for m in b.legal_moves if b.is_capture(m) or m.promotion], default=0)
    if order:
        got["forced"] = max([r["forced"] for r in rows if r["order"] == 1], default=0)
        got["forced_by"] = [r["san"] for r in rows if r["order"] == 1 and r["forced"]][:3]
    return got


# HOW FAR THE READING BEHIND AN ANSWER LOOKS, in plies from the position (stage AO): our move and their move at once (2); a threat, a reply,
# its carrying out (3); our move, then their threat, our reply, its carrying out (4)
READ_PLIES = {"holds": 3, "leaves": 2, "returns": 4}   # `holds` at the least; the record says 2 * own moves - 1 where the slot `how_far` reads further
NUMBER = {2: "two", 3: "three", 4: "four"}


def contest(rows: int | None, good: int | None, at_stake: bool) -> dict:
    """THE CONTEST OF AN ANSWER, READ OFF ITS TABLE (stage AO; SYSTEM_SPEC 9, (52); Kaveh 2026-12-25: "if there was an opportunity for a
    threat but our check found positive or negative either way, but the opportunity was there, then that's a positive signal"; "there's
    only nothing because we checked"). `rows`: the moves the answer was read over (ours, or their replies); `good`: those of them that
    are well for the side that answers (they meet the threat, they give up nothing). `narrow` = 1 - good / rows: 0 where every move does,
    1 where none does; near 1: an only move. `signal`: `positive` where the answer hung on the move played (some do and some do not) or
    nothing saves and something was at stake; `negative` where every move does, so nothing was to be found whatever was played; None
    where the answer has no table (a single line)."""
    if not rows or good is None:
        return {"rows": rows, "good": good, "narrow": None, "signal": None}
    return {"rows": rows, "good": good, "narrow": round(1 - good / rows, 4), "signal": "negative" if good == rows or (good == 0 and not at_stake) else "positive"}


@dataclass
class Topic:
    id: str
    kind: str
    stake: int                      # the most at stake on it, in pawns; `MATE` for mate
    about: dict                     # the row of the look that raised it (empty for `our_moves`)
    asked: list = field(default_factory=list)      # the questions answered, in order
    known: dict = field(default_factory=dict)      # what was learned, by question
    settled: str = ""               # why nothing more is asked of it, once that is so
    lo: int = 0                     # THE RANGE of what the topic comes to with the best play read so far, in pawns: a loss of ours for a
    hi: int | None = None           # threat against us, a gain for one of ours. `hi` None: not read (a check). Closed: lo == hi.
    witness: dict = field(default_factory=dict)    # by question: what shows the answer (a line, or a table of every move read)
    contest: dict = field(default_factory=dict)    # by question: `contest(...)`, how the answer hung on the move played
    plies: dict = field(default_factory=dict)      # by question: how far the reading behind the answer looked, and how far off what it found is

    def __post_init__(self):
        self.hi = None if self.stake == UNKNOWN or self.kind == "our_moves" else self.stake

    @property
    def range(self) -> list:
        return [self.lo, self.hi]

    @property
    def width(self) -> int | None:
        return None if self.hi is None else self.hi - self.lo

    @property
    def next(self) -> str | None:
        return None if self.settled else next((q for q in QUESTIONS[self.kind] if q not in self.asked), None)

    def said(self) -> str:
        what = {"must_meet": "they {m}: {w}, at once unless met", "they_threaten": "they {m}, threatening {w}", "they_check": "they {m}, a check: {w}",
                "can_take": "we {m}: {w} at once", "we_threaten": "we {m}, threatening {w}", "we_check": "we {m}, a check: {w}",
                "our_moves": "what each of our moves gives up at once", "candidate": "we {m}: what it keeps once their reply is read"}[self.kind]
        return what.format(m=self.about.get("san", ""), w=worth(self.stake))

    def plain(self) -> dict:
        return {"id": self.id, "kind": self.kind, "stake": self.stake, "about": self.about.get("san"), "asked": list(self.asked), "next": self.next, "settled": self.settled, "range": self.range,
                "open": self.width != 0, "known": self.known, "witness": self.witness,
                "move": self.about.get("move"), "contest": self.contest, "plies": self.plies}


class ByStake(SL.Replies):
    """THE KIND `by_stake` OF THE SLOT `replies`: the other side's own first look, what it obtains at once heaviest first, then what it
    threatens, then its checks, then the rest as the rules list them. The chance of a reply is held flat: a learned chance is another
    kind of this slot."""
    name = "by_stake"

    def order(self, board: chess.Board) -> list:
        legal = [m.uci() for m in board.legal_moves]
        if not legal:
            return []
        look = LS.look(board.fen())
        first = [r["move"] for key in ("can_take", "can_threaten", "can_check") for r in look[key]]
        out, ok = [], set(legal)
        for u in first + legal:
            if u in ok and u not in out:
                out.append(u)
        return out


REPLIES_KINDS = {"by_stake": ByStake}


def order_replies(board: chess.Board, kind="by_stake") -> list:
    """THE SLOT `replies` (`slots.Replies`): the legal moves of the side to move on `board` (the other side, while it thinks), in the
    order they are to be read. `kind`: a name of `BRANCH_ORDER` or a piece given from outside."""
    return SL.kind(SL.Replies, REPLIES_KINDS, kind, "order").order(board)


@dataclass
class Turn:
    move: chess.Move
    events: list = field(default_factory=list)
    carried: bool = False           # the position was known: nothing was asked now (stage AQ)

    def record(self) -> dict:
        return RD.fold(self.events)


class Questions:
    def __init__(self, fen: str, proposer="bstar", memory: Known | None = None, listed=(), planner="advice", standing=STANDING[0], again=AGAIN[0], further=FURTHER[0], replies=BRANCH_ORDER[0], taking=TAKING[0]):
        # THE SLOTS (`slots.py`): each option is the name of a kind or a piece given from outside; the name is kept for the record
        self.slot_far = SL.kind(SL.HowFar, FURTHER_KINDS, further, "kind of asking the move in hand further")
        self.slot_takes = SL.kind(SL.Keeps, TAKING_KINDS, taking, "kind of counting what a move keeps")
        self.taking = self.slot_takes.name
        self.slot_again = SL.kind(SL.Again, AGAIN_KINDS, again, "kind of a position come back")
        self.slot_propose = SL.kind(SL.Proposer, PROPOSER_KINDS, proposer, "proposer")
        self.slot_standing = SL.kind(SL.Standing, STANDING_KINDS, standing, "kind of standing")
        self.slot_replies = SL.kind(SL.Replies, REPLIES_KINDS, replies, "order")
        self.further, self.again, self.proposer, self.standing = self.slot_far.name, self.slot_again.name, self.slot_propose.name, self.slot_standing.name
        self._back: set = set()       # the moves that bring a position of this game back, read at each reading
        self._plan_cost = 0.0         # the longest one piece of the plan took in this game, in seconds (`_execute`)
        self.planner = PLN.planner(planner)   # None: no plan is named (the door `PLANNERS`)
        self._imagined = Known()              # their replies read by the tactics alone, while a plan of ours is tried
        self.board = chess.Board(fen)
        self.listed = [tuple(x) for x in listed]   # the kind `listed`: the questions to ask, in order
        self.memory = memory if memory is not None else Known()   # the readings of the game at hand (stage AQ)
        self._how = "read"            # how a reading of this reader comes into the memory
        self.pondered = None          # the last pondering: the position, the order of their replies, those read
        self.last_foreseen = None     # of the last move applied, where it was pondered on: was it read, its place in the order

    @classmethod
    def at(cls, board: chess.Board, proposer, memory: Known, how: str, planner="none", again=AGAIN[0], further=FURTHER[0], taking=TAKING[0]) -> "Questions":
        """A reader of the same game at another position of it (`board` with its moves), sharing the memory. The kinds by name or as
        the pieces of the reader that asks (a piece keeps no state of one reading, `slots.py`)."""
        q = cls(chess.STARTING_FEN, proposer, memory, planner=planner, again=again, further=further, taking=taking)
        q.board, q._how = board, how   # the board comes with its moves, so the past is read there as here
        return q

    def apply(self, move) -> "Questions":
        m = move if isinstance(move, chess.Move) else chess.Move.from_uci(move)
        if m not in self.board.legal_moves:
            raise ValueError(f"`{m.uci()}` is not a legal move of the position")
        p = self.pondered
        self.last_foreseen = ({"read": m.uci() in p["read"], "rank": p["order"].index(m.uci()), "of": len(p["order"]), "read_in_all": len(p["read"])}
                              if p is not None and p["fen"] == self.board.fen() else None)
        self.board.push(m)
        return self

    # ------------------------------------------------------------------------------------------------ their replies read ahead
    def ponder(self, limit: float | None = None, on_event=None, stop=None, order=None) -> dict:
        """WHILE THE OTHER SIDE IS TO MOVE (the head; SYSTEM_SPEC 9, (54)): the position after each of its replies read, in the order
        of `BRANCH_ORDER`, each kept in the memory and given as a conditional. To its end, or for `limit` seconds, or until `stop()`
        says they moved. The board of this reader is not touched (another thread may be asking it for the position)."""
        b, began = self.board.copy(), time.time()
        replies = [] if b.is_game_over(claim_draw=False) else order_replies(b, self.slot_replies if order is None else order)
        self.pondered = {"fen": b.fen(), "order": replies, "read": []}
        out, done = [], "every reply was read"
        for i, u in enumerate(replies):
            if stop is not None and stop():
                done = "they moved"
                break
            if limit is not None and time.time() - began > limit:
                done = "the limit of time"
                break
            child, t0 = b.copy(), time.time()
            child.push(chess.Move.from_uci(u))
            known = self.memory.has(child.fen())
            rec = Questions.at(child, self.slot_propose, self.memory, "pondered", self.planner or "none", self.slot_again, self.slot_far, self.slot_takes).read(None).record()
            choice = next((s for s in rec["stages"] if s["name"] == "the choice"), None)
            data = choice["data"] if choice else {}
            c = RD.conditional(i, RD.move(b, u), rec["move"], child.result(claim_draw=False) if rec["move"] is None else None, data.get("net"), data.get("rests_on", []),
                               0 if known else (data.get("outcomes") or {}).get("questions", 0), known, time.time() - t0, child.fen())
            out.append(c)
            self.pondered["read"].append(u)
            if on_event is not None:
                on_event(c)
        return RD.fold_conditionals(b, order, out, len(replies), done, time.time() - began)

    # ------------------------------------------------------------------------------------------------ what a move of ours leaves
    def after(self, uci: str, order: int) -> dict:
        """After our move `uci`: what they obtain at once (`lost`), and, asked with order 1, what they force within a move (`forced`).
        Kept for the reading: one answer for every topic that asks it."""
        got = self._after.get(uci, {})
        if "lost" in got and (order == 0 or "forced" in got):
            return got
        got = self._after[uci] = {**got, **after_move(self.board, uci, order, self.slot_far.moves(self, uci))}
        return got

    def ask(self, t: Topic) -> str:
        """THE SLOT `ask`: the topic's next question answered and kept on it; the words said of it."""
        b, q = self.board, t.next
        t.asked.append(q)
        if t.kind == "candidate":
            # THE MOVE AS A CLAIM (stage AS): what they obtain at once after it and what they force within a move; its lower bound closes
            u = t.about["move"]
            r = self.after(u, 1)
            gain = self.slot_takes.takes(self, u)
            t.known[q] = {"obtains": gain, "they_obtain": r["lost"], "they_force": r["forced"], "mates": r["mates"]}
            t.lo = t.hi = LS.MATE if r["mates"] else self.slot_takes.keeps(self, u, r)   # THE SLOT `keeps` (`slots.Keeps`)
            t.settled = "read through their reply"
            t.contest[q] = contest(None, None, False)
            t.plies[q] = {"read": READ_PLIES[q], "found": 4 if r["forced"] else 2 if r["lost"] else None}
            t.witness[q] = {"shows": "the move, then what they obtain at once and what they force within a move", "line": [t.about["san"], *r["by"][:1], *r.get("forced_by", [])[:1]],
                            "they_then_obtain": r["lost"], "they_then_force": r["forced"]}
            return (f"after {t.about['san']} they obtain {worth(r['lost']) if r['lost'] else 'nothing'} at once and force {worth(r['forced']) if r['forced'] else 'nothing'} within a move"
                    + (f" ({', '.join(r.get('forced_by', []))})" if r["forced"] else "") + f"; it keeps {worth(t.lo)}")
        if q == "holds":
            # DOES A REPLY MEET IT: the lambda search with the replies, asked once a side and kept (`lambda_search.threats(replies=True)`)
            white = b.turn if t.kind in OURS else not b.turn
            if white not in self._full:
                # THE SLOT `how_far`: what OUR forcing moves force is read to as many of our own moves as the kind says (`HowFar.ours`)
                # (their threats against us, were we to pass, stay at the least: `LS.MOVES`; that number is not the slot's yet)
                moves = self.slot_far.ours(self) if white == b.turn else LS.MOVES
                self._full[white] = {r["move"]: r for r in LS.threats(b.fen(), white, moves=moves, replies=True)["rows"]}
                self._full_moves[white] = moves
            row = self._full[white].get(t.about["move"])
            forced = row["forced"] if row else 0
            t.known["forced"], t.known["met_by"] = forced, (row["answers"] if row else [])
            t.stake = forced
            start = b.copy(stack=False)
            if t.kind not in OURS:
                start.push(chess.Move.null())
            t.lo, t.hi = 0, forced
            start.push(chess.Move.from_uci(t.about["move"]))
            replies = start.legal_moves.count()
            start.pop()
            # the replies that are well for the side that answers: those that meet it; where the trees give the threat no value, every one
            t.contest[q] = contest(replies, 0 if forced else (len(t.known["met_by"]) or replies), bool(forced))
            far = self._full_moves[white]   # the own moves this answer was read to: the record says the depth that was read
            within = f"within {NUMBER.get(far, far)} own moves"
            t.plies[q] = {"read": 2 * far - 1, "found": len(row["line"]) if row and forced else None}
            if not forced:
                t.settled = "a reply meets it: nothing is forced" if t.kind in OURS else "a reply meets it once it is played: it can wait"
                start.push(chess.Move.from_uci(t.about["move"]))
                t.witness[q] = ({"shows": "the replies that meet it", "after": t.about["san"], "replies": [start.san(chess.Move.from_uci(u)) for u in t.known["met_by"]]} if t.known["met_by"]
                                else {"shows": f"the trees of order 1 give it no value {within}: nothing is forced; the replies are not listed", "after": t.about["san"], "replies": None})
                return f"a reply meets it ({len(t.known['met_by'])} replies do)" if t.known["met_by"] else "nothing is forced by it"
            t.witness[q] = {"shows": f"no reply meets it, by the trees of order 1 {within}", "line": san_line(start, row["line"])}
            return f"no reply meets it: {worth(forced)} is forced" + (f", by {' '.join(t.witness[q]['line'])}" if len(row["line"]) > 1 else "")
        if q == "answers":
            rows = {m.uci(): self.after(m.uci(), 0) for m in b.legal_moves}
            table = lambda val: [{"move": b.san(chess.Move.from_uci(u)), "they_then_obtain": val(u), "by": rows[u]["by"]} for u in rows]
            if t.kind == "our_moves":
                t.lo, t.hi = 0, 0
                t.witness[q] = {"shows": "what they obtain at once after each of our moves", "table": table(lambda u: rows[u]["lost"])}
                t.known[q] = {u: r["lost"] for u, r in rows.items()}
                free = [b.san(chess.Move.from_uci(u)) for u, r in rows.items() if r["lost"] == 0]
                t.settled = "every move of ours was read"
                t.contest[q] = contest(len(rows), len(free), any(r["lost"] for r in rows.values()))
                t.plies[q] = {"read": 2, "found": 2 if len(free) < len(rows) else None}
                return f"{len(free)} of our {len(rows)} moves give up nothing at once" + (f": {', '.join(free[:8])}{' ...' if len(free) > 8 else ''}" if free and len(free) < len(rows) else "")
            if t.kind == "must_meet":
                meets = {u: r["lost"] for u, r in rows.items() if r["lost"] < t.stake}
            else:   # a threat of theirs that is forced: met by a move of ours after which they force less within a move
                meets = {u: max(self.after(u, 1)["lost"], self.after(u, 1)["forced"]) for u in rows}
                meets = {u: v for u, v in meets.items() if v < t.known["forced"]}
            t.known[q] = meets
            t.contest[q] = contest(len(rows), len(meets), True)
            t.plies[q] = {"read": 2 if t.kind == "must_meet" else 4, "found": 1 if t.kind == "must_meet" else 3}
            t.witness[q] = {"shows": "each of our moves, and what they obtain after it: a move meets the threat where that is less than what was at stake",
                            "table": [{**row, "meets": u in meets} for u, row in zip(rows, table(lambda u: max(rows[u]["lost"], rows[u].get("forced", 0))))]}
            if not meets:
                t.lo = t.hi
                t.settled = "no move of ours meets it"
                return "no move of ours meets it"
            least = min(meets.values())
            t.lo = least
            best = [u for u, v in meets.items() if v == least]
            t.known["least"] = least
            t.known["best"] = best
            sans = lambda us: ", ".join(b.san(chess.Move.from_uci(u)) for u in us[:6]) + (" ..." if len(us) > 6 else "")
            return f"{len(meets)} of our {len(rows)} moves meet it; at the least cost ({worth(least) if least else 'nothing'} given up at once): {sans(best)}"
        if q == "returns":
            back = {u: self.after(u, 1)["forced"] for u in t.known.get("best", [])}
            t.known[q] = back
            clear = [u for u, v in back.items() if v == 0]
            t.known["clear"] = clear
            t.settled = "met, and nothing forced follows" if clear and t.known["least"] == 0 else "met at a cost, or something forced follows: the reading here goes no further"
            t.lo = t.hi = t.known["least"] + (0 if clear else min(back.values(), default=0))
            t.contest[q] = contest(len(back), len(clear), any(back.values()))
            t.plies[q] = {"read": READ_PLIES[q], "found": 4 if any(back.values()) else None}
            t.witness[q] = {"shows": "after each move that meets it at the least cost, what they force within a move",
                            "table": [{"move": b.san(chess.Move.from_uci(u)), "they_then_force": v, "by": self.after(u, 1).get("forced_by", [])} for u, v in back.items()]}
            sans = ", ".join(b.san(chess.Move.from_uci(u)) for u in (clear or list(back))[:6])
            return (f"after {sans} they force nothing within a move" if clear else f"after every move that meets it they force something within a move ({sans})")
        if q == "leaves":
            r = self.after(t.about["move"], 0)
            t.known[q] = r["lost"]
            # a taking: what it keeps by the slot `keeps`; a threat or a check asked the same: its stake less what they obtain, as it was
            t.known["net"] = LS.MATE if r["mates"] else self.slot_takes.keeps(self, t.about["move"], {k: v for k, v in r.items() if k != "forced"}) if t.kind == "can_take" else t.stake - r["lost"]
            t.settled = "what it leaves was read"
            t.lo = t.hi = t.known["net"]
            t.contest[q] = contest(None, None, False)   # one line, no table: the contest of a gain is whether a reply meets it (`holds`)
            t.plies[q] = {"read": READ_PLIES[q], "found": 2 if r["lost"] else None}
            t.witness[q] = {"shows": "the move, then the most they obtain at once", "line": [t.about["san"], *r["by"][:1]], "they_then_obtain": r["lost"]}
            return f"after {t.about['san']} they obtain at once: {worth(r['lost']) if r['lost'] else 'nothing'}" + (f" ({', '.join(r['by'])})" if r["by"] else "") + f"; it nets {worth(t.known['net'])}"
        raise ValueError(q)

    # ------------------------------------------------------------------------------------------------ the choice and the proposer
    def nets(self, look: dict) -> dict:
        """Of the moves read so far: (what it obtains at once, less what it gives up at once, less what they then force within a move
        where that was read; what it forces)."""
        force = dict(self._forces)   # what a move of ours forces, where a topic asked whether a reply meets it
        # once a move was asked whether a reply meets it, what it keeps is what the slot `keeps` says of the two together (`shown`)
        keeps = lambda u, r: self.slot_takes.shown(self.slot_takes.keeps(self, u, r), force[u])[0] if u in force and u not in self._back else self.slot_takes.keeps(self, u, r)
        return {u: (LS.MATE if r.get("mates") else keeps(u, r), force.get(u, 0)) for u, r in self._after.items() if "lost" in r}

    def bounds(self, topics: list) -> dict:
        """THE TWO BOUNDS OF EVERY MOVE READ (the head, the kind `bstar`): uci -> (lower or None while open, upper)."""
        threat = {t.about["move"]: t for t in topics if t.kind in ("we_threaten", "we_check")}
        out = {}
        for u, r in self._after.items():
            if "lost" not in r:
                continue
            if r.get("mates"):
                out[u] = (LS.MATE, LS.MATE)
                continue
            keeps, t = self.slot_takes.keeps(self, u, r), threat.get(u)
            more = 0 if t is None else t.known["forced"] if "holds" in t.asked else LS.MATE if t.stake == UNKNOWN else t.stake
            if u in self._back:   # a position come back: what the move promises was promised before (the head, `AGAIN`)
                more = 0
            lo, hi = (keeps if "forced" in r else None), self.slot_takes.promised(self, u, keeps, more)
            if t is not None and "holds" in t.asked and u not in self._back:   # asked whether a reply meets it: THE SLOT `keeps` says the two bounds
                shown, hi = self.slot_takes.shown(keeps, t.known["forced"])
                lo = shown if lo is not None or shown >= LS.MATE else None   # a mate shown is mate, whatever of theirs is still unread
            out[u] = (lo, hi)
        return out

    def came_back(self) -> set:
        """THE SLOT `again` (`slots.Again`): the legal moves whose promise is spent, a position of this game come back after them."""
        return self.slot_again.spent(self.board)

    def known(self, uci: str) -> dict:
        """What was read after our move `uci` in this reading (a copy): `lost`, `forced` where asked, `mates`; empty where nothing was."""
        return dict(self._after.get(uci, {}))

    def hand(self, look: dict):
        """The move the reading would play now (`choose`), for a kind of a slot to read."""
        return self.choose(look)

    def _best(self, topics: list):
        """Of the moves read, by their bounds: (the one with a closed lower bound that is highest, else the highest upper bound; the bounds)."""
        bd = self.bounds(topics)
        if not bd:
            return None, bd
        order = [m.uci() for m in self.board.legal_moves if m.uci() in bd]
        return max(order, key=lambda u: (bd[u][0] is not None, bd[u][0] if bd[u][0] is not None else bd[u][1], bd[u][1], u not in self._back)), bd

    def choose(self, look: dict):
        """THE SLOT `choose`, the kind `from_topics`: (the move, its net, what it forces, how many moves are its equals), or None
        where no move was read. Among equals the first in the order the rules give the moves: nothing read tells them apart.
        Under a proposer that keeps bounds (`bstar`) the move is the one its bounds put first, and its equals are the moves not separated from it."""
        if self.slot_propose.bounds:
            u, bd = self._best(self._topics)
            if u is None:
                return None
            lo = bd[u][0]
            keeps = lo if lo is not None else bd[u][1]
            return u, keeps, self._forces.get(u, 0), sum(1 for v in bd if v == u or lo is None or bd[v][1] > lo or (bd[v][1] == lo and bd[v][0] == lo))
        nets = self.nets(look)
        if not nets:
            return None
        best = max(nets.values())
        equal = [m.uci() for m in self.board.legal_moves if nets.get(m.uci()) == best]
        return equal[0], best[0], best[1], len(equal)

    def _leaves_forced(self, uci: str):
        return self._after.get(uci, {}).get("forced")

    def propose(self, topics: list, look: dict) -> dict:
        """THE SLOT `propose` (`slots.Proposer`): for every topic its word and the reason, by the kind in the slot."""
        return self.slot_propose.words(self, topics, look)

    # ------------------------------------------------------------------------------------------------ the plan and its execution
    def _execute(self, u: str, topics: list, emit, ask_one, left=lambda: None) -> dict | None:
        """THE STAGES `the plan` AND `the execution` (the head). `u`: the move of the tactics. Gives None where the plan picks no
        other move, else {"move", "keeps", "plan", "does", "reply", "margin": [before, after the move, after their reply]}.
        `left()`: the seconds left of the reading's limit, or None. THE PLAN KEEPS THE LIMIT (roadmap R19): a piece of it is not begun
        where the time left is less than the longest such piece took in this game (`_plan_cost`); what was not asked is not served."""
        b, P = self.board, self.planner
        short = lambda: left() is not None and left() < self._plan_cost
        bd = self.bounds(topics)
        if bd[u][0] is None:   # the move in hand is asked what follows it before anything is set against it
            ask_one(self._claim(u, topics, bd), "the execution asks the tactics")
            bd = self.bounds(topics)
        lo_u = bd[u][0]
        if lo_u is None or lo_u >= LS.MATE:
            return None
        order = [m.uci() for m in b.legal_moves]
        stand = self.slot_standing.stand(order, bd, u, self._back)   # THE SLOT `standing` (`slots.Standing`)
        if len(stand) < 2:
            emit(RD.stage("the plan", 0.0, "one move stands by the tactics: there is nothing for a plan to order, and none is named", slot="plan", kind=P.name, standing=len(stand), named=False))
            return None
        if short():
            emit(RD.stage("the plan", 0.0, "not named: the time left is less than a plan took before in this game", slot="plan", kind=P.name, standing=len(stand), named=False, why="time"))
            return None
        t0 = time.time()
        before = P.read(b)
        self._plan_cost = max(self._plan_cost, time.time() - t0)
        emit(RD.stage("the plan", time.time() - t0, before["text"], slot="plan", kind=P.name, state=before["state"], mine=before["mine"], theirs=before["theirs"],
                      margin=before["margin"], standing=len(stand), hand=u))
        t0, does = time.time(), {}
        for v in stand:
            if short():   # the moves not asked are not served
                break
            t1 = time.time()
            does[v] = P.does(b, chess.Move.from_uci(v), before)
            self._plan_cost = max(self._plan_cost, time.time() - t1)
        serve = sorted((v for v in stand if v in does and does[v]["margin"] > before["margin"]), key=lambda v: (-does[v]["margin"], -bd[v][1], stand.index(v)))
        emit(RD.stage("the execution: the order", time.time() - t0,
                      (", ".join(f"{b.san(chess.Move.from_uci(v))} (margin {does[v]['margin']})" for v in serve) or "no standing move serves a plan") + f"; the margin now is {before['margin']}",
                      moves=[RD.move(b, v) for v in serve], slot="execute", kind=EXECUTORS[0], margin=before["margin"], order=[{"move": v, "margin": does[v]["margin"], "upper": bd[v][1], "does": does[v]["words"]} for v in serve]))
        for v in serve:
            if LS.FUSED[0] or short():   # the reading's positions or its time are spent: no more moves are tried for the plan
                break
            t0, san = time.time(), b.san(chess.Move.from_uci(v))
            if self.bounds(topics)[v][0] is None:
                ask_one(self._claim(v, topics, self.bounds(topics)), "the execution asks the tactics")
            lo = self.bounds(topics)[v][0]
            if lo is None or lo < lo_u:
                emit(RD.stage(f"the execution: what if {san}", time.time() - t0, f"the tactics refuse it: it keeps {worth(lo) if lo is not None else 'an unread amount'}, less than the move in hand",
                              moves=[RD.move(b, v)], slot="execute", kind=EXECUTORS[0], move=v, kept=False, why="tactics", questions=0))
                continue
            child = b.copy()
            child.push(chess.Move.from_uci(v))
            reply, asked = None, 0
            if not child.is_game_over(claim_draw=False):
                rec = Questions.at(child, self.slot_propose, self._imagined, "read", again=self.slot_again, further=self.slot_far, taking=self.slot_takes).read(None).record()
                reply, asked = (rec["move"] or {}).get("uci"), sum(1 for x in rec["stages"] if x["data"].get("slot") == "ask")
            m2 = P.after_reply(b, chess.Move.from_uci(v), chess.Move.from_uci(reply) if reply is not None else None, before)
            kept = m2 > before["margin"]
            emit(RD.stage(f"the execution: what if {san}", time.time() - t0,
                          f"{'; '.join(f'{a}: {w}' for a, w in does[v]['words']) or 'the margin grows'}; they would reply {child.san(chess.Move.from_uci(reply)) if reply else 'nothing'} "
                          f"(our tactics reading made for them, {asked} questions); the margin {before['margin']} before, {does[v]['margin']} after the move, {m2} after their reply: "
                          + ("KEPT, the plan outlasts the reply" if kept else "dropped, their reply undoes it"),
                          moves=[RD.move(b, v)], slot="execute", kind=EXECUTORS[0], move=v, reply=reply, questions=asked, kept=kept, why="margin",
                          margin=[before["margin"], does[v]["margin"], m2], does=does[v]["words"]))
            if kept:
                return {"move": v, "keeps": lo, "plan": before["text"], "does": does[v]["words"], "reply": reply, "margin": [before["margin"], does[v]["margin"], m2]}
        return None

    def _claim(self, u: str, topics: list, bd: dict) -> Topic:
        """The topic of the move `u` as a claim (the kind `candidate`), made where it is not there yet."""
        t = next((t for t in topics if t.id == f"candidate:{u}"), None)
        if t is None:
            t = Topic(f"candidate:{u}", "candidate", UNKNOWN, {"move": u, "san": self.board.san(chess.Move.from_uci(u))})
            t.lo, t.hi = -LS.MATE, bd[u][1]
            topics.append(t)
        return t

    # ------------------------------------------------------------------------------------------------ one reading
    def read(self, limit: float | None = None, on_event=None) -> Turn:
        """THE READING. `limit` seconds, or None: to its end. THE LIMIT IS KEPT INSIDE THE SEARCH (roadmap R19; SYSTEM_SPEC 9, (68)): a
        reading with a limit owns a number of positions (`lambda_search.LEFT`, the limit times `RATE`), every search under it (its own
        and those of the readings it makes for the other side) is given what is left as its fuse, and a search the fuse stopped ends
        the reading with the move in hand. Before this the clock was asked between questions only and one question could run seconds."""
        owns = limit is not None and LS.LEFT[0] is None
        if owns:
            LS.LEFT[0], LS.FUSED[0] = LS.RATE * limit, False
        try:
            return self._read(limit, on_event)
        finally:
            if owns:
                LS.LEFT[0], LS.FUSED[0] = None, False

    def _read(self, limit: float | None = None, on_event=None) -> Turn:
        b, ev, began = self.board, [], time.time()
        self._after: dict = {}
        self._full: dict = {}       # the lambda search with the replies, by side, once asked
        self._full_moves: dict = {}  # by side: the own moves that answer was read to (`HowFar.ours` for ours)
        self._forces: dict = {}     # our move -> what it forces, once a topic asked
        self._asked_kinds: set = set()
        self._todo = list(self.listed)
        self._gain: dict = {}       # our move -> what it obtains at once (the look)
        self._topics: list = []
        self._back = self.came_back()   # the fact of the door `AGAIN`: read once, from the past the reader was given

        def emit(e: dict) -> None:
            ev.append(e)
            if on_event is not None:
                on_event(e)

        def have(uci: str, by: str) -> None:
            nonlocal hand
            if uci != hand:
                hand = uci
                emit(RD.available(time.time() - began, RD.move(b, uci), by))

        hand = None
        emit(RD.begin(b, limit, None, NOT_READ))
        if b.is_game_over():
            emit(RD.end(None, "over"))
            return Turn(chess.Move.null(), ev)
        # WHAT WAS READ IS NOT READ AGAIN (stage AQ): a position that is known gives its reading again and asks nothing
        key = b.fen()
        entry = self.memory.get(key)
        if entry is not None:
            where = {"read": "at an earlier turn", "pondered": "while the other side was to move"}[entry["how"]]
            emit(RD.stage("carried", 0.0, f"this position was read {where}: nothing is asked again", slot="memory", kind=entry["read_set"], how_known=entry["how"], questions_asked_now=0))
            for e in entry["events"]:
                if e["event"] != "begin" and not (e["event"] == "stage" and e["name"] == "carried"):
                    emit(e)
            return Turn(chess.Move.from_uci(ev[-1]["move"]["uci"]), ev, carried=True)
        have(next(iter(b.legal_moves)).uci(), "the first legal move, nothing read yet")
        # (1) RAISE: the first look, and the topics
        t0 = time.time()
        look = LS.look(b.fen())
        said = ("we are in check; " if look["in_check"] else "") + "; ".join(f"{words}: " + (", ".join(LS.said(r) for r in look[key]) or "nothing") for key, words in LISTS)
        topics = ([Topic(f"must_meet:{r['move']}", "must_meet", r["stake"], r) for r in look["must_meet"]]
                  + [Topic(f"they_threaten:{r['move']}", "they_threaten", r["stake"], r) for r in look["they_threaten"]]
                  + [Topic(f"they_check:{r['move']}", "they_check", UNKNOWN, r) for r in look["they_check"]]
                  + [Topic(f"can_take:{r['move']}", "can_take", r["stake"], r) for r in look["can_take"]]
                  + [Topic(f"we_threaten:{r['move']}", "we_threaten", r["stake"], r) for r in look["can_threaten"]]
                  + [Topic(f"we_check:{r['move']}", "we_check", UNKNOWN, r) for r in look["can_check"]]
                  + [Topic("our_moves", "our_moves", 0, {})])
        self._topics, self._gain = topics, {r["move"]: r["stake"] for r in look["can_take"]}
        emit(RD.stage("threats", time.time() - t0, said, moves=[RD.move(b, r["move"]) for r in look["can_take"] + look["can_threaten"]], slot="threats", kind="lambda",
                      own_moves=look["moves"], raised=[t.said() for t in topics], **{k: look[k] for k in ("order", "in_check", "made", "fused", *[key for key, _ in LISTS])}))
        # (2) ROUNDS: every topic its word; the one told `spend` is asked; none told `spend`: done
        why_done, n, outcomes = ENDED_BY_ITSELF, 0, []
        most = self.slot_propose.rounds(self, topics)

        def ask_one(spend: Topic, label: str) -> None:
            t0 = time.time()
            named = spend.said()   # as it stood when it was given energy: the stake may be learned by the asking
            before, hand_before = (spend.range, spend.width), hand
            q, heard = spend.next, self.ask(spend)
            self._asked_kinds.add(q)
            if q == "holds" and spend.kind in OURS:
                self._forces[spend.about["move"]] = spend.known["forced"]
            got = self.choose(look)
            # THE OUTCOME OF THE QUESTION (the proposer's bet, checked): what it removed from the topic's range, whether it closed it,
            # whether the move in hand changed, what it took
            outcome = {"question": q, "topic": spend.id, "seconds": round(time.time() - t0, 6), "range_before": before[0], "range_after": spend.range,
                       "width_removed": None if before[1] is None or spend.width is None else before[1] - spend.width, "learned_the_stake": before[1] is None and spend.width is not None,
                       "closed": spend.width == 0, "settled": bool(spend.settled), "hand_changed": got is not None and got[0] != hand_before,
                       "contest": spend.contest.get(q), "plies": spend.plies.get(q)}
            outcomes.append(outcome)
            emit(RD.stage(f"{label}: {named}", outcome["seconds"], f"{q}: {heard}", slot="ask", kind="lambda", topic=spend.plain(), question=q,
                          witness=spend.witness.get(q), outcome=outcome))
            if got is not None:
                have(got[0], f"the best of the moves read after {label}")

        asked_further: set = set()

        def ask_further(u: str, far: int) -> bool:
            """THE MOVE IN HAND ASKED FURTHER, within `far` own moves of theirs (the head; the slot `how_far`, `slots.HowFar`): one
            question; True where the move keeps less by it."""
            asked_further.add(u)
            t0, was = time.time(), self._after[u]["forced"]
            deep = after_move(b, u, 1, far)
            now = max(was, deep["forced"])
            if now > was:
                self._after[u] = {**self._after[u], "forced": now, "forced_by": deep["forced_by"]}
            outcome = {"question": "returns_further", "topic": f"further:{u}", "seconds": round(time.time() - t0, 6), "hand_changed": False, "closed": True, "width_removed": now - was}
            outcomes.append(outcome)
            emit(RD.stage(f"the move in hand asked further: {b.san(chess.Move.from_uci(u))}", time.time() - t0,
                          f"within {far} moves of theirs they force {worth(now)} (by {', '.join(deep['forced_by']) or 'a line'}), more than the {worth(was)} read within a move: it keeps less by it, and the proposer is asked again"
                          if now > was else f"within {far} moves of theirs they force no more than was read ({worth(was)}): it stands",
                          moves=[RD.move(b, u)], slot="ask", kind="lambda", question="returns_further", topic={"id": f"further:{u}", "kind": "further", "about": {"move": u}}, outcome=outcome))
            return now > was

        while True:   # the rounds; then the move in hand asked further, and where it keeps less by that the proposer is asked again
            while True:
                n += 1
                words = self.propose(topics, look)
                spend = next((t for t in topics if words[t.id][0] == "spend"), None)
                emit(RD.stage(f"round {n}: the proposer", 0.0, "; ".join(f"{t.said()}: {words[t.id][0].upper()} ({words[t.id][1]})" for t in topics), slot="propose", kind=self.proposer,
                              verdicts={t.id: {"word": words[t.id][0], "why": words[t.id][1]} for t in topics}, topics=[t.plain() for t in topics]))
                if spend is None:
                    break
                if n >= most or (limit is not None and time.time() - began > limit) or LS.FUSED[0]:
                    why_done = f"the limit was met ({'the rounds' if n >= most else 'the positions' if LS.FUSED[0] else 'the time'}) with topics still open"
                    break
                ask_one(spend, f"round {n}")
            # (3) CHOOSE
            got = self.choose(look)
            if got is None:
                first = chess.Move.from_uci(hand)
                emit(RD.stage("the choice", 0.0, f"{b.san(first)}, the first legal move: no move was read, so nothing chose it ({why_done})", moves=[RD.move(b, first)], slot="choose", kind=None, done=why_done))
                emit(RD.end(RD.move(b, first), "unchosen"))
                return Turn(first, ev)
            u, net, forces, equal = got
            # (3b) THE PLAN AND ITS EXECUTION (stage AT): among the moves the tactics leave standing
            plan = self._execute(u, topics, emit, ask_one, lambda: None if limit is None else limit - (time.time() - began)) if self.planner is not None and self.slot_propose.bounds and why_done == ENDED_BY_ITSELF else None
            if plan is not None:
                u, net, forces = plan["move"], plan["keeps"], self._forces.get(plan["move"], 0)
                have(u, "the plan, among the moves the tactics leave standing")
            if LS.FUSED[0] or (limit is not None and time.time() - began > limit):   # the limit met after the rounds (the plan, the further question): the move in hand is played
                why_done = why_done if why_done != ENDED_BY_ITSELF else "the limit was met (the positions or the time) after the rounds"
                break
            if not (self.slot_propose.bounds and why_done == ENDED_BY_ITSELF) or u in asked_further or "forced" not in self._after.get(u, {}) or self._after[u].get("mates"):
                break
            far = self.slot_far.further(self, u)   # THE SLOT `how_far`: asked once of a move; None: the move is not asked further
            if far is None or not ask_further(u, far):
                break
        move = chess.Move.from_uci(u)
        rests = [t.id for t in topics if (t.kind in AGAINST_US and u in t.known.get("answers", {})) or (t.kind in OURS + ("candidate",) and t.about.get("move") == u and t.asked) or t.kind == "our_moves" and t.asked]
        unmet = [t.said() for t in topics if t.kind in AGAINST_US and "answers" in t.asked and u not in t.known.get("answers", {})]
        closed = [t for t in topics if t.asked and t.width == 0]
        told = {"questions": len(outcomes), "changed_the_move": sum(o["hand_changed"] for o in outcomes), "closed_a_topic": sum(o["closed"] for o in outcomes),
                "width_removed": sum(o["width_removed"] or 0 for o in outcomes), "seconds": round(sum(o["seconds"] for o in outcomes), 6)}
        because = [{"topic": t.id, "claim": t.said(), "range": t.range, "settled": t.settled, "witness": t.witness} for t in topics if t.id in rests]
        text = (f"{b.san(move)}: it keeps {worth(net)} by what was read" + (f" and forces {worth(forces)}" if forces else "")
                + (f"; picked by the plan among the moves the tactics leave standing ({'; '.join(f'{a}: {w}' for a, w in plan['does']) or 'the margin grows'}), and the plan outlasts their reply" if plan is not None
                   else f"; {equal - 1} other moves are its equals and nothing read tells them apart" if equal > 1 else "") + (f"; NOT MET: {'; '.join(unmet)}" if unmet else "")
                + f"; done because {why_done}; rests on {len(rests)} topics; of {told['questions']} questions asked {told['changed_the_move']} changed the move in hand and {told['closed_a_topic']} closed a topic")
        emit(RD.stage("the choice", 0.0, text, moves=[RD.move(b, move)], slot="choose", kind="from_topics", net=net, forces=forces, equal=equal, rests_on=rests, because=because, not_met=unmet, done=why_done, rounds=n, plan=plan,
                      outcomes=told, left_open=[t.id for t in topics if t.width != 0]))
        emit(RD.end(RD.move(b, move), "topics"))
        if why_done == ENDED_BY_ITSELF:   # a reading cut by a limit is not kept: it is read again
            self.memory.put(key, ev, self._how)
        return Turn(move, ev)


# ==================================================================================================== THE KINDS IN THE SLOTS (`slots.py`)
# Each is the approach of today, moved out of the loop (roadmap R22). `r` is the reader: what a kind may read of it is said in `slots.py`.
class Plain(SL.Proposer):
    """THE KIND `plain` (the head): the heaviest open topic is asked; a topic the move in hand already answers is told no."""
    name, asks_all = "plain", False

    def words(self, r, topics: list, look: dict) -> dict:
        hand = r.choose(look)
        words = {}
        for t in topics:
            if self.asks_all and t.next is not None:
                continue   # the kind `all`: no topic with a question left is told no
            if t.next is None:
                words[t.id] = ("no", t.settled or "no question is left")
            elif hand is not None and t.kind in OURS and t.stake != UNKNOWN and hand[1] + hand[2] >= t.stake:
                words[t.id] = ("no", f"the move in hand already keeps {worth(hand[1])} and forces {worth(hand[2])}: as much as is at stake here")
            elif hand is not None and t.kind in AGAINST_US and "holds" not in t.asked and t.kind != "must_meet" and t.stake != UNKNOWN and r._leaves_forced(hand[0]) == 0 and "returns" in r._asked_kinds:
                words[t.id] = ("no", "the move in hand was read through their next move and they force nothing after it")
            elif hand is not None and t.kind in AGAINST_US and "answers" in t.asked and hand[0] in t.known.get("clear", []):
                words[t.id] = ("no", "the move in hand meets it and nothing forced follows")
        open_ = [t for t in topics if t.id not in words]
        if open_:
            first = max(open_, key=lambda t: (t.kind == "must_meet", t.stake, t.kind in AGAINST_US, t.kind != "our_moves"))
            for t in open_:
                words[t.id] = ("spend", f"the heaviest open topic: its next question is `{t.next}`") if t is first else ("wait", f"a heavier topic is open ({first.said()})")
        return words


class All(Plain):
    """THE KIND `all`: no topic with a question left is told no; to judge another kind against. It ends by itself: its questions are counted."""
    name, asks_all = "all", True

    def rounds(self, r, topics: list) -> int:
        return sum(len(QUESTIONS[t.kind]) for t in topics) + 1


class Listed(SL.Proposer):
    """THE KIND `listed`: the questions of a list given to the reader, in its order (`Questions(listed=...)`); to replay a reading."""
    name = "listed"

    def words(self, r, topics: list, look: dict) -> dict:
        words = {t.id: ("no", "not the next in the list") for t in topics}
        while r._todo:
            tid, q = r._todo.pop(0)
            t = next((t for t in topics if t.id == tid), None)
            if t is not None and t.next == q:
                words[tid] = ("spend", "the next in the list")
                break
        return words

    def rounds(self, r, topics: list) -> int:
        return sum(len(QUESTIONS[t.kind]) for t in topics) + 1


class BStar(SL.Proposer):
    """THE KIND `bstar` (the head): every move a claim with two bounds; separation, else prove best, else disprove rest. A move asked
    as a claim gets its topic here."""
    name, bounds = "bstar", True

    def rounds(self, r, topics: list) -> int:
        return 3 * r.board.legal_moves.count() + len(topics) + 2

    def words(self, r, topics: list, look: dict) -> dict:
        words = {t.id: ("no", "not asked by this kind: what they obtain or force after a move is read on the move") for t in topics}
        first = next(t for t in topics if t.kind == "our_moves")
        if first.next is not None:
            words[first.id] = ("spend", "every move of ours gets its bounds: what each gives up at once")
            return words
        bd = r.bounds(topics)
        if not bd:
            return words
        by_move = {t.about["move"]: t for t in topics if t.kind == "candidate"}
        threat = {t.about["move"]: t for t in topics if t.kind in ("we_threaten", "we_check")}
        order = sorted(bd, key=lambda u: (-bd[u][1], -(bd[u][0] if bd[u][0] is not None else -LS.MATE - 1)))   # the highest upper bound first
        b = order[0]
        lo_b = bd[b][0]

        def claim(u: str) -> Topic:
            if u not in by_move:
                t = Topic(f"candidate:{u}", "candidate", UNKNOWN, {"move": u, "san": r.board.san(chess.Move.from_uci(u))})
                t.lo, t.hi = -LS.MATE, bd[u][1]
                by_move[u] = t
                topics.append(t)
                words[t.id] = ("no", "")
            return by_move[u]

        def spend(t: Topic, why: str) -> dict:
            words[t.id] = ("spend", why)
            return words

        def lowers(u: str):
            """A question that can bring the upper bound of `u` down: does a reply meet its threat, else what they force after it."""
            if u in threat and "holds" not in threat[u].asked:
                return threat[u]
            return claim(u) if "forced" not in r._after[u] else None

        if lo_b is not None and all(lo_b >= bd[u][1] for u in order[1:]):
            for t in topics:
                if t.kind == "candidate" and t.about["move"] == b:
                    words[t.id] = ("no", "SEPARATED: its lower bound is at least the upper bound of every other move")
            return words
        highest_lo = max((bd[u][0] for u in bd if bd[u][0] is not None), default=None)
        if lo_b is None or lo_b < highest_lo:
            # PROVE BEST: the move with the highest upper bound is asked its next question
            t = claim(b) if "forced" not in r._after[b] else lowers(b)
            if t is not None:
                return spend(t, f"PROVE BEST: {r.board.san(chess.Move.from_uci(b))} has the highest upper bound ({worth(bd[b][1])}) and its lower bound is {'open' if lo_b is None else 'not the highest'}")
        for u in order[1:] if lo_b is not None else order:
            if lo_b is not None and bd[u][1] <= lo_b:
                break
            t = lowers(u)
            if t is not None:   # DISPROVE REST: the next-highest upper bound that still stands above and can be asked
                return spend(t, f"DISPROVE REST: {r.board.san(chess.Move.from_uci(u))} could still keep {worth(bd[u][1])}, above what {r.board.san(chess.Move.from_uci(b))} is shown to keep")
        t = lowers(b)
        if t is not None:
            return spend(t, f"the upper bound of {r.board.san(chess.Move.from_uci(b))} is asked: nothing else is left to ask")
        return words   # not separated, and nothing left to ask within the horizon: said by the choice (its equals)


class HandThree(SL.HowFar):
    """THE KIND `hand_three` (the head, roadmap R7): the move the reading stands on is asked what they force within `FURTHER_MOVES`
    of their own moves; no other move is. A fixed number, whatever the position: a kind that says where the depth is worth its
    positions is another kind of this slot."""
    name = "hand_three"

    def further(self, r, move: str) -> int | None:
        return FURTHER_MOVES


class BothThree(HandThree):
    """THE KIND `both_three`, THE DEFAULT since 2026-12-29 (Kaveh's word on roadmap D15; roadmap R7 step 3; SYSTEM_SPEC 9, (81)): `hand_three`, and what a check or a threat of OURS forces is
    read to `FURTHER_MOVES` of our own moves, not two: the move, their every reply, our next move, their every reply, and what
    then follows. Why: of the puzzles still wrong, the answer is worth more than the move played in 28 of 140 once what it forces
    is read one move further (`catspace/engine/missed.py`), and the reader's answer costs a few thousandths of a second."""
    name = "both_three"

    def ours(self, r) -> int:
        return FURTHER_MOVES


class TwoMoves(SL.HowFar):
    """THE KIND `two_moves`: no move is asked further. KEPT; why not: the losses sorted `too_shallow` (roadmap R7, step 1)."""
    name = "two_moves"

    def further(self, r, move: str) -> int | None:
        return None


class Taken(SL.Keeps):
    """THE KIND `taken` (the head, roadmap R7 step 2): what the move itself takes off the board (`lambda_search.taken`), less THE LARGER
    of what they obtain at once after it and what they force after it. Each thing is counted once: what they take back is not in what
    the move takes, and their one next move either takes at once or begins what it forces."""
    name = "taken"

    def takes(self, r, move: str) -> int:
        return LS.taken(r.board, chess.Move.from_uci(move))

    def keeps(self, r, move: str, after: dict) -> int:
        # their one next move: their best taking by the reader's stake of it (what the exchange on its place leaves them, less
        # what we then take elsewhere: the race), or what they force
        return self.takes(r, move) - max(after["lost"], after.get("forced", 0))

    # THE UPPER BOUND OF A MOVE THAT THREATENS stays `Keeps.promised`, the two added, though for a taking that threatens the stake
    # holds what the move takes already (the second review of 2026-12-29). The exact count (`keeps + stake - takes`) was built and
    # MEASURED WORSE on the puzzles (roadmap R7, step 2). An upper bound is a bet on what to ask, not a claim: the loose one asks a
    # taking that threatens whether its threat holds more often, and once it is asked the bounds are `shown`'s, which is exact.

    def gains(self, keeps: int, forces: int) -> int:
        return max(max(keeps, 0), forces)   # what the choice keeps is already the larger of the two once it was asked (`shown`)

    def shown(self, keeps: int, forces: int) -> tuple:
        # shown against every reply: it is kept, not only hoped for. The reader's count of the line holds what the move takes and
        # their reply already (`rust/threats_reader/src/reader.rs`, the balance since the root), so it stands BESIDE what the move
        # keeps, the larger of the two, and is never added to it (found by the review of 2026-12-29: a pawn counted twice).
        both = LS.MATE if forces >= LS.MATE else max(keeps, forces) if forces > 0 else keeps   # nothing forced: what it keeps, no more
        return both, both


class TakenPure(Taken):
    """THE KIND `taken_pure`: `taken`, with their best taking counted by the exchange on its place ALONE (`after_move`,
    `taken_back`), not by the reader's stake of it. Built after the second review of 2026-12-29, which showed a position where the
    stake credits us twice (`4r3/Np4pp/6k1/8/6n1/4N1P1/nr3P1P/5K2 b`: the knight takes with check, the pawn takes back, and the
    stake of that taking is already less the pawn our rook takes after). KEPT; why not: MEASURED WORSE on the puzzles (roadmap R7, step 2, with
    the numbers). A reading of why, not shown: a taking of theirs that lets us take more elsewhere is no loss; the stake says
    so and the exchange alone does not."""
    name = "taken_pure"

    def keeps(self, r, move: str, after: dict) -> int:
        return self.takes(r, move) - max(after["taken_back"], after.get("forced", 0))


class TakenMax(Taken):
    """THE KIND `taken_max`: what a move keeps as `taken` counts it, and its bounds where it threatens AS THEY WERE (the upper bound
    adds the stake of the threat to what the move keeps; what it was shown to force is in the upper bound alone). KEPT, so that
    the mend of the bounds can be measured by itself; why not: a move shown to force mate stands below a move that takes a pawn,
    and a taking that threatens has what it takes twice in its upper bound."""
    name = "taken_max"

    def promised(self, r, move: str, keeps: int, stake: int) -> int:
        return SL.Keeps.promised(self, r, move, keeps, stake)

    def shown(self, keeps: int, forces: int) -> tuple:
        return SL.Keeps.shown(self, keeps, forces)

    def gains(self, keeps: int, forces: int) -> int:
        return SL.Keeps.gains(self, keeps, forces)


class TakenSum(Taken):
    """THE KIND `taken_sum`: what the move takes off the board, less what they obtain at once AND what they force, both. KEPT; why not:
    what they force is read from the same position as what they obtain at once, so a unit left to be taken is in both (rook takes
    queen, pawn takes rook, while a bishop of theirs may first poke and then take the rook: 9 - 5 - 4 read as nothing kept)."""
    name = "taken_sum"

    def keeps(self, r, move: str, after: dict) -> int:
        return self.takes(r, move) - after["lost"] - after.get("forced", 0)

    def gains(self, keeps: int, forces: int) -> int:
        return SL.Keeps.gains(self, keeps, forces)

    def promised(self, r, move: str, keeps: int, stake: int) -> int:
        return SL.Keeps.promised(self, r, move, keeps, stake)

    def shown(self, keeps: int, forces: int) -> tuple:
        return SL.Keeps.shown(self, keeps, forces)   # as it was: what a move was shown to force stood in its upper bound alone


class Stake(TakenSum):
    """THE KIND `stake`, the only kind until 2026-12-29: the stake the reader gives the move as a row of order 0 (the first look's
    `can_take`; 0 where it is no such row), less what they obtain at once and what they force. KEPT; why not: that stake is already
    what the exchange on its place leaves LESS what they take at once elsewhere (`rust/threats_reader/src/reader.rs`, `stake_of`), so
    what they take back was counted twice (a queen won for a rook read as a pawn lost), and a king's taking is no row of order 0
    where they take a pawn elsewhere (found by `catspace/engine/missed.py` on the puzzles of the baseline)."""
    name = "stake"

    def takes(self, r, move: str) -> int:
        return r._gain.get(move, 0)


class PromiseSpent(SL.Again):
    """THE KIND `promise_spent` (the head, roadmap R16): the moves after which the position has stood before in this game."""
    name = "promise_spent"

    def spent(self, board: chess.Board) -> set:
        out = set()
        for m in list(board.legal_moves):
            board.push(m)
            if board.is_repetition(2):
                out.add(m.uci())
            board.pop()
        return out


class Blind(SL.Again):
    """THE KIND `blind`: the past is not read. KEPT; why not: games ahead were drawn by repetition (roadmap R16)."""
    name = "blind"

    def spent(self, board: chess.Board) -> set:
        return set()


class AsPromising(SL.Standing):
    """THE KIND `as_promising` (the head): a move stands where it could keep as much as the move in hand could (its upper bound) and
    is not shown to keep less; a move whose promise is spent does not stand beside the move in hand."""
    name, by_upper = "as_promising", True

    def stand(self, order: list, bounds: dict, hand: str, spent: set) -> list:
        lo = bounds[hand][0]
        most = bounds[hand][1] if self.by_upper else lo
        return [v for v in order if v in bounds and bounds[v][1] >= most and (bounds[v][0] is None or bounds[v][0] >= lo) and (v == hand or v not in spent)]


class NotShownWorse(AsPromising):
    """THE KIND `not_shown_worse`: a move stands where it is not shown to keep less than the move in hand keeps. KEPT (the head)."""
    name, by_upper = "not_shown_worse", False


PROPOSER_KINDS = {"plain": Plain, "all": All, "listed": Listed, "bstar": BStar}
FURTHER_KINDS = {"both_three": BothThree, "hand_three": HandThree, "two_moves": TwoMoves}
AGAIN_KINDS = {"promise_spent": PromiseSpent, "blind": Blind}
TAKING_KINDS = {"taken": Taken, "taken_pure": TakenPure, "taken_max": TakenMax, "taken_sum": TakenSum, "stake": Stake}
STANDING_KINDS = {"as_promising": AsPromising, "not_shown_worse": NotShownWorse}
KINDS = {"propose": PROPOSER_KINDS, "how_far": FURTHER_KINDS, "keeps": TAKING_KINDS, "again": AGAIN_KINDS, "standing": STANDING_KINDS, "replies": REPLIES_KINDS}   # by the slot's name in `interface.SLOTS`
assert (tuple(PROPOSER_KINDS), tuple(FURTHER_KINDS), tuple(AGAIN_KINDS), tuple(STANDING_KINDS), tuple(REPLIES_KINDS), tuple(TAKING_KINDS)) == (PROPOSERS, FURTHER, AGAIN, STANDING, BRANCH_ORDER, TAKING)
