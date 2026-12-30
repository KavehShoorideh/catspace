"""THE CONTRACTS OF THE LOOP'S CHOICES: WHERE IT READS AND HOW FAR, EACH A SLOT A KIND IS GIVEN INTO (2026-12-28, roadmap R22;
SYSTEM_SPEC 9, 'DERIVED FACTS', (69) and (70); AGENTS.md rule 14; Kaveh: "In any place where we're not sure what the approach should
be, but we're fairly confident of what the piece ought to deliver, then we should write a nice interface and record it in the
inventory and in the repo docs", asked of the hand rules for where and how deep to search, which a learning program should replace).

What it is: the written interface of each choice the loop by questions (`catspace/engine/by_questions.py`) makes about its own reading
and whose approach is not settled. A choice is a class here: what it takes, what it gives. The loop calls only these methods. The
approach of today is the first KIND of each, and its body is in `by_questions.py` beside the loop; another kind (a learned one) is an
object of the same class GIVEN FROM OUTSIDE in the place of a name, and the loop is not touched:

    engine(proposer=MyProposer(), further=MyHowFar())        # or Questions(fen, proposer=..., further=...)

Before this file the kinds of the proposer were branches inside the loop, the doors FURTHER, AGAIN and STANDING were names tested
inside it, and how far a reading goes was fixed numbers with no slot.

THE SLOTS HERE (the plan's slot has the same form and lives in `catspace/engine/plans.py`, `Planner`):
  `Proposer`   WHERE: which topic is asked next. The option `proposer`.
  `HowFar`     HOW FAR: to how many own moves of the other side a move of ours is read. The option `further`.
  `Again`      which moves bring back a position of this game, so that what they promise is spent. The option `again`.
  `Standing`   which moves the plan may pick among. The option `standing`.
  `Replies`    in which order the other side's replies are read while it thinks. The option `replies`.

WHAT A KIND MAY READ OF THE READER (`reader`, a `by_questions.Questions`; the same for every slot, and it changes nothing there):
  `reader.board`             the position, with the moves of the game where they are known
  `reader.bounds(topics)`    {a move of ours: (lower or None while open, upper)}: what it keeps by what was read
  `reader.known(move)`       what was read after a move: {"lost", "forced", "mates", ...}; empty where nothing was
  `reader.hand(look)`        the move the reading would play now: (move, what it keeps, what it forces, its equals), or None
  a topic (`by_questions.Topic`): `id`, `kind`, `stake`, `about`, `asked`, `next`, `range`, `known`
A kind keeps no state of one reading in itself: one object serves every reader of a game (the readings made for the other side too).

`kind(base, kinds, asked, what)`: the one way a name or an object becomes the piece in a slot.
Takes: plain values of the reader. Gives: plain values. Who calls: `by_questions.py` (the loop), `tests/test_slots.py`,
`catspace/engine/inventory.py` (it prints the table of slots and fails where a contract here is not in `interface.SLOTS`).
NOT A SLOT YET, said: the first look, how a question is answered, the choice, and the order in which the plan's moves are tried have
one kind each, inside the loop (`interface.SLOTS` says so of each). The questions that are not about one move of ours (does a reply
meet a threat; the first look) are read to `lambda_search.MOVES` own moves whatever the kind of `HowFar`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import chess

from catspace.engine.lambda_search import MATE

MOST_ROUNDS = 64   # INVENTED: a guard against a reading that does not end, where a kind of `Proposer` says no number of its own
FIRST_MOVES = 2    # their own moves a move of ours is read to at first: the least a threat of order 1 has (`lambda_search.MOVES`)


class Slot(ABC):
    """A choice of the loop. `name`: the word the record of a reading carries for the kind in it."""
    name: str = ""


class Proposer(Slot):
    """WHERE THE READING GOES NEXT. `bounds`: True where the kind keeps two bounds for every move, so that the choice is made by them
    (the plan and the further question are asked only then)."""
    bounds: bool = False

    @abstractmethod
    def words(self, reader, topics: list, look: dict) -> dict:
        """For EVERY topic its word: {topic id: (`spend` | `wait` | `no`, the reason)}. At most one `spend`: that topic is asked its
        next question. None told `spend`: the reading is done. The kind may add a topic to `topics` (a move asked as a claim); it
        gives the added topic a word too."""

    def rounds(self, reader, topics: list) -> int:
        """The most rounds of one reading."""
        return MOST_ROUNDS


class HowFar(Slot):
    """HOW FAR A READING GOES: a move of ours in own moves of the other side (`moves`, `further`), and what a check or a threat of
    ours forces in own moves of ours (`ours`). The same piece serves the reading made for the other side (`Questions.at`): one
    reasoning for either side. NOT THE SLOT'S YET, said: how far THEIR standing threats against us are read (the least, fixed)."""

    def moves(self, reader, move: str) -> int:
        """Within how many of their own moves the move is read at first. Asked at each of its two first readings (what they obtain
        at once after it, which reads one move whatever is said here; what they force after it)."""
        return FIRST_MOVES

    def ours(self, reader) -> int:
        """To how many of OUR OWN moves what a check or a threat of ours forces is read (the question `holds`): the move, their
        every reply, and what follows. Asked once a reading, of the position. Here: the least a threat of order 1 has."""
        return FIRST_MOVES

    @abstractmethod
    def further(self, reader, move: str) -> int | None:
        """The reading stands on `move` (asked once of a move, by the loop): within how many of their own moves it is asked again
        what they force, or None: it is not asked. Where they force more than was read the move keeps less and the proposer is
        asked again."""


class Keeps(Slot):
    """WHAT A MOVE OF OURS KEEPS: one number from what the move obtains and what the other side gets after it."""

    @abstractmethod
    def keeps(self, reader, move: str, after: dict) -> int:
        """What `move` (UCI) keeps at the reader's position, in pawns. `after`: what was read of the position after it
        (`by_questions.after_move`): `lost`, the reader's stake of their best taking (what the exchange on its place leaves them,
        LESS what we then take elsewhere); `taken_back`, what the exchange on its place leaves them and nothing else; `forced`, what
        they force within their own moves (absent where not read). All are read from the one position after the move: they are
        things the other side may do with its ONE next move, and a unit left to be taken may be in more than one of them."""

    def gains(self, keeps: int, forces: int) -> int:
        """WHAT A SIDE GETS, read off a reading's own choice: from what the choice says it keeps (`keeps`) and what it says it
        forces (`forces`). Who asks: a judge of readings (`right_trace.walk`). Here, as it was: what is kept, where above nothing,
        and what is forced, added (the choice says the two apart)."""
        return max(keeps, 0) + forces

    def promised(self, reader, move: str, keeps: int, stake: int) -> int:
        """THE UPPER BOUND OF A MOVE THAT THREATENS, before it was asked whether a reply meets it: from what it keeps and the stake of
        its threat (what follows were they to pass, counted by the reader from this position). Here, as it was until 2026-12-29:
        the two added."""
        return min(MATE, keeps + stake)

    def shown(self, keeps: int, forces: int) -> tuple:
        """THE TWO BOUNDS OF A MOVE ONCE IT WAS ASKED WHETHER A REPLY MEETS IT (the question `holds`): (lower, upper), from what it
        keeps (`keeps` above) and what it was shown to force against every reply (`forces`; 0: some reply meets it). `forces` is
        the reader's own count of the whole line from this position (what the move takes, their reply, what follows), so it is
        not a thing to add to `keeps`. Here, as it was until 2026-12-29: the lower bound is `keeps` alone, the upper adds them."""
        return keeps, min(MATE, keeps + forces)


class Again(Slot):
    """A POSITION OF THIS GAME COME BACK."""

    @abstractmethod
    def spent(self, board: chess.Board) -> set:
        """The legal moves (UCI) whose promise counts as spent: after them a position stands that stood before in the game `board`
        carries. The loop takes what such a move threatens out of its upper bound and prefers a move that goes somewhere new."""


class Standing(Slot):
    """THE MOVES THE PLAN MAY PICK AMONG."""

    @abstractmethod
    def stand(self, order: list, bounds: dict, hand: str, spent: set) -> list:
        """Of `order` (the legal moves as the rules list them), those the plan may pick among, in that order, the move in hand
        `hand` among them. `bounds`: {move: (lower or None, upper)}; the lower bound of `hand` is closed. `spent`: `Again.spent`."""


class Replies(Slot):
    """THE ORDER IN WHICH THEIR REPLIES ARE READ while they think."""

    @abstractmethod
    def order(self, board: chess.Board) -> list:
        """Every legal move (UCI) of the side to move on `board`, each once, the first to be read first."""


def kind(base: type, kinds: dict, asked, what: str):
    """The piece for a slot: `asked` is the name of a kind (`kinds`: name -> class) or an object of `base` given from outside."""
    if isinstance(asked, base):
        return asked
    if not isinstance(asked, str) or asked not in kinds:
        raise ValueError(f"no {what} `{asked}`: {tuple(kinds)}, or an object of `{base.__module__}.{base.__name__}`")
    return kinds[asked]()


CONTRACTS = {"propose": Proposer, "how_far": HowFar, "keeps": Keeps, "again": Again, "standing": Standing, "replies": Replies}
