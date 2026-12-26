"""THE MEMORY OF THE GAME AT HAND: WHAT WAS READ IS NOT READ AGAIN (2026-12-26, stage AQ; SYSTEM_SPEC 9, 'DERIVED FACTS', (54), and
section 11, "there is no cache beside the working memory: a reading of a position is an entry of the memory with its read set, found
again when the position, or one that agrees on the read set, is met again"; Kaveh: "when they do make a move, then we already have the
branch that we thought about ... And we keep going").

What it is: `Known`, the readings of one game kept by a key. An ENTRY is the events of one reading (`reading/1`), how it came to be
there (`read` at a turn of ours, `pondered` on the other side's time), and its READ SET, a door `READ_SETS`:
  `all`   the reading read the whole position, so its key is the position as text and it is found again only there (by whatever order
          of moves the position was reached). The widest read set, sound without a proof. THE KIND IN USE.
  A narrower kind (the places the lambda trees asked, recorded and not declared) makes an entry outlive a move that does not touch it.
  NOT BUILT: the trees keep no record of what they asked.
Nothing of the game is known here: a key is text, an entry a list of dicts.
Takes: `put(key, events, how)`, `get(key)`. Gives: the entry or None; `counts()` (entries, found again, not found).
Who calls: `by_questions.Questions` (`read`, `ponder`), `tests/test_ponder.py`.
NOT IN IT, said: an entry dropped when its position can no longer be reached; a limit of size; a memory across games.
"""
from __future__ import annotations

READ_SETS = ("all",)
HOWS = ("read", "pondered")


class Known:
    def __init__(self, read_set: str = "all"):
        if read_set not in READ_SETS:
            raise ValueError(f"no read set `{read_set}`: {READ_SETS}")
        self.read_set = read_set
        self._at: dict = {}
        self.found, self.missed = 0, 0

    def put(self, key: str, events: list, how: str) -> None:
        if how not in HOWS:
            raise ValueError(f"no way `{how}`: {HOWS}")
        self._at.setdefault(key, {"events": list(events), "how": how, "read_set": self.read_set})

    def get(self, key: str) -> dict | None:
        e = self._at.get(key)
        if e is None:
            self.missed += 1
        else:
            self.found += 1
        return e

    def has(self, key: str) -> bool:
        """Whether the key is known, counted as neither found nor missed."""
        return key in self._at

    def counts(self) -> dict:
        return {"entries": len(self._at), "found_again": self.found, "not_found": self.missed}
