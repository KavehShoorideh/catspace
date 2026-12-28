"""THE ENGINE: THIS IS THE ONE INTERFACE (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); Kaveh: "a simple interface that, when
loads, is able to either take a position and do an analysis, or take a position and start playing from there ... one interface, and it's
very clear that this is it").

Everything that asks the engine anything comes through here, and through nothing else:

    from catspace.engine import engine
    e = engine()                                       # THE engine: the loop by questions; another kind by its name (`LOOPS`)
    record = e.analyse(fen)                            # ANALYSIS MODE: one position read to its end; the record `reading/1`
    game = e.play(fen, against="self")                 # GAME MODE: play on from a position; the record `game/1`
    session = e.take(fen)                              # or step by step: a position taken in and carried
    session.apply("e2e4"); session.read(); session.move(seconds=5)
    session.ponder()                                   # while the OTHER side is to move: its replies read ahead, `conditionals/1`

    python -m catspace.engine analyse "<fen>" [--seconds S] [--json]
    python -m catspace.engine play "<fen>" [--against self|stdin|stockfish] [--seconds S] [--most N] [--json]
    (both take `--loop by_questions|as_built`; the first is the default)

WHERE THINGS ARE:
    `interface.py`   `Engine` (abstract), `Session`, `engine()`; the LOOP, a door (`LOOPS`); the SLOTS of the loop by questions (`SLOTS`,
                     each written as what it takes and gives, with the piece that exists for it and where that piece lives today).
    `by_questions.py`    the loop by questions, as far as it is built.   `lambda_search.py`    the lambda search, standing alone.
    `outcomes.py`    the log of every question asked and what came of it, with the labels of a bet.   `hinges.py`    what an answer hangs
                     on in the position. Neither is part of a reading: they judge one afterward.
    `memory.py`      the readings of the game at hand, kept by the position: what was read is not read again.
    `reading.py`     the format of what comes out: the events and the record `reading/1` of one reading, `game/1` of a game,
                     `conditionals/1` of the other side's replies read ahead.
    `__main__.py`    the command line above.
    `measure.py`     THE STANDING MEASURE of the engine: puzzles, positions of games, one whole game, a match; the same run every time.
    `uci.py`         the engine behind UCI, for match runners and front ends: `python -m catspace.engine.uci`.
    `versus.py`      two kinds of the engine against each other over whole games from the same openings: the same games every time.
    `budget.py`      the workers and the memory a run may take; a run that grows past it stops itself.
    `lost_games.py`  where the games of a match are lost: every decision of the lost games sorted by the right trace.
What is NOT here yet is said in `SLOTS`: the pieces live where they were built and are slotted in one at a time (`docs/ENGINE_INVENTORY.md`,
written by `inventory.py`, counts what the engine calls today and what it does not).
"""
from catspace.engine.interface import LOOPS, SLOTS, Engine, Session, engine

__all__ = ["engine", "Engine", "Session", "LOOPS", "SLOTS"]
