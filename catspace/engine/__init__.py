"""THE ENGINE: THIS IS THE ONE INTERFACE (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); Kaveh: "a simple interface that, when
loads, is able to either take a position and do an analysis, or take a position and start playing from there ... one interface, and it's
very clear that this is it").

Everything that asks the engine anything comes through here, and through nothing else:

    from catspace.engine import Engine
    engine = Engine()
    record = engine.analyse(fen)                       # ANALYSIS MODE: one position read to its end; the record `reading/1`
    game = engine.play(fen, against="self")            # GAME MODE: play on from a position; the record `game/1`
    session = engine.take(fen)                         # or step by step: a position taken in and carried
    session.apply("e2e4"); session.read(); session.move(seconds=5)

    python -m catspace.engine analyse "<fen>" [--seconds S] [--json]
    python -m catspace.engine play "<fen>" [--against self|stdin|stockfish] [--seconds S] [--most N] [--json]

WHERE THINGS ARE:
    `interface.py`   `Engine`, `Session`; the LOOP behind them, a door (`LOOPS`); the SLOTS the loop by questions will fill (`SLOTS`,
                     each written as what it takes and gives, with the piece that exists for it and where that piece lives today).
    `reading.py`     the format of what comes out: the events and the record `reading/1` of one reading, `game/1` of a game.
    `__main__.py`    the command line above.
What is NOT here yet is said in `SLOTS`: the pieces live where they were built and are slotted in one at a time (`docs/ENGINE_INVENTORY.md`,
written by `inventory.py`, counts what the engine calls today and what it does not).
"""
from catspace.engine.interface import LOOPS, SLOTS, Engine, Session

__all__ = ["Engine", "Session", "LOOPS", "SLOTS"]
