"""THE BUDGET OF A RUN: HOW MANY WORKERS AND HOW MUCH MEMORY EACH (2026-12-27, roadmap R18; SYSTEM_SPEC 9, 'DERIVED FACTS', (64); Kaveh:
"you need to give a CPU, memory, and storage budget to each sub-agent, including yourself ... not spawn too many hungry processes
at once", after a run of games across every core filled the machine's memory and the machine stopped).

What it is: the one place the runners of `catspace/engine` (the standing measure, the right trace, the match, `versus`) take their
number of workers from and ask whether a process has grown past what it may hold. An expiry in time does not stop a run that
grows; this does.
INTERFACE.
  `WORKERS`           the workers a run across the cores starts by default: every core but `SPARE`, so the person's own programs go on;
                      the environment's `CATSPACE_WORKERS` sets it lower where another run or a sub-agent works beside this one.
  `WORKER_MIB`        the most one process of a run may hold, in MiB. With `WORKERS` it is the memory budget of the run.
  `TASKS_A_WORKER`    a worker is replaced by a fresh one after this many tasks, so that what a library keeps is given back.
  `held_mib() -> float`     the most this process has held so far.
  `check(what="")`          raises MemoryError where this process has held more than `WORKER_MIB`: the run stops and says why.
Takes: nothing but the process it is called in. Who calls: `measure.py`, `right_trace.py`, `versus.py`, `uci.py`; `tests/test_versus.py`.
NOT IN IT: a budget of disk (each runner's head says where it writes; all of it is rows of text under `artifacts/`); the outside
program's own memory (set where it is started: `Hash`).
"""
from __future__ import annotations

import os
import resource
import sys

SPARE = 2                                               # INVENTED: cores left to the person
WORKERS = int(os.environ.get("CATSPACE_WORKERS") or max(1, (os.cpu_count() or 1) - SPARE))   # fewer where something else runs beside
WORKER_MIB = 1500.0                                     # INVENTED: a process of the engine holds about 400 MiB over many games (measured 2026-12-27)
TASKS_A_WORKER = 25                                     # INVENTED


def held_mib() -> float:
    """The peak this process has held, in MiB (the system counts it in bytes on a Mac and in KiB elsewhere)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10


def check(what: str = "") -> None:
    held = held_mib()
    if held > WORKER_MIB:
        raise MemoryError(f"over the memory budget{' in ' + what if what else ''}: this process has held {held:.0f} MiB, more than the {WORKER_MIB:.0f} a process of a run may")
