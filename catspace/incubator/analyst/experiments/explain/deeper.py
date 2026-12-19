"""THE SAME MISTAKES, THE READER DEEPER (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"; the question after the seed facts did
not sort the quiet mistakes: how many of them are tactics out of the reader's reach).

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.deeper`, OBS lines: for each setting of the reader (`limits.LADDER`: its fuse and
the depth of each order), the share explained of all the mistakes and of the quiet ones, the false alarms, and the seconds. The kind of a mistake is
the one read from the outside program's line, the same at every setting. It decides no move. Workers expire. One sample: guides.
"""
from __future__ import annotations

import time

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain.mistakes import load
from catspace.incubator.analyst.experiments.explain.quiet import QUIET


def main() -> None:
    rows = load()
    for name, fuse, depths in L.LADDER:
        t = time.time()
        out = E.run(rows, fuse, depths)
        quiet = [r for r in out if r["kind"] == QUIET]
        ex = lambda rs: sum(r["verdict"] in (E.PUNISHED, E.MISSED) for r in rs)
        wrong = sum(r["verdict"] == E.NOT_THE_REASON for r in out)
        orders = sorted({(r["fact"] or "").rsplit("order ", 1)[-1] for r in out if r["verdict"] in (E.PUNISHED, E.MISSED)})
        by_order = ", ".join(f"order {o}: {sum(1 for r in out if r['verdict'] in (E.PUNISHED, E.MISSED) and (r['fact'] or '').endswith('order ' + o))}" for o in orders if o.isdigit())
        print(f"OBS deeper `{name}` (fuse {fuse}, depths {depths}): explained {ex(out)} of {len(out)} ({100 * ex(out) / len(out):.1f} percent); of the quiet "
              f"{ex(quiet)} of {len(quiet)} ({100 * ex(quiet) / len(quiet):.1f} percent); a fact that is not the reason {wrong}; explained by {by_order}; "
              f"{time.time() - t:.0f} s, {sum(r['seconds'] for r in out) / len(out):.1f} s of one core a mistake")


if __name__ == "__main__":
    main()
