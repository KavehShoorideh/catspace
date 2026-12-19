"""THE KINDS OF THE READER SIDE BY SIDE ON THE SAME MISTAKES (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "MATERIAL BY PROOF NUMBER, COUNTED ONLY
WHERE THE POSITION IS SETTLED"; the standing rule: where several methods compete they are kinds behind one door and a printed table decides).

INTERFACE: `python -m catspace.incubator.analyst.experiments.explain.kinds_table`, OBS lines: for each kind of `limits.KINDS`, the share explained of
all the mistakes and of the quiet ones, the facts that are not the reason, and the seconds; then, kind against the first kind, how many mistakes
changed their verdict each way. Writes `paths.experiment("explain", "kinds_table.json")`. It decides no move. Workers expire. One sample: guides.
"""
from __future__ import annotations

import json
import time

from catspace.incubator.analyst.experiments.explain import explain as E
from catspace.incubator.analyst.experiments.explain import limits as L
from catspace.incubator.analyst.experiments.explain.mistakes import load
from catspace.incubator.analyst.experiments.explain.quiet import QUIET
from catspace.io import paths


def main() -> None:
    rows = load()
    explained = (E.PUNISHED, E.MISSED)
    table, first = {}, None
    for name, settings in L.KINDS:
        t = time.time()
        out = E.run(rows, settings=settings)
        secs = time.time() - t
        quiet = [r for r in out if r["kind"] == QUIET]
        ex = lambda rs: sum(r["verdict"] in explained for r in rs)
        wrong = sum(r["verdict"] == E.NOT_THE_REASON for r in out)
        by_proof = sum(r["verdict"] in explained and "proof" in (r["fact"] or "") for r in out)
        print(f"OBS kinds `{name}`: explained {ex(out)} of {len(out)} ({100 * ex(out) / len(out):.1f} percent); of the quiet {ex(quiet)} of {len(quiet)} "
              f"({100 * ex(quiet) / len(quiet):.1f} percent); a fact that is not the reason {wrong}; explained by a fact found by proof {by_proof}; "
              f"{secs:.0f} s, {sum(r['seconds'] for r in out) / len(out):.1f} s of one core a mistake")
        verdicts = {(r["game"], r["ply"]): r["verdict"] in explained for r in out}
        alarms = {(r["game"], r["ply"]): r["verdict"] == E.NOT_THE_REASON for r in out}
        if first is None:
            first = (verdicts, alarms)
        else:
            won = sum(v and not first[0][k] for k, v in verdicts.items())
            lost = sum(first[0][k] and not v for k, v in verdicts.items())
            new_alarm = sum(v and not first[1][k] for k, v in alarms.items())
            gone_alarm = sum(first[1][k] and not v for k, v in alarms.items())
            print(f"OBS kinds `{name}` against the first: explained now and not before {won}, before and not now {lost}; a fact that is not the reason: "
                  f"new {new_alarm}, gone {gone_alarm}")
        table[name] = out
    with open(paths.experiment("explain", "kinds_table.json"), "w") as f:
        json.dump(table, f)


if __name__ == "__main__":
    main()
