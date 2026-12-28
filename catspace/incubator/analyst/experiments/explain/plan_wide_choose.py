"""MOVED 2026-12-27 (roadmap R2; AGENTS rule 3; SYSTEM_SPEC 9, 'DERIVED FACTS', (62)): the engine loads this piece, so it lives where
the engine ships: `catspace/engine/explain/plan_wide_choose.py`. What this file is: the old name, kept so that every experiment and written command that says it
still runs. Takes and gives: what `catspace.engine.explain.plan_wide_choose` does; an import of this name gives that very module (one object, not a copy);
run as a program it runs that module. Who calls: the experiments of this folder, older tests, a person."""
import sys

if __name__ == "__main__":
    import runpy
    runpy.run_module("catspace.engine.explain.plan_wide_choose", run_name="__main__", alter_sys=True)
else:
    import catspace.engine.explain.plan_wide_choose as _moved
    sys.modules[__name__] = _moved
