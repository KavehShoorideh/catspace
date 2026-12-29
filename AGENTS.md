# AGENTS.md

Read **`repo_structure.md`** before adding or moving anything. This file is the short,
enforceable subset.

## Layout in one line

`catspace/` is the wrapper. It wires four components — encoder, planner, search, memory —
each holding competing **approaches**. A named end-to-end approach in
`catspace/approaches/` picks one per slot; `catspace/deployment/` consumes an end-to-end
approach and never reaches into a component directly.

## Rules

1. **No new top-level packages.** Everything is `catspace.*`. Never add a
   `sys.path.insert` — the package is installed editable; if an import fails, the import
   is wrong.

2. **Never write a relative data path.** Use the registry:
   ```python
   from catspace.io import paths
   paths.derived("x.npz")   paths.experiment("y.json")   paths.figure("z.png")
   ```
   `"data/derived/x.npz"` only works when the process was launched from the repo root.
   Third-party downloads go under `assets/`, never `data/`.

3. **`src/` ships; `experiments/` does not.** An approach's `src/` goes in the wheel and
   runs in the container. Shipping code must never import from an `experiments/` directory
   — if the engine loads it at play time, it belongs in `src/`.

4. **`experiments/`, `logs/`, `artifacts/`, `data/` never get an `__init__.py`.** That is
   what keeps them out of the wheel. They stay importable as PEP 420 namespace portions.

5. **Every approach folder has an entry in its `approaches.md`, and vice versa.** Schema
   in `repo_structure.md`. Run `python scripts/check_approaches.py` — it fails on drift
   and validates that every end-to-end config's slots resolve.

6. **Name approaches by string** (`"search:puct_mcts"`) in end-to-end configs. Only
   `catspace/registry.py` does deep imports.

7. **Subgoals enter through the prior, never the value.** The value is the global
   objective (`catspace/interfaces.py`, DECISIONS §8).

8. **Never rewrite dated or archived docs** to match the current layout — JOURNAL.md,
   MILESTONES.md, `research/docs/archive/`, `research/docs/writing/`,
   `research/weekly_report/`. They are the research record. Add a banner if needed.

9. **Tests**: cross-component and integration in root `tests/`; one-approach unit tests in
   `approaches/<name>/tests/`.

10. **No number is quoted in a doc unless a script printed it.** Runs print their numbers as
    observations (`OBS` lines). With one or two isolated runs -- which is what we can afford --
    do NOT write hard verdicts: journal the numbers as directional guides, never as facts to
    lean on later (Kaveh 2026-09-04). An `approaches.md` entry with no results says `—`.

11. **Lean is the source of truth for every frame and lemma.** Before writing a rule, frame or lemma, search
    `docs/LEAN_INDEX.md` (`python -m catspace.incubator.analyst.lean_index search <words>`) and the git history; use
    what is proved (mirror it, with a test against it); prove a new one before relying on it; rebuild the index
    (`... lean_index build`) after adding theorems (Kaveh 2026-10-10).

12. **Build to the spec.** `docs/SYSTEM_SPEC.md` is the design of the analyst engine. Before building anything in
    `catspace/incubator/analyst` or `rust/engine`, read its sections 1, 11, 12, 14, 15 and the section the work serves; name
    that section and piece in the plan note, the commit and the report. Write the interface of a new part (what it takes, what
    it returns, who calls it) before its body; pieces talk only through such interfaces, and nothing duplicates a piece that
    exists. If a plan and the spec disagree, or the spec is silent on a choice that shapes an interface, stop and say so; never
    diverge silently. A design decision goes into the spec the same turn it is made (Kaveh 2026-11-16).

13. **Search what exists before building, and index what you build.** Before writing a piece, run
    `python -m catspace.incubator.analyst.piece_index search <words>` with the words for it AND the other words for the same thing
    (compiler / translator; reason / provenance / support), and read what it returns; then the git history and `docs/ANALYST_PLAN.md`.
    Say in the plan note what was found and what is reused. `docs/PIECE_INDEX.md` is made by the program from every file's own head
    (so every new file gets a head saying what it is, what it takes and gives, who calls it); `docs/PIECE_MAP.md` is kept by hand, one
    line a capability in the words one would ask with, its paths and its state. The commit that adds or renames a piece adds its
    map line and runs `... piece_index build`; `... piece_index check` fails when either is behind (Kaveh 2026-12-22).

14. **Where the approach is unsure and what the piece must deliver is known, write the interface.** The piece becomes a
    slot with a written contract (what it takes, what it gives, who calls it); the approach of today is its first kind, and
    another (a learned one, say) can be given in its place without touching the caller. A choice the code makes by a fixed
    number or a branch on a name is not yet such a slot. Record every slot where the next agent will look: `SLOTS` in
    `catspace/engine/interface.py`, `docs/ENGINE_INVENTORY.md`, a line in `docs/PIECE_MAP.md`, and the spec (Kaveh 2026-12-28).

## Working habits

For every agent and sub-agent. They come from a review of one long session's mistakes (Kaveh 2026-12-27 and
2026-12-28). The one behind all of them: do not move to the next item while the last one holds something unverified.

1. **A surprising number is a defect until traced.** Before it goes into a doc or a report, open the games or rows
   behind it. Do not infer what happened in a game from a count.

2. **Find where the time goes before designing around it.** Profile one decision or one run first; do not assume
   which piece is the cost.

3. **Measure cost in the same step as strength.** Every strength number is reported with the positions a decision and
   the seconds beside it, in the same report and the same commit.

4. **An independent review after each item, not after several.** A defect found late withdraws every number measured
   on top of it.

5. **Do not carry a known gap from item to item.** A suite that has not run, or a "done when" only partly met, is
   mended or made a roadmap item before the next item starts.

6. **Every job has a budget.** State the processor, memory and storage budget of a run before starting it, for
   yourself and for each sub-agent, and keep to it. Run it in one process and watch its memory before going across
   cores. One hungry job at a time (`catspace/engine/budget.py` holds the worker count and the check).

## Commands

```bash
.venv/bin/python -m pytest -q -m engine   # the engine of today: 116 tests, about a minute (2026-12-29); run it after every change
.venv/bin/python -m pytest -q -m older    # the engines before it: about 4000 tests, hours, known red (docs/ROADMAP.md R23)
.venv/bin/python scripts/check_approaches.py
catspace-uci | catspace-server | catspace-banksync
docker compose -f catspace/deployment/docker/docker-compose.yml up
```
