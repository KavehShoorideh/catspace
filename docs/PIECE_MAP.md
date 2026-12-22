# THE PIECE MAP: what we can do, in the words one would ask with

KEPT BY HAND. One line a CAPABILITY: the words for it and the other words for the same thing, `::` the paths that give it, `::` its state. The states:
ASKED (called on the trunk `threats` or a branch off it today), KEPT (built and tested, called by nothing that plays today), OLDER (an earlier system,
its idea to be reused and its code not). A new piece gets its line in the commit that adds it (AGENTS.md rule 13). Search it and every file's head with
`python -m catspace.incubator.analyst.piece_index search <words>`; the list of every file is `docs/PIECE_INDEX.md`, made by the program.
Begun 2026-12-22 with what a search for derived facts turned up; it is NOT yet complete for the work before that day.

## Rules, logic and facts

- logic engine that names no game; rule evaluator; Datalog, GDL, bottom-up, semi-naive; rules read from text at run time :: `rust/engine/gdl/src/lib.rs` :: KEPT (certificate-hashed, not to be edited)
- the rules of chess as rule text; game description; base relations attack, slide, cell, legal, next :: `rules/chess.gdl` :: KEPT
- chess concepts as rule text; derived relations defended, hanging, pinned to the king, fork, open file, passed pawn, bishop pair :: `rules/concepts/chess.gdl`, `tests/test_plan78_21_concepts.py` :: KEPT
- relations between units as rule text; distance, flight squares of the king, opposition, pawn race, in the square :: `rules/concepts/chess_units.gdl` :: KEPT
- facts of a position from the rule text, the Python door; derived facts; fact layer; vocabulary :: `rust/engine/py/src/lib.rs` (`cs_engine.facts`), `catspace/incubator/analyst/discovery/game_store.py` :: KEPT
- derived facts that follow logic, as rule text; a guard that cannot guard; tie, relative pin (pinned to a unit worth more), tied off a square, false cover (a square that only looks covered), en prise, sole cover, two duties (overloaded) :: `rules/derived/chess_ties.gdl`, `catspace/incubator/analyst/experiments/explain/derived.py`, `tests/test_derived_ties.py` :: ASKED (by the plan's races through the door `limits.RACE_BEARING`, kind `bears`, since 2026-12-22)
- what the derived facts earn in the quiet choice; the table of the readings claims, plan, derived :: `catspace/incubator/analyst/experiments/explain/derived_choose.py` :: ASKED (a measurement; level with the kind asked, so no kind of the quiet choice reads them)
- worth of the kinds, given (9, 5, 3, 3, 1) and the royal kind; `outweighs` made from them as rule text :: `rules/given/chess/worth.json`, `rules/given/chess/royal.json`, `catspace/incubator/analyst/experiments/explain/derived.py` :: ASKED
- generic duty: what the other side wins by rule after a unit leaves; pinned to a threat; proved in Lean `Ideas.Duty` :: `catspace/incubator/analyst/discovery/regress.py` (`duty_after`, `duty`, `can_run`) :: ASKED (by the wish `shut`)
- effective defenders with reasons (illegal, pinned, overloaded, loses more); line relations: pin with bite, skewer, x-ray; disabled defence; hanging through a pin :: `catspace/incubator/analyst/defense.py`, `catspace/incubator/analyst/relations.py` :: OLDER
- compiler, translator from rule text (a description) to Rust; generated code; fast copy of the rules :: `catspace/incubator/analyst/discovery/gdl_to_rust.py`, `scripts/gdl_to_rust_make.py`, `rust/engine/game/tests/translated_agree.rs` :: KEPT (reached from tests only)
- updating after a move; incremental; keeping an answer while what it read has not changed; support, read set :: `rust/engine/game/src/keeper.rs` :: KEPT
- reason, provenance, explanation of a derived fact; which clause and which reads made it :: `catspace/incubator/analyst/discovery/gdl_to_rust.py` (the pass `explain`, plan 79.59) :: KEPT
- lemma language over the fact vocabulary; facts, claims, statements, the store :: `rust/engine/rep/src/lemma.rs`, `rust/engine/rep/src/fact.rs`, `rust/engine/rep/src/claim.rs`, `rust/engine/rep/src/store.rs` :: KEPT
- what is proved in Lean, searchable :: `catspace/incubator/analyst/lean_index.py`, `docs/LEAN_INDEX.md` :: ASKED
- what is built, searchable; this map and the index of files :: `catspace/incubator/analyst/piece_index.py`, `docs/PIECE_INDEX.md` :: ASKED

## Tactics said as ideas

- pin, relative pin, pinned to a unit worth more; fake guard (a pinned unit does not guard); pressure on a pinned piece :: `catspace/incubator/analyst/pin.py` :: OLDER
- overloaded defender; a guard with two jobs; a piece whose coming costs its other job :: `catspace/incubator/analyst/overload.py`, `rust/engine/tactics/src/sheet/subgoal.rs` (a count) :: OLDER
- what each piece is holding; jobs of a unit; guards found by removing pieces :: `catspace/incubator/analyst/jobs.py` :: OLDER
- deflection, drawing a guard away; needs and the ways to meet them :: `catspace/incubator/analyst/needs.py` :: OLDER
- back-rank mate as an idea :: `catspace/incubator/analyst/backrank.py` :: OLDER

## The player of the branch `explain`

- threat reader; safe moves; lambda trees by order; what a move loses or wins by force :: `catspace/incubator/analyst/experiments/threats/threat_reader.py`, `rust/threats_reader/src/lib.rs` :: ASKED
- proof-number search, df-pn; forced mate and forced material; the attacker's own moves as a door :: `rust/threats_reader/src/mate.rs`, `tests/test_mate_proof.py` :: ASKED
- the player; tactic first, safe moves, the quiet choice among equal moves :: `catspace/incubator/analyst/experiments/explain/claim_player.py` :: ASKED
- the 58 concepts as rules in Python; facts that rise or fall by a move; the fitted quiet choice (conditional logit) :: `catspace/incubator/analyst/experiments/macro_states/concepts.py`, `catspace/incubator/analyst/experiments/explain/leads_to.py`, `catspace/incubator/analyst/experiments/explain/claims_choose.py` :: ASKED
- the race for a target: who bears on it and who guards it within some moves; arrivals, margin, the exchange on a square; what counts as bearing is a door (geometry, bears) :: `catspace/incubator/analyst/experiments/explain/pawn_race.py`, `catspace/incubator/analyst/experiments/explain/wish_cases.py` :: ASKED
- plan of a side; wishes (unit, shut, king); the race of the two plans; the plan held and shown :: `catspace/incubator/analyst/experiments/explain/plan_wide.py`, `catspace/incubator/analyst/experiments/explain/plan.py` :: ASKED
- positions where an engine's score is known wrong; fortresses; test suite; Stockfish 19 asked at length :: `assets/suites/ENGINE_BLIND.epd`, `catspace/incubator/analyst/experiments/explain/engine_blind.py` :: ASKED
