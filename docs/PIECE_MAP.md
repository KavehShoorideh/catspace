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

## Reasoning that iterates: memory, waiting, levels, cost (found 2026-12-22; none of it is called by the player of the branch `explain`)

- working memory; one table of entries that record what they read and what they depend on; a change MARKS the readers and their dependents and recomputes nothing; one answer for many askers (`put_named`); a tree of changes with exact undo (`step`, `back`); supposed entries (gaps), built and never written to :: `rust/engine/rep/src/working.rs`, `rust/engine/rep/src/statement.rs`, `rust/engine/rep/tests/working.rs` :: KEPT (the one container decided in SYSTEM_SPEC 11; used by the analysis core)
- someone waits on this; a condition over places that WAKES a record when it comes true or BREAKS it; what the budget leaves kept on an agenda and reported stale :: `catspace/incubator/analyst/discovery/sheet_events.py`, `tests/test_plan78_42_sheet_events.py` :: KEPT (Python; right and saved no time: the unit kept, a whole way, read too many places)
- questions queued for later, a line pending on its questions, answers served by what they read (convergence); the worklist :: `catspace/incubator/analyst/discovery/reasoning.py`, `catspace/incubator/analyst/discovery/worklist.py`, `tests/test_plan74.py` :: OLDER
- event loop, blackboard, agenda of questions by stake then cost; a parent waiting on its children and resumed :: `rust/analyst_core/src/agenda.rs`, `rust/analyst_core/src/reasoning/chain.rs`, `rust/analyst_core/src/sched.rs` :: OLDER
- fact store with justifications; a fact valid wherever its read squares agree; stale flags, recomputed lazily by the stake that stands on it (truth maintenance) :: `catspace/incubator/analyst/discovery/facts.py` :: OLDER
- hypothetical: if this unit landed on this square; the landing table keyed by side, kind, from, to with a read set; what-if edits; a unit of a kind standing on a square as derived rows :: `catspace/incubator/analyst/discovery/landing.py`, `catspace/incubator/analyst/whatif.py`, `rules/concepts/chess_scenario.gdl`, `rust/engine/tactics/src/scenario.rs` :: OLDER (the scenario rows KEPT)
- frames waiting on one missing condition; dormant frames kept across a game :: `rust/analyst_core/src/waiting.rs` :: OLDER (the pool measured 6 times the cost and is off)
- question sheet with levels (the board, the asker's moves alone, with the reply), an anytime schedule; the cost of a step expected from what was seen; priority = stake x urgency / cost :: `rust/engine/tactics/src/sheet/run.rs`, `catspace/incubator/analyst/discovery/question_sheet.py` :: KEPT (a measurement tool)
- the analysis core, one design: goal to means to defects to the goal that removes each, one heap, every node an entry of the working memory; reading again only what a change marked :: `rust/engine/tactics/src/subgoal/mod.rs`, `rust/engine/tactics/src/subgoal/entries.rs`, `rust/engine/tactics/src/subgoal/kept.rs`, `scripts/check_analysis_one_design.py` :: KEPT (the memory right and about a tenth saved)
- value of computation; the controller that asks the cell that could narrow its range most per position of cost; a growing allowance; answers in bounds kept by position :: `rust/engine/workspace/src/controller.rs`, `rust/engine/workspace/src/doors.rs` :: KEPT
- answers in bounds; least and most; estimate or forced :: `rust/engine/tactics/src/subgoal/shell.rs`, `rust/engine/tactics/src/sheet/questions.rs` :: KEPT
- frames composed by passes; two frames not in contact; tempo charged; conditional claims :: `rust/engine/tactics/src/sheet/frames.rs` :: KEPT (checked a position at a time, no Lean theorem)
- the exchange law and its exceptions; the capture game; units behind; frames added; the exact bridge; the exchange with every capture elsewhere; the second-best threat :: `lean/ideas/Ideas/ExchangeLaw.lean`, `lean/ideas/Ideas/Exchange.lean`, `catspace/incubator/analyst/exchange_law.py`, `catspace/incubator/analyst/forcing_frame.py`, `rust/engine/tactics/src/sheet/exchange.rs` :: OLDER (Lean and the Rust lists KEPT)
- quantized attention; a learned hard question over concept tokens, who is attacking me and the answer is that piece :: `catspace/research/tools/training_infra/quantized_attention.py`, `docs/QUANTIZED_ATTENTION.md` :: OLDER
- table of questions in the working memory; a question known by its name (kind, arguments, side, supposition), one answer for every asker; answers in bounds with a basis; ways of answering behind one door (`Way`); waiting on another's answer and read again when it changes (tabling, worklist, truth maintenance); a loop answered whole as one unit; rounds by stake x width / cost; interpretable hard attention; what stands (nothing below it marked or unanswered); early cutoff, verified without being read when every input was verified unchanged (incremental computation); the next round a lookup in an ordered set of ready candidates, views kept beside the store and rebuilt to compare :: `rust/engine/rep/src/asking.rs`, `rust/engine/rep/tests/asking.rs` :: KEPT (stage A of the bones and its four repairs, 2026-12-22; no way of a game yet)
- the chess ways behind the door: swap, local, takings; exchange, charge, save, safe landing, gain, loss; a pinned unit no part; a loop of charges answered whole; the rows of a position `cell(place, side, kind)` read a place at a time; one table kept along a game; the doors `cs_threats.ask` and `ask_game` :: `rust/threats_reader/src/ask.rs`, `tests/test_ask.py` :: ASKED (by its tests; stage B)

## The player of the branch `explain`

- threat reader; safe moves; lambda trees by order; what a move loses or wins by force :: `catspace/incubator/analyst/experiments/threats/threat_reader.py`, `rust/threats_reader/src/lib.rs` :: ASKED
- proof-number search, df-pn; forced mate and forced material; the attacker's own moves as a door :: `rust/threats_reader/src/mate.rs`, `tests/test_mate_proof.py` :: ASKED
- the player; tactic first, safe moves, the quiet choice among equal moves :: `catspace/incubator/analyst/experiments/explain/claim_player.py` :: ASKED
- the 58 concepts as rules in Python; facts that rise or fall by a move; the fitted quiet choice (conditional logit) :: `catspace/incubator/analyst/experiments/macro_states/concepts.py`, `catspace/incubator/analyst/experiments/explain/leads_to.py`, `catspace/incubator/analyst/experiments/explain/claims_choose.py` :: ASKED
- the race for a target: who bears on it and who guards it within some moves; arrivals, margin, the exchange on a square; what counts as bearing is a door (geometry, bears) :: `catspace/incubator/analyst/experiments/explain/pawn_race.py`, `catspace/incubator/analyst/experiments/explain/wish_cases.py` :: ASKED
- plan of a side; wishes (unit, shut, king); the race of the two plans; the plan held and shown :: `catspace/incubator/analyst/experiments/explain/plan_wide.py`, `catspace/incubator/analyst/experiments/explain/plan.py` :: ASKED
- positions where an engine's score is known wrong; fortresses; test suite; Stockfish 19 asked at length :: `assets/suites/ENGINE_BLIND.epd`, `catspace/incubator/analyst/experiments/explain/engine_blind.py` :: ASKED
- the ways of answering judged against the referee on every position of games; swap, local, takings compared; what a move marks in the kept table; cost kept and fresh :: `catspace/incubator/analyst/experiments/explain/ask_judge.py` :: ASKED (a measurement; decides no move)
