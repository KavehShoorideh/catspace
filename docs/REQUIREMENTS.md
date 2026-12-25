# REQUIREMENTS: what the project must do, in one place

DRAFT of 2026-12-25, made by the main agent at Kaveh's word ("we also need to consolidate all the other requirements in the
overall project"). Not yet read by him. Until he has, every line here is the main agent's gathering, and where the two
disagree the source named in the line stands, not this file.

WHAT THIS FILE IS. A requirement is something the finished system, or the way it is built, must satisfy, said so that one can
check it. It is not a design decision. The decisions (how a requirement is met) are in `docs/SYSTEM_SPEC.md`, one row each in
`docs/SPEC_LEDGER.md` (167 rows, last changed 2026-12-17). This file is the short list above them: few lines, each with where
Kaveh said it, how it is checked today, and its state.

HOW IT IS KEPT. A line is added only from a statement of Kaveh's, with its date, or marked PROPOSED when it is the main
agent's. A line is never reworded to fit what was built. A requirement he withdraws is moved to the last section with the
date, not deleted. No measured number is here; numbers are in `docs/ANALYST_PLAN.md` beside the runs that printed them.

MARKS. SAID: his words, quoted or pointed to. READ: the main agent's wording of something he said at length; the source
holds the words. PROPOSED: the main agent's, not confirmed.
STATE, the main agent's reading on 2026-12-25, not a measurement: HELD BY A TEST (a named test or check fails when it is
broken); CHECKED BY HAND (a run or a reading looked at it, nothing fails by itself); NOT CHECKED; NOT MET.

WHAT WAS NOT REREAD FOR THIS DRAFT. Sections 2 to 10 of the spec were not reread whole; the lines below come from sections 1,
11 and 15, the ledger's headings, the memory notes of his statements, `AGENTS.md`, and section 9's item "DERIVED FACTS". A
requirement that lives only in sections 2 to 10 may be missing.

---

## A. The aim

| # | Requirement | Source | Checked by | State |
|---|---|---|---|---|
| A1 | The system explains itself and carries guarantees about its reasoning. It is deliberately not the route of a language model. | READ, 2026-12-07 (memory note `project_purpose_and_publication`, "RESTATED") | Nothing as a whole | NOT CHECKED |
| A2 | It reasons like a human player: "Think through the concrete tactical steps and then evaluate the position at the end of the tactical steps." | SAID 2026-11-16, spec 1 | The main agent reads what the engine printed against the position (spec 1, the judge) | CHECKED BY HAND, position by position |
| A3 | Where nothing is forced it holds a subgoal, says which, and moves toward it over several moves: "have sub goals and then navigate towards those sub goals." | SAID 2026-11-16, spec 1 and 7 | Nothing | NOT MET (ledger rows of section 7: mostly PART or NOT) |
| A4 | Chess is the vehicle; the engine is general. Methods are generic, a chess-only piece is named as one. No second game is tested. | READ 2026-12-07 (same note, "NO SECOND-GAME TEST") | `scripts/check_analysis_one_design.py`: no layer crate names a chess object | HELD BY A TEST for the layer crates; the experiments under `explain` are chess-only and say so |
| A5 | Started with only the vocabulary and the machinery, no lemmas and no frames, it re-derives what we have, quickly: "reasoning is the important thing." First by watching a teacher, then by playing. | SAID 2026-10-13 (same note, "THE CRITERION") | No from-scratch run exists on this branch | NOT CHECKED |
| A6 | It learns the game from its rules. Nothing about the game is assumed beyond a small stated minimum, each item marked GIVEN. | SAID 2026-11-15, amended 2026-12-03, spec 1, 5, 15 | The GIVEN layer is listed in spec 5 | CHECKED BY HAND. The explain work uses the standard piece values for the stake, by his word |
| A7 | What is found is meant to carry beyond chess and to be published; write-ups are held to that standard. | READ 2026-07-15 (same note) | Rule 10 of `AGENTS.md` on numbers | CHECKED BY HAND |

## B. The decision

| # | Requirement | Source | Checked by | State |
|---|---|---|---|---|
| B1 | "I want the parts that affect the decision to be interpretable completely." What only makes the decision faster may be less so. A learned part orders the reading and never decides. | SAID 2026-10-20 (memory note `interpretable_decision_fast_order`) | Nothing fails by itself | CHECKED BY HAND |
| B2 | No language model, no network and no outside engine inside a decision. All three are allowed in learning and in measurement. | SAID 2026-12-07, widened 2026-12-12; spec 15 | Design check: no decision-path crate depends on `cs_learn` | HELD BY A TEST for the Rust crates |
| B3 | Proved and estimated are kept apart. Every line of reasoning carries the reason it ended. | Spec 15; READ 2026-12-07 | The facts table marks an answer forced or an estimate; `tests/test_vocabulary.py` | HELD BY A TEST on the explain branch; ledger row 7 on main |
| B4 | A subgoal orders and never adds to the value. | `AGENTS.md` rule 7; spec 15 | By reading | CHECKED BY HAND |
| B5 | Every decision can be read as a chain of claims. | Spec 1 | The log of a decision | CHECKED BY HAND |
| B6 | One reasoning, written once for a side, asked for us and for the other side. | SAID 2026-12-07 (memory note `one_reasoning_any_side`) | The ends and the facts take a side; tests ask both | HELD BY A TEST on the explain branch |
| B7 | Reasoning replaces search volume. The reasoned way is judged by being right, by the number of questions asked and by how it extends, never by the time of one call. Strength is measured at a fixed small number of positions a decision. | SAID 2026-12-17 and 2026-12-22 (memory notes `measure_fixed_small_budget`, `reasoned_way_judged_by_calls`) | Reports carry counts of questions and openings | CHECKED BY HAND |
| B8 | What was reasoned is remembered, so that a like state later is recognised and not read again. | READ 2026-10-17 (memory note `goal_restated`) | Nothing on this branch | NOT MET on the explain branch (the log of facts is not stored) |

## C. The explanation (the work of the branch `explain`)

| # | Requirement | Source | Checked by | State |
|---|---|---|---|---|
| C1 | "Somebody who cannot see the board can evaluate the position based on these facts." | SAID 2026-12-19 (memory note `radio_test_vocabulary`) | No listener, person or program, has been run on what is said | NOT CHECKED |
| C2 | An explanation uses known chess words, not a code book: "it anchors the interpretability into known expected language." Novel words are future research. | SAID 2026-12-19 | `vocabulary.py`: every word in one table, none unresolved | HELD BY A TEST. Moves are still said in board coordinates, not in a listener's words |
| C3 | Every word has one definition in one place: "we should have a GDL file describing all of our chess vocabulary so that interpretability actually is well defined." | SAID 2026-12-24, spec 9 "DERIVED FACTS" (40) | `tests/test_vocabulary.py` holds the fast copy equal to the rule text | HELD BY A TEST for the words written as rule text; 19 concepts are still Python |
| C4 | Derived facts: the logic stands apart from the game, is crisp, and holds no chance inside it. | SAID 2026-12-22, spec 9 "DERIVED FACTS" | Design check; the verifier refuses a fact its inputs do not give | HELD BY A TEST |
| C5 | A word is said only where a fact of the reading rests on it. | PROPOSED by the main agent 2026-12-24; he answered "Continue". Spec 9 (42) | `tests/test_vocabulary.py`, the door `SAY` | HELD BY A TEST |
| C6 | What is said is right: a known mate is called mate, and nothing said speaks against a move that is in fact the best. | PROPOSED: this is the measure the harness uses, he has not stated it | `ends_bench.py` on held-out puzzles | CHECKED BY HAND, one run a stage |
| C7 | "We should expect chess knowledge/vocab to be formalized in gdl or something, so we have some mapping between human concepts and machine concepts." | SAID 2026-12-25, spec 9 "DERIVED FACTS" (46) | `tests/test_reading.py`: every kind of fact in a record has a word and a definition that resolves | HELD BY A TEST for the facts a record carries; 19 concepts have a word and no rule text |
| C8 | The engine has an analysis mode and a game mode, and gives structured output a front end can use, sent piece by piece. | READ 2026-12-25 (his question, then "ok", "piece by piece"), spec 9 (45), (46) | `tests/test_reading.py`, `move_loop.py --json` | HELD BY A TEST for the format. No front end reads it yet; only one stage of a decision is made from the table of facts |

Not a requirement he has stated, so not listed: how much of a position must be explained before the explanation counts as
enough. Today the harness reports the share of best moves about which nothing is said, and there is no line to hold it to.

## D. The learning

| # | Requirement | Source | Checked by | State |
|---|---|---|---|---|
| D1 | Asleep, the system studies what surprised it awake, explains it concretely, and hands back lemmas, statistics and a better policy. | Spec 1 and 9 | Ledger rows of section 9 | NOT MET as a loop |
| D2 | The loop finds by itself what was found by hand, before goals for quiet positions are mined. | SAID 2026-12-17 (memory note `measure_fixed_small_budget`) | Nothing | NOT MET |
| D3 | Every frame and lemma is proved in Lean before it is relied on. | `AGENTS.md` rule 11; spec 15 | `lean_index` | CHECKED BY HAND |
| D4 | A candidate rule is scored on surprises it was not made from. | Spec 15; the gate, spec 9, plan 80 | Built on another branch | NOT CHECKED on this branch |
| D5 | No rule written by hand and no tuned number on the trunk. An invented number lives in an experiment, named in a limits file and marked INVENTED. | SAID 2026-12-05 and 2026-12-06 (memory notes `answer_from_key_no_hand_rules`, `ideas_list_and_bench`) | By reading | CHECKED BY HAND |

## E. The way of building

These bind the work and not the system. They are held in `AGENTS.md`, spec 11 and 15, and the memory notes; they are listed
here by name only, so that this file points at all of them.

| # | Requirement | Source |
|---|---|---|
| E1 | Build to the spec; the interface before the body; a design decision into the spec the same turn; stop where the spec is silent on an interface. | `AGENTS.md` rule 12 |
| E2 | Search what exists before building; every piece indexed. | `AGENTS.md` rule 13 |
| E3 | A change to how a piece works is a new kind behind a door, the old kind kept with its why-not. | SAID 2026-12-16 |
| E4 | A piece that reproduces a published method is that method, matched step by step. | SAID 2026-12-08 |
| E5 | No number in a document unless a program printed it; one or two runs give no verdict. | `AGENTS.md` rule 10 |
| E6 | A defect is traced to a line before it is fixed; a fix is one general rule. | SAID 2026-12-07, 2026-12-10 |
| E7 | Everything in the hot path in Rust; every stage timed. | Spec 11 |
| E8 | Data: human games may be read, no player id is written, the real store is written only on his word. | Spec 10, 15 |
| E9 | Dated documents are never rewritten. | `AGENTS.md` rule 8 |
| E10 | Background work expires and is cleaned up. | SAID 2026-12-04 |

## F. Older lists, kept as they are

Two earlier lists carry the word "requirements". Both describe earlier systems and are not rewritten.

| Where | What | Standing |
|---|---|---|
| `docs/ANALYST_PLAN.md`, line 4224, "Kaveh's five requirements" | Any 8x8 turn game; learning the rules' implications from experience; analyse and decide; guarantees; knowledge in the store | Of an earlier engine. Its first, second and fourth items live on as A4, A5 with D1, and A1 |
| `docs/THINKING_AGENT.md`, "Architecture requirements" and "Requirements distilled" | A learned agent thinking in discrete tokens | Parked program, not the system built now |

## G. Open, for Kaveh

1. Does C belong here as a part of the whole, or is the explain work to be judged another way? He said he was not sure.
2. C6 and the missing line after it: what must an explanation cover to count as enough?
3. A5 has no run on this branch. Is it still the criterion for the explain work, or only for the engine that plays?
4. Is this file to be named in `AGENTS.md` rule 12 beside the spec, so that a plan names the requirement it serves?
