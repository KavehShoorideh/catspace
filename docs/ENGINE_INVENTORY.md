# ENGINE INVENTORY: what the engine calls today, and what it does not

Written by `python -m catspace.engine.inventory`; do not edit by hand. A count by a program, not a judgment: its head says how it is
made and what it does not read. Nothing was moved. A file not called keeps its head in `docs/PIECE_INDEX.md` and its capability in
`docs/PIECE_MAP.md`.

OBS inventory: Python files called by the engine 158, not called 1372
OBS inventory: tests of called files only 102 of 379
OBS inventory: Rust crates called 8 of 18
OBS inventory: called files of the older analyst (its top folder and discovery) 106
OBS inventory: slots of the loop by questions 12, a kind given from outside in 7

## The slots of the loop by questions: what can be replaced, and by what

From `SLOTS` of `catspace/engine/interface.py`. A slot with a contract takes a kind by its name or as an object of the contract's
class given from outside, through the option named; the loop is not touched. The first kind is the one the engine asks.

| Slot | Takes | Gives | Kinds | A kind from outside |
|---|---|---|---|---|
| `threats` | a position, a side, an order (0: it obtains the goal in one move; 1: it threatens to, were the other side to pass) | questions: (name, side, order, the most at stake), and the rows of the table already answered on the way | `lambda` | not yet: one kind, inside the loop |
| `propose` | every topic raised, with what is known of each, and the move in hand | for EVERY topic its own word: spend, wait, or no, with the reason; no topic told spend: the thinking is done | `bstar`, `plain`, `all`, `listed` | yes: the option `proposer`, an object of `catspace.engine.slots.Proposer` |
| `ask` | a topic and its next question | what is learned, kept on the topic: the moves that meet a threat and what each gives up; what follows them; what a gain leaves | `lambda` | not yet: one kind, inside the loop |
| `how_far` | the reader (the position, the bounds of every move, what was read after a move) and a move of ours | within how many own moves of the other side the move is asked what they force: at first, and once the reading stands on it (or that it is not asked again); and to how many of our own moves what a check or a threat of ours forces is read | `both_three`, `hand_three`, `two_moves` | yes: the option `further`, an object of `catspace.engine.slots.HowFar` |
| `keeps` | the reader (the position), a move of ours, what the other side obtains at once after it and what it forces within its moves after it | what the move keeps, in pawns: the lower bound the choice rests on | `taken`, `taken_pure`, `taken_max`, `taken_sum`, `stake` | yes: the option `taking`, an object of `catspace.engine.slots.Keeps` |
| `choose` | a position and what is known | a move, what chose it, and the names of the rows it rests on | `from_topics` | not yet: one kind, inside the loop |
| `again` | the position with the moves of the game | the legal moves whose promise is spent: after them a position stands that stood before in this game | `promise_spent`, `blind` | yes: the option `again`, an object of `catspace.engine.slots.Again` |
| `plan` | a position where the tactics leave more than one move standing, with the moves made | the plan of each side in words, who is first, and the margin: the moves their nearest plan needs less the moves ours needs | `advice`, `none`, `wishes`, `held`, `shown`, `steps` | yes: the option `planner`, an object of `catspace.engine.plans.Planner` |
| `standing` | the legal moves in the rules' order, the two bounds of each, the move in hand, the moves whose promise is spent | the moves the plan may pick among, the move in hand among them | `as_promising`, `not_shown_worse` | yes: the option `standing`, an object of `catspace.engine.slots.Standing` |
| `execute` | the plan, the standing moves with their bounds | the standing moves that serve the plan in order, and of each tried: what the tactics say of it, their reply, the margin after it, kept or dropped; the first kept is the move | `what_if` | not yet: one kind, inside the loop |
| `replies` | the position with the other side to move, while it thinks | its legal moves, each once, in the order their answers are read ahead | `by_stake` | yes: the option `replies`, an object of `catspace.engine.slots.Replies` |
| `say` | rows of the table | the words a person knows for them and where each word is defined | none | not yet: one kind, inside the loop |

## Called, by folder

| Files | Folder |
|---|---|
| 3 | `catspace` |
| 12 | `catspace/engine` |
| 19 | `catspace/engine/explain` |
| 3 | `catspace/engine/macro_states` |
| 5 | `catspace/engine/threats` |
| 1 | `catspace/incubator` |
| 45 | `catspace/incubator/analyst` |
| 61 | `catspace/incubator/analyst/discovery` |
| 2 | `catspace/io` |
| 1 | `catspace/research` |
| 1 | `catspace/research/components` |
| 1 | `catspace/research/components/encoder` |
| 1 | `catspace/research/components/encoder/approaches` |
| 1 | `catspace/research/components/encoder/approaches/jepa_tokenizer` |
| 2 | `catspace/research/components/encoder/approaches/jepa_tokenizer/src` |

## Called, every file

- `catspace/__init__.py`: catspace -- the wrapper: it wires the research components together and exposes them to deployment.
- `catspace/engine/SLOTS.py`: THE CONTRACTS OF THE LOOP'S CHOICES: WHERE IT READS AND HOW FAR, EACH A SLOT A KIND IS GIVEN INTO (2026-12-28, roadmap R22; SYSTEM_SPEC 9, 'DERIVED FA
- `catspace/engine/__init__.py`: THE ENGINE: THIS IS THE ONE INTERFACE (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); Kaveh: "a simple interface that, when loads, is abl
- `catspace/engine/__main__.py`: THE ENGINE'S COMMAND LINE (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); the head of `catspace/engine/__init__.py`).
- `catspace/engine/budget.py`: THE BUDGET OF A RUN: HOW MANY WORKERS AND HOW MUCH MEMORY EACH (2026-12-27, roadmap R18; SYSTEM_SPEC 9, 'DERIVED FACTS', (64); Kaveh: "you need to giv
- `catspace/engine/by_questions.py`: THE LOOP BY QUESTIONS: TOPICS RAISED, A PROPOSER THAT GIVES OR WITHHOLDS ENERGY TOPIC BY TOPIC, A CHOICE (2026-12-25, stages AK, AL; SYSTEM_SPEC 9, 'D
- `catspace/engine/explain/__init__.py`: THE PLAN READERS, THE MOVE LOOP AS BUILT, THE TABLE OF WORDS AND THE KNOWLEDGE DOOR, as the engine loads them. MOVED HERE 2026-12-27 from `catspace/in
- `catspace/engine/explain/ask_net.py`: WHAT THE REASONED WAY SAYS OF THE MOVES THE READER HELD EQUAL (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS", (12) to (14), and "A CLAI
- `catspace/engine/explain/claim_player.py`: A PLAYER ON CLAIMS: THE READER DECIDES WHAT IS FORCED, THE CLAIMS CHOOSE AMONG WHAT IS LEFT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM IS 
- `catspace/engine/explain/claims_choose.py`: DO THE CLAIMS CHOOSE A MOVE: the stop-or-go test of `leads_to.py` (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM ABOUT THE FUTURE"; Kaveh: "Do
- `catspace/engine/explain/derived.py`: DERIVED FACTS FROM THE RULE TEXT: THE DOOR OF THE EXPERIMENT `explain` (branch `explain`, 2026-12-22; SYSTEM_SPEC 9, "DERIVED FACTS"; ANALYST_PLAN ste
- `catspace/engine/explain/goal_reach.py`: HOW A MOVE STANDS TO A GOAL: REACHES, THREATENS, ALLOWS, DENIES (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM IS A CONDITIONAL GOAL"; Kaveh: 
- `catspace/engine/explain/knowledge.py`: THE DOOR OF THE CHESS KNOWLEDGE WRITTEN AS RULE TEXT (2026-12-26, stage AU; SYSTEM_SPEC 9, 'DERIVED FACTS', (58); Kaveh: "a GDL file that defines all 
- `catspace/engine/explain/leads_to.py`: WHEN A FACT BECOMES TRUE, A FACT ABOUT THE FUTURE: the first measurement (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM ABOUT THE FUTURE"; Kav
- `catspace/engine/explain/limits.py`: THE ONE LIMITS FILE of the experiment `explain` (branch `explain`, 2026-12-18). Every number is named here. INVENTED marks a number nobody derived: a 
- `catspace/engine/explain/missed.py`: WHAT WAS MISSED WHERE THE PLAYER LOST A CLASS (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A CLAIM IS A CONDITIONAL GOAL, AND A PLAYER ON CLAIMS"; K
- `catspace/engine/explain/mistakes.py`: THE MISTAKES TO EXPLAIN (branch `explain`, 2026-12-18; SYSTEM_SPEC 9, "EXPLAINING IS THE MEASURE"; Kaveh: "I'm interested in the explainability of the
- `catspace/engine/explain/move_loop.py`: THE MOVE LOOP: THEIR MOVE, WHAT STANDS, A STRIKE, THE PLAN HELD, THE MOVES THAT MEET IT, THE CHOICE (branch `explain`, 2026-12-24, stage S; SYSTEM_SPE
- `catspace/engine/explain/pawn_race.py`: THE RACE FOR A PAWN: WHO CAN BEAR ON IT IN HOW MANY MOVES, AND WHO CAN GUARD IT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "GOAL REGRESSION FROM A 
- `catspace/engine/explain/plan.py`: THE PLAN OF EACH SIDE AND THE RACE OF THE TWO PLANS (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "THE PLAN OF EACH SIDE, AND THE QUIET CHOICE BY THE 
- `catspace/engine/explain/plan_wide.py`: THE PLAN OF EACH SIDE, WIDER: MORE KINDS OF WISH, A PLAN HELD ACROSS MOVES, AND A PLAN SHOWN BY THE MOVE JUST MADE (branch `explain`, 2026-12-21; SYST
- `catspace/engine/explain/plan_wide_choose.py`: WHAT EACH OF THE THREE WIDENINGS OF THE PLAN EARNS IN THE QUIET CHOICE (branch `explain`, 2026-12-21; SYSTEM_SPEC 9, "THE PLAN WIDER, HELD AND SHOWN";
- `catspace/engine/explain/quiet.py`: WHAT A QUIET POSITION IS, BY THE OUTSIDE PROGRAM (branch `explain`, 2026-12-19; Kaveh: "let's go to positions where Stockfish thinks it's quiet, and t
- `catspace/engine/explain/vocabulary.py`: THE VOCABULARY: EVERY WORD AN EXPLANATION MAY USE, AND WHERE IT IS DEFINED (branch `explain`, 2026-12-24, stage AD; SYSTEM_SPEC 9, 'DERIVED FACTS', (4
- `catspace/engine/explain/wish_cases.py`: A WISH AS A NAMED THING WITH ITS REASON, READ ON THE QUIET LOSSES ONE BY ONE (branch `explain`, 2026-12-20; SYSTEM_SPEC 9, "TACTICS FIRST, GOAL REGRES
- `catspace/engine/interface.py`: THE ENGINE'S INTERFACE: `Engine`, `Session`, THE LOOP AS A DOOR, THE SLOTS (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); the head of `c
- `catspace/engine/inventory.py`: THE INVENTORY: WHAT THE ENGINE CALLS TODAY AND WHAT IT DOES NOT (2026-12-25, stage AJ; SYSTEM_SPEC 9, 'DERIVED FACTS', (47); Kaveh: "move everything e
- `catspace/engine/lambda_search.py`: THE LAMBDA SEARCH, STANDING ALONE: THE THREATS OF A POSITION BY ORDER (2026-12-25, stage AK; SYSTEM_SPEC 9, 'DERIVED FACTS', (48); Kaveh: "a clean int
- `catspace/engine/macro_states/__init__.py`: THE KNOWN CONCEPTS (their Python rules) AND THEIR LIMITS, as the engine loads them. MOVED HERE 2026-12-27 from `catspace/incubator/analyst/experiments
- `catspace/engine/macro_states/concepts.py`: THE KNOWN CONCEPTS OF CHESS AS A VOCABULARY THE ENGINE CAN READ (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "WHAT A MACRO STATE IS"; Kaveh: "create 
- `catspace/engine/macro_states/limits.py`: THE ONE LIMITS FILE of the experiment `macro_states` (branch `macro-states`, 2026-12-18). Every number is named here. INVENTED marks a number nobody d
- `catspace/engine/memory.py`: THE MEMORY OF THE GAME AT HAND: WHAT WAS READ IS NOT READ AGAIN (2026-12-26, stage AQ; SYSTEM_SPEC 9, 'DERIVED FACTS', (54), and section 11, "there is
- `catspace/engine/plans.py`: THE PLAN PROPOSER, AS A DOOR (2026-12-26, stage AT; SYSTEM_SPEC 9, 'DERIVED FACTS', (57); Kaveh: "in quiet positions, then we basically make a plan, a
- `catspace/engine/reading.py`: THE READING AS A RECORD, SENT PIECE BY PIECE (2026-12-25, stage AI; moved here from experiments/explain the same day, stage AJ: the format is the engi
- `catspace/engine/slots.py`: THE CONTRACTS OF THE LOOP'S CHOICES: WHERE IT READS AND HOW FAR, EACH A SLOT A KIND IS GIVEN INTO (2026-12-28, roadmap R22; SYSTEM_SPEC 9, 'DERIVED FA
- `catspace/engine/threats/__init__.py`: THE THREAT READER IN PYTHON (the oracle of the Rust kind), ITS RECORD, STORES AND LIMITS, as the engine loads them. MOVED HERE 2026-12-27 from `catspa
- `catspace/engine/threats/limits.py`: THE ONE LIMITS FILE of the experiment `threats` (branch `threats`, 2026-12-18). Every number of the reader is named here. INVENTED marks a number nobo
- `catspace/engine/threats/stores.py`: THE TWO STORES (branch `threats`, 2026-12-18; Kaveh: "we should have two stores ... One is our store of general chess knowledge, and then the other is
- `catspace/engine/threats/threat.py`: THE DOOR OF A THREAT and what is written once over any kind of it (branch `threats`, 2026-12-18; SYSTEM_SPEC 9, "WHAT A THREAT IS: A FORCED CHANGE OF 
- `catspace/engine/threats/threat_reader.py`: THE THREAT READER (branch `threats`, 2026-12-18; Kaveh: "I want basically first and second order threats ... the continuation of the threat until ... 
- `catspace/incubator/__init__.py`: catspace/incubator -- the dedicated home for code that doesn't have a home yet (Kaveh 2026-07-23: "if there's something that you don't know where it b
- `catspace/incubator/analyst/__init__.py`: catspace.incubator.analyst -- the layered position analyst (Kaveh 2026-09-04).
- `catspace/incubator/analyst/angles.py`: ANGLES OF ATTACK ON THE KING (Kaveh 2026-09-20: "keep track of angles of attack to our king, so we can refute whole lines of attack, e.g. if I'm sitti
- `catspace/incubator/analyst/contrast.py`: contrast.py -- explain a move BY CONTRAST (Kaveh 2026-09-08): "a knight hop that is a good move in another position is a bad move here because it ALLO
- `catspace/incubator/analyst/dataset.py`: dataset.py -- the knowledge dataset: one interaction graph per position from real games, with the engine's verdict and the game's future (Kaveh 2026-0
- `catspace/incubator/analyst/defense.py`: defense.py -- the EFFECTIVE DEFENDERS operator (Kaveh 2026-09-05: compose from the atoms so a rule shift keeps the meaning). A piece that attacks a sq
- `catspace/incubator/analyst/discovery/__init__.py`: THE DISCOVERY SYSTEM (Kaveh 2026-10-12). Three tracks, kept apart so they can be reasoned about:
- `catspace/incubator/analyst/discovery/agenda.py`: THE AGENDA (ANALYST_PLAN 52.1, 52.2): inference is GOAL REGRESSION on QUESTIONS, never a search of moves. Root questions are the goals in order of STA
- `catspace/incubator/analyst/discovery/analyse.py`: THE ANALYSER (ANALYST_PLAN 52.2): the state, the agenda trace, the claims, the gaps, and one OBS line per puzzle.
- `catspace/incubator/analyst/discovery/base_vocabulary.py`: THE BASE VOCABULARY, the Python side (Kaveh 2026-10-12: "the base has to be deterministic and interpretable"). One table -- each primitive with its ty
- `catspace/incubator/analyst/discovery/binder.py`: THE GENERIC BINDER (ANALYST_PLAN 52.1) = the verifier. A SCHEMA is data: variables typed by legs, a premise over words, a tail, the Lean theorem's nam
- `catspace/incubator/analyst/discovery/certify.py`: PLAN 77.1 (d) (2) THE CERTIFY STAGE (Kaveh 2026-11-04: "extracting rules from GDL and writing in Rust is one part of the rules ingestion process. But 
- `catspace/incubator/analyst/discovery/chain_lemmas.py`: CHAIN LEMMAS by chunking (Kaveh 2026-10-15; docs/ANALYST_PLAN.md 40.3). The event loop (rust/analyst_core/src/reasoning/chain.rs) records, for a quest
- `catspace/incubator/analyst/discovery/challenger.py`: THE CHALLENGER (Kaveh 2026-10-12: "my idea of bringing a rook into this and interposing is a challenge that I bring up as a challenger, but you cannot
- `catspace/incubator/analyst/discovery/defenders.py`: THE VERIFIER'S OPPONENT, A SWITCH (Kaveh 2026-10-12: "up until now we've been playing against our own estimate of what is best? ... we should play aga
- `catspace/incubator/analyst/discovery/episodes.py`: EPISODES, THE RATCHET, AND THE DIVERGENCE (Kaveh 2026-10-12: "how do we measure progress? Are we measuring progress properly? ... a frame where we hav
- `catspace/incubator/analyst/discovery/explorer.py`: THE SURPRISE EXPLORER (Kaveh 2026-10-13: "why are we mining statistically? Why are we not reasoning? ... when I see one surprise, I can ... explore th
- `catspace/incubator/analyst/discovery/facts.py`: 52.19 THE FACT STORE WITH JUSTIFICATIONS (ANALYST_PLAN 52.19; Kaveh 2026-10-19: "anytime a decision is rendered we need a listener that listens for ch
- `catspace/incubator/analyst/discovery/game.py`: plan 71.2 THE GAME INTERFACE (layer 2 of the three: the AXIOMS of a domain, stated, not proved). The machinery (layer 1: claims, read sets, threats, f
- `catspace/incubator/analyst/discovery/gdl.py`: plan 76.0 (b) A GDL INTERPRETER (Kaveh 2026-10-28: "the machinery has nothing to do with chess. Chess is a rule set which comes and becomes the base l
- `catspace/incubator/analyst/discovery/gdl_chess.py`: plan 76.0 (b) THE CHESS BINDING: the fast kernel's state as the spec's facts, the spec's moves as the kernel's notation -- the one place where the GDL
- `catspace/incubator/analyst/discovery/graph.py`: LAYER 1 OF THE CORE (ANALYST_PLAN 52.1): the board as a graph that answers attack / reach / COUNTERFACTUAL questions. Pure functions over python-chess
- `catspace/incubator/analyst/discovery/graph_policy.py`: plan 60 / 69.1 THE GRAPH QUESTION POLICY (Kaveh 2026-10-22, standing: "any ordering agent must see the board and whatever we've thought about so far, 
- `catspace/incubator/analyst/discovery/holes.py`: HOLES and their LABELS (Kaveh 2026-10-12: the learned prior, modular). A HOLE is a choice an operator must make -- here the MONOTONE hole: a frame's m
- `catspace/incubator/analyst/discovery/landing.py`: 52.18 (1): THE LANDING TABLE -- targets and threats (Lean: Ideas.Landing; words in GLOSSARY.md).
- `catspace/incubator/analyst/discovery/ledger.py`: THE REASONING LEDGER, from Python (Kaveh 2026-10-14; docs/ANALYST_PLAN.md section 39; the engine is rust/analyst_core/src/reasoning.rs).
- `catspace/incubator/analyst/discovery/ledger_puzzles.py`: THE LEDGER'S DECISIONS ON PUZZLES (Kaveh 2026-10-14; ANALYST_PLAN 39.4 item 3): the reasoning ledger (reasoning.rs `Ledger.decide`) chooses the move; 
- `catspace/incubator/analyst/discovery/lemma_store.py`: PLAN 73.2 THE LEMMA STORE (Kaveh 2026-10-25: "the concept of a tempo and the concept of material are the only base concepts ... everything else should
- `catspace/incubator/analyst/discovery/models.py`: THE LEARNED PRIORS (Kaveh 2026-10-12: "leave room to make it modular ... a graph network or a transformer or both"). Both score a candidate (a term ov
- `catspace/incubator/analyst/discovery/names.py`: PLAN 75.2 (c) THE NAMES TABLE (Kaveh 2026-10-27: "some chess vocab has to be provided by us because we want the engine to be able to talk in the same 
- `catspace/incubator/analyst/discovery/ontology.py`: PLAN 76.1 (a) THE ONTOLOGY SHELF (Kaveh 2026-10-28: "one physical store, three logical shelves" -- RULE / LEMMA / FACT -- with THE ONTOLOGY below the 
- `catspace/incubator/analyst/discovery/opening_rule.py`: (Restored from commit 1e2bc782, deleted later: the `opening` tie-break rule, used by the event loop's opening default.) OPENING SUBGOALS AS TIE-BREAKS
- `catspace/incubator/analyst/discovery/patterns.py`: THE PATTERN LEMMAS -- cycles whose net effect is a shift (Kaveh 2026-10-13: "a cycle of moves that ... pushes the king one square ... and we get to st
- `catspace/incubator/analyst/discovery/pipeline.py`: PROPOSERS -> FILTER -> VERIFIER (Kaveh 2026-10-12: "we want a proposer or multiple proposers, a filter, and then ... the verifier for everything that 
- `catspace/incubator/analyst/discovery/plan67.py`: plan 67 THE PLAN'S OWN WEAKNESSES (Lean `Ideas.Plan`; Kaveh 2026-10-22, dictated): roll OUR plan forward without the opponent, read the weak moments i
- `catspace/incubator/analyst/discovery/ponder.py`: 52.19 (3) THE BACKGROUND TIER: what was left behind is analysed on the opponent's clock ("after our move was made, we can continue analysing whatever 
- `catspace/incubator/analyst/discovery/proposer.py`: THE PROPOSER AGAINST PUZZLE SURPRISES (Kaveh 2026-10-15; docs/ANALYST_PLAN.md 40.5). The objective is surprise against puzzles, never Stockfish parity
- `catspace/incubator/analyst/discovery/proposers.py`: THE LEARNED PROPOSERS, KEPT AND UPDATED (Kaveh 2026-10-12: "is there some incremental training we could do?"; "keep both the CPU and GPU busy at the s
- `catspace/incubator/analyst/discovery/puzzle_apply.py`: PUZZLES ARE APPLY-ONLY (Kaveh 2026-10-16): the window is given by the puzzle, so nothing is mined, drilled or sent to Lean here. The machinery applies
- `catspace/incubator/analyst/discovery/question_prior.py`: PLAN 53: THE PRIOR THAT ORDERS THE QUESTIONS (Kaveh 2026-10-20: "wire in the prior that orders the questions to be asked, the next question out of the
- `catspace/incubator/analyst/discovery/race.py`: PLAN 62.1 / 62.2: THE PASSER RACE WORD AND THE FRAME'S SOUNDNESS CONDITION -- the Python mirror of `lean/ideas/Ideas/Race.lean`.
- `catspace/incubator/analyst/discovery/rboard.py`: plan 72.7 step 2a THE RUST BOARD (docs/RUST_BOUNDARY.md 3.3, the retire layer): `RBoard`, a thin Python face over the Rust position handle `analyst_co
- `catspace/incubator/analyst/discovery/reasoned.py`: THE REASONED SEARCH (ANALYST_PLAN 51): the ruler's alpha-beta where, at the nodes WE move, only the moves the reasoning recommends are searched, and a
- `catspace/incubator/analyst/discovery/reasoning.py`: plan 74.1 / 74.5 THE REASONING GRAPH (Kaveh 2026-10-27: "a chain or a line of reasoning ... lines of reasoning converge ... a graph of reasoning ... i
- `catspace/incubator/analyst/discovery/region.py`: 52.17 (1): THE REGION OF A PIECE and the goals that die by reasoning (Lean: Ideas.Region; words: region, zone, wall, room in GLOSSARY.md).
- `catspace/incubator/analyst/discovery/registry.py`: THE REGISTRY OF PROVENANCE (Kaveh 2026-10-12: "keep track of the handwritten lemmas separate from the auto-generated lemmas so that we can reason abou
- `catspace/incubator/analyst/discovery/regress.py`: GOAL REGRESSION ON QUESTIONS (ANALYST_PLAN 52.1, 52.2): a QUESTION is a future state as a partial pattern ("our queen on h2, their king on g1"), asked
- `catspace/incubator/analyst/discovery/regression.py`: plan 76.4a THE REGRESSION: a goal's DEFECTS and FIXES derived from the rule spec (Kaveh 2026-10-28, "how are the defects found and raised?" -- until n
- `catspace/incubator/analyst/discovery/remember.py`: THE REMEMBERED STATE (ANALYST_PLAN 50): every solve is stored as RELATIONS (pieces by kind/side/attacked/guarded, who did what by kind, the biggest th
- `catspace/incubator/analyst/discovery/ruler.py`: THE SEARCH RULER (ANALYST_PLAN 46): a plain alpha-beta solver with Stockfish's move ordering, there to be MEASURED against, never to play.
- `catspace/incubator/analyst/discovery/sample_puzzles.py`: A RANDOM sample of puzzles from the whole lichess puzzle file (Kaveh 2026-10-20: "randomly sample puzzles from the set; don't stick to the same puzzle
- `catspace/incubator/analyst/discovery/selfmine.py`: THE SELF-MINING LOOP on one window (ANALYST_PLAN 41.8, 41.9; phase B stage 1).
- `catspace/incubator/analyst/discovery/state.py`: LAYER 2 OF THE CORE (ANALYST_PLAN 52.1): the STATE of one position -- all our reasoning about it as relations in the order of attention (kings, then b
- `catspace/incubator/analyst/discovery/surprise_loop.py`: LEARNING A NEW MATERIAL FROM SURPRISE (Kaveh 2026-10-12: "start playing games and then look at our own trace. And whenever we are surprised ... look a
- `catspace/incubator/analyst/discovery/surprises.py`: PLAN 76.3 (d) THE SURPRISE SHELF: COUNTEREXAMPLES ARE PERMANENT (the surprise loop's first borrowing, docs/ANALYST_PLAN.md 76). Every disagreement the
- `catspace/incubator/analyst/discovery/table.py`: PLAN 62.3: THE TABLEBASE AS A LABELLED ORACLE. `assets/tablebases/syzygy` holds the 3-5 man tables (290 files). A position whose WHOLE board has at mo
- `catspace/incubator/analyst/discovery/technique_corpus.py`: PLAN 73.5 (2) THE CORPUS: won games of one material class, written by the table -- the generator's data. The Syzygy table is the ORACLE here and only 
- `catspace/incubator/analyst/discovery/technique_measures.py`: PLAN 73.5 (3) THE MEASURES AND THE MINER: a technique is MINED, not written. A small library of quantities DERIVED FROM THE BASE -- each a function of
- `catspace/incubator/analyst/discovery/technique_miner.py`: PLAN 73.5b (2) THE AMENDED MINER: a technique is MINED by the plan's own Lean obligation, not by the table's moves (73.5's miner and diagnostic stay a
- `catspace/incubator/analyst/discovery/technique_question.py`: PLAN 73.5b (4) THE TECHNIQUE QUESTION: the agenda asks a TECHNIQUE entry of the lemma store as a GOAL, generically -- any entry not REFUTED whose meas
- `catspace/incubator/analyst/discovery/technique_sample.py`: PLAN 73.5b (1) THE SAMPLE: the won positions of a material class the amended generator's criterion is checked on, and THE FLOOR the engine's own mate 
- `catspace/incubator/analyst/discovery/terms.py`: PLAN 76.4c (a) ONE TERM LANGUAGE WITH TYPED COMBINATORS (docs/ANALYST_PLAN.md 76.4; plan 75.3: "the miner's atoms as terms with typed combinators: set
- `catspace/incubator/analyst/discovery/verdict.py`: PLAN 53 (1): THE STOCKFISH VERDICT on a decision -- the training signal of the question prior (Kaveh 2026-10-20: "see if the deciding line was in agre
- `catspace/incubator/analyst/discovery/verifier.py`: THE VERIFIER and THE EXPERIENCE STORE (Kaveh 2026-10-12: the verifier checks everything the filter kept; "how do you give feedback back to the propose
- `catspace/incubator/analyst/discovery/watch.py`: LEARNING BY WATCHING, THEN BY PLAYING (Kaveh 2026-10-13: "We have to start learning by watching, then by playing").
- `catspace/incubator/analyst/discovery/words.py`: plan 71.3 THE WORDS INTERFACE (layer 3 of the three): what a domain's VOCABULARY supplies to the machinery, in two parts --
- `catspace/incubator/analyst/discovery/worklist.py`: plan 74.2 / 74.2b THE WORKLIST (Kaveh 2026-10-27: "spend your resources when searching for a move to find the cheapest move that'll maintain your stat
- `catspace/incubator/analyst/dynamics.py`: L4 -- DYNAMICS: how L3 relations change under moves. * EFFECTS of a move / a line: captures, relations created and destroyed, per ply. * THREATS via t
- `catspace/incubator/analyst/engine.py`: Stockfish adapter -- a SERVICE to L4/L5, not a layer. python-chess UCI, multi-PV, restricted root moves, the NULL-MOVE probe, and a sqlite cache keyed
- `catspace/incubator/analyst/experts.py`: experts.py -- three experts and a gate that is blind to the board (Kaveh 2026-09-09: "train A, train B, keep the rules-based score on the side, and le
- `catspace/incubator/analyst/facts.py`: L2 -- STATE FACTS. Global, square-free facts of a position, derived generically from L1, plus the CONVENTIONAL EXCHANGE SCALE (pawn 1 ... queen 9) tha
- `catspace/incubator/analyst/gauge_puzzles.py`: gauge_puzzles.py -- do L3/L4 NAME the tactic that the Lichess puzzle themes name? (S0 gauge) Themes are free labels (millions of puzzles). Solver posi
- `catspace/incubator/analyst/goal_search.py`: goal_search.py -- search TOWARD A GOAL that is not mate (Kaveh 2026-09-06): "win the f7 pawn: this, this, this... no; this, this... no; give up, next 
- `catspace/incubator/analyst/graph.py`: graph.py -- THE INTERACTION GRAPH: one explicit object per position (Kaveh 2026-09-09: "start with the graph of the interactions, and from the rules c
- `catspace/incubator/analyst/horizon.py`: horizon.py -- HORIZON TRAPS: moves that look good up to some depth and turn bad beyond it (Kaveh 2026-09-04: "these are the ones we need to explain").
- `catspace/incubator/analyst/ideas.py`: L5 -- IDEAS. Value enters here: Stockfish + the objective (Rules.objective is readable ONLY from this layer up). For a position: IDEA the best line an
- `catspace/incubator/analyst/knowledge_net.py`: knowledge_net.py -- a transformer over the interaction graph whose inputs are the rules' ANSWERS and whose output is a sum of NAMED concept vectors (K
- `catspace/incubator/analyst/lean_backrank_puzzles.py`: THE PROVED BACK-RANK LEMMA IN A PUZZLE SEARCH (Kaveh 2026-10-04: "see if the theorem is useful in action ... a puzzle ... apply it in the puzzle and c
- `catspace/incubator/analyst/lean_ideas.py`: THE LEAN DETECTOR FROM PYTHON (Kaveh 2026-10-04: "let's use Lean ... I don't want search from it ... I want to be able to prune some branches, I want 
- `catspace/incubator/analyst/lean_passer_check.py`: THE PASSER LEMMA AGAINST AN EXHAUSTIVE RACE SEARCH (the bridge for lemma 2).
- `catspace/incubator/analyst/lean_passer_v2_proto.py`: THE PASSER LEMMA, SECOND FORM, PROTOTYPED BEFORE IT IS PROVED (short runs before big runs, applied to proofs).
- `catspace/incubator/analyst/lemmas.py`: FAMILY LEMMAS (Kaveh 2026-09-20, the Be6 position): a fact found in one search that closes a whole family of replies in the next. "Any move of the bis
- `catspace/incubator/analyst/maia.py`: maia.py -- Maia (lc0 + rating-conditioned weights) as a HUMAN-MOVE MODEL. Reads the policy at nodes=1 from lc0's verbose move stats (P: xx%) and sampl
- `catspace/incubator/analyst/material_walk.py`: A MATERIAL THE PLANNER HAS NEVER SEEN, WALKED AGAINST A PERFECT DEFENDER (Kaveh 2026-10-12: "let's see how it performs against two rooks versus one ro
- `catspace/incubator/analyst/mates.py`: mates.py -- MATE PATTERNS named from L1 probes over the mated position: which piece checks, what covers the king's flight squares, whether the king is
- `catspace/incubator/analyst/memo.py`: memo.py -- the concept store shared across positions and across runs (Kaveh 2026-09-05: "if the knight is still three hops away in the new position, d
- `catspace/incubator/analyst/needs.py`: needs.py -- MEANS-ENDS planning over needs (Kaveh 2026-09-07): "the need to get the knight to that square becomes its own goal with its own blockers; 
- `catspace/incubator/analyst/nodes.py`: NODE ACCOUNTING (plan §37, phase one): ONE counter for the work a decision costs, across every searcher. Without it "fewer nodes" cannot be measured, 
- `catspace/incubator/analyst/piece_values.py`: THE VALUE OF A PIECE LEAVING, FROM OUTCOMES (Kaveh 2026-09-18: "trade my inactive bishop; get rid of their active knight" -- whether that pays is the 
- `catspace/incubator/analyst/pieces.py`: PIECE IDENTITY ACROSS PLIES (Kaveh 2026-09-18: "my bishop tends to be inactive in this line; their kingside knight active" -- an action concept names 
- `catspace/incubator/analyst/planner.py`: planner.py -- THE PLANNING LAYER (Kaveh 2026-09-11): "a future board embedding distribution predicted from the current state, quantized and interpreta
- `catspace/incubator/analyst/plans.py`: plans.py -- the logical planner (Kaveh 2026-09-06): produce a suggestion by a CHAIN OF REASONING over the concept objects, not by a value. Backward ch
- `catspace/incubator/analyst/proof.py`: PROOF TERMS AND A KERNEL (Kaveh 2026-09-20: "take inspiration from proof assistant software"). The searcher (the ledger, the goal search) PRODUCES a t
- `catspace/incubator/analyst/rank.py`: rank.py -- rank the legal moves by the REASONING layers alone, and measure the agreement with Stockfish (Kaveh 2026-09-07: "take a hundred positions, 
- `catspace/incubator/analyst/reach.py`: reach.py -- WHERE CAN WE MAKE PROGRESS (Kaveh 2026-09-05): the tactics that are NOT executable yet, and what would make them executable. Two operators
- `catspace/incubator/analyst/recall.py`: recall.py -- MEMORY INDEXED BY CONCEPTS (Kaveh 2026-09-12): "sample random positions from human games, store the state of the concepts in a DB indexed
- `catspace/incubator/analyst/regime.py`: regime.py -- the board as a SUM OF SUB-GAMES, when it earns it (Kaveh 2026-09-07: "the rook is out of commission, leave that side as it is; on the oth
- `catspace/incubator/analyst/regimes.py`: regimes.py -- the QUANTIZED FUTURE (Kaveh 2026-09-11: "a future board embedding distribution predicted from the current state; bonus points if it's qu
- `catspace/incubator/analyst/regions.py`: REGIONS (Kaveh 2026-09-19): from the rules of movement, attack, capture, promotion and check ALONE, what a piece can reach. Two layers: the SAFE closu
- `catspace/incubator/analyst/relations.py`: L3 -- STATIC RELATIONS, indexed by ARITY. A relation of arity k is a fact over k pieces or squares that holds on the CURRENT board and is defined ONLY
- `catspace/incubator/analyst/rules.py`: L1 -- RULES. Piece set, movement, special moves, legality, terminal conditions, and the OBJECTIVE, implemented by python-chess Board classes (standard
- `catspace/incubator/analyst/sequences.py`: sequences.py -- SEQUENCE MOTIFS (L4.5): local tactics that are not static facts but two-to-three-ply patterns over edge events, defined in the alphabe
- `catspace/incubator/analyst/structure.py`: structure.py -- L3.5: positional STRUCTURE facts (Kaveh 2026-09-05: the ~30% of errors with no tactic in the reply, and the even trades whose cost is 
- `catspace/incubator/analyst/subgames.py`: subgames.py -- sub-games as lemmas (Kaveh 2026-09-07): "define sub-games as an interplay of several pieces over a few moves, and an opportunity cost f
- `catspace/incubator/analyst/threats.py`: threats.py -- a threat with its REQUIRED DEFENCES (Kaveh 2026-09-07): "when I create a threat I should think from the opponent's side: what must they 
- `catspace/incubator/analyst/transitions.py`: transitions.py -- the VALUE OF A REGIME TRANSITION from outcomes, conditional on the present (Kaveh 2026-09-15: "the planner should realize it must av
- `catspace/incubator/analyst/verbalize.py`: L6 -- VERBALIZE. Names and the idea grammar: records -> text, DETERMINISTICALLY. Every sentence renders a field of the record; nothing is inferred her
- `catspace/interfaces.py`: catspace/interfaces.py -- the layer Protocols. Any implementation satisfying a Protocol can be injected into LayeredEngine; this is what makes layers 
- `catspace/io/__init__.py`: 
- `catspace/io/paths.py`: io/paths.py — the single path registry for the repo.
- `catspace/registry.py`: catspace/registry.py -- resolve a component approach from its name.
- `catspace/research/__init__.py`: 
- `catspace/research/components/__init__.py`: 
- `catspace/research/components/encoder/__init__.py`: 
- `catspace/research/components/encoder/approaches/__init__.py`: 
- `catspace/research/components/encoder/approaches/jepa_tokenizer/__init__.py`: 
- `catspace/research/components/encoder/approaches/jepa_tokenizer/src/__init__.py`: 
- `catspace/research/components/encoder/approaches/jepa_tokenizer/src/iqe.py`: nn/iqe.py — Interval Quasimetric Embedding (Wang & Isola 2022), the valid-and-universal quasimetric head the merged paper (adversarial_reachability) a

## Rust crates

| Crate | Called |
|---|---|
| `rust/analyst_core` | no |
| `rust/catspace-concepts` | no |
| `rust/engine` | no |
| `rust/engine/base` | yes |
| `rust/engine/decision` | no |
| `rust/engine/game` | yes |
| `rust/engine/gdl` | yes |
| `rust/engine/learn` | no |
| `rust/engine/memory` | no |
| `rust/engine/operator` | yes |
| `rust/engine/planning` | no |
| `rust/engine/py` | no |
| `rust/engine/rep` | yes |
| `rust/engine/tactics` | yes |
| `rust/engine/value` | yes |
| `rust/engine/workspace` | no |
| `rust/maia-chess` | no |
| `rust/threats_reader` | yes |

## Tests whose every import is a called file

- `tests/oracles/regress_tables.py`
- `tests/test_agenda.py`
- `tests/test_analyst_angles.py`
- `tests/test_analyst_contrast.py`
- `tests/test_analyst_dynamics.py`
- `tests/test_analyst_goal_search.py`
- `tests/test_analyst_graph.py`
- `tests/test_analyst_incremental.py`
- `tests/test_analyst_knowledge_net.py`
- `tests/test_analyst_lemmas.py`
- `tests/test_analyst_maia_rust.py`
- `tests/test_analyst_memo.py`
- `tests/test_analyst_needs.py`
- `tests/test_analyst_pieces.py`
- `tests/test_analyst_planner.py`
- `tests/test_analyst_plans.py`
- `tests/test_analyst_proof.py`
- `tests/test_analyst_reach.py`
- `tests/test_analyst_regime.py`
- `tests/test_analyst_regions.py`
- `tests/test_analyst_structure.py`
- `tests/test_analyst_subgames.py`
- `tests/test_analyst_threats.py`
- `tests/test_analyst_transitions.py`
- `tests/test_binder_rust.py`
- `tests/test_cost61.py`
- `tests/test_curriculum_band.py`
- `tests/test_discovery_challenger.py`
- `tests/test_discovery_evidence.py`
- `tests/test_discovery_known.py`
- `tests/test_discovery_race.py`
- `tests/test_discovery_vocabulary.py`
- `tests/test_duty63.py`
- `tests/test_estimate61.py`
- `tests/test_fact_store.py`
- `tests/test_floor_at_decision.py`
- `tests/test_forcing61.py`
- `tests/test_frame_mate.py`
- `tests/test_game.py`
- `tests/test_goal_field.py`
- `tests/test_graph_policy.py`
- `tests/test_iqe.py`
- `tests/test_least_loss_keeps_material.py`
- `tests/test_ledger.py`
- `tests/test_mirror_lemma.py`
- `tests/test_plan62.py`
- `tests/test_plan65.py`
- `tests/test_plan66.py`
- `tests/test_plan67.py`
- `tests/test_plan68.py`
- `tests/test_plan69.py`
- `tests/test_plan70.py`
- `tests/test_plan72.py`
- `tests/test_plan72_10.py`
- `tests/test_plan72_3.py`
- `tests/test_plan72_5.py`
- `tests/test_plan72_7.py`
- `tests/test_plan72_7_step2.py`
- `tests/test_plan72_7_step3.py`
- `tests/test_plan72_8.py`
- `tests/test_plan72_9.py`
- `tests/test_plan73.py`
- `tests/test_plan73_5.py`
- `tests/test_plan73_5b.py`
- `tests/test_plan74.py`
- `tests/test_plan75.py`
- `tests/test_plan76.py`
- `tests/test_plan76_4a.py`
- `tests/test_plan76_4b.py`
- `tests/test_plan76_5.py`
- `tests/test_plan77_1.py`
- `tests/test_plan77_1d.py`
- `tests/test_plan78_25_reason.py`
- `tests/test_plan79_32.py`
- `tests/test_plan79_33.py`
- `tests/test_plan79_34.py`
- `tests/test_plan79_35.py`
- `tests/test_plan79_36.py`
- `tests/test_plan79_39.py`
- `tests/test_plan79_65.py`
- `tests/test_plans.py`
- `tests/test_ponder.py`
- `tests/test_question_prior.py`
- `tests/test_reasoned.py`
- `tests/test_registry_frames_merge.py`
- `tests/test_regress_rust.py`
- `tests/test_remember.py`
- `tests/test_root.py`
- `tests/test_ruler.py`
- `tests/test_rules_gdl.py`
- `tests/test_rules_shelf.py`
- `tests/test_selfmine.py`
- `tests/test_slots.py`
- `tests/test_spread_fastpaths.py`
- `tests/test_surprise_explorer.py`
- `tests/test_threat_learning.py`
- `tests/test_tiers.py`
- `tests/test_vocab_fastpaths.py`
- `tests/test_vocab_least.py`
- `tests/test_vocab_maxworth.py`
- `tests/test_vocab_movecount.py`
- `tests/test_vocab_worth.py`

## Not called, by folder

| Files | Folder |
|---|---|
| 722 | `catspace/research` |
| 265 | `catspace/incubator/analyst/discovery` |
| 71 | `catspace/incubator/analyst/experiments` |
| 19 | `catspace/incubator/analyst/loop` |
| 15 | `catspace/approaches` |
| 11 | `scripts/agenda_audit` |
| 10 | `catspace/engine` |
| 7 | `tools/_migration` |
| 6 | `catspace/deployment` |
| 6 | `catspace/incubator/analyst/watch` |
| 6 | `catspace/incubator` |
| 2 | `contrib/dl_conditional` |
| 1 | `catspace/engine_core.py` |
| 1 | `catspace/fields.py` |
| 1 | `catspace/incubator/analyst/ablation.py` |
| 1 | `catspace/incubator/analyst/acquire.py` |
| 1 | `catspace/incubator/analyst/attention.py` |
| 1 | `catspace/incubator/analyst/audit_oracle.py` |
| 1 | `catspace/incubator/analyst/avoid_check.py` |
| 1 | `catspace/incubator/analyst/backrank.py` |
| 1 | `catspace/incubator/analyst/blunder_origin.py` |
| 1 | `catspace/incubator/analyst/body_guide.py` |
| 1 | `catspace/incubator/analyst/body_guide_tf.py` |
| 1 | `catspace/incubator/analyst/body_search.py` |
| 1 | `catspace/incubator/analyst/canon.py` |
| 1 | `catspace/incubator/analyst/cards.py` |
| 1 | `catspace/incubator/analyst/causes.py` |
| 1 | `catspace/incubator/analyst/chains.py` |
| 1 | `catspace/incubator/analyst/change_flag_check.py` |
| 1 | `catspace/incubator/analyst/chase_mine.py` |
| 1 | `catspace/incubator/analyst/chess_domain.py` |
| 1 | `catspace/incubator/analyst/cli.py` |
| 1 | `catspace/incubator/analyst/concept_net.py` |
| 1 | `catspace/incubator/analyst/concepts.py` |
| 1 | `catspace/incubator/analyst/decision_quality.py` |
| 1 | `catspace/incubator/analyst/decision_review.py` |
| 1 | `catspace/incubator/analyst/defend_check.py` |
| 1 | `catspace/incubator/analyst/depth_decider.py` |
| 1 | `catspace/incubator/analyst/depth_ladder.py` |
| 1 | `catspace/incubator/analyst/dig.py` |
| 1 | `catspace/incubator/analyst/dig_replay.py` |
| 1 | `catspace/incubator/analyst/discovered_check.py` |
| 1 | `catspace/incubator/analyst/drill.py` |
| 1 | `catspace/incubator/analyst/endgame_puzzles.py` |
| 1 | `catspace/incubator/analyst/endgames.py` |
| 1 | `catspace/incubator/analyst/exchange_frame.py` |
| 1 | `catspace/incubator/analyst/exchange_law.py` |
| 1 | `catspace/incubator/analyst/exchange_mine.py` |
| 1 | `catspace/incubator/analyst/exchange_predict.py` |
| 1 | `catspace/incubator/analyst/exchanges.py` |
| 1 | `catspace/incubator/analyst/explain.py` |
| 1 | `catspace/incubator/analyst/explain_text.py` |
| 1 | `catspace/incubator/analyst/fact_pool.py` |
| 1 | `catspace/incubator/analyst/fates.py` |
| 1 | `catspace/incubator/analyst/flag_onoff.py` |
| 1 | `catspace/incubator/analyst/forcing_frame.py` |
| 1 | `catspace/incubator/analyst/forcing_policy.py` |
| 1 | `catspace/incubator/analyst/foresight.py` |
| 1 | `catspace/incubator/analyst/fork.py` |
| 1 | `catspace/incubator/analyst/frame_gate.py` |
| 1 | `catspace/incubator/analyst/frame_goals.py` |
| 1 | `catspace/incubator/analyst/frame_outs.py` |
| 1 | `catspace/incubator/analyst/frame_placement.py` |
| 1 | `catspace/incubator/analyst/frame_planner.py` |
| 1 | `catspace/incubator/analyst/frame_player.py` |
| 1 | `catspace/incubator/analyst/frame_prior.py` |
| 1 | `catspace/incubator/analyst/frame_profile.py` |
| 1 | `catspace/incubator/analyst/frame_proof_check.py` |
| 1 | `catspace/incubator/analyst/frame_puzzles.py` |
| 1 | `catspace/incubator/analyst/frame_search.py` |
| 1 | `catspace/incubator/analyst/frame_seed_check.py` |
| 1 | `catspace/incubator/analyst/frame_split.py` |
| 1 | `catspace/incubator/analyst/frame_tree.py` |
| 1 | `catspace/incubator/analyst/frames.py` |
| 1 | `catspace/incubator/analyst/game_profile.py` |
| 1 | `catspace/incubator/analyst/game_report.py` |
| 1 | `catspace/incubator/analyst/game_walk.py` |
| 1 | `catspace/incubator/analyst/games_loop.py` |
| 1 | `catspace/incubator/analyst/gauge_budget.py` |
| 1 | `catspace/incubator/analyst/gauge_compose.py` |
| 1 | `catspace/incubator/analyst/gauge_epd.py` |
| 1 | `catspace/incubator/analyst/gauge_focus.py` |
| 1 | `catspace/incubator/analyst/gauge_lemmas.py` |
| 1 | `catspace/incubator/analyst/gauge_nodes.py` |
| 1 | `catspace/incubator/analyst/gauge_pieces.py` |
| 1 | `catspace/incubator/analyst/gauge_rank.py` |
| 1 | `catspace/incubator/analyst/gauge_sts.py` |
| 1 | `catspace/incubator/analyst/gauge_threat.py` |
| 1 | `catspace/incubator/analyst/gauge_verdicts.py` |
| 1 | `catspace/incubator/analyst/geo_lemmas.py` |
| 1 | `catspace/incubator/analyst/geometry.py` |
| 1 | `catspace/incubator/analyst/goals.py` |
| 1 | `catspace/incubator/analyst/imagine.py` |
| 1 | `catspace/incubator/analyst/instincts.py` |
| 1 | `catspace/incubator/analyst/job_ledger_measure.py` |
| 1 | `catspace/incubator/analyst/jobs.py` |
| 1 | `catspace/incubator/analyst/king_join_prior.py` |
| 1 | `catspace/incubator/analyst/king_watch.py` |
| 1 | `catspace/incubator/analyst/kq_playout.py` |
| 1 | `catspace/incubator/analyst/lambda_frames.py` |
| 1 | `catspace/incubator/analyst/lean_index.py` |
| 1 | `catspace/incubator/analyst/lean_passer_puzzles.py` |
| 1 | `catspace/incubator/analyst/lemma_apply.py` |
| 1 | `catspace/incubator/analyst/lemma_detect.py` |
| 1 | `catspace/incubator/analyst/lemma_explorer.py` |
| 1 | `catspace/incubator/analyst/lemma_gen.py` |
| 1 | `catspace/incubator/analyst/lemma_miner.py` |
| 1 | `catspace/incubator/analyst/lemma_puzzles.py` |
| 1 | `catspace/incubator/analyst/lemma_review.py` |
| 1 | `catspace/incubator/analyst/lemma_reviewer.py` |
| 1 | `catspace/incubator/analyst/lemma_vocab.py` |
| 1 | `catspace/incubator/analyst/line_pair_verify.py` |
| 1 | `catspace/incubator/analyst/lone_attack_jobs.py` |
| 1 | `catspace/incubator/analyst/lone_attack_second_threat.py` |
| 1 | `catspace/incubator/analyst/mate_discovery.py` |
| 1 | `catspace/incubator/analyst/mate_playout_check.py` |
| 1 | `catspace/incubator/analyst/mcts.py` |
| 1 | `catspace/incubator/analyst/mine.py` |
| 1 | `catspace/incubator/analyst/miner.py` |
| 1 | `catspace/incubator/analyst/miss_anatomy.py` |
| 1 | `catspace/incubator/analyst/miss_causes.py` |
| 1 | `catspace/incubator/analyst/motifs.py` |
| 1 | `catspace/incubator/analyst/nucleus_check.py` |
| 1 | `catspace/incubator/analyst/overload.py` |
| 1 | `catspace/incubator/analyst/parallel.py` |
| 1 | `catspace/incubator/analyst/passer_audit.py` |
| 1 | `catspace/incubator/analyst/path_lemma.py` |
| 1 | `catspace/incubator/analyst/piece_index.py` |
| 1 | `catspace/incubator/analyst/piece_reach.py` |
| 1 | `catspace/incubator/analyst/pin.py` |
| 1 | `catspace/incubator/analyst/plan_check.py` |
| 1 | `catspace/incubator/analyst/plan_layers.py` |
| 1 | `catspace/incubator/analyst/plan_memo_check.py` |
| 1 | `catspace/incubator/analyst/play.py` |
| 1 | `catspace/incubator/analyst/player.py` |
| 1 | `catspace/incubator/analyst/pool_check.py` |
| 1 | `catspace/incubator/analyst/popper_residual.py` |
| 1 | `catspace/incubator/analyst/prep.py` |
| 1 | `catspace/incubator/analyst/probe_concepts.py` |
| 1 | `catspace/incubator/analyst/puzzle_dig.py` |
| 1 | `catspace/incubator/analyst/reach_qm.py` |
| 1 | `catspace/incubator/analyst/reasoned_library.py` |
| 1 | `catspace/incubator/analyst/regrade.py` |
| 1 | `catspace/incubator/analyst/residual_report.py` |
| 1 | `catspace/incubator/analyst/review.py` |
| 1 | `catspace/incubator/analyst/root_tokens.py` |
| 1 | `catspace/incubator/analyst/scheduler.py` |
| 1 | `catspace/incubator/analyst/search.py` |
| 1 | `catspace/incubator/analyst/search_policy.py` |
| 1 | `catspace/incubator/analyst/sf_depth.py` |
| 1 | `catspace/incubator/analyst/sf_scaling.py` |
| 1 | `catspace/incubator/analyst/shap_bodies.py` |
| 1 | `catspace/incubator/analyst/sharpness_check.py` |
| 1 | `catspace/incubator/analyst/squares.py` |
| 1 | `catspace/incubator/analyst/surprise_loop.py` |
| 1 | `catspace/incubator/analyst/surprise_refutations.py` |
| 1 | `catspace/incubator/analyst/tactic_census.py` |
| 1 | `catspace/incubator/analyst/tactic_census_measure.py` |
| 1 | `catspace/incubator/analyst/tactic_coverage.py` |
| 1 | `catspace/incubator/analyst/tactic_map.py` |
| 1 | `catspace/incubator/analyst/tactic_motifs.py` |
| 1 | `catspace/incubator/analyst/tactic_pressure.py` |
| 1 | `catspace/incubator/analyst/tactic_reach.py` |
| 1 | `catspace/incubator/analyst/tactic_reasons.py` |
| 1 | `catspace/incubator/analyst/tactic_rules.py` |
| 1 | `catspace/incubator/analyst/tactic_value.py` |
| 1 | `catspace/incubator/analyst/target_reasoner.py` |
| 1 | `catspace/incubator/analyst/threat_lemmas.py` |
| 1 | `catspace/incubator/analyst/tokens.py` |
| 1 | `catspace/incubator/analyst/track.py` |
| 1 | `catspace/incubator/analyst/trajectory_check.py` |
| 1 | `catspace/incubator/analyst/variant_check.py` |
| 1 | `catspace/incubator/analyst/verdict_dig.py` |
| 1 | `catspace/incubator/analyst/waiting_frames.py` |
| 1 | `catspace/incubator/analyst/watchers.py` |
| 1 | `catspace/incubator/analyst/web.py` |
| 1 | `catspace/incubator/analyst/whatif.py` |
| 1 | `catspace/incubator/analyst/whatif_priority.py` |
| 1 | `catspace/incubator/analyst/whatif_proposer.py` |
| 1 | `catspace/incubator/analyst/whatif_search.py` |
| 1 | `catspace/incubator/analyst/win_audit.py` |
| 1 | `catspace/incubator/analyst/zone_search.py` |
| 1 | `catspace/introspection.py` |
| 1 | `catspace/orchestrator.py` |
| 1 | `catspace/priors.py` |
| 1 | `catspace/values.py` |
| 1 | `catspace/watchlist.py` |
| 1 | `conftest.py` |
| 1 | `contrib/__init__.py` |
| 1 | `infra/modal_serve.py` |
| 1 | `scripts/archive` |
| 1 | `scripts/bench_orders.py` |
| 1 | `scripts/bench_same_tree.py` |
| 1 | `scripts/bench_score.py` |
| 1 | `scripts/build_jepa_corpus.py` |
| 1 | `scripts/check_analysis_one_design.py` |
| 1 | `scripts/check_approaches.py` |
| 1 | `scripts/compare_binder.py` |
| 1 | `scripts/compare_regress.py` |
| 1 | `scripts/compare_tiers.py` |
| 1 | `scripts/crossplay.py` |
| 1 | `scripts/domain_map.py` |
| 1 | `scripts/eval_agentive_lift.py` |
| 1 | `scripts/facts_engine_print.py` |
| 1 | `scripts/facts_moved_print.py` |
| 1 | `scripts/facts_nn_print.py` |
| 1 | `scripts/gain_79_39_table.py` |
| 1 | `scripts/gate.py` |
| 1 | `scripts/gdl_to_lean.py` |
| 1 | `scripts/gdl_to_rust_make.py` |
| 1 | `scripts/grade_tiers.py` |
| 1 | `scripts/imagine_79_66_print.py` |
| 1 | `scripts/layer_units_print.py` |
| 1 | `scripts/lemma_explain_print.py` |
| 1 | `scripts/lemma_miner_print.py` |
| 1 | `scripts/lemma_miner_run.py` |
| 1 | `scripts/m5_mcts_probe.py` |
| 1 | `scripts/measure_proof_frames.py` |
| 1 | `scripts/mine_checkpoints.py` |
| 1 | `scripts/need_79_65_print.py` |
| 1 | `scripts/plan76_4a.py` |
| 1 | `scripts/plan76_4c.py` |
| 1 | `scripts/plan76_5.py` |
| 1 | `scripts/plan77_0_profile.py` |
| 1 | `scripts/plan78_census.py` |
| 1 | `scripts/plan78_games.py` |
| 1 | `scripts/plan78_match.py` |
| 1 | `scripts/plan78_puzzles.py` |
| 1 | `scripts/plan78_uci.py` |
| 1 | `scripts/play_technique.py` |
| 1 | `scripts/play_traced.py` |
| 1 | `scripts/play_vs_maia.py` |
| 1 | `scripts/ply_profile_print.py` |
| 1 | `scripts/pretrain_jepa.py` |
| 1 | `scripts/rule_lemma_states_print.py` |
| 1 | `scripts/rule_lemma_translated.py` |
| 1 | `scripts/rules_share_print.py` |
| 1 | `scripts/rules_share_private_build.py` |
| 1 | `scripts/technique_compare.py` |
| 1 | `scripts/trace_identity.py` |
| 1 | `scripts/whole_79_32_compare.py` |
| 1 | `scripts/whole_79_32_table.py` |
| 1 | `scripts/whole_79_33_compare.py` |
| 1 | `scripts/whole_79_33_forcing_print.py` |
