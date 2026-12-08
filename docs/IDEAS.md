# IDEAS.md -- the list of ideas, kept between sessions (Kaveh 2026-12-06: yes to keeping it in the repo)

How this file is used (agreed 2026-12-06). Kaveh sends ideas as they come, in any order. An idea goes on this list by default; it is NOT a plan and NOT a go.
It becomes a build only on his word, or after a cheap test on the bench shows it is worth one. The main agent does the sequencing and says in one line
where each idea went. Ideas that are the same need seen from another side are grouped. Numbers here are only ones a program printed, with their unit.

States: PARKED (not looked at), TO TEST (waits for the bench), TESTED (with the result and where it is written), DECIDED (in SYSTEM_SPEC, with the
ledger row), BUILT (with the plan), DROPPED (with the reason).

## Group A: how likely is a line to work (one need, four ideas; priority = stake x weight x certainty, ledger row 105)

| Idea | From | State | Where |
|---|---|---|---|
| Cohesion: the chance no unread defence breaks the line, product along it | Kaveh 2026-12-05 | DECIDED, not built: needs the count of defences, which costs more than it saves today | row 102; 79.96 READ |
| Progress as a rank on the goal (count of what the picture lacks) | Kaveh 2026-12-06 | TESTED weak: on proven lines the count fell on 5 of 118 steps (ends in two) and 1 of 351 (units won) | row 103; 79.98 READ |
| Weight of a line: one over the replies of the defending side, forced reply free | Kaveh 2026-12-06 | BUILT and ON (79.99), on for the walk too since 79.100: ends in three 82 of 100 against 38 | row 104; 79.99 DIAGNOSIS; 79.100 READ |
| Our own uncertainty: how far the estimate moves when read further | Kaveh 2026-12-06 | DECIDED; shell and a dumb version on main, not wired, no rows yet | row 105; tactics/src/order.rs |
| Progress as the opponent's replies shrinking (checks and forcing moves) | main agent 2026-12-06 | folded into the weight | row 104 |
| A learned progress model from the engine's own proven lines | Kaveh 2026-12-06 | PARKED until the counted ones are scored | row 103 (f) |
| Progress is not per move: it spirals (rook, knight, bishop and knight); measure it between waypoints | Kaveh 2026-12-06 | literature looked up: non-serializable sub-goals (Korf), better/worse in a forcing tree (Huberman), search until strictly better (FF), moves-left output (Leela) | 79.99 DIAGNOSIS |
| The size of the area the defending leader can still reach, as a rank the other side cannot raise | main agent 2026-12-06 | PARKED: one more hand feature; cheap to print on the held lines if wanted | none |
| Search until strictly better in place of the walk's window of two own moves | literature, 2026-12-06 | TO PLAN with the walk's return | 79.99 DIAGNOSIS |

## Group B: what to read next, and when to stop

| Idea | From | State | Where |
|---|---|---|---|
| One heap for all goals of both sides | Kaveh (row 98), asked again 2026-12-06 and 2026-12-07 ("carry all the goals to the same depth ... like a beam search") | DECIDED again as row 111 in three steps; the first BUILT IN PART (79.106: the end's reading is continued, a gain's is not); on main two structures made to behave as one (the yield), off by default; fold into one literal heap later | rows 98, 103; 79.98 READ |
| Cheap pass over every goal first, deep where it seems likely | Kaveh 2026-12-06 | BUILT as the yield; saves nothing without a reason to leave a goal for good | 79.98 READ |
| Drop a goal that makes no progress and go to the next | Kaveh 2026-12-06 | DECIDED in principle; needs a calibrated estimate; TO TEST on the bench as "unread priority below the gap between the best step and the next" | row 103 (e) |
| Reply tested against the threats standing before it is opened (only defences read) | Kaveh 2026-12-05 | BUILT, sound, off: the test costs about 2 ms, the opening it saves about 0.09 ms | 79.96 READ |
| Immediate threats of both sides near the top, the far end not lost | Kaveh 2026-12-06 | comes out of the key if the key is right; no rule added | row 92 |
| What the last move changed orders the reading (in a game; puzzles hold the move before too, not verified) | Kaveh 2026-12-06 | PARKED; TO TEST on the bench as an ordering feature | not in the spec yet |
| No division by the moves; moves only as tie-break and in the race | Kaveh 2026-12-06 | DECIDED, not wired | row 105 |
| Stop: never by itself; proven, nothing could change the choice, or the clock; answer available at any moment; think on the other side's time | Kaveh and main agent 2026-12-06 | the three stops are on main; carrying readings to the next position does not work yet (79.92) | row 98 |
| Measure a time curve (right at 1 s, 4 s, 15 s) and how often each kind of stop is right | main agent, Kaveh's go 2026-12-06 | DONE: proven stops right on 295 of 296 records; "nothing left could change the choice" right on 2 of 13 on ends in three | 79.99 READ |
| Stay close to the literature: proof-number search inside a forced goal, a backed-up value across goals, B* bounds for the stop, a table keyed by position; goals stay as the proposer | Kaveh 2026-12-06 ("our algorithm should not be very different from what's out there") | PARKED until he says; the mapping was from memory, to be looked up | none |
| A bound for the walk's reading: an optimistic value for what is unread (B* style), or a table by position so a stretch is not read again at the next own move | main agent 2026-12-06, from the 79.100 cost | TO TEST on the bench | 79.100 READ (a) |
| The spiral of the long-moving unit: 8 of 60 starts before and after the stretches were compared | 79.100 READ | PARKED: not caused by which settled stretch is taken | 79.100 READ (c) |
| The walk's choice by the one decider, ties by progress through the prior | Kaveh 2026-12-06 ("return to it then") | BUILT in part (79.100): the walk compares the stretches it settles; lines shorter (median own moves 11 to 8 and 16 to 13), the game test 42 min 13 s against 4 min 46 s; the one decider not yet | 79.100 READ |
| Bounds as the one currency: every piece says of a first step "at least, at most" on the game's outcome; stop when the best step's least is no lower than every other's most | main agent 2026-12-07, from the traced failure 8jpRQ (a forced gain asked as yes or no) | PARKED, discussed with Kaveh; literature looked up 2026-12-07: B* (Berliner 1979; probability form in Hitech 1996), Score Bounded MCTS (Cazenave and Saffidine 2010), Generalized Proof-Number MCTS (2025); known weakness: reliable bounds are hard to get | ANALYST_PLAN "A FAILING POSITION TRACED" |
| The threat as the proposer's object: our step, the other side given no move, which goals are then had in one; a step with two threats not both met | main agent 2026-12-07 | PARKED; literature: threat-space search (Allis 1994), lambda search (Thomsen 2000), abstract proof search (Cazenave), lambda df-pn (Yoshizoe, Kishimoto, Mueller 2007); goals proposed from patterns with a small search: PARADISE (Wilkins 1979-80) | none |
| Three learned functions behind fixed doors (the chance of a proposal, the worth at the end of a line, our own uncertainty), the searcher and the decider exact | main agent 2026-12-07 | PARKED; literature: policy and value of AlphaZero; learned sub-goal generators (kSubS 2021 and after); the value of a computation (Russell and Wefald 1989-91) | none |
| Uncertainty inside the bounds: a way gives the proven least, the rules' most, and between them an estimate with its own expected error; the error is a learned output (the squared gap between the estimate and the value found a few moves later), used to order the reading and to weigh estimates, never as a bound | Kaveh 2026-12-07 ("the quiet move layer, that's where uncertainties come in"); literature looked up: KataGo's short-term value error output and uncertainty-weighted playouts; B* probability based search (Palay 1983; Berliner and McConnell 1996, in Hitech); Bayesian tree search (Tesauro 2010; Greshler 2024: helps only where the uncertainty is accurate) | PARKED; it is the optimized form of `order.rs` `Certainty`, whose label is the same as KataGo's | row 105; tactics/src/order.rs |
| The other side read by the SAME decision with the asker turned round: the worth of our step is what the side to move can force at the position after it, turned to our side (their least is our most); one entry `decide(position, role, budget, bound to beat)`; `roots::theirs_after` (their end of our leader and the exchange at once, only) becomes a reference kind; for more than two sides the outcomes are per role and each side takes the most of its own | Kaveh 2026-12-07 ("everything that we do for ourselves, we do for our opponent"), after record 8jpRQ: the step e2f1 loses to a forced gain of theirs that `theirs_after` never asks | DECIDED (row 110), PLAN 79.105; literature: negamax; proof and disproof numbers; quiescence search; null-move threat detection; for several sides max-n (Luckhardt and Irani 1986), paranoid (Sturtevant and Korf 2000), best-reply search (Schadd and Winands 2011) | ANALYST_PLAN "THE 0.224 OF RECORD 8jpRQ TRACED" |

## Group C: how we work

| Idea | From | State | Where |
|---|---|---|---|
| The bench: positions searched whole once with every line saved; any priority scored against it in seconds | main agent, Kaveh's yes 2026-12-06 | BUILT (79.101): 41 of 100 dev positions scored; does not reach positions that need a third own move | 79.101 READ |
| Invented numbers allowed inside experiments on the bench, never on main | Kaveh's yes 2026-12-06 | DECIDED | SYSTEM_SPEC 11 |
| The outcomes' worth (1, a half, 0) said by the game layer; the order's formula in one exposed file | Kaveh 2026-12-06 | DECIDED; the file is tactics/src/order.rs; the game layer's door not built | row 105 |
| Learned kinds slotted in by a pointer: each learned door (the worth, the chance of a proposal, our own uncertainty) has a kind that loads a fitted record; a tracked manifest names for each slot the record in use (its hash, what it was fitted on, its calibration print); a training job writes a candidate record; the pointer moves only by a commit after the comparison; rows come from the standard records of our own decisions, from human games, later from our own play | Kaveh 2026-12-07 ("some pointer like that") | PARKED, design discussed; `ByUnits::from_record` is the one example on main | rows 94, 105, 108 |

## Group D: where the frames come from

| Idea | From | State | Where |
|---|---|---|---|
| Construction from first principles: start from the two leaders alone, give one side a unit, then more; keep the two sides in balance (more defenders where the attacker wins, more attackers where the defender does); the outcomes of small positions are exact; learn frames from them that say the outcome without reading to the end. Hypothesis (his): fact based analysis with frame based deconstruction will work | Kaveh 2026-12-08 | PARKED, discussed. Literature from memory, to be looked up: retrograde analysis (Thompson; the Nalimov and Syzygy tables); readable rules learned from such tables (Quinlan; Shapiro and Niblett; Bratko's advice language; Muggleton), each for one ending with features chosen by hand and no carry to the next. The main agent's reading: the open part is whether frames learned small still predict when composed inside a larger position; first cheap test proposed: one small ending, frames from our facts, then one unit added to each side and the old frames scored. Open questions put to him: what a frame is here (a conjunction of facts that implies an outcome, or a pattern with a goal the search proves); labels from an outside table or from our own search | none |

## Parked from before (pointers only)

The counterfactual explainer (row 97); mined sub-goals; the walk through the one decider (79.95 READ: waits for a worth or a calibrated chance that sees progress).
