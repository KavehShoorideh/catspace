# The sweep of our own repo for every keeping rule and every recorded self-deception (2026-12-14), kept whole

The report of the agent that swept the repo and its history on 2026-12-14 at Kaveh's word ("Check the repo for anything else in this respect that we have missed"), copied as it was handed back. It is model output from reading the files it names; the summary that was checked is `docs/IDEAS.md`, "Two sweeps". Numbers are those the files it read hold.

INVENTORY OF ACCEPT/REJECT, MEASUREMENT AND SELF-DECEPTION CONTROLS NOT IN YOUR TEN (read-only sweep of main)

Conventions. Status: CODE = exists in the repo and is tested or used; RULE = decided in a doc; LESSON = recorded lesson only. Memory notes are files in /Users/kav/.claude/projects/-Users-kav-code-remote-github-catspace/memory/ and are cited by file name. Repo paths are absolute.

The most important finding first: a gate-plus-ledger has been built once already. It is the October "idea loop":
- /Users/kav/code/remote/github/catspace/docs/LOOP.md
- /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/loop/gate.py, basis.py and ledger.py

It had a hash-chained, append-only basis of promote and retire lines. A gate decision was final and could not be gated again. A red control blocked "continue". It had four controls per round. It was retired at Kaveh's "roll back, move on". Several pieces of a rejection ledger also exist already:
- the verifier's experience store
- the challenger's archive
- the surprise shelf
- the REJECTED standing in KINDS.md

IDEAS.md says "we lack a record of rejected proposals", which understates what exists.

WHERE YOUR TEN ITEMS ALSO APPEAR (pointers only)
- 1 (finite readings): IDEAS.md:147 (LeaPR's guards). The rule "an exact 0.000 loss is a gating bug" is in dead_asserts_and_silent_gates.md.
- 2 (holds on some positions, fails on others):
  - /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/rule_lemma_certify.py:17. A lemma whose condition never held on the corpus is VACUOUS and not certified.
  - corpus.py: TRIVIAL positions are not counted.
  - abstraction.Gates max_selectivity.
  - IDEAS.md:149: the 1%-50% firing rule.
- 3 (not a repeat):
  - Jaccard >= 0.9 duplicate drop: /Users/kav/code/remote/github/catspace/docs/ANALYST_PLAN.md:13165.
  - verifier.py memo: never verified twice.
  - /Users/kav/code/remote/github/catspace/scripts/check_analysis_one_design.py: scans for second copies.
- 4 (permutation control):
  - SYSTEM_SPEC.md:1608 item 30(c); chooser_fit.py; commits be983ed3, c00b1526, 48d1b384.
  - /Users/kav/code/remote/github/catspace/catspace/research/tools/stats_eval/check_conditioning.py: shuffled covariates.
  - Wrong-z placebo matched on rating: /Users/kav/code/remote/github/catspace/catspace/research/docs/TESTING.md section 3. Its rule: "A lift that survives the ablation but not the placebo is capacity, not signal."
- 5 (count of candidates tried):
  - challenger.py: Bonferroni.
  - verifier.py advantage(): screening-board scores are "biased upward for the finalists: they were chosen on them".
- 6 (outside engine refutes): forcing_soundness_measure.py, detectors.py confirm(), verdict.py, eval_audit.py.
- 7 (harm counted apart; standing regression cases): induce.py ADMISSION (d); surprises.py; LOOP.md Proposal 1; SYSTEM_SPEC.md:820.
- 8 (equal seconds): equal_wall.py; MILESTONES.md equal node budget; "codecs at equal BITS" in static_scene_probe_controls.md; LOOP's WALL TIME control.
- 9 (independence by game): two_readings.py, odds_measure.py, valuation.rs (games as clusters), stats.py cluster resampling, BUGS.md:382 (per-episode rates).
- 10 (ceiling printed first): check_precision.py (supervised CAV as ceiling); test_plan78_78_goal_pick.py:190.
- Held-out and sealed sets:
  - exam.py: "NOTHING admits a rule by the exam: it is only graded".
  - committor_planner.md:343: single-use confirmatory.
  - test_plan78_66_sleep.py:83: the held-out digest is frozen and the yardstick's coefficients are asserted unchanged.
- Hash expiry:
  - certify.py KEY.
  - rule_lemma.standing_of (rule_lemma.py:417).
  - game_store.py: snapshot SHA-256, and Rust refuses a mismatched file.
  - loop/basis.py hash chain.
- Planted defects:
  - test_plan77_1d.py:49 (planted wrong reader).
  - test_plan78_14.py:158 (planted motif).
  - test_plan78_49_subgoal_fit.py:243.
  - test_plan76.py:87 (mutant GDL).
  - AGENT_BRIEF.md section 2: one negative control per stage.

============================================================
(A) CHECKS ON A SINGLE CANDIDATE
============================================================

A1. The standing is computed, not claimed, and it decides what the candidate may be used for.
- What it does: the standing (CONJECTURE / CERTIFIED / PROVED / SAMPLED / BELIEF) is recomputed every time it is read. CERTIFIED holds only while its certificate is fresh. PROVED holds only while the theorem compiles and is not OPEN in LEAN_INDEX. Consumers refuse lower standings.
- Where:
  - /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/rule_lemma.py:417
  - /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/gdl_to_rust.py:3709 (`LEMMA_STANDINGS`: "the translator refuses the others")
  - /Users/kav/code/remote/github/catspace/rust/engine/memory/src/lib.rs:15 (Fact / Proved / Conjecture(sample) / Belief{probability, count})
  - LOOP.md hard rule: "an idea may close search nodes only with ... a Lean theorem whose axioms are exactly propext, Classical.choice, Quot.sound, and a bridge that checked at least one claim and found none wrong. A conjecture-tier idea may only break ties."
- Status: CODE.

A2. A candidate's placement limits the harm it can do ("the wall").
- What it does: anything learned may only order moves, or choose among moves the calculation holds equal. It never enters the value, a stop rule or a claim. The check is that decisions are identical with the piece and without it, except where a budget cut, and then the trace names the piece.
- Where:
  - /Users/kav/code/remote/github/catspace/rust/engine/decision/src/wall.rs
  - /Users/kav/code/remote/github/catspace/rust/engine/memory/src/op.rs:1-3 ("a wrong lemma costs reading time and nothing else")
  - AGENTS.md rule 7; SYSTEM_SPEC.md:713; SPEC_LEDGER row 10; interpretable_decision_fast_order_2026_10_20.md
- Status: CODE and RULE.
- Incident (wall.rs header): game bc_v_old_A ply 21. The first move was played at -1301 while nine others held 0, because the clock cut the verification.

A3. Two kinds of abstraction with two different bars.
- What it does: a LEMMA replaces calculation and "must never be wrong". A TRIGGER only says where an estimate is untrusted. A trigger "may fire wrongly, it must not stay silent" and is judged by failures caught against false alarms.
- Where: SYSTEM_SPEC.md:1485; IDEAS.md:64.
- Status: RULE.

A4. A proof is accepted mechanically.
- What it does:
  - The proof compiles in a scratch copy, with no sorry.
  - `#print axioms` shows only the three standard axioms.
  - A syntactic scan rejects native_decide, decide, fin_cases, Finset.univ and the other enumeration or escape tactics.
  - Every accepted proof is logged in full for a reader.
  - A check over a whole class of positions is evidence, never a proof.
- Where:
  - /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/prover.py (docstring, "THE ACCEPTANCE CHECK")
  - AGENT_BRIEF.md section 3; lean_source_of_truth.md; prover_not_enumeration_2026_10_27.md
- Status: CODE and RULE.
- Incidents: K+Q v K was "verified" by Python enumeration. The 73.5b check over all 175,168 positions was called "dumb".

A5. Two standards of proof by purpose; the trust basis is written on the standing.
- What it does: a rules lemma closed by `bv_decide` counts as PROVED. Its standing must name whether it rests on the native-check axiom, its hypotheses, and the trusted program that generated the statement. A lemma about play needs a proof a person can read.
- Where: SYSTEM_SPEC.md:1835 and 1856.
- Status: RULE.

A6. The judge and the teacher are part of the claim.
- What it does: every lemma records the store record it was valued under and the parameters of its rank source. Lemmas seeded by an outside source are flagged training_only. `teacher_used` is written on the lemma and the snapshot "so every result can be reported with and without it".
- Where:
  - /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/sleep.py:22 ("THE JUDGE IS PART OF THE CLAIM")
  - judges.py describe()
  - detectors.py
  - /Users/kav/code/remote/github/catspace/rust/engine/learn/src/watch.rs
- Status: CODE.

A7. The case that motivates a candidate must be confirmed by our own exact reading first.
- What it does: a surprise becomes a seed only after our own exact card agrees. For a rank-based surprise the card is read two plies deeper. Where the judge cannot see what the source sees, the surprise stays OPEN. In watch.py: "the teacher only shows where something exists; every lesson is checked by our own search".
- Where: detectors.py; sleep.py step 2 (REPLAY ... CONFIRMED); /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/watch.py.
- Status: CODE.

A8. The candidate must fix the case it was made from (the Ripple-Down cornerstone rule).
- What it does: an exception "is accepted only if it fires on its cornerstone, leaves the verdicts on earlier cornerstones unchanged, and on held-out games removes more surprises than it creates". induce.py adds the problem's own check: the wake, run with a trial snapshot holding the rule, must keep the class.
- Where: LOOP.md Proposal 1; /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/induce.py ADMISSION (c).
- Status: CODE and RULE.

A9. The read set or dependency record must be complete; a verdict is reusable only if it recorded what it read.
- What it does: a stored claim is served elsewhere only if its read set covers everything its derivation read. Before quoting numbers that depend on the store, run verify mode until clean. Numbers from runs before a key fix are re-run.
- Where:
  - fact_store_schema_claims_unsound_2026_10_20.md
  - verify_store_before_trusting.md (ANALYST_VERIFY_FRAMES=1)
  - BUGS.md 2026-10-11: "a verdict is reusable only if it recorded what it read (dep non-empty). Class: a gate that passes on missing data."
- Status: CODE and LESSON.
- Incidents:
  - A schema claim was served across positions and caused a wrong decision on 2VDtX (Stockfish -697).
  - Reuse with empty dependencies changed 13 of 540 decisions.
  - Frame keys leaked four ways. Unit tests found none of them.

A10. A memoized verdict is keyed by everything it was made against.
- What it does: the key holds the boards' hash, the base measure and the defender (`spec_of`).
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/verifier.py; BUGS.md 2026-10-12, two entries.
- Status: CODE.
- Incident: stale verdicts made against another base read 0.732 and 0.807 where the true value was 0.602.

A11. Gameability: the candidate must win a closed loop against an adversary.
- What it does: Stage 1, cheap certification on boards, is "GAMEABLE: a measure we can lower ourselves certifies every stuck board". Stage 2 plays the candidate against a defender (self, tablebase or Stockfish). The score is the certified fraction times the mated fraction, and both must hold. Promotion "needs a board more held or a win".
- Where: verifier.py; BUGS.md 2026-10-12 (defenders.better).
- Status: CODE (October era).
- Incident: terms were promoted at held 2/30 and 0/30, equal to the frames before them.

A12. An adversarial challenger mines counterexamples.
- What it does: a region where the frame's claims fail more often is kept by a one-sided Fisher exact test with Bonferroni correction on held-out games. Each region is then classified as a counter-frame, a blind spot or a vocabulary gap, and all three are archived for good.
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/challenger.py
- Status: CODE.
- Incident: "a fixed 'base + 0.10' rose with the frame's own failure rate and barred a trap holding on 52/60". Thresholds must be relative to the base rate.

A13. Credit by removal, and replacement by a constant.
- What it does:
  - Each lemma is left out in turn and the same positions are decided again. The report gives how often the decision changed, depth and nodes with and without, and the standard error.
  - Faithfulness check: remove the claimed structure from the board and the decision must change.
  - A "pure search" control replaces the leaf value with a constant.
- Where:
  - sleep.py:656 credit(). Written, never run on a lemma found in play: ANALYST_PLAN.md:4484.
  - /Users/kav/code/remote/github/catspace/catspace/research/tools/ablations/ablate.py; central_hypothesis_interpretability.md
  - JOURNAL.md:6294
- Status: CODE and LESSON.
- Incident: "field-guided MCTS mates 0.58" was pure search. The leaf value had a standard deviation of 0.0000; the field had collapsed to a constant.
- Your IDEAS checks (2) "removal" and (3) "read not carried" are this.

A14. Measure the gain over the strongest cheap baseline; test for restatement.
- What it does: every metric is printed beside its degenerate baseline (a constant model, a copier, a majority guesser, "always slot 0"). Without it, "the metric is not reportable".
- Where and incidents:
  - dead_asserts_and_silent_gates.md: top1 0.432 was a constant model winning.
  - static_scene_probe_controls.md: the per-cell mean is THE control; PCA at equal bits; 2048 random ReLU features. A VAE "9-10 dB margin" became -1.5 dB.
  - concept_bank_loop_2026_09_20.md: ten rules-only child facts already decide 0.946 of positions, "the degenerate baseline to print beside every concept-net number".
  - BUGS.md:385: material_now alone carried the result.
  - symbols_measure.py `report`: the confound check that passing events "only stand for taking a unit".
  - LOOP.md: the mined rules "restate what the frames already compute".
- Status: LESSON, partly CODE.

A15. Ties and trivial cases do not count as hits.
- What it does: count the answer ALONE on top and print the tie sizes. A tie-break is judged by the expected score of a random pick among the tied top moves. Positions where every move keeps the result are TRIVIAL and count as neither right nor wrong. Labels must be tie-aware.
- Where: BUGS.md class 10 (lines 122, 138); corpus.py; LOOP.md (RESULTS FALL); depth_decider_2026_09_30.md (tie-aware label, held-out AUC 0.907).
- Status: CODE.
- Incidents: the depth decider was a negative made by its label; "solution among the top" fell with depth because ties were breaking.

A16. Simplest first; the search ends at a stated rule, never by relaxing it.
- What it does:
  - valuation.rs: the first integer vector within one standard error of the continuous fit, with games as clusters.
  - induce.py: the narrowest tier first (relative before named), widened only on failure.
  - technique_miner.py: the fuse gives "a result, never a relaxation, and nothing is written".
  - learning_design_observables_2026_10_15.md: the root lemma plus one named deviation; lemmas are rewarded for reuse and for being small.
- Where: /Users/kav/code/remote/github/catspace/rust/engine/learn/src/valuation.rs and the files above.
- Status: CODE.

A17. A candidate must be a function of the position, not of the game's age.
- What it does: "NO LITERAL OVER A MOVE COUNTER" (induce.py, `targeted.is_counter`). Tempo and clock atoms are excluded and constant atoms are dropped (technique_miner.py). A kind that is constant across the corpus takes no weight (valuation.rs).
- Status: CODE.

A18. Evidence on demand instead of dropping or loosening the gate.
- What it does: a candidate with too little support gathers more positions, split by group exactly as the sleep splits games. "The SAME gates are then applied ... unchanged. A refutation among them is a counter-example, never hidden."
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/evidence.py
- Status: CODE.

A19. Invariance as the acceptance test for a subgoal.
- What it does: a candidate cluster is a subgoal if its members span many games with different placements and the value is tight across them. Regions where the value is sensitive belong to tactics.
- Where: subgoal_definition_invariance.md.
- Status: RULE (August era, not in the current engine).

A20. Calibration and stability before an estimate may enter a choice.
- What it does:
  - Calibration: outcomes predicted against game results.
  - Stability: the estimate before one more step of reading against the estimate after it.
  - SPEC_LEDGER row 104: "it enters the choice or a stop only after its calibration is measured".
  - An estimate is labelled "estimated" and never mixed with proved results. A product of confidences is an expectation, not a bound.
- Where:
  - SYSTEM_SPEC.md:1453; SPEC_LEDGER rows 101 and 104
  - TESTING.md section 3 (count-weighted ECE on held-out AND out-of-population splits)
  - exact_or_estimate_judge_2026_10_21.md
- Status: RULE. Row 101 is NOT BUILT.

A21. The application audit: is the lemma applied as claimed?
- What it does: recomputes, with the engine's own matcher, which moves each lemma proposed in logged games, and compares that with the logged count (`mismatch`).
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/apply_audit.py
- Status: CODE.

A22. Language must be faithful to facts; the language model sorts but never filters.
- What it does:
  - A faithfulness checker looks up every move, square, percentage and evaluation in generated text against the facts (explain_text.py, commit 352f9f5d).
  - The language-model judge never decides keep or drop. Useful facts with no human name are kept and listed first.
  - A language model as judge accepted 15.7-31.0% wrong items, against 4.8% for mechanical checks.
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/explain_text.py; SYSTEM_SPEC.md:1489; IDEAS.md:143.
- Status: CODE and RULE.

A23. Speed changes are re-checked for soundness.
- What it does: a builder's speed fix is checked for whether it turns a guess into a bound or hides a claim. Rust ports must be harness-identical.
- Where: off_is_not_built_2026_10_21.md; BUGS.md 2026-10-11 ("a bound used in the wrong direction").
- Status: LESSON and RULE.
- Incidents: a cost extrapolation was treated as a lower bound. A soundness exclusion was put back to keep a test under 15 s and hid true claims.

============================================================
(B) DATA AND SPLITS
============================================================

B1. The answer firewall, enforced by source scans and manifest tests.
- What it does: fitted code cannot reach labels or answers. "Oracles may grade and oppose; they may never teach." Engines and tablebases may grade and oppose, never train.
- Where:
  - /Users/kav/code/remote/github/catspace/tests/test_plan78_78_goal_pick.py:190 (a regex over the source: no pick reads answers)
  - ladder_measure.py (answers.jsonl, "which nothing fitted may read")
  - test_plan78_32_exam_drill_induce.py:365 and siblings (the wake, the snapshot writer and the Rust sources never read the corpus, exam or labeller)
  - test_plan78_14.py:285 (the teacher is training-only in the type; no decision-path crate depends on cs_learn; the test reads the manifests)
  - /Users/kav/code/remote/github/catspace/catspace/research/tools/stats_eval/audit.py (static_purity_check, a stockfish_free provenance stamp, hard abort if dirty)
  - keeping_oracles_out_of_the_loop.md (research writing posts)
  - SYSTEM_SPEC.md section 15 and section 9 ("a measure is not a fit")
- Status: CODE.

B2. Temporal and self-leakage.
- What it does: train-time conditioning uses the causal estimate from moves up to t only ("full-game recovery leaks"). The recall memory excludes the query's own game.
- Where: z_conditioned_field_two_evaluators.md; split_by_identity_not_by_list.md.
- Status: RULE and LESSON.

B3. A split is a function of identity and stays stable when corpora are joined.
- What it does: splits use a stable hash of the id or per-corpus shuffles, never a shuffled list.
- Where: proof_frames/mod.rs (FNV-1a mod 10 >= 7, "a stable split that no run of the program can change"); symbols_measure.py (stable hash).
- Status: CODE.
- Incident: joining ChessBench reshuffled the games and put 54 of 67 expert games into training. The result was 52% against 32% on its own test.

B4. Generated rows only on the fitting side, asserted.
- What it does: generated self-play rows go to FIND only, never to CONFIRM. symbols_own_measure "asserts" that the second sample holds no generated row. Coverage gaps are filled with generated games, never an engine continuation or evaluation.
- Where: symbols_sample_measure.py; symbols_own_measure.py; SYSTEM_SPEC.md section 10.
- Status: CODE and RULE.

B5. Coverage, balance and support checks before a fit or a contrast.
- What it does:
  - Every human sample prints its endgame coverage.
  - "Audit data BALANCE before training on a contrast ... support overlap on the probe region is the precondition".
  - data_distribution_check.py runs before training.
- Where:
  - endgame_coverage_risk_2026_11_15.md
  - TRAINING_STANDARDS item 15: /Users/kav/code/remote/github/catspace/catspace/research/docs/archive/TRAINING_STANDARDS.md
  - data_distribution_check.py
- Status: CODE and RULE.
- Incidents: phase overlap of 0.13, against 0.95 when fixed. A corpus that was 92% piece-down games. 80% of a yardstick's positions were positions trained on (review_before_uncertain_runs.md).

B6. Selection bias and survivorship in the source of cases.
- What it does: surprise holes taken only from failing games miss slow progress in won games. Positions already decided by the fifty-move clock contaminate the verifier's boards. A skipped horizon censored every firing of back-rank episodes.
- Where: BUGS.md 2026-10-12, several entries; BUGS.md:387.
- Status: LESSON, with fixes in code.
- Kaveh: "Why are we only looking at the final position?"

B7. Event definitions and censoring.
- What it does: a time forfeit is censored, not an event, and is handled with survival losses. Unfinished games count as draws and are printed apart.
- Where: conversion_event_definition.md; odds_measure.py; WATCH.md.
- Status: CODE and RULE.

B8. Provenance of each segment of the data.
- What it does: plies 0-7 of the Stockfish pool are human moves, so readouts use min_ply=8. Games with engineered imbalances are excluded from lean tables.
- Where: sf_pool_starts_at_ply8.md; commit 07fb2c6e (fake +-0.6 leans).
- Status: LESSON.

B9. Measure the distribution the model serves; no inferred points.
- Where: wait_one_checkpoint.md; PROMPTS.md section 5.
- Status: LESSON.
- Incident: hand-built positions "manufacture defects". On 5,903 real positions the head was better calibrated than the incumbent.

B10. Read the data composition at launch, and make it a gate rather than a log line.
- What it does: an unordered drain over a mixed queue biases the mix. "Is this a log line or a gate?"
- Where: verify_the_diet_at_launch.md; PROMPTS.md section 7.
- Status: LESSON. The trainer alarms below 5% sf.
- Incident: "sf 0" was printed at launch and the sharp head was frozen for 1000 steps.

B11. Confound control by stratification, partial correlation and the obvious covariates.
- What it does: "Controls decide." A raw effect needs its control before it is a claim.
- Where: TESTING.md section 1; your_instrument_is_not_your_objective.md rule 2.
- Status: RULE.
- Incidents (JOURNAL.md):
  - Line 2161: the sharpness ruler was distance-confounded (rho +0.387).
  - Line 6487: "mate pattern clusters" were piece-count shells.
  - Line 6662: the veto gate was support-confounded.

B12. Parity, mirror and side-to-move controls.
- What it does: compare odd against even lags; run the null-move control. A mirrored position must give the mirrored answer. Never flip the side to move by hand.
- Where: health_gate_thresholds_dont_transfer.md (/Users/kav/code/remote/github/catspace/catspace/research/tools/diag_concept_dynamics.py); BUGS.md class 3; frame_profile.py mirror check; no_side_to_move_flip.md.
- Status: CODE and LESSON.
- Incident: a 1-ply lift was 99.6% whose turn it was.

B13. A prior from one population applied to another.
- Where: opponent_base_rate_and_mu_zero.md.
- Status: LESSON.
- Incident: a "+0.038 individual signal" was an artifact and was retracted.

B14. A firm label.
- What it does: a label counts only if a second asking of the oracle repeats it and it lies a margin inside the class edge. The margin was written before CONFIRM was read.
- Where: ANALYST_PLAN.md:14051.
- Status: CODE (plan 79.0x measure).

============================================================
(C) CONTROLS ON A WHOLE RUN OR LOOP
============================================================

C1. The idea loop: a gate and a ledger.
- What it does:
  - Four controls per round: NOTHING FIRES, RESULTS FALL, UNSOUND (red; cannot be gated continue), WALL TIME.
  - Each round is paired by position against the frozen plain baseline AND against the previous kept round.
  - Decisions are continue, rollback (appended retire lines) or swap.
  - The decision is Kaveh's.
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/loop/ (gate.py, basis.py, ledger.py); /Users/kav/code/remote/github/catspace/docs/LOOP.md; tests/test_analyst_loop.py.
- Status: CODE (retired October).

C2. Gate meta-rules, from an independent review.
- What it does:
  - A decision is final; gating again is refused (it "used to overwrite").
  - A gated round cannot be re-run to promote unreviewed ideas.
  - Stage keys hold the previous stage's OUTPUT and the source digest.
  - A round reads the basis as of the chain head it started from.
  - A red round's gate retires unsound ideas whatever round promoted them.
- Where: BUGS.md:252-296; loop/gate.py.
- Status: CODE.

C3. The trace-identity guard, with hidden internals and a negative control.
- What it does: traces, read sets, leaf verdicts and word lists must be identical against a parent snapshot at a count budget. One deliberately wrong build per stage shows that the guard fires. PYTHONHASHSEED is pinned because 2 of 99 traces depend on hash order.
- Where: /Users/kav/code/remote/github/catspace/scripts/trace_identity.py; AGENT_BRIEF.md section 2.
- Status: CODE.
- Incident: "a wrong leaf moved nothing before (two wrong leaf builds proved it)".

C4. An independent reference oracle and differential tests.
- What it does:
  - A writer who never saw the builder's code writes the published pseudocode as a test.
  - Results are compared against brute force, and the papers' worked examples are asserted.
  - Only the claim the paper makes is tested.
  - Disagreements are printed (`DISAGREE`) and "nothing is changed to make one agree".
- Where:
  - /Users/kav/code/remote/github/catspace/rust/engine/tactics/tests/pn_reference.rs, bstar_reference.rs, ab_reference.rs, race_reference.rs, and the *_gate_* tests
  - /Users/kav/code/remote/github/catspace/rust/engine/decision/tests/proof_number_79_109.rs
  - autonomy_2026_12_08_literature_gaps.md
- Status: CODE.

C5. Old hand rules become test oracles, and agreement is measured.
- Where: regression.py (PyRegressor is the test oracle of the native core); tests/oracles/regress_tables.py; where_we_are_2026_10_25.md.
- Status: CODE.
- Measured: 100% agreement on 508,705 and 327,579 questions; the fix filter 99.84%.

C6. Certified fast copies, checked online, with demotion.
- What it does: the search re-checks cheap readers on a priced share of positions (ONLINE_SHARE = 0.02). A disagreement DEMOTES the reader for the process, and answers then come from the oracle. "A fast answer with no fresh certificate fails the tests."
- Where: /Users/kav/code/remote/github/catspace/catspace/incubator/analyst/discovery/certify.py:16, 52, 484, 493; test_plan77_1d.py:49; SYSTEM_SPEC.md:1143.
- Status: CODE.

C7. Carried equals fresh.
- What it does: incremental results must equal a recomputation. A carry that does not equal asking afresh stays off.
- Where: SPEC_LEDGER rows 1 and 89; WATCH.md; /Users/kav/code/remote/github/catspace/tests/test_analyst_incremental.py:17.
- Status: CODE.

C8. Health gates.
- What it does: effective rank with a bootstrap; identity-R2 alarm at 0.5; drift of rare against common regimes; gates that PAUSE on coverage drift, rank collapse or NaN. A threshold "belongs to the geometry it was calibrated on"; judge the trajectory. An over-capacity vocabulary is an exception.
- Where: check_representational_collapse.md; temporal_coherence_health_gate.md; capacity_forensics.py; commit 94f377e1.
- Status: CODE (training era).
- Incident: identity-R2 fell from +0.92 to -0.78 while task metrics rose.

C9. Check that the substrate is alive before crediting or blaming an arm.
- What it does: check the leaf value's spread, the gradient reaching the parameter, and identity-R2 before judging the operator.
- Where: PROMPTS.md section 9; temporal_coherence_health_gate.md.
- Status: LESSON.
- Incident: verdicts measured on a collapsed field were retracted (DECISIONS.md section 3, deleted file, at commit 360e6609; commit 0e07bcbb).

C10. Dead or mutating instruments.
- What it does:
  - `assert ... or True` checked nothing.
  - A gate must not change what it measures: U19b took a real optimizer step, a 3.5x contamination.
  - An invariant must hold in every mode, fresh and resumed; a fresh-only invariant made a real bug look like a "flaky test".
  - A gate's firing rate is printed: one "always on" gate fired on 27 of 27 candidates.
- Where: dead_asserts_and_silent_gates.md; PROMPTS.md section 6; resume_semantics_are_state.md; BUGS.md:94.
- Status: LESSON.

C11. A deterministic judge, and a measured noise floor.
- What it does: a fresh engine game per analysis, cached grades, the Cached source, one thread with ucinewgame. `grade_twice` measures the clock's noise on the same snapshot. Stockfish spread is 0.3-0.4 at d22, so report rankings, not hundredths.
- Where: BUGS.md 2026-10-12 (regrade.py); judges.Cached; exam.py grade_twice; JOURNAL.md:6710; no_side_to_move_flip.md.
- Status: CODE.
- Incident: the same move was graded 15 cp and 294 cp in two runs.

C12. Replication and machine-independent counts.
- What it does: at least 2 seeds per arm, or the comparison is stated as confounded. Close single-seed results are "indistinguishable at one seed". One or two puzzles of 100 under a wall clock is not a finding; compare by positions opened.
- Where: seed_variance_dwarfs_pair_ci.md; directional_not_verdicts.md; AGENTS.md rule 10; SYSTEM_SPEC.md:1469 (d).
- Status: RULE.
- Incident: identical recipes gave +0.124 and +0.239 with non-overlapping confidence intervals.

C13. Anytime-valid sequential tests and a pre-set n.
- What it does: a sign-test e-process; SPRT and non-inferiority SPRT; n pre-registered; an early stop once opening pairs are settled.
- Where: /Users/kav/code/remote/github/catspace/catspace/research/tools/stats_eval/abtest.py (EValueTest); MILESTONES.md:89-125; tiebreak_measure.py:240 settled().
- Status: CODE.

C14. Name the regime; use a deterministic defender.
- What it does: measure the self-scaling curve first; report ladders (200/800/1600), not points; pair every play number against a deterministic tablebase-optimal defender; re-derive cached conclusions after the system improves.
- Where: find_your_regime_before_you_ab.md; committor_planner.md:338; toy_incumbent_and_both_levers.md.
- Status: RULE and LESSON.
- Incident: every null before 2026-07-14 had two stacked causes, off-distribution data and a 200-node regime.

C15. The acceptance condition is written before CONFIRM is read; a smoke run must test the claim.
- What it does:
  - "THE PLAY CONDITION (fixed here, before any score was read)".
  - Cuts are taken before agreement is read.
  - margin.json and best.json are written first.
  - The yardstick is fixed before the loop and never fitted on.
  - A hard publication gate.
- Where:
  - symbols_own_measure.py; symbols_sample_measure.py
  - ANALYST_PLAN.md:14051 and 14189
  - sleep_loop.py
  - TRAINING_STANDARDS item 14
  - PUBLICATION_VETO_NOTE.md
- Status: CODE and RULE.
- Incident: the veto gate's measuring script was written 5 hours into the run; AUC 0.37 had been visible at any checkpoint.

C16. Sweeps must reach the final phase; wait one checkpoint.
- Where: sweeps_must_reach_the_final_phase.md; wait_one_checkpoint.md.
- Status: LESSON.
- Incidents: a 120-step sweep's best weight collapsed by step 8000. Three claims were withdrawn in one day.

C17. Judge the whole; examine a piece by taking it out; change one door at a time.
- What it does: kinds carry a standing of USED, REFERENCE, REJECTED or CANDIDATE, with a reason and the evidence. Named assemblies are compared, ONE DOOR CHANGED AT A TIME against a named base. Every kept kind has a held test. KINDS.md is generated from code and a check fails on drift.
- Where: SYSTEM_SPEC.md:718 and 1475; /Users/kav/code/remote/github/catspace/docs/KINDS.md; judge_the_whole_2026_11_19.md.
- Status: CODE and RULE.
- Incident: plans 78.67 to 79.04 scored each piece alone as a tie-break, found each weak, and left them off.

C18. The bench.
- What it does: a fixed set searched whole once, with every line saved. Priorities are scored offline by positions opened. An estimator is wired into the engine only after it wins there. Invented numbers are allowed on the bench only.
- Where: SYSTEM_SPEC.md:1469; /Users/kav/code/remote/github/catspace/rust/engine/tactics/tests/bench_79_101.rs.
- Status: CODE (41 of 100 positions scored).

C19. Controls inside the sleep loop.
- What it does: the computed gain is checked against the observed gain; a share of trials goes to the action tried longest ago; an action that cannot change the record has gain zero; the wake match keeps a new store "unless it is clearly worse".
- Where: sleep_loop.py; test_plan78_66_sleep.py.
- Status: CODE.

C20. Behaviour sanity batteries and monotonicity.
- What it does: obvious-solution cases across modes; resist, save-draw and convert suites; "searched worse than unsearched cannot be right"; detectors validated on expert wins.
- Where: commits c7af3b13, 6be6f38c, b2bc941e; stage_checkers.py.
- Status: CODE (July and August).
- Incident: one battery caught a tablebase-root bug that silently drew games.

C21. Behaviour regressions are invisible to score arenas.
- Where: commit 302dcf27 (the knight-shuffle post-mortem).
- Status: LESSON.

C22. Instruments steer; play promotes.
- What it does: validate an instrument against the objective once; prefer instruments whose units are decisions; when an instrument and the objective disagree, the disagreement is the finding.
- Where: your_instrument_is_not_your_objective.md; heads_vs_search_dissociation.md; commit f062cd5b; PROBING.md:43; IDEAS.md:147 (LeaPR: a better fit did not give better moves).
- Status: RULE and LESSON.
- Incidents: gen5's heads were better on every metric while it played 25% against 62%. A head used as root prior was crushed 2.5/24, because rank-1 quality is not top-K recall.

C23. Exploitation claims only from realized game outcomes.
- What it does: search values under an opponent model are structurally inflated (PrOM Thm 3).
- Where: TESTING.md section 1.
- Status: RULE.

C24. Prequential surprise and credit against the parent rule.
- What it does: the forecast is made before the reveal. A rule's credit is the bits it saved against the root and its parent, not the change from batch to batch. A game's result counts once. A young rule is blended in by n/(n+20).
- Where: /Users/kav/code/remote/github/catspace/docs/WATCH.md
- Status: CODE (October).

C25. Run hygiene.
- What it does:
  - A smoke run must not write to shared state (`--dry`; the run refuses to overwrite).
  - The gate takes a lock and refuses a second gate; test files run one at a time.
  - A monitor once matched its own shell, so its stall check could never fire.
  - Append-mode logs hold several runs; split them before reading.
- Where: BUGS.md 2026-10-12; /Users/kav/code/remote/github/catspace/scripts/gate.py; tests/test_gate_script.py:19; gate_longer_than_its_parts_2026_10_22.md; follow_the_code_paths.md.
- Status: CODE and LESSON.

============================================================
(D) REPORTING AND VERDICTS
============================================================

D1. Every number has a provenance.
- What it does: a number appears in a doc or commit only if a script printed it; figures come from repo scripts.
- Where: journal_numbers_must_be_verdicts.md; AGENTS.md rule 10; SYSTEM_SPEC.md section 15.
- Status: RULE.
- Incident: "+0.86" never existed; the real value was +0.21.

D2. Directions, not verdicts.
- What it does: OBS lines; "one run, directional"; never promoted to fact without a replicate or a gross gap.
- Where: directional_not_verdicts.md.
- Status: RULE.

D3. Grade claims, retract loudly, define identifications.
- What it does: claims are graded proven, provable or plausible. A retraction is as loud as the claim. "X is a Y" states Y's criteria and checks each. Confirm "X reproduces method Y" before rebuilding.
- Where: rigor_over_flattery.md; define_identifications.md; each_side_own_goals_race_2026_12_09.md.
- Status: RULE.
- Incidents: negamax was built on an unconfirmed label. The "mistake #13" retraction had to be retracted again (verify_bugs_against_artifacts.md).

D4. Every negative is bug-checked before it is reported.
- What it does: the result is checked against the ten-class checklist. "A negative result is a result, never rescued by relaxing a criterion." Nothing is called "fundamental" before the loss and the data are ruled out.
- Where: /Users/kav/code/remote/github/catspace/docs/BUGS.md:1-38; AGENT_BRIEF.md section 5; test_losses_diagnose_before_concluding.md.
- Status: RULE.
- Incident: a ties bug was read as a "wall"; fixing it took accuracy from 64% to 84%.

D5. A cut is a GAP, not a refutation; what was not checked is counted apart.
- What it does: a budget hit means UNKNOWN, and unknown takes the safe side. Every line carries the reason it ended. "never as holding". "0 decisions asked, not 'no ties'". A negative is split into stopped short, tied and below.
- Where: principled_not_numbered_limits.md; AGENT_BRIEF.md section 3; SYSTEM_SPEC.md section 15; forcing_soundness_measure.py; diagnose.py; BUGS.md:127.
- Status: CODE and RULE.

D6. The funnel and every rejection are reported.
- What it does: "nothing is hidden when a stage empties".
- Where: sleep.py:16; ANALYST_PLAN.md:4471.
- Status: CODE.

D7. Report lemmas found with their ablations, not win rates; every strength with its cost; units on every number.
- Where: report_lemmas_not_win_rates.md; lock_cost_narrowness_2026_11_24.md; answer_from_key_no_hand_rules_2026_12_05.md.
- Status: RULE.

D8. Diagnostic categories.
- What it does:
  - The use/generation split: did a rule exist that went unused, or was there no rule?
  - Every switch left off is sorted into an untraced regression, a naming gap or an engineering cost.
- Where: usage_split.py; off_is_not_built_2026_10_21.md (learning 4).
- Status: CODE and RULE.

D9. Status registries that machines check.
- What it does: SPEC_LEDGER: "A row is IN only when the playing engine does it by default and a named test would fail if it stopped." KINDS.md drift check; approaches registry drift check.
- Where: /Users/kav/code/remote/github/catspace/docs/SPEC_LEDGER.md:14; /Users/kav/code/remote/github/catspace/scripts/check_approaches.py
- Status: CODE and RULE.

D10. Settled findings are recorded both ways.
- What it does: DECISIONS.md section 4 listed "Established findings — do NOT re-litigate", beside the rule that rejections are conditional.
- Where: git show 360e6609:DECISIONS.md.
- Status: RULE (old, deleted).

D11. Look up the literature before claiming novelty.
- What it does: name the standard method and every departure.
- Where: gate_and_ledger_2026_12_14.md; stay_close_to_literature_2026_12_06.md; match_literature_exactly_2026_12_08.md.
- Status: RULE.
- Incident: the "building past" the papers claim was wrong.

D12. Say honestly what was given and what was learned.
- What it does: GIVEN items are marked; DEBT labels; the CHESS FACT recount must not rise; scans check that no game word appears in layer crates. "The 78.58 order was fitted from games of a count-one player, so it is not assumption-free."
- Where: SYSTEM_SPEC.md:170; AGENT_BRIEF.md section 3; no_assumed_worth_2026_11_15.md.
- Status: CODE and RULE.

============================================================
(E) REVERTING, REGRESSION AND LONG-RUN WATCHING
============================================================

E1. Rejections are conditional.
- What it does: a rejection is recorded as "REJECTED UNDER <field>", the mechanism stays behind a flag, and the shelf is re-tested after promotions.
- Where: conditional_rejections_retest.md.
- Status: RULE.
- Incident: field-z was shelved at 3.2k games and reversed at 60k (z_conditioned_field_two_evaluators.md).

E2. Off is not built.
- What it does: a sound addition that regresses gets a diagnosis round and is then switched on. A plan's stop condition must never say "leave it off". "Worse until the learned part is in" is accepted only after the cause is traced.
- Where: off_is_not_built_2026_10_21.md.
- Status: RULE.
- Incident: broken three times on 2026-12-05/06. The line weight raised a set from 38 to 82 of 100 and still sat off.

E3. Revert sets, a rolling measure, and immutable snapshots.
- What it does: each sleep's additions form one set that can be taken back. The rolling measure is centipawns lost. Sleep is the only door of change, and the old snapshot stays as the parent.
- Where: SYSTEM_SPEC.md:814; /Users/kav/code/remote/github/catspace/rust/engine/memory/src/lib.rs:27; game_store.py.
- Status: CODE for snapshots. RULE for the rolling measure, which is NOT built (ledger row 32).

E4. The order of guards against breaking earlier learning.
- What it does: count surprises created first; proved lemmas cannot be broken; fitted items are rechecked only where the dependency memory reaches; reverting is the last resort.
- Where: SYSTEM_SPEC.md:820.
- Status: RULE.

E5. Bisect, don't sweep; evaluate once at the end; diagnose by trace and profile.
- Where: bisect_not_sweep_2026_10_21.md; evaluate_at_the_end_2026_10_22.md; plan66_67_built_2026_10_22.md; no_big_tests_position_by_position_2026_12_07.md.
- Status: RULE.

E6. One fixed measure of the whole engine in every READ, refactors included.
- What it does: "a measure only; nothing is tuned on it".
- Where: SYSTEM_SPEC.md:1096; SPEC_LEDGER row 48 (lean or full check; the full suite on the LAST commit).
- Status: RULE.

E7. Budgets serve the machinery.
- What it does: never raise a budget to make a timed test green; diagnose which kind of failure it is first.
- Where: budgets_serve_the_machinery_2026_10_23.md.
- Status: RULE.

E8. A flywheel turns only on a correct algorithm.
- What it does: check that the policy improved before another turn. A plateau across orthogonal levers means an algorithmic cap.
- Where: flywheel_needs_right_algo.md.
- Status: LESSON.

E9. Watch long runs.
- What it does: check at 1 minute, then every 5; watchdogs on output growth, disk, process death and a heartbeat; python -u; workers expire after 12 h; always run the latest code.
- Where: check_long_runs_early_and_often.md; workers_must_expire_2026_12_04.md; always_run_latest.md.
- Status: RULE.

============================================================
(F) PROCESS BETWEEN THE PERSON AND THE AGENT
============================================================

F1. Discuss before building.
- What it does: questions are not go signals; correct him rather than just executing. Design choices go to Kaveh, with defaults OFF until he answers.
- Where: discuss_before_building.md; questions_are_not_go_signals.md; correct_me_dont_just_execute.md.
- Status: RULE.

F2. The spec and the ledger come first.
- What it does: a plan names the ledger rows it moves and is never chosen from the last run's numbers alone. Decisions are written into the spec the same turn, with a once-over of the spec after every edit.
- Where: spec_ledger_2026_11_20.md; spec_holds_every_decision.md.
- Status: RULE.
- Incident: plans 79.11 to 79.16 looped on run numbers while decided rows stayed unbuilt.

F3. Build to the spec.
- What it does: interface first; a spec-check block in every report; "choices not in the spec" listed; departures are never merged quietly; one owner per concept; one builder at a time on the core; a plan is written whole and not amended part by part; second copies are grepped for before a merge.
- Where: AGENT_BRIEF.md section 0; AGENTS.md rule 12; one_design_no_patchy_builds_2026_12_04.md.
- Status: RULE, with check_analysis_one_design.py as CODE.

F4. Builders test only their piece.
- What it does: the main agent measures whether a piece helps, after assembly, and runs game tests only when Kaveh asks.
- Where: builders_test_piece_only_2026_12_04.md; AGENT_BRIEF.md section 2.
- Status: RULE.

F5. Human gates on losses, and a review before every long run.
- What it does: a change to a loss is a human gate. Before every long run: trace the code paths, state invariants and test them on synthetic tensors, review loss interactions, and run the smoke last.
- Where: test_losses_diagnose_before_concluding.md (5); review_before_uncertain_runs.md; loss_interaction_review.md.
- Status: RULE.

F6. Short run first, then commit; read the printed reasoning against the board.
- What it does: for a reasoning mechanism, show a trace on 2-3 positions first. Read at least 5 positions against the board; the judgement is written in words, never as a number in the engine.
- Where: short-runs-before-big-runs.md; llm_is_the_judge_2026_11_16.md; SYSTEM_SPEC.md:856.
- Status: RULE.
- Incident: the agent claimed a forced mate that was not there.

F7. Ideas go on a list and through the bench.
- What it does: an idea is not a plan.
- Where: ideas_list_and_bench_2026_12_06.md.
- Status: RULE.

F8. Autonomy: stay general or stop.
- What it does: bug-search your own diff every step; pre-approved generic changes still need a before/after measure; autonomy windows are bounded.
- Where: autonomy_general_or_stop.md; generic_planner_changes_preapproved.md.
- Status: RULE.

F9. Independent reviewers and adversarial verifiers.
- What it does:
  - A fresh reviewer agent found what four self-reviews missed.
  - The loop reviews found 13 and then 10 more findings.
  - MATH_AUDIT asked "does the code execute the math we claim?" and sent every finding to a verifier "instructed to refute it".
- Where: static_scene_probe_controls.md; BUGS.md:252 and 285; git show 360e6609:MATH_AUDIT.md.
- Status: LESSON.
- Incident: the mate-depth discount did not exist.

F10. No agent judges its own output; the gate is a script.
- What it does: a language model as judge is the weakest guard.
- Where: IDEAS.md:111 and 127; gate_and_ledger_2026_12_14.md.
- Status: RULE, proposed.

F11. No hand rules standing in for the mechanism.
- What it does: answer from the key; one general rule; numbered limits are exposed in one file; principled limits; check whether a "choice the spec does not say" is a rule standing in for the key.
- Where: answer_from_key_no_hand_rules_2026_12_05.md; one_general_rule_not_tiny_logic_2026_12_10.md; numbered_limits_exposed_2026_12_04.md.
- Status: RULE.
- Incident: special cases were added under autonomy to reach the puzzle numbers.

F12. Search history and import before inventing.
- Where: search_history_before_building.md; import_dont_reinvent.md.
- Status: RULE.

============================================================
(G) RECORDED FAILURES WHERE WE FOOLED OURSELVES, AND WHAT CAUGHT THEM
============================================================

1. Eight lemmas were clean on development and all eight failed held-out (you have this). The held-out games caught it.
2. "+0.86 train Spearman" was asserted in prose; the real value was +0.21. A retraction caught it (D1).
3. A split by list leaked 54 of 67 expert games (52% against 32%). The too-good number caught it (B3).
4. A foresight AUC of 0.914 came from a position split; it was 0.880 when split by game (mvp_player_architecture_2026_09_23.md; commit eb51dbf2).
5. Three claims in one day came from single points or synthetic inputs. The next checkpoint and real positions caught them (B9, C16).
6. Seed spread was 2x with non-overlapping confidence intervals. A second seed caught it (C12).
7. A ties bug in the loss was read as a "fundamental wall". Diagnosing the loss caught it (D4).
8. The sharpness benchmark was distance-confounded. A partial correlation caught it (B11).
9. "Field-guided MCTS mates" was pure search. A value-liveness check and a constant-leaf control caught it (A13, C9).
10. Mate "clusters" were piece-count shells. Stratification caught it (B11).
11. Verdicts from the collapsed field were later overturned on a healthy field (C9, E1).
12. The veto gate's acceptance script was written after launch. TRAINING_STANDARDS 14 (C15).
13. A 1-ply lift was turn parity. The null-move control caught it (B12).
14. Three "healthy" gauges were dead: `or True`, 0.000, and a constant model winning (C10, A14).
15. A short sweep picked a weight that collapsed later (C16).
16. A frozen head trained on "sf 0" for 1000 steps. Reading the launch line caught it (B10).
17. Heads got better while play got worse. An arena dissociation caught it (C22).
18. Frame-store key leaks went unseen by unit tests. Verify mode caught them (A9).
19. A schema fact was served unsoundly and caused a wrong decision. A random sample caught it (A9).
20. A false bug report came from reading CLI defaults. Run artifacts caught it (D3).
21. The wrong module and an untrained codebook were measured. Instrumenting the code path caught it (follow_the_code_paths.md).
22. Builder speed fixes turned a guess into a bound. Verification on the last commit caught it (A23).
23. Sound switches were merged OFF three times. Kaveh's question caught it (E2).
24. Pieces were judged alone and left off. Kaveh's look at a puzzle caught it (C17).
25. Six plans looped on the last run's numbers. The spec ledger caught it (F2).
26. A gameable measure "certified" every stuck board. The closed loop against a defender caught it (A11).
27. Stale memo verdicts came from another base. A mismatch on re-check caught it (A10).
28. A check exemption was credited with a fix it did not make. Removing it and re-running caught it (BUGS.md class 6).
29. An "always on" gate added nothing (27 of 27). Printing the firing rate caught it (C10).
30. The same move was graded 15 cp and 294 cp. Regrading caught it (C11).
31. A smoke run wrote frames into the shared track. Reading round 0 caught it (C25).
32. Surprise boards had already been decided by the fifty-move clock. The holes' statistics caught it (B6).
33. A fixed threshold rose with the base failure rate. challenger.py (A12).
34. Probe gains were inflated by a static scene. A fresh reviewer caught it (A14, F9).
35. MCTS had no mate-depth discount despite the docstring. MATH_AUDIT's adversarial verifier caught it (F9).
36. A head used as root prior was crushed 2.5/24 because rank-1 is not recall. The arena caught it (C22).
37. The knight shuffle went unseen by symmetric arenas. A game post-mortem caught it (C21).
38. lemma_gen's "PROVED" meant the guard's purity, not the rule's accuracy, and rules restated the frames ("accuracy 80% to 99.7%" was misread). The loop review caught it (LOOP.md; BUGS.md:244).
39. A "+0.038 individual signal" was an artifact of a learned mu. Pinning mu to 0 caught it (B13).
40. Concept-net attribution was gamed by diffusion, a constant token, the board token and sparsity. Successive constraints caught it (concept_bank_loop_2026_09_20.md: "A constraint covers the paths it names; the network takes the one it does not").
41. A Kf8/Kd8 one-token result was a lucky point; over 1,408 pairs the tokens ranked at chance (invariant_tokens_tablebase_2026_09_19.md).
42. A reuse resume bug was hidden as a flaky test (C10).
43. A two-hour gate hid an unbounded budget. Running files one at a time caught it (C25).
44. The "two readings" test had a near-null reference arm, so it is not yet a test (SYSTEM_SPEC.md:256).
45. The criterion for mining techniques was itself wrong: "monotone along the table's moves" fails because the table takes shortcuts (where_we_are_2026_10_25.md).
46. A novelty claim was overturned by a same-day literature check (D11).

============================================================
MOST IMPORTANT ITEMS YOUR LIST LACKS, MOST IMPORTANT FIRST
============================================================

1. A standing that is computed, decides what the candidate may be used for, and expires; and placement-limited harm, meaning learned things only order and decisions must be identical without them (A1, A2).
2. An answer firewall enforced by source scans and dependency-manifest tests: nothing fitted can read labels or answers, and the teacher is training-only in the type (B1).
3. Credit by removal and replacement by a constant, with a liveness check that the candidate is actually read before any credit (A13, C9).
4. Gain measured over the strongest cheap baseline and checked for restatement of existing facts or a simpler variable, with the degenerate baseline printed beside every number (A14).
5. Gameability: acceptance requires a closed loop against an adversary or defender, not certification on boards the candidate can game (A11, A12).
6. Read-set and dependency completeness, and memo keys that cover everything a verdict was made against (A9, A10).
7. The acceptance condition written to file before the confirm set is read, and smoke runs that exercise the claim (C15).
8. A budget cut is a GAP, never a refutation; unchecked and trivial cases are counted apart; ties count only alone on top; the funnel is printed (D5, A15, D6).
9. Meta-rules for the gate itself: decisions are final, gating again is refused, an append-only hash-chained basis with retire lines, a red control blocks "continue", stage keys hold output and source digests. The loop/ code is a working precedent (C1, C2).
10. Ledger semantics for refusal: REJECTED UNDER <field version>, with the diagnosis and a re-test trigger, and "off is not built", so a sound candidate is never parked without a traced cause (E1, E2, C17).
11. A deterministic judge with a measured noise floor (grade twice, fresh oracle state, cached answers) and machine-independent counts (C11, C12).
12. Instruments steer, play promotes: validate the instrument against the objective, control the obvious covariates, state the regime (C22, B11, C14).
13. Coverage, support and selection-bias checks on where candidates come from (B5, B6).
14. Calibration and stability under one more step of reading before any estimate enters a choice (A20).
