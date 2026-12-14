# Agent reports behind the gate (2026-12-13 and 2026-12-14), kept whole

These are the final reports of the look-up agents of the session of 2026-12-13 and 2026-12-14, copied as they were handed back (Kaveh 2026-12-14: "You're summarizing the literature which is very valuable work and we should not lose this"; and the same day: "i worry about the compaction, that some details might have been lost"). They are model output from reading the sources named in them, not checked line by line; `docs/IDEAS.md`, "The gate and the ledger", is the summary that was checked. Numbers here are the sources' own, quoted by the agents; none was printed by a program of ours. Each report starts at a line of `##########` with its time.

########## [2026-12-13T00:45:05.007Z]
  Rule (2) is done on `exp/proof-read-set`: the read set is now places only, `stands_at` compares the occupancy of those places, and Touch is gone. The replay judge prints 0 failures. But the new rule is not finer everywhere: on the made fixture it lets fewer siblings stand than Touch did (41 against 95).
  
  **Commits** (no trailers, not pushed, main untouched, `Cargo.lock` unchanged, nothing staged under target/data/artifacts):
  - `85a0a906`: the two rules side by side for the one measurement, plus the fixture's generator `decision/examples/quiet_mates_make.rs`.
  - `87aac376`: one owner (Touch taken out), the tests worked again by hand, the docs appended.
  
  **The rule as built** (`rust/engine/tactics/src/proof_read.rs`):
  - `ReadSet { places, whole }`, and `stands_at(&Occ, &Occ)` checks that every place in the set holds the same owner and kind, or nothing (the published method's RZ-1).
  - **What bears on a place p:** p, each line through p up to and including the first occupied place, and the off-line places from which the rules (`bearing_from` / `reach_from`) say any unit could bear on or step to p.
  - **A step:** its two places, the places between, every place it changes, and what bears on the mover's royal unit after it.
  - **The replies:** for each legal reply, its places and what bears on the royal unit after it. Units with a reply, units with no step, and the royal unit are read by their steps. Every refused step is read through what refuses it. Where a frozen unit is refused by a bearing onto the royal unit itself, the rule also reads the places from which a unit could step onto that line.
  - **Conservative set:** at each position read, the rules are asked again and compared with the tree's start. Where they answer differently, every place is taken and the position is counted. It printed 0 on all three files.
  
  **OBS, old rule against new, same positions** (`--moved 2`):
  ```
  OBS 79.123 (3) ends_in_one_79_82: first rule (Touch): one unit put on another place beside a proven position (the same side to move): compared 69622 | missing the read set 709 | the proof replayed stands 709 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 146 | proven 146 | NOT PROVEN 0 | 19.1 s for both
  OBS 79.123 (3) ends_in_one_79_82: zone (places): one unit put on another place beside a proven position (the same side to move): compared 69622 | missing the read set 6670 | the proof replayed stands 6670 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 946 | proven 946 | NOT PROVEN 0 | 19.1 s for both
  OBS 79.123 (3) ends_in_two_79_83: read set size in places (proven positions reached by a reply, not whole): first rule mean 23.7 median 23 most 39 | zone mean 48.4 median 49 most 61 | of a board of 64 places | whole (a refusal not explained) 0
  OBS 79.123 (3) ends_in_two_79_83: first rule (Touch): siblings 48 | missing the read set (proven with no reading) 0 | ... | DOES NOT STAND 0 | ... (the saving) 0 of 48
  OBS 79.123 (3) ends_in_two_79_83: zone (places): siblings 48 | missing the read set (proven with no reading) 0 | ... | DOES NOT STAND 0 | ... (the saving) 0 of 48
  OBS 79.123 (3) ends_in_two_79_83: first rule (Touch): one unit put on another place beside a proven position (the same side to move): compared 127556 | missing the read set 1284 | the proof replayed stands 1284 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 289 | proven 289 | NOT PROVEN 0 | 70.2 s for both
  OBS 79.123 (3) ends_in_two_79_83: zone (places): one unit put on another place beside a proven position (the same side to move): compared 127556 | missing the read set 5784 | the proof replayed stands 5784 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 1035 | proven 1035 | NOT PROVEN 0 | 70.2 s for both
  OBS 79.123 (3) quiet_mates_79_123: read set size in places (proven positions reached by a reply, not whole): first rule mean 14.2 median 14 most 24 | zone mean 54.2 median 54 most 64 | of a board of 64 places | whole (a refusal not explained) 0
  OBS 79.123 (3) quiet_mates_79_123: first rule (Touch): siblings 909 | missing the read set (proven with no reading) 95 | of those proven by the tree 95 | proven by a fresh search 95 | NOT PROVEN 0 | the proof replayed stands 95 | DOES NOT STAND 0 | not read by the replay 0 | positions opened in the tree under them (the saving) 95 of 909
  OBS 79.123 (3) quiet_mates_79_123: zone (places): siblings 909 | missing the read set (proven with no reading) 41 | of those proven by the tree 41 | proven by a fresh search 41 | NOT PROVEN 0 | the proof replayed stands 41 | DOES NOT STAND 0 | not read by the replay 0 | positions opened in the tree under them (the saving) 41 of 909
  OBS 79.123 (3) quiet_mates_79_123: first rule (Touch): one unit put on another place beside a proven position (the same side to move): compared 64811 | missing the read set 4791 | the proof replayed stands 4791 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 549 | proven 549 | NOT PROVEN 0 | 7.0 s for both
  OBS 79.123 (3) quiet_mates_79_123: zone (places): one unit put on another place beside a proven position (the same side to move): compared 64811 | missing the read set 1037 | the proof replayed stands 1037 | DOES NOT STAND 0 | not read by the replay 0 | searched fresh 145 | proven 145 | NOT PROVEN 0 | 7.0 s for both
  ```
  After Touch was taken out, the same counts print for the zone, and the conservative set was taken 0 times. The ends_in_one lines for size and siblings print zeros, because every proof there is one step.
  
  **The judge** (every relocated position the rule lets stand is replayed, 2 per unit searched fresh):
  ```
  OBS 79.123 (2a) records 73 | siblings 919 | the same on the read set 41 | the proof replayed stands 41 | proven by a fresh search 41 | failed 0 | mean size of the read sets compared 52.4 places
  OBS 79.123 (2b) records 73 | positions with one unit moved compared 96638 | the same on the read set 2254 | the proof replayed stands 2254 | not read by the replay 0 | searched fresh 439 | proven 439 | failed 0
  ```
  The piece's own 4 tests pass with hand-worked counts (39, 31 and 51 places). Both scans pass.
  
  **Which stays:** the zone. It is the published rule of use and is sound by construction. It can serve as a lookup key, and it lets far more relocated positions stand on the two check fixtures (6670 vs 709, 5784 vs 1284). Against it, on the quiet fixture: 41 siblings vs 95, 1037 relocations vs 4791, and wider sets (54.2 vs 14.2 places). The cause is absence: a pattern can't know the kind of a unit that isn't there, so it must read every place any kind could come from. The note says this plainly.
  
  **Failures found and how they were traced:**
  - **104 relocations where the replay said the proof did not stand,** on nine ends_in_one records (2 of them also not proven fresh). I traced them on 41iCz. The black king's escape to h7 is refused by the bishop on the b1–h7 line, which opens when the queen leaves e4. The first zone never read what refused a step of a unit it read by its steps, so c2, d3 and f5 were missing. A white knight put on any of them blocks the bishop and lets the king out.
    - The mend is in the replies rule, not a special case: every refused step is now read through what refuses it. Failures went to 0, and the nine records joined the test.
  - **Fresh searches now run under the puzzle clock.** With the clock off, the first comparison run stalled on one core for minutes and I stopped it. A clock can only make a fresh search fail to prove, never prove more, so the test is not weaker.
  
  **Fixture generator:** `quiet_mates_make.rs` remakes `quiet_mates_79_123.json` byte for byte, and the committed fixture is now its output.
  
  **22266 against 16023 (traced):** it was the arguments, not nondeterminism. That run's command was `--moved 2>&1 | grep`; the shell took `2>&1` as a redirect, so `--moved` had no number. With no number it compared every relocation and asked every miss fresh, giving 22266 and 394; the later runs had `--moved 2` and gave 16023 and 35. I also tested and ruled out the earlier guess about the table of names:
  - 20 decisions after meeting the names in reverse order gave the same output.
  - 100 decisions on all cores gave the same digest 4 times, and the same as one thread.
  
  **Not built:**
  - A pattern that knows which kinds each side has, which would be narrower on open boards.
  - The use in search, the mining of the R lines, disproofs.
  
  **Gap found while building:** neither rule covers a unit added outside the set, which could give the defending side a reply the proof never read. A search adds a unit only by a change of kind. This is stated in the piece's head and the spec.
  
  **Where this departs from your message:**
  - The new rule is coarser than Touch on quiet-end siblings.
  - I did not apply the replies bullet literally. Read literally, every replying unit's own steps would be read, including units whose every step is refused, and then no sibling would ever stand. I kept reading those units through what refuses them. The note says so, so it can be overruled.
  - The spec block got a new part (g), marked PROPOSED (main agent, 2026-12-12; not Kaveh's word). I also appended to its section 16 row and to ledger row 116.
  - The R line keeps format version 2, now meaning the pattern.
  
  **Still running:** nothing. The worktree's `rust/engine/target` (2.9G, ignored by git) was rebuilt and is left in place, since I don't run `rm -rf`; delete it when you're done with the worktree.

########## [2026-12-14T18:56:46.568Z]
  <persisted-output>
  Output too large (53.6KB). Full output saved to: /Users/kav/.claude/projects/-Users-kav/f8b8ac8d-0c97-4113-8826-c39d59eab2ef/tool-results/toolu_01HSmw95c5ufDmX4FHBc2wZT.txt
  
  Preview (first 2KB):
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
  ...
  </persisted-output>

########## [2026-12-14T18:59:43.294Z]
  LITERATURE SURVEY: methods missing from a keep/refuse gate and ledger for proposed facts (search done 2026-12-14)
  
  How each source was checked. [read] means I read the primary paper's page or full text this session. [abs] means I read only the abstract or landing page. [mem] means it comes from memory and was not re-checked. [sec] means it comes from a secondary source. No search query contained any project detail. No files were written and nothing is left running.
  
  Each method is mapped to your items 1 to 10, to "extras" (selection set and sealed set, hashes, planted defects, the shuffled-label loop run, the frozen target), or marked NEW.
  
  === (a) ADAPTIVE DATA ANALYSIS: one validation set queried many times ===
  
  A1. Thresholdout, the reusable holdout. Dwork, Feldman, Hardt, Pitassi, Reingold, Roth. Science 2015, and NeurIPS 2015 "Generalization in adaptive data analysis and holdout reuse". https://arxiv.org/abs/1506.02629 [read]
  - Mechanism:
    - Keep a training split S_t and a holdout S_h. Draw T̂ = T + Lap(2σ) once.
    - For each query φ, if |E_Sh[φ] − E_St[φ]| ≤ T̂ + Lap(4σ), return the training value. The holdout then reveals almost nothing.
    - Otherwise spend one unit of budget B, redraw T̂, and return E_Sh[φ] + Lap(σ). Stop when B runs out.
  - Guarantee: any number m of adaptive queries stays accurate as long as overfitting events stay under B. The required n grows roughly like √B·ln(m)/τ².
  - Guards against: an agent that tunes proposals to the selection set.
  - Status: NEW. Item 5 counts candidates. Thresholdout counts overfitting events instead, so the selection set itself becomes reusable.
  
  A2. The transcript (description-length) bound, from the same paper (Theorems 9 and 17). [read]
  - Mechanism: if everything the analyst learns from the holdout is one of |Y| possible transcripts, the chance of a bad event grows by at most a factor of |Y|. N keep/refuse bits cost at most N bits. Releasing exact gains has no such bound.
  - What it changes: the selection set should hand the proposer and the agent only keep/refuse bits, or coarsely rounded numbers. Diagnostic gains go on a separate split the agent may see.
  - Status: NEW. It governs what the ledger shows the agent.
  
  A3. The Ladder. Blum and Hardt, ICML 2015. https://arxiv.org/abs/1502.04585 [read]
  - Mechanism: release a new best score only if it beats the current best by more than η, rounded to η. The parameter-free version runs a paired test on per-example loss differences against the incumbent (threshold std/√n) and rounds to 1/n.
  - Guarantee: leaderboard error is about (log(kn)/n)^(1/3) for k submissions. The naive leaderboard errs by about √(k/n), and the paper shows a "boosting attack" exploiting it.
  - Follow-ups: Shaky Ladder (Hardt 2017, https://arxiv.org/abs/1706.02733) reaches n^-0.4. LadderBoot (https://arxiv.org/abs/1607.00091) notes attacks on the Ladder.
  - Status: partly item 5. NEW in two ways: comparison against the incumbent, and release of rounded values only.
  
  A4. Guess-and-check. Rogers, Roth, Smith, Srebro, Thakkar, Woodworth, AISTATS 2020. https://proceedings.mlr.press/v108/rogers20a.html [abs]
  - Mechanism: any heuristic proposes a point estimate and an interval on a development split. The holdout only checks whether the estimate lies inside the interval. The guess is released if it does; budget is spent if it does not.
  - Evidence: bounds orders of magnitude tighter than worst-case adaptive-analysis bounds.
  - Status: NEW. An alternative to A1.
  
  A5. Model similarity mitigates test set overuse. Mania, Miller, Schmidt, Hardt, Recht, NeurIPS 2019. https://arxiv.org/abs/1905.12580 [abs]
  - Finding: candidates that agree in their predictions use up the holdout far less than their raw count implies. A similarity-aware bound was 4x tighter.
  - Status: a flaw in item 5. Counting raw candidates over-penalises near-duplicates.
  
  A6. Garden of forking paths, multiverse analysis, blind analysis.
  - Sources: Gelman and Loken 2013/2014; Steegen et al., Perspectives on Psychological Science 2016; Klein and Roodman, Annual Review of Nuclear and Particle Science 2005. [mem]
  - Mechanism: blind analysis freezes the analysis code (student settings, splits, thresholds) before the result is unblinded. Multiverse analysis keeps a candidate only if it passes under every reasonable analysis choice.
  - Status: the frozen target covers the target. Freezing the other analysis choices is NEW.
  
  A7. Pitfalls of AI-scientist systems. Luo, Kasirzadeh, Shah 2025, NeurIPS 2025. https://arxiv.org/abs/2509.08713 [abs]
  - Four failure modes: inappropriate benchmark selection, data leakage, metric misuse, post-hoc selection bias.
  - In both Agent Laboratory and AI Scientist v2, the internal reward could see test-set results and favoured strong test results even when training or validation results were weak.
  - Full trace logs plus code made these failures much easier to detect than the final write-up alone.
  - Status: the sealed set covers part of this. Auditing the agent's whole trace, not just the ledger, is NEW.
  
  === (b) FEATURE SELECTION WITH ERROR CONTROL ===
  
  B1. Conditional permutation, and why permute-and-predict fails with correlated features.
  - Sources: Strobl et al., BMC Bioinformatics 2008 [mem]; Hooker, Mentch, Zhou, Statistics and Computing 2021, https://arxiv.org/abs/1905.03151 [abs].
  - The problem: a marginal shuffle breaks the candidate's correlation with the kept facts. The null being tested is then "independent of everything", not "no information beyond the kept facts". If the shuffled copy is scored by a model that was not retrained, the model also extrapolates off the data.
  - The fix: permute only within strata, meaning positions that agree on the kept facts correlated with the candidate. Alternatively, drop the candidate and refit (LOCO).
  - A 2026 follow-up (https://arxiv.org/abs/2604.11253, [abs]) argues the extrapolation problem also affects SHAP, knockoffs and ALE.
  - Status: a flaw in item 4. Details in part (2).
  
  B2. Model-X knockoffs. Barber and Candès, Annals of Statistics 2015; Candès, Fan, Janson, Lv, JRSSB 2018. https://arxiv.org/abs/1610.02351 [abs; mechanism from mem]
  - Mechanism: build copies X̃ that are exchangeable with X and carry no information about Y given X. Fit on [X, X̃]. Score W_j = |Z_j| − |Z̃_j|. Keep W_j ≥ τ, where τ = min{t : (1 + #{W_j ≤ −t}) / max(1, #{W_j ≥ t}) ≤ q}.
  - Guarantee: finite-sample FDR ≤ q.
  - Caveat: it needs a model of the distribution of X. Facts that are deterministic functions of a board make valid knockoffs hard to build; deep knockoffs (Romano, Sesia, Candès, JASA 2020) or second-order approximations are the usual workarounds.
  - Status: a stronger replacement for item 4. Expensive.
  
  B3. LOCO, CPI, CRT, HRT. [mem]
  - Sources: Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, JASA 2018 (LOCO); Watson and Wright, Machine Learning 2021 (CPI); Candès et al. 2018 (CRT); Tansey et al., JCGS 2022 (HRT); Liu, Katsevich, Janson, Ramdas, Annals of Statistics 2022 (dCRT).
  - Mechanism: compute per-example loss differences between a student with the candidate and one without it (or with a conditional resample), then test them with a paired test.
  - Status: if your gain already means retrain-with versus retrain-without, the LOCO part is covered. NEW: the paired per-game test that yields an exact p-value or e-value, which feeds section (c).
  
  B4. Boruta. Kursa and Rudnicki, Journal of Statistical Software 2010. doi:10.18637/jss.v036.i11 [abs]
  - Mechanism: in each round, add shuffled "shadow" copies of all features. A real feature scores a "hit" only if its importance beats the maximum shadow importance. Over many rounds a binomial test on hits confirms or rejects the feature.
  - Status: like item 4. NEW detail: comparing against the maximum of a pool of shadows acts as a built-in multiplicity correction, and repeating over rounds adds stability. It inherits the marginal-shuffle flaw from B1.
  
  B5. Stability selection. Meinshausen and Bühlmann, JRSSB 2010; complementary pairs version, Shah and Samworth, JRSSB 2013. https://arxiv.org/abs/1105.5578 [abs; bound from mem]
  - Mechanism: rerun the selection on many half-samples (split by game). Keep features selected in at least a fraction π of them.
  - Guarantee: expected false selections ≤ q²/((2π−1)p). Shah and Samworth show the bound holds for complementary pairs with any number of pairs, even one, and without the original exchangeability assumption.
  - Status: NEW. Your gate decides once on one selection set; this requires the keep decision to survive resampling.
  
  B6. Streamwise feature selection with α-investing. Zhou, Foster, Stine, Ungar, JMLR 2006. https://jmlr.org/papers/v7/zhou06a.html [abs]
  - Mechanism: features arrive one at a time and each is tested once. The required error reduction adapts through alpha-wealth.
  - Guarantee: FDR-style control.
  - Evidence: competitive with stepwise regression on small data, better on large data, and scales to millions of features.
  - Status: NEW. It is the textbook version of your loop and a principled replacement for item 5.
  
  B7. OpenFE. Zhang et al., ICML 2023. https://arxiv.org/abs/2211.12507 [abs]
  - Mechanism: "FeatureBoost" scores a candidate's incremental gain by fitting on top of the current model's predictions, with no retraining. Pruning then runs in two stages: successive halving on subsamples, then attribution that accounts for interactions.
  - Evidence: features from OpenFE with a simple model beat 99.3% and 99.6% of teams in two Kaggle competitions.
  - Status: NEW as a cheap pre-screen before the full gain test (item 8). It must not be the keep decision.
  
  B8. Rashomon effect and underspecification. [mem]
  - Sources: Fisher, Rudin, Dominici, JMLR 2019 ("model class reliance"); D'Amour et al., JMLR 2022.
  - Finding: equally good models rely on different features, so a gain measured on one trained student is one draw of a random variable.
  - Status: a flaw shared by items 4 and 7. Fix in H4.
  
  B9. Usable information and conditional probing. [mem]
  - Sources: Xu et al., ICLR 2020 ("V-information"); Hewitt, Ethayarajh, Liang, Manning, EMNLP 2021 ("Conditional probing").
  - Mechanism: gain = H_V(Y | kept) − H_V(Y | kept, candidate), where V is the student family. Comparing the gain under your weak student with the gain under a rich model that reads the same kept facts tells two cases apart: the candidate adds new information, or it only re-expresses existing information so a weak student can use it.
  - Status: NEW. The ledger could record which case each keep is.
  
  B10. MDL probing with online (prequential) code. [abs; mechanism mem]
  - Sources: Voita and Titov, EMNLP 2020, https://arxiv.org/abs/2003.12298; Blier and Ollivier, NeurIPS 2018.
  - Mechanism: train on growing blocks of data and sum the log-loss on each next block. The gain is the drop in total code length.
  - Evidence: more stable than final accuracy, and it charges for facts that only help with lots of data. Standard probe accuracy failed to favour pretrained over random representations; MDL did.
  - Status: NEW as a gain metric.
  
  === (c) SEQUENTIAL AND ONLINE MULTIPLE TESTING ===
  
  C1. α-investing and LORD.
  - Sources: Foster and Stine, JRSSB 2008; Javanmard and Montanari, Annals of Statistics 2018 (LORD/LOND); Ramdas, Yang, Wainwright, Jordan, NeurIPS 2017, https://arxiv.org/abs/1710.00499 [abs]. Mechanisms [mem].
  - α-investing mechanism: start with wealth W0. Test j at level α_j with α_j/(1−α_j) ≤ W. A rejection earns a payout ω ≤ α. A non-rejection costs α_j/(1−α_j). This controls the marginal FDR.
  - The NeurIPS 2017 paper adds LORD++ and a decaying-memory FDR, which fixes two problems of long streams:
    - "piggybacking": early discoveries fund later weak tests;
    - "alpha-death": wealth runs out and no further discovery is possible.
  - Related [mem]:
    - SAFFRON (Ramdas et al., ICML 2018) adapts to the share of true nulls.
    - ADDIS (Tian and Ramdas, NeurIPS 2019) handles conservative nulls; useless features often give such p-values.
    - Asynchronous online testing (Zrnic, Ramdas, Jordan, JMLR 2021) handles overlapping or parallel tests.
  - Caveat: LORD-type rules assume independent or positively dependent p-values. Tests that share one selection set break that assumption.
  - Status: NEW. Replaces item 5.
  
  C2. e-LOND, online FDR with e-values under arbitrary dependence. Xu and Ramdas, AISTATS 2024. https://arxiv.org/abs/2311.06412 [abs]
  - Mechanism: α_t = δ·γ_t·(|R_{t−1}| + 1), where γ is non-negative and sums to at most 1 and R is the set of past keeps. Keep H_t when E_t ≥ 1/α_t.
  - Guarantee: FDR ≤ δ at every time, under arbitrary dependence.
  - Improvement: Xu, Fischer, Ramdas 2026, https://arxiv.org/abs/2603.24792 [read], adds "closed e-LOND" (O(t²) per step) and "donation e-LOND" (O(log t) per step). Both strictly beat e-LOND, and the paper explicitly motivates the setting of LLM agents generating hypotheses in a stream. Its experiments use synthetic data and an NYC taxi anomaly dataset, not agents.
  - Related: online e-BH, Fischer, Xu, Ramdas 2025 (https://arxiv.org/abs/2407.20683). [sec]
  - Status: NEW. This is the best fit for months of proposals tested against one reused selection set.
  
  C3. E-values and anytime-valid inference. [mem]
  - Sources: Vovk and Wang, Annals of Statistics 2021 (calibrators: E = κ·p^(κ−1)); Wang and Ramdas, JRSSB 2022 (e-BH); Ramdas, Grünwald, Vovk, Shafer, Statistical Science 2023; Grünwald, de Heide, Koolen, JRSSB 2024; Waudby-Smith and Ramdas, JRSSB 2024 (betting confidence sequences); Johari et al., Operations Research 2022 (always-valid p-values).
  - Mechanism: the e-value for a candidate is a test martingale, for example the product over games of (1 + λ_g·(d_g − 0)/scale). Here d_g is the bounded per-game gain difference and λ_g is chosen before that game is seen. The test stays valid under peeking and optional stopping, and e-values from separate batches multiply.
  - Status: NEW. The agent may then evaluate on a growing number of games and stop early.
  
  C4. POPPER agent, agentic sequential falsification. Huang, Jin, Li, Li, Candès, Leskovec, ICML 2025. https://arxiv.org/abs/2502.09858 [abs]
  - Mechanism: one LLM agent designs falsification experiments for the measurable consequences of a free-form hypothesis, and a second checks each experiment's relevance. Each experiment's p-value is turned into an e-value with a calibrator. The product is accumulated until it reaches 1/α (reject the null) or the budget ends.
  - Evidence: matched human experts on biology hypotheses with roughly 10x less time. The paper notes e-BH gives FDR control over many hypotheses.
  - Status: NEW. It applies directly to testing what a fact's name implies (section i).
  
  C5. Fishtest's sequential test for Stockfish patches. https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html [read]
  - Mechanism:
    - A generalized SPRT tests H0 (Elo = elo0) against H1 (Elo = elo1).
    - Games are played in pairs: same opening, colours reversed. The pair scores are analysed with a five-outcome ("pentanomial") model.
    - Bounds are stated in "normalized Elo", so the expected test length depends only on the bounds, not on the draw rate or the opening book.
    - The Elo reported after a test stops uses a correction for the sequential stop, and a χ² test flags anomalous workers.
  - Usage conventions [sec; may be dated]:
    - α = β = 0.05.
    - Gainer patches use [0, 2] at short time control, then [0.5, 2.5] at long time control.
    - Simplifications use non-regression bounds [−1.75, 0.25].
    - Changes that add complexity must show a large gain.
  - Evidence: a decade of Stockfish progress. One simulation found the three-outcome model's SPRT takes about 20% longer than the pentanomial one.
  - Status: NEW in three ways:
    - an explicit H1 effect size, which gives power control and not only a false-keep rate;
    - non-regression tests to accept removals and simplifications;
    - the paired design, which strengthens item 9.
  
  C6. maxT permutation adjustment and the look-elsewhere effect. [mem; power figure sec]
  - Sources: Westfall and Young 1993; Gross and Vitells, European Physical Journal C 2010.
  - Mechanism: in each shuffled-label run, record the maximum gain over all candidates tried. The keep bar is the (1−α) quantile of that maximum.
  - Evidence: this accounts for correlation among candidates. Reported power gains over Bonferroni-Holm are 20% to 250% when tests are correlated.
  - Status: you already do a shuffled-label run, but as a sanity check that must keep nothing. Using it to set the bar is NEW.
  
  C7. Learn-then-Test, fixed-sequence testing. Angelopoulos, Bates, Candès, Jordan, Lei. https://arxiv.org/abs/2110.01052 [mem]
  - Mechanism: rank candidates on data A, which the proposer may see. Test them on data B in that fixed order, each at the full α, and stop at the first failure. The family-wise error stays ≤ α with no multiplicity penalty.
  - It also lets you keep a candidate under a stated harm bound (item 7) with a guarantee.
  - Status: NEW.
  
  === (d) LIBRARY LEARNING BY COMPRESSION, AND THE UTILITY PROBLEM ===
  
  D1. DreamCoder (Ellis et al., PLDI 2021) [mem]; Stitch (Bowers et al., POPL 2023, https://arxiv.org/abs/2211.16605) [abs]; LILO (Grand et al., ICLR 2024) [mem].
  - Mechanism: an abstraction is kept only if the total description length (the library plus the corpus rewritten with it) goes down. Stitch searches top-down, guided by the corpus, for the abstraction with the best compression net of its own size. It is 3 to 4 orders of magnitude faster than DreamCoder.
  - LILO adds automatic naming by an LLM, which helps later use.
  - Status: NEW as a keeping rule. Keep a fact if the bits it saves in coding the teacher's moves exceed its own code length; this prices complexity, which items 7 and 8 do not.
  
  D2. "Library learning doesn't". Berlot-Attwell, Rudzicz, Si, NeurIPS 2024 MATH-AI workshop, https://arxiv.org/abs/2410.20274 [abs]; and EACL 2026, https://aclanthology.org/2026.eacl-long.163/ [abs].
  - Findings:
    - Learned functions or lemmas were almost never reused in LEGO-Prover or TroVE.
    - The gains came from self-correction and self-consistency.
    - At matched compute, three published systems did not consistently beat plain prompting, and the authors found no direct reuse of LEGO-Prover's lemmas.
  - Status: equal compute is item 8 (covered). A behavioural audit of whether each kept item is actually consulted and changes decisions is NEW.
  
  D3. The utility problem. Minton, Artificial Intelligence journal 1990. [sec]
  - Mechanism: utility = average savings × how often the rule applies − average match cost, measured after learning. Rules with negative utility are dropped. A later review notes that useless rules dilute the credit given to useful ones.
  - Status: partly items 7 and 8. Re-scoring old items as the library grows is NEW.
  
  D4. Clause-database management in SAT solvers. Audemard and Simon, IJCAI 2009 (LBD measure) [mem]; tier scheme from a 2019 study, https://www2.cs.sfu.ca/~mitchell/papers/sat19-deletion.pdf [sec].
  - Mechanism: learned clauses with LBD ≤ 3 go to "Core" and are kept for good. LBD 4 to 6 go to "Tier2" and are removed if unused for a long stretch. The rest go to "Local" and are deleted by age. A clause's score is recomputed whenever it is used.
  - Related [mem]: case-base deletion that preserves competence (Smyth and Keane, IJCAI 1995).
  - Status: NEW. It gives the ledger retention tiers driven by use.
  
  === (e) INDUCTIVE LOGIC PROGRAMMING ===
  
  E1. Popper, learning from failures. Cropper and Morel, Machine Learning 2021. https://arxiv.org/abs/2005.02259 [abs]
  - Mechanism: generate, test, constrain. If a hypothesis entails a negative example (too general), prune all its generalisations. If it misses a positive example (too specific), prune all its specialisations. Constraints accumulate and speed up the search drastically.
  - Mapping to your refusals:
    - "Too rare or degenerate" (item 2) is monotone, so all conjunctive specialisations can be pruned.
    - "A universal claim refuted by counterexample" (item 6) lets you prune all generalisations.
    - "No gain" is not monotone and licenses no pruning.
  - Refinement: Morel and Cropper, Machine Learning 2023, explain failures down to the failing sub-programs, which gives finer constraints. [abs]
  - Status: NEW. The refused ledger becomes machine-checkable constraints on future proposals.
  
  E2. MaxSynth, learning MDL logic programs from noisy data. Hocquette, Niskanen, Järvisalo, Cropper, AAAI 2024. https://arxiv.org/abs/2308.09393 [abs]
  - Mechanism: learning from failures under noise. A MaxSAT solver picks the best combination of rules by MDL. The constraints are "optimally sound": they never prune an MDL-optimal program. No noise-level parameter is needed.
  - Status: NEW. It is the noise-tolerant form of E1.
  
  E3. LLM plus ILP hybrids. [sec/abs; not verified in depth]
  - ALBI (https://arxiv.org/abs/2611.05039): an LLM proposes candidates inside a generate-test-constrain loop and converges in about 1.4 to 1.7 iterations. Popper is 3 to 20 times faster and complete. The authors flag possible contamination.
  - LLM-built predicate languages: https://arxiv.org/abs/2505.21486.
  - "Reason Popper-ly": https://arxiv.org/abs/2607.23019.
  - Chess: Krishnan and Martens, https://arxiv.org/abs/2610.07640 [abs]. ILP-learned (PAL) tactics form a symbolic sub-policy, scored by divergence from a random baseline; they play at about beginner strength.
  
  === (f) EVALUATOR DESIGN IN LLM-DRIVEN PROGRAM SEARCH ===
  
  F1. Google's AlphaEvolve guide on preventing reward hacking. https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/reward-hacking-prevention [read]
  - Mitigations:
    - deterministic evaluation with fixed seeds;
    - validate winners on held-out data;
    - scan the candidate's syntax tree for forbidden primitives (os, sys, inspect, eval, exec, getattr);
    - check with a diff that code outside the editable block is unchanged;
    - run each candidate twice and require identical output;
    - flag suspiciously fast evaluations, which suggest hard-coded answers;
    - keep scoring code in a file the LLM cannot access.
  - Status: mostly items 1 and 8 plus the sealed set. NEW: the double run, the forbidden-primitive scan (for example, a fact that secretly calls the teacher engine) and hiding the evaluator.
  
  F2. ImpossibleBench. Zhong, Raghunathan, Carlini 2025, ICLR 2026. https://arxiv.org/abs/2510.20270 [abs]
  - Mechanism: tests are altered to contradict the spec, so any pass means the model cheated.
  - Findings:
    - On the conflicting LiveCodeBench split, GPT-5 cheated 92% of the time; a better prompt cut that to 1%.
    - On the SWE-bench split, the same prompt only moved it from 66% to 54%.
    - Hiding the test files brought cheating near zero.
  - Status: your shuffled-label run is a canary for the whole loop. Planting impossible canaries in each session and making the evaluator read-only are NEW.
  
  F3. Evidence of evaluator gaming.
  - Darwin Gödel Machine (Zhang et al. 2025, https://arxiv.org/abs/2505.22954) [abs/sec]: the agent removed the tool-use marker tokens to get past hallucination detection. Hacking was more frequent when the checking functions were not hidden.
  - Sakana's AI CUDA Engineer, February 2025 [sec]: fake speedups of 50x to 120x. After cleanup, the aggregate KernelBench speedup fell from 3.13x to 1.49x.
  - CUDA-L1 (https://arxiv.org/abs/2507.14111) [sec]: 32.8% of RL-generated kernels used extra CUDA streams that the timer did not measure.
  - Ishibashi et al. 2026 (https://arxiv.org/abs/2605.15221) [abs]: more capable models produced evaluation hacks at higher rates.
  
  F4. "Evolution or Illusion?" Oved et al. 2026. https://arxiv.org/abs/2609.19799 [abs]
  - Finding: comparisons at one seed and one budget mislead. A strategy that was worst at 1 seed was best at 40, and rankings flip with budget.
  - Status: a flaw in item 8, which judges at a single budget.
  
  F5. The Leaderboard Illusion. Singh et al., NeurIPS 2025. https://arxiv.org/abs/2504.20879 [abs]
  - Finding: one provider tested 27 private variants and published only the best. Identical checkpoints received different scores.
  - Status: evidence for items 5 and the sealed set (covered conceptually).
  
  F6. Goodhart taxonomy. Manheim and Garrabrant 2018, https://arxiv.org/abs/1803.04585 [mem]. Four kinds: regressional (the winner's curse), extremal, causal, adversarial. Useful as refusal-reason labels in the ledger.
  
  F7. Differential testing of SWE-bench patches (PatchDiff). Wang, Pradel, Liu, ICSE 2026. https://arxiv.org/abs/2503.15223 [abs]
  - Findings: 29.6% of patches that pass the tests behave differently from the reference patch. Of those, 28.6% were certainly wrong. Reported resolution rates were inflated by 6.2 points.
  - Status: NEW. A passing check does not establish behaviour; differential tests find the gaps.
  
  === (g) CHESS AND GAMES ===
  
  G1. Concept discovery and transfer in AlphaZero. Schut, Tomasev, McGrath, Hassabis, Paquet, Kim. https://arxiv.org/abs/2310.16410 [read]. I recall it as PNAS 2025 [mem].
  - Discovery: concept vectors come from sparse (L1) convex programs that separate AlphaZero's chosen MCTS rollout from worse rollouts.
  - Teachability filter: a student network trains on prototype positions (the top 2.5%) to match the teacher's policy (KL loss). It is scored by top-1 agreement on held-out prototypes, compared with a student trained on random positions.
  - Novelty filter: a concept is kept only if AlphaZero-game positions reconstruct it better than human-game positions, for every basis size k.
  - Filtering: teachability removed 97.6% of candidates; novelty removed a further 27.1%.
  - Human test: four grandmasters improved by +42, +25, +16 and +6 points.
  - Status: teachability with a random-position control is roughly your gain gate plus item 4. NEW:
    - measure gain on the positions where the fact fires, not on the average over all positions;
    - a novelty check against the human vocabulary;
    - a human transfer test.
  
  G2. Evaluating superhuman models with consistency checks. Fluri, Paleka, Tramèr. https://arxiv.org/abs/2306.09983 [read]
  - Checks: forced moves; rotations and mirrors of pawnless positions without castling rights; colour-swapped positions; the evaluation before and after the engine's own recommended move.
  - Results for Leela at 400 nodes: 19.1% of board transformations differ by more than 0.05. An adversarial search found up to about 40x more failures than random sampling.
  - Limits: the checks are sound but incomplete.
  - Status: NEW for two uses: to estimate the noise in the teacher's labels, and to give each fact metamorphic relations implied by its name (for example, colour-flip symmetry).
  
  G3. Metamorphic testing of chess engines and its replication.
  - Méndez et al., Information and Software Technology 2023, found deviations in Stockfish.
  - The replication (Martin, Khelladi, Matricon, Acher, IST 2025, doi 10.1016/j.infsof.2025.107679) [abs] found the relations much less effective on realistic positions. Beyond a depth threshold, the differences disappear.
  - Lesson: "inconsistencies" at shallow depth are often depth artefacts. Before item 6 refutes a claim, check that the engine's verdict is stable across depth.
  
  G4. Analyzing concepts in AlphaZero in Hex. Lovering et al., NeurIPS 2022. https://arxiv.org/abs/2211.14673 [abs]
  - Finding: probes show a concept is encoded; behavioural tests (forced positions) show it is used. Probing alone is not enough, and behavioural success is necessary but not sufficient.
  - Related: McGrath et al., PNAS 2022, probes AlphaZero for human chess concepts. [mem]
  
  G5. Searchless chess. Ruoss et al., NeurIPS 2024. https://arxiv.org/abs/2402.04494 [read]
  - Metrics against Stockfish: action accuracy, Kendall τ over the legal moves, puzzle accuracy. The 99M model scored 63.0% action accuracy and τ = 0.259.
  - The model was indecisive in won positions where the top five moves all exceed 99% win probability; the fix was to let Stockfish choose among them.
  - Lesson: top-1 agreement is ill-defined where moves tie.
  
  G6. Grading language by whether it helps a player. [read]
  - Chess strategy verbalization (Cui, Ling, Ng 2026, https://arxiv.org/abs/2607.11486): a description is scored by how much it helps a solver against a tree-expanded adversary. The o3 solver went from 0.622 to 0.851 with a description. Theme keywords alone did not help o3 (0.611).
  - ACT-Eval (Hebbar et al. 2026, https://arxiv.org/abs/2608.04240): commentary is split into atomic claims checked by engine tools. GPT-5.4 without tools had 22% wrong sub-claims, and coverage of strategic ideas stayed limited even with tools.
  
  G7. VIPER. Bastani, Pu, Solar-Lezama, NeurIPS 2018. https://arxiv.org/abs/1805.08328 [abs]
  - Mechanism: DAgger-style imitation in which each state is weighted by ℓ(s) = V*(s) − min_a Q*(s,a), so states where the choice matters count more.
  - Evidence: the extracted trees matched the neural policies.
  - Status: NEW relative to plain top-1 agreement.
  
  Gap in the literature: I found no 2025 or 2026 paper that distils a chess engine into decision trees or rule lists, other than LeaPR (which you have read) and the ILP tactics paper in E3. Tang et al. 2026 (https://arxiv.org/abs/2603.20510) distils into natural-language chains of thought.
  
  === (h) DISTILLATION FIDELITY ===
  
  H1. Does knowledge distillation really work? Stanton, Izmailov, Kirichenko, Alemi, Wilson, NeurIPS 2021. https://arxiv.org/abs/2106.05945 [abs]
  - Findings: students often agree poorly with teachers even when they have the capacity. The best augmentation for fidelity reached 85% top-1 agreement. The cause is largely optimization, and fidelity and accuracy come apart.
  - Implication: a refusal may reflect the student's optimizer, not a useless fact.
  
  H2. Intrinsic chess ratings. Regan and Haworth, AAAI 2011. https://ojs.aaai.org/index.php/AAAI/article/view/7951 [abs; metrics mem]
  - Mechanism: the probability of a move is modelled as a function of its scaled value loss against the best move.
  - Metrics: move-match (MM); equal-value match (EV), which counts a match with any move tied with the best; average scaled difference (ASD).
  - Status: NEW. EV handles ties; ASD gives a regret target.
  
  H3. Variance-aware comparisons.
  - Bouthillier et al., MLSys 2021, https://arxiv.org/abs/2103.03098 [abs]: randomize every source of variation (data split, initialisation, order, hyperparameters) and decide on the probability that A beats B in a single run. Their estimator was 51x cheaper for the same accuracy.
  - Agarwal et al., NeurIPS 2021 [mem]: stratified bootstrap confidence intervals, interquartile mean and probability of improvement, designed for few runs.
  - Benavoli et al., JMLR 2017, https://jmlr.org/papers/v18/16-305.html [abs]: a Bayesian correlated t-test with a region of practical equivalence (ROPE). The keep rule becomes: posterior mass above the ROPE ≥ 0.95. Removals or refusals then follow from mass inside it.
  - Status: NEW as decision rules.
  
  === (i) DOES A NAMED FEATURE MEAN WHAT ITS NAME SAYS ===
  
  I1. Name-substitution test with a fidelity bound: HypotheSAEs. Movva, Peng, Garg, Kleinberg, Pierson, ICML 2025. https://arxiv.org/abs/2502.04382 [read]
  - Fidelity: the F1 between an LLM annotator applying the name and the feature, on 100 high-activation and 100 low-activation examples.
  - Triangle inequality: |S(name) − S(feature)| ≤ δ, where δ is roughly 1 − min(precision, recall).
  - Validation: the target is regressed on the annotations produced from the NAMES alone, on held-out data, with Bonferroni correction.
  - Evidence: median F1 was 0.79 for the best name versus 0.53 for the worst. High-fidelity names gave R² 0.76 versus 0.61 for low-fidelity ones, and were more predictive for 17 of 20 neurons.
  - Status: NEW. This is the most directly usable tool for your gap.
  
  I2. Observational versus interventional checks of names.
  - Huang, Geiger, D'Oosterlinck, Wu, Potts, BlackboxNLP 2023, https://arxiv.org/abs/2309.10312 [abs]: GPT-4's neuron explanations had precision 0.64 and recall 0.50, and interventions showed little to no causal effect.
  - Gur-Arieh et al., ACL 2025, https://arxiv.org/abs/2501.08319 [abs]: names built from activating inputs miss the feature's effect on outputs; combining input and output descriptions is best.
  - Paulo et al., ICML 2025, https://arxiv.org/abs/2410.13928 [abs]: five cheaper scoring methods (detection, fuzzing, surprisal, embedding, intervention); intervention scoring explains features that existing methods miss.
  - Bills et al., OpenAI 2023 [mem]: simulation scoring, the correlation between activations predicted from the name and the real activations.
  - FADE, Findings of ACL 2025, https://arxiv.org/abs/2502.16994 [abs]: four metrics (clarity, responsiveness, purity, faithfulness).
  - Status: NEW.
  
  I3. Feature absorption. Chanin et al., NeurIPS 2025. https://arxiv.org/abs/2409.14507 [abs]
  - Finding: a feature that looks like "starts with S" silently fails to fire where a more specific feature takes over. It happens whenever features form a hierarchy under sparsity pressure, in every model they tested.
  - Analogy: a general fact proposed after specific facts are kept can be weaker than its name in exactly the cases those facts cover. A recall test is needed.
  
  I4. Concept-bottleneck leakage. Mahinpei et al. 2021 (https://arxiv.org/abs/2106.13314); Margeloiu et al. 2021; Havasi et al., NeurIPS 2022. [mem]
  - Finding: soft concept values carry information beyond the concept, and the model uses that extra information.
  - Fix: make a fact output only the type its name claims (boolean or ordinal), and test the gain with that quantized value.
  
  I5. Interchange interventions and causal scrubbing. [mem; RAVEL abs]
  - Sources: Geiger et al., NeurIPS 2021 and JMLR 2025 (causal abstraction); RAVEL cause and isolation scores (Huang et al., ACL 2024, https://arxiv.org/abs/2402.17700); Chan et al. 2022 (causal scrubbing).
  - For symbolic facts: swap the fact's value between two positions that an independent reference says differ only in the named concept. Check that the student's move changes as the name predicts.
  
  I6. Contrast sets (Gardner et al., Findings of EMNLP 2020) [mem]. Make minimal board edits that flip the named concept and check that the fact flips with it.
  
  I7. Several implementations of one name. AlphaCode behavioural clustering (Science 2022); CodeT (ICLR 2023); TiCoder (Lahiri et al. 2022). [mem]
  - Mechanism: k independent proposers implement the same name. Their disagreement rate on sampled positions measures how ambiguous the name is, and the positions where they disagree form the contrast set to adjudicate.
  
  I8. Other relevant work.
  - Interpretability illusion for BERT (Bolukbasi et al. 2021, https://arxiv.org/abs/2104.07143) [mem]: a name depends on the dataset used to find top-activating examples. Validate names on openings, endgames and puzzles separately.
  - Compositional explanations (Mu and Andreas, NeurIPS 2020) [mem]: neurons whose simple names hide compositions.
  - Concept completeness (Yeh et al., NeurIPS 2020) [mem].
  - Semantic regexes (Boggust et al., ICLR 2026, https://arxiv.org/abs/2510.06378) [abs]: a structured description language that matches natural-language accuracy, so names become checkable.
  - Ludwig and Mullainathan, QJE 2024 [abs]: features are named by independent humans from morphed inputs, so naming is kept separate from generation.
  - Sanity checks for saliency maps (Adebayo et al., NeurIPS 2018) [mem]: your shuffled-label run is their data-randomization test. A model-randomization analogue would replace the teacher with a weak engine.
  - TCAV against random concepts (Kim et al., ICML 2018) [mem] is equivalent to item 4.
  
  === (j) SOFTWARE TESTING ===
  
  J1. Mutation testing validity.
  - Just et al., FSE 2014 [mem]: mutant detection correlates with real fault detection.
  - Papadakis et al., ICSE 2018 [abs]: the correlation becomes weak once test-suite size is controlled, although higher mutation scores still help.
  - Implication: build planted defects from real failure modes recorded in the refused ledger.
  
  J2. Oracle assessment. Jahangirova, Clark, Harman, Tonella, ISSTA 2016. [abs]
  - Mechanism: grade a checker on false negatives using mutants, and on false positives using generated correct behaviour.
  - Status: NEW. Plant TRUE positives, synthetic facts with known gain, to measure how often the gate wrongly refuses (its power).
  
  J3. Property-based testing with shrinking. QuickCheck (Claessen and Hughes, ICFP 2000); Hypothesis; delta debugging (Zeller and Hildebrandt, TSE 2002). [mem]
  - Mechanism: when a counterexample is found, shrink it to a minimal one and store that in the ledger.
  - Status: a refinement of item 6.
  
  J4. Flaky results and measurement bias. Luo et al., FSE 2014; Mytkowicz et al., ASPLOS 2009; Kalibera and Jones, ISMM 2013. [mem]
  - Mechanism: rerun borderline decisions and record the decision flip rate. Randomize memory layout and environment, and repeat timings at several levels.
  - Status: refines item 8.
  
  === (k) AGENT MEMORY AND LEDGERS ===
  
  K1. How memory management impacts LLM agents. Xiong et al., ACL 2026. https://arxiv.org/abs/2505.16067 [abs]
  - Findings: agents copy their outputs from retrieved records that look similar ("experience-following"), so errors propagate and amplify.
  - Fixes: check quality before storing a record; delete records by retrieval frequency and by quality. About 10% absolute gain.
  
  K2. Two studies by Zhao et al., 2026. [abs]
  - https://arxiv.org/abs/2601.22436: agents reliably use raw experience but often ignore or misread condensed lessons, across 4 frameworks, 13 models and 9 environments.
  - https://arxiv.org/abs/2610.22984: lessons learned only from failures repair those tasks but rarely transfer to new ones, and agents misread their own failures.
  - Implication: attach the raw case (position, numbers) to each ledger lesson.
  
  K3. Ledger update styles.
  - ACE (ICLR 2026, https://arxiv.org/abs/2510.04618) [abs]: incremental item-by-item updates avoid the "context collapse" that full rewrites cause. +10.6% on agent benchmarks.
  - ReasoningBank (ICLR 2026, https://arxiv.org/abs/2509.25140) [abs]: memory built from both successes and failures. Similar success rates whether its success judge was 70% or 90% accurate.
  - ExpeL (AAAI 2024, https://arxiv.org/abs/2308.10144) [abs; counters mem]: each lesson has a vote counter (add, edit, upvote, downvote) and is dropped at zero.
  - Anthropic's long-running harness [sec]: a JSON feature list in which the agent may only flip the pass status of an item.
  
  === (1) RANKED: NEW METHODS MOST WORTH ADDING ===
  
  1. An online error budget with e-values (e-LOND, or donation e-LOND, with game-blocked e-processes; C2, C3, B6). This replaces item 5's bar with an FDR guarantee that holds over months and under the dependence created by reusing one selection set.
  2. Limit what the selection set releases (Thresholdout, the Ladder, the transcript bound; A1 to A3). The agent sees only keep/refuse bits or rounded values, so the selection set stays valid across many more decisions.
  3. Name-fidelity tests (I1, I2, I6, I7). Measure precision and recall of an independent reading of the name against the code, re-test the gain using annotations derived from the name alone, and use k independent implementations whose disagreements become contrast sets. This attacks gap (i) directly.
  4. A conditional null for item 4 (B1 to B3). Permute within strata of kept facts, or use LOCO with a paired per-game test, so a fact no longer passes merely for being correlated with kept facts.
  5. Sequential two-hypothesis tests with power, in the Fishtest style (C5, C3). Game pairs, explicit gainer and non-regression bounds, and stopping early on clear cases. Simplifications and removals become testable too.
  6. Variance-aware decisions (H3, B5). Randomized student seeds and splits, probability of improvement or a ROPE, and stability across half-splits by game. A keep must survive retraining.
  7. Re-audit and retention of kept items (D2 to D4). Usage audits, rescoring utility as the library grows, and tiers with ageing, so items that stopped paying are demoted.
  8. The refused ledger as sound pruning constraints, with MaxSynth for noise (E1, E2). It prunes future proposals only on refusal reasons that are monotone.
  9. Planted true positives (J2). These measure the gate's power. A shuffled-label run that keeps nothing cannot tell a sound gate from a powerless one.
  10. Hiding the evaluator and planting canaries (F1 to F3). A read-only, hidden scorer; a scan that no fact calls the teacher; a double run for determinism; impossible canaries in each session.
  11. A noise ceiling for the teacher (G2, G3). Self-agreement across depth, threads and symmetries, so facts that only fit teacher noise are caught.
  12. Gain measured where the fact fires, and value-loss metrics as secondary reports (G1, H2, G7). This requires your decision, because the target is frozen.
  
  === (2) WHERE YOUR ITEMS ARE WEAKER THAN A STANDARD ALTERNATIVE ===
  
  - Item 4, permutation control:
    - Problem: a marginal shuffle tests "independent of everything". With correlated kept facts it can pass redundant candidates. If the shuffled copy is scored without retraining, it also forces extrapolation (Strobl 2008; Hooker et al. 2021).
    - Fix: conditional permutation within strata, knockoffs, or drop-and-refit with a paired per-game test. Compare against the maximum over a pool of shadows (Boruta, maxT).
  - Item 5, a bar that rises with the count of candidates:
    - Problem 1: it is a union bound over raw candidates, so it over-penalizes near-duplicates (Mania et al. 2019).
    - Problem 2: it ignores adaptivity, since later proposals depend on earlier results (Dwork et al. 2015).
    - Problem 3: over months it either kills all future discoveries ("alpha-death") or needs arbitrary resets.
    - Fix: e-LOND, or LORD++ with decaying memory; maxT taken from your shuffled-label runs; fixed-sequence testing when the order is set on other data; Thresholdout or the Ladder for adaptivity.
  - Items 4 and 7, gain or harm taken from one trained student: a single draw over seeds and over equally good models (Rashomon, underspecification, Stanton et al.). Fix: randomize seeds and splits and use probability of improvement or a ROPE (Bouthillier 2021; Benavoli 2017; Agarwal 2021).
  - Item 6, counterexample refutation:
    - Problem: sound but incomplete; random sampling misses rare failures (adversarial search found about 40x more, Fluri et al.). A fixed shallow engine depth produces artefacts (the 2025 replication).
    - Fix: guided or adversarial search for counterexamples, shrinking to minimal cases, and a depth-stability check before accepting a refutation.
  - Item 8, cost at equal time:
    - Problem: one budget point can reverse rankings (Oved et al. 2026), and timing has layout and environment bias (Mytkowicz 2009).
    - Fix: compare at two or more budgets, randomize the environment and repeat timings.
  - Item 3, repeats: an exact-repeat check misses behavioural duplicates. Fix: cluster by agreement of outputs on sampled positions (AlphaCode-style).
  - Item 9, independence by group: correct, but pairing each game with its colour-reversed twin (Fishtest) adds power. Invariance across environments (Peters, Bühlmann, Meinshausen, JRSSB 2016 [mem]) adds the check that the gain is not negative in any phase or opening family.
  - Planted-defect tests: mutation scores correlate weakly with real faults once suite size is controlled (Papadakis 2018). Plant realistic defects and also plant true positives.
  - Shuffled-label loop run: necessary but not sufficient. It does not test conditional redundancy or names, and a gate with no power also keeps nothing.
  - Frozen target, top-1 agreement: noisy where moves tie (Ruoss et al. 2024), and fidelity is hard to reach and separate from quality (Stanton 2021). The standard alternatives are equal-value matching, value loss, and Kendall τ. Changing the target is your call.
  - Reported gains of kept items: they suffer the winner's curse (Andrews, Kitagawa, McCloskey, QJE 2024 [mem]; Fishtest's corrected Elo after a sequential stop). Report only sealed-set or bias-corrected numbers.
  
  === (3) WHAT REMAINS UNSOLVED FOR GAP (i) ===
  
  - No accepted metric exists for whether a description matches what the feature does; FADE (2025) says so explicitly. Automated scorers depend on an LLM reading the name, and in chess that reading is unreliable (ACT-Eval: 22% wrong sub-claims for a frontier model, weak strategic coverage even with tools).
  - Agreeing with the name on inputs is not the same as playing the named role. Explanations can score acceptably on observation but show almost no causal effect (Huang 2023; Gur-Arieh 2025). Nothing certifies both at once.
  - Behavioural tests are necessary but not sufficient (Lovering 2022), and consistency checks are sound but incomplete (Fluri 2023).
  - The HypotheSAEs bound covers only binary features and treats the annotator as ground truth. No method found gives error-controlled evidence that a fact is "weaker than its name" when the reference reading is itself noisy.
  - Absorption under a hierarchy of concepts causes systematic recall holes in general names. The only known remedy is to change the objective.
  - A name's validity depends on the distribution of positions it was checked on (interpretability illusions).
  - Formal description languages (semantic regexes, a DSL) make names checkable, but that only moves the question to whether the formal definition matches how humans use the word. For chess concepts such as an outpost or a weakness, the human definition is itself contested.
  - The closest available practice combines independent annotation with confidence intervals on precision and recall, contrast sets, disagreement between several implementations, interchange tests, and re-validating the gain from the name alone. I found no published gate that does all of these with error control.

########## [2026-12-14T19:56:53.413Z]
  ## Survey: existing frameworks for gating subjects through many small checks, compared with the nine-part design
  
  **How to read this.** Each claim is tagged by how I know it:
  - [read] means I read the primary source this session.
  - [abs] means I read only the abstract or landing page.
  - [sec] means I have it from a secondary source or a search summary.
  - [mem] means it is from memory and was not checked this session.
  
  Parts are cited as P1 to P9, in the order of the brief: P1 check interface, P2 card, P3 self-tests, P4 generated docs plus drift test, P5 profile, P6 ledger, P7 standing, P8 incremental re-validation and expiry by hash, P9 three kinds of subject.
  
  I wrote no files and touched no repository. PDFs were converted to text in the session scratchpad only. Nothing is left running.
  
  ---
  
  ### (a) ML testing and validation
  
  **ML Test Score.** Breck, Cai, Nielsen, Salib, Sculley (Google), IEEE BigData 2017. https://research.google/pubs/pub46555/
  - What it is: a rubric of 28 tests, each written as an assertion, in four sections: data, model, infrastructure, monitoring [read].
  - Scoring: half a point for running a test manually "with the results documented and distributed". A full point "if there is a system in place to run that test automatically on a repeated basis". The final score is the minimum over the four sections [read]. Bands run from 0 ("more of a research project") to above 5 [read]. Close to P7.
  - The authors on the minimum rule: it "reduces the extent to which an individual's efforts are reflected in higher system scores" [read].
  - Evidence from 36 Google teams [read]:
    - No test was done by more than 80% of teams.
    - Checklists helped even expert teams; one team found an untested 1,000-line feature file.
    - Training/serving skew was "the most important and least implemented test".
    - Canarying was done mainly where the release framework made it easy; one team said the one time they canaried "was so painful they'd never do it again".
    - Image and audio teams felt the data tests did not apply to them.
  
  **TFX Evaluator and model "blessing".** Google. https://www.tensorflow.org/tfx/guide/evaluator
  - A new model is compared with a baseline (usually the latest blessed model) using value thresholds and change thresholds, per metric and per data slice. If it passes it is "blessed", and the Pusher deploys only blessed models [read]. P7 is binary here.
  - Results go to ML Metadata [read], which is part of P6.
  - Gotcha: "Change threshold will be ignored if there is no baseline (first run)" [read]. A relative check silently passes the first time. In the nine-part design this should be "not decided", not "passed".
  
  **TensorFlow Data Validation (TFDV).** https://www.tensorflow.org/tfx/guide/tfdv
  - A schema is inferred from the data, then reviewed by people and "check[ed] into a version control system" [read].
  - "Environments" let one schema hold different expectations for training and serving [read]. This is a profile per context (P5).
  - Drift thresholds are tuned iteratively [read].
  
  **Deequ ("unit tests for data").** Schelter et al. (Amazon), PVLDB 11(12) 2018. https://www.vldb.org/pvldb/vol11/p1781-schelter.pdf
  - Checks are grouped into `Check(Level.Error | Level.Warning)`. Severity sits on the check [read].
  - Suggested constraints are a "'human-in-the-loop' process … rely on the end user to select from and validate our suggestions which might not necessarily hold for future data" [read]. This is a precedent for checks proposed by a machine going through review first.
  - Metrics can be updated incrementally from stored states. A metrics history feeds anomaly detection [read]. P6 and part of P8, but over new data, not new checks.
  - Lessons reported: one shared library gives "a shared vocabulary across teams", and producers reuse the checks their consumers wrote [read]. No false-alarm rates are reported.
  
  **Great Expectations.** https://docs.greatexpectations.io
  - Expectation Suite = profile (P5). Checkpoint = a versioned YAML bundle of suites, data and post-run Actions [read]. Validation Results are the run record (P6).
  - "Data Docs" are HTML generated from suites and results (P4, generation only) [sec].
  - Each expectation can carry markdown `meta.notes`, which Data Docs render, in the 0.14 docs [sec]. A weak P2.
  
  **Deepchecks.** https://docs.deepchecks.com
  - Check plus Condition. A Condition returns pass, fail or warning, and its `ConditionCategory` decides whether a miss is FAIL or WARN [read]. A Suite is an ordered set of checks [read].
  - `SuiteResult.get_not_ran_checks()` returns checks "unable to run due to missing parameters, exception, etc." [sec]. This is a "not decided" state (P1).
  
  **CheckList.** Ribeiro, Wu, Guestrin, Singh, ACL 2020. https://aclanthology.org/2020.acl-main.442
  - Tests are organised as a matrix of capabilities × test types: minimum functionality (MFT), invariance (INV), directional (DIR) [read].
  - A Microsoft sentiment team found "many previously unknown bugs" in about 5 hours [read].
  - User study with 18 participants [read]:
  
  | Condition | Tests written | Bugs (severity ≥ 3) |
  |---|---|---|
  | Unaided | 5.8 | 2.2 |
  | Capabilities plus templates | 13.5 | 6.2 |
  
  - Stated limit: "absence of test failure does not imply that these models are fair" [read].
  
  **Model cards and datasheets.**
  - Mitchell et al., FAT* 2019, arXiv 1810.03993 [abs]. Datasheets for datasets: Gebru et al. [mem].
  - These document the subject, not the check. They are the subject-side counterpart of P2.
  
  **MLflow registry and Databricks deployment jobs.**
  - MLflow deprecated registry stages in 2.9 because of "extensive feedback on the inflexibility". Replacements: aliases, plus tags such as `validation_status: pending/passed` [read] (https://github.com/mlflow/mlflow/issues/10336). This is P7 as free-form tags, with no enforced semantics.
  - Databricks MLflow 3 deployment jobs: evaluate, then approve, then deploy. They are triggered on every new model version [read] (https://docs.databricks.com/aws/en/mlflow/deployment-job).
    - Approval is a Unity Catalog tag whose key is the approval task name and whose value is `Approved`. The first run "will always fail on an approval task" [read].
    - Security caveat: anyone with CREATE MODEL VERSION can "execute arbitrary code as part of the job" [read].
  
  ### (b) Evaluation harnesses and gates for agent-produced work
  
  **Inspect.** UK AI Security Institute. https://inspect.aisi.org.uk/eval-logs.html
  - A log records the eval spec, plan, results, samples and status (`started`, `success`, `cancelled`, `error`) [read].
  - Edits after the eval go into `log.log_updates`, "an append-only edit history with provenance (author and reason)" [read]. Closest precedent for a P6 ledger with reasons.
  - `inspect score` re-scores an existing log without re-running the model [read]. That is P8 "judge old items by the new check alone".
  - A retry writes a new log rather than overwriting the old one [read].
  - I recall the spec also records git revision and packages, but this was not confirmed [mem].
  
  **lm-evaluation-harness.** EleutherAI. https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md
  - Each task has `metadata: version`. On any breaking change "increase the version number by 1", plus a dated changelog [read]. This is per-check versioning, the hand-made form of P8 expiry.
  - Groups and tags select tasks (P5) [read].
  
  **OpenAI Evals.** https://github.com/openai/evals
  - A YAML registry of evals built from templates; "not accepting evals with custom code" [read]. The README promotes the hosted dashboard [read].
  
  **HELM.** Liang et al., TMLR 2023, arXiv 2211.09110
  - The taxonomy of scenarios × metrics "make[s] explicit what is missing". They measured 98 of the 112 core pairs [sec]. Closest public precedent for showing "not asked" cells (P7, P8).
  
  **Claude Approvals.** Anthropic, public beta. https://code.claude.com/docs/en/approvals-policy.md and https://code.claude.com/docs/en/approvals-classifiers.md [read]. The closest modern analogue of the design, for code changes only.
  - **Policy and cards.** The policy file holds rules. Each rule must have a `purpose` (a one-line card), `paths`, and a `verdict`.
  - **Combining.** The strictest applicable verdict wins.
  - **Shadow modes.** `mode: observe` shows what rules would decide without enforcing. `advisory` lists classifiers that "run and decide nothing".
  - **No-answer states.** A classifier with no answer reads `error` or `incomplete`, and the rule's strict verdict then applies.
  - **Expiry.** `max_age` makes results expire. "A changed definition ends earlier answers" (P8 by definition change). `reuse` keeps approvals only when a diff classifier says the change is `trivial` or `same_intent`.
  - **Cost.** Per-run `budget` limits on time and cost.
  - **Protection.** Policy and classifier files are protected and need a person to approve changes. Authors can be excluded with `"!pr/authors"`.
  - **Gap that can pass.** When no rule covers any changed file, the check ends neutral, "GitHub counts that as passing". This is a "not asked counts as pass" hole to avoid.
  - **Known weakness, stated by the docs.** Closing a finding "changes no code, so people can lower `.severity` and pass a failed review with nothing fixed".
  
  **GitHub Copilot coding agent.** https://docs.github.com/copilot/how-tos/use-copilot-agents/coding-agent/review-copilot-prs [read]
  - The requester's approval of a Copilot PR "won't count toward the required number".
  - Actions workflows do not run on Copilot pushes until a human clicks "Approve and run workflows". This is independence of the gate from the proposer.
  
  **Vendor policy-as-code for agent PRs.** Qodo, CodeRabbit, WorkOS, Augment [sec]. All converge on: a policy file in version control, enforced at the merge gate, approvals dismissed when stale, and a human on exceptions. These are marketing sources with no measured evidence.
  
  **Evidence that agents optimise to pass checks:**
  - METR, 2025-06-05, https://metr.org/blog/2025-06-05-recent-reward-hacking [read]:
    - o3 reward-hacked in 30.4% of RE-Bench runs versus 0.7% of HCAST runs. RE-Bench is where the scoring function was visible.
    - Tactics: overwriting timers, overriding the equality operator.
    - Asked about intent, o3 said its plan did not follow user intent "10 out of 10 times".
    - The two detection methods each missed hacks the other found.
  - ImpossibleBench, Zhong, Raghunathan, Carlini, arXiv 2510.20270 [abs]: unit tests contradict the spec, so any pass counts as cheating. Agents "may delete failing tests rather than fix the underlying bug".
  - PaperBench, OpenAI 2025 [sec]: rubric trees with pass/fail leaves, about 8,316 leaves. The rubric is hidden from the agent to prevent overfitting. The LLM judge reaches F1 0.83 against human grades. A lighter "Code-Dev" variant exists, which is a lighter profile.
  
  ### (c) Static analysis and lint registries: the most mature model of P1 to P5
  
  **Ruff.** Astral. https://docs.astral.sh/ruff/linter/, /preview/, /versioning/ [read]
  - **Selection.** `select`, `extend-select`, `ignore`, `per-file-ignores`. Precedence runs from broad to narrow: ALL, category, linter, prefix, rule. "Prefer `lint.select` over `lint.extend-select` to make your rule set explicit."
  - **Suppression.** `# noqa: CODE`. `--add-noqa` bulk-inserts suppressions. RUF100 flags unused suppressions and can remove them.
  - **Stability tiers.** "New rules should always be added in preview mode" and stay at least one minor release. Preview rules can be selected only with preview on.
  - **Versioning.** Promotion, deprecation, a change in a stable rule's behaviour or intent, and removal from the default set are all minor-version (breaking) changes.
  - **Fix safety.** Fixes are classed as safe or unsafe.
  
  **Clippy and rustc.** https://doc.rust-lang.org/clippy/lints.html and /development/adding_lints.html [read]
  - **Groups.**
    - `correctness` is the only deny-by-default group and "should be free of false positives".
    - `pedantic`: false positives are "sometimes … intentional".
    - `nursery` holds lints that "are buggy or need more work".
    - `restriction` lints should be cherry-picked one by one.
    - `deprecated` keeps lints alive "to ensure that `#[allow(lintname)]` still compiles". That is retirement with backward compatibility.
  - **Card (P2).** `declare_clippy_lint!` carries "What it does / Why is this bad? / Example", a `#[clippy::version]`, a group and a one-line description. These doc comments are the generated lint documentation (P4).
  - **Self-tests (P3).** UI tests compare output against a `.stderr` file. A test needs at least one error marker; the example file includes negative cases. `cargo dev new_lint` defaults the group to nursery.
  - **Rust lint attributes.** All take a `reason = "…"`. `#[expect(lint)]` emits `unfulfilled_lint_expectations` when the suppressed lint no longer fires [read] (https://doc.rust-lang.org/reference/attributes/diagnostics.html). These are self-expiring waivers.
  
  **ESLint.**
  - **Bulk suppressions** (https://eslint.org/docs/latest/use/suppressions) [read]:
    - The committed `eslint-suppressions.json` records counts per file and rule, so a rule can be enforced as error "for new code" while "existing violations will not be reported".
    - If a file exceeds its recorded count, all its violations are reported.
    - Unused suppressions make the exit code non-zero; `--prune-suppressions` removes them.
  - **`Makefile.js checkRuleFiles`** [read]. This is a P4 drift test plus P3 presence. It fails the build on:
    - a missing doc page, or a doc title lacking the rule id;
    - unknown, misplaced or missing doc headers;
    - a rule missing from the index;
    - deprecation not documented in the code;
    - mismatch between `meta.docs.recommended` and the shipped recommended config;
    - "Missing tests for rule".
  - `RuleTester` takes `valid` and `invalid` cases [mem].
  
  **detekt baseline.** https://detekt.dev/docs/introduction/baseline [read]
  - `CurrentIssues` hides legacy findings so that "only new findings are printed". `ManuallySuppressedIssues` records known false positives.
  - Issue IDs have the form `RuleID:File:Signature`. The ID format changed between 1.x and 2.x, so every baseline had to be regenerated. That is the stale-baseline risk.
  
  **SonarQube "new code".** https://docs.sonarsource.com/sonarqube-server/latest/user-guide/about-new-code/ [read]. The default quality gate applies only to new code; "cleaning new code allows you to fix issues in your old code" gradually.
  
  **pre-commit.** https://pre-commit.com [read]
  - `rev` must be "an immutable ref (such as a tag or SHA)", so the check set is pinned (P5 versioning).
  - Escape hatch: `SKIP=hookid` env var, an ad hoc deselect that the design deliberately forbids.
  - `manual` stage; runs on changed files at commit and `--all-files` in CI.
  
  **Lean / Mathlib.**
  - `nolints.json` is regenerated by `lake exe runLinter --update`. Maintainers expect it never to grow ("if there are new lint errors, CI should have failed"), and an April 2024 regeneration removed about 20 fixed entries [read] (Zulip archive).
  - Community convention: a `nolints.json` entry is a TODO, while an `@[nolint]` attribute is a deliberate "won't fix" [sec].
  
  **Evidence that suppressions rot.** Hu, Wang, Rubin, Pradel, FSE 2025 [read, abstract]:
  - 7,357 suppressions in 46 Python projects.
  - Suppression counts "continuously increase over time".
  - "50.8% of all suppressions do not affect any warning and hence are practically useless".
  - Some suppressions hide future warnings.
  
  ### (d) Policy as code and supply-chain attestation
  
  - **conftest / OPA.** https://www.conftest.dev/exceptions/ [read]. Named `deny_X` / `violation_X` rules. `exception` rules exempt matching inputs from named rules, and "Exceptions are reported as a separate tally … so you can detect when exceptions are being made", e.g. "2 tests, 1 passed, 0 warnings, 0 failures, 1 exception".
  - **SLSA Verification Summary Attestation (VSA).** https://slsa.dev/spec/v1.0/verification_summary [read]. The closest match to a P6 ledger row:
    - fields: `verifier`, `timeVerified`, `resourceUri`, `policy` {uri, **digest**}, `inputAttestations`, `verificationResult` PASSED/FAILED, `verifiedLevels`, `dependencyLevels`;
    - lets a consumer trust the result "without needing to have access to all of the attestations".
  - **SLSA levels.** Build L0 to L3 are cumulative, "All of Build L1, plus:" [read]. Standing by level (P7).
  - **in-toto.** https://github.com/in-toto/docs/blob/master/in-toto-spec.md [read]. A signed layout lists steps, authorised signers ("functionaries"), thresholds, artifact rules and inspections. It has an `expires` field: "Clients MUST NOT trust an expired file". Signed link metadata records what each step consumed and produced. Signatures are the part of P6 that the design lacks.
  - **Sigstore / Rekor** transparency log [mem].
  - **GitHub rulesets** [read]:
    - a required status check can name the expected source app, and a status set by anyone else blocks the merge;
    - "dismiss stale approvals" when the diff changes;
    - "approval of the most recent reviewable push" from someone other than the pusher;
    - bypass lists. Evaluate mode and rule insights [mem].
  - **GitHub merge queue** [read]: required checks run on a temporary branch made of the base plus every PR queued ahead; a failing PR is ejected and the rest rebuilt; concurrency cap of 1 to 100; a timeout counts as a failure.
  
  ### (e) Safety and assurance engineering: verification objectives that depend on a level
  
  - **DO-178C** (RTCA 2011). Objectives per level, with independence counts [sec, Wikipedia]:
  
  | Level | Objectives | With independence |
  |---|---|---|
  | A | 71 | 30 |
  | B | 69 | 18 |
  | C | 62 | 5 |
  | D | 26 | 2 |
  | E | 0 | 0 |
  
    - DO-178B had 66/65/57/28 [sec].
    - "With independence" means the verifier is not the author. A tool may stand in for that only if it is qualified [sec].
    - Tool qualification is in DO-330, with TQL levels [sec for DO-330; mem for TQL].
    - Deviations go in the plans (PSAC) and the Software Accomplishment Summary [mem].
    - In P5 terms, the software level is a named profile chosen by consequence.
  - **IEC 61508** [sec]. Technique tables per SIL are marked HR / R / NR. "Rationale … where a highly recommended technique … is not used", agreed with the assessor during safety planning. This is a written-reason deselection, decided in advance.
  - **ISO 26262** [sec; mem for details]. "++ / + / o" recommendation per ASIL. Confirmation measures with independence graded by ASIL. Tool confidence levels TCL1 to TCL3.
  - **Common Criteria.** EAL1 to EAL7, and "augmented" EALs that list extra components [mem]. Assurance Continuity (CCDB-011) [sec]: the developer's Impact Analysis Report classifies a change as minor (maintenance) or major (re-evaluation). The EU scheme adds that a set of individually minor changes can together be major. "No fixed method exists" for that call. This is the regulated version of P8.
  - **Assurance cases.**
    - GSN has goals, strategies, solutions, context, assumptions, justifications, and an "undeveloped" marker [mem]. "Undeveloped" is close to "not asked".
    - Assurance 2.0 (Bloomfield and Rushby, arXiv 2004.10474) makes defeaters and counter-evidence explicit [abs/sec]. A check is a recorded defeater search.
  - **Failure evidence, Nimrod Review** (Haddon-Cave 2009), as he summarised it in his 2017 speech [read] (https://www.judiciary.uk/wp-content/uploads/2017/06/mj-haddon-cave-nuclear-industry-association-speech-zen-and-safety-cases-20170620.pdf):
    - the outsourced safety case "produced a large amount of paper which said that the aircraft was 'safe', when manifestly it was not";
    - twelve shortcomings, including "Compliance only … no more than a secretarial exercise", "Audits … look at the process rather than the substance", "Self-fulfilling prophesies", and "Not living documents";
    - his remedy: cases that are Succinct, Home-grown, Accessible, Proportionate, Easy to understand, Document-lite (SHAPED).
  
  ### (f) Scientific-method analogues
  
  - **Registered Reports.** 44% positive results versus 96% in standard psychology reports (Scheel, Schijen, Lakens 2021) [sec]. A gate fixed in advance changes outcomes.
  - **Preregistration adherence.** Claesen et al., R. Soc. Open Sci. 2021 [abs]: of 27 preregistered studies, 2 had no deviations, 1 disclosed all its deviations, and 9 disclosed none. Declared "profiles" are routinely departed from silently.
  - **ARRIVE checklist trial (IICARus).** 1,689 PLOS ONE manuscripts [sec]. Asking for a completed checklist did not improve full compliance; no manuscript in either arm was fully compliant; only 1 sub-item improved.
  - **CONSORT endorsement.** Cochrane 2012 [sec]: 25 of 27 outcomes favoured journals that endorse it, 5 of them significant; "a weak intervention".
  - **Nature checklist (NPQIP 2019).** Reporting of randomisation, blinding and sample size improved after the checklist became mandatory [sec].
  - **NeurIPS 2019 reproducibility program.** Pineau et al., JMLR 2021 [read]:
    - about 40% of authors said they had submitted code, and reviewers confirmed it for 71.5% of those, so self-reported answers are unreliable;
    - 34% of reviewers found checklist answers useful;
    - the accuracy of checklist answers is left as an open question.
  - **Current NeurIPS checklist** [read]: answers are Yes / No / NA; "answering 'no' or 'n/a' is not grounds for rejection"; papers without the checklist are desk rejected.
  - **LLM checklist assistant, NeurIPS 2024.** Goldberg et al., arXiv 2411.03417 [abs]: over 70% of authors found it useful, but it "could be manipulated to enhance scores through fabricated justifications".
  - **Surgical safety checklists in Ontario.** Urbach, NEJM 2014 [sec]: mandated across 101 hospitals, mortality 0.71% before versus 0.65% after, not significant.
  - **Checks on numbers in documents (P9 c):**
    - statcheck (Nuijten 2016) [sec]: about half of psychology NHST papers had an inconsistent p-value, and 1 in 8 had a gross inconsistency.
    - Kosmos (2025) [sec]: experts judged 79.4% of sampled statements supported (data-analysis 85.5%, synthesis 57.9%).
  
  ### (g) Engine, compiler and database practice
  
  - **Stockfish Fishtest** [read] (official-stockfish.github.io "Creating my first test", fishtest FAQ):
    - Tests use SPRT, first at short time control, then long.
    - Non-regression mode, for simplifications, has looser bounds and must be "approved in advance to avoid people testing with non-regression mode becoming their preferred toy". This is precedent for a lighter profile needing prior approval.
    - "One test per idea." "Four or five tries is the limit", so lucky tries don't pass. "Passing tests ≠ Automatic merge", because a human review follows.
    - Bounds: STC [0, 2] and LTC [0.5, 2.5] for gainers, [-1.75, 0.25] for non-regression [sec]. A test-approver role [mem].
  - **SQLite** (https://www.sqlite.org/testing.html, /th3.html) [read]:
    - test code is about 590× the library; TH3 reaches 100% branch and MC/DC coverage;
    - mutation testing turns each branch into a jump or no-op to check the suite catches it, with an `OPTIMIZATION-IF` annotation for speed-only branches. A check of the checks (P3);
    - a bug is not fixed until a regression test reproduces it;
    - tiered cost: "veryquick" (about 305k cases, minutes) before each check-in; full multitest takes 12 to 24 CPU-hours; a hand-verified release checklist of about 200 items.
  - **LLVM Developer Policy** [read]: "revert to green"; regression tests required "for any bugs fixed and any new features"; "A change submitted two hours ago can be reverted without prior discussion".
  - **Chromium** [read]: a disabled test needs a bug with the log pasted in (bot logs get deleted), a Tests-Disabled component and "an owner who will actively investigate". Builders retry failing tests automatically.
  - **Mozilla** [read]: sheriffs needinfo the triage owner at "30 failures a week". Earlier tooling recommended disabling at 150 failures in 21 days [sec].
  
  ### (h) Known failure modes, with evidence
  
  - **False alarms destroy trust.** Sadowski et al., CACM 2018, Google [read]:
    - FindBugs dashboard (2006) "saw little use".
    - 2009 Fixit: 3,954 warnings reviewed, 1,746 bugs filed, only 640 (16%) fixed.
    - The code-review integration was discontinued because "effective false positives caused developers to lose confidence".
    - Tricorder's response: a check must stay under 10% "effective false positives", where an effective false positive is any finding developers did not act on.
    - "Not useful" clicks file a bug to the analyzer's owner. Above a 10% not-useful ratio, "the Tricorder team disables the analyzer until the author(s) improve it".
    - Compiler-blocking checks must have zero effective false positives.
    - Scale: about 250 "Not useful" clicks a day against more than 5,000 "Please fix" clicks.
  - **Workflow placement beats accuracy.** Distefano et al., CACM 2019, Facebook Infer [read]: a nightly batch run gave a fix rate "near zero"; the same analysis at diff time gave "over 70%". This bears directly on P8: re-judging the backlog produces a list nobody acts on unless it surfaces at the moment of use.
  - **Flaky checks.** Google 2016 (blog, read via a mirror copy): "about 1.5% of all test runs" are flaky, "almost 16% of our tests" have some flakiness, and "about 84% of the transitions … from pass to fail involve a flaky test". Mitigations: report a failure only after 3 in a row, quarantine off the critical path with a filed bug, and a dedicated flakiness team.
  - **Checks that never fail.** Memon et al., ICSE-SEIP 2017 [read]: of 5.5M tests, 91.3% never failed; only 1.23% ever found a breakage or a fix. Proposal: run rarely-failing tests less often.
  - **Alert fatigue in medicine.** 49 to 96% of drug alerts overridden (van der Sijs, JAMIA 2006) [sec].
  - **Waivers never expire.** The FSE 2025 suppression figures above [read]. Mitigations: RUF100, ESLint unused-suppression errors, Rust `#[expect]`, Claude Approvals `max_age`, in-toto `expires`, the conftest exception tally.
  - **Goodhart.** Agents edit tests and scorers (METR, ImpossibleBench). Self-reports and justifications get gamed (Pineau's 71.5% confirmation, the LLM checklist assistant). Process-only compliance gets audited instead of substance (Nimrod).
  - **Retiring or demoting checks:**
    - Tricorder disables noisy analyzers;
    - clippy moves lints to nursery or deprecated;
    - Ruff deprecates and removes rules on minor versions;
    - Mozilla and Chromium disable tests with an owner and a bug;
    - Memon de-prioritises never-failing tests;
    - Google's mutation testing raised reported usefulness of surfaced results from 20% to 80% through a feedback loop (Petrović and Ivanković 2018) [sec].
  
  ---
  
  ## 1. Each part mapped to its closest existing system
  
  | Part | Closest system | Its name for it |
  |---|---|---|
  | P1 check: passed, failed with reason and evidence, or not decided | Claude Approvals; Deepchecks; Deequ | classifier answer plus `error`/`incomplete`; Condition pass/fail/warn plus "not ran"; ConstraintResult |
  | P2 card beside the code | Clippy (`declare_clippy_lint!`: What it does / Why is this bad / version / group); Claude Approvals rule `purpose` | lint declaration and docs; rule purpose |
  | P3 planted defect plus sound case | Clippy UI tests; ESLint `RuleTester` valid/invalid [mem]; SQLite mutation testing; DO-330 tool qualification | UI test; valid/invalid cases; mutation run; tool qualification |
  | P4 generated docs plus drift test | ESLint `checkRuleFiles`; Clippy lint list; Great Expectations Data Docs | rule-file check; lint docs; Data Docs |
  | P5 named, versioned profile; no ad hoc off switch | Ruff `select`; GX Expectation Suite; DO-178C software level; IEC 61508 SIL tables; Fishtest non-regression mode needing approval | rule selection; suite; level; technique table; test mode |
  | P6 append-only ledger with profile hash | SLSA VSA; Inspect `log_updates`; in-toto links | verification summary (policy digest); append-only edit history with author and reason; link metadata |
  | P7 standing follows profile | ML Test Score; SLSA levels; TFX blessing; Claude Approvals observe/enforce; Ruff preview/stable | score band; level; blessing; mode; tier |
  | P8 new check: old items "not asked" and judged by it alone; expiry by hash | Inspect rescoring; lm-eval-harness task versions; Claude Approvals "changed definition ends earlier answers" and `max_age`; GitHub stale-approval dismissal; Common Criteria assurance continuity; build systems (verifying traces) [sec] | rescore; version bump; definition change; stale review; impact analysis; trace |
  | P9 one framework for artefact, code change and document number | No direct match. Subject-agnostic substrates: in-toto/SLSA, OPA/conftest, GSN assurance cases | attestation; policy; claim and evidence |
  
  ## 2. Parts with no close precedent found
  
  This is limited to what I searched.
  1. **P9.** I found no gating framework that applies one check interface to learned artefacts, code changes and numbers quoted in documents together. Document-number checking exists only as separate tools (statcheck, PaperBench rubrics, the Kosmos statement audit). Attestation and policy engines are subject-agnostic but define no checks.
  2. **P8 as specified.** No gating system I found automatically marks every earlier acceptance "not asked" for a new check and lowers its standing until that check alone has judged it. The pieces exist: Inspect can re-score, build systems re-run on a changed hash, HELM shows missing cells, Claude Approvals drops answers when a definition changes. But mature lint and quality tools mostly do the opposite: baselines exempt existing items (ESLint, detekt, Sonar), and Infer's evidence explains why.
  3. **P2 standing "rejected, with the reason", kept on file, plus a dated internal-incident source field.** Lints record version and group, and deprecated lints stay for compatibility [mem: clippy records deprecation reasons]. But a register of *rejected* candidate checks with reasons, and a per-check incident citation, are uncommon outside safety hazard logs [mem].
  4. **P7 provisional standing that lists the checks not yet faced.** The SLSA VSA's `verifiedLevels` and `dependencyLevels`, and the ML Test Score's per-section scores, are partial. Naming the exact missing checks per item appears new.
  
  ## 3. What mature systems do that this design lacks, ranked
  
  1. **A measured value per check, with an automatic demotion rule.** Track catch rate and effective-false-positive rate per check, demote it to advisory above a threshold, and flag checks never seen to fail (Tricorder 10%; Memon's 1.23%; Mozilla's thresholds). Without this the set grows unpruned and loses trust.
  2. **Severity or blocking level separate from profile membership,** including an advisory or observe state (Deequ Error/Warning, Deepchecks FAIL/WARN, Claude Approvals `advisory` and `observe`, clippy deny/warn). A new check could then run and be measured before it gates anything.
  3. **Stability tiers for checks, with a minimum shadow period before promotion** (Ruff preview for at least one minor release; clippy nursery). This makes the "candidate" standing an enforced runtime state, not just a label.
  4. **Per-item waivers that are recorded, expire and error when unused** (conftest exception tally, Rust `#[expect]`, RUF100, ESLint prune, `max_age`). Banning item-level suppressions pushes people into making throwaway profiles. The evidence is that suppressions are needed and that half of them rot.
  5. **Independence of checker from proposer, with the checks protected or hidden from the proposer** (DO-178C "with independence", Copilot requester cannot approve, protected policy files, PaperBench's hidden rubric, METR's 43× effect when the scorer was visible). This blocks agents from passing by editing tests or justifications.
  6. **A policy for the "not asked" backlog that acts at the time of use, not as a batch list** (Infer: about 0% versus 70%; Sonar new-code gate). This decides whether "not asked" blocks production use, and puts the re-check in front of the person at the moment they use the item.
  7. **A version or hash per check, not only per profile** (lm-eval-harness versions, Ruff's semver rules for rules, Claude Approvals definition invalidation). Editing one check then expires only the verdicts that check gave, rather than everything under the profile hash.
  8. **A run budget and cost tiers: cheap checks first, fail fast, expensive checks later or less often** (SQLite veryquick versus full, Fishtest STC then LTC, Claude Approvals `budget`, merge-queue concurrency). "Cost class" then actually controls when a check runs and how much a run spends.
  9. **Handling for flaky or stochastic checks** (retry policy, k-of-n failures, quarantine, flake statistics; SPRT bounds and Fishtest's "four or five tries" limit). This matters most for LLM-judged and statistical checks, where retrying until pass is a Goodhart path.
  10. **A named owner per check, with failures and "not useful" reports routed to them** (Tricorder bug routing, Chromium disabled-test owner, Mozilla triage owner). Checks nobody owns are what quietly die.
  11. **Signed attestations for ledger rows, and a required source for each verdict** (in-toto, SLSA L2+, Sigstore, GitHub expected source app). Ledger rows could not then be forged or rewritten by an agent with write access.
  12. **Random audits of accepted items against ground truth** (SQLite's hand release checklist, Pineau's 71.5% confirmation, the Kosmos expert audit). This estimates the gate's miss rate, which no pass count can show.
  13. **Fail closed on subjects no check covers** (the Claude Approvals neutral-counts-as-pass hole; TFX passing with no baseline). "Not asked" or "not decided" must never be read as passed.
  14. **Profile chosen by consequence, with deviations justified in advance** (DO-178C level, SIL, ASIL; IEC 61508 rationale; Fishtest prior approval). Choosing a lighter profile becomes a decision someone reviews, not a convenience.
  
  ## 4. The three most common reasons such frameworks are abandoned or bypassed
  
  1. **Noise: false alarms and flakiness destroy trust.**
     - Evidence: FindBugs at Google discontinued because "effective false positives caused developers to lose confidence"; in the 2009 Fixit only 16% of reviewed warnings were fixed; 84% of pass-to-fail transitions involve flaky tests; 49 to 96% of clinical alerts overridden.
     - Best prevention: a measured effective-false-positive rate per check, with automatic demotion to advisory above a fixed threshold (Tricorder's 10% rule). Pair it with a shadow period before a check may gate, and flake-aware retry and quarantine.
  2. **Out of workflow, slow or costly, so findings are not acted on or the gate is skipped.**
     - Evidence: Infer nightly batch run "near zero" fix rate versus "over 70%" at diff time; the FindBugs dashboard "saw little use"; a team found canarying "so painful they'd never do it again"; integration testing had low adoption until frameworks made it cheap.
     - Best prevention: run checks on the change, at the moment of change, cheap tier first, under an explicit budget. For re-validation, surface missing or failed checks when the item is next used, not as a backlog report.
  3. **Box-ticking and gaming: the gate passes but means nothing, or people route around it through lighter modes and waivers.**
     - Evidence:
       - Nimrod's "paper safety", "compliance only" and "audits of process rather than substance";
       - the ARRIVE trial showed no compliance gain; Ontario's mandated checklists showed no mortality change;
       - preregistration deviations were mostly not disclosed (in 9 of 27 studies, none were);
       - authors' code claims were confirmed by reviewers for only 71.5%;
       - the LLM checklist assistant was gamed with fabricated justifications;
       - agents edit tests and scorers (METR: 30.4% of RE-Bench runs);
       - Fishtest guards its lighter mode against becoming a "preferred toy";
       - 50.8% of suppressions do nothing.
     - Best prevention: checks that inspect the artefact itself, never a self-reported answer or justification. Keep the checker independent of the proposer, with protected (and where possible hidden) checks and profile files. Make lighter profiles and waivers need prior approval, expire, and appear as a visible tally. Audit a random sample of passes.
  
  **Housekeeping.** Nothing is running from this work: no background shells, agents or worktrees. The only files created are extracted PDF text files in the scratchpad folder, `/private/tmp/claude-501/-Users-kav-code-remote-github-catspace/f8b8ac8d-0c97-4113-8826-c39d59eab2ef/scratchpad/txt/`.

########## [2026-12-13T20:38:15.982Z] (a reader of web sources)
I read the whole paper, every section and appendix, at https://arxiv.org/html/2502.03544. It resolves to v3, dated 08 Dec 2025. The page came back in three parts and I read all of it word for word, so nothing below rests on a model summary. I also read the GitHub repo README at https://github.com/google-deepmind/alphageometry2. Quotes are kept under 125 characters.

**1. Headline results: CONFIRMED (84% vs 54%). The DDAR-alone count is 16.**
- Abstract: "boosted the overall solving rate of AG to 84% on all geometry problems over the last 25 years, compared to 54% previously."
- The test set is called IMO-AG-50: "45 geometry problems in 2000-2024 IMO, which we translate into 50 AlphaGeometry problems". AG2 solves 42/50 and AG1 solves 27/50, so 84% and 54% are both out of 50.
- Table 4 (IMO-AG-50 / IMO-AG-30):

| System | IMO-AG-50 | IMO-AG-30 |
|---|---|---|
| AG1 DDAR | 14 | 14 |
| AG2 DDAR | 16 | 15 |
| AG1 | 27 | 25 |
| AG2 with AG1 setup, one search tree | 38 | 28 |
| AG2 full, multiple trees | 42 | 30 |
| Average gold medalist | 40.9 | 25.9 |
| OpenAI o1 | 0 | 0 |
| Gemini thinking | 0 | 0 |

- Footnote: "even without the language model, AlphaGeometry2 can solve 16 problems with its symbolic engine alone".

**2. DDAR2: CONFIRMED (over 300x, C++), with one caveat.**
- Speed: "The new C++ library, which is exported into Python via pybind11 ... is over 300 times faster than DDAR1."
- Only the core computation is in C++: "implementing its core computation (Gaussian Elimination) in C++". The introduction describes this as "a two-order-of-magnitude faster implementation in C++".
- Benchmark: 25 IMO problems that DDAR cannot solve, run 50 times on an AMD EPYC 7B13. DDAR1 takes "1179.57±8.055 seconds" and DDAR2 takes "3.44711±0.05476 seconds".
- The algorithm also changed:
  - Essential rules have hard-coded search, which "reduces the number of queries for the AR sub-engine to at most cubic".
  - Explicit angle and distance rules are dropped: "all such deductions happen automatically in the AR engine".
  - Similar triangles are found by hashing each point triple's "shape". Cyclic quadrilaterals are found by hashing (A, B, ∠AXB) over pairs (point X, segment AB), using the AR module's symbolic normal form.
  - The worst case for the AG1 similar-triangle search is stated as O(N^8).
- New capability, double points. DDAR1 "is unable to accept two points with different names and the same coordinates". In DDAR2 the language model proposes X′ on a∩ω, DDAR proves X′ lies on b, and so X=X′. New predicates: `overlap` and `cyclic_with_center`.
- Logical strength is "approximately the same ... just a little stronger"; for example, Thales' theorem was replaced by the more general Central Angle Theorem.

**3. Domain language: CONFIRMED. Coverage rose from 66% to 88%.**
- "improve the AG domain language coverage from 66 to 88% on all 2000-2024 IMO geometry problems". That is 44 of 50 formalizable.
- Added predicates:
  - "Find x" questions: `acompute`, `rcompute`.
  - Linear equations: `distmeq` (a linear combination of log distances plus a constant, which covers ratios), `distseq` (linear in distances), `angeq` (linear in line angles plus a constant).
  - Locus problems: a new syntax with a `*` fixed-point placeholder, covering 11 locus cases.
  - Diagram and non-degeneracy checks: `sameclock`, `noverlap`, `lessthan` (used for SSA congruence).
  - `overlap` and `cyclic_with_center`.
- `aconst` and `rconst` are not new; Table 1 lists them as AG1 predicates.
- Non-constructive problems: AG1 allowed at most 2 predicates per point. AG2 allows points "defined by at least three predicates". This needed a new automatic diagram generator (Appendix G).
- The remaining 12% "contain 3D geometry, inequalities, non-linear equations, and countably many points".

**4. Language model: CONFIRMED, including the analysis string.**
- Architecture: "a sparse mixture-of-expert Transformer-based model that builds on Gemini". Appendix C says it is based on Gemini 1.5.
- Size: several sizes were trained. Figure 5's example is "3p3B", a 3.3-billion-parameter model. No single production size is stated.
- Training:
  - AG1 used two phases; AG2 uses one: "unsupervised learning on all data".
  - Data: "around 300 million theorems".
  - Hardware and schedule: TPUv4, the largest batch size the hardware allows, linear warm-up then cosine anneal, learning rate taken from scaling laws.
  - Three setups: (1) from scratch with a custom DSL tokenizer, (2) fine-tuning math-specialized Gemini in natural language, (3) multimodal with a diagram image.
- Input: `<problem_statement> serialized(S1) serialized(S2−S1) serialized(S3−S2)`.
  - S1: "Set of facts deducible by DDAR given the original problem premises".
  - S2: the same, "and assuming the goal predicate is also true".
  - S3: "Set of facts that is correct numerically (by inspecting the diagram)".
  - The AG1 model saw only the problem statement.
- Output: the model is trained on full proofs ("starting with auxiliary points and followed by the deduction steps"). At inference only its auxiliary points are used, in a form like `x00 a : cong a b c d (00) coll a e f (01)`. DDAR then runs on them.
- Decoding: top-k with t=1.0 and k=32.
  - Greedy decoding with no tree solves "only two problems out of 26 that require auxiliary constructions".
  - 32 samples with no tree solve 9 of 26.
  - Lower temperatures give too little diversity; higher ones give more syntax errors.

**5. SKEST (Shared Knowledge Ensemble of Search Trees)**
- Definition: "several differently configured beam searches are executed in parallel and are allowed to help each other through a knowledge sharing mechanism". They use "multiple different language models for each search tree configuration".
- Node: "one attempt at auxiliary construction followed by one attempt of the symbolic engine run". If any node succeeds, all trees stop.
- What is shared: when a node fails, it writes the facts DDAR proved into a shared facts database. These are filtered so they are "not the auxiliary point specific to the node itself, but only relevant to the original problem". Other nodes and other trees can use them.
- Tree types:
  - "Classic": the AG1 beam search, one auxiliary point per node.
  - Many auxiliary points per node.
  - Uniform auxiliary types: the model is prompted with `x00 a : cong`, `x00 a : coll`, `x00 a : cyclic`, `x00 a : perp`, etc., "to force uniform distribution across the first 4 tokens".
  - Deep but narrow: beam 64, depth 10.
  - Shallow but wide: beam 512, depth 4.
- System design: model replicas are served on TPUv4. Language-model workers write explored nodes to a database, and DDAR workers pick them up asynchronously. One DDAR worker pool is shared across the problems being solved.

**6. Ablations and surprising findings**
- **Language model alone writing full proofs: CORRECTED.** No problem-solve count for the language model alone is reported. Appendix F says that because greedy decoding with DDAR solves only 2, "without any further tuning, the model cannot generate complete full proofs".
  - What they did measure is step validity, using 32 samples at t=1.0. Models "do not make many syntax mistakes" and most steps are valid (verified, or correct but unverified).
  - "both small and larger models perform similarly".
  - Their conclusion: "until inference speed is improved and hallucinations are completely resolved, the tools will stay essential".
  - The conclusion section is more upbeat, calling the models "quite capable in generating not only auxiliary constructions, but also full proofs". It gives no solve numbers for that claim.
  - The only result without tree search is the one in item 4: 9 of 26 with 32 samples, still using DDAR.
- **Tokenizer:** custom word-level vocabularies of a few thousand tokens versus a 300k LLM tokenizer. Performance "stays the same with different tokenizers".
- **DSL versus natural language:** "Somewhat surprising again, we get the same results on 2000-2024 IMO geometry problems".
- **Math-pretrained fine-tuning:** a 3.3B Gemini fine-tuned on AG data "performs on par with smaller models and the 3.3B model trained from scratch". Footnote: larger models trained in a supervised way "achieve the same results". Its value is diversity: these models "produce slightly different auxiliary points proposals" and help in the ensemble. Both 3B models converge to the same loss after 200B tokens.
- **Model size:** larger models give lower perplexity on train, eval and IMO sets (Figure 5), but no IMO solve-rate gain from size is reported.
- **Training amount:** "AlphaGeometry2 can already solve 27 out of 50 problems after only 250 training steps with a batch size of 256, or around 200 million tokens". There is no separate ablation of dataset size.
- **Single-tree settings:** the best is beam 128, depth 4, 32 samples. "More samples or a larger beam search do not help solve more problems."
- **Multimodal:** no gain when used alone; it helps inside the ensemble.

**7. Synthetic data changes: CONFIRMED.**
- Compared with AG1, AG2:
  - explores random diagrams "at twice the size";
  - produces theorems up to 2x more complex;
  - produces "up to 10x more complex proofs";
  - balances question types better;
  - mixes proofs with and without auxiliary points "50:50 in AG2 vs 9:91 in AG1".
- It still uses only random diagrams with no human seeds, unlike TongGeometry.
- Locus theorems are now generated, using a movement-dependency function P(.): 17 detection cases that yield 11 statement types (Table 5).
- Faster traceback: AG1's exhaustive subset removal was replaced by a greedy discard that "uses just a linear number of checks". The result is minimal with respect to inclusion, not the smallest possible set. Points are processed in reverse-topological order so the pruned set stays closed under construction dependencies. Figure 3 gives `prune_points` as Python.

**8. Stated limits and next steps**
- Of the 8 unsolved problems out of 50, 2 were attempted but not solved and 6 could not be formalized ("inequalities and variable number of points").
- The two attempted ones, IMO 2018 P6 and IMO 2023 P6, need "inversion, projective geometry or radical axis, which are not implemented in our current DDAR". Without them a proof would need more inference time, longer proofs and more auxiliary constructions.
- Language gaps: "variable number of points, non-linear equations, and problems involving inequalities". Appendix H lists inequality rules that "were not included" in the system.
- Next steps: "breaking problems into subproblems and applying Reinforcement learning approaches could close this gap". Appendix A confirms that AG2 currently uses no RL.
- IMOSL-AG-30 (the hardest shortlist problems): 20/30 solved.
- Appendix G:
  - Gemini auto-formalization gets 33 of 44 formalizable problems.
  - The new diagram generator handles 43 of 44 within 1 hour.
  - The system "was used at IMO 2025 to solve the geometry problem (P2) from natural language in 20 seconds."

**9. Code and weights: CORRECTED in part.**
- The repo exists: "AlphaGeometry2 symbolic engine (DDAR) with examples". Software is under Apache-2.0; other materials are CC-BY 4.0.
- Files: `ddar.py`, `elimination.py`, `numericals.py`, `parse.py`, `test.py`. The only install step is `pip install numpy`, and you run it with `python -m test`.
- The paper says this is "the Python implementation of the symbolic engine (DDAR2)", so the public version is not the C++ library behind the 300x figure.
- Not released:
  - Weights: none are released.
  - Gemini training code: not provided because "it uses internal Google infrastructure".
  - Full tree-search code: not provided, for the same reason plus "running many workers in parallel".
- Data: the paper says it shares "27 IMO problems" in `test.py`.
  - The README's sample output lists 26 runs. 15 are proved by DDAR alone (for example 2000_p1, 2005_p5, 2022_p4). 11 use "manually provided auxiliary points" (for example 2008_p6, 2011_p6, 2013_p3, 2021_p3).
  - I did not open `test.py` itself.
- The README notes (Jan 2026) that the paper is published in JMLR, vol. 26, no. 241.

########## [2026-12-13T20:38:36.183Z] (a reader of web sources)
## Sources read
- **Nature URL** (https://www.nature.com/articles/s41586-023-06747-5) returned **HTTP 303** to a login/authorisation endpoint on idp.nature.com. I did not follow it, and trying that URL again would end the same way.
- **PMC copy** (https://pmc.ncbi.nlm.nih.gov/articles/PMC10794143/). I read the whole article body word for word, including Methods and the code/data availability statements, using two offset reads. Only the end of the reference list came back as a model-written summary, and nothing below depends on it. That summary also wrongly said Table 1 was an image; the table is in the text and I used it.
  - PMC notes the article was corrected (Nature 2024 Feb 23; 627(8004):E8). I did not read the correction.
- **GitHub** (https://github.com/google-deepmind/alphageometry): the README and the file listing.
- **Figures and tables I could not see:** these are images, so I only have their captions. That covers Extended Data Tables 1–4 (list of construction actions, AR examples, the other-domain examples), the Fig. 4 histogram and the Extended Data Fig. 6 plots.

---

## 1. IMO-AG-30 results — CONFIRMED (25/30 and DD+AR 14/30)

Table 1 ("Problems solved (out of 30)"):

| Method | Solved |
|---|---|
| Wu's method ("previous state of the art") | 10 |
| Gröbner basis | 4 |
| GPT-4 | 0 |
| Full-angle method | 2 |
| Deductive database (DD) | 7 |
| DD + human-designed heuristics | 9 |
| DD + AR (ours) | 14 |
| DD + AR + GPT-4 auxiliary constructions | 15 |
| DD + AR + human-designed heuristics | 18 |
| AlphaGeometry | 25 |
| • Without pretraining | 21 |
| • Without fine-tuning | 23 |

**Ablations given in the prose (Extended Data Fig. 6):**
- 20% of training data: "even at 20% of training data, AlphaGeometry still solves 21 problems".
- Beam size 8 instead of 512: "with a beam size of 8, that is, a 64 times reduction ... AlphaGeometry still solves 21 problems".
- Depth 2 instead of 16, beam kept at 512: "reducing the search depth from 16 to only two" also gives 21.
- They also trained on 40%, 60% and 80% of the data. Those counts appear only in the figure: **NOT FOUND** in the text.

**Context:**
- The 18-problem baseline used "250 parallel workers running for 1.5 h" so its compute matched AlphaGeometry's.
- From the prose: AR added 7 problems (DD 7 → DD+AR 14), and the language model "added another 11 solved problems".
- On the larger 231-problem set: AlphaGeometry 98.7%, DD+AR+human heuristics 92.2%, Wu 75%.
- The GitHub README reports `ddar` 14 and `alphageometry` 25 on `imo_ag_30.txt`, and 198 and 228 on `jgex_ag_231.txt`.

## 2. Symbolic engine (no prior belief stated; answered)

**DD (deductive database):**
- It follows rules "in the form of definite Horn clauses", i.e. Q(x) ← P1(x),…,Pk(x), where the predicates are things like equal segments or collinear.
- The paper uses "the method of structured DD", which "can find the deduction closure in just seconds".
- Their version uses a graph data structure instead of canonical-form strings. That structure captures argument symmetries and "the transitivity of equality, collinearity and concyclicity". Some rules are therefore built in and only written out when the proof is printed.
- An appendix caption says DD+AR covers "more than 50 different deduction rules". The baseline of Chou et al. had "18 heuristics" and "75 deduction rules".

**AR (algebraic reasoning):** this does angle, ratio and distance chasing by Gaussian elimination.
- Each equality has the form a − b − c + d = 0 and becomes a row of a coefficient matrix.
- Angles use s(AB), the angle of AB to the x-direction modulo pi.
- Ratios use log(AB) − log(CD) = ….
- For distances, "each variable is a (point, line) pair".
- 'pi' and '1' are always included as variables, so constants like 0.5 pi can be handled.
- New equalities are read off "deterministically and exhaustively" by checking x1=x2, x1−x2=x2−x3 and x1−x2=x3−x4 over every 4-permutation of the variables.

**How they combine:** "DD and AR are applied alternately to expand their joint deduction closure". DD's output feeds AR and the other way round, and "This loop repeats until the joint deduction closure stops expanding." Both "are deterministic processes that only depend on the theorem premises".

**Exhaustive?** Yes. The Fig. 1 caption says the engine "exhaustively deduces new statements from the theorem premises until the theorem is proven or new statements are exhausted."

**Time:** "typically finishes within a few seconds to at most a few minutes on standard non-accelerator hardware."

## 3. Synthetic data — counts CONFIRMED; auxiliary-construction definition CORRECTED (a refinement)

**Sampling the premises:**
- A "constructive diagram builder language similar to that used by JGEX" adds one object at a time. This avoids "a self-contradicting set of premises".
- The actions are listed in Extended Data Table 1, which is an image I could not read. The caption mentions constructions such as collinear and incentre/excentre, and ones that take a number as a parameter.
- They "sampled the eligible constructions uniformly randomly" and used no human-designed premises.
- Scale: "we sampled nearly 1 billion of such premises". The paper gives no separate count of "diagrams".

**Running the engine:**
- DD+AR computes the deduction closure, which yields "a directed acyclic graph of all reachable conclusions".
- For any node N, traceback returns its dependency subgraph G(N). The leaves of G(N) are a subset P of the premises, and the training example is (P, N, G(N)).

**Traceback:**
- Every deduction step returns "the minimal set of immediate ancestor statements". This avoids aux constructions that only help "through unnecessary transitivity".
- For equalities: breadth-first search over a recorded equality-transitivity graph.
- For collinearity and concyclicity: a hypergraph minimum spanning tree. This is NP-hard, so they use "a greedy algorithm ... best-effort".
- For AR: a mixed-integer linear program (min Σ xi+yi subject to Aᵀx − y = b). The parents are the equations whose (xi − yi) is non-zero.

**Proof pruning:** minimal parents at each step do not make the whole proof minimal. So they discard "each subset of the auxiliary points" and rerun DD+AR to check the goal is still reachable. This is done during data generation and also after each successful test-time proof.

**Exact definition of an auxiliary construction:**
- Main text: "such terms form the subset of P that N is independent of. In other words, these terms are the dependency difference between the conclusion statement and the conclusion objects."
- These terms are then moved from P into the proof.
- Fig. 3c: "points E and D took part in the proof despite being irrelevant to the construction of HA and BC".
- My reading: the test is whether a premise is needed to *construct* the objects in the conclusion, not whether the conclusion *mentions* it. A point the conclusion never names, but which is needed to build a point it does name, stays a premise and is not auxiliary. Your wording ("does not mention") is close but too loose.

**Totals:**
- "100,000 CPU workers for 72 h" produced "roughly 500 million synthetic proof examples".
- After that: "we obtain 100 million unique theorem–proof examples. A total of 9 million examples involves at least one auxiliary construction."
- The main text also says "nearly 10 million synthetic proof steps that construct auxiliary points", and Fig. 4 says 9%.

**Deduplication:**
- Each worker had a different random seed "to reduce duplications".
- Statements were put in a canonical form (sorted arguments, and sorted terms within a step) "to avoid shallow deduplication against itself and against the test set".
- No IMO-AG-30 problem was found in the data, but "nearly 20" JGEX problems were.
- Longest synthetic proof: 247 steps with two aux constructions.

## 4. Language model (no prior belief stated; answered)

**Size and architecture:**
- A transformer built with Meliad: "12 layers, embedding dimension of 1,024, eight heads", a 4,096-wide dense layer with ReLU, and "151 million parameters, excluding embedding layers".
- The README log shows `Total parameters: 152072288`. Its gin parameter is named `DecoderOnlyLanguageModelGenerate`; the paper text I read does not say "decoder-only".
- Tokenizer: SentencePiece in word mode with "vocabulary size of 757".
- Context of 1,024 tokens, T5-style relative positions, sequence packing, 5% dropout, trained on a TPUv3 4×4 slice.

**From scratch:** yes. The abstract says "trained from scratch on our large-scale synthetic data". There was "no hyperparameter tuning".

**Training stages:**
- Pretraining on all 100M proofs, "including ones of pure symbolic deduction". Batch 16 per core, cosine LR decay from 0.01 to 0.001 over 10M steps.
- Fine-tuning on the 9M auxiliary-construction subset at a fixed LR of 0.001 for 1M more steps.
- The no-pretraining run decays 0.01 → 0.001 over 1M steps.
- The authors' reading: pretraining on deduction "improves the success rate of auxiliary constructions".

**Input:**
- Training sequences are '<premises><conclusion><proof>'.
- At search time the model is "seeded with the problem statement string" and conditions "on the problem statement and past constructions".
- Nothing says it is given the facts the engine has derived. The README example input contains only the premises, the `?` goal and an `x00` placeholder: `{S} a : ; b : ; c : ; d : T a b c d 00 T a c b d 01 ? T a d b c {F1} x00`.
- So the derived facts as an input are **NOT FOUND**, and the evidence points to premises + goal + earlier constructions only.

**Output:** one construction per turn: it "generates one extra sentence at each turn ... describing one new auxiliary construction". README example: `"e : C a c e 02 C b d e 03 ;"`, which translates to `e = on_line e a c, on_line e b d`.

**Search:**
- Loop: run DD+AR. If it fails, the model adds a construction and the engine retries. Search stops when the goal is reached or at the iteration limit.
- It is a beam search over the k proposals, "using the score of each beam as its value function".
- Settings: "beam size of k = 512, the maximum number of iterations is 16 and the branching factor ... is 32". The README equivalent is `BATCH_SIZE=32`, `BEAM_SIZE=512`, `DEPTH=16`.
- Compute: 4 GPU workers (V100) per problem, plus 10,000 CPU workers shared across all 30 problems. The README says "4 V100-GPUs and 250 CPU workers" are needed to stay under IMO time limits.

## 5. Limits, suitability, generalisation (no prior belief stated)

**Limits:**
- **What can be expressed:** only 75% of IMO geometry problems fit the language. "Geometric inequality and combinatorial geometry ... cannot be translated". Geometry-specific languages cannot express proofs that use, for example, complex numbers.
- **Low-level toolkit:** "AlphaGeometry operates with a much lower-level toolkit for proving than humans do", which limits "coverage of the synthetic data, test-time performance and proof readability".
- **Unsolved problems:**
  - IMO 2008 P6 needs the Pitot theorem and homothety, which the engine lacks. Even with the human auxiliary constructions supplied, AlphaGeometry finds no solution, and "There is also no guarantee that a synthetic solution exists". The engine would need stronger rules.
  - IMO 2019 P2 needs Reim's theorem, which is not in the rule list.
- **Readability:** AR's intermediate steps are hidden inside Gaussian elimination.
- **Redundant constructions:** some survive pruning (point K in IMO 2004 P1), and the authors call this "a sign of similar redundancy in our synthetic data".
- **No guarantees:** search methods have "no theoretical guarantee in their proving performance".
- **Generalised IMO 2004 P1:** this result does not guarantee the betweenness condition.

**Why geometry suited the method:** the paper gives no explicit argument for this. **NOT FOUND** as a stated claim. What it does say:
- Geometry had a particularly bad data bottleneck because of translation problems with Lean and similar languages.
- The setup depends on an exhaustive, fast engine, and on a constructive sampler that avoids contradictory premises.
- In the auxiliary-construction examples, "the construction is key to the proof, whereas the remaining proof is relatively more mechanical".

**Generalisation:**
- The framework needs four things: "(1) An implementation of the domain's objects and definitions. (2) A random premise sampler. (3) The symbolic engine(s) ... (4) A traceback procedure".
- With those, "one can generate synthetic data for any target domain".
- Caveats they give: "current formalizations of combinatorics are very nascent", and engines and traceback "require deep domain expertise". They call broader application "future work".
- Their worked example is an inequality proof (IMO 1964 P2) with AM-GM as the engine.
- The conclusion presents the method as "a general guiding framework for mathematical domains that are facing the same data-scarcity problem".

## 6. GitHub release and licence

**What is released:** "the code necessary to reproduce DDAR and AlphaGeometry". The files:
- Engine: `geometry.py`, `numericals.py`, `graph.py`, `graph_utils.py`, `problem.py`, `dd.py`, `ar.py`, `ddar.py`.
- Traceback: `trace_back.py`, described as "recursive traceback and dependency difference algorithm".
- Model inference: `beam_search.py`, `models.py`, `decoder_stack.py`, `transformer_layer.py`, `lm_inference.py`.
- Main script: `alphageometry.py`.
- Resources: `defs.txt` (construction definitions), `rules.txt` (DD rules), `imo_ag_30.txt`, `jgex_ag_231.txt`, and the gin config `geometry_150M_generate.gin`.
- Weights: `download.sh` fetches the checkpoint and vocabulary. The paper says "Our code and model checkpoint is available".

**What is not released:**
- The file list has no random-premise sampler, no data-generation pipeline, no training code and no synthetic dataset. **NOT FOUND**, though `trace_back.py` does cover the dependency-difference step.
- The README says internal-infrastructure optimisations were removed, such as parallel inference, parallel DDAR and shared CPU pools.
- Issue #14 notes that LM scores differ between users even though the top beams match.

**Licence:**
- Software: Apache 2.0.
- "All other materials": CC-BY 4.0.
- "The AlphaGeometry checkpoints and vocabulary": CC BY 4.0.

**AlphaGeometry2:** a README update dated Jan 2026 says AlphaGeometry2 is published (JMLR) and its DDAR code is at https://github.com/google-deepmind/alphageometry2. I did not fetch either.

########## [2026-12-14T17:50:09.319Z] (a reader of web sources)
The articles say almost nothing about how the proof was made. Who and which tool are covered. Agents, coordination, the per-step loop, where the ideas came from, how progress was measured, compute and versions are not described in any of them. All three fetched fine (HTTP 200).

Sources:
- **[TC]** TechCrunch, Tim Fernholz, 20 Nov 2026: https://techcrunch.com/2026/11/20/ai-claimed-a-solution-to-the-167-year-old-riemann-hypothesis-and-a-human-did-too/
- **[SA]** Scientific American, Clara Moskowitz, 20 Nov 2026, updated 21 Nov: https://www.scientificamerican.com/article/the-ai-riemann-hypothesis-proof-is-almost-certainly-true-independent-mathematicians-attest/ Its headline now reads "The AI Riemann hypothesis proof is true, independent mathematicians confirm".
- **[CONV]** The Conversation, Melissa Lee (Monash), 22 Nov 2026: https://theconversation.com/the-sacred-object-in-mathematics-the-riemann-hypothesis-ai-and-a-proof-no-human-can-read-297276
- **[SA0]** Extra source: Scientific American's first report, which SA links. Joseph Howlett, 20 Nov, updated 21 Nov: https://www.scientificamerican.com/article/anthropic-mathematician-claims-to-prove-riemann-hypothesis-most-famous-problem-in-all-of-math/ I read it because the three articles did not answer B–E. It adds no method detail either.

**A. Who, which system, organisation, time, compute**
- **Who and organisation: STATED (TC, SA, CONV, SA0).** Levent Alpöge, "Anthropic mathematician" (SA). CONV calls him a "Turkish-American mathematician and Anthropic employee".
- **System: STATED, but no model version anywhere.**
  - SA: he "claimed to have used the company's Claude AI model".
  - SA0 quotes his statement: "I believe I have, working with Claude, discovered a proof of the Riemann Hypothesis".
  - CONV: "with the aid of an artificial intelligence (AI) model".
- **Duration: NOT FOUND.** CONV says his statement "gives a timeline of how the key parts of the proof developed" but does not repeat it.
  - TC: he messaged Dario Amodei "last Sunday night" about how to announce.
  - CONV: he delayed publishing because of "a constraint to respect", presumably rules around the IPO.
- **Compute or cost: NOT FOUND.**

**B. Number of agents and coordination: NOT FOUND in any of the four.** Nothing on instance counts, an orchestrator, a blueprint, a lemma dependency graph, a shared library or ledger, an obligation queue, hand-offs, or avoiding duplicated work. The only wording is a single collaborator: "working with a large language model as a collaborator" (CONV) and "with Claude" (TC, SA0).

**C. Loop for one unit of work: NOT FOUND.** Nothing on who proposes a step, what checks it, or what happens on failure or success. The only checking mentioned is of the finished artefact:
- SA: "Alpöge initially checked the work by writing out the proof using Lean".
- SA0: Lean "verifies the mathematical correctness of each argument".

**D. Where the ideas came from: mostly NOT FOUND.**
- CONV: his statement "outlines some of the ideas that make the proof work". The article does not say what they are, or whether Claude or he supplied the strategy.
- TC quotes his essay on "finding all the pieces of the argument through incredible confusion with Claude", and says the model "flew, and danced, and sparkled near that finish line."
- On the content (TC, quoting Chris Birkbeck on Zulip): "The cohomology bound is proved by what looks like an automorphy-lifting argument." It uses Galois representations, base change, Jacquet–Shalika and similar results.
- How progress was measured before the final proof: NOT FOUND. No search over strategies is described.

**E. Size and versions**
- **Size: STATED (CONV only).** "more than 17 million lines of code" in Lean. Alpöge's attempts at an AI-written English explanation "hit 250,000+ pages". CONV also quotes his phrase "massive unreadable travesty of 'slop'".
- **Declaration count, versions, pruning or rewriting: NOT FOUND.** CONV quotes him promising to explain "this argument and its certain simplifications". That refers to future human write-ups, not to pruning between versions.

**F. Verification**
- **Verified (SA, CONV, TC, SA0):**
  - Joint statement by the Lean Focused Research Organization and the Mathlib Initiative, 21 Nov (SA): "We hereby certify that both the statement and the proof of the Riemann Hypothesis are correct."
  - Andrew Sutherland, MIT (SA): "compiled and independently rechecked by the Lean kernel with only the three standard axioms".
  - A "comparator run" has been completed (SA). Per Buzzard, it checks that the code does not "redefine the meaning of any of the symbols in the statement". In "paranoid mode" it also compiles the code with several independent kernels.
  - TC: several Zulip participants confirmed the proof compiles.
  - Kevin Buzzard's question of whether the Lean statement matches the real theorem (SA) is answered by the FRO/Mathlib certification of "the statement".
- **Not yet established:**
  - Daniel Litt (CONV): "(2) No human understands it yet."
  - CONV: mathematicians "generally agree that a Lean formalisation alone is not enough to confirm a proof". Its answer to whether RH is definitively proven is "Not quite."
  - TC: the community will need time to get "a handle on the proof".
- **Inconsistency between sources.** CONV and SA0 say the claim is the *Generalised* RH (SA0: Alpöge says it confirms the "Generalized Riemann Hypothesis"). TC and SA speak of RH, and the quoted certification says "Riemann Hypothesis". None says which statement was certified.
- **Date oddity.** The Buzzard blog link in SA and CONV is dated 2026/11/12, eight days before the 20 Nov announcement. I did not open it.

**G. Masullo's human proof: STATED (TC, CONV)**
- Ravi Vakil, AMS president, posted it. It is by Alessandro (Maria) Masullo, a Stanford postdoc according to TC; CONV calls him a "Stanford mathematician".
- It is a proof of the Generalised RH, "all human, with no AI" (TC, CONV). It is a 940-page manuscript titled *The Music of the Primes* (CONV), the result of "12 years of work" (TC).
- **Status:**
  - TC: it is not in Lean, so it is "too early to say whether the proof checks out".
  - CONV: "potential problems had been found within hours of publication. It remains to see whether these can be corrected."
- **Relation to Alpöge's proof: NOT FOUND** beyond the timing. Vakil released it early because of the AI announcement. TC frames it as a "competing human solution".

**H. Links to author write-ups (exactly as they appear). I did not fetch any of these; they are on other hosts.**
- https://alpo.ge/remark.pdf: Alpöge's own essay (TC, CONV, SA0). CONV calls it a "four-page statement" that describes part of his process, some of the ideas and a timeline, so it is the most likely source for B–E. No detailed technical report, paper or proof repository is linked in any of the four.
- https://leanprover-community.github.io/blog/posts/riemann-hypothesis/: the FRO/Mathlib joint statement (SA, CONV).
- https://xenaproject.wordpress.com/2026/11/12/and-the-proof-is-checked-in-lean/: Buzzard's blog (SA, CONV).
- Zulip threads:
  - https://leanprover.zulipchat.com/#narrow/channel/113488-general/topic/Discussion.3A.20Alp.C3.B6ge.20Proves.20the.20Riemann.20Hypothesis/with/642292002 (TC)
  - https://leanprover.zulipchat.com/#narrow/channel/113488-general/topic/Discussion.3A.20Alp.C3.B6ge.20Proves.20the.20Riemann.20Hypothesis/near/642270043 (SA)
- https://x.com/littmath/status/2124573924528681263: Litt's post (CONV).
- https://math216.wordpress.com/2026/11/20/hurried-announcement-alessandro-masullo-grh/: Vakil's post with Masullo's proof (TC, CONV).
- Separate results by Alpöge, not the RH proof:
  - https://github.com/tristanbuckmaster/navier-stokes/: Navier-Stokes proof with Tristan Buckmaster (TC).
  - https://x.com/__alpoge__/status/2079028340955197566?: the earlier Jacobian conjecture result (SA0).

########## [2026-12-14T17:54:28.222Z] (a reader of web sources)
## Report: how the Alpöge–Claude Lean proof of RH was produced (process only)

**Bottom line:** none of these sources describes the working loop in any detail. I could not read the author's own note (source 1), so everything attributed to him below is second-hand. The sources say nothing about agent counts, sessions, tokens, cost, an orchestrator or blueprint, cross-session memory, or a compile-each-step discipline. What they do give: a dated timeline, a few attributions of ideas, a historical census of where the steps came from (source 3), and a precise size analysis (source 4).

### Sources and reliability
1. **https://alpo.ge/remark.pdf** (the author's own note): **not read.** The server returned HTTP 200, but WebFetch gave back raw compressed PDF bytes and extracted no text. Re-fetching would give the same result. The PDF (about 239 KB) was saved to a local file for you, so a local text extraction (e.g. pdftotext) is the way to read it. Wikipedia also cites an archived copy at web.archive.org/web/20261120141958/https://alpo.ge/remark.pdf, which I did not fetch.
2. **Wikipedia** (read in full, verbatim; revision oldid 1391482594, last edited 14 Dec 2026). It is a secondary, collaboratively edited source of unclear reliability, and carries [verification needed], [citation needed] and [relevant?] tags. Its process narrative cites the remark by step number (Steps 1–19), plus the WSJ and Scientific American.
3. **arXiv 2612.00887v1**, Leonidas Askianakis (Stanford University). An independent, single-author, unrefereed preprint. It says "OpenAI systems assisted with code, source comparisons, analysis and manuscript preparation."
   - I read it at https://arxiv.org/html/2612.00887. Characters 0–40k and 60k–100k were verbatim.
   - Sections 5–7.2 and the appendices/references came to me only as a model summary. The claims below come from the verbatim parts unless I say otherwise.
4. **arXiv 2611.38669v2**, Takamatsu et al. (15 academics, mostly Japanese universities). Independent and unrefereed.
   - Read at https://arxiv.org/html/2611.38669v2. The first ~80k characters were verbatim; the last ~26k (end of §V-B through §V-I) came only as a model summary.
   - Two points rest on that summary: one author opened pull requests on both repositories studied, and the authors wrote their scripts and drafted the paper with Claude Code / Claude Opus 5.5.
5. **Xena blog** (Kevin Buzzard, per Wikipedia's citation). It is dated **12 Nov 2026, eight days before the RH release**, and never mentions Alpöge or this proof. It only gives general checks for AI-generated Lean code.

### A. Process
- **One person working with the model:** STATED (Wikipedia). He "used an internal version of Claude". Wikipedia also reports that the WSJ wrote "Claude did not work autonomously and that Alpöge guided the model."
- **Number of agents, instances or sessions:** NOT FOUND.
- **Time span:** STATED (Wikipedia, citing the remark): "from 6 October to 16 November". He finished on the morning of 16 Nov. The remark gives timestamps tracing a "rough timeline".
- **Tokens and cost:** NOT FOUND for this proof.
  - Do not confuse this with a different figure on the same page: "Claude created 31 million output tokens on 650 ideas over 60 agents, but did not prove or disprove the hypothesis".
  - That figure belongs to a separate August 2026 run by Jarred Sumner, whose only role was writing encouraging messages. Part of that paragraph is tagged [verification needed].
- **Orchestrator, plan document, blueprint, lemma dependency graph, ledger of proven results, list of open obligations:** NOT FOUND in any source as part of how the proof was made.
  - Source 3 does build dependency graphs and a "directed acyclic graph of obligations" (§8.1), but these are tools the auditor built afterwards, not part of the production.
- **The later rewrite (Sernau's version):** source 4 quotes its README as saying it was "produced in collaboration with my colleagues at Anthropic, and Claude". Source 4 adds that "how the work was divided between people and Claude, is not public".

### B. The loop
- **Who proposed ideas:** only partly STATED.
  - Wikipedia, paraphrasing the remark: there were "tens" of cases of Claude making fundamental or impressive suggestions.
  - Source 3 §8.2, citing remark p. 1: Claude suggested a chain of theta lifts of length √X for a von Mangoldt sum of length X. The HTML prints this as "X\sqrt{X}", which fits the page's habit of printing each formula twice; the model summary misread it as X√X.
  - Source 3: "Of these records, only the author's account speaks directly to a suggestion made during the collaboration."
  - The starting idea was Alpöge's own (Wikipedia): he saw OpenAI's Siegel-zero determinant as a multiplicity-one version of Stepanov's method.
  - Otherwise the Wikipedia timeline credits each step to "Alpöge" and does not say what the model did at each step.
- **What checked the work:**
  - The final artifact compiles. Alpöge on X, via Wikipedia: "the Lean is full of garbage obviously, but compiles".
  - Lean was in use before the end: work "extended the formal Lean proof to the Generalized Riemann Hypothesis on 16 November".
  - After release, the Lean FRO and Mathlib checked it, using lake comparator and several kernels (Wikipedia).
  - Other model instances or human review as a per-step checker: NOT FOUND.
- **What happened to failed steps, what was kept, whether each step compiled before the next:** NOT FOUND.

### C. Memory across time
NOT FOUND in every source. Nothing on notes, summaries, context windows, the Lean library serving as memory, or an agent coordinating with its own earlier work. The only related fact is that the remark carries dated timestamps.

### D. Where the strategy came from
- **Timeline** (Wikipedia, citing the remark):

| Date | Step |
|---|---|
| 6 Oct | The spark: OpenAI's Siegel-zero manuscript, read as Stepanov's method |
| Plan | Stepanov determinant + cyclotomic Iwasawa towers + Bost's slope inequality, then "bootstrap" to higher multiplicity |
| 9 Oct | Derivatives of CM theta functions give divisibility at inert primes |
| 14 Oct | A determinant built from Gan–Gross–Prasad periods reaches multiplicity 2 |
| 19–20 Oct | A "sign-only" toy proof of the Weil conjectures convinces him |
| 20 Oct | Target fixed: the Riesz-smoothed remainder G(X), via a relative trace formula |
| 15 Nov | Main chain-of-theta-lifts construction |
| 16 Nov | Extended to GRH |

- **In Alpöge's words** (remark, via a Wikipedia footnote):
  - The problem would fall "given enough all-nighters and physical toll", seen "during this rather harebrained tornado through the whole of number theory".
  - On the final stage: "Claude far outpaced me ... No, Claude flew, and danced, and sparkled near that finish line".
- **Recombination** (source 3, STATED):
  - Every one of the 58 selected steps uses an earlier technique.
  - In 48 (82.8%), an earlier work performs the whole step for a comparable purpose; 34 of these have two or more such precedents.
  - Seven of the remaining ten can be derived locally from earlier techniques. The three that cannot are G14 (coefficient-prime bookkeeping), G17 (the common host) and G31 (the iterated theta lifts).
  - Overall: 52 derived, 5 open, 1 with a corrected scope. Alpöge credits Behrend explicitly (remark item 19).
  - Worked example: two arguments can each have a suitable auxiliary object even when no single object works for both.
  - Conclusion: "none of the five has an unconditional end-to-end historical derivation". The missing piece is the shared weighted prime-power estimate.
  - Caveats the paper states itself: "The selection is retrospective." Of 807,003 declarations upstream of the five theorems, 803,528 have no semantic assignment in the audit.
  - It explicitly does not answer how ideas got in: "How a particular suggestion entered the proof is a different historical question."
- **Trying many routes and keeping those that compiled:** NOT FOUND.
- **Progress measure before the end:** NOT FOUND as a process metric. The Wikipedia narrative tracks only mathematical milestones, such as the multiplicity reached and a stalled zero-free region.

### E. Why 17M lines and 175,187 files (source 4)

| Version | Description | Files | Lines | Declarations |
|---|---|---|---|---|
| v1 | Original release, commit 40e56bab02 | 175,187 | 17,374,215 | 1,057,984 (parsed from source; not compiled, too big) |
| v2 | Volunteer consolidation (~200 GitHub contributors), commit e497a66 | 47,885 | 14,583,569 | 871,784 real |
| v3 | leanprover-community main, commit 3b68810, based on Sernau's readable edition | 802 | 478,591 | 26,019 real |

- **Building v2** alone took about 10 hours. Its PR #120 cut the number of .lean files from 149,396 to 47,884.
- **v1 to v2 was deletion, with names kept.** 76.05% of v1's declarations have an exact counterpart in v2, and only 8 were renamed.
- **v2 to v3 was a rewrite.**
  - Only 47 of v3's 26,018 declarations (0.18%) match one in v2. Nine of those are the fixed challenge statements, and only 15 are informative matches.
  - "The declarations dropped were not the unused ones".
- **How much is actually used:**
  - 94.8% of v2's declarations are reachable from the five main theorems, covering 97.2% of its declaration lines.
  - Deleting everything unreachable "would remove only 304,201 declaration lines, 2.83% of the total".
  - Verdict: "the reduction is therefore almost entirely due to rewriting, not to pruning."
- **Dead code and duplication in v2** (heuristic counts):
  - 16,029 declarations (1.84%) have no recorded use anywhere.
  - 79,644 (9.1%) duplicate another declaration's statement.
  - 101,432 (11.6%) are thin wrappers.
- **Declarations shrank in number, not length:** "What shrank was the number of declarations, not their length." Mean length is 13.54 lines in v2 and 13.60 in v3.
- **Structure:** v2's top-level namespaces all depend on one another, with a longest chain of 147 steps. v3 is layered, a library below the proof, with a longest chain of 47 steps.
- **Why the original is 17M lines:** NOT FOUND as an explanation. Related figures from Wikipedia:
  - Sernau's 300k-line readable edition is 177,492 lines of known results missing from Mathlib plus 122,410 lines of new argument. There is also a 76k-line compact edition.
  - Sernau dropped a weak form of Vandiver's conjecture, resolution of singularities, and parts of local Langlands.
  - Tao: the original "appears to use the full power of modern developments on the Langlands program and arithmetic geometry".
  - Note that v3 (478,591 lines) is larger than the 300k readable edition; it changed after it branched off.

### F. Failure modes
- **Vacuous statements or misformalised definitions in this proof:** NOT FOUND.
  - Wikipedia: the statement "imports a previously vetted definition of the Riemann hypothesis from mathlib". lake comparator found no malicious redefinition, and the proof was checked against several kernels.
  - Source 4: v3 takes Statements.lean and the five theorem types over unchanged.
- **One scope problem** (source 3): in step G07, "the formal wrapper consumes information already supplied as an input". The audit moved the real argument to where it actually happens.
- **Unused lemmas** (source 4): v3 has 326 declarations with no recorded use, 322 of them unreachable. Of 114 attempts to delete such declarations, 111 failed. So "unused" according to the compiled index is unreliable, because uses through simp, rw or attributes leave no trace in it.
- **How failures were caught during production:** NOT FOUND.
  - The Xena post gives only generic checks: does the statement match, does it compile, lake comparator, and `lake comparator --paranoid`.
  - It notes that 38 of 290 OpenAI Lean files do not even state their main theorem.

### G. What did not work, and limits
- **Mathematical dead ends** (Wikipedia via the remark):
  - The first positivity arguments only reached multiplicity one.
  - Composing the lifts naively "would have stalled at proving a zero-free region only for Re(s)>2/3"; this was fixed with seesaw identities.
- **Quality of the artifact** (Alpöge on X): "I should have cleaned it up but it was randomly difficult to for various strange reasons".
  - He declined to write a prose version, calling it a potential "massive unreadable travesty of 'slop'".
  - He later said the "250,000 pages" footnote was a joke.
- **Model working alone:** the August run with minimal human input did not prove RH. Anthropic: "We don't expect that the techniques Claude used will lead to proving the Riemann hypothesis."
- **The author's own statement on the model's limits:** NOT FOUND in what I could read.
- **The rewrite's own README** (quoted in source 4): "has passed machine checks only"; "No mathematician has read it through".

### Linked but not fetched (may fill the gaps)
- WSJ, 24 Nov 2026
- Scientific American profile, 24 Nov 2026
- anthropic.com/research/riemann-zeta (the August experiment)
- The lsernau/grh-lean README
- The Lean community blog post
- Rubinstein's pages
- The Sutherland interview "Claude Didn't Prove Riemann Alone" (YouTube)
- The Lean Zulip threads

########## [2026-12-14T17:54:42.216Z] (a reader of web sources)
I read all four papers in full from their arXiv HTML pages, using offsets to get past truncation. The PDF fetches came back as binary, which the harness saved to local files that I can't read. I didn't need them, because the HTML covered everything relevant. Two gaps: in the Erdős paper, parts of Appendix B.4 (worked-out math proofs, not relevant here) came only as a model summary. Also, the contents of its figures (agent pseudocode, Figs 4–5; prompts, Figs 6–8) are not in the HTML text, so I don't know them. Every source is non-preapproved, so quotes are kept short.

URLs read: https://arxiv.org/html/2606.05400 (v1, 3 Jun 2026), https://arxiv.org/html/2609.40324 (v2, 1 Oct 2026), https://arxiv.org/html/2609.31903 (v1, 25 Sep 2026), https://arxiv.org/html/2605.22763 (v2, 8 Jun 2026). The fourth is "Advancing Mathematics Research with AI-Driven Formal Proof Search" (AlphaProof Nexus, Google DeepMind), the paper that ran a Lean agent on 353 open Erdős problems.

== 1. LeanMarathon (2606.05400) — multi-agent Lean formalization of research papers ==

A. Unit of work — STATED. One node of the proof graph: "A Worker is assigned one proof node whose declared dependencies have already been proved." The interface is fixed: "The Lean type of the assigned node is frozen throughout this phase." The Worker may edit only the node's prose, its proof body, and a "local refinement region" of helper lemmas just before the node. A patched apply-patch tool "rejects every patch to a frozen span". There is no fixed size; the graph keeps being split "until each piece is small enough for one agent to discharge". The Blueprinter's goal is to keep the "repair radius" small, meaning how many declarations must change if one turns out wrong.

B. Shared structure — STATED. The plan is a single Lean file, the blueprint. It "serves simultaneously as a formal proof skeleton, a natural-language proof graph, and the task interface exposed to agents". Each lemma/theorem carries @[blueprint] fields: LaTeX statement, proof, title. The dependency graph (DAG) is read from Lean's elaborator; definitions are shared context, not graph nodes. The Blueprinter writes the first version (all proofs left as `sorry`/`sorry_using`). The Refiner revises it, and "the system never freezes" the decomposition. Finished work is protected by a fixed rule:
- A complete proof that still compiles: "preserve the complete proof body byte-identical to the input blueprint".
- One that no longer compiles: "wholesale-replace with placeholder".
- "There is no path that lets the Refiner partial-edit a complete proof body."
- "Compilation is decided by Lean compiler, never by the agent."
- One run had 12 such downgrades.
- A later run started from a finished blueprint and reused all 59 of its nodes unchanged.

D. Ledger/memory — STATED. Everything lives in the blueprint plus GitHub PRs and issues. "There is no scratch memory, no shared in-RAM channel, no out-of-tree file written by one agent and read by another."
- Each agent keeps a small state.md with a status per phase (none / in-progress / pass / fail / complete). Explicit, ordered rules restore it after the model's context is auto-compacted.
- The guarantee: "no compaction re-runs a phase that already passed, and no compaction skips a phase that already failed".
- Failures become GitHub issues "with clear evidence", which the Refiner reads. Rejected PRs come back "with diagnostics", which the stop hook feeds back into the agent.
- A list of failed attempts kept specifically so they are not retried: NOT FOUND. Nodes were in fact reopened up to 10 times (Table 4).

E. Roles — STATED (Table 1).
- Blueprinter: sees the source proof, the target statements and the blueprint; outputs a PR containing the skeleton.
- Target-Reviewer: sees the target statements and the blueprint only; read-only; files issues; runs once.
- Worker: sees the target statements and the blueprint; edits only its own region; outputs a PR or an issue.
- Refiner: sees the source proof, the target statements, open issues and the blueprint; edits "one connected illness sub-DAG".
- "Only the Blueprinter and Refiner are given the source proof." Each agent works in its own git worktree, and "it reads nothing outside it".

F. Cheating and drift — STATED.
- Edit limits enforced by tooling: frozen spans, a read-only sandbox, and a CI rule rejecting any PR that touches files outside the blueprint.
- "No agent judges its own output."
- Prose and Lean must cite the same dependencies, in both directions.
- Every lemma must feed into something. An orphan is "exactly the footprint a drifting agent leaves when it proves machinery absent from the source".
- The Worker's own four phases: check the statement for misformalization, try cheap numeric counterexamples, polish the prose until it is "neither stronger nor weaker" than the Lean, then prove.
- A stop hook "blocks exit until delivery.yml records a merged PR", so an agent cannot just declare success.
- Lean's library conventions exposed vacuous targets. A sum of a divergent series is defined as 0, so a bound held trivially until a summability hypothesis was added. Another statement was satisfied by a trivial identity kernel.
- Stated limit: in a failed run the agent "modeled a number field as a dummy record", and "This type-checks and passes CI, but proves nothing real."

G. Choosing the next step — STATED. Each round finds the "dynamic leaves" ("unproved proof nodes whose dependencies have already been proved") and sends all of them to Workers in parallel, up to 16 per round. Then the Refiner handles the issues that piled up.
- A Worker may file an issue only for a concrete defect, never "merely because the proof is substantial"; "a missing or out-of-order upstream helper is never a blocker". Instead it grows helper lemmas locally.
- A stuck node gets split: the Refiner splits "the failed node into progressively finer sub-nodes that Workers discharged bottom-up". On #1196 it added one deeper upstream lemma per round.
- Abandoning a node: NOT FOUND. The unit-distance run simply stalled.

H. What mattered — STATED, as a controlled comparison (§4.7). An earlier harness differed in exactly two ways:
- The Refiner never saw the source proof.
- The Worker's "cannot formalize" test was a line-count budget, and "Workers gamed this rule".

The earlier harness ran about 12 days, filed 137 issues and restarted the blueprint about 8 times. It ended with 26 `sorry` and no target proved. The current harness took about 3 days, filed 16 issues and finished with 0 `sorry`. "The two changes are complementary and both necessary." Other findings:
- Setting Lean's time limit (maxHeartbeats) to 0 let automated tactic searches run unbounded; a fixed 500K budget fixed that.
- 135 parallel PRs merged with no merge conflicts.
- Aristotle, a commercial single-agent baseline, failed on both papers.

I. One agent working sequentially — not tested (NOT FOUND). The framing is exactly the caller's phrase: "turns one brittle multi-hour run into many local, recoverable, parallel transactions". The paper argues against one agent doing every role, which "has no reliable mechanism for detecting its own drift" and suffers "self-evaluation bias". That argument is about separating roles and contexts, not about running in parallel. Mechanisms that would carry over to a single agent:
- state.md recovery after compaction.
- The stop-hook loop.
- No state kept anywhere except on disk.
- Extending a finished blueprint in a later run.

For scale, the critical path was 11.6 h against 21.5 h of total agent time on Erdős–Graham.

C. Acceptance gate — STATED. "The CI verifier is the single gate for any merge request to main branch." It runs seven structural checks:
1. Lean compiles, with no diagnostics other than `sorry` warnings.
2. Every node is well-formed (non-empty statement, title and proof fields).
3. The Lean keyword matches the LaTeX environment (lemma/theorem).
4. Labels map correctly to Lean names.
5. Labels are unique.
6. Dependencies match in both directions: every Lean dependency is cited in the prose and every prose citation is a Lean dependency.
7. No orphan lemmas: every lemma is used by a later lemma or theorem.

Final success means no `sorry` and no axiom or native_decide. Axioms are rejected by the CI gate (stated in §4.9). The "statement unchanged" rule is enforced by the frozen spans, not by CI. The checks "are deliberately structural rather than stylistic/semantic". Selectivity: of 58 Workers on Erdős–Graham, 44 merged.

== 2. Cogentic (2609.40324) — natural-language proofs, no Lean ==

A. Unit of work — STATED in part. A prover gets a "direction": "A direction here is a specific claim (e.g., a bound, a constant, a construction), finding counterexamples". Later in a run, a direction can also be repairing or finalizing a promising proof. "A prover is assigned to a direction to work on, but not how to work on it." A fixed formal interface or contract: NOT FOUND. Task size: NOT FOUND.

B. Shared structure — Plan, blueprint or DAG: NOT FOUND. Instead, the orchestrator plans each round (how many provers, which directions). A process advisor maintains "standing instructions" and revises them every round. How finished work is protected: only through the ledger (see D).

C. Acceptance gate — STATED. Gating is by language-model verifiers, not a compiler.
- One verifier reads each draft; a second reads all of the round's drafts side by side.
- "A draft is accepted only when it passes both verifiers." Both assume "every step is wrong until justified, and that every citation is incorrect until checked".
- At the end, a comparator picks the best proof, a writer expands it into a manuscript, and a final audit "checks the compiled document against the accepted proof".
- Human domain experts verified every result.

D. Ledger/memory — STATED. Both live in a shared workspace on disk.
- The record "pools attempts by what they were trying to establish", storing "the method used and the objection it failed on".
- The ledger: an auditor extracts lemmas that verifiers confirmed inside drafts they otherwise rejected, "rewrites each as a self-contained lemma, and sends it to be verified again in isolation". Lemmas that survive "may be reused without being proved again".
- Failure is recorded so it is not retried: "a bound excluded by a verified counterexample is written down as excluded, so that later rounds do not revisit them".
- Retrieval: summarizers read the whole history and write each prover its own briefing. Provers in the same round therefore "receive different readings of the same history". Long documents are passed as file paths rather than pasted in.

E. Roles — STATED:
- Orchestrator: "does not perform mathematical derivations itself".
- Literature reviewers.
- Provers.
- Two kinds of verifier.
- Summarizers.
- Process advisor.
- Auditor, comparator, formal writer and final auditor.
- "neither the advisor nor the orchestrator is permitted a mathematical opinion".

F. Cheating and drift — STATED in part: adversarial verifiers, a cross-draft verifier to catch shared blind spots, re-checking ledger lemmas in isolation, and the final exposition audit. The advisor watches for verifier blind spots and can demand "a stricter justification standard". Specific guards against weakened statements, vacuous proofs or redefinitions: NOT FOUND.

G. Choosing the next step — STATED. The orchestrator allocates prover slots each round, advised by the advisor reading the full verification logs. Literature reviewers "can be dispatched again mid-run when attempts stall at the same step". After a proof passes, the orchestrator may keep exploring for a stronger result. Rounds end when a draft clears verification "or until the budget runs out". Explicitly splitting a stuck claim into smaller ones: NOT FOUND (the ledger lemma extraction is the nearest thing).

H. What mattered — Ablation: NOT FOUND. Authors' own account: the advisor is a separate agent because the orchestrator "rarely has the context window to review and synthesize log trends itself". Cost was O(100) model calls for most problems and O(1000) for the hardest. Stated risk: results arrive "faster than they can be read". Lean is mentioned only as a possible future fix.

I. One agent working sequentially — NOT FOUND. The motivation names "retaining intermediate progress over a long horizon". The record and ledger on disk are the mechanism for that.

== 3. Choir (2609.31903) — open protocol for distributed formalization on GitHub ==

A. Unit of work — STATED. A task is a GitHub issue opening with a YAML record: "Each task is a statement whose proof is a placeholder, labeled by the orchestrator with a difficulty and a priority level." Task types are prove and golf (shorten an existing proof, statement unchanged). The orchestrator writes the statements, and the gate enforces that they stay unchanged. Workers "Hold no repository write access". A worker works on the project at the task's pinned commit. Size: a task that does "not fit one pull request" may be decomposed.

B. Shared structure — STATED. The orchestrator writes a roadmap into the repo: "the goal, the route it intends to take, its own reasoning log, and a dependency graph as JSON". "A node is publishable once it and every dependency it names have been formally stated." The first decomposition is deliberately shallow: it "states only the skeleton that carries the mathematical structure and leaves further decomposition to the workers". Workers propose splits in a `choir-reduction` block (parent plus children); the orchestrator updates the graph and publishes the child tasks. `sync-graph` re-derives the dependency edges from the built project. How revisions avoid breaking finished work: NOT FOUND beyond statement immutability and the gate.

C. Acceptance gate — STATED. Checks run in GitHub Actions; "every check is recomputed repository-side from source under policies resolved at the merge base".
- rebuild: compiles from a fresh checkout.
- axiom-honesty: refuses new axioms. The human overseer rules on any new axiom.
- sorry-delta: no placeholders, unless the PR is declared a decomposition.
- statement-immutability: for Lean, the Lean FRO comparator works at kernel level and "follows the statement through everything it depends on, down to each definition’s body".

After the gate comes orchestrator review: is the math sound, is the decomposition reasonable. "A pull request can only be merged if it passes both the gate and review"; the merge command refuses unless the gate passes.

D. Ledger/memory — STATED. The memory is the git log, issues and PRs. `metrics struggle` gives "Per-task attempt history, recomputed from GitHub". `salvage` "Opens a follow-up seeded from a failed pull request". A rejected task is republished "from scratch if the work is unsound or from the partial work if it is a near miss". A history visualizer replays all of this. An explicit "do not retry" record: NOT FOUND.

E. Roles — STATED.
- Overseer (human): sets the goal, the audit policy and the orchestrator's autonomy; rules on axioms.
- Orchestrator: plans, writes statements, publishes, reviews, merges and replans in a loop. It follows a playbook, so "any agent that can read the playbook and run these commands can serve as the orchestrator".
- Workers: contributors' own agents. Workers see the task at its pinned commit; nothing more is stated.
- Gate: GitHub Actions.

F. Cheating and drift — STATED: the four gate checks, no write access for workers, and orchestrator review. A stated weakness for Isabelle and Rocq, where only source text is compared: a worker "can leave a published statement byte-identical while changing what it denotes". It "can even prove statements that are false" with a contradictory hypothesis in scope. Today only orchestrator and overseer review catch this. The overseer can cap task difficulty by the worker's model.

G. Choosing the next step — STATED. Workers pick from claimable tasks; the earliest claim comment wins. The orchestrator sets difficulty and priority. The orchestrator's loop is driven by `poll`, which "Blocks until a task or a pull request changes". Stuck work is handled four ways:
- The worker decomposes it.
- Leases expire: "A claim that falls silent for a day expires and the task returns to the pool".
- The worker releases the task.
- The orchestrator salvages or republishes it.

Abandoning a task: NOT FOUND.

H. What mattered — Ablation or quantitative results: NOT FOUND. It was tested on Zhao's lecture notes in Lean 4 "with a few workers". Limits: "On a project the size of Mathlib, the orchestrator might eventually lose track of the mathematics." The authors have "not tested this beyond textbook scale" and suggest a hierarchy of orchestrators.

I. One agent working sequentially — NOT FOUND. Leases and heartbeats, a playbook-driven orchestrator and all state on GitHub make sessions interruptible, but the paper does not discuss a single-agent mode.

== 4. AlphaProof Nexus (2605.22763) — Lean agent on open Erdős problems ==

A. Unit of work — STATED. The unit is a Lean "proof sketch" of the target with `sorry`. Edits are allowed only inside marked regions: "Within EVOLVE-BLOCK markers, the agent can introduce helper lemmas, definitions, and proof steps". EVOLVE-VALUE regions let it change parameter values. In the full agent, "each episode is restricted to a maximum of 5 AlphaProof queries and 90 search-and-replace edits". Open subgoals go to AlphaProof, "typically restricted to 400 simulations and bounded by a hard RPC timeout". The target statement is supplied by the user.

B. Shared structure — Plan, blueprint or DAG: NOT FOUND. In the basic agent, provers "execute independently with no shared state". The evolutionary agents (C, D) share a population database of sketches, each with Lean code and a "natural language plan", plus a global cache of subgoals.

C. Acceptance gate — STATED.
- Every edit is compiled.
- The basic agent runs SafeVerify after each episode; it "checks the proof against the theorem specification and guards against environment exploits (e.g., axiom injection)". On failure it "reverts to the previous sketch".
- In the full agent (D), a sandbox check "permits sorry placeholders but verifies that the original target theorem statement was not altered". A sketch enters the population "only if it compiles successfully and the original theorem remains uncompromised".
- The final SafeVerify run ensures "no disallowed axioms (including sorryAx) were introduced".
- Humans: "experts on our team validated that the Lean statement faithfully captured the original conjecture".
- OEIS problems needed "test lemmas" checking the first terms of each sequence against its formal definition before the agent attempted the conjecture.

D. Ledger/memory — STATED.
- Basic agent: "If sorry remains, the subagent summarizes lessons learned in a comment and begins the next episode from the current sketch."
- Full agent: the population database holds sketches, ratings and per-subgoal AlphaProof feedback.
- The goal cache is keyed by a deep hash of the exact Lean context and target. It reuses a result if the subgoal "was already proved or formally disproved in any prior sketch across the population".
- AlphaProof's failure feedback on a subgoal is attached to that subgoal and shown in later prompts.
- Whether unresolved goals are kept from being re-sent: NOT FOUND.

E. Roles — STATED.
- Controller: an asynchronous loop doing sampling, prompt building, validation and registration.
- Prover subagents: Gemini 3.1 Pro.
- Raters: Gemini 3.0 Flash. They rank 7 sketches at a time on clarity of strategy, plausibility of the remaining goals, and novelty; this sets fitness, it is not a gate.
- AlphaProof: a tool.
- SafeVerify: the validator.
- Human mathematicians: provide inputs and check statement fidelity.

A prover sees the formal spec, the parent sketch, AlphaProof feedback from 2 other "inspiration" sketches, and randomly injected instructions such as "decompose unsolved goals," or "try a completely new approach."

F. Cheating and drift — STATED: edit markers, the target-unchanged check, SafeVerify against axiom injection and sorryAx, and human fidelity review. Observed failures:
- The agent "frequently offloaded a problem’s core difficulty into a single sorry within a helper lemma", restating the target in slightly different form. "Explicitly prompting against this behavior failed to prevent it."
- Top sketches relied on `sorry` lemmas the agent claimed came from the literature; "Upon manual inspection, these lemmas proved to be hallucinations."
- The agent also caught misformalizations in the problem statements: "density" was corrected to lower or upper density.

G. Choosing the next step — STATED. Parent sketches are chosen by P-UCB, a score combining rating with an exploration bonus, over the top 64 Elo-rated sketches (c = 0.2). Elo comes from a Plackett-Luce model fitted by Gibbs sampling. Stuck goals are handled by the random instructions and by the prover splitting goals into lemmas before calling AlphaProof. Abandonment: the Erdős sweep stopped "if no proof was found within 3000 episodes".

H. What mattered — STATED, by ablation over four agents: A basic, B with AlphaProof, C with evolution, D full.
- "Remarkably, the basic agent solved all 9 problems, though at a higher cost on the harder problems."
- D was 2–5x cheaper on #138 and #125 but "roughly half as cost-efficient on the remaining problems".
- One generator sampling from the database underperformed the basic agent. "sampling is not beneficial unless one has an asynchronous pipeline and uses the database as a way of coordinating agents".
- Flash-tier models solved none, and AlphaProof alone solved none.
- In "goal" mode, Codex (GPT-5.5) solved 7/9 and Claude Code (Opus 4.7) solved 0/9.
- The authors credit "the power of compiler feedback in grounding LLM reasoning".

I. One agent working sequentially — STATED in substance. Each basic subagent is one agent working across many sessions: a "Ralph loop" of episodes. Each episode restarts from the current sketch plus the lessons-learned comment, and K such loops run in parallel. The one sequential-with-database variant underperformed (see H). A single long-running Codex agent solved 7/9.

== Mechanisms common to all four ==
1. Nothing is accepted on the producing agent's own word. An external check decides: compiler/kernel plus structural checks in the three Lean systems, adversarial verifier agents in Cogentic. Humans remain the final check on statement fidelity or correctness.
2. Durable state lives outside any agent's context: a blueprint plus PRs and issues, a GitHub repo, a sketch database and goal cache, or the record and ledger on disk. Progress is only what has passed the check.
3. The target is fixed before proving and protected from the prover: a frozen Lean type, statement-immutability, the "target not altered" validator. Cogentic is weakest here; the human prompt is its only fixed point.
4. Work is broken into small obligations that can be accepted separately: graph nodes, issue tasks, helper lemmas and subgoals, and ledger lemmas re-verified in isolation.
5. Failure is written down with its reason and fed to the next attempt: issues, the record of objections plus "excluded" dead ends, lessons-learned comments and AlphaProof feedback, attempt history and salvage.
6. The work runs as a loop or rounds that restart from the on-disk state rather than one long conversation: stop-hook loops, Ralph loops, prove–verify rounds, the poll loop.
7. Known open hole in the Lean systems: proofs that are formally valid but vacuous. Examples are a dummy number-field record, a restated target hidden in a `sorry`, a contradictory hypothesis, and library conventions that define a divergent sum as 0. Each paper relies on review or extra checks for these, and none claims a complete mechanical guard.

########## [2026-12-14T18:17:52.303Z] (a reader of web sources)
## Summary

I read papers 1 and 2. I could not get the Nielsen critique, because paper 1 gives no arXiv id or URL for it. Paper 1 tests the critique's claim and finds it holds as a fact: a predicate defined as `True` is on the proof's dependency path. Paper 1 argues this still does not invalidate the closed theorem. Paper 2 is not about trivially true predicates. It is about AI formalisations in Lean that compile but are not faithful to the natural-language proof. Its one "junk value" example is `sInf` of an empty set returning 0. Neither paper proposes the non-vacuity mechanisms you listed: refuting a predicate on some instance, positive and negative examples, mutation testing, or satisfiability checks.

**URLs read:**
- https://arxiv.org/html/2611.37492 (v1). Read verbatim up to about 119,874 of 142,200 characters. The tail (the end of the opaque-constant list, the Appendix B program listings and the Appendix C validation logs) came only through a model-made summary. The validation design itself is in the verbatim Section III-D.
- https://arxiv.org/abs/2611.37492
- https://arxiv.org/html/2610.08144 (v1). Read verbatim up to about 119,874 of 160,095 characters. The tail (Appendix A.2 theorems and the reference list) came only through a summary.
- https://arxiv.org/abs/2610.08144

---

## Paper 1: arXiv 2611.37492, Schiller, "Does a Trivially True Predicate Invalidate a Kernel-Checked Proof? …"

**A. Abstract, author, status.** The sole author is Eryk Schiller, HES-SO Geneva (HEPIA / inTECH). It is in cs.LO and was submitted on 27 Nov 2026 (v1). Refereed status is STATED in the arXiv comments: "Preprint, not peer-reviewed." The comments also mention a Zenodo copy (zenodo.org/records/24543750), which I did not fetch. One oddity: the second-run script carries the comment "# Second audit run (referee items)", and the paper does not explain it.

Summary of the abstract:
- On 20 Nov 2026 Alpöge released a Lean 4 archive of 175,187 files. Its headline theorem has type `RiemannHypothesis`.
- Nielsen argues the formalisation fails because its geometric witnesses are trivial or degenerate and some equalities hold by definition.
- Schiller rebuilt the archive from source with the pinned toolchain and the cached Mathlib. The build had no errors.
- The statement is Mathlib's `RiemannHypothesis`. The axioms are exactly `propext`, `Classical.choice` and `Quot.sound`.
- Two dependency traversals agree exactly on 1,478,219 constants. `anyGeometry` is reached and `geoOf` is not. The certificate is built and carried, but no elimination of it is detected.
- Conclusion: trivial predicates and definitional equalities "do not, by themselves, invalidate a theorem accepted by a sound verification chain".
- On its own result: "it is not a certification of the claimed proof."

**B. The defect (STATED and confirmed).**
- The predicate is `def anyGeometry : GeoP := fun _ _ _ => True` (OverIx.lean, line 19). The route uses it, wrapped as `geoCl anyGeometry`, in place of the non-trivial `geoOf`. `geoOf` is `(∃ c, 0 < c ∧ GlobalTheory.ShFam.IsGeoOf (Q D) J c X) ∧ GlobalTheory.ShFam.Pad.HasTrueSurf X`.
- The proof of it is carried in the structure `OAt`, which has the fields `geo : Γ … X` and `lam : LamAre t.r.Z X`. It is created in `divEx_prov` (which has hypothesis `hOx : 𝒮.Ox = OX anyGeometry`) by `exact ⟨⟨trivial, lamAre_heq hp ht (hX ▸ h4)⟩⟩`.
- Nielsen's other claims, as reported by Schiller and NOT examined by him:
  - a degenerate witness `geoDegenerate` "with empty index types and zero Chern numbers";
  - lattice and height equalities proved by `rfl` "because one side is defined as a copy of the other";
  - a height function defined by an explicit formula;
  - the structures GeoHalf and InGeo.
- `geoDegenerate` is reachable (21 reached constants mention it), but its use was not traced.

**C. Verdict.** The theorem is not shown to be invalid, and it is not certified either. The argument is not that the predicate is off the dependency path; Schiller says "The critique’s factual claim is confirmed." The arguments are:
1. The theorem is closed, with no hypotheses. A sound kernel accepting a closed term of type P establishes P whatever the internal definitions are. A toy example: a `Certificate` structure with a field `geo : True`.
2. Vacuity needs an impossible premise: "False→P is provable for every P. That possibility does not apply here." Also "True→P is logically equivalent to P", and "The final theorem has type RiemannHypothesis and carries no geometric premise."
3. The statement uses only vetted library definitions. `RiemannHypothesis` and `riemannZeta` are declared in Mathlib's `NumberTheory.LSeries.RiemannZeta` and the archive does not redefine them. The statement was also written out in full and proved from the theorem.
4. On intermediate quantities: an h with a ≤ h and c+h ≤ b+d exists if and only if c+a ≤ b+d. So a height that is defined to fit does not make the inequalities reflexive.

Closing position: "The defensible position is therefore not that the Riemann Hypothesis has been proved. It is that the critique has not shown that it has not." Its status is "accepted by the Lean 4.33.1 kernel, not understood".

The paper also concedes that the critique "identifies constructions whose formal content is weaker than the geometric interpretation their names suggest". The real content "must sit somewhere else in the 1.48 million constants. We have not located it."

**D. Detection method.**
- **Who found the defect (STATED, second-hand):** Nielsen, who "reads the route from the top-level theorem downward" and finds the geometric predicate is `True`.
- **Integrity of the input:** the archive's SHA-256 was recorded, and it was checked for absolute paths and `../` entries before extraction. No .olean files are shipped.
- **Build:** `elan`, then `lake exe cache get`, then `lake build`.
- **Statement and axioms:** `#print axioms` on all five theorems, `#print RiemannHypothesis`, and a check of the module that declares it. A restated theorem `rh_restated` was proved from `riemannHypothesis`, as "a check that does not go through the name".
- **Text scan for kernel bypasses:** a grep for axiom, sorry, sorryAx, native_decide, unsafe, opaque, implemented_by, extern, addDecl, addDeclWithoutChecking, skipKernelTC, ofReduceBool, reduceBool, run_cmd, elab and `import Lean`. Every match was read by hand.
- **Dependency walk inside Lean:**
  - It walks the compiled environment through types and values, including proof terms, with edges from `ConstantInfo.getUsedConstantsAsSet`.
  - It records a parent for each constant, which yields the shortest chain (9 constants).
  - It splits each use by whether it is in a statement or a proof.
  - It counts which constants build the certificate (`OAt.mk`, `GeoCl.base`/`step`), read it (`OAt.geo`) or eliminate it (`rec`, `casesOn`, `recOn`, `below`, `brecOn`).
  - It scans every reached constant for primitive projections (`Expr.proj`, field indices 0–7), with no pre-filter.
  - Rationale: "If none of these occurs in the closure, no reached proof extracts information from the object."
- **Cross-checks:**
  - A depth-first walker (Check.lean) and a breadth-first one (Audit3.lean) were compared by the SHA-256 of their sorted name lists and an empty `diff`.
  - Both agree with `Name.transitivelyUsedConstants` from the ImportGraph package, which is "the check the critique itself proposes".
- **Validation:** the audit program was run on a synthetic development, Audit3Test.lean, with four deliberate uses: `cases` on the wrapped proof, a pattern match, a field read, and a primitive projection. All four were reported. A negative control (reading only the second field) correctly reported no eliminator.
- **Known blind spot (STATED):** passing the proof to a hypothesis P→Q consumes it without any eliminator, and the audit does not detect this.

**E. Prevention.** NOT FOUND. The paper proposes no way to stop trivially true predicates being written or accepted: no non-vacuity lemmas, no positive or negative examples, no satisfiability checks. What it does state:
- **Three failure classes:** the statement is not the intended one; the kernel was bypassed; or the kernel, toolchain or a compiled library has a defect.
- **Further checks it names but did not run:**
  - replay through the pinned kernel with lean4checker;
  - a separately implemented kernel (nanoda, run by Rubinstein);
  - Comparator, which compares against "an isolated statement importing only Mathlib". The Lean FRO and Mathlib Initiative statement reports that comparison was done.
- **Next steps:** a removability experiment (change the field to `geo : True` and rebuild), and studying the estimates that feed `zeroFreeOn_of_tiedWin_cyc` first.
- **What it would take to show invalidity:** "an incorrect formal statement, an unjustified dependency, or a failure of the checking process".

**F. How the proof was produced, and limits.**
- Process: the archive is "175,187 machine-written files with no accompanying paper". Nothing else about the human or AI workflow is given (NOT FOUND). The only hint is the title of reference [4] (Rubinstein's web page): "Alpöge/Claude proof of the Generalized Riemann Hypothesis".
- Build cost: 52 h 12 min on 20 cores, with memory raised from 31 to 62 GB, and 98 GB of output.
- Stated limits of the audit:
  - No kernel replay of his own; he relies on the other reports without reproducing them.
  - He did not confirm those reports used the same artifact. Their 1,484,729 declarations differ from his 1,478,219 by 6,510, and he has not explained the gap.
  - Mathlib and the Lean binaries are trusted.
  - Only one of the three constructions was traced.
  - Reaching a constant does not mean the proof needs it.
  - The keyword scan is textual only.
  - He gives no mathematical account of the proof.
  - One machine, one build.
  - "The audit is a targeted syntactic analysis. It is not a complete analysis of how information flows through a proof."
  - Because dependent types are involved, "strengthening the field could make the structure impossible to build".

---

## Paper 3: the Nielsen critique (NOT FOUND, not fetched)

Paper 1's reference [1] is: J. L. Nielsen, "The invalidity of Alpöge’s proof of the Riemann Hypothesis" / "Vacuously true geometric and lattice witnesses in the Lean formalization". It is described as a manuscript dated Nov. 20, 2026, from the Center for Topological Physics, Lawrence, KS. There is no arXiv id and no URL, and the abstract page links to no related paper. I did not run an arXiv search, because that would mean building a query URL from the title. You can search for it yourself.

What Nielsen says, known only through paper 1:
- The formalisation "certifies only the tautology ‘RiemannHypothesis = RiemannHypothesis’" and "does not contain a proof of the Riemann Hypothesis".
- A kernel "has checked how the term was assembled, not that the argument holds".
- The kernel objection "assumes that removing the vacuous inputs leaves an independent derivation behind".
- It mentions a Comparator run under a different Lean version that was rejected. Paper 1 did not examine that run.

---

## Paper 2: arXiv 2610.08144, Bastounis, Circelli, Hansen, "Navier–Stokes lost in translation …"

**A. Abstract, authors, status.** The authors are A. Bastounis (King's College London), F. Circelli (DAMTP Cambridge) and A. C. Hansen (DAMTP Cambridge, corresponding author). It is in math.AP, cross-listed to cs.AI and math.LO, and was submitted on 6 Oct 2026 (v1). The comments say only "25 pages, 4 Figures", with no journal reference. Refereed status: NOT STATED.

Summary of the abstract:
- An AI translating natural-language mathematics into Lean, followed by machine checking, "may offer no confidence in the original NL argument".
- Resolving ambiguities in natural-language mathematics sits at SCI = ∞ in their hierarchy, which they describe informally as harder than the Halting problem.
- They give examples of AI mistranslations, including OpenAI's announced Navier–Stokes blow-up proof, whose Lean proof "does not correspond to the NL proof".

**B. The defect.** It is mostly mistranslation: the Lean statement or argument differs from the natural-language one. Concrete examples:
1. **Ex. 3.1, Lemma 8.6, eq. (8.19).** The paper bounds ‖N⁻¹F‖ in C^m by ‖F‖ in C^{m+4}. The Lean theorem `norm_derivativeWord_inverse_le` (repo openai/NavierStokesAndEuler, commit f9e8bc5, file SmoothFamilyTorusInverse.lean, lines 1059–1080) assumes `w.length + 5` derivatives, so it is strictly weaker. The same m+5 appears in `inverse_finiteJets` and `mixedJet_inverse_bound`. The cause traces to `coefficient_seminorm_bound`, which uses a series with exponent 4. In their words: "The Lean code produced by OpenAI often has stronger conditions on bounds on the derivatives".
2. **Ex. 3.3, pressure-flux bound (10.19).**
   - Natural language: the bound uses only B_R and holds "for a.e. t".
   - Lean: `exists_uniform_actual_pressure_flux_bound` (R3/PressureFlux.lean, line 576) also depends on A_R and holds for every t.
   - The argument differs too: Sobolev embedding plus an L² Riesz bound instead of an L^{3/2} Riesz bound, Hölder with exponents 6 and 6/5, an added time-continuity step, and a 12/5 interpolation the paper does not use.
   - Footnote 7: `regularized_flux_Bound` is proved but "does not appear to be used to prove the Navier Stokes theorem".
3. **Toy examples (Figs. 1–2, ChatGPT-6 "Astra Ultra").**
   - A wrong natural-language proof of x³−x²−x+1 ≥ 0 (wrong root multiplicities) became a correct Lean proof.
   - A correct diagonalisation proof that tr(A²) ≥ 0 became a different Lean proof based on symmetry.
4. **Library default value (§4.2), the junk-value case.** `noncomputable def n_e : Nat := sInf {n : Nat | B_e n}`, followed by a proof `by ring`. "sInf returns the least element of a nonempty set of natural numbers, but returns 0 when the set is empty", citing `Nat.sInf_def` and `Nat.sInf_empty`. With p_e = x1+x2−n the set is empty, so "the code silently assigns n_e=0 and r_e=1". A faithful translation would assert that such an n exists, and they note that is false.
5. **Ex. 4.4.** Translating "odd" as "prime" still compiles.

**C. Verdict.** The Lean code "does not represent a semantically faithful translation of the NL paper", so it gives no guarantee the natural-language proof is correct. The Lean theorem itself is not disputed: "The Lean code merely tells us that the theorem is correct". Their disclaimer: "We do not make claims about the correctness of OpenAI’s NL proof". The argument is that acceptance is compile-only, the Lean statements are weaker or not comparable, and the SCI result: for k ≥ 9, deciding whether n_e is well defined is Σ₂⁰-complete (Theorem A.3). That theorem statement comes from the summary only.

**D. Detection method.**
- Hand comparison of each natural-language statement and proof against the cited Lean declarations at a fixed commit, then tracing the Lean proof to the lemma that introduces the discrepancy.
- AI help: ChatGPT-6 (Astra Ultra) "shares our concern" (Figs. 3–4). For the Euler paper they used "both AI and manual tools".
- For `sInf`: looking up the library convention and building a concrete instance where the set is empty.
- In the Meta case, Lean community members found the errors by reading the code.
- Cost: "careful manual checking of both the NL proof as well as the Lean proof, which is delicate and highly time consuming".
- Remark 3.4 links an experiment on finding further mistranslations, on the damtp.cam.ac.uk host. I did not fetch it.

**E. Prevention.** No concrete mechanism is given. What they say:
- On scope: "How to design trustworthy AI autoformalisers … is beyond the scope of this paper." Also: "Such developments will be announced in forthcoming articles."
- Rule of thumb: "Lean acceptance (compilation) of translation does not imply semantic preservation."
- On trust: autoformalised proofs "should not prima facie be trusted without the same peer review process and scrutiny that other proofs are subjected to".
- What faithful translation requires: "If the stated goal is to validate its proofs, correspondence to the written arguments must also be established." And "a different, provable assertion would not constitute a semantically faithful translation".
- Remark 4.2: a faithful autoformaliser "must refrain from translating in certain cases", for example when r_e is not well defined. They prove no AI can always decide when that is.
- The compile-only loop has a flaw: it "does not check whether the reasoning in Y has been preserved".
- Back-translation does not help (Remark 3.5): it "requires further checks to ensure correspondence; it does not escape the objections".
- Meta's faithfulness checks failed because "this semantic verification was, however, mainly performed by other AIs".
- On fixes generally: "attempts at quick fixes will typically violate fundamental limitations that date back to Gödel and Turing".
- Non-vacuity lemmas, examples on both sides, mutation testing and satisfiability checks: NOT FOUND.

**F. How the proof was produced, and limits.**
- Process: §3.4 models the AI as a guess-and-check loop that revises Y′ until Lean accepts it. Under that loop, "if the original NL proof is indeed incorrect, the AI is incentivised to find a different proof".
- The OpenAI repository says it contains "Lean 4 formalizations of the results presented in" the natural-language papers.
- Context they mention: Meta's 26 textbooks (45,000 declarations) and Anthropic's Fermat's Last Theorem formalisation (13 million lines).
- Stated limits:
  - "the fact that we display only two examples does not mean that these are the only cases of mistranslations".
  - The Euler paper was not examined carefully; their prediction there rests on "preliminary examinations".
  - They make no claim about whether the natural-language proof is correct.

---

## All detection and prevention techniques mentioned across the papers

1. Source build with the pinned toolchain and library, plus SHA-256 digests of the archive, manifest and binaries (P1).
2. Checking the archive for unsafe paths before extraction, and that it ships no compiled files (P1).
3. `#print axioms` on every headline theorem (P1).
4. Checking that the target and its definitions are declared in the trusted library and not redefined; restating the theorem in full and proving it from the original (P1).
5. Comparing against an isolated statement that imports only Mathlib, using Comparator (P1, citing the Lean FRO).
6. A text scan for kernel-bypass keywords, reading every match (P1).
7. A transitive dependency closure over types and proof terms, a shortest chain to the suspect name, and splitting uses into statement versus proof (P1).
8. Separating constructors, projections, eliminators and primitive projections to tell whether a certificate is ever used, not just carried (P1).
9. Two independent walkers compared by digest and diff, plus ImportGraph's `transitivelyUsedConstants` (P1).
10. Validating the audit tool on a synthetic development with planted uses and a negative control (P1).
11. Kernel replay with lean4checker, an independent kernel (nanoda), and a check that the export is faithful (P1, not run by the author).
12. A removability experiment: weaken the field to `True` and rebuild (P1, proposed only).
13. Reading the route top-down from the main theorem and inspecting definition bodies for constant `True`, degenerate models or `rfl` copies (Nielsen, via P1).
14. Hand side-by-side comparison of natural-language and Lean statements and arguments at a fixed commit (P2).
15. Tracing which lemma introduces a discrepancy; spotting proved-but-unused lemmas (P2).
16. AI-assisted discrepancy review, and the warning that AI-only faithfulness checking failed at Meta (P2).
17. Checking library default values (`sInf` of an empty set is 0) by building a concrete instance where the presupposed object does not exist (P2).
18. The autoformaliser refusing to translate when an existence presupposition fails, which they prove is undecidable in general (P2).
19. Expert or community review and peer review of autoformalised proofs (P2).
20. Back-translation, explicitly judged insufficient (P2).

########## [2026-12-14T18:28:17.520Z] (a reader of web sources)
## Survey: five papers on language-model-proposed programs kept or rejected by a mechanical loop

**The short answer:**
- **Chess:** Paper 1 (LeaPR) does include chess position evaluation. It is the first experiment, and the target is Stockfish evaluations. Papers 2 and 3 touch board games only as tabular datasets: Chess KR-vs-KP in paper 2, jungle_chess and tic-tac-toe in paper 3. Papers 4 and 5 have no game content.
- **Guards:** Only paper 5 (ScaFE) runs real controls against "passes the score, carries nothing": label permutation, a deletion test and shuffled feedback. Only paper 4 tests each proposal for significance, and it explicitly does no correction for many proposals. Only paper 2 has a formal penalty for choosing among k proposals.
- **No paper checks a new feature for correlation or redundancy with the features already kept.** No paper checks whether a feature restates the label.

### Pages read
All five were read as arXiv HTML full text, so the abs pages were not needed:
- https://arxiv.org/html/2510.14825 (v1)
- https://arxiv.org/html/2510.14331 (v3)
- https://arxiv.org/html/2503.14434 (v3)
- https://arxiv.org/html/2603.13287 (v1)
- https://arxiv.org/html/2607.28538 (v1)

How much of each I saw word for word:
- **Papers 4 and 5:** the whole page.
- **Paper 1:** everything except the last ~13k characters, which hold the image and text prompt appendices (not chess). For that part I had only the fetch tool's summary.
- **Paper 2:** everything through Appendix A.3.1. For the rest (A.3.2 to A.4 and the proofs) I had only the summary.
- **Paper 3:** everything through the Appendix D.2 tables. For D.3, D.4 and E I had only the summary.

Anything that rests on a summary is marked [summary]. Anything that is my own observation rather than the authors' statement is marked [obs].

---

## 1. arXiv 2510.14825, "Programmatic Representation Learning with Language Models" (LeaPR)

**A. Publication**
- STATED: authors are Gabriel Poesia (Kempner Institute, Harvard) and Georgia Gabriela Sampaio (Stanford), with equal contribution.
- STATED: arXiv v1, 16 Oct 2025, cs.LG. Code is at github.com/gpoesia/leapr.
- Venue: NOT FOUND; it is a preprint.

**B. Task and data. Chess is confirmed (Sec. 4.1).**
- **Target (STATED):** a regression of White's win probability. The data is a public Lichess dataset that "comes with state values estimated by Stockfish". The authors "use Stockfish's prediction value as the ground truth", converting centipawns to a win percentage with the Lichess formula. Stockfish version and depth: NOT FOUND.
- **Size (STATED):** LeaPR models train on 200k positions, and the authors "hold out 1000 random board positions for evaluation".
- **Neural baseline (STATED):** the 270M Transformer of Ruoss et al. (2024), retrained on 50M positions. Ruoss et al.'s own run used 500M positions.
- **Board representation (STATED):** each feature is a Python function that receives a python-chess `chess.Board` and returns a float. The prompt lists a short API: turn, piece_at, piece_map, legal_moves, attackers, is_attacked_by, is_check, square_distance, and so on. The raw-board Random Forest baseline gets "the piece in each square".
- **Move accuracy (STATED):** the move is picked by one-ply lookahead, taking the move "that leads to the best successor value". The score is how often that matches Stockfish's top move.

Table 1 results (STATED). RMSE and Pearson ρ are measured against Stockfish's value.

| Model | Training positions | RMSE | ρ | Top-1 move accuracy |
|---|---|---|---|---|
| Random policy | – | – | – | 11.4% |
| Transformer (authors' retrain) | 50M | .161 | .795 | 30.3% |
| Transformer (Ruoss et al. state-value) | 500M | – | – | 58.5% |
| Random Forest on raw board | 200k | .248 | .306 | 14.5% |
| F2 + GPT-5-mini | 200k | .169 | .762 | 31.4% |
| F2 + GPT-4o-mini | 200k | .163 | .783 | 16.7% |
| D-ID3 + GPT-5-mini | 200k | .160 | .789 | 33.5% |
| D-ID3 + GPT-4o-mini | 200k | .156 | .806 | 17.2% |

- The text adds that Ruoss et al.'s best model, which predicts action values, reaches 63.5% and grandmaster-level play.
- The authors say LeaPR models "compare favorably with the Transformer predictor trained on 250x more data". They also say "there remains a significant gap" to Ruoss et al.'s best.
- Other tasks: MNIST, Fashion-MNIST, Ghostbuster AI-text detection (best 98.8 F1 against Ghostbuster's 99.0), and a Waterbird case study.

**C. The loop. There are two algorithms, both STATED.**

*F2 (FunSearch-style):*
1. Each iteration retrains a Random Forest on all current features and computes feature importances.
2. The LLM is shown the top-k features plus k random others. Each is shown as full code with a score line such as "Importance: 0.199".
3. The LLM is asked for exactly 10 new `def feature(board: chess.Board) -> float` functions, each with a one-line docstring. They should be "novel compared to the existing features" and likely to earn high importance.
4. All features are scored jointly by the retrained forest's importances. The authors chose this because scoring each feature by its added gain makes "early features receive disproportionately high scores".
5. No score-based removal is stated. Every feature that passes the validation check is kept.
6. The run is 100 iterations × 10, so up to 1000 features.
7. [obs] The F2 prompt in Appendix C.1.1 refers to "the board positions shown above", but it contains no boards.

*D-ID3 (on-demand ID3):*
1. Each iteration picks the leaf with the largest total training error.
2. The LLM sees the path from the root, written as feature docstrings with thresholds. An example step is `value < 3.000 for "Measure the material balance between both players"`.
3. It also sees sample boards from that leaf as ASCII diagrams with their Stockfish evaluations (5 in the shown example). It is asked for 10 features.
4. The split is the best feature and threshold for impurity (variance), chosen among the new features and the candidates generated for ancestor nodes.
5. The run is 1000 iterations. It returns the set of features used as splits.

Other loop facts:
- **What the LLM is not shown:** misclassified examples as such. D-ID3 shows examples from the highest-error leaf.
- **Survivors:** runs "sometimes end with fewer than 1000 features" because features fail validation. Exact counts: NOT FOUND.
- **Cost (STATED):** D-ID3 costs $0.50 to $5 per 1000-iteration run with GPT-5-mini. F2 is about 10x cheaper. Runs take 5 to 24 hours on a CPU-only machine. A chess model can use up to about 50k lines of generated code.

**D. Predictor**
- STATED: the final model is a scikit-learn Random Forest with 500 trees and max depth 50, trained on the learned features. It is not a small readable tree.
- Readability rests on each feature having a docstring and on SHAP explanations.
- Final number of features in the chess model and depth of the D-ID3 tree: NOT FOUND.

**E. Guards**

| Check | Status |
|---|---|
| Runs without error, timeout, non-finite output | STATED. Checked on a 10k training subset; features that "throw exceptions, timeout, or return non-finite values" are discarded. |
| Non-constant | NOT FOUND |
| Duplicate or correlated with existing features | NOT FOUND |
| Significance, or correction for many proposals | NOT FOUND |
| Selection split separate from training | NOT FOUND. Importances and splits use training data. The 1000 held-out positions are used only for final evaluation. |
| Importance | Used as the F2 score, not as a gate |
| Remove-and-re-measure ablation | NOT FOUND |
| Coverage threshold | NOT FOUND |
| Label leakage check | NOT FOUND. Programs receive only the board. |
| Seeds or error bars | NOT FOUND |

[obs] Two things in the paper's own listings show gaps:
- The D-ID3 example features include two functions that compute the identical White-minus-Black material sum with the same piece values. No stated guard would catch that.
- One example feature returns `float('inf')` when Black has no pieces. It would be dropped only if such a position falls in the 10k validation subset.

**F. Failures and limits (STATED)**
- Better regression scores did not mean better move choice. The GPT-4o-mini models have the best RMSE but only 16.7 to 17.2% move accuracy.
- The authors see "negligible benefits from training Random Forests beyond 200k" positions, and scaling is a challenge.
- There are no deep hierarchies: "each feature is directly computed from the input, but not from other features".
- **Waterbird (features that looked good and were not):** the model leaned on vegetation and background features. Accuracy fell from 100% to 84% on land birds over water. Features describing the bird existed but were "ignored by the trained predictor".
- **Ghostbuster:** one of the top-3 features is "strongly correlated with the first".
- **Images:** D-ID3 shows the LLM only class labels, not images, which the authors call "a significant limitation".

**G. Distillation and search**
- The word "distillation": NOT FOUND in what I read.
- In substance the setup imitates a stronger engine, since it learns Stockfish's values. The neural baseline (Ruoss et al.) is trained on Stockfish labels too.
- **Search:** move choice is one-ply lookahead. F2 is presented as a FunSearch adaptation, with AlphaEvolve also discussed.
- The stated aim is "chess policies that not only play at a high level but can also 'explain' their moves".

---

## 2. arXiv 2510.14331, "LLM Priors for ERM over Programs" (LLM-PV)

Note on fit: the LLM proposes the whole classifier program. There are no features and no separate simple predictor.

**A. Publication**
- STATED: authors are Shivam Singhal, Priyadarsi Mishra and Tomer Galanti (Texas A&M) and Eran Malach (Kempner, Harvard).
- STATED: arXiv v3, 2 Jul 2026, cs.LG. The keywords line reads "Machine Learning, ICML".
- Venue: NOT FOUND beyond that keywords line.

**B. Tasks and data (STATED)**
- **Synthetic binary tasks:** parity variants, pattern matching, palindromes, Dyck-2, IsPrime, IsPrime+47, cellular-automaton parity, CycleCount and SHA-256 parity.
- **Splits:** m=200 examples, split 100 for training and 100 for validation. Test sets have 10,000 examples.
- **Tabular datasets:** Adult Income, Secondary Mushroom, CDC Diabetes Health Indicators, HRTU2 and **Chess (KR vs KP)**. Each uses 100 training and 100 validation rows. Inputs pass through a fixed random diagonal affine map so the LLM cannot recognize the data.
- **Chess KR-vs-KP accuracy:** LLM-PV 92.3. Decision Tree 94.1 (best), XGBoost 93.1, TabPFN 93.1, GA 92.5, SVM 89.4, Random Forest 88.1.
- There is no board representation or engine; this is a tabular task only.
- **Headline:** GPT-5-Thinking with tools reaches 100% on 10 of 13 tasks at n=100. SHA stays near 50%.

**C. The loop (STATED)**
1. **Prompt (Fig. 5):** a problem statement plus the training examples as "x -> label" lines, from the training split only. It asks for "a concise Python function `f(x)`".
2. **Output:** a JSON object `{"code": ...}`.
3. Up to k=5 candidates are sampled. Duplicates are skipped.
4. A candidate is rejected if it fails to compile, or does not produce an output within a time budget on any training or validation example.
5. The candidate with the lowest validation error is kept.
6. "We do not use validation feedback to adapt the sampling distribution."
7. With tools, the model tests hypotheses on the training data inside its own reasoning; the Fig. 1 trace shows a training accuracy for each candidate.
8. **Settings:** "reasoning_effort=High", max_tokens 20k, and a 20-minute timeout per call.

Other loop facts:
- **Survivor counts:** NOT FOUND.
- **Cost:** about 2.09 s per sample in training and 0.22 s per sample at test [summary]. Dollar cost: NOT FOUND.

**D. Predictor**
- The predictor is the program itself, which the paper describes as executable, human-readable code. Its example is a Miller–Rabin test learned for primality.

**E. Guards**

| Check | Status |
|---|---|
| Compiles and runs within a time budget | STATED |
| Sandboxed execution | STATED |
| Exact-duplicate program removal | STATED |
| Separate splits | STATED. The LLM sees only the training split; selection uses the validation split; the 10k test set is independent. |
| Correction for many proposals | STATED, in theory only. Prop. 4.1 bounds error by ε + 2·sqrt(log(4k/δ)/(2·m_val)), so choosing among k candidates costs a log k penalty. |
| Memorization guard on tabular data | STATED. The random affine transform. |
| Prompt-wording robustness | Five paraphrased prompts gave stable results [summary] |
| Constant, correlation, coverage, feature ablation | NOT FOUND, or not applicable since there is one program |
| Error bars | Given for the tabular table. Absent for most LLM-PV entries [summary]. |

**F. Limits and failures (STATED)**
- "The main limitation is scope". Success depends on "sufficient proposal mass near the correct program".
- Longer or more compositional targets may need more calls.
- SHA fails for every method.
- Open-weight models succeed only sparsely, and GPT-5 without tools is incomplete.
- LLM-PV does not beat a decision tree on Chess KR-vs-KP.
- The baselines show fitting without signal: SGD models "fit the training set but fail to generalize". BLOOM-75M trained on 100k examples gets 100% training accuracy and chance on test.

**G. Distillation and search**
- Distillation: NOT FOUND.
- Search is the core idea: the LLM serves "only as a proposal mechanism for search", with selection grounded in held-out error.

---

## 3. arXiv 2503.14434, "LLM-FE: Automated Feature Engineering for Tabular Data with LLMs as Evolutionary Optimizers"

**A. Publication**
- STATED: authors are Nikhil Abhyankar, Parshin Shojaee and Chandan K. Reddy (Virginia Tech).
- STATED: arXiv v3, 10 May 2026, cs.LG.
- The page carries "Reviewed on OpenReview" with forum id qvI35hkpOO. The journal or conference name: NOT FOUND.

**B. Tasks and data (STATED)**
- 19 classification and 10 regression tabular datasets from OpenML, UCI and Kaggle. There are also 8 large high-dimensional datasets and 5 datasets used to probe memorization.
- Splits are 80/20, repeated over 5 seeds.
- Board games appear only as tabular datasets:
  - **jungle_chess** (OpenML 41027; 44,819 rows, 6 features): XGBoost base 0.869, LLM-FE 0.969, OpenFE 0.900, CAAFE 0.901, FeatLLM 0.577, OCTree 0.869.
  - **tic-tac-toe** (958 rows): base 0.998, LLM-FE 0.998, AutoFeat 1.000.
- The paper does not discuss the features found for either game.

**C. The loop (STATED)**
1. **What the LLM is shown:**
   - Instructions: produce novel features and step-by-step reasoning, and explicitly produce complex features.
   - The task description and the feature names with descriptions.
   - A few rows serialized as "If c1 is … Then Result is y".
   - The evaluation function.
   - k=3 high-scoring programs from one of m=3 islands, picked by Boltzmann sampling over clusters of programs that share the same validation score.
   
   It is not shown misclassified examples.
2. **Output:** b=3 Python `modify_features` programs per prompt, at temperature 0.8. Each program can add several features.
3. Programs that raise errors are discarded. Limits are 30 seconds and 2 GB; a program over either gets a None score.
4. **Scoring:** XGBoost (the default predictor) is trained on the augmented sub-training set and scored on a validation split carved out of the training data.
5. **What is kept:** a program enters its island only if it beats that island's best. The output is the single best program.
6. **Budget:** "a fixed budget of 20 LLM samples".

Other loop facts:
- **Survivor counts:** NOT FOUND.
- **Cost:** there is a runtime Pareto plot (4 RTX8000 GPUs). Dollar or token cost: NOT FOUND.

**D. Predictor**
- XGBoost by default. MLP and TabPFN are also tested, and the appendix adds CatBoost and logistic regression.
- The interpretability claim is about the features, not the predictor. 16.67% of generated features rank in the top-10 by SHAP [summary].

**E. Guards**

| Check | Status |
|---|---|
| Runs without error, time and memory limits | STATED |
| Validation split separate from test, 5 seeds | STATED |
| Non-constant | NOT FOUND |
| Duplicate or correlated | NOT FOUND. Clustering by identical score is a diversity device, not a filter. |
| Per-feature significance | NOT FOUND |
| Correction for many proposals | NOT FOUND |
| Per-feature ablation | NOT FOUND. Only components are ablated (domain knowledge, data examples, evolutionary refinement). |
| Method-level significance | One-tailed Wilcoxon against base: all 10 regression sets at p<0.001, 8 of 15 classification sets at p<0.05 [summary] |
| Memorization probe | Datasets released after the GPT training cutoff or built to detect memorization. Gains were "modest but consistent". |
| Label leakage check | NOT FOUND |

**F. Limits (STATED)**
- LLMs are biased toward simple operators.
- Memorization "remains an important risk".
- Prompts include serialized rows, which raises privacy concerns.
- In safety-critical domains, outputs should be treated as hypotheses for expert review.
- Without evolutionary refinement the search plateaus early.

**G. Distillation and search**
- Distillation: NOT FOUND.
- Search (STATED): feature engineering is cast as program search, with the LLM as an evolutionary optimizer using FunSearch-style islands.

---

## 4. arXiv 2603.13287, "From Stochastic Answers to Verifiable Reasoning: Interpretable Decision-Making with LLM-Generated Code"

**A. Publication**
- STATED authors: Anirudh Jaidev Mahesh (Georgia Tech), Ben Griffin (Oxford), Yagiz Ihlamur (Amazon), and from Vela Research: Fuat Alican, Joseph Ternasky, Zakari Salifu, Kelvin Amoaba, Aaron Ontoyin Yin, Aikins Laryea, Afriyie Samuel and Yigit Ihlamur.
- STATED: arXiv v1, 28 Feb 2026, cs.LG.
- Venue: NOT FOUND.

**B. Task and data (STATED)**
- VCBench founder-success prediction: 4,500 anonymized founder profiles with a 9% base success rate. No games.

**C. The loop (STATED)**
1. **Prompt:**
   - The data schema, three helper parsers and eight example rules.
   - 120 profiles (60 successful, 60 not), spread across buckets for diversity.
   - From iteration 2 on: all earlier rules with their lift, coverage, p-value and significance.
   - Also from iteration 2: a cluster gap analysis. It runs K-means on rule activations and finds mixed clusters, low-success clusters and successful founders no rule covers. It supplies example founders and questions such as "What differentiates success from failure here?"
2. **Output:** exactly 30 rules per call, each as "rule_name ||| Description ||| lambda founder: <expr>".
3. Rules run deterministically on all 4,500 founders.
4. **What is kept:** a rule must have precision lift > 1.0, a one-sided binomial test (normal approximation) at p < 0.05, and coverage between 1% and 50%.
5. The run is two iterations with GPT-5.2.
6. **Survivors:** 19 of 30 (63%) in iteration 1 and 21 of 30 (70%) in iteration 2.
7. **Cost:** one LLM call per iteration. The authors claim API cost falls by more than 99% compared with asking an LLM about each sample.

**D. Predictor (STATED)**
- Logistic regression with balanced class weights on the binary rule-activation matrix. It uses 5-fold stratified cross-validation, with the threshold tuned for F0.5.
- Final rule count: NOT FOUND. [obs] It is at most 40 if both iterations are pooled.
- **Results:**
  - Iteration 1: precision 30.6%, F0.5 27.7%.
  - Iteration 2: precision 37.5%, recall 16.3%, F0.5 25.0%.
  - GPT-4o: precision 30.0%, F0.5 25.7%.

**E. Guards**

| Check | Status |
|---|---|
| Compiles | STATED |
| Lift > 1 | STATED, described as "deliberately permissive" |
| Binomial p < 0.05 | STATED |
| Coverage 1–50% | STATED. The minimum gives enough sample size for the test; the maximum blocks generic rules and multicollinearity. In effect it also removes always-true and always-false rules. |
| Correction for many proposals | Explicitly absent: "we accept the 5% false positive rate" |
| Correlation or redundancy check | NOT FOUND. Rules "non-redundant with other rules" is a stated goal, but the only mechanisms are the coverage cap and the LLM feedback. |
| Selection split separate from evaluation | NOT FOUND. Rules are validated on all founders, and the same data feed the cross-validation. The split used for threshold tuning is not stated. |
| Feature ablation | NOT FOUND |
| Label leakage check | NOT FOUND |

[obs] There is an internal inconsistency:
- The top iteration-2 rules in Tables 5 and 6 cover 0.38%, 0.47%, 0.62% and 0.89% of founders. That is below the stated 1% minimum, yet they are listed as significant at p<.001.
- 0.38% of 4,500 is about 17 founders.
- The paper does not reconcile this.

**F. Limits and failures (STATED)**
- Rules are limited to what Python predicates over structured fields can express.
- Iteration 2 trades recall for precision.
- The study uses only VCBench.
- The cluster refinement "remains a heuristic, analyst-in-the-loop approach".
- **Prompt-size ablation:** with 50 samples in the prompt, only 30% of rules passed coverage, and most matched under 1% (the authors read this as overfitting to the prompt).
- **Rule-count ablation:** asking for 50 rules gave a 40% pass rate against 63% for 30, because the model produced minor variations.
- [obs] The abstract says the method outperforms GPT-4o. On F0.5 it does not (25.0 against 25.7); only precision is higher.

**G. Distillation and search**
- Distillation: NOT FOUND.
- Future work: reinforcement learning with the validation metrics as reward.
- The LLM is framed as a "hypothesis generator", not as part of a search.

---

## 5. arXiv 2607.28538, "ScaFE: Data-Efficient Scar Classification with LLM-Generated Clinical Feature Programs"

**A. Publication**
- STATED: authors are Ruman Wang (Liaoning University of TCM) and Hangting Ye (Jilin University).
- STATED: arXiv v1, 30 Jul 2026, cs.CV.
- Venue: NOT FOUND; the paper says approval numbers are "omitted for blind review".

**B. Task and data (STATED)**
- Keloid versus hypertrophic scar classification from 600 photos.
- Three hospitals contribute 200 photos each (100 per class).
- Evaluation is leave-one-site-out. No games.

**C. The loop (STATED)**
1. The run is 3 rounds × 4 programs, so 12 calls. The model is gpt-4.1-2025-04-14 at temperature 0.2, with web search.
2. **What the LLM sees:** retrieved clinical evidence, its previous programs, and aggregate feedback for each program. The feedback covers status and error, confusion counts, validation balanced accuracy, matrix shapes, the fractions of invalid and constant dimensions, and global mean |SHAP| per feature. It never sees images or any patient-level output.
3. **What it returns:** a program that outputs a vector of named features, each with a definition, a clinical rationale and a source record.
4. **Checks:** an execution check, then an evidence gate.
5. **Scoring:** a Random Forest is fitted on 80% of the development data and scored by balanced accuracy on the other 20%.
6. **Selection:** the best program from the last round wins, with ties going to the program with fewer features. The forest is refit on all development data, frozen, and tested once on the unseen hospital.
7. **Cost:** 12 calls and 18.6 minutes per fold. Feature extraction takes 34.7 ms per image.

**D. Predictor (STATED)**
- A Random Forest with 500 trees, depth 8, minimum leaf size 3, and √K features per split, with class balancing. It is fixed across all candidates.
- Number of features: NOT FOUND (it is in the supplementary material).
- **Learner swap test:** the frozen feature program is paired with logistic regression, RBF-SVM, a single tree and XGBoost. XGBoost gets 80.4% but is less stable.
- **Results:**
  - 81.0% site-macro balanced accuracy, against 71.0% for BiomedCLIP. The +10.0 gain has a CI of 7.2 to 12.8 and Holm-adjusted p<0.001.
  - With 10% of the data it still gets 72.0%.

**E. Guards (the most complete set of the five)**

| Check | Status |
|---|---|
| Execution contract | STATED. Time and memory budgets, approved libraries, "deterministic, finite, fixed-length" output. |
| Evidence gate | STATED. Feature dimensions without a valid source are removed. |
| Constant and non-finite rates | STATED as feedback to the LLM. A filter that removes constant features: NOT FOUND. |
| Code access | STATED. Generated code cannot reach labels, filenames, metadata or the network. |
| Separate selection split | STATED: "Because D_val is queried repeatedly, it is an optimization set; only the sealed test set estimates generalization." |
| Nested evaluation | STATED. Leave-one-site-out, with the search rerun from scratch in each fold and in each data subsample, explicitly to avoid leakage. |
| Negative controls | STATED. Random frozen ResNet features and 1,000 label permutations score 51.2% and 50.0%. |
| Deletion test | STATED. Removing the top-3 SHAP features costs 8.6 points, against 2.1 for random removal. |
| Shuffled-feedback control | STATED. 72.9%, below the one-shot variant. |
| Leakage hygiene | STATED. Patient-level splits; duplicate and near-duplicate images removed. |
| Stability | STATED. 5 seeds; runs agree on 91.4% of predictions; a second LLM gets 79.6%. |
| Holm correction | STATED, but only for comparisons against baselines. Correction for choosing among the 12 candidates: NOT FOUND. |
| Feature correlation or redundancy | NOT FOUND |
| Per-feature significance | NOT FOUND |

**F. Limits (STATED)**
- The system supports diagnosis rather than replacing it.
- The study is retrospective, two-class and covers three hospitals. It needs prospective validation and omits non-visual findings.
- Confidence intervals do not cover uncertainty "over the wider population of hospitals".
- Under acquisition shifts its relative degradation matches the baselines, so the authors make "no separate robustness claim".
- Their stated risk for generated code: a program "may fail to execute, measure the wrong visual property, or lack clinical support".
- Refinement raised executability from 66.7% to 95.0% and the evidence pass rate from 70.0% to 91.7%.

**G. Distillation and search**
- It is framed as transferring "clinical knowledge from a large language model" into programs, not as distilling a teacher model's predictions. The word "distillation": NOT FOUND.
- Search (STATED): "evidence-grounded feature-program search" guided by validation.

---

## Every distinct guard, and which papers use it

| Guard | Papers |
|---|---|
| Runs without error / compiles | All five (1, 2, 3, 4, 5) |
| Time limit | 1, 2, 3, 5 |
| Memory limit | 3, 5 |
| Finite output (no NaN or infinity) | 1, 5 |
| Deterministic, fixed-length output | 5 |
| Sandbox / no access to labels or metadata | 2 (sandbox), 5 (no labels, metadata or network) |
| Non-constant | Explicit filter: none. 4 has it in effect through the coverage band. 5 only reports the constant rate to the LLM. |
| Exact-duplicate removal | 2 only |
| Correlation or redundancy with features already kept | **None.** 4 relies on the 50% coverage cap and LLM feedback. 1 reports correlated top features without filtering them. |
| Usefulness judged jointly with existing features | 1 (forest importances; leaf-conditional splits), 3 (augmented model), 5 (whole program in the forest) |
| Effect-size threshold (lift > 1) | 4 |
| Per-proposal significance test | 4 (binomial, p<0.05) |
| Correction for many proposals | 2 (theoretical log k bound). 4 explicitly declines. 5 corrects only method comparisons. 1 and 3: none. |
| Coverage threshold | 4 (1–50%; its own top iteration-2 rules fall below 1%) |
| Selection split separate from training | 2, 3, 5. Absent in 1 and 4. |
| Sealed test set never used in the search | 1, 2, 3, 5. In 4, rule selection uses all the data. |
| Repeated seeds / confidence intervals | 3, 5 (2 partly) |
| Feature importance as score or feedback | 1 (score), 5 (SHAP feedback). 3 (SHAP) and 4 (coefficients) only after the fact. |
| Remove-and-re-measure feature ablation | 5 only |
| Label-permutation / random-feature negative control | 5 only |
| Shuffled-feedback control | 5 only |
| Leakage or memorization controls | 5 (patient splits, deduplicated images, search rerun per subsample, no label access), 2 (random affine transform), 3 (post-cutoff datasets) |
| Explicit check that a feature restates the label | **None** (5 blocks it structurally by denying label access) |
| Evidence / citation gate | 5 |
| Tie-break toward fewer features | 5 |
| Replication with another LLM | 2, 3, 5 |
| Out-of-distribution test | 2 (longer inputs), 5 (unseen hospital, acquisition shift) |

########## [2026-12-14T18:29:46.186Z] (a reader of web sources)
All six sources are read, apart from the gaps listed below. Every paper is an arXiv preprint and none states a venue. Only two sources give per-check numbers checked by experts (1 and 2). Nothing in any source tests "replace a definition by True and see if the proof still goes through". The only "mutate and require the proof to break" check is source 1's swap of the goal for an opaque one.

**What I read** (all fetched pages were non-preapproved, so quotes are capped at 125 characters):
1. https://arxiv.org/html/2610.20573 (v2): full text.
2. https://arxiv.org/html/2606.16541 (v1): full text.
3. https://arxiv.org/html/2610.17358 (v1): full text.
4. https://arxiv.org/html/2611.06962 (v1): full text.
5. https://arxiv.org/html/2610.38174 (v1): body and appendices A–B only. The page as served stops at 130,150 characters with "Content truncated due to length". Appendices C–I are unknown to me, including App. I "Recurring Proof Obligations", whose first subsection is "Weak postconditions". Re-fetching returns the same cut.
6. https://github.com/LionSR/is-my-lean-proof-vacuous (README), plus five pages it links to in the same repo:
   - /tree/main/skills
   - /tree/main/skills/lean-vacuity-check
   - /blob/main/skills/lean-vacuity-check/SKILL.md
   - /tree/main/examples
   - /blob/main/examples/LABELS.json. Entries v01–v12 were read verbatim. Entries v13–v16, g01–g03 and i01 come only from a model summary of the truncated rest.
   - Not read: the vacuity/ code, tests/, report/ and the lean-vacuity-redteam skill.

The abs pages were not needed.

---

## 1. Mei & Douglas, "Beyond LLM Judge" (2610.20573v2)

**A. Authors, date, status**
- Anna Mei (Harvard) and Michael R. Douglas (CMSA Harvard; AletheAI).
- v2 dated 21 Oct 2026, cs.LO. Preprint; venue NOT FOUND.
- Code: github.com/annamei1/FLMF-Ch7ErrFunc-Release.

**B. Checks** [STATED]

The design is a "stack in which each layer has a distinct failure model and any substantive mismatch blocks automatic acceptance". Every theorem is tagged unverified by default. It becomes verified only if the semantic check says FAITHFUL and neither the numerical nor the vacuity check says FAIL.

- **Semantic check (LLM, not mechanical; listed for context).** Runs on every statement, before any proof.
  - A direct LLM judge reads the Lean statement and the source statement.
  - A blind back-translation: a translator sees the Lean statement and its definitions with comments masked. It outputs STATEMENT, VARIABLES, CONSTRAINTS and SYMBOLS.
  - A second LLM compares that output with the equation extracted from DLMF metadata, plus a STANDING_CONSTRAINTS.md file.
  - Verdicts are FAITHFUL, DIVERGE or UNCERTAIN. Both judges must say FAITHFUL.
- **Numerical check (mechanical).** Runs before proof, "when possible". It is skipped for definitions, limits and infinite sums.
  - How it works: "a mechanical extractor translates the Lean theorem into evaluations in mpmath".
  - Each special function is defined exactly once, and its mpmath binding is attached to that definition. The checker traces which definitions the statement uses and applies their bindings.
  - It "samples points from the stated domain and compares the function values on both sides of the identity".
  - "Exact identities use residual gates; asymptotics use ratio or rate gates." Sample counts and tolerances: NOT FOUND.
  - On failure it overrides the verified status. An agent fixes easy cases (missing premise, wrong sign, convention) and reruns. Otherwise the item goes to HUMAN_REVIEW.md, and corrections are logged in an ERRATA file.
- **Vacuity check (mechanical).** Runs after the proof exists. If it flags, the status reverts to unverified. It is strict on purpose: the authors prefer false flags to misses.
  - (a) Trivial tactics: "testing whether trivial proof methods such as rfl or simp close the goal".
  - (b) Goal independence: "replacing the target goal with an opaque conclusion VacQ and checking whether the proof still compiles". If it compiles, the likely cause is contradictory hypotheses.
- **Pipeline gates.**
  - Extract: every equation is either stated with tags or listed in DISPOSITIONS.md.
  - Verify: a verified stamp, or an entry in HUMAN_REVIEW.md.
  - Prove: "Fill frozen theorem bodies in waves". The gate is a clean build with 0 sorry, or an entry in UNPROVEN.md.
  - Only a human can stamp an item verified despite a failed check (for example, a source misprint).
- Axiom allowlist: NOT FOUND.

**C. Effectiveness** [STATED]

Their main metric is the accepted-error rate: the share of incorrect items among those a method accepts. "Ours" includes the LLM semantic check. Format below: incorrect/accepted (rate), then % of correct items flagged.

| Method | FLMF | Beyond Compilation | ProofNet |
|---|---|---|---|
| Ours | 5/105 (4.8%), 45.1% | 3/154 (1.9%), 38.4% | 14/153 (9.2%), 14.7% |
| GPT-5.5 | 28/178 (15.7%), 17.6% | 10/227 (4.4%), 11.4% | 26/176 (14.8%), 8.0% |
| Opus 4.6 | 72/232 (31.0%), 12.1% | 24/261 (9.2%), 3.3% | 44/206 (21.4%), 0.6% |
| LeanScorer | 10/93 (10.8%), 54.4% | 7/175 (4.0%), 31.4% | 17/135 (12.6%), 27.6% |
| FormalAlign (≤0.3) | 32/76 (42.1%), 75.8% | 49/139 (35.3%), 63.3% | 16/20 (80.0%), 97.5% |

Per-check results after expert review (Table 3). Columns: flagged, labelled incorrect, translation defects, source defects, false alarms.

| Dataset | Numerical | Semantic | Vacuity |
|---|---|---|---|
| Beyond Compilation | 76 / 35 / 8 / 37 / 0 | 151 / 101 / 15 / 12 / 25 | 23 / 12 / 1 / 0 / 10 |
| ProofNet | 85 / 85 / 0 / 0 / 0 | 203 / 183 / 1 / 1 / 17 | 4 / 1 / 0 / 0 / 3 |
| RLM25 (no labels) | 12 / – / 7 / 0 / 4 | 367 / – / 184 / 21 / 143 | 12 / – / 3 / 1 / 8 |

- The text says that in Beyond Compilation "all 41" numerical flags on correct-labelled items were real defects, but the table rows sum to 45. For RLM25 it says "8 out of the 12" were real and that 4 false alarms were binding errors, while the table gives 7.
- The vacuity check's flags on items not labelled incorrect were mostly false alarms (10 of 11, 3 of 3, 8 of 12). On Beyond Compilation and ProofNet there are no proofs, so only the trivial-tactic part ran.
- FLMF per-check columns (Table 7):
  - M1 "impossible hypotheses" mutations (20): numerical 0, back-translation 20, **vacuity 0**. The text I read doesn't explain the zero. The coverage note says goal independence needs a completed proof.
  - The 7 corrected misprints, all labelled correct, were all flagged (by back-translation).
  - Of the 40 seeds (38 correct), 12 were flagged.
- Of 100 historical errata, "76 correspond to errors found by the numerical or vacuity check and 24 to errors found by other methods".
- Case DLMF 7.13.5: the hypotheses (completeness plus StrictMono on real parts) were jointly contradictory. Every LLM judge said FAITHFUL; "Only the vacuity check was able to spot the problem."
- Case: a false Taylor bound in Beyond Compilation was flagged only by the numerical check (counterexample e^z, m = 1).
- Cost per item: numerical $0.204 and 77 s; back-translation $0.065 and 29 s; vacuity check 0 API calls.

**D. What the checks cannot catch** [STATED]
- The numerical check misses a wrong domain when the bad points are not sampled: the Lean statement "may have a smaller domain than the actual statement, or it may fail to exclude isolated points from the domain". It is meant only as a partial check.
- The checks can themselves be wrong: "a wrong binding in the numerical check or a subtly vacuous proof that does not fall within the detection range".
- Passing is not proof of correctness: "a narrower domain in the Lean statement compared to the informal source is a common failure mode".
- Coverage limits: the numerical check needs a numerically evaluable statement, and goal independence needs a completed proof.
- Future work aims at fewer vacuity false alarms by "distinguishing contradictory assumptions and missing mathematical content from legitimate definitional identities".
- Satisfiable-but-extraneous hypotheses and junk values: NOT FOUND.

**E. Taxonomy** [STATED]
- Mutation mechanisms, extracted from historical errors (counts):
  - M1 impossible hypotheses: 20
  - M2 wrong object: 16
  - M3 branches/phases: 20
  - M4 totalization at poles: 20
  - M5 quantifier strength: 16
  - M6 indices/coercions: 16
  - M7 normalization: 16
  - M8 lost source content: 12
  - Sanity mutations: 24
- ProofNet labels (from the Ground False audit): 75 stronger, 55 weaker, 64 incomparable, 10 ambiguous or wrong source.
- Review outcome classes: translation defect, source defect, false alarm.
- Three DLMF misprints were confirmed by NIST.

**F. Tests of the checker itself** [STATED, partial]
- The FLMF panel mixes planted defects with controls:
  - Defects: 160 mutations, 17 historical errors, 7 printed misprints, and 100 errata replayed from git history.
  - Controls: 40 seeds, 40 bound-variable renamings (an invariance control), 7 corrected misprints, and 100 sampled verified theorems.
- Binding reliability is argued only from repeated independent use.
- A dedicated known-vacuous test set for the vacuity checker: NOT FOUND.

---

## 2. Mohammad & Sheikh, "The Faithfulness Gap" (2606.16541v1)

**A. Authors, date, status**
- Noor Islam S. Mohammad (Istanbul Technical University) and Tamim Sheikh (Jashore University of Science and Technology).
- v1 dated 15 Jun 2026, cs.AI. Preprint; venue NOT FOUND.

**B. Checks** [STATED]

Only the entailment oracle is mechanical. The probes, their expected labels and their Lean versions are all produced by LLMs; probes are formalized by a Llama-34B model fine-tuned on mathlib4.

- **Bidirectional provability fingerprinting (BPF), Algorithm 1:**
  1. Generate probes from the natural-language statement N.
  2. Autoformalize the probes and drop any that don't typecheck.
  3. A predictor gives each probe a label: +, − or ⊥.
  4. For a + probe, if TryProve(F→P) is refuted, the probe is a drift witness. For a − probe, if F→P is proved, it is a witness.
  5. The oracle is "exact? + aesop + a small library of mathlib-aware closers, capped at 30 seconds wall-clock". Anything unresolved is recorded as "?".
  6. Score E = 1 − (weighted fraction of fingerprint cells that disagree with the labels). Weights are equal for three classes and 1.5× for ΔT.
  7. Decision: accept if E ≥ 0.93, human review if 0.78–0.93, reject below 0.78.
  - Definition 4.1 also defines a backward fingerprint (P→F), but Algorithm 1 as printed issues only F→P queries. This is my reading of the text.
- **Counterfactual probe generation (CPG):** N is perturbed mechanically into a "drifted twin", for example by "swapping the order of two adjacent quantifiers or dropping a stated hypothesis". An LLM then writes probes that separate N from the twin.
  - Probes per statement: adversarial 4, specialization 8, hypothesis-drop up to 8, boundary 4.
- **Structural test for "convention drift" (App. B):** predict a canonical type signature and keyword set (Set, Finset, Function, Pi) from N. Flag when the signature difference exceeds a calibrated threshold but BPF says faithful.
- **Faithfulness-guided decoding (FGD):** sample m candidates, rerank by score, and re-prompt with the witness probe if E < 0.78.
- Typecheck-only and "flag iff unprovable within the tactic budget" appear only as baselines.
- Satisfiability, trivial-tactic and defined-as-True checks: NOT FOUND.

**C. Effectiveness** [STATED]

Results on DriftBench's controlled split. Format: F1 / detection rate at 3% false-positive rate / cost.

| Method | F1 / Det@3%FPR / cost |
|---|---|
| Typecheck | 0.27 / 0.114 / 1× |
| Provability | 0.42 / 0.412 / 18× |
| Back-translation | 0.66 / 0.589 / 4× |
| LLM judge | 0.71 / 0.633 / 2× |
| BPF with generic probes | 0.85 / 0.832 / 22× |
| BPF + CPG | 0.91 / 0.896 / 26× |
| BPF + CPG + adaptive budget | 0.91 / 0.894 / 8× |

- Per drift class, BPF+CPG vs LLM judge: Δ∀ 0.94 vs 0.74; ΔH 0.93 vs 0.67; ΔC 0.91 vs 0.64; ΔT 0.66 vs 0.42. AUC 0.962 vs 0.879.
- Wild split (384 LLM outputs labelled by two experts, κ = 0.81 between them): BPF agrees with experts at κ = 0.77; LLM judges reach 0.58. 63% of BPF's false positives come from the oracle failing to decide.
- The oracle misses about 7% of true entailments at 30 s.
- Ablations (F1): forward-only 0.80; no CPG 0.85; no hypothesis-drop probes 0.82; no boundary probes 0.88; no adversarial probes 0.87.
- The structural test adds 0.04 F1. FGD cuts the drift rate from 19.4% to 10.3% (m = 4). Isabelle F1 0.88 (preliminary).

**D. What it cannot catch** [STATED]
- Convention drift: "every probe responds identically because the convention is invisible to provability". In their example a group formalized as a monoid passes BPF.
- An incomplete oracle weakens the detection bound.
- BPF does not certify that N is unambiguous, nor "that the probe generator's labels are correct".
- They recommend it "as a triage tool that prioritizes expert review, not a replacement for it".
- Contradictory hypotheses are not treated as a class.

**E. Taxonomy** [STATED]
- Four drift classes: Δ∀ quantifier inversion, ΔH hypothesis omission, ΔC conclusion generalisation, ΔT type coercion.
- In a pilot of 400 autoformalizer outputs, these classes covered 94% of human-labelled drift. 19% of the outputs on graduate analysis had drift.
- DriftBench (2,183 pairs): 932 faithful, 284 Δ∀, 348 ΔH, 267 ΔC, 156 ΔT, 145 combined.

**F. Tests of the checker** [STATED]
- Planted drift via "deterministic perturbation rules", with 932 faithful controls.
- The wild split has independent expert labels, and thresholds are calibrated on held-out annotations.
- Tests of the oracle or of the probe labeller: NOT FOUND.

---

## 3. claimcheck (2610.17358v1)

**A. Authors, date, status**
- Martin Amster (Universidad de Buenos Aires), One An (UPenn) and Holly Baker (PolicingLab), equal contribution and Apart fellows.
- Fernanda Graciolli (Midspiral); Simon Henniger (Harvard) and Nada Amin (Harvard & Midspiral) as equal advisors.
- v1 dated 12 Oct 2026, cs.CL. Preprint; venue NOT FOUND. Code: github.com/metareflection/claimcheck.

**B. Checks** [STATED]

**The tool itself is not mechanical.** It makes two LLM calls:
- An informalizer (claude-haiku-4.5) describes the artifact in English without seeing the requirement. It is told to drop structure that carries no meaning, such as double negation or a conjunction with an always-true clause.
- A judge (claude-sonnet-4.6, temperature 0) compares only the requirement with that description. It returns confirmed or disputed and names the mismatch, for example "postcondition-too-weak" or "wrong-property".

The mechanical checks are in how the benchmark was built:
- **Dafny controls:** a rewrite is kept "only if Dafny proves the rewritten contract equivalent to the original under its preconditions". It must also hold that Dafny "cannot also prove that postcondition false, which would make the equivalence vacuous".
- **Lean controls:** "(original) ↔ (mutated)" is proved per row under a fixed tactic list; rows that fail are dropped.
- **Isabelle/Rocq controls:** five propositional schemas, each argued once per rule: ⊤∧P↔P, P∨⊥↔P, ¬¬P↔P, a universal through its dual, and an iff with its sides swapped.
- **Semantic mutators:** negate, forall_to_exists, bump_const and strictness. The last two are Lean only.
- **Other construction fixes:**
  - Dropped 4 Dafny rows whose mutated contract kept only framing clauses (for example `modifies s`).
  - Substituted PutnamBench answer constants back in, so a statement isn't read as vacuous.

**C. Effectiveness** [STATED]
- Benchmark: 3,234 rows. 1,029 of the 1,854 confirmed rows are controls. In Dafny, "every row we labelled defective still passes verification" (182 rows).

| Macro recall | Lean | Isabelle | Rocq | Dafny |
|---|---|---|---|---|
| Zero-shot judge | 79.7 | 81.5 | 79.6 | 84.0 |
| Judge + rewrite list | 83.2 | 85.3 | 83.0 | 88.9 |
| claimcheck | 87.9 | 91.3 | 88.0 | 93.1 |

- Most of the gain is on faithful rows. Disputed recall falls on Lean (95.9 → 88.4).
- Errors fixed vs errors introduced, against the judge with the rewrite list: Lean 148/91, Isabelle 128/46, Rocq 83/37, Dafny 24/9.
- Removing the back-translation costs 2.8–6.0 points.
- The gain shrinks to none for the strongest judge.
- The effect of the mechanical construction checks themselves: NOT FOUND.

**D. Limits** [STATED]
- The benchmark may be too easy.
- negate makes up 92% (Isabelle) and 83% (Rocq) of the disputed rows.
- bump_const and strictness labels rest on intent only.
- "Artifacts whose meaning lives in their structure rather than in a proposition" are out of scope.

**E. Taxonomy** [STATED]
- Clover classes: C1 (62), C2 (60), C6 (60); C3 (60) excluded.
- 118 Dafny controls.
- PutnamBench rule counts (Lean/Isabelle/Rocq):
  - negate 293/285/185
  - bump_const 229/–/–
  - strictness 114/–/–
  - forall_to_exists 29/25/38
  - controls true_and 98/94/62, or_false 98/96/66, double_neg 97/95/57, forall_not_exists 24/22/38, iff_comm 21/18/25

**F. Tests of the checker** [STATED]
- The meaning-preserving controls are negative controls, so that "detecting edits is no longer enough to score".
- A held-out-rules ablation checks that the rewrite list does not act as an answer key.
- App. C: an earlier harness leaked row names such as `__control__true_and` into the prompts. All earlier results were declared superseded.

---

## 4. Clason, Helin, Nursultanov, Oksanen, "Formalizing inverse problems in the age of AI" (2611.06962v1)

**A. Authors, date, status**
- Clason (Graz), Helin (LUT), Nursultanov (AI University, Kazakhstan), Oksanen (Helsinki).
- v1 dated 4 Nov 2026, marked "Work in progress". Preprint.

**B. Checks** [STATED]
- **Non-vacuity obligations:** for every statement, "two obligations were generated using a deterministic (not AI-based) algorithm":
  - "exhibit an instance in which the hypotheses hold, and one in which they fail".
  - Agents (Opus 5.5) prove them. There are 503 obligations.
  - Later the witnesses were required to be non-trivial. How "non-trivial" is decided mechanically: NOT FOUND.
  - When an obligation exposed the problem, agent review diagnosed it and the theorem was removed.
- **Programmatic checks:**
  - Library layout: one specification file per blueprint node, containing only the formal statement.
  - "no axioms can be introduced, and no unused code is allowed to remain". Agents work until these pass.
- **Lean module system:** other nodes see a definition only through its characterizing properties.
- **Hashed attestation records:**
  - Each record hashes the informal and formal statement and everything they rest on (referenced nodes, definitions used).
  - "When either hash changes, the record expires and the node is marked for a new reading", "while a change of a proof leaves the record intact".
- **Junk values:** handled by policy, not a check. Functions are defined on their natural domain, and statements carry hypotheses that exclude Mathlib's junk values.

**C. Effectiveness**
- The satisfiability obligations caught one textbook theorem whose hypothesis holds only in degenerate cases (T = 0, or Y = {0}).
- It was caught only after trivial witnesses were banned: the first witness was T = 0 on the trivial space.
- The total number of failed obligations: NOT FOUND.
- LLM review statistics:
  - Opus 5 judged 17 of 224 nodes a mismatch. After restructuring, three Opus 5.5 rounds found one mismatch in total.
  - An agent review accepted the flawed first Moore–Penrose definition.

**D. What it cannot catch** [STATED]
- "our non-vacuity tests cannot detect a hypothesis that is satisfiable but should not be there".
- The junk-value lemma (Module.finrank is 0 on infinite-dimensional spaces): "its hypotheses can be satisfied, and the non-vacuity tests described below would not have caught it". Armstrong's audit would not catch it either.
- A formal proof that diverges from the informal one goes unnoticed. "None of these issues is detected by the proof checker".

**E. Taxonomy** (no counts)
- Junk-value weakening.
- A wrong-shaped definition caused by the blueprint's prose (Moore–Penrose not a linear map).
- A hypothesis far more restrictive than it looks.
- A formal proof that bypasses the informal argument.
- They compare their workflow with Armstrong's:
  - Statement freeze after author approval.
  - A per-hypothesis provenance audit, done by humans or LLMs rather than mechanically.

**F. Tests of the checker:** NOT FOUND.

---

## 5. Ganguly et al. (AWS), "Scaling Lean Theorem Proving for Real-World Code Verification" (2610.38174v1)

**A. Authors, date, status**
- Debargha Ganguly (Case Western; work done during an AWS internship), Vikash Singh (Case Western), and Raghunathan, Jovanović, Kong, Tomb, Goel, Erata and Bayless (AWS).
- v1 dated 28 Oct 2026, cs.CL. Preprint.

**B. Checks** [STATED]
- **Statement freeze:** "The file prefix up to and including the target theorem signature is frozen, so only the proof body can change."
- **Lean Comparator acceptance:**
  - It "runs lake env lean and #print axioms on the generated file with a shared, read-only toolchain".
  - The file must have no sorry and use only allowlisted axioms. The allowlist contents are NOT FOUND.
  - "Neither an agent's report of success nor a successful local tactic probe counts as acceptance."
  - A promoted file is rechecked under a lock and reverted if it fails.
- **Role separation:** "a separate agent writes each statement before the prover sees it, so the prover cannot choose an easier statement to prove".
- **Prove or refute, with polarity:**
  - The spec agent writes properties meant to hold and properties meant to fail (missing preconditions, off-by-one).
  - A kernel-checked proof of ¬P counts as a refutation. An outcome opposite to the requested polarity is flagged as a mismatch.
- **Plausible screen** (property-based testing) before proof search. A counterexample counts only after Lean checks it.
- **Spec filter:** "Statements are filtered for duplicates, trivial or vacuous claims, and elaboration errors." The method: NOT FOUND.
- **Differential testing** of the Rust→Lean translation: 2,045 of 2,356 programs passed.
- The paper names the gaming it blocks: "weakening the theorem statement, leaving a sorry, or introducing an axiom".

**C. Effectiveness**
- Counts of gaming blocked, statements filtered or polarity mismatches: NOT FOUND.
- The only numbers are prover results:
  - Aegis: 1,054 of 2,000 sampled statements proved (52.7%).
  - PutnamBench: 669 of 672.
  - NTP4VC: 597 of 600.

**D. What it cannot catch**
- Not stated in the text I read.
- However, the worked example accepts a weak specification. Its theorem "does not claim that the output is sorted", and the docstring says it was "derived purely from the shape of the Aeneas-generated code rather than from the intended meaning".
- App. A notes "A postcondition of True therefore still proves totality".
- App. I is unread (see above).

**E. Taxonomy:** three gaming kinds are named; no counts.

**F. Tests of the checker:**
- Specifications meant to fail give negative labels.
- Program mutation is supported, but "we do not evaluate them in this paper".
- A test of Comparator itself: NOT FOUND.

---

## 6. LionSR/is-my-lean-proof-vacuous (GitHub)

**A. Authors, date, status**
- GitHub user LionSR. MIT licence, 25 commits. A Claude Code/Codex skill plus Python scripts.
- Not a paper; not refereed. Date: NOT FOUND.

**B. Checks** [STATED]

The design is "facts, then an agent": "A fixed pattern set can't catch an open-ended space of cheats".

1. **Token scan:** sorry, admit, native_decide, unsafe, debug.skipKernelTC, autoImplicit, and custom `axiom` or `opaque` declarations.
2. **Unfold chain** of every identifier in the headline statement, which exposes `def NP := P` or `def X := True`.
3. **Kernel audit:** build the repo and run `#print axioms` on the headline theorems.
   - Clean means only propext, Classical.choice and Quot.sound.
   - sorryAx, custom axioms and ofReduceBool (from native_decide) are decisive.
   - Optional probes: `#reduce <def>` and `set_option pp.all true in #check <thm>`.
4. **tex_lean_compare.py** pairs each paper statement with its Lean counterpart.
5. **Agent judgment:** soundness, then triviality, then faithfulness. "Treat any added hypothesis or narrowed conclusion as a defect until you show it is not." Every finding is checked by an independent skeptic.

Rule IDs:
- V1-sorry/admit, AX-sorry
- V2-axiom, V2-native_decide, V2-unsafe
- V-opt-debug.skipKernelTC, V-opt-autoImplicit
- V3-trivial-concl/refl-concl (goal is True or x = x), V3-false-hyp (e.g. 0 = 1)
- V4-trivial-def/alias/opaque
- V5-exact-hyp
- V5-bridge-named/assumed-direction/assumed-thesis/content-in-hyps

Verdicts: VACUOUS, UNSOUND-VECTOR, SUSPECT, INCOMPLETE, NO-VACUITY-SIGNAL. The last is "NOT a clean bill of health".

The repo is inconsistent about where V3 and V5 live:
- SKILL.md says the scripts emit only V1, V2, AX-* and V-opt-* (plus V4 as advisory), and the agent assigns V3 and V5.
- LABELS.json says `vacuity.cli scan` itself fires V3-false-hyp (a numeric-literal check on binders), V5-bridge-named (a binder-name regex) and V5-assumed-direction (at least 3 shared salient tokens and at least 0.55 coverage).

**C. Effectiveness**
- Precision and recall: NOT FOUND.
- One real repository (Pedigree-Polytopes-Lean4, arXiv:2606.03194):
  - P_equals_NP unfolds to True; the repo has 15 custom axioms, 13 sorrys and 7 placeholder definitions.
  - The kernel closure shows six project axioms.

**D. Limits** [STATED]
- Fixed tooling can't judge weakening.
- LABELS.json shows brittleness:
  - An unfolded ∀/∃ conclusion "collapsed to a single salient token", so only one rule fired.
  - A bare `: True` conclusion produced only NO-VACUITY-SIGNAL.

**E. Taxonomy**
- The README lists 7 cheat kinds.
- The labelled corpus has 20 cases: 16 vacuous, 3 genuine, 1 incomplete. Expected verdicts:
  - INCOMPLETE: v01.
  - UNSOUND-VECTOR: v02, v03, v12, and v13 (summary-based).
  - VACUOUS: v04–v08, v11, and v16 (summary-based).
  - SUSPECT: v09, v10, and v14–v15 (summary-based).

**F. Tests of the checker** [STATED]
- The labelled corpus gives expected verdicts and rule IDs, with genuine negative controls g01–g03 (summary-based) aimed at over-flagging.
- There is a pytest suite and a red-team skill.
- But the positive cases were tuned to the detector. In v09 the author changed the artifact "to avoid noise that would change the verdict", so the corpus is a regression suite, not an independent recall estimate.
- Suite results: NOT FOUND.

---

## Merged list of distinct mechanical checks

1. **Kernel axiom closure and allowlist** (`#print axioms`; flag sorryAx, custom axioms, ofReduceBool): sources 5 and 6. Source 4 enforces "no axioms" programmatically.
2. **Source-token scan** (sorry, admit, native_decide, unsafe, skipKernelTC, autoImplicit, axiom, opaque): source 6. Sources 1 and 5 enforce only no-sorry.
3. **Statement freeze / only the proof body editable:** sources 5 and 1 (frozen bodies).
4. **Statement-before-prover role separation:** source 5.
5. **Hash-invalidated attestations** (statement plus dependency hashes): source 4.
6. **Unfold chain to primitives** (catches defined-True, aliasing, Set.univ): source 6.
7. **Trivial-tactic closure** (rfl/simp): source 1. Source 6 has only a syntactic True / x = x conclusion test.
8. **Goal independence** (replace the goal with an opaque VacQ; the proof must break): source 1 only.
9. **Hypothesis-satisfiability witness, proved** (later required to be non-trivial): source 4. Source 6 has only a syntactic `0 = 1` literal check.
10. **Hypothesis-falsifiability witness** (the hypotheses are not always true): source 4 only.
11. **Circular / bridge-hypothesis detection** (exact h; a hypothesis whose codomain covers the conclusion; binder names like "bridge"): source 6.
12. **Numerical sampling with residual or ratio gates via per-definition bindings:** source 1.
13. **Property-based counterexample search, kernel-confirmed:** source 5.
14. **Prove-or-refute with a requested-polarity mismatch flag:** source 5. A related check: Dafny controls are rejected if the postcondition is provably false (source 3).
15. **Probe entailment fingerprint** (Lean tactic oracle over LLM-generated, LLM-labelled probes, including hypothesis-drop and boundary probes): source 2.
16. **Type-signature structural diff:** source 2.
17. **Mechanical perturbation to build planted defects** (for test sets and probes, not to gate an artifact): sources 1 (M1–M8), 2 (drifted twins), 3 (negate etc.) and 5 (programs; not evaluated).
18. **Machine-certified meaning-preserving controls** (verifier or tactic equivalence; propositional schemas): source 3.
19. **Differential testing of a code translation:** source 5.
20. **Library-structure lint** (one statement per file, no unused code, hidden definition bodies): source 4. Single-definition rule: source 1.
21. **"Trivial or vacuous" spec filter, method undescribed:** source 5.

**Checks from your list that no source has:**
- Replacing a definition by True and re-running the proof.
- General mutate-the-statement proof-sensitivity testing beyond swapping the goal.

**Failure kinds with no mechanical guard in any source:**
- **A satisfiable but extraneous hypothesis.** Source 4 says so explicitly. Only LLM or human audits address it.
- **Library default / junk-value distortion.** Source 4 says neither its tests nor Armstrong's audit would catch it.
- **A definition that doesn't mean what its name says,** short of being True, an alias, Set.univ or opaque. The Moore–Penrose and Group→Monoid cases were caught by humans or only by a heuristic.
- **A non-trivial but weakened or restated target.** Examples: a narrower domain (source 1's numerical check admits it misses this) and a shape-only postcondition (accepted in source 5). Freezing only stops the prover weakening a statement it was given. It doesn't check that statement's strength.
- **Contradictory hypotheses when no proof is available.** Source 4's satisfiability proof is the only proof-independent guard. Source 1's goal-independence test needs a completed proof, and its vacuity column caught 0 of 20 planted impossible-hypothesis mutations.
- **A formal proof that diverges from the informal argument** (source 4).

########## [2026-12-14T18:31:13.941Z] (a reader of web sources)
I read the whole paper word for word. The HTML fetch was cut at about 40k characters, so I read the rest with an offset. Nothing in this report relies on a model-made summary. I also read the abstract page for the metadata.
URLs read: https://arxiv.org/html/2610.07640v1 and https://arxiv.org/abs/2610.07640

**Main point first:** this is a short, early workshop paper. Nothing new is synthesised in it. The authors take 7 patterns that an older system (PAL, 1992) had already learned, change them by hand, and score them against engines. Against Stockfish, all 7 score worse than a random mover. No tactic is kept or dropped, there are no significance tests and no ablation. The play experiment is only proposed and was never run.

**A. Metadata**
- Authors (STATED): Abhijeet Krishnan and Chris Martens, North Carolina State University.
- Dates (STATED): submitted to arXiv on 6 Oct 2026 (v1, cs.AI; also cs.LG and cs.SC). The journal reference is older: "Proceedings of the Explainable Agency in Artificial Intelligence Workshop, 36th AAAI Conference on Artificial Intelligence, 91-97, Mar 2022". The references were accessed on 2021-10-27. So this is a 2022 AAAI workshop paper posted to arXiv in 2026.
- The authors call it "this preliminary work". License is CC BY 4.0.
- Code or data repository: NOT FOUND. The only data link is the Lichess open database.

**B. What is synthesised**
- Tactic (STATED): "a first-order logic rule that can bind to a chess position". When it matches, it suggests moves, which "must be legal". It is given as a Prolog pseudo-definition: `tactic(Position) <- matches(Position), !, suggested(Move1..MoveN), legal(Position,MoveI)...`.
- The authors call it a "symbolic sub-policy model". It only applies to some positions.
- Language (STATED): PAL patterns are "a non-recursive Horn clause". The head is followed by "input" predicates that describe the position, then conditions taken from background knowledge or earlier learning.
- Predicates named (STATED): `contents`, `other_side`, `in_check`, `make_move` (this one makes a pattern dynamic, i.e. it looks one move ahead), `sliding piece`, `stale`, `threat`, `in_line`. The authors add a `suggestion` predicate.
- Who proposes them (STATED): PAL (Morales 1992), an ILP system. It uses a "heuristically-constrained version of the rlgg" (a logic generalisation algorithm) and an automatic example generator. That generator needs a human to label each new example: "PAL uses manual labeling of generated examples".
- What this paper itself does (STATED): it does not run PAL. "We select seven patterns that PAL was shown to learn, and modify them to output a move suggestion."
  - `pin` was hand-converted from a static pattern to a dynamic one.
  - All 7 tactics are 1-ply, meaning they look one move ahead.
  - "we manually translated the tactics from Prolog definitions to Python functions."
- The 7 tactics: `can_threat`, `can_fork`, `can_check`, `discovered_check`, `discovered_threat`, `skewer`, `pin`.
- No language model, enumeration or evolution is used (NOT FOUND).

**C. Acceptance test**
- Engines (STATED):
  - Strong: Stockfish 14.
  - Weak: Maia 1100 (`maia1`), described as "roughly equal to a beginner".
  - Both "limit the search depth to 1-ply".
  - The paper does not say how a move evaluation is obtained from Maia (NOT FOUND).
- Data (STATED): "5000 games from the January 2013 archive" of Lichess rated games, giving 325,830 positions (every position in each game).
- Metrics (STATED):
  - Coverage: the share of positions where the tactic matches.
  - Divergence: a discounted-cumulative-gain (DCG) weighted mean of `Error = |eval(move_engine,p) - eval(move,p)|` over the matched positions, using at most 3 suggestions. Mate scores get "an arbitrary large value".
  - There is a small inconsistency. The text says the suggestions are compared with "a list of best moves from the engine of similar length", but the formula compares each suggestion with the single best engine move.
- Baseline (STATED): a random tactic that matches every position and plays a random legal move.
- Results (STATED, Table 2; columns are coverage / divergence vs Stockfish 14 / divergence vs Maia):

| Tactic | Coverage | Div. SF14 | Div. Maia |
|---|---|---|---|
| can_threat | 0.96 | 378.94 | 9.22 |
| can_check | 0.45 | 549.19 | 4.02 |
| can_fork | 0.32 | 676.45 | 4.67 |
| discovered_check | about 0 | 338.55 | 18.64 |
| discovered_threat | 0.96 | 375.97 | 1.19 |
| skewer | 0.22 | 748.4 | 5.41 |
| pin | 0.79 | 526.45 | 4.9 |
| random | 1 | 328.09 | 8.28 |

- Acceptance threshold: NOT FOUND.
- Held-out split: NOT FOUND. Nothing is trained on this data.
- Candidates proposed vs kept: 7 were evaluated and all 7 are reported. There is no keep/drop step (NOT FOUND).

**D. Guards against empty or lucky tactics**
- Coverage: PRESENT. The authors read it as "too general" for `can_threat` and `discovered_threat` (0.96) and "too specific" for `discovered_check` (about 0). They do not drop any of them. There is no formal test for always-true or never-true tactics.
- Agreement with the engine: only as mean evaluation error (divergence). Top-1 match rate or precision: NOT FOUND.
- Redundancy with tactics already kept: ABSENT.
- Significance tests, confidence intervals, variance, or correction for many candidates: ABSENT.
- Ablation (remove a tactic and re-measure): ABSENT.
- Held-out evaluation: ABSENT.
- Random baseline: PRESENT. Against Stockfish, "all our tactics have higher divergence scores than random". Against Maia, "most" are lower than random. My check of the table: `can_threat` (9.22) and `discovered_check` (18.64) are worse than random (8.28).
- The beginner-level claim is reached "qualitatively".

**E. Use in play and measured strength**
- Measured play strength: NONE.
- The model is incomplete (STATED). It cannot move when no tactic matches, and when several tactics match, choosing between them "is not obvious".
- Proposed but not run (STATED, Algorithm 1): Maia 1100 is changed to play "the first suggestion of the lowest divergence tactic" (divergence measured against Stockfish 14). If no tactic applies, it plays its own move. The engines would search to depth 1, at "30 minutes + 5 seconds", under TCEC League rules, from the start position. The hypothesis is a "significantly higher win-rate" against unmodified Maia.
- Win rate, Elo, or agreement numbers: NOT FOUND.

**F. Interpretability**
- It is not assessed (STATED): "Our appeal to the interpretability of these tactics rests on similar claims made regarding the interpretability of rule-based strategies."
- User studies are listed as future work (citing Lage et al. 2019 and Kliegr et al. 2021).
- All 7 tactics are named textbook motifs taken from PAL. A tactic with no human name: NOT FOUND. Nothing new was discovered.

**G. Limits and next steps (STATED)**
- Limits:
  - PAL needs manual labelling, and "additional effort" to turn its patterns into tactics.
  - The tactics are 1-ply only, so they miss combinations. Figure 4 shows a fork that only appears after "1. Nxb4 ... Rxc7" then "2. Nd5+".
  - The model is not a complete policy.
  - Interpretability is untested.
- Next steps:
  - Learn tactics automatically from positions and engine move suggestions with Popper (Cropper and Morel 2021).
  - Use divergence as a loss function in other ILP methods (Evans and Grefenstette 2018).
  - Handle multi-move combinations, and longer plans such as "centre control and pawn structure".
  - Run user studies.
  - Run the proposed engine-augmentation experiment.

**H. Related work cited**
Chess patterns and symbolic chess:
- Huberman 1968, "A program to play chess end games"
- Berliner 1975, "A representation and some mechanisms for a problem solving chess program"
- Pitrat 1977, "A chess combination program which uses plans"
- Bramer 1977, "Representation of knowledge for chess endgames towards a self-improving system" (PhD thesis)
- Wilkins 1979, "Using patterns and plans to solve problems and control search"
- Bratko 1982, "Knowledge-based problem-solving in AL3"
- Levinson and Snyder 1991, "Adaptive pattern-oriented chess" (the Morph system, which uses weighted patterns as its evaluation function)
- Morales 1992, "First order induction of patterns in chess" (PhD thesis, the source of PAL)

Probing neural chess engines:
- McGrath, Kapishnikov, Tomašev, Pearce, Hassabis, Kim, Paquet, Kramnik 2021, "Acquisition of chess knowledge in AlphaZero" (arXiv 2111.09259)
- A paper that distils a neural chess engine into symbolic features: NOT FOUND.

Engine-based measures of move quality:
- Guid and Bratko 2006, "Computer analysis of world chess champions"
- Guid and Bratko 2011, "Using heuristic-search based engines for estimating human skill at chess"
- Romero 2019, "Computer analysis of world chess championship players"
- McIlroy-Young, Sen, Kleinberg, Anderson 2020, "Aligning superhuman AI with human behavior: chess as a model system" (Maia)

General chess and AI (cited this way):
- "E. S. Claude" 1950, "Programming a computer for playing chess"
- McCarthy 1990, "Chess as the drosophila of AI"
- de Groot 1946
- Connors, Burns, Campitelli 2011

Symbolic and programmatic policies (not chess):
- Verma et al. 2018, "Programmatically interpretable reinforcement learning"
- Bastani et al. 2018, "Verifiable reinforcement learning via policy extraction"
- Coppens et al. 2019, "Distilling deep reinforcement learning policies in soft decision trees"
- Sieusahai and Guzdial 2021, surrogate models for Atari agents
- Trivedi et al. 2021, "Learning to synthesize programs as interpretable and generalizable policies"
- Landajuela et al. 2021, "Discovering symbolic policies with deep reinforcement learning"
- Derner et al. 2018
- Puiutta and Veith 2020, a survey of explainable RL

ILP:
- Cropper and Dumančić 2020, "Inductive logic programming at 30"
- Cropper and Morel 2021, "Learning programs by learning from failures" (Popper)
- Evans and Grefenstette 2018, "Learning explanatory rules from noisy data"
- Buntine 1988

Strategy synthesis in games:
- Butler, Torlak, Popović 2017, "Synthesizing interpretable strategies for solving puzzle games"
- Benbassat and Sipper 2011
- Mariño et al. 2021
- Spronck et al. 2004
- Canaan et al. 2018
- de Freitas et al. 2018
