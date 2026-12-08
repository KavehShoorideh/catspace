//! INDEPENDENT REFERENCE for the B* tree search algorithm, written as a test oracle.
//!
//! This file uses nothing but the standard library. It was written from the published
//! sources only, without looking at any other implementation in this repository.
//!
//! Run alone:
//!   cd rust/engine && cargo test --offline --release -p cs_tactics --test bstar_reference
//!
//! ======================================================================================
//! 0. SOURCES ACTUALLY READ
//! ======================================================================================
//!
//! [B]     H. J. Berliner, "The B* Tree Search Algorithm: A Best-First Proof Procedure",
//!         Carnegie-Mellon University, Computer Science Department, report CMU-CS-78-112,
//!         April 1978 (22 pages: text, figures 1 to 3, the sixteen numbered steps, Table I,
//!         Appendix A). READ IN FULL, the figures and the page of numbered steps from the
//!         page images, the rest from the text layer of the scan.
//!         https://doi.org/10.1184/r1/6610370  (the university's repository; the file is
//!         https://ndownloader.figshare.com/files/12102506)
//!         This is the technical-report form of the primary source, Artificial
//!         Intelligence 12 (1979) 23-40, doi 10.1016/0004-3702(79)90003-1.
//! [CS]    T. Cazenave and A. Saffidine, "Score Bounded Monte-Carlo Tree Search",
//!         Computers and Games 2010, sections 3.1 (bounds), 3.2 (updating, algorithms 1
//!         and 2), 3.3 (cuts, figure 1). Read in full.
//!         https://www.lamsade.dauphine.fr/~cazenave/papers/mcsolver.pdf
//! [WIKI]  https://en.wikipedia.org/wiki/B*  (the raw article text). SECONDARY.
//! [PLAAT] A. Plaat, "Research Re: search & Re-search", PhD thesis, Erasmus University
//!         Rotterdam, 1996, section 2.3 (one paragraph on B*) and section 3.3.2 (one
//!         sentence on Berliner's stop rule). SECONDARY.
//!         https://arxiv.org/pdf/2403.13705
//! [SLIDES] L. Soysavanh, "B* probability based search", seminar slides, TU Darmstadt,
//!         2010-05-25: a summary of Berliner and McConnell 1996. SECONDARY, and the only
//!         view of that paper had here.
//!         https://ke-tud.github.io/lehre/archiv/ss10/knowledge-engineering-und-lernen-in-spielen/Savanh_Levong.pdf
//!
//! NOT READ (said plainly):
//!   * The JOURNAL form of [B] (Artificial Intelligence 12, 1979). The publisher's address
//!     and the government archive's copy (ADA059391) both refused the request. Everything
//!     below marked [B] is from the April 1978 report. If the journal text changed a step,
//!     this file does not know it.
//!   * A. J. Palay, "The B* Tree Search Algorithm - New Results", Artificial Intelligence
//!     19 (1982) 145-163, doi 10.1016/0004-3702(82)90034-0: closed, not reached.
//!   * A. J. Palay, "Searching with Probabilities", PhD thesis, Carnegie-Mellon, 1983
//!     (probability-based B*, "PB*"): the university lists it as not available
//!     electronically. Not reached.
//!   * H. J. Berliner and C. McConnell, "B* probability based search", Artificial
//!     Intelligence 86 (1996) 97-156, doi 10.1016/0004-3702(95)00092-5, and its report
//!     form CMU-CS-94-168: the publisher, the government archive (ADA282551) and the
//!     university report archive all refused or did not answer. Known here ONLY through
//!     [SLIDES] and [PLAAT].
//!   NOTHING in the oracle rests on Palay or on Berliner and McConnell. Section 2c says
//!   what the secondary sources report of them and why it is not followed.
//!
//! ======================================================================================
//! 1. THE ALGORITHM AS PUBLISHED IN [B]
//! ======================================================================================
//!
//! 1a. The two bounds, and what must hold of them.
//!
//!   Q1 [B abstract]: "Any node that is expanded is assigned two values: an upper (or
//!      optimistic) bound and a lower (or pessimistic) bound. During the course of a
//!      search, these bounds at a node tend to converge, producing natural termination of
//!      the search. As long as all nodal bounds in a sub-tree are valid, B* will select
//!      the best arc at the root of that sub-tree."
//!   Q2 [B section II]: "each node has two evaluations: an optimistic one and a
//!      pessimistic one. Together, these provide a range on the values that are (likely)
//!      to be found in the node's sub-tree. [...] If the evaluations are valid bounds,
//!      they do define a range."
//!   Q3 [B section II, reference value 1]: "The optimistic and pessimistic values at each
//!      node delimit the range of values that can still be achieved by optimal selection
//!      of arcs in its sub-tree. These values are updated as the search progresses."
//!   Q4 [B section VI], THE REQUIREMENT OF VALID BOUNDS: "If the evaluation function
//!      estimates do not validly bound the actual value of a node, then errors in arc
//!      selection can occur."
//!   Q5 [B section II]: "For MAX, optimistic values are larger than pessimistic, while
//!      for MIN optimistic values are smaller than pessimistic." (In the figures a node's
//!      pair is written from the point of view of the side that chooses among it and its
//!      siblings: "[30,15]" under the MAX root, "[15,26]" one level down.)
//!
//! 1b. The back-up.
//!
//!   Q6 [B section II]: "In backing up, the best optimistic value of the set of
//!      descendants of a node becomes its pessimistic value, and the best pessimistic
//!      value of the set of descendants becomes its optimistic value. [...] Backing up is
//!      applied iteratively as long as there are new values to back up."
//!   The exchange of the two names is only the change of side (Q5). In ABSOLUTE terms
//!   (every bound a number on MAX's scale, pess <= value <= opt), Q6 reads:
//!       where MAX moves:  pess(n) = max over children of pess,  opt(n) = max of opt
//!       where MIN moves:  pess(n) = min over children of pess,  opt(n) = min of opt
//!   which is word for word [CS 3.1] (C2 below), and is what figure 2 prints (1e).
//!
//! 1c. The termination condition at the root ("separation" is [WIKI]'s word for it).
//!
//!   Q7 [B section II]: "MAX is assumed to be on move at the root [...] MAX need only
//!      show that the pessimistic value of an arc at the root is no worse than the
//!      optimistic value of any of the other arcs at the root. This is the terminal
//!      condition for finding the best arc." And: "In the case of B*, there are no
//!      terminating conditions other than the one previously enunciated."
//!
//! 1d. The two strategies and the published rule for choosing.
//!
//!   Q8 [B section II]: "1) It may try to show that the lower bound of the leftmost node
//!      is no worse than the upper bound of the other nodes at this depth. We will call
//!      this the PROVEBEST strategy. 2) It may try to show that the upper bounds of all
//!      the other nodes at depth 1 are no better than the lower bound of the leftmost
//!      node. We will call this the DISPROVEBEST strategy." (sic: the figure caption, the
//!      steps and the rest of the paper say DISPROVEREST.)
//!   Q9 [B section II, after the steps]: "there is never any point to invoking the
//!      DISPROVEREST strategy unless PESSIM[BESTNODE] = MAXPESS. This is because there
//!      will be at least one node in the alternative set, the value of which cannot be
//!      lowered below MAXPESS. As long as this value is greater than PESSIM[BESTNODE],
//!      then this proof cannot succeed. Also, if two or more successors are tied for the
//!      best OPTIM value, BESTNODE is the one with the smallest range."
//!   Q10 [B section III], the criteria Berliner tested for step 8's "decide STRATEGY":
//!      "1) Number of alternatives considered when making strategy decision at root.
//!          2 - Best plus one alternative. 3 - Best plus two alternatives.
//!          A - All alternatives. T - Only when alternative(s) were tied with Best.
//!       2) Criterion applied to decide strategy.
//!          D - If the sum of the squares of the depths from which came the knowledge of
//!              the optimistic bounds of the alternatives was less than the square of the
//!              depth from which knowledge of the best arc came, then the best
//!              alternative was chosen, else the best arc. This favors exploring
//!              sub-trees which have not yet been explored deeply.
//!          R - Criterion information ("D" above or unity) was divided by the range of
//!              the node (thus favoring the searching of nodes with larger ranges).
//!       3) Value ASPIR was set to: L - At the limit for each strategy.
//!          M - In the middle between the limits for both strategies."
//!   Section II itself gives NO rule beyond Q9; the rule is Q10.
//!
//! 1e. The sixteen steps [B section II, printed page 9], verbatim; "B1" to "B16" are the
//!     paper's own step numbers. The variables: "CURNODE to keep track of the current
//!     node, DEPTH to remember the distance of CURNODE from the root, MAXOPTIM to keep
//!     track of the most optimistic value of all successors to CURNODE, MAXPESS to keep
//!     track of the best pessimistic value of all successors to CURNODE, and the vector
//!     BESTALT to keep track of the value of the side-on-move's best alternative up to
//!     that depth. There are several tests in the algorithm, and all are presented from
//!     MAX's point of view. We introduce the operator "'" to indicate that a quantity
//!     should be complemented to get MIN's point of view; i.e. >' becomes <, MAXPESS'
//!     becomes MAXOPTIM, etc."
//!
//!   B1   DEPTH <- 0; CURNODE <- 0; BESTALT[-2] <- 0;
//!   B2   if DEPTH < 0 then EXIT.
//!   B3   if CURNODE has not been expanded yet then generate, name, and evaluate
//!        successors, give each pointer to parent.
//!   B4   BESTNODE <- name of successor with best OPTIM value;
//!        ALTERN <- name of successor with second best OPTIM value;
//!        MAXOPTIM <- OPTIM[BESTNODE];
//!        MAXPESS <- Value of the best PESSIM value of all successors;
//!   B5   Back up MAXOPTIM and MAXPESS and [sic] far as necessary. If a change is made to
//!        descendants of root, then (DEPTH <- 0; CURNODE <- 0; go to 4);
//!   B6   if MAXOPTIM = MAXPESS then go to 16;                        ! Rule 1
//!   B7   BESTALT[DEPTH] <- BESTALT[DEPTH-2];                         ! Bring down BESTALT
//!   B8   if DEPTH = 0 then decide STRATEGY.
//!        if STRATEGY = DISPROVEREST then
//!           (ASPIR <- MAXPESS; BESTALT[0] <- MAXPESS; BESTALT[-1] <- OPTIM[ALTERN]);
//!        if STRATEGY = PROVEBEST then
//!           (ASPIR <- OPTIM[ALTERN]; BESTALT[-1] <- MAXPESS; BESTALT[0] <- OPTIM[ALTERN]);
//!   B9   if MAXPESS >' BESTALT[DEPTH-1] then goto 16;                ! Rule 2: MIN can do better
//!   B10  if STRATEGY = PROVEBEST then
//!           if MAXPESS' >=' ASPIR then goto 16;                      ! Rule 3: PROVEBEST proof achieved
//!   B11  if MAXOPTIM <' BESTALT[DEPTH] then goto 16;                 ! Rule 4: MAX can do better
//!   B12  if STRATEGY = DISPROVEREST then
//!           if MAXOPTIM' <=' ASPIR then goto 16;                     ! Rule 5: Leg of DISPROVEREST proof
//!   B13  if DEPTH /= 0 then
//!           if OPTIM[ALTERN] >' BESTALT[DEPTH] then BESTALT[DEPTH] <- OPTIM[ALTERN];
//!   B14  if (DEPTH = 0) and (STRATEGY = DISPROVEREST) then CURNODE <- ALTERN
//!        else CURNODE <- BESTNODE;
//!   B15  DEPTH <- DEPTH+1; go to 3.
//!   B16  DEPTH <- DEPTH-1; if DEPTH < 0 then ANSWER <- BESTNODE
//!        else (CURNODE <- PARENT[CURNODE]; go to 2);
//!
//!   The five rules in prose [B section II]:
//!   "Rule 1 - If the optimistic and pessimistic value at a node are identical then the
//!      value of this node is known and the search backs up permanently from this node.
//!    Rules 2 & 4 - When the optimistic value of the node being searched becomes worse
//!      than the BESTALT value at that depth, the search backs up to search the
//!      alternative. This assures that the search backtracks whenever there is a more
//!      optimistic alternative for either side at some earlier node (as in a best-first
//!      search).
//!    Rules 3 & 5 - When doing a PROVEBEST search, if the pessimistic value of a MAX node
//!      is no worse than ASPIR, or when the optimistic value of a MIN node is no better
//!      than ASPIR, this demonstrates that the value of this branch is sufficient to
//!      prove that the sub-tree rooted at the root is no worse than ASPIR. A
//!      complementary set of tests exists for the DISPROVEREST strategy."
//!
//!   HOW THE NODE TO EXPAND IS CHOSEN BELOW THE ROOT: B14 with B4. Below the root the
//!   walk always goes to BESTNODE, "the successor with best OPTIM value" for the side to
//!   move there: where MAX moves the child with the greatest optimistic (upper) bound,
//!   where MIN moves the child with the least pessimistic-for-MAX (lower) bound, ties to
//!   the smallest range (Q9). Only at the root does DISPROVEREST go to ALTERN instead.
//!   The walk stops at the first node not yet expanded (B3) and expands it.
//!
//! 1f. The worked examples [B] prints, with their numbers (pairs are "[opt,pess]").
//!   Figure 1, "Start of a B* search": a MAX root with three arcs
//!       [30,15]   [22,8]   [19,10].
//!   Figure 2, "The PROVEBEST Strategy": the left arc is expanded first (order number 1);
//!       its three successors are printed [15,26] [19,25] [22,30] (MIN's point of view:
//!       lower bounds 15, 19, 22, upper bounds 26, 25, 30). Number 2 expands the first of
//!       them, whose one successor is [26,22]: its 15 is struck and replaced by 22.
//!       Number 3 expands the second, whose successor is [25,23]: its 19 is struck and
//!       replaced by 23. The left arc's [30,15] is struck and replaced by "25,22". Now
//!       22, its pessimistic value, is no worse than 22 and 19: the terminal condition.
//!   Figure 3, "The DISPROVEREST Strategy": number 1 expands the MIDDLE arc [22,8], whose
//!       successor is [8,15]: its 22 is replaced by 15. Number 2 expands the right arc
//!       [19,10], successor [10,14]: its 19 is replaced by 14. Now 15, the pessimistic
//!       value of the left arc, is no worse than 15 and 14: the terminal condition, in
//!       two expansions instead of three.
//!
//! 1g. Nodes that can no longer matter.
//!   Q11 [B section II]: "As backed up values become available, it may be that certain
//!      nodes will become logically eliminated from the search. These may be deleted or
//!      ignored; it is only a matter of convenience in bookkeeping, as they can not
//!      influence the result."
//!   [B] does NOT state as a claim that B* never expands below such a node. Section 4
//!   (iv) says what is tested instead and why.
//!
//! ======================================================================================
//! 2. THE OTHER SOURCES
//! ======================================================================================
//!
//! 2a. [CS], the score-bounded restatement of the two bounds (PRIMARY for [CS], used here
//!     as an independent statement of what [B] requires).
//!   C1 [CS 3.1]: "the pessimistic bound is a lower bound of the best achievable outcome
//!      for Max (assuming rational play from Min). For a fixed node n, the bound pess(n)
//!      is increasing (resp. opti(n) is decreasing) as more and more information is
//!      available. This evolution is such that no false assumption is made on the
//!      expectation of n: the outcome of optimal play from node n on, noted real(n), is
//!      always between pess(n) and opti(n). That is pess(n) <= real(n) <= opti(n)."
//!      "If the node n is terminal then [...] pess(n) = opti(n) = score(n)."
//!   C2 [CS 3.1]: "If n is an internal max-node then pess(n) := max_{s in children(n)}
//!      pess(s), opti(n) := max_{s in children(n)} opti(s). If n is an internal min-node
//!      then pess(n) := min_{s in children(n)} pess(s), opti(n) := min_{s in children(n)}
//!      opti(s)."
//!   C3 [CS 3.3]: "Given a max-node (resp. min-node) n and a child s of n, the subtree
//!      starting at s can safely be pruned if opti(s) <= pess(n) (resp. pess(s) >=
//!      opti(n))."
//!   C4 [CS figure 1], "Example of a cut": a max-node a (pess 0.5, opti 1.0) with
//!      children b (0.0, 1.0), c (0.5, 0.5) and a min-node d (0.0, 0.5) whose children
//!      are e (0.0, 1.0) and f (0.5, 0.5). "The d node is cut because its optimistic
//!      value is smaller or equal to the pessimistic value of its father."
//!   [CS] is a Monte-Carlo method and takes from B* only the bounds; its descent is not
//!   B*'s. Nothing of its descent is used here.
//!
//! 2b. [WIKI], SECONDARY: the usual short restatement, numbered W1 to W6 by me.
//!   W1 "B* systematically expands nodes in order to create "separation," which occurs
//!      when the lower bound of a direct child of the root is at least as large as the
//!      upper bound of any other direct child of the root."
//!   W2 "At the root of the tree, the algorithm applies one of two strategies, called
//!      prove-best and disprove-rest."  "Note that applying the disprove-rest strategy is
//!      pointless until the lower bound of the child node that has the highest upper
//!      bound is the highest among all lower bounds. The original algorithm description
//!      did not give any further guidance on which strategy to select."
//!   W3 "In the prove-best strategy, the algorithm selects the node associated with the
//!      highest upper bound." "The disprove-rest strategy selects the child of the root
//!      that has the second-highest upper bound."
//!   W4 "Once a child of the root has been selected (using prove-best or disprove-rest)
//!      then the algorithm descends to a leaf node by repeatedly selecting the child that
//!      has the highest upper bound." With, for two players: "the only change is to
//!      interpret "best" with respect to the side moving in that node."
//!   W5 "When a leaf node is reached, the algorithm generates all successor nodes and
//!      assigns intervals to them using the evaluation function."
//!   W6 "Then the intervals of all nodes have to be backed up using the backup
//!      operation."
//!   and on soundness: "The interval is supposed to contain the true value of that node.
//!   If all intervals attached to leaf nodes satisfy this property, then B* will identify
//!   an optimal path to the goal state." "If intervals are incorrect (in the sense that
//!   the game-theoretic value of the node is not contained within the interval), then B*
//!   might not be able to identify the correct path."
//!
//! 2c. [PLAAT] and [SLIDES], SECONDARY.
//!   [PLAAT 2.3]: "B* stops searching as soon as the backed-up value of the pessimistic
//!   bound of the best move is greater or equal to the backed-up value of the optimistic
//!   bound. [...] A problem with B* is to find reliable heuristic bounds. [...] The work
//!   on B* was extended by Palay to include probability distributions, leading to an
//!   algorithm called PB*." [PLAAT 3.3.2]: "Berliner has suggested that the search can be
//!   stopped as soon as a lower bound on the value of the best move is equal to an upper
//!   bound on the value of the other moves (f-best >= f+rest)."
//!   [SLIDES], of Berliner and McConnell 1996: a node carries "RealVal, best estimate of
//!   the true value of a node", "OptVal, optimistic value of a node for the
//!   side-on-move", "PessVal, optimistic value of a node for the side-not-on-move" and
//!   "OptPrb, probability [that] a certain value can be achieved by future searches of
//!   the subtree rooted at this node"; the search has a "select" phase and a "verify"
//!   phase, "both phases governed by an effort limit", stopping when a move is "clearly
//!   best" in a probabilistic sense.
//!   That later algorithm is a DIFFERENT one: its lower figure is an estimate
//!   ("RealVal"), its stop is a likelihood and an effort limit, not a proof. It is not
//!   the algorithm of [B] and makes no claim of the kind of Q1. It is not implemented
//!   here; the negative test of section 4 shows what happens to Q7 when the pessimistic
//!   figure is an estimate.
//!
//! ======================================================================================
//! 3. WHERE THE SOURCES DIFFER, AND WHAT THIS FILE FOLLOWS
//! ======================================================================================
//!
//!   D1 Bounds and back-up: [B] Q6 and [CS] C2 agree. [WIKI]'s "Backup process" states
//!      only the maximising case ("a parent's lower bound is set to the maximum of the
//!      lower bounds of the children") and leaves the minimising case to its last
//!      section. Followed: [B] = [CS].
//!   D2 Replace or tighten: [B] REPLACES a node's pair by the backed-up pair ("backed up
//!      values are shown above the bracketed values they replace"). [CS 3.2] only ever
//!      tightens ("pess(n) := max(pess(n), pess(s))"). The two are the same thing when a
//!      node's first pair contains the pair backed up from its children's first pairs.
//!      Followed: [B] (replace). The generator makes trees of both kinds (section 6) and
//!      the harness uses only the kind on which the two coincide.
//!   D3 Termination: [B] "no worse than", [WIKI] "at least as large as", [PLAAT] ">=":
//!      all the same non-strict test. Followed. ([PLAAT 2.3]'s wording drops "of the
//!      other moves"; its 3.3.2 has it.)
//!   D4 The strategy rule: [WIKI] says the original gives no guidance beyond W2. That is
//!      true of [B] section II and not of its section III (Q10). Followed: [B] Q9 as a
//!      hard condition, then Q10 criterion D with ASPIR at the limit ("L"), by default
//!      with "2" (best plus one alternative). Criteria R, T and ASPIR "M" are NOT
//!      implemented (section 8, items 9 and 10).
//!   D5 The control: [B]'s sixteen steps stay in the tree after an expansion and climb by
//!      rules 2 to 5; [WIKI] W1 to W6 walk down from the root for every expansion. BOTH
//!      are implemented (`bstar_steps_1_to_16`, the reference, and `bstar_root_descent`).
//!      Their expansion orders are compared and the count printed as an observation, not
//!      claimed by any source. They are NOT always the same, for two reasons seen here:
//!      (a) a tie: after an expansion that leaves the root arcs' pairs unchanged the
//!      steps go on below CURNODE unless an alternative is strictly more optimistic
//!      (B9 and B11 are strict), while a fresh walk from the root breaks a tie between
//!      CURNODE's branch and a sibling by range and position (traced by hand on one
//!      random tree); (b) by construction, the walk from the root decides the strategy
//!      anew for every expansion, the steps only when B5 or B16 brings them back to the
//!      root. Claims (i) to (iv) are tested on both forms.
//!   D6 The descent below the root: [B] B4/B14 and [WIKI] W4 agree (best optimistic value
//!      for the side to move). Followed.
//!   D7 Unevaluated children: [CS 3.2] lets a node have children not yet created, with a
//!      dummy child at [minscore, maxscore]. [B] B3 generates and evaluates all
//!      successors at once. Followed: [B].
//!
//! ======================================================================================
//! 4. THE PUBLISHED CLAIMS, AND EXACTLY WHAT IS TESTED
//! ======================================================================================
//!
//!   (i)   CORRECTNESS, Q1 with Q7: "As long as all nodal bounds in a sub-tree are valid,
//!         B* will select the best arc at the root of that sub-tree", the best arc being
//!         one whose "backed-up minimax value [...] is no worse than that of any other
//!         arc at the root". TESTED EXACTLY SO: on trees whose every first pair brackets
//!         the node's true minimax value, when the search ends by the terminal condition
//!         Q7 (pess of the chosen arc >= opt of every other arc, checked on the final
//!         pairs), the chosen arc's true minimax value is >= every other arc's. Not
//!         tested, because not claimed: that the chosen arc's exact value is known, or
//!         that the chosen arc is unique.
//!   (ii)  VALIDITY IS KEPT, Q3 and C1 ("pess(n) <= real(n) <= opti(n)" always): after
//!         every back-up, at every evaluated node, pess <= true value <= opt.
//!   (iii) THE BACK-UP RULE, Q6 = C2: after every back-up, every expanded node's pair is
//!         exactly the rule applied to its children's pairs, and every evaluated node not
//!         yet expanded still holds its first pair. (Checked against a from-scratch
//!         recomputation over the set of expanded nodes, `replay_bounds`, which shares no
//!         code with the search's own incremental back-up.)
//!   (iv)  NO WORK BELOW WHAT IS SEPARATED OUT. [B] does not claim it in words (Q11 says
//!         only that such nodes "can not influence the result"); [CS] C3 says such a
//!         subtree "can safely be pruned". What is tested, as a property that FOLLOWS
//!         from B4, B14, Q9 and Q7 (argument in section 5d): the reference never expands
//!         a node below a root arc whose opt is <= the pess of another root arc, and
//!         never walks through an edge that C3 would cut. For another implementation the
//!         harness COUNTS such expansions and does not fail on them.
//!   (v)   MONOTONE, C1 ("pess(n) is increasing (resp. opti(n) is decreasing)"): on the
//!         trees where a first pair contains what its children back up (section 6), no
//!         pair ever widens.
//!   NEGATIVE (Q4, and [WIKI] "If intervals are incorrect [...] B* might not be able to
//!         identify the correct path"): a pinned tree where ONE pessimistic value is an
//!         estimate lying above the true value, on which the terminal condition Q7 is
//!         met and the arc chosen is the worse one; and the same tree with that one value
//!         made valid, on which the better arc is chosen.
//!
//! ======================================================================================
//! 5. THE ORACLE: HOW THE STEPS ARE READ
//! ======================================================================================
//!
//! 5a. All bounds are kept ABSOLUTE (MAX's scale): `lo` = pessimistic, `hi` = optimistic,
//!     lo <= hi. For the side to move at CURNODE, a successor's OPTIM and PESSIM are
//!         MAX to move:  OPTIM = hi, PESSIM = lo, "better" = greater
//!         MIN to move:  OPTIM = lo, PESSIM = hi, "better" = smaller
//!     so MAXOPTIM/MAXPESS are, where MAX moves, (max hi, max lo) = (hi, lo) of CURNODE,
//!     and where MIN moves, (min lo, min hi) = (lo, hi) of CURNODE: B5 is Q6.
//!
//! 5b. The primes. In B9, B11, B13 the quantities are the mover's own and the comparison
//!     flips for MIN (">'" is "better than"). In B10 and B12 the primed quantity is "the
//!     same absolute bound whoever moves" (MAXPESS' = lo of CURNODE, MAXOPTIM' = hi of
//!     CURNODE) and the comparison with ASPIR, which is always on MAX's scale, does NOT
//!     flip: B10 is lo(CURNODE) >= ASPIR, B12 is hi(CURNODE) <= ASPIR. This is forced by
//!     the prose of rules 3 and 5 ("the optimistic value of a MIN node is no better than
//!     ASPIR": MIN's optimistic value is the lower bound, "no better" for MIN is "not
//!     smaller"). Complementing both the quantity and the sign would give
//!     lo(CURNODE) <= ASPIR, which proves nothing (section 8, item 2).
//!
//! 5c. The terminal condition is tested explicitly at B8, as
//!         T:  PESSIM[BESTNODE] >= OPTIM[ALTERN]
//!     before the strategy is decided, and B10 at DEPTH = 0 uses PESSIM[BESTNODE] in
//!     place of MAXPESS. Both are needed: as printed, the only way out at the root short
//!     of full convergence is B10 under PROVEBEST with ASPIR = OPTIM[ALTERN], which tests
//!     MAXPESS, not the pessimistic value OF BESTNODE; and under DISPROVEREST B9 is
//!     strict, so with equality the printed steps return to the root for ever (section 8,
//!     items 1 and 3; the first is pinned by a test).
//!     T on BESTNODE loses nothing against Q7's "an arc": if some arc X is separated then
//!     hi(X) >= lo(X) >= hi of every other, so X has the best OPTIM, and any arc tied
//!     with it has range 0 at the same value; by Q9's tie rule BESTNODE is then such an
//!     arc and is separated too.
//!
//! 5d. Why (iv) follows. PROVEBEST works below BESTNODE. If another arc Y had
//!     lo(Y) >= hi(BESTNODE), Y would be tied for the best OPTIM with range 0, BESTNODE
//!     would have range 0 too (Q9) and T would hold. DISPROVEREST works below ALTERN and
//!     only when lo(BESTNODE) = MAXPESS (Q9); if lo(Y) >= hi(ALTERN) for an arc Y then
//!     MAXPESS >= hi(ALTERN) and T holds. Below the root the walk takes, where MAX
//!     moves, the child with the greatest hi: C3 would cut it only if hi(s) <= lo(n),
//!     that is hi(n) = lo(n), which B6 stops; likewise where MIN moves.
//!
//! 5e. A node whose two values are equal is never expanded, and a terminal node (no
//!     successors) has equal values, so B3 never meets a node without successors: the
//!     BESTNODE of a node whose pair is not closed is never closed itself (where MAX
//!     moves BESTNODE has hi(n); were it closed, lo(n) >= hi(n)), and ALTERN at the root
//!     under Q9 and not-T has hi > MAXPESS >= lo.
//!
//! 5f. "Which strategy was used at each step": one step = one expansion. The strategy
//!     recorded with an expansion is the STRATEGY variable at that moment, that is the
//!     one decided the last time the walk left the root (B8). The root's own expansion
//!     (the first pass through B3) precedes any strategy and is not listed, as in the
//!     figures, whose order numbers start below the root.
//!
//! ======================================================================================
//! 6. THE ABSTRACT TREES
//! ======================================================================================
//!
//!   A `Tree` is finite, the sides alternate, MAX moves at the root. Every node carries
//!   the pair (pess, opt) it gets WHEN FIRST EVALUATED, on MAX's scale. A node without
//!   successors is terminal and its pair is closed on its value (C1). A node's pair
//!   during a search is: its first pair while it is not expanded; the back-up of its
//!   children's pairs once it is.
//!
//!   THE GENERATOR'S GUARANTEE OF THE BRACKET (`random_tree`). The tree is built from
//!   the leaves up. A terminal node gets a random value v and the pair (v, v). An inner
//!   node is built after its children; with (L, U) the back-up rule applied to
//!       nested = true:   the children's FIRST pairs
//!       nested = false:  the children's TRUE values (so L = U = the node's true value)
//!   it gets the first pair (L - a, U + b) with random a, b >= 0. By induction every
//!   first pair brackets the node's true minimax value: a terminal pair does; and if
//!   each child's pair brackets the child's true value then max (or min) of the lower
//!   ends is <= the max (min) of the true values <= the max (min) of the upper ends.
//!   With nested = true, moreover, expanding a node can only tighten its pair, and so by
//!   induction no pair ever widens in any search: C1's monotone property, and the case
//!   in which "replace" (D2) and "tighten" are the same. With nested = false a pair may
//!   WIDEN on expansion while staying valid: [B] allows this ("these provide a range on
//!   the values that are (likely) to be found"), claims (i) to (iii) still hold, and the
//!   reference is tested on both kinds. The test `generator_guarantees_the_bracket`
//!   checks the guarantee itself against an independent minimax. Two sets of sizes are
//!   used: `params_for` (depth 2 to 6, up to 4 successors, many trees that end in a few
//!   expansions) and `hard_params_for` (depth 4 to 6, no terminal node above depth 3,
//!   few distinct values under wide first pairs: up to some tens of expansions).
//!
//!   [B] Appendix A's own generator (uniform width, endless depth, each successor's
//!   bounds drawn inside the parent's, "at least one descendant must have an optimistic
//!   value equal to that of the parent, and one must have a pessimistic value equal to
//!   that of the parent") defines no true value and no end, so claim (i) cannot be
//!   checked on it; it is not reproduced. Its proviso is the special case a = b = 0 of
//!   nested = true, which the generator produces at least one time in sixteen per node.
//!
//! ======================================================================================
//! 7. HOW ANOTHER IMPLEMENTATION IS CHECKED AGAINST THIS
//! ======================================================================================
//!
//!   An adapter implements
//!
//!       pub trait BStarUnderTest {
//!           fn name(&self) -> String;
//!           fn solve(&mut self, tree: &Tree) -> Outcome;
//!           fn claims_order_of(&self) -> Option<(Form, StrategyRule)> { None }
//!       }
//!       pub struct Outcome {
//!           pub answer: usize,                       // index into tree.children(tree.root)
//!           pub termination: Termination,            // OnlyMove | Separation | Converged | Limit
//!           pub expansions: Vec<usize>,              // node ids in the order expanded, root not listed
//!           pub bounds: Vec<Option<(Val, Val)>>,     // final (pess, opt) per node id, MAX's scale;
//!                                                    // None = never evaluated
//!           pub root_trace: Vec<Vec<(Val, Val)>>,    // after each expansion, the root arcs' pairs;
//!                                                    // may be left empty
//!       }
//!
//!   and reads a tree only through `tree.root`, `tree.children(n)`, `tree.mover(n)`,
//!   `tree.is_terminal(n)`, `tree.first_eval(n)`. Then
//!
//!       check_bstar_under_test(&mut adapter, 0..N)   // hand-made trees, then seeds
//!
//!   runs, per tree (all SOUND, nested = true, MAX at the root):
//!     (legal) every listed expansion is of a non-terminal node, not the root, not
//!             expanded before, whose parent is expanded;
//!     (i)     if the implementation says Separation or Converged: its own final pairs
//!             satisfy Q7 for its answer, AND the answer's true minimax value is >= every
//!             other root arc's; if it says OnlyMove the root has one arc; Limit is
//!             counted and nothing is claimed of it;
//!     (ii)    every pair it reports, final or in the root trace, brackets the true
//!             value;
//!     (iii)   every expanded node's reported pair is the back-up rule applied to its
//!             children's reported pairs, every evaluated unexpanded node's is its first
//!             pair, and each row of the root trace equals the replay of its own
//!             expansions up to there;
//!     (cmp)   only if `claims_order_of` names a form and a rule: the same expansions in
//!             the same order as that form of the reference;
//!   and counts, without failing: expansions below a root arc already separated out (iv).
//!   An implementation with a root where MIN moves negates its values in the adapter.
//!   An implementation whose pessimistic value is an ESTIMATE fails (ii) at once: that is
//!   the point of the negative test, and `NaiveBStar { estimate_as_pessimistic: true }`
//!   is the deliberately wrong solver that shows it, with two others, in
//!   `harness_rejects_wrong_solvers`.
//!
//! ======================================================================================
//! 8. AMBIGUITIES AND ERRORS IN THE PUBLISHED ALGORITHM, AND THE CHOICE TAKEN
//! ======================================================================================
//!
//!   1. ERROR. B10 at the root answers without the terminal condition. With arcs
//!      [30,10] and [20,20], PROVEBEST: BESTNODE is the first, ASPIR = OPTIM[ALTERN] =
//!      20, MAXPESS = 20 (the SECOND arc's), so "MAXPESS >= ASPIR" sends to B16 and
//!      ANSWER <- BESTNODE, the first arc, whose value may be 10. Choice: T on
//!      PESSIM[BESTNODE] (5c). Pinned by `printed_step_10_at_the_root_...`.
//!   2. AMBIGUITY. The prime on both the quantity and the comparison in B10 and B12.
//!      Choice: 5b, from the prose of rules 3 and 5.
//!   3. ERROR. No step tests Q7 when the strategy is DISPROVEREST and the pessimistic
//!      value of BESTNODE EQUALS the optimistic value of ALTERN (the end of figure 3: 15
//!      against 15): B9 is strict, B12 sends ALTERN's subtree back to the root, and the
//!      steps go round unless "decide STRATEGY" happens to say PROVEBEST. Choice: T (5c).
//!   4. AMBIGUITY. One successor: ALTERN and OPTIM[ALTERN] are undefined. Choice: at the
//!      root the single arc is the answer at once ([B] section IV.3: "If there is only
//!      one legal successor to the root node, any iterative solution technique can
//!      easily check for this condition and indicate this is the best successor without
//!      further analysis"); below the root B13 is skipped.
//!   5. AMBIGUITY. Ties. Q9 breaks ties for BESTNODE by smallest range and says no more.
//!      Choice: then the earliest successor; the same order (best OPTIM, smallest range,
//!      earliest) picks ALTERN among the rest.
//!   6. AMBIGUITY. Q9 says DISPROVEREST has "never any point" unless PESSIM[BESTNODE] =
//!      MAXPESS; it does not forbid it. Choice: forbidden under every rule.
//!   7. AMBIGUITY. Criterion D, "the depth from which came the knowledge" of a bound.
//!      Choice: the depth (root = 0) of the not-yet-expanded node whose first pair
//!      supplies the root arc's optimistic value through the back-up, following at each
//!      expanded node the first child that supplies it. For "the best arc" the text does
//!      not say which of its two bounds; choice: its optimistic bound too. The
//!      alternatives "considered" are taken in order of OPTIM, whether or not they still
//!      need disproving.
//!   8. AMBIGUITY. B5, "Back up [...] as far as necessary. If a change is made to
//!      descendants of root". Choice: recompute ancestors until one does not change;
//!      "descendants of root" = the root's immediate successors (the arcs), the only
//!      reading under which the walk ever continues below the root.
//!   9. NOT IMPLEMENTED: ASPIR "M" ("in the middle"). [B] gives no formula for how T,
//!      B9 to B12 and the return to the root work with it beyond "the search reverts to
//!      the root to determine whether the proof is complete".
//!  10. NOT IMPLEMENTED: criteria R ("divided by the range of the node": which node, the
//!      arc or the frontier node, is not said) and T ("Only when alternative(s) were tied
//!      with Best": tied in what is not said).
//!  11. NAMING. "DISPROVEBEST" twice in section II for what is DISPROVEREST everywhere
//!      else; "and far as necessary" in B5 for "as far".
//!  12. B1's "BESTALT[-2] <- 0" is never read before B8 overwrites BESTALT[0]; kept as
//!      printed.
//!  13. The steps assume sides that alternate (BESTALT[DEPTH-2] is "the same side two
//!      plies up") and MAX at the root. The trees here are so.
//!  14. THE REPORT, NOT THE JOURNAL (section 0).

#![allow(dead_code)]

use std::collections::BTreeSet;

// ---------------------------------------------------------------------------------------
// The abstract trees (section 6 of the head comment)
// ---------------------------------------------------------------------------------------

pub type Val = i64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mover {
    Max,
    Min,
}

impl Mover {
    pub fn other(self) -> Mover {
        match self {
            Mover::Max => Mover::Min,
            Mover::Min => Mover::Max,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub mover: Mover,
    pub children: Vec<usize>,
    /// The pessimistic value given when the node is first evaluated (MAX's scale).
    pub pess0: Val,
    /// The optimistic value given when the node is first evaluated (MAX's scale).
    pub opt0: Val,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub root: usize,
    pub parent: Vec<Option<usize>>,
    pub depth: Vec<u32>,
}

impl Tree {
    fn finish(nodes: Vec<Node>, root: usize) -> Tree {
        let n = nodes.len();
        let mut parent = vec![None; n];
        let mut depth = vec![0u32; n];
        let mut seen = vec![false; n];
        let mut stack = vec![root];
        seen[root] = true;
        while let Some(x) = stack.pop() {
            for &c in &nodes[x].children {
                assert!(!seen[c], "not a tree");
                seen[c] = true;
                assert!(nodes[c].mover != nodes[x].mover, "the sides must alternate");
                parent[c] = Some(x);
                depth[c] = depth[x] + 1;
                stack.push(c);
            }
        }
        assert!(seen.iter().all(|&s| s), "a node is not reachable from the root");
        assert!(nodes[root].mover == Mover::Max, "MAX moves at the root");
        assert!(!nodes[root].children.is_empty(), "the root must have a successor");
        for nd in &nodes {
            assert!(nd.pess0 <= nd.opt0, "pess must not exceed opt");
            if nd.children.is_empty() {
                assert!(nd.pess0 == nd.opt0, "a terminal node's pair is closed on its value");
            }
        }
        Tree { nodes, root, parent, depth }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn children(&self, n: usize) -> &[usize] {
        &self.nodes[n].children
    }
    pub fn mover(&self, n: usize) -> Mover {
        self.nodes[n].mover
    }
    pub fn is_terminal(&self, n: usize) -> bool {
        self.nodes[n].children.is_empty()
    }
    /// The pair (pess, opt) the node gets when first evaluated.
    pub fn first_eval(&self, n: usize) -> (Val, Val) {
        (self.nodes[n].pess0, self.nodes[n].opt0)
    }
    /// The node reached from the root by the given child indices.
    pub fn at(&self, path: &[usize]) -> usize {
        let mut n = self.root;
        for &i in path {
            n = self.nodes[n].children[i];
        }
        n
    }
    /// The root arc (index into the root's successors) above a node that is not the root.
    pub fn root_arc_of(&self, mut n: usize) -> usize {
        while self.depth[n] > 1 {
            n = self.parent[n].unwrap();
        }
        self.children(self.root).iter().position(|&c| c == n).unwrap()
    }
    pub fn max_depth(&self) -> u32 {
        self.depth.iter().copied().max().unwrap_or(0)
    }
}

/// THE BACK-UP RULE, Q6 = C2, in absolute terms. The one place it is written for the
/// checks; the searches below compute it their own way (B4/B5) and are checked against it.
pub fn back_up_rule(mover: Mover, pairs: &[(Val, Val)]) -> (Val, Val) {
    assert!(!pairs.is_empty());
    match mover {
        // C2: "pess(n) := max pess(s), opti(n) := max opti(s)"
        Mover::Max => (pairs.iter().map(|p| p.0).max().unwrap(), pairs.iter().map(|p| p.1).max().unwrap()),
        // C2: "pess(n) := min pess(s), opti(n) := min opti(s)"
        Mover::Min => (pairs.iter().map(|p| p.0).min().unwrap(), pairs.iter().map(|p| p.1).min().unwrap()),
    }
}

/// The true minimax value of every node, from the terminal values alone.
pub fn true_values(t: &Tree) -> Vec<Val> {
    fn rec(t: &Tree, n: usize, out: &mut Vec<Val>) -> Val {
        let v = if t.is_terminal(n) {
            t.nodes[n].pess0
        } else {
            let vals: Vec<Val> = t.children(n).iter().map(|&c| rec(t, c, out)).collect();
            match t.mover(n) {
                Mover::Max => *vals.iter().max().unwrap(),
                Mover::Min => *vals.iter().min().unwrap(),
            }
        };
        out[n] = v;
        v
    }
    let mut out = vec![0; t.len()];
    rec(t, t.root, &mut out);
    out
}

/// Every first pair (the root's aside: the root is never evaluated) brackets the true value.
pub fn is_sound(t: &Tree) -> bool {
    let tv = true_values(t);
    (0..t.len()).all(|n| n == t.root || (t.nodes[n].pess0 <= tv[n] && tv[n] <= t.nodes[n].opt0))
}

/// The pair of every evaluated node given WHICH nodes are expanded, from scratch: a node
/// not expanded holds its first pair, an expanded node the back-up rule of its children.
/// `None` for nodes never evaluated. The root must be expanded.
pub fn replay_bounds(t: &Tree, expanded: &[bool]) -> Vec<Option<(Val, Val)>> {
    fn rec(t: &Tree, n: usize, expanded: &[bool], out: &mut Vec<Option<(Val, Val)>>) -> (Val, Val) {
        let b = if expanded[n] {
            let pairs: Vec<(Val, Val)> = t.children(n).iter().map(|&c| rec(t, c, expanded, out)).collect();
            back_up_rule(t.mover(n), &pairs)
        } else {
            t.first_eval(n)
        };
        out[n] = Some(b);
        b
    }
    assert!(expanded[t.root]);
    let mut out = vec![None; t.len()];
    rec(t, t.root, expanded, &mut out);
    out
}

/// C3: the subtree at `s`, a child of `n`, "can safely be pruned".
pub fn cs_cut(mover_at_n: Mover, n_pair: (Val, Val), s_pair: (Val, Val)) -> bool {
    match mover_at_n {
        Mover::Max => s_pair.1 <= n_pair.0, // opti(s) <= pess(n)
        Mover::Min => s_pair.0 >= n_pair.1, // pess(s) >= opti(n)
    }
}

// ----- building trees by hand ------------------------------------------------------------

/// A terminal node worth the value, or an inner node with its first (pess, opt) and its
/// successors.
#[derive(Clone, Debug)]
pub enum Spec {
    T(Val),
    N(Val, Val, Vec<Spec>),
}

use Spec::{N, T};

/// A tree whose MAX root has the given arcs; sides alternate below.
pub fn build(root_arcs: Vec<Spec>) -> Tree {
    fn add(nodes: &mut Vec<Node>, s: &Spec, mover: Mover) -> usize {
        match s {
            Spec::T(v) => {
                nodes.push(Node { mover, children: vec![], pess0: *v, opt0: *v });
            }
            Spec::N(lo, hi, kids) => {
                assert!(!kids.is_empty(), "an inner node needs a successor");
                let children: Vec<usize> = kids.iter().map(|k| add(nodes, k, mover.other())).collect();
                nodes.push(Node { mover, children, pess0: *lo, opt0: *hi });
            }
        }
        nodes.len() - 1
    }
    let mut nodes = Vec::new();
    let children: Vec<usize> = root_arcs.iter().map(|k| add(&mut nodes, k, Mover::Min)).collect();
    // The root is never evaluated; it carries the widest pair of its arcs as a placeholder.
    let lo = children.iter().map(|&c| nodes[c].pess0).min().unwrap();
    let hi = children.iter().map(|&c| nodes[c].opt0).max().unwrap();
    nodes.push(Node { mover: Mover::Max, children, pess0: lo, opt0: hi });
    let root = nodes.len() - 1;
    Tree::finish(nodes, root)
}

// ----- the seeded generator ----------------------------------------------------------------

/// splitmix64.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678_9ABC_DEF1))
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in 0..n.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    pub max_depth: u32,
    pub max_branch: u64,
    /// Terminal values are drawn in 0..value_range.
    pub value_range: u64,
    /// Each end of an inner node's first pair is pushed out by 0..=slack.
    pub slack: u64,
    /// Percent chance that a node above the depth limit is terminal anyway.
    pub stop_pct: u64,
    /// No node above this depth is terminal.
    pub min_terminal_depth: u32,
    /// See section 6.
    pub nested: bool,
}

pub fn params_for(seed: u64, nested: bool) -> GenParams {
    GenParams {
        max_depth: 2 + (seed % 5) as u32,
        max_branch: 2 + (seed / 5) % 3,
        value_range: [4, 20, 100][((seed / 15) % 3) as usize],
        slack: [0, 3, 10][((seed / 45) % 3) as usize],
        stop_pct: 10,
        min_terminal_depth: 1,
        nested,
    }
}

/// Deeper trees with narrow values under wide first pairs: many expansions per search.
pub fn hard_params_for(seed: u64, nested: bool) -> GenParams {
    GenParams {
        max_depth: 4 + (seed % 3) as u32,
        max_branch: 2 + (seed / 3) % 2,
        value_range: [3, 10, 40][((seed / 6) % 3) as usize],
        slack: [4, 20][((seed / 18) % 2) as usize],
        stop_pct: 5,
        min_terminal_depth: 3,
        nested,
    }
}

/// A random tree and, as the generator itself computed them, the true values.
pub fn random_tree_with_truth(seed: u64, p: GenParams) -> (Tree, Vec<Val>) {
    fn widen(r: &mut Rng, p: &GenParams) -> Val {
        if r.below(4) == 0 {
            0
        } else {
            r.below(p.slack + 1) as Val
        }
    }
    fn gen(nodes: &mut Vec<Node>, truth: &mut Vec<Val>, r: &mut Rng, p: &GenParams, depth: u32, mover: Mover) -> usize {
        let terminal = depth >= p.max_depth || (depth >= p.min_terminal_depth && r.below(100) < p.stop_pct);
        if terminal {
            let v = r.below(p.value_range) as Val;
            nodes.push(Node { mover, children: vec![], pess0: v, opt0: v });
            truth.push(v);
            return nodes.len() - 1;
        }
        let mut k = 1 + r.below(p.max_branch);
        if depth == 0 && k == 1 && r.below(4) != 0 {
            k = 2;
        }
        let children: Vec<usize> = (0..k).map(|_| gen(nodes, truth, r, p, depth + 1, mover.other())).collect();
        let exact: Vec<(Val, Val)> = children.iter().map(|&c| (truth[c], truth[c])).collect();
        let tv = back_up_rule(mover, &exact).0;
        let (l, u) = if p.nested {
            let first: Vec<(Val, Val)> = children.iter().map(|&c| (nodes[c].pess0, nodes[c].opt0)).collect();
            back_up_rule(mover, &first)
        } else {
            (tv, tv)
        };
        let a = widen(r, p);
        let b = widen(r, p);
        nodes.push(Node { mover, children, pess0: l - a, opt0: u + b });
        truth.push(tv);
        nodes.len() - 1
    }
    let mut r = Rng::new(seed);
    let mut nodes = Vec::new();
    let mut truth = Vec::new();
    let root = gen(&mut nodes, &mut truth, &mut r, &p, 0, Mover::Max);
    (Tree::finish(nodes, root), truth)
}

pub fn random_tree(seed: u64, p: GenParams) -> Tree {
    random_tree_with_truth(seed, p).0
}

/// The same tree with every inner node's PESSIMISTIC value replaced by an ESTIMATE of its
/// true value (true value plus noise in -spread..=spread, capped at the optimistic
/// value): no longer a bound. For the negative tests only.
pub fn with_estimates_as_pessimistic(t: &Tree, seed: u64, spread: u64) -> Tree {
    let tv = true_values(t);
    let mut r = Rng::new(seed ^ 0xE571_3A7E);
    let mut nodes = t.nodes.clone();
    for n in 0..nodes.len() {
        if n != t.root && !nodes[n].children.is_empty() {
            let noise = r.below(2 * spread + 1) as Val - spread as Val;
            nodes[n].pess0 = (tv[n] + noise).min(nodes[n].opt0);
        }
    }
    Tree::finish(nodes, t.root)
}

// ---------------------------------------------------------------------------------------
// THE ORACLE (sections 1e and 5 of the head comment)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Strategy {
    ProveBest,
    DisproveRest,
}

/// Q10, "number of alternatives considered when making strategy decision at root".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Alternatives {
    /// "2 - Best plus one alternative."
    Two,
    /// "3 - Best plus two alternatives."
    Three,
    /// "A - All alternatives."
    All,
}

/// What B8's "decide STRATEGY" does. Under every rule DISPROVEREST is taken only when
/// PESSIM[BESTNODE] = MAXPESS (Q9; section 8, item 6).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StrategyRule {
    /// Always PROVEBEST (figure 2; [B] section VI calls B* with only this strategy and
    /// the terminal condition "the best-first algorithm used for the column headed BF").
    ProveBestOnly,
    /// DISPROVEREST whenever Q9 allows it (figure 3).
    DisproveRestWhenAllowed,
    /// Q10 criterion D with ASPIR at the limit: Berliner's "2DL", "3DL", "ADL".
    DepthSquares(Alternatives),
}

pub const ALL_RULES: [StrategyRule; 5] = [
    StrategyRule::ProveBestOnly,
    StrategyRule::DisproveRestWhenAllowed,
    StrategyRule::DepthSquares(Alternatives::Two),
    StrategyRule::DepthSquares(Alternatives::Three),
    StrategyRule::DepthSquares(Alternatives::All),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
    /// [B]'s sixteen steps: the reference.
    Steps1To16,
    /// [WIKI] W1 to W6: a walk from the root for every expansion.
    RootDescent,
}

pub const ALL_FORMS: [Form; 2] = [Form::Steps1To16, Form::RootDescent];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Termination {
    /// The root has one arc (section 8, item 4).
    OnlyMove,
    /// Q7 holds for the answer.
    Separation,
    /// Rule 1 at the root (B6 then B16): the root's two values are equal. Implies Q7 for
    /// the answer by the tie rule of Q9 (section 5c); the tests check that it does.
    Converged,
    /// For implementations under test that give up. The reference never does.
    Limit,
}

/// What is checked while the search runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Audit {
    Off,
    /// (iii) after every back-up. For trees whose bounds are not valid.
    BackUpRule,
    /// (ii) and (iii) after every back-up, and (v) if `nested`.
    Sound { nested: bool },
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub rule: StrategyRule,
    pub audit: Audit,
}

impl Default for Options {
    fn default() -> Options {
        Options { rule: StrategyRule::DepthSquares(Alternatives::Two), audit: Audit::Off }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Step {
    /// The STRATEGY in force when the node was expanded (section 5f).
    pub strategy: Strategy,
    /// The node expanded.
    pub node: usize,
    /// The root arc it lies below (index into the root's successors).
    pub root_arc: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BStarResult {
    /// THE MOVE CHOSEN AT THE ROOT: an index into the root's successors.
    pub answer: usize,
    pub termination: Termination,
    /// THE ROOT ARCS' FINAL BOUNDS, (pess, opt) each, MAX's scale.
    pub root_children: Vec<(Val, Val)>,
    /// WHICH STRATEGY WAS USED AT EACH STEP, one step per expansion.
    pub steps: Vec<Step>,
    /// THE ORDER OF EXPANSIONS (node ids; the root, always first, is not listed).
    pub expansions: Vec<usize>,
    /// The final pair of every node; `None` = never evaluated.
    pub bounds: Vec<Option<(Val, Val)>>,
    /// After each expansion and its back-up, the root arcs' pairs.
    pub root_trace: Vec<Vec<(Val, Val)>>,
    /// (iv): expansions below a root arc whose opt was <= another arc's pess.
    pub below_eliminated: u64,
    /// (iv): expansions reached through an edge C3 would cut.
    pub through_cs_cut: u64,
}

/// B4 for one node.
#[derive(Clone, Copy, Debug)]
struct Pick {
    best: usize,
    altern: Option<usize>,
    maxoptim: Val,
    maxpess: Val,
}

struct State<'a> {
    t: &'a Tree,
    lo: Vec<Val>,
    hi: Vec<Val>,
    evaluated: Vec<bool>,
    expanded: Vec<bool>,
    audit: Audit,
    truth: Vec<Val>,
    last: Vec<Option<(Val, Val)>>,
    steps: Vec<Step>,
    root_trace: Vec<Vec<(Val, Val)>>,
    below_eliminated: u64,
    through_cs_cut: u64,
}

/// ">'": "better than" for the side to move (section 5a).
fn better(m: Mover, a: Val, b: Val) -> bool {
    match m {
        Mover::Max => a > b,
        Mover::Min => a < b,
    }
}

impl<'a> State<'a> {
    fn new(t: &'a Tree, audit: Audit) -> State<'a> {
        let n = t.len();
        let mut evaluated = vec![false; n];
        evaluated[t.root] = true;
        State {
            t,
            lo: t.nodes.iter().map(|x| x.pess0).collect(),
            hi: t.nodes.iter().map(|x| x.opt0).collect(),
            evaluated,
            expanded: vec![false; n],
            audit,
            truth: if matches!(audit, Audit::Sound { .. }) { true_values(t) } else { Vec::new() },
            last: vec![None; n],
            steps: Vec::new(),
            root_trace: Vec::new(),
            below_eliminated: 0,
            through_cs_cut: 0,
        }
    }

    /// OPTIM of a successor for the side `m` that chooses it (section 5a).
    fn optim(&self, m: Mover, s: usize) -> Val {
        match m {
            Mover::Max => self.hi[s],
            Mover::Min => self.lo[s],
        }
    }
    /// PESSIM of a successor for the side `m` that chooses it (section 5a).
    fn pessim(&self, m: Mover, s: usize) -> Val {
        match m {
            Mover::Max => self.lo[s],
            Mover::Min => self.hi[s],
        }
    }
    /// "best OPTIM value"; Q9: ties to "the one with the smallest range". Strict, so the
    /// earliest successor wins a full tie (section 8, item 5).
    fn precedes(&self, m: Mover, a: usize, b: usize) -> bool {
        let (oa, ob) = (self.optim(m, a), self.optim(m, b));
        if oa != ob {
            return better(m, oa, ob);
        }
        self.hi[a] - self.lo[a] < self.hi[b] - self.lo[b]
    }

    /// B3: "generate, name, and evaluate successors".
    fn expand(&mut self, n: usize) -> Result<(), String> {
        if self.t.is_terminal(n) {
            return Err(format!("B3 reached node {n}, which has no successors (section 5e says this cannot happen)"));
        }
        if n != self.t.root && self.lo[n] == self.hi[n] {
            return Err(format!("B3 reached node {n}, whose two values are equal (section 5e)"));
        }
        self.expanded[n] = true;
        for &c in self.t.children(n) {
            self.evaluated[c] = true; // B3: each successor holds its first pair
        }
        Ok(())
    }

    /// B4.
    fn pick(&self, cur: usize) -> Pick {
        let m = self.t.mover(cur);
        let kids = self.t.children(cur);
        let mut best = kids[0];
        for &s in &kids[1..] {
            if self.precedes(m, s, best) {
                best = s; // B4: BESTNODE <- successor with best OPTIM value (Q9 on ties)
            }
        }
        let mut altern: Option<usize> = None;
        for &s in kids {
            if s == best {
                continue;
            }
            altern = match altern {
                None => Some(s), // B4: ALTERN <- successor with second best OPTIM value
                Some(a) => Some(if self.precedes(m, s, a) { s } else { a }),
            };
        }
        let maxoptim = self.optim(m, best); // B4: MAXOPTIM <- OPTIM[BESTNODE]
        let mut maxpess = self.pessim(m, kids[0]);
        for &s in &kids[1..] {
            let p = self.pessim(m, s);
            if better(m, p, maxpess) {
                maxpess = p; // B4: MAXPESS <- the best PESSIM value of all successors
            }
        }
        Pick { best, altern, maxoptim, maxpess }
    }

    /// Q6 through section 5a: the node's own absolute pair from MAXOPTIM and MAXPESS.
    fn pair_from(m: Mover, p: &Pick) -> (Val, Val) {
        match m {
            Mover::Max => (p.maxpess, p.maxoptim),
            Mover::Min => (p.maxoptim, p.maxpess),
        }
    }

    /// B5: "Back up MAXOPTIM and MAXPESS as far as necessary." Returns whether "a change
    /// is made to descendants of root" (section 8, item 8).
    fn back_up(&mut self, cur: usize, p: &Pick) -> bool {
        let mut root_arc_changed = false;
        let mut n = cur;
        let mut pair = Self::pair_from(self.t.mover(n), p);
        loop {
            if (self.lo[n], self.hi[n]) == pair {
                break; // B5: no further than necessary
            }
            self.lo[n] = pair.0; // B5 / Q6
            self.hi[n] = pair.1; // B5 / Q6
            if self.t.depth[n] == 1 {
                root_arc_changed = true; // B5: "a change is made to descendants of root"
            }
            match self.t.parent[n] {
                None => break,
                Some(q) => {
                    let pq = self.pick(q);
                    pair = Self::pair_from(self.t.mover(q), &pq);
                    n = q;
                }
            }
        }
        root_arc_changed
    }

    fn root_children(&self) -> Vec<(Val, Val)> {
        self.t.children(self.t.root).iter().map(|&c| (self.lo[c], self.hi[c])).collect()
    }

    fn snapshot(&self) -> Vec<Option<(Val, Val)>> {
        (0..self.t.len()).map(|n| if self.evaluated[n] { Some((self.lo[n], self.hi[n])) } else { None }).collect()
    }

    /// Checks (ii), (iii), (v) on the whole tree; called after every back-up.
    fn audit_now(&mut self) -> Result<(), String> {
        if self.audit == Audit::Off {
            return Ok(());
        }
        let now = self.snapshot();
        let replay = replay_bounds(self.t, &self.expanded);
        for n in 0..self.t.len() {
            if now[n] != replay[n] {
                return Err(format!("(iii) node {n} holds {:?}, the back-up rule gives {:?}", now[n], replay[n]));
            }
        }
        if let Audit::Sound { nested } = self.audit {
            for n in 0..self.t.len() {
                if let Some((lo, hi)) = now[n] {
                    if !(lo <= self.truth[n] && self.truth[n] <= hi) {
                        return Err(format!("(ii) node {n} holds ({lo}, {hi}), its true value is {}", self.truth[n]));
                    }
                    if nested {
                        if let Some((plo, phi)) = self.last[n] {
                            if lo < plo || hi > phi {
                                return Err(format!("(v) node {n} widened from ({plo}, {phi}) to ({lo}, {hi})"));
                            }
                        }
                    }
                }
            }
        }
        self.last = now;
        Ok(())
    }

    /// Records one step and counts (iv). Called just before the node is expanded.
    fn note_expansion(&mut self, strategy: Strategy, z: usize) {
        let t = self.t;
        let arc = t.root_arc_of(z);
        let arcs = t.children(t.root);
        let c = arcs[arc];
        if arcs.iter().any(|&y| y != c && self.lo[y] >= self.hi[c]) {
            self.below_eliminated += 1;
        }
        let mut s = z;
        let mut cut = false;
        while let Some(n) = t.parent[s] {
            if cs_cut(t.mover(n), (self.lo[n], self.hi[n]), (self.lo[s], self.hi[s])) {
                cut = true;
            }
            s = n;
        }
        if cut {
            self.through_cs_cut += 1;
        }
        self.steps.push(Step { strategy, node: z, root_arc: arc });
    }

    /// Q10 criterion D: "the depth from which came the knowledge of the optimistic
    /// bound" of a node (section 8, item 7).
    fn knowledge_depth_of_opt(&self, mut n: usize) -> u64 {
        while self.expanded[n] {
            let kids = self.t.children(n);
            n = match self.t.mover(n) {
                Mover::Max => self.pick(n).best, // hi(n) = hi of the child with the best OPTIM
                Mover::Min => *kids.iter().find(|&&c| self.hi[c] == self.hi[n]).unwrap(),
            };
        }
        self.t.depth[n] as u64
    }

    /// B8: "decide STRATEGY". `p` is the root's B4.
    fn decide(&self, rule: StrategyRule, p: &Pick) -> Strategy {
        let m = Mover::Max;
        if self.pessim(m, p.best) != p.maxpess {
            return Strategy::ProveBest; // Q9: "never any point [...] unless PESSIM[BESTNODE] = MAXPESS"
        }
        match rule {
            StrategyRule::ProveBestOnly => Strategy::ProveBest,
            StrategyRule::DisproveRestWhenAllowed => Strategy::DisproveRest,
            StrategyRule::DepthSquares(count) => {
                // Q10 "1)": the alternatives considered, in order of OPTIM.
                let mut rest: Vec<usize> = self.t.children(self.t.root).iter().copied().filter(|&c| c != p.best).collect();
                let mut alts: Vec<usize> = Vec::new();
                while !rest.is_empty() {
                    let mut i = 0;
                    for j in 1..rest.len() {
                        if self.precedes(m, rest[j], rest[i]) {
                            i = j;
                        }
                    }
                    alts.push(rest.remove(i));
                }
                let take = match count {
                    Alternatives::Two => 1,
                    Alternatives::Three => 2,
                    Alternatives::All => alts.len(),
                };
                // Q10 "D": "If the sum of the squares of the depths from which came the
                // knowledge of the optimistic bounds of the alternatives was less than the
                // square of the depth from which knowledge of the best arc came, then the
                // best alternative was chosen, else the best arc."
                let sum: u64 = alts.iter().take(take).map(|&a| self.knowledge_depth_of_opt(a).pow(2)).sum();
                let best = self.knowledge_depth_of_opt(p.best).pow(2);
                if sum < best {
                    Strategy::DisproveRest
                } else {
                    Strategy::ProveBest
                }
            }
        }
    }

    fn finish(self, answer_node: usize, termination: Termination) -> BStarResult {
        let t = self.t;
        let answer = t.children(t.root).iter().position(|&c| c == answer_node).unwrap();
        BStarResult {
            answer,
            termination,
            root_children: self.root_children(),
            expansions: self.steps.iter().map(|s| s.node).collect(),
            bounds: self.snapshot(),
            steps: self.steps,
            root_trace: self.root_trace,
            below_eliminated: self.below_eliminated,
            through_cs_cut: self.through_cs_cut,
        }
    }
}

/// THE REFERENCE with its default rule ("2DL": Q9, then Q10 criterion D on the best arc
/// and one alternative, ASPIR at the limit).
pub fn bstar_reference(t: &Tree) -> BStarResult {
    bstar_steps_1_to_16(t, &Options::default()).expect("the reference failed")
}

pub fn run(form: Form, t: &Tree, o: &Options) -> Result<BStarResult, String> {
    match form {
        Form::Steps1To16 => bstar_steps_1_to_16(t, o),
        Form::RootDescent => bstar_root_descent(t, o),
    }
}

/// [B]'s sixteen steps, each line tagged with the step it implements; "T" is the
/// terminal condition Q7 as placed by section 5c.
pub fn bstar_steps_1_to_16(t: &Tree, o: &Options) -> Result<BStarResult, String> {
    #[derive(Clone, Copy, PartialEq)]
    enum Pc {
        S2,
        S3,
        S4,
        S16,
    }
    let root = t.root;
    let mut s = State::new(t, o.audit);
    let ix = |d: i64| (d + 2) as usize;
    let mut bestalt: Vec<Val> = vec![0; t.max_depth() as usize + 5];
    let mut depth: i64 = 0; // B1: DEPTH <- 0
    let mut cur = root; // B1: CURNODE <- 0
    bestalt[ix(-2)] = 0; // B1: BESTALT[-2] <- 0
    let mut strategy = Strategy::ProveBest;
    let mut aspir: Val = 0;
    let mut pick = Pick { best: root, altern: None, maxoptim: 0, maxpess: 0 };
    let mut rule_at_16 = 0u8;
    let mut trace_due = false;
    let mut pc = Pc::S2;
    let limit = 10_000 + 1_000 * (t.len() as u64) * (t.max_depth() as u64 + 2);
    let mut passes = 0u64;
    loop {
        passes += 1;
        if passes > limit {
            return Err(format!("the sixteen steps made {limit} passes without an answer"));
        }
        match pc {
            Pc::S2 => {
                if depth < 0 {
                    return Err("B2: EXIT without an ANSWER".to_string()); // B2
                }
                pc = Pc::S3;
            }
            Pc::S3 => {
                if !s.expanded[cur] {
                    if cur != root {
                        s.note_expansion(strategy, cur); // section 5f
                        trace_due = true;
                    }
                    s.expand(cur)?; // B3
                }
                pc = Pc::S4;
            }
            Pc::S4 => {
                pick = s.pick(cur); // B4
                let root_arc_changed = s.back_up(cur, &pick); // B5
                s.audit_now()?;
                if trace_due {
                    let row = s.root_children();
                    s.root_trace.push(row);
                    trace_due = false;
                }
                if root_arc_changed {
                    depth = 0; // B5: DEPTH <- 0
                    cur = root; // B5: CURNODE <- 0
                    pc = Pc::S4; // B5: go to 4
                    continue;
                }
                let m = t.mover(cur);
                if pick.maxoptim == pick.maxpess {
                    rule_at_16 = 1;
                    pc = Pc::S16; // B6: Rule 1
                    continue;
                }
                bestalt[ix(depth)] = bestalt[ix(depth - 2)]; // B7
                if depth == 0 {
                    let alt = match pick.altern {
                        Some(a) => a,
                        None => return Ok(s.finish(pick.best, Termination::OnlyMove)), // section 8, item 4
                    };
                    if s.pessim(m, pick.best) >= s.optim(m, alt) {
                        return Ok(s.finish(pick.best, Termination::Separation)); // T: Q7 (section 5c)
                    }
                    strategy = s.decide(o.rule, &pick); // B8: decide STRATEGY
                    match strategy {
                        Strategy::DisproveRest => {
                            aspir = pick.maxpess; // B8: ASPIR <- MAXPESS
                            bestalt[ix(0)] = pick.maxpess; // B8: BESTALT[0] <- MAXPESS
                            bestalt[ix(-1)] = s.optim(m, alt); // B8: BESTALT[-1] <- OPTIM[ALTERN]
                        }
                        Strategy::ProveBest => {
                            aspir = s.optim(m, alt); // B8: ASPIR <- OPTIM[ALTERN]
                            bestalt[ix(-1)] = pick.maxpess; // B8: BESTALT[-1] <- MAXPESS
                            bestalt[ix(0)] = s.optim(m, alt); // B8: BESTALT[0] <- OPTIM[ALTERN]
                        }
                    }
                }
                if better(m, pick.maxpess, bestalt[ix(depth - 1)]) {
                    rule_at_16 = 2;
                    pc = Pc::S16; // B9: Rule 2
                    continue;
                }
                if strategy == Strategy::ProveBest {
                    // B10: MAXPESS' >=' ASPIR, read by section 5b; at the root by 5c.
                    let proved = if depth == 0 { s.pessim(m, pick.best) } else { s.lo[cur] };
                    if proved >= aspir {
                        rule_at_16 = 3;
                        pc = Pc::S16; // B10: Rule 3
                        continue;
                    }
                }
                if better(m, bestalt[ix(depth)], pick.maxoptim) {
                    rule_at_16 = 4;
                    pc = Pc::S16; // B11: Rule 4
                    continue;
                }
                if strategy == Strategy::DisproveRest && s.hi[cur] <= aspir {
                    rule_at_16 = 5;
                    pc = Pc::S16; // B12: Rule 5 (MAXOPTIM' <=' ASPIR by section 5b)
                    continue;
                }
                if depth != 0 {
                    if let Some(alt) = pick.altern {
                        let oa = s.optim(m, alt);
                        if better(m, oa, bestalt[ix(depth)]) {
                            bestalt[ix(depth)] = oa; // B13
                        }
                    }
                }
                cur = if depth == 0 && strategy == Strategy::DisproveRest {
                    pick.altern.unwrap() // B14: CURNODE <- ALTERN
                } else {
                    pick.best // B14: CURNODE <- BESTNODE
                };
                depth += 1; // B15
                pc = Pc::S3; // B15: go to 3
            }
            Pc::S16 => {
                depth -= 1; // B16
                if depth < 0 {
                    if rule_at_16 != 1 {
                        return Err(format!("B16 left the root by rule {rule_at_16} (section 5c says only rule 1 can)"));
                    }
                    return Ok(s.finish(pick.best, Termination::Converged)); // B16: ANSWER <- BESTNODE
                }
                cur = t.parent[cur].unwrap(); // B16: CURNODE <- PARENT[CURNODE]
                pc = Pc::S2; // B16: go to 2
            }
        }
    }
}

/// [WIKI] W1 to W6 with [B]'s B4 for every choice: a walk from the root per expansion.
/// SECONDARY in its control; the same bounds, back-up, terminal condition and rules.
pub fn bstar_root_descent(t: &Tree, o: &Options) -> Result<BStarResult, String> {
    let root = t.root;
    let m = Mover::Max;
    let mut s = State::new(t, o.audit);
    s.expand(root)?; // B3 at the root
    let p0 = s.pick(root);
    s.back_up(root, &p0); // W6 / B5
    s.audit_now()?;
    loop {
        let p = s.pick(root); // B4 at the root
        let alt = match p.altern {
            Some(a) => a,
            None => return Ok(s.finish(p.best, Termination::OnlyMove)), // section 8, item 4
        };
        if s.pessim(m, p.best) >= s.optim(m, alt) {
            return Ok(s.finish(p.best, Termination::Separation)); // W1 = T: Q7
        }
        let strategy = s.decide(o.rule, &p); // W2 = B8
        let mut z = match strategy {
            Strategy::ProveBest => p.best, // W3: "the node associated with the highest upper bound"
            Strategy::DisproveRest => alt, // W3: "the second-highest upper bound"
        };
        while s.expanded[z] {
            z = s.pick(z).best; // W4 = B14: best OPTIM "with respect to the side moving"
        }
        s.note_expansion(strategy, z);
        s.expand(z)?; // W5 = B3
        let pz = s.pick(z);
        s.back_up(z, &pz); // W6 = B5
        s.audit_now()?;
        let row = s.root_children();
        s.root_trace.push(row);
        if s.steps.len() > t.len() {
            return Err("more expansions than nodes".to_string());
        }
    }
}

/// B4, B8 (PROVEBEST) and B10 EXACTLY AS PRINTED, at DEPTH = 0 with MAX to move: the
/// arc B16 would answer with, if B10 fires. For section 8, item 1 only.
pub fn printed_step_10_at_the_root(arcs: &[(Val, Val)]) -> Option<usize> {
    assert!(arcs.len() >= 2);
    let range = |i: usize| arcs[i].1 - arcs[i].0;
    let prec = |a: usize, b: usize| arcs[a].1 > arcs[b].1 || (arcs[a].1 == arcs[b].1 && range(a) < range(b));
    let mut best = 0;
    for i in 1..arcs.len() {
        if prec(i, best) {
            best = i; // B4: BESTNODE
        }
    }
    let mut altern = if best == 0 { 1 } else { 0 };
    for i in 0..arcs.len() {
        if i != best && prec(i, altern) {
            altern = i; // B4: ALTERN
        }
    }
    let maxpess = arcs.iter().map(|a| a.0).max().unwrap(); // B4: MAXPESS
    let aspir = arcs[altern].1; // B8, PROVEBEST: ASPIR <- OPTIM[ALTERN]
    if maxpess >= aspir {
        Some(best) // B10 then B16: ANSWER <- BESTNODE
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------
// THE HARNESS FOR ANOTHER IMPLEMENTATION (section 7 of the head comment)
// ---------------------------------------------------------------------------------------

/// What an implementation under test reports for one tree.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// Index into `tree.children(tree.root)`.
    pub answer: usize,
    pub termination: Termination,
    /// Node ids in the order expanded; the root is not listed.
    pub expansions: Vec<usize>,
    /// Final (pess, opt) per node id, MAX's scale; `None` = never evaluated.
    pub bounds: Vec<Option<(Val, Val)>>,
    /// After each expansion, the root arcs' pairs. May be left empty.
    pub root_trace: Vec<Vec<(Val, Val)>>,
}

pub trait BStarUnderTest {
    fn name(&self) -> String;
    fn solve(&mut self, tree: &Tree) -> Outcome;
    /// `Some` only if the implementation claims the very expansion order of that form of
    /// the reference under that rule.
    fn claims_order_of(&self) -> Option<(Form, StrategyRule)> {
        None
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HarnessReport {
    pub trees: u64,
    pub separations: u64,
    pub only_moves: u64,
    pub gave_up: u64,
    pub expansions: u64,
    /// (iv), counted only: expansions below a root arc already separated out.
    pub below_eliminated: u64,
}

/// Every failed check on one tree, each message starting with its tag: "(legal)", "(i)",
/// "(ii)", "(iii)", "(cmp)".
pub fn examine(imp: &mut dyn BStarUnderTest, t: &Tree, rep: &mut HarnessReport) -> Vec<String> {
    assert!(is_sound(t), "the harness needs trees with valid bounds");
    let mut bad: Vec<String> = Vec::new();
    let out = imp.solve(t);
    let truth = true_values(t);
    let n = t.len();
    let arcs = t.children(t.root);
    let brackets = |node: usize, p: (Val, Val)| p.0 <= truth[node] && truth[node] <= p.1;

    // (legal), and the replay of the listed expansions
    let mut expanded = vec![false; n];
    expanded[t.root] = true;
    let mut legal = true;
    if !out.root_trace.is_empty() && out.root_trace.len() != out.expansions.len() {
        bad.push(format!("(iii) {} rows of root trace for {} expansions", out.root_trace.len(), out.expansions.len()));
    }
    for (k, &z) in out.expansions.iter().enumerate() {
        let ok = z < n && z != t.root && !expanded[z] && !t.is_terminal(z) && t.parent[z].map_or(false, |q| expanded[q]);
        if !ok {
            bad.push(format!("(legal) expansion {k} is of node {z}: the root, terminal, expanded before, or not yet evaluated"));
            legal = false;
            break;
        }
        let before = replay_bounds(t, &expanded);
        let c = arcs[t.root_arc_of(z)];
        if arcs.iter().any(|&y| y != c && before[y].unwrap().0 >= before[c].unwrap().1) {
            rep.below_eliminated += 1; // (iv), counted only
        }
        expanded[z] = true;
        if let Some(row) = out.root_trace.get(k) {
            let after = replay_bounds(t, &expanded);
            let want: Vec<(Val, Val)> = arcs.iter().map(|&c| after[c].unwrap()).collect();
            if row != &want {
                bad.push(format!("(iii) after expansion {k} (node {z}) the root arcs are reported {row:?}, the back-up rule gives {want:?}"));
            }
            if row.len() == arcs.len() {
                for (i, &c) in arcs.iter().enumerate() {
                    if !brackets(c, row[i]) {
                        bad.push(format!("(ii) after expansion {k} root arc {i} is reported {:?}, its true value is {}", row[i], truth[c]));
                    }
                }
            }
        }
    }

    let reported = |node: usize| out.bounds.get(node).copied().flatten();
    // (ii) on every reported pair
    for node in 0..n {
        if let Some(p) = reported(node) {
            if !brackets(node, p) {
                bad.push(format!("(ii) node {node} is reported {p:?}, its true value is {}", truth[node]));
            }
        }
    }
    // (iii) on the final pairs
    if legal {
        let fin = replay_bounds(t, &expanded);
        for node in 0..n {
            if expanded[node] {
                let kids: Vec<Option<(Val, Val)>> = t.children(node).iter().map(|&c| reported(c)).collect();
                match (reported(node), kids.iter().all(|k| k.is_some())) {
                    (Some(p), true) => {
                        let pairs: Vec<(Val, Val)> = kids.iter().map(|k| k.unwrap()).collect();
                        let want = back_up_rule(t.mover(node), &pairs);
                        if p != want {
                            bad.push(format!("(iii) expanded node {node} is reported {p:?}, the back-up rule on its children's reported pairs gives {want:?}"));
                        }
                    }
                    _ => bad.push(format!("(iii) expanded node {node} or one of its children has no reported pair")),
                }
            } else if fin[node].is_some() {
                let want = t.first_eval(node);
                if reported(node) != Some(want) {
                    bad.push(format!("(iii) unexpanded node {node} is reported {:?}, its first pair is {want:?}", reported(node)));
                }
            }
        }
    }
    // (i)
    match out.termination {
        Termination::Limit => rep.gave_up += 1,
        Termination::OnlyMove => {
            if arcs.len() != 1 || out.answer != 0 {
                bad.push(format!("(i) OnlyMove reported with answer {} at a root with {} arcs", out.answer, arcs.len()));
            }
            rep.only_moves += 1;
        }
        Termination::Separation | Termination::Converged => {
            if out.answer >= arcs.len() {
                bad.push(format!("(i) answer {} at a root with {} arcs", out.answer, arcs.len()));
            } else {
                let a = arcs[out.answer];
                for (j, &y) in arcs.iter().enumerate() {
                    if y == a {
                        continue;
                    }
                    match (reported(a), reported(y)) {
                        (Some(pa), Some(py)) => {
                            if pa.0 < py.1 {
                                bad.push(format!("(i) separation reported for arc {}, pair {pa:?}, but arc {j} has pair {py:?}", out.answer));
                            }
                        }
                        _ => bad.push("(i) separation reported without pairs for the root arcs".to_string()),
                    }
                    if truth[a] < truth[y] {
                        bad.push(format!("(i) the chosen arc {} is worth {}, arc {j} is worth {}", out.answer, truth[a], truth[y]));
                    }
                }
            }
            rep.separations += 1;
        }
    }
    // (cmp)
    if let Some((form, rule)) = imp.claims_order_of() {
        match run(form, t, &Options { rule, audit: Audit::Off }) {
            Ok(r) => {
                if r.expansions != out.expansions {
                    bad.push(format!("(cmp) expansions {:?}, the reference ({form:?}, {rule:?}) has {:?}", out.expansions, r.expansions));
                }
            }
            Err(e) => bad.push(format!("(cmp) the reference failed: {e}")),
        }
    }
    rep.trees += 1;
    rep.expansions += out.expansions.len() as u64;
    bad
}

pub fn check_one_tree(imp: &mut dyn BStarUnderTest, t: &Tree, rep: &mut HarnessReport) -> Result<(), String> {
    match examine(imp, t, rep).into_iter().next() {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

/// The trees the harness uses for a seed: sound, nested; every fourth one hard.
pub fn harness_tree(seed: u64) -> Tree {
    if seed % 4 == 3 {
        random_tree(seed, hard_params_for(seed, true))
    } else {
        random_tree(seed, params_for(seed, true))
    }
}

/// Runs the checks of section 7 over the sound hand-made trees and one tree per seed.
pub fn check_bstar_under_test(imp: &mut dyn BStarUnderTest, seeds: std::ops::Range<u64>) -> Result<HarnessReport, String> {
    let mut rep = HarnessReport::default();
    let name = imp.name();
    for (label, t) in hand_made_trees() {
        check_one_tree(imp, &t, &mut rep).map_err(|e| format!("{name}: hand-made tree '{label}': {e}"))?;
    }
    for seed in seeds {
        let t = harness_tree(seed);
        check_one_tree(imp, &t, &mut rep).map_err(|e| format!("{name}: seed {seed}: {e}"))?;
    }
    Ok(rep)
}

/// The tags of all the checks that fail somewhere over the same trees.
pub fn failed_checks(imp: &mut dyn BStarUnderTest, seeds: std::ops::Range<u64>) -> BTreeSet<String> {
    let mut rep = HarnessReport::default();
    let mut tags = BTreeSet::new();
    let mut trees: Vec<Tree> = hand_made_trees().into_iter().map(|x| x.1).collect();
    trees.extend(seeds.map(harness_tree));
    for t in &trees {
        for e in examine(imp, t, &mut rep) {
            tags.insert(e[..=e.find(')').unwrap()].to_string());
        }
    }
    tags
}

/// The reference behind the harness's own door.
pub struct Oracle {
    pub form: Form,
    pub rule: StrategyRule,
}

impl BStarUnderTest for Oracle {
    fn name(&self) -> String {
        format!("oracle {:?} {:?}", self.form, self.rule)
    }
    fn solve(&mut self, tree: &Tree) -> Outcome {
        let r = run(self.form, tree, &Options { rule: self.rule, audit: Audit::Off }).expect("the reference failed");
        Outcome { answer: r.answer, termination: r.termination, expansions: r.expansions, bounds: r.bounds, root_trace: r.root_trace }
    }
    fn claims_order_of(&self) -> Option<(Form, StrategyRule)> {
        Some((self.form, self.rule))
    }
}

/// A second, deliberately plain B* (PROVEBEST only, everything recomputed from scratch
/// for every expansion), sharing no code with the reference; and, with a flag set, one of
/// three WRONG solvers the harness must reject.
#[derive(Clone, Copy, Debug, Default)]
pub struct NaiveBStar {
    /// WRONG: backs up as if MAX moved at every node.
    pub backup_all_max: bool,
    /// WRONG: takes as the pessimistic value of an unexpanded inner node the middle of
    /// its first pair: an estimate, not a bound.
    pub estimate_as_pessimistic: bool,
    /// WRONG: stops when the best arc's pessimistic value is no worse than the other
    /// arcs' PESSIMISTIC values.
    pub stop_on_pessimistic_values: bool,
}

impl NaiveBStar {
    fn pairs(&self, t: &Tree, n: usize, expanded: &[bool], out: &mut Vec<Option<(Val, Val)>>) -> (Val, Val) {
        let b = if expanded[n] {
            let kids: Vec<(Val, Val)> = t.children(n).iter().map(|&c| self.pairs(t, c, expanded, out)).collect();
            let as_max = self.backup_all_max || t.mover(n) == Mover::Max;
            let mut lo = kids[0].0;
            let mut hi = kids[0].1;
            for k in &kids[1..] {
                if as_max {
                    lo = lo.max(k.0);
                    hi = hi.max(k.1);
                } else {
                    lo = lo.min(k.0);
                    hi = hi.min(k.1);
                }
            }
            (lo, hi)
        } else {
            let (p, o) = t.first_eval(n);
            if self.estimate_as_pessimistic && !t.is_terminal(n) {
                (p + (o - p + 1) / 2, o)
            } else {
                (p, o)
            }
        };
        out[n] = Some(b);
        b
    }
}

impl BStarUnderTest for NaiveBStar {
    fn name(&self) -> String {
        format!("{self:?}")
    }
    fn solve(&mut self, t: &Tree) -> Outcome {
        let n = t.len();
        let arcs = t.children(t.root);
        let mut expanded = vec![false; n];
        expanded[t.root] = true;
        let mut expansions: Vec<usize> = Vec::new();
        let mut root_trace: Vec<Vec<(Val, Val)>> = Vec::new();
        loop {
            let mut b: Vec<Option<(Val, Val)>> = vec![None; n];
            self.pairs(t, t.root, &expanded, &mut b);
            let pair = |x: usize| b[x].unwrap();
            if !expansions.is_empty() {
                root_trace.push(arcs.iter().map(|&c| pair(c)).collect());
            }
            if arcs.len() == 1 {
                return Outcome { answer: 0, termination: Termination::OnlyMove, expansions, bounds: b, root_trace };
            }
            // highest optimistic value, then smallest range, then earliest
            let key_max = |x: usize| (-pair(x).1, pair(x).1 - pair(x).0);
            let key_min = |x: usize| (pair(x).0, pair(x).1 - pair(x).0);
            let mut best = 0;
            for i in 1..arcs.len() {
                if key_max(arcs[i]) < key_max(arcs[best]) {
                    best = i;
                }
            }
            let separated = (0..arcs.len()).filter(|&j| j != best).all(|j| {
                let other = pair(arcs[j]);
                pair(arcs[best]).0 >= if self.stop_on_pessimistic_values { other.0 } else { other.1 }
            });
            if separated {
                return Outcome { answer: best, termination: Termination::Separation, expansions, bounds: b, root_trace };
            }
            let mut z = arcs[best];
            while expanded[z] {
                let kids = t.children(z);
                let mut c = kids[0];
                for &k in &kids[1..] {
                    let first = match t.mover(z) {
                        Mover::Max => key_max(k) < key_max(c),
                        Mover::Min => key_min(k) < key_min(c),
                    };
                    if first {
                        c = k;
                    }
                }
                z = c;
            }
            if t.is_terminal(z) || expansions.len() > n {
                return Outcome { answer: best, termination: Termination::Limit, expansions, bounds: b, root_trace };
            }
            expanded[z] = true;
            expansions.push(z);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Trees: the figures of the sources, and hand-made ones
// ---------------------------------------------------------------------------------------

/// [B] figure 2, completed below the nodes the figure leaves open so that every pair is
/// valid. Arcs: left (15, 30), middle (8, 22), right (10, 19), as (pess, opt).
fn berliner_figure_2() -> Tree {
    build(vec![
        N(
            15,
            30,
            vec![
                N(15, 26, vec![N(22, 26, vec![T(24)])]), // printed [15,26], successor [26,22]
                N(19, 25, vec![N(23, 25, vec![T(24)])]), // printed [19,25], successor [25,23]
                N(22, 30, vec![T(27)]),                  // printed [22,30]
            ],
        ),
        N(8, 22, vec![T(12)]),
        N(10, 19, vec![T(11)]),
    ])
}

/// [B] figure 3, completed likewise.
fn berliner_figure_3() -> Tree {
    build(vec![
        N(15, 30, vec![T(20)]),
        N(8, 22, vec![N(8, 15, vec![T(10)])]),   // successor printed [8,15]
        N(10, 19, vec![N(10, 14, vec![T(12)])]), // successor printed [10,14]
    ])
}

/// [CS] figure 1 times ten (0.5 -> 5), with b's value open: a max-node a with children
/// b (0, 10), c (5, 5) and the min-node d (0, 5) = { e (0, 10), f (5, 5) }.
fn cazenave_saffidine_figure_1(b_value: Val, e_value: Val) -> Tree {
    build(vec![N(0, 10, vec![T(b_value)]), T(5), N(0, 5, vec![N(0, 10, vec![T(e_value)]), T(5)])])
}

/// Section 8, item 1: arcs [30,10] and [20,20]; the first is worth 10.
fn tree_for_printed_step_10() -> Tree {
    build(vec![N(10, 30, vec![T(10)]), T(20)])
}

/// The negative test. `lying` = the pessimistic value given to the node whose true value
/// is 9: 23 is an estimate above it, 9 is a valid bound.
fn tree_with_one_pessimistic_value(lying: Val) -> Tree {
    build(vec![
        N(5, 30, vec![N(lying, 28, vec![T(9)]), N(24, 30, vec![T(26)])]), // worth min(9, 26) = 9
        N(3, 22, vec![T(14)]),                                             // worth 14
    ])
}

/// Sound hand-made trees, with a label.
pub fn hand_made_trees() -> Vec<(&'static str, Tree)> {
    vec![
        ("Berliner figure 2", berliner_figure_2()),
        ("Berliner figure 3", berliner_figure_3()),
        ("Cazenave-Saffidine figure 1, b worth 7", cazenave_saffidine_figure_1(7, 3)),
        ("Cazenave-Saffidine figure 1, b worth 3", cazenave_saffidine_figure_1(3, 9)),
        ("printed step 10", tree_for_printed_step_10()),
        ("one valid pessimistic value", tree_with_one_pessimistic_value(9)),
        ("only move", build(vec![N(0, 50, vec![T(7), T(9)])])),
        ("only move, terminal", build(vec![T(3)])),
        ("separated at the start", build(vec![N(20, 40, vec![T(25)]), N(0, 20, vec![T(5)]), T(13)])),
        ("two terminal arcs, equal", build(vec![T(6), T(6)])),
        ("equal arcs behind wide pairs", build(vec![N(0, 9, vec![T(4), T(6)]), N(1, 8, vec![T(4), T(7)]), N(2, 4, vec![T(4)])])),
        (
            "the best optimistic arc is not the best arc",
            build(vec![
                N(0, 90, vec![N(0, 90, vec![T(10), T(5)]), N(40, 90, vec![T(60)])]),
                N(30, 50, vec![N(30, 50, vec![T(35), T(33)]), N(32, 70, vec![T(64)])]),
                N(5, 45, vec![T(20)]),
            ]),
        ),
        (
            "deep and narrow",
            build(vec![
                N(0, 9, vec![N(0, 9, vec![N(0, 9, vec![N(1, 9, vec![N(1, 8, vec![T(4), T(8)]), T(6)]), T(7)]), T(2)])]),
                N(2, 5, vec![N(3, 5, vec![T(3), N(4, 5, vec![T(5), T(4)])])]),
            ]),
        ),
    ]
}

// ---------------------------------------------------------------------------------------
// THE TESTS
// ---------------------------------------------------------------------------------------

fn checked(rule: StrategyRule, nested: bool) -> Options {
    Options { rule, audit: Audit::Sound { nested } }
}

/// Claim (i) on one finished search over a tree with valid bounds; also that the final
/// pairs are the from-scratch replay of the listed expansions.
fn assert_claim_i(t: &Tree, truth: &[Val], r: &BStarResult, what: &str) {
    let arcs = t.children(t.root);
    let mut expanded = vec![false; t.len()];
    expanded[t.root] = true;
    for &z in &r.expansions {
        assert!(!expanded[z] && expanded[t.parent[z].unwrap()], "{what}: illegal expansion of {z}");
        expanded[z] = true;
    }
    assert_eq!(r.bounds, replay_bounds(t, &expanded), "{what}: final pairs");
    assert_eq!(r.steps.len(), r.expansions.len());
    assert_eq!(r.root_trace.len(), r.expansions.len());
    match r.termination {
        Termination::OnlyMove => assert_eq!(arcs.len(), 1, "{what}"),
        Termination::Separation | Termination::Converged => {
            let a = r.answer;
            for j in 0..arcs.len() {
                if j != a {
                    assert!(r.root_children[a].0 >= r.root_children[j].1, "{what}: Q7 does not hold: {:?}", r.root_children);
                    assert!(truth[arcs[a]] >= truth[arcs[j]], "{what}: (i) arc {a} worth {} chosen, arc {j} worth {}", truth[arcs[a]], truth[arcs[j]]);
                }
            }
        }
        Termination::Limit => panic!("{what}: the reference gave up"),
    }
}

// ----- worked examples the sources print ---------------------------------------------------

/// [B] figure 1: "Start of a B* search".
#[test]
fn berliner_figure_1_start() {
    let t = berliner_figure_2();
    assert!(is_sound(&t));
    let mut expanded = vec![false; t.len()];
    expanded[t.root] = true;
    let b = replay_bounds(&t, &expanded);
    // printed "[30,15] [22,8] [19,10]", optimistic value leftmost
    let arcs: Vec<(Val, Val)> = t.children(t.root).iter().map(|&c| b[c].unwrap()).collect();
    assert_eq!(arcs, vec![(15, 30), (8, 22), (10, 19)]);
    // "it appears that the leftmost arc has the greatest potential for being the best";
    // the terminal condition does not hold: 15 < 22.
    assert!(arcs[0].1 > arcs[1].1 && arcs[0].1 > arcs[2].1);
    assert!(arcs[0].0 < arcs[1].1);
    // the first step of every rule works below the leftmost arc unless the rule is DISPROVEREST
    for form in ALL_FORMS {
        let r = run(form, &t, &checked(StrategyRule::ProveBestOnly, true)).unwrap();
        assert_eq!(r.steps[0], Step { strategy: Strategy::ProveBest, node: t.at(&[0]), root_arc: 0 });
    }
}

/// [B] figure 2: "The PROVEBEST Strategy". Order numbers 1, 2, 3 and every backed-up
/// value the figure prints.
#[test]
fn berliner_figure_2_provebest() {
    let t = berliner_figure_2();
    assert!(is_sound(&t));
    let (a, a1, a2, a3) = (t.at(&[0]), t.at(&[0, 0]), t.at(&[0, 1]), t.at(&[0, 2]));
    for form in ALL_FORMS {
        let r = run(form, &t, &checked(StrategyRule::ProveBestOnly, true)).unwrap();
        // the numbers inside the node symbols: 1, 2, 3
        assert_eq!(r.expansions, vec![a, a1, a2], "{form:?}");
        assert!(r.steps.iter().all(|s| s.strategy == Strategy::ProveBest && s.root_arc == 0));
        // "22" above the struck 15 of [15,26]; "23" above the struck 19 of [19,25]
        assert_eq!(r.bounds[a1], Some((22, 26)));
        assert_eq!(r.bounds[a2], Some((23, 25)));
        assert_eq!(r.bounds[a3], Some((22, 30)));
        // "25,22" above the struck [30,15]; the other arcs untouched
        assert_eq!(r.root_children, vec![(22, 25), (8, 22), (10, 19)]);
        // the left arc after each of the three expansions
        let left: Vec<(Val, Val)> = r.root_trace.iter().map(|row| row[0]).collect();
        assert_eq!(left, vec![(15, 25), (19, 25), (22, 25)]);
        assert_eq!((r.answer, r.termination), (0, Termination::Separation));
        assert_eq!((r.below_eliminated, r.through_cs_cut), (0, 0));
        assert_claim_i(&t, &true_values(&t), &r, "figure 2");
    }
}

/// [B] figure 3: "The DISPROVEREST Strategy". Order numbers 1, 2 and the values printed.
#[test]
fn berliner_figure_3_disproverest() {
    let t = berliner_figure_3();
    assert!(is_sound(&t));
    let (b, c) = (t.at(&[1]), t.at(&[2]));
    for form in ALL_FORMS {
        let r = run(form, &t, &checked(StrategyRule::DisproveRestWhenAllowed, true)).unwrap();
        // 1 = the middle arc, 2 = the right arc
        assert_eq!(r.expansions, vec![b, c], "{form:?}");
        assert!(r.steps.iter().all(|s| s.strategy == Strategy::DisproveRest));
        assert_eq!(r.steps.iter().map(|s| s.root_arc).collect::<Vec<_>>(), vec![1, 2]);
        // "15" above the struck 22; "14" above the struck 19; the left arc untouched
        assert_eq!(r.root_trace, vec![vec![(15, 30), (8, 15), (10, 19)], vec![(15, 30), (8, 15), (10, 14)]]);
        assert_eq!(r.root_children, vec![(15, 30), (8, 15), (10, 14)]);
        // 15 is no worse than 15 and 14: the terminal condition, with equality (section 8, item 3)
        assert_eq!((r.answer, r.termination), (0, Termination::Separation));
        assert_claim_i(&t, &true_values(&t), &r, "figure 3");
    }
    // "the seemingly more cumbersome DISPROVE[R]EST strategy can involve less effort than
    // the PROVEBEST strategy": 2 expansions here against 3 in figure 2.
    let two = run(Form::Steps1To16, &t, &checked(StrategyRule::DisproveRestWhenAllowed, true)).unwrap().expansions.len();
    let three = run(Form::Steps1To16, &berliner_figure_2(), &checked(StrategyRule::ProveBestOnly, true)).unwrap().expansions.len();
    assert_eq!((two, three), (2, 3));
}

/// [CS] figure 1 (C4), and the back-up rule C2 and the cut C3 on its numbers.
#[test]
fn cazenave_saffidine_figure_1_bounds_and_cut() {
    let t = cazenave_saffidine_figure_1(7, 3);
    assert!(is_sound(&t));
    let (a, b, c, d, e, f) = (t.root, t.at(&[0]), t.at(&[1]), t.at(&[2]), t.at(&[2, 0]), t.at(&[2, 1]));
    // the state the figure shows: a and d expanded
    let mut expanded = vec![false; t.len()];
    expanded[a] = true;
    expanded[d] = true;
    let p = replay_bounds(&t, &expanded);
    assert_eq!(p[e], Some((0, 10))); // e: pess 0.0, opti 1.0
    assert_eq!(p[f], Some((5, 5))); // f: pess 0.5, opti 0.5
    assert_eq!(p[d], Some((0, 5))); // d: pess 0.0, opti 0.5 (min-node: min of each)
    assert_eq!(p[b], Some((0, 10))); // b: pess 0.0, opti 1.0
    assert_eq!(p[c], Some((5, 5))); // c: pess 0.5, opti 0.5
    assert_eq!(p[a], Some((5, 10))); // a: pess 0.5, opti 1.0 (max-node: max of each)
    // "The d node is cut because its optimistic value is smaller or equal to the
    // pessimistic value of its father."
    assert!(cs_cut(Mover::Max, p[a].unwrap(), p[d].unwrap()));
    assert!(!cs_cut(Mover::Max, p[a].unwrap(), p[b].unwrap()));
    // B* never works below d, whatever b turns out to be worth.
    for (b_value, want) in [(7, 0usize), (3, 1usize)] {
        let t = cazenave_saffidine_figure_1(b_value, 3);
        let d = t.at(&[2]);
        for form in ALL_FORMS {
            for rule in ALL_RULES {
                let r = run(form, &t, &checked(rule, true)).unwrap();
                assert_eq!(r.answer, want, "{form:?} {rule:?} b = {b_value}");
                assert!(r.expansions.iter().all(|&z| z != d && t.root_arc_of(z) != 2));
                assert_eq!(r.expansions, vec![t.at(&[0])]);
            }
        }
    }
}

// ----- small hand-made trees ---------------------------------------------------------------

#[test]
fn hand_made_trees_claims() {
    let mut runs = 0;
    for (label, t) in hand_made_trees() {
        assert!(is_sound(&t), "{label}");
        let truth = true_values(&t);
        for form in ALL_FORMS {
            for rule in ALL_RULES {
                // hand-made pairs need not be nested: (v) is not asked of them
                let r = run(form, &t, &checked(rule, false)).unwrap_or_else(|e| panic!("{label} {form:?} {rule:?}: {e}"));
                assert_claim_i(&t, &truth, &r, label);
                assert_eq!((r.below_eliminated, r.through_cs_cut), (0, 0), "{label} {form:?} {rule:?}: (iv)");
                runs += 1;
            }
        }
    }
    println!("OBS hand-made trees: {runs} searches, claims (i), (ii), (iii), (iv) hold in all");
}

/// Expansion orders and strategies worked out by hand from the steps (the derivations are
/// in the comments), for the default rule "2DL".
#[test]
fn hand_made_orders_derived_by_hand() {
    // Figure 2's tree under criterion D, best plus one alternative.
    //  start: arcs (15,30) (8,22) (10,19). Not T (15 < 22). PESSIM[BESTNODE] = 15 = MAXPESS.
    //         depths of knowledge 1 (ALTERN) and 1 (best): 1 < 1 fails -> PROVEBEST, expand left.
    //  left = (15,25), its 25 from the unexpanded [19,25] at depth 2. Not T (15 < 22).
    //         1 < 4 -> DISPROVEREST, expand ALTERN = middle -> (12,12).
    //  ALTERN is now the right arc (opt 19). Not T (15 < 19). 1 < 4 -> DISPROVEREST,
    //         expand right -> (11,11). T: 15 >= 12.
    let t = berliner_figure_2();
    for form in ALL_FORMS {
        let r = run(form, &t, &checked(StrategyRule::DepthSquares(Alternatives::Two), true)).unwrap();
        assert_eq!(r.expansions, vec![t.at(&[0]), t.at(&[1]), t.at(&[2])], "{form:?}");
        assert_eq!(
            r.steps.iter().map(|s| s.strategy).collect::<Vec<_>>(),
            vec![Strategy::ProveBest, Strategy::DisproveRest, Strategy::DisproveRest]
        );
        assert_eq!(r.root_children, vec![(15, 25), (12, 12), (11, 11)]);
        assert_eq!((r.answer, r.termination), (0, Termination::Separation));
    }
    assert_eq!(bstar_reference(&t).expansions, vec![t.at(&[0]), t.at(&[1]), t.at(&[2])]);

    // The valid twin of the negative test's tree.
    //  start: (5,30) (3,22). Not T. 1 < 1 fails -> PROVEBEST, expand left -> (9,28),
    //         its 28 from depth 2.
    //  Not T (9 < 22); PESSIM[BESTNODE] = 9 = MAXPESS; 1 < 4 -> DISPROVEREST, expand
    //         right -> (14,14).
    //  Not T (9 < 14); PESSIM[BESTNODE] = 9 /= MAXPESS = 14 -> PROVEBEST (Q9): below left,
    //         where MIN moves, the least lower bound is (9,28): expand it -> (9,9);
    //         left = (9,9). BESTNODE is now the right arc: T, 14 >= 9.
    let t = tree_with_one_pessimistic_value(9);
    for form in ALL_FORMS {
        let r = run(form, &t, &checked(StrategyRule::DepthSquares(Alternatives::Two), true)).unwrap();
        assert_eq!(r.expansions, vec![t.at(&[0]), t.at(&[1]), t.at(&[0, 0])], "{form:?}");
        assert_eq!(
            r.steps.iter().map(|s| s.strategy).collect::<Vec<_>>(),
            vec![Strategy::ProveBest, Strategy::DisproveRest, Strategy::ProveBest]
        );
        assert_eq!(r.root_children, vec![(9, 9), (14, 14)]);
        // both arcs are closed: the sixteen steps leave by rule 1 (B6), which here is Q7 too
        let end = if form == Form::Steps1To16 { Termination::Converged } else { Termination::Separation };
        assert_eq!((r.answer, r.termination), (1, end));
    }
}

#[test]
fn only_move_and_separated_at_the_start() {
    for form in ALL_FORMS {
        for rule in ALL_RULES {
            // [B] IV.3: "only one legal successor [...] the best successor without further analysis"
            let t = build(vec![N(0, 50, vec![T(7), T(9)])]);
            let r = run(form, &t, &checked(rule, true)).unwrap();
            assert_eq!((r.answer, r.termination, r.expansions.len()), (0, Termination::OnlyMove, 0));
            // Q7 holds before any expansion: nothing is expanded
            let t = build(vec![N(20, 40, vec![T(25)]), N(0, 20, vec![T(5)]), T(13)]);
            let r = run(form, &t, &checked(rule, true)).unwrap();
            assert_eq!((r.answer, r.termination, r.expansions.len()), (0, Termination::Separation, 0));
            assert_eq!(r.root_children, vec![(20, 40), (0, 20), (13, 13)]);
            // two arcs closed on the same value: the earliest
            let t = build(vec![T(6), T(6)]);
            let r = run(form, &t, &checked(rule, true)).unwrap();
            assert_eq!((r.answer, r.expansions.len()), (0, 0));
        }
    }
    // Rule 1 at the root (B6, B16) is what ends the sixteen steps on closed arcs; the
    // root descent calls the same state separation.
    let t = build(vec![T(6), T(6)]);
    assert_eq!(run(Form::Steps1To16, &t, &Options::default()).unwrap().termination, Termination::Converged);
    assert_eq!(run(Form::RootDescent, &t, &Options::default()).unwrap().termination, Termination::Separation);
}

/// Section 8, item 1: B10 as printed answers at the root without the terminal condition,
/// and the answer can be the worse arc although every bound is valid.
#[test]
fn printed_step_10_at_the_root_answers_without_separation() {
    let t = tree_for_printed_step_10();
    assert!(is_sound(&t));
    let truth = true_values(&t);
    let arcs = t.children(t.root);
    let first: Vec<(Val, Val)> = arcs.iter().map(|&c| t.first_eval(c)).collect();
    assert_eq!(first, vec![(10, 30), (20, 20)]); // [30,10] and [20,20]
    // as printed: BESTNODE = arc 0, ASPIR = 20, MAXPESS = 20 -> ANSWER <- arc 0
    assert_eq!(printed_step_10_at_the_root(&first), Some(0));
    // but Q7 does not hold for arc 0 (10 < 20), and arc 0 is worth less
    assert!(first[0].0 < first[1].1);
    assert_eq!((truth[arcs[0]], truth[arcs[1]]), (10, 20));
    // the reference (T on PESSIM[BESTNODE]) expands arc 0 and answers arc 1
    for form in ALL_FORMS {
        for rule in ALL_RULES {
            let r = run(form, &t, &checked(rule, true)).unwrap();
            assert_eq!(r.expansions, vec![arcs[0]]);
            assert_eq!((r.answer, r.root_children.clone()), (1, vec![(10, 10), (20, 20)]));
        }
    }
    // where the terminal condition does hold, the printed step agrees with it
    assert_eq!(printed_step_10_at_the_root(&[(22, 25), (8, 22), (10, 19)]), Some(0));
    assert_eq!(printed_step_10_at_the_root(&[(15, 30), (8, 22), (10, 19)]), None);
}

// ----- the generator -------------------------------------------------------------------------

#[test]
fn generator_guarantees_the_bracket() {
    let (mut trees, mut nodes, mut wide_on_expansion) = (0u64, 0u64, 0u64);
    for seed in 0..1500u64 {
        for (nested, hard) in [(true, false), (false, false), (true, true), (false, true)] {
            if hard && seed >= 300 {
                continue;
            }
            let p = if hard { hard_params_for(seed, nested) } else { params_for(seed, nested) };
            let (t, truth) = random_tree_with_truth(seed, p);
            // deterministic
            assert_eq!(t, random_tree(seed, p), "seed {seed}");
            // the generator's true values are the minimax values
            assert_eq!(truth, true_values(&t), "seed {seed}");
            // THE BRACKET, at every node
            for n in 0..t.len() {
                assert!(t.nodes[n].pess0 <= truth[n] && truth[n] <= t.nodes[n].opt0, "seed {seed} node {n}");
            }
            assert!(is_sound(&t));
            // nested: a first pair contains the back-up of its children's first pairs
            for n in 0..t.len() {
                if !t.is_terminal(n) {
                    let first: Vec<(Val, Val)> = t.children(n).iter().map(|&c| t.first_eval(c)).collect();
                    let (l, u) = back_up_rule(t.mover(n), &first);
                    let inside = t.nodes[n].pess0 <= l && u <= t.nodes[n].opt0;
                    if nested {
                        assert!(inside, "seed {seed} node {n}");
                    } else if !inside {
                        wide_on_expansion += 1;
                    }
                }
            }
            trees += 1;
            nodes += t.len() as u64;
        }
    }
    assert!(wide_on_expansion > 0, "the not-nested kind never widens: it tests nothing more");
    assert_ne!(random_tree(1, params_for(1, true)), random_tree(2, params_for(1, true)));
    println!("OBS generator: {trees} trees, {nodes} nodes, the bracket holds at every node; {wide_on_expansion} nodes of the not-nested kind widen on expansion");
}

// ----- random trees with valid bounds: claims (i) to (v) -------------------------------------

#[derive(Default, Debug)]
struct Tally {
    searches: u64,
    expansions: u64,
    separation: u64,
    converged: u64,
    only_move: u64,
    answer_not_closed: u64,
    disprove_rest_steps: u64,
    most_expansions_in_one_search: u64,
}

fn run_random(nested: bool, hard: bool, seeds: std::ops::Range<u64>) -> Tally {
    let mut tally = Tally::default();
    for seed in seeds {
        let t = random_tree(seed, if hard { hard_params_for(seed, nested) } else { params_for(seed, nested) });
        let truth = true_values(&t);
        for form in ALL_FORMS {
            for rule in ALL_RULES {
                let what = format!("seed {seed} nested {nested} hard {hard} {form:?} {rule:?}");
                // (ii), (iii), (v) are checked inside, after every back-up
                let r = run(form, &t, &checked(rule, nested)).unwrap_or_else(|e| panic!("{what}: {e}"));
                // (i)
                assert_claim_i(&t, &truth, &r, &what);
                // (iv)
                assert_eq!((r.below_eliminated, r.through_cs_cut), (0, 0), "{what}: (iv)");
                tally.searches += 1;
                tally.expansions += r.expansions.len() as u64;
                tally.most_expansions_in_one_search = tally.most_expansions_in_one_search.max(r.expansions.len() as u64);
                match r.termination {
                    Termination::Separation => tally.separation += 1,
                    Termination::Converged => tally.converged += 1,
                    Termination::OnlyMove => tally.only_move += 1,
                    Termination::Limit => unreachable!(),
                }
                let a = r.root_children[r.answer];
                if a.0 != a.1 {
                    tally.answer_not_closed += 1;
                }
                tally.disprove_rest_steps += r.steps.iter().filter(|s| s.strategy == Strategy::DisproveRest).count() as u64;
            }
        }
    }
    tally
}

#[test]
fn random_sound_nested_trees() {
    let t = run_random(true, false, 0..3000);
    assert!(t.separation > 0 && t.only_move > 0 && t.answer_not_closed > 0 && t.disprove_rest_steps > 0);
    println!("OBS random sound trees, nested: claims (i), (ii), (iii), (iv), (v) hold in all; {t:?}");
    let t = run_random(true, true, 0..600);
    assert!(t.separation > 0 && t.answer_not_closed > 0 && t.disprove_rest_steps > 0);
    println!("OBS random sound trees, nested, hard: claims (i), (ii), (iii), (iv), (v) hold in all; {t:?}");
}

#[test]
fn random_sound_not_nested_trees() {
    let t = run_random(false, false, 0..3000);
    assert!(t.separation > 0 && t.answer_not_closed > 0 && t.disprove_rest_steps > 0);
    println!("OBS random sound trees, not nested: claims (i), (ii), (iii), (iv) hold in all; {t:?}");
    let t = run_random(false, true, 0..600);
    assert!(t.separation > 0 && t.answer_not_closed > 0 && t.disprove_rest_steps > 0);
    println!("OBS random sound trees, not nested, hard: claims (i), (ii), (iii), (iv) hold in all; {t:?}");
}

// ----- the negative test: a pessimistic value that is only an estimate ------------------------

/// Q4: "If the evaluation function estimates do not validly bound the actual value of a
/// node, then errors in arc selection can occur." One pessimistic value, 23, given to a
/// node worth 9; the terminal condition Q7 is then met for the worse arc.
#[test]
fn unsound_pessimistic_bound_picks_a_wrong_move() {
    let t = tree_with_one_pessimistic_value(23);
    let truth = true_values(&t);
    let arcs = t.children(t.root);
    let liar = t.at(&[0, 0]);
    assert_eq!((truth[arcs[0]], truth[arcs[1]]), (9, 14)); // the second arc is the best
    assert_eq!((t.first_eval(liar), truth[liar]), ((23, 28), 9)); // pess 23 above the true 9
    assert!(!is_sound(&t));
    // every other first pair is valid
    for n in 0..t.len() {
        if n != liar && n != t.root {
            assert!(t.nodes[n].pess0 <= truth[n] && truth[n] <= t.nodes[n].opt0);
        }
    }
    for form in ALL_FORMS {
        for rule in ALL_RULES {
            // the back-up rule is still followed exactly: (iii) is audited
            let r = run(form, &t, &Options { rule, audit: Audit::BackUpRule }).unwrap();
            // the first arc is expanded, shows (23, 28), and 23 >= 22: Q7 holds ...
            assert_eq!(r.root_children[0], (23, 28), "{form:?} {rule:?}");
            assert_eq!((r.answer, r.termination), (0, Termination::Separation));
            assert!(r.root_children[0].0 >= r.root_children[1].1);
            // ... and the arc chosen is worth 9 against 14.
            assert!(truth[arcs[r.answer]] < truth[arcs[1]]);
            // the lying node itself was never expanded
            assert!(!r.expansions.contains(&liar));
        }
    }
    // The same tree with that ONE value made a valid bound (9): the best arc is chosen.
    let t = tree_with_one_pessimistic_value(9);
    assert!(is_sound(&t));
    let truth = true_values(&t);
    for form in ALL_FORMS {
        for rule in ALL_RULES {
            let r = run(form, &t, &checked(rule, true)).unwrap();
            assert_eq!(r.answer, 1, "{form:?} {rule:?}");
            assert_claim_i(&t, &truth, &r, "the valid twin");
        }
    }
}

/// The same over random trees: every inner node's pessimistic value replaced by an
/// estimate of its true value. An observation of how often Q7 then picks a worse arc.
#[test]
fn obs_estimates_as_pessimistic_values_over_random_trees() {
    let (mut trees, mut unsound, mut separated, mut wrong) = (0u64, 0u64, 0u64, 0u64);
    for seed in 0..2000u64 {
        let p = if seed % 4 == 3 { hard_params_for(seed, true) } else { params_for(seed, true) };
        let sound = random_tree(seed, p);
        let t = with_estimates_as_pessimistic(&sound, seed, 3);
        let truth = true_values(&t);
        assert_eq!(truth, true_values(&sound));
        let arcs = t.children(t.root);
        let best = arcs.iter().map(|&c| truth[c]).max().unwrap();
        let r = run(Form::Steps1To16, &t, &Options { rule: StrategyRule::DepthSquares(Alternatives::Two), audit: Audit::BackUpRule })
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let same = run(Form::RootDescent, &t, &Options { rule: StrategyRule::ProveBestOnly, audit: Audit::BackUpRule })
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert!(same.answer < arcs.len());
        trees += 1;
        if !is_sound(&t) {
            unsound += 1;
        }
        if r.termination == Termination::Separation {
            separated += 1;
            if truth[arcs[r.answer]] < best {
                wrong += 1;
            }
        }
    }
    assert!(wrong > 0, "no wrong move in {trees} trees: the negative observation shows nothing");
    println!("OBS estimates as pessimistic values: {trees} trees, {unsound} with a bound that is not valid, {separated} ended by the terminal condition, {wrong} of those chose a worse arc");
}

// ----- the two forms -------------------------------------------------------------------------

/// D5: the sixteen steps against the walk from the root. No source claims the orders are
/// the same; the count is an observation. The answers' true values must be equal (both
/// are best arcs by (i)).
#[test]
fn obs_the_two_forms_expansion_orders() {
    for rule in ALL_RULES {
        let (mut trees, mut same_order, mut same_answer, mut same_set) = (0u64, 0u64, 0u64, 0u64);
        for seed in 0..3600u64 {
            for nested in [true, false] {
                // 3000 ordinary trees of each kind, then 600 hard ones
                let p = if seed < 3000 { params_for(seed, nested) } else { hard_params_for(seed - 3000, nested) };
                let t = random_tree(seed, p);
                let truth = true_values(&t);
                let arcs = t.children(t.root);
                let o = Options { rule, audit: Audit::Off };
                let a = bstar_steps_1_to_16(&t, &o).unwrap();
                let b = bstar_root_descent(&t, &o).unwrap();
                assert_eq!(truth[arcs[a.answer]], truth[arcs[b.answer]], "seed {seed} {rule:?}");
                trees += 1;
                if a.expansions == b.expansions {
                    same_order += 1;
                }
                if a.answer == b.answer {
                    same_answer += 1;
                }
                let (mut x, mut y) = (a.expansions.clone(), b.expansions.clone());
                x.sort();
                y.sort();
                if x == y {
                    same_set += 1;
                }
            }
        }
        println!("OBS sixteen steps against root descent, {rule:?}: {trees} trees, same expansion order in {same_order}, same set of expansions in {same_set}, same answer in {same_answer}");
    }
}

// ----- the harness for another implementation ------------------------------------------------

#[test]
fn harness_accepts_the_oracle() {
    for form in ALL_FORMS {
        for rule in ALL_RULES {
            let mut imp = Oracle { form, rule };
            let rep = check_bstar_under_test(&mut imp, 0..800).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(rep.trees, 800 + hand_made_trees().len() as u64);
            assert_eq!((rep.gave_up, rep.below_eliminated), (0, 0));
            assert_eq!(rep.separations + rep.only_moves, rep.trees);
            if form == Form::Steps1To16 && rule == Options::default().rule {
                println!("OBS harness, the reference: {rep:?}");
            }
        }
    }
}

/// The plain second implementation passes the harness, and its order is that of the
/// root descent with PROVEBEST only.
#[test]
fn harness_accepts_an_honest_naive_solver() {
    struct Claiming(NaiveBStar);
    impl BStarUnderTest for Claiming {
        fn name(&self) -> String {
            "naive, claiming the order of the root descent".to_string()
        }
        fn solve(&mut self, tree: &Tree) -> Outcome {
            self.0.solve(tree)
        }
        fn claims_order_of(&self) -> Option<(Form, StrategyRule)> {
            Some((Form::RootDescent, StrategyRule::ProveBestOnly))
        }
    }
    let rep = check_bstar_under_test(&mut Claiming(NaiveBStar::default()), 0..1500).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((rep.gave_up, rep.below_eliminated), (0, 0));
    println!("OBS harness, the plain second implementation: {rep:?}");
}

#[test]
fn harness_rejects_wrong_solvers() {
    let seeds = 0..400u64;
    let has = |tags: &BTreeSet<String>, tag: &str| tags.contains(tag);

    // 1. Backs up as if MAX moved everywhere: the back-up rule fails.
    let mut wrong = NaiveBStar { backup_all_max: true, ..NaiveBStar::default() };
    let err = check_bstar_under_test(&mut wrong, seeds.clone()).unwrap_err();
    let tags = failed_checks(&mut wrong, seeds.clone());
    assert!(has(&tags, "(iii)"), "{tags:?}");
    println!("OBS harness rejects 'backs up as if MAX moved everywhere': checks failed {tags:?}; first: {err}");

    // 2. THE ONE THAT MATTERS: a pessimistic value that is only an estimate. Its pairs do
    //    not bracket (ii), and it separates out arcs that are worse (i).
    let mut wrong = NaiveBStar { estimate_as_pessimistic: true, ..NaiveBStar::default() };
    let err = check_bstar_under_test(&mut wrong, seeds.clone()).unwrap_err();
    let tags = failed_checks(&mut wrong, seeds.clone());
    assert!(has(&tags, "(i)") && has(&tags, "(ii)"), "{tags:?}");
    // (i) fails on the truth, not only on the reported pairs
    let mut rep = HarnessReport::default();
    let worse = (0..400u64).any(|s| examine(&mut wrong, &harness_tree(s), &mut rep).iter().any(|e| e.starts_with("(i) the chosen arc")));
    assert!(worse);
    println!("OBS harness rejects 'estimate as the pessimistic value': checks failed {tags:?}; first: {err}");

    // 3. Stops on the pessimistic values of the other arcs: claims a separation its own
    //    pairs do not show.
    let mut wrong = NaiveBStar { stop_on_pessimistic_values: true, ..NaiveBStar::default() };
    let err = check_bstar_under_test(&mut wrong, seeds.clone()).unwrap_err();
    let tags = failed_checks(&mut wrong, seeds.clone());
    assert!(has(&tags, "(i)"), "{tags:?}");
    println!("OBS harness rejects 'stops on the other arcs' pessimistic values': checks failed {tags:?}; first: {err}");

    // 4. An honest search that lists an expansion it did not earn: (legal).
    struct OutOfOrder;
    impl BStarUnderTest for OutOfOrder {
        fn name(&self) -> String {
            "lists a grandchild before its parent".to_string()
        }
        fn solve(&mut self, tree: &Tree) -> Outcome {
            let mut o = NaiveBStar::default().solve(tree);
            o.expansions.reverse();
            o.root_trace.clear();
            o
        }
    }
    let tags = failed_checks(&mut OutOfOrder, seeds.clone());
    assert!(has(&tags, "(legal)"), "{tags:?}");

    // and the honest one, over the same seeds, fails nothing
    assert!(failed_checks(&mut NaiveBStar::default(), seeds).is_empty());
}

