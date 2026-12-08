//! INDEPENDENT REFERENCE for proof-number search, written as a test oracle.
//!
//! This file uses nothing but the standard library. It was written from the published
//! sources only, without looking at any other implementation in this repository.
//!
//! Run alone:
//!   cd rust/engine && cargo test --offline --release -p cs_tactics --test pn_reference
//!
//! ======================================================================================
//! 0. SOURCES ACTUALLY READ
//! ======================================================================================
//!
//! [ALLIS]   L. V. Allis, "Searching for Solutions in Games and Artificial Intelligence",
//!           PhD thesis, University of Limburg, Maastricht, 1994, chapter 2
//!           ("Proof-Number Search"), sections 2.2.1 to 2.2.4, tables 2.1 to 2.5,
//!           figures 2.1 to 2.3.
//!           http://fragrieu.free.fr/SearchingForSolutions.pdf
//! [SURVEY]  A. Kishimoto, M. H. M. Winands, M. Mueller, J.-T. Saito, "Game-Tree Search
//!           Using Proof Numbers: The First Twenty Years", ICGA Journal 35(3), 131-156,
//!           2012, sections 2 to 4 and 6.3, figures 1 to 5.
//!           https://dke.maastrichtuniversity.nl/m.winands/documents/ICGA2012PNS.pdf
//!           and its erratum
//!           https://dke.maastrichtuniversity.nl/m.winands/documents/ICGA2012PNS-erratum.txt
//! [WINANDS] H. J. van den Herik and M. H. M. Winands, "Proof-Number Search and its
//!           Variants", sections 2.1 and 2.5, figure 1, formulas (3) to (6).
//!           https://dke.maastrichtuniversity.nl/m.winands/documents/pnchapter.pdf
//! [LAMBDA]  K. Yoshizoe, A. Kishimoto, M. Mueller, "Lambda Depth-First Proof Number
//!           Search and Its Application to Go", IJCAI 2007 (read only for its one-line
//!           statement of the default initialisation in df-pn).
//!           https://www.ijcai.org/Proceedings/07/Papers/387.pdf
//! [CPW]     https://www.chessprogramming.org/Proof-Number_Search (prose only; its
//!           pseudo-code is for best-first PN-search and says nothing on df-pn beyond one
//!           sentence; nothing below rests on it).
//!
//! NOT READ (said plainly):
//!   * Allis, van der Meulen, van den Herik, "Proof-number search", Artificial
//!     Intelligence 66 (1994) 91-124: the journal paper itself was not reached. The
//!     pseudo-code used here is from the first author's thesis of the same year [ALLIS],
//!     which [SURVEY] treats as the same algorithm.
//!   * A. Nagai, "Df-pn Algorithm for Searching AND/OR Trees and its Applications", PhD
//!     thesis, University of Tokyo, 2002: not reached. Nagai's ORIGINAL pseudo-code and
//!     his PROOF that df-pn always selects a most-proving node were therefore not read;
//!     both are known here only through [SURVEY] and [WINANDS].
//!   * Kishimoto and Mueller's own df-pn papers (2003, 2005, 2008, including "About the
//!     completeness of depth-first proof-number search"): the addresses tried returned
//!     "not found". Their df-pn pseudo-code is read through [SURVEY] figure 5, which says
//!     it is "adapted and modified from Kishimoto and Mueller (2008)".
//!
//! ======================================================================================
//! 1. BEST-FIRST PROOF-NUMBER SEARCH, AS PUBLISHED
//! ======================================================================================
//!
//! 1a. [ALLIS] tables 2.1 to 2.5 (the thesis prints no line numbers; the numbers
//!     "A2.t:n" are mine, one per printed line).
//!
//!   Table 2.1: Pn-search algorithm.
//!   A2.1:1   procedure ProofNumberSearch(root);
//!   A2.1:2      Evaluate(root);
//!   A2.1:3      SetProofAndDisproofNumbers(root);
//!   A2.1:4      while root.proof != 0 and root.disproof != 0 and
//!   A2.1:5            ResourcesAvailable() do
//!   A2.1:6         mostProvingNode := SelectMostProving(root);
//!   A2.1:7         DevelopNode(mostProvingNode);
//!   A2.1:8         UpdateAncestors(mostProvingNode)
//!   A2.1:9      od;
//!   A2.1:10     if root.proof = 0 then root.value := true
//!   A2.1:11     elseif root.disproof = 0 then root.value := false
//!   A2.1:12     else root.value := unknown
//!   A2.1:13  end
//!
//!   Table 2.2: Most-proving node selection algorithm.
//!   A2.2:1   function SelectMostProving(node);
//!   A2.2:2      while node.expanded do
//!   A2.2:3         case node.type of
//!   A2.2:4            or:
//!   A2.2:5               i := 1;
//!   A2.2:6               while node.children[i].proof != node.proof do
//!   A2.2:7                  i := i+1
//!   A2.2:8               od
//!   A2.2:9            and:
//!   A2.2:10              i := 1;
//!   A2.2:11              while node.children[i].disproof != node.disproof do
//!   A2.2:12                 i := i+1
//!   A2.2:13              od
//!   A2.2:14        esac;
//!   A2.2:15        node := node.children[i]
//!   A2.2:16     od;
//!   A2.2:17     return node
//!   A2.2:18  end
//!
//!   Table 2.3: Proof and disproof numbers calculation algorithm.
//!   A2.3:1   procedure SetProofAndDisproofNumbers(node);
//!   A2.3:2      if node.expanded then
//!   A2.3:3         case node.type of
//!   A2.3:4            and:
//!   A2.3:5               node.proof := Sum_{N in Children(node)} N.proof;
//!   A2.3:6               node.disproof := Min_{N in Children(node)} N.disproof
//!   A2.3:7            or:
//!   A2.3:8               node.proof := Min_{N in Children(node)} N.proof;
//!   A2.3:9               node.disproof := Sum_{N in Children(node)} N.disproof
//!   A2.3:10        esac
//!   A2.3:11     elseif node.evaluated then
//!   A2.3:12        case node.value of
//!   A2.3:13           false: node.proof := inf; node.disproof := 0
//!   A2.3:14           true: node.proof := 0; node.disproof := inf
//!   A2.3:15           unknown: node.proof := 1; node.disproof := 1
//!   A2.3:16        esac
//!   A2.3:17     else node.proof := 1; node.disproof := 1
//!   A2.3:18  end
//!
//!   Table 2.4: Node-development algorithm.
//!   A2.4:1   procedure DevelopNode(node);
//!   A2.4:2      GenerateAllChildren(node);
//!   A2.4:3      for i := 1 to node.numberOfChildren do
//!   A2.4:4         Evaluate(node.children[i]);
//!   A2.4:5         SetProofAndDisproofNumbers(node.children[i])
//!   A2.4:6      od
//!   A2.4:7   end
//!
//!   Table 2.5: Ancestor-updating algorithm.
//!   A2.5:1   procedure UpdateAncestors(node);
//!   A2.5:2      while node != nil do
//!   A2.5:3         SetProofAndDisproofNumbers(node);
//!   A2.5:4         node := node.parent
//!   A2.5:5      od
//!   A2.5:6   end
//!
//!   [ALLIS] 2.2.1 also defines, in prose only, DELAYED evaluation: "each node is only
//!   evaluated when it is selected, instead of at creation. Thus, the tree is initialized
//!   by creating the root (without evaluation). Then, at each step a frontier node J is
//!   selected (which is guaranteed not to have been evaluated) and evaluated. If the
//!   evaluation value of J is unknown, J is expanded (without evaluating J's children)."
//!   Table 2.4 is the immediate-evaluation development; line A2.3:17 is what gives an
//!   unevaluated node its numbers under delayed evaluation.
//!
//! 1b. [SURVEY] figure 3, "Pseudo-code of the PNS algorithm with Allis' enhanced
//!     backpropagation scheme", with the paper's own line numbers ("F3:n"), and with the
//!     ERRATUM applied (the erratum moves "int value = inf" from line 49 inside the
//!     while loop of line 51).
//!
//!   F3:1   // Set up for the root node
//!   F3:2   void PNS(node Root) {
//!   F3:3     Evaluate(Root);
//!   F3:4     SetProofAndDisproofNumbers(Root);
//!   F3:5     node current = Root;
//!   F3:6     node mostProving;
//!   F3:7     while (Root.proof != 0 && Root.disproof != 0) {
//!   F3:8       mostProving = SelectMostProvingNode(current);
//!   F3:9       ExpandNode(mostProving);
//!   F3:10      current = UpdateAncestors(mostProving, Root);
//!   F3:11    }
//!   F3:12  }
//!   F3:13  // Calculating proof and disproof numbers
//!   F3:14  void SetProofAndDisproofNumbers(node N) {
//!   F3:15    if (N.expanded) // Internal node;
//!   F3:16      if (N.type == AND) {
//!   F3:17        N.proof = 0;
//!   F3:18        N.disproof = inf;
//!   F3:19        for (each child C of N) {
//!   F3:20          N.proof = N.proof + C.proof;
//!   F3:21          if (C.disproof < N.disproof)
//!   F3:22            N.disproof = C.disproof;
//!   F3:23        }
//!   F3:24      }
//!   F3:25      else { // OR node
//!   F3:26        N.proof = inf;
//!   F3:27        N.disproof = 0;
//!   F3:28        for (each child C of N) {
//!   F3:29          N.disproof = N.disproof + C.disproof;
//!   F3:30          if (C.proof < N.proof)
//!   F3:31            N.proof = C.proof;
//!   F3:32        }
//!   F3:33      }
//!   F3:34    else // Terminal or non-terminal leaf
//!   F3:35      switch (N.value) {
//!   F3:36        case disproven:
//!   F3:37          N.proof = inf;
//!   F3:38          N.disproof = 0;
//!   F3:39        case proven:
//!   F3:40          N.proof = 0;
//!   F3:41          N.disproof = inf;
//!   F3:42        case unknown:
//!   F3:43          N.proof = 1;
//!   F3:44          N.disproof = 1;
//!   F3:45      }
//!   F3:46  }
//!   F3:47  // Select a MPN
//!   F3:48  node SelectMostProvingNode(node N) {
//!   F3:49    (erratum: "int value = inf;" moved to after line 51)
//!   F3:50    node best;
//!   F3:51    while (N.expanded) {
//!   F3:49'     int value = inf;
//!   F3:52      if (N.type == OR) // OR Node
//!   F3:53        for (each child C of N)
//!   F3:54          if (value > C.proof) {
//!   F3:55            best = C;
//!   F3:56            value = C.proof;
//!   F3:57          }
//!   F3:58      else // AND Node
//!   F3:59        for (each child C of N)
//!   F3:60          if (value > C.disproof) {
//!   F3:61            best = C;
//!   F3:62            value = C.disproof;
//!   F3:63          }
//!   F3:64      N = best;
//!   F3:65    }
//!   F3:66    return N;
//!   F3:67  }
//!   F3:68  // Expand node
//!   F3:69  void ExpandNode(node N) {
//!   F3:70    GenerateChildren(N);
//!   F3:71    for (each child C of N) {
//!   F3:72      Evaluate(C);
//!   F3:73      SetProofAndDisproofNumbers(C);
//!   F3:74      // Addition to original code
//!   F3:75      if ((N.type == OR && C.proof == 0) ||
//!   F3:76          (N.type == AND && C.disproof == 0))
//!   F3:77        break;
//!   F3:78    }
//!   F3:79    N.expanded = true;
//!   F3:80  }
//!   F3:81  // Update ancestors
//!   F3:82  void UpdateAncestors(node N, node Root) {
//!   F3:83    loop {
//!   F3:84      int oldProof = N.proof;
//!   F3:85      int oldDisProof = N.disproof;
//!   F3:86      SetProofAndDisproofNumbers(N);
//!   F3:87      // No change on the path
//!   F3:88      if (N.proof == oldProof &&
//!   F3:89          N.disproof == oldDisProof)
//!   F3:90        return N;
//!   F3:91      if (N == Root)
//!   F3:92        return N;
//!   F3:93      N = N.parent;
//!   F3:94    }
//!   F3:95  }
//!
//! ======================================================================================
//! 2. DEPTH-FIRST PROOF-NUMBER SEARCH (df-pn), AS PUBLISHED
//! ======================================================================================
//!
//! [SURVEY] section 4 and figure 5, "Pseudo-code of the df-pn algorithm", "adapted and
//! modified from Kishimoto and Mueller (2008)"; footnote 8: "The presented code is
//! slightly different from the original df-pn pseudo-code of Nagai (2002) in order to
//! fix an essential performance problem." The paper's own line numbers ("F5:n").
//!
//! Notation of the source: n.phi = pn(n) at an OR node, dn(n) at an AND node;
//! n.delta = dn(n) at an OR node, pn(n) at an AND node; for an inner node
//! n.phi = min over children of c.delta, n.delta = sum over children of c.phi.
//! "The fields n.phi and n.delta are used for two purposes: initially they hold the
//! thresholds for phi and delta. After n is examined, they hold the proof and disproof
//! numbers of n."
//!
//!   F5:1   // Set up for the root node
//!   F5:2   // Note that the root is an OR node
//!   F5:3   int Df-pn(node R) {
//!   F5:4     R.phi = inf; R.delta = inf;
//!   F5:5     MID(R);
//!   F5:6     if (R.delta = inf)
//!   F5:7       return proven;
//!   F5:8     else
//!   F5:9       return disproven;
//!   F5:10  }
//!   F5:11  // Perform search with thresholds
//!   F5:12  void MID(node N) {
//!   F5:13    // Terminal leaf
//!   F5:14    if (IsTerminal(N)) {
//!   F5:15      Evaluate(N);
//!   F5:16      // Store (dis)proven node
//!   F5:17      SaveProofandDisproofNumbers(N, N.phi, N.delta);
//!   F5:18      return;
//!   F5:19    }
//!   F5:20    GenerateMoves(N);
//!   F5:21    // Continue search until satisfying
//!   F5:22    // the termination condition
//!   F5:23    while (N.phi > DeltaMin(N) &&
//!   F5:24           N.delta > PhiSum(N)) {
//!   F5:25      Cbest = SelectChild(N, phi_c, delta_2);
//!   F5:26      // Update thresholds
//!   F5:27      Cbest.phi = N.delta + phi_c - PhiSum(N);
//!   F5:28      Cbest.delta = min(N.phi, delta_2 + 1);
//!   F5:29      MID(Cbest);
//!   F5:30    }
//!   F5:31    // Store search results
//!   F5:32    N.phi = DeltaMin(N); N.delta = PhiSum(N);
//!   F5:33    SaveProofandDisproofNumbers(N, N.phi, N.delta);
//!   F5:34  }
//!   F5:35  // Select the best child
//!   F5:36  node SelectChild(node N, int &phi_c, int &delta_2) {
//!   F5:37    node Cbest;
//!   F5:38    delta_c = phi_c = inf;
//!   F5:39    for (each child C of N) {
//!   F5:40      RetrieveProofandDisproofNumbers(C, phi, delta);
//!   F5:41      // Store the smallest and second
//!   F5:42      // smallest delta in delta_c and delta_2
//!   F5:43      if (delta < delta_c) {
//!   F5:44        Cbest = C;
//!   F5:45        delta_2 = delta_c; phi_c = phi; delta_c = delta;
//!   F5:46      }
//!   F5:47      else if (delta < delta_2)
//!   F5:48        delta_2 = delta;
//!   F5:49      if (phi = inf)
//!   F5:50        return Cbest;
//!   F5:51    }
//!   F5:52    return Cbest;
//!   F5:53  }
//!   F5:54  // Compute the smallest delta of N's children
//!   F5:55  int DeltaMin(node N) {
//!   F5:56    int min = inf;
//!   F5:57    for (each child C of N) {
//!   F5:58      RetrieveProofandDisproofNumbers(C, phi, delta);
//!   F5:59      min = min(min, delta);
//!   F5:60    }
//!   F5:61    return min;
//!   F5:62  }
//!   F5:63  // Compute sum of phi of N's children
//!   F5:64  int PhiSum(node N) {
//!   F5:65    int sum = 0;
//!   F5:66    for (each child C of N) {
//!   F5:67      RetrieveProofandDisproofNumbers(C, phi, delta);
//!   F5:68      sum = sum + phi;
//!   F5:69    }
//!   F5:70    return sum;
//!   F5:71  }
//!
//! The same thresholds in the two-case (not negamax) form, [SURVEY] section 4:
//!   OR node p, c1 the child of smallest proof number, pn2 the second smallest:
//!     pt(c1) = min(pt(p), pn2 + 1),      dt(c1) = dt(p) - dn(p) + dn(c1).
//!   AND node p, c1 the child of smallest disproof number, dn2 the second smallest:
//!     pt(c1) = pt(p) - pn(p) + pn(c1),   dt(c1) = min(dt(p), dn2 + 1).
//!   Termination at n: "pn(n) >= pt(n) or dn(n) >= dt(n)".
//! [WINANDS] formulas (3) to (6) are the same four formulas, and the same termination
//! ("stopped ... if the proof number (pn) or disproof number (dpn) is larger than or
//! equal to their corresponding threshold").
//!
//! ======================================================================================
//! 3. WHERE THE SOURCES DIFFER, AND WHAT IS FOLLOWED HERE
//! ======================================================================================
//!
//! D1. Initial numbers of an unknown leaf. [ALLIS] A2.3:15/17, [SURVEY] 3.2 ("The
//!     simplest and most optimistic initialization rule only counts the node itself:
//!     pn(n) = dn(n) = 1"), [WINANDS] 2.1 ("In the naive implementation, proof and
//!     disproof numbers are each initialised to unity"): 1 and 1. [WINANDS] and [SURVEY]
//!     7.1 also describe the mobility rule (1 and the number of moves). FOLLOWED: 1 and
//!     1, the rule all three print as the basic one and the one every figure uses.
//!
//! D2. Tie-breaking. [ALLIS] A2.2:6 and 2.2.3 ("we will, somewhat arbitrarily, always
//!     select the leftmost child"); [SURVEY] 3.2 ("the first encountered child with
//!     smallest (dis)proof number (matching that of the parent) is chosen"), F3:54 and
//!     F5:43 (strict comparison, so the first smallest wins). These agree. FOLLOWED:
//!     first smallest, everywhere.
//!
//! D3. When a node is evaluated. [ALLIS] chooses immediate evaluation (A2.4:4) and
//!     [SURVEY] figure 3 does the same (F3:72). [SURVEY] figure 5 (df-pn) is DELAYED
//!     evaluation: a node is tested for being terminal only when MID is called on it
//!     (F5:14), and before that it is whatever the table gives for an absent entry.
//!     FOLLOWED: each as printed. `pn_search_reference` is immediate; `dfpn_reference`
//!     is delayed. Because that difference alone changes which node is "most proving",
//!     both functions also take the other evaluation as an option (`Eval`), labelled a
//!     variant: delayed PN-search is [ALLIS] 2.2.1 prose; immediate df-pn is NOT in any
//!     source read and exists only so that another implementation that evaluates
//!     children at generation can be compared.
//!
//! D4. Back-up. [ALLIS] table 2.5 updates every ancestor up to the root and selects from
//!     the root. [SURVEY] figure 3 stops at the first ancestor whose numbers do not
//!     change and selects from there ("Allis (1994) observed that as soon as the proof
//!     and disproof number of some ancestor node a do not change, the update is
//!     complete, and selection of the next MPN can be started by descending from a").
//!     FOLLOWED: figure 3 by default (`Backup::Fig3Enhanced`), table 2.5 as an option
//!     (`Backup::AllisFull`); a test asserts both expand the same nodes in the same
//!     order. Nagai's further shortcut mentioned in [SURVEY] 3.3 is not used.
//!
//! D5. The early exit of F3:74-77 ("Addition to original code") is not in [ALLIS].
//!     FOLLOWED: figure 3 by default; `Backup::AllisFull` runs table 2.4 without it. The
//!     children left unevaluated by the exit keep the numbers 1 and 1 (A2.3:17); the
//!     figure does not say what they hold.
//!
//! D6. Threshold formulas. [SURVEY] and [WINANDS] agree (above). Nagai's original was
//!     not read. FOLLOWED: [SURVEY] figure 5 lines 27 and 28.
//!
//! D7. Infinity. [ALLIS] writes inf with no rules. [SURVEY] 3.2: "The rules for handling
//!     infinity in computations are: inf + x = inf and min(inf, x) = x for all x >= 0.
//!     However, for bounds in the df-pn algorithm of Section 4, inf - x < inf - y if
//!     0 <= y < x for finite x, y. In practice, a large finite value is used to
//!     represent inf." Figure 4 prints "dt(B)=INF-1". FOLLOWED: `INF` is a large finite
//!     number; sums of NUMBERS saturate at `INF` (inf + x = inf); THRESHOLDS are
//!     computed by plain subtraction, so `INF - 1` is a threshold strictly below `INF`,
//!     as figure 4 prints.
//!
//! D8. Which node kinds may follow which. Figure 5 is negamax and so assumes strict
//!     alternation of OR and AND; [ALLIS] figure 2.1 has an OR child of an OR node and
//!     an AND child of an AND node. FOLLOWED: PN-search takes any tree. df-pn is exactly
//!     figure 5 on alternating trees; on a child of the same kind as its parent the
//!     child's phi and delta are swapped when read and when thresholds are passed (this
//!     is the two-case form of section 4 applied per node; it is the ONE generalisation
//!     in this file and is exercised by its own tests).
//!
//! ======================================================================================
//! 4. THE PUBLISHED CLAIM ABOUT df-pn AGAINST BEST-FIRST PN-SEARCH
//! ======================================================================================
//!
//! [SURVEY] section 4: "It has been proven that the algorithm always selects a MPN (cf.
//! Nagai, 2002)."
//! [WINANDS] 2.5: "Contrary to PDS, it has been proved that df-pn always selects the
//! most-proving node [20]."
//! with the most-proving node as [SURVEY] 3.2 defines it: "At each internal OR node n, a
//! child with smallest proof number among n's children is chosen, while at each internal
//! AND node, the method selects a child with smallest disproof number. When a leaf is
//! reached, it is chosen as the MPN. Ties can be broken in an arbitrary way."
//!
//! That is the whole claim. It does NOT say that df-pn expands nodes in the same order
//! as a best-first PN-search with some fixed tie-breaking, and it is not true in
//! general: at an OR node df-pn stays in child c1 until pn(c1) reaches pn2 + 1, that is
//! while pn(c1) <= pn2; a best-first search that breaks ties to the left switches to a
//! sibling on the left as soon as the numbers are EQUAL. Both nodes are most-proving
//! nodes; the orders differ. Test `obs_order_equality_is_not_claimed` prints how often
//! the two orders coincide on random trees and pins one tree where they do not.
//!
//! What is tested (`check_always_selects_mpn`), on trees without transpositions and with
//! a table that forgets nothing: every node df-pn develops is, at that moment, A
//! most-proving node (any tie allowed) of the tree developed so far, the numbers of that
//! tree being recomputed from scratch by the min and sum rules. The proof was not read
//! (Nagai 2002), so the scope "trees, unbounded table" is my reading of where the
//! definition of the MPN applies ([SURVEY] 6.1: on a DAG the tree rules over-count).
//!
//! On graphs with transpositions only the verdict is tested, by [SURVEY] 6.3: "Given
//! unlimited memory, df-pn is proven to be a complete algorithm on finite DAG (Kishimoto
//! and Mueller, 2008)."
//!
//! ======================================================================================
//! 5. AMBIGUITIES IN THE PUBLISHED PSEUDO-CODE (another implementer met the same)
//! ======================================================================================
//!
//! Q1.  F5:40 does not say what RetrieveProofandDisproofNumbers returns for a node that
//!      is not in the table. Taken as phi = delta = 1 ([SURVEY] 3.2 default; [LAMBDA]:
//!      "The basic DFPN algorithm initializes proof and disproof numbers of an unproven
//!      leaf node to 1").
//! Q2.  Figure 5 is delayed evaluation (D3): a terminal child counts 1 and 1 until MID
//!      visits it. An implementation that evaluates children when generated is a
//!      different (also valid) search and develops different nodes.
//! Q3.  F5:38 initialises delta_c and phi_c but not delta_2; with one child, or before
//!      a second child is seen, delta_2 is read uninitialised at F5:28/F5:47. Taken as
//!      inf (then F5:28 gives min(N.phi, inf) = N.phi).
//! Q4.  F5:27 and F5:28 need the infinity rules of D7: with N.delta = inf, line 27 must
//!      give the ordered value "inf - x" (figure 4: INF-1), not inf; and delta_2 + 1
//!      with delta_2 = inf must stay inf.
//! Q5.  F5:49-50 returns Cbest, not C, when a child has phi = inf. Such a child has
//!      delta = 0, so DeltaMin(N) = 0 and the loop condition F5:23 can only hold if the
//!      threshold N.phi is above 0 while N is already solved; on entry from F5:27-28 a
//!      solved node is never entered, so the two lines are not reached unless the table
//!      is inconsistent. Kept as printed.
//! Q6.  F5:6-9 returns "disproven" whenever R.delta != inf, so any cut-off (not in the
//!      figure) would be reported as a disproof. Here a cut-off gives `Value::Unknown`.
//! Q7.  N.phi and N.delta are thresholds on entry and numbers on exit (same fields),
//!      while children are always read from the table, never from their fields. Here
//!      thresholds are arguments of `mid` and numbers its return value.
//! Q8.  Figure 5 counts no "expansions". Here a DEVELOPMENT is the first call of MID on
//!      a node (that is when it is evaluated, and expanded if not terminal: [ALLIS]
//!      2.2.1 "developing" under delayed evaluation); every call of MID, first or
//!      repeated, is also recorded with its thresholds (`mid_trace`).
//! Q9.  F3:35-45 is a C switch printed without "break"; read literally every case falls
//!      through to 1 and 1. Read as [ALLIS] table 2.3 (no fall-through).
//! Q10. F3:49 is wrong as printed (erratum): "value" must be reset for each node of the
//!      descent.
//! Q11. F3:71-78: after the early exit the remaining children have been generated but
//!      neither evaluated nor numbered, and F3:19/F3:28 then read them. Taken as 1 and 1
//!      (D5). The parent's numbers do not depend on it (it is solved by the child that
//!      caused the exit).
//! Q12. F3:54/F3:60 leave "best" unset if every child has an infinite number. That
//!      cannot happen on the path from an unsolved root (shown in a comment at
//!      `select_most_proving`), and is asserted.
//! Q13. Neither figure has a resource test; [ALLIS] A2.1:5 has ResourcesAvailable().
//!      Both functions here take a limit so that a test cannot hang.
//! Q14. Figure 5 says "the root is an OR node" and assumes alternation (D8).
//! Q15. [ALLIS] 2.2.3 says of figure 2.3 that "The selection within or node E is based
//!      on the disproof numbers"; by table 2.2 it is the proof numbers (N has 2, M has
//!      3). The figure's answer (subtree N, node R) is what table 2.2 gives.
//!
//! ======================================================================================
//! 6. WORKED EXAMPLES WITH NUMBERS THAT THE SOURCES PRINT (each is a test below)
//! ======================================================================================
//!
//!   [ALLIS] figure 2.1 (proof numbers), figure 2.2 (disproof numbers), text: node L.
//!   [ALLIS] figure 2.3 (both numbers at every node; most-proving nodes R and S, R chosen).
//!   [WINANDS] figure 1 (both numbers at every node; most-proving node j).
//!   [SURVEY] figure 1 (values only: E, B, A wins, C a loss).
//!   [SURVEY] figure 2 (both numbers; "The only MPN in this example is the leftmost leaf").
//!   [SURVEY] figure 4 (both numbers; pt(A)=dt(A)=INF, pt(B)=4, dt(B)=INF-1, pt(D)=3,
//!            dt(D)=3; MPN D via A, B, D).
//!   [WINANDS] figure 2 is a worked example of PDS, a different algorithm; not used.
//!
//! ======================================================================================
//! 7. HOW ANOTHER IMPLEMENTATION IS CHECKED AGAINST THIS
//! ======================================================================================
//!
//! The abstract search space is `Graph` (nodes are indices; a node has a `Kind`, a
//! `Value` and children; `Value::Unknown` nodes are inner nodes and have at least one
//! child; `Proven`/`Disproven` nodes are terminal). An adapter fills this trait:
//!
//! ```ignore
//! pub trait DfpnUnderTest {
//!     /// A name for messages.
//!     fn name(&self) -> String;
//!     /// When the implementation learns that a node is terminal:
//!     /// `Eval::Delayed`  = when the search visits the node itself (figure 5 as printed);
//!     /// `Eval::Immediate`= when its parent is expanded (children evaluated at generation).
//!     fn eval(&self) -> Eval;
//!     /// True if the implementation claims to be figure 5 line by line with the same
//!     /// tie-breaking (first smallest) and the same initial numbers (1 and 1): then
//!     /// its expansion order must EQUAL the oracle's, not merely satisfy the claim.
//!     fn claims_same_order_as_fig5(&self) -> bool;
//!     /// Solve `g` from `g.root` with a table that forgets nothing.
//!     fn solve(&mut self, g: &Graph) -> Outcome;
//! }
//! pub struct Outcome {
//!     pub proof: Num,            // the root's proof number at the end; `INF` for infinity
//!     pub disproof: Num,         // the root's disproof number at the end; `INF` for infinity
//!     pub verdict: Value,        // Proven / Disproven / Unknown (gave up)
//!     pub expansions: Vec<usize>,// graph node indices, in the order FIRST developed:
//!                                //   Eval::Delayed:   every node the search visits, terminal or not;
//!                                //   Eval::Immediate: every non-terminal node it expands.
//! }
//! pub fn check_dfpn_under_test(imp: &mut dyn DfpnUnderTest, seeds: std::ops::Range<u64>)
//!     -> Result<HarnessReport, String>;
//! ```
//!
//! `check_dfpn_under_test` runs, for every seed, one random alternating tree, one random
//! non-alternating tree (skipped for an implementation that is negamax-only: see
//! `DfpnUnderTest::handles_same_kind_children`) and one random DAG, and checks:
//!   (i)   verdict equals `pn_search_reference` (trees) and `dfpn_reference` (all);
//!   (ii)  verdict equals `exhaustive_value` (all);
//!   (iii) on trees, `check_always_selects_mpn(g, &outcome.expansions, imp.eval())`:
//!         the published claim, no stronger; and the root is solved once all listed
//!         nodes are developed;
//!   (inv) proof = 0 exactly when the verdict is Proven, exactly when disproof = INF;
//!         disproof = 0 exactly when Disproven, exactly when proof = INF;
//!   (cmp) root numbers equal the oracle's; and, if `claims_same_order_as_fig5()`, the
//!         expansion order equals `dfpn_reference_with(g, eval, ..).expansions` on
//!         trees; otherwise the number of trees with equal order is only reported.
//! The other test file reaches this one with
//!   `#[path = "pn_reference.rs"] mod pn_reference;`
//! (this file needs nothing but std), implements the trait, and asserts
//!   `pn_reference::check_dfpn_under_test(&mut adapter, 0..N).unwrap()`.
//! The harness itself is tested below against the oracle (must pass) and against two
//! deliberately wrong searches (must be rejected).

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------------------
// Numbers and infinity (D7)
// ---------------------------------------------------------------------------------------

/// A proof number, a disproof number, or a threshold.
pub type Num = u64;

/// Infinity: "In practice, a large finite value is used to represent inf" ([SURVEY] 3.2).
pub const INF: Num = u64::MAX / 4;

/// "inf + x = inf" ([SURVEY] 3.2). Used for sums of numbers and for `delta_2 + 1`.
pub fn add(a: Num, b: Num) -> Num {
    if a >= INF || b >= INF {
        INF
    } else {
        let s = a + b;
        if s >= INF {
            INF
        } else {
            s
        }
    }
}

// ---------------------------------------------------------------------------------------
// The abstract AND/OR tree or graph
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Or,
    And,
}

impl Kind {
    pub fn other(self) -> Kind {
        match self {
            Kind::Or => Kind::And,
            Kind::And => Kind::Or,
        }
    }
}

/// The evaluation of a node ([ALLIS] 2.2.1: "false, true or unknown"; [SURVEY] F3:35:
/// "disproven, proven, or unknown"). `Unknown` = an inner node, to be expanded.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Value {
    Proven,
    Disproven,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct GNode {
    pub kind: Kind,
    pub value: Value,
    pub children: Vec<usize>,
}

/// An AND/OR tree, or a directed acyclic graph when a node is the child of several nodes.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<GNode>,
    pub root: usize,
}

impl Graph {
    pub fn new() -> Graph {
        Graph { nodes: Vec::new(), root: 0 }
    }

    /// A terminal node: `value` is `Proven` or `Disproven`.
    pub fn leaf(&mut self, kind: Kind, value: Value) -> usize {
        assert!(value != Value::Unknown, "a terminal node is proven or disproven");
        self.nodes.push(GNode { kind, value, children: Vec::new() });
        self.nodes.len() - 1
    }

    /// An inner node. [ALLIS] 2.2.1: "When a node J is expanded, a non-empty set of
    /// child nodes is created".
    pub fn inner(&mut self, kind: Kind, children: Vec<usize>) -> usize {
        assert!(!children.is_empty(), "an inner node has at least one child");
        self.nodes.push(GNode { kind, value: Value::Unknown, children });
        self.nodes.len() - 1
    }

    /// A node drawn as "?" in a figure: not terminal, with something below it that the
    /// figure does not show (here one proven and one disproven terminal).
    pub fn question_mark(&mut self, kind: Kind) -> usize {
        let a = self.leaf(kind.other(), Value::Proven);
        let b = self.leaf(kind.other(), Value::Disproven);
        self.inner(kind, vec![a, b])
    }

    pub fn is_terminal(&self, n: usize) -> bool {
        self.nodes[n].value != Value::Unknown
    }

    /// The parent of every node if this is a tree in which every node is reachable from
    /// the root exactly once; `None` otherwise (transpositions or unreachable nodes).
    pub fn tree_parents(&self) -> Option<Vec<Option<usize>>> {
        let mut parent: Vec<Option<usize>> = vec![None; self.nodes.len()];
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![self.root];
        seen[self.root] = true;
        while let Some(n) = stack.pop() {
            for &c in &self.nodes[n].children {
                if seen[c] {
                    return None;
                }
                seen[c] = true;
                parent[c] = Some(n);
                stack.push(c);
            }
        }
        if seen.iter().all(|&s| s) {
            Some(parent)
        } else {
            None
        }
    }

    /// True if every child is of the other kind than its parent (figure 5's assumption).
    pub fn alternates(&self) -> bool {
        self.nodes
            .iter()
            .all(|n| n.children.iter().all(|&c| self.nodes[c].kind != n.kind))
    }
}

/// Plain exhaustive AND/OR evaluation ([SURVEY] section 2: an OR node is a win if at
/// least one child is a win, an AND node if all children are). `true` = proven.
pub fn exhaustive_value(g: &Graph, n: usize) -> bool {
    let mut memo: Vec<Option<bool>> = vec![None; g.nodes.len()];
    exhaustive_rec(g, n, &mut memo)
}

fn exhaustive_rec(g: &Graph, n: usize, memo: &mut Vec<Option<bool>>) -> bool {
    if let Some(v) = memo[n] {
        return v;
    }
    let node = &g.nodes[n];
    let v = match node.value {
        Value::Proven => true,
        Value::Disproven => false,
        Value::Unknown => match node.kind {
            Kind::Or => {
                let mut any = false;
                for &c in &node.children {
                    if exhaustive_rec(g, c, memo) {
                        any = true;
                    }
                }
                any
            }
            Kind::And => {
                let mut all = true;
                for &c in &node.children {
                    if !exhaustive_rec(g, c, memo) {
                        all = false;
                    }
                }
                all
            }
        },
    };
    memo[n] = Some(v);
    v
}

/// The exhaustive value of every node.
pub fn exhaustive_all(g: &Graph) -> Vec<bool> {
    let mut memo: Vec<Option<bool>> = vec![None; g.nodes.len()];
    for n in 0..g.nodes.len() {
        exhaustive_rec(g, n, &mut memo);
    }
    memo.into_iter().map(|v| v.unwrap()).collect()
}

/// When a node is evaluated (D3).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Eval {
    /// Children are evaluated when their parent is expanded ([ALLIS] table 2.4, F3:72).
    Immediate,
    /// A node is evaluated when the search selects it ([ALLIS] 2.2.1 prose; figure 5).
    Delayed,
}

/// What both references return.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// The root's proof number at the end.
    pub proof: Num,
    /// The root's disproof number at the end.
    pub disproof: Num,
    /// `Proven`, `Disproven`, or `Unknown` if the resource limit stopped the search.
    pub verdict: Value,
    /// Graph node indices in the order they were developed (see `Eval`, and Q8).
    pub expansions: Vec<usize>,
    /// df-pn only: every call of MID with its thresholds in two-case form (pt, dt).
    pub mid_trace: Vec<MidCall>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MidCall {
    pub node: usize,
    pub pt: Num,
    pub dt: Num,
}

// ---------------------------------------------------------------------------------------
// BEST-FIRST PROOF-NUMBER SEARCH: transliteration of [SURVEY] figure 3 (F3:n) and of
// [ALLIS] tables 2.1 to 2.5 (A2.t:n).
// ---------------------------------------------------------------------------------------

/// A node of the explicit search tree.
#[derive(Clone, Debug)]
pub struct PnNode {
    /// The graph node this tree node stands for.
    pub g: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub expanded: bool,
    pub evaluated: bool,
    pub value: Value,
    pub proof: Num,
    pub disproof: Num,
}

/// Which back-up scheme (D4, D5).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backup {
    /// [SURVEY] figure 3: stop at the first unchanged ancestor, select from there, and
    /// leave ExpandNode early when a child solves the parent.
    Fig3Enhanced,
    /// [ALLIS] tables 2.4 and 2.5: evaluate all children, update up to the root, select
    /// from the root.
    AllisFull,
}

#[derive(Clone, Copy, Debug)]
pub struct PnOptions {
    pub eval: Eval,
    pub backup: Backup,
    /// ResourcesAvailable() of A2.1:5: the search stops after this many developments.
    pub max_expansions: usize,
    /// Check the sources' invariants over the whole tree after every back-up.
    pub check_invariants: bool,
}

impl Default for PnOptions {
    fn default() -> PnOptions {
        PnOptions {
            eval: Eval::Immediate,
            backup: Backup::Fig3Enhanced,
            max_expansions: usize::MAX,
            check_invariants: false,
        }
    }
}

/// The explicit tree of best-first PN-search.
pub struct PnTree<'a> {
    pub graph: &'a Graph,
    pub nodes: Vec<PnNode>,
    pub backup: Backup,
}

impl<'a> PnTree<'a> {
    /// A tree holding the root only, neither evaluated nor numbered.
    pub fn new(graph: &'a Graph, backup: Backup) -> PnTree<'a> {
        let root = PnNode {
            g: graph.root,
            parent: None,
            children: Vec::new(),
            expanded: false,
            evaluated: false,
            value: Value::Unknown,
            proof: 1,
            disproof: 1,
        };
        PnTree { graph, nodes: vec![root], backup }
    }

    pub const ROOT: usize = 0;

    fn kind(&self, n: usize) -> Kind {
        self.graph.nodes[self.nodes[n].g].kind
    }

    /// Evaluate(node): "Assigns to node.value one of the values true, false and unknown"
    /// ([ALLIS] 2.2.4).
    pub fn evaluate(&mut self, n: usize) {
        self.nodes[n].value = self.graph.nodes[self.nodes[n].g].value;
        self.nodes[n].evaluated = true;
    }

    /// The numbers the rule gives for `n` from its children or its value, without
    /// storing them. F3:14-46; A2.3:1-18.
    pub fn computed_numbers(&self, n: usize) -> (Num, Num) {
        let node = &self.nodes[n];
        if node.expanded {
            // F3:15 "if (N.expanded)"; A2.3:2
            if self.kind(n) == Kind::And {
                // F3:16; A2.3:4
                let mut proof: Num = 0; // F3:17
                let mut disproof: Num = INF; // F3:18
                for &c in &node.children {
                    // F3:19
                    proof = add(proof, self.nodes[c].proof); // F3:20; A2.3:5
                    if self.nodes[c].disproof < disproof {
                        // F3:21
                        disproof = self.nodes[c].disproof; // F3:22; A2.3:6
                    }
                } // F3:23
                (proof, disproof)
            } else {
                // F3:25 "else { // OR node"; A2.3:7
                let mut proof: Num = INF; // F3:26
                let mut disproof: Num = 0; // F3:27
                for &c in &node.children {
                    // F3:28
                    disproof = add(disproof, self.nodes[c].disproof); // F3:29; A2.3:9
                    if self.nodes[c].proof < proof {
                        // F3:30
                        proof = self.nodes[c].proof; // F3:31; A2.3:8
                    }
                } // F3:32
                (proof, disproof)
            }
        } else if node.evaluated {
            // F3:34 "else // Terminal or non-terminal leaf"; A2.3:11
            match node.value {
                // F3:35; A2.3:12 (no fall-through: Q9)
                Value::Disproven => (INF, 0), // F3:36-38; A2.3:13
                Value::Proven => (0, INF),    // F3:39-41; A2.3:14
                Value::Unknown => (1, 1),     // F3:42-44; A2.3:15
            }
        } else {
            (1, 1) // A2.3:17 "else node.proof := 1; node.disproof := 1" (not in figure 3)
        }
    }

    /// SetProofAndDisproofNumbers(N). F3:14-46; A2.3.
    pub fn set_proof_and_disproof_numbers(&mut self, n: usize) {
        let (p, d) = self.computed_numbers(n);
        self.nodes[n].proof = p;
        self.nodes[n].disproof = d;
    }

    /// SelectMostProvingNode(N). F3:48-67 with the erratum; A2.2.
    ///
    /// Q12: "best" is always set. On the path from an unsolved node (0 < pn, 0 < dn,
    /// both finite) the chosen child of an OR node has the parent's proof number (finite,
    /// not 0) and a disproof number not above the parent's sum (finite), and it is not 0
    /// because a node with disproof number 0 has proof number infinity; dually at an AND
    /// node. So the chosen child is again unsolved with finite numbers.
    pub fn select_most_proving(&self, from: usize) -> usize {
        let mut n = from; // F3:48
        let mut best: Option<usize>; // F3:50
        while self.nodes[n].expanded {
            // F3:51; A2.2:2
            let mut value: Num = INF; // F3:49' (erratum: inside the loop)
            best = None;
            if self.kind(n) == Kind::Or {
                // F3:52; A2.2:4
                for &c in &self.nodes[n].children {
                    // F3:53
                    if value > self.nodes[c].proof {
                        // F3:54
                        best = Some(c); // F3:55
                        value = self.nodes[c].proof; // F3:56
                    } // F3:57
                }
                // A2.2:6: the same child is "the first child whose proof number equals
                // the parent's".
                debug_assert_eq!(value, self.nodes[n].proof);
            } else {
                // F3:58 "else // AND Node"; A2.2:9
                for &c in &self.nodes[n].children {
                    // F3:59
                    if value > self.nodes[c].disproof {
                        // F3:60
                        best = Some(c); // F3:61
                        value = self.nodes[c].disproof; // F3:62
                    } // F3:63
                }
                debug_assert_eq!(value, self.nodes[n].disproof); // A2.2:11
            }
            n = best.expect("Q12: a most-proving child exists below an unsolved node"); // F3:64; A2.2:15
        } // F3:65
        n // F3:66; A2.2:17
    }

    /// GenerateChildren(N) / GenerateAllChildren(node): F3:70; A2.4:2. The new nodes are
    /// neither evaluated nor expanded; their numbers are those of A2.3:17.
    fn generate_children(&mut self, n: usize) {
        let kids: Vec<usize> = self.graph.nodes[self.nodes[n].g].children.clone();
        for gc in kids {
            let id = self.nodes.len();
            self.nodes.push(PnNode {
                g: gc,
                parent: Some(n),
                children: Vec::new(),
                expanded: false,
                evaluated: false,
                value: Value::Unknown,
                proof: 1,
                disproof: 1,
            });
            self.nodes[n].children.push(id);
        }
    }

    /// ExpandNode(N), immediate evaluation. F3:69-80; A2.4:1-7.
    pub fn expand_node(&mut self, n: usize) {
        self.generate_children(n); // F3:70; A2.4:2
        let kids = self.nodes[n].children.clone();
        for c in kids {
            // F3:71; A2.4:3
            self.evaluate(c); // F3:72; A2.4:4
            self.set_proof_and_disproof_numbers(c); // F3:73; A2.4:5
            if self.backup == Backup::Fig3Enhanced {
                // F3:74 "// Addition to original code"
                if (self.kind(n) == Kind::Or && self.nodes[c].proof == 0)   // F3:75
                    || (self.kind(n) == Kind::And && self.nodes[c].disproof == 0)
                // F3:76
                {
                    break; // F3:77
                }
            }
        } // F3:78; A2.4:6
        self.nodes[n].expanded = true; // F3:79
    }

    /// Developing a node under DELAYED evaluation ([ALLIS] 2.2.1, prose): "a frontier
    /// node J is selected ... and evaluated. If the evaluation value of J is unknown, J
    /// is expanded (without evaluating J's children)."
    pub fn develop_delayed(&mut self, n: usize) {
        self.evaluate(n);
        if self.nodes[n].value == Value::Unknown {
            self.generate_children(n);
            self.nodes[n].expanded = true;
        }
    }

    /// UpdateAncestors. Returns the node from which the next selection starts.
    /// `Fig3Enhanced`: F3:82-95. `AllisFull`: A2.5:1-6 (returns the root, A2.1:6).
    pub fn update_ancestors(&mut self, start: usize) -> usize {
        let mut n = start;
        match self.backup {
            Backup::Fig3Enhanced => loop {
                // F3:83
                let old_proof = self.nodes[n].proof; // F3:84
                let old_disproof = self.nodes[n].disproof; // F3:85
                self.set_proof_and_disproof_numbers(n); // F3:86
                if self.nodes[n].proof == old_proof          // F3:88
                    && self.nodes[n].disproof == old_disproof
                // F3:89
                {
                    return n; // F3:90
                }
                if n == Self::ROOT {
                    // F3:91
                    return n; // F3:92
                }
                n = self.nodes[n].parent.expect("a node other than the root has a parent"); // F3:93
            }, // F3:94
            Backup::AllisFull => {
                let mut cur = Some(n);
                while let Some(m) = cur {
                    // A2.5:2 "while node != nil do"
                    self.set_proof_and_disproof_numbers(m); // A2.5:3
                    cur = self.nodes[m].parent; // A2.5:4
                } // A2.5:5
                Self::ROOT
            }
        }
    }

    /// Every unexpanded node that can be reached from the root by choosing, at each
    /// expanded node, ANY child with the smallest proof number (OR) or disproof number
    /// (AND): the set of most-proving nodes ([SURVEY] 3.2, "Ties can be broken in an
    /// arbitrary way"). Returned as tree-node indices in left-to-right order.
    pub fn most_proving_set(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.mpn_rec(Self::ROOT, &mut out);
        out
    }

    fn mpn_rec(&self, n: usize, out: &mut Vec<usize>) {
        if !self.nodes[n].expanded {
            out.push(n);
            return;
        }
        for &c in &self.nodes[n].children {
            let on_path = match self.kind(n) {
                Kind::Or => self.nodes[c].proof == self.nodes[n].proof,
                Kind::And => self.nodes[c].disproof == self.nodes[n].disproof,
            };
            if on_path {
                self.mpn_rec(c, out);
            }
        }
    }

    /// The invariants the sources state, over the whole tree:
    ///  * [SURVEY] 3.3: "At each iteration, pn and dn are kept up to date and consistent
    ///    for all nodes in the tree": every stored pair equals what the rule gives from
    ///    the children (min and sum) or from the node's value;
    ///  * [SURVEY] 3.2: a win has pn = 0 and dn = inf, a loss pn = inf and dn = 0: so
    ///    pn = 0 exactly when dn = inf, dn = 0 exactly when pn = inf;
    ///  * [ALLIS] A2.1:10-11: proof number 0 means the node is true, disproof number 0
    ///    means it is false: checked against the exhaustive value `truth` of the node.
    pub fn check_invariants(&self, truth: &[bool]) -> Result<(), String> {
        for (i, node) in self.nodes.iter().enumerate() {
            let (p, d) = self.computed_numbers(i);
            if (p, d) != (node.proof, node.disproof) {
                return Err(format!(
                    "tree node {i} (graph {}): stored ({}, {}) but the rule gives ({p}, {d})",
                    node.g, node.proof, node.disproof
                ));
            }
            if (node.proof == 0) != (node.disproof == INF) {
                return Err(format!("tree node {i}: pn = 0 must go with dn = inf"));
            }
            if (node.disproof == 0) != (node.proof == INF) {
                return Err(format!("tree node {i}: dn = 0 must go with pn = inf"));
            }
            if node.proof == 0 && !truth[node.g] {
                return Err(format!("tree node {i}: pn = 0 but the node is not a win"));
            }
            if node.disproof == 0 && truth[node.g] {
                return Err(format!("tree node {i}: dn = 0 but the node is a win"));
            }
            if node.proof > INF || node.disproof > INF {
                return Err(format!("tree node {i}: a number above infinity"));
            }
        }
        Ok(())
    }
}

/// THE ORACLE, best-first: [SURVEY] figure 3 with its erratum, immediate evaluation.
pub fn pn_search_reference(g: &Graph) -> SearchResult {
    pn_search_with(g, PnOptions::default())
}

/// Best-first PN-search with the options of D3, D4, D5. F3:1-12; A2.1:1-13.
pub fn pn_search_with(g: &Graph, opts: PnOptions) -> SearchResult {
    let truth = if opts.check_invariants { exhaustive_all(g) } else { Vec::new() };
    let mut t = PnTree::new(g, opts.backup);
    let mut expansions: Vec<usize> = Vec::new();
    let root = PnTree::ROOT;
    if opts.eval == Eval::Immediate {
        t.evaluate(root); // F3:3; A2.1:2
    } // delayed: "the tree is initialized by creating the root (without evaluation)"
    t.set_proof_and_disproof_numbers(root); // F3:4; A2.1:3
    let mut current = root; // F3:5
    while t.nodes[root].proof != 0 && t.nodes[root].disproof != 0 // F3:7; A2.1:4
        && expansions.len() < opts.max_expansions
    // A2.1:5 "ResourcesAvailable()"
    {
        let most_proving = t.select_most_proving(current); // F3:8; A2.1:6
        expansions.push(t.nodes[most_proving].g);
        match opts.eval {
            Eval::Immediate => t.expand_node(most_proving), // F3:9; A2.1:7
            Eval::Delayed => t.develop_delayed(most_proving), // [ALLIS] 2.2.1
        }
        current = t.update_ancestors(most_proving); // F3:10; A2.1:8
        if opts.check_invariants {
            if let Err(e) = t.check_invariants(&truth) {
                panic!("PN-search invariant broken after developing graph node {}: {e}", t.nodes[most_proving].g);
            }
        }
    } // F3:11; A2.1:9
    let proof = t.nodes[root].proof;
    let disproof = t.nodes[root].disproof;
    let verdict = if proof == 0 {
        Value::Proven // A2.1:10
    } else if disproof == 0 {
        Value::Disproven // A2.1:11
    } else {
        Value::Unknown // A2.1:12
    };
    SearchResult { proof, disproof, verdict, expansions, mid_trace: Vec::new() }
}

// ---------------------------------------------------------------------------------------
// DEPTH-FIRST PROOF-NUMBER SEARCH: transliteration of [SURVEY] figure 5 (F5:n).
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DfpnOptions {
    /// `Delayed` is figure 5 as printed. `Immediate` is a VARIANT that is in no source
    /// read (D3): an absent table entry of a terminal node reads as its value.
    pub eval: Eval,
    /// Not in figure 5 (Q13): the search gives up after this many calls of MID.
    pub max_mid_calls: u64,
    /// Entries put in the table before the search: (node, proof number, disproof
    /// number). Used to stand in the middle of a search, as figure 4 does.
    pub preload: Vec<(usize, Num, Num)>,
    /// Check the sources' statements about thresholds and numbers during the search.
    pub check_invariants: bool,
}

impl Default for DfpnOptions {
    fn default() -> DfpnOptions {
        DfpnOptions {
            eval: Eval::Delayed,
            max_mid_calls: 200_000_000,
            preload: Vec::new(),
            check_invariants: false,
        }
    }
}

struct Dfpn<'a> {
    g: &'a Graph,
    /// The table of SaveProofandDisproofNumbers: node -> (phi, delta), in the node's own
    /// orientation (phi = pn at an OR node, dn at an AND node).
    table: HashMap<usize, (Num, Num)>,
    eval: Eval,
    max_mid_calls: u64,
    mid_calls: u64,
    aborted: bool,
    check: bool,
    truth: Vec<bool>,
    seen: HashSet<usize>,
    expansions: Vec<usize>,
    trace: Vec<MidCall>,
}

impl<'a> Dfpn<'a> {
    fn kind(&self, n: usize) -> Kind {
        self.g.nodes[n].kind
    }

    /// (pn, dn) -> (phi, delta) for a node of kind `k`, and back (the map is its own
    /// inverse). [SURVEY] section 4, the definition of n.phi and n.delta.
    fn orient(k: Kind, a: Num, b: Num) -> (Num, Num) {
        match k {
            Kind::Or => (a, b),
            Kind::And => (b, a),
        }
    }

    /// Evaluate(N) of F5:15: "stores proof and disproof numbers for an (either proven or
    /// disproven) terminal leaf in n.phi and n.delta".
    fn evaluate(&self, n: usize) -> (Num, Num) {
        let (pn, dn) = match self.g.nodes[n].value {
            Value::Proven => (0, INF),
            Value::Disproven => (INF, 0),
            Value::Unknown => unreachable!("Evaluate is called on terminal nodes only"),
        };
        Self::orient(self.kind(n), pn, dn)
    }

    /// RetrieveProofandDisproofNumbers(C, phi, delta), F5:40/58/67, in C's own
    /// orientation. An absent entry is 1 and 1 (Q1).
    fn retrieve(&self, c: usize) -> (Num, Num) {
        if let Some(&e) = self.table.get(&c) {
            return e;
        }
        if self.eval == Eval::Immediate && self.g.is_terminal(c) {
            return self.evaluate(c); // the variant of D3; not in figure 5
        }
        (1, 1)
    }

    /// The child's (phi, delta) as figure 5 reads them at parent `n`. On an alternating
    /// tree this is `retrieve(c)`; for a child of the parent's own kind the two are
    /// swapped (D8).
    fn retrieve_child(&self, n: usize, c: usize) -> (Num, Num) {
        let (phi, delta) = self.retrieve(c);
        if self.kind(c) == self.kind(n) {
            (delta, phi)
        } else {
            (phi, delta)
        }
    }

    /// DeltaMin(N). F5:55-62.
    fn delta_min(&self, n: usize) -> Num {
        let mut min: Num = INF; // F5:56
        for &c in &self.g.nodes[n].children {
            // F5:57
            let (_phi, delta) = self.retrieve_child(n, c); // F5:58
            min = min.min(delta); // F5:59
        } // F5:60
        min // F5:61
    }

    /// PhiSum(N). F5:64-71.
    fn phi_sum(&self, n: usize) -> Num {
        let mut sum: Num = 0; // F5:65
        for &c in &self.g.nodes[n].children {
            // F5:66
            let (phi, _delta) = self.retrieve_child(n, c); // F5:67
            sum = add(sum, phi); // F5:68 ("inf + x = inf")
        } // F5:69
        sum // F5:70
    }

    /// SelectChild(N, &phi_c, &delta_2). F5:36-53. Returns (Cbest, phi_c, delta_2).
    fn select_child(&self, n: usize) -> (usize, Num, Num) {
        let mut c_best: Option<usize> = None; // F5:37
        let mut delta_c: Num = INF; // F5:38
        let mut phi_c: Num = INF; // F5:38
        let mut delta_2: Num = INF; // Q3: not initialised in the figure; taken as inf
        for &c in &self.g.nodes[n].children {
            // F5:39
            let (phi, delta) = self.retrieve_child(n, c); // F5:40
            if delta < delta_c {
                // F5:43
                c_best = Some(c); // F5:44
                delta_2 = delta_c; // F5:45
                phi_c = phi; // F5:45
                delta_c = delta; // F5:45
            } else if delta < delta_2 {
                // F5:47
                delta_2 = delta; // F5:48
            }
            if phi == INF {
                // F5:49
                return (c_best.expect("Q5: a best child exists"), phi_c, delta_2); // F5:50
            }
        } // F5:51
        (c_best.expect("F5:23 holds, so some child has delta below infinity"), phi_c, delta_2) // F5:52
    }

    /// MID(N). F5:12-34. `phi_th` and `delta_th` are N.phi and N.delta on entry (the
    /// thresholds); the returned pair is N.phi and N.delta on exit (the numbers). Q7.
    fn mid(&mut self, n: usize, phi_th: Num, delta_th: Num) -> (Num, Num) {
        self.mid_calls += 1;
        let (pt, dt) = Self::orient(self.kind(n), phi_th, delta_th);
        self.trace.push(MidCall { node: n, pt, dt });
        if self.check && self.mid_calls > 1 {
            // (not at the root, whose thresholds are infinite by F5:4)
            // [SURVEY] section 4: a node is examined only while its numbers are below
            // its thresholds ("The search in the subtree of a node n continues until
            // ... pn(n) >= pt(n) or dn(n) >= dt(n)"): so on entry both are below.
            let (phi, delta) = self.retrieve(n);
            assert!(
                phi < phi_th && delta < delta_th,
                "MID entered at node {n} with numbers ({phi}, {delta}) not below thresholds ({phi_th}, {delta_th})"
            );
        }
        if self.seen.insert(n) {
            // Q8: the first call of MID on a node develops it.
            if self.eval == Eval::Delayed || !self.g.is_terminal(n) {
                self.expansions.push(n);
            }
        }
        if self.g.is_terminal(n) {
            // F5:14
            let (phi, delta) = self.evaluate(n); // F5:15
            self.table.insert(n, (phi, delta)); // F5:17
            return (phi, delta); // F5:18
        } // F5:19
          // F5:20 GenerateMoves(N): the children are g.nodes[n].children.
        while phi_th > self.delta_min(n)   // F5:23
            && delta_th > self.phi_sum(n)
        // F5:24
        {
            if self.mid_calls >= self.max_mid_calls {
                self.aborted = true; // Q13: not in the figure
                break;
            }
            let (c_best, phi_c, delta_2) = self.select_child(n); // F5:25
            // F5:27 "Cbest.phi = N.delta + phi_c - PhiSum(N)": a threshold, so plain
            // arithmetic (D7, Q4); N.delta > PhiSum(N) by F5:24, so no underflow.
            let c_phi = delta_th - self.phi_sum(n) + phi_c; // F5:27
            let c_delta = phi_th.min(add(delta_2, 1)); // F5:28
            if self.kind(c_best) == self.kind(n) {
                self.mid(c_best, c_delta, c_phi); // F5:29, child of the same kind (D8)
            } else {
                self.mid(c_best, c_phi, c_delta); // F5:29
            }
            if self.aborted {
                break;
            }
        } // F5:30
        let phi = self.delta_min(n); // F5:32
        let delta = self.phi_sum(n); // F5:32
        self.table.insert(n, (phi, delta)); // F5:33
        if self.check && !self.aborted {
            // [SURVEY] section 4: "If the termination condition holds at n after this
            // recalculation, then df-pn backtracks to n's parent."
            assert!(
                phi >= phi_th || delta >= delta_th,
                "MID left node {n} with numbers ({phi}, {delta}) below both thresholds ({phi_th}, {delta_th})"
            );
            self.check_entry(n, phi, delta);
        }
        (phi, delta)
    }

    /// The statements of [SURVEY] 3.2 on one stored pair, against the exhaustive value.
    fn check_entry(&self, n: usize, phi: Num, delta: Num) {
        let (pn, dn) = Self::orient(self.kind(n), phi, delta);
        assert_eq!(pn == 0, dn == INF, "node {n}: pn = 0 must go with dn = inf, got ({pn}, {dn})");
        assert_eq!(dn == 0, pn == INF, "node {n}: dn = 0 must go with pn = inf, got ({pn}, {dn})");
        assert!(pn <= INF && dn <= INF, "node {n}: a number above infinity");
        if pn == 0 {
            assert!(self.truth[n], "node {n}: stored as proven but it is not a win");
        }
        if dn == 0 {
            assert!(!self.truth[n], "node {n}: stored as disproven but it is a win");
        }
    }
}

/// THE ORACLE, depth-first: [SURVEY] figure 5 as printed (delayed evaluation, an absent
/// table entry is 1 and 1, a table that forgets nothing).
pub fn dfpn_reference(g: &Graph) -> SearchResult {
    dfpn_reference_with(g, &DfpnOptions::default())
}

/// Df-pn(R). F5:3-10.
pub fn dfpn_reference_with(g: &Graph, opts: &DfpnOptions) -> SearchResult {
    let mut s = Dfpn {
        g,
        table: HashMap::new(),
        eval: opts.eval,
        max_mid_calls: opts.max_mid_calls,
        mid_calls: 0,
        aborted: false,
        check: opts.check_invariants,
        truth: if opts.check_invariants { exhaustive_all(g) } else { Vec::new() },
        seen: HashSet::new(),
        expansions: Vec::new(),
        trace: Vec::new(),
    };
    for &(n, pn, dn) in &opts.preload {
        let e = Dfpn::orient(g.nodes[n].kind, pn, dn);
        s.table.insert(n, e);
        s.seen.insert(n);
    }
    let r = g.root;
    let (phi, delta) = s.mid(r, INF, INF); // F5:4 "R.phi = inf; R.delta = inf;" F5:5 "MID(R);"
    let (proof, disproof) = Dfpn::orient(g.nodes[r].kind, phi, delta);
    let verdict = if s.aborted {
        Value::Unknown // Q6
    } else if g.nodes[r].kind == Kind::Or {
        if delta == INF {
            Value::Proven // F5:6-7
        } else {
            Value::Disproven // F5:8-9
        }
    } else if proof == 0 {
        Value::Proven // root of kind AND: outside figure 5 (Q14)
    } else {
        Value::Disproven
    };
    if !s.aborted {
        // "When returning from MID, the root node is either proven or disproven".
        assert!(
            (proof == 0 && disproof == INF) || (proof == INF && disproof == 0),
            "df-pn returned from the root with ({proof}, {disproof})"
        );
        if s.check {
            let entries: Vec<(usize, (Num, Num))> = s.table.iter().map(|(&k, &v)| (k, v)).collect();
            for (n, (p, d)) in entries {
                s.check_entry(n, p, d);
            }
        }
    }
    SearchResult { proof, disproof, verdict, expansions: s.expansions, mid_trace: s.trace }
}

// ---------------------------------------------------------------------------------------
// THE PUBLISHED CLAIM, AS A CHECK (section 4 of the head comment)
// ---------------------------------------------------------------------------------------

/// Checks, on a TREE, that every node of `order` was a most-proving node of the tree
/// developed so far at the moment it was developed, and that the root was not yet
/// solved; returns the root's (pn, dn) after the last development.
///
/// "The tree developed so far" under `eval`:
///  * `Delayed`: a node not yet in `order` has numbers 1 and 1 whatever it is; a
///    developed terminal node has its value's numbers; a developed inner node has the
///    min and the sum of its children.
///  * `Immediate`: a node whose parent is developed is evaluated: a terminal has its
///    value's numbers, an inner node not yet developed 1 and 1, a developed inner node
///    the min and the sum of its children. Terminal nodes are never developed.
/// A node `x` is a most-proving node if at every ancestor `p` on the path from the root
/// the path's child has the smallest proof number (p an OR node) or the smallest
/// disproof number (p an AND node) among p's children; ties allowed ([SURVEY] 3.2).
pub fn check_always_selects_mpn(g: &Graph, order: &[usize], eval: Eval) -> Result<(Num, Num), String> {
    let parent = g
        .tree_parents()
        .ok_or_else(|| "the claim is checked on trees without transpositions only".to_string())?;
    let mut developed = vec![false; g.nodes.len()];
    let mut nums: Vec<(Num, Num)> = vec![(1, 1); g.nodes.len()];
    for (step, &x) in order.iter().enumerate() {
        mpn_numbers(g, g.root, &developed, eval, &mut nums);
        let (rp, rd) = nums[g.root];
        if rp == 0 || rd == 0 {
            return Err(format!("step {step}: node {x} developed after the root was solved ({rp}, {rd})"));
        }
        if x >= g.nodes.len() {
            return Err(format!("step {step}: node {x} is not in the graph"));
        }
        if developed[x] {
            return Err(format!("step {step}: node {x} developed twice"));
        }
        if eval == Eval::Immediate && g.is_terminal(x) {
            return Err(format!("step {step}: terminal node {x} expanded under immediate evaluation"));
        }
        let mut c = x;
        while let Some(p) = parent[c] {
            if !developed[p] {
                return Err(format!("step {step}: node {x} is not in the tree yet (ancestor {p} not developed)"));
            }
            let ok = match g.nodes[p].kind {
                Kind::Or => nums[c].0 == nums[p].0,
                Kind::And => nums[c].1 == nums[p].1,
            };
            if !ok {
                return Err(format!(
                    "step {step}: node {x} is not a most-proving node: at ancestor {p} ({:?}, numbers {:?}) the path goes through child {c} with numbers {:?}",
                    g.nodes[p].kind, nums[p], nums[c]
                ));
            }
            c = p;
        }
        developed[x] = true;
    }
    mpn_numbers(g, g.root, &developed, eval, &mut nums);
    Ok(nums[g.root])
}

fn mpn_numbers(g: &Graph, n: usize, developed: &[bool], eval: Eval, nums: &mut Vec<(Num, Num)>) -> (Num, Num) {
    let node = &g.nodes[n];
    let value_numbers = |v: Value| match v {
        Value::Proven => (0, INF),
        Value::Disproven => (INF, 0),
        Value::Unknown => (1, 1),
    };
    let r = if eval == Eval::Immediate && g.is_terminal(n) {
        value_numbers(node.value)
    } else if !developed[n] {
        (1, 1)
    } else if g.is_terminal(n) {
        value_numbers(node.value)
    } else {
        let mut sum_p: Num = 0;
        let mut min_p: Num = INF;
        let mut sum_d: Num = 0;
        let mut min_d: Num = INF;
        for &c in &node.children {
            let (p, d) = mpn_numbers(g, c, developed, eval, nums);
            sum_p = add(sum_p, p);
            sum_d = add(sum_d, d);
            min_p = min_p.min(p);
            min_d = min_d.min(d);
        }
        match node.kind {
            Kind::Or => (min_p, sum_d),
            Kind::And => (sum_p, min_d),
        }
    };
    nums[n] = r;
    r
}

// ---------------------------------------------------------------------------------------
// A small deterministic generator of random trees and DAGs (no crate)
// ---------------------------------------------------------------------------------------

/// splitmix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A number in 0..n.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    /// Nodes at this depth are terminal (the root is at depth 0).
    pub max_depth: u32,
    /// An inner node has 1..=max_branch children.
    pub max_branch: u64,
    /// Chance in percent that a node other than the root, above max_depth, is terminal.
    pub terminal_pct: u64,
    /// Chance in percent that a terminal node is proven.
    pub win_pct: u64,
    /// Children are of the other kind than their parent (figure 5's assumption); if
    /// false, each node's kind is drawn at random.
    pub alternate: bool,
}

/// Parameters drawn from the seed, so that a run over many seeds covers shallow and deep,
/// narrow and wide, mostly-won and mostly-lost trees.
pub fn params_for(seed: u64, alternate: bool) -> GenParams {
    let mut r = Rng(seed ^ 0xA5A5_5A5A_1234_5678);
    GenParams {
        max_depth: 1 + r.below(6) as u32,
        max_branch: 2 + r.below(3),
        terminal_pct: 5 + r.below(25),
        win_pct: 15 + r.below(71),
        alternate,
    }
}

/// A random tree (no transpositions). The root is an OR node.
pub fn random_tree(seed: u64, p: GenParams) -> Graph {
    let mut g = Graph::new();
    let mut r = Rng(seed);
    let root = gen_tree(&mut g, &mut r, p, 0, Kind::Or);
    g.root = root;
    g
}

fn gen_tree(g: &mut Graph, r: &mut Rng, p: GenParams, depth: u32, kind: Kind) -> usize {
    let terminal = depth >= p.max_depth || (depth > 0 && r.below(100) < p.terminal_pct);
    if terminal {
        let v = if r.below(100) < p.win_pct { Value::Proven } else { Value::Disproven };
        return g.leaf(kind, v);
    }
    let k = 1 + r.below(p.max_branch);
    let mut kids = Vec::new();
    for _ in 0..k {
        let ck = if p.alternate {
            kind.other()
        } else if r.below(2) == 0 {
            Kind::Or
        } else {
            Kind::And
        };
        kids.push(gen_tree(g, r, p, depth + 1, ck));
    }
    g.inner(kind, kids)
}

/// A random layered DAG: nodes of one layer choose their children among the nodes of the
/// next layer, so a node can have several parents (transpositions). Kinds alternate by
/// layer; the root is an OR node. Nodes that no parent chose stay in the graph unused.
pub fn random_dag(seed: u64, p: GenParams) -> Graph {
    let mut r = Rng(seed ^ 0x0DA6_0DA6_0DA6_0DA6);
    let layers = p.max_depth as usize + 1;
    let mut g = Graph::new();
    // Build from the deepest layer up, so that children exist before their parents.
    let mut below: Vec<usize> = Vec::new();
    for layer in (0..layers).rev() {
        let kind = if layer % 2 == 0 { Kind::Or } else { Kind::And };
        let width = if layer == 0 { 1 } else { 1 + r.below(4) as usize };
        let mut here = Vec::new();
        for _ in 0..width {
            let terminal = below.is_empty() || (layer > 0 && r.below(100) < p.terminal_pct);
            if terminal {
                let v = if r.below(100) < p.win_pct { Value::Proven } else { Value::Disproven };
                here.push(g.leaf(kind, v));
            } else {
                let want = (1 + r.below(p.max_branch) as usize).min(below.len());
                let mut kids: Vec<usize> = Vec::new();
                while kids.len() < want {
                    let c = below[r.below(below.len() as u64) as usize];
                    if !kids.contains(&c) {
                        kids.push(c);
                    }
                }
                here.push(g.inner(kind, kids));
            }
        }
        below = here;
    }
    g.root = below[0];
    g
}

// ---------------------------------------------------------------------------------------
// THE HARNESS FOR ANOTHER IMPLEMENTATION (section 7 of the head comment)
// ---------------------------------------------------------------------------------------

/// What an implementation under test reports for one graph.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The root's proof number at the end; `INF` for infinity.
    pub proof: Num,
    /// The root's disproof number at the end; `INF` for infinity.
    pub disproof: Num,
    pub verdict: Value,
    /// Graph node indices in the order first developed (see section 7).
    pub expansions: Vec<usize>,
}

pub trait DfpnUnderTest {
    fn name(&self) -> String;
    fn eval(&self) -> Eval;
    fn claims_same_order_as_fig5(&self) -> bool;
    /// False for a negamax-only implementation (strictly alternating kinds): the
    /// non-alternating trees are then skipped.
    fn handles_same_kind_children(&self) -> bool {
        true
    }
    fn solve(&mut self, g: &Graph) -> Outcome;
}

#[derive(Clone, Debug, Default)]
pub struct HarnessReport {
    pub trees: u64,
    pub dags: u64,
    pub proven: u64,
    pub disproven: u64,
    pub developments: u64,
    /// Trees on which the expansion order equals the oracle's df-pn (same `Eval`).
    pub same_order_as_oracle: u64,
}

fn check_outcome_invariants(o: &Outcome) -> Result<(), String> {
    if (o.proof == 0) != (o.verdict == Value::Proven) {
        return Err(format!("proof number {} with verdict {:?}", o.proof, o.verdict));
    }
    if (o.disproof == 0) != (o.verdict == Value::Disproven) {
        return Err(format!("disproof number {} with verdict {:?}", o.disproof, o.verdict));
    }
    if (o.proof == 0) != (o.disproof == INF) {
        return Err(format!("pn = 0 must go with dn = inf, got ({}, {})", o.proof, o.disproof));
    }
    if (o.disproof == 0) != (o.proof == INF) {
        return Err(format!("dn = 0 must go with pn = inf, got ({}, {})", o.proof, o.disproof));
    }
    Ok(())
}

/// Checks (i), (ii), (iii), (inv), (cmp) of section 7 for one graph.
pub fn check_one_graph(imp: &mut dyn DfpnUnderTest, g: &Graph, rep: &mut HarnessReport) -> Result<(), String> {
    let is_tree = g.tree_parents().is_some();
    let out = imp.solve(g);
    let want = if exhaustive_value(g, g.root) { Value::Proven } else { Value::Disproven };
    // (ii)
    if out.verdict != want {
        return Err(format!("(ii) verdict {:?}, exhaustive evaluation says {:?}", out.verdict, want));
    }
    // (inv)
    check_outcome_invariants(&out).map_err(|e| format!("(inv) {e}"))?;
    // (i) and (cmp)
    let oracle = dfpn_reference_with(g, &DfpnOptions { eval: imp.eval(), ..DfpnOptions::default() });
    if out.verdict != oracle.verdict {
        return Err(format!("(i) verdict {:?}, the df-pn oracle says {:?}", out.verdict, oracle.verdict));
    }
    if (out.proof, out.disproof) != (oracle.proof, oracle.disproof) {
        return Err(format!(
            "(cmp) root numbers ({}, {}), the oracle has ({}, {})",
            out.proof, out.disproof, oracle.proof, oracle.disproof
        ));
    }
    if is_tree {
        let pn = pn_search_reference(g);
        if out.verdict != pn.verdict {
            return Err(format!("(i) verdict {:?}, best-first PN-search says {:?}", out.verdict, pn.verdict));
        }
        // (iii)
        let (rp, rd) = check_always_selects_mpn(g, &out.expansions, imp.eval()).map_err(|e| format!("(iii) {e}"))?;
        if rp != 0 && rd != 0 {
            return Err(format!("(iii) the listed developments leave the root unsolved ({rp}, {rd})"));
        }
        if (rp, rd) != (out.proof, out.disproof) {
            return Err(format!(
                "(iii) the listed developments give the root ({rp}, {rd}), the implementation reports ({}, {})",
                out.proof, out.disproof
            ));
        }
        let same = out.expansions == oracle.expansions;
        if same {
            rep.same_order_as_oracle += 1;
        } else if imp.claims_same_order_as_fig5() {
            let at = out.expansions.iter().zip(oracle.expansions.iter()).position(|(a, b)| a != b);
            return Err(format!(
                "(cmp) expansion order differs from figure 5 at position {:?}: got {:?}, the oracle has {:?}",
                at, out.expansions, oracle.expansions
            ));
        }
        rep.trees += 1;
    } else {
        rep.dags += 1;
    }
    match out.verdict {
        Value::Proven => rep.proven += 1,
        Value::Disproven => rep.disproven += 1,
        Value::Unknown => {}
    }
    rep.developments += out.expansions.len() as u64;
    Ok(())
}

/// Runs the checks of section 7 over the hand-made trees of this file and, for every
/// seed, one alternating tree, one non-alternating tree and one DAG.
pub fn check_dfpn_under_test(imp: &mut dyn DfpnUnderTest, seeds: std::ops::Range<u64>) -> Result<HarnessReport, String> {
    let mut rep = HarnessReport::default();
    let name = imp.name();
    for (label, g) in hand_made_trees() {
        if !g.alternates() && !imp.handles_same_kind_children() {
            continue;
        }
        check_one_graph(imp, &g, &mut rep).map_err(|e| format!("{name}: hand-made tree '{label}': {e}"))?;
    }
    for seed in seeds {
        let g = random_tree(seed, params_for(seed, true));
        check_one_graph(imp, &g, &mut rep).map_err(|e| format!("{name}: alternating tree, seed {seed}: {e}"))?;
        if imp.handles_same_kind_children() {
            let g = random_tree(seed, params_for(seed, false));
            check_one_graph(imp, &g, &mut rep).map_err(|e| format!("{name}: non-alternating tree, seed {seed}: {e}"))?;
        }
        let g = random_dag(seed, params_for(seed, true));
        if g.tree_parents().is_none() {
            check_one_graph(imp, &g, &mut rep).map_err(|e| format!("{name}: DAG, seed {seed}: {e}"))?;
        }
    }
    Ok(rep)
}

// ---------------------------------------------------------------------------------------
// Trees: the figures of the sources, and hand-made ones
// ---------------------------------------------------------------------------------------

use Kind::{And, Or};
use Value::{Disproven, Proven, Unknown};

/// Named nodes of a figure.
pub struct Fig {
    pub g: Graph,
    pub names: HashMap<&'static str, usize>,
}

impl Fig {
    fn new() -> Fig {
        Fig { g: Graph::new(), names: HashMap::new() }
    }
    fn leaf(&mut self, name: &'static str, kind: Kind, v: Value) -> usize {
        let id = self.g.leaf(kind, v);
        self.names.insert(name, id);
        id
    }
    /// A node the figure draws as "?".
    fn q(&mut self, name: &'static str, kind: Kind) -> usize {
        let id = self.g.question_mark(kind);
        self.names.insert(name, id);
        id
    }
    fn inner(&mut self, name: &'static str, kind: Kind, kids: Vec<usize>) -> usize {
        let id = self.g.inner(kind, kids);
        self.names.insert(name, id);
        id
    }
    fn id(&self, name: &str) -> usize {
        self.names[name]
    }
}

/// Builds the PN-search tree in which exactly the nodes named in `expand` are expanded
/// (given parents before children), with immediate evaluation and full back-up, and
/// returns for each named node its (pn, dn) there, and the tree.
fn figure_state<'a>(fig: &'a Fig, expand: &[&str]) -> (HashMap<&'static str, (Num, Num)>, PnTree<'a>) {
    let mut t = PnTree::new(&fig.g, Backup::AllisFull);
    t.evaluate(PnTree::ROOT);
    t.set_proof_and_disproof_numbers(PnTree::ROOT);
    for name in expand {
        let gid = fig.id(name);
        let tn = t.nodes.iter().position(|n| n.g == gid).expect("expand parents before children");
        t.expand_node(tn);
        t.update_ancestors(tn);
    }
    let mut out = HashMap::new();
    for (&name, &gid) in &fig.names {
        if let Some(n) = t.nodes.iter().find(|n| n.g == gid) {
            out.insert(name, (n.proof, n.disproof));
        }
    }
    (out, t)
}

fn names_of(fig: &Fig, t: &PnTree, tree_nodes: &[usize]) -> Vec<&'static str> {
    tree_nodes
        .iter()
        .map(|&tn| {
            let gid = t.nodes[tn].g;
            *fig.names.iter().find(|(_, &v)| v == gid).expect("a named node").0
        })
        .collect()
}

/// [ALLIS] figures 2.1 and 2.2. Squares (OR): A, C and the leaves; circles (AND): B, D,
/// G, H, J ("internal and nodes (B, D, G, H and J ...)", "internal or nodes (A and C
/// ...)"). Frontier nodes: E, F, I, L, M, N, P. K is true, O is false.
fn allis_fig_2_1() -> Fig {
    let mut f = Fig::new();
    let e = f.q("E", Or);
    let ff = f.q("F", Or);
    let b = f.inner("B", And, vec![e, ff]);
    let k = f.leaf("K", Or, Proven);
    let l = f.q("L", Or);
    let gg = f.inner("G", And, vec![k, l]);
    let m = f.q("M", Or);
    let n = f.q("N", Or);
    let h = f.inner("H", And, vec![m, n]);
    let c = f.inner("C", Or, vec![gg, h]);
    let i = f.q("I", Or);
    let o = f.leaf("O", Or, Disproven);
    let p = f.q("P", Or);
    let j = f.inner("J", And, vec![o, p]);
    let d = f.inner("D", And, vec![i, j]);
    let a = f.inner("A", Or, vec![b, c, d]);
    f.g.root = a;
    f
}

/// [ALLIS] figure 2.3. A (OR) - B, C (AND); B - D, E (OR); D - J, K, L; E - M, N (AND);
/// M - O, P, Q; N - R, S; C - F, G, H, I. All leaves are frontier nodes.
fn allis_fig_2_3() -> Fig {
    let mut f = Fig::new();
    let j = f.q("J", And);
    let k = f.q("K", And);
    let l = f.q("L", And);
    let d = f.inner("D", Or, vec![j, k, l]);
    let o = f.q("O", Or);
    let p = f.q("P", Or);
    let q = f.q("Q", Or);
    let m = f.inner("M", And, vec![o, p, q]);
    let r = f.q("R", Or);
    let s = f.q("S", Or);
    let n = f.inner("N", And, vec![r, s]);
    let e = f.inner("E", Or, vec![m, n]);
    let b = f.inner("B", And, vec![d, e]);
    let ff = f.q("F", Or);
    let gg = f.q("G", Or);
    let h = f.q("H", Or);
    let i = f.q("I", Or);
    let c = f.inner("C", And, vec![ff, gg, h, i]);
    let a = f.inner("A", Or, vec![b, c]);
    f.g.root = a;
    f
}

/// [WINANDS] figure 1. a (OR) - b, c (AND); b - d, e (OR); d - h "?", i "win";
/// e - j "?", k "draw", l "?"; c - f "loss", g "?".
fn winands_fig_1() -> Fig {
    let mut f = Fig::new();
    let h = f.q("h", And);
    let i = f.leaf("i", And, Proven);
    let d = f.inner("d", Or, vec![h, i]);
    let j = f.q("j", And);
    let k = f.leaf("k", And, Disproven); // "Lost or drawn nodes are regarded as disproved"
    let l = f.q("l", And);
    let e = f.inner("e", Or, vec![j, k, l]);
    let b = f.inner("b", And, vec![d, e]);
    let ff = f.leaf("f", Or, Disproven);
    let gg = f.q("g", Or);
    let c = f.inner("c", And, vec![ff, gg]);
    let a = f.inner("a", Or, vec![b, c]);
    f.g.root = a;
    f
}

/// [SURVEY] figure 2. Root (OR) - X, Y (AND); X - x1 "?", x2 "Win"; Y - y1 "?", y2 "?",
/// y3 "Win". (The figure prints no names; these are mine.)
fn survey_fig_2() -> Fig {
    let mut f = Fig::new();
    let x1 = f.q("x1", Or);
    let x2 = f.leaf("x2", Or, Proven);
    let x = f.inner("X", And, vec![x1, x2]);
    let y1 = f.q("y1", Or);
    let y2 = f.q("y2", Or);
    let y3 = f.leaf("y3", Or, Proven);
    let y = f.inner("Y", And, vec![y1, y2, y3]);
    let r = f.inner("R", Or, vec![x, y]);
    f.g.root = r;
    f
}

/// [SURVEY] figure 4. A (OR) - B, C (AND); B - D, E (OR); E - I, J (AND); C - F, G, H
/// (OR). D, F, G, H, I, J are drawn "?".
fn survey_fig_4() -> Fig {
    let mut f = Fig::new();
    let d = f.q("D", Or);
    let i = f.q("I", And);
    let j = f.q("J", And);
    let e = f.inner("E", Or, vec![i, j]);
    let b = f.inner("B", And, vec![d, e]);
    let ff = f.q("F", Or);
    let gg = f.q("G", Or);
    let h = f.q("H", Or);
    let c = f.inner("C", And, vec![ff, gg, h]);
    let a = f.inner("A", Or, vec![b, c]);
    f.g.root = a;
    f
}

/// [SURVEY] figure 1 with the three "?" leaves G, H, J given the values `gv`, `hv`, `jv`.
/// A (OR) - B, C (AND); B - D "Win", E (OR); E - I "Win", J "?"; C - F "Loss", G "?", H "?".
fn survey_fig_1(gv: Value, hv: Value, jv: Value) -> Fig {
    let mut f = Fig::new();
    let d = f.leaf("D", Or, Proven);
    let i = f.leaf("I", And, Proven);
    let j = f.leaf("J", And, jv);
    let e = f.inner("E", Or, vec![i, j]);
    let b = f.inner("B", And, vec![d, e]);
    let ff = f.leaf("F", Or, Disproven);
    let gg = f.leaf("G", Or, gv);
    let h = f.leaf("H", Or, hv);
    let c = f.inner("C", And, vec![ff, gg, h]);
    let a = f.inner("A", Or, vec![b, c]);
    f.g.root = a;
    f
}

/// The small tree whose two expansion orders are derived by hand in the test
/// `hand_made_orders_derived_by_hand`: root (OR) - X (AND: win, loss), Y (AND: win, win).
/// Node indices: 0 Xw, 1 Xl, 2 X, 3 Yw1, 4 Yw2, 5 Y, 6 root.
fn tree_two_ands() -> Graph {
    let mut g = Graph::new();
    let xw = g.leaf(Or, Proven);
    let xl = g.leaf(Or, Disproven);
    let x = g.inner(And, vec![xw, xl]);
    let yw1 = g.leaf(Or, Proven);
    let yw2 = g.leaf(Or, Proven);
    let y = g.inner(And, vec![yw1, yw2]);
    let r = g.inner(Or, vec![x, y]);
    g.root = r;
    g
}

/// Hand-made trees with their exhaustive value known by inspection.
pub fn hand_made_trees() -> Vec<(&'static str, Graph)> {
    let mut out: Vec<(&'static str, Graph)> = Vec::new();

    // proven: a single terminal win.
    let mut g = Graph::new();
    g.root = g.leaf(Or, Proven);
    out.push(("proven: root is a win", g));

    // disproven: a single terminal loss.
    let mut g = Graph::new();
    g.root = g.leaf(Or, Disproven);
    out.push(("disproven: root is a loss", g));

    // proven: OR over (loss, win).
    let mut g = Graph::new();
    let a = g.leaf(And, Disproven);
    let b = g.leaf(And, Proven);
    g.root = g.inner(Or, vec![a, b]);
    out.push(("proven: or(loss, win)", g));

    // disproven: OR over (loss, loss).
    let mut g = Graph::new();
    let a = g.leaf(And, Disproven);
    let b = g.leaf(And, Disproven);
    g.root = g.inner(Or, vec![a, b]);
    out.push(("disproven: or(loss, loss)", g));

    // disproven: OR over and(win, loss), and(loss, win).
    let mut g = Graph::new();
    let a = g.leaf(Or, Proven);
    let b = g.leaf(Or, Disproven);
    let x = g.inner(And, vec![a, b]);
    let c = g.leaf(Or, Disproven);
    let d = g.leaf(Or, Proven);
    let y = g.inner(And, vec![c, d]);
    g.root = g.inner(Or, vec![x, y]);
    out.push(("disproven: or(and(win, loss), and(loss, win))", g));

    // proven, mixed: the first branch fails late, the second proves.
    out.push(("proven, mixed: or(and(win, loss), and(win, win))", tree_two_ands()));

    // proven: a chain of single children down to a win.
    let mut g = Graph::new();
    let mut n = g.leaf(And, Proven);
    let mut k = Or;
    for _ in 0..6 {
        n = g.inner(k, vec![n]);
        k = k.other();
    }
    g.root = n;
    out.push(("proven: a chain of only children", g));

    // disproven, mixed and deeper: or( and(or(loss, loss), win), and(win, or(win), loss) ).
    let mut g = Graph::new();
    let l1 = g.leaf(And, Disproven);
    let l2 = g.leaf(And, Disproven);
    let o1 = g.inner(Or, vec![l1, l2]);
    let w1 = g.leaf(Or, Proven);
    let a1 = g.inner(And, vec![o1, w1]);
    let w2 = g.leaf(Or, Proven);
    let w3 = g.leaf(And, Proven);
    let o2 = g.inner(Or, vec![w3]);
    let l3 = g.leaf(Or, Disproven);
    let a2 = g.inner(And, vec![w2, o2, l3]);
    g.root = g.inner(Or, vec![a1, a2]);
    out.push(("disproven, mixed and deeper", g));

    // proven, mixed, wide and narrow: or( and(w,w,w,w, or(l,l,l)), and(or(l,w), or(w)) ).
    let mut g = Graph::new();
    let mut kids = Vec::new();
    for _ in 0..4 {
        kids.push(g.leaf(Or, Proven));
    }
    let l1 = g.leaf(And, Disproven);
    let l2 = g.leaf(And, Disproven);
    let l3 = g.leaf(And, Disproven);
    kids.push(g.inner(Or, vec![l1, l2, l3]));
    let a1 = g.inner(And, kids);
    let l4 = g.leaf(And, Disproven);
    let w4 = g.leaf(And, Proven);
    let o1 = g.inner(Or, vec![l4, w4]);
    let w5 = g.leaf(And, Proven);
    let o2 = g.inner(Or, vec![w5]);
    let a2 = g.inner(And, vec![o1, o2]);
    g.root = g.inner(Or, vec![a1, a2]);
    out.push(("proven, mixed, wide and narrow", g));

    // The figures of the sources, as whole trees.
    out.push(("[ALLIS] figure 2.1 (not alternating)", allis_fig_2_1().g));
    out.push(("[ALLIS] figure 2.3", allis_fig_2_3().g));
    out.push(("[WINANDS] figure 1", winands_fig_1().g));
    out.push(("[SURVEY] figure 2", survey_fig_2().g));
    out.push(("[SURVEY] figure 4", survey_fig_4().g));
    out
}

// ---------------------------------------------------------------------------------------
// Adapters used to test the harness itself
// ---------------------------------------------------------------------------------------

/// The oracle behind the adapter trait.
pub struct OracleAsAdapter {
    pub eval: Eval,
}

impl DfpnUnderTest for OracleAsAdapter {
    fn name(&self) -> String {
        format!("oracle df-pn ({:?})", self.eval)
    }
    fn eval(&self) -> Eval {
        self.eval
    }
    fn claims_same_order_as_fig5(&self) -> bool {
        true
    }
    fn solve(&mut self, g: &Graph) -> Outcome {
        let r = dfpn_reference_with(g, &DfpnOptions { eval: self.eval, ..DfpnOptions::default() });
        Outcome { proof: r.proof, disproof: r.disproof, verdict: r.verdict, expansions: r.expansions }
    }
}

/// Deliberately wrong: a plain depth-first, left-to-right AND/OR solver with early exit.
/// Its verdicts are right; it does not select most-proving nodes.
struct LeftToRightDepthFirst {
    order: Vec<usize>,
}

impl LeftToRightDepthFirst {
    fn go(&mut self, g: &Graph, n: usize) -> bool {
        self.order.push(n);
        let node = &g.nodes[n];
        match node.value {
            Proven => true,
            Disproven => false,
            Unknown => {
                for &c in &node.children {
                    let v = self.go(g, c);
                    if node.kind == Or && v {
                        return true;
                    }
                    if node.kind == And && !v {
                        return false;
                    }
                }
                node.kind == And
            }
        }
    }
}

impl DfpnUnderTest for LeftToRightDepthFirst {
    fn name(&self) -> String {
        "left-to-right depth-first (wrong on purpose)".to_string()
    }
    fn eval(&self) -> Eval {
        Eval::Delayed
    }
    fn claims_same_order_as_fig5(&self) -> bool {
        false
    }
    fn solve(&mut self, g: &Graph) -> Outcome {
        self.order.clear();
        let v = self.go(g, g.root);
        Outcome {
            proof: if v { 0 } else { INF },
            disproof: if v { INF } else { 0 },
            verdict: if v { Proven } else { Disproven },
            expansions: self.order.clone(),
        }
    }
}

/// Deliberately wrong: the oracle with every verdict turned round.
struct WrongVerdict;

impl DfpnUnderTest for WrongVerdict {
    fn name(&self) -> String {
        "verdict turned round (wrong on purpose)".to_string()
    }
    fn eval(&self) -> Eval {
        Eval::Delayed
    }
    fn claims_same_order_as_fig5(&self) -> bool {
        true
    }
    fn solve(&mut self, g: &Graph) -> Outcome {
        let r = dfpn_reference(g);
        Outcome { proof: r.disproof, disproof: r.proof, verdict: if r.verdict == Proven { Disproven } else { Proven }, expansions: r.expansions }
    }
}

// ---------------------------------------------------------------------------------------
// THE CHECKS
// ---------------------------------------------------------------------------------------

const RANDOM_SEEDS: u64 = 3000;

fn checked_pn(eval: Eval, backup: Backup) -> PnOptions {
    PnOptions { eval, backup, max_expansions: usize::MAX, check_invariants: true }
}

fn checked_dfpn(eval: Eval) -> DfpnOptions {
    DfpnOptions { eval, check_invariants: true, ..DfpnOptions::default() }
}

fn verdict_of(b: bool) -> Value {
    if b {
        Proven
    } else {
        Disproven
    }
}

// ----- worked examples the sources print ------------------------------------------------

/// [ALLIS] figure 2.1: the proof number printed at every node; figure 2.2: the disproof
/// number printed at every node; text of 2.2.2: "Root A of the tree in figure 2.1 has
/// proof number 1", "Root A of the tree in figure 2.2 has disproof number 3", and the
/// frontier node found by following the proof numbers is L.
#[test]
fn allis_figures_2_1_and_2_2_numbers() {
    let fig = allis_fig_2_1();
    let (n, t) = figure_state(&fig, &["A", "B", "C", "D", "G", "H", "J"]);
    // Figure 2.1, proof numbers.
    let proof: &[(&str, Num)] = &[
        ("A", 1), ("B", 2), ("C", 1), ("D", INF), ("E", 1), ("F", 1), ("G", 1), ("H", 2),
        ("I", 1), ("J", INF), ("K", 0), ("L", 1), ("M", 1), ("N", 1), ("O", INF), ("P", 1),
    ];
    for &(name, p) in proof {
        assert_eq!(n[name].0, p, "figure 2.1: proof number of {name}");
    }
    // Figure 2.2, disproof numbers.
    let disproof: &[(&str, Num)] = &[
        ("A", 3), ("B", 1), ("C", 2), ("D", 0), ("E", 1), ("F", 1), ("G", 1), ("H", 1),
        ("I", 1), ("J", 0), ("K", INF), ("L", 1), ("M", 1), ("N", 1), ("O", 0), ("P", 1),
    ];
    for &(name, d) in disproof {
        assert_eq!(n[name].1, d, "figure 2.2: disproof number of {name}");
    }
    // "only a proof of node L is needed, which is the frontier node we have been looking for"
    let mpn = t.select_most_proving(PnTree::ROOT);
    assert_eq!(names_of(&fig, &t, &[mpn]), vec!["L"]);
    t.check_invariants(&exhaustive_all(&fig.g)).unwrap();
}

/// [ALLIS] figure 2.3: "proof number and disproof number (in that order)" at every node;
/// "both R and S are most-proving nodes"; "R is selected to be developed".
#[test]
fn allis_figure_2_3_numbers_and_most_proving_node() {
    let fig = allis_fig_2_3();
    let (n, t) = figure_state(&fig, &["A", "B", "C", "D", "E", "M", "N"]);
    let want: &[(&str, (Num, Num))] = &[
        ("A", (3, 3)), ("B", (3, 2)), ("C", (4, 1)), ("D", (1, 3)), ("E", (2, 2)),
        ("M", (3, 1)), ("N", (2, 1)),
        ("F", (1, 1)), ("G", (1, 1)), ("H", (1, 1)), ("I", (1, 1)), ("J", (1, 1)), ("K", (1, 1)),
        ("L", (1, 1)), ("O", (1, 1)), ("P", (1, 1)), ("Q", (1, 1)), ("R", (1, 1)), ("S", (1, 1)),
    ];
    for &(name, pd) in want {
        assert_eq!(n[name], pd, "figure 2.3: numbers of {name}");
    }
    let set = t.most_proving_set();
    assert_eq!(names_of(&fig, &t, &set), vec!["R", "S"]);
    let mpn = t.select_most_proving(PnTree::ROOT);
    assert_eq!(names_of(&fig, &t, &[mpn]), vec!["R"]);
}

/// [WINANDS] figure 1: "The numbers to the right of a node denote the proof number
/// (upper) and disproof number (lower)"; "The selection of the most-proving node (j) in
/// Figure 1 is given by the bold path."
#[test]
fn winands_figure_1_numbers_and_most_proving_node() {
    let fig = winands_fig_1();
    let (n, t) = figure_state(&fig, &["a", "b", "c", "d", "e"]);
    let want: &[(&str, (Num, Num))] = &[
        ("a", (1, 2)), ("b", (1, 2)), ("c", (INF, 0)), ("d", (0, INF)), ("e", (1, 2)),
        ("f", (INF, 0)), ("g", (1, 1)), ("h", (1, 1)), ("i", (0, INF)), ("j", (1, 1)),
        ("k", (INF, 0)), ("l", (1, 1)),
    ];
    for &(name, pd) in want {
        assert_eq!(n[name], pd, "[WINANDS] figure 1: numbers of {name}");
    }
    let mpn = t.select_most_proving(PnTree::ROOT);
    assert_eq!(names_of(&fig, &t, &[mpn]), vec!["j"]);
}

/// [SURVEY] figure 1 and the text of section 2: "E is a win because I is a win. C is a
/// loss because F is a loss. Because D and E are wins, B is a win, which leads A to be a
/// win", whatever the three leaves drawn "?" (G, H, J) turn out to be.
#[test]
fn survey_figure_1_values() {
    for gv in [Proven, Disproven] {
        for hv in [Proven, Disproven] {
            for jv in [Proven, Disproven] {
                let fig = survey_fig_1(gv, hv, jv);
                let truth = exhaustive_all(&fig.g);
                assert!(truth[fig.id("E")], "E is a win");
                assert!(!truth[fig.id("C")], "C is a loss");
                assert!(truth[fig.id("B")], "B is a win");
                assert!(truth[fig.id("A")], "A is a win");
                assert_eq!(pn_search_reference(&fig.g).verdict, Proven);
                assert_eq!(dfpn_reference(&fig.g).verdict, Proven);
            }
        }
    }
}

/// [SURVEY] figure 2 ("pn shown above dn"): root 1/2, the two AND nodes 1/1 and 2/1, the
/// "?" leaves 1/1, the "Win" leaves 0/inf; "The only MPN in this example is the leftmost
/// leaf."
#[test]
fn survey_figure_2_numbers_and_only_mpn() {
    let fig = survey_fig_2();
    let (n, t) = figure_state(&fig, &["R", "X", "Y"]);
    let want: &[(&str, (Num, Num))] = &[
        ("R", (1, 2)), ("X", (1, 1)), ("Y", (2, 1)),
        ("x1", (1, 1)), ("x2", (0, INF)), ("y1", (1, 1)), ("y2", (1, 1)), ("y3", (0, INF)),
    ];
    for &(name, pd) in want {
        assert_eq!(n[name], pd, "[SURVEY] figure 2: numbers of {name}");
    }
    let set = t.most_proving_set();
    assert_eq!(names_of(&fig, &t, &set), vec!["x1"]);
}

/// [SURVEY] figure 4: the numbers at every node (A 2/2, B 2/1, C 3/1, D 1/1, E 1/2, the
/// others 1/1), "Like PNS, df-pn selects the MPN D via path A -> B -> D", and the
/// thresholds printed beside the figure: pt(A)=INF, dt(A)=INF, pt(B)=4, dt(B)=INF-1,
/// pt(D)=3, dt(D)=3.
#[test]
fn survey_figure_4_numbers_and_thresholds() {
    let fig = survey_fig_4();
    let (n, t) = figure_state(&fig, &["A", "B", "C", "E"]);
    let want: &[(&str, (Num, Num))] = &[
        ("A", (2, 2)), ("B", (2, 1)), ("C", (3, 1)), ("D", (1, 1)), ("E", (1, 2)),
        ("F", (1, 1)), ("G", (1, 1)), ("H", (1, 1)), ("I", (1, 1)), ("J", (1, 1)),
    ];
    for &(name, pd) in want {
        assert_eq!(n[name], pd, "[SURVEY] figure 4: numbers of {name}");
    }
    let mpn = t.select_most_proving(PnTree::ROOT);
    assert_eq!(names_of(&fig, &t, &[mpn]), vec!["D"]);
    assert_eq!(names_of(&fig, &t, &t.most_proving_set()), vec!["D"]);

    // df-pn standing in the middle of the search of the figure: the table holds the
    // inner nodes the figure shows expanded, with the figure's numbers; the leaves
    // drawn "?" are absent (1 and 1).
    let preload = vec![
        (fig.id("A"), 2, 2),
        (fig.id("B"), 2, 1),
        (fig.id("C"), 3, 1),
        (fig.id("E"), 1, 2),
    ];
    let r = dfpn_reference_with(&fig.g, &DfpnOptions { preload, ..DfpnOptions::default() });
    assert_eq!(r.mid_trace[0], MidCall { node: fig.id("A"), pt: INF, dt: INF }, "pt(A)=INF, dt(A)=INF");
    assert_eq!(r.mid_trace[1], MidCall { node: fig.id("B"), pt: 4, dt: INF - 1 }, "pt(B)=4, dt(B)=INF-1");
    assert_eq!(r.mid_trace[2], MidCall { node: fig.id("D"), pt: 3, dt: 3 }, "pt(D)=3, dt(D)=3");
    // "df-pn selects the MPN D": D is the first node developed.
    assert_eq!(r.expansions[0], fig.id("D"));
}

/// The two-case threshold formulas of [SURVEY] section 4 / [WINANDS] (3) to (6),
/// recomputed at every call of MID from the table as it stood, against what the negamax
/// lines F5:27-28 produced; and the first example of section 4: "if the proof numbers of
/// the children of an OR node are {15, 6, 5, 2, 8}, then the fourth child remains a MPN
/// until its proof number exceeds 5".
#[test]
fn survey_section_4_threshold_example() {
    // An OR root with five AND children; the table gives them proof numbers
    // 15, 6, 5, 2, 8 (disproof numbers 1).
    let mut g = Graph::new();
    let mut kids = Vec::new();
    for _ in 0..5 {
        kids.push(g.question_mark(And));
    }
    let root = g.inner(Or, kids.clone());
    g.root = root;
    let pns = [15, 6, 5, 2, 8];
    let preload: Vec<(usize, Num, Num)> = kids.iter().zip(pns.iter()).map(|(&k, &p)| (k, p, 1)).collect();
    let r = dfpn_reference_with(&g, &DfpnOptions { preload, ..DfpnOptions::default() });
    assert_eq!(r.mid_trace[0], MidCall { node: root, pt: INF, dt: INF });
    // The fourth child is examined with pt = min(pt(p), pn2 + 1) = 5 + 1: it is left
    // when its proof number reaches 6, that is, exceeds 5.
    // dt = dt(p) - dn(p) + dn(c1) = INF - 5 + 1.
    assert_eq!(r.mid_trace[1], MidCall { node: kids[3], pt: 6, dt: INF - 5 + 1 });
}

// ----- small hand-made trees ------------------------------------------------------------

#[test]
fn hand_made_trees_verdicts() {
    let mut proven = 0;
    let mut disproven = 0;
    for (label, g) in hand_made_trees() {
        let want = verdict_of(exhaustive_value(&g, g.root));
        if label.starts_with("proven") {
            assert_eq!(want, Proven, "{label}");
        }
        if label.starts_with("disproven") {
            assert_eq!(want, Disproven, "{label}");
        }
        for eval in [Eval::Immediate, Eval::Delayed] {
            for backup in [Backup::Fig3Enhanced, Backup::AllisFull] {
                let r = pn_search_with(&g, checked_pn(eval, backup));
                assert_eq!(r.verdict, want, "{label}: PN-search {eval:?} {backup:?}");
                assert_eq!((r.proof, r.disproof), if want == Proven { (0, INF) } else { (INF, 0) }, "{label}");
                check_always_selects_mpn(&g, &r.expansions, eval).unwrap_or_else(|e| panic!("{label}: {e}"));
            }
            let r = dfpn_reference_with(&g, &checked_dfpn(eval));
            assert_eq!(r.verdict, want, "{label}: df-pn {eval:?}");
            assert_eq!((r.proof, r.disproof), if want == Proven { (0, INF) } else { (INF, 0) }, "{label}");
            let end = check_always_selects_mpn(&g, &r.expansions, eval).unwrap_or_else(|e| panic!("{label}: df-pn {eval:?}: {e}"));
            assert_eq!(end, (r.proof, r.disproof), "{label}: df-pn {eval:?}");
        }
        if want == Proven {
            proven += 1;
        } else {
            disproven += 1;
        }
    }
    assert!(proven >= 4 && disproven >= 4, "both verdicts are covered: {proven} proven, {disproven} disproven");
}

/// The expansion orders of both algorithms on `tree_two_ands`, worked out BY HAND from
/// the pseudo-code (not copied from a run).
///
/// Nodes: 0 Xw, 1 Xl, 2 X = and(Xw, Xl), 3 Yw1, 4 Yw2, 5 Y = and(Yw1, Yw2), 6 root = or(X, Y).
///
/// Best-first, figure 3 (immediate evaluation):
///   root is unknown, 1/1. Select root; expand: X 1/1, Y 1/1; root = min(1,1)/1+1 = 1/2.
///   Select from root: first smallest proof is X. Expand X: Xw 0/inf, then Xl inf/0 and
///   the early exit; X = 0+inf / min(inf,0) = inf/0. Back-up: root = min(inf,1)/0+1 = 1/1.
///   Select from root: Y. Expand Y: Yw1 0/inf, Yw2 0/inf; Y = 0/inf; root = 0/inf. Proven.
///   Order: root, X, Y = [6, 2, 5].
///
/// Depth-first, figure 5 (delayed evaluation; phi/delta of an absent node 1/1):
///   MID(root; inf, inf): develops root. DeltaMin = 1, PhiSum = 2. SelectChild: X
///     (delta_c = 1, phi_c = 1, delta_2 = 1). X.phi = inf + 1 - 2 = inf - 1,
///     X.delta = min(inf, 1 + 1) = 2.
///   MID(X; inf-1, 2): develops X. DeltaMin = 1, PhiSum = 2; 2 > 2 fails, no loop.
///     Store X: phi = 1 (its dn), delta = 2 (its pn).
///   root: DeltaMin = min(2, 1) = 1, PhiSum = 1 + 1 = 2. SelectChild: Y (delta_c = 1,
///     phi_c = 1, delta_2 = 2). Y.phi = inf + 1 - 2 = inf - 1, Y.delta = min(inf, 3) = 3.
///   MID(Y; inf-1, 3): develops Y. DeltaMin = 1, PhiSum = 2; loop. SelectChild: Yw1
///     (delta_2 = 1). Yw1.phi = 3 + 1 - 2 = 2, Yw1.delta = min(inf-1, 2) = 2.
///   MID(Yw1; 2, 2): develops Yw1, terminal, proven: phi = 0, delta = inf.
///   Y: DeltaMin = min(inf, 1) = 1, PhiSum = 0 + 1 = 1; loop. SelectChild: Yw2
///     (delta_c = 1, delta_2 = inf). Yw2.phi = 3 + 1 - 1 = 3, Yw2.delta = min(inf-1, inf) = inf-1.
///   MID(Yw2; 3, inf-1): develops Yw2, proven.
///   Y: DeltaMin = inf: stop. Store Y: phi = inf (dn), delta = 0 (pn).
///   root: DeltaMin = 0: stop. root phi = 0, delta = inf. Proven.
///   Order: root, X, Y, Yw1, Yw2 = [6, 2, 5, 3, 4].
///   MID calls in two-case form (pt, dt): root (inf, inf); X is an AND node, so
///   pt = delta = 2, dt = phi = inf-1; Y: pt 3, dt inf-1; Yw1 (OR): pt 2, dt 2;
///   Yw2 (OR): pt 3, dt inf-1.
#[test]
fn hand_made_orders_derived_by_hand() {
    let g = tree_two_ands();
    let pn = pn_search_with(&g, checked_pn(Eval::Immediate, Backup::Fig3Enhanced));
    assert_eq!(pn.verdict, Proven);
    assert_eq!(pn.expansions, vec![6, 2, 5]);
    let df = dfpn_reference_with(&g, &checked_dfpn(Eval::Delayed));
    assert_eq!(df.verdict, Proven);
    assert_eq!(df.expansions, vec![6, 2, 5, 3, 4]);
    assert_eq!(
        df.mid_trace,
        vec![
            MidCall { node: 6, pt: INF, dt: INF },
            MidCall { node: 2, pt: 2, dt: INF - 1 },
            MidCall { node: 5, pt: 3, dt: INF - 1 },
            MidCall { node: 3, pt: 2, dt: 2 },
            MidCall { node: 4, pt: 3, dt: INF - 1 },
        ]
    );
}

/// A terminal root: figure 3 never enters its loop (F3:7); figure 5 returns at F5:18.
#[test]
fn terminal_root() {
    for v in [Proven, Disproven] {
        let mut g = Graph::new();
        g.root = g.leaf(Or, v);
        let pn = pn_search_reference(&g);
        assert_eq!(pn.verdict, v);
        assert!(pn.expansions.is_empty());
        let df = dfpn_reference(&g);
        assert_eq!(df.verdict, v);
        assert_eq!(df.expansions, vec![g.root]);
        assert_eq!(df.mid_trace.len(), 1);
    }
}

/// ResourcesAvailable() (A2.1:5, A2.1:12): a search cut short reports unknown, with
/// root numbers that are neither 0.
#[test]
fn resource_limit_gives_unknown() {
    let fig = allis_fig_2_3();
    let r = pn_search_with(&fig.g, PnOptions { max_expansions: 3, check_invariants: true, ..PnOptions::default() });
    assert_eq!(r.verdict, Unknown);
    assert_eq!(r.expansions.len(), 3);
    assert!(r.proof != 0 && r.disproof != 0);
    let d = dfpn_reference_with(&fig.g, &DfpnOptions { max_mid_calls: 3, ..DfpnOptions::default() });
    assert_eq!(d.verdict, Unknown);
}

// ----- random trees ---------------------------------------------------------------------

struct RandomTally {
    graphs: u64,
    proven: u64,
    disproven: u64,
    nodes: u64,
    pn_expansions: u64,
    dfpn_developments: u64,
    dfpn_mid_calls: u64,
}

fn run_random_trees(alternate: bool) -> RandomTally {
    let mut t = RandomTally { graphs: 0, proven: 0, disproven: 0, nodes: 0, pn_expansions: 0, dfpn_developments: 0, dfpn_mid_calls: 0 };
    for seed in 0..RANDOM_SEEDS {
        let g = random_tree(seed, params_for(seed, alternate));
        assert!(g.tree_parents().is_some());
        assert_eq!(g.alternates() || !alternate, true);
        let want = verdict_of(exhaustive_value(&g, g.root));
        let solved = if want == Proven { (0, INF) } else { (INF, 0) };

        // Best-first PN-search, as published (figure 3), with the invariants checked
        // after every back-up.
        let pn = pn_search_with(&g, checked_pn(Eval::Immediate, Backup::Fig3Enhanced));
        // Depth-first, as published (figure 5), with the invariants checked at every MID.
        let df = dfpn_reference_with(&g, &checked_dfpn(Eval::Delayed));

        // (i) both algorithms give the same verdict.
        assert_eq!(pn.verdict, df.verdict, "seed {seed}: (i)");
        // (ii) the verdict equals the exhaustive evaluation.
        assert_eq!(pn.verdict, want, "seed {seed}: (ii) PN-search");
        assert_eq!(df.verdict, want, "seed {seed}: (ii) df-pn");
        // Invariant: proof number 0 exactly when proven (and the dual).
        assert_eq!((pn.proof, pn.disproof), solved, "seed {seed}");
        assert_eq!((df.proof, df.disproof), solved, "seed {seed}");

        // (iii) THE PUBLISHED CLAIM: df-pn "always selects a MPN". Every node df-pn
        // develops is a most-proving node of the tree developed so far.
        let end = check_always_selects_mpn(&g, &df.expansions, Eval::Delayed)
            .unwrap_or_else(|e| panic!("seed {seed}: (iii) df-pn as published: {e}"));
        assert_eq!(end, solved, "seed {seed}: the developments of df-pn solve the root");

        // The same check passes for best-first PN-search itself (it selects a MPN by
        // construction; this checks the checker), and its developments solve the root.
        let end = check_always_selects_mpn(&g, &pn.expansions, Eval::Immediate)
            .unwrap_or_else(|e| panic!("seed {seed}: PN-search: {e}"));
        assert_eq!(end, solved, "seed {seed}");

        // D4/D5: [ALLIS] tables 2.4/2.5 and [SURVEY] figure 3 expand the same nodes in
        // the same order.
        let allis = pn_search_with(&g, checked_pn(Eval::Immediate, Backup::AllisFull));
        assert_eq!(allis.expansions, pn.expansions, "seed {seed}: figure 3 against tables 2.1-2.5");
        assert_eq!(allis.verdict, want);

        // The variants of D3: delayed PN-search ([ALLIS] 2.2.1) and immediate df-pn
        // (in no source): verdicts, and the same claim under their own evaluation.
        for backup in [Backup::Fig3Enhanced, Backup::AllisFull] {
            let pd = pn_search_with(&g, checked_pn(Eval::Delayed, backup));
            assert_eq!(pd.verdict, want, "seed {seed}: delayed PN-search");
            let end = check_always_selects_mpn(&g, &pd.expansions, Eval::Delayed)
                .unwrap_or_else(|e| panic!("seed {seed}: delayed PN-search: {e}"));
            assert_eq!(end, solved);
        }
        let di = dfpn_reference_with(&g, &checked_dfpn(Eval::Immediate));
        assert_eq!(di.verdict, want, "seed {seed}: immediate df-pn");
        let end = check_always_selects_mpn(&g, &di.expansions, Eval::Immediate)
            .unwrap_or_else(|e| panic!("seed {seed}: immediate df-pn: {e}"));
        assert_eq!(end, solved, "seed {seed}");

        t.graphs += 1;
        if want == Proven {
            t.proven += 1;
        } else {
            t.disproven += 1;
        }
        t.nodes += g.nodes.len() as u64;
        t.pn_expansions += pn.expansions.len() as u64;
        t.dfpn_developments += df.expansions.len() as u64;
        t.dfpn_mid_calls += df.mid_trace.len() as u64;
    }
    t
}

/// Checks (i), (ii), (iii) and the invariants on random alternating trees (the domain of
/// figure 5 as printed).
#[test]
fn random_alternating_trees() {
    let t = run_random_trees(true);
    println!(
        "OBS random_alternating_trees: trees={} proven={} disproven={} nodes={} pn_expansions={} dfpn_developments={} dfpn_mid_calls={}",
        t.graphs, t.proven, t.disproven, t.nodes, t.pn_expansions, t.dfpn_developments, t.dfpn_mid_calls
    );
    assert_eq!(t.graphs, RANDOM_SEEDS);
    assert!(t.proven > RANDOM_SEEDS / 10 && t.disproven > RANDOM_SEEDS / 10, "both verdicts occur often");
}

/// The same on trees whose kinds do not alternate (the generalisation D8).
#[test]
fn random_non_alternating_trees() {
    let t = run_random_trees(false);
    println!(
        "OBS random_non_alternating_trees: trees={} proven={} disproven={} nodes={} pn_expansions={} dfpn_developments={} dfpn_mid_calls={}",
        t.graphs, t.proven, t.disproven, t.nodes, t.pn_expansions, t.dfpn_developments, t.dfpn_mid_calls
    );
    assert_eq!(t.graphs, RANDOM_SEEDS);
    assert!(t.proven > RANDOM_SEEDS / 10 && t.disproven > RANDOM_SEEDS / 10, "both verdicts occur often");
}

/// Graphs with transpositions: verdicts only ((i) and (ii)). [SURVEY] 6.3: "Given
/// unlimited memory, df-pn is proven to be a complete algorithm on finite DAG". PN-search
/// treats the graph as the tree it unfolds to. The claim (iii) is NOT tested here.
#[test]
fn random_dags_verdicts_only() {
    let mut dags = 0u64;
    let mut proven = 0u64;
    for seed in 0..RANDOM_SEEDS {
        let g = random_dag(seed, params_for(seed, true));
        if g.tree_parents().is_some() {
            continue; // no transposition and nothing unreachable: it is a tree
        }
        let want = verdict_of(exhaustive_value(&g, g.root));
        let pn = pn_search_with(&g, checked_pn(Eval::Immediate, Backup::Fig3Enhanced));
        assert_eq!(pn.verdict, want, "seed {seed}: PN-search on the unfolded DAG");
        for eval in [Eval::Delayed, Eval::Immediate] {
            let df = dfpn_reference_with(&g, &checked_dfpn(eval));
            assert_eq!(df.verdict, want, "seed {seed}: df-pn {eval:?} on a DAG");
            assert_eq!(df.verdict, pn.verdict, "seed {seed}");
        }
        dags += 1;
        if want == Proven {
            proven += 1;
        }
    }
    println!("OBS random_dags_verdicts_only: dags={dags} proven={proven} disproven={}", dags - proven);
    assert!(dags > RANDOM_SEEDS / 2, "most generated graphs have transpositions: {dags}");
    assert!(proven > dags / 10 && dags - proven > dags / 10);
}

/// The generator is deterministic, and a DAG it makes really shares nodes.
#[test]
fn generator_is_deterministic() {
    for seed in [0u64, 1, 17, 123_456] {
        let a = random_tree(seed, params_for(seed, true));
        let b = random_tree(seed, params_for(seed, true));
        assert_eq!(a.nodes.len(), b.nodes.len());
        for (x, y) in a.nodes.iter().zip(b.nodes.iter()) {
            assert_eq!((x.kind, x.value, &x.children), (y.kind, y.value, &y.children));
        }
        assert!(a.alternates());
        assert_eq!(a.nodes[a.root].kind, Or);
    }
    let mut shared = 0;
    for seed in 0..200u64 {
        let g = random_dag(seed, params_for(seed, true));
        let mut indeg = vec![0u32; g.nodes.len()];
        for n in &g.nodes {
            for &c in &n.children {
                indeg[c] += 1;
            }
        }
        if indeg.iter().any(|&d| d > 1) {
            shared += 1;
        }
    }
    assert!(shared > 50, "DAGs with a node of two parents: {shared} of 200");
}

// ----- the claim is no stronger than "a most-proving node" ---------------------------------

/// OBSERVATION, not a published claim: how often df-pn (figure 5) develops nodes in
/// exactly the order of best-first PN-search with the same (delayed) evaluation and
/// leftmost tie-breaking. The sources claim only that each node is A most-proving node;
/// the test asserts that the orders are NOT always equal, so that nobody leans on
/// equality, and that a tree is found where they differ while the claim still holds.
#[test]
fn obs_order_equality_is_not_claimed() {
    let mut same = 0u64;
    let mut different = 0u64;
    let mut smallest: Option<(usize, u64)> = None;
    for seed in 0..RANDOM_SEEDS {
        let g = random_tree(seed, params_for(seed, true));
        let pn = pn_search_with(&g, PnOptions { eval: Eval::Delayed, ..PnOptions::default() });
        let df = dfpn_reference(&g);
        if pn.expansions == df.expansions {
            same += 1;
        } else {
            different += 1;
            check_always_selects_mpn(&g, &df.expansions, Eval::Delayed).unwrap();
            check_always_selects_mpn(&g, &pn.expansions, Eval::Delayed).unwrap();
            if smallest.map_or(true, |(n, _)| g.nodes.len() < n) {
                smallest = Some((g.nodes.len(), seed));
            }
        }
    }
    // One tree where the orders differ, worked out by hand: `tree_two_ands`,
    // root = or(X, Y), X = and(Xw, Xl), Y = and(Yw1, Yw2); nodes 0 Xw, 1 Xl, 2 X, 3 Yw1,
    // 4 Yw2, 5 Y, 6 root. Delayed evaluation in both.
    // After root, X, Y are developed: X is 2/1 and Y is 2/1 (two unknown children each).
    //  * Best-first, leftmost tie: X and Y tie on the proof number 2, so X is entered and
    //    Xw developed (proven: X becomes 1/1), then Xl (disproven: X inf/0), then Yw1, Yw2.
    //  * df-pn entered Y with pt(Y) = pn(X) + 1 = 3 and stays in Y while pn(Y) < 3: it
    //    develops Yw1, then Yw2, and the root is proven without X's children.
    // Both Xw and Yw1 were most-proving nodes at that moment.
    let g = tree_two_ands();
    let pn = pn_search_with(&g, PnOptions { eval: Eval::Delayed, ..PnOptions::default() });
    let df = dfpn_reference(&g);
    assert_eq!(pn.expansions, vec![6, 2, 5, 0, 1, 3, 4]);
    assert_eq!(df.expansions, vec![6, 2, 5, 3, 4]);
    check_always_selects_mpn(&g, &pn.expansions, Eval::Delayed).unwrap();
    check_always_selects_mpn(&g, &df.expansions, Eval::Delayed).unwrap();
    println!(
        "OBS obs_order_equality_is_not_claimed: trees={} same_order={} different_order={} smallest_differing_tree={:?} (nodes, seed)",
        same + different, same, different, smallest
    );
    assert!(same > 0, "the orders coincide on some trees");
    assert!(different > 0, "the orders differ on some trees: equality of order is not the claim");
}

/// The check of the claim rejects orders that do not select most-proving nodes.
#[test]
fn mpn_check_rejects_wrong_orders() {
    // [ALLIS] figure 2.3 after A, B, C, D, E, M, N: the most-proving nodes are R and S.
    let fig = allis_fig_2_3();
    let pre: Vec<usize> = ["A", "B", "E"].iter().map(|n| fig.id(n)).collect();
    // Under immediate evaluation A, then B (B 1/1 and C 1/1 tie on the proof number) are
    // each a most-proving node at their turn. After B is expanded (D 1/1, E 1/1) B is an
    // AND node with numbers 2/1 and C is still 1/1: the most-proving node is now C, so
    // E is rejected.
    assert!(check_always_selects_mpn(&fig.g, &pre[..2], Eval::Immediate).is_ok());
    assert!(check_always_selects_mpn(&fig.g, &pre, Eval::Immediate).is_err());
    // The oracle's own order passes; the same order with two entries swapped does not.
    let g = tree_two_ands();
    let df = dfpn_reference(&g);
    assert!(check_always_selects_mpn(&g, &df.expansions, Eval::Delayed).is_ok());
    let mut bad = df.expansions.clone();
    bad.swap(0, 1);
    assert!(check_always_selects_mpn(&g, &bad, Eval::Delayed).is_err(), "a child before its parent");
    // Developing Y's children before X was ever looked at: after root, X 1/1 and Y 1/1
    // tie, so Y first is allowed (a tie); but then Yw1 is NOT allowed: Y = and(1/1, 1/1)
    // has pn 2, X has pn 1, so the most-proving node is X.
    assert!(check_always_selects_mpn(&g, &[6, 5], Eval::Delayed).is_ok(), "a tie may be broken either way");
    assert!(check_always_selects_mpn(&g, &[6, 5, 3], Eval::Delayed).is_err());
    // A node developed twice, and a development after the root is solved.
    assert!(check_always_selects_mpn(&g, &[6, 6], Eval::Delayed).is_err());
    let mut after = df.expansions.clone();
    after.push(0);
    assert!(check_always_selects_mpn(&g, &after, Eval::Delayed).is_err());
    // Not a tree.
    let mut dag = Graph::new();
    let w = dag.leaf(Or, Proven);
    let a = dag.inner(And, vec![w]);
    let b = dag.inner(And, vec![w]);
    dag.root = dag.inner(Or, vec![a, b]);
    assert!(check_always_selects_mpn(&dag, &[], Eval::Delayed).is_err());
}

// ----- the harness for another implementation ---------------------------------------------

/// The harness accepts the oracle (both evaluations).
#[test]
fn harness_accepts_the_oracle() {
    for eval in [Eval::Delayed, Eval::Immediate] {
        let mut a = OracleAsAdapter { eval };
        let rep = check_dfpn_under_test(&mut a, 0..500).unwrap();
        println!(
            "OBS harness_accepts_the_oracle {:?}: trees={} dags={} proven={} disproven={} developments={} same_order_as_oracle={}",
            eval, rep.trees, rep.dags, rep.proven, rep.disproven, rep.developments, rep.same_order_as_oracle
        );
        assert_eq!(rep.same_order_as_oracle, rep.trees);
        assert!(rep.trees >= 1000 && rep.dags >= 250);
    }
}

/// The harness rejects a search with right verdicts that does not select most-proving
/// nodes, at check (iii); and a search with wrong verdicts, at check (ii).
#[test]
fn harness_rejects_wrong_searches() {
    let mut a = LeftToRightDepthFirst { order: Vec::new() };
    let e = check_dfpn_under_test(&mut a, 0..500).unwrap_err();
    assert!(e.contains("(iii)"), "rejected for the claim, got: {e}");
    let mut b = WrongVerdict;
    let e = check_dfpn_under_test(&mut b, 0..500).unwrap_err();
    assert!(e.contains("(ii)"), "rejected for the verdict, got: {e}");
}
