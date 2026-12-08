//! INDEPENDENT REFERENCE for minimax search with alpha-beta, written as a test oracle.
//!
//! This file uses nothing but the standard library. It was written from the published
//! sources only, without looking at any other implementation in this repository. It works
//! on abstract game trees and graphs; there is no game in it.
//!
//! Run alone:
//!   cd rust/engine && cargo test --offline --release -p cs_tactics --test ab_reference
//!
//! ======================================================================================
//! 0. SOURCES ACTUALLY READ
//! ======================================================================================
//!
//! [KM]      D. E. Knuth and R. W. Moore, "An Analysis of Alpha-Beta Pruning", Artificial
//!           Intelligence 6 (1975) 293-326. THE PRIMARY. Read: sections 1 to 6 (pages 293
//!           to 309) and the start of section 7. Procedures F, F1, F2, the minimax pair
//!           F2/G2, conditions (6), (7), (9), (10), figures 1 to 5, Theorem 1, Corollaries
//!           1 and 3, Theorem 2 (statement).
//!           https://kodu.ut.ee/~ahto/eio/2011.07.11/ab.pdf
//!           (a scan; pages 296, 297, 299, 300 and 307, which hold the procedures and
//!           figures 1 to 4, were read as page images; the rest through the scan's text
//!           layer, which is garbled in places).
//! [MARS]    T. A. Marsland, "A Review of Game-Tree Pruning", ICCA Journal 9(1), 3-19,
//!           March 1986. Read: sections 2.1, 2.2, 2.5, 3.4, 3.5; figure 1 (fail-soft
//!           alpha-beta), table 1 (a table entry), figure 7 (alpha-beta with a
//!           transposition table).
//!           https://web.archive.org/web/2id_/https://webdocs.cs.ualberta.ca/~tony/OldPapers/icca.Mar1986.pp3-18.pdf
//! [KORF]    R. E. Korf, "Depth-First Iterative-Deepening: An Optimal Admissible Tree
//!           Search", Artificial Intelligence 27 (1985) 97-109. Read: sections 4 and 7.
//!           https://www.cse.sc.edu/~mgv/csce580f09/gradPres/korf_IDAStar_1985.pdf
//! [SHANNON] C. E. Shannon, "Programming a Computer for Playing Chess", Philosophical
//!           Magazine 41 (1950). Read: section 4 only, for "quiescent" positions.
//!           https://vision.unipv.it/IA1/ProgrammingaComputerforPlayingChess.pdf
//! [CPW-N]   https://www.chessprogramming.org/Negamax
//! [CPW-AB]  https://www.chessprogramming.org/Alpha-Beta
//! [CPW-FS]  https://www.chessprogramming.org/Fail-Soft
//! [CPW-FH]  https://www.chessprogramming.org/Fail-Hard
//! [CPW-Q]   https://www.chessprogramming.org/Quiescence_Search
//! [CPW-TT]  https://www.chessprogramming.org/Transposition_Table
//! [CPW-ID]  https://www.chessprogramming.org/Iterative_Deepening
//!           and the three short pages Exact_Score, Lower_Bound, Upper_Bound there.
//! [WIKI-N]  https://en.wikipedia.org/wiki/Negamax (the pseudo-code "Negamax with alpha
//!           beta pruning and transposition tables", which the page credits to D. M.
//!           Breuker's thesis "Memory versus Search in Games", 1998).
//! [WIKI-AB] https://en.wikipedia.org/wiki/Alpha-beta_pruning (only its paragraph on
//!           fail-soft and fail-hard).
//!
//! NOT READ (said plainly):
//!   * J. P. Fishburn, "Another optimization of alpha-beta search", SIGART Bulletin 84
//!     (1983), the paper that introduced fail-soft: not reached (the copy the wiki links
//!     to did not download). Fail-soft is therefore taken from [MARS] figure 1, which
//!     says its max(alpha, score) "represents Fishburn's 'fail-soft' condition", and from
//!     [CPW-AB]; Fishburn's own statement of what a fail-soft value means was not read.
//!   * D. M. Breuker's thesis: not read. Its pseudo-code is known here only as [WIKI-N]
//!     prints it.
//!   * Slate and Atkin, "CHESS 4.5" (1977), and Marsland and Campbell (1982): not read.
//!   * No primary source with pseudo-code for quiescence search or for the standing value
//!     ("stand pat") was reached (the wiki lists Harris 1975, Beal 1990 and others; none
//!     was read). The only pseudo-code used is [CPW-Q]; [SHANNON], [MARS] 2.5 and [KM]
//!     section 4 give quiescence in prose and say nothing of a standing value.
//!   * [KM] sections 7 to 9 (random trees) were not studied and nothing here rests on them.
//!   * No source read gives pseudo-code for iterative deepening; [KORF] and [CPW-ID]
//!     describe it in prose.
//!
//! ======================================================================================
//! 1. MINIMAX AND ALPHA-BETA, AS PUBLISHED BY KNUTH AND MOORE
//! ======================================================================================
//!
//! [KM] section 1. A position p with no legal moves has a value f(p) "to the player whose
//! turn it is to play from p". With d legal moves to p1 ... pd:
//!     F(p) = f(p)                              if d = 0,                          (1)
//!     F(p) = max(-F(p1), ..., -F(pd))          if d > 0.
//! This is the "negmax" form; in the "minimax" form of (2) to (5), g(p) = -f(p) and
//! G(p) = -F(p).
//!
//! The paper prints no line numbers; the numbers are mine, one per printed line.
//!
//!   KM-F:1   integer procedure F (position p):
//!   KM-F:2     begin integer m, i, t, d;
//!   KM-F:3       determine the successor positions p1, ..., pd;
//!   KM-F:4       if d = 0 then F := f(p) else
//!   KM-F:5       begin m := -oo;
//!   KM-F:6         for i := 1 step 1 until d do
//!   KM-F:7           begin t := -F(pi);
//!   KM-F:8             if t > m then m := t;
//!   KM-F:9           end;
//!   KM-F:10        F := m;
//!   KM-F:11      end;
//!   KM-F:12    end.
//!
//! "Here oo denotes a value that is greater than or equal to |f(p)| for all terminal
//! positions of the game, hence -oo is less than or equal to +-F(p) for all p."
//!
//!   F1:1   integer procedure F1 (position p, integer bound):
//!   F1:2     begin integer m, i, t, d;
//!   F1:3       determine the successor positions p1, ..., pd;
//!   F1:4       if d = 0 then F1 := f(p) else
//!   F1:5       begin m := -oo;
//!   F1:6         for i := 1 step 1 until d do
//!   F1:7           begin t := -F1(pi, -m);
//!   F1:8             if t > m then m := t;
//!   F1:9             if m >= bound then go to done;
//!   F1:10          end;
//!   F1:11      done: F1 := m;
//!   F1:12      end;
//!   F1:13    end.
//!
//! What F1 promises:
//!     F1(p, bound) = F(p)      if F(p) < bound,
//!     F1(p, bound) >= bound    if F(p) >= bound.                                  (6)
//!     F1(p, oo) = F(p).                                                           (7)
//!
//!   F2:1   integer procedure F2 (position p, integer alpha, integer beta):
//!   F2:2     begin integer m, i, t, d;
//!   F2:3       determine the successor positions p1, ..., pd;
//!   F2:4       if d = 0 then F2 := f(p) else
//!   F2:5       begin m := alpha;
//!   F2:6         for i := 1 step 1 until d do
//!   F2:7           begin t := -F2(pi, -beta, -m);
//!   F2:8             if t > m then m := t;
//!   F2:9             if m >= beta then go to done;
//!   F2:10          end;
//!   F2:11      done: F2 := m;
//!   F2:12      end;
//!   F2:13    end;
//!
//! What F2 promises, "for alpha < beta":
//!     F2(p, alpha, beta) <= alpha     if F(p) <= alpha,
//!     F2(p, alpha, beta) = F(p)       if alpha < F(p) < beta,                     (9)
//!     F2(p, alpha, beta) >= beta      if F(p) >= beta.
//!     F2(p, -oo, oo) = F(p).                                                      (10)
//! "Again, these conditions do not fully specify F2". (9) is the paper's statement of what
//! a returned value means: it is the exact value when the true value is inside the window;
//! it is some value at or below alpha when the true value is at or below alpha (it tells
//! "F <= alpha" and no more); it is some value at or above beta when the true value is at
//! or above beta (it tells "F >= beta" and no more).
//!
//! [KM] section 3, the minimax pair (F2 here is for Max to move, G2 for Min):
//!
//!   MM:1   integer procedure F2 (position p, integer alpha, integer beta):
//!   MM:2     begin integer m, i, t, d;
//!   MM:3       determine the successor positions p1, ..., pd;
//!   MM:4       if d = 0 then F2 := f(p) else
//!   MM:5       begin m := alpha;
//!   MM:6         for i := 1 step 1 until d do
//!   MM:7           begin t := G2(pi, m, beta);
//!   MM:8             if t > m then m := t;
//!   MM:9             if m >= beta then go to done;
//!   MM:10          end;
//!   MM:11      done: F2 := m;
//!   MM:12      end;
//!   MM:13    end;
//!   MM:14  integer procedure G2 (position p, integer alpha, integer beta);
//!   MM:15    begin integer m, i, t, d;
//!   MM:16      determine the successor positions p1, ..., pd;
//!   MM:17      if d = 0 then G2 := g(p) else
//!   MM:18      begin m := beta;
//!   MM:19        for i := 1 step 1 until d do
//!   MM:20          begin t := F2(pi, alpha, m);
//!   MM:21            if t < m then m := t;
//!   MM:22            if m <= alpha then go to done;
//!   MM:23          end;
//!   MM:24      done: F2 := m;          (so printed; see ambiguity 3)
//!   MM:25      end;
//!   MM:26    end.
//!
//! "It is a simple but instructive exercise to prove that G2(p, alpha, beta) always
//! equals -F2(p, -beta, -alpha)."
//!
//! The paper also prints F2 over linked records ("while q != nil and m < beta do") and an
//! iterative procedure `alphabeta`; both are said there to compute the same as F2 and
//! neither is implemented here.
//!
//! [KM] section 4, the depth limit: "we can still use the above procedures, if the routine
//! that generates all moves is modified so that sufficiently deep positions are considered
//! to be terminal. ... To compute f at such artificially-terminal positions, we must of
//! course use our best guess about the value". And: "Instead of searching to a fixed
//! depth, it is also possible to carry some lines further, e.g., to play out all sequences
//! of captures."
//!
//! ======================================================================================
//! 2. NEGAMAX, FAIL-HARD AND FAIL-SOFT, AS PUBLISHED
//! ======================================================================================
//!
//! [CPW-N] "Negated Minimax" (the page's own text; line numbers mine):
//!
//!   N:1   int negaMax( int depth ) {
//!   N:2       if ( depth == 0 ) return evaluate();
//!   N:3       int max = -oo;
//!   N:4       for ( all moves)  {
//!   N:5           score = -negaMax( depth - 1 );
//!   N:6           if( score > max )
//!   N:7               max = score;
//!   N:8       }
//!   N:9       return max;
//!   N:10  }
//!
//! "your Static Evaluation function must return a score relative to the side to being
//! evaluated".
//!
//! [CPW-AB] "Fail hard", "Negamax Framework":
//!
//!   H:1   int alphaBeta( int alpha, int beta, int depthleft ) {
//!   H:2      if( depthleft == 0 ) return quiesce( alpha, beta );
//!   H:3      for ( all moves)  {
//!   H:4         score = -alphaBeta( -beta, -alpha, depthleft - 1 );
//!   H:5         if( score >= beta )
//!   H:6            return beta;   //  fail hard beta-cutoff
//!   H:7         if( score > alpha )
//!   H:8            alpha = score; // alpha acts like max in MiniMax
//!   H:9      }
//!   H:10     return alpha;
//!   H:11  }
//!
//! [CPW-AB] "Fail soft", "Negamax Framework":
//!
//!   S:1   int alphaBeta( int alpha, int beta, int depthleft ) {
//!   S:2      if( depthleft == 0 ) return quiesce( alpha, beta );
//!   S:3      bestValue = -infinity;
//!   S:4      for ( all moves)  {
//!   S:5         score = -alphaBeta( -beta, -alpha, depthleft - 1 );
//!   S:6         if( score > bestValue )
//!   S:7         {
//!   S:8            bestValue = score;
//!   S:9            if( score > alpha )
//!   S:10              alpha = score; // alpha acts like max in MiniMax
//!   S:11        }
//!   S:12        if( score >= beta )
//!   S:13           return bestValue;   //  fail soft beta-cutoff, existing the loop here is also fine
//!   S:14     }
//!   S:15     return bestValue;
//!   S:16  }
//!
//! [CPW-AB] in words: "Fail-Soft Alpha-Beta may return scores outside the bounds, that is
//! either greater than beta or less than alpha. As such, it has to keep track of the best
//! score, which might be below alpha." And of fail-hard: "alpha and beta act as hard
//! bounds of the return value if depth left is greater zero".
//! [CPW-FS]: "Returned scores might be outside the bounds: an upper bound less than alpha
//! at All-Nodes; a lower bound greater than beta at Cut-Nodes."
//! [CPW-FH]: "Fail-Hard Condition: Alpha <= Score <= Beta". "Even terminal nodes which
//! indicate draw or mate scores are supposed to be adjusted on the hard alpha-beta bounds."
//! [WIKI-N]: "A node value found within the range of its initial alpha and beta is the
//! node's exact (or true) value. ... If a node return value is out of range, then the
//! value represents an upper (if value <= alpha) or lower (if value >= beta) bound for the
//! node's exact value."
//! [WIKI-AB]: "With fail-soft alpha-beta, the alphabeta function may return values (v)
//! that exceed (v < alpha or v > beta) the alpha and beta bounds set by its function call
//! arguments. In comparison, fail-hard alpha-beta limits its function return value into
//! the inclusive range of alpha and beta."
//!
//! [MARS] figure 1, "Depth-limited Alpha-Beta Function" (declarations and comments left
//! out, statements that the figure splits over two lines joined; numbers mine):
//!
//!   A:1   FUNCTION AB (p : position; alpha, beta, depth : integer) : integer;
//!   A:2   BEGIN
//!   A:3     IF depth = 0 THEN Return(Evaluate(p));        { horizon node, maximum depth? }
//!   A:4     posn := Generate(p);                          { point to successor positions }
//!   A:5     IF empty(posn) THEN Return(Evaluate(p));      { leaf, no moves? }
//!   A:6     score := -oo;
//!   A:7     FOR j := 1 TO sizeof(posn) DO BEGIN
//!   A:8        Make(posn[j]);
//!   A:9        value := -AB (posn[j], -beta, -max(alpha,score), depth-1);
//!   A:10       IF (value > score) THEN score := value;    { note new best score }
//!   A:11       Undo(posn[j]);
//!   A:12       IF (score >= beta) THEN GOTO done;         { a cut-off? }
//!   A:13    END ;
//!   A:14  done:
//!   A:15    Return(score);
//!   A:16  END ;
//!
//! "the max(alpha, score) operation represents Fishburn's 'fail-soft' condition, and
//! ensures that the best available value is returned (rather than an alpha/beta bound),
//! even if it lies outside the alpha-beta window."
//!
//! WHERE THEY DIFFER, AND WHAT IS FOLLOWED.
//!   * [KM] F2 is neither of the two later kinds: it starts m at alpha (so below the window
//!     it returns alpha, like fail-hard) and returns t when t >= beta (so above the window
//!     it returns what it found, like fail-soft). All three are in the oracle, each as
//!     printed: `km_f2`, `ab_hard`, `ab_soft` (and `ab_marsland`, the same procedure as
//!     `ab_soft` in another dress; the tests check they return the same values and look at
//!     the same positions in the same order).
//!   * All three satisfy (9). Fail-hard adds alpha <= result <= beta, so its result is
//!     F(p) clamped into the window. Fail-soft adds: a result <= alpha is an upper bound of
//!     F(p), a result >= beta is a lower bound of F(p). These two additions are the
//!     statements tested for the two kinds (sources: [CPW-FH], [CPW-FS], [WIKI-N] above;
//!     Fishburn's own wording not read).
//!   * [KM] is followed for what a value means, because it is the only source read that
//!     states and proves it.
//!
//! ======================================================================================
//! 3. QUIESCENCE SEARCH WITH THE STANDING VALUE, AS PUBLISHED
//! ======================================================================================
//!
//! [CPW-Q] "Pseudo Code" (numbers mine):
//!
//!   Q:1   int Quiesce( int alpha, int beta ) {
//!   Q:2       int static_eval = Evaluate();
//!   Q:3       // Stand Pat
//!   Q:4       int best_value = static_eval;
//!   Q:5       if( best_value >= beta )
//!   Q:6           return best_value;
//!   Q:7       if( best_value > alpha )
//!   Q:8           alpha = best_value;
//!   Q:9       until( every_capture_has_been_examined )  {
//!   Q:10          MakeCapture();
//!   Q:11          score = -Quiesce( -beta, -alpha );
//!   Q:12          TakeBackMove();
//!   Q:13          if( score >= beta )
//!   Q:14              return score;
//!   Q:15          if( score > best_value )
//!   Q:16              best_value = score;
//!   Q:17          if( score > alpha )
//!   Q:18              alpha = score;
//!   Q:19      }
//!   Q:20      return best_value;
//!   Q:21  }
//!
//! [CPW-Q] "Standing Pat": "we need to be able to stop searching without necessarily
//! searching all available captures. In addition, we need a score to return in case there
//! are no captures available to be played. This is done by a using the static evaluation
//! as a 'stand-pat' score ... At the beginning of quiescence, the position's evaluation is
//! used to establish a lower bound on the score. ... If the lower bound from the stand pat
//! score is already greater than or equal to beta, we can return the stand pat score
//! (fail-soft) or beta (fail-hard) as a lower bound. Otherwise, the search continues,
//! keeping the evaluated 'stand-pat' score as an lower bound if it exceeds alpha".
//! [CPW-Q] "Limiting Quiescence": "quiescence search has no depth limit".
//! [SHANNON] section 4: an evaluation "can only be applied in relatively quiescent
//! positions"; "variations are investigated move by move until a more or less quiescent
//! position is reached".
//! [MARS] 2.5: "To limit the size of this so called quiescence search, only dynamic moves
//! are selected for consideration."
//!
//! THE DEFINITION TESTED (check (iv)). On a tree whose edges are marked forcing or quiet,
//! with stat(p) the static value of p for the side to move at p:
//!     Q(p) = max( stat(p), max over the forcing successors c of p of -Q(c) ).
//! This is what Q:1-21 computes with the window (-oo, +oo) (Q:4 starts the maximum at the
//! static value, Q:9-18 take the maximum over the captures); no source read writes it as a
//! formula. Said another way, and tested that way too: Q is the plain minimax value
//! ([KM] procedure F) of the tree restricted to its forcing edges in which the side to
//! move may also stop at any node and take that node's static value. So Q(p) >= stat(p)
//! always. With a window, `quiesce_soft` and `quiesce_hard` stand to Q as fail-soft and
//! fail-hard alpha-beta stand to F.
//!
//! ======================================================================================
//! 4. THE TRANSPOSITION TABLE AND ITERATIVE DEEPENING, AS PUBLISHED
//! ======================================================================================
//!
//! WHAT AN ENTRY STORES.
//! [MARS] table 1, "Typical Transposition Table Entry":
//!     Lock    To ensure the table entry corresponds to the tree position.
//!     Move    Preferred move in the position, determined from a previous search.
//!     Score   Value of subtree, computed previously.
//!     Flag    Is the score an upper bound, a lower bound or a true score?
//!     Height  Length of subtree upon which score is based.
//! [CPW-TT] "What Information is Stored": "Zobrist- or BCH-key ...; Best- or Refutation
//! move; Depth (draft); Score, either with Integrated Bound and Value or otherwise with
//! Type of Node: PV-Node, Score is Exact; All-Node, Score is Upper Bound; Cut-Node, Score
//! is Lower Bound; Age".
//!
//! THE PROBE RULE.
//! [CPW-TT] "Transposition Table Cutoffs": "A cutoff can be performed when the depth of
//! entry is greater (or equal) to the depth of the current node and one of the following
//! criteria is satisfied: The entry type is EXACT; The entry type is LOWERBOUND and greater
//! than or equal to beta; The entry type is UPPERBOUND and less than alpha".
//! [CPW-TT] "How it works": "Even if the depth (draft) of the related transposition table
//! entry is not big enough, or does not contain the right bound for a cutoff, a best (or
//! good enough) move from a previous search can improve move ordering".
//!
//! [WIKI-N], probe and store in one procedure (numbers mine):
//!
//!   W3:1   function negamax(node, depth, alpha, beta, color) is
//!   W3:2       alphaOrig := alpha
//!   W3:3       ttEntry := transpositionTableLookup(node)
//!   W3:4       if ttEntry.is_valid and ttEntry.depth >= depth then
//!   W3:5           if ttEntry.flag = EXACT then
//!   W3:6               return ttEntry.value
//!   W3:7           else if ttEntry.flag = LOWERBOUND and ttEntry.value >= beta then
//!   W3:8               return ttEntry.value
//!   W3:9           else if ttEntry.flag = UPPERBOUND and ttEntry.value <= alpha then
//!   W3:10              return ttEntry.value
//!   W3:11      if depth = 0 or node is a terminal node then
//!   W3:12          return color * the heuristic value of node
//!   W3:13      childNodes := generateMoves(node)
//!   W3:14      childNodes := orderMoves(childNodes)
//!   W3:15      value := -oo
//!   W3:16      for each child in childNodes do
//!   W3:17          value := max(value, -negamax(child, depth - 1, -beta, -alpha, -color))
//!   W3:18          alpha := max(alpha, value)
//!   W3:19          if alpha >= beta then
//!   W3:20              break
//!   W3:21      ttEntry.value := value
//!   W3:22      if value <= alphaOrig then
//!   W3:23          ttEntry.flag := UPPERBOUND
//!   W3:24      else if value >= beta then
//!   W3:25          ttEntry.flag := LOWERBOUND
//!   W3:26      else
//!   W3:27          ttEntry.flag := EXACT
//!   W3:28      ttEntry.depth := depth
//!   W3:29      ttEntry.is_valid := true
//!   W3:30      transpositionTableStore(node, ttEntry)
//!   W3:31      return value
//!
//! [MARS] figure 7, "Alpha-Beta Search with Transposition Table" (declarations left out,
//! split statements joined; numbers mine):
//!
//!   M7:1   FUNCTION AB (p : position; alpha, beta, depth : integer) : integer;
//!   M7:2       Retrieve(p, height, score, flag, move);
//!   M7:3                  { height is the effective subtree length. }
//!   M7:4                  { height < 0 - position not in table.     }
//!   M7:5                  { height >= 0 - position in table.        }
//!   M7:6       IF (height >= depth) THEN BEGIN
//!   M7:7            IF (flag = VALID) THEN
//!   M7:8               Return(score);      { Forward prune, fully seen before }
//!   M7:9            IF (flag = LBOUND) THEN
//!   M7:10              alpha := max(alpha, score);               { Narrow the window }
//!   M7:11           IF (flag = UBOUND) THEN
//!   M7:12              beta := min(beta, score);                 { Narrow the window }
//!   M7:13           IF (alpha >= beta) THEN
//!   M7:14              Return(score);    { Forward prune, no further interest }
//!   M7:15      END;
//!   M7:16      IF (depth = 0) THEN Return(Evaluate(p));          { horizon node? }
//!   M7:17      IF (height >= 0) THEN BEGIN     { Re-order, try 'move' from table }
//!   M7:18          score := -AB (posn[move], -beta, -alpha, depth-1);
//!   M7:19          IF (score >= beta) THEN GOTO done;   { Success, omit move generation }
//!   M7:20      END ELSE score := -oo;
//!   M7:21      posn := Generate(p);            { No cut-off, produce move list }
//!   M7:22      IF empty(posn) THEN Return(Evaluate(p));   { leaf, mate or stalemate? }
//!   M7:23      FOR j := 1 TO sizeof(posn) DO
//!   M7:24      IF j != move THEN BEGIN         { using fail-soft condition }
//!   M7:25          value := -AB (posn[j], -beta, -max(alpha,score), depth-1);
//!   M7:26          IF (value > score) THEN BEGIN
//!   M7:27             score := value;
//!   M7:28             move := j;
//!   M7:29             IF (score >= beta) THEN GOTO done;         { Normal beta cut-off }
//!   M7:30          END;
//!   M7:31       END;
//!   M7:32  done:
//!   M7:33       flag := VALID;
//!   M7:34       IF (score <= alpha) THEN flag := UBOUND;
//!   M7:35       IF (score >= beta) THEN flag := LBOUND;
//!   M7:36       IF (height <= depth) THEN                        { update hash table }
//!   M7:37          Store(p, depth, score, flag, move);
//!   M7:38       Return(score);
//!   M7:39  END;
//!
//! [MARS] 3.5: "Flag specifies whether the entry corresponds to a position that has been
//! fully searched, or whether Score can only be used to adjust the alpha-beta bounds.
//! Height ensures that the value of a fully evaluated position is not used if the subtree
//! length is less than the current search depth, rather Move is played instead."
//!
//! ITERATIVE DEEPENING.
//! [KORF] section 4: "First, perform a depth-first search to depth one. Then, discarding
//! the nodes generated in the first search, start over and do a depth-first search to
//! level two. Next, start over again and do a depth-first search to depth three, etc."
//! [KORF] section 7: "the information from previous iterations of a DFID search can be
//! used to order the nodes in the search tree so that alpha-beta cutoff is more efficient."
//! [CPW-ID] "How it Works": "the program starts with a one ply search, then increments the
//! search depth and does another search. This process is repeated until the time allocated
//! for the search is exhausted."
//! [MARS] 3.4: "an iterated series of 1-ply, 2-ply, 3-ply ... searches is carried out,
//! with each new search first retracing the best path from the previous iteration and then
//! extending the search by one ply." And 3.5: "A transposition table also identifies the
//! preferred move sequences used to guide the next iteration of a progressive deepening
//! search. Only the move is important in this phase, since the subtree length is usually
//! less than the remaining search depth."
//! The driver here (lines "ID:1-3" in the code) is the three steps of [KORF]: for depth
//! 1, 2, 3, ... one search of the root with the window (-oo, +oo); the table is NOT
//! discarded between iterations ([KORF]'s plain form discards everything; [CPW-ID] and
//! [MARS] keep the table, and that is what is under test).
//!
//! WHERE THEY DIFFER, AND WHAT IS FOLLOWED. `ab_tt` follows [WIKI-N] line by line, because
//! it is the one complete, consistent procedure read; the best move is added to the entry
//! and tried first as [MARS] and [CPW-TT] say. The points on which the sources differ are
//! options of `TtOptions`, all tested: the probe that only cuts ([WIKI-N], [CPW-TT]) or
//! that narrows the window ([MARS]); storing always ([WIKI-N]) or only over an entry that
//! is not deeper ([MARS] M7:36). See ambiguities 10 to 14.
//!
//! ======================================================================================
//! 5. THE PUBLISHED CLAIMS TESTED HERE
//! ======================================================================================
//!
//! Each is quoted again at its test.
//!   (i)   [KM] (7) "F1(p, oo) = F(p)" and (10) "F2(p, -oo, oo) = F(p)": with the full
//!         window every alpha-beta form returns the minimax value at the root.
//!   (ii)  [KM] (6) and (9), exactly as stated, for every form; for fail-hard also
//!         "Alpha <= Score <= Beta" [CPW-FH]; for fail-soft also "an upper (if value <=
//!         alpha) or lower (if value >= beta) bound for the node's exact value" [WIKI-N].
//!   (iii) With the table and iterative deepening, the root value of each iteration equals
//!         plain depth-limited minimax to that depth: on trees, and on graphs with
//!         transpositions whose every path to a node has one length. On graphs without
//!         that property it holds only with the rule "entry depth = depth" (ambiguity 11).
//!         Every table entry is also checked against the truth for its own depth and kind.
//!   (iv)  Quiescence: the definition of section 3; the value is never below the standing
//!         value.
//!   (v)   The count of terminal positions examined is never more than minimax's
//!         ([CPW-AB]: "the maximal number of leaves in alpha-beta is equivalent to
//!         minimax"); never less than [KM] Corollary 3's bound on a uniform tree; and with
//!         the best move first exactly [KM] (13) / (17), d^floor(h/2) + d^ceil(h/2) - 1.
//!   Worked examples and other printed statements of [KM]:
//!     figure 1 (every F value of the figure; "an effective value of 2"); figure 2 ("only
//!     36 of the 81 terminal positions are examined", "the 'approximate' value 3 instead of
//!     its true value 7", the digits under the figure); figure 3 (the digits under the
//!     figure, 31 of them; the values at levels 1 and 2); "F2(p, -oo, +oo) will always
//!     examine the same nodes as F1(p, oo) until the fourth level of lookahead is
//!     reached, in any game tree"; the window (0, 4) against (-10, +10) of section 4;
//!     figure 4 ("alpha-beta search will investigate more of the left-hand tree than the
//!     right-hand tree"); figure 5 ("at least two cutoffs, no matter how we permute the
//!     branches", "Procedure F1 does not enjoy this property"); the critical positions
//!     named in the text; Theorem 1 ("F2 examines precisely the critical positions");
//!     Corollary 1; Corollary 3; the remark on a root worth +oo or -oo; "G2(p, alpha,
//!     beta) always equals -F2(p, -beta, -alpha)".
//!   Of [CPW-AB]: the table of leaves for b = 40 (one row of it is misprinted: item 21).
//!   Of [CPW-Q]: the queen-takes-pawn example, with numbers of my own.
//!
//! NOT CLAIMED, NOT TESTED: [KM] Theorem 2 (that some order of any tree makes alpha-beta
//! examine no terminal position that a given other algorithm skips) is quoted in the code
//! only through its Corollary 3; the average-case results of [KM] sections 7 to 9; any
//! statement about speed.
//!
//! ======================================================================================
//! 6. THE ORACLE
//! ======================================================================================
//!
//!   km_f            [KM] F, the ground truth (to the end, or to a depth by section 4)
//!   km_f1, km_f2    [KM] F1 and F2
//!   mm_f2, mm_g2    [KM] the minimax pair
//!   negamax         [CPW-N]; `truth` is the same recurrence with a memo, for graphs
//!   ab_hard         [CPW-AB] fail-hard
//!   ab_soft         [CPW-AB] fail-soft;  ab_marsland  [MARS] figure 1
//!   quiesce_soft    [CPW-Q] as printed;  quiesce_hard  its fail-hard form
//!   quiesce_minimax the definition of section 3;  stop_option_graph  the same, by [KM] F
//!   ab_tt           [WIKI-N] with the options of section 4
//!   iterative_deepening   the driver
//! Every line of these carries, as a trailing comment, the published line it implements.
//! A static value taken is counted in `Trace::leaves`; every call in `Trace::visited`.
//!
//! ======================================================================================
//! 7. WHEN A VALUE IS A TRIPLE OF CHANCES (WIN, DRAW, LOSS)
//! ======================================================================================
//!
//! The procedures use a value in four ways only: they compare two values, they negate a
//! value, they start from -oo and +oo, and they pass values on unchanged. So they apply
//! to any value type with (trait `Val`):
//!   * one scalar score, `rank`, by which ALL comparisons are made;
//!   * a negation that reverses the order of scores and undoes itself;
//!   * a lowest and a highest value.
//! For a triple (win, draw, loss) of chances for the side to move, summing to one:
//!   score(w, d, l) = w + d/2          (here 2w + d - 1 in thousandths, an integer)
//!   neg(w, d, l)   = (l, d, w)        the same position seen by the other side
//!   score(neg(v))  = l + d/2 = 1 - score(v), so negation reverses the order; in the
//!                    integer form rank(neg(v)) = -rank(v) exactly.
//!   lowest = (0, 0, 1), highest = (1, 0, 0).
//! Every procedure of section 6 is written once over `Val` and run both on integers and
//! on such triples (`Wdl`). What changes, and must be kept in mind when an implementation
//! on triples is compared with this oracle:
//!   a. Different triples can have one score (a sure draw and an even gamble). "Equals the
//!      minimax value" therefore means "has the minimax SCORE". With the same order of
//!      moves and the full window the triple itself is also minimax's (tested, for roots
//!      whose score is neither the lowest nor the highest), because
//!      the first successor that reaches the best score is the same one; once the table
//!      changes the order of moves another triple of the same score may come back
//!      (counted in the test `triples_of_chances`).
//!   b. -oo and +oo are real values here (a sure loss, a sure win), as [KM] allows ("a
//!      value that is greater than or equal to |f(p)|"). A procedure that starts its best
//!      value at -oo and updates on "score > best" then returns the sentinel triple
//!      (0, 0, 1), not a successor's triple, when every move is a sure loss: the same
//!      score. And [KM]'s counts of positions examined need a root that is worth neither
//!      (remark after Corollary 1).
//!   c. A window is two triples, used through their scores. There is no "alpha + 1": the
//!      minimal-window methods of the sources are not part of this reference.
//!   d. A bound (fail-soft, or a table entry of kind lower or upper) bounds the SCORE.
//!      Nothing is implied about the three chances one by one.
//!
//! ======================================================================================
//! 8. HOW ANOTHER IMPLEMENTATION IS CHECKED AGAINST THIS
//! ======================================================================================
//!
//! Implement `SearchUnderTest<V>` for an adapter around the implementation:
//!
//!   fn name(&self) -> String;
//!   fn returns(&self) -> Returns;            // KnuthMoore | FailHard | FailSoft
//!   fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V>;
//!   fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V>;
//!   fn uses_deeper_entries(&self) -> bool;   // default true: the published probe rule
//!   fn quiesce(&mut self, g: &Graph<V>, alpha: V, beta: V) -> Answer<V>;
//!
//! and call `check_under_test(&mut adapter, &extra_graphs, seeds)`. It returns
//! `Err(text)` naming the first check that fails, the graph (seed) and the numbers, or a
//! `HarnessReport` of what was run. `Graph<V>` is the abstract tree: per node its
//! successors in order, per edge whether it is forcing, and `stat`, the static value for
//! the side to move. `Answer` is the value and, if counted, the static values taken.
//! Per graph the harness checks:
//!   (i)   `search` with the full window, at every depth from 1 to past the height and
//!         with no depth limit: its score equals minimax's;
//!   (ii)  `search` with random windows at those depths: [KM] (9), and what `returns()`
//!         adds (section 2);
//!   (iii) `deepen`: one value per iteration, each equal in score to depth-limited
//!         minimax; skipped on graphs without layers when `uses_deeper_entries()`;
//!   (iv)  `quiesce` with the full window equals the definition of section 3 and is not
//!         below the standing value; with random windows, (9) and what `returns()` adds;
//!   (v)   if leaves are reported, on trees: not more than minimax's.
//! The oracle itself goes through the harness in every setting
//! (`harness_accepts_the_oracle`), and three deliberately wrong solvers must be rejected
//! (`harness_rejects_wrong_solvers`): one whose fail-low value is not a bound (rejected by
//! (ii) though its full-window values are right), a quiescence without the standing
//! value (rejected by (iv)), and a table that forgets the kind of bound (rejected by (iii),
//! and only on a graph with transpositions).
//! What the harness cannot see: the best move (only values are compared), the order in
//! which positions are examined, and anything the implementation does beyond these
//! procedures (extensions, reductions, pruning that is not alpha-beta).
//!
//! ======================================================================================
//! 9. AMBIGUITIES AND ERRORS IN THE PUBLISHED PSEUDO-CODE, AND THE CHOICE TAKEN
//! ======================================================================================
//!
//!  1. [KM] "oo" is not infinite: it is "a value that is greater than or equal to |f(p)|",
//!     so a position may be worth exactly +oo or -oo, and [KM] itself notes that Theorem 1
//!     and Corollary 1 then fail. CHOICE: `lowest()`/`highest()` are such values; the tests
//!     of counts use roots worth neither, and one test checks [KM]'s remark for roots
//!     worth +oo and -oo.
//!  2. [KM] F2 is neither fail-hard nor fail-soft (section 2 above), and at a position
//!     without successors it returns f(p) whatever the window. CHOICE: implemented as
//!     printed; tested against (9) only, plus "never below alpha at a position with
//!     successors", which is what the printed text does.
//!  3. [KM] the minimax pair: G2 ends with "done: F2 := m" (seen on the page image, page
//!     300), a misprint for "G2 := m". And in "G2(p, alpha, beta) always equals
//!     -F2(p, -beta, -alpha)" the name F2 must mean the negamax F2 of section 2, since
//!     the F2 printed beside G2 calls G2. CHOICE: both read so; the identity is tested.
//!  4. [CPW-N] N:1-10, [CPW-AB] H:1-11 and S:1-16 have no case for a position without
//!     moves above the horizon: as printed the loop does not run and the procedure returns
//!     -oo (N, S) or alpha (H). CHOICE: [MARS] A:5 and [KM] "if d = 0 then F := f(p)": the
//!     static value is returned.
//!  5. [CPW-AB] also prints a Max/Min pair whose Min routine returns "-evaluate()" at
//!     depth 0 while evaluate() is elsewhere relative to the side to move; the page's two
//!     paragraphs that say which code is fail-soft and which fail-hard both say "in the
//!     above code samples" of code printed below them. CHOICE: the Max/Min pair of the
//!     wiki is not implemented; the minimax form here is [KM]'s pair.
//!  6. Fail-hard at the horizon. [CPW-AB] H:2 returns the horizon value as it is ("hard
//!     bounds of the return value if depth left is greater zero"); [CPW-FH] says even
//!     terminal values "are supposed to be adjusted on the hard alpha-beta bounds".
//!     CHOICE: the code (H:2), so `ab_hard` on a root that is itself static returns stat;
//!     the harness lets a fail-hard implementation do either there.
//!  7. [CPW-AB] S:13 returns bestValue where its Max/Min twin returns score: the same
//!     value at that point (score >= beta > every earlier bestValue). No choice needed.
//!  8. Fail-soft's meaning is taken from secondary sources (Fishburn not read). CHOICE:
//!     the statement tested is: result <= alpha implies F <= result; result >= beta
//!     implies F >= result; otherwise result = F.
//!  9. Quiescence. (a) [CPW-Q] "Checks": "Stand pat is not allowed if we are in check"
//!     and then every move is searched; the printed pseudo-code has no such case and an
//!     abstract tree has no check. CHOICE: the standing value is allowed at every node.
//!     An implementation with nodes where the side must move cannot be compared on those
//!     nodes by check (iv). (b) Which moves are "captures" is the tree's marking; the
//!     sources leave it to the program. (c) [CPW-Q] prints only the fail-soft form;
//!     `quiesce_hard` is derived from one sentence. (d) No depth limit is printed, so the
//!     forcing part of the tree must be finite (it is here). (e) Standing pat is, by
//!     [CPW-Q]'s own words, an assumption ("we can usually assume that there is at least
//!     one move that can either match or beat the lower bound"), not a theorem about the
//!     game: Q is a definition, and it is not the minimax value of the full tree.
//! 10. Probe rule for an upper bound: [CPW-TT] "UPPERBOUND and less than alpha"; [WIKI-N]
//!     W3:9 "value <= alpha"; [MARS] M7:11-14 cuts when the narrowed beta <= alpha, which
//!     is "<=" too. Both are sound; "<" only cuts less. CHOICE: "<=".
//! 11. THE DEPTH RULE. Every source says the entry may be used when its depth is at least
//!     the depth now asked (W3:4, M7:6, [CPW-TT]). A deeper entry holds the value of a
//!     DEEPER search, which is not the depth-limited value asked for. On a tree, and on a
//!     graph where every path to a position has one length, iterative deepening never
//!     meets a deeper entry, and check (iii) holds exactly. On a graph where a position
//!     is reached at different distances from the root it does not: the hand-made graph
//!     of `deeper_entry_changes_a_depth_limited_value` gives 5 where depth-limited minimax
//!     gives 3, and the test on random graphs prints how often it happens. This is the
//!     published behaviour, not an error of the sources, but it means "the root value at
//!     each depth equals plain depth-limited minimax" is FALSE in general for the
//!     published rule. CHOICE: both rules are in the oracle (`DepthRule::AtLeast`,
//!     published and the default; `DepthRule::Equal`, exact on every graph); an
//!     implementation states which it uses (`uses_deeper_entries`). Once an iteration is
//!     deep enough to reach the end of every line the two agree again (tested).
//! 12. Which alpha the store compares with. [WIKI-N] W3:2 takes alphaOrig before the
//!     probe; [MARS] M7:34-35 compares with alpha and beta as narrowed by the probe.
//!     CHOICE: each in its own mode; with narrowing, the flag is relative to the narrowed
//!     window (sound: the narrowing bounds are true), and the test of every entry against
//!     the truth passes in both modes.
//! 13. What is stored. [WIKI-N] stores no move and stores nothing at the horizon or at a
//!     position without moves (W3:11-12 return before W3:21); [MARS] and [CPW-TT] store a
//!     move. CHOICE: nothing stored at the horizon; the move stored is the first successor
//!     that reached the best value, also at a position where no move raised alpha, where
//!     it means little ([CPW-TT] calls that an All-Node with an upper bound only).
//! 14. [MARS] figure 7 as printed cannot be run: M7:18 uses posn[move] before M7:21
//!     generates posn; M7:28 changes `move`, the variable M7:24 tests, so the table's
//!     move can be searched a second time. CHOICE: its probe (M7:6-15), its move-first rule and its store condition
//!     (M7:36) are taken as options into the [WIKI-N] procedure; each successor is
//!     searched once.
//! 15. [WIKI-N] W3:12 "color * the heuristic value of node": here `stat` is already for
//!     the side to move ([CPW-N]'s note), so there is no color.
//! 16. What is counted. [KM] counts "terminal positions examined"; [CPW-AB] "leaves".
//!     CHOICE: `Trace::leaves` counts static values taken (a position without successors,
//!     a horizon position, and every position quiescence stands at). A "cutoff"
//!     (`Trace::cutoffs`, used for [KM] figure 5 only) is a loop left with at least one
//!     successor not examined; [KM] does not define the word.
//! 17. [KM] "level": the root is level 0 (its coordinates are "the empty sequence");
//!     "examines" a position is read as "F2 is called on it". "Five deep cutoffs" (figure
//!     3 against figure 2) is not defined; observed: five fewer terminal positions.
//! 18. Ties. Every procedure keeps the FIRST successor that reaches the best score
//!     ("if t > m", "if( score > max )"). With triples this decides which triple comes
//!     back (section 7a).
//! 19. Iterative deepening has no published pseudo-code among the sources read; the
//!     driver is mine: full window at every iteration, a fixed last depth, no clock, no
//!     aspiration window ([KM] section 4 and [CPW-AB] mention narrower first windows).
//! 20. The table here is keyed by the node, so there is no lock and no collision;
//!     replacement by age or buckets ([CPW-TT]) is not modelled.
//! 21. ERROR in [CPW-AB], the table "number of leaves with depth n and b = 40": the row
//!     n = 5 prints 65,569; the formula of the same page, 40^3 + 40^2 - 1, is 65,599. The
//!     other eight rows agree with the formula. CHOICE: the formula.
//! 22. [CPW-AB] credits the formula to Levin (1961) without [KM]'s condition that the
//!     root be worth neither +oo nor -oo. CHOICE: [KM]'s statement.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;

// ---------------------------------------------------------------------------------------
// Values (section 7 of the head comment)
// ---------------------------------------------------------------------------------------

/// What the published procedures need of a value: an order (through one scalar, `rank`),
/// a negation that reverses that order and undoes itself, and the two sentinels the
/// sources write -oo and +oo.
pub trait Val: Copy + Debug + PartialEq {
    fn neg(self) -> Self;
    fn rank(self) -> i64;
    fn lowest() -> Self;
    fn highest() -> Self;
}

/// "oo denotes a value that is greater than or equal to |f(p)| for all terminal positions"
/// [KM] section 2.
pub const INF: i64 = 1_000_000_000;

impl Val for i64 {
    fn neg(self) -> i64 {
        -self
    }
    fn rank(self) -> i64 {
        self
    }
    fn lowest() -> i64 {
        -INF
    }
    fn highest() -> i64 {
        INF
    }
}

/// A triple of chances in thousandths, for the side to move: win + draw + loss = 1000.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wdl {
    pub win: u32,
    pub draw: u32,
    pub loss: u32,
}

impl Val for Wdl {
    /// The other side's view: win and loss swapped.
    fn neg(self) -> Wdl {
        Wdl { win: self.loss, draw: self.draw, loss: self.win }
    }
    /// The one scalar: win + draw/2, written 2*win + draw - 1000 so that it is an integer
    /// and so that rank(neg(v)) = -rank(v) exactly.
    fn rank(self) -> i64 {
        2 * self.win as i64 + self.draw as i64 - 1000
    }
    fn lowest() -> Wdl {
        Wdl { win: 0, draw: 0, loss: 1000 }
    }
    fn highest() -> Wdl {
        Wdl { win: 1000, draw: 0, loss: 0 }
    }
}

fn gt<V: Val>(a: V, b: V) -> bool {
    a.rank() > b.rank()
}
fn ge<V: Val>(a: V, b: V) -> bool {
    a.rank() >= b.rank()
}
fn lt<V: Val>(a: V, b: V) -> bool {
    a.rank() < b.rank()
}
fn le<V: Val>(a: V, b: V) -> bool {
    a.rank() <= b.rank()
}
/// max that keeps the first argument on a tie.
fn vmax<V: Val>(a: V, b: V) -> V {
    if gt(b, a) {
        b
    } else {
        a
    }
}
/// min that keeps the first argument on a tie.
fn vmin<V: Val>(a: V, b: V) -> V {
    if lt(b, a) {
        b
    } else {
        a
    }
}

// ---------------------------------------------------------------------------------------
// Abstract game trees and graphs
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Node<V> {
    /// Successor positions p1 ... pd, in the order the procedures take them.
    pub kids: Vec<usize>,
    /// `forcing[i]`: the edge to `kids[i]` is a forcing move (what the sources call a
    /// capture); otherwise it is quiet. Only quiescence reads this.
    pub forcing: Vec<bool>,
    /// The value of this position to the side to move in it, looked at without search.
    /// It is f(p) of [KM] when the node has no successors, Evaluate() of [CPW] and
    /// [MARS] at the horizon, and the standing value in quiescence.
    pub stat: V,
}

/// A finite acyclic graph of positions. A tree is the case where every node but the root
/// has one parent.
#[derive(Clone, Debug)]
pub struct Graph<V> {
    pub nodes: Vec<Node<V>>,
    pub root: usize,
}

impl<V: Val> Graph<V> {
    pub fn new() -> Graph<V> {
        Graph { nodes: Vec::new(), root: 0 }
    }
    pub fn add(&mut self, stat: V) -> usize {
        self.nodes.push(Node { kids: Vec::new(), forcing: Vec::new(), stat });
        self.nodes.len() - 1
    }
    pub fn link(&mut self, parent: usize, child: usize, forcing: bool) {
        self.nodes[parent].kids.push(child);
        self.nodes[parent].forcing.push(forcing);
    }
    /// A node with the given successors, all edges quiet.
    pub fn inner(&mut self, stat: V, kids: &[usize]) -> usize {
        let n = self.add(stat);
        for &k in kids {
            self.link(n, k, false);
        }
        n
    }
    /// Length of the longest path from `n` to a node without successors.
    pub fn height(&self, n: usize) -> u32 {
        fn go<V>(g: &Graph<V>, n: usize, memo: &mut Vec<Option<u32>>) -> u32 {
            if let Some(h) = memo[n] {
                return h;
            }
            let mut h = 0;
            for &k in &g.nodes[n].kids {
                h = h.max(1 + go(g, k, memo));
            }
            memo[n] = Some(h);
            h
        }
        go(self, n, &mut vec![None; self.nodes.len()])
    }
    pub fn is_tree(&self) -> bool {
        let mut indeg = vec![0u32; self.nodes.len()];
        for n in &self.nodes {
            for &k in &n.kids {
                indeg[k] += 1;
            }
        }
        indeg[self.root] == 0 && indeg.iter().all(|&d| d <= 1)
    }
    /// For a tree: the coordinates a1 a2 ... al of every node reachable from the root, in
    /// the "Dewey decimal" numbering of [KM] section 6 (the root is the empty sequence;
    /// successors are numbered from 1).
    pub fn dewey(&self) -> HashMap<usize, Vec<usize>> {
        let mut out = HashMap::new();
        let mut stack = vec![(self.root, Vec::new())];
        while let Some((n, path)) = stack.pop() {
            for (i, &k) in self.nodes[n].kids.iter().enumerate() {
                let mut p: Vec<usize> = path.clone();
                p.push(i + 1);
                stack.push((k, p));
            }
            out.insert(n, path);
        }
        out
    }
}

/// Remaining depth that never runs out: the search goes to the nodes without successors.
pub const TO_THE_END: u32 = u32::MAX;

fn dec(depth: u32) -> u32 {
    if depth == TO_THE_END {
        depth
    } else {
        depth - 1
    }
}

/// [KM] section 4: "the routine that generates all moves is modified so that sufficiently
/// deep positions are considered to be terminal".
fn succ<V>(g: &Graph<V>, p: usize, depth: u32) -> &[usize] {
    if depth == 0 {
        &[]
    } else {
        &g.nodes[p].kids
    }
}

/// What a run looked at.
#[derive(Clone, Debug)]
pub struct Trace<V> {
    /// Static values taken: terminal positions examined ([KM]), Evaluate() calls ([CPW]).
    pub leaves: u64,
    /// Times a loop over successors was left with at least one successor not examined.
    pub cutoffs: u64,
    /// Every node a procedure was called on, in order.
    pub visited: Vec<usize>,
    /// (node, value returned), in order of return.
    pub results: Vec<(usize, V)>,
}

impl<V: Val> Trace<V> {
    pub fn new() -> Trace<V> {
        Trace { leaves: 0, cutoffs: 0, visited: Vec::new(), results: Vec::new() }
    }
    fn enter(&mut self, p: usize) {
        self.visited.push(p);
    }
    fn exit(&mut self, p: usize, v: V) -> V {
        self.results.push((p, v));
        v
    }
    fn leaf(&mut self, p: usize, v: V) -> V {
        self.leaves += 1;
        self.exit(p, v)
    }
    fn cut(&mut self, i: usize, d: usize) {
        if i + 1 < d {
            self.cutoffs += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------
// THE ORACLE, part 1: Knuth and Moore's F, F1, F2 (head comment, section 1)
// ---------------------------------------------------------------------------------------

/// [KM] procedure F: the ground truth.
pub fn km_f<V: Val>(g: &Graph<V>, p: usize, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    let kids = succ(g, p, depth); //                                   KM-F:3
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          KM-F:4
    }
    let mut m = V::lowest(); //                                         KM-F:5
    for &pi in kids {
        //                                                              KM-F:6
        let t = km_f(g, pi, dec(depth), tr).neg(); //                   KM-F:7
        if gt(t, m) {
            m = t; //                                                   KM-F:8
        }
    }
    tr.exit(p, m) //                                                    KM-F:10
}

/// [KM] procedure F1 (branch and bound, no deep cutoffs).
pub fn km_f1<V: Val>(g: &Graph<V>, p: usize, bound: V, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    let kids = succ(g, p, depth); //                                   F1:3
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          F1:4
    }
    let mut m = V::lowest(); //                                         F1:5
    for (i, &pi) in kids.iter().enumerate() {
        //                                                              F1:6
        let t = km_f1(g, pi, m.neg(), dec(depth), tr).neg(); //         F1:7
        if gt(t, m) {
            m = t; //                                                   F1:8
        }
        if ge(m, bound) {
            tr.cut(i, kids.len());
            break; //                                                   F1:9
        }
    }
    tr.exit(p, m) //                                                    F1:11
}

/// [KM] procedure F2 (alpha-beta), negamax form.
pub fn km_f2<V: Val>(g: &Graph<V>, p: usize, alpha: V, beta: V, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    let kids = succ(g, p, depth); //                                   F2:3
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          F2:4
    }
    let mut m = alpha; //                                               F2:5
    for (i, &pi) in kids.iter().enumerate() {
        //                                                              F2:6
        let t = km_f2(g, pi, beta.neg(), m.neg(), dec(depth), tr).neg(); // F2:7
        if gt(t, m) {
            m = t; //                                                   F2:8
        }
        if ge(m, beta) {
            tr.cut(i, kids.len());
            break; //                                                   F2:9
        }
    }
    tr.exit(p, m) //                                                    F2:11
}

/// [KM] section 3, the minimax pair: F2 for Max to move ...
pub fn mm_f2<V: Val>(g: &Graph<V>, p: usize, alpha: V, beta: V, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    let kids = succ(g, p, depth); //                                   MM:3
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          MM:4   f(p)
    }
    let mut m = alpha; //                                               MM:5
    for (i, &pi) in kids.iter().enumerate() {
        //                                                              MM:6
        let t = mm_g2(g, pi, m, beta, dec(depth), tr); //               MM:7
        if gt(t, m) {
            m = t; //                                                   MM:8
        }
        if ge(m, beta) {
            tr.cut(i, kids.len());
            break; //                                                   MM:9
        }
    }
    tr.exit(p, m) //                                                    MM:11
}

/// ... and G2 for Min to move. Values are from Max's side: g(p) = -f(p), [KM] eq. (2).
pub fn mm_g2<V: Val>(g: &Graph<V>, p: usize, alpha: V, beta: V, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    let kids = succ(g, p, depth); //                                   MM:16
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat.neg()); //                    MM:17  g(p)
    }
    let mut m = beta; //                                                MM:18
    for (i, &pi) in kids.iter().enumerate() {
        //                                                              MM:19
        let t = mm_f2(g, pi, alpha, m, dec(depth), tr); //              MM:20
        if lt(t, m) {
            m = t; //                                                   MM:21
        }
        if le(m, alpha) {
            tr.cut(i, kids.len());
            break; //                                                   MM:22
        }
    }
    tr.exit(p, m) //                                                    MM:24 (printed "F2 := m"; ambiguity 3)
}

// ---------------------------------------------------------------------------------------
// THE ORACLE, part 2: negamax, fail-hard, fail-soft (head comment, section 2)
// ---------------------------------------------------------------------------------------

/// [CPW-N] negaMax, with [MARS] A:5 for a position without moves (ambiguity 4).
pub fn negamax<V: Val>(g: &Graph<V>, p: usize, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    if depth == 0 {
        return tr.leaf(p, g.nodes[p].stat); //                          N:2
    }
    let kids = &g.nodes[p].kids;
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          A:5
    }
    let mut max = V::lowest(); //                                       N:3
    for &c in kids {
        //                                                              N:4
        let score = negamax(g, c, dec(depth), tr).neg(); //             N:5
        if gt(score, max) {
            max = score; //                                             N:6-7
        }
    }
    tr.exit(p, max) //                                                  N:9
}

/// The same recurrence with a memo, for graphs (one value per (node, remaining depth)).
pub fn truth<V: Val>(g: &Graph<V>, p: usize, depth: u32, memo: &mut HashMap<(usize, u32), V>) -> V {
    if let Some(&v) = memo.get(&(p, depth)) {
        return v;
    }
    let kids = succ(g, p, depth);
    let v = if kids.is_empty() {
        g.nodes[p].stat
    } else {
        let mut m = V::lowest();
        for &c in kids {
            let t = truth(g, c, dec(depth), memo).neg();
            if gt(t, m) {
                m = t;
            }
        }
        m
    };
    memo.insert((p, depth), v);
    v
}

/// What stands at the horizon (remaining depth 0) of the main search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Horizon {
    /// "if ( depthleft == 0 ) return evaluate();"
    Static,
    /// "if( depthleft == 0 ) return quiesce( alpha, beta );"
    Quiesce,
}

/// [CPW-H] alpha-beta, fail-hard, negamax framework.
pub fn ab_hard<V: Val>(
    g: &Graph<V>,
    p: usize,
    mut alpha: V,
    beta: V,
    depth: u32,
    hz: Horizon,
    tr: &mut Trace<V>,
) -> V {
    if depth == 0 {
        //                                                              H:2
        return match hz {
            Horizon::Static => {
                tr.enter(p);
                tr.leaf(p, g.nodes[p].stat)
            }
            Horizon::Quiesce => quiesce_hard(g, p, alpha, beta, tr),
        };
    }
    tr.enter(p);
    let kids = &g.nodes[p].kids;
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          A:5 (ambiguity 4)
    }
    for (i, &c) in kids.iter().enumerate() {
        //                                                              H:3
        let score = ab_hard(g, c, beta.neg(), alpha.neg(), dec(depth), hz, tr).neg(); // H:4
        if ge(score, beta) {
            //                                                          H:5
            tr.cut(i, kids.len());
            return tr.exit(p, beta); //                                 H:6
        }
        if gt(score, alpha) {
            alpha = score; //                                           H:7-8
        }
    }
    tr.exit(p, alpha) //                                                H:10
}

/// [CPW-S] alpha-beta, fail-soft, negamax framework.
pub fn ab_soft<V: Val>(
    g: &Graph<V>,
    p: usize,
    mut alpha: V,
    beta: V,
    depth: u32,
    hz: Horizon,
    tr: &mut Trace<V>,
) -> V {
    if depth == 0 {
        //                                                              S:2
        return match hz {
            Horizon::Static => {
                tr.enter(p);
                tr.leaf(p, g.nodes[p].stat)
            }
            Horizon::Quiesce => quiesce_soft(g, p, alpha, beta, tr),
        };
    }
    tr.enter(p);
    let kids = &g.nodes[p].kids;
    if kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          A:5 (ambiguity 4)
    }
    let mut best_value = V::lowest(); //                                S:3
    for (i, &c) in kids.iter().enumerate() {
        //                                                              S:4
        let score = ab_soft(g, c, beta.neg(), alpha.neg(), dec(depth), hz, tr).neg(); // S:5
        if gt(score, best_value) {
            //                                                          S:6
            best_value = score; //                                      S:8
            if gt(score, alpha) {
                alpha = score; //                                       S:9-10
            }
        }
        if ge(score, beta) {
            //                                                          S:12
            tr.cut(i, kids.len());
            return tr.exit(p, best_value); //                           S:13
        }
    }
    tr.exit(p, best_value) //                                           S:15
}

/// [MARS] figure 1, function AB: the other published fail-soft form.
pub fn ab_marsland<V: Val>(g: &Graph<V>, p: usize, alpha: V, beta: V, depth: u32, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    if depth == 0 {
        return tr.leaf(p, g.nodes[p].stat); //                          A:3
    }
    let posn = &g.nodes[p].kids; //                                     A:4
    if posn.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          A:5
    }
    let mut score = V::lowest(); //                                     A:6
    for (j, &c) in posn.iter().enumerate() {
        //                                                              A:7
        let value = ab_marsland(g, c, beta.neg(), vmax(alpha, score).neg(), dec(depth), tr).neg(); // A:9
        if gt(value, score) {
            score = value; //                                           A:10
        }
        if ge(score, beta) {
            tr.cut(j, posn.len());
            break; //                                                   A:12
        }
    }
    tr.exit(p, score) //                                                A:15
}

// ---------------------------------------------------------------------------------------
// THE ORACLE, part 3: quiescence with the standing value (head comment, section 3)
// ---------------------------------------------------------------------------------------

fn forcing_kids<V>(g: &Graph<V>, p: usize) -> Vec<usize> {
    let n = &g.nodes[p];
    n.kids.iter().zip(n.forcing.iter()).filter(|(_, &f)| f).map(|(&k, _)| k).collect()
}

/// [CPW-Q] Quiesce, as printed (fail-soft).
pub fn quiesce_soft<V: Val>(g: &Graph<V>, p: usize, mut alpha: V, beta: V, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    tr.leaves += 1;
    let static_eval = g.nodes[p].stat; //                               Q:2
    let mut best_value = static_eval; //                                Q:4
    if ge(best_value, beta) {
        return tr.exit(p, best_value); //                               Q:5-6
    }
    if gt(best_value, alpha) {
        alpha = best_value; //                                          Q:7-8
    }
    let caps = forcing_kids(g, p);
    for (i, &c) in caps.iter().enumerate() {
        //                                                              Q:9
        let score = quiesce_soft(g, c, beta.neg(), alpha.neg(), tr).neg(); // Q:11
        if ge(score, beta) {
            tr.cut(i, caps.len());
            return tr.exit(p, score); //                                Q:13-14
        }
        if gt(score, best_value) {
            best_value = score; //                                      Q:15-16
        }
        if gt(score, alpha) {
            alpha = score; //                                           Q:17-18
        }
    }
    tr.exit(p, best_value) //                                           Q:20
}

/// The fail-hard form of the same, from the sentence of [CPW-Q] "Standing Pat": "we can
/// return the stand pat score (fail-soft) or beta (fail-hard) as a lower bound".
pub fn quiesce_hard<V: Val>(g: &Graph<V>, p: usize, mut alpha: V, beta: V, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    tr.leaves += 1;
    let static_eval = g.nodes[p].stat; //                               Q:2
    if ge(static_eval, beta) {
        return tr.exit(p, beta); //                                     Q:5-6, hard
    }
    if gt(static_eval, alpha) {
        alpha = static_eval; //                                         Q:7-8
    }
    let caps = forcing_kids(g, p);
    for (i, &c) in caps.iter().enumerate() {
        //                                                              Q:9
        let score = quiesce_hard(g, c, beta.neg(), alpha.neg(), tr).neg(); // Q:11
        if ge(score, beta) {
            tr.cut(i, caps.len());
            return tr.exit(p, beta); //                                 Q:13-14, hard
        }
        if gt(score, alpha) {
            alpha = score; //                                           Q:17-18
        }
    }
    tr.exit(p, alpha) //                                                Q:20, hard
}

/// The definition tested in check (iv), without a window:
/// Q(p) = max( stat(p), max over forcing successors c of -Q(c) ).
pub fn quiesce_minimax<V: Val>(g: &Graph<V>, p: usize, tr: &mut Trace<V>) -> V {
    tr.enter(p);
    tr.leaves += 1;
    let mut best = g.nodes[p].stat;
    for c in forcing_kids(g, p) {
        let s = quiesce_minimax(g, c, tr).neg();
        if gt(s, best) {
            best = s;
        }
    }
    tr.exit(p, best)
}

/// The same definition said a second, independent way: the graph restricted to its
/// forcing edges, with one more successor at every node, a terminal position that stands
/// for "stop here" and is worth -stat(p) to the side then to move (so stat(p) to the side
/// that stopped). Plain minimax ([KM] procedure F) of that graph is Q.
pub fn stop_option_graph<V: Val>(g: &Graph<V>) -> Graph<V> {
    let mut out: Graph<V> = Graph::new();
    for n in &g.nodes {
        out.add(n.stat);
    }
    out.root = g.root;
    for p in 0..g.nodes.len() {
        let stop = out.add(g.nodes[p].stat.neg());
        out.link(p, stop, true);
        for c in forcing_kids(g, p) {
            out.link(p, c, true);
        }
    }
    out
}

/// Depth-limited minimax whose horizon value is Q: the ground truth for a main search
/// that calls quiescence at depth 0.
pub fn negamax_q<V: Val>(g: &Graph<V>, p: usize, depth: u32) -> V {
    let kids = &g.nodes[p].kids;
    if depth == 0 {
        return quiesce_minimax(g, p, &mut Trace::new());
    }
    if kids.is_empty() {
        return g.nodes[p].stat;
    }
    let mut m = V::lowest();
    for &c in kids {
        let t = negamax_q(g, c, dec(depth)).neg();
        if gt(t, m) {
            m = t;
        }
    }
    m
}

// ---------------------------------------------------------------------------------------
// THE ORACLE, part 4: the transposition table and iterative deepening (section 4)
// ---------------------------------------------------------------------------------------

/// "Is the score an upper bound, a lower bound or a true score?" [MARS] table 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flag {
    Exact,
    Lower,
    Upper,
}

/// [MARS] table 1 without the lock (the key here is the node itself, so no two positions
/// share an entry): Move, Score, Flag, Height.
#[derive(Clone, Copy, Debug)]
pub struct Entry<V> {
    pub depth: u32,
    pub flag: Flag,
    pub value: V,
    /// Index into the node's successors.
    pub best: Option<usize>,
}

pub type Table<V> = HashMap<usize, Entry<V>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// [WIKI-N] W3:4-10 and [CPW-TT]: the entry only ends the search of the node.
    CutoffOnly,
    /// [MARS] M7:6-15: a bound entry narrows the window first.
    Narrow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthRule {
    /// As published: "ttEntry.depth >= depth", "height >= depth".
    AtLeast,
    /// Not published; see ambiguity 11.
    Equal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replace {
    /// [WIKI-N] W3:30 stores without a condition ([CPW-TT] "Always Replace").
    Always,
    /// [MARS] M7:36 "IF (height <= depth) THEN Store".
    DeeperOrEqual,
}

#[derive(Clone, Copy, Debug)]
pub struct TtOptions {
    pub probe: Probe,
    pub depth_rule: DepthRule,
    pub replace: Replace,
    /// [MARS] M7:17-19, [CPW-TT] "Hash Move": the entry's move is tried first.
    pub hash_move_first: bool,
}

impl TtOptions {
    pub fn published() -> TtOptions {
        TtOptions { probe: Probe::CutoffOnly, depth_rule: DepthRule::AtLeast, replace: Replace::Always, hash_move_first: true }
    }
}

/// [WIKI-N] negamax with alpha-beta and a transposition table (fail-soft), with the best
/// move kept and tried first as in [MARS] figure 7.
pub fn ab_tt<V: Val>(
    g: &Graph<V>,
    p: usize,
    mut alpha: V,
    mut beta: V,
    depth: u32,
    tt: &mut Table<V>,
    o: &TtOptions,
    tr: &mut Trace<V>,
) -> V {
    tr.enter(p);
    let entry = tt.get(&p).copied(); //                                 W3:3   M7:2
    if let Some(e) = entry {
        let usable = match o.depth_rule {
            DepthRule::AtLeast => e.depth >= depth, //                  W3:4   M7:6
            DepthRule::Equal => e.depth == depth,
        };
        if usable {
            match o.probe {
                Probe::CutoffOnly => {
                    if e.flag == Flag::Exact {
                        return tr.exit(p, e.value); //                  W3:5-6
                    } else if e.flag == Flag::Lower && ge(e.value, beta) {
                        return tr.exit(p, e.value); //                  W3:7-8
                    } else if e.flag == Flag::Upper && le(e.value, alpha) {
                        return tr.exit(p, e.value); //                  W3:9-10
                    }
                }
                Probe::Narrow => {
                    if e.flag == Flag::Exact {
                        return tr.exit(p, e.value); //                  M7:7-8
                    }
                    if e.flag == Flag::Lower {
                        alpha = vmax(alpha, e.value); //                M7:9-10
                    }
                    if e.flag == Flag::Upper {
                        beta = vmin(beta, e.value); //                  M7:11-12
                    }
                    if ge(alpha, beta) {
                        return tr.exit(p, e.value); //                  M7:13-14
                    }
                }
            }
        }
    }
    let alpha_orig = alpha; //                                          W3:2 (after M7's narrowing; ambiguity 12)
    let kids = &g.nodes[p].kids;
    if depth == 0 || kids.is_empty() {
        return tr.leaf(p, g.nodes[p].stat); //                          W3:11-12
    }
    let mut order: Vec<usize> = (0..kids.len()).collect(); //           W3:13
    if o.hash_move_first {
        if let Some(Entry { best: Some(b), .. }) = entry {
            if b < order.len() {
                order.remove(b);
                order.insert(0, b); //                                  W3:14  M7:17-19
            }
        }
    }
    let mut value = V::lowest(); //                                     W3:15
    let mut best = None;
    for (i, &j) in order.iter().enumerate() {
        //                                                              W3:16
        let t = ab_tt(g, kids[j], beta.neg(), alpha.neg(), dec(depth), tt, o, tr).neg(); // W3:17
        if gt(t, value) {
            value = t; //                                               W3:17 (the max)
            best = Some(j); //                                          M7:28
        }
        alpha = vmax(alpha, value); //                                  W3:18
        if ge(alpha, beta) {
            tr.cut(i, order.len());
            break; //                                                   W3:19-20
        }
    }
    let flag = if le(value, alpha_orig) {
        Flag::Upper //                                                  W3:22-23
    } else if ge(value, beta) {
        Flag::Lower //                                                  W3:24-25
    } else {
        Flag::Exact //                                                  W3:26-27
    };
    let store = match o.replace {
        Replace::Always => true,
        Replace::DeeperOrEqual => tt.get(&p).map_or(true, |e| e.depth <= depth), // M7:36
    };
    if store {
        tt.insert(p, Entry { depth, flag, value, best }); //            W3:21, 28-30
    }
    tr.exit(p, value) //                                                W3:31
}

#[derive(Clone, Debug)]
pub struct Iteration<V> {
    pub depth: u32,
    pub value: V,
    pub leaves: u64,
    /// The root's best successor (index) as the table has it after this iteration.
    pub best: Option<usize>,
}

/// [KORF] section 4 / [CPW-ID] "How it Works": a search to depth one, then to depth two,
/// and so on; the table is kept from one iteration to the next ([CPW-ID], [MARS] 3.4).
pub fn iterative_deepening<V: Val>(g: &Graph<V>, max_depth: u32, o: &TtOptions, tt: &mut Table<V>) -> Vec<Iteration<V>> {
    let mut out = Vec::new();
    for depth in 1..=max_depth {
        //                                                              ID:1-3
        let mut tr = Trace::new();
        let value = ab_tt(g, g.root, V::lowest(), V::highest(), depth, tt, o, &mut tr);
        let best = tt.get(&g.root).and_then(|e| e.best);
        out.push(Iteration { depth, value, leaves: tr.leaves, best });
    }
    out
}

/// Every entry of the table says something true of its node at its own depth.
pub fn check_table<V: Val>(g: &Graph<V>, tt: &Table<V>, memo: &mut HashMap<(usize, u32), V>) -> Result<(), String> {
    for (&n, e) in tt.iter() {
        let t = truth(g, n, e.depth, memo);
        let ok = match e.flag {
            Flag::Exact => e.value.rank() == t.rank(),
            Flag::Lower => le(e.value, t),
            Flag::Upper => ge(e.value, t),
        };
        if !ok {
            return Err(format!("entry of node {n}: {:?} {:?} at depth {}, the true value is {:?}", e.flag, e.value, e.depth, t));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// The statements checked (head comment, section 5)
// ---------------------------------------------------------------------------------------

/// [KM] conditions (9), word for word, for a returned value `r` and the true value `f`.
pub fn check_km9<V: Val>(r: V, f: V, alpha: V, beta: V) -> Result<(), String> {
    if le(f, alpha) && !le(r, alpha) {
        return Err(format!("(9) F = {f:?} <= alpha = {alpha:?} but the result {r:?} is above alpha"));
    }
    if lt(alpha, f) && lt(f, beta) && r.rank() != f.rank() {
        return Err(format!("(9) alpha = {alpha:?} < F = {f:?} < beta = {beta:?} but the result is {r:?}"));
    }
    if ge(f, beta) && !ge(r, beta) {
        return Err(format!("(9) F = {f:?} >= beta = {beta:?} but the result {r:?} is below beta"));
    }
    Ok(())
}

/// Fail-hard: (9) and "Alpha <= Score <= Beta" [CPW-FH]; together the result is F
/// clamped into the window.
pub fn check_hard<V: Val>(r: V, f: V, alpha: V, beta: V) -> Result<(), String> {
    check_km9(r, f, alpha, beta)?;
    if lt(r, alpha) || gt(r, beta) {
        return Err(format!("fail-hard: the result {r:?} is outside [{alpha:?}, {beta:?}]"));
    }
    Ok(())
}

/// Fail-soft: (9), and a result at or outside the window is a bound on F from that side.
pub fn check_soft<V: Val>(r: V, f: V, alpha: V, beta: V) -> Result<(), String> {
    check_km9(r, f, alpha, beta)?;
    if le(r, alpha) && !le(f, r) {
        return Err(format!("fail-soft: the result {r:?} <= alpha = {alpha:?} is not an upper bound of F = {f:?}"));
    }
    if ge(r, beta) && !ge(f, r) {
        return Err(format!("fail-soft: the result {r:?} >= beta = {beta:?} is not a lower bound of F = {f:?}"));
    }
    Ok(())
}

/// [KM] conditions (6) for F1.
pub fn check_km6<V: Val>(r: V, f: V, bound: V) -> Result<(), String> {
    if lt(f, bound) && r.rank() != f.rank() {
        return Err(format!("(6) F = {f:?} < bound = {bound:?} but F1 = {r:?}"));
    }
    if ge(f, bound) && !ge(r, bound) {
        return Err(format!("(6) F = {f:?} >= bound = {bound:?} but F1 = {r:?} is below the bound"));
    }
    Ok(())
}

/// [KM] section 6: "Let us call position a1 ... al critical if ai = 1 for all even values
/// of i or for all odd values of i."
pub fn is_critical(a: &[usize]) -> bool {
    let even_ok = a.iter().enumerate().all(|(k, &x)| (k + 1) % 2 != 0 || x == 1);
    let odd_ok = a.iter().enumerate().all(|(k, &x)| (k + 1) % 2 != 1 || x == 1);
    even_ok || odd_ok
}

/// [KM] (13) and (17): d^floor(l/2) + d^ceil(l/2) - 1.
pub fn minimal_count(d: u64, l: u32) -> u64 {
    d.pow(l / 2) + d.pow((l + 1) / 2) - 1
}

// ---------------------------------------------------------------------------------------
// A seeded generator of random trees and graphs
// ---------------------------------------------------------------------------------------

/// splitmix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) ^ 0x9E3779B97F4A7C15)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
}

/// A value type the generator can draw.
pub trait Sample: Val {
    fn sample(r: &mut Rng, span: i64) -> Self;
}

impl Sample for i64 {
    fn sample(r: &mut Rng, span: i64) -> i64 {
        r.range(-span, span)
    }
}

impl Sample for Wdl {
    /// Steps of 1000/min(span, 10) thousandths, so that small spans give many equal scores.
    fn sample(r: &mut Rng, span: i64) -> Wdl {
        let steps = span.clamp(1, 10) as u64;
        let unit = 1000 / steps as u32;
        let w = r.below(steps + 1) as u32;
        let d = r.below(steps + 1 - w as u64) as u32;
        let win = w * unit;
        let draw = d * unit;
        Wdl { win, draw, loss: 1000 - win - draw }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    pub max_depth: u32,
    pub max_kids: u64,
    /// Chance in percent that a node below the root is given no successors early.
    pub leaf_pct: u64,
    pub span: i64,
    /// Chance in percent that an edge is forcing.
    pub forcing_pct: u64,
}

pub fn params_for(seed: u64) -> GenParams {
    GenParams {
        max_depth: 1 + (seed % 5) as u32,
        max_kids: 1 + (seed / 5) % 4,
        leaf_pct: [0, 15, 30][((seed / 20) % 3) as usize],
        span: [1, 3, 10, 1000][((seed / 60) % 4) as usize],
        forcing_pct: [20, 50, 80][((seed / 240) % 3) as usize],
    }
}

fn gen_tree<V: Sample>(g: &mut Graph<V>, r: &mut Rng, p: &GenParams, depth: u32) -> usize {
    let n = g.add(V::sample(r, p.span));
    if depth < p.max_depth && !(depth > 0 && r.below(100) < p.leaf_pct) {
        let k = 1 + r.below(p.max_kids);
        for _ in 0..k {
            let c = gen_tree(g, r, p, depth + 1);
            let f = r.below(100) < p.forcing_pct;
            g.link(n, c, f);
        }
    }
    n
}

pub fn random_tree<V: Sample>(seed: u64, p: &GenParams) -> Graph<V> {
    let mut g = Graph::new();
    let mut r = Rng::new(seed);
    g.root = gen_tree(&mut g, &mut r, p, 0);
    g
}

/// A graph in layers: a node of layer k has successors only in layer k+1, so every path
/// from the root to a node has the same length and nodes are shared (transpositions).
pub fn random_layered_dag<V: Sample>(seed: u64, p: &GenParams) -> Graph<V> {
    let mut g: Graph<V> = Graph::new();
    let mut r = Rng::new(seed ^ 0xA5A5_0001);
    let mut layers: Vec<Vec<usize>> = vec![vec![g.add(V::sample(&mut r, p.span))]];
    for _ in 0..p.max_depth {
        let width = 1 + r.below(4);
        let layer: Vec<usize> = (0..width).map(|_| g.add(V::sample(&mut r, p.span))).collect();
        layers.push(layer);
    }
    for k in 0..layers.len() - 1 {
        for &n in &layers[k] {
            if k > 0 && r.below(100) < p.leaf_pct {
                continue;
            }
            let want = 1 + r.below(p.max_kids.max(2)) as usize;
            let mut pool = layers[k + 1].clone();
            for _ in 0..want.min(pool.len()) {
                let c = pool.remove(r.below(pool.len() as u64) as usize);
                let f = r.below(100) < p.forcing_pct;
                g.link(n, c, f);
            }
        }
    }
    g.root = 0;
    g
}

/// A graph without layers: a node may be reached by paths of different lengths.
pub fn random_dag<V: Sample>(seed: u64, p: &GenParams) -> Graph<V> {
    let mut g: Graph<V> = Graph::new();
    let mut r = Rng::new(seed ^ 0x5A5A_0002);
    let n = 4 + r.below(10) as usize;
    for _ in 0..n {
        g.add(V::sample(&mut r, p.span));
    }
    for i in 0..n - 1 {
        if i > 0 && r.below(100) < p.leaf_pct {
            continue;
        }
        let mut pool: Vec<usize> = (i + 1..n).collect();
        let want = 1 + r.below(3) as usize;
        for _ in 0..want.min(pool.len()) {
            let c = pool.remove(r.below(pool.len() as u64) as usize);
            let f = r.below(100) < p.forcing_pct;
            g.link(i, c, f);
        }
    }
    g.root = 0;
    g
}

/// A window alpha < beta, sometimes open on a side.
pub fn random_window<V: Sample>(r: &mut Rng, span: i64) -> (V, V) {
    for _ in 0..64 {
        let a = if r.below(5) == 0 { V::lowest() } else { V::sample(r, span + 1) };
        let b = if r.below(5) == 0 { V::highest() } else { V::sample(r, span + 1) };
        if lt(a, b) {
            return (a, b);
        }
    }
    (V::lowest(), V::highest())
}

/// A uniform tree of degree d and height h ([KM] section 6: "every position on levels
/// 0, 1, ..., h-1 has exactly d successors, and every position on level h is terminal"),
/// terminal values taken left to right from `leaf`.
pub fn uniform_tree(d: usize, h: u32, leaf: &mut dyn FnMut(usize) -> i64) -> Graph<i64> {
    fn build(g: &mut Graph<i64>, d: usize, h: u32, count: &mut usize, leaf: &mut dyn FnMut(usize) -> i64) -> usize {
        if h == 0 {
            let v = leaf(*count);
            *count += 1;
            return g.add(v);
        }
        let n = g.add(0);
        for _ in 0..d {
            let c = build(g, d, h - 1, count, leaf);
            g.link(n, c, false);
        }
        n
    }
    let mut g = Graph::new();
    let mut count = 0;
    g.root = build(&mut g, d, h, &mut count, leaf);
    g
}

/// Reorders successors so that the first successor of every position is optimum, [KM]
/// (12): F(p) = -F(p1). The other successors keep their order.
pub fn best_move_first<V: Val>(g: &mut Graph<V>) {
    let mut memo = HashMap::new();
    for n in 0..g.nodes.len() {
        if g.nodes[n].kids.is_empty() {
            continue;
        }
        let mut best = 0;
        let mut best_rank = i64::MAX;
        for (i, &k) in g.nodes[n].kids.iter().enumerate() {
            let r = truth(g, k, TO_THE_END, &mut memo).rank();
            if r < best_rank {
                best_rank = r;
                best = i;
            }
        }
        let k = g.nodes[n].kids.remove(best);
        g.nodes[n].kids.insert(0, k);
        let f = g.nodes[n].forcing.remove(best);
        g.nodes[n].forcing.insert(0, f);
    }
}

// ---------------------------------------------------------------------------------------
// HOW ANOTHER IMPLEMENTATION IS CHECKED AGAINST THIS (head comment, section 8)
// ---------------------------------------------------------------------------------------

/// What the implementation says its returned values mean outside the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Returns {
    /// Only [KM] conditions (9).
    KnuthMoore,
    /// (9) and alpha <= result <= beta.
    FailHard,
    /// (9) and: a result <= alpha is an upper bound of the true value, a result >= beta a
    /// lower bound.
    FailSoft,
}

#[derive(Clone, Copy, Debug)]
pub struct Answer<V> {
    pub value: V,
    /// Static values taken, if the implementation counts them.
    pub leaves: Option<u64>,
}

/// The adapter another implementation fills in. All values are for the side to move at
/// the root. `depth` is the remaining depth of the main search (`TO_THE_END` = no limit);
/// at remaining depth 0, and at a node without successors, the value is `stat`.
pub trait SearchUnderTest<V: Val> {
    fn name(&self) -> String;
    fn returns(&self) -> Returns;
    /// Checks (i), (ii), (v): the search of `g` from its root with the window
    /// (alpha, beta), alpha < beta, all edges followed, the static value at the horizon.
    fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V>;
    /// Check (iii): iterative deepening from depth 1 to `max_depth` with the full window
    /// and the implementation's table kept between iterations (and empty at the start);
    /// the root value of every iteration, in order.
    fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V>;
    /// True if a table entry searched deeper than now asked may stand in for the value
    /// (the published rule). Check (iii) then runs only on trees and layered graphs.
    fn uses_deeper_entries(&self) -> bool {
        true
    }
    /// Check (iv): quiescence from the root with the window (alpha, beta): forcing edges
    /// only, no depth limit, the side to move may stop at any node for `stat`.
    fn quiesce(&mut self, g: &Graph<V>, alpha: V, beta: V) -> Answer<V>;
}

#[derive(Clone, Debug, Default)]
pub struct HarnessReport {
    pub graphs: u64,
    pub full_window_searches: u64,
    pub windowed_searches: u64,
    pub deepening_values: u64,
    pub quiescence_searches: u64,
}

fn check_returns<V: Val>(kind: Returns, r: V, f: V, alpha: V, beta: V, root_is_static: bool) -> Result<(), String> {
    match kind {
        Returns::KnuthMoore => check_km9(r, f, alpha, beta),
        Returns::FailSoft => check_soft(r, f, alpha, beta),
        // A static root is returned as it is by [CPW-H] H:2 and clamped by [CPW-FH]
        // (ambiguity 6): both are let through.
        Returns::FailHard if root_is_static => check_km9(r, f, alpha, beta),
        Returns::FailHard => check_hard(r, f, alpha, beta),
    }
}

/// Checks (i) to (v) for one graph. `layered`: every path from the root to a node has
/// the same length (true of a tree).
pub fn check_graph<V: Sample>(
    imp: &mut dyn SearchUnderTest<V>,
    g: &Graph<V>,
    layered: bool,
    span: i64,
    r: &mut Rng,
    rep: &mut HarnessReport,
) -> Result<(), String> {
    let root = g.root;
    let h = g.height(root);
    let tree = g.is_tree();
    let kind = imp.returns();
    let mut memo = HashMap::new();
    let mut depths: Vec<u32> = (1..=h + 1).collect();
    depths.push(TO_THE_END);
    for &d in &depths {
        let f = truth(g, root, d, &mut memo);
        // (i)
        let a = imp.search(g, V::lowest(), V::highest(), d);
        if a.value.rank() != f.rank() {
            return Err(format!("(i) depth {d}: full window gives {:?}, minimax gives {f:?}", a.value));
        }
        rep.full_window_searches += 1;
        // (v)
        if tree {
            let mut tr = Trace::new();
            negamax(g, root, d, &mut tr);
            if let Some(l) = a.leaves {
                if l > tr.leaves {
                    return Err(format!("(v) depth {d}: {l} static values taken, minimax takes {}", tr.leaves));
                }
            }
        }
        // (ii)
        let root_is_static = g.nodes[root].kids.is_empty();
        for _ in 0..4 {
            let (alpha, beta) = random_window::<V>(r, span);
            let a = imp.search(g, alpha, beta, d);
            check_returns(kind, a.value, f, alpha, beta, root_is_static)
                .map_err(|e| format!("(ii) depth {d}, window ({alpha:?}, {beta:?}): {e}"))?;
            rep.windowed_searches += 1;
        }
    }
    // (iii)
    if layered || !imp.uses_deeper_entries() {
        let got = imp.deepen(g, h + 1);
        if got.len() != (h + 1) as usize {
            return Err(format!("(iii) {} values for {} iterations", got.len(), h + 1));
        }
        for (k, v) in got.iter().enumerate() {
            let d = k as u32 + 1;
            let f = truth(g, root, d, &mut memo);
            if v.rank() != f.rank() {
                return Err(format!("(iii) iteration to depth {d} gives {v:?}, depth-limited minimax gives {f:?}"));
            }
            rep.deepening_values += 1;
        }
    }
    // (iv)
    let q = quiesce_minimax(g, root, &mut Trace::new());
    let a = imp.quiesce(g, V::lowest(), V::highest());
    if a.value.rank() != q.rank() {
        return Err(format!("(iv) quiescence with the full window gives {:?}, the definition gives {q:?}", a.value));
    }
    if lt(a.value, g.nodes[root].stat) {
        return Err(format!("(iv) quiescence value {:?} is below the standing value {:?}", a.value, g.nodes[root].stat));
    }
    rep.quiescence_searches += 1;
    for _ in 0..4 {
        let (alpha, beta) = random_window::<V>(r, span);
        let a = imp.quiesce(g, alpha, beta);
        check_returns(kind, a.value, q, alpha, beta, false)
            .map_err(|e| format!("(iv) quiescence, window ({alpha:?}, {beta:?}): {e}"))?;
        rep.quiescence_searches += 1;
    }
    rep.graphs += 1;
    Ok(())
}

/// Runs the checks over `extra` (named graphs given by the caller, taken as not layered
/// unless they are trees) and, for every seed, one random tree, one layered graph and
/// one graph without layers.
pub fn check_under_test<V: Sample>(
    imp: &mut dyn SearchUnderTest<V>,
    extra: &[(String, Graph<V>)],
    seeds: std::ops::Range<u64>,
) -> Result<HarnessReport, String> {
    let mut rep = HarnessReport::default();
    let name = imp.name();
    let mut r = Rng::new(0xC0FFEE);
    for (label, g) in extra {
        check_graph(imp, g, g.is_tree(), 10, &mut r, &mut rep).map_err(|e| format!("{name}: '{label}': {e}"))?;
    }
    for seed in seeds {
        let p = params_for(seed);
        let g: Graph<V> = random_tree(seed, &p);
        check_graph(imp, &g, true, p.span, &mut r, &mut rep).map_err(|e| format!("{name}: tree, seed {seed}: {e}"))?;
        let g: Graph<V> = random_layered_dag(seed, &p);
        check_graph(imp, &g, true, p.span, &mut r, &mut rep).map_err(|e| format!("{name}: layered graph, seed {seed}: {e}"))?;
        let g: Graph<V> = random_dag(seed, &p);
        check_graph(imp, &g, false, p.span, &mut r, &mut rep).map_err(|e| format!("{name}: graph, seed {seed}: {e}"))?;
    }
    Ok(rep)
}

/// The oracle behind the adapter: the harness must accept it.
pub struct OracleAdapter {
    pub kind: Returns,
    pub opts: TtOptions,
}

impl<V: Val> SearchUnderTest<V> for OracleAdapter {
    fn name(&self) -> String {
        format!("oracle {:?} {:?}", self.kind, self.opts)
    }
    fn returns(&self) -> Returns {
        self.kind
    }
    fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V> {
        let mut tr = Trace::new();
        let value = match self.kind {
            Returns::KnuthMoore => km_f2(g, g.root, alpha, beta, depth, &mut tr),
            Returns::FailHard => ab_hard(g, g.root, alpha, beta, depth, Horizon::Static, &mut tr),
            Returns::FailSoft => ab_soft(g, g.root, alpha, beta, depth, Horizon::Static, &mut tr),
        };
        Answer { value, leaves: Some(tr.leaves) }
    }
    fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V> {
        let mut tt = Table::new();
        iterative_deepening(g, max_depth, &self.opts, &mut tt).iter().map(|it| it.value).collect()
    }
    fn uses_deeper_entries(&self) -> bool {
        self.opts.depth_rule == DepthRule::AtLeast
    }
    fn quiesce(&mut self, g: &Graph<V>, alpha: V, beta: V) -> Answer<V> {
        let mut tr = Trace::new();
        let value = match self.kind {
            Returns::FailHard => quiesce_hard(g, g.root, alpha, beta, &mut tr),
            _ => quiesce_soft(g, g.root, alpha, beta, &mut tr),
        };
        Answer { value, leaves: Some(tr.leaves) }
    }
}

// ---------------------------------------------------------------------------------------
// Three deliberately wrong solvers
// ---------------------------------------------------------------------------------------

/// WRONG 1: says fail-soft, but when no move raises alpha it returns the lowest value
/// instead of the best value found. It satisfies [KM] (9), so its full-window values are
/// right; its fail-low results are not upper bounds. Check (ii) must reject it.
pub struct WrongLowestOnFailLow;

fn wrong_lowest<V: Val>(g: &Graph<V>, p: usize, mut alpha: V, beta: V, depth: u32) -> V {
    let kids = succ(g, p, depth);
    if kids.is_empty() {
        return g.nodes[p].stat;
    }
    let mut raised = false;
    for &c in kids {
        let s = wrong_lowest(g, c, beta.neg(), alpha.neg(), dec(depth)).neg();
        if ge(s, beta) {
            return s;
        }
        if gt(s, alpha) {
            alpha = s;
            raised = true;
        }
    }
    if raised {
        alpha
    } else {
        V::lowest()
    }
}

impl<V: Val> SearchUnderTest<V> for WrongLowestOnFailLow {
    fn name(&self) -> String {
        "wrong: lowest value on fail-low".to_string()
    }
    fn returns(&self) -> Returns {
        Returns::FailSoft
    }
    fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V> {
        Answer { value: wrong_lowest(g, g.root, alpha, beta, depth), leaves: None }
    }
    fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.deepen(g, max_depth)
    }
    fn quiesce(&mut self, g: &Graph<V>, alpha: V, beta: V) -> Answer<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.quiesce(g, alpha, beta)
    }
}

/// WRONG 2: quiescence that must make a forcing move when there is one (no standing
/// value unless there is nothing to play). Check (iv) must reject it.
pub struct WrongNoStandPat;

fn wrong_quiesce<V: Val>(g: &Graph<V>, p: usize) -> V {
    let caps = forcing_kids(g, p);
    if caps.is_empty() {
        return g.nodes[p].stat;
    }
    let mut best = V::lowest();
    for c in caps {
        let s = wrong_quiesce(g, c).neg();
        if gt(s, best) {
            best = s;
        }
    }
    best
}

impl<V: Val> SearchUnderTest<V> for WrongNoStandPat {
    fn name(&self) -> String {
        "wrong: quiescence without the standing value".to_string()
    }
    fn returns(&self) -> Returns {
        Returns::FailSoft
    }
    fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.search(g, alpha, beta, depth)
    }
    fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.deepen(g, max_depth)
    }
    fn quiesce(&mut self, g: &Graph<V>, _alpha: V, _beta: V) -> Answer<V> {
        Answer { value: wrong_quiesce(g, g.root), leaves: None }
    }
}

/// WRONG 3: a table that keeps the value and the depth but not the kind of bound, and
/// takes every entry of enough depth for the true value. Check (iii) must reject it on
/// a graph with transpositions.
pub struct WrongTableForgetsBound;

fn wrong_tt<V: Val>(g: &Graph<V>, p: usize, mut alpha: V, beta: V, depth: u32, tt: &mut HashMap<usize, (u32, V)>) -> V {
    if let Some(&(d, v)) = tt.get(&p) {
        if d >= depth {
            return v;
        }
    }
    let kids = succ(g, p, depth);
    if kids.is_empty() {
        return g.nodes[p].stat;
    }
    let mut best = V::lowest();
    for &c in kids {
        let s = wrong_tt(g, c, beta.neg(), alpha.neg(), dec(depth), tt).neg();
        if gt(s, best) {
            best = s;
        }
        alpha = vmax(alpha, best);
        if ge(alpha, beta) {
            break;
        }
    }
    tt.insert(p, (depth, best));
    best
}

impl<V: Val> SearchUnderTest<V> for WrongTableForgetsBound {
    fn name(&self) -> String {
        "wrong: table without the kind of bound".to_string()
    }
    fn returns(&self) -> Returns {
        Returns::FailSoft
    }
    fn search(&mut self, g: &Graph<V>, alpha: V, beta: V, depth: u32) -> Answer<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.search(g, alpha, beta, depth)
    }
    fn deepen(&mut self, g: &Graph<V>, max_depth: u32) -> Vec<V> {
        let mut tt = HashMap::new();
        (1..=max_depth).map(|d| wrong_tt(g, g.root, V::lowest(), V::highest(), d, &mut tt)).collect()
    }
    fn quiesce(&mut self, g: &Graph<V>, alpha: V, beta: V) -> Answer<V> {
        OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() }.quiesce(g, alpha, beta)
    }
}

// ---------------------------------------------------------------------------------------
// Trees: the figures of the sources, and hand-made ones
// ---------------------------------------------------------------------------------------

/// [KM] figure 1: "three successors, each of which has three successors, etc., until we
/// get to 3^4 = 81 positions possible after four moves; and these 81 positions have been
/// assigned 'random' values according to the first 81 digits of pi."
const PI_81: &str = "314159265358979323846264338327950288419716939937510582097494459230781640628620899";

fn km_figure_1() -> Graph<i64> {
    let digits: Vec<i64> = PI_81.bytes().map(|b| (b - b'0') as i64).collect();
    assert_eq!(digits.len(), 81);
    uniform_tree(3, 4, &mut |i| digits[i])
}

/// Nodes of a tree on one level, left to right.
fn level_nodes<V: Val>(g: &Graph<V>, level: usize) -> Vec<usize> {
    let d = g.dewey();
    let mut v: Vec<(&Vec<usize>, usize)> = d.iter().filter(|(_, p)| p.len() == level).map(|(&n, p)| (p, n)).collect();
    v.sort();
    v.into_iter().map(|(_, n)| n).collect()
}

fn result_of<V: Val>(tr: &Trace<V>, n: usize) -> Option<V> {
    tr.results.iter().find(|(m, _)| *m == n).map(|&(_, v)| v)
}

/// [KM] figure 4, left: perfectly ordered. Terminal values f read off the figure:
/// root -> { -4, X }, X -> { Y, 3 }, Y -> { -2, -1 }.
fn km_figure_4_left() -> Graph<i64> {
    let mut g = Graph::new();
    let a = g.add(-4);
    let y1 = g.add(-2);
    let y2 = g.add(-1);
    let y = g.inner(0, &[y1, y2]);
    let b = g.add(3);
    let x = g.inner(0, &[y, b]);
    g.root = g.inner(0, &[a, x]);
    g
}

/// [KM] figure 4, right: the same tree with successors in another order:
/// root -> { -4, X }, X -> { 3, Y }, Y -> { -1, -2 }.
fn km_figure_4_right() -> Graph<i64> {
    let mut g = Graph::new();
    let a = g.add(-4);
    let b = g.add(3);
    let y1 = g.add(-1);
    let y2 = g.add(-2);
    let y = g.inner(0, &[y1, y2]);
    let x = g.inner(0, &[b, y]);
    g.root = g.inner(0, &[a, x]);
    g
}

/// [KM] section 2, the example in words: "if F(p1) = -10, then F(p) >= 10, and we don't
/// have to know the exact value of F(p2) if we can deduce that F(p2) >= -10 ... Thus if
/// p21 is a legal move from p2 such that F(p21) <= 10, we need not bother to explore any
/// other moves from p2." Here F(p21) = 10 exactly: the cutoff on equality.
fn km_refutation_example() -> (Graph<i64>, usize) {
    let mut g = Graph::new();
    let p1 = g.add(-10);
    let p21 = g.add(10);
    let p22 = g.add(-77);
    let p2 = g.inner(0, &[p21, p22]);
    g.root = g.inner(0, &[p1, p2]);
    (g, p22)
}

/// The example in words of [CPW-Q]: "the last move you consider is QxP. If you stop there
/// and evaluate, you might think that you have won a pawn. But what if you were to search
/// one move deeper and find that the next move is PxQ? You didn't win a pawn, you
/// actually lost a queen." In units of a pawn, a queen being 9:
/// root (0 for us) --QxP, forcing--> A (-1 for them) --PxQ, forcing--> B (-8 for us);
/// and a quiet move from the root to C (+2 for them), which quiescence must not follow.
fn queen_takes_pawn() -> Graph<i64> {
    let mut g = Graph::new();
    let b = g.add(-8);
    let a = g.add(-1);
    g.link(a, b, true);
    let c = g.add(2);
    let root = g.add(0);
    g.link(root, a, true);
    g.link(root, c, false);
    g.root = root;
    g
}

/// A graph where the published rule "entry depth >= depth" changes a depth-limited value
/// (ambiguity 11). R -> { X, A }, A -> { X }, X -> { Y }.
/// stat: R 0, X 3, A 10, Y -5.
fn deeper_entry_graph() -> Graph<i64> {
    let mut g = Graph::new();
    let y = g.add(-5);
    let x = g.inner(3, &[y]);
    let a = g.inner(10, &[x]);
    g.root = g.inner(0, &[x, a]);
    g
}

fn hand_made() -> Vec<(String, Graph<i64>)> {
    let mut single = Graph::new();
    single.root = single.add(7);
    let mut chain = Graph::new();
    let c3 = chain.add(4);
    let c2 = chain.add(-1);
    chain.link(c2, c3, true);
    let c1 = chain.add(2);
    chain.link(c1, c2, false);
    chain.root = chain.add(0);
    let r = chain.root;
    chain.link(r, c1, true);
    vec![
        ("a single position".to_string(), single),
        ("a chain".to_string(), chain),
        ("[KM] figure 1".to_string(), km_figure_1()),
        ("[KM] figure 4 left".to_string(), km_figure_4_left()),
        ("[KM] figure 4 right".to_string(), km_figure_4_right()),
        ("[KM] refutation example".to_string(), km_refutation_example().0),
        ("queen takes pawn".to_string(), queen_takes_pawn()),
        ("deeper entry graph".to_string(), deeper_entry_graph()),
    ]
}

// ---------------------------------------------------------------------------------------
// THE CHECKS
// ---------------------------------------------------------------------------------------

const FULL: (i64, i64) = (-INF, INF);

// ---- worked examples the sources print -------------------------------------------------

#[test]
fn km_figure_1_complete_evaluation() {
    let g = km_figure_1();
    let mut tr = Trace::new();
    // "the root node at the top of the tree has an effective value of 2 after best play by
    // both sides."
    assert_eq!(km_f(&g, g.root, TO_THE_END, &mut tr), 2);
    assert_eq!(tr.leaves, 81);
    // The F values printed in the figure, level by level, left to right.
    let want1 = [-2, -2, -1];
    let want2 = [2, 7, 4, 2, 3, 3, 4, 1, 8];
    let want3 = [-1, -1, -2, -3, -7, -2, -4, -2, -3, -2, 0, -2, -1, -1, -3, -3, 0, -2, 0, -4, -4, 0, -1, 0, -2, 0, -8];
    for (level, want) in [(1usize, &want1[..]), (2, &want2[..]), (3, &want3[..])] {
        let got: Vec<i64> = level_nodes(&g, level).iter().map(|&n| result_of(&tr, n).unwrap()).collect();
        assert_eq!(got, want, "level {level}");
    }
    // The same by the CPW negaMax and by the memo form.
    assert_eq!(negamax(&g, g.root, 4, &mut Trace::new()), 2);
    assert_eq!(truth(&g, g.root, TO_THE_END, &mut HashMap::new()), 2);
}

#[test]
fn km_figure_2_procedure_f1() {
    let g = km_figure_1();
    let mut tr = Trace::new();
    // (7) "F1(p, oo) = F(p)".
    assert_eq!(km_f1(&g, g.root, INF, TO_THE_END, &mut tr), 2);
    // "Note that only 36 of the 81 terminal positions are examined"
    assert_eq!(tr.leaves, 36);
    // "and that one of the nodes at level 2 now has the 'approximate' value 3 instead of
    // its true value 7"
    let mut f = Trace::new();
    km_f(&g, g.root, TO_THE_END, &mut f);
    let differing: Vec<(i64, i64)> = level_nodes(&g, 2)
        .iter()
        .filter_map(|&n| result_of(&tr, n).map(|v| (v, result_of(&f, n).unwrap())))
        .filter(|(a, b)| a != b)
        .collect();
    assert_eq!(differing, vec![(3, 7)]);
    // The terminal positions examined, as the figure prints them under the tree.
    let leaves: String = tr.visited.iter().filter(|&&n| g.nodes[n].kids.is_empty()).map(|&n| g.nodes[n].stat.to_string()).collect();
    assert_eq!(leaves, "314126535884632795020974944230781640");
    println!("OBS km figure 2: F1 examines {} of 81 terminal positions, {} positions in all", tr.leaves, tr.visited.len());
}

#[test]
fn km_figure_3_procedure_f2() {
    let g = km_figure_1();
    let mut tr = Trace::new();
    // (10) "F2(p, -oo, oo) = F(p)".
    assert_eq!(km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr), 2);
    // The terminal positions examined, as figure 3 prints them under the tree (read from
    // the scanned figure: 3141 265358 846 32 9502 0 4944 2 781640, which is 31 digits;
    // the text of the paper does not print the count).
    let leaves: String = tr.visited.iter().filter(|&&n| g.nodes[n].kids.is_empty()).map(|&n| g.nodes[n].stat.to_string()).collect();
    assert_eq!(leaves, "3141265358846329502049442781640");
    assert_eq!(tr.leaves, 31);
    // The values at the examined nodes of levels 1 and 2 as figure 3 prints them.
    let l1: Vec<i64> = level_nodes(&g, 1).iter().filter_map(|&n| result_of(&tr, n)).collect();
    assert_eq!(l1, vec![-2, -2, -2]);
    let l2: Vec<i64> = level_nodes(&g, 2).iter().filter_map(|&n| result_of(&tr, n)).collect();
    assert_eq!(l2, vec![2, 2, 2, 2, 4, 2]);
    // "F2(p, -oo, +oo) will always examine the same nodes as F1(p, oo) until the fourth
    // level of lookahead is reached"
    let mut t1 = Trace::new();
    km_f1(&g, g.root, INF, TO_THE_END, &mut t1);
    let d = g.dewey();
    let upper = |t: &Trace<i64>| -> Vec<usize> { t.visited.iter().copied().filter(|n| d[n].len() <= 3).collect() };
    assert_eq!(upper(&tr), upper(&t1));
    // "A comparison of Fig. 3 with Fig. 2 shows that there are five deep cutoffs in this
    // example." What a deep cutoff is counted as is not defined in the text; observed:
    // five fewer terminal positions (36 - 31).
    println!(
        "OBS km figure 3: F2 examines {} terminal positions and {} positions in all; F1 {} and {}",
        tr.leaves,
        tr.visited.len(),
        t1.leaves,
        t1.visited.len()
    );
    assert_eq!(t1.leaves - tr.leaves, 5);
    // The CPW fail-hard and fail-soft forms and the Marsland form look at the same nodes.
    let mut th = Trace::new();
    assert_eq!(ab_hard(&g, g.root, FULL.0, FULL.1, 4, Horizon::Static, &mut th), 2);
    let mut ts = Trace::new();
    assert_eq!(ab_soft(&g, g.root, FULL.0, FULL.1, 4, Horizon::Static, &mut ts), 2);
    let mut tm = Trace::new();
    assert_eq!(ab_marsland(&g, g.root, FULL.0, FULL.1, 4, &mut tm), 2);
    assert_eq!(th.visited, tr.visited);
    assert_eq!(ts.visited, tr.visited);
    assert_eq!(tm.visited, tr.visited);
}

#[test]
fn km_section_4_narrower_window() {
    // "For example, if F2(p, 0, 4) is used instead of F2(p, -10, +10) in Fig. 3, the
    // rightmost '-4' on level 3, and the '4' below it, do not need to be considered."
    let g = km_figure_1();
    let mut wide = Trace::new();
    assert_eq!(km_f2(&g, g.root, -10, 10, TO_THE_END, &mut wide), 2);
    let mut narrow = Trace::new();
    assert_eq!(km_f2(&g, g.root, 0, 4, TO_THE_END, &mut narrow), 2);
    let w: HashSet<usize> = wide.visited.iter().copied().collect();
    let n: HashSet<usize> = narrow.visited.iter().copied().collect();
    assert!(n.is_subset(&w));
    let mut saved: Vec<usize> = w.difference(&n).copied().collect();
    saved.sort();
    let d = g.dewey();
    let mut full = Trace::new();
    km_f(&g, g.root, TO_THE_END, &mut full);
    // Exactly two nodes are saved: a node of level 3 whose value is -4, the rightmost such
    // node that figure 3 shows, and one terminal position below it whose value is 4.
    assert_eq!(saved.len(), 2);
    let (a, b) = (saved[0], saved[1]);
    assert_eq!(d[&a].len(), 3);
    assert_eq!(result_of(&full, a), Some(-4));
    assert_eq!(d[&b].len(), 4);
    assert_eq!(g.nodes[b].stat, 4);
    assert_eq!(&d[&b][..3], &d[&a][..]);
    let minus_fours: Vec<usize> = level_nodes(&g, 3).into_iter().filter(|x| w.contains(x) && result_of(&wide, *x) == Some(-4)).collect();
    assert_eq!(minus_fours.last(), Some(&a));
    // With the full window the same nodes are examined as with (-10, +10).
    let mut inf = Trace::new();
    km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut inf);
    assert_eq!(inf.visited, wide.visited);
}

#[test]
fn km_figure_4_perfect_ordering_is_not_always_best() {
    // "Fig. 4 shows two game trees which are identical except for the left-to-right
    // ordering of successor positions; alpha-beta search will investigate more of the
    // left-hand tree than the right-hand tree, although the left-hand tree has its
    // positions perfectly ordered at every branch."
    let (l, r) = (km_figure_4_left(), km_figure_4_right());
    let (mut tl, mut tr) = (Trace::new(), Trace::new());
    assert_eq!(km_f2(&l, l.root, FULL.0, FULL.1, TO_THE_END, &mut tl), 4);
    assert_eq!(km_f2(&r, r.root, FULL.0, FULL.1, TO_THE_END, &mut tr), 4);
    assert_eq!(km_f(&l, l.root, TO_THE_END, &mut Trace::new()), 4);
    assert_eq!(km_f(&r, r.root, TO_THE_END, &mut Trace::new()), 4);
    // Hand count: left examines the terminals -4, -2, -1; right examines -4, 3.
    assert_eq!((tl.leaves, tl.visited.len()), (3, 6));
    assert_eq!((tr.leaves, tr.visited.len()), (2, 4));
    // The left tree satisfies (12) at every node: F(p) = -F(p1).
    let mut memo = HashMap::new();
    for n in 0..l.nodes.len() {
        if let Some(&k) = l.nodes[n].kids.first() {
            assert_eq!(truth(&l, n, TO_THE_END, &mut memo), -truth(&l, k, TO_THE_END, &mut memo));
        }
    }
    // The node values figure 4 prints: left X = -2, Y = 2; right X = -3 (a bound: its
    // true value is -2).
    assert_eq!(result_of(&tl, 5), Some(-4)); // F2's value of X with the window (-oo, -4)
    assert_eq!(truth(&l, 5, TO_THE_END, &mut memo), -2);
    assert_eq!(truth(&l, 3, TO_THE_END, &mut memo), 2);
    assert_eq!(result_of(&tr, 5), Some(-3));
}

#[test]
fn km_figure_5_two_cutoffs_whatever_the_order() {
    // "there are game trees with distinct terminal values for which the alpha-beta
    // procedure will always find some cutoffs no matter how the branches are permuted, as
    // shown in Fig. 5. (Procedure F1 does not enjoy this property.)" Caption: "If
    // max(a1, ..., a8) < min(b1, ..., b8), the alpha-beta procedure will always find at
    // least two cutoffs, no matter how we permute the branches of this game tree."
    // The tree: binary, height 4, terminals a1 a2 b1 b2 a3 a4 b3 b4 a5 a6 b5 b6 a7 a8 b7 b8.
    let mut r = Rng::new(5);
    let mut least_f2 = u64::MAX;
    let mut least_f1 = u64::MAX;
    let mut orders = 0u64;
    for _ in 0..6 {
        let mut a: Vec<i64> = (1..=8).collect();
        let mut b: Vec<i64> = (9..=16).collect();
        for i in (1..8).rev() {
            a.swap(i, r.below(i as u64 + 1) as usize);
            b.swap(i, r.below(i as u64 + 1) as usize);
        }
        let base = uniform_tree(2, 4, &mut |i| if (i / 2) % 2 == 0 { a[(i / 4) * 2 + i % 2] } else { b[(i / 4) * 2 + i % 2] });
        let inner: Vec<usize> = (0..base.nodes.len()).filter(|&n| !base.nodes[n].kids.is_empty()).collect();
        assert_eq!(inner.len(), 15);
        for mask in 0u32..(1 << 15) {
            let mut g = base.clone();
            for (bit, &n) in inner.iter().enumerate() {
                if mask >> bit & 1 == 1 {
                    g.nodes[n].kids.swap(0, 1);
                }
            }
            let mut t2 = Trace::new();
            km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut t2);
            assert!(t2.cutoffs >= 2, "mask {mask}: {} cutoffs", t2.cutoffs);
            least_f2 = least_f2.min(t2.cutoffs);
            let mut t1 = Trace::new();
            km_f1(&g, g.root, INF, TO_THE_END, &mut t1);
            least_f1 = least_f1.min(t1.cutoffs);
            orders += 1;
        }
    }
    println!("OBS km figure 5: {orders} orders; fewest cutoffs of F2 = {least_f2}, of F1 = {least_f1}");
    assert_eq!(least_f2, 2);
    // "Procedure F1 does not enjoy this property": some order leaves F1 without a cutoff.
    assert_eq!(least_f1, 0);
}

#[test]
fn km_refutation_example_cuts_on_equality() {
    let (g, p22) = km_refutation_example();
    assert_eq!(km_f(&g, g.root, TO_THE_END, &mut Trace::new()), 10);
    for which in 0..5 {
        let mut tr = Trace::new();
        let v = match which {
            0 => km_f1(&g, g.root, INF, TO_THE_END, &mut tr),
            1 => km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr),
            2 => ab_hard(&g, g.root, FULL.0, FULL.1, 2, Horizon::Static, &mut tr),
            3 => ab_soft(&g, g.root, FULL.0, FULL.1, 2, Horizon::Static, &mut tr),
            _ => ab_marsland(&g, g.root, FULL.0, FULL.1, 2, &mut tr),
        };
        assert_eq!(v, 10);
        assert!(!tr.visited.contains(&p22), "procedure {which} examined p22");
        assert_eq!(tr.leaves, 2);
        assert_eq!(tr.cutoffs, 1);
    }
}

#[test]
fn km_critical_positions_named_in_the_text() {
    // "Thus, positions 21412, 131512, 11121113, and 11 are critical, and the root position
    // is always critical; but 12112 is not, since it has non-1's in both even and odd
    // positions."
    let digits = |s: &str| -> Vec<usize> { s.bytes().map(|b| (b - b'0') as usize).collect() };
    for s in ["21412", "131512", "11121113", "11", ""] {
        assert!(is_critical(&digits(s)), "{s}");
    }
    assert!(!is_critical(&digits("12112")));
}

#[test]
fn cpw_table_of_minimal_leaves() {
    // [CPW-AB] "Savings", the table "number of leaves with depth n and b = 40".
    let table: [(u32, u64, u64); 9] = [
        (0, 1, 1),
        (1, 40, 40),
        (2, 1_600, 79),
        (3, 64_000, 1_639),
        (4, 2_560_000, 3_199),
        // The page prints 65,569 in this row. 40^3 + 40^2 - 1 = 65,599: a misprint in the
        // source (item 21 of section 9 of the head comment); the formula's value is checked.
        (5, 102_400_000, 65_599),
        (6, 4_096_000_000, 127_999),
        (7, 163_840_000_000, 2_623_999),
        (8, 6_553_600_000_000, 5_119_999),
    ];
    for (n, all, least) in table {
        assert_eq!(40u64.pow(n), all);
        assert_eq!(minimal_count(40, n), least);
    }
    // The first four rows by search of a real tree of degree 40 (the rest are too large
    // to build here and are checked as arithmetic only).
    let mut r = Rng::new(40);
    for (n, all, least) in table.iter().take(4).copied() {
        let mut g = uniform_tree(40, n, &mut |_| r.range(-1000, 1000));
        let mut mm = Trace::new();
        let f = negamax(&g, g.root, TO_THE_END, &mut mm);
        assert_eq!(mm.leaves, all);
        // "the maximal number of leaves in alpha-beta is equivalent to minimax, b ^ n"
        let mut any = Trace::new();
        assert_eq!(ab_soft(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut any), f);
        assert!(any.leaves <= all && any.leaves >= least);
        // "Considering always the best move first, it is b ^ ceil(n/2) plus b ^ floor(n/2)
        // minus one."
        best_move_first(&mut g);
        for which in 0..3 {
            let mut tr = Trace::new();
            let v = match which {
                0 => km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr),
                1 => ab_hard(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
                _ => ab_soft(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
            };
            assert_eq!(v, f);
            assert_eq!(tr.leaves, least, "degree 40, depth {n}");
        }
    }
}

// ---- Knuth and Moore's theorems on the best case ---------------------------------------

#[test]
fn km_theorem_1_critical_positions() {
    // "THEOREM 1. Consider a game tree for which the value of the root position is not
    // +-oo, and for which the first successor of every position is optimum; i.e.,
    // F(a1 ... al) = f(a1 ... al) if a1 ... al is terminal, -F(a1 ... al 1) otherwise.
    // The alpha-beta procedure F2 examines precisely the critical positions of this game
    // tree."
    let mut trees = 0u64;
    let mut positions = 0u64;
    for seed in 0..1500u64 {
        let mut p = params_for(seed);
        p.span = [3, 10, 1000][(seed % 3) as usize];
        let mut g: Graph<i64> = random_tree(seed, &p);
        best_move_first(&mut g);
        let d = g.dewey();
        let critical: HashSet<usize> = d.iter().filter(|(_, path)| is_critical(path)).map(|(&n, _)| n).collect();
        for which in 0..3 {
            let mut tr = Trace::new();
            match which {
                0 => km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr),
                1 => ab_hard(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
                _ => ab_soft(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
            };
            let seen: HashSet<usize> = tr.visited.iter().copied().collect();
            assert_eq!(seen.len(), tr.visited.len());
            assert_eq!(seen, critical, "seed {seed}, procedure {which}");
        }
        trees += 1;
        positions += critical.len() as u64;
    }
    println!("OBS theorem 1: {trees} trees, {positions} critical positions, each examined and no other");
}

#[test]
fn km_corollaries_1_and_3_minimal_tree() {
    // "COROLLARY 1. If every position on levels 0, 1, ..., l-1 of a game tree satisfying
    // the conditions of Theorem 1 has exactly d successors, for some fixed constant d,
    // then the alpha-beta procedure examines exactly d^floor(l/2) + d^ceil(l/2) - 1
    // positions on level l."
    // "COROLLARY 3. Any algorithm which evaluates a uniform game tree of height h and
    // degree d must evaluate at least d^ceil(h/2) + d^floor(h/2) - 1 terminal positions.
    // The alpha-beta procedure achieves this lower bound, if the best move is considered
    // first at each position of types 1 and 2."
    let mut r = Rng::new(13);
    let mut trees = 0u64;
    for d in 1..=6usize {
        for h in 0..=7u32 {
            if (d as u64).pow(h) > 20_000 {
                continue;
            }
            for _ in 0..4 {
                let mut g = uniform_tree(d, h, &mut |_| r.range(-500, 500));
                let least = minimal_count(d as u64, h);
                // any order: at least the bound, at most all (check (v))
                for which in 0..4 {
                    let mut tr = Trace::new();
                    match which {
                        0 => km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr),
                        1 => ab_hard(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
                        2 => ab_soft(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut tr),
                        _ => km_f1(&g, g.root, INF, TO_THE_END, &mut tr),
                    };
                    assert!(tr.leaves >= least, "d {d} h {h}: {} < {least}", tr.leaves);
                    assert!(tr.leaves <= (d as u64).pow(h));
                }
                // best move first: exactly the bound, and (13) on every level
                best_move_first(&mut g);
                let dewey = g.dewey();
                let mut tr = Trace::new();
                km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr);
                assert_eq!(tr.leaves, least, "d {d} h {h}");
                let mut per_level = vec![0u64; h as usize + 1];
                for n in &tr.visited {
                    per_level[dewey[n].len()] += 1;
                }
                for (l, &c) in per_level.iter().enumerate() {
                    assert_eq!(c, minimal_count(d as u64, l as u32), "d {d} h {h} level {l}");
                }
                trees += 1;
            }
        }
    }
    println!("OBS corollaries 1 and 3: {trees} uniform trees, degrees 1 to 6, heights 0 to 7");
}

#[test]
fn km_remark_on_an_infinite_root_value() {
    // "none of these authors pointed out that the value of the root position must not
    // equal +-oo. ... it is a necessary hypothesis for both the theorem and the corollary,
    // since the number of positions examined on level l will be d^floor(l/2) when the
    // root value is +oo, and it will be d^ceil(l/2) when the root value is -oo."
    fn build(g: &mut Graph<i64>, d: usize, h: u32, plus: bool, r: &mut Rng) -> usize {
        let n = g.add(if plus { INF } else { -INF });
        if h > 0 {
            for i in 0..d {
                // A position worth +oo needs its first successor worth -oo; one worth -oo
                // has every successor worth +oo. That is (12) for such a tree.
                let child_plus = if plus { i > 0 && r.below(2) == 0 } else { true };
                let c = build(g, d, h - 1, child_plus, r);
                g.link(n, c, false);
            }
        }
        n
    }
    let mut r = Rng::new(99);
    for d in 2..=4usize {
        for h in 1..=6u32 {
            for plus in [true, false] {
                let mut g = Graph::new();
                g.root = build(&mut g, d, h, plus, &mut r);
                let dewey = g.dewey();
                let mut tr = Trace::new();
                let v = km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tr);
                assert_eq!(v, if plus { INF } else { -INF });
                let mut per_level = vec![0u64; h as usize + 1];
                for n in &tr.visited {
                    per_level[dewey[n].len()] += 1;
                }
                for (l, &c) in per_level.iter().enumerate() {
                    let l = l as u32;
                    let want = if plus { (d as u64).pow(l / 2) } else { (d as u64).pow((l + 1) / 2) };
                    assert_eq!(c, want, "d {d} h {h} root {v} level {l}");
                }
            }
        }
    }
}

// ---- random trees: (i), (ii), (v) --------------------------------------------------------

const TREE_SEEDS: u64 = 3000;

#[test]
fn random_trees_full_window_equals_minimax() {
    let mut searches = 0u64;
    let mut minimax_leaves = 0u64;
    let mut ab_leaves = 0u64;
    for seed in 0..TREE_SEEDS {
        let p = params_for(seed);
        let g: Graph<i64> = random_tree(seed, &p);
        let h = g.height(g.root);
        let mut memo = HashMap::new();
        let dewey = g.dewey();
        let mut depths: Vec<u32> = (0..=h + 1).collect();
        depths.push(TO_THE_END);
        for &d in &depths {
            let mut mm = Trace::new();
            let f = negamax(&g, g.root, d, &mut mm);
            let mut tf = Trace::new();
            // the three statements of the ground truth agree
            assert_eq!(km_f(&g, g.root, d, &mut tf), f);
            assert_eq!(tf.visited, mm.visited);
            assert_eq!(truth(&g, g.root, d, &mut memo), f);
            // (i) [KM] (7) and (10), and the same for the other forms
            let mut t1 = Trace::new();
            assert_eq!(km_f1(&g, g.root, INF, d, &mut t1), f, "seed {seed} depth {d}: F1(p, oo)");
            let mut t2 = Trace::new();
            assert_eq!(km_f2(&g, g.root, FULL.0, FULL.1, d, &mut t2), f, "seed {seed} depth {d}: F2");
            let mut th = Trace::new();
            assert_eq!(ab_hard(&g, g.root, FULL.0, FULL.1, d, Horizon::Static, &mut th), f, "seed {seed} depth {d}: hard");
            let mut ts = Trace::new();
            assert_eq!(ab_soft(&g, g.root, FULL.0, FULL.1, d, Horizon::Static, &mut ts), f, "seed {seed} depth {d}: soft");
            let mut tm = Trace::new();
            assert_eq!(ab_marsland(&g, g.root, FULL.0, FULL.1, d, &mut tm), f, "seed {seed} depth {d}: Marsland");
            let mut tx = Trace::new();
            assert_eq!(mm_f2(&g, g.root, FULL.0, FULL.1, d, &mut tx), f, "seed {seed} depth {d}: minimax pair");
            // (v) never more terminal positions than minimax
            for t in [&t1, &t2, &th, &ts, &tm, &tx] {
                assert!(t.leaves <= mm.leaves, "seed {seed} depth {d}");
            }
            // F2 never examines a terminal position that F1 does not
            assert!(t2.leaves <= t1.leaves);
            // the four statements of alpha-beta examine the same positions in the same order
            assert_eq!(th.visited, t2.visited);
            assert_eq!(ts.visited, t2.visited);
            assert_eq!(tm.visited, t2.visited);
            assert_eq!(tx.visited, t2.visited);
            // "F2(p, -oo, +oo) will always examine the same nodes as F1(p, oo) until the
            // fourth level of lookahead is reached, in any game tree"
            let upper = |t: &Trace<i64>| -> Vec<usize> { t.visited.iter().copied().filter(|n| dewey[n].len() <= 3).collect() };
            assert_eq!(upper(&t2), upper(&t1), "seed {seed} depth {d}");
            searches += 1;
            minimax_leaves += mm.leaves;
            ab_leaves += t2.leaves;
        }
    }
    println!(
        "OBS (i),(v): {TREE_SEEDS} random trees, {searches} depths; terminal positions: minimax {minimax_leaves}, alpha-beta {ab_leaves}"
    );
}

#[test]
fn random_trees_knuth_moore_conditions_in_a_window() {
    let mut windows = 0u64;
    let (mut below, mut inside, mut above) = (0u64, 0u64, 0u64);
    let mut soft_tighter = 0u64;
    for seed in 0..TREE_SEEDS {
        let p = params_for(seed);
        let g: Graph<i64> = random_tree(seed, &p);
        let h = g.height(g.root);
        let mut r = Rng::new(seed ^ 0xABCD);
        let mut memo = HashMap::new();
        let mut depths: Vec<u32> = (0..=h).collect();
        depths.push(TO_THE_END);
        for &d in &depths {
            let f = truth(&g, g.root, d, &mut memo);
            let root_is_static = d == 0 || g.nodes[g.root].kids.is_empty();
            for _ in 0..6 {
                let (alpha, beta) = random_window::<i64>(&mut r, p.span);
                let ctx = format!("seed {seed} depth {d} window ({alpha}, {beta}) F {f}");
                // [KM] (9) for F2
                let mut t2 = Trace::new();
                let v2 = km_f2(&g, g.root, alpha, beta, d, &mut t2);
                check_km9(v2, f, alpha, beta).unwrap_or_else(|e| panic!("{ctx}: F2: {e}"));
                // F2 as printed: never below alpha at a position with successors
                if !root_is_static {
                    assert!(v2 >= alpha, "{ctx}");
                }
                // fail-hard: (9), and F clamped into the window
                let mut th = Trace::new();
                let vh = ab_hard(&g, g.root, alpha, beta, d, Horizon::Static, &mut th);
                if root_is_static {
                    check_km9(vh, f, alpha, beta).unwrap_or_else(|e| panic!("{ctx}: hard: {e}"));
                    assert_eq!(vh, f);
                } else {
                    check_hard(vh, f, alpha, beta).unwrap_or_else(|e| panic!("{ctx}: hard: {e}"));
                    assert_eq!(vh, f.clamp(alpha, beta), "{ctx}");
                }
                // fail-soft: (9), and a bound outside the window
                let mut ts = Trace::new();
                let vs = ab_soft(&g, g.root, alpha, beta, d, Horizon::Static, &mut ts);
                check_soft(vs, f, alpha, beta).unwrap_or_else(|e| panic!("{ctx}: soft: {e}"));
                // the two published fail-soft forms are one procedure
                let mut tm = Trace::new();
                assert_eq!(ab_marsland(&g, g.root, alpha, beta, d, &mut tm), vs, "{ctx}");
                // fail-hard is fail-soft clamped, and neither looks at more
                assert_eq!(vh, if root_is_static { vs } else { vs.clamp(alpha, beta) }, "{ctx}");
                assert_eq!(th.visited, ts.visited);
                assert_eq!(tm.visited, ts.visited);
                assert_eq!(t2.visited, ts.visited);
                if vs < alpha || vs > beta {
                    soft_tighter += 1;
                }
                // [KM] (6) for F1
                let v1 = km_f1(&g, g.root, beta, d, &mut Trace::new());
                check_km6(v1, f, beta).unwrap_or_else(|e| panic!("{ctx}: F1: {e}"));
                // "G2(p, alpha, beta) always equals -F2(p, -beta, -alpha)"
                let gg = mm_g2(&g, g.root, alpha, beta, d, &mut Trace::new());
                let ff = km_f2(&g, g.root, -beta, -alpha, d, &mut Trace::new());
                assert_eq!(gg, -ff, "{ctx}");
                // and the Max procedure of the pair is F2
                assert_eq!(mm_f2(&g, g.root, alpha, beta, d, &mut Trace::new()), v2, "{ctx}");
                // a terminal position is never examined that minimax would not examine
                let mut mm = Trace::new();
                negamax(&g, g.root, d, &mut mm);
                assert!(ts.leaves <= mm.leaves);
                windows += 1;
                if f <= alpha {
                    below += 1;
                } else if f >= beta {
                    above += 1;
                } else {
                    inside += 1;
                }
            }
        }
    }
    println!(
        "OBS (ii): {windows} windows on {TREE_SEEDS} random trees: true value at or below alpha {below}, inside {inside}, at or above beta {above}; fail-soft returned a value strictly outside the window {soft_tighter} times"
    );
    assert!(below > 1000 && inside > 1000 && above > 1000);
}

// ---- quiescence: (iv) --------------------------------------------------------------------

#[test]
fn quiescence_queen_takes_pawn() {
    let g = queen_takes_pawn();
    let root = g.root;
    // By hand: Q(B) = -8. Q(A) = max(-1, 8) = 8. Q(root) = max(0, -8) = 0: stand pat.
    assert_eq!(quiesce_minimax(&g, root, &mut Trace::new()), 0);
    assert_eq!(quiesce_soft(&g, root, FULL.0, FULL.1, &mut Trace::new()), 0);
    assert_eq!(quiesce_hard(&g, root, FULL.0, FULL.1, &mut Trace::new()), 0);
    // "If you stop there and evaluate, you might think that you have won a pawn."
    let a = g.nodes[root].kids[0];
    assert_eq!(-g.nodes[a].stat, 1);
    // Without the standing value the capture would be forced and a queen lost.
    assert_eq!(wrong_quiesce(&g, root), -8);
    // The quiet move to C (worth -2 to us) is not looked at by quiescence ...
    let mut tr = Trace::new();
    quiesce_soft(&g, root, FULL.0, FULL.1, &mut tr);
    let c = g.nodes[root].kids[1];
    assert!(!tr.visited.contains(&c));
    // ... and the main search to depth 1 with quiescence at the horizon gives
    // max(-Q(A), -Q(C)) = max(-8, -2) = -2, where the static horizon gives max(1, -2) = 1.
    assert_eq!(ab_soft(&g, root, FULL.0, FULL.1, 1, Horizon::Quiesce, &mut Trace::new()), -2);
    assert_eq!(ab_hard(&g, root, FULL.0, FULL.1, 1, Horizon::Quiesce, &mut Trace::new()), -2);
    assert_eq!(negamax_q(&g, root, 1), -2);
    assert_eq!(ab_soft(&g, root, FULL.0, FULL.1, 1, Horizon::Static, &mut Trace::new()), 1);
}

#[test]
fn quiescence_random_trees() {
    let mut nodes = 0u64;
    let mut stood = 0u64;
    let mut windows = 0u64;
    for seed in 0..TREE_SEEDS {
        let p = params_for(seed);
        let g: Graph<i64> = random_tree(seed, &p);
        let mut r = Rng::new(seed ^ 0x5151);
        let stop = stop_option_graph(&g);
        // every node of the tree taken as the root of a quiescence search
        let step = 1 + g.nodes.len() / 40;
        for n in (0..g.nodes.len()).step_by(step) {
            let mut tq = Trace::new();
            let q = quiesce_minimax(&g, n, &mut tq);
            // "the value is never below the standing value for the side to move"
            assert!(q >= g.nodes[n].stat, "seed {seed} node {n}");
            // the definition said the second way: plain minimax of the forcing-edge tree
            // with the option to stop at any node
            assert_eq!(km_f(&stop, n, TO_THE_END, &mut Trace::new()), q, "seed {seed} node {n}");
            // (iv) the published procedure with the full window
            let mut ts = Trace::new();
            assert_eq!(quiesce_soft(&g, n, FULL.0, FULL.1, &mut ts), q, "seed {seed} node {n}");
            let mut th = Trace::new();
            assert_eq!(quiesce_hard(&g, n, FULL.0, FULL.1, &mut th), q, "seed {seed} node {n}");
            assert!(ts.leaves <= tq.leaves && th.leaves <= tq.leaves);
            assert_eq!(ts.visited, th.visited);
            // only forcing edges are followed
            assert!(ts.visited.len() <= tq.visited.len());
            if q == g.nodes[n].stat {
                stood += 1;
            }
            for _ in 0..3 {
                let (alpha, beta) = random_window::<i64>(&mut r, p.span);
                let vs = quiesce_soft(&g, n, alpha, beta, &mut Trace::new());
                check_soft(vs, q, alpha, beta).unwrap_or_else(|e| panic!("seed {seed} node {n} ({alpha}, {beta}): {e}"));
                // with a window too: never below the standing value, unless cut by beta
                assert!(vs >= g.nodes[n].stat);
                let vh = quiesce_hard(&g, n, alpha, beta, &mut Trace::new());
                check_hard(vh, q, alpha, beta).unwrap_or_else(|e| panic!("seed {seed} node {n} ({alpha}, {beta}): {e}"));
                assert_eq!(vh, q.clamp(alpha, beta));
                windows += 1;
            }
            nodes += 1;
        }
        // the main search with quiescence at the horizon
        let h = g.height(g.root);
        for d in 0..=h {
            let f = negamax_q(&g, g.root, d);
            assert_eq!(ab_soft(&g, g.root, FULL.0, FULL.1, d, Horizon::Quiesce, &mut Trace::new()), f, "seed {seed} depth {d}");
            assert_eq!(ab_hard(&g, g.root, FULL.0, FULL.1, d, Horizon::Quiesce, &mut Trace::new()), f, "seed {seed} depth {d}");
            let (alpha, beta) = random_window::<i64>(&mut r, p.span);
            let vs = ab_soft(&g, g.root, alpha, beta, d, Horizon::Quiesce, &mut Trace::new());
            check_soft(vs, f, alpha, beta).unwrap_or_else(|e| panic!("seed {seed} depth {d}: {e}"));
            let vh = ab_hard(&g, g.root, alpha, beta, d, Horizon::Quiesce, &mut Trace::new());
            check_hard(vh, f, alpha, beta).unwrap_or_else(|e| panic!("seed {seed} depth {d}: {e}"));
        }
    }
    println!("OBS (iv): {nodes} quiescence roots on {TREE_SEEDS} random trees, {windows} windows; the standing value was the answer at {stood}");
    assert!(stood > 100 && stood < nodes - 100);
}

// ---- the table and iterative deepening: (iii) ---------------------------------------------

fn all_tt_options(depth_rule: DepthRule) -> Vec<TtOptions> {
    let mut v = Vec::new();
    for probe in [Probe::CutoffOnly, Probe::Narrow] {
        for replace in [Replace::Always, Replace::DeeperOrEqual] {
            for hash_move_first in [true, false] {
                v.push(TtOptions { probe, depth_rule, replace, hash_move_first });
            }
        }
    }
    v
}

/// Iterative deepening on `g` under `o`: every iteration's root value against plain
/// depth-limited minimax, and every table entry against the truth. Returns
/// (iterations, static values taken).
fn deepen_and_check<V: Val>(g: &Graph<V>, o: &TtOptions, ctx: &str) -> (u64, u64) {
    let h = g.height(g.root);
    let mut memo = HashMap::new();
    let mut tt = Table::new();
    let its = iterative_deepening(g, h + 2, o, &mut tt);
    let mut leaves = 0;
    for it in &its {
        let f = truth(g, g.root, it.depth, &mut memo);
        assert_eq!(it.value.rank(), f.rank(), "{ctx}: iteration {} gives {:?}, minimax {:?}", it.depth, it.value, f);
        leaves += it.leaves;
    }
    check_table(g, &tt, &mut memo).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    (its.len() as u64, leaves)
}

#[test]
fn table_and_deepening_on_random_trees() {
    let mut iterations = 0u64;
    let mut helped = 0u64;
    for seed in 0..1500u64 {
        let p = params_for(seed);
        let g: Graph<i64> = random_tree(seed, &p);
        for o in all_tt_options(DepthRule::AtLeast).iter().chain(all_tt_options(DepthRule::Equal).iter()) {
            let (n, _) = deepen_and_check(&g, o, &format!("tree seed {seed} {o:?}"));
            iterations += n;
        }
        // (v) on a tree: an iteration never takes more static values than minimax to that
        // depth; and the best move of the last iteration is a best move.
        let h = g.height(g.root);
        let mut tt = Table::new();
        let o = TtOptions::published();
        let mut memo = HashMap::new();
        for it in iterative_deepening(&g, h + 1, &o, &mut tt) {
            let mut mm = Trace::new();
            let f = negamax(&g, g.root, it.depth, &mut mm);
            assert!(it.leaves <= mm.leaves, "seed {seed} depth {}", it.depth);
            if let Some(b) = it.best {
                let c = g.nodes[g.root].kids[b];
                assert_eq!(-truth(&g, c, it.depth - 1, &mut memo), f, "seed {seed}: the stored move is not a best move");
            }
            // the hash move first, against no reordering, for the record
            let mut plain = Trace::new();
            ab_soft(&g, g.root, FULL.0, FULL.1, it.depth, Horizon::Static, &mut plain);
            if it.leaves < plain.leaves {
                helped += 1;
            }
        }
    }
    println!("OBS (iii) trees: {iterations} iterations checked on 1500 random trees under 16 settings; the table's move order saved static values in {helped} iterations");
}

#[test]
fn table_and_deepening_on_layered_graphs() {
    let mut iterations = 0u64;
    let mut shared = 0u64;
    for seed in 0..3000u64 {
        let p = params_for(seed);
        let g: Graph<i64> = random_layered_dag(seed, &p);
        if !g.is_tree() {
            shared += 1;
        }
        for o in all_tt_options(DepthRule::AtLeast).iter().chain(all_tt_options(DepthRule::Equal).iter()) {
            let (n, _) = deepen_and_check(&g, o, &format!("layered graph seed {seed} {o:?}"));
            iterations += n;
        }
        // the searches without a table are right on a graph too (they see it as a tree)
        let mut memo = HashMap::new();
        let f = truth(&g, g.root, TO_THE_END, &mut memo);
        assert_eq!(ab_soft(&g, g.root, FULL.0, FULL.1, TO_THE_END, Horizon::Static, &mut Trace::new()), f);
        assert_eq!(km_f2(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut Trace::new()), f);
    }
    println!("OBS (iii) layered graphs: {iterations} iterations checked on 3000 graphs, {shared} of them with a position reached by more than one path");
    assert!(shared > 1500);
}

#[test]
fn table_and_deepening_on_graphs_without_layers() {
    // With the rule "entry depth = depth" (not published) the values are those of plain
    // depth-limited minimax on any graph. With the published rule they are not always
    // (ambiguity 11); how often is printed, not asserted.
    let mut iterations = 0u64;
    let mut differing_graphs = 0u64;
    for seed in 0..3000u64 {
        let p = params_for(seed);
        let g: Graph<i64> = random_dag(seed, &p);
        for o in all_tt_options(DepthRule::Equal) {
            let (n, _) = deepen_and_check(&g, &o, &format!("graph seed {seed} {o:?}"));
            iterations += n;
        }
        let h = g.height(g.root);
        let mut memo = HashMap::new();
        let mut tt = Table::new();
        let its = iterative_deepening(&g, h + 2, &TtOptions::published(), &mut tt);
        if its.iter().any(|it| it.value != truth(&g, g.root, it.depth, &mut memo)) {
            differing_graphs += 1;
        }
        // Once the depth covers the whole graph every search goes to the end, and the
        // published rule is exact again.
        assert_eq!(its.last().unwrap().value, truth(&g, g.root, TO_THE_END, &mut memo), "seed {seed}");
        let mut tt2 = Table::new();
        let full = ab_tt(&g, g.root, FULL.0, FULL.1, TO_THE_END, &mut tt2, &TtOptions::published(), &mut Trace::new());
        assert_eq!(full, truth(&g, g.root, TO_THE_END, &mut memo), "seed {seed}");
    }
    println!(
        "OBS (iii) graphs without layers: {iterations} iterations exact under the rule 'entry depth = depth'; under the published rule 'entry depth >= depth' {differing_graphs} of 3000 graphs had an iteration whose value is not the depth-limited minimax value"
    );
}

#[test]
fn deeper_entry_changes_a_depth_limited_value() {
    // By hand, depth 2 from R:  D(X,1) = -stat(Y) = 5;  D(A,1) = -D(X,0) = -stat(X) = -3;
    // D(R,2) = max(-D(X,1), -D(A,1)) = max(-5, 3) = 3.
    let g = deeper_entry_graph();
    let mut memo = HashMap::new();
    assert_eq!(truth(&g, g.root, 1, &mut memo), -3);
    assert_eq!(truth(&g, g.root, 2, &mut memo), 3);
    // Published rule: X is searched first to depth 1 and stored (5, exact, depth 1); then
    // below A it is asked for to depth 0, the entry has depth 1 >= 0, and 5 is returned in
    // place of stat(X) = 3. A = -5, R = max(-5, 5) = 5.
    let mut tt = Table::new();
    let its = iterative_deepening(&g, 2, &TtOptions::published(), &mut tt);
    assert_eq!(its[0].value, -3);
    assert_eq!(its[1].value, 5);
    // Rule "entry depth = depth": the depth-limited value.
    let mut tt = Table::new();
    let o = TtOptions { depth_rule: DepthRule::Equal, ..TtOptions::published() };
    let its = iterative_deepening(&g, 2, &o, &mut tt);
    assert_eq!(its[1].value, 3);
    // To the end of the graph both agree with minimax: D(R, 3) = max(-5, -(-5)) = 5.
    assert_eq!(truth(&g, g.root, 3, &mut memo), 5);
}

#[test]
fn table_entry_kinds_by_hand() {
    // Root -> { L1 = 5, L2 = 3 }: F = max(-5, -3) = -3.
    let mut g: Graph<i64> = Graph::new();
    let l1 = g.add(5);
    let l2 = g.add(3);
    g.root = g.inner(0, &[l1, l2]);
    let o = TtOptions::published();
    // window (-10, 10): inside, EXACT, best move the second.
    let mut tt = Table::new();
    assert_eq!(ab_tt(&g, g.root, -10, 10, 1, &mut tt, &o, &mut Trace::new()), -3);
    let e = tt[&g.root];
    assert_eq!((e.depth, e.flag, e.value, e.best), (1, Flag::Exact, -3, Some(1)));
    // window (0, 10): F <= alpha, UPPERBOUND -3.
    let mut tt = Table::new();
    assert_eq!(ab_tt(&g, g.root, 0, 10, 1, &mut tt, &o, &mut Trace::new()), -3);
    assert_eq!((tt[&g.root].flag, tt[&g.root].value), (Flag::Upper, -3));
    // window (-10, -6): the first move gives -5 >= beta, LOWERBOUND -5, cut.
    let mut tt = Table::new();
    let mut tr = Trace::new();
    assert_eq!(ab_tt(&g, g.root, -10, -6, 1, &mut tt, &o, &mut tr), -5);
    assert_eq!((tt[&g.root].flag, tt[&g.root].value, tt[&g.root].best), (Flag::Lower, -5, Some(0)));
    assert_eq!(tr.leaves, 1);
    // The probe rule, entry by entry (depth 1 stored, depth 1 asked):
    let probe = |flag: Flag, value: i64, alpha: i64, beta: i64, probe: Probe| -> (i64, u64) {
        let mut tt = Table::new();
        tt.insert(g.root, Entry { depth: 1, flag, value, best: None });
        let mut tr = Trace::new();
        let o = TtOptions { probe, ..TtOptions::published() };
        let v = ab_tt(&g, g.root, alpha, beta, 1, &mut tt, &o, &mut tr);
        (v, tr.leaves)
    };
    for p in [Probe::CutoffOnly, Probe::Narrow] {
        // "The entry type is EXACT": used whatever the window.
        assert_eq!(probe(Flag::Exact, -3, 50, 60, p), (-3, 0));
        // "LOWERBOUND and greater than or equal to beta": used; below beta: searched.
        assert_eq!(probe(Flag::Lower, -5, -10, -5, p), (-5, 0));
        assert_eq!(probe(Flag::Lower, -5, -10, 10, p), (-3, 2));
        // "UPPERBOUND and value <= alpha" ([WIKI-N]; ambiguity 10): used; above: searched.
        assert_eq!(probe(Flag::Upper, -3, -3, 10, p), (-3, 0));
        assert_eq!(probe(Flag::Upper, -3, -4, 10, p), (-3, 2));
    }
    // An entry of smaller depth is not used for its value, only for its move.
    let mut tt = Table::new();
    tt.insert(g.root, Entry { depth: 0, flag: Flag::Exact, value: 99, best: Some(1) });
    let mut tr = Trace::new();
    assert_eq!(ab_tt(&g, g.root, -10, 10, 1, &mut tt, &o, &mut tr), -3);
    assert_eq!(tr.visited, vec![g.root, l2, l1]);
}

// ---- values that are triples of chances -----------------------------------------------------

#[test]
fn triples_of_chances() {
    // negation swaps win and loss, reverses the order, and undoes itself
    let mut r = Rng::new(3);
    for _ in 0..2000 {
        let a = Wdl::sample(&mut r, 10);
        let b = Wdl::sample(&mut r, 10);
        assert_eq!(a.win + a.draw + a.loss, 1000);
        assert_eq!(a.neg().neg(), a);
        assert_eq!(a.neg().rank(), -a.rank());
        assert_eq!(le(a, b), le(b.neg(), a.neg()));
        assert!(le(Wdl::lowest(), a) && le(a, Wdl::highest()));
    }
    assert_eq!(Wdl::lowest().neg(), Wdl::highest());
    // two triples of one score: a sure draw, and an even chance of a win or a loss
    let draw = Wdl { win: 0, draw: 1000, loss: 0 };
    let coin = Wdl { win: 500, draw: 0, loss: 500 };
    assert!(draw != coin && draw.rank() == coin.rank());

    let mut searches = 0u64;
    let mut same_triple = 0u64;
    let mut other_triple = 0u64;
    for seed in 0..1500u64 {
        let p = params_for(seed);
        let g: Graph<Wdl> = random_tree(seed, &p);
        let h = g.height(g.root);
        let mut rr = Rng::new(seed ^ 0x77);
        for d in 0..=h {
            let f = negamax(&g, g.root, d, &mut Trace::new());
            // (i) by score; and, with the same move order and the full window, the very
            // same triple (section 7)
            let v2 = km_f2(&g, g.root, Wdl::lowest(), Wdl::highest(), d, &mut Trace::new());
            let vh = ab_hard(&g, g.root, Wdl::lowest(), Wdl::highest(), d, Horizon::Static, &mut Trace::new());
            let vs = ab_soft(&g, g.root, Wdl::lowest(), Wdl::highest(), d, Horizon::Static, &mut Trace::new());
            assert_eq!(v2.rank(), f.rank());
            assert_eq!(vh.rank(), f.rank());
            assert_eq!(vs.rank(), f.rank());
            if f.rank() != Wdl::lowest().rank() && f.rank() != Wdl::highest().rank() {
                assert_eq!(vs, f, "seed {seed} depth {d}");
                assert_eq!(vh, f, "seed {seed} depth {d}");
                assert_eq!(v2, f, "seed {seed} depth {d}");
            }
            // (ii)
            for _ in 0..4 {
                let (alpha, beta) = random_window::<Wdl>(&mut rr, p.span);
                let root_is_static = d == 0 || g.nodes[g.root].kids.is_empty();
                let v2 = km_f2(&g, g.root, alpha, beta, d, &mut Trace::new());
                check_km9(v2, f, alpha, beta).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
                let vh = ab_hard(&g, g.root, alpha, beta, d, Horizon::Static, &mut Trace::new());
                check_returns(Returns::FailHard, vh, f, alpha, beta, root_is_static).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
                let vs = ab_soft(&g, g.root, alpha, beta, d, Horizon::Static, &mut Trace::new());
                check_soft(vs, f, alpha, beta).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            }
            // (iv)
            let q = quiesce_minimax(&g, g.root, &mut Trace::new());
            assert_eq!(quiesce_soft(&g, g.root, Wdl::lowest(), Wdl::highest(), &mut Trace::new()).rank(), q.rank());
            assert!(ge(q, g.nodes[g.root].stat));
            searches += 1;
        }
        // (iii) by score; the triple may be another one of the same score once the table
        // changes the order of moves (counted, not asserted)
        let mut tt = Table::new();
        for it in iterative_deepening(&g, h + 1, &TtOptions::published(), &mut tt) {
            let f = negamax(&g, g.root, it.depth, &mut Trace::new());
            assert_eq!(it.value.rank(), f.rank(), "seed {seed} depth {}", it.depth);
            if it.value == f {
                same_triple += 1;
            } else {
                other_triple += 1;
            }
        }
        let dag: Graph<Wdl> = random_layered_dag(seed, &p);
        deepen_and_check(&dag, &TtOptions::published(), &format!("triples, layered graph seed {seed}"));
    }
    println!(
        "OBS triples: {searches} depths on 1500 trees; with the table, the root triple was minimax's own in {same_triple} iterations and another triple of the same score in {other_triple}"
    );
}

// ---- the generator ---------------------------------------------------------------------------

#[test]
fn generator_is_deterministic_and_varied() {
    let shape = |g: &Graph<i64>| -> Vec<(Vec<usize>, Vec<bool>, i64)> { g.nodes.iter().map(|n| (n.kids.clone(), n.forcing.clone(), n.stat)).collect() };
    let mut sizes = HashSet::new();
    let (mut trees, mut layered_shared, mut unlayered) = (0, 0, 0);
    for seed in 0..600u64 {
        let p = params_for(seed);
        let a: Graph<i64> = random_tree(seed, &p);
        let b: Graph<i64> = random_tree(seed, &p);
        assert_eq!(shape(&a), shape(&b));
        assert!(a.is_tree());
        assert!(a.height(a.root) <= p.max_depth);
        sizes.insert(a.nodes.len());
        trees += 1;
        let l: Graph<i64> = random_layered_dag(seed, &p);
        assert_eq!(shape(&l), shape(&random_layered_dag::<i64>(seed, &p)));
        // layered: every edge goes down one layer, so every path to a node has one length
        let mut layer: HashMap<usize, u32> = HashMap::new();
        layer.insert(l.root, 0);
        let mut queue = vec![l.root];
        while let Some(n) = queue.pop() {
            for &k in &l.nodes[n].kids {
                let want = layer[&n] + 1;
                match layer.get(&k) {
                    Some(&have) => assert_eq!(have, want, "seed {seed}"),
                    None => {
                        layer.insert(k, want);
                        queue.push(k);
                    }
                }
            }
        }
        if !l.is_tree() {
            layered_shared += 1;
        }
        let u: Graph<i64> = random_dag(seed, &p);
        assert_eq!(shape(&u), shape(&random_dag::<i64>(seed, &p)));
        for (i, n) in u.nodes.iter().enumerate() {
            assert!(n.kids.iter().all(|&k| k > i), "acyclic by construction");
        }
        if !u.is_tree() {
            unlayered += 1;
        }
    }
    println!("OBS generator: {trees} trees of {} different sizes; {layered_shared} layered graphs and {unlayered} other graphs with a shared position", sizes.len());
    assert!(sizes.len() > 50);
}

// ---- the harness ---------------------------------------------------------------------------

#[test]
fn harness_accepts_the_oracle() {
    let extra = hand_made();
    let mut total = HarnessReport::default();
    for kind in [Returns::KnuthMoore, Returns::FailHard, Returns::FailSoft] {
        for opts in [
            TtOptions::published(),
            TtOptions { probe: Probe::Narrow, replace: Replace::DeeperOrEqual, ..TtOptions::published() },
            TtOptions { depth_rule: DepthRule::Equal, ..TtOptions::published() },
        ] {
            let mut imp = OracleAdapter { kind, opts };
            let rep = check_under_test::<i64>(&mut imp, &extra, 0..400).unwrap_or_else(|e| panic!("{e}"));
            total.graphs += rep.graphs;
            total.full_window_searches += rep.full_window_searches;
            total.windowed_searches += rep.windowed_searches;
            total.deepening_values += rep.deepening_values;
            total.quiescence_searches += rep.quiescence_searches;
        }
    }
    // and with triples of chances
    let mut imp = OracleAdapter { kind: Returns::FailSoft, opts: TtOptions::published() };
    let rep = check_under_test::<Wdl>(&mut imp, &[], 0..400).unwrap_or_else(|e| panic!("{e}"));
    println!("OBS harness, oracle on integers: {total:?}");
    println!("OBS harness, oracle on triples: {rep:?}");
    assert!(total.deepening_values > 1000 && rep.deepening_values > 100);
}

#[test]
fn harness_rejects_wrong_solvers() {
    let extra = hand_made();
    let e1 = check_under_test::<i64>(&mut WrongLowestOnFailLow, &extra, 0..400).expect_err("wrong 1 must be rejected");
    println!("OBS harness rejects: {e1}");
    assert!(e1.contains("(ii)") && e1.contains("fail-soft"), "{e1}");
    let e2 = check_under_test::<i64>(&mut WrongNoStandPat, &extra, 0..400).expect_err("wrong 2 must be rejected");
    println!("OBS harness rejects: {e2}");
    assert!(e2.contains("(iv)"), "{e2}");
    let e3 = check_under_test::<i64>(&mut WrongTableForgetsBound, &[], 0..400).expect_err("wrong 3 must be rejected");
    println!("OBS harness rejects: {e3}");
    assert!(e3.contains("(iii)"), "{e3}");
    // each is wrong only where it is said to be: wrong 1 and wrong 2 pass check (i) on
    // every tree of the run (their full-window main search is right)
    let mut r = Rng::new(1);
    for seed in 0..200u64 {
        let p = params_for(seed);
        let g: Graph<i64> = random_tree(seed, &p);
        let f = truth(&g, g.root, TO_THE_END, &mut HashMap::new());
        assert_eq!(wrong_lowest(&g, g.root, FULL.0, FULL.1, TO_THE_END), f);
        let (alpha, beta) = random_window::<i64>(&mut r, p.span);
        check_km9(wrong_lowest(&g, g.root, alpha, beta, TO_THE_END), f, alpha, beta).unwrap();
    }
    // the same wrong solvers on triples
    assert!(check_under_test::<Wdl>(&mut WrongLowestOnFailLow, &[], 0..400).is_err());
    assert!(check_under_test::<Wdl>(&mut WrongNoStandPat, &[], 0..400).is_err());
    assert!(check_under_test::<Wdl>(&mut WrongTableForgetsBound, &[], 0..3000).is_err());
}
