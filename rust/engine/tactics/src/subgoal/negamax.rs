//! PLAN 79.111 PART (A), ALPHA-BETA IN THE NEGAMAX FORM WITH A TABLE, ITERATIVE DEEPENING AND QUIESCENCE, THE ALGORITHM ONCE (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method", part "THE OTHER SIDE'S READING, THE FORM DECIDED"; ledger row 112; piece: tactical reasoner, layer 4; audit piece 1, "the reading of the other side").
//! Game-free and goal-free: it names no goal, no end, no side and no object of a game. A problem is given through the trait `Problem`; the values the table keeps are in `value_table::Table`.
//!
//! METHOD AND SOURCES (looked up; the numbered steps are in docs/ANALYST_PLAN.md, `## 79.111 BUILT`, (1); the step numbers below are theirs): alpha-beta pruning, Knuth and Moore, "An Analysis of Alpha-Beta Pruning", Artificial Intelligence 6 (1975), as set out in the negamax, fail-soft form on chessprogramming.org "Alpha-Beta" and "Negamax"; quiescence search with the standing value ("stand pat") on "Quiescence Search"; the table on "Transposition Table"; the deepening on "Iterative Deepening". Each step of the method is marked `// STEP n` where the body does it.
//!
//! INTERFACE (written before the body).
//!   `trait Problem`   what a problem gives: `key(&Node) -> Key` (the node's identity: equal keys are the same node for the table, and a move is named by the key of the node it leads to), `standing(&mut self, &Node) -> i64` (the value of the node as it stands, for the side to move there: what the mover has if it makes no further move; a node the rules end has its end's value here), `moves(&mut self, &Node) -> Vec<Node>` (the nodes after every move of the mover; empty where there is none or the rules end the game), `forcing(&mut self, &Node) -> Vec<Node>` (the nodes after the moves quiescence reads: a subset of `moves` in meaning; empty where nothing is proposed), `spent(&mut self) -> bool` (the resource is gone: the problem's budget of positions or the clock; asked at the entry of every node).
//!   Values are integers of the MOVER at the node (`INF` is the sentinel beyond every value). A child's answer is turned round: the value of a move is the minus of the child's.
//!   `Negamax::new(problem, table)`; then `search(node, depth, alpha, beta) -> Found`   (step 2: the node read to `depth` plies, then by quiescence), `quiesce(node, alpha, beta) -> Found`   (step 7), `deepen(root, max_depth, alpha, beta) -> Deepened`   (step 9: depth 1 up to `max_depth`, every depth's answer, the table kept).
//!   `Found { value, bound, best }`: the value (fail-soft: it may lie outside the window), whether it is `Exact`, a `Lower` bound (the true value is at least it: the search was cut at the ceiling) or an `Upper` bound (at most it: nothing reached the floor), and the best move as the key of the node it leads to.
//!   `Deepened { answers, spent_at }`: for each depth FINISHED its `DepthAnswer { depth, value, bound, best }`, and the depth the resource ended, which is not answered (the last depth finished is the answer).
//!   `Negamax::counts() -> Counts`: nodes entered (every call of search or quiesce), nodes of quiescence, cuts at the ceiling, answers out of the table, nodes where the table's move came first and was the cut.
//! WHO CALLS. The kind `againsts::negamax` (part C) through its problem; the tests of part (a) with small made problems.
//! WHAT IT DOES NOT HAVE (said, not hidden): no repetition handling (a problem whose graph has cycles must end them in `moves`); no aspiration windows, no null move, no history heuristic, no extensions, no replacement scheme in the table; the order of the moves is the problem's, but for the table's best move first.
use super::value_table::{Bound, Entry, Table};
use std::hash::Hash;

/// The sentinel beyond every value (a value, a window's end). Not a limit of work.
pub const INF: i64 = i64::MAX / 2;

/// The problem the algorithm is given (see the head).
pub trait Problem {
    type Node: Clone;
    type Key: Copy + Eq + Hash;
    fn key(&self, n: &Self::Node) -> Self::Key;
    fn standing(&mut self, n: &Self::Node) -> i64;
    fn moves(&mut self, n: &Self::Node) -> Vec<Self::Node>;
    fn forcing(&mut self, n: &Self::Node) -> Vec<Self::Node>;
    fn spent(&mut self) -> bool;
}

/// What a search of a node gives (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found<K> { pub value: i64, pub bound: Bound, pub best: Option<K> }

/// One depth of the deepening, finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthAnswer<K> { pub depth: u32, pub value: i64, pub bound: Bound, pub best: Option<K> }

/// What `deepen` gives (see the head). `spent_at`: the depth the resource ended (unfinished, not in `answers`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deepened<K> { pub answers: Vec<DepthAnswer<K>>, pub spent_at: Option<u32> }

/// What the search counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts { pub nodes: u64, pub quiet_nodes: u64, pub cuts: u64, pub table_answers: u64, pub table_move_cuts: u64 }

/// The search: a problem, a table, the counts, and whether the resource ended it.
pub struct Negamax<'a, P: Problem> { problem: &'a mut P, table: &'a mut Table<P::Key>, counts: Counts, spent: bool }

/// The window a value was found in decides its kind (Knuth and Moore: a value at or below the floor says only "at most", at or above the ceiling "at least").
fn bound_of(value: i64, alpha0: i64, beta: i64) -> Bound { if value <= alpha0 { Bound::Upper } else if value >= beta { Bound::Lower } else { Bound::Exact } }

impl<'a, P: Problem> Negamax<'a, P> {
    pub fn new(problem: &'a mut P, table: &'a mut Table<P::Key>) -> Self { Negamax { problem, table, counts: Counts::default(), spent: false } }
    pub fn counts(&self) -> Counts { self.counts }
    /// Whether the resource ended the search (a result found after that is not to be trusted).
    pub fn spent(&self) -> bool { self.spent }

    /// STEP 5 (the table's move first): put the move that leads to `best` at the head of the list; the others keep the order the problem gave.
    fn ordered(&self, mut v: Vec<P::Node>, best: Option<P::Key>) -> Vec<P::Node> {
        if let Some(b) = best { if let Some(i) = v.iter().position(|n| self.problem.key(n) == b) { let n = v.remove(i); v.insert(0, n); } }
        v
    }

    /// STEPS 1 to 6, 8: the node read `depth` plies and then by quiescence, in the window (alpha, beta), fail-soft.
    pub fn search(&mut self, n: &P::Node, depth: u32, alpha: i64, beta: i64) -> Found<P::Key> {
        // STEP 2: at depth 0 the node is read by quiescence (STEP 7)
        if depth == 0 { return self.quiesce(n, alpha, beta); }
        self.counts.nodes += 1;
        let key = self.problem.key(n);
        // the resource is asked at the entry of every node; what is read after it ended is not stored
        if self.problem.spent() { self.spent = true; return Found { value: self.problem.standing(n), bound: Bound::Exact, best: None }; }
        // STEP 4: the table is probed; an entry of the same depth answers where its bound allows; its best move is kept for the order
        let probe = self.table.probe(&key, depth, alpha, beta);
        if let Some((value, bound)) = probe.value { self.counts.table_answers += 1; return Found { value, bound, best: probe.best }; }
        let moves = self.problem.moves(n);
        // STEP 8: a node with no move stands where it is (the rules end it, or the mover has none)
        if moves.is_empty() { let value = self.problem.standing(n); self.table.store(key, Entry { depth, bound: Bound::Exact, value, best: None }); return Found { value, bound: Bound::Exact, best: None }; }
        let moves = self.ordered(moves, probe.best);
        let alpha0 = alpha;
        let mut alpha = alpha;
        // STEP 3: the best value so far starts below every value
        let mut best_value = -INF;
        let mut best: Option<P::Key> = None;
        for (i, m) in moves.iter().enumerate() {
            // STEP 1: a child's answer is turned round, and so is the window
            let child = self.search(m, depth - 1, -beta, -alpha);
            let score = -child.value;
            if self.spent { return Found { value: best_value.max(score), bound: Bound::Exact, best }; }
            if score > best_value {
                best_value = score;
                best = Some(self.problem.key(m));
                if score > alpha { alpha = score; }
            }
            // STEP 3 (fail soft): a value at or above the ceiling ends the node, and the best value, not the ceiling, is returned
            if score >= beta {
                self.counts.cuts += 1;
                if i == 0 && probe.best.is_some() { self.counts.table_move_cuts += 1; }
                break;
            }
        }
        // STEP 6: the value, its kind by the window it was found in, and the best move are stored
        let bound = bound_of(best_value, alpha0, beta);
        self.table.store(key, Entry { depth, bound, value: best_value, best });
        Found { value: best_value, bound, best }
    }

    /// STEP 7: quiescence search with the standing value. The mover may stand on the node as it is: that value is tested against the ceiling before anything is read; it raises the floor; then only the forcing moves are read, in turn for both sides, until nothing is proposed. The answer is stored at depth 0.
    pub fn quiesce(&mut self, n: &P::Node, alpha: i64, beta: i64) -> Found<P::Key> {
        self.counts.nodes += 1;
        self.counts.quiet_nodes += 1;
        let key = self.problem.key(n);
        // STEP 7a: the standing value
        let stand = self.problem.standing(n);
        if self.problem.spent() { self.spent = true; return Found { value: stand, bound: Bound::Exact, best: None }; }
        let probe = self.table.probe(&key, 0, alpha, beta);
        if let Some((value, bound)) = probe.value { self.counts.table_answers += 1; return Found { value, bound, best: probe.best }; }
        let alpha0 = alpha;
        let mut best_value = stand;
        let mut best: Option<P::Key> = None;
        // STEP 7b: standing is tested against the ceiling before anything is read (the cut of "stand pat")
        if best_value >= beta {
            self.table.store(key, Entry { depth: 0, bound: Bound::Lower, value: best_value, best });
            return Found { value: best_value, bound: Bound::Lower, best };
        }
        // STEP 7c: standing raises the floor
        let mut alpha = alpha.max(best_value);
        // STEP 7d: the forcing moves are read with the window turned round
        let forcing = self.problem.forcing(n);
        let forcing = self.ordered(forcing, probe.best);
        for (i, m) in forcing.iter().enumerate() {
            let child = self.quiesce(m, -beta, -alpha);
            let score = -child.value;
            if self.spent { return Found { value: best_value.max(score), bound: Bound::Exact, best }; }
            if score >= beta {
                self.counts.cuts += 1;
                if i == 0 && probe.best.is_some() { self.counts.table_move_cuts += 1; }
                let k = self.problem.key(m);
                self.table.store(key, Entry { depth: 0, bound: Bound::Lower, value: score, best: Some(k) });
                return Found { value: score, bound: Bound::Lower, best: Some(k) };
            }
            if score > best_value { best_value = score; best = Some(self.problem.key(m)); }
            if score > alpha { alpha = score; }
        }
        let bound = bound_of(best_value, alpha0, beta);
        self.table.store(key, Entry { depth: 0, bound, value: best_value, best });
        Found { value: best_value, bound, best }
    }

    /// STEP 9: iterative deepening. The root is read at depth 1, then 2, up to `max_depth`, each depth in the window (alpha, beta) with the table kept, so that the move found at the depth before is tried first at the next. Every depth finished is answered; where the resource ends a depth that depth is not answered and the search stops: the last depth finished is the answer.
    pub fn deepen(&mut self, root: &P::Node, max_depth: u32, alpha: i64, beta: i64) -> Deepened<P::Key> {
        let mut out = Deepened { answers: vec![], spent_at: None };
        for depth in 1..=max_depth {
            let f = self.search(root, depth, alpha, beta);
            if self.spent { out.spent_at = Some(depth); break; }
            out.answers.push(DepthAnswer { depth, value: f.value, bound: f.bound, best: f.best });
        }
        out
    }
}
