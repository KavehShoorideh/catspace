//! INDEPENDENT REFERENCE for the free distance and the race count (plan 79.115 stage 1;
//! SYSTEM_SPEC 11; ledger row 114), written as a test oracle.
//!
//! Standard library only. Written without reading any code under `src/` of this crate.
//! The implementation under test is adapted to `RaceUnderTest` by someone else.
//!
//! Run alone:
//!   cd rust/engine && cargo test --offline --release -p cs_tactics --test race_reference
//!
//! ======================================================================================
//! 0. SOURCES, SAID PLAINLY
//! ======================================================================================
//! [THOMSEN] T. Thomsen, "Lambda-search in game trees - with application to Go", ICGA
//!   Journal 23(4), 203-217, 2000 (also CG 2000, LNCS 2063). THE PAPER ITSELF WAS NOT
//!   READ: the publisher page and the full text were not reachable. What was read:
//!   bibliographic records and abstract-level search summaries, and the IJCAI 2007 page of
//!   Yoshizoe, Kishimoto and Mueller, "Lambda Depth-First Proof Number Search and Its
//!   Application to Go" (https://ijcai.org/proceedings/2007/387), which summarises it.
//!   Sentences quoted from those summaries (not from the paper):
//!     * "the lambda order, a measure of how fast a player can achieve a goal"
//!     * "A lambda-n-tree is a search tree which consists of lambda-n-moves."
//!     * "Threats can be found by using null moves."   (the pass)
//!     * Definition 1: "The attacker threatens to win within a lambda order of less than n."
//!     * a summary of the other side: a lambda-n move of the answering side "averts all
//!       lower order attacker threats" (no lambda-i tree with i < n remains afterwards).
//!   The summaries do not define the pass formally and do not use the words "lowest
//!   order"; the project's own wording (the least number of own moves with the other side
//!   passing) is what is tested, and it is the starting quantity of that method (what
//!   lands if the other side only passes), not its value.
//!
//! ======================================================================================
//! 1. THE ABSTRACT PROBLEM
//! ======================================================================================
//! Nodes 0..n. For each side (0 or 1) and node, the list of nodes that side's own move
//! leads to. The other side's pass is modelled by: after a side's own move, the SAME side
//! moves again from the node reached. `no_pass[v]` says the other side cannot pass at v.
//! Goals are sets of nodes (lists of node numbers).
//!
//! FREE DISTANCE of a goal for a side at a node, limit k: the least j such that some path
//! of j own moves of that side from the node ends in the goal; 0 if the node is in the
//! goal. Found(j) when j <= k, else NotFound(k): "no way in at most k own moves", a
//! statement about k moves only, not about the goal being unreachable.
//!
//! LISTED CHOICES (not silent):
//!  L1 (no pass): a pass is needed between two consecutive own moves, at the node reached
//!     by the first. If `no_pass` holds at that node the path cannot go on through it. A
//!     path may END on such a node (the goal is then held at once, no pass is needed
//!     afterwards). The START node is not affected: the side moves from it first.
//!     If the start node itself is in the goal the distance is 0 whatever the flag says.
//!  L2 (cycles, transpositions): only the least j matters, so a node is entered at its
//!     first (least) j; revisits cannot give a smaller j.
//!  L3 (limit): k = 0 asks only whether the node is in the goal. Found iff j <= k.
//!  L4 (empty goal): never reached, NotFound(k).
//!  L5 (race, who is first): B is to move. a = free distance of A's goal for A at the node,
//!     b = least free distance over B's goals for B at the node, both with the SAME limit
//!     k. B is first where b <= a (a tie goes to B, who moves first). A is first where
//!     a < b. An empty list of B goals gives b = NotFound(k).
//!  L6 (found against NotFound(k), the sound rule): with a common limit k, a side whose
//!     distance is found has distance <= k, and the other's NotFound(k) means its
//!     distance is >= k+1, strictly more. So the side found is first, whoever moves
//!     first: A found / B NotFound -> A first (a <= k < b); B found / A NotFound -> B first
//!     (b <= k < a). This is sound only because both sides share k; with different limits
//!     it would not be, and the trait gives one k.
//!  L7 (both NotFound): Unknown.
//!  L8 (moves of the other side): the free distance of a side reads only that side's own
//!     move lists; the other side's lists are never used for it.
//!
//! AMBIGUITY LEFT OPEN: whether the pass must also be allowed at the START node of the
//! side that is to move second in a race (here: no pass is ever needed at the start, L1).
//!
//! (The harness below keeps the name asked for, `check_many`.)

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};

// ----------------------------------------------------------------------------------
// Types and the trait under test
// ----------------------------------------------------------------------------------

/// The abstract two-sided problem.
#[derive(Clone, Debug)]
pub struct Problem {
    /// `moves[node][side]` = nodes that side's own move leads to.
    pub moves: Vec<[Vec<usize>; 2]>,
    /// `no_pass[node]`: the other side cannot pass at this node.
    pub no_pass: Vec<bool>,
}

impl Problem {
    pub fn new(n: usize) -> Problem {
        Problem { moves: vec![[Vec::new(), Vec::new()]; n], no_pass: vec![false; n] }
    }
    pub fn n(&self) -> usize {
        self.moves.len()
    }
    pub fn edge(&mut self, side: usize, from: usize, to: usize) {
        self.moves[from][side].push(to);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dist {
    /// least number of own moves, at most k
    Found(u32),
    /// no way in at most k own moves (carries k)
    NotFound(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    A,
    B,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaceAnswer {
    pub a: Dist,
    pub b: Dist,
    pub first: First,
}

/// What the implementation is adapted to. Sides are 0 and 1. In `race`, A is side 0, B is
/// side 1, and B is to move.
pub trait RaceUnderTest {
    fn free_distance(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist;
    fn race(&self, p: &Problem, node: usize, goal_a: &[usize], goals_b: &[Vec<usize>], k: u32)
        -> RaceAnswer;
}

// ----------------------------------------------------------------------------------
// The oracle: plain breadth-first search with a queue
// ----------------------------------------------------------------------------------

pub fn oracle_distance(p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist {
    let n = p.n();
    let mut in_goal = vec![false; n];
    for &g in goal {
        in_goal[g] = true;
    }
    let mut dist: Vec<Option<u32>> = vec![None; n];
    dist[node] = Some(0);
    let mut q = VecDeque::new();
    q.push_back(node);
    while let Some(v) = q.pop_front() {
        let d = dist[v].unwrap();
        if in_goal[v] {
            // breadth-first order: the first goal node popped has the least distance
            return if d <= k { Dist::Found(d) } else { Dist::NotFound(k) };
        }
        if d >= k {
            continue;
        }
        if v != node && p.no_pass[v] {
            continue; // L1
        }
        for &w in &p.moves[v][side] {
            if dist[w].is_none() {
                dist[w] = Some(d + 1);
                q.push_back(w);
            }
        }
    }
    Dist::NotFound(k)
}

pub fn decide_first(a: Dist, b: Dist) -> First {
    match (a, b) {
        (Dist::Found(x), Dist::Found(y)) => {
            if y <= x {
                First::B
            } else {
                First::A
            }
        }
        (Dist::Found(_), Dist::NotFound(_)) => First::A, // L6
        (Dist::NotFound(_), Dist::Found(_)) => First::B, // L6
        (Dist::NotFound(_), Dist::NotFound(_)) => First::Unknown, // L7
    }
}

pub fn oracle_race(p: &Problem, node: usize, goal_a: &[usize], goals_b: &[Vec<usize>], k: u32)
    -> RaceAnswer {
    let a = oracle_distance(p, node, 0, goal_a, k);
    let mut b = Dist::NotFound(k);
    for g in goals_b {
        if let Dist::Found(y) = oracle_distance(p, node, 1, g, k) {
            b = match b {
                Dist::Found(x) if x <= y => Dist::Found(x),
                _ => Dist::Found(y),
            };
        }
    }
    RaceAnswer { a, b, first: decide_first(a, b) }
}

/// The oracle as an implementation of the trait (it must be accepted by the harness).
pub struct Oracle;
impl RaceUnderTest for Oracle {
    fn free_distance(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist {
        oracle_distance(p, node, side, goal, k)
    }
    fn race(&self, p: &Problem, node: usize, ga: &[usize], gb: &[Vec<usize>], k: u32) -> RaceAnswer {
        oracle_race(p, node, ga, gb, k)
    }
}

// ----------------------------------------------------------------------------------
// Deterministic generator
// ----------------------------------------------------------------------------------

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(((seed as u128 * 11400714819323198485u128) as u64) ^ 15139557640418611459)
    }
    pub fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x as u128 * 2685821657736338717u128) as u64)
    }
    pub fn below(&mut self, m: usize) -> usize {
        (self.next() % m as u64) as usize
    }
}

#[derive(Clone, Debug)]
pub struct Instance {
    pub problem: Problem,
    pub node: usize,
    pub goal_a: Vec<usize>,
    pub goals_b: Vec<Vec<usize>>,
    pub k: u32,
    pub kind: &'static str,
}

fn random_set(r: &mut Rng, n: usize) -> Vec<usize> {
    let size = 1 + r.below(2.min(n));
    let mut s: Vec<usize> = (0..size).map(|_| r.below(n)).collect();
    s.sort();
    s.dedup();
    s
}

/// Seed mod 3: 0 tree, 1 DAG (transpositions), 2 cyclic graph. Sizes 2 to 10 nodes.
pub fn generate(seed: u64) -> Instance {
    let mut r = Rng::new(seed);
    let n = 2 + r.below(9);
    let mut p = Problem::new(n);
    let kind = match seed % 3 {
        0 => "tree",
        1 => "dag",
        _ => "cyclic",
    };
    for side in 0..2 {
        match kind {
            "tree" => {
                // every node but 0 has exactly one parent for this side
                for w in 1..n {
                    let parent = r.below(w);
                    p.edge(side, parent, w);
                }
            }
            "dag" => {
                for v in 0..n {
                    for w in (v + 1)..n {
                        if r.below(4) == 0 {
                            p.edge(side, v, w);
                        }
                    }
                }
            }
            _ => {
                for v in 0..n {
                    for _ in 0..r.below(4) {
                        let w = r.below(n);
                        p.edge(side, v, w);
                    }
                }
            }
        }
    }
    for v in 0..n {
        p.no_pass[v] = r.below(4) == 0;
    }
    let node = r.below(n);
    let goal_a = random_set(&mut r, n);
    let nb = r.below(4);
    let goals_b = (0..nb).map(|_| random_set(&mut r, n)).collect();
    let k = r.below(6) as u32;
    Instance { problem: p, node, goal_a, goals_b, k, kind }
}

// ----------------------------------------------------------------------------------
// Harness
// ----------------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub instances: u64,
    pub distance_found: u64,
    pub distance_not_found: u64,
    pub a_first: u64,
    pub b_first: u64,
    pub unknown: u64,
}

/// First difference on one seed, as a message; None if the implementation agrees.
pub fn first_difference(imp: &dyn RaceUnderTest, seed: u64) -> Option<String> {
    let inst = generate(seed);
    let (p, k) = (&inst.problem, inst.k);
    for side in 0..2 {
        let want = oracle_distance(p, inst.node, side, &inst.goal_a, k);
        let got = imp.free_distance(p, inst.node, side, &inst.goal_a, k);
        if want != got {
            return Some(format!(
                "free_distance side {side}: want {want:?} got {got:?} on {inst:?}"
            ));
        }
    }
    let want = oracle_race(p, inst.node, &inst.goal_a, &inst.goals_b, k);
    let got = imp.race(p, inst.node, &inst.goal_a, &inst.goals_b, k);
    if want != got {
        return Some(format!("race: want {want:?} got {got:?} on {inst:?}"));
    }
    None
}

/// Runs the seeds; panics naming the seed on the first difference; returns the counts.
pub fn check_many(imp: &dyn RaceUnderTest, seeds: std::ops::Range<u64>) -> Counts {
    let mut c = Counts::default();
    for seed in seeds {
        if let Some(msg) = first_difference(imp, seed) {
            panic!("seed {seed}: {msg}");
        }
        let inst = generate(seed);
        c.instances += 1;
        for side in 0..2 {
            match oracle_distance(&inst.problem, inst.node, side, &inst.goal_a, inst.k) {
                Dist::Found(_) => c.distance_found += 1,
                Dist::NotFound(_) => c.distance_not_found += 1,
            }
        }
        match oracle_race(&inst.problem, inst.node, &inst.goal_a, &inst.goals_b, inst.k).first {
            First::A => c.a_first += 1,
            First::B => c.b_first += 1,
            First::Unknown => c.unknown += 1,
        }
    }
    c
}

// ----------------------------------------------------------------------------------
// Solvers: one honest naive one (layer by layer, not a queue) and deliberately wrong ones
// ----------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Solver {
    /// follow the moves of both sides for the one asked
    both_sides: bool,
    /// ignore the no-pass flag
    ignore_no_pass: bool,
    /// the no-pass flag also stops the start node
    flag_blocks_start: bool,
    /// ignore the limit k (Found whenever reachable)
    ignore_limit: bool,
    /// a tie goes to A
    tie_to_a: bool,
    /// Found against NotFound is Unknown
    found_vs_not_found_unknown: bool,
}

pub const HONEST: Solver = Solver {
    both_sides: false,
    ignore_no_pass: false,
    flag_blocks_start: false,
    ignore_limit: false,
    tie_to_a: false,
    found_vs_not_found_unknown: false,
};

impl Solver {
    fn dist(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist {
        let n = p.n();
        let limit = if self.ignore_limit { n as u32 + 1 } else { k };
        let mut layer = vec![false; n];
        layer[node] = true;
        for j in 0..=limit {
            if goal.iter().any(|&g| layer[g]) {
                return Dist::Found(j);
            }
            let mut next = vec![false; n];
            for v in 0..n {
                if !layer[v] {
                    continue;
                }
                let flagged = p.no_pass[v] && !self.ignore_no_pass;
                if flagged && (v != node || self.flag_blocks_start) {
                    continue;
                }
                let mut targets: Vec<usize> = p.moves[v][side].clone();
                if self.both_sides {
                    targets.extend(p.moves[v][1 - side].iter().copied());
                }
                for w in targets {
                    next[w] = true;
                }
            }
            layer = next;
        }
        Dist::NotFound(k)
    }
}

impl RaceUnderTest for Solver {
    fn free_distance(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist {
        self.dist(p, node, side, goal, k)
    }
    fn race(&self, p: &Problem, node: usize, ga: &[usize], gb: &[Vec<usize>], k: u32) -> RaceAnswer {
        let a = self.dist(p, node, 0, ga, k);
        let mut b = Dist::NotFound(k);
        for g in gb {
            if let Dist::Found(y) = self.dist(p, node, 1, g, k) {
                b = match b {
                    Dist::Found(x) if x < y => Dist::Found(x),
                    _ => Dist::Found(y),
                };
            }
        }
        let first = match (a, b) {
            (Dist::Found(x), Dist::Found(y)) => {
                let b_first = if self.tie_to_a { y < x } else { y <= x };
                if b_first {
                    First::B
                } else {
                    First::A
                }
            }
            (Dist::Found(_), Dist::NotFound(_)) | (Dist::NotFound(_), Dist::Found(_))
                if self.found_vs_not_found_unknown =>
            {
                First::Unknown
            }
            _ => decide_first(a, b),
        };
        RaceAnswer { a, b, first }
    }
}

// ----------------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const SEEDS: std::ops::Range<u64> = 0..3000;

    fn rejected(s: Solver) -> bool {
        catch_unwind(AssertUnwindSafe(|| {
            check_many(&s, SEEDS);
        }))
        .is_err()
    }

    #[test]
    fn oracle_accepted_by_harness() {
        check_many(&Oracle, SEEDS);
    }

    #[test]
    fn honest_naive_solver_accepted() {
        check_many(&HONEST, SEEDS);
    }

    #[test]
    fn wrong_counts_both_sides_moves_rejected() {
        assert!(rejected(Solver { both_sides: true, ..HONEST }));
    }

    #[test]
    fn wrong_ignores_no_pass_flag_rejected() {
        assert!(rejected(Solver { ignore_no_pass: true, ..HONEST }));
    }

    #[test]
    fn wrong_tie_goes_to_a_rejected() {
        assert!(rejected(Solver { tie_to_a: true, ..HONEST }));
    }

    #[test]
    fn wrong_flag_blocks_start_rejected() {
        assert!(rejected(Solver { flag_blocks_start: true, ..HONEST }));
    }

    #[test]
    fn wrong_ignores_limit_rejected() {
        assert!(rejected(Solver { ignore_limit: true, ..HONEST }));
    }

    #[test]
    fn wrong_found_against_not_found_unknown_rejected() {
        assert!(rejected(Solver { found_vs_not_found_unknown: true, ..HONEST }));
    }

    #[test]
    fn generator_is_deterministic_and_covers_kinds() {
        let x = format!("{:?}", generate(17));
        assert_eq!(x, format!("{:?}", generate(17)));
        let mut kinds = std::collections::BTreeSet::new();
        for s in 0..60 {
            kinds.insert(generate(s).kind);
        }
        assert_eq!(kinds.len(), 3);
    }

    // ---------------- worked examples by hand ----------------

    /// Chain 0 -> 1 -> 2 -> 3 for side 0. Goal {3}: from 0 three own moves, distance 3.
    /// Limit 3: Found(3). Limit 2: NotFound(2) (says nothing beyond 2 moves).
    /// From node 2: one move. From node 3: goal holds, 0. Side 1 has no moves: NotFound.
    #[test]
    fn example_chain() {
        let mut p = Problem::new(4);
        for v in 0..3 {
            p.edge(0, v, v + 1);
        }
        assert_eq!(oracle_distance(&p, 0, 0, &[3], 3), Dist::Found(3));
        assert_eq!(oracle_distance(&p, 0, 0, &[3], 2), Dist::NotFound(2));
        assert_eq!(oracle_distance(&p, 2, 0, &[3], 0), Dist::NotFound(0));
        assert_eq!(oracle_distance(&p, 2, 0, &[3], 1), Dist::Found(1));
        assert_eq!(oracle_distance(&p, 3, 0, &[3], 0), Dist::Found(0));
        assert_eq!(oracle_distance(&p, 0, 1, &[3], 9), Dist::NotFound(9));
        assert_eq!(HONEST.free_distance(&p, 0, 0, &[3], 3), Dist::Found(3));
    }

    /// Transposition: 0 -> 1 -> 2 -> 3 and a shortcut 0 -> 3. Least is 1, not 3.
    /// Goal nodes {2, 3}: node 2 is at 2, node 3 at 1: least 1. Goal {2}: 2.
    #[test]
    fn example_shortcut_and_two_goal_nodes() {
        let mut p = Problem::new(4);
        for v in 0..3 {
            p.edge(0, v, v + 1);
        }
        p.edge(0, 0, 3);
        assert_eq!(oracle_distance(&p, 0, 0, &[3], 5), Dist::Found(1));
        assert_eq!(oracle_distance(&p, 0, 0, &[2, 3], 5), Dist::Found(1));
        assert_eq!(oracle_distance(&p, 0, 0, &[2], 5), Dist::Found(2));
    }

    /// No-pass flag. Chain 0 -> 1 -> 2 with the flag at 1. Goal {2}: the way passes
    /// through 1, where the other side cannot pass, so it is not counted: NotFound for
    /// every limit. Goal {1}: ending on the flagged node counts: Found(1). A flag at the
    /// start node 0 does not matter: still Found(1) for goal {1}. A goal at the start: 0.
    /// A second way round the flagged node, 0 -> 3 -> 2, gives Found(2).
    #[test]
    fn example_no_pass() {
        let mut p = Problem::new(3);
        p.edge(0, 0, 1);
        p.edge(0, 1, 2);
        p.no_pass[1] = true;
        assert_eq!(oracle_distance(&p, 0, 0, &[2], 9), Dist::NotFound(9));
        assert_eq!(oracle_distance(&p, 0, 0, &[1], 9), Dist::Found(1));
        p.no_pass[0] = true;
        assert_eq!(oracle_distance(&p, 0, 0, &[1], 9), Dist::Found(1));
        assert_eq!(oracle_distance(&p, 1, 0, &[1], 0), Dist::Found(0));
        let mut q = Problem::new(4);
        q.edge(0, 0, 1);
        q.edge(0, 1, 2);
        q.edge(0, 0, 3);
        q.edge(0, 3, 2);
        q.no_pass[1] = true;
        assert_eq!(oracle_distance(&q, 0, 0, &[2], 9), Dist::Found(2));
    }

    /// Cycle 0 -> 1 -> 0 (side 0), goal {2} unreachable: ends with NotFound, no loop.
    #[test]
    fn example_cycle_terminates() {
        let mut p = Problem::new(3);
        p.edge(0, 0, 1);
        p.edge(0, 1, 0);
        assert_eq!(oracle_distance(&p, 0, 0, &[2], 50), Dist::NotFound(50));
        assert_eq!(oracle_distance(&p, 0, 0, &[0], 0), Dist::Found(0));
    }

    /// The other side's moves never count (L8). Side 1 has 0 -> 1; side 0 has none.
    #[test]
    fn example_other_side_never_counts() {
        let mut p = Problem::new(2);
        p.edge(1, 0, 1);
        assert_eq!(oracle_distance(&p, 0, 0, &[1], 5), Dist::NotFound(5));
        assert_eq!(oracle_distance(&p, 0, 1, &[1], 5), Dist::Found(1));
    }

    /// Race, B to move at node 0. A has a chain 0 -> 1 -> 2 (goal {2}, a = 2). B has a
    /// chain 0 -> 3 -> 4 (goal {4}, b = 2). Tie: B moves first, B first. With B's goal
    /// {3} (b = 1): B first. With A's shortcut 0 -> 2 (a = 1) and b = 2: a < b, A first.
    /// With a = 1 and B's goals {4} and {3} (least b = 1): tie, B first.
    #[test]
    fn example_race_ties_and_order() {
        let mut p = Problem::new(5);
        p.edge(0, 0, 1);
        p.edge(0, 1, 2);
        p.edge(1, 0, 3);
        p.edge(1, 3, 4);
        let r = oracle_race(&p, 0, &[2], &[vec![4]], 5);
        assert_eq!((r.a, r.b, r.first), (Dist::Found(2), Dist::Found(2), First::B));
        let r = oracle_race(&p, 0, &[2], &[vec![3]], 5);
        assert_eq!((r.b, r.first), (Dist::Found(1), First::B));
        p.edge(0, 0, 2);
        let r = oracle_race(&p, 0, &[2], &[vec![4]], 5);
        assert_eq!((r.a, r.b, r.first), (Dist::Found(1), Dist::Found(2), First::A));
        let r = oracle_race(&p, 0, &[2], &[vec![4], vec![3]], 5);
        assert_eq!((r.a, r.b, r.first), (Dist::Found(1), Dist::Found(1), First::B));
    }

    /// Race with a limit (L6, L7). Same graph without the shortcut: a = 2, b = 2.
    /// Limit 1: both NotFound(1): Unknown. B goal {3} (b = 1), limit 1, A goal {2}
    /// (a = 2 > 1): B found, A NotFound(1): B first (a >= 2 > 1 >= b). A goal {1}
    /// (a = 1), B goal {4} (b = 2), limit 1: A found, B NotFound(1): A first. No B goals,
    /// A found: A first; nothing found: Unknown.
    #[test]
    fn example_race_with_limit() {
        let mut p = Problem::new(5);
        p.edge(0, 0, 1);
        p.edge(0, 1, 2);
        p.edge(1, 0, 3);
        p.edge(1, 3, 4);
        let r = oracle_race(&p, 0, &[2], &[vec![4]], 1);
        assert_eq!((r.a, r.b, r.first), (Dist::NotFound(1), Dist::NotFound(1), First::Unknown));
        let r = oracle_race(&p, 0, &[2], &[vec![3]], 1);
        assert_eq!((r.a, r.b, r.first), (Dist::NotFound(1), Dist::Found(1), First::B));
        let r = oracle_race(&p, 0, &[1], &[vec![4]], 1);
        assert_eq!((r.a, r.b, r.first), (Dist::Found(1), Dist::NotFound(1), First::A));
        let r = oracle_race(&p, 0, &[1], &[], 3);
        assert_eq!((r.b, r.first), (Dist::NotFound(3), First::A));
        let r = oracle_race(&p, 0, &[4], &[], 3);
        assert_eq!(r.first, First::Unknown);
    }

    /// The goal already holds for both: a = 0, b = 0: tie, B first.
    #[test]
    fn example_race_both_hold() {
        let p = Problem::new(1);
        let r = oracle_race(&p, 0, &[0], &[vec![0]], 0);
        assert_eq!((r.a, r.b, r.first), (Dist::Found(0), Dist::Found(0), First::B));
    }

    #[test]
    fn obs_counts() {
        let c = check_many(&Oracle, 0..3000);
        println!(
            "OBS race_reference seeds=0..3000 instances={} distance_queries_found={} \
             distance_queries_not_found={} race_a_first={} race_b_first={} race_unknown={}",
            c.instances, c.distance_found, c.distance_not_found, c.a_first, c.b_first, c.unknown
        );
        assert_eq!(c.a_first + c.b_first + c.unknown, c.instances);
        assert!(c.a_first > 0 && c.b_first > 0 && c.unknown > 0);
        assert!(c.distance_found > 0 && c.distance_not_found > 0);
    }
}
