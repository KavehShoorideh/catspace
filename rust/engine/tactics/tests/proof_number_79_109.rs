//! PLAN 79.109, TEST (a): THE ALGORITHM ALONE (parts A and B) on small made trees with answers worked BY HAND from the published rules (docs/ANALYST_PLAN.md `## 79.109 BUILT`, (1), the numbered steps). No game, no goal.
//! The hand work is in the comments next to each check; it was done from the rules before the code was run. A "budget" of N is: the problem says `spent` once N open nodes have been expanded (a node decided by itself, a proven or disproven leaf, is read when it is entered and is not an expansion: delayed evaluation, steps 5 to 7).
//! Run: `timeout 600 cargo test --offline --release -p cs_tactics --test proof_number_79_109`.
use cs_tactics::subgoal::proof_number::{solve, Disproof, Expansion, Mover, Problem, Status};
use cs_tactics::subgoal::proof_table::{Numbers, Table, INF};
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq)]
enum Kind { Proven, Rules, /** disproven by the limit where no own move is left, else open */ LimitOpen, Open }

struct Spec { mover: Mover, kind: Kind, kids: Vec<usize> }

/// A made tree (a graph where two parents may share a child, and a child may be a parent's ancestor). A node is (id, reach); the key is the id.
struct Tree { specs: Vec<Spec>, budget: Option<usize>, expanded: HashSet<usize> }

impl Tree {
    fn new(specs: Vec<Spec>) -> Self { Tree { specs, budget: None, expanded: HashSet::new() } }
    fn with_budget(mut self, n: usize) -> Self { self.budget = Some(n); self }
}

impl Problem for Tree {
    type Node = (usize, u32);
    type Key = usize;
    fn key(&self, n: &(usize, u32)) -> usize { n.0 }
    fn mover(&self, n: &(usize, u32)) -> Mover { self.specs[n.0].mover }
    fn reach(&self, n: &(usize, u32)) -> u32 { n.1 }
    fn status(&mut self, n: &mut (usize, u32)) -> Status {
        match self.specs[n.0].kind {
            Kind::Proven => Status::Proven,
            Kind::Rules => Status::Disproven(Disproof::Rules),
            Kind::LimitOpen if n.1 == 0 => Status::Disproven(Disproof::Limit),
            _ => Status::Open,
        }
    }
    fn children(&mut self, n: &mut (usize, u32)) -> Expansion<(usize, u32)> { self.expanded.insert(n.0); Expansion::Children(self.specs[n.0].kids.iter().map(|&k| (k, n.1.saturating_sub(1))).collect()) }
    fn spent(&mut self) -> bool { self.budget.is_some_and(|b| self.expanded.len() >= b) }
}

fn sp(mover: Mover, kind: Kind, kids: &[usize]) -> Spec { Spec { mover, kind, kids: kids.to_vec() } }
use Mover::{Asker as A, Defender as D};

/// The tree of the hand work: R (asker): A, B. A (defender): a1 proven, a2. a2 (asker): a2x proven. B (defender): b1 disproven by the rules, b2. b2 (asker): b2x proven.
/// ids: 0 R, 1 A, 2 B, 3 a1, 4 a2, 5 a2x, 6 b1, 7 b2, 8 b2x
fn tree_one() -> Vec<Spec> {
    vec![sp(A, Kind::Open, &[1, 2]), sp(D, Kind::Open, &[3, 4]), sp(D, Kind::Open, &[6, 7]), sp(A, Kind::Proven, &[]), sp(A, Kind::Open, &[5]), sp(A, Kind::Proven, &[]), sp(A, Kind::Rules, &[]), sp(A, Kind::Open, &[8]), sp(A, Kind::Proven, &[])]
}

fn root_after(budget: usize) -> (Numbers, usize) {
    let mut t = Tree::new(tree_one()).with_budget(budget);
    let mut table = Table::new();
    let a = solve(&mut t, &mut table, (0, 8));
    (a.numbers, a.opened as usize)
}

#[test]
fn numbers_at_the_root_after_each_expansion_by_hand() {
    // N = 0: the root is read: not in the table, 1 and 1 (step 1, step 5), and the resource is gone before it is expanded.
    assert_eq!(root_after(0).0, Numbers { pn: 1, dn: 1 });
    // N = 1: R expanded: two unknown children, each 1 and 1. R is an OR node: pn = min(1, 1) = 1, dn = 1 + 1 = 2 (step 2).
    assert_eq!(root_after(1).0, Numbers { pn: 1, dn: 2 });
    // N = 2: R's most proving child is the first of equal pn: A (step 10). A expanded: a1 and a2 unknown, A is an AND node: pn = 1 + 1 = 2, dn = min(1, 1) = 1 (step 3). R: A (2, 1), B (1, 1): pn = 1, dn = 1 + 1 = 2.
    assert_eq!(root_after(2).0, Numbers { pn: 1, dn: 2 });
    // N = 3: R's least pn child is now B (1 against 2): B is expanded: b1, b2 unknown: B (2, 1) (an AND node: pn = 1 + 1, dn = min(1, 1)). B's thresholds are pt = min(inf, 2 + 1) = 3 and dt = inf, so B is not left yet (pn 2 < 3): its least dn child is b1 (first of equal), thresholds pt = 3 - 2 + 1 = 2 and dt = min(inf, 1 + 1) = 2;
    // b1 is read and found disproven by the rules (step 7): (inf, 0). B: dn = min(0, 1) = 0: B is disproven (inf, 0), b2 never opened. R: A (2, 1), B (inf, 0): pn = min(2, inf) = 2, dn = 1 + 0 = 1.
    // R's thresholds are infinity, so it goes on: its least pn child is A (pt = min(inf, inf + 1) = inf): A's least dn child is a1 (first of equal), proven when read (0, inf): A: pn = 0 + 1 = 1, dn = min(inf, 1) = 1.
    // A's next child is a2, whose expansion would be the fourth: the resource is gone. R: A (1, 1), B (inf, 0): pn = 1, dn = 1 + 0 = 1.
    assert_eq!(root_after(3).0, Numbers { pn: 1, dn: 1 });
    // N = 4: a2 expanded: its one child a2x is unknown, then proven when read: a2 = (0, inf). A: a1 and a2 proven: pn = 0 + 0 = 0, dn = inf: proven. R: pn = 0: proven (step 12).
    let (n4, opened) = root_after(4);
    assert_eq!(n4, Numbers { pn: 0, dn: INF });
    assert_eq!(opened, 4, "R, A, B, a2 were expanded; B was not needed again");
}

#[test]
fn a_proven_tree_names_its_proving_first_step() {
    let mut t = Tree::new(tree_one());
    let mut table = Table::new();
    let a = solve(&mut t, &mut table, (0, 8));
    assert_eq!(a.numbers, Numbers { pn: 0, dn: INF });
    // step 13: the first child of the root with pn = 0 is A (B is disproven by b1 and never proves)
    assert_eq!(a.proving.map(|n| n.0), Some(1));
    assert!(!a.spent);
}

#[test]
fn a_disproven_tree_and_the_reach_of_its_disproof() {
    // R (asker): B1, B2 (defenders). B1: d1, disproven by the rules. B2: d2, a node disproven by the limit where no own move is left.
    // By hand: R expanded (1): children (1,1), (1,1). B1 chosen (first of equal pn): expanded (2): its one child d1 is read: (inf, 0): B1 = (pn = inf, dn = min = 0): disproven. R: B1 (inf, 0), B2 (1, 1): pn = 1, dn = 0 + 1 = 1.
    // B2 chosen: expanded (3): d2 at reach 0 is disproven by the limit: B2 disproven. R: pn = min(inf, inf) = inf, dn = 0 + 0 = 0: disproven (step 2, step 12), and by the limit (one of its disproofs is).
    let specs = vec![sp(A, Kind::Open, &[1, 2]), sp(D, Kind::Open, &[3]), sp(D, Kind::Open, &[4]), sp(A, Kind::Rules, &[]), sp(A, Kind::LimitOpen, &[])];
    let mut table = Table::new();
    let mut t = Tree::new(specs);
    // reach 1 at the root: the children have reach 0 and d2 (reach 0 at B2's child) is cut by the limit
    let a = solve(&mut t, &mut table, (0, 1));
    assert_eq!(a.numbers, Numbers { pn: INF, dn: 0 });
    assert_eq!(a.opened, 3);
    assert!(a.proving.is_none());
    // the disproof is by the limit: it holds at reach 1 and less, and not at a greater reach (the rule of the table)
    assert!(table.lookup(&0, 1).is_some_and(|h| h.numbers.dn == 0 && h.by_limit));
    assert!(table.lookup(&0, 0).is_some());
    assert!(table.lookup(&0, 2).is_none(), "a disproof by the limit may not be used at a greater reach");
    // the disproof of B1 is by the rules: it holds at any reach
    assert!(table.lookup(&1, 9).is_some_and(|h| h.numbers.dn == 0 && !h.by_limit));
}

#[test]
fn a_transposition_is_read_once() {
    // R (defender): A, B (asker nodes); both have the one child X (asker), X has the one child x1, proven. R is proven when A and B are.
    // ids: 0 R, 1 A, 2 B, 3 X, 4 x1. By hand: R expanded (1), A (2), X (3): x1 is read as proven: X = (0, inf): A = (0, inf). R (defender): pn = 0 + 1 = 1. B expanded (4): its child X is in the table, proven: B = (0, inf). R: pn = 0: proven.
    // X is expanded once (4 nodes expanded), though two parents lead to it.
    let specs = vec![sp(D, Kind::Open, &[1, 2]), sp(A, Kind::Open, &[3]), sp(A, Kind::Open, &[3]), sp(A, Kind::Open, &[4]), sp(A, Kind::Proven, &[])];
    let mut table = Table::new();
    let mut t = Tree::new(specs);
    let a = solve(&mut t, &mut table, (0, 8));
    assert_eq!(a.numbers, Numbers { pn: 0, dn: INF });
    assert_eq!(a.opened, 4);
}

#[test]
fn a_position_met_again_on_the_line_is_not_proven_and_is_not_stored() {
    // R (asker): C, D (defenders). C has the one child R (the same key: the line comes round). D has the one child d1, proven.
    // ids: 0 R, 1 C, 2 D, 3 d1. By hand (step 14): R expanded (1); C expanded (2): its child is R, on the path: (inf, 0), so C (defender) has dn = 0: disproven, resting on the path: not stored as a disproof.
    // R: C (inf, 0), D (1, 1): pn = 1, dn = 0 + 1 = 1. D expanded (3): d1 proven: D proven. R: pn = 0: proven, by D (not by C).
    let specs = vec![sp(A, Kind::Open, &[1, 2]), sp(D, Kind::Open, &[0]), sp(D, Kind::Open, &[3]), sp(A, Kind::Proven, &[])];
    let mut table = Table::new();
    let mut t = Tree::new(specs);
    let a = solve(&mut t, &mut table, (0, 8));
    assert_eq!(a.numbers, Numbers { pn: 0, dn: INF });
    assert_eq!(a.proving.map(|n| n.0), Some(2));
    assert_eq!(a.opened, 3);
    // C holds no disproof in the table: only the numbers stored before its child was searched (step 8)
    assert!(table.lookup(&1, 8).is_none_or(|h| h.numbers.dn != 0), "a disproof resting on the line coming round is not stored");
}

#[test]
fn a_line_that_only_comes_round_proves_nothing() {
    // R (asker): C. C (defender): R. Nothing else. R expanded (1), C expanded (2): R is on the path: C disproven resting on the path; R: pn = inf, dn = 0 + ... = 0: not proven for the asker.
    let specs = vec![sp(A, Kind::Open, &[1]), sp(D, Kind::Open, &[0])];
    let mut table = Table::new();
    let mut t = Tree::new(specs);
    let a = solve(&mut t, &mut table, (0, 8));
    assert_eq!(a.numbers, Numbers { pn: INF, dn: 0 });
    assert!(a.proving.is_none());
    assert_eq!(a.opened, 2);
    assert!(table.lookup(&1, 8).is_none_or(|h| h.numbers.dn != 0));
}

#[test]
fn the_table_reads_again_what_the_limit_closed_and_keeps_what_was_proved() {
    // the same problem asked twice with one table: first at reach 1, where the limit closes the line; then at reach 3 where it does not.
    // R (asker): X (defender): y (asker, LimitOpen: closed by the limit at reach 0, else open with the one child z proven). ids: 0 R, 1 X, 2 y, 3 z.
    let specs = || vec![sp(A, Kind::Open, &[1]), sp(D, Kind::Open, &[2]), sp(A, Kind::LimitOpen, &[3]), sp(A, Kind::Proven, &[])];
    let mut table = Table::new();
    // reach 1: R has reach 1, X reach 0, y reach 0: y is disproven by the limit; X (defender, one child) disproven; R disproven: by the limit.
    let first = solve(&mut Tree::new(specs()), &mut table, (0, 1));
    assert_eq!(first.numbers, Numbers { pn: INF, dn: 0 });
    // reach 3: the entries by the limit (read with 1 or less) are not used: the line is read again and proven.
    let second = solve(&mut Tree::new(specs()), &mut table, (0, 3));
    assert_eq!(second.numbers, Numbers { pn: 0, dn: INF });
    // a proof stays at a smaller reach: asked at reach 1 again it is held (a proof holds at any greater count, and nothing is read: it is the table's answer)
    let third = solve(&mut Tree::new(specs()), &mut table, (0, 3));
    assert_eq!(third.opened, 0, "a proved root is answered by the table with nothing opened");
    assert_eq!(third.proving.map(|n| n.0), Some(1));
}

#[test]
fn the_table_by_itself() {
    let mut t: Table<u32> = Table::new();
    assert!(t.lookup(&1, 0).is_none());
    t.store(1, Numbers { pn: 0, dn: INF }, 2, false);
    assert!(t.lookup(&1, 9).is_some(), "a proof holds at a greater reach");
    assert!(t.lookup(&1, 0).is_some(), "and at a smaller one: it is a proof");
    t.store(1, Numbers { pn: INF, dn: 0 }, 2, false);
    assert_eq!(t.lookup(&1, 2).unwrap().numbers.pn, 0, "a proof is not replaced");
    t.store(2, Numbers { pn: INF, dn: 0 }, 2, true);
    assert!(t.lookup(&2, 2).is_some() && t.lookup(&2, 1).is_some());
    assert!(t.lookup(&2, 3).is_none(), "a disproof by the limit holds at that reach or a smaller one only");
    t.store(3, Numbers { pn: INF, dn: 0 }, 2, false);
    assert!(t.lookup(&3, 99).is_some(), "a disproof by the rules holds always");
    t.store(4, Numbers { pn: 3, dn: 5 }, 1, false);
    assert_eq!(t.lookup(&4, 7).unwrap().numbers, Numbers { pn: 3, dn: 5 });
    assert_eq!(t.stats().entries, 4);
}
