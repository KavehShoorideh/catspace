//! PLAN 79.113 (a): the B* search on small made trees, the answers worked by hand before the run (the hand work is in the comments of each test). Ids are in the order the nodes are made: the root 0, its arcs 1.., then the children of each node expanded, in the order of expansion.
use cs_tactics::subgoal::bstar::{search, Answer, Ended, Problem};

/// A made tree: node `i` is `(ours moves there, (pess, opt), is_end, children)`. `budget`: the calls of `children` allowed (the root's is the first); then `spent`.
struct Tree { nodes: Vec<(bool, (i64, i64), bool, Vec<usize>)>, calls: usize, budget: usize }

impl Problem for Tree {
    type Node = usize;
    fn children(&mut self, n: &usize) -> Vec<usize> { self.calls += 1; self.nodes[*n].3.clone() }
    fn ours(&self, n: &usize) -> bool { self.nodes[*n].0 }
    fn is_end(&mut self, n: &usize) -> bool { self.nodes[*n].2 }
    fn first_pair(&mut self, n: &usize) -> (i64, i64) { self.nodes[*n].1 }
    fn spent(&mut self) -> bool { self.calls >= self.budget }
}

/// Build from a list `(ours, pair, children)` (no ends).
fn tree(v: Vec<(bool, (i64, i64), Vec<usize>)>, budget: usize) -> Tree { Tree { nodes: v.into_iter().map(|(o, p, c)| (o, p, false, c)).collect(), calls: 0, budget } }

fn pair_of(a: &Answer, id: usize) -> (i64, i64) { let p = a.pairs.iter().find(|p| p.id == id).unwrap(); (p.pess, p.opt) }

#[test]
fn an_only_arc_reads_nothing() {
    // root has one arc: it is the answer, nothing is expanded.
    let mut t = tree(vec![(true, (0, 0), vec![1]), (false, (3, 4), vec![])], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!(a.arc, Some(0));
    assert_eq!(a.ended, Ended::OnlyArc);
    assert!(a.expanded.is_empty());
    assert_eq!(t.calls, 1);
}

#[test]
fn separation_at_once() {
    // arcs a (5,6), b (1,3), c (0,4): a.pess 5 >= 3 and 4. Separated before anything is read.
    let mut t = tree(vec![(true, (0, 0), vec![1, 2, 3]), (false, (5, 6), vec![]), (false, (1, 3), vec![]), (false, (0, 4), vec![])], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert!(a.expanded.is_empty());
    assert_eq!(a.arc_history, vec![vec![(5, 6), (1, 3), (0, 4)]]);
    println!("OBS 79.113 separation at once: arc {:?} expanded {}", a.arc, a.expanded.len());
}

#[test]
fn separation_after_proving_the_best() {
    // arcs a (2,8), b (1,3). a.pess 2 < b.opt 3: not yet. BEST is a (opt 8) and has the top pess: trees of equal size (1 and 1), so PROVEBEST: a is expanded (id 1).
    // a's kids (the other side moves at a): 3 (6,7) and 4 (5,9); a = min/min = (5,7). 5 >= 3: separation. Expanded [1].
    let mut t = tree(vec![
        (true, (0, 0), vec![1, 2]),
        (false, (2, 8), vec![3, 4]),
        (false, (1, 3), vec![]),
        (true, (6, 7), vec![]),
        (true, (5, 9), vec![]),
    ], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![1]);
    assert_eq!(a.arc_history, vec![vec![(2, 8), (1, 3)], vec![(5, 7), (1, 3)]]);
    assert_eq!(pair_of(&a, 1), (5, 7));
    println!("OBS 79.113 separation after proving the best: expanded {:?} arcs after {:?}", a.expanded, a.arc_history.last().unwrap());
}

#[test]
fn separation_after_disproving_the_rest() {
    // arcs a (4,9), b (1,8). BEST a: top opt and top pess; trees 1 and 1: PROVEBEST, a expanded (id 1): kids 3 (4,9), 4 (5,10): a = (min 4, min 9) = (4,9), unchanged.
    // Now a's tree is 3 nodes, b's 1: DISPROVEREST on b (id 2): kids 5 (0,3), 6 (2,3): b = (0,3). a.pess 4 >= 3: separation on a. Expanded [1, 2].
    let mut t = tree(vec![
        (true, (0, 0), vec![1, 2]),
        (false, (4, 9), vec![3, 4]),
        (false, (1, 8), vec![5, 6]),
        (true, (4, 9), vec![]),
        (true, (5, 10), vec![]),
        (true, (0, 3), vec![]),
        (true, (2, 3), vec![]),
    ], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![1, 2]);
    assert_eq!(a.arc_history, vec![vec![(4, 9), (1, 8)], vec![(4, 9), (1, 8)], vec![(4, 9), (0, 3)]]);
    println!("OBS 79.113 separation after disproving the rest: expanded {:?}, arcs {:?}", a.expanded, a.arc_history);
}

fn six_node_tree(budget: usize) -> Tree {
    // arcs a (1,9) and b (2,5). a (other side to move) has kids x (0,9) and y (2,9), both ours to move; x has kids x1 (3,4), x2 (6,7); b has kids b1 (0,1), b2 (1,2).
    // ids: root 0, a 1, b 2, x 3, y 4, x1 5, x2 6, b1 7, b2 8.
    tree(vec![
        (true, (0, 0), vec![1, 2]),
        (false, (1, 9), vec![3, 4]),
        (false, (2, 5), vec![7, 8]),
        (true, (0, 9), vec![5, 6]),
        (true, (2, 9), vec![]),
        (false, (3, 4), vec![]),
        (false, (6, 7), vec![]),
        (true, (0, 1), vec![]),
        (true, (1, 2), vec![]),
    ], budget)
}

#[test]
fn pairs_backed_up_at_a_node_of_each_side() {
    // by hand: 1) a.pess 1 < b.pess 2, so BEST (a, opt 9) does not have the top pess: PROVEBEST; a is a leaf: expanded; a = min(x, y) = (min(0,2), min(9,9)) = (0,9).
    // 2) the same: a open, descend: the other side moves at a, so the kid with the LOWEST pess: x (0). x is a leaf: expanded; ours at x: max/max of (3,4) and (6,7) = (6,7). a = min((6,7), (2,9)) = (2,7).
    // 3) arcs a (2,7), b (2,5): top pess tie, then the higher opt: a; 2 >= 5 no. BEST a has the top pess (tie): the trees: a has a, x, y, x1, x2 = 5; b 1: DISPROVEREST on b: expanded; b = min/min of (0,1), (1,2) = (0,1).
    // 4) a.pess 2 >= b.opt 1: separation, arc a. Expanded [1, 3, 2]; arcs after each: [(1,9),(2,5)] [(0,9),(2,5)] [(2,7),(2,5)] [(2,7),(0,1)].
    let mut t = six_node_tree(usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![1, 3, 2]);
    assert_eq!(a.arc_history, vec![vec![(1, 9), (2, 5)], vec![(0, 9), (2, 5)], vec![(2, 7), (2, 5)], vec![(2, 7), (0, 1)]]);
    assert_eq!(pair_of(&a, 3), (6, 7));
    assert_eq!(pair_of(&a, 1), (2, 7));
    assert_eq!(pair_of(&a, 2), (0, 1));
    println!("OBS 79.113 back-up: expanded {:?}, arcs {:?}", a.expanded, a.arc_history);
}

#[test]
fn the_resource_ends_it() {
    // the tree above with 3 calls of `children` (the root's and two expansions): a and x are expanded, then spent. The arcs stand at (2,7) and (2,5): no separation; the arc given is the highest pess, the tie by the higher opt: a (0).
    let mut t = six_node_tree(3);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Resource));
    assert_eq!(a.expanded, vec![1, 3]);
    // a budget of the root's call only: spent at the first test after the first pair: nothing expanded; the arcs (1,9) and (2,5): the highest pess is b (1)
    let mut t = six_node_tree(1);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(1), Ended::Resource));
    assert!(a.expanded.is_empty());
    println!("OBS 79.113 resource: ended {:?} arc {:?}", a.ended, a.arc);
}

#[test]
fn proving_goes_down_both_sides_and_disproving_ends_it() {
    // arcs a (0,9) and b (1,2); a (the other side to move) has one kid x (0,9) (ours to move), x has kids p (0,3) and q (0,8) (the other side), q has kids q1 (0,2), q2 (0,2) (ours), p has kids p1 (0,0), p2 (0,0), q1 has a kid r (0,0).
    // ids: root 0, a 1, b 2, x 3, p 4, q 5, q1 6, q2 7, p1 8, p2 9, r 10.
    // 1) a.pess 0 < b.pess 1: PROVEBEST a: expanded; a = (0,9).
    // 2) PROVEBEST a again: descend to x (the only kid): expanded; ours at x: max/max of p (0,3) and q (0,8) = (0,8); a = (0,8).
    // 3) PROVEBEST a: down a to x; ours at x: the highest opt: q (8): expanded; q = min/min of (0,2), (0,2) = (0,2); x = max of p (0,3), q (0,2) = (0,3); a = (0,3).
    // 4) PROVEBEST a: x: the highest opt: p (3): expanded; p = (0,0); x = max of (0,0) and (0,2) = (0,2); a = (0,2).
    // 5) arcs a (0,2), b (1,2): the highest opt is a tie, the higher pess: b: BEST b (1 >= 0: top pess); b's tree is 1 node and a's 7: the smaller tree's strategy: PROVEBEST on b: b is expanded, has no move: it is closed, the pairs stand.
    // 6) b is closed: no arc but a is open: DISPROVEREST on a: down a to x; ours: the open kids are p? p (0,0) is settled: q (0,2): expanded?? q is expanded: down q: the other side moves at q: the lowest pess of q1, q2 (tie, the first): q1: a leaf: expanded: kid r (0,0): q1 = (0,0); q = min((0,0), (0,2)) = (0,0); x = max(p (0,0), q (0,0)) = (0,0); a = (0,0).
    // 7) b.pess 1 >= a.opt 0: separation on b (arc 1). Expanded [1, 3, 5, 4, 2, 6].
    let mut t = tree(vec![
        (true, (0, 0), vec![1, 2]),
        (false, (0, 9), vec![3]),
        (false, (1, 2), vec![]),
        (true, (0, 9), vec![4, 5]),
        (false, (0, 3), vec![8, 9]),
        (false, (0, 8), vec![6, 7]),
        (true, (0, 2), vec![10]),
        (true, (0, 2), vec![]),
        (true, (0, 0), vec![]),
        (true, (0, 0), vec![]),
        (false, (0, 0), vec![]),
    ], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(1), Ended::Separation));
    assert_eq!(a.expanded, vec![1, 3, 5, 4, 2, 6]);
    assert_eq!(a.arc_history, vec![vec![(0, 9), (1, 2)], vec![(0, 9), (1, 2)], vec![(0, 8), (1, 2)], vec![(0, 3), (1, 2)], vec![(0, 2), (1, 2)], vec![(0, 2), (1, 2)], vec![(0, 0), (1, 2)]]);
    println!("OBS 79.113 proving then disproving: expanded {:?}, arcs {:?}", a.expanded, a.arc_history);
}

#[test]
fn nothing_left_to_expand_without_separation() {
    // arcs a (0,5), b (0,5), neither with a move and neither an end: each is expanded once and closed; then nothing can be expanded and there is no separation (0 >= 5 is false): PairsMet; the arc given: the first (all equal).
    let mut t = tree(vec![(true, (0, 0), vec![1, 2]), (false, (0, 5), vec![]), (false, (0, 5), vec![])], usize::MAX);
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::PairsMet));
    assert_eq!(a.expanded, vec![1, 2]);
}

#[test]
fn an_end_is_not_expanded() {
    // arcs a (3,3) an end, b (0,5): not separated (3 < 5); a is settled, so there is no other arc to disprove and b is worked on (PROVEBEST): expanded; kids (0,1), (1,2): b = (0,1); 3 >= 1: separation on a. The end a is never expanded.
    let mut t = tree(vec![(true, (0, 0), vec![1, 2]), (false, (3, 3), vec![]), (false, (0, 5), vec![3, 4]), (true, (0, 1), vec![]), (true, (1, 2), vec![])], usize::MAX);
    t.nodes[1].2 = true;
    let a = search(&mut t, &0);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![2]);
}
