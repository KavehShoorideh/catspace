//! PLAN 79.113 (a), SECOND PART: the B* search as the paper's sixteen steps (B1 to B16), on small made trees, the answers worked by hand from the paper's steps before the run (the hand work is in the comments). The paper's own figures 1 to 3 are rebuilt with the numbers it prints (its pairs are [optimistic, pessimistic]; here (pessimistic, optimistic)). Ids are in the order the nodes are made: the root 0, its arcs 1.., then the children of each node expanded, in the order of expansion.
use cs_tactics::subgoal::bstar::{search, Alternatives, Answer, Ended, Problem, StrategyRule};

/// A made tree: node `i` is `(the side of the root moves there, (pess, opt), is_end, children)`. `budget`: the calls of `children` allowed (the root's is the first); then `spent`.
struct Tree { nodes: Vec<(bool, (i64, i64), bool, Vec<usize>)>, calls: usize, budget: usize }

impl Problem for Tree {
    type Node = usize;
    fn children(&mut self, n: &usize) -> Vec<usize> { self.calls += 1; self.nodes[*n].3.clone() }
    fn ours(&self, n: &usize) -> bool { self.nodes[*n].0 }
    fn is_end(&mut self, n: &usize) -> bool { self.nodes[*n].2 }
    fn first_pair(&mut self, n: &usize) -> (i64, i64) { self.nodes[*n].1 }
    fn spent(&mut self) -> bool { self.calls >= self.budget }
}

fn tree(v: Vec<(bool, (i64, i64), Vec<usize>)>, budget: usize) -> Tree { Tree { nodes: v.into_iter().map(|(o, p, c)| (o, p, false, c)).collect(), calls: 0, budget } }
fn pair_of(a: &Answer, id: usize) -> (i64, i64) { let p = a.pairs.iter().find(|p| p.id == id).unwrap(); (p.pess, p.opt) }
const PB: StrategyRule = StrategyRule::AlwaysProveBest;
const DW: StrategyRule = StrategyRule::DisproveRestWhenAllowed;

/// The paper's figures 1 to 3 in one made tree (test-local node numbers). Figure 1: a root of three arcs L [30,15], M [22,8], R [19,10] (1, 2, 3). L's successors (figure 2): s1 [15,26], s2 [19,25], s3 [22,30] (4, 5, 6; the paper writes them from the other side's point of view); s1 has one successor [26,22] (7), s2 one [25,23] (8). M has one successor [8,15] (9), R one [10,14] (10) (figure 3). The side of the root moves at the root, at s1, s2, s3 and at the successors of M and R; the other side at L, M, R and at the successors of s1, s2.
fn figures(budget: usize) -> Tree {
    tree(vec![
        (true, (0, 0), vec![1, 2, 3]),
        (false, (15, 30), vec![4, 5, 6]),
        (false, (8, 22), vec![9]),
        (false, (10, 19), vec![10]),
        (true, (15, 26), vec![7]),
        (true, (19, 25), vec![8]),
        (true, (22, 30), vec![]),
        (false, (22, 26), vec![]),
        (false, (23, 25), vec![]),
        (true, (8, 15), vec![]),
        (true, (10, 14), vec![]),
    ], budget)
}

#[test]
fn an_only_arc_reads_nothing() {
    // one arc: the answer at once (the paper's section IV.3); nothing is expanded; the root's pair is the arc's.
    let mut t = tree(vec![(true, (0, 0), vec![1]), (false, (3, 4), vec![])], usize::MAX);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::OnlyArc));
    assert!(a.expanded.is_empty());
    assert_eq!(t.calls, 1);
    assert_eq!(pair_of(&a, 0), (3, 4));
}

#[test]
fn separation_at_once() {
    // arcs a (5,6), b (1,3), c (0,4). B4: BESTNODE a (opt 6), ALTERN c (opt 4), MAXPESS 5. B6: 6 /= 5. B8 at the root: the terminal condition: 5 >= 4: exit with BESTNODE a. Nothing read.
    let mut t = tree(vec![(true, (0, 0), vec![1, 2, 3]), (false, (5, 6), vec![]), (false, (1, 3), vec![]), (false, (0, 4), vec![])], usize::MAX);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert!(a.expanded.is_empty());
    assert_eq!(a.arc_history, vec![vec![(5, 6), (1, 3), (0, 4)]]);
    println!("OBS 79.113 separation at once: arc {:?} expanded {}", a.arc, a.expanded.len());
}

#[test]
fn figure_two_prove_best() {
    // The paper's figure 2, PROVEBEST. Root: BESTNODE L (opt 30), ALTERN M (22), MAXPESS 15; 15 < 22; PROVEBEST: ASPIR 22. B14: L, B3 expands it (number 1 of the figure): L = min/min of (15,26) (19,25) (22,30) = (15,25), a change at a successor of the root: back to the root (B5). PROVEBEST again; at L, BESTNODE is the successor with the best OPTIM for the side that moves there, the least pess 15: s1, expanded (number 2): its one successor (22,26) makes s1 (22,26), L = (19,25): back to the root. At L the best is now s2 (pess 19): expanded (number 3): (23,25): s2 = (23,25), L = (22,25). Root: 22 >= ALTERN's 22: the terminal condition, answer L.
    // the figure prints the left arc as "25,22": (22,25).
    let mut t = figures(usize::MAX);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![1, 4, 5]);
    assert_eq!(a.arc_history, vec![vec![(15, 30), (8, 22), (10, 19)], vec![(15, 25), (8, 22), (10, 19)], vec![(19, 25), (8, 22), (10, 19)], vec![(22, 25), (8, 22), (10, 19)]]);
    assert_eq!((pair_of(&a, 4), pair_of(&a, 5)), ((22, 26), (23, 25)));
    println!("OBS 79.113 figure 2 (PROVEBEST): expanded {:?}, the left arc {:?}", a.expanded, a.arc_history.iter().map(|h| h[0]).collect::<Vec<_>>());
}

#[test]
fn figure_three_disprove_rest() {
    // The paper's figure 3, DISPROVEREST. Root: BESTNODE L (pess 15 = MAXPESS 15: DISPROVEREST is allowed), ALTERN M (22). B14 at the root with DISPROVEREST: CURNODE <- ALTERN: M is expanded (number 1): its one successor (8,15): M = (8,15). Root: ALTERN is now R (19): R is expanded (number 2): (10,14). Root: ALTERN M (15): 15 >= 15, the terminal condition, in two expansions.
    let mut t = figures(usize::MAX);
    let a = search(&mut t, &0, DW);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![2, 3]);
    assert_eq!(a.arc_history, vec![vec![(15, 30), (8, 22), (10, 19)], vec![(15, 30), (8, 15), (10, 19)], vec![(15, 30), (8, 15), (10, 14)]]);
    println!("OBS 79.113 figure 3 (DISPROVEREST): expanded {:?}, the arcs {:?}", a.expanded, a.arc_history.last().unwrap());
}

#[test]
fn the_depth_squares_rule() {
    // Criterion D with the best plus one alternative ("2"). At the start every arc's optimistic value came from depth 1: the sum of the alternatives' squares 1 is not less than the best's square 1: PROVEBEST: L is expanded: L = (15,25), whose 25 came from s2 (the first successor with opt 25), not expanded, depth 2: the square 4. Allowed (L's pess 15 = MAXPESS 15). ALTERN M, depth 1: 1 < 4: DISPROVEREST: M expanded: (8,15). Now ALTERN is R (19), 1 < 4: R expanded: (10,14). Root: ALTERN M 15: 15 >= 15: separation. Expanded L, M, R.
    let mut t = figures(usize::MAX);
    let a = search(&mut t, &0, StrategyRule::DepthSquares(Alternatives::Two));
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
    assert_eq!(a.expanded, vec![1, 2, 3]);
    assert_eq!(a.arc_history, vec![vec![(15, 30), (8, 22), (10, 19)], vec![(15, 25), (8, 22), (10, 19)], vec![(15, 25), (8, 15), (10, 19)], vec![(15, 25), (8, 15), (10, 14)]]);
    println!("OBS 79.113 depth squares, best plus one: expanded {:?}", a.expanded);
    // With the best plus two alternatives ("3") (all alternatives are two here, so "A" is the same): at the start 1 + 1 = 2 is not less than 1: L expanded; then 1 + 1 = 2 < 4: M expanded; then the alternatives are R (depth 1) and M (15 came from its successor, depth 2): 1 + 4 = 5, not less than L's 4: PROVEBEST with ASPIR 19: at L the successor of the least pess is s1: expanded: (22,26): L = (19,25): the root: 19 >= R's 19: separation. Expanded L, M, s1 (4).
    for k in [Alternatives::Three, Alternatives::All] {
        let mut t = figures(usize::MAX);
        let a = search(&mut t, &0, StrategyRule::DepthSquares(k));
        assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
        assert_eq!(a.expanded, vec![1, 2, 4]);
        assert_eq!(a.arc_history, vec![vec![(15, 30), (8, 22), (10, 19)], vec![(15, 25), (8, 22), (10, 19)], vec![(15, 25), (8, 15), (10, 19)], vec![(19, 25), (8, 15), (10, 19)]]);
        println!("OBS 79.113 depth squares, {:?}: expanded {:?}", k, a.expanded);
    }
}

/// Root (our side) with arcs a (2,9), b (3,6); a's successors x (2,9), y (2,7), x's m (0,5), n (1,4), y's p (4,7), q (1,3), b's u (3,6), v (2,4), m's (0,2) (0,1), v's (2,3) (1,2). The side of the root moves at the root, x, y, u, v and the successors of m; the other at a, b, m, n, p, q and the successors of v.
fn long_tree(budget: usize) -> Tree {
    tree(vec![
        (true, (0, 0), vec![1, 2]),   // 0 root
        (false, (2, 9), vec![3, 4]),  // 1 a
        (false, (3, 6), vec![9, 10]), // 2 b
        (true, (2, 9), vec![7, 8]),   // 3 x
        (true, (2, 7), vec![5, 6]),   // 4 y
        (false, (4, 7), vec![]),      // 5 p
        (false, (1, 3), vec![]),      // 6 q
        (false, (0, 5), vec![11, 12]), // 7 m
        (false, (1, 4), vec![]),      // 8 n
        (true, (3, 6), vec![]),       // 9 u
        (true, (2, 4), vec![13, 14]), // 10 v
        (true, (0, 2), vec![]),       // 11
        (true, (0, 1), vec![]),       // 12
        (false, (2, 3), vec![]),      // 13
        (false, (1, 2), vec![]),      // 14
    ], budget)
}

#[test]
fn the_steps_go_down_and_climb_by_the_rules() {
    // by hand, PROVEBEST always, the root's calls counted: 7 calls (the root and six expansions), then the resource.
    // 1) root: BESTNODE a (opt 9), ALTERN b (6), MAXPESS 3: 3 < 6. ASPIR 6, BESTALT[-1] = -3, BESTALT[0] = 6. a expanded: a = (min pess 2, min opt min(9,7) = 7) = (2,7): changed at an arc: back to the root.
    // 2) a (7) still ahead of b (6): at a (the other side moves) BESTNODE is the successor of the least pess, the tie 2 to the smaller range: y (range 5, x's is 7). B13 sets BESTALT[1] = -2 (x's OPTIM). y expanded (depth 2): y = max over (4,7) (1,3) = (4,7): a = min((2,9),(4,7)) = (2,7), unchanged.
    // 3) at y, B9: MAXPESS 4 + BESTALT[1] (-2) = 2 > 0 (rule 2: the other side can do better): up to a. At a now the best is x (pess 2 against y's 4): x expanded: (1,5); a = (1,5): changed at an arc: the root.
    // 4) b (6) is now ahead of a (5): b expanded: kids (3,6) (2,4): b = (2,4): the root. 5) a (5) and b (4): down a to x (the best of its successors), to m (opt 5 against n's 4): m expanded: (0,1): m = (0,1), x = (1,4), a = (1,4): the root.
    // 6) a (4) and b (4) tie: b has the smaller range (2 against 3): BESTNODE b, ALTERN a; down b to v (the least pess 2): v expanded: (2,3): v = (2,3), b = (2,3): the root. 7) a (1,4), b (2,3): down a, x, to n (opt 4): the 7th call: spent. The answer by the resource: the arc of the greatest pess: b.
    let mut t = long_tree(7);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(1), Ended::Resource));
    // ids: root 0, a 1, b 2, a's x 3 y 4, y's 5 6, x's m 7 n 8, b's u 9 v 10, m's 11 12, v's 13 14
    assert_eq!(a.expanded, vec![1, 4, 3, 2, 7, 10]);
    assert_eq!(a.arc_history, vec![vec![(2, 9), (3, 6)], vec![(2, 7), (3, 6)], vec![(2, 7), (3, 6)], vec![(1, 5), (3, 6)], vec![(1, 5), (2, 4)], vec![(1, 4), (2, 4)], vec![(1, 4), (2, 3)]]);
    println!("OBS 79.113 long tree: expanded {:?}, the arcs {:?}", a.expanded, a.arc_history.last().unwrap());
}

#[test]
fn the_resource_ends_it_before_anything_is_read() {
    // the figures with the root's call only: spent at the first expansion; the arc of the greatest pess: L.
    let mut t = figures(1);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::Resource));
    assert!(a.expanded.is_empty());
}

#[test]
fn a_node_that_cannot_be_read_ends_it() {
    // arcs a (0,5), b (0,5), neither with a move nor an end: BESTNODE a (the tie to the smaller range, then the earliest). a is expanded, has no successor: up; the steps come to a again: nothing more can be read: PairsMet, the arc of the greatest pess (the first).
    let mut t = tree(vec![(true, (0, 0), vec![1, 2]), (false, (0, 5), vec![]), (false, (0, 5), vec![])], usize::MAX);
    let a = search(&mut t, &0, PB);
    assert_eq!((a.arc, a.ended), (Some(0), Ended::PairsMet));
    assert_eq!(a.expanded, vec![1]);
}

#[test]
fn an_end_is_not_expanded() {
    // arcs a (3,3) an end, b (0,5). BESTNODE b (opt 5), MAXPESS 3; 0 < 5 (terminal condition no); DISPROVEREST is not allowed (b's pess 0 is not MAXPESS 3): b expanded: (0,1), (1,2): b = (0,1): the root: BESTNODE a (opt 3): 3 >= 1: separation. The end is never expanded.
    let mut t = tree(vec![(true, (0, 0), vec![1, 2]), (false, (3, 3), vec![]), (false, (0, 5), vec![3, 4]), (true, (0, 1), vec![]), (true, (1, 2), vec![])], usize::MAX);
    t.nodes[1].2 = true;
    for rule in [PB, DW, StrategyRule::DepthSquares(Alternatives::Two)] {
        let mut t2 = Tree { nodes: t.nodes.clone(), calls: 0, budget: usize::MAX };
        let a = search(&mut t2, &0, rule);
        assert_eq!((a.arc, a.ended), (Some(0), Ended::Separation));
        assert_eq!(a.expanded, vec![2]);
    }
    let _ = &mut t;
}
