//! PLAN 79.111, TEST (a): THE ALGORITHM ALONE (parts A and B) on small made trees with values and counts WORKED BY HAND from the published rules (docs/ANALYST_PLAN.md `## 79.111 BUILT`, (1), the numbered steps). The hand work is in the comments next to each check; it was done from the rules before the code was run.
//! A node has a "view": its standing value seen from the side called max; the standing value for the mover is the view where max moves there and minus the view where min moves. Run: `timeout 600 cargo test --offline --release -p cs_tactics --test negamax_79_111`.
use cs_tactics::subgoal::negamax::{Negamax, Problem, INF};
use cs_tactics::subgoal::value_table::{Bound, Entry, Table};

struct Spec { view: i64, max: bool, kids: Vec<usize>, forcing: Vec<usize> }
struct Tree { specs: Vec<Spec>, calls: u64, budget: Option<u64> }

impl Tree {
    fn new(specs: Vec<Spec>) -> Self { Tree { specs, calls: 0, budget: None } }
}

impl Problem for Tree {
    type Node = usize;
    type Key = usize;
    fn key(&self, n: &usize) -> usize { *n }
    fn standing(&mut self, n: &usize) -> i64 { let s = &self.specs[*n]; if s.max { s.view } else { -s.view } }
    fn moves(&mut self, n: &usize) -> Vec<usize> { self.specs[*n].kids.clone() }
    fn forcing(&mut self, n: &usize) -> Vec<usize> { self.specs[*n].forcing.clone() }
    fn spent(&mut self) -> bool { self.calls += 1; self.budget.is_some_and(|b| self.calls > b) }
}

fn leaf(view: i64, max: bool) -> Spec { Spec { view, max, kids: vec![], forcing: vec![] } }

/// The classic tree of two plies. Max at the root (node 0) with three moves to min nodes 1, 2, 3; each has three leaves (max to move there) with the views
///   node 1: 3, 12, 8     node 2: 2, 4, 6     node 3: 14, 5, 2.
/// Node numbers: leaves of 1 are 4,5,6; of 2 are 7,8,9; of 3 are 10,11,12.
fn classic(order: [usize; 3]) -> Tree {
    let mut specs = vec![Spec { view: 0, max: true, kids: order.to_vec(), forcing: vec![] }];
    for _ in 0..3 { specs.push(Spec { view: 0, max: false, kids: vec![], forcing: vec![] }); }
    let leaves = [[3, 12, 8], [2, 4, 6], [14, 5, 2]];
    for (i, l) in leaves.iter().enumerate() {
        for v in l { let id = specs.len(); specs[1 + i].kids.push(id); specs.push(leaf(*v, true)); }
    }
    Tree::new(specs)
}

#[test]
fn full_window_the_value_the_best_move_and_the_cut_in_the_count() {
    // BY HAND (STEPS 1 and 3). Node 1: its leaves read for it as -3, -12, -8: best -3, so for the root 3. The root's floor is 3. Node 2 in the window (-INF, -3): its first leaf is -2, at or above the ceiling -3: cut after ONE leaf, value -2 (for the root 2, below the floor). Node 3 in the same window: leaves -14, -5, then -2 at the ceiling: cut at the THIRD leaf. Value of the root 3, exact, best move node 1.
    // Nodes entered: root 1 + node 1 with 3 leaves 4 + node 2 with 1 leaf 2 + node 3 with 3 leaves 4 = 11 (the whole tree is 13). Cuts: 2.
    let mut t = classic([1, 2, 3]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 2, -INF, INF);
    let c = s.counts();
    println!("OBS 79.111 full window: value {} bound {:?} best {:?}; nodes {} cuts {}", f.value, f.bound, f.best, c.nodes, c.cuts);
    assert_eq!((f.value, f.bound, f.best), (3, Bound::Exact, Some(1)));
    assert_eq!((c.nodes, c.cuts), (11, 2));
}

#[test]
fn a_narrow_window_answers_a_bound_and_fail_soft_returns_the_value_found() {
    // BY HAND, the window (5, 10) at the root (the true value is 3). Node 1 in (-10, -5): its first leaf -3 is at or above -5: cut, value -3, for the root 3. Node 2: first leaf -2: cut, for the root 2. Node 3: leaf -14 not at the ceiling, then leaf -5 at it: cut, value -5, for the root 5. The best of 3, 2, 5 is 5 (move node 3), which is at the floor (5): an UPPER bound, 5 (the true value 3 is at most 5: it is). Fail-soft: 5 is returned, not the floor's own number. Nodes: root 1 + node 1 with 1 leaf 2 + node 2 with 1 leaf 2 + node 3 with 2 leaves 3 = 8.
    let mut t = classic([1, 2, 3]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 2, 5, 10);
    let c = s.counts();
    println!("OBS 79.111 narrow window (5,10): value {} bound {:?} best {:?}; nodes {}", f.value, f.bound, f.best, c.nodes);
    assert_eq!((f.value, f.bound, f.best), (5, Bound::Upper, Some(3)));
    assert_eq!(c.nodes, 8);
    // and the window (0, 2): everything is at or above the ceiling 2 at the first move that reaches it: node 1 gives 3 (a LOWER bound, at least 3 is true: it is exactly 3), cut at once at the root.
    let mut t = classic([1, 2, 3]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 2, 0, 2);
    println!("OBS 79.111 narrow window (0,2): value {} bound {:?} best {:?}; nodes {}", f.value, f.bound, f.best, s.counts().nodes);
    // BY HAND: node 1 in (-2, 0): leaf -3 gives -3, not at the ceiling 0... the child window for the leaf is (0, 2): the leaf is 3, at or above 2, so it returns 3 at once; the score -3 is below the floor -2: node 1 reads on: leaf 12 -> -12, leaf 8 -> -8: best -3, an upper-bound-free value -3 <= floor -2: UPPER at node 1 in its window (-2, 0)? The value -3 is at or below -2, so node 1 is an UPPER bound -3, that is, for the root at LEAST 3: the root's score 3 is at or above its ceiling 2: LOWER bound 3 at the root, cut after the first move. Nodes: root 1 + node 1 with 3 leaves 4 = 5.
    assert_eq!((f.value, f.bound, f.best), (3, Bound::Lower, Some(1)));
    assert_eq!(s.counts().nodes, 5);
}

#[test]
fn the_table_gives_the_best_move_first_and_the_count_shows_it() {
    // The moves in the order 2, 3, 1 (the best, node 1, LAST). Depth 1 first: the nodes' own standing views are made so that node 1 stands best (the views of the interior nodes: node 1: 9, node 2: 1, node 3: 2; node 1's standing for min is -9, for the root 9). Depth 1: the root's value is 9 (node 1), exact; nodes entered: root 1 + 3 = 4. Depth 2 with the table's move first: node 1 first (value 3, nodes 4), then node 2 in (-INF, -3): leaf -2 cut (nodes 2), node 3 in the same window: -14, -5, -2 cut (nodes 4): 1 + 4 + 2 + 4 = 11. Without a table, in the order 2, 3, 1: node 2 gives 2 (4 nodes: -2, -4, -6, best -2), node 3 in (-INF, -2): -14, -5, then -2 at the ceiling: cut at the third leaf (4 nodes), node 1 in (-INF, -2): -3, -12, -8: value -3, (4 nodes): 1 + 4 + 4 + 4 = 13.
    let mut t = classic([2, 3, 1]);
    t.specs[1].view = 9; t.specs[2].view = 1; t.specs[3].view = 2;
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let d = s.deepen(&0, 2, -INF, INF);
    let total = s.counts().nodes;
    println!("OBS 79.111 deepening: {:?}; nodes in all {} ; table moves first as the cut {}", d.answers, total, s.counts().table_move_cuts);
    assert_eq!(d.answers.len(), 2);
    assert_eq!((d.answers[0].depth, d.answers[0].value, d.answers[0].bound, d.answers[0].best), (1, 9, Bound::Exact, Some(1)));
    assert_eq!((d.answers[1].depth, d.answers[1].value, d.answers[1].bound, d.answers[1].best), (2, 3, Bound::Exact, Some(1)));
    assert_eq!(total, 4 + 11);
    // the same depth 2 with a fresh table: 13 nodes.
    let mut t = classic([2, 3, 1]);
    t.specs[1].view = 9; t.specs[2].view = 1; t.specs[3].view = 2;
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 2, -INF, INF);
    println!("OBS 79.111 depth 2 without the table's move: value {} nodes {}", f.value, s.counts().nodes);
    assert_eq!((f.value, s.counts().nodes), (3, 13));
}

fn quiet_tree(specs: Vec<Spec>) -> Tree { Tree::new(specs) }

#[test]
fn quiescence_where_standing_is_best_and_where_a_forcing_move_is() {
    // Node 0: max to move, standing view 5, one forcing move to node 1 (min to move).
    // (a) node 1 stands at view 2 (for min -2), nothing forcing: the score of the forcing move for node 0 is 2, below standing 5: the value is 5, EXACT, no best move; nodes 2.
    let mut t = quiet_tree(vec![Spec { view: 5, max: true, kids: vec![], forcing: vec![1] }, Spec { view: 2, max: false, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.quiesce(&0, -INF, INF);
    println!("OBS 79.111 quiescence (a): value {} bound {:?} best {:?} nodes {}", f.value, f.bound, f.best, s.counts().nodes);
    assert_eq!((f.value, f.bound, f.best, s.counts().nodes), (5, Bound::Exact, None, 2));
    // (b) node 1 stands at view 8: the forcing move is worth 8 for node 0: value 8, best node 1; nodes 2.
    let mut t = quiet_tree(vec![Spec { view: 5, max: true, kids: vec![], forcing: vec![1] }, Spec { view: 8, max: false, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.quiesce(&0, -INF, INF);
    println!("OBS 79.111 quiescence (b): value {} bound {:?} best {:?} nodes {}", f.value, f.bound, f.best, s.counts().nodes);
    assert_eq!((f.value, f.bound, f.best, s.counts().nodes), (8, Bound::Exact, Some(1), 2));
    // (c) the standing value against the ceiling before anything is read: the window (-INF, 4), standing 5 is at or above 4: value 5, a LOWER bound, ONE node, the forcing move not read.
    let mut t = quiet_tree(vec![Spec { view: 5, max: true, kids: vec![], forcing: vec![1] }, Spec { view: 8, max: false, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.quiesce(&0, -INF, 4);
    println!("OBS 79.111 quiescence (c): value {} bound {:?} nodes {}", f.value, f.bound, s.counts().nodes);
    assert_eq!((f.value, f.bound, s.counts().nodes), (5, Bound::Lower, 1));
    // (d) the reading goes on for both sides in turn. Node 0 (max, view 5) forces to node 1 (min, view 8, so min stands at -8), whose forcing move leads to node 2 (max, view 6). Hand work: at node 1 in the window (-INF, -5): standing -8 is below the ceiling, it raises the floor to -8; node 2 is read in (5, 8): its standing 6 is inside the window, nothing forcing: 6 exact; the score for node 1 is -6, above its standing -8: node 1 = -6 (exact), for node 0 the score is 6, above standing 5: value 6, best node 1, nodes 3.
    let mut t = quiet_tree(vec![Spec { view: 5, max: true, kids: vec![], forcing: vec![1] }, Spec { view: 8, max: false, kids: vec![], forcing: vec![2] }, Spec { view: 6, max: true, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.quiesce(&0, -INF, INF);
    println!("OBS 79.111 quiescence (d): value {} bound {:?} best {:?} nodes {}", f.value, f.bound, f.best, s.counts().nodes);
    assert_eq!((f.value, f.bound, f.best, s.counts().nodes), (6, Bound::Exact, Some(1), 3));
    // (e) the same with node 2 at view 11: for node 1 the move to node 2 is worth -11 (below its standing -8): node 1 stands, -8: for node 0 the score is 8: value 8, best node 1.
    let mut t = quiet_tree(vec![Spec { view: 5, max: true, kids: vec![], forcing: vec![1] }, Spec { view: 8, max: false, kids: vec![], forcing: vec![2] }, Spec { view: 11, max: true, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.quiesce(&0, -INF, INF);
    assert_eq!((f.value, f.bound, f.best), (8, Bound::Exact, Some(1)));
}

#[test]
fn the_search_ends_in_quiescence_at_depth_zero_and_a_forcing_move_is_read_there() {
    // Node 0 (max, moves to node 1 only, depth 1). Node 1 (min, standing view 4, forcing to node 2). Node 2 (max, view 9). At depth 1: node 1 is read by quiescence in the window (-INF, INF) (turned round): its standing is -4; the forcing move to node 2 is worth -9 for min: below standing: node 1 = -4: the root's value is 4, exact. Without quiescence (the standing alone) it would be 4 too; so make node 2 view 1: for min the move is worth -1, above -4: node 1 = -1: the root's value is 1.
    let mut t = Tree::new(vec![Spec { view: 0, max: true, kids: vec![1], forcing: vec![] }, Spec { view: 4, max: false, kids: vec![], forcing: vec![2] }, Spec { view: 1, max: true, kids: vec![], forcing: vec![] }]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 1, -INF, INF);
    println!("OBS 79.111 search then quiescence: value {} bound {:?} nodes {}", f.value, f.bound, s.counts().nodes);
    assert_eq!((f.value, f.bound, s.counts().nodes), (1, Bound::Exact, 3));
}

#[test]
fn the_table_answers_at_the_same_depth_only_and_gives_a_move_at_any_depth() {
    let mut table: Table<usize> = Table::new();
    table.store(7, Entry { depth: 2, bound: Bound::Exact, value: 4, best: Some(9) });
    table.store(8, Entry { depth: 2, bound: Bound::Lower, value: 4, best: Some(9) });
    table.store(10, Entry { depth: 2, bound: Bound::Upper, value: 4, best: Some(9) });
    // the same depth: an exact entry answers whatever the window
    let p = table.probe(&7, 2, -INF, INF);
    assert_eq!(p.value, Some((4, Bound::Exact)));
    // another depth, a greater or a smaller one: no value, the best move yes
    let p = table.probe(&7, 3, -INF, INF);
    assert_eq!((p.value, p.best), (None, Some(9)));
    let p = table.probe(&7, 1, -INF, INF);
    assert_eq!((p.value, p.best), (None, Some(9)));
    // a lower bound answers where it is at or above the ceiling only; an upper bound where it is at or below the floor only
    assert_eq!(table.probe(&8, 2, 0, 4).value, Some((4, Bound::Lower)));
    assert_eq!(table.probe(&8, 2, 0, 5).value, None);
    assert_eq!(table.probe(&10, 2, 4, 9).value, Some((4, Bound::Upper)));
    assert_eq!(table.probe(&10, 2, 3, 9).value, None);
    // nothing held: nothing
    assert_eq!(table.probe(&99, 2, -INF, INF).best, None);
    let st = table.stats();
    println!("OBS 79.111 table stats: {:?}", st);
    assert_eq!((st.entries, st.stores), (3, 3));
}

#[test]
fn a_transposition_is_read_once_and_the_second_visit_is_answered_by_the_table() {
    // Root (max) with two moves to min nodes 1 and 2, each moving to the SAME max leaf 3 (view 5). Depth 2 from the root. Hand work: node 1 reads leaf 3 (value -5 for node 1... node 1 = -5 for min mover, the root's 5), the leaf is stored at depth 0. Node 2 in the window (-INF, -5): its child, the leaf, is asked in the window (5, INF): the entry (exact) is at the same depth 0: answered by the table, no new node below the leaf's visit. Nodes: root 1 + node 1 with 1 leaf 2 + node 2 with the leaf (counted as entered: 1) + node 2 itself 1 = 5, of which ONE answer by the table.
    let mut t = Tree::new(vec![Spec { view: 0, max: true, kids: vec![1, 2], forcing: vec![] }, Spec { view: 0, max: false, kids: vec![3], forcing: vec![] }, Spec { view: 0, max: false, kids: vec![3], forcing: vec![] }, leaf(5, true)]);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let f = s.search(&0, 2, -INF, INF);
    let c = s.counts();
    println!("OBS 79.111 transposition: value {} nodes {} answered by the table {}", f.value, c.nodes, c.table_answers);
    assert_eq!((f.value, f.bound, c.nodes, c.table_answers), (5, Bound::Exact, 5, 1));
}

#[test]
fn the_resource_ending_stops_the_deepening_and_the_last_depth_finished_is_the_answer() {
    // The classic tree, deepening to 3 with a resource that is spent after a count of calls of `spent`: depth 1 enters 4 nodes (calls 1 to 4: the root and three quiescence nodes), depth 2 then enters 11 or fewer. A budget of 6 calls: depth 1 finished (4), depth 2 stopped on its third node entered after that. The answers: depth 1 only; spent_at 2.
    let mut t = classic([1, 2, 3]);
    t.budget = Some(6);
    let mut table = Table::new();
    let mut s = Negamax::new(&mut t, &mut table);
    let d = s.deepen(&0, 3, -INF, INF);
    println!("OBS 79.111 resource: answers {} spent at {:?}", d.answers.len(), d.spent_at);
    assert_eq!(d.answers.len(), 1);
    assert_eq!(d.spent_at, Some(2));
    assert!(s.spent());
}

#[test]
fn the_integer_value_of_outcomes_is_level_at_nought_and_changes_sign_with_the_side() {
    // BY HAND: a level game (a draw) is nought; a sure win is half the resolution; a sure loss minus half; the outcomes of the other side (win and loss swapped) have the minus value; the score comes back from the value.
    use cs_tactics::subgoal::againsts::negamax::{score_of, value_of};
    use cs_tactics::subgoal::shell::{turned_round, Outcomes};
    let draw = Outcomes { win: 0.0, draw: 1.0, loss: 0.0 };
    let win = Outcomes { win: 1.0, draw: 0.0, loss: 0.0 };
    let mixed = Outcomes { win: 0.5, draw: 0.2, loss: 0.3 };
    assert_eq!(value_of(draw), 0);
    assert_eq!(value_of(win), 500_000);
    assert_eq!(value_of(turned_round(win)), -500_000);
    assert_eq!(value_of(turned_round(mixed)), -value_of(mixed));
    assert!((score_of(value_of(mixed)) - mixed.score()).abs() < 1e-6);
    println!("OBS 79.111 values: draw {} win {} mixed {} turned {}", value_of(draw), value_of(win), value_of(mixed), value_of(turned_round(mixed)));
}
