//! PLAN 79.113 PART (A), THE B* TREE SEARCH, THE ALGORITHM ONCE (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method" and the block of row 107, a searcher answering in bounds and the stop by separation; ledger rows 112, 107; piece: tactical reasoner, layer 4; audit piece 4, "the bounds and the stop").
//! Game-free and goal-free: it names no goal, no end of a game, no side of a game and no object of a game. A problem is given through the trait `Problem`.
//!
//! METHOD AND SOURCES (looked up; the numbered steps are in docs/ANALYST_PLAN.md, `## 79.113 BUILT`, (1); the step numbers below are theirs): H. Berliner, "The B* Tree Search Algorithm: A Best-First Proof Procedure", Artificial Intelligence 12 (1979) 23-40 (the full text could not be fetched; read through the secondary accounts listed in the BUILT note); the later account of Berliner and McConnell (1994/96) for the strategy choice. Each step is marked `// STEP n` where the body does it.
//!
//! INTERFACE (written before the body).
//!   `trait Problem`   what a problem gives: `children(&mut Node) -> Vec<Node>` (the nodes after every move of the mover; empty where there is none), `ours(&Node) -> bool` (who moves there: true where the side of the root moves), `is_end(&mut Node) -> bool` (the rules end it: it is not expanded and its first pair is its value), `first_pair(&mut Node) -> (i64, i64)` (the first pair of a node: (pessimistic, optimistic) on the scale of the side at the root, higher is better for that side; the interval is meant to hold the true value), `spent(&mut self) -> bool` (the resource is gone; asked before every expansion).
//!   `search(problem, root) -> Answer`   (steps 1 to 8).
//!   `Answer { arc, ended, ids, expanded, pairs, arc_history }`: `arc` the root's arc chosen (the index in `children(root)`; None where the root has no arc); `ended: Ended::{OnlyArc, Separation, PairsMet, Resource}`; `ids` the node ids of the root's arcs (ids are given in the order the nodes were made: the root 0, its arcs 1.., then the children of each node expanded, in the order of expansion); `expanded` the ids of the nodes expanded, in order (the root excluded); `pairs` for every node made: `NodePair { id, parent, pess, opt, expanded }`, the LAST pair read; `arc_history` the pairs of the root's arcs: the first entry after the root was expanded, then one entry after every expansion.
//!   `Ended`  OnlyArc: the root has one arc, nothing is read. Separation: the best arc's pessimistic value is no less than every other arc's optimistic value. PairsMet: nothing is left that can be expanded and no separation (every open node has met its pair or is closed). Resource: `spent` ended it.
//! WHO CALLS. The kind of part (C) through its problem, if it is built; the tests of part (a) with small made trees. A tree only (the source's own case): a node reached twice is two nodes; no table.
//! WHAT IT DOES NOT HAVE (said, not hidden): no probability variant (Berliner and McConnell's), no table, no repetition handling.

/// The problem the algorithm is given (see the head).
pub trait Problem {
    type Node: Clone;
    fn children(&mut self, n: &Self::Node) -> Vec<Self::Node>;
    fn ours(&self, n: &Self::Node) -> bool;
    fn is_end(&mut self, n: &Self::Node) -> bool;
    fn first_pair(&mut self, n: &Self::Node) -> (i64, i64);
    fn spent(&mut self) -> bool;
}

/// How the search ended (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended { OnlyArc, Separation, PairsMet, Resource }

/// The last pair of a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodePair { pub id: usize, pub parent: Option<usize>, pub pess: i64, pub opt: i64, pub expanded: bool }

/// What `search` gives (see the head).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub arc: Option<usize>,
    pub ended: Ended,
    pub ids: Vec<usize>,
    pub expanded: Vec<usize>,
    pub pairs: Vec<NodePair>,
    pub arc_history: Vec<Vec<(i64, i64)>>,
}

/// The two strategies at the root (STEP 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy { ProveBest, DisproveRest }

struct Slot<N> { node: N, parent: Option<usize>, kids: Vec<usize>, pess: i64, opt: i64, ours: bool, expanded: bool, closed: bool }

struct Tree<N> { slots: Vec<Slot<N>> }

impl<N> Tree<N> {
    /// A node that cannot gain from a further expansion: its pair has met, or it is an end, or it has no move.
    fn settled(&self, i: usize) -> bool { let s = &self.slots[i]; s.closed || s.pess >= s.opt }

    fn make<P: Problem<Node = N>>(&mut self, p: &mut P, node: N, parent: Option<usize>) -> usize {
        let (pess, opt) = p.first_pair(&node);
        let ours = p.ours(&node);
        let closed = p.is_end(&node);
        self.slots.push(Slot { node, parent, kids: vec![], pess, opt, ours, expanded: false, closed });
        self.slots.len() - 1
    }

    /// STEP 3: the back-up. The side at the root takes the best of the children's values, the other side the worst, for the pessimistic value and for the optimistic value alike. The pair of a node that has been expanded is the backed-up pair (the first pair is replaced). Returns whether the pair changed.
    fn back_up(&mut self, i: usize) -> bool {
        let s = &self.slots[i];
        if s.kids.is_empty() { return false; }
        let (mut pess, mut opt) = (self.slots[s.kids[0]].pess, self.slots[s.kids[0]].opt);
        for &k in &s.kids[1..] {
            let c = &self.slots[k];
            if s.ours { pess = pess.max(c.pess); opt = opt.max(c.opt); } else { pess = pess.min(c.pess); opt = opt.min(c.opt); }
        }
        let s = &mut self.slots[i];
        let changed = s.pess != pess || s.opt != opt;
        s.pess = pess; s.opt = opt;
        changed
    }

    /// The nodes of the subtree made so far (the root of it counted).
    fn size(&self, i: usize) -> u64 { 1 + self.slots[i].kids.iter().map(|&k| self.size(k)).sum::<u64>() }
}

/// Of `cands` (ids), the one with the highest optimistic value; ties: the higher pessimistic value, then the first.
fn top_opt<N>(t: &Tree<N>, cands: &[usize]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &c in cands {
        let better = match best { None => true, Some(b) => { let (x, y) = (&t.slots[c], &t.slots[b]); x.opt > y.opt || (x.opt == y.opt && x.pess > y.pess) } };
        if better { best = Some(c); }
    }
    best
}

/// Of `cands` (ids), the one with the lowest pessimistic value (the best for the other side); ties: the lower optimistic value, then the first.
fn low_pess<N>(t: &Tree<N>, cands: &[usize]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &c in cands {
        let better = match best { None => true, Some(b) => { let (x, y) = (&t.slots[c], &t.slots[b]); x.pess < y.pess || (x.pess == y.pess && x.opt < y.opt) } };
        if better { best = Some(c); }
    }
    best
}

/// STEP 2 (the test of the end): the arc whose pessimistic value is no less than the optimistic value of every other arc, if there is one (the highest pessimistic value is the only one that can be; ties: the higher optimistic value, then the first).
fn separated<N>(t: &Tree<N>, arcs: &[usize]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &a in arcs {
        let better = match best { None => true, Some(b) => { let (x, y) = (&t.slots[a], &t.slots[b]); x.pess > y.pess || (x.pess == y.pess && x.opt > y.opt) } };
        if better { best = Some(a); }
    }
    let b = best?;
    let pb = t.slots[b].pess;
    if arcs.iter().all(|&a| a == b || pb >= t.slots[a].opt) { Some(b) } else { None }
}

/// The arc given when the search ends without separation: the highest pessimistic value, then the higher optimistic value, then the first (the same order as `separated`).
fn leading<N>(t: &Tree<N>, arcs: &[usize]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &a in arcs {
        let better = match best { None => true, Some(b) => { let (x, y) = (&t.slots[a], &t.slots[b]); x.pess > y.pess || (x.pess == y.pess && x.opt > y.opt) } };
        if better { best = Some(a); }
    }
    best
}

/// STEP 5: which arc the next expansion goes under, and with which strategy. BEST is the arc with the highest optimistic value. PROVEBEST works on BEST (raise its pessimistic value); DISPROVEREST works on the unsettled other arc with the highest optimistic value (lower its optimistic value). While BEST does not also have the highest pessimistic value, BEST is the one to prove. Where it has both, the strategy is the one whose arc has the smaller tree so far (a tie: PROVEBEST). A strategy with no unsettled arc to work on gives way to the other.
fn choose_arc<N>(t: &Tree<N>, arcs: &[usize]) -> Option<(usize, Strategy)> {
    let best = top_opt(t, arcs)?;
    let rest: Vec<usize> = arcs.iter().copied().filter(|&a| a != best && !t.settled(a)).collect();
    let second = top_opt(t, &rest);
    let best_open = !t.settled(best);
    match (best_open, second) {
        (false, None) => None,
        (true, None) => Some((best, Strategy::ProveBest)),
        (false, Some(s)) => Some((s, Strategy::DisproveRest)),
        (true, Some(s)) => {
            let best_has_top_pess = arcs.iter().all(|&a| t.slots[best].pess >= t.slots[a].pess);
            if !best_has_top_pess { return Some((best, Strategy::ProveBest)); }
            if t.size(best) <= t.size(s) { Some((best, Strategy::ProveBest)) } else { Some((s, Strategy::DisproveRest)) }
        }
    }
}

/// STEP 6: from the arc down to a leaf. Where the side at the root moves, the child with the highest optimistic value; where the other side moves, the child with the lowest pessimistic value (the best for it, as the highest optimistic value is for us). Only children that are not settled are taken.
fn descend<N>(t: &Tree<N>, arc: usize) -> usize {
    let mut at = arc;
    while t.slots[at].expanded && !t.slots[at].kids.is_empty() {
        let open: Vec<usize> = t.slots[at].kids.iter().copied().filter(|&k| !t.settled(k)).collect();
        let next = if t.slots[at].ours { top_opt(t, &open) } else { low_pess(t, &open) };
        match next { Some(n) => at = n, None => break }
    }
    at
}

fn snapshot<N>(t: &Tree<N>, arcs: &[usize]) -> Vec<(i64, i64)> { arcs.iter().map(|&a| (t.slots[a].pess, t.slots[a].opt)).collect() }

/// The search from `root` (see the head).
pub fn search<P: Problem>(p: &mut P, root: &P::Node) -> Answer {
    let mut t = Tree { slots: vec![] };
    // STEP 1: the root is made and expanded: every arc gets its first pair
    let r = t.make(p, root.clone(), None);
    let mut expanded: Vec<usize> = vec![];
    let mut arc_history: Vec<Vec<(i64, i64)>> = vec![];
    let kids = if t.slots[r].closed { vec![] } else { p.children(root) };
    t.slots[r].expanded = true;
    let mut arcs: Vec<usize> = vec![];
    for k in kids { let id = t.make(p, k, Some(r)); t.slots[r].kids.push(id); arcs.push(id); }
    let finish = |t: &Tree<P::Node>, arcs: Vec<usize>, arc: Option<usize>, ended: Ended, expanded: Vec<usize>, arc_history: Vec<Vec<(i64, i64)>>| {
        let pos = |id: Option<usize>| id.and_then(|i| arcs.iter().position(|&a| a == i));
        let pairs = t.slots.iter().enumerate().map(|(id, s)| NodePair { id, parent: s.parent, pess: s.pess, opt: s.opt, expanded: s.expanded }).collect();
        Answer { arc: pos(arc), ended, ids: arcs.clone(), expanded, pairs, arc_history }
    };
    if arcs.is_empty() { return finish(&t, arcs, None, Ended::PairsMet, expanded, arc_history); }
    // the only arc: nothing is read, and the root's pair is its arc's (STEP 3), so that every pair given is the back-up of what stands below it
    if arcs.len() == 1 { t.back_up(r); arc_history.push(snapshot(&t, &arcs)); let a = arcs[0]; return finish(&t, arcs, Some(a), Ended::OnlyArc, expanded, arc_history); }
    t.back_up(r);
    arc_history.push(snapshot(&t, &arcs));
    loop {
        // STEP 2: the test of the end
        if let Some(b) = separated(&t, &arcs) { return finish(&t, arcs, Some(b), Ended::Separation, expanded, arc_history); }
        // STEP 4: the resource
        if p.spent() { let l = leading(&t, &arcs); return finish(&t, arcs, l, Ended::Resource, expanded, arc_history); }
        // STEP 5: the strategy and the arc
        let Some((arc, _strategy)) = choose_arc(&t, &arcs) else { let l = leading(&t, &arcs); return finish(&t, arcs, l, Ended::PairsMet, expanded, arc_history); };
        // STEP 6: down to a leaf
        let leaf = descend(&t, arc);
        // a leaf already expanded cannot be reached by the rules above; were it, nothing is left to read
        if t.slots[leaf].expanded { let l = leading(&t, &arcs); return finish(&t, arcs, l, Ended::PairsMet, expanded, arc_history); }
        // STEP 7: the leaf is expanded: every child gets its first pair
        let node = t.slots[leaf].node.clone();
        let kids = p.children(&node);
        t.slots[leaf].expanded = true;
        expanded.push(leaf);
        if kids.is_empty() { t.slots[leaf].closed = true; } else {
            for k in kids { let id = t.make(p, k, Some(leaf)); t.slots[leaf].kids.push(id); }
            // STEP 3 again: the pairs are backed up the path to the root; it stops where a pair does not change
            let mut at = Some(leaf);
            while let Some(i) = at {
                let changed = t.back_up(i);
                if !changed { break; }
                at = t.slots[i].parent;
            }
        }
        arc_history.push(snapshot(&t, &arcs));
    }
}
