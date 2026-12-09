//! PLAN 79.113 PART (A), THE B* TREE SEARCH, THE ALGORITHM ONCE, AS THE PAPER'S SIXTEEN STEPS (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method" and the block of row 107, a searcher answering in bounds and the stop by separation; ledger rows 112, 107; piece: tactical reasoner, layer 4; audit piece 4, "the bounds and the stop").
//! Game-free and goal-free: it names no goal, no end of a game, no side of a game and no object of a game. A problem is given through the trait `Problem`.
//!
//! METHOD AND SOURCES (docs/ANALYST_PLAN.md, `## 79.113 BUILT, SECOND PART`): H. Berliner, "The B* Tree Search Algorithm: A Best-First Proof Procedure", CMU report CMU-CS-78-112 (1978), the technical-report form of Artificial Intelligence 12 (1979) 23-40: its section II (the sixteen numbered steps B1 to B16, the five rules, the tie rule) and section III (the criteria for step 8's "decide STRATEGY"). Each paper step is marked `// B<n>` where the body does it. The journal text, Palay (1982, 1983) and Berliner and McConnell (1996) were not read; the probability variant is not built.
//!
//! INTERFACE (written before the body).
//!   `trait Problem`   what a problem gives: `children(&mut Node) -> Vec<Node>` (the nodes after every move of the mover; empty where there is none), `ours(&Node) -> bool` (who moves there: true where the side of the root, the paper's MAX, moves), `is_end(&mut Node) -> bool` (the rules end it: it is not expanded and its first pair is its value), `first_pair(&mut Node) -> (i64, i64)` (the first pair of a node: (pessimistic, optimistic) on the scale of the side at the root, higher is better for that side; the pair is meant to hold the true value), `spent(&mut self) -> bool` (the resource is gone; asked before every expansion).
//!   `search(problem, root, rule) -> Answer`   (B1 to B16). `rule: StrategyRule` is the paper's step 8, "decide STRATEGY", given in: `AlwaysProveBest` (the strategy is always PROVEBEST); `DisproveRestWhenAllowed` (DISPROVEREST whenever the paper's condition allows it, and that is only where the best arc's pessimistic value is the greatest pessimistic value of the arcs); `DepthSquares(Alternatives)` (the paper's section III criterion D with ASPIR at the limit of each strategy: where DISPROVEREST is allowed, it is chosen if the sum of the squares of the depths from which the optimistic values of the alternatives came is less than the square of the depth from which the best arc's optimistic value came; `Alternatives::{Two, Three, All}`: the best plus one, plus two, or all alternatives).
//!   `Answer { arc, ended, ids, expanded, pairs, arc_history }`: `arc` the root's arc chosen (the index in `children(root)`; None where the root has no arc); `ended: Ended::{OnlyArc, Separation, PairsMet, Resource}`; `ids` the node ids of the root's arcs (ids are given in the order the nodes were made: the root 0, its arcs 1.., then the children of each node expanded, in the order of expansion); `expanded` the ids of the nodes expanded, in order (the root excluded); `pairs` for every node made: `NodePair { id, parent, pess, opt, expanded }`, the LAST pair read; `arc_history` the pairs of the root's arcs: the first entry after the root was expanded, then one entry after every expansion (after its back-up).
//!   `Ended`  OnlyArc: the root has one arc, nothing is read (the paper's section IV.3 says so). Separation: the root's best arc has a pessimistic value no less than every other arc's optimistic value. PairsMet: the steps reached a node that cannot be expanded (it has no move and is no end with a met pair), or they came round to a state they had been in with nothing read between (a cycle): nothing more can be read. Resource: `spent` ended it.
//!   CHANGES TO THE FIRST INTERFACE (said): `search` takes `rule`; PairsMet also covers the cycle; the arc answered is the paper's BESTNODE (the best optimistic value, a tie to the smallest range), not the arc of the greatest pessimistic value (that is kept for the resource's end).
//! WHO CALLS. The kind of part (C) through its problem, if it is built; the tests with small made trees and the gate. A tree only: a node reached twice is two nodes; no table.
//! VALUES AND SIDES. The paper writes every test from MAX's point of view and complements it ("'") for MIN. Here every bound a node holds is on the root side's scale (`pess <= value <= opt`); the paper's OPTIM and PESSIM of a successor are those of the side that moves at its parent, so they are the pair itself where the root side moves and the pair turned round (`-pess`, `-opt`) where the other side moves; BESTALT[d] is kept in the scale of the side that moves at depth d. Then every test is the paper's MAX form.
use std::collections::HashSet;

/// The problem the algorithm is given (see the head).
pub trait Problem {
    type Node: Clone;
    fn children(&mut self, n: &Self::Node) -> Vec<Self::Node>;
    fn ours(&self, n: &Self::Node) -> bool;
    fn is_end(&mut self, n: &Self::Node) -> bool;
    fn first_pair(&mut self, n: &Self::Node) -> (i64, i64);
    fn spent(&mut self) -> bool;
}

/// How many alternatives the criterion D weighs (the paper's "2", "3", "A").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alternatives { Two, Three, All }

/// The paper's step 8, "decide STRATEGY" (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyRule { AlwaysProveBest, DisproveRestWhenAllowed, DepthSquares(Alternatives) }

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

/// The paper's two strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Strategy { ProveBest, DisproveRest }

struct Slot<N> { node: N, parent: Option<usize>, kids: Vec<usize>, pess: i64, opt: i64, ours: bool, expanded: bool, closed: bool }

struct Tree<N> { slots: Vec<Slot<N>> }

impl<N> Tree<N> {
    /// B3 (the successors are evaluated): a node is made with its first pair.
    fn make<P: Problem<Node = N>>(&mut self, p: &mut P, node: N, parent: Option<usize>) -> usize {
        let (pess, opt) = p.first_pair(&node);
        let ours = p.ours(&node);
        let closed = p.is_end(&node);
        self.slots.push(Slot { node, parent, kids: vec![], pess, opt, ours, expanded: false, closed });
        self.slots.len() - 1
    }

    /// OPTIM of a node for the side that moves at its parent (`mover_ours`): the value that side hopes for.
    fn optim(&self, i: usize, mover_ours: bool) -> i64 { let s = &self.slots[i]; if mover_ours { s.opt } else { -s.pess } }
    /// PESSIM of a node for the side that moves at its parent.
    fn pessim(&self, i: usize, mover_ours: bool) -> i64 { let s = &self.slots[i]; if mover_ours { s.pess } else { -s.opt } }

    /// B5 (the back-up of one node): the node's pair is made of its successors', the best of each bound for the side that moves there (the paper's "best optimistic value of the descendants becomes its pessimistic value and the best pessimistic its optimistic value" turned to one scale: the root side takes the greatest of both, the other side the least of both). The pair of an expanded node is the backed-up pair (replaced). Returns whether the pair changed.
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

    /// B4 (the order of the successors): by OPTIM, best first; the tie rule of section II: the smallest range (opt - pess); then the earliest.
    fn ranked(&self, i: usize) -> Vec<usize> {
        let m = self.slots[i].ours;
        let mut v = self.slots[i].kids.clone();
        v.sort_by(|&a, &b| self.optim(b, m).cmp(&self.optim(a, m)).then((self.slots[a].opt - self.slots[a].pess).cmp(&(self.slots[b].opt - self.slots[b].pess))));
        v
    }

    /// Section III, criterion D: the depth (the root 0) from which the knowledge of a root arc's optimistic value came: the not yet expanded node whose first pair gives it through the back-up, following at each expanded node the first successor that gives it.
    fn knowledge_depth(&self, arc: usize) -> u64 {
        let (mut at, mut d) = (arc, 1u64);
        while self.slots[at].expanded && !self.slots[at].kids.is_empty() {
            let o = self.slots[at].opt;
            match self.slots[at].kids.iter().copied().find(|&k| self.slots[k].opt == o) { Some(k) => { at = k; d += 1; } None => break }
        }
        d
    }
}

/// The arc given when the search ends without the root's own answer: the greatest pessimistic value, then the higher optimistic value, then the first.
fn leading<N>(t: &Tree<N>, arcs: &[usize]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &a in arcs {
        let better = match best { None => true, Some(b) => { let (x, y) = (&t.slots[a], &t.slots[b]); x.pess > y.pess || (x.pess == y.pess && x.opt > y.opt) } };
        if better { best = Some(a); }
    }
    best
}

fn snapshot<N>(t: &Tree<N>, arcs: &[usize]) -> Vec<(i64, i64)> { arcs.iter().map(|&a| (t.slots[a].pess, t.slots[a].opt)).collect() }

/// B8, "decide STRATEGY" (at the root, with the arcs ranked best first).
fn decide<N>(t: &Tree<N>, rank: &[usize], maxpess: i64, rule: StrategyRule) -> Strategy {
    let best = rank[0];
    // section II: "there is never any point to invoking the DISPROVEREST strategy unless PESSIM[BESTNODE] = MAXPESS": a hard condition under every rule
    let allowed = t.slots[best].pess == maxpess;
    match rule {
        StrategyRule::AlwaysProveBest => Strategy::ProveBest,
        StrategyRule::DisproveRestWhenAllowed => if allowed { Strategy::DisproveRest } else { Strategy::ProveBest },
        StrategyRule::DepthSquares(k) => {
            if !allowed { return Strategy::ProveBest; }
            let n = match k { Alternatives::Two => 1, Alternatives::Three => 2, Alternatives::All => rank.len() - 1 };
            let alts: u64 = rank[1..].iter().take(n).map(|&a| { let d = t.knowledge_depth(a); d * d }).sum();
            let b = t.knowledge_depth(best);
            if alts < b * b { Strategy::DisproveRest } else { Strategy::ProveBest }
        }
    }
}

/// The search from `root` (see the head), the paper's steps B1 to B16.
pub fn search<P: Problem>(p: &mut P, root: &P::Node, rule: StrategyRule) -> Answer {
    let mut t = Tree { slots: vec![] };
    let r = t.make(p, root.clone(), None);
    let mut expanded: Vec<usize> = vec![];
    let mut arc_history: Vec<Vec<(i64, i64)>> = vec![];
    // B3 for the root: its successors are made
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
    // the only arc (section IV.3): nothing is read, and the root's pair is its arc's, so that every pair given is the back-up of what stands below it
    if arcs.len() == 1 { t.back_up(r); arc_history.push(snapshot(&t, &arcs)); let a = arcs[0]; return finish(&t, arcs, Some(a), Ended::OnlyArc, expanded, arc_history); }
    t.back_up(r);
    arc_history.push(snapshot(&t, &arcs));

    // B1: DEPTH <- 0; CURNODE <- 0; BESTALT[-2] <- 0 (the vector's index is the depth plus 2)
    let mut depth: i64 = 0;
    let mut cur = r;
    let mut bestalt: Vec<i64> = vec![0; 3];
    let ba = |v: &mut Vec<i64>, d: i64| -> usize { let i = (d + 2) as usize; while v.len() <= i { v.push(0); } i };
    let mut strategy = Strategy::ProveBest;
    let mut aspir: i64 = 0;
    // the paper's BESTNODE of the root, as the last B4 at the root made it
    let mut root_best = arcs[0];
    // what the steps went through since the last expansion (a state met again is a cycle)
    let mut met: HashSet<(usize, i64, Vec<i64>, Strategy, i64)> = HashSet::new();
    let mut just_expanded;
    loop {
        just_expanded = false;
        // B2: if DEPTH < 0 then EXIT
        if depth < 0 {
            let q7 = { let b = &t.slots[root_best]; arcs.iter().all(|&a| a == root_best || b.pess >= t.slots[a].opt) };
            return finish(&t, arcs, Some(root_best), if q7 { Ended::Separation } else { Ended::PairsMet }, expanded, arc_history);
        }
        // a state met again with nothing read between: the steps would go round for ever
        let key = (cur, depth, bestalt.clone(), strategy, aspir);
        if !met.insert(key) { let l = leading(&t, &arcs); return finish(&t, arcs, l, Ended::PairsMet, expanded, arc_history); }
        // B3: if CURNODE has not been expanded yet then generate, name and evaluate its successors, give each a pointer to its parent
        if !t.slots[cur].expanded {
            if p.spent() { let l = leading(&t, &arcs); return finish(&t, arcs, l, Ended::Resource, expanded, arc_history); }
            let node = t.slots[cur].node.clone();
            let kids = if t.slots[cur].closed { vec![] } else { p.children(&node) };
            t.slots[cur].expanded = true;
            expanded.push(cur);
            met.clear();
            just_expanded = true;
            if kids.is_empty() { t.slots[cur].closed = true; } else { for k in kids { let id = t.make(p, k, Some(cur)); t.slots[cur].kids.push(id); } }
        }
        // a node with no successor (no move, or an end whose pair has not met) cannot be read further: B16, and a second arrival there ends the search (the cycle test above)
        if t.slots[cur].kids.is_empty() { depth -= 1; if depth < 0 { continue; } cur = t.slots[cur].parent.unwrap(); continue; }
        let m = t.slots[cur].ours;
        // B4: BESTNODE the successor with the best OPTIM, ALTERN the second best, MAXOPTIM and MAXPESS
        let rank = t.ranked(cur);
        let bestnode = rank[0];
        let altern = rank.get(1).copied();
        if depth == 0 { root_best = bestnode; }
        // B5: back up as far as necessary; if a change is made to the root's successors, DEPTH <- 0; CURNODE <- 0; go to B4
        let mut changed = t.back_up(cur);
        let mut arc_changed = changed && t.slots[cur].parent == Some(r);
        let mut at = cur;
        while changed {
            let Some(par) = t.slots[at].parent else { break };
            changed = t.back_up(par);
            if changed && t.slots[par].parent == Some(r) { arc_changed = true; }
            at = par;
        }
        if just_expanded { arc_history.push(snapshot(&t, &arcs)); }
        if arc_changed { depth = 0; cur = r; bestalt.truncate(3); continue; }
        let maxoptim = t.optim(bestnode, m);
        let maxpess = rank.iter().map(|&k| t.pessim(k, m)).max().unwrap();
        // B6: if MAXOPTIM = MAXPESS then go to B16
        if maxoptim == maxpess { depth -= 1; if depth >= 0 { cur = t.slots[cur].parent.unwrap(); } continue; }
        // B7: BESTALT[DEPTH] <- BESTALT[DEPTH-2]
        let (i0, im1, im2) = (ba(&mut bestalt, depth), ba(&mut bestalt, depth - 1), ba(&mut bestalt, depth - 2));
        bestalt[i0] = bestalt[im2];
        // B8: if DEPTH = 0 then decide STRATEGY, and set ASPIR and BESTALT by it
        if depth == 0 {
            let alt = altern.unwrap();
            // THE TERMINAL CONDITION at the root (section II: the pessimistic value of an arc no worse than the optimistic value of any other), tested here on BESTNODE: the paper's B10 would send the root to B16 on MAXPESS, which may be another arc's (choice, listed in the note); and the paper has no step for the equality under DISPROVEREST, where B9 is strict
            if t.slots[bestnode].pess >= t.slots[alt].opt { depth = -1; continue; }
            strategy = decide(&t, &rank, maxpess, rule);
            let opt_alt = t.optim(alt, m);
            match strategy {
                Strategy::DisproveRest => { aspir = maxpess; bestalt[i0] = maxpess; bestalt[im1] = -opt_alt; }
                Strategy::ProveBest => { aspir = opt_alt; bestalt[im1] = -maxpess; bestalt[i0] = opt_alt; }
            }
        }
        // B9: if MAXPESS >' BESTALT[DEPTH-1] then go to B16 (rule 2: the other side can do better; each value is in its own side's scale, so the test is that the sum is above nought)
        if maxpess + bestalt[im1] > 0 { depth -= 1; if depth >= 0 { cur = t.slots[cur].parent.unwrap(); } continue; }
        // B10: if STRATEGY = PROVEBEST then if the node's pessimistic value is no worse than ASPIR go to B16 (rule 3; not at the root, where the terminal condition above stands in)
        if strategy == Strategy::ProveBest && depth != 0 && t.slots[cur].pess >= aspir { depth -= 1; cur = t.slots[cur].parent.unwrap(); continue; }
        // B11: if MAXOPTIM <' BESTALT[DEPTH] then go to B16 (rule 4: this side can do better)
        if maxoptim < bestalt[i0] { depth -= 1; if depth >= 0 { cur = t.slots[cur].parent.unwrap(); } continue; }
        // B12: if STRATEGY = DISPROVEREST then if the node's optimistic value is no better than ASPIR go to B16 (rule 5; not at the root, where the terminal condition stands in)
        if strategy == Strategy::DisproveRest && depth != 0 && t.slots[cur].opt <= aspir { depth -= 1; cur = t.slots[cur].parent.unwrap(); continue; }
        // B13: if DEPTH /= 0 then if OPTIM[ALTERN] >' BESTALT[DEPTH] then BESTALT[DEPTH] <- OPTIM[ALTERN]
        if depth != 0 { if let Some(a) = altern { let o = t.optim(a, m); if o > bestalt[i0] { bestalt[i0] = o; } } }
        // B14: if DEPTH = 0 and STRATEGY = DISPROVEREST then CURNODE <- ALTERN else CURNODE <- BESTNODE
        cur = if depth == 0 && strategy == Strategy::DisproveRest { altern.unwrap() } else { bestnode };
        // B15: DEPTH <- DEPTH + 1; go to B3
        depth += 1;
    }
}
