//! PLAN 79.109 PART (A), PROOF-NUMBER SEARCH, THE ALGORITHM ONCE (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107, 111; piece: tactical reasoner, layer 4; audit piece 3, "the forced reading inside a goal").
//! Game-free and goal-free: it names no goal, no end, no gain, no side and no object of a game. A problem is given through the trait `Problem`; the numbers are kept in a `proof_table::Table`.
//!
//! METHOD AND SOURCES (looked up; the numbered steps are in docs/ANALYST_PLAN.md, `## 79.109 BUILT`, (1); the step numbers below are theirs): proof-number search with thresholds (df-pn), Nagai 2002, as set out in Herik and Winands, "Proof-Number Search and its Variants" (dke.maastrichtuniversity.nl/m.winands/documents/pnchapter.pdf), sections 2.1 and 2.5; Song, Iida and Herik, "Deep df-pn and Its Application to Connect6", 2016, section 2.2 and algorithms 1 and 2 (dspace02.jaist.ac.jp/dspace/bitstream/10119/14076/1/22982.pdf); Kishimoto and Mueller, AAAI 2004, "Previous Work" for the repetition (cdn.aaai.org/AAAI/2004/AAAI04-102.pdf). Each step of the method is marked `// STEP n` where the body does it.
//!
//! INTERFACE (written before the body).
//!   `trait Problem`   what a problem gives: `key(&Node) -> Key` (the node's identity: equal keys are the same node, for the table and for a repetition on the path), `mover(&Node) -> Mover` (`Asker`: the asker moves there, an OR node; `Defender`: an AND node), `reach(&Node) -> u32` (the own moves the node may still be read with: the count the table's rule of use compares), `status(&mut Node) -> Status` (what the node is BY ITSELF with no search: `Proven`, `Disproven(Disproof)` or `Open`), `children(&mut Node) -> Vec<Node>` (the nodes after the moves of the mover there; asked only of an `Open` node, and may be asked again of the same node: the problem is free to remember), `spent(&mut self) -> bool` (the resource is gone: the problem's budget of positions or the asker's clock; asked before every expansion).
//!   `solve(problem, table, root) -> Answer`   the search from `root` (step 12): `Answer { numbers, proving, opened, spent, by_limit }`: the root's numbers (proven: pn 0; disproven: dn 0; else undecided), the first child of the root with pn 0 where the root is proven and the root is an asker's node (step 13), the count of nodes expanded (`children` asked for the first time), whether the resource ended the search, and whether a disproof of the root rests on the limit.
//!   `Expansion::{Children(nodes), Decided(status)}`   what `children` gives: the nodes after the moves, or, where making them showed the node to be decided after all (the rules end it, nothing can be read of it), that status. A node open by itself with no children is, for the asker, disproven (no move) and, for the defender, proven (no answer).
//!   `Disproof::{Rules, Limit, Path}`   why a node is disproven: by the rules (holds always), by the count of own moves (holds at that count or less), by a position met again on the path (holds only on this path: never stored; method step 14).
//! WHO CALLS. The kind `searchers::proof_number` (part C) through its problem. The tests of part (a) call it with small made problems.
use super::proof_table::{Numbers, Table, INF};
use std::collections::HashSet;
use std::hash::Hash;

/// Who moves at a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mover { Asker, Defender }

/// Why a node is disproven (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disproof { Rules, Limit, Path }

/// What a node is by itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status { Proven, Disproven(Disproof), Open }

/// What `children` gives (see the head).
pub enum Expansion<N> { Children(Vec<N>), Decided(Status) }

/// The problem the algorithm is given (see the head).
pub trait Problem {
    type Node: Clone;
    type Key: Copy + Eq + Hash;
    fn key(&self, n: &Self::Node) -> Self::Key;
    fn mover(&self, n: &Self::Node) -> Mover;
    fn reach(&self, n: &Self::Node) -> u32;
    fn status(&mut self, n: &mut Self::Node) -> Status;
    fn children(&mut self, n: &mut Self::Node) -> Expansion<Self::Node>;
    fn spent(&mut self) -> bool;
    /// THE NUMBERS OF A NODE NOT YET READ (2026-12-19, branch `explain`; SYSTEM_SPEC 9, "THE FIRST NUMBERS OF AN UNREAD NODE ARE A DOOR"). The default is
    /// the method's own, 1 and 1 (step 5: "a node not found has 1 and 1"). A problem may give other numbers, both at least 1: that is the published
    /// heuristic initialisation of df-pn+ (Nagai 2002) and of proof-number search by mobility (Allis 1994, section 2.2.4). They order the reading
    /// only: a proof or a disproof still comes from `status` and the children alone.
    fn first(&self, _n: &Self::Node) -> Numbers { Numbers { pn: 1, dn: 1 } }
    /// THE DOOR OF THE SUM (2026-12-23, branch `explain`; SYSTEM_SPEC 9, 'DERIVED FACTS', (22)). False, the default: the method's own, the number
    /// that is summed over the children is their SUM (steps 2 and 3). WHY NOT always: where many lines come to the same node (a graph, not a
    /// tree) the sum counts that node once for each line, grows without bound and meets the largest number that can be held, which reads as
    /// decided (traced on a problem of steps: the root gave pn 358 with dn at infinity, and the search ended with nothing proven or disproven).
    /// True: WEAK PROOF-NUMBER SEARCH (Ueda, Hashimoto, Hashimoto and Iida 2008, "Weak Proof-Number Search", the remedy published for that double
    /// counting): the number is the LARGEST of the children's plus the count of the children not yet solved less one. The child's threshold
    /// that follows from it (the node's threshold less that count) is derived here from the formula, not looked up.
    fn weak(&self) -> bool { false }
}

/// The number summed over the children (steps 2 and 3), by the kind of `Problem::weak`.
fn summed(weak: bool, values: impl Iterator<Item = u64> + Clone) -> u64 {
    if !weak { return values.fold(0u64, add); }
    let open = values.clone().filter(|v| *v != 0).count() as u64;
    if open == 0 { return 0; }
    let most = values.max().unwrap_or(0);
    if most == INF { INF } else { add(most, open - 1) }
}

/// What `solve` gives (see the head).
pub struct Answer<N> { pub numbers: Numbers, pub proving: Option<N>, pub opened: u64, pub spent: bool, pub by_limit: bool }

/// What a call of MID gives back: the numbers, and for a disproof whether it rests on the path (never stored) or on the limit (stored as such).
struct Out { numbers: Numbers, dep: bool, lim: bool }

/// A child as the frame of its parent holds it: the node, its key and reach, its numbers as last read.
struct Kid<N, K> { node: N, key: K, reach: u32, numbers: Numbers, dep: bool, lim: bool }

fn add(a: u64, b: u64) -> u64 { a.saturating_add(b) }
/// `a - b + c` with infinity kept (a threshold of infinity stays infinity; `b` is at most the number it was taken from).
fn shift(a: u64, b: u64, c: u64) -> u64 { if a == INF { INF } else { add(a - b.min(a), c) } }

struct Search<'a, P: Problem> { problem: &'a mut P, table: &'a mut Table<P::Key>, path: Vec<P::Key>, expanded: HashSet<P::Key>, spent: bool, proving: Option<P::Node> }

impl<'a, P: Problem> Search<'a, P> {
    /// MID(n, pt, dt) (method steps 6 to 11).
    fn mid(&mut self, n: &mut P::Node, pt: u64, dt: u64) -> Out {
        let key = self.problem.key(n);
        let reach = self.problem.reach(n);
        let mover = self.problem.mover(n);
        let weak = self.problem.weak();
        // STEP 14: a node met again on the path counts as not proven for the asker, and is not stored
        if self.path.contains(&key) { return Out { numbers: Numbers { pn: INF, dn: 0 }, dep: true, lim: false }; }
        // STEP 5 and STEP 6: the table (a node not found has 1 and 1); the call returns where a number is at its threshold, or the node is decided
        let held = self.table.lookup(&key, reach);
        let (here, here_lim) = match held { Some(h) => (h.numbers, h.by_limit), None => (self.problem.first(n), false) };
        if here.pn == 0 || here.dn == 0 || here.pn >= pt || here.dn >= dt { return Out { numbers: here, dep: false, lim: here_lim }; }
        // STEP 7: a node that is decided by itself
        match self.problem.status(n) {
            Status::Proven => { let o = Numbers { pn: 0, dn: INF }; self.table.store(key, o, reach, false); return Out { numbers: o, dep: false, lim: false }; }
            Status::Disproven(Disproof::Rules) => { let o = Numbers { pn: INF, dn: 0 }; self.table.store(key, o, reach, false); return Out { numbers: o, dep: false, lim: false }; }
            Status::Disproven(Disproof::Limit) => { let o = Numbers { pn: INF, dn: 0 }; self.table.store(key, o, reach, true); return Out { numbers: o, dep: false, lim: true }; }
            Status::Disproven(Disproof::Path) => return Out { numbers: Numbers { pn: INF, dn: 0 }, dep: true, lim: false },
            Status::Open => {}
        }
        // the resource is asked before a node is expanded for the first time
        if !self.expanded.contains(&key) {
            if self.problem.spent() { self.spent = true; return Out { numbers: here, dep: false, lim: false }; }
            self.expanded.insert(key);
        }
        let nodes = match self.problem.children(n) {
            Expansion::Children(v) => v,
            // making the children showed the node decided: as a node decided by itself (STEP 7)
            Expansion::Decided(Status::Proven) => { let o = Numbers { pn: 0, dn: INF }; self.table.store(key, o, reach, false); return Out { numbers: o, dep: false, lim: false }; }
            Expansion::Decided(Status::Disproven(Disproof::Path)) => return Out { numbers: Numbers { pn: INF, dn: 0 }, dep: true, lim: false },
            Expansion::Decided(Status::Disproven(w)) => { let o = Numbers { pn: INF, dn: 0 }; let lim = w == Disproof::Limit; self.table.store(key, o, reach, lim); return Out { numbers: o, dep: false, lim }; }
            Expansion::Decided(Status::Open) => vec![],
        };
        // a node open by itself that has no children: the asker has no move (disproven), the defender has no answer (proven)
        if nodes.is_empty() {
            let o = match mover { Mover::Asker => Numbers { pn: INF, dn: 0 }, Mover::Defender => Numbers { pn: 0, dn: INF } };
            self.table.store(key, o, reach, false);
            return Out { numbers: o, dep: false, lim: false };
        }
        // STEP 8: the numbers as they stand are stored before the children are searched
        self.table.store(key, here, reach, false);
        self.path.push(key);
        let mut kids: Vec<Kid<P::Node, P::Key>> = nodes.into_iter().map(|node| {
            let (k, r) = (self.problem.key(&node), self.problem.reach(&node));
            let numbers = self.problem.first(&node);
            Kid { node, key: k, reach: r, numbers, dep: false, lim: false }
        }).collect();
        let result = loop {
            // the children's numbers: from the table (STEP 5), or the path's repetition (STEP 14), or what the last call on the child gave where that rested on the path
            for k in kids.iter_mut() {
                if k.dep { continue; }
                if self.path.contains(&k.key) { k.numbers = Numbers { pn: INF, dn: 0 }; k.dep = true; k.lim = false; continue; }
                if let Some(h) = self.table.lookup(&k.key, k.reach) { k.numbers = h.numbers; k.lim = h.by_limit; }
            }
            // STEP 2 and STEP 3
            let (pn, dn) = match mover {
                Mover::Asker => (kids.iter().map(|k| k.numbers.pn).min().unwrap_or(INF), summed(weak, kids.iter().map(|k| k.numbers.dn))),
                Mover::Defender => (summed(weak, kids.iter().map(|k| k.numbers.pn)), kids.iter().map(|k| k.numbers.dn).min().unwrap_or(INF)),
            };
            let (disproven, proven) = (dn == 0 && pn == INF, pn == 0 && dn == INF);
            // STEP 9: the node's numbers against its thresholds
            if disproven || proven || pn >= pt || dn >= dt || self.spent {
                let (mut dep, mut lim) = (false, false);
                if disproven {
                    match mover {
                        // every child disproven: the disproof rests on the path / the limit where any of theirs does
                        Mover::Asker => { dep = kids.iter().any(|k| k.dep); lim = kids.iter().any(|k| k.lim); }
                        // one child disproven suffices: the best of the disproving children (not on the path, then not by the limit)
                        Mover::Defender => { let best = kids.iter().filter(|k| k.numbers.dn == 0).min_by_key(|k| (k.dep, k.lim)).expect("a disproving child"); dep = best.dep; lim = best.lim; }
                    }
                }
                // STEP 13: the proving first step of the root
                if proven && mover == Mover::Asker && self.path.len() == 1 { self.proving = kids.iter().find(|k| k.numbers.pn == 0).map(|k| k.node.clone()); }
                if !(disproven && dep) { self.table.store(key, Numbers { pn, dn }, reach, disproven && lim); }
                break Out { numbers: Numbers { pn, dn }, dep: disproven && dep, lim: disproven && lim };
            }
            // STEP 10 and STEP 11: the child, the second best, and the child's two thresholds
            let value = |k: &Kid<P::Node, P::Key>| match mover { Mover::Asker => k.numbers.pn, Mover::Defender => k.numbers.dn };
            let mut pick = 0usize;
            for (i, k) in kids.iter().enumerate() { if value(k) < value(&kids[pick]) { pick = i; } }
            let second = kids.iter().enumerate().filter(|(i, _)| *i != pick).map(|(_, k)| value(k)).min().unwrap_or(INF);
            let c = kids[pick].numbers;
            // under the weak sum the node's number is the largest child's plus the open children less one: the child may rise to the node's
            // threshold less that count
            let others = |v: &dyn Fn(&Kid<P::Node, P::Key>) -> u64| (kids.iter().filter(|k| v(k) != 0).count() as u64).saturating_sub(1);
            let (ptc, dtc) = match mover {
                Mover::Asker => (pt.min(add(second, 1)), if weak { shift(dt, others(&|k| k.numbers.dn), 0) } else { shift(dt, dn, c.dn) }),
                Mover::Defender => (if weak { shift(pt, others(&|k| k.numbers.pn), 0) } else { shift(pt, pn, c.pn) }, dt.min(add(second, 1))),
            };
            let out = self.mid(&mut kids[pick].node, ptc, dtc);
            kids[pick].numbers = out.numbers; kids[pick].dep = out.dep; kids[pick].lim = out.lim;
        };
        self.path.pop();
        result
    }
}

/// THE SEARCH (see the head): STEP 4 and STEP 12.
pub fn solve<P: Problem>(problem: &mut P, table: &mut Table<P::Key>, root: P::Node) -> Answer<P::Node> {
    let mut root = root;
    let mut run = Search { problem, table, path: vec![], expanded: HashSet::new(), spent: false, proving: None };
    // STEP 4: the root's thresholds are infinity
    let out = run.mid(&mut root, INF, INF);
    let mut proving = run.proving.take();
    // a root the table already held as proven had no frame to name its proving child: it is looked for among its children
    if out.numbers.pn == 0 && proving.is_none() && run.problem.mover(&root) == Mover::Asker {
        let kids = match run.problem.children(&mut root) { Expansion::Children(v) => v, Expansion::Decided(_) => vec![] };
        for mut k in kids {
            let (key, reach) = (run.problem.key(&k), run.problem.reach(&k));
            let proven = run.table.lookup(&key, reach).is_some_and(|h| h.numbers.pn == 0) || run.problem.status(&mut k) == Status::Proven;
            if proven { proving = Some(k); break; }
        }
    }
    Answer { numbers: out.numbers, proving, opened: run.expanded.len() as u64, spent: run.spent, by_limit: out.lim }
}
