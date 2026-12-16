//! PLAN 85, A SECOND KIND OF THE BONE `READER`: SMALL TREES OVER THE FACTS (SYSTEM_SPEC 9, "THE BONES OF THE LEARNING LOOP"; Kaveh 2026-12-15: "yep" to a second
//! reader beside the sum). AN EXPERIMENT ON A BRANCH. Game-free.
//! WHY: the sum gives a fact one weight wherever it stands, so "threatens" counts the same on a move that also leaves a unit to be taken. A tree weighs a
//! fact GIVEN another: each of its leaves is a conjunction of facts and of their absence, with one weight.
//! METHOD, the standard one: GRADIENT TREE BOOSTING with second-order steps (Friedman 2001; Chen and Guestrin 2016, XGBoost, its equations for the gain of a
//! split and the weight of a leaf), on the SAME loss as the sum: the choice among the legal moves (the conditional logit; as a ranking objective this is the
//! top-one likelihood of ListNet, Cao and others 2007). Round by round: the chance p of each option under the trees so far; for an option the slope is p less 1
//! where it is the teacher's first move, the curvature p (1 - p); a tree of a fixed depth is grown greedily, each split the fact with the greatest gain
//! GL^2/(HL + ridge) + GR^2/(HR + ridge) - G^2/(H + ridge); a leaf's weight is - rate x G / (H + ridge). A split with no gain is not made.
//! ITS NUMBERS ARE INVENTED (the depth, the rounds, the rate: `Limits::trees_*`), so it stays an experiment; the ridge is the student's.
//! IT MAY PLAY: a leaf is a conjunction of named facts with one weight, the same form as a fact. (The main agent's reading of the rule; his to overturn.)
//! INTERFACE. `SmallTrees`: `impl student::Reader`; fitted: `Forest` (`impl Fitted`; `leaves()` every leaf as text, for a reader). Called by the harness.
use std::sync::Arc;

use super::limits::Limits;
use super::student::{Design, Fitted, Reader, Seen};

#[derive(Clone, Copy, Debug, Default)]
pub struct SmallTrees;

/// A node: a split on a fact (`yes` where the fact marks the move, `no` where not), or a leaf with its weight.
#[derive(Clone, Debug)]
enum Node { Split { fact: u16, yes: usize, no: usize }, Leaf(f64) }
#[derive(Clone, Debug)]
pub struct Tree { nodes: Vec<Node> }
pub struct Forest { pub trees: Vec<Tree> }

fn mask(facts: &[u16]) -> u128 { facts.iter().fold(0u128, |m, f| m | 1u128 << (*f as u32 % 128)) }

impl Tree {
    fn value(&self, m: u128) -> f64 { let mut at = 0; loop { match &self.nodes[at] { Node::Leaf(v) => return *v, Node::Split { fact, yes, no } => at = if m >> *fact & 1 == 1 { *yes } else { *no } } } }
    fn leaves_into(&self, at: usize, path: &mut Vec<String>, out: &mut Vec<(String, f64)>) {
        match &self.nodes[at] {
            Node::Leaf(v) => out.push((if path.is_empty() { "every move".into() } else { path.join(" & ") }, *v)),
            Node::Split { fact, yes, no } => { path.push(format!("fact {}", fact + 1)); self.leaves_into(*yes, path, out); path.pop(); path.push(format!("not fact {}", fact + 1)); self.leaves_into(*no, path, out); path.pop(); }
        }
    }
}

impl Forest {
    /// Every leaf of every tree as (the conjunction it stands for, its weight), the leaves of one conjunction summed, the greatest weights first.
    pub fn leaves(&self) -> Vec<(String, f64)> {
        let mut all = vec![];
        for t in &self.trees { t.leaves_into(0, &mut vec![], &mut all); }
        let mut by: std::collections::BTreeMap<String, f64> = Default::default();
        for (k, v) in all { *by.entry(k).or_default() += v; }
        let mut v: Vec<(String, f64)> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
        v
    }
}
impl Fitted for Forest {
    fn scores(&self, options: &[Seen]) -> Vec<f64> { options.iter().map(|o| { let m = mask(o.facts); self.trees.iter().map(|t| t.value(m)).sum() }).collect() }
    fn may_play(&self) -> bool { true }
}

impl Reader for SmallTrees {
    fn card(&self, l: &Limits) -> String { format!("reader by small trees v1: gradient tree boosting with second-order steps on the choice among the legal moves, depth {}, rounds {}, rate {}, ridge {}; right = the pick is accepted", l.trees_depth, l.trees_rounds, l.trees_rate, l.student_ridge) }
    fn may_play(&self) -> bool { true }
    fn fit(&self, d: &Design, l: &Limits) -> Arc<dyn Fitted> { Arc::new(fit_trees(d, l)) }
}

pub fn fit_trees(d: &Design, l: &Limits) -> Forest {
    assert!(d.facts <= 128, "the trees read at most 128 facts");
    // every option of every decision: its facts as a mask, its decision, whether it is the teacher's first move
    let mut masks: Vec<u128> = vec![];
    let mut spans: Vec<(usize, usize, usize)> = vec![];
    for k in 0..d.at.len() { let seen = d.seen(k); spans.push((masks.len(), seen.len(), d.at[k].2)); masks.extend(seen.iter().map(|s| mask(s.facts))); }
    let n = masks.len();
    let mut score = vec![0.0f64; n];
    let (mut g, mut h) = (vec![0.0f64; n], vec![0.0f64; n]);
    let mut forest = Forest { trees: vec![] };
    if d.facts == 0 { return forest; }
    let part = |gs: f64, hs: f64| gs * gs / (hs + l.student_ridge);
    for _ in 0..l.trees_rounds {
        for &(from, len, best) in &spans {
            let s = &score[from..from + len];
            let top = s.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
            for i in 0..len { let p = (s[i] - top).exp() / z; g[from + i] = p - if i == best { 1.0 } else { 0.0 }; h[from + i] = p * (1.0 - p); }
        }
        // one tree, grown level by level: `leaf_of[o]` the open node option o stands in
        let mut tree = Tree { nodes: vec![Node::Leaf(0.0)] };
        let mut leaf_of = vec![0usize; n];
        let mut open = vec![0usize];
        for _ in 0..l.trees_depth {
            // for each open node and each fact: the sums of the slope and the curvature over its options the fact marks; and the node's own sums
            let index: std::collections::HashMap<usize, usize> = open.iter().enumerate().map(|(i, x)| (*x, i)).collect();
            let mut yes = vec![vec![(0.0f64, 0.0f64); d.facts]; open.len()];
            let mut all = vec![(0.0f64, 0.0f64); open.len()];
            for o in 0..n {
                let Some(&i) = index.get(&leaf_of[o]) else { continue };
                all[i].0 += g[o]; all[i].1 += h[o];
                let mut m = masks[o];
                while m != 0 { let f = m.trailing_zeros() as usize; yes[i][f].0 += g[o]; yes[i][f].1 += h[o]; m &= m - 1; }
            }
            let mut next = vec![];
            let mut split_of: Vec<Option<(u16, usize, usize)>> = vec![None; open.len()];
            for (i, node) in open.iter().enumerate() {
                let (gs, hs) = all[i];
                let mut best: Option<(f64, usize)> = None;
                for f in 0..d.facts { let (gy, hy) = yes[i][f]; let gain = part(gy, hy) + part(gs - gy, hs - hy) - part(gs, hs); if gain > 1e-9 && best.is_none_or(|b| gain > b.0) { best = Some((gain, f)); } }
                if let Some((_, f)) = best {
                    let (y, no) = (tree.nodes.len(), tree.nodes.len() + 1);
                    tree.nodes.push(Node::Leaf(0.0)); tree.nodes.push(Node::Leaf(0.0));
                    tree.nodes[*node] = Node::Split { fact: f as u16, yes: y, no };
                    split_of[i] = Some((f as u16, y, no));
                    next.push(y); next.push(no);
                }
            }
            for o in 0..n { if let Some(&i) = index.get(&leaf_of[o]) { if let Some((f, y, no)) = split_of[i] { leaf_of[o] = if masks[o] >> f & 1 == 1 { y } else { no }; } } }
            open = next;
            if open.is_empty() { break; }
        }
        // the weights of the leaves, and the scores moved by them
        let mut sums = vec![(0.0f64, 0.0f64); tree.nodes.len()];
        for o in 0..n { sums[leaf_of[o]].0 += g[o]; sums[leaf_of[o]].1 += h[o]; }
        for (i, node) in tree.nodes.iter_mut().enumerate() { if let Node::Leaf(v) = node { *v = -l.trees_rate * sums[i].0 / (sums[i].1 + l.student_ridge); } }
        for o in 0..n { if let Node::Leaf(v) = &tree.nodes[leaf_of[o]] { score[o] += v; } }
        forest.trees.push(tree);
    }
    forest
}
