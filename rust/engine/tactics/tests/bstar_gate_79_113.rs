//! PLAN 79.113, THE GATE: the layer's B* (`subgoal::bstar::search`) run through the independent reference (`bstar_reference.rs`, written from the published steps by a writer who never saw this code). SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107.
//! What is checked is what the reference's head says in its section 7, on trees whose pairs hold the true value: every expansion is a legal one; an answer given by separation is truly no worse than every other arc; every pair reported holds the true value; every pair of an expanded node is the back-up of its children's. The order of expansion is NOT claimed (the choice between the two strategies is left open by the source). No game, no goal.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test bstar_gate_79_113 -- --nocapture`.
#[path = "bstar_reference.rs"]
mod bstar_reference;

use bstar_reference::{check_bstar_under_test, BStarUnderTest, Mover, Outcome, Termination, Tree, Val};
use cs_tactics::subgoal::bstar::{search, Ended, Problem};

/// The reference's tree given as a problem. The order in which nodes are made is written down: the search numbers its nodes in that order.
struct OnTree<'t> { t: &'t Tree, made: Vec<usize> }

impl<'t> Problem for OnTree<'t> {
    type Node = usize;
    fn children(&mut self, n: &usize) -> Vec<usize> { self.t.children(*n).to_vec() }
    fn ours(&self, n: &usize) -> bool { self.t.mover(*n) == Mover::Max }
    fn is_end(&mut self, n: &usize) -> bool { self.t.is_terminal(*n) }
    fn first_pair(&mut self, n: &usize) -> (i64, i64) { self.made.push(*n); self.t.first_eval(*n) }
    fn spent(&mut self) -> bool { false }
}

struct Layer;

impl BStarUnderTest for Layer {
    fn name(&self) -> String { "subgoal::bstar::search".to_string() }
    fn solve(&mut self, tree: &Tree) -> Outcome {
        let mut p = OnTree { t: tree, made: vec![] };
        let a = search(&mut p, &tree.root);
        let made = p.made;
        let mut bounds: Vec<Option<(Val, Val)>> = vec![None; tree.nodes.len()];
        for np in &a.pairs { bounds[made[np.id]] = Some((np.pess, np.opt)); }
        let termination = match a.ended { Ended::OnlyArc => Termination::OnlyMove, Ended::Separation => Termination::Separation, Ended::PairsMet | Ended::Resource => Termination::Limit };
        Outcome { answer: a.arc.expect("a root with an arc"), termination, expansions: a.expanded.iter().map(|&i| made[i]).collect(), bounds, root_trace: a.arc_history.iter().skip(1).cloned().collect() }
    }
}

#[test]
fn the_layer_search_passes_the_reference() {
    let rep = check_bstar_under_test(&mut Layer, 0..3000).unwrap();
    println!("OBS gate_79_113 trees={} separations={} only_moves={} gave_up={} expansions={} below_eliminated={}", rep.trees, rep.separations, rep.only_moves, rep.gave_up, rep.expansions, rep.below_eliminated);
}
