//! PLAN 79.109, THE GATE: the proof-number search of the layer (`subgoal::proof_number::solve` over `subgoal::proof_table::Table`) run through the independent reference (`pn_reference.rs`, written from the published steps by a writer who never saw this code). SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger row 112.
//! What is checked is what the reference's head says in its section 7: the verdict against best-first proof-number search, against the reference's df-pn and against exhaustive search; the published claim that every node developed is a most-proving node; the root's numbers; and, since the code claims the published order (first of equals, 1 and 1 for a new node), the order of development itself.
//! A node is learned to be decided when the search enters it (the reference's `Eval::Delayed`), which is what `mid` does (its STEP 7). No game, no goal.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test proof_number_gate_79_109 -- --nocapture`.
#[path = "pn_reference.rs"]
mod pn_reference;

use cs_tactics::subgoal::proof_number::{solve, Disproof, Expansion, Mover, Problem, Status};
use cs_tactics::subgoal::proof_table::{Table, INF};
use pn_reference::{check_dfpn_under_test, DfpnUnderTest, Eval, Graph, Kind, Outcome, Value};
use std::collections::HashSet;

/// The reference's graph given as a problem. The order in which nodes are first entered is written down.
struct OnGraph<'g> { g: &'g Graph, seen: HashSet<usize>, order: Vec<usize> }

impl<'g> Problem for OnGraph<'g> {
    type Node = usize;
    type Key = usize;
    fn key(&self, n: &usize) -> usize { *n }
    fn mover(&self, n: &usize) -> Mover { match self.g.nodes[*n].kind { Kind::Or => Mover::Asker, Kind::And => Mover::Defender } }
    fn reach(&self, _n: &usize) -> u32 { 0 }
    fn status(&mut self, n: &mut usize) -> Status {
        if self.seen.insert(*n) { self.order.push(*n); }
        match self.g.nodes[*n].value { Value::Proven => Status::Proven, Value::Disproven => Status::Disproven(Disproof::Rules), Value::Unknown => Status::Open }
    }
    fn children(&mut self, n: &mut usize) -> Expansion<usize> { Expansion::Children(self.g.nodes[*n].children.clone()) }
    fn spent(&mut self) -> bool { false }
}

struct Layer { same_order: bool }

fn num(x: u64) -> pn_reference::Num { if x == INF || x >= pn_reference::INF { pn_reference::INF } else { x } }

impl DfpnUnderTest for Layer {
    fn name(&self) -> String { "subgoal::proof_number::solve".to_string() }
    fn eval(&self) -> Eval { Eval::Delayed }
    fn claims_same_order_as_fig5(&self) -> bool { self.same_order }
    fn solve(&mut self, g: &Graph) -> Outcome {
        let mut p = OnGraph { g, seen: HashSet::new(), order: vec![] };
        let mut table: Table<usize> = Table::new();
        let a = solve(&mut p, &mut table, g.root);
        let verdict = if a.numbers.pn == 0 { Value::Proven } else if a.numbers.dn == 0 { Value::Disproven } else { Value::Unknown };
        Outcome { proof: num(a.numbers.pn), disproof: num(a.numbers.dn), verdict, expansions: p.order }
    }
}

/// The published claim and the answers, on the reference's hand-made trees and on random trees and graphs.
#[test]
fn the_layer_search_passes_the_reference() {
    let rep = check_dfpn_under_test(&mut Layer { same_order: false }, 0..3000).unwrap();
    println!("OBS gate_79_109 trees={} dags={} proven={} disproven={} developments={} same_order_as_reference={}", rep.trees, rep.dags, rep.proven, rep.disproven, rep.developments, rep.same_order_as_oracle);
}

/// The stronger thing: the order of development equals the reference's on every tree.
#[test]
fn the_layer_search_develops_in_the_published_order() {
    let rep = check_dfpn_under_test(&mut Layer { same_order: true }, 0..3000).unwrap();
    assert_eq!(rep.same_order_as_oracle, rep.trees);
}
