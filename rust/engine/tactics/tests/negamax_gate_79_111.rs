//! PLAN 79.111, THE GATE: the layer's alpha-beta in the negamax form (`subgoal::negamax::Negamax` over `subgoal::value_table::Table`) run through the independent reference (`ab_reference.rs`, written from the published steps by a writer who never saw this code). SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger row 112.
//! What is checked is what the reference's head says in its section 8: the full-window value against plain negamax; a windowed value against the conditions of Knuth and Moore and the fail-soft reading of a value outside the window; the values of the deepening with the table kept (the table answers at the same depth only, so every kind of graph is run); quiescence with the standing value. No game, no goal.
//! For the main search the reference's horizon is the static value, so the problem proposes no forcing move there; for quiescence it proposes the graph's forcing edges.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test negamax_gate_79_111 -- --nocapture`.
#[path = "ab_reference.rs"]
mod ab_reference;

use ab_reference::{check_under_test, Answer, Graph, Returns, SearchUnderTest};
use cs_tactics::subgoal::negamax::{Negamax, Problem};
use cs_tactics::subgoal::value_table::Table;

struct OnGraph<'g> { g: &'g Graph<i64>, quiet_reads_forcing: bool }

impl<'g> Problem for OnGraph<'g> {
    type Node = usize;
    type Key = usize;
    fn key(&self, n: &usize) -> usize { *n }
    fn standing(&mut self, n: &usize) -> i64 { self.g.nodes[*n].stat }
    fn moves(&mut self, n: &usize) -> Vec<usize> { self.g.nodes[*n].kids.clone() }
    fn forcing(&mut self, n: &usize) -> Vec<usize> {
        if !self.quiet_reads_forcing { return vec![]; }
        let node = &self.g.nodes[*n];
        node.kids.iter().zip(node.forcing.iter()).filter(|(_, f)| **f).map(|(k, _)| *k).collect()
    }
    fn spent(&mut self) -> bool { false }
}

struct Layer;

impl SearchUnderTest<i64> for Layer {
    fn name(&self) -> String { "subgoal::negamax::Negamax".to_string() }
    fn returns(&self) -> Returns { Returns::FailSoft }
    fn search(&mut self, g: &Graph<i64>, alpha: i64, beta: i64, depth: u32) -> Answer<i64> {
        let mut p = OnGraph { g, quiet_reads_forcing: false };
        let mut t: Table<usize> = Table::new();
        let v = Negamax::new(&mut p, &mut t).search(&g.root, depth, alpha, beta).value;
        Answer { value: v, leaves: None }
    }
    fn deepen(&mut self, g: &Graph<i64>, max_depth: u32) -> Vec<i64> {
        let mut p = OnGraph { g, quiet_reads_forcing: false };
        let mut t: Table<usize> = Table::new();
        let d = Negamax::new(&mut p, &mut t).deepen(&g.root, max_depth, i64::lowest_of(), i64::highest_of());
        d.answers.iter().map(|a| a.value).collect()
    }
    fn uses_deeper_entries(&self) -> bool { false }
    fn quiesce(&mut self, g: &Graph<i64>, alpha: i64, beta: i64) -> Answer<i64> {
        let mut p = OnGraph { g, quiet_reads_forcing: true };
        let mut t: Table<usize> = Table::new();
        let v = Negamax::new(&mut p, &mut t).quiesce(&g.root, alpha, beta).value;
        Answer { value: v, leaves: None }
    }
}

trait Ends { fn lowest_of() -> i64; fn highest_of() -> i64; }
impl Ends for i64 { fn lowest_of() -> i64 { -ab_reference::INF } fn highest_of() -> i64 { ab_reference::INF } }

#[test]
fn the_layer_search_passes_the_reference() {
    let rep = check_under_test::<i64>(&mut Layer, &[], 0..3000).unwrap();
    println!("OBS gate_79_111 graphs={} full_window_searches={} windowed_searches={} deepening_values={} quiescence_searches={}", rep.graphs, rep.full_window_searches, rep.windowed_searches, rep.deepening_values, rep.quiescence_searches);
}
