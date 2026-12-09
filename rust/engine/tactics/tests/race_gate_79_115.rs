//! PLAN 79.115 STAGE 1, THE GATE: the layer's race count (`subgoal::race::free_distance` and `subgoal::race::race`) run through the independent reference (`race_reference.rs`, written by a writer who never saw this code).
//! WHAT IS CHECKED: (i) the layer's count over the question "a way of at most k own moves" (asked k = 0, 1, ... up to the limit) gives the reference's free distance, with its limit; (ii) the layer's rule of who is first gives the reference's, the cases of a distance not found and of no goal of the other side among them.
//! WHAT IS NOT CHECKED, said: the WALK itself. The layer's core is the one question `Reach::within(k)`; on a real position that question is arrival's (`arrival::arrive_rows`), whose ways must also land safely by the exchange, which the reference's bare graph does not have. Here the question is answered from the reference's own graph, so this gate covers the counting and the comparison, not arrival.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test race_gate_79_115 -- --nocapture`.
#[path = "race_reference.rs"]
mod race_reference;

use cs_tactics::subgoal::race::{free_distance, race, First as LFirst, FreeDistance, Reach};
use race_reference::{check_many, oracle_distance, Dist, First, Problem, RaceAnswer, RaceUnderTest};

/// The question "within k own moves" on the reference's graph.
struct OnGraph<'p> { p: &'p Problem, node: usize, side: usize, goal: &'p [usize], asked: Vec<u32> }

impl<'p> Reach for OnGraph<'p> {
    fn within(&mut self, k: u32) -> Result<bool, String> {
        self.asked.push(k);
        Ok(matches!(oracle_distance(self.p, self.node, self.side, self.goal, k), Dist::Found(_)))
    }
}

fn turned(d: FreeDistance) -> Dist { match d { FreeDistance::Found(n) => Dist::Found(n), FreeDistance::NotFound(k) => Dist::NotFound(k) } }

struct Layer;

impl Layer {
    fn dist(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> FreeDistance {
        let mut r = OnGraph { p, node, side, goal, asked: vec![] };
        let d = free_distance(&mut r, k).expect("the question gives no error on a graph");
        // the count asks no k beyond the limit, and each k once, from nought up
        assert!(r.asked.iter().all(|x| *x <= k), "asked beyond the limit: {:?} with limit {k}", r.asked);
        assert!(r.asked.windows(2).all(|w| w[0] < w[1]), "not asked from nought up: {:?}", r.asked);
        d
    }
}

impl RaceUnderTest for Layer {
    fn free_distance(&self, p: &Problem, node: usize, side: usize, goal: &[usize], k: u32) -> Dist { turned(self.dist(p, node, side, goal, k)) }
    fn race(&self, p: &Problem, node: usize, goal_a: &[usize], goals_b: &[Vec<usize>], k: u32) -> RaceAnswer {
        let a = self.dist(p, node, 0, goal_a, k);
        let bs: Vec<FreeDistance> = goals_b.iter().map(|g| self.dist(p, node, 1, g, k)).collect();
        let r = race(a, &bs);
        RaceAnswer { a: turned(r.ours), b: r.theirs.map(turned).unwrap_or(Dist::NotFound(k)), first: match r.first { LFirst::Ours => First::A, LFirst::Theirs => First::B, LFirst::Unknown => First::Unknown } }
    }
}

#[test]
fn the_layers_count_and_who_is_first_equal_the_reference() {
    let c = check_many(&Layer, 0..5000);
    println!("OBS 79.115 gate: instances={} distances_found={} distances_not_found={} a_first={} b_first={} unknown={} differences=0", c.instances, c.distance_found, c.distance_not_found, c.a_first, c.b_first, c.unknown);
}
