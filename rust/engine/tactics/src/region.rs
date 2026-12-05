//! PLAN 79.72 PART D, LAYER 4: THE REGION OF A UNIT, READ FROM THE RULES (SYSTEM_SPEC 11 block "Driving a unit is a goal over its region", decided (1); ledger row 75; piece: tactical reasoner). Game-free: no kind, place or side is named; every answer is the game's (`Placed::reach_from`, `relocate`, `without`, `pass`) and the exchange (`arrival::exchange`).
//!
//! THE WORK. The region of a unit is the places it can get to by its own moves and not be lost there: a place `reach_from` gives, where the game has the step (`find_step`: the rules' own legality) and the other side wins nothing by the exchange at the place after it (`exchange` > 0 says it wins). Further steps are read on the board with the unit put there (`relocate`).
//! One step first; `steps` > 1 goes on from each place reached, on the board with the unit put there and the other side passing (the unit's own side keeps the move). Nothing is written for a kind: a unit the game lets move far reaches far.
//!
//! INTERFACE (written before the body).
//!   `lost_at(game, state, from, to, judge) -> bool`                      the unit on `from` (its owner to move at `state`) steps to `to`: the game has no such step (its rules refuse it), or the other side wins by the exchange at `to` after it.
//!   `region(game, state, at, steps, judge) -> Vec<Place>`                the places the unit on `at` (its owner to move at `state`) can get to within `steps` of its own moves and is not lost on, ascending, `at` itself not listed.
//!   `step_distance(game, state, at, from_places) -> Vec<Option<u32>>`   the number of its own steps for the unit on `at` to reach each place from the places `from_places` (a multi-source breadth first over `reach_from` on the board as it stands, asked of the game for any place: the geometry the unit moves on, the units standing, the unit's own place included, as a board the game cannot make a position of without it (the leader) cannot be lifted); None where it never gets.
//!   `region_with(game, state, at, steps, judge, through) -> Vec<Place>`   (PLAN 79.77) the one body of `region`; `through` false: a place holding a unit of the other side is listed but not walked on from (what we hold leaves the region as a unit that could be taken, not as a door).
//!   Called by: tactics/src/drive.rs, tactics/tests/drive_79_72.rs, the print drivers.
use crate::arrival::exchange;
use crate::ledger::Judge;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use std::collections::VecDeque;

/// Whether the unit on `from` stepping to `to` is lost there (see the header): the game has no such step (its rules refuse it), or after the step the other side wins by the exchange at `to`. A board the game cannot make a position of (a counterfactual) is not read: not lost.
pub fn lost_at<G: Game + Placed, J: Judge>(g: &G, s: &G::State, from: Place, to: Place, judge: &J) -> bool {
    let Some(m) = g.find_step(s, from, to) else { return true };
    let q = g.apply(s, &m);
    exchange(g, &q, to, judge, &g.kind_names()) > 0
}

/// THE REGION (see the header).
pub fn region<G: Game + Placed, J: Judge>(g: &G, s: &G::State, at: Place, steps: u32, judge: &J) -> Vec<Place> { region_with(g, s, at, steps, judge, true) }

/// PLAN 79.77: THE REGION AS WE STAND (the one body of `region`): with `through` false a place held by a unit of the other side (a capture the unit could make) is listed but the walk does not go on from it, since the board beyond it is one with our unit gone: what we bear on and hold leaves the region, a unit it could take is where it stays, not a door. `region` is `through` true, as plan 79.72 wrote it.
pub fn region_with<G: Game + Placed, J: Judge>(g: &G, s: &G::State, at: Place, steps: u32, judge: &J, through: bool) -> Vec<Place> {
    let Some(kind) = g.kind_at(s, at) else { return vec![] };
    let Some(owner) = g.cells(s).into_iter().find(|c| c.2 == at).map(|c| c.0) else { return vec![] };
    let mut seen: Vec<Place> = vec![at];
    let mut frontier: Vec<Place> = vec![at];
    for _ in 0..steps {
        let mut next: Vec<Place> = vec![];
        for &f in &frontier {
            let b = if f == at { Some(s.clone()) } else { g.relocate(s, at, f) };
            let Some(b) = b else { continue };
            for to in g.reach_from(&b, owner, kind, f) {
                if seen.contains(&to) || lost_at(g, &b, f, to, judge) { continue; }
                seen.push(to);
                if !through && g.cells(&b).iter().any(|c| c.2 == to && c.0 != owner) { continue; }
                next.push(to);
            }
        }
        if next.is_empty() { break; }
        frontier = next;
    }
    seen.retain(|p| *p != at);
    seen.sort_unstable();
    seen
}

/// The number of its own steps for the unit on `at` to reach each place from the sources (see the header).
pub fn step_distance<G: Game + Placed>(g: &G, s: &G::State, at: Place, from_places: &[Place]) -> Vec<Option<u32>> {
    let n = g.place_names().len();
    let mut d: Vec<Option<u32>> = vec![None; n];
    let (Some(kind), Some(owner)) = (g.kind_at(s, at), g.cells(s).into_iter().find(|c| c.2 == at).map(|c| c.0)) else { return d };
    let mut q: VecDeque<Place> = VecDeque::new();
    for &p in from_places { if d[p as usize].is_none() { d[p as usize] = Some(0); q.push_back(p); } }
    while let Some(f) = q.pop_front() {
        let df = d[f as usize].unwrap_or(0);
        // the unit steps from `to` to `f` as well as from `f` to `to` for a unit whose moves are reversible; the places `f` reaches are asked of the game for any place
        for to in g.reach_from(s, owner, kind, f) { if d[to as usize].is_none() { d[to as usize] = Some(df + 1); q.push_back(to); } }
    }
    d
}
