//! PLAN 79.72 PART E, LAYER 4: THE DRIVING GOAL, A FORMULA OVER THE REGION OF THE OTHER SIDE'S LEADER (SYSTEM_SPEC 11 block "Driving a unit is a goal over its region", decided (1) to (3), proposed (a) to (c); ledger rows 75, 74, 70; piece: tactical reasoner). Game-free: no kind, place or side is named; the leader's kind is the caller's.
//!
//! THE WORK. Where no end of their leader is within reach, the leader is DRIVEN to where an end can be had. (1) THE SET of places where an end can be had with the units on the board is FOUND, not written: the end is imagined with the leader supposed on each place (`endpicture::imagine_at`: the picture by rows there, the lacks, their price by arrival
//! from the position as it stands), nearest first by the leader's own steps from where it stands (`region::step_distance`); a place is in the set when arrival closes every lack within `k` own moves. (2) THE DISTANCE of a place to the set is the leader's number of steps to the nearest member (`region::step_distance`, multi-source). (3) THE GOAL is the formula
//! `every q in P: (some k, some p: bear(us, k, p, q)) or (some k: unit(them, k, q))` where P is the places the leader bears on (its steps, the places held by its own side included) that are NOT NEARER to the set than the place it stands on: every such place is borne on by us or held by a unit of its own side; a formula of layer 0 over layer 1's rows, its progress read from its form (`cs_base::logic::progress`).
//! (4) THE LACKS the joint planner plans together are the places of P not borne on and not held (a bear row each, the unit and the source left open); the KEPT rows are the places already borne on. Where every lack together has no plan within the own moves, the lacks are taken one at a time in the order of the places and kept while a joint plan of the lacks so far exists: the plan is for the largest
//! set found so, said (a departure: greedy, not the best subset). (5) THE MIRROR is the formula under `Not`, its means read by plantree's replies from the other side: the rows that hold (a bear row of ours, a unit of its own side on a place) are the rows it makes false, and the leader's own row: the leader steps away.
//!
//! INTERFACE (written before the body).
//!   `end_set(game, board, judge, side, leader, state, k, nodes) -> EndSet`   the places an end can be had at, each with arrival's price in own moves, nearest first; `tried`, `cut` counts.
//!   `driving_goal(game, board, judge, side, leader, state, k, nodes) -> Result<Driving, String>`   the goal at a position where it is our move; the Err says why there is none (the leader stands in the set; the set is empty; the leader cannot reach it; nothing to cover).
//!   `Driving { here, set, dist_here, places, covered, held, formula, flat, lacks, kept, rows }`   see the struct.
//!   `plan_drive(game, board, state, side, &Driving, judge, k, want, nodes) -> DrivePlan`   the joint plan of the lacks (all, or the largest set found one by one), the lacks left out named.
//!   Called by: tactics/src/plantree.rs, tactics/tests/drive_79_72.rs. Nothing in the wake calls it.
use crate::endpicture::{imagine_at, Ask, EndAsk, Limits as EndLimits, Target};
use crate::joint::{joint_plans, JointOut};
use crate::ledger::Judge;
use crate::region::step_distance;
use crate::subgoal::Goal;
use cs_base::logic::{Domain, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::Lit;

/// The places an end can be had at.
#[derive(Debug, Clone, Default)]
pub struct EndSet { pub places: Vec<(Place, u32)>, pub tried: usize, pub cut: usize, pub nodes: u64 }

/// The driving goal at a position (see the header).
#[derive(Debug, Clone)]
pub struct Driving {
    /// where the leader stands
    pub here: Place,
    /// the places an end can be had at, with arrival's price, nearest to `here` first
    pub set: Vec<(Place, u32)>,
    /// the leader's steps from `here` to the set (the nearest member)
    pub dist_here: u32,
    /// the places the goal ranges over: the places the leader bears on that are not nearer to the set
    pub places: Vec<Place>,
    /// the places already borne on by us, and the places held by a unit of its own side
    pub covered: Vec<Place>,
    pub held: Vec<Place>,
    /// the formula with `Every` (progress, printing) and the same members as an `And` of `Or`s of the two rows (the projection of the line, the rows the other side makes false)
    pub formula: Formula,
    pub flat: Formula,
    /// the lacks (a bear row each) and the rows kept
    pub lacks: Vec<Goal>,
    pub kept: Vec<Lit>,
    /// every place the leader bears on, with its distance to the set (None: never), for the print
    pub rows: Vec<(Place, Option<u32>)>,
    /// where the goal holds already at our move (nothing lacks): the end imagined at the nearest place the leader is then driven to, whose lacks the next step is planned for while the goal is kept
    pub ahead: Option<Ahead>,
}

/// The end at a place nearer to the set, planned for while the driving goal holds.
#[derive(Debug, Clone)]
pub struct Ahead { pub at: Place, pub price: u32, pub lacks: Vec<Goal>, pub kept: Vec<Lit> }

fn names<G: Game + Placed>(g: &G) -> (Vec<String>, Vec<String>, Vec<String>) { (g.roles(), g.kind_names(), g.place_names()) }

/// THE SET of places where an end can be had (see the header).
#[allow(clippy::too_many_arguments)]
pub fn end_set<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, k: u32, nodes: u64) -> EndSet {
    let foe = g.other(side);
    let mut out = EndSet::default();
    let Some(here) = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2) else { return out };
    let n = g.place_names().len();
    let all: Vec<Place> = (0..n as Place).collect();
    let dist = step_distance(g, s, here, &[here]);
    let mut order: Vec<Place> = all.into_iter().filter(|p| *p != here).collect();
    order.sort_by_key(|p| (dist[*p as usize].unwrap_or(u32::MAX), *p));
    let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes }, judge, prior: None, xray: true };
    let mut spent = 0u64;
    for q in order {
        if spent >= nodes { out.cut += 1; continue; }
        out.tried += 1;
        let (e, used) = imagine_at(&a, q, nodes - spent);
        spent += used;
        if let Some(e) = e { out.places.push((q, e.price)); }
    }
    out.nodes = spent;
    out
}

/// THE DRIVING GOAL (see the header).
#[allow(clippy::too_many_arguments)]
pub fn driving_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, k: u32, nodes: u64) -> Result<Driving, String> {
    let foe = g.other(side);
    let (roles, kinds, pl) = names(g);
    let here = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let set = end_set(g, board, judge, side, leader, s, k, nodes);
    if set.places.is_empty() { return Err(format!("no place is found where an end can be had within {k} own moves ({} places tried, {} cut by the budget)", set.tried, set.cut)); }
    let srcs: Vec<Place> = set.places.iter().map(|p| p.0).collect();
    let dist = step_distance(g, s, here, &srcs);
    // the leader's own place is never a place its steps reach (a unit does not step onto its own place), so its distance is one more than the nearest place it bears on
    let mut bears: Vec<Place> = g.bearing_from(s, foe, leader, here);
    bears.sort_unstable();
    let Some(dist_here) = bears.iter().filter_map(|p| dist[*p as usize]).min().map(|d| d + 1) else { return Err(format!("the leader cannot get to any of the {} places where an end can be had ({:?})", set.places.len(), set.places.iter().map(|(p, c)| format!("{}:{}", pl[*p as usize], c)).collect::<Vec<_>>())) };
    if srcs.contains(&here) { return Err("the leader stands where an end can be had".into()); }
    let rows: Vec<(Place, Option<u32>)> = bears.iter().map(|&p| (p, dist[p as usize])).collect();
    let places: Vec<Place> = bears.iter().copied().filter(|p| dist[*p as usize].is_none_or(|d| d >= dist_here)).collect();
    if places.is_empty() { return Err("every place the leader bears on is nearer to the set: nothing to cover".into()); }
    let cells = g.cells(s);
    let ours = |p: Place| cells.iter().any(|c| c.0 == side && g.bearing_from(s, c.0, c.1, c.2).contains(&p));
    let held_now = |p: Place| cells.iter().any(|c| c.0 == foe && c.2 == p);
    let (mut covered, mut held, mut lacks_at) = (vec![], vec![], vec![]);
    for &p in &places { if held_now(p) { held.push(p); } else if ours(p) { covered.push(p); } else { lacks_at.push(p); } }
    // the formula: every place of the goal is borne on by us or held by a unit of its own side
    let all_kinds: Domain = Domain::Set(kinds.iter().cloned().collect());
    let all_places: Domain = Domain::Set(pl.iter().cloned().collect());
    let (us, them) = (roles[side].as_str(), roles[foe].as_str());
    let bear_q = |q: &str| Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Some { var: "p".into(), over: all_places.clone(), body: Box::new(Formula::Lit(Lit::pos(BEAR, &[us, "?k", "?p", q]))) }) };
    let held_q = |q: &str| Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Lit(Lit::pos(UNIT, &[them, "?k", q]))) };
    let formula = Formula::Every { var: "q".into(), over: Domain::Set(places.iter().map(|&p| pl[p as usize].clone()).collect()), body: Box::new(Formula::Or(vec![bear_q("?q"), held_q("?q")])) };
    let flat = Formula::And(places.iter().map(|&p| { let q = pl[p as usize].as_str(); Formula::Or(vec![Formula::Lit(Lit::pos(BEAR, &[us, "?k", "?p", q])), Formula::Lit(Lit::pos(UNIT, &[them, "?k", q]))]) }).collect());
    // the lacks and the rows kept (the placeholders of each row are its own)
    let mut kept: Vec<Lit> = vec![];
    let mut lack_rows: Vec<Lit> = vec![];
    let mut i = 0usize;
    for &p in &lacks_at { lack_rows.push(Lit::pos(BEAR, &[us, format!("?kd{i}").as_str(), format!("?pd{i}").as_str(), pl[p as usize].as_str()])); i += 1; }
    for &p in &covered { kept.push(Lit::pos(BEAR, &[us, format!("?kd{i}").as_str(), format!("?pd{i}").as_str(), pl[p as usize].as_str()])); i += 1; }
    let lacks: Vec<Goal> = lack_rows.into_iter().map(|r| Goal::new(side, r).keeping(kept.clone())).collect();
    // the goal holds already: the end at the nearest place the leader must go to (a place nearer to the set), its lacks planned for with the rows kept
    let mut ahead: Option<Ahead> = None;
    if lacks_at.is_empty() {
        let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes }, judge, prior: None, xray: true };
        for &(p, dp) in &rows {
            if !dp.is_some_and(|x| x < dist_here) { continue; }
            let (e, _) = imagine_at(&a, p, nodes);
            let Some(e) = e else { continue };
            if ahead.as_ref().is_some_and(|x| x.price <= e.price) { continue; }
            let lack_rows: Vec<Lit> = e.need.unmet[..e.lack_count].iter().filter(|r| r.relation == BEAR && !r.neg).cloned().collect();
            if lack_rows.is_empty() { continue; }
            let mut kept_all: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
            kept_all.extend(kept.iter().cloned());
            ahead = Some(Ahead { at: p, price: e.price, lacks: lack_rows.into_iter().map(|r| Goal::new(side, r).keeping(kept_all.clone())).collect(), kept: kept_all });
        }
    }
    Ok(Driving { here, set: set.places, dist_here, places, covered, held, formula, flat, lacks, kept, rows, ahead })
}

/// The joint plan of a driving goal and the lacks left out.
#[derive(Debug, Clone)]
pub struct DrivePlan { pub out: JointOut, /** the lacks the plan was made for (the driving goal's, or those of the end ahead) */ pub used: Vec<Goal>, /** the lacks (indices) planned together */ pub planned: Vec<usize>, /** the lacks left out */ pub left_out: Vec<usize>, pub all_together: bool }

/// THE JOINT PLAN of the driving goal (see the header, (4)).
#[allow(clippy::too_many_arguments)]
pub fn plan_drive<G: Game + Placed, J: Judge>(g: &G, board: &Static, s: &G::State, side: Role, d: &Driving, judge: &J, k: u32, want: usize, nodes: u64) -> DrivePlan {
    let all: Vec<usize> = (0..d.lacks.len()).collect();
    if all.is_empty() {
        // the goal holds: the lacks of the end ahead, with every row of the goal kept
        if let Some(a) = &d.ahead {
            let out = joint_plans(g, board, s, side, &a.lacks, &a.kept, &[], judge, k, want, nodes);
            let n = a.lacks.len();
            return DrivePlan { out, used: a.lacks.clone(), planned: (0..n).collect(), left_out: vec![], all_together: true };
        }
        return DrivePlan { out: JointOut::default(), used: vec![], planned: vec![], left_out: vec![], all_together: true };
    }
    let first_out = joint_plans(g, board, s, side, &d.lacks, &d.kept, &[], judge, k, want, nodes);
    if !first_out.plans.is_empty() { return DrivePlan { out: first_out, used: d.lacks.clone(), planned: all, left_out: vec![], all_together: true }; }
    let mut chosen: Vec<usize> = vec![];
    let mut best = JointOut::default();
    for i in 0..d.lacks.len() {
        let mut trial = chosen.clone();
        trial.push(i);
        let lacks: Vec<Goal> = trial.iter().map(|&j| d.lacks[j].clone()).collect();
        let out = joint_plans(g, board, s, side, &lacks, &d.kept, &[], judge, k, want, nodes);
        if !out.plans.is_empty() { chosen = trial; best = out; }
    }
    if chosen.is_empty() { best = first_out; }
    let left_out: Vec<usize> = all.iter().copied().filter(|i| !chosen.contains(i)).collect();
    let used: Vec<Goal> = chosen.iter().map(|&j| d.lacks[j].clone()).collect();
    DrivePlan { out: best, used, planned: chosen, left_out, all_together: false }
}
