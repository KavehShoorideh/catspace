//! PLAN 79.75 STEP 4, LAYER 4: THE DRIVING GOAL AS A FORMULA OVER THE REGION OF THE OTHER SIDE'S LEADER (SYSTEM_SPEC 11 block "Driving a unit is a goal over its region", decided (1) to (3), proposed (a) to (c); table row "The makers of goals"; ledger rows 75, 74, 82; piece: tactical reasoner). Game-free: no kind, place or side is named; the leader's kind is the caller's.
//! A MAKER: it returns a GOAL and what it read, and nothing more. The planner this file once held (a plan of the lacks with its own greedy choice of parts) is REMOVED: the tree plans the formula, its parts had together.
//! THE WORK. Where no end of their leader is within reach, the leader is DRIVEN to where an end can be had. (1) THE SET of places where an end can be had with the units on the board is found, not written (`endpicture::imagine_at`, nearest first by `region::step_distance`). (2) THE DISTANCE of a place to the set is the leader's number of
//! steps to the nearest member. (3) THE REGION of the leader (`region::region`: where its own moves take it and it is not lost, read with the other side to move) with the places it bears on that its own side holds; the goal is the formula `every q in P: (some k, p: bear(us, k, p, q)) or (some k: unit(them, k, q))` where P is the places of the region
//! that are NOT NEARER to the set than the place the leader stands on, a formula of layer 0 over layer 1's rows, its progress read from its form.
//! INTERFACE.
//!   `end_set(game, board, judge, side, leader, state, k, nodes) -> EndSet`   the places an end can be had at, each with arrival's price in own moves, nearest first.
//!   `driving_goal(game, board, judge, side, leader, state, k, nodes) -> Result<Driving, String>`   the goal at a position where it is our move; the Err says why there is none. `Driving { goal, here, set, dist_here, places, covered, held, lacks, ahead, rows }`: `goal` is the formula; where it holds already `ahead` is the end at the nearest place the leader is then driven to, as one goal that
//!       keeps every row of the driving goal.
//!   Called by: tactics/src/plantree.rs (through the caller's maker), tactics/tests/drive_79_75.rs, the print drivers.
use crate::endpicture::{end_goal, imagine_at, Ask, EndAsk, Limits as EndLimits, Target};
use crate::ledger::Judge;
use crate::region::{region, step_distance};
use crate::subgoal::{Goal, Read};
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

/// The driving goal at a position (see the head).
#[derive(Debug, Clone)]
pub struct Driving {
    /// where the leader stands
    pub here: Place,
    /// the places an end can be had at, with arrival's price, nearest to `here` first
    pub set: Vec<(Place, u32)>,
    /// the leader's steps from `here` to the set (the nearest member)
    pub dist_here: u32,
    /// the places the goal ranges over: the leader's region (and the places it bears on that its own side holds) that are not nearer to the set
    pub places: Vec<Place>,
    /// the places already borne on by us, and the places held by a unit of its own side
    pub covered: Vec<Place>,
    pub held: Vec<Place>,
    /// the places of the goal that are neither: what the goal lacks
    pub lacks: Vec<Place>,
    /// THE GOAL: the formula over the region
    pub goal: Goal,
    /// every place the leader bears on, with its distance to the set (None: never), for the print
    pub rows: Vec<(Place, Option<u32>)>,
    /// where the goal holds already at our move: the end imagined at the nearest place the leader is then driven to, kept together with every row of the driving goal
    pub ahead: Option<Ahead>,
    /// the numbers the maker names for a measure: the size of the leader's region, the leader's steps to the set
    pub numbers: Vec<(String, i64)>,
}

/// The end at a place nearer to the set, as one goal that keeps the driving goal's rows.
#[derive(Debug, Clone)]
pub struct Ahead { pub at: Place, pub price: u32, pub goal: Goal }

fn names<G: Game + Placed>(g: &G) -> (Vec<String>, Vec<String>, Vec<String>) { (g.roles(), g.kind_names(), g.place_names()) }

/// THE SET of places where an end can be had (see the head).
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

/// What the driving goal reads at a position, given the set of places an end can be had at (the set is read once, at the root of a drop: `end_set`).
struct DriveRead { here: Place, dist_here: u32, rows: Vec<(Place, Option<u32>)>, region_size: usize, places: Vec<Place>, covered: Vec<Place>, held: Vec<Place>, lacks: Vec<Place> }

/// THE REGION AND THE DISTANCE of the leader at `s` (our move) against the places `srcs`: Err where the leader is not on the board, stands on one of them, or cannot get to any.
fn read_drive<G: Game + Placed, J: Judge>(g: &G, judge: &J, side: Role, leader: Kind, s: &G::State, srcs: &[Place]) -> Result<DriveRead, String> {
    let foe = g.other(side);
    let pl = g.place_names();
    let here = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let dist = step_distance(g, s, here, srcs);
    let mut bears: Vec<Place> = g.bearing_from(s, foe, leader, here);
    bears.sort_unstable();
    let Some(dist_here) = bears.iter().filter_map(|p| dist[*p as usize]).min().map(|d| d + 1) else { return Err(format!("the leader cannot get to any of the {} places where an end can be had ({:?})", srcs.len(), srcs.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>())) };
    if srcs.contains(&here) { return Err("the leader stands where an end can be had".into()); }
    let rows: Vec<(Place, Option<u32>)> = bears.iter().map(|&p| (p, dist[p as usize])).collect();
    // the REGION of the leader, read from the rules with its owner to move (we pass), and the places it bears on that its own side holds
    let cells = g.cells(s);
    let held_now = |p: Place| cells.iter().any(|c| c.0 == foe && c.2 == p);
    let mut reg: Vec<Place> = match g.pass(s) { Some(sf) => region(g, &sf, here, 1, judge), None => vec![] };
    for &p in &bears { if held_now(p) && !reg.contains(&p) { reg.push(p); } }
    reg.sort_unstable();
    let region_size = reg.len();
    let places: Vec<Place> = reg.into_iter().filter(|p| dist[*p as usize].is_none_or(|d| d >= dist_here)).collect();
    let ours = |p: Place| cells.iter().any(|c| c.0 == side && g.bearing_from(s, c.0, c.1, c.2).contains(&p));
    let (mut covered, mut held, mut lacks) = (vec![], vec![], vec![]);
    for &p in &places { if held_now(p) { held.push(p); } else if ours(p) { covered.push(p); } else { lacks.push(p); } }
    Ok(DriveRead { here, dist_here, rows, region_size, places, covered, held, lacks })
}

/// The formula: every place of the region is borne on by us or held by a unit of its own side.
fn drive_formula<G: Game + Placed>(g: &G, side: Role, places: &[Place]) -> Formula {
    let foe = g.other(side);
    let (roles, kinds, pl) = names(g);
    let all_kinds: Domain = Domain::Set(kinds.iter().cloned().collect());
    let all_places: Domain = Domain::Set(pl.iter().cloned().collect());
    let (us, them) = (roles[side].as_str(), roles[foe].as_str());
    let bear_q = Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Some { var: "p".into(), over: all_places.clone(), body: Box::new(Formula::Lit(Lit::pos(BEAR, &[us, "?k", "?p", "?q"]))) }) };
    let held_q = Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Lit(Lit::pos(UNIT, &[them, "?k", "?q"]))) };
    Formula::Every { var: "q".into(), over: Domain::Set(places.iter().map(|&p| pl[p as usize].clone()).collect()), body: Box::new(Formula::Or(vec![bear_q, held_q])) }
}

/// THE DRIVING GOAL (see the head).
#[allow(clippy::too_many_arguments)]
pub fn driving_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, k: u32, nodes: u64) -> Result<Driving, String> {
    let foe = g.other(side);
    let (_roles, _kinds, pl) = names(g);
    let here0 = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let set = end_set(g, board, judge, side, leader, s, k, nodes);
    if set.places.is_empty() { return Err(format!("no place is found where an end can be had within {k} own moves ({} places tried, {} cut by the budget)", set.tried, set.cut)); }
    let srcs: Vec<Place> = set.places.iter().map(|p| p.0).collect();
    let _ = here0;
    let r = read_drive(g, judge, side, leader, s, &srcs)?;
    if r.places.is_empty() { return Err("every place of the leader's region is nearer to the set: nothing to cover".into()); }
    let formula = drive_formula(g, side, &r.places);
    let goal = Goal::says(side, formula.clone());
    let numbers = vec![("region".to_string(), r.region_size as i64), ("dist".to_string(), r.dist_here as i64)];
    let (rows, dist_here, here, places, covered, held, lacks) = (r.rows, r.dist_here, r.here, r.places, r.covered, r.held, r.lacks);
    // the goal holds already: the end at the nearest place the leader must go to (a place nearer to the set), had together with every row of the goal
    let mut ahead: Option<Ahead> = None;
    if lacks.is_empty() {
        let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes }, judge, prior: None, xray: true };
        for &(p, dp) in &rows {
            if !dp.is_some_and(|x| x < dist_here) { continue; }
            let (e, _) = imagine_at(&a, p, nodes);
            let Some(e) = e else { continue };
            if ahead.as_ref().is_some_and(|x| x.price <= e.price) { continue; }
            let eg = end_goal(g, side, leader, &e);
            let says = Formula::And(vec![eg.says, formula.clone()]);
            ahead = Some(Ahead { at: p, price: e.price, goal: Goal::says(side, says) });
        }
    }
    let _ = &pl;
    Ok(Driving { here, set: set.places, dist_here, places, covered, held, lacks, goal, rows, ahead, numbers })
}

/// THE MAKER'S READING OF A POSITION FOR A DROP (PLAN 79.76): the set of places an end can be had at is read ONCE, here, at the root of the drop; the reader then says, for any position of the strategy, the driving goal there (the leader's region changes with its place) and the numbers the maker names, the size of the region and the leader's steps to the set. Where the leader stands on a
/// place of the set the position is the FLOOR (an end can be had there). The maker plans nothing.
#[allow(clippy::too_many_arguments)]
pub fn drop_reader<'a, G: Game + Placed, J: Judge>(g: &'a G, board: &Static, judge: &'a J, side: Role, leader: Kind, root: &G::State, k: u32, nodes: u64, known: Option<Vec<Place>>) -> Box<dyn Fn(&G::State) -> Read + 'a> {
    let srcs: Vec<Place> = match known { Some(v) if !v.is_empty() => v, _ => end_set(g, board, judge, side, leader, root, k, nodes).places.iter().map(|p| p.0).collect() };
    Box::new(move |st: &G::State| {
        let foe = g.other(side);
        let Some(here) = g.cells(st).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2) else { return Read::Unknown };
        if srcs.contains(&here) { return Read::Floor; }
        match read_drive(g, judge, side, leader, st, &srcs) {
            Ok(r) => Read::Goal { goal: Goal::says(side, if r.places.is_empty() { Formula::And(vec![]) } else { drive_formula(g, side, &r.places) }), maker: vec![("region".to_string(), r.region_size as i64), ("dist".to_string(), r.dist_here as i64)] },
            Err(_) => Read::Unknown,
        }
    })
}

// ------------------------------------------------------------------------------------------------------------------------------ the goal at a position (the two makers, in the order the 79.72 walk used them)

/// THE GOAL OF A POSITION for the walk: the end of their leader at the place it stands (the first imagined end there), else the driving goal (where it holds already, the end ahead had together with it), else the end at the nearest place the leader could be driven to. A maker's answer: a `Goal` and a note on what it read, or why there is none.
#[allow(clippy::too_many_arguments)]
pub fn goal_at<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64) -> Result<(Goal, String), String> {
    goal_at_set(g, board, judge, side, leader, s, left, end_nodes).map(|(goal, note, _)| (goal, note))
}

/// `goal_at` and the set of places an end can be had at that the driving goal read (empty where the goal is an end): a drop asked at the same position is given it (`drop_reader`) and does not read it again.
#[allow(clippy::too_many_arguments)]
pub fn goal_at_set<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64) -> Result<(Goal, String, Vec<Place>), String> {
    let foe = g.other(side);
    let at_now = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2);
    let pl = g.place_names();
    let list = crate::endpicture::imagine_end(&EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: left, nodes: end_nodes }, judge, prior: None, xray: true });
    // an end at the place the leader stands is the goal; where there is none, the driving goal is tried
    if let Some(e) = list.ends.iter().find(|e| Some(e.at) == at_now) {
        let note = format!("the end imagined: leader at {}, price {} own moves, {} lacks, {} kept rows", e.at_name, e.price, e.lack_count, e.need.unmet.len() - e.lack_count);
        return Ok((end_goal(g, side, leader, e), note, vec![]));
    }
    match driving_goal(g, board, judge, side, leader, s, left, end_nodes) {
        Ok(d) => {
            let note = format!("DRIVING GOAL (no end of their leader at the place it stands within {left} own moves): the leader stands on {}, {} steps from the nearest of the {} places where an end can be had [{}]; every place [{}] of its region that is not nearer is to be borne on by us or held by its own side ({} borne on now, {} held by its own side, {} lacking)",
                pl[d.here as usize], d.dist_here, d.set.len(), d.set.iter().take(12).map(|(p, c)| format!("{}:{}", pl[*p as usize], c)).collect::<Vec<_>>().join(" "), d.places.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>().join(" "), d.covered.len(), d.held.len(), d.lacks.len());
            let set: Vec<Place> = d.set.iter().map(|p| p.0).collect();
            match &d.ahead { Some(a) if d.lacks.is_empty() => Ok((a.goal.clone(), format!("{note} -- THE GOAL HOLDS AT OUR MOVE: the next goal is the end at {} (arrival's price {} own moves), had together with every row of the goal", pl[a.at as usize], a.price), set)), _ => Ok((d.goal, note, set)) }
        }
        Err(why) => match list.ends.first() {
            Some(e) => Ok((end_goal(g, side, leader, e), format!("the end imagined at {} (the leader does not stand there now; no driving goal: {why})", e.at_name), vec![])),
            None => Err(format!("no end of their leader is imagined within {left} own moves; no driving goal: {why}")),
        },
    }
}
