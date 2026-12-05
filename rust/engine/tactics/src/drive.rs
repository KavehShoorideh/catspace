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
use crate::endpicture::{end_goal, end_goal_rows, imagine_at, picture_at, runs_on, Ask, EndAsk, Limits as EndLimits, Target};
use crate::ledger::Judge;
use crate::region::{region, region_with, step_distance};
use crate::subgoal::{assign_stops, index_of, parse, stops_lazy, Goal, How, Read, Shape};
use cs_base::logic::{Domain, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;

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


// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.77: THE PICTURE AND ITS DISTANCE IN MOVES

/// ONE IMAGINED END of the other side's leader at one place, as `endpicture` makes it (`picture_at`, `end_goal_rows`); nothing new is imagined, it is named so that it can be held. `goal` is the end as a formula (the rows of the picture and the row that the leader stands there), `read` the places its rows name.
#[derive(Debug, Clone)]
pub struct Picture { pub place: Place, pub goal: Goal, pub read: Vec<Place> }

/// THE DISTANCE, in moves of the units, from a position to a picture (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end"): `ours` the own moves our units need to stand as the picture has them, `farthest` the greatest step distance from the picture's place that the driven unit can still stay at, `total` the sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureFar { pub ours: u32, pub farthest: u32, pub total: u32 }

/// PLAN 79.77: the distance and the way: the first step of each unit toward the stop the assignment gave it (a step along a shortest way of `reach_from` repeated, legal now), the moves that bring `ours` down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureWay { pub far: PictureFar, pub steps: Vec<(Place, Place)> }

/// A named fuse: the nodes of the assignment of units to stops visited at most this many times for one picture (the arena's `assign_stops`).
pub const PICTURE_FUSE: u32 = 20_000;

/// THE PICTURES of a position: the picture of the end of the other side's leader at every place it could stand on (the places no unit holds, its own place included), as `endpicture::picture_at` reads them from the position as it stands, in the order of the places. NOT limited by a price: the pictures `end_set` lists are those within the limit's own moves of arrival's roll, and a picture is a far picture when our units are far (the distance in moves is read by `picture_far`, which says None for a picture our units cannot make). The floor (the end had whole within the limit) is `end_set`'s and the tree's.
#[allow(clippy::too_many_arguments)]
pub fn pictures<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State) -> Vec<Picture> {
    let foe = g.other(side);
    let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 0, nodes: 0 }, judge, prior: None, xray: true };
    let n = g.place_names().len();
    let pl = g.place_names();
    let mut out = vec![];
    for q in 0..n as Place {
        let Some(first) = picture_at(&a, q).into_iter().find(|x| x.line.is_none()) else { continue };
        let need = first.need;
        let mut read: Vec<Place> = vec![q];
        for l in &need.unmet { if let Some(cs_rep::lemma::Arg::Const(c)) = l.args.last() { if let Some(i) = pl.iter().position(|x| x == c) { read.push(i as Place); } } }
        read.sort_unstable();
        read.dedup();
        out.push(Picture { place: q, goal: end_goal_rows(g, side, leader, &need, q), read });
    }
    out
}

/// THE DRIVEN UNIT as a position has it: where the other side's leader stands and its region (`region::region` over the whole board, with the leader's owner to move, what we bear on leaves it), the same for every picture of the position.
#[derive(Debug, Clone)]
pub struct Driven<S> { pub here: Place, pub region: Vec<Place>, /** the position with the leader's owner to move (a board with the leader supposed attacked is a position only so) */ pub base: S }

pub fn driven<G: Game + Placed, J: Judge>(g: &G, judge: &J, side: Role, leader: Kind, s: &G::State) -> Option<Driven<G::State>> {
    let foe = g.other(side);
    let here = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2)?;
    let n = g.place_names().len();
    let sf = if g.mover(s) == Some(foe) { s.clone() } else { g.pass(s)? };
    let mut region = region_with(g, &sf, here, n as u32, judge, false);
    region.push(here);
    Some(Driven { here, region, base: sf })
}

/// THE DISTANCE OF A POSITION TO A PICTURE (see `PictureFar`). `s`: the position (either side to move). It plans nothing: it reads.
///   `ours`: the driven unit is supposed on the picture's place (`Placed::relocate`); the rows of the picture about our units that do not hold on that board are the parts to be had; each part's stops are the means' (`subgoal::stops_lazy`, the one generator), the own moves to a stop are the game's `reach_from` repeated from place to place (`region::step_distance`), not cut at the tree's limit; the units are given to the stops by the arena's ONE assignment (`subgoal::assign_stops`: a unit to one stop, a stop holds one unit, a unit that serves several rows from one stop counted once).
///   `farthest`: over the driven unit's region as it stands (`Driven`) and the place it stands on, the greatest `region::step_distance` from the picture's place.
///   None where the picture cannot be put on the board, or some part has no stop for our units (the picture cannot be made by the units we have), or the driven unit cannot reach the picture's place.
#[allow(clippy::too_many_arguments)]
pub fn picture_far<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, picture: &Picture, s: &G::State, driven: &Driven<G::State>) -> Option<PictureFar> { picture_way(g, board, judge, side, leader, picture, s, driven).map(|w| w.far) }

/// `picture_far` with the first steps of the assignment (see `PictureWay`): the same reading, the one body.
#[allow(clippy::too_many_arguments)]
pub fn picture_way<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, picture: &Picture, s: &G::State, driven: &Driven<G::State>) -> Option<PictureWay> {
    let here = driven.here;
    let bs = if here == picture.place { driven.base.clone() } else { g.relocate(&driven.base, here, picture.place)? };
    // OURS: the picture is read AGAIN on the board with the driven unit on its place (a line that runs on through it is read there, each line a reading of its own); each reading's rows, the lacks and the closed places that must stay closed, are the parts: a unit that holds one now may stay (no move), or go and then another must hold it
    let a = EndAsk { game: g, board, state: &bs, asker: side, target: Target { side: g.other(side), kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 0, nodes: 0 }, judge, prior: None, xray: true };
    let mut ours: Option<(u32, Vec<(Place, Place)>)> = None;
    let mut dist_of: std::collections::HashMap<Place, Vec<Option<u32>>> = std::collections::HashMap::new();
    for pn in picture_at(&a, picture.place) {
        let rows = Formula::And(pn.need.unmet.iter().cloned().map(Formula::Lit).collect());
        let parsed = parse(g, &rows);
        let mut lists: Vec<Vec<(Place, Place, u32)>> = vec![];
        for part in parsed.parts.iter() {
            let mine = match &part.shape { Some(Shape::Bear { owner, .. }) => *owner == side, _ => false };
            if !mine { continue; }
            // the row of a run-on reading is borne on along its line only by a unit that runs on through the target from where it stands
            let along = |kind: Kind, stop: Place| -> bool { match (pn.line, part.row.args.get(1)) { (Some(line), Some(cs_rep::lemma::Arg::Var(v))) if v == "xk" => runs_on(g, board, picture.place, line, kind, stop), _ => true } };
            let mut list: Vec<(Place, Place, u32)> = vec![];
            // the units that bear on the row now stay for nothing
            if let Some(Shape::Bear { target, .. }) = &part.shape { for (o, k, p0) in g.cells(&bs) { if o == side && Some(p0) != part.except && g.bearing_from(&bs, o, k, p0).contains(target) && along(k, p0) { list.push((p0, p0, 0)); } } }
            for m in stops_lazy(g, &bs, side, part) {
                if m.stop == picture.place || !along(m.kind, m.stop) { continue; }
                let cost = match m.how {
                    How::Stay { .. } => 1,
                    How::Step | How::Far { .. } => { let d = dist_of.entry(m.from).or_insert_with(|| step_distance(g, &bs, m.from, &[m.from])); match (d[m.stop as usize], m.how) { (Some(x), _) => x, (None, How::Step) => 1, (None, _) => continue } }
                };
                list.push((m.from, m.stop, cost));
            }
            lists.push(list);
        }
        let got = if lists.is_empty() { Some((0, vec![])) } else { assign_stops(&lists, PICTURE_FUSE).0 };
        ours = match (ours, got) { (Some(x), Some(y)) => Some(if y.0 < x.0 { y } else { x }), (x, None) => x, (None, y) => y };
    }
    let (ours, pairs) = ours?;
    // the first step of each unit toward its stop: a neighbour one step nearer the stop, legal now
    let mut steps: Vec<(Place, Place)> = vec![];
    for (from, stop) in pairs {
        if from == stop { continue; }
        let (Some(kind), Some(d)) = (g.kind_at(&bs, from), dist_of.get(&from).and_then(|v| v[stop as usize])) else { continue };
        let to_stop = step_distance(g, &bs, from, &[stop]);
        for n in g.reach_from(&bs, side, kind, from) { if to_stop[n as usize] == Some(d.saturating_sub(1)) && g.find_step(s, from, n).is_some() && !steps.contains(&(from, n)) { steps.push((from, n)); } }
    }
    // FARTHEST: the greatest steps from the picture's place over the places the driven unit can still stay at
    let dist = step_distance(g, s, here, &[picture.place]);
    // the place the unit stands on is its own: the breadth first search does not step onto it, so its distance is one more than its nearest neighbour's (as `read_drive` reads it)
    let dist_here = if here == picture.place { 0 } else { g.bearing_from(s, g.other(side), leader, here).iter().filter_map(|p| dist[*p as usize]).min()? + 1 };
    let farthest = driven.region.iter().filter(|p| **p != here).filter_map(|p| dist[*p as usize]).chain(std::iter::once(dist_here)).max()?;
    Some(PictureWay { far: PictureFar { ours, farthest, total: ours + farthest }, steps })
}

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
        if let Some(e) = e { out.places.push((q, e.price)) }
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

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.77: THE HELD PICTURE

/// THE PICTURE HELD FOR A LINE (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end", (c)): its place is kept in the WORKING MEMORY under the root's key (`held_key`), beside the target and the best total reached (`best_key`), both undone by `back`; this struct is what one reading of a position says of it.
#[derive(Debug, Clone)]
pub struct Held {
    pub picture: Picture,
    pub far: PictureFar,
    /// every picture of the position that has a distance, nearest first (total, then ours, then the place)
    pub all: Vec<(Place, PictureFar)>,
    /// the pictures changed at this reading, each with its cause (empty: the picture was kept)
    pub changes: Vec<String>,
    /// the best total reached on the line (the carried target of the picture), after this reading
    pub best: u32,
    /// the places of the position's pictures, for the floor
    pub places: Vec<Place>,
}

pub fn held_key(key: &str) -> String { format!("{key}#held") }
pub fn best_key(key: &str) -> String { format!("{key}#best") }

/// HOLD A PICTURE at a position of ours (see `Held`). `key`: the name of the root the line serves. Rules: the first reading takes the NEAREST picture (least `total`, then `ours`) and its total is the best reached; later the held one is KEPT while the line goes on, and CHANGED in two cases only: another picture's total now is below the best total reached on the line, or the drop for the held picture was SILENT (`silent`: the cause and the places of the pictures already tried at this position) or the held picture can no longer be had; then the nearest now is taken (where the drop was silent, the nearest not yet tried at this position) and its total is the best and the target of the drop. Err where no picture has a distance. The memory is changed (`set_target`) at its node.
#[allow(clippy::too_many_arguments)]
pub fn hold_picture<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, key: &str, mem: &mut WorkingMemory, silent: Option<(&str, &[Place])>) -> Result<Held, String> {
    let pics = pictures(g, board, judge, side, leader, s);
    let drv = driven(g, judge, side, leader, s).ok_or("their leader is not on the board")?;
    let pl = g.place_names();
    let mut all: Vec<(Place, PictureFar)> = pics.iter().filter_map(|p| picture_far(g, board, judge, side, leader, p, s, &drv).map(|f| (p.place, f))).collect();
    all.sort_by_key(|(p, f)| (f.total, f.ours, *p));
    if all.is_empty() { return Err(format!("no picture has a distance: of {} pictures read, none can be made by the units we have", pics.len())); }
    let held_before: Option<Place> = mem.target_of(&held_key(key)).and_then(|v| v.first().copied()).map(|x| x as Place);
    let best_before: Option<u32> = mem.target_of(&best_key(key)).and_then(|v| v.first().copied()).map(|x| x as u32);
    let describe = |p: Place, f: &PictureFar| format!("{} (ours {}, farthest {}, total {})", pl[p as usize], f.ours, f.farthest, f.total);
    let mut changes: Vec<String> = vec![];
    let nearest = all[0];
    let tried: &[Place] = silent.map(|x| x.1).unwrap_or(&[]);
    let nearest_other = |not: Place| all.iter().find(|x| x.0 != not && !tried.contains(&x.0)).copied();
    let chosen: (Place, PictureFar) = match held_before {
        None => { changes.push(format!("FIRST PICTURE: the nearest of {} that have a distance, {}", all.len(), describe(nearest.0, &nearest.1))); nearest }
        Some(h) => match all.iter().find(|x| x.0 == h).copied() {
            None => { changes.push(format!("PICTURE CHANGED: the held picture at {} can no longer be made by the units we have; the nearest now is {}", pl[h as usize], describe(nearest.0, &nearest.1))); nearest }
            Some(held_now) => {
                if let Some((why, _)) = silent {
                    match nearest_other(h) {
                        Some(o) => { changes.push(format!("PICTURE CHANGED: the drop for the picture at {} was silent ({why}); the nearest not yet tried at this position is {}", pl[h as usize], describe(o.0, &o.1))); o }
                        None => held_now,
                    }
                } else if let Some(b) = best_before.filter(|b| nearest.0 != h && nearest.1.total < *b) {
                    changes.push(format!("PICTURE CHANGED: the total of the picture at {} is {}, below the best total reached on the line, {}; it is held ({} was held, total {} now)", pl[nearest.0 as usize], nearest.1.total, b, pl[h as usize], held_now.1.total));
                    nearest
                } else { held_now }
            }
        },
    };
    let best = match (held_before.is_some() && changes.is_empty(), best_before) { (true, Some(b)) => b.min(chosen.1.total), _ => chosen.1.total };
    mem.set_target(&held_key(key), vec![chosen.0 as i64]);
    mem.set_target(&best_key(key), vec![best as i64]);
    // a change of picture (not the first) resets the target of the drop to its total (the measure is `(lex total ours)`: a tuple of one number below which the total is to fall)
    if !changes.is_empty() && held_before.is_some() { mem.set_target(key, vec![chosen.1.total as i64]); }
    let picture = pics.into_iter().find(|p| p.place == chosen.0).ok_or("the held picture is not read")?;
    let places: Vec<Place> = all.iter().map(|x| x.0).collect();
    Ok(Held { picture, far: chosen.1, all, changes, best, places })
}

/// The numbers the maker names for the drop at a position: the driving goal's own (`region`, `dist`, read toward the held picture's place) and the picture's (`ours`, `farthest`, `total`); None where the picture has no distance there.
fn picture_numbers<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, held: &Picture, st: &G::State) -> Option<(PictureWay, Option<DriveRead>)> {
    let drv = driven(g, judge, side, leader, st)?;
    let w = picture_way(g, board, judge, side, leader, held, st, &drv)?;
    Some((w, read_drive(g, judge, side, leader, st, &[held.place]).ok()))
}

/// THE MAKER'S READING OF A POSITION FOR A DROP (PLAN 79.77, replaces 79.76's): toward the HELD picture, at any position of the strategy: the driving goal (the means: the places of the leader's region not nearer to the picture's place are to be borne on or held by its own side) and the numbers named (`ours`, `farthest`, `total`, the distance from the picture; `region`, `dist` of the goal); where the leader stands on a picture's place whose `ours` is within the limit, the end there is given too: the drop asks the tree for it and the position is the FLOOR if the tree has the end whole within the limit. The maker plans nothing.
#[allow(clippy::too_many_arguments)]
pub fn drop_reader<'a, G: Game + Placed, J: Judge>(g: &'a G, board: &'a Static, judge: &'a J, side: Role, leader: Kind, held: &Held, k: u32, nodes: u64) -> Box<dyn Fn(&G::State) -> Read + 'a> {
    let picture = held.picture.clone();
    Box::new(move |st: &G::State| {
        let foe = g.other(side);
        let Some(here) = g.cells(st).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2) else { return Read::Unknown };
        let Some((way, drive)) = picture_numbers(g, board, judge, side, leader, &picture, st) else { return Read::Unknown };
        let f = way.far;
        let mut maker = vec![("ours".to_string(), f.ours as i64), ("farthest".to_string(), f.farthest as i64), ("total".to_string(), f.total as i64)];
        let goal = match &drive { Some(r) => { maker.push(("region".to_string(), r.region_size as i64)); maker.push(("dist".to_string(), r.dist_here as i64)); Goal::says(side, if r.places.is_empty() { Formula::And(vec![]) } else { drive_formula(g, side, &r.places) }) } None => Goal::says(side, Formula::And(vec![])) };
        // the end the leader stands in, had whole: asked of the tree by the drop where the picture at the leader's place needs no more own moves than the limit allows
        let end = {
            let at_here = if here == picture.place { Some(f) } else { driven(g, judge, side, leader, st).and_then(|d| picture_far(g, board, judge, side, leader, &Picture { place: here, goal: picture.goal.clone(), read: vec![] }, st, &d)) };
            if at_here.is_some_and(|x| x.ours <= k) {
                let a = EndAsk { game: g, board, state: st, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes }, judge, prior: None, xray: true };
                imagine_at(&a, here, nodes).0.map(|e| end_goal(g, side, leader, &e))
            } else { None }
        };
        Read::Goal { goal, maker, end, steps: way.steps }
    })
}

/// THE GOAL OF A POSITION toward the held picture (the maker the walk is given): the end of their leader at the place it stands (the first imagined end there) where one is within the limit, else the driving goal toward the held picture's place (where it holds already, the held picture's end had together with it). A maker's answer: a `Goal` and a note on what it read, or why there is none.
#[allow(clippy::too_many_arguments)]
pub fn held_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64, held: &Held) -> Result<(Goal, String), String> {
    let foe = g.other(side);
    let pl = g.place_names();
    let here = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: left, nodes: end_nodes }, judge, prior: None, xray: true };
    if let (Some(e), _) = imagine_at(&a, here, end_nodes) {
        return Ok((end_goal(g, side, leader, &e), format!("the end imagined: leader at {}, price {} own moves, {} lacks, {} kept rows", e.at_name, e.price, e.lack_count, e.need.unmet.len() - e.lack_count)));
    }
    // the leader stands on the held picture's place and no end is within the limit: nothing is to be driven, the goal is the picture's end itself (its rows, the units of ours to stand as it has them); the drop brings it nearer
    if here == held.picture.place { return Ok((held.picture.goal.clone(), format!("the leader stands on the held picture's place {} and no end is within {left} own moves: the goal is the picture's end, its rows to be made by our units", pl[here as usize]))); }
    let r = read_drive(g, judge, side, leader, s, &[held.picture.place])?;
    let note = format!("DRIVING GOAL toward the held picture at {}: the leader stands on {}, {} steps from it; every place [{}] of its region that is not nearer is to be borne on by us or held by its own side ({} borne on now, {} held by its own side, {} lacking)",
        pl[held.picture.place as usize], pl[r.here as usize], r.dist_here, r.places.iter().map(|p| pl[*p as usize].as_str()).collect::<Vec<_>>().join(" "), r.covered.len(), r.held.len(), r.lacks.len());
    // every place of the leader's region is nearer to the held picture than where it stands: nothing is to be driven, the goal is the picture's end (its rows to be made by our units)
    if r.places.is_empty() { return Ok((held.picture.goal.clone(), format!("every place of the leader's region is nearer to the held picture at {}: nothing to cover, the goal is the picture's end, its rows to be made by our units", pl[held.picture.place as usize]))); }
    let formula = drive_formula(g, side, &r.places);
    if r.lacks.is_empty() { return Ok((Goal::says(side, Formula::And(vec![held.picture.goal.says.clone(), formula])), format!("{note} -- THE GOAL HOLDS AT OUR MOVE: the next goal is the held picture's end, had together with every row of the goal"))); }
    Ok((Goal::says(side, formula), note))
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
