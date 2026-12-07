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
//!   PLAN 79.92 (SYSTEM_SPEC 11 "What is known from having read a position is held in the working memory" (a); ledger row 93): every function that imagines (`pictures`, `picture_way`, `picture_far`, `end_set`, `driving_goal`, `held_goal`, `goal_at`, `goal_at_set`, `picture_asks`, the readers of `picture_reader`, the walk's `Make`) takes the working memory first and asks `subgoal::kept` (`imagined`, `pictures_at`); none calls `endpicture` itself.
use crate::endpicture::{end_goal, end_goal_rows, runs_on, Ask, EndAsk, Limits as EndLimits, Target};
use crate::subgoal::kept::{imagined, pictures_at, Imagining};
use crate::ledger::Judge;
use crate::region::{region, region_with, step_distance};
use crate::limits::PICTURE_ASSIGN_FUSE;
use crate::roots::Cx;
use crate::subgoal::shell::{KindCard, KindStanding, At, Making, Near, Proposal, Proposer, TooFar, END_INSTANCES_DEBT, SAME_BUT_NEARER_DEBT};
use crate::subgoal::{assign_stops, index_of, parse, stops_lazy, Goal, How, NodeReader, Numbers, PictureAsk, Read, Shape};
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

/// THE PICTURES of a position: the picture of the end of the other side's leader at every place it could stand on (the places no unit holds, its own place included), as `endpicture::picture_at` reads them from the position as it stands, in the order of the places. NOT limited by a price: the pictures `end_set` lists are those within the limit's own moves of arrival's roll, and a picture is a far picture when our units are far (the distance in moves is read by `picture_far`, which says None for a picture our units cannot make). The floor (the end had whole within the limit) is `end_set`'s and the tree's.
#[allow(clippy::too_many_arguments)]
pub fn pictures<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State) -> Vec<Picture> {
    let foe = g.other(side);
    let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 0, nodes: 0 }, judge, prior: None, xray: true };
    let n = g.place_names().len();
    let pl = g.place_names();
    let mut out = vec![];
    for q in 0..n as Place {
        let Some(first) = pictures_at(&mut *mem, &a, q).into_iter().find(|x| x.line.is_none()) else { continue };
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
pub fn picture_far<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, picture: &Picture, s: &G::State, driven: &Driven<G::State>) -> Option<PictureFar> { picture_way(mem, g, board, judge, side, leader, picture, s, driven).map(|w| w.far) }

/// `picture_far` with the first steps of the assignment (see `PictureWay`): the same reading, the one body.
#[allow(clippy::too_many_arguments)]
pub fn picture_way<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, picture: &Picture, s: &G::State, driven: &Driven<G::State>) -> Option<PictureWay> {
    let here = driven.here;
    let bs = if here == picture.place { driven.base.clone() } else { g.relocate(&driven.base, here, picture.place)? };
    // OURS: the picture is read AGAIN on the board with the driven unit on its place (a line that runs on through it is read there, each line a reading of its own); each reading's rows, the lacks and the closed places that must stay closed, are the parts: a unit that holds one now may stay (no move), or go and then another must hold it
    let a = EndAsk { game: g, board, state: &bs, asker: side, target: Target { side: g.other(side), kind: leader, ask: Ask::Ended }, limits: EndLimits { k: 0, nodes: 0 }, judge, prior: None, xray: true };
    let mut ours: Option<(u32, Vec<(Place, Place)>)> = None;
    let mut dist_of: std::collections::HashMap<Place, Vec<Option<u32>>> = std::collections::HashMap::new();
    // PLAN 79.83: the units that stay on a row whose line something shuts (`How::Stay`), with the place of the shutter: the first steps for them are the steps that remove it
    let mut shut: std::collections::HashMap<(Place, Place), Place> = std::collections::HashMap::new();
    // PLAN 79.83: the other ways a row that nothing holds now is made in one move (the assignment below chooses ONE unit for it; another unit's step onto a stop of the same row is as near)
    let mut alts: Vec<(Place, Place)> = vec![];
    // PLAN 79.88: our units on the board `bs` with the places each bears on, read once (the same for every part of every reading below)
    let own_bears: std::cell::OnceCell<Vec<(Kind, Place, Vec<Place>)>> = std::cell::OnceCell::new();
    let own_bears = || own_bears.get_or_init(|| g.cells(&bs).into_iter().filter(|c| c.0 == side).map(|(o, k, p0)| (k, p0, g.bearing_from(&bs, o, k, p0))).collect::<Vec<_>>());
    for pn in pictures_at(&mut *mem, &a, picture.place) {
        let rows = Formula::And(pn.need.unmet.iter().cloned().map(Formula::Lit).collect());
        let parsed = parse(g, &rows);
        let mut lists: Vec<Vec<(Place, Place, u32)>> = vec![];
        for part in parsed.parts.iter() {
            let mine = match &part.shape { Some(Shape::Bear { owner, .. }) => *owner == side, _ => false };
            if !mine { continue; }
            // the row of a run-on reading is borne on along its line only by a unit that runs on through the target from where it stands
            let along = |kind: Kind, stop: Place| -> bool { match (pn.line, part.row.args.get(1)) { (Some(line), Some(cs_rep::lemma::Arg::Var(v))) if v == "xk" => runs_on(g, board, picture.place, line, pn.low.unwrap_or(true), kind, stop), _ => true } };
            let mut list: Vec<(Place, Place, u32)> = vec![];
            // the units that bear on the row now stay for nothing
            if let Some(Shape::Bear { target, .. }) = &part.shape { for (k, p0, bears) in own_bears().iter() { if Some(*p0) != part.except && bears.contains(target) && along(*k, *p0) { list.push((*p0, *p0, 0)); } } }
            for m in stops_lazy(g, &bs, side, part) {
                if m.stop == picture.place || !along(m.kind, m.stop) { continue; }
                let cost = match m.how {
                    How::Stay { shut_by } => { shut.insert((m.from, m.stop), shut_by); 1 }
                    How::Step | How::Far { .. } => { let d = dist_of.entry(m.from).or_insert_with(|| step_distance(g, &bs, m.from, &[m.from])); match (d[m.stop as usize], m.how) { (Some(x), _) => x, (None, How::Step) if g.find_step(&bs, m.from, m.stop).is_some() => 1, (None, _) => continue } }
                };
                list.push((m.from, m.stop, cost));
            }
            if !list.iter().any(|e| e.2 == 0) { for e in &list { if e.2 == 1 && e.0 != e.1 && g.find_step(s, e.0, e.1).is_some() && !alts.contains(&(e.0, e.1)) { alts.push((e.0, e.1)); } } }
            lists.push(list);
        }
        let got = if lists.is_empty() { Some((0, vec![])) } else { assign_stops(&lists, PICTURE_ASSIGN_FUSE).0 };
        ours = match (ours, got) { (Some(x), Some(y)) => Some(if y.0 < x.0 { y } else { x }), (x, None) => x, (None, y) => y };
    }
    let (ours, pairs) = ours?;
    // the first step of each unit toward its stop: a neighbour one step nearer the stop, legal now
    let mut steps: Vec<(Place, Place)> = vec![];
    for &(from, stop) in &pairs {
        // PLAN 79.83: a unit that stays while the unit that shuts its line is removed: the first steps are the means of the goal that the shutter's place is empty (`stops_lazy` of that row, the one generator: our units that take it, or the shutter itself where it is ours and steps away)
        if from == stop {
            if let Some(&b) = shut.get(&(from, stop)) {
                let gone = Formula::Lit(Lit::pos(UNIT, &["?o", "?k", g.place_names()[b as usize].as_str()]).negated());
                for part in parse(g, &gone).parts.iter() {
                    for m in stops_lazy(g, &bs, side, part) { if matches!(m.how, How::Step) && g.find_step(s, m.from, m.stop).is_some() && !steps.contains(&(m.from, m.stop)) { steps.push((m.from, m.stop)); } }
                }
            }
        }
    }
    for (from, stop) in pairs {
        if from == stop { continue; }
        // PLAN 79.83: a stop the step distance does not reach but a unit's own step is (the cost above reads it as one move: `(None, How::Step) => 1`) is one move away here as well: its first step is the step onto it
        let Some(kind) = g.kind_at(&bs, from) else { continue };
        let d = dist_of.get(&from).and_then(|v| v[stop as usize]).unwrap_or(1);
        // one move from its stop: the first step is the step onto it, a stop the unit takes included (the breadth first search below does not step onto an occupied place)
        if d <= 1 { if g.find_step(s, from, stop).is_some() && !steps.contains(&(from, stop)) { steps.push((from, stop)); } continue; }
        let to_stop = step_distance(g, &bs, from, &[stop]);
        for n in g.reach_from(&bs, side, kind, from) { if to_stop[n as usize] == Some(d.saturating_sub(1)) && g.find_step(s, from, n).is_some() && !steps.contains(&(from, n)) { steps.push((from, n)); } }
    }
    for a in alts { if !steps.contains(&a) { steps.push(a); } }
    // FARTHEST: the greatest steps from the picture's place over the places the driven unit can still stay at
    let dist = step_distance(g, s, here, &[picture.place]);
    // the place the unit stands on is its own: the breadth first search does not step onto it, so its distance is one more than its nearest neighbour's (as `read_drive` reads it)
    let dist_here = if here == picture.place { 0 } else { g.bearing_from(s, g.other(side), leader, here).iter().filter_map(|p| dist[*p as usize]).min()? + 1 };
    let farthest = driven.region.iter().filter(|p| **p != here).filter_map(|p| dist[*p as usize]).chain(std::iter::once(dist_here)).max()?;
    Some(PictureWay { far: PictureFar { ours, farthest, total: ours + farthest }, steps })
}

fn names<G: Game + Placed>(g: &G) -> (Vec<String>, Vec<String>, std::borrow::Cow<'_, [String]>) { (g.roles(), g.kind_names(), g.place_names()) }

/// THE SET of places where an end can be had (see the head).
#[allow(clippy::too_many_arguments)]
pub fn end_set<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, k: u32, nodes: u64) -> EndSet {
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
        let got = imagined(&mut *mem, &a, Imagining::At(q, nodes - spent));
        spent += got.nodes;
        if let Some(e) = got.ends.first() { out.places.push((q, e.price)) }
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
    // PLAN 79.88: the places each of our units bears on, read once (at the first place asked), not at every place
    let our_bears: std::cell::OnceCell<Vec<Vec<Place>>> = std::cell::OnceCell::new();
    let ours = |p: Place| our_bears.get_or_init(|| cells.iter().filter(|c| c.0 == side).map(|c| g.bearing_from(s, c.0, c.1, c.2)).collect()).iter().any(|b| b.contains(&p));
    let (mut covered, mut held, mut lacks) = (vec![], vec![], vec![]);
    for &p in &places { if held_now(p) { held.push(p); } else if ours(p) { covered.push(p); } else { lacks.push(p); } }
    Ok(DriveRead { here, dist_here, rows, region_size, places, covered, held, lacks })
}

/// The formula: every place of the region is borne on by us or held by a unit of its own side.
fn drive_formula<G: Game + Placed>(g: &G, side: Role, places: &[Place]) -> Formula {
    let foe = g.other(side);
    let (roles, kinds, pl) = names(g);
    let all_kinds: Domain = Domain::Set(kinds.iter().map(|k| cs_base::logic::Sym::of(k)).collect());
    let all_places: Domain = Domain::Set(pl.iter().map(|k| cs_base::logic::Sym::of(k)).collect());
    let (us, them) = (roles[side].as_str(), roles[foe].as_str());
    let bear_q = Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Some { var: "p".into(), over: all_places.clone(), body: Box::new(Formula::Lit(Lit::pos(BEAR, &[us, "?k", "?p", "?q"]))) }) };
    let held_q = Formula::Some { var: "k".into(), over: all_kinds.clone(), body: Box::new(Formula::Lit(Lit::pos(UNIT, &[them, "?k", "?q"]))) };
    Formula::Every { var: "q".into(), over: Domain::Set(places.iter().map(|&p| cs_base::logic::Sym::of(&pl[p as usize])).collect()), body: Box::new(Formula::Or(vec![bear_q, held_q])) }
}

/// THE DRIVING GOAL (see the head).
#[allow(clippy::too_many_arguments)]
pub fn driving_goal<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, k: u32, nodes: u64) -> Result<Driving, String> {
    let foe = g.other(side);
    let (_roles, _kinds, pl) = names(g);
    let here0 = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let set = end_set(&mut *mem, g, board, judge, side, leader, s, k, nodes);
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
            let got = imagined(&mut *mem, &a, Imagining::At(p, nodes));
            let Some(e) = got.ends.into_iter().next() else { continue };
            if ahead.as_ref().is_some_and(|x| x.price <= e.price) { continue; }
            let eg = end_goal(g, side, leader, &e);
            let says = Formula::And(vec![eg.says, formula.clone()]);
            ahead = Some(Ahead { at: p, price: e.price, goal: Goal::says(side, says) });
        }
    }
    let _ = &pl;
    Ok(Driving { here, set: set.places, dist_here, places, covered, held, lacks, goal, rows, ahead, numbers })
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.78: THE PICTURES OF A POSITION AS ASKS, AND THE PICTURE HELD

/// THE PICTURE HELD FOR A LINE (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end", (c); 79.78: it is the picture of the step last played): its place is kept in the WORKING MEMORY under the root's key (`held_key`), beside the best total reached (`best_key`), both undone by `back`; this struct is what one reading of a position says of it. It names the goal the walk makes at the root (`held_goal`); every picture that has a distance is a goal of the one heap besides it, and the heap's key, not a rule here, says which is opened first.
#[derive(Debug, Clone)]
pub struct Held {
    pub picture: Picture,
    pub far: PictureFar,
    /// every picture of the position that has a distance, nearest first (total, then ours, then the place)
    pub all: Vec<(Place, PictureFar)>,
    /// why the held picture is this one (empty: it was kept)
    pub changes: Vec<String>,
    /// the best total reached on the line (the carried target of the picture), after this reading
    pub best: u32,
    /// the places of the position's pictures
    pub places: Vec<Place>,
}

pub fn held_key(key: &str) -> String { format!("{key}#held") }
pub fn best_key(key: &str) -> String { format!("{key}#best") }

/// The numbers the maker names for the drop at a position: the driving goal's own (`region`, `dist`, read toward the picture's place) and the picture's (`ours`, `farthest`, `total`); None where the picture has no distance there.
fn picture_numbers<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, held: &Picture, st: &G::State) -> Option<(PictureWay, Option<DriveRead>)> {
    let drv = driven(g, judge, side, leader, st)?;
    let w = picture_way(mem, g, board, judge, side, leader, held, st, &drv)?;
    Some((w, read_drive(g, judge, side, leader, st, &[held.place]).ok()))
}

/// THE MAKER'S READING OF A POSITION toward ONE picture, at any position of a stretch (PLAN 79.78; 79.77's `drop_reader`, now one for every picture): the driving goal (the means: the places of the leader's region not nearer to the picture's place are to be borne on or held by its own side), the numbers named (`ours`, `farthest`, `total`, the distance from the picture; `region`, `dist` of the goal) and the first steps of the units toward the stops of the picture's assignment. `Read::Floor` where the total is nought (the units stand as the picture has them and the leader stands on its place). The maker plans nothing.
pub fn picture_reader<'a, G: Game + Placed, J: Judge>(g: &'a G, board: &'a Static, judge: &'a J, side: Role, leader: Kind, picture: Picture) -> NodeReader<'a, G::State> {
    Box::new(move |mem: &mut WorkingMemory, st: &G::State| {
        let Some((way, drive)) = picture_numbers(mem, g, board, judge, side, leader, &picture, st) else { return Read::Unknown };
        let f = way.far;
        if f.total == 0 { return Read::Floor; }
        let mut maker = vec![("ours".to_string(), f.ours as i64), ("farthest".to_string(), f.farthest as i64), ("total".to_string(), f.total as i64)];
        let goal = match &drive { Some(r) => { maker.push(("region".to_string(), r.region_size as i64)); maker.push(("dist".to_string(), r.dist_here as i64)); Goal::says(side, if r.places.is_empty() { Formula::And(vec![]) } else { drive_formula(g, side, &r.places) }) } None => Goal::says(side, Formula::And(vec![])) };
        Read::Goal { goal, maker, steps: way.steps }
    })
}

/// EVERY PICTURE OF A POSITION THAT HAS A DISTANCE, as an ask of the one heap (`subgoal::Stretching::pictures`): the picture as a goal (its end rows), its numbers read at this position and its reader. The pictures themselves are returned beside, in the same order (the held picture is chosen among them).
pub fn picture_asks<'a, G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &'a G, board: &'a Static, judge: &'a J, side: Role, leader: Kind, s: &G::State) -> (Vec<Picture>, Vec<PictureAsk<'a, G::State>>) {
    let pl = g.place_names();
    let (mut pics, mut asks) = (vec![], vec![]);
    for p in pictures(&mut *mem, g, board, judge, side, leader, s) {
        let reader = picture_reader(g, board, judge, side, leader, p.clone());
        let (maker, goal) = match reader(&mut *mem, s) {
            Read::Goal { goal, maker, .. } => (maker, goal),
            Read::Floor => (vec![("ours".to_string(), 0), ("farthest".to_string(), 0), ("total".to_string(), 0)], Goal::says(side, Formula::And(vec![]))),
            Read::Unknown => continue,
        };
        let idx = index_of(g, board, s, &goal.says);
        let (unmet, parts) = cs_rep::working::parts_count(&goal.says, &idx);
        asks.push(PictureAsk { name: pl[p.place as usize].clone(), place: p.place, goal: p.goal.clone(), numbers: Numbers { unmet, parts, own_needed: None, maker }, reader });
        pics.push(p);
    }
    (pics, asks)
}

/// HOLD A PICTURE at a position of ours (see `Held`), among the asks `picture_asks` gave. `key`: the name of the root the line serves. The picture held is the picture of the step last played (`held_after`), kept while it still has a distance; where there is none (the first position, or it can no longer be made) the nearest is taken: least `total`, then `ours`, then the place. The picture a stretch is settled for is the heap's to say and is given back in `Found::picture`; the driver prints whether it is the one held and why it changed (another picture's total below the best reached, or the held one's stretch not the one settled first). Err where no picture has a distance. The memory is changed (`set_target`) at its node.
pub fn hold_picture<S>(pics: &[Picture], asks: &[PictureAsk<'_, S>], key: &str, mem: &mut WorkingMemory) -> Result<Held, String> {
    let mut all: Vec<(Place, PictureFar)> = asks.iter().map(|a| (a.place, PictureFar { ours: a.numbers.get("ours").unwrap_or(0) as u32, farthest: a.numbers.get("farthest").unwrap_or(0) as u32, total: a.numbers.get("total").unwrap_or(0) as u32 })).collect();
    all.sort_by_key(|(p, f)| (f.total, f.ours, *p));
    if all.is_empty() { return Err(format!("no picture has a distance: of {} pictures read, none can be made by the units we have", pics.len())); }
    let held_before: Option<Place> = mem.target_of(&held_key(key)).and_then(|v| v.first().copied()).map(|x| x as Place);
    let best_before: Option<u32> = mem.target_of(&best_key(key)).and_then(|v| v.first().copied()).map(|x| x as u32);
    let nearest = all[0];
    let mut changes: Vec<String> = vec![];
    let chosen = match held_before.and_then(|h| all.iter().find(|x| x.0 == h).copied()) {
        Some(h) => h,
        None => { changes.push(match held_before { None => format!("FIRST PICTURE: the nearest of {} that have a distance (total {}, ours {})", all.len(), nearest.1.total, nearest.1.ours), Some(_) => "the held picture can no longer be made by the units we have; the nearest now is held".to_string() }); nearest }
    };
    let best = match (held_before.is_some() && changes.is_empty(), best_before) { (true, Some(b)) => b.min(chosen.1.total), _ => chosen.1.total };
    mem.set_target(&held_key(key), vec![chosen.0 as i64]);
    mem.set_target(&best_key(key), vec![best as i64]);
    let picture = pics.iter().find(|p| p.place == chosen.0).cloned().ok_or("the held picture is not read")?;
    let places: Vec<Place> = all.iter().map(|x| x.0).collect();
    Ok(Held { picture, far: chosen.1, all, changes, best, places })
}

/// The picture of the step last played is the held one now: its place is kept under the root's key and the best total reached is the lower of the old best and the worst total the settled stretch can end at (None: not said).
pub fn held_after(mem: &mut WorkingMemory, key: &str, place: Place, worst_total: Option<i64>) {
    let best_before: Option<i64> = mem.target_of(&best_key(key)).and_then(|v| v.first().copied());
    let best = match (best_before, worst_total) { (Some(b), Some(w)) => b.min(w), (Some(b), None) => b, (None, Some(w)) => w, (None, None) => return };
    mem.set_target(&held_key(key), vec![place as i64]);
    mem.set_target(&best_key(key), vec![best]);
}

/// THE GOAL OF A POSITION toward the held picture (the maker the walk is given): the end of their leader at the place it stands (the first imagined end there) where one is within the limit, else the driving goal toward the held picture's place (where it holds already, the held picture's end had together with it). A maker's answer: a `Goal` and a note on what it read, or why there is none.
#[allow(clippy::too_many_arguments)]
pub fn held_goal<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64, held: &Held) -> Result<(Goal, String), String> {
    let foe = g.other(side);
    let pl = g.place_names();
    let here = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2).ok_or("their leader is not on the board")?;
    let a = EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: left, nodes: end_nodes }, judge, prior: None, xray: true };
    if let Some(e) = imagined(&mut *mem, &a, Imagining::At(here, end_nodes)).ends.into_iter().next() {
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
pub fn goal_at<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64) -> Result<(Goal, String), String> {
    goal_at_set(mem, g, board, judge, side, leader, s, left, end_nodes).map(|(goal, note, _)| (goal, note))
}

/// `goal_at` and the set of places an end can be had at that the driving goal read (empty where the goal is an end): a drop asked at the same position is given it (`drop_reader`) and does not read it again.
#[allow(clippy::too_many_arguments)]
pub fn goal_at_set<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, judge: &J, side: Role, leader: Kind, s: &G::State, left: u32, end_nodes: u64) -> Result<(Goal, String, Vec<Place>), String> {
    let foe = g.other(side);
    let at_now = g.cells(s).into_iter().find(|c| c.0 == foe && c.1 == leader).map(|c| c.2);
    let pl = g.place_names();
    let list = imagined(&mut *mem, &EndAsk { game: g, board, state: s, asker: side, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EndLimits { k: left, nodes: end_nodes }, judge, prior: None, xray: true }, Imagining::All);
    // an end at the place the leader stands is the goal; where there is none, the driving goal is tried
    if let Some(e) = list.ends.iter().find(|e| Some(e.at) == at_now) {
        let note = format!("the end imagined: leader at {}, price {} own moves, {} lacks, {} kept rows", e.at_name, e.price, e.lack_count, e.need.unmet.len() - e.lack_count);
        return Ok((end_goal(g, side, leader, e), note, vec![]));
    }
    match driving_goal(&mut *mem, g, board, judge, side, leader, s, left, end_nodes) {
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

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.91: TWO PROPOSERS (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN"; ledger rows 96, 95, 94)

/// Where the instances of the end come from: the roots' maker (`decide`: the end of their leader as a root not yet made, `roots::win_roots`, which asks `endpicture`) or a maker the walk is given (`Make`: `held_goal`, `goal_at`).
pub enum EndSource<'a, G: Game + Placed, J: Judge> { Roots(&'a Cx<'a, G, J>), Made(&'a dyn Fn(&mut WorkingMemory, &G::State, u32) -> Result<(Goal, String), String>) }

/// THE PROPOSER OF THE END'S INSTANCES (DEBT: `shell::END_INSTANCES_DEBT`): the end of their leader, imagined at the places it can stand, nearest first (`endpicture`, `held_goal`, `goal_at`): the one statement about the leader that is hand-written. `top` gives it as a root not yet made (`decide`) or as the walk's goal at the position (`Make`); its goal is made where its turn comes. Body: `roots::win_roots`, `held_goal`, `goal_at` and `endpicture` above.
pub struct EndInstances<'a, G: Game + Placed, J: Judge> { pub source: EndSource<'a, G, J> }

impl<'a, G: Game + Placed, J: Judge> EndInstances<'a, G, J> {
    /// The end of their leader as a root of `decide`.
    pub fn roots(cx: &'a Cx<'a, G, J>) -> Self { EndInstances { source: EndSource::Roots(cx) } }
    /// The walk's goal at a position, from the maker the walk is given.
    pub fn made(make: &'a dyn Fn(&mut WorkingMemory, &G::State, u32) -> Result<(Goal, String), String>) -> Self { EndInstances { source: EndSource::Made(make) } }
}

/// PLAN 79.104: the card of `EndInstances` (door `proposer`): USED, its debt in `why`.
pub const END_INSTANCES_CARD: KindCard = KindCard { door: "proposer", name: "end_instances", why: "the end of their leader imagined at the places it can stand, nearest first; DEBT: one hand-written statement about the leader, to be replaced by the generator of instances for any statement (ledger row 94)", standing: KindStanding::Used, reason: "", evidence: "" };

impl<'a, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for EndInstances<'a, G, J> {
    fn card(&self) -> KindCard { END_INSTANCES_CARD }
    fn name(&self) -> &'static str { "end_instances" }
    fn debt(&self) -> Option<&'static str> { Some(END_INSTANCES_DEBT) }
    fn top(&self, at: &At<G, J>, mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> {
        match &self.source {
            EndSource::Roots(cx) => cx.end_proposal(mem, self.name()).into_iter().collect(),
            EndSource::Made(make) => match make(mem, at.state, at.left) {
                Ok((goal, note)) => vec![Proposal::whole(self.name(), goal, Near { moves: at.left, read: false }, note)],
                Err(why) => vec![Proposal::refused(self.name(), why)],
            },
        }
    }
    fn make(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> {
        // the roots of the end were made with the proposal (`Cx::end_proposal`): its nearness is what it is ordered by
        p
    }
    /// PLAN 79.94: the end that came back unread at `read_to` own moves is offered again one own move deeper (the same kind; the proposer's word, `Cx::deeper`), with the lower key of its nearness.
    fn below(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> {
        match (&self.source, goal.aim, got.read_to) { (EndSource::Roots(cx), Making::End, Some(r)) => vec![cx.deeper(self.name(), goal, r)], _ => vec![] }
    }
}

/// THE PROPOSER OF THE SAME, NEARER (DEBT: `shell::SAME_BUT_NEARER_DEBT`): for a goal found too far, the pictures of the position as the stretch's items (`picture_asks`: every picture that has a distance, the ask of the one heap), each a proposal serving the goal; the stretch's "the measure of this picture below its value now" is what the arena then reads. It is handed the caller's `pictures` (the driver wires `picture_asks`); with none it proposes nothing below the top. Body: `picture_asks` above and the arena's stretch.
pub struct SameButNearer<'p, S> { pictures: Option<&'p dyn Fn(&mut WorkingMemory, &S) -> Vec<PictureAsk<'p, S>>> }

impl<'p, S> SameButNearer<'p, S> {
    pub fn new(pictures: Option<&'p dyn Fn(&mut WorkingMemory, &S) -> Vec<PictureAsk<'p, S>>>) -> Self { SameButNearer { pictures } }
}

/// PLAN 79.104: the card of `SameButNearer` (door `proposer`): USED, its debt in `why`.
pub const SAME_BUT_NEARER_CARD: KindCard = KindCard { door: "proposer", name: "same_but_nearer", why: "for a goal found too far, the pictures of the position as the stretch's items, each a proposal serving the goal; DEBT: stands where mined sub-goals will be proposed (ledger row 94)", standing: KindStanding::Used, reason: "", evidence: "" };

impl<'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for SameButNearer<'p, G::State> {
    fn card(&self) -> KindCard { SAME_BUT_NEARER_CARD }
    fn name(&self) -> &'static str { "same_but_nearer" }
    fn debt(&self) -> Option<&'static str> { Some(SAME_BUT_NEARER_DEBT) }
    fn top(&self, _at: &At<G, J>, _mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> { vec![] }
    fn make(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> { p }
    fn below(&self, at: &At<G, J>, mem: &mut WorkingMemory, _goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> {
        // PLAN 79.94: a goal that came back unread at a limit of own moves is offered one own move DEEPER (by the proposer of its kind), not as nearer pictures
        if got.read_to.is_some() { return vec![]; }
        let Some(pictures) = self.pictures else { return vec![] };
        pictures(mem, at.state).into_iter().map(|a| {
            let goal = a.goal.clone();
            let near = Near { moves: a.numbers.own_needed.unwrap_or(a.numbers.unmet), read: true };
            Proposal { id: 0, aim: Making::Whole, within: 0, gain: None, goal: Some(goal), roots: vec![], ours: true, key: None, serves: None, near, by: "same_but_nearer", note: format!("the picture at {}", a.name), refused: None, ask: Some(a), record: None }
        }).collect()
    }
}
