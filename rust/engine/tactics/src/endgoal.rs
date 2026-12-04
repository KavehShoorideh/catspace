//! PLAN 79.69 PART D (THE GOAL OF THE CHAIN), LAYER 4: A LADDER PICTURE ASKED OF THE BOARD AS A NEED (SYSTEM_SPEC 11 block "Three additions to the imagination layer", item (iii) and "A need is the rows a frame still lacks"; ledger rows 69, 68, 39; piece: tactical reasoner). Game-free: no game, kind or place is named.
//!
//! THE WORK. Where no end is within reach, the chain needs a middle goal. The ladder (`ladder`) proposes pictures free of place, from the end backward; here each picture of a level in which the target is to move is made a NEED at the places the target is or may step to: the places next to the target's
//! that the picture says are borne on by the asker are the need's lacks (`bear(asker, ?unit, ?place, place)`, the unit open), the ones already borne on are kept (they must stay so), the target's own place is borne on where the picture says so, and the places the picture says are free are NOT asked (the target is to step there). A picture can stand at a place only
//! where the board ends exactly where the picture says (its absent mask) and the target's own side holds what the picture says. The picture does not hold the whole state, so the need is asked of the board's reading like an end (`needask::ask_need`, `cutread::ask_cut`): the ladder proposes, the reading decides.
//!
//! INTERFACE (written before the body).
//!   `GoalAsk { game, board, state, asker, target, limits, judge, ladder, xray, prefer }`   the position, the ladder, and a picture to try first (the goal carried from the move before: `prefer`).
//!   `imagine_goals(&GoalAsk) -> GoalList { goals, scanned, nodes, carried }`   the goals of the LOWEST level (nearest the end) that has any reachable within `limits.k` own moves at a price of at least one move (a picture that holds already is not a goal), each an `ImaginedEnd` (so `need`, `first_moves`, `need_places` and the printing of an end serve it) with its
//!                                  level and picture; in the order safe ways first, then price. `scanned`: the pictures asked; `carried`: the preferred picture was still a goal and was the only one asked.
//!   Called by: `endchain::run_chain` (the middle goal), the print drivers.
use crate::arrival::{arrive_rows, Roll};
use crate::endpicture::{candidates_of, EndList, ImaginedEnd, Limits, Step, Target};
use crate::ladder::{Ladder, Pic};
use crate::ledger::Judge;
use crate::need::Need;
use crate::surround::{read_rows, Rows};
use cs_game::graph::{PositionPart, Static};
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Place, Placed};
use cs_game::relations::PartRelations;
use cs_game::{Game, Role};
use cs_rep::fact::{ON_EDGE, UNIT};
use cs_rep::lemma::Lit;
use cs_rep::statement::{Holder, Says, Standing, Statement};
use std::collections::BTreeSet;

pub struct GoalAsk<'a, G: Game + Placed, J: Judge> {
    pub game: &'a G,
    pub board: &'a Static,
    pub state: &'a G::State,
    pub asker: Role,
    pub target: Target,
    pub limits: Limits,
    pub judge: &'a J,
    pub ladder: &'a Ladder,
    pub xray: bool,
    pub prefer: Option<Pic>,
}

#[derive(Debug, Clone)]
pub struct Goal { pub level: usize, pub pic: Pic, pub end: ImaginedEnd }

#[derive(Debug, Clone, Default)]
pub struct GoalList { pub goals: Vec<Goal>, pub scanned: usize, pub nodes: u64, pub carried: bool }

impl GoalList {
    /// The goals as a list of ends (the print and the chain read them as they read ends).
    pub fn as_ends(&self) -> EndList { EndList { ends: self.goals.iter().map(|g| g.end.clone()).collect(), nodes: self.nodes, ..EndList::default() } }
}

fn lit(rel: &str, args: &[&str]) -> Lit { Lit::pos(rel, args) }

/// The need of a picture at the place `q` (see the header): None where the picture cannot stand there.
#[allow(clippy::too_many_arguments)]
fn goal_need<G: Game + Placed>(g: &G, st: &Static, part: &PositionPart, asker: Role, t: &Target, from: Place, q: Place, pic: &Pic, level: usize, dirs: u32, here_rows: &Rows) -> Option<(Need, usize)> {
    // the board must end exactly where the picture says, and the target's own side hold what the picture says
    if here_rows.absent != pic.absent || here_rows.own != pic.own { return None; }
    let places = g.place_names();
    let kinds = g.kind_names();
    let roles = g.roles();
    let a_name = roles[asker].clone();
    let (side, kind, qn) = (roles[t.side].as_str(), kinds[t.kind as usize].as_str(), places[q as usize].as_str());
    let bears_on = |p: Place| part.bears().iter().any(|r| r.place == p && part.units[r.unit].owner == asker);
    let mut met: Vec<Lit> = vec![];
    let mut unmet: Vec<Lit> = vec![];
    let mut open: Vec<String> = vec![];
    let mut served: Vec<Lit> = vec![lit(UNIT, &[side, kind, qn])];
    if q == from { met.push(lit(UNIT, &[side, kind, qn])); }
    let mut kept: Vec<Place> = vec![];
    let mut lack = |p: Place, unmet: &mut Vec<Lit>, open: &mut Vec<String>, served: &mut Vec<Lit>| {
        let i = unmet.len();
        let (k, pv) = (format!("?k{i}"), format!("?p{i}"));
        let row = Lit::pos(BEAR, &[a_name.as_str(), &k, &pv, places[p as usize].as_str()]);
        open.push(format!("k{i}")); open.push(format!("p{i}"));
        served.push(row.clone());
        unmet.push(row);
    };
    for (d, dn) in st.directions.iter().enumerate() {
        if dirs >> d & 1 == 0 { continue; }
        let bit = 1 << d;
        if pic.absent & bit != 0 { let r = lit(ON_EDGE, &[qn, dn.as_str()]); served.push(r.clone()); met.push(r); continue; }
        let tp = st.next[d][q as usize]?;
        if pic.own & bit != 0 {
            let held = part.occupant[tp as usize];
            let ku = part.units[held as usize - 1].kind;
            let r = lit(UNIT, &[side, kinds[ku as usize].as_str(), places[tp as usize].as_str()]);
            served.push(r.clone()); met.push(r);
        } else if pic.borne_by & bit != 0 {
            if bears_on(tp) { kept.push(tp); } else { lack(tp, &mut unmet, &mut open, &mut served); }
        }
    }
    if pic.borne { if bears_on(q) { kept.push(q); } else { lack(q, &mut unmet, &mut open, &mut served); } }
    let lacks_n = unmet.len();
    for p in kept { lack(p, &mut unmet, &mut open, &mut served); }
    if lacks_n == 0 { return None; }
    let mut read = vec!["unit".to_string(), "bear".to_string(), "on_edge".to_string()];
    if q != from { read.push(format!("the {kind} steps from {} to {qn}: a row the asker must force", places[from as usize])); }
    read.push(format!("a picture of the ladder, level {level}: the places the picture says are free are not asked"));
    let id = format!("goal:L{level}:{kind}@{qn}:b{}", pic.borne_by);
    let statement = Statement { id: id.clone(), pattern: served, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    Some((Need { id, side: a_name, served: Some(statement), outcome: Some(format!("the picture of level {level} of the ladder at {qn}")), met, unmet, read, open, rises: None, frame: None }, lacks_n))
}

/// THE GOALS OF A LADDER AT A POSITION (see the header).
pub fn imagine_goals<G: Game + Placed, J: Judge>(a: &GoalAsk<G, J>) -> GoalList {
    let (g, st) = (a.game, a.board);
    let part = st.position(g, a.state);
    let mut out = GoalList::default();
    let Ok(c) = candidates_of(st, &part, a.asker, &a.target, a.xray) else { return out };
    let places = g.place_names();
    // the levels where the target is to move, nearest the end first; a picture asked once for what a need reads (the borne-on directions and the flag) at each place
    let levels: Vec<usize> = a.ladder.levels.iter().filter(|l| l.target_to_move && l.index >= 2).map(|l| l.index).collect();
    let mut order = 0usize;
    let mut try_picture = |out: &mut GoalList, level: usize, pic: &Pic, spent: &mut u64| -> Vec<Goal> {
        let mut found = vec![];
        for (q, via) in &c.cands {
            if *spent >= a.limits.nodes { break; }
            let rows = if *q == c.at { c.here } else { read_rows(st, &part, a.target.side, c.dirs, c.at, *q, &c.borne) };
            let Some((need, lacks_n)) = goal_need(g, st, &part, a.asker, &a.target, c.at, *q, pic, level, c.dirs, &rows) else { continue };
            out.scanned += 1;
            // the cheapest way, by deepening: the first number of own moves at which a way is found; a way that loses the moving unit is told apart
            let mut safe: Option<(u32, Vec<crate::arrival::Way>)> = None;
            let mut unsafe_: Option<(u32, Vec<crate::arrival::Way>)> = None;
            let mut read: Vec<Place> = vec![];
            for k in 1..=a.limits.k {
                let ar = arrive_rows(g, st, a.state, a.asker, &need.unmet, k, a.judge, Roll::any());
                *spent += ar.nodes; out.nodes += ar.nodes;
                for n in &ar.read { if let Some(i) = places.iter().position(|x| x == n) { read.push(i as Place); } }
                let ways: Vec<_> = ar.ways().iter().filter(|w| !w.moves.is_empty()).cloned().collect();
                let best = |ws: Vec<crate::arrival::Way>| -> Option<(u32, Vec<crate::arrival::Way>)> { let m = ws.iter().map(|w| w.moves.len()).min()?; Some((m as u32, ws.into_iter().filter(|w| w.moves.len() == m).collect())) };
                if let Some(s) = best(ways.iter().filter(|w| w.price == 0).cloned().collect()) { safe = Some(s); break; }
                if unsafe_.is_none() { unsafe_ = best(ways); }
            }
            let (is_safe, price, mut ways) = match (safe, unsafe_) { (Some((p, w)), _) => (true, p, w), (None, Some((p, w))) => (false, p, w), _ => continue };
            ways.sort_by_key(|w| w.price != 0);
            read.sort_unstable(); read.dedup();
            let picture: Vec<Place> = { let mut v: BTreeSet<Place> = BTreeSet::new(); v.insert(c.at); v.insert(*q); for d in 0..st.directions.len() { if c.dirs >> d & 1 == 1 { for p in [c.at, *q] { if let Some(t) = st.next[d][p as usize] { v.insert(t); } } } } v.into_iter().collect() };
            let end = ImaginedEnd { at: *q, at_name: places[*q as usize].clone(), step: via.map(|d| Step { from: places[c.at as usize].clone(), to: places[*q as usize].clone(), dir: d }), rows: Rows { at: *q, ..rows },
                                    need, lack_count: lacks_n, price, safe: is_safe, read, picture, ways, nodes: 0, prior: 0, order };
            order += 1;
            found.push(Goal { level, pic: *pic, end });
        }
        found
    };
    let mut spent = 0u64;
    // the goal carried from the move before, if it is still a goal
    if let Some(p) = a.prefer {
        if let Some(l) = a.ladder.levels.iter().find(|l| l.pictures.contains_key(&p) && l.target_to_move && l.index >= 2) {
            let found = try_picture(&mut out, l.index, &p, &mut spent);
            if !found.is_empty() { out.goals = found; out.carried = true; out.goals.sort_by_key(|g| (!g.end.safe, g.end.price, g.end.order)); return out; }
        }
    }
    for lv in levels {
        let level = &a.ladder.levels[lv];
        // pictures that ask the same of the board (the borne-on directions, the flag, the masks) are asked once
        let mut seen: BTreeSet<(u32, u32, u32, bool)> = BTreeSet::new();
        let mut found: Vec<Goal> = vec![];
        for pic in level.pictures.keys() {
            if !seen.insert((pic.absent, pic.own, pic.borne_by, pic.borne)) { continue; }
            found.extend(try_picture(&mut out, lv, pic, &mut spent));
        }
        if !found.is_empty() { found.sort_by_key(|g| (!g.end.safe, g.end.price, g.end.order)); out.goals = found; return out; }
        if spent >= a.limits.nodes { break; }
    }
    out
}
