//! PLAN 79.70 PARTS A TO E, LAYER 4: THE READING UNDER A NEED AS A MEANS-ENDS SEARCH OVER DEFECTS (SYSTEM_SPEC 11 block "The reading under a need is a means-ends search over defects"; 7 the PROPOSED form "means-ends over facts"; ledger rows 70, 68, 65, 14, 13, 5; piece: tactical
//! reasoner). Game-free: it names no object of a game; a row is a literal over the graph's relations (`bear`, `unit`), a place, a kind and a side are what the game named.
//!
//! THE WORK. Under an imagined end each lack is a GOAL: "a unit of ours must bear on this place". Nothing here rolls moves. For a goal the MEANS are listed (which unit, stopping on which place), from the game's own answers about ANY place (`bearing_from` on the board as it stands and on
//! the board with a unit lifted); for each means what stands against it NOW is read from the game's answers (`why_not`, `reach_from`, `strikes`/`bearing_from`, `without`, `relocate`, `arrival::exchange`) as DEFECTS, each naming the ROW that would remove it; that row is the next goal, expanded
//! the same way, down to a means with no defect (one move). Every goal gets a VERDICT. The other side's vetoes are read by the same `means` and `defects`, asked from its side. A move appears only as the last step of a means with no defect; the sound reading (`needask::ask_need`) is never
//! called here: it is the referee of the measure.
//!
//! INTERFACE (written before the body).
//!   `Goal { side, row, except, keep }`   a side and a ROW of the graph with its places bound and the unit open: `bear(side, ?k, ?p, place)` (a unit of the side must bear on the place), `unit(side, kind, place)` (a unit of that kind must stand there), `not unit(?o, ?k, place)` (the place must
//!                                        be empty: the row of a place that must STOP being held). `except`: a place whose unit does not count (the unit that is about to move). `keep`: rows that must still hold after the means is carried out (the kept rows of 79.68; a means that lets one fall has a defect).
//!   `means(game, state, goal, left) -> Vec<Means>`   every unit of the side that could make the row hold and the place it must stop on, with `Step` (the unit makes the last step from where it stands), `Far` (the stop is not within one move: the unit first stands on `via`, a goal of the
//!                                        same kind; only when `left >= 2`), `Stay` (the unit stands where it is and bears through a place a unit holds: that unit must go). Got from `bearing_from`, `reach_from`, `why_not`, `without`: the moves of the game are not enumerated.
//!   `defects(game, state, goal, means, judge) -> Vec<Defect>`   what stands against the means now: `LineShut` (the line is shut by the units on the places named), `PlaceTaken` (the stop holds a unit that may not be taken), `MayNotMove` (the rules forbid the step), `UnitGone`, `Far` (the unit
//!                                        must first stand on the stop before), `StopLost` (the exchange at the stop is lost: `arrival::exchange` by the judge, the other side's units that bear on it named), `LetsFall` (in leaving, the unit lets a kept row fall), `ShutBy` (a `Stay` means:
//!                                        the line to the place is shut). Each has `alts`: rows that would remove it, ANY one of them (a place that must be empty; a bearer of ours that must stand there). No defect kind is a rule written here: each is an answer of the game or of the exchange.
//!   `expand(game, state, goal, priority, judge, limits) -> Tree`   the goal; if it holds, ticked; else its means in the order of the priority; under each means its defects; under each defect the goal that removes it. `Limits { k, nodes }` are the caller's (own moves, goals expanded); what is cut
//!                                        is counted (`Tree::stats`). A goal met again on the same path is a LOOP (not expanded twice). The VERDICT of every goal: `Holds`, `OneMove` (a means with no defect, the move said as its places), `Needs` (own moves counted), `No(cause)` (every means has a defect whose
//!                                        goals are all no, the chain of causes down to the leaf), `Cut(why)` (the limit). Mended is not assumed: `replay` plays the plan on the counterfactual boards and reads every step's defects again.
//!   `Priority`                           (part C) `order(&Goal, &[MeansRead]) -> Vec<usize>`: an ORDER of the means, never a value and never a cut. ONE implementation now: `FewestOwnMoves` (the own moves a means needs at least, the other side passing: one for its step, one more for each defect). The second
//!                                        implementation is the CHANCE OF SUCCESS learned from the records of part E (a goal said free of place, its defects, the verdict and what the game then showed): OWED AND NOT BUILT.
//!   `vetoes(game, board, state, tree, judge, limits) -> Vetoes`   (part D) for a goal whose verdict is one move or needs: after each own move of the plan, the other side's one-move means (the same `means` and `defects`, asked from its side) of making a row of the plan fail (shut a line,
//!                                        bear on a stop, take the unit); each confirmed by reading the plan's next step again after the veto move, each with whether the tree has an answer. A statement of what was read, never a proof.
//!   `Tree::records() -> Vec<Record>`     (part E) one record for every expanded goal: relation, kind where one is named, the kinds and counts of its defects, the depth, the own moves, the verdict, the cause. Free of place. `Record::to_json`.
//!   `render(tree, places, kinds, roles, max) -> String`   the tree as text, for the print drivers.
//!   Called by: tactics/examples/subgoal_print.rs, tactics/tests/subgoal_79_70.rs, tactics/tests/subgoal_harness_79_70.rs (the measure). Nothing in the wake calls it.
use crate::analysis::{goal_id, read_goal, write_verdict, ReadStats};
use crate::arrival::exchange;
use crate::ledger::Judge;
use crate::need::row_words;
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, NoStep, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::working::{EntryId, WorkingMemory};
use cs_rep::serde_json::{json, Value};
use std::cell::{Cell, RefCell};

// ------------------------------------------------------------------------------------------------------------------------------ the objects

/// A goal: a side and a row (see the header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Goal { pub side: Role, pub row: Lit, pub except: Option<Place>, pub keep: Vec<Lit>, pub then: Vec<Lit>, pub stake: Stake }

/// WHAT HAVING THE GOAL GIVES (SYSTEM_SPEC 11, "The heap's key is weighted by the stake"): a worth (the caller's, from the given worths) or `Royal`, above every sum of worths (an ordered pair, no large number chosen). It orders the reading only; it is never the value of a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stake { Worth(i64), Royal }

impl Stake {
    /// The neutral weight a goal has when the caller gives none: one worth, so that a single root is read in the plain order of own moves.
    pub const UNIT: Stake = Stake::Worth(1);
    /// What is left of the stake after the plan gives up `price` on the way (a worth never below nought; the royal stake is above every sum, so nothing finite is taken off it).
    pub fn less(self, price: i64) -> Stake { match self { Stake::Worth(w) => Stake::Worth((w - price).max(0)), Stake::Royal => Stake::Royal } }
    pub fn words(self) -> String { match self { Stake::Worth(w) => w.to_string(), Stake::Royal => "royal".into() } }
}

impl Goal {
    pub fn new(side: Role, row: Lit) -> Goal { Goal { side, row, except: None, keep: vec![], then: vec![], stake: Stake::UNIT } }
    pub fn staking(mut self, stake: Stake) -> Goal { self.stake = stake; self }
    pub fn keeping(mut self, keep: Vec<Lit>) -> Goal { self.keep = keep; self }
    /// `keep`: rows that hold now and must go on holding; `then`: rows that must hold after the goal is carried out (the aim of the goal this one serves: the row that does not hold yet).
    pub fn carrying(mut self, keep: &[Lit], then: &[Lit]) -> Goal { self.keep = keep.to_vec(); self.then = then.to_vec(); self }
}

/// The row said in the language's words, with the game's names.
fn lit_of(rel: &str, neg: bool, args: &[&str]) -> Lit { let l = Lit::pos(rel, args); if neg { l.negated() } else { l } }

/// What the rows this module reads look like, with their names resolved to numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Shape {
    Bear { owner: Role, kind: Option<Kind>, from: Option<Place>, target: Place },
    Unit { owner: Option<Role>, kind: Option<Kind>, at: Place, neg: bool },
}

fn shape<G: Game + Placed>(g: &G, row: &Lit) -> Option<Shape> {
    let (roles, kinds, places) = (g.roles(), g.kind_names(), g.place_names());
    let cst = |a: &Arg| -> Option<String> { if let Arg::Const(c) = a { Some(c.clone()) } else { None } };
    let role = |a: &Arg| cst(a).and_then(|c| roles.iter().position(|r| *r == c));
    let kind = |a: &Arg| cst(a).and_then(|c| kinds.iter().position(|r| *r == c)).map(|k| k as Kind);
    let place = |a: &Arg| cst(a).and_then(|c| places.iter().position(|r| *r == c)).map(|k| k as Place);
    if row.relation == BEAR && !row.neg && row.args.len() == 4 {
        return Some(Shape::Bear { owner: role(&row.args[0])?, kind: kind(&row.args[1]), from: place(&row.args[2]), target: place(&row.args[3])? });
    }
    if row.relation == UNIT && row.args.len() == 3 {
        return Some(Shape::Unit { owner: role(&row.args[0]), kind: kind(&row.args[1]), at: place(&row.args[2])?, neg: row.neg });
    }
    None
}

/// Whether the row holds on the board as it stands (read from `cells` and `bearing_from`: the game's own answers).
fn holds<G: Game + Placed>(g: &G, s: &G::State, sh: &Shape, except: Option<Place>) -> bool {
    match sh {
        Shape::Bear { owner, kind, from, target } => g.cells(s).iter().any(|&(o, k, p)| o == *owner && kind.is_none_or(|x| x == k) && from.is_none_or(|x| x == p) && Some(p) != except && g.bearing_from(s, o, k, p).contains(target)),
        Shape::Unit { owner, kind, at, neg } => {
            let present = g.cells(s).iter().any(|&(o, k, p)| p == *at && owner.is_none_or(|x| x == o) && kind.is_none_or(|x| x == k));
            present != *neg
        }
    }
}

/// Whether a row holds at a state (a row this module does not read holds nowhere).
pub fn row_holds<G: Game + Placed>(g: &G, s: &G::State, row: &Lit, except: Option<Place>) -> bool { shape(g, row).is_some_and(|sh| holds(g, s, &sh, except)) }

/// Whether the row WOULD hold if its unit stood where the row says (a bear row with the kind and the place bound is asked of `bearing_from` at that place whether a unit stands there or not: the game answers for any place); any other row as `row_holds`.
fn would_hold<G: Game + Placed>(g: &G, s: &G::State, row: &Lit) -> bool {
    match shape(g, row) {
        Some(Shape::Bear { owner, kind: Some(k), from: Some(p), target }) => g.bearing_from(s, owner, k, p).contains(&target),
        Some(sh) => holds(g, s, &sh, None),
        None => false,
    }
}

/// How a unit comes to stand where the row needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// the unit makes the last step from where it stands, onto `stop`
    Step,
    /// the stop is not within one move: the unit first stands on `via`, then steps from there
    Far { via: Place },
    /// the unit stays and bears through the place `shut_by`, whose unit must go
    Stay { shut_by: Place },
}

/// One way to make the row hold: the unit (its kind and the place it stands on), the place it must stop on and how it gets there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Means { pub kind: Kind, pub from: Place, pub stop: Place, pub how: How }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DefectKind { LineShut, PlaceTaken, MayNotMove, UnitGone, Far, StopLost, LetsFall, ShutBy, NotMended }

impl DefectKind {
    pub fn from_word(w: &str) -> Option<DefectKind> { [DefectKind::LineShut, DefectKind::PlaceTaken, DefectKind::MayNotMove, DefectKind::UnitGone, DefectKind::Far, DefectKind::StopLost, DefectKind::LetsFall, DefectKind::ShutBy, DefectKind::NotMended].into_iter().find(|k| k.word() == w) }
    pub fn word(self) -> &'static str {
        match self { DefectKind::LineShut => "line_shut", DefectKind::PlaceTaken => "place_taken", DefectKind::MayNotMove => "may_not_move", DefectKind::UnitGone => "unit_gone", DefectKind::Far => "far", DefectKind::StopLost => "stop_lost", DefectKind::LetsFall => "lets_fall", DefectKind::ShutBy => "shut_by", DefectKind::NotMended => "not_mended" }
    }
}

/// What stands against a means now, the places that make it so, the units that stand there, the price of the exchange where that is the defect, and the rows that would remove it (any one of them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Defect { pub kind: DefectKind, pub at: Vec<Place>, pub held: Vec<(Role, Kind, Place)>, pub price: i64, pub alts: Vec<Goal> }

// ------------------------------------------------------------------------------------------------------------------------------ the means

/// The means of one unit reaching `stop`: a step when the game has one or says why not (a shut line, a place taken, the rules), a far one when the stop is not a step of that unit at all.
fn to_stop<G: Game + Placed>(g: &G, s: &G::State, side: Role, kind: Kind, from: Place, stop: Place, left: u32, nplaces: usize, far_too: bool, out: &mut Vec<Means>) {
    if from == stop { return; }
    if g.find_step(s, from, stop).is_some() { out.push(Means { kind, from, stop, how: How::Step }); return; }
    let (why, _) = g.why_not(s, from, stop);
    let far = why == NoStep::MayNotMove && !g.reach_from(s, side, kind, from).contains(&stop);
    if !far { out.push(Means { kind, from, stop, how: How::Step }); return; }
    if left < 2 || !far_too { return; }
    let Some(lifted) = g.without(s, from) else { return };
    // the stop before is itself a goal with one move less; a stop that is not a step of the unit is a far goal again and needs two more: it is listed only where those are left
    let near = g.reach_from(s, side, kind, from);
    for x in 0..nplaces as Place {
        if x == from || x == stop || (left < 3 && !near.contains(&x)) { continue; }
        if g.reach_from(&lifted, side, kind, x).contains(&stop) { out.push(Means { kind, from, stop, how: How::Far { via: x } }); }
    }
}

/// EVERY MEANS of the goal (see the header). `left`: the own moves still allowed; a `Far` means needs two.
pub fn means<G: Game + Placed>(g: &G, s: &G::State, goal: &Goal, left: u32) -> Vec<Means> { means_lazy(g, s, goal, left, true) }

/// PLAN 79.71 A: the means with the two-step ones (`Far`) made only when `far_too` (the tree asks for them only where no one-move means is free of defects: they are made lazily).
pub fn means_lazy<G: Game + Placed>(g: &G, s: &G::State, goal: &Goal, left: u32, far_too: bool) -> Vec<Means> {
    let Some(sh) = shape(g, &goal.row) else { return vec![] };
    let nplaces = g.place_names().len();
    let cells = g.cells(s);
    let mut out: Vec<Means> = vec![];
    match sh {
        Shape::Bear { owner, kind, from, target } => {
            if owner != goal.side { return out; }
            for &(o, k, p0) in &cells {
                if o != owner || kind.is_some_and(|x| x != k) || from.is_some_and(|x| x != p0) || Some(p0) == goal.except { continue; }
                // the unit stays and bears through a place a unit holds: lift that unit and ask the game again
                for b in g.bearing_from(s, o, k, p0) {
                    if !cells.iter().any(|c| c.2 == b) { continue; }
                    let Some(w) = g.without(s, b) else { continue };
                    if g.bearing_from(&w, o, k, p0).contains(&target) { out.push(Means { kind: k, from: p0, stop: p0, how: How::Stay { shut_by: b } }); }
                }
                // the unit stops on a place from which it bears on the target: the game answers for ANY place with the unit lifted
                // (PLAN 79.72: a board without the unit is not a position when the unit is the leader; then the unit is put on each stop instead (`relocate`), so the leader is a mover of the means too)
                let lifted = g.without(s, p0);
                for stop in 0..nplaces as Place {
                    if stop == p0 { continue; }
                    let bears = match &lifted { Some(l) => g.bearing_from(l, o, k, stop).contains(&target), None => g.relocate(s, p0, stop).is_some_and(|r| g.bearing_from(&r, o, k, stop).contains(&target)) };
                    if !bears { continue; }
                    to_stop(g, s, o, k, p0, stop, left, nplaces, far_too, &mut out);
                }
            }
        }
        Shape::Unit { owner, kind, at, neg: false } => {
            let o = owner.unwrap_or(goal.side);
            if o != goal.side { return out; }
            for &(co, k, p0) in &cells { if co == o && kind.is_none_or(|x| x == k) && Some(p0) != goal.except { to_stop(g, s, o, k, p0, at, left, nplaces, far_too, &mut out); } }
        }
        Shape::Unit { owner, kind, at, neg: true } => {
            let Some(&(occ, k, _)) = cells.iter().find(|c| c.2 == at && owner.is_none_or(|x| x == c.0) && kind.is_none_or(|x| x == c.1)) else { return out };
            if occ == goal.side {
                // an own unit leaves: any place it may go to
                for z in g.reach_from(s, occ, k, at) { if z != at { out.push(Means { kind: k, from: at, stop: z, how: How::Step }); } }
            } else {
                // a unit of the other side is taken: a unit of ours stops on the place
                for &(co, ck, p0) in &cells { if co == goal.side && Some(p0) != goal.except { to_stop(g, s, co, ck, p0, at, left, nplaces, far_too, &mut out); } }
            }
        }
    }
    out.dedup();
    out
}

// ------------------------------------------------------------------------------------------------------------------------------ the defects

struct Names { places: Vec<String>, kinds: Vec<String>, roles: Vec<String> }

fn names<G: Game + Placed>(g: &G) -> Names { Names { places: g.place_names(), kinds: g.kind_names(), roles: g.roles() } }

fn empty_row(n: &Names, place: Place) -> Lit { lit_of(UNIT, true, &["?o", "?k", n.places[place as usize].as_str()]) }
fn stand_row(n: &Names, side: Role, kind: Kind, place: Place) -> Lit { lit_of(UNIT, false, &[n.roles[side].as_str(), n.kinds[kind as usize].as_str(), n.places[place as usize].as_str()]) }
fn bear_row(n: &Names, side: Role, place: Place) -> Lit { lit_of(BEAR, false, &[n.roles[side].as_str(), "?k", "?p", n.places[place as usize].as_str()]) }

fn held_at<G: Game + Placed>(g: &G, s: &G::State, at: &[Place]) -> Vec<(Role, Kind, Place)> { g.cells(s).into_iter().filter(|c| at.contains(&c.2)).collect() }

/// The defects of ONE STEP of a unit of `side` (`kind`) from `from` to `stop`, on the board `s` where it is the side's turn. `origin`: the place the unit stood on at the root (the unit that moves does not count as a bearer of its own stop). `keep`: the rows that must go on holding.
#[allow(clippy::too_many_arguments)]
fn step_defects<G: Game + Placed, J: Judge>(g: &G, n: &Names, s: &G::State, side: Role, kind: Kind, from: Place, stop: Place, origin: Place, keep: &[Lit], then: &[Lit], extra: &[Lit], judge: &J) -> Vec<Defect> {
    let carried: Vec<Lit> = then.iter().chain(extra.iter()).cloned().collect();
    let mut out: Vec<Defect> = vec![];
    let step = g.find_step(s, from, stop);
    // the board after the step: the real move, or the unit put there when the step cannot be made (so the exchange and the kept rows are still read)
    let after: Option<G::State> = match &step {
        Some(m) => Some(g.apply(s, m)),
        None => g.relocate(s, from, stop).and_then(|r| g.pass(&r)),
    };
    if step.is_none() {
        let (why, at) = g.why_not(s, from, stop);
        match why {
            NoStep::LineShut => for q in at { out.push(Defect { kind: DefectKind::LineShut, at: vec![q], held: held_at(g, s, &[q]), price: 0, alts: vec![Goal::new(side, empty_row(n, q)).carrying(keep, &carried)] }); },
            NoStep::PlaceTaken => out.push(Defect { kind: DefectKind::PlaceTaken, at: at.clone(), held: held_at(g, s, &at), price: 0, alts: vec![Goal::new(side, empty_row(n, stop)).carrying(keep, &carried)] }),
            NoStep::UnitGone => out.push(Defect { kind: DefectKind::UnitGone, at: vec![from], held: vec![], price: 0, alts: vec![] }),
            NoStep::MayNotMove => out.push(Defect { kind: DefectKind::MayNotMove, at: vec![from], held: vec![], price: 0, alts: vec![] }),
        }
    }
    let Some(q) = after else { return out };
    // the stop is lost by the exchange: the other side's units that bear on it, and a bearer of ours that is not the unit itself
    let price = exchange(g, &q, stop, judge, &n.kinds);
    if price > 0 {
        let foe = g.other(side);
        let bearers: Vec<Place> = g.cells(&q).into_iter().filter(|c| c.0 == foe && g.bearing_from(&q, c.0, c.1, c.2).contains(&stop)).map(|c| c.2).collect();
        let mut alts: Vec<Goal> = bearers.iter().map(|&b| Goal::new(side, empty_row(n, b)).carrying(keep, &carried)).collect();
        alts.push(Goal { side, row: bear_row(n, side, stop), except: Some(origin), keep: keep.to_vec(), then: carried.clone(), stake: Stake::UNIT });
        out.push(Defect { kind: DefectKind::StopLost, at: bearers.clone(), held: held_at(g, &q, &bearers), price, alts });
    }
    // in leaving, the unit lets a row fall that must go on holding (read only for rows that hold now)
    for row in keep {
        if row_holds(g, s, row, None) && !row_holds(g, &q, row, None) {
            out.push(Defect { kind: DefectKind::LetsFall, at: vec![from], held: vec![], price: 0, alts: vec![Goal { side, row: row.clone(), except: Some(origin), keep: vec![], then: vec![], stake: Stake::UNIT }] });
        }
    }
    // the aim of the goal this one serves must hold after it (a unit that leaves a shut line along the line mends nothing)
    for row in then {
        if !would_hold(g, &q, row) { out.push(Defect { kind: DefectKind::NotMended, at: vec![stop], held: vec![], price: 0, alts: vec![] }); break; }
    }
    let _ = kind;
    out
}

/// WHAT STANDS AGAINST THE MEANS NOW (see the header). The AIM of a means (for a bear row: the unit of that kind bears on the target from the stop) is carried by every goal that removes one of its defects, so that a removal that does not leave the aim holding is a defect (`NotMended`) and not a fix.
pub fn defects<G: Game + Placed, J: Judge>(g: &G, s: &G::State, goal: &Goal, m: &Means, judge: &J) -> Vec<Defect> {
    // a goal that removes a defect serves the root it comes from: it has the root's stake, less what the exchange says is given up where a stop is lost
    let mut ds = defects_raw(g, s, goal, m, judge);
    for d in ds.iter_mut() { let st = if d.kind == DefectKind::StopLost { goal.stake.less(d.price) } else { goal.stake }; for a in d.alts.iter_mut() { a.stake = st; } }
    ds
}

fn defects_raw<G: Game + Placed, J: Judge>(g: &G, s: &G::State, goal: &Goal, m: &Means, judge: &J) -> Vec<Defect> {
    let n = names(g);
    let mut then = goal.then.clone();
    if let Some(Shape::Bear { owner, target, .. }) = shape(g, &goal.row) { then.push(lit_of(BEAR, false, &[n.roles[owner].as_str(), n.kinds[m.kind as usize].as_str(), n.places[m.stop as usize].as_str(), n.places[target as usize].as_str()])); }
    // and the stop must be free of units of the side when the unit comes to it (a unit that leaves a shut line by stepping onto the stop mends nothing)
    let extra: Vec<Lit> = if matches!(m.how, How::Stay { .. }) { vec![] } else { vec![lit_of(UNIT, true, &[n.roles[goal.side].as_str(), "?k", n.places[m.stop as usize].as_str()])] };
    match m.how {
        How::Step => step_defects(g, &n, s, goal.side, m.kind, m.from, m.stop, m.from, &goal.keep, &then, &extra, judge),
        How::Far { via } => {
            let mut out = vec![Defect { kind: DefectKind::Far, at: vec![via], held: held_at(g, s, &[via]), price: 0, alts: vec![Goal::new(goal.side, stand_row(&n, goal.side, m.kind, via)).carrying(&goal.keep, &goal.then)] }];
            // the last step, read on the board where the unit stands on `via`
            if let Some(r) = g.relocate(s, m.from, via) { out.extend(step_defects(g, &n, &r, goal.side, m.kind, via, m.stop, m.from, &goal.keep, &then, &extra, judge)); }
            out
        }
        How::Stay { shut_by } => vec![Defect { kind: DefectKind::ShutBy, at: vec![shut_by], held: held_at(g, s, &[shut_by]), price: 0, alts: vec![Goal::new(goal.side, empty_row(&n, shut_by)).carrying(&goal.keep, &then)] }],
    }
}

/// PLAN 79.71 A. THE STEPS OF A PLAN PLAYED ON A BOARD (the other side passing between them): the board after them with the side to move again, None where a step cannot be made there.
pub fn play_plan<G: Game + Placed>(g: &G, s: &G::State, side: Role, plan: &[(Place, Place)]) -> Option<G::State> {
    let mut s = s.clone();
    for &(from, to) in plan {
        if g.mover(&s) != Some(side) { s = g.pass(&s)?; }
        let m = g.find_step(&s, from, to)?;
        s = g.apply(&s, &m);
    }
    if g.mover(&s) != Some(side) { if let Some(x) = g.pass(&s) { s = x; } }
    Some(s)
}

/// PLAN 79.71 A. THE DEFECTS OF THE MEANS' OWN STEP READ AGAIN on the board the removals before it leave (`s` is that board, the goal's side to move): what still stands against the last step once every defect read at the start has been removed.
pub fn reread<G: Game + Placed, J: Judge>(g: &G, s: &G::State, goal: &Goal, m: &Means, judge: &J) -> Vec<Defect> {
    let n = names(g);
    let mut then = goal.then.clone();
    if let Some(Shape::Bear { owner, target, .. }) = shape(g, &goal.row) { then.push(lit_of(BEAR, false, &[n.roles[owner].as_str(), n.kinds[m.kind as usize].as_str(), n.places[m.stop as usize].as_str(), n.places[target as usize].as_str()])); }
    let extra: Vec<Lit> = if matches!(m.how, How::Stay { .. }) { vec![] } else { vec![lit_of(UNIT, true, &[n.roles[goal.side].as_str(), "?k", n.places[m.stop as usize].as_str()])] };
    match m.how {
        How::Step => step_defects(g, &n, s, goal.side, m.kind, m.from, m.stop, m.from, &goal.keep, &then, &extra, judge),
        How::Far { via } => step_defects(g, &n, s, goal.side, m.kind, via, m.stop, m.from, &goal.keep, &then, &extra, judge),
        How::Stay { .. } => {
            let aim_holds = then.last().is_some_and(|aim| would_hold(g, s, aim));
            if aim_holds { vec![] } else { vec![Defect { kind: DefectKind::NotMended, at: vec![m.from], held: vec![], price: 0, alts: vec![] }] }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the priority (part C)

/// What the priority is shown of a means before it is expanded: the number of its defects and their kinds, and how it gets there.
#[derive(Debug, Clone)]
pub struct MeansRead { pub how: How, pub defects: Vec<DefectKind> }

/// THE ORDER OF THE MEANS (see the header): never a value, never a cut.
pub trait Priority {
    fn name(&self) -> &'static str;
    /// A permutation of `0..read.len()`: the means in the order they are to be expanded.
    fn order(&self, goal: &Goal, read: &[MeansRead]) -> Vec<usize>;
    /// THE KEY OF AN OPEN DEFECT (best first): for the whole chain above it. The defect with the greater key is read first.
    fn key(&self, d: &OpenDefect) -> Key;
}

/// What the priority is shown of an open defect: the whole chain above it (a means needs ALL its defects removed, a goal needs ONE of its means), the stake of the root and how many rows could remove it.
#[derive(Debug, Clone, Copy)]
pub struct OpenDefect { pub kind: DefectKind, pub alts: usize, pub stake: Stake, /** the own moves of the cheapest plan through the defect: what is above the means, the means' own step, the lower bounds of its other defects and of this one */ pub moves: u32, pub depth: u32 }

/// The key: stake over own moves for now (the greater ratio first; the royal stake above every worth, among royal ones the fewer moves), then, inside one means, the defect with fewer rows that could remove it (the least likely to be removed) first. The later key is the stake times the learned chance of removal (owed, not built).
#[derive(Debug, Clone, Copy)]
pub struct Key { pub stake: Stake, pub moves: u32, pub within: u32 }

impl Ord for Key {
    fn cmp(&self, o: &Key) -> std::cmp::Ordering {
        use std::cmp::Ordering::*;
        let first = match (self.stake, o.stake) {
            (Stake::Royal, Stake::Royal) => o.moves.cmp(&self.moves),
            (Stake::Royal, _) => Greater,
            (_, Stake::Royal) => Less,
            (Stake::Worth(a), Stake::Worth(b)) => (a as i128 * o.moves as i128).cmp(&(b as i128 * self.moves as i128)),
        };
        first.then(o.within.cmp(&self.within))
    }
}
impl PartialOrd for Key { fn partial_cmp(&self, o: &Key) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl PartialEq for Key { fn eq(&self, o: &Key) -> bool { self.cmp(o) == std::cmp::Ordering::Equal } }
impl Eq for Key {}

/// The fewest own moves, the other side passing: the own moves a means needs at least (its step, one more for each defect that is a goal to carry out). The learned chance of success is the second implementation: owed.
pub struct FewestOwnMoves;

impl Priority for FewestOwnMoves {
    fn name(&self) -> &'static str { "fewest_own_moves" }
    fn order(&self, _goal: &Goal, read: &[MeansRead]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..read.len()).collect();
        let low = |r: &MeansRead| (if matches!(r.how, How::Stay { .. }) { 0 } else { 1 }) + r.defects.len();
        idx.sort_by_key(|&i| (low(&read[i]), i));
        idx
    }
    fn key(&self, d: &OpenDefect) -> Key { Key { stake: d.stake, moves: d.moves, within: d.alts as u32 } }
}

// ------------------------------------------------------------------------------------------------------------------------------ the tree (part B)

/// The caller's limits: own moves and goals expanded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits { pub k: u32, pub nodes: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutWhy { Limit, Budget, NoPass, Unread, Heap }

impl CutWhy { pub fn word(self) -> &'static str { match self { CutWhy::Limit => "limit", CutWhy::Budget => "budget", CutWhy::NoPass => "no_pass", CutWhy::Unread => "unread", CutWhy::Heap => "heap" } } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leaf { NoMeans, NoRemedy, Loop }

impl Leaf { pub fn word(self) -> &'static str { match self { Leaf::NoMeans => "no_means", Leaf::NoRemedy => "no_remedy", Leaf::Loop => "loop" } } }

/// Why a goal is no: the defects from the goal down (each with the places that make it so) and the leaf where the chain ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cause { pub chain: Vec<(DefectKind, Vec<Place>)>, pub leaf: Leaf }

impl Cause {
    /// The deepest word: the last defect of the chain, else the leaf.
    pub fn deepest(&self) -> String { match self.chain.last() { Some((k, _)) => format!("{}/{}", k.word(), self.leaf.word()), None => self.leaf.word().to_string() } }
    pub fn words(&self) -> String { let mut v: Vec<&str> = self.chain.iter().map(|c| c.0.word()).collect(); v.push(self.leaf.word()); v.join(" > ") }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Holds,
    /// a means with no defect: the unit's step
    OneMove { from: Place, to: Place },
    /// the subgoals in order carry out in this many own moves
    Needs { own_moves: u32 },
    No(Cause),
    Cut(CutWhy),
}

impl Verdict {
    pub fn word(&self) -> &'static str { match self { Verdict::Holds => "holds", Verdict::OneMove { .. } => "one_move", Verdict::Needs { .. } => "needs", Verdict::No(_) => "no", Verdict::Cut(_) => "cut" } }
    /// The own moves the verdict says (None for no and cut).
    pub fn cost(&self) -> Option<u32> { match self { Verdict::Holds => Some(0), Verdict::OneMove { .. } => Some(1), Verdict::Needs { own_moves } => Some(*own_moves), _ => None } }
    pub fn said(&self) -> bool { self.cost().is_some() }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status { Ok { cost: u32 }, No(Cause), Cut(CutWhy) }

/// One defect with the goals that would remove it (one per row of `alts`; none when the defect names no row, or an earlier defect of the means was no).
#[derive(Debug, Clone)]
pub struct DefectNode { pub defect: Defect, pub alts: Vec<Tree>, pub chosen: Option<usize>, pub skipped: bool, /** best first: the defect was never read (left in the heap) */ pub unread: bool }

#[derive(Debug, Clone)]
pub struct MeansNode { pub means: Means, pub defects: Vec<DefectNode>, pub status: Status, pub plan: Vec<(Place, Place)> }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats { pub goals: u64, pub means: u64, pub defects: u64, pub cut_limit: u64, pub cut_budget: u64, pub loops: u64, /** best first: defects read, defects left in the heap, defects dropped because their key was no better than a plan found */ pub read: u64, pub heap_left: u64, pub pruned: u64, /** goals expanded when the first plan was found (None: none was) */ pub first_plan: Option<u64>, /** plan 79.71 A: means whose own step still had a defect once the removals before it were played on the board */ pub reread_no: u64, /** two-step means made because no one-move means was free of defects */ pub far_made: u64 }

#[derive(Debug, Clone)]
pub struct Tree {
    pub goal: Goal,
    pub words: String,
    pub left: u32,
    pub depth: u32,
    pub means: Vec<MeansNode>,
    pub verdict: Verdict,
    /// the means the verdict rests on (an index into `means`)
    pub best: Option<usize>,
    /// the counts of the whole tree (set on the root only)
    pub stats: Stats,
    /// best first: the key the defect that made this goal had when it was read, and the place of that reading in the order (0 for a root); depth first: the order of expansion, no key
    pub read_key: Option<Key>,
    pub read_order: usize,
}

impl Tree {
    /// The plan of the verdict: the steps (from, to) in order, the other side passing between them.
    pub fn plan(&self) -> Vec<(Place, Place)> { self.best.map(|b| self.means[b].plan.clone()).unwrap_or_default() }
}

struct Ctx<'a, G: Game + Placed, J: Judge> { g: &'a G, judge: &'a J, prio: &'a dyn Priority, budget: u64, used: Cell<u64>, stats: RefCell<Stats>, order: Cell<usize>, first: Cell<Option<u64>> }

fn worse(a: &Cause, b: &Cause) -> bool { a.chain.len() > b.chain.len() }

fn grow<G: Game + Placed, J: Judge>(c: &Ctx<G, J>, s: &G::State, goal: &Goal, left: u32, depth: u32, path: &mut Vec<String>) -> Tree {
    let mut t = Tree { goal: goal.clone(), words: row_words(&goal.row), left, depth, means: vec![], verdict: Verdict::Holds, best: None, stats: Stats::default(), read_key: None, read_order: c.order.get() };
    c.order.set(c.order.get() + 1);
    c.stats.borrow_mut().goals += 1;
    let Some(sh) = shape(c.g, &goal.row) else { t.verdict = Verdict::Cut(CutWhy::Unread); return t };
    if holds(c.g, s, &sh, goal.except) { return t; }
    if left == 0 { c.stats.borrow_mut().cut_limit += 1; t.verdict = Verdict::Cut(CutWhy::Limit); return t; }
    let key = format!("{}~{:?}", t.words, goal.except);
    if path.contains(&key) { c.stats.borrow_mut().loops += 1; t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::Loop }); return t; }
    if c.used.get() >= c.budget { c.stats.borrow_mut().cut_budget += 1; t.verdict = Verdict::Cut(CutWhy::Budget); return t; }
    c.used.set(c.used.get() + 1);
    let ms = means_lazy(c.g, s, goal, left, false);
    let mut read: Vec<(Means, Vec<Defect>)> = ms.into_iter().map(|m| { let d = defects(c.g, s, goal, &m, c.judge); (m, d) }).collect();
    // the two-step means are made only where no one-move means is free of defects (plan 79.71 A)
    if left >= 2 && !read.iter().any(|(m, d)| d.is_empty() && matches!(m.how, How::Step)) {
        for m in means_lazy(c.g, s, goal, left, true).into_iter().filter(|m| matches!(m.how, How::Far { .. })) { let d = defects(c.g, s, goal, &m, c.judge); c.stats.borrow_mut().far_made += 1; read.push((m, d)); }
    }
    if read.is_empty() { t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::NoMeans }); return t; }
    c.stats.borrow_mut().means += read.len() as u64;
    let view: Vec<MeansRead> = read.iter().map(|(m, d)| MeansRead { how: m.how, defects: d.iter().map(|x| x.kind).collect() }).collect();
    let order = c.prio.order(goal, &view);
    path.push(key);
    let mut read: Vec<Option<(Means, Vec<Defect>)>> = read.into_iter().map(Some).collect();
    for i in order {
        let (m, d) = read[i].take().expect("a permutation");
        c.stats.borrow_mut().defects += d.len() as u64;
        let node = grow_means(c, s, goal, m, d, left, depth, path);
        if depth == 0 && c.first.get().is_none() && matches!(node.status, Status::Ok { .. }) { c.first.set(Some(c.used.get())); }
        t.means.push(node);
    }
    path.pop();
    // the verdict: the cheapest means that is carried out; else cut where any was cut; else no, with the cause of the first means
    let mut best: Option<usize> = None;
    for (i, mn) in t.means.iter().enumerate() { if let Status::Ok { cost } = mn.status { if best.is_none_or(|b| matches!(t.means[b].status, Status::Ok { cost: bc } if cost < bc)) { best = Some(i); } } }
    t.best = best;
    t.verdict = match best {
        Some(b) => {
            let mn = &t.means[b];
            let Status::Ok { cost } = mn.status else { unreachable!() };
            if mn.defects.is_empty() && matches!(mn.means.how, How::Step) { Verdict::OneMove { from: mn.means.from, to: mn.means.stop } } else { Verdict::Needs { own_moves: cost } }
        }
        None => match t.means.iter().find_map(|m| if let Status::Cut(w) = m.status { Some(w) } else { None }) {
            Some(w) => Verdict::Cut(w),
            None => { let first = t.means.iter().find_map(|m| if let Status::No(c) = &m.status { Some(c.clone()) } else { None }).expect("every means is no"); Verdict::No(first) }
        },
    };
    t
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn grow_means<G: Game + Placed, J: Judge>(c: &Ctx<G, J>, s: &G::State, goal: &Goal, m: Means, ds: Vec<Defect>, left: u32, depth: u32, path: &mut Vec<String>) -> MeansNode {
    let own: u32 = if matches!(m.how, How::Stay { .. }) { 0 } else { 1 };
    let mut spent = own;
    let mut plan: Vec<(Place, Place)> = vec![];
    let mut nodes: Vec<DefectNode> = vec![];
    let status;
    let mut dead = false;
    let mut cut: Option<CutWhy> = None;
    let mut cause: Option<Cause> = None;
    // PLAN 79.71 A: every defect's goals are read on the board the removals before it leave
    let mut cur = s.clone();
    let had_defects = !ds.is_empty();
    for d in ds {
        let mut dn = DefectNode { defect: d, alts: vec![], chosen: None, skipped: false, unread: false };
        if dead { dn.skipped = true; nodes.push(dn); continue; }
        let room = left.saturating_sub(spent);
        for alt in dn.defect.alts.clone() { dn.alts.push(grow(c, &cur, &alt, room, depth + 1, path)); }
        // the alternative that is carried out in the fewest own moves, in the order of the rows, whose steps can be made on this board
        let mut order: Vec<usize> = (0..dn.alts.len()).filter(|&i| dn.alts[i].verdict.cost().is_some()).collect();
        order.sort_by_key(|&i| (dn.alts[i].verdict.cost().expect("said"), i));
        let mut pick: Option<usize> = None;
        let mut next: Option<G::State> = None;
        for i in order { if let Some(nb) = play_plan(c.g, &cur, goal.side, &dn.alts[i].plan()) { pick = Some(i); next = Some(nb); break; } }
        dn.chosen = pick;
        match pick {
            Some(p) => {
                spent += dn.alts[p].verdict.cost().expect("said");
                plan.extend(dn.alts[p].plan());
                cur = next.expect("a board");
            }
            None => {
                if let Some(w) = dn.alts.iter().find_map(|a| if let Verdict::Cut(w) = a.verdict { Some(w) } else { None }) { if cut.is_none() { cut = Some(w); } }
                else {
                    // every alternative is no (or there is none): the means is dead, the cause is read down the first alternative that is no
                    let below = dn.alts.iter().find_map(|a| if let Verdict::No(cs) = &a.verdict { Some(cs.clone()) } else { None });
                    let mut ch = vec![(dn.defect.kind, dn.defect.at.clone())];
                    let leaf = match below { Some(cs) => { ch.extend(cs.chain.iter().cloned()); cs.leaf } None => Leaf::NoRemedy };
                    let cs = Cause { chain: ch, leaf };
                    if cause.as_ref().is_none_or(|old| worse(old, &cs)) { cause = Some(cs); }
                    dead = true;
                }
            }
        }
        nodes.push(dn);
    }
    // the means' own step read again on the board the removals leave: what still stands against it is a defect of the plan
    let remaining = if !dead && cut.is_none() && had_defects { reread(c.g, &cur, goal, &m, c.judge) } else { vec![] };
    if !remaining.is_empty() {
        c.stats.borrow_mut().reread_no += 1;
        status = Status::No(Cause { chain: vec![(DefectKind::NotMended, remaining[0].at.clone())], leaf: Leaf::NoRemedy });
    }
    else if dead { status = Status::No(cause.expect("a cause")); }
    else if let Some(w) = cut { status = Status::Cut(w); }
    else {
        // the final step: where the unit stops (a stay has none)
        match m.how { How::Step => plan.push((m.from, m.stop)), How::Far { via } => plan.push((via, m.stop)), How::Stay { .. } => {} }
        status = Status::Ok { cost: spent };
    }
    MeansNode { means: m, defects: nodes, status, plan }
}

/// THE TREE OF A GOAL (see the header).
pub fn expand<G: Game + Placed, J: Judge>(g: &G, state: &G::State, goal: &Goal, prio: &dyn Priority, judge: &J, limits: Limits) -> Tree {
    let c = Ctx { g, judge, prio, budget: limits.nodes, used: Cell::new(0), stats: RefCell::new(Stats::default()), order: Cell::new(0), first: Cell::new(None) };
    // the side that wants the row moves; the other side's turn is passed (the same ground as arrival)
    let start = if g.mover(state) == Some(goal.side) { Some(state.clone()) } else { g.pass(state) };
    let mut t = match start {
        Some(s0) => grow(&c, &s0, goal, limits.k, 0, &mut vec![]),
        None => Tree { goal: goal.clone(), words: row_words(&goal.row), left: limits.k, depth: 0, means: vec![], verdict: Verdict::Cut(CutWhy::NoPass), best: None, stats: Stats::default(), read_key: None, read_order: 0 },
    };
    t.stats = *c.stats.borrow();
    t.stats.first_plan = c.first.get();
    t
}

/// The state the tree reads from: the side of the goal to move (None: the game has no pass).
pub fn start_of<G: Game + Placed>(g: &G, state: &G::State, side: Role) -> Option<G::State> { if g.mover(state) == Some(side) { Some(state.clone()) } else { g.pass(state) } }

// ------------------------------------------------------------------------------------------------------------------------------ replay: mended is not assumed

/// The plan played on the counterfactual boards, every step's defects read again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    /// the moves' names in order (the game's own), as far as the plan could be played
    pub names: Vec<String>,
    /// whether every step could be made on the board the earlier steps made
    pub playable: bool,
    /// per step played: the defects read again on the board it was made on
    pub reread: Vec<Vec<DefectKind>>,
    /// whether the goal's row holds after the plan (None: the plan could not be played to its end)
    pub goal_holds: Option<bool>,
}

impl Replay {
    /// How many steps differ from what the tree said (a step that cannot be made, a step with a defect now), and one more where the goal does not hold at the end.
    pub fn differences(&self) -> u32 { (!self.playable) as u32 + self.reread.iter().filter(|r| !r.is_empty()).count() as u32 + (self.goal_holds == Some(false)) as u32 }
}

pub fn replay<G: Game + Placed, J: Judge>(g: &G, state: &G::State, goal: &Goal, plan: &[(Place, Place)], judge: &J) -> Replay {
    let n = names(g);
    let side = goal.side;
    let mut r = Replay { names: vec![], playable: true, reread: vec![], goal_holds: None };
    let Some(mut s) = start_of(g, state, side) else { r.playable = false; return r };
    for &(from, to) in plan {
        if g.mover(&s) != Some(side) { match g.pass(&s) { Some(x) => s = x, None => { r.playable = false; return r } } }
        let Some(kind) = g.kind_at(&s, from) else { r.playable = false; return r };
        let ds = step_defects(g, &n, &s, side, kind, from, to, from, &[], &[], &[], judge);
        r.reread.push(ds.iter().map(|d| d.kind).collect());
        let Some(m) = g.find_step(&s, from, to) else { r.playable = false; return r };
        r.names.push(g.move_name(&s, &m));
        s = g.apply(&s, &m);
    }
    if g.mover(&s) != Some(side) { if let Some(x) = g.pass(&s) { s = x; } }
    r.goal_holds = Some(row_holds(g, &s, &goal.row, goal.except));
    r
}

// ------------------------------------------------------------------------------------------------------------------------------ best first: one heap of open defects (part B amended, part C's key)

use std::collections::BinaryHeap;

/// How the tree is expanded: DEPTH FIRST (the first build: each goal's means in the order of the priority, each defect's goals at once) or BEST FIRST (the amendment: the open defects of every goal of every root wait in ONE heap; the one with the greatest key is read next,
/// whichever goal it belongs to). The two make the same tree where the budget does not cut; at equal budget they are compared in the measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode { DepthFirst, BestFirst }

/// One reading in the order of reading (best first): the goal it belongs to, the defect, the key it had when it was read, the stake of its root and the own moves of the cheapest plan through it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadLog { pub order: usize, pub end: usize, pub goal: String, pub defect: DefectKind, pub stake: Stake, pub moves: u32 }

/// What `expand_ends` returns: the trees (per end, per goal of the end), the log of the readings in order and the counts of the whole.
#[derive(Debug, Clone)]
pub struct Forest { pub ends: Vec<Vec<Tree>>, pub log: Vec<ReadLog>, pub stats: Stats, /** what the reading asked of the memory and what it held (plan 79.74 B) */ pub read: ReadStats }

const INF: u32 = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gs { Holds, Unexpanded, Expanded, CutLimit, Loop, NoMeans, Unread }

struct Gn { goal: Goal, key: String, left: u32, depth: u32, parent: Option<usize>, end: usize, state: Gs, means: Vec<usize>, read_key: Option<Key>, read_order: usize, eid: Option<EntryId>, verdict: Option<EntryId> }
struct Mn { g: usize, means: Means, own: u32, defects: Vec<usize>, dead: Option<Cause>, over: bool, eid: Option<EntryId> }
struct Dn { m: usize, defect: Defect, alts: Vec<usize>, read: bool, lb0: u32, eid: Option<EntryId> }
struct Item(Key, u64, usize);
impl PartialEq for Item { fn eq(&self, o: &Item) -> bool { self.cmp(o) == std::cmp::Ordering::Equal } }
impl Eq for Item {}
impl PartialOrd for Item { fn partial_cmp(&self, o: &Item) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl Ord for Item { fn cmp(&self, o: &Item) -> std::cmp::Ordering { self.0.cmp(&o.0).then(o.1.cmp(&self.1)) } }

struct Arena<'a, G: Game + Placed, J: Judge> {
    g: &'a G, judge: &'a J, prio: &'a dyn Priority, board: &'a Static, mem: &'a mut WorkingMemory, rd: ReadStats, s: G::State, gn: Vec<Gn>, mn: Vec<Mn>, dn: Vec<Dn>, ends: Vec<Vec<usize>>,
    used: u64, budget: u64, stats: Stats, seq: u64, reads: usize, heap: BinaryHeap<Item>, first: Vec<Option<u64>>, log: Vec<ReadLog>,
}

fn add(a: u32, b: u32) -> u32 { (a + b).min(INF) }

impl<'a, G: Game + Placed, J: Judge> Arena<'a, G, J> {
    fn lb_g(&self, i: usize) -> u32 {
        match self.gn[i].state {
            Gs::Holds => 0,
            Gs::Unexpanded => 1,
            Gs::Expanded => self.gn[i].means.iter().map(|&m| self.lb_m(m)).min().unwrap_or(INF),
            _ => INF,
        }
    }
    fn lb_m(&self, m: usize) -> u32 {
        let n = &self.mn[m];
        if n.dead.is_some() || n.over { return INF; }
        n.defects.iter().fold(n.own, |a, &d| add(a, self.lb_d(d)))
    }
    fn lb_d(&self, d: usize) -> u32 {
        let n = &self.dn[d];
        if !n.read { return n.lb0; }
        n.alts.iter().map(|&a| self.lb_g(a)).min().unwrap_or(INF)
    }
    fn exact_g(&self, i: usize) -> Option<u32> {
        match self.gn[i].state {
            Gs::Holds => Some(0),
            Gs::Expanded => self.gn[i].means.iter().filter_map(|&m| self.exact_m(m)).min(),
            _ => None,
        }
    }
    fn exact_m(&self, m: usize) -> Option<u32> {
        let n = &self.mn[m];
        if n.dead.is_some() || n.over { return None; }
        let mut c = n.own;
        for &d in &n.defects { c += self.exact_d(d)?; }
        // plan 79.71 A: a plan that cannot be played on the boards its steps make, or whose own step still has a defect there, is not a plan
        if !n.defects.is_empty() { return self.plan_m(m).map(|p| p.len() as u32); }
        Some(c)
    }
    /// The exact plan of a goal (None where it is not exactly known).
    fn plan_g(&self, i: usize) -> Option<Vec<(Place, Place)>> {
        match self.gn[i].state {
            Gs::Holds => Some(vec![]),
            Gs::Expanded => {
                let mut best: Option<(u32, usize)> = None;
                for &m in &self.gn[i].means { if let Some(c) = self.exact_m(m) { if best.is_none_or(|b| c < b.0) { best = Some((c, m)); } } }
                self.plan_m(best?.1)
            }
            _ => None,
        }
    }
    /// The exact plan of a means: every defect's goal (the cheapest whose steps can be made on the board the earlier ones leave), then the means' own step, read again on that board.
    fn plan_m(&self, m: usize) -> Option<Vec<(Place, Place)>> {
        let n = &self.mn[m];
        let goal = &self.gn[n.g].goal;
        let mut cur = self.s.clone();
        let mut plan: Vec<(Place, Place)> = vec![];
        for &d in &n.defects {
            let dn = &self.dn[d];
            if !dn.read { return None; }
            let mut order: Vec<(u32, usize)> = dn.alts.iter().enumerate().filter_map(|(k, &a)| self.exact_g(a).map(|c| (c, k))).collect();
            order.sort();
            let mut done = false;
            for (_, k) in order {
                let Some(p) = self.plan_g(dn.alts[k]) else { continue };
                if let Some(nb) = play_plan(self.g, &cur, goal.side, &p) { cur = nb; plan.extend(p); done = true; break; }
            }
            if !done { return None; }
        }
        if !n.defects.is_empty() && !reread(self.g, &cur, goal, &n.means, self.judge).is_empty() { return None; }
        match n.means.how { How::Step => plan.push((n.means.from, n.means.stop)), How::Far { via } => plan.push((via, n.means.stop)), How::Stay { .. } => {} }
        Some(plan)
    }
    fn exact_d(&self, d: usize) -> Option<u32> {
        let n = &self.dn[d];
        if !n.read { return None; }
        n.alts.iter().filter_map(|&a| self.exact_g(a)).min()
    }
    /// What is above a goal on the chain: the other goals of its end if it is a root, else the own moves of the means it serves, the lower bounds of that means' other defects and what is above that means' goal.
    fn ctx(&self, i: usize) -> u32 {
        match self.gn[i].parent {
            None => self.ends[self.gn[i].end].iter().filter(|&&x| x != i).fold(0, |a, &x| add(a, if x < self.gn.len() { self.lb_g(x) } else { 1 })),
            Some(d) => {
                let m = self.dn[d].m;
                let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
                add(add(self.ctx(self.mn[m].g), self.mn[m].own), sib)
            }
        }
    }
    fn root_stake(&self, i: usize) -> Stake { let mut c = i; while let Some(d) = self.gn[c].parent { c = self.mn[self.dn[d].m].g; } self.gn[c].goal.stake }
    fn open(&self, d: usize) -> OpenDefect {
        let m = self.dn[d].m;
        let g = self.mn[m].g;
        let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
        let moves = add(add(add(self.ctx(g), self.mn[m].own), sib), self.lb_d(d));
        OpenDefect { kind: self.dn[d].defect.kind, alts: self.dn[d].defect.alts.len(), stake: self.root_stake(g), moves, depth: self.gn[g].depth }
    }
    fn push(&mut self, d: usize) {
        let o = self.open(d);
        if o.moves >= INF { return; }
        let k = self.prio.key(&o);
        self.seq += 1;
        self.heap.push(Item(k, self.seq, d));
    }
    
    /// Make a goal node; a goal that holds, is over the limit or is a loop is settled at once, any other is expanded (its means listed, their defects read from the game and put in the heap) while the budget lasts.
    fn make_goal(&mut self, goal: Goal, left: u32, parent: Option<usize>, end: usize, read_key: Option<Key>, read_order: usize) -> usize {
        let depth = parent.map(|d| self.gn[self.mn[self.dn[d].m].g].depth + 1).unwrap_or(0);
        let key = format!("{}~{:?}", row_words(&goal.row), goal.except);
        let sh = shape(self.g, &goal.row);
        self.stats.goals += 1;
        // the goal as an entry of the memory; a goal that needs itself is a cycle among the entries, asked of the memory
        let eid = goal_id(self.mem, self.g, self.board, &goal).ok().map(|x| x.0);
        let mut chain: Vec<EntryId> = vec![];
        let mut up = parent;
        while let Some(d) = up { let pg = self.mn[self.dn[d].m].g; if let Some(pe) = self.gn[pg].eid { chain.push(pe); } up = self.gn[pg].parent; }
        let circular = match eid { Some(e) => self.mem.ask(e, &chain), None => false };
        if circular { if let Some(e) = eid { self.mem.mark_circular(e); } self.rd.circular += 1; }
        let state = if sh.is_none() { Gs::Unread } else if holds(self.g, &self.s, sh.as_ref().expect("a shape"), goal.except) { Gs::Holds }
            else if left == 0 { self.stats.cut_limit += 1; Gs::CutLimit }
            else if circular { self.stats.loops += 1; Gs::Loop }
            else if self.used >= self.budget { self.stats.cut_budget += 1; Gs::Unexpanded }
            else { Gs::Unexpanded };
        let i = self.gn.len();
        let expand_now = state == Gs::Unexpanded && self.used < self.budget;
        self.gn.push(Gn { goal, key, left, depth, parent, end, state, means: vec![], read_key, read_order, eid, verdict: None });
        if expand_now { self.open_goal(i); }
        i
    }

    fn open_goal(&mut self, i: usize) {
        self.used += 1;
        let goal = self.gn[i].goal.clone();
        let left = self.gn[i].left;
        // the means and their defects are read THROUGH THE MEMORY (plan 79.74 B): a goal met again is read once, a marked entry is read again
        let (_, rms) = read_goal(self.mem, &mut self.rd, self.g, self.board, &self.s, &goal, left, self.judge).expect("the memory reads a goal");
        let mut read: Vec<(Means, Vec<Defect>, Option<EntryId>, Vec<Option<EntryId>>)> = rms.into_iter().map(|r| (r.means, r.defects.iter().map(|d| d.1.clone()).collect(), Some(r.id), r.defects.iter().map(|d| Some(d.0)).collect())).collect();
        // the two-step means are made only where no one-move means is free of defects (plan 79.71 A); they are not kept in the memory (debt)
        if left >= 2 && !read.iter().any(|(m, d, _, _)| d.is_empty() && matches!(m.how, How::Step)) {
            for m in means_lazy(self.g, &self.s, &goal, left, true).into_iter().filter(|m| matches!(m.how, How::Far { .. })) { let d = defects(self.g, &self.s, &goal, &m, self.judge); self.stats.far_made += 1; let n = d.len(); read.push((m, d, None, vec![None; n])); }
        }
        if read.is_empty() { self.gn[i].state = Gs::NoMeans; return; }
        self.stats.means += read.len() as u64;
        let view: Vec<MeansRead> = read.iter().map(|(m, d, _, _)| MeansRead { how: m.how, defects: d.iter().map(|x| x.kind).collect() }).collect();
        let order = self.prio.order(&goal, &view);
        let mut read: Vec<Option<(Means, Vec<Defect>, Option<EntryId>, Vec<Option<EntryId>>)>> = read.into_iter().map(Some).collect();
        let mut made: Vec<usize> = vec![];
        for o in order {
            let (m, ds, meid, deids) = read[o].take().expect("a permutation");
            let own: u32 = if matches!(m.how, How::Stay { .. }) { 0 } else { 1 };
            let mi = self.mn.len();
            let mut dead: Option<Cause> = None;
            let mut dis: Vec<usize> = vec![];
            let mut sum = own;
            self.stats.defects += ds.len() as u64;
            for (di, d) in ds.into_iter().enumerate() {
                let lb0 = if d.alts.is_empty() { INF } else if d.alts.iter().any(|a| row_holds(self.g, &self.s, &a.row, a.except)) { 0 } else { 1 };
                if dead.is_none() && d.alts.is_empty() { dead = Some(Cause { chain: vec![(d.kind, d.at.clone())], leaf: Leaf::NoRemedy }); }
                sum = add(sum, lb0);
                dis.push(self.dn.len());
                self.dn.push(Dn { m: mi, defect: d, alts: vec![], read: false, lb0, eid: deids.get(di).copied().flatten() });
            }
            let over = dead.is_none() && sum > left;
            self.mn.push(Mn { g: i, means: m, own, defects: dis, dead, over, eid: meid });
            made.push(mi);
        }
        self.gn[i].means = made.clone();
        self.gn[i].state = Gs::Expanded;
        for m in made {
            if self.mn[m].dead.is_some() || self.mn[m].over { continue; }
            for d in self.mn[m].defects.clone() { self.push(d); }
        }
    }

    /// Read one open defect: the goals that would remove it are made (and expanded while the budget lasts).
    fn read_defect(&mut self, d: usize, key: Key) {
        let m = self.dn[d].m;
        let g = self.mn[m].g;
        let sib = self.mn[m].defects.iter().filter(|&&x| x != d).fold(0, |a, &x| add(a, self.lb_d(x)));
        let room = self.gn[g].left.saturating_sub(self.mn[m].own).saturating_sub(sib);
        let end = self.gn[g].end;
        let order = self.reads + 1;
        self.reads += 1;
        self.stats.read += 1;
        self.dn[d].read = true;
        self.log.push(ReadLog { order, end, goal: row_words(&self.gn[g].goal.row), defect: self.dn[d].defect.kind, stake: key.stake, moves: key.moves });
        let alts = self.dn[d].defect.alts.clone();
        let mut made = vec![];
        for a in alts { made.push(self.make_goal(a, room, Some(d), end, Some(key), order)); }
        self.dn[d].alts = made;
    }

    /// The verdict of every goal as an entry (plan 79.74 B): it depends on the goal, its means, their defects and the verdicts of the goals that remove them; what fell in the memory since the last reading is marked and is set right here.
    fn write_verdicts(&mut self) {
        for i in (0..self.gn.len()).rev() {
            let Some(eid) = self.gn[i].eid else { continue };
            let cost: i64 = match self.exact_g(i) { Some(c) => c as i64, None => if matches!(self.gn[i].state, Gs::CutLimit | Gs::Unexpanded | Gs::Unread) { -2 } else { -1 } };
            let mut deps = vec![eid];
            for &m in &self.gn[i].means {
                if let Some(me) = self.mn[m].eid { deps.push(me); }
                for &d in &self.mn[m].defects {
                    if let Some(de) = self.dn[d].eid { deps.push(de); }
                    for &a in &self.dn[d].alts { if self.gn[a].state != Gs::Loop { if let Some(v) = self.gn[a].verdict { deps.push(v); } } }
                }
            }
            let goal = self.gn[i].goal.clone();
            self.gn[i].verdict = write_verdict(self.mem, &goal, cost, &deps).ok();
        }
    }

    fn end_cost(&self, e: usize) -> Option<u32> { let mut c = 0; for &g in &self.ends[e] { c += self.exact_g(g)?; } Some(c) }

    fn run(&mut self) {
        while let Some(Item(k, _, d)) = self.heap.pop() {
            if self.dn[d].read { continue; }
            let m = self.dn[d].m;
            if self.mn[m].dead.is_some() || self.mn[m].over { continue; }
            let o = self.open(d);
            if o.moves >= INF { continue; }
            let kf = self.prio.key(&o);
            // the key only ever gets worse as the chain above is read: a key worse than the one it was put with goes back
            if kf < k { self.seq += 1; self.heap.push(Item(kf, self.seq, d)); continue; }
            // a plan already found for its end that this chain cannot beat: dropped, counted
            let end = self.gn[self.mn[m].g].end;
            if let Some(c) = self.end_cost(end) { if o.moves >= c { self.stats.pruned += 1; continue; } }
            if self.used >= self.budget { self.seq += 1; let sq = self.seq; self.heap.push(Item(kf, sq, d)); break; }
            self.read_defect(d, kf);
            for r in 0..self.ends.len() {
                let roots = self.ends[r].clone();
                for g in roots { if self.first[g].is_none() && self.exact_g(g).is_some() { self.first[g] = Some(self.used); } }
            }
        }
        // what is left in the heap: unread defects of chains still alive
        let left: Vec<usize> = self.heap.iter().map(|it| it.2).collect();
        self.stats.heap_left = left.into_iter().filter(|&d| { let m = self.dn[d].m; !self.dn[d].read && self.mn[m].dead.is_none() && !self.mn[m].over && self.open(d).moves < INF }).count() as u64;
    }

    // ---- the tree out of the arena

    fn build_g(&self, i: usize) -> Tree {
        let n = &self.gn[i];
        let mut t = Tree { goal: n.goal.clone(), words: row_words(&n.goal.row), left: n.left, depth: n.depth, means: vec![], verdict: Verdict::Holds, best: None, stats: Stats::default(), read_key: n.read_key, read_order: n.read_order };
        match n.state {
            Gs::Holds => {}
            Gs::CutLimit => t.verdict = Verdict::Cut(CutWhy::Limit),
            Gs::Unread => t.verdict = Verdict::Cut(CutWhy::Unread),
            Gs::Loop => t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::Loop }),
            Gs::NoMeans => t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::NoMeans }),
            Gs::Unexpanded => t.verdict = Verdict::Cut(CutWhy::Budget),
            Gs::Expanded => { t.means = n.means.iter().map(|&m| self.build_m(m)).collect(); conclude(&mut t); }
        }
        t
    }

    fn build_m(&self, m: usize) -> MeansNode {
        let n = &self.mn[m];
        let mut nodes: Vec<DefectNode> = vec![];
        let (mut spent, mut plan) = (n.own, vec![]);
        let mut cut: Option<CutWhy> = if n.over { Some(CutWhy::Limit) } else { None };
        let mut cause: Option<Cause> = n.dead.clone();
        for &d in &n.defects {
            let dn = &self.dn[d];
            let mut node = DefectNode { defect: dn.defect.clone(), alts: vec![], chosen: None, skipped: false, unread: false };
            if n.dead.is_some() || n.over { node.skipped = !dn.defect.alts.is_empty() || n.over; nodes.push(node); continue; }
            if !dn.read { node.unread = true; if cut.is_none() { cut = Some(CutWhy::Heap); } nodes.push(node); continue; }
            node.alts = dn.alts.iter().map(|&a| self.build_g(a)).collect();
            let mut pick: Option<usize> = None;
            for (i, a) in node.alts.iter().enumerate() { if let Some(co) = a.verdict.cost() { if pick.is_none_or(|p| co < node.alts[p].verdict.cost().expect("said")) { pick = Some(i); } } }
            node.chosen = pick;
            match pick {
                Some(p) => { spent += node.alts[p].verdict.cost().expect("said"); plan.extend(node.alts[p].plan()); }
                None => {
                    if let Some(w) = node.alts.iter().find_map(|a| if let Verdict::Cut(w) = a.verdict { Some(w) } else { None }) { if cut.is_none() { cut = Some(w); } }
                    else {
                        let below = node.alts.iter().find_map(|a| if let Verdict::No(cs) = &a.verdict { Some(cs.clone()) } else { None });
                        let mut ch = vec![(node.defect.kind, node.defect.at.clone())];
                        let leaf = match below { Some(cs) => { ch.extend(cs.chain.iter().cloned()); cs.leaf } None => Leaf::NoRemedy };
                        let cs = Cause { chain: ch, leaf };
                        if cause.as_ref().is_none_or(|old| worse(old, &cs)) { cause = Some(cs); }
                    }
                }
            }
            nodes.push(node);
        }
        // plan 79.71 A (best first): the plan of the means is made on the boards its steps leave and the means' own step read again there
        let mut exact_plan: Option<Vec<(Place, Place)>> = None;
        if cause.is_none() && cut.is_none() && !n.defects.is_empty() {
            match self.plan_m(m) { Some(p) => exact_plan = Some(p), None => cause = Some(Cause { chain: vec![(DefectKind::NotMended, vec![n.means.from])], leaf: Leaf::NoRemedy }) }
        }
        let status = if let Some(c) = cause { Status::No(c) } else if let Some(w) = cut { Status::Cut(w) } else {
            if let Some(p) = exact_plan { spent = p.len() as u32; plan = p; }
            else { match n.means.how { How::Step => plan.push((n.means.from, n.means.stop)), How::Far { via } => plan.push((via, n.means.stop)), How::Stay { .. } => {} } }
            Status::Ok { cost: spent }
        };
        MeansNode { means: n.means, defects: nodes, status, plan }
    }
}

/// THE VERDICT of a goal from its means (the one rule of both modes): the cheapest means that is carried out; else cut where any was cut; else no, with the cause of the first means.
fn conclude(t: &mut Tree) {
    let mut best: Option<usize> = None;
    for (i, mn) in t.means.iter().enumerate() { if let Status::Ok { cost } = mn.status { if best.is_none_or(|b| matches!(t.means[b].status, Status::Ok { cost: bc } if cost < bc)) { best = Some(i); } } }
    t.best = best;
    t.verdict = match best {
        Some(b) => {
            let mn = &t.means[b];
            let Status::Ok { cost } = mn.status else { unreachable!() };
            if mn.defects.is_empty() && matches!(mn.means.how, How::Step) { Verdict::OneMove { from: mn.means.from, to: mn.means.stop } } else { Verdict::Needs { own_moves: cost } }
        }
        None => match t.means.iter().find_map(|m| if let Status::Cut(w) = m.status { Some(w) } else { None }) {
            Some(w) => Verdict::Cut(w),
            None => { let first = t.means.iter().find_map(|m| if let Status::No(c) = &m.status { Some(c.clone()) } else { None }).expect("every means is no"); Verdict::No(first) }
        },
    };
}

/// THE ROOTS OF A POSITION, EXPANDED TOGETHER (see the header). `ends`: alternatives (the imagined ends); each is a list of goals that must ALL hold (the lacks of one end), every goal with the stake the caller gave. Depth first: each goal alone, the budget `limits.nodes` shared out equally. Best first: one heap for the open defects of every goal of every end, the
/// budget shared; the reading stops when the heap is empty, the budget is spent, or what is left cannot beat a plan found for its end (counted: `Stats::pruned`, `Stats::heap_left`).
pub fn expand_ends<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, ends: &[Vec<Goal>], mode: Mode, prio: &dyn Priority, judge: &J, limits: Limits, mem: &mut WorkingMemory) -> Forest {
    let total: usize = ends.iter().map(|e| e.len()).sum::<usize>().max(1);
    if mode == Mode::DepthFirst {
        let each = Limits { k: limits.k, nodes: (limits.nodes / total as u64).max(1) };
        let trees: Vec<Vec<Tree>> = ends.iter().map(|e| e.iter().map(|goal| expand(g, state, goal, prio, judge, each)).collect()).collect();
        let mut st = Stats::default();
        for t in trees.iter().flatten() { st.goals += t.stats.goals; st.means += t.stats.means; st.defects += t.stats.defects; st.cut_limit += t.stats.cut_limit; st.cut_budget += t.stats.cut_budget; st.loops += t.stats.loops; }
        return Forest { ends: trees, log: vec![], stats: st, read: ReadStats::default() };
    }
    let none = |reason: CutWhy| Forest { ends: ends.iter().map(|e| e.iter().map(|goal| Tree { goal: goal.clone(), words: row_words(&goal.row), left: limits.k, depth: 0, means: vec![], verdict: Verdict::Cut(reason), best: None, stats: Stats::default(), read_key: None, read_order: 0 }).collect()).collect(), log: vec![], stats: Stats::default(), read: ReadStats::default() };
    let Some(&side) = ends.iter().flatten().map(|goal| &goal.side).next() else { return none(CutWhy::NoPass) };
    let Some(s0) = start_of(g, state, side) else { return none(CutWhy::NoPass) };
    let mut a = Arena { g, judge, prio, board, mem, rd: ReadStats::default(), s: s0, gn: vec![], mn: vec![], dn: vec![], ends: vec![], used: 0, budget: limits.nodes, stats: Stats::default(), seq: 0, reads: 0, heap: BinaryHeap::new(), first: vec![], log: vec![] };
    // the roots first (so that what is above a defect is known), then the reading
    // the roots are made first, in order: their indices are 0, 1, 2, ... (a root's expansion makes no goal node)
    let mut n = 0usize;
    a.ends = ends.iter().map(|e| { let r: Vec<usize> = (n..n + e.len()).collect(); n += e.len(); r }).collect();
    a.first = vec![None; n];
    for (e, goals) in ends.iter().enumerate() { for goal in goals { a.make_goal(goal.clone(), limits.k, None, e, None, 0); } }
    for r in 0..a.ends.len() { for g in a.ends[r].clone() { if a.exact_g(g).is_some() { a.first[g] = Some(a.used); } } }
    a.run();
    a.write_verdicts();
    let read = a.rd;
    let mut st = a.stats;
    let trees: Vec<Vec<Tree>> = a.ends.iter().map(|goals| goals.iter().map(|&i| { let mut t = a.build_g(i); t.stats = Stats { first_plan: a.first[i], ..st }; t }).collect()).collect();
    st.first_plan = a.first.iter().flatten().min().copied();
    Forest { ends: trees, log: a.log, stats: st, read }
}

/// One goal, best first (the one-root case of `expand_ends`).
pub fn expand_best<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, goal: &Goal, prio: &dyn Priority, judge: &J, limits: Limits, mem: &mut WorkingMemory) -> Tree {
    expand_ends(g, board, state, &[vec![goal.clone()]], Mode::BestFirst, prio, judge, limits, mem).ends.remove(0).remove(0)
}

// ------------------------------------------------------------------------------------------------------------------------------ the other side (part D)

/// One veto: after own move number `stage` of the plan the other side has a one-move means (`mv`) of making the `row` fail; `made` is what the plan's next step (or the goal's row at the end) then lacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Veto { pub stage: usize, pub mv: String, pub row: String, pub made: Vec<DefectKind>, pub theirs: Vec<DefectKind>, pub row_lost: bool, pub answer: Option<String>, pub answered: bool }

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Vetoes { pub list: Vec<Veto>, pub rows_read: usize, pub unconfirmed: usize }

impl Vetoes { pub fn word(&self) -> &'static str { if self.list.is_empty() { "no_veto_found" } else { "vetoes" } } }

/// THE OTHER SIDE'S VETOES (see the header). Only for a tree whose verdict is one move or needs; the plan is replayed with the other side passing, and after each own move the other side is asked, from its side, for one-move means of the rows that would break the plan.
pub fn vetoes<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, tree: &Tree, judge: &J, limits: Limits) -> Vetoes {
    let mut out = Vetoes::default();
    let plan = tree.plan();
    if !matches!(tree.verdict, Verdict::OneMove { .. } | Verdict::Needs { .. }) || plan.is_empty() { return out; }
    let n = names(g);
    let side = tree.goal.side;
    let foe = g.other(side);
    let prio = FewestOwnMoves;
    let Some(mut s) = start_of(g, state, side) else { return out };
    for stage in 0..plan.len() {
        if g.mover(&s) != Some(side) { match g.pass(&s) { Some(x) => s = x, None => return out } }
        let (from, to) = plan[stage];
        let Some(m) = g.find_step(&s, from, to) else { return out };
        let kind = g.kind_at(&s, from).expect("a unit stands there");
        let after = g.apply(&s, &m);
        // the rows that would break the plan, said as rows of the other side's goals
        let mut rows: Vec<(Lit, Option<(Place, Place, Kind)>)> = vec![];
        let next = plan.get(stage + 1).copied();
        match next {
            Some((nfrom, nto)) => {
                let k2 = g.kind_at(&after, nfrom).unwrap_or(kind);
                for l in board.board().common_lines(nfrom, nto) { for q in board.board().strictly_between(l, nfrom, nto) { if !g.cells(&after).iter().any(|c| c.2 == q) { rows.push((lit_of(UNIT, false, &[n.roles[foe].as_str(), "?k", n.places[q as usize].as_str()]), Some((nfrom, nto, k2)))); } } }
                rows.push((bear_row(&n, foe, nto), Some((nfrom, nto, k2))));
                rows.push((lit_of(UNIT, true, &[n.roles[side].as_str(), n.kinds[k2 as usize].as_str(), n.places[nfrom as usize].as_str()]), Some((nfrom, nto, k2))));
            }
            None => rows.push((lit_of(UNIT, true, &[n.roles[side].as_str(), n.kinds[kind as usize].as_str(), n.places[to as usize].as_str()]), None)),
        }
        for (row, step) in rows {
            out.rows_read += 1;
            let goal_them = Goal::new(foe, row.clone());
            if holds(g, &after, &shape(g, &row).expect("a row read"), None) && step.is_some() && !row.neg {
                // the row holds already: it is a defect of the plan now, not a veto (the tree read it)
                continue;
            }
            for mn in means(g, &after, &goal_them, 1) {
                // a one-move means (the step is made as the game has it); what stands against it from ITS side is said, it does not stop a veto
                if !matches!(mn.how, How::Step) { continue; }
                let theirs: Vec<DefectKind> = defects(g, &after, &goal_them, &mn, judge).iter().map(|d| d.kind).collect();
                let Some(vm) = g.find_step(&after, mn.from, mn.stop) else { continue };
                let name = g.move_name(&after, &vm);
                let s2 = g.apply(&after, &vm);
                // the confirmation: the plan's next step (or the goal's row at the end) read again after the veto move
                let (made, lost) = match step {
                    Some((nfrom, nto, k2)) => (step_defects(g, &n, &s2, side, k2, nfrom, nto, nfrom, &[], &[], &[], judge).iter().map(|d| d.kind).collect::<Vec<_>>(), false),
                    None => (vec![], !row_holds(g, &s2, &tree.goal.row, tree.goal.except)),
                };
                if made.is_empty() && !lost { out.unconfirmed += 1; continue; }
                // does the tree have an answer: the goal asked afresh after the veto, with the same limits
                let again = expand(g, &s2, &tree.goal, &prio, judge, limits);
                out.list.push(Veto { stage: stage + 1, mv: name, row: row_words(&row), made, theirs, row_lost: lost, answered: again.verdict.said(), answer: Some(again.verdict.word().to_string()) });
            }
        }
        s = after;
    }
    out.list.sort_by(|a, b| (a.stage, &a.mv).cmp(&(b.stage, &b.mv)));
    out.list.dedup_by(|a, b| a.stage == b.stage && a.mv == b.mv);
    out
}

// ------------------------------------------------------------------------------------------------------------------------------ the record (part E)

/// One expanded goal, said free of place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub relation: String,
    pub neg: bool,
    pub kind: Option<String>,
    pub depth: u32,
    pub left: u32,
    pub means: usize,
    pub defects: Vec<(String, usize)>,
    pub verdict: String,
    pub own_moves: Option<u32>,
    pub cause: Option<String>,
    /// the stake of the goal, the key it had when read (stake over own moves: said as text) and the place in the order of reading
    pub stake: String,
    pub key: Option<String>,
    pub order: usize,
}

impl Record {
    pub fn to_json(&self) -> Value {
        json!({"relation": self.relation, "neg": self.neg, "kind": self.kind, "depth": self.depth, "left": self.left, "means": self.means, "defects": self.defects, "verdict": self.verdict, "own_moves": self.own_moves, "cause": self.cause, "stake": self.stake, "key": self.key, "order": self.order})
    }
}

impl Tree {
    /// One record for every goal the tree expanded (a goal that holds, or that was cut before it was expanded, is written too: the verdict says so).
    pub fn records(&self) -> Vec<Record> {
        let mut out = vec![];
        self.records_into(&mut out);
        out
    }

    fn records_into(&self, out: &mut Vec<Record>) {
        let kind = self.goal.row.args.get(1).and_then(|a| if let Arg::Const(c) = a { Some(c.clone()) } else { None });
        let mut counts: Vec<(String, usize)> = vec![];
        for m in &self.means { for d in &m.defects { let w = d.defect.kind.word().to_string(); match counts.iter_mut().find(|c| c.0 == w) { Some(c) => c.1 += 1, None => counts.push((w, 1)) } } }
        counts.sort();
        let cause = if let Verdict::No(c) = &self.verdict { Some(c.deepest()) } else if let Verdict::Cut(w) = &self.verdict { Some(w.word().to_string()) } else { None };
        out.push(Record { relation: self.goal.row.relation.clone(), neg: self.goal.row.neg, kind, depth: self.depth, left: self.left, means: self.means.len(), defects: counts, verdict: self.verdict.word().to_string(), own_moves: self.verdict.cost(), cause, stake: self.goal.stake.words(), key: self.read_key.map(|k| format!("{}/{}", k.stake.words(), k.moves)), order: self.read_order });
        for m in &self.means { for d in &m.defects { for a in &d.alts { a.records_into(out); } } }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ printing

fn row_text(row: &Lit) -> String { row_words(row) }

fn pl(places: &[String], p: Place) -> &str { places[p as usize].as_str() }

fn says(v: &Verdict, places: &[String]) -> String {
    match v {
        Verdict::Holds => "HOLDS".into(),
        Verdict::OneMove { from, to } => format!("ONE MOVE ({} -> {})", pl(places, *from), pl(places, *to)),
        Verdict::Needs { own_moves } => format!("NEEDS {own_moves} own moves"),
        Verdict::No(c) => format!("NO ({})", c.words()),
        Verdict::Cut(w) => format!("CUT ({})", w.word()),
    }
}

/// The tree as text: a goal with its verdict, its means in the order of the priority (at most `max` per goal, the rest counted by verdict), the defects of each and the goals under them.
pub fn render(t: &Tree, places: &[String], kinds: &[String], roles: &[String], max: usize) -> String {
    let mut out = String::new();
    render_into(t, places, kinds, roles, max, 0, &mut out);
    out
}

fn render_into(t: &Tree, places: &[String], kinds: &[String], roles: &[String], max: usize, ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    out.push_str(&format!("{pad}GOAL [{}] {}{}  left {}  =>  {}\n", roles[t.goal.side], row_text(&t.goal.row), t.goal.except.map(|e| format!("  (not counting the unit on {})", pl(places, e))).unwrap_or_default(), t.left, says(&t.verdict, places)));
    for (i, m) in t.means.iter().enumerate() {
        if i >= max {
            let rest = &t.means[max..];
            let mut by: Vec<(String, usize)> = vec![];
            for r in rest { let w = match &r.status { Status::Ok { cost } => format!("ok({cost})"), Status::No(_) => "no".into(), Status::Cut(w) => format!("cut({})", w.word()) }; match by.iter_mut().find(|b| b.0 == w) { Some(b) => b.1 += 1, None => by.push((w, 1)) } }
            by.sort();
            out.push_str(&format!("{pad}  ... {} more means not printed, by status {:?}\n", rest.len(), by));
            break;
        }
        let how = match m.means.how { How::Step => format!("{} {} -> {}", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, m.means.stop)), How::Far { via } => format!("{} {} -> {} -> {}", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, via), pl(places, m.means.stop)), How::Stay { shut_by } => format!("{} stays on {} (shut by {})", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, shut_by)) };
        let st = match &m.status { Status::Ok { cost } => format!("ok in {cost}"), Status::No(c) => format!("no: {}", c.words()), Status::Cut(w) => format!("cut: {}", w.word()) };
        out.push_str(&format!("{pad}  MEANS {how}   [{st}]{}\n", if t.best == Some(i) { "  <- the verdict rests here" } else { "" }));
        for d in &m.defects {
            let held: Vec<String> = d.defect.held.iter().map(|(o, k, p)| format!("{} {} on {}", roles[*o], kinds[*k as usize], pl(places, *p))).collect();
            let at: Vec<&str> = d.defect.at.iter().map(|p| pl(places, *p)).collect();
            out.push_str(&format!("{pad}    DEFECT {} at [{}]{}{}{}\n", d.defect.kind.word(), at.join(" "), if held.is_empty() { String::new() } else { format!(" held: {}", held.join(", ")) }, if d.defect.price > 0 { format!(" price {}", d.defect.price) } else { String::new() }, if d.skipped { "  (not expanded: an earlier defect of this means is no)" } else if d.defect.alts.is_empty() { "  (no row removes it)" } else { "" }));
            for (j, a) in d.alts.iter().enumerate() {
                out.push_str(&format!("{pad}      {}removed by:\n", if d.chosen == Some(j) { "* " } else { "  " }));
                render_into(a, places, kinds, roles, max, ind + 4, out);
            }
        }
    }
}
