//! PLAN 79.75, THE GAME'S ANSWERS READ AS MEANS AND DEFECTS (moved here from the 79.70 tree, the one place they are written; SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", table rows "What the rules say, and what would be" and "The method").
//! Game-free: no object of a game is named; a row is a literal over the graph's relations, a place, a kind and a side are what the game named.
//!
//! INTERFACE (written before the body; called by `arena.rs` and `mod.rs` only).
//!   `parse(game, &Formula) -> Parsed`   a goal's formula as its parts: literal rows (each with the place its unit does not count from, said by a `differ` of layer 0), and what is not a literal row (left to layer 0's `holds`).
//!   `means_lazy(game, state, side, &Part, left, far_too) -> Vec<Means>`   every unit of the side that could make the row hold and the place it must stop on (`Step`, `Far`, `Stay`), from the game's answers about ANY place (`bearing_from`, `reach_from`, `why_not`, `without`, `relocate`).
//!   `defects(game, state, idx, side, &Part, keeps, stake, &Means, judge) -> Vec<Defect>`   what stands against the means on the board `state` (`idx`: layer 1's rows of it): each an answer of the game or of the exchange, with the goals that would remove it (`alts`, each a `Goal`: a formula).
//!   `reread(...)`   what still stands against the means' own step on the board the removals leave (mended is not assumed).
//!   `play_plan`, `replay`   steps played on the boards they leave, the other side passing.
use super::asked::Asked;
use super::{Goal, Stake};
use crate::arrival::exchange;
use crate::ledger::Judge;
use crate::need::row_words;
use cs_base::logic::{holds, subst, Binding, Domain, FactIndex, Formula};
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, NoStep, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};

pub struct Names<'a> { pub places: std::borrow::Cow<'a, [String]>, pub kinds: Vec<String>, pub roles: Vec<String> }

pub fn names<G: Game + Placed>(g: &G) -> Names<'_> { Names { places: g.place_names(), kinds: g.kind_names(), roles: g.roles() } }

fn lit_of(rel: &str, neg: bool, args: &[&str]) -> Lit { let l = Lit::pos(rel, args); if neg { l.negated() } else { l } }

/// What the rows this module reads look like, with their names resolved to numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    Bear { owner: Role, kind: Option<Kind>, from: Option<Place>, target: Place },
    Unit { owner: Option<Role>, kind: Option<Kind>, at: Place, neg: bool },
}

pub fn shape<G: Game + Placed>(g: &G, row: &Lit) -> Option<Shape> {
    let (roles, kinds, places) = (g.roles(), g.kind_names(), g.place_names());
    let cst = |a: &Arg| -> Option<String> { if let Arg::Const(c) = a { Some(c.to_string()) } else { None } };
    let role = |a: &Arg| cst(a).and_then(|c| roles.iter().position(|r| *r == c));
    let kind = |a: &Arg| cst(a).and_then(|c| kinds.iter().position(|r| *r == c)).map(|k| k as Kind);
    let place = |a: &Arg| cst(a).and_then(|c| places.iter().position(|r| *r == c)).map(|k| k as Place);
    if row.relation == BEAR && !row.neg && row.args.len() == 4 { return Some(Shape::Bear { owner: role(&row.args[0])?, kind: kind(&row.args[1]), from: place(&row.args[2]), target: place(&row.args[3])? }); }
    if row.relation == UNIT && row.args.len() == 3 { return Some(Shape::Unit { owner: role(&row.args[0]), kind: kind(&row.args[1]), at: place(&row.args[2])?, neg: row.neg }); }
    None
}

/// A literal row of a goal's formula, read: the row, its shape, and the place whose unit does not count (a `differ` on the row's source, said in the formula). `alt`: where the part is an 'or' of rows (a place that is borne on by us or held by its own side), the whole 'or'; `row` is then the alternative of ours that can be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part { pub row: Lit, pub shape: Option<Shape>, pub except: Option<Place>, pub alt: Option<Formula> }

impl Part {
    /// The part as a formula (the row, and the `differ` that is its `except`; the whole 'or' where it is one).
    pub fn formula<G: Game + Placed>(&self, g: &G) -> Formula {
        if let Some(a) = &self.alt { return a.clone(); }
        match (self.except, self.row.args.get(2)) {
            (Some(e), Some(Arg::Var(v))) => Formula::And(vec![Formula::Lit(self.row.clone()), Formula::Lit(Lit::differ(&format!("?{v}"), g.place_names()[e as usize].as_str()))]),
            _ => Formula::Lit(self.row.clone()),
        }
    }
    /// Whether the part holds, read from layer 1's rows.
    pub fn holds_in<G: Game + Placed>(&self, g: &G, idx: &FactIndex) -> bool { holds(&self.formula(g), &Binding::new(), idx).unwrap_or(false) }
}

/// A goal's formula as its parts: the literal rows (an 'or' of rows is one part) and what is not one.
#[derive(Debug, Clone, Default)]
pub struct Parsed { pub parts: Vec<Part>, pub others: Vec<Formula> }

/// The conjuncts of a formula: an 'and' is its parts, an 'every' over a set is its body for each member (layer 0's `subst`), anything else is itself.
fn conjuncts(f: &Formula, out: &mut Vec<Formula>) {
    match f {
        Formula::And(ps) => ps.iter().for_each(|p| conjuncts(p, out)),
        Formula::Every { var, over: Domain::Set(items), body } => { for it in items.iter() { conjuncts(&subst(body, var, it), out); } }
        o => out.push(o.clone()),
    }
}

pub fn parse<G: Game + Placed>(g: &G, says: &Formula) -> Parsed {
    let mut all = vec![];
    conjuncts(says, &mut all);
    let places = g.place_names();
    let (mut lits, mut ors, mut others): (Vec<Lit>, Vec<Vec<Lit>>, Vec<Formula>) = (vec![], vec![], vec![]);
    for f in all {
        match f {
            Formula::Lit(l) => lits.push(l),
            // an 'or' of rows (each possibly under a few quantifiers of the kind and the source left open) is one part: its alternative of ours is the row that can be made
            Formula::Or(bs) if !bs.is_empty() && bs.iter().all(|b| open_row(b).is_some()) => ors.push(bs.iter().filter_map(open_row).collect()),
            o => others.push(o),
        }
    }
    let mut parts: Vec<Part> = lits.iter().filter(|l| !l.is_differ()).map(|l| Part { row: l.clone(), shape: shape(g, l), except: None, alt: None }).collect();
    for d in lits.iter().filter(|l| l.is_differ() && l.args.len() == 2) {
        let (v, c) = match (&d.args[0], &d.args[1]) { (Arg::Var(v), Arg::Const(c)) | (Arg::Const(c), Arg::Var(v)) => (v, c), _ => continue };
        let Some(p) = places.iter().position(|x| x == c) else { continue };
        if let Some(part) = parts.iter_mut().find(|x| x.row.relation == BEAR && matches!(x.row.args.get(2), Some(Arg::Var(w)) if w == v)) { part.except = Some(p as Place); }
    }
    for rows in ors {
        let row = rows.iter().find(|r| r.relation == BEAR).unwrap_or(&rows[0]).clone();
        let alt = Formula::Or(rows.iter().map(|r| Formula::Lit(r.clone())).collect());
        parts.push(Part { shape: shape(g, &row), row, except: None, alt: Some(alt) });
    }
    Parsed { parts, others }
}

/// The row of a branch of an 'or': a literal, or a literal under 'some' quantifiers (the kind and the source left open are the row's own placeholders already).
fn open_row(f: &Formula) -> Option<Lit> {
    match f { Formula::Lit(l) => Some(l.clone()), Formula::Some { body, .. } => open_row(body), _ => None }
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
pub enum DefectKind { LineShut, PlaceTaken, MayNotMove, UnitGone, Far, StopLost, LetsFall, ShutBy, NotMended, /** PLAN 79.81: the step leaves a position where the game ends without our win */ GameEnds }

impl DefectKind {
    pub fn from_word(w: &str) -> Option<DefectKind> { [DefectKind::LineShut, DefectKind::PlaceTaken, DefectKind::MayNotMove, DefectKind::UnitGone, DefectKind::Far, DefectKind::StopLost, DefectKind::LetsFall, DefectKind::ShutBy, DefectKind::NotMended, DefectKind::GameEnds].into_iter().find(|k| k.word() == w) }
    pub fn word(self) -> &'static str {
        match self { DefectKind::LineShut => "line_shut", DefectKind::PlaceTaken => "place_taken", DefectKind::MayNotMove => "may_not_move", DefectKind::UnitGone => "unit_gone", DefectKind::Far => "far", DefectKind::StopLost => "stop_lost", DefectKind::LetsFall => "lets_fall", DefectKind::ShutBy => "shut_by", DefectKind::NotMended => "not_mended", DefectKind::GameEnds => "game_ends_without_our_win" }
    }
}

/// What stands against a means now, the places that make it so, the units that stand there, the price of the exchange where that is the defect, and the goals that would remove it (any one of them).
#[derive(Debug, Clone, PartialEq)]
pub struct Defect { pub kind: DefectKind, pub at: Vec<Place>, pub held: Vec<(Role, Kind, Place)>, pub price: i64, pub alts: Vec<Goal> }

// ------------------------------------------------------------------------------------------------------------------------------ the means

#[allow(clippy::too_many_arguments)]
fn to_stop<G: Game + Placed>(g: &G, s: &G::State, side: Role, kind: Kind, from: Place, stop: Place, left: u32, nplaces: usize, far_too: bool, any: bool, a: Option<&Asked>, out: &mut Vec<Means>) {
    if from == stop { return; }
    // what the step from here to the stop (its rule row, its places, the places between) read
    if let Some(a) = a { a.step(side, kind, from, stop); }
    if g.find_step(s, from, stop).is_some() { out.push(Means { kind, from, stop, how: How::Step }); return; }
    let (why, _) = g.why_not(s, from, stop);
    let far = why == NoStep::MayNotMove && !g.reach_from(s, side, kind, from).contains(&stop);
    if !far { out.push(Means { kind, from, stop, how: How::Step }); return; }
    // PLAN 79.77: the stop is named whatever its distance (`stops_lazy`); the caller reads the own moves to it from the game's `reach_from` repeated (`Far { via: from }` says only that it is not one step)
    if any { out.push(Means { kind, from, stop, how: How::Far { via: from } }); return; }
    if left < 2 || !far_too { return; }
    if let Some(a) = a { a.block(stop); }
    let Some(lifted) = g.without(s, from) else { return };
    let near = g.reach_from(s, side, kind, from);
    for x in 0..nplaces as Place {
        if x == from || x == stop || (left < 3 && !near.contains(&x)) { continue; }
        if g.reach_from(&lifted, side, kind, x).contains(&stop) { out.push(Means { kind, from, stop, how: How::Far { via: x } }); }
    }
}

/// EVERY MEANS of the part (see the header). `left`: the own moves still allowed; a `Far` means needs two and is made only when `far_too`.
pub fn means_lazy<G: Game + Placed>(g: &G, s: &G::State, side: Role, part: &Part, left: u32, far_too: bool) -> Vec<Means> { means_gen(g, s, side, part, left, far_too, false, None) }

/// PLAN 79.79: the same generator, ASKING THROUGH THE READER (`asked.rs`): every question it puts is recorded as the rows the list depends on. The one generator; the record is the goal's read set.
pub fn means_asked<G: Game + Placed>(g: &G, s: &G::State, side: Role, part: &Part, left: u32, far_too: bool, a: &Asked) -> Vec<Means> { means_gen(g, s, side, part, left, far_too, false, Some(a)) }

/// PLAN 79.77: EVERY STOP of the part, whatever its distance (the picture's `ours`, drive.rs): as `means_lazy` but a stop that is not one step away is named once (`How::Far { via: from }`), not by the two-step reading; the caller reads the distance. The ONE generator of means: no second one.
pub fn stops_lazy<G: Game + Placed>(g: &G, s: &G::State, side: Role, part: &Part) -> Vec<Means> { means_gen(g, s, side, part, u32::MAX, true, true, None) }

fn means_gen<G: Game + Placed>(g: &G, s: &G::State, side: Role, part: &Part, left: u32, far_too: bool, any: bool, a: Option<&Asked>) -> Vec<Means> {
    let Some(sh) = &part.shape else { return vec![] };
    let nplaces = g.place_names().len();
    let cells = g.cells(s);
    let mut out: Vec<Means> = vec![];
    match sh.clone() {
        Shape::Bear { owner, kind, from, target } => {
            if owner != side { return out; }
            // the list asks which units the side has (a whole side: one wide call) and what can shut a line to the target (pointed)
            if let Some(a) = a { a.side_units(owner); a.block(target); }
            for &(o, k, p0) in &cells {
                if o != owner || kind.is_some_and(|x| x != k) || from.is_some_and(|x| x != p0) || Some(p0) == part.except { continue; }
                // the unit that stays: what shuts its line to the target is on the line between them
                if let Some(a) = a { a.unit_at(p0); a.line(p0, target); }
                for b in g.bearing_from(s, o, k, p0) {
                    if !cells.iter().any(|c| c.2 == b) { continue; }
                    let Some(w) = g.without(s, b) else { continue };
                    if g.bearing_from(&w, o, k, p0).contains(&target) { out.push(Means { kind: k, from: p0, stop: p0, how: How::Stay { shut_by: b } }); }
                }
                let lifted = g.without(s, p0);
                for stop in 0..nplaces as Place {
                    if stop == p0 { continue; }
                    let bears = match &lifted { Some(l) => g.bearing_from(l, o, k, stop).contains(&target), None => g.relocate(s, p0, stop).is_some_and(|r| g.bearing_from(&r, o, k, stop).contains(&target)) };
                    if !bears { continue; }
                    to_stop(g, s, o, k, p0, stop, left, nplaces, far_too, any, a, &mut out);
                }
            }
        }
        Shape::Unit { owner, kind, at, neg: false } => {
            let o = owner.unwrap_or(side);
            if o != side { return out; }
            if let Some(a) = a { a.side_units(o); a.unit_at(at); }
            for &(co, k, p0) in &cells { if co == o && kind.is_none_or(|x| x == k) && Some(p0) != part.except { to_stop(g, s, o, k, p0, at, left, nplaces, far_too, any, a, &mut out); } }
        }
        Shape::Unit { owner, kind, at, neg: true } => {
            if let Some(a) = a { a.unit_at(at); }
            let Some(&(occ, k, _)) = cells.iter().find(|c| c.2 == at && owner.is_none_or(|x| x == c.0) && kind.is_none_or(|x| x == c.1)) else { return out };
            if occ == side {
                let reach = g.reach_from(s, occ, k, at);
                if let Some(a) = a { a.ranged(g, s, occ, k, at); }
                for z in reach { if z != at { out.push(Means { kind: k, from: at, stop: z, how: How::Step }); } }
            } else {
                if let Some(a) = a { a.side_units(side); }
                for &(co, ck, p0) in &cells { if co == side && Some(p0) != part.except { to_stop(g, s, co, ck, p0, at, left, nplaces, far_too, any, a, &mut out); } }
            }
        }
    }
    out.dedup();
    out
}

// ------------------------------------------------------------------------------------------------------------------------------ the defects

fn empty_row(n: &Names, place: Place) -> Lit { lit_of(UNIT, true, &["?o", "?k", n.places[place as usize].as_str()]) }
fn stand_row(n: &Names, side: Role, kind: Kind, place: Place) -> Lit { lit_of(UNIT, false, &[n.roles[side].as_str(), n.kinds[kind as usize].as_str(), n.places[place as usize].as_str()]) }
fn bear_row(n: &Names, side: Role, place: Place) -> Lit { lit_of(BEAR, false, &[n.roles[side].as_str(), "?k", "?p", n.places[place as usize].as_str()]) }

/// The goal that removes a defect: the row (and, said with `differ`, the unit about to move not counted), with the rows that must go on holding (`keeps`) as conjuncts that hold.
pub fn removal(n: &Names, side: Role, row: Lit, origin: Option<Place>, keeps: &[Lit], stake: Stake) -> Goal {
    let mut parts = vec![Formula::Lit(row.clone())];
    if let (Some(o), BEAR, Some(Arg::Var(v))) = (origin, row.relation.as_str(), row.args.get(2)) { parts.push(Formula::Lit(Lit::differ(&format!("?{v}"), n.places[o as usize].as_str()))); }
    parts.extend(keeps.iter().cloned().map(Formula::Lit));
    Goal { side, says: if parts.len() == 1 { parts.remove(0) } else { Formula::And(parts) }, stake }
}

fn held_at<G: Game + Placed>(g: &G, s: &G::State, at: &[Place]) -> Vec<(Role, Kind, Place)> { g.cells(s).into_iter().filter(|c| at.contains(&c.2)).collect() }

/// The rows that hold on a board, asked of layer 1's rows of it (`idx`).
fn row_in(idx: &FactIndex, row: &Lit) -> bool { holds(&Formula::Lit(row.clone()), &Binding::new(), idx).unwrap_or(false) }

/// PLAN 79.81, THE ONE PLACE WHERE A POSITION AFTER A STEP OF OURS IS ASKED WHETHER THE GAME ENDS WITHOUT OUR WIN (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 71, 79, 83): asked of layer 2 (`Game`) only, nothing about a kind of unit. `after` is the position our step leaves (the other side to move). The cause is given where the rules declare an end that is not ours, or where the other side has no legal move and the rules declare no end; None otherwise (the game goes on, or the end is ours).
/// Called for a step of a whole plan (`step_defects`), of a stretch and of a hold (`stretch.rs`).
pub fn ends_without_our_win<G: Game>(g: &G, after: &G::State, side: Role) -> Option<&'static str> {
    match g.outcome(after) {
        Some(o) => if o[side] > o[g.other(side)] { None } else { Some("the rules end it without our win") },
        None => if g.moves(after).is_empty() { Some("the other side has no move and it is not the end") } else { None },
    }
}

/// What the exchange at `stop` costs the side that stands there on the board `q` (the other side to move), LESS WHAT THE STEP TOOK THERE (`took`: PLAN 79.87, SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 73: a taking is lost at its stop only by what the other side wins there beyond what the step took), and which of the other side's units bear on it: None where it costs nothing. The one reading of the exchange, shared by the defects and by the question asked again of a held means (`fingerprint`).
fn lost_at<G: Game + Placed, J: Judge>(g: &G, q: &G::State, side: Role, stop: Place, took: i64, judge: &J, kinds: &[String]) -> Option<(i64, Vec<Place>)> {
    let price = exchange(g, q, stop, judge, kinds) - took;
    if price <= 0 { return None; }
    let foe = g.other(side);
    let bearers: Vec<Place> = g.cells(q).into_iter().filter(|c| c.0 == foe && g.bearing_from(q, c.0, c.1, c.2).contains(&stop)).map(|c| c.2).collect();
    Some((price, bearers))
}

/// The board the unit stands on after its step: the step made, or (where it cannot be made) the position the game accepts with the unit on the stop and the other side to move.
fn stop_board<G: Game + Placed>(g: &G, s: &G::State, from: Place, stop: Place) -> Option<G::State> {
    match g.find_step(s, from, stop) { Some(m) => Some(g.apply(s, &m)), None => g.relocate(s, from, stop).and_then(|r| g.pass(&r)) }
}

/// PLAN 79.79: THE RULES' OWN ANSWERS ABOUT A BOARD THAT IS NOT THE POSITION'S (what the exchange at the stop would cost, who would bear on it), asked again of a held means: layer 2 names no row for them (they depend on what the rules allow on the board after the step, such as a unit that may not capture because it shields its leader), so the reader cannot record them. A held means whose fingerprint changed is read again.
pub fn fingerprint<G: Game + Placed, J: Judge>(g: &G, s: &G::State, side: Role, m: &Means, judge: &J) -> String {
    let (from, stop) = match m.how { How::Step => (m.from, m.stop), How::Far { via } => (via, m.stop), How::Stay { .. } => return String::new() };
    let kinds = g.kind_names();
    match stop_board(g, s, from, stop) { None => "none".into(), Some(q) => format!("{:?} {:?}", lost_at(g, &q, side, stop, took_at(g, s, from, stop, judge, &kinds), judge, &kinds), ends_without_our_win(g, &q, side)) }
}

/// PLAN 79.87: what the step from `from` to `stop` at `s` takes, by the judge's worth of the unit taken (nought where it takes nothing or there is no such step).
fn took_at<G: Game + Placed, J: Judge>(g: &G, s: &G::State, from: Place, stop: Place, judge: &J, kinds: &[String]) -> i64 {
    g.find_step(s, from, stop).and_then(|m| g.move_info(s, &m).1).map(|k| judge.worth(&kinds[k as usize])).unwrap_or(0)
}

/// The defects of ONE STEP of a unit of `side` from `from` to `stop`, on the board `s` where it is the side's turn (`idx`: layer 1's rows of `s`, as far as `keeps` read them). `origin`: where the unit stood at the root.
/// PLAN 79.79: with `a` (the reader of the means' defects) every question is recorded, and each defect comes with the rows IT read: those of the step itself, the rows that must go on holding (the removals carry them), and what its own answer asked (the exchange at the stop: who bears on it and what shuts those lines; a row that falls: what shuts a line to it).
#[allow(clippy::too_many_arguments)]
fn step_defects<G: Game + Placed, J: Judge>(g: &G, n: &Names, s: &G::State, idx: &FactIndex, side: Role, from: Place, stop: Place, origin: Place, keeps: &[Lit], stake: Stake, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex, a: Option<&Asked>) -> Vec<(Defect, Vec<Lit>)> {
    let mut out: Vec<(Defect, Vec<Lit>)> = vec![];
    // the step's own reads and the rows that must go on holding are read by every defect of the means
    let base: Vec<Lit> = match a {
        Some(a) => {
            a.rd.section_begin();
            match g.kind_at(s, from) { Some(k) => a.step(side, k, from, stop), None => { a.unit_at(from); a.unit_at(stop); a.line(from, stop); } }
            for row in keeps { a.row(row); }
            a.rd.section()
        }
        None => vec![],
    };
    let begin = || if let Some(a) = a { a.rd.section_begin(); };
    let own = || -> Vec<Lit> { let mut v = base.clone(); if let Some(a) = a { v.extend(a.rd.section()); } v };
    let step = g.find_step(s, from, stop);
    let after: Option<G::State> = match &step { Some(m) => Some(g.apply(s, m)), None => g.relocate(s, from, stop).and_then(|r| g.pass(&r)) };
    if step.is_none() {
        let (why, at) = g.why_not(s, from, stop);
        match why {
            NoStep::LineShut => for q in at { out.push((Defect { kind: DefectKind::LineShut, at: vec![q], held: held_at(g, s, &[q]), price: 0, alts: vec![removal(n, side, empty_row(n, q), None, keeps, stake)] }, own())); },
            NoStep::PlaceTaken => out.push((Defect { kind: DefectKind::PlaceTaken, at: at.clone(), held: held_at(g, s, &at), price: 0, alts: vec![removal(n, side, empty_row(n, stop), None, keeps, stake)] }, own())),
            NoStep::UnitGone => out.push((Defect { kind: DefectKind::UnitGone, at: vec![from], held: vec![], price: 0, alts: vec![] }, own())),
            NoStep::MayNotMove => out.push((Defect { kind: DefectKind::MayNotMove, at: vec![from], held: vec![], price: 0, alts: vec![] }, own())),
        }
    }
    let Some(q) = after else { return out };
    // PLAN 79.81: a step after which the game ends without our win is a defect of its means (asked in the ONE place, `ends_without_our_win`); it has no remedy: the means is not used
    begin();
    if ends_without_our_win(g, &q, side).is_some() { out.push((Defect { kind: DefectKind::GameEnds, at: vec![stop], held: vec![], price: 0, alts: vec![] }, own())); }
    // the stop is lost by the exchange: the other side's units that bear on it, and a bearer of ours that is not the unit itself
    begin();
    if let Some((price, bearers)) = lost_at(g, &q, side, stop, took_at(g, s, from, stop, judge, &n.kinds), judge, &n.kinds) {
        // the exchange at the stop that costs something reads who bears on the stop, what shuts those lines and the place the unit leaves; that it costs nothing (or something) is the rules' answer about the board after the step, asked again of a held means (`fingerprint`)
        if let Some(a) = a { a.bears_on(stop); a.block(stop); a.unit_at(from); }
        let st = stake.less(price);
        let mut alts: Vec<Goal> = bearers.iter().map(|&b| removal(n, side, empty_row(n, b), None, keeps, st)).collect();
        alts.push(removal(n, side, bear_row(n, side, stop), Some(origin), keeps, st));
        out.push((Defect { kind: DefectKind::StopLost, at: bearers.clone(), held: held_at(g, &q, &bearers), price, alts }, own()));
    }
    // in leaving, the unit lets a row fall that must go on holding (read only for rows that hold now)
    if !keeps.is_empty() {
        begin();
        // what the board after the step holds is the game's answer: it depends on what shuts the lines to the places the rows name
        if let Some(a) = a { for row in keeps { a.row_places(row); } }
        let iq = index_after(&q);
        for row in keeps {
            let holds_now = match a { Some(a) => row_via(a, idx, row), None => row_in(idx, row) };
            if holds_now && !row_in(&iq, row) { out.push((Defect { kind: DefectKind::LetsFall, at: vec![from], held: vec![], price: 0, alts: vec![removal(n, side, row.clone(), Some(origin), &[], stake)] }, own())); }
        }
    }
    out
}

/// Whether a row that must go on holding holds on the board of the position, asked of the reader (recorded).
fn row_via(a: &Asked, idx: &FactIndex, row: &Lit) -> bool { a.row(row); row_in(idx, row) }

/// WHAT STANDS AGAINST THE MEANS NOW (see the header).
#[allow(clippy::too_many_arguments)]
pub fn defects<G: Game + Placed, J: Judge>(g: &G, s: &G::State, idx: &FactIndex, side: Role, part: &Part, keeps: &[Lit], stake: Stake, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex) -> Vec<Defect> {
    defects_gen(g, s, idx, side, part, keeps, stake, m, judge, index_after, None).into_iter().map(|d| d.0).collect()
}

/// PLAN 79.79: the same, ASKING THROUGH THE READER: each defect with the rows it read (the record of its part of the reading). The one generator.
#[allow(clippy::too_many_arguments)]
pub fn defects_asked<G: Game + Placed, J: Judge>(g: &G, s: &G::State, idx: &FactIndex, side: Role, part: &Part, keeps: &[Lit], stake: Stake, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex, a: &Asked) -> Vec<(Defect, Vec<Lit>)> {
    let _m = cs_base::meter::span(&crate::meter_points::GOAL_READ_DEFECTS);
    defects_gen(g, s, idx, side, part, keeps, stake, m, judge, index_after, Some(a))
}

#[allow(clippy::too_many_arguments)]
fn defects_gen<G: Game + Placed, J: Judge>(g: &G, s: &G::State, idx: &FactIndex, side: Role, part: &Part, keeps: &[Lit], stake: Stake, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex, a: Option<&Asked>) -> Vec<(Defect, Vec<Lit>)> {
    let n = names(g);
    let _ = part;
    match m.how {
        How::Step => step_defects(g, &n, s, idx, side, m.from, m.stop, m.from, keeps, stake, judge, index_after, a),
        How::Far { via } => {
            if let Some(a) = a { a.rd.section_begin(); a.unit_at(via); a.line(m.from, via); }
            let far_reads = match a { Some(a) => a.rd.section(), None => vec![] };
            let mut out = vec![(Defect { kind: DefectKind::Far, at: vec![via], held: held_at(g, s, &[via]), price: 0, alts: vec![removal(&n, side, stand_row(&n, side, m.kind, via), None, keeps, stake)] }, far_reads)];
            if let Some(r) = g.relocate(s, m.from, via) { let ir = index_after(&r); out.extend(step_defects(g, &n, &r, &ir, side, via, m.stop, m.from, keeps, stake, judge, index_after, a)); }
            out
        }
        How::Stay { shut_by } => {
            if let Some(a) = a { a.rd.section_begin(); a.unit_at(shut_by); a.unit_at(m.from); a.line(m.from, shut_by); for row in keeps { a.row(row); } }
            let reads = match a { Some(a) => a.rd.section(), None => vec![] };
            vec![(Defect { kind: DefectKind::ShutBy, at: vec![shut_by], held: held_at(g, s, &[shut_by]), price: 0, alts: vec![removal(&n, side, empty_row(&n, shut_by), None, keeps, stake)] }, reads)]
        }
    }
}

/// Whether the row WOULD hold if the means' unit stood on its stop: asked of the game for the place, a unit standing there or not.
pub(super) fn would_bear<G: Game + Placed>(g: &G, s: &G::State, part: &Part, m: &Means) -> bool {
    match &part.shape { Some(Shape::Bear { owner, target, .. }) => g.bearing_from(s, *owner, m.kind, m.stop).contains(target), _ => true }
}

/// THE DEFECTS OF THE MEANS' OWN STEP READ AGAIN on the board the removals before it leave (`s`: that board, the side to move): what still stands against the last step once every defect read at the start has been removed. Mended is not assumed.
#[allow(clippy::too_many_arguments)]
pub fn reread<G: Game + Placed, J: Judge>(g: &G, s: &G::State, side: Role, part: &Part, keeps: &[Lit], stake: Stake, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex) -> Vec<Defect> {
    let n = names(g);
    let idx = index_after(s);
    match m.how {
        How::Step => step_defects(g, &n, s, &idx, side, m.from, m.stop, m.from, keeps, stake, judge, index_after, None).into_iter().map(|d| d.0).collect(),
        How::Far { via } => step_defects(g, &n, s, &idx, side, via, m.stop, m.from, keeps, stake, judge, index_after, None).into_iter().map(|d| d.0).collect(),
        // a unit that stays: the place the removal emptied must leave it bearing on the target
        How::Stay { .. } => if would_bear(g, s, part, m) { vec![] } else { vec![Defect { kind: DefectKind::NotMended, at: vec![m.from], held: vec![], price: 0, alts: vec![] }] },
    }
}

/// THE STEPS OF A PLAN PLAYED ON A BOARD (the other side passing between them): the board after them with the side to move again, None where a step cannot be made there.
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

/// The state the reading starts from: the side of the goal to move (None: the game has no pass).
pub fn start_of<G: Game + Placed>(g: &G, state: &G::State, side: Role) -> Option<G::State> { if g.mover(state) == Some(side) { Some(state.clone()) } else { g.pass(state) } }

/// The plan played on the counterfactual boards, every step's defects read again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    /// the moves' names in order (the game's own), as far as the plan could be played
    pub names: Vec<String>,
    /// whether every step could be made on the board the earlier steps made
    pub playable: bool,
    /// per step played: the defects read again on the board it was made on
    pub reread: Vec<Vec<DefectKind>>,
    /// whether the goal's formula holds after the plan (None: the plan could not be played to its end)
    pub goal_holds: Option<bool>,
}

impl Replay {
    /// How many steps differ from what the analysis said (a step that cannot be made, a step with a defect now), and one more where the goal does not hold at the end.
    pub fn differences(&self) -> u32 { (!self.playable) as u32 + self.reread.iter().filter(|r| !r.is_empty()).count() as u32 + (self.goal_holds == Some(false)) as u32 }
}

pub fn replay<G: Game + Placed, J: Judge>(g: &G, state: &G::State, goal: &Goal, plan: &[(Place, Place)], judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex) -> Replay {
    let n = names(g);
    let side = goal.side;
    let mut r = Replay { names: vec![], playable: true, reread: vec![], goal_holds: None };
    let Some(mut s) = start_of(g, state, side) else { r.playable = false; return r };
    for &(from, to) in plan {
        if g.mover(&s) != Some(side) { match g.pass(&s) { Some(x) => s = x, None => { r.playable = false; return r } } }
        if g.kind_at(&s, from).is_none() { r.playable = false; return r; }
        let idx = index_after(&s);
        let ds = step_defects(g, &n, &s, &idx, side, from, to, from, &[], Stake::UNIT, judge, index_after, None);
        r.reread.push(ds.iter().map(|d| d.0.kind).collect());
        let Some(m) = g.find_step(&s, from, to) else { r.playable = false; return r };
        r.names.push(g.move_name(&s, &m));
        s = g.apply(&s, &m);
    }
    if g.mover(&s) != Some(side) { if let Some(x) = g.pass(&s) { s = x; } }
    let p = parse(g, &goal.says);
    let idx = index_after(&s);
    r.goal_holds = Some(p.parts.iter().all(|x| x.holds_in(g, &idx)) && p.others.iter().all(|f| holds(f, &Binding::new(), &idx).unwrap_or(false)));
    r
}

pub fn words(row: &Lit) -> String { row_words(row) }
