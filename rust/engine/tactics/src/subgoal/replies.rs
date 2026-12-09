//! PLAN 79.75 STEP 3: THE OTHER SIDE'S MEANS TOWARD THE NEGATED GOAL, BY THE SAME READING FROM ITS SIDE (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN" table row "The walk down a line"; block "Driving a unit is a goal over its region", (3) the mirror; ledger rows 75, 82).
//! Moved from the 79.71 plan tree (where it was a method of the walker) to the one module: what the other side may do about a goal is the other side's means toward `Not(goal.says)`, read with `means_lazy` and `defects` asked from its side. Game-free.
//!
//! INTERFACE.
//!   `replies(game, board, after, goal, rest, target, judge) -> (Vec<Reply>, usize)`   `after`: the position after our step (the other side to move); `goal`: our goal; `rest`: the steps of our plan still to make; `target`: the kind of the unit the goal is about, where it has one (its step away is labelled kind 3).
//!       Returns every legal move of the other side CLASSED ONCE (named by the reading, named but touching no row, does not touch, not read) and how many there are. Each reply says which row it makes false and which label that gives; a named reply says what stands against it from its own side.
//!   Called by: tactics/src/plantree.rs (the walk).
use super::reading::{defects, means_lazy, parse, DefectKind, How, Means};
use super::{index_of, Goal};
use crate::arrival::exchange;
use crate::ledger::Judge;
use crate::need::row_words;
use cs_base::logic::{lits_of, Binding, FactIndex, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use std::collections::HashMap;

/// The three kinds of reply, each read from which row was made false and by which unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    /// kind 1: a unit of its side leaves a place it held (a closed place becomes free)
    LeavesPlace,
    /// kind 1: a unit of its side steps between and shuts a line
    ShutsLine,
    /// kind 2: a bearer of ours (or a unit the plan needs) is taken
    BearerTaken,
    /// kind 2: a place is no longer borne on (the line of the bearer is shut or the bearer cannot bear)
    PlaceLost,
    /// kind 2: the stop of the plan's next step is covered (the exchange there would be lost)
    CoversStop,
    /// kind 3: the unit the goal is about steps away
    LeaderSteps,
}

impl Label {
    pub fn kind(self) -> u8 { match self { Label::LeavesPlace | Label::ShutsLine => 1, Label::BearerTaken | Label::PlaceLost | Label::CoversStop => 2, Label::LeaderSteps => 3 } }
    pub fn word(self) -> &'static str {
        match self {
            Label::LeavesPlace => "a unit of its side leaves a place it held",
            Label::ShutsLine => "a unit of its side steps between and shuts a line",
            Label::BearerTaken => "a unit of ours is taken",
            Label::PlaceLost => "a place is no longer borne on",
            Label::CoversStop => "the stop of the plan's next step is covered",
            Label::LeaderSteps => "the unit the goal is about steps away",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class { Named, NamedNoEffect, DoesNotTouch, NotRead }

impl Class {
    pub fn word(self) -> &'static str { match self { Class::Named => "named by the reading", Class::NamedNoEffect => "named, but it makes no row false: does not touch the plan", Class::DoesNotTouch => "does not touch the plan", Class::NotRead => "not read (touches the plan, was not named by the reading)" } }
}

/// One legal reply of the other side, classed.
#[derive(Debug, Clone)]
pub struct Reply {
    pub name: String,
    pub from: Place,
    pub to: Place,
    pub class: Class,
    /// which row was made false (its words) and the label it gives
    pub labels: Vec<(Label, String)>,
    /// what stands against the reply from its own side (the game's defects of its means), where it was named
    pub theirs: Vec<DefectKind>,
}

fn between<G: Game + Placed>(board: &Static, cells: &[(Role, Kind, Place)], a: Place, b: Place) -> Vec<Place> {
    let mut v = vec![];
    for l in board.board().common_lines(a, b) { for q in board.board().strictly_between(l, a, b) { if !cells.iter().any(|c| c.2 == q) && !v.contains(&q) { v.push(q); } } }
    v
}

fn holds_in(idx: &FactIndex, l: &Lit) -> bool { cs_base::logic::holds(&Formula::Lit(l.clone()), &Binding::new(), idx).unwrap_or(false) }

/// THE REPLIES (see the head).
#[allow(clippy::too_many_arguments)]
pub fn replies<G: Game + Placed, J: Judge>(g: &G, board: &Static, s1: &G::State, goal: &Goal, rest: &[(Place, Place)], target: Option<Kind>, judge: &J) -> (Vec<Reply>, usize) {
    let _m = cs_base::meter::span(&crate::meter_points::MIRROR_REPLIES);
    let _t = cs_base::meter::told(&crate::meter_points::MIRROR_REPLIES, || "the replies to a step read".into());
    let side = goal.side;
    let foe = g.other(side);
    let (roles, kinds, places) = (g.roles(), g.kind_names(), g.place_names());
    let wide = Formula::And(vec![goal.says.clone(), Formula::Lit(Lit::pos(UNIT, &["?o", "?k", "?p"])), Formula::Lit(Lit::pos(BEAR, &["?o", "?k", "?p", "?q"]))]);
    let ia = |st: &G::State| index_of(g, board, st, &wide);
    let idx1 = ia(s1);
    let cells1 = g.cells(s1);
    let unit_neg = |o: &str, k: &str, p: &str| Lit::pos(UNIT, &[o, k, p]).negated();
    // the other side's goal is the negation of ours, by the formula's own `Not`: the rows of ours that hold now are the rows it makes false
    let fals: Vec<Lit> = lits_of(&goal.says).into_iter().filter(|l| !l.is_differ() && !l.neg).filter(|l| holds_in(&idx1, l)).collect();
    let mut goals: Vec<Goal> = vec![];
    let mut push = |gl: Goal, goals: &mut Vec<Goal>| if !goals.iter().any(|x| x.says == gl.says) { goals.push(gl); };
    for row in &fals {
        if row.relation == UNIT { push(Goal::new(foe, row.negated()), &mut goals); }
        else if row.relation == BEAR {
            let Some(Arg::Const(t)) = row.args.last() else { continue };
            let Some(tp) = places.iter().position(|x| x == t) else { continue };
            for &(o, k, p) in &cells1 {
                if o != side || !g.bearing_from(s1, o, k, p).contains(&(tp as Place)) { continue; }
                push(Goal::new(foe, unit_neg("?o", "?k", places[p as usize].as_str())), &mut goals);
                for q in between::<G>(board, &cells1, p, tp as Place) { push(Goal::new(foe, Lit::pos(UNIT, &[roles[foe].as_str(), "?k", places[q as usize].as_str()])), &mut goals); }
            }
        }
    }
    // the unit the goal is about steps away: its own row falls
    if let Some(tk) = target { for c in cells1.iter().filter(|c| c.0 == foe && c.1 == tk) { push(Goal::new(foe, unit_neg(roles[foe].as_str(), kinds[tk as usize].as_str(), places[c.2 as usize].as_str())), &mut goals); } }
    if let Some(&(nf, nt)) = rest.first() {
        if let Some(kd) = g.kind_at(s1, nf) { push(Goal::new(foe, unit_neg(roles[side].as_str(), kinds[kd as usize].as_str(), places[nf as usize].as_str())), &mut goals); }
        for q in between::<G>(board, &cells1, nf, nt) { push(Goal::new(foe, Lit::pos(UNIT, &[roles[foe].as_str(), "?k", places[q as usize].as_str()])), &mut goals); }
        push(Goal::new(foe, Lit::pos(BEAR, &[roles[foe].as_str(), "?k", "?p", places[nt as usize].as_str()])), &mut goals);
    }
    // the named replies: the one-move means of each goal, asked from the other side by the same reading
    let mut named: HashMap<(Place, Place), Vec<DefectKind>> = HashMap::new();
    for gl in &goals {
        let p = parse(g, &gl.says);
        let Some(part) = p.parts.first() else { continue };
        for m in means_lazy(g, s1, foe, part, 1, false) {
            if !matches!(m.how, How::Step) || g.find_step(s1, m.from, m.stop).is_none() { continue; }
            let theirs: Vec<DefectKind> = defects(g, s1, &idx1, foe, part, &[], &Means { kind: m.kind, from: m.from, stop: m.stop, how: How::Step }, judge, &ia).iter().map(|d| d.kind).collect();
            named.entry((m.from, m.stop)).or_insert(theirs);
        }
    }
    let bearers_of = |row: &Lit| -> Vec<Place> { if let Some(Arg::Const(t)) = row.args.last() { if let Some(tp) = places.iter().position(|x| x == t) { return cells1.iter().filter(|c| c.0 == side && g.bearing_from(s1, c.0, c.1, c.2).contains(&(tp as Place))).map(|c| c.2).collect(); } } vec![] };
    let mut out: Vec<Reply> = vec![];
    let legal = g.moves(s1);
    let n = legal.len();
    for m in legal {
        let (f, t) = g.move_ends(s1, &m);
        let name = g.move_name(s1, &m);
        let s2 = g.apply(s1, &m);
        let idx2 = ia(&s2);
        let mover_kind = g.kind_at(s1, f);
        let mut labels: Vec<(Label, String)> = vec![];
        for row in &fals {
            if !holds_in(&idx1, row) || holds_in(&idx2, row) { continue; }
            let words = row_words(row);
            if row.relation == UNIT {
                let owner_foe = matches!(row.args.first(), Some(Arg::Const(c)) if *c == roles[foe]);
                let at = match row.args.last() { Some(Arg::Const(c)) => places.iter().position(|x| x == c).map(|x| x as Place), _ => None };
                if owner_foe { labels.push((if mover_kind.is_some() && mover_kind == target && Some(f) == at { Label::LeaderSteps } else { Label::LeavesPlace }, words)); } else { labels.push((Label::BearerTaken, words)); }
            } else if row.relation == BEAR {
                let bs = bearers_of(row);
                if bs.contains(&t) { labels.push((Label::BearerTaken, words)); }
                else if bs.iter().any(|&b| line_cells(board, b, row, &places).contains(&t)) { labels.push((Label::ShutsLine, format!("{words}: a place is no longer borne on"))); }
                else { labels.push((Label::PlaceLost, words)); }
            }
        }
        // the unit the goal is about leaves its place
        if let (Some(tk), Some(kd)) = (target, mover_kind) { if kd == tk && cells1.iter().any(|c| c.0 == foe && c.1 == tk && c.2 == f) && !labels.iter().any(|l| l.0 == Label::LeaderSteps) { labels.push((Label::LeaderSteps, format!("the unit on {} steps away", places[f as usize]))); } }
        // the plan's next step, read on the board after the reply
        if let Some(&(nf, nt)) = rest.first() {
            match g.kind_at(&s2, nf) {
                None => labels.push((Label::BearerTaken, format!("the unit of the next step ({} -> {}) is gone", places[nf as usize], places[nt as usize]))),
                Some(kd) => {
                    let part_goal = Goal::new(side, Lit::pos(UNIT, &[roles[side].as_str(), kinds[kd as usize].as_str(), places[nt as usize].as_str()]));
                    let p = parse(g, &part_goal.says);
                    if let Some(part) = p.parts.first() {
                        for d in defects(g, &s2, &idx2, side, part, &[], &Means { kind: kd, from: nf, stop: nt, how: How::Step }, judge, &ia) {
                            match d.kind {
                                DefectKind::LineShut => labels.push((Label::ShutsLine, format!("the line of the next step {} -> {} is shut at {:?}", places[nf as usize], places[nt as usize], d.at.iter().map(|p| places[*p as usize].as_str()).collect::<Vec<_>>()))),
                                DefectKind::StopLost => labels.push((Label::CoversStop, format!("the stop {} of the next step is covered", places[nt as usize]))),
                                DefectKind::PlaceTaken | DefectKind::UnitGone | DefectKind::MayNotMove => labels.push((Label::BearerTaken, format!("the next step {} -> {} cannot be made", places[nf as usize], places[nt as usize]))),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        let nm = named.get(&(f, t));
        let class = match (nm.is_some(), labels.is_empty()) { (true, false) => Class::Named, (true, true) => Class::NamedNoEffect, (false, true) => Class::DoesNotTouch, (false, false) => Class::NotRead };
        out.push(Reply { name, from: f, to: t, class, labels, theirs: nm.cloned().unwrap_or_default() });
    }
    (out, n)
}

fn line_cells(board: &Static, b: Place, row: &Lit, places: &[String]) -> Vec<Place> {
    let Some(Arg::Const(t)) = row.args.last() else { return vec![] };
    let Some(tp) = places.iter().position(|x| x == t) else { return vec![] };
    let mut v = vec![];
    for l in board.board().common_lines(b, tp as Place) { for q in board.board().strictly_between(l, b, tp as Place) { v.push(q); } }
    v
}

/// PLAN 79.83, THE FLOOR OF THE END OF THE GAME FOR US, SAID ONCE (SYSTEM_SPEC 11 "The end of the game for us, forced within the limit, is answered before every other root"; ledger rows 90, 85): the position `after` our one step has the end of the game for us when every row of the end `goal` holds in it and the other side has NO ANSWER: no legal reply makes a row of the goal false (the mirror above, `replies`, classes each reply by the rows it makes false). Called by the arena's `won_at_once` (the end in one own move at the root) and by the stretch for a root of the stake `Win` (the floor of a position on the stretch: the same question). Takes: the game, the board, the judge, the position after our step (the other side to move) and the goal (the end of the other side's leader as one goal of ours). Returns whether the end is had. It lists no kind of step and asks the rules nothing: the rows and the mirror decide.
pub fn end_had<G: Game + Placed, J: Judge>(game: &G, board: &Static, judge: &J, after: &G::State, goal: &Goal) -> bool {
    let _m = cs_base::meter::span(&crate::meter_points::MIRROR_END_HAD);
    let idx = index_of(game, board, after, &goal.says);
    if !parse(game, &goal.says).parts.iter().all(|p| p.holds_in(game, &idx)) { return false; }
    let (rs, _) = replies(game, board, after, goal, &[], None, judge);
    rs.iter().all(|x| x.labels.is_empty())
}

/// PLAN 79.84, THE FLOOR OF A GAIN, SAID ONCE, BESIDE `end_had` (SYSTEM_SPEC 11 "The heap's key is weighted by the stake", the roots from the stake down; ledger rows 73, 90): after our one step the unit of ours that stands on `at` has taken what was there (worth `taken`, the given worth of the unit the root is about), and the gain is KEPT when no legal reply of the other side wins back as much: for each reply that takes a unit, its worth less what we win on that place by the exchange (`arrival::exchange`, the one exchange, either side free to stop), and the greatest of these (never below nought) is less than `taken`. Takes: the game, the judge, the position `after` our step (the other side to move), our side, the place and the worth taken. Returns whether the gain is kept. It lists no kind of step and tries no step of ours: it reads the replies of the other side, as the floor of the end does.
pub fn gain_kept<G: Game + Placed, J: Judge>(game: &G, judge: &J, after: &G::State, us: Role, at: Place, taken: i64) -> bool {
    let _m = cs_base::meter::span(&crate::meter_points::MIRROR_GAIN_KEPT);
    if !game.cells(after).iter().any(|c| c.0 == us && c.2 == at) { return false; }
    let kinds = game.kind_names();
    let mut back = 0;
    for m in game.moves(after) {
        let (_, took) = game.move_info(after, &m);
        let Some(t) = took else { continue };
        let (_, to) = game.move_ends(after, &m);
        let q = game.apply(after, &m);
        back = back.max(judge.worth(&kinds[t as usize]) - exchange(game, &q, to, judge, &kinds));
    }
    back < taken
}

/// PLAN 79.86, WHAT OUR UNITS LOSE BY THE EXCHANGE, SAID ONCE (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 85): after our step (`after`, the other side to move) the most the other side wins by the exchange at any unit of ours (`arrival::exchange`, the one exchange, either side free to stop), never below nought. Called by `unit_lost` and by the roots' stage (a step for a unit of ours is a floor only where what is lost after it is not more than the step took).
pub fn exchange_loss<G: Game + Placed, J: Judge>(game: &G, judge: &J, after: &G::State, us: Role) -> i64 {
    let _m = cs_base::meter::span(&crate::meter_points::MIRROR_EXCHANGE_LOSS);
    let kinds = game.kind_names();
    game.cells(after).into_iter().filter(|c| c.0 == us).map(|c| exchange(game, after, c.2, judge, &kinds)).max().unwrap_or(0).max(0)
}

/// PLAN 79.93, THE STATE A STEP LEAVES (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game", (e) "the state the move leaves"): after our step (`after`, the other side to move) the position when the other side has won what it wins by the exchange: at the unit of ours where it wins most (`exchange_loss`'s own reading, `arrival::exchange`), the exchange there played out (`arrival::exchange_played`); where it wins nothing the position is `after`. It is the one place the exchange is played and not only valued; `Worth::of` is asked of its result.
pub fn state_left<G: Game + Placed, J: Judge>(game: &G, judge: &J, after: &G::State, us: Role) -> G::State {
    let _m = cs_base::meter::span(&crate::meter_points::STATE_LEFT);
    let kinds = game.kind_names();
    let mut best: Option<(Place, i64)> = None;
    for c in game.cells(after).into_iter().filter(|c| c.0 == us) {
        let v = exchange(game, after, c.2, judge, &kinds);
        if v > 0 && best.is_none_or(|b| v > b.1) { best = Some((c.2, v)); }
    }
    match best { Some((at, _)) => crate::arrival::exchange_played(game, after, at, judge, &kinds), None => after.clone() }
}

/// PLAN 79.86, A UNIT OF OURS LOST BY THE EXCHANGE: after our step some unit of ours stands where the exchange the other side wins is above nought (`exchange_loss`). Called by the stretch (a step that leaves a unit lost is refused).
pub fn unit_lost<G: Game + Placed, J: Judge>(game: &G, judge: &J, after: &G::State, us: Role) -> bool { exchange_loss(game, judge, after, us) > 0 }

/// PLAN 79.103: the replies the other side has at a position (a count): what a proof against every reply was made against. The one place a count of replies is made outside the stretch.
pub fn reply_count<G: Game + Placed>(game: &G, after: &G::State) -> u32 { game.moves(after).len() as u32 }

/// PLAN 79.86, THE FLOOR OF A TAKING, SAID ONCE, BESIDE `gain_kept` (SYSTEM_SPEC 11 "The end of the game for us, forced within the limit", "The roots are made and read stage by stage from the stake down"; ledger rows 91, 90): the step `m` of ours, made at `before` with `after` as the result (the other side to move), takes a unit (worth `taken`, the given worth of its kind) and the gain is KEPT (`gain_kept`). Takes: the game, the judge, the position before, the step, the position after, our side. Returns the worth taken where the step takes a unit and keeps the gain, else None. The stretch for a root of gain asks it at the last own move of the line (`stretch.rs`), the stage asks `gain_kept` itself for a step it names; no kind of step is listed.
pub fn gain_taken<G: Game + Placed, J: Judge>(game: &G, judge: &J, before: &G::State, m: &G::Move, after: &G::State, us: Role) -> Option<i64> {
    let _m = cs_base::meter::span(&crate::meter_points::MIRROR_GAIN_TAKEN);
    let (_, took) = game.move_info(before, m);
    let t = took?;
    let (_, to) = game.move_ends(before, m);
    let taken = judge.worth(&game.kind_names()[t as usize]);
    if gain_kept(game, judge, after, us, to, taken) { Some(taken) } else { None }
}
