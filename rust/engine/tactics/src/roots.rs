//! PLAN 79.75 STEP 4, LAYER 4: THE ROOT GOALS OF A POSITION FOR BOTH SIDES, FROM THE STAKE DOWN, AS GOALS (SYSTEM_SPEC 11 blocks "The analysis goes from the stake down", "THE ANALYSIS CORE, ONE DESIGN" table row "Which goals a position has"; ledger rows 73, 72, 70, 82; piece: tactical reasoner). Game-free: no kind, place or side is named; the leader's kind and the worths are arguments (`Given`).
//! A MAKER: it returns GOALS and nothing plans in it. For the side to move (the asker) the roots of every target of both sides, in the order of the stake, the asker's own before the other side's at one stake: (1) the asker's own leader (stake `Royal`): the other side's imagined end of it, read by the SAME analysis from its side (one memory); where that says one move or needs, the asker's goals are the rows that
//! put a defect into that plan; (2) the other side's leader: its first imagined end as ONE goal (an 'and', had together); (3) down the given worths, each unit of the asker then each unit of the other side of that worth. ALL the roots of the asker go into ONE `subgoal::analyse` (one arena, one heap, one memory). The stake only orders the reading.
//! INTERFACE.
//!   `Given { leader, worths }`, `Params { k, end_nodes, tree_nodes }`   as before.
//!   `roots(game, board, state, asker, given, params, judge) -> Vec<Root>`   `Root { why, label, stake, ticked, ends, notes }`: `ends` are alternatives, each ONE `Goal` of the asker.
//!   `analyse(game, board, state, asker, given, params, judge, limits, memory) -> Analysis`   the roots and ONE analysis over the ends of all of them; `Analysis::first()` the first root not ticked that has a plan and its best end.
//!   Called by: tactics/examples/subgoal_print.rs (`analyse`), tests/roots_79_75.rs.
use crate::arrival::exchange;
use crate::endpicture::{end_goal, imagine_nearest, Ask, EndAsk, ImaginedEnd, Limits as EndLimits, Target};
use crate::ledger::Judge;
use crate::subgoal::reading::{parse, start_of};
use crate::subgoal::{analyse as analyse_goals, index_of, Analysis as Read, Goal, Limits, Shown, Stake, Stretching, HOPEFUL_PRIORITY};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;

/// The given knowledge the roots are made from: the leader's kind and the worths of the other kinds.
#[derive(Debug, Clone)]
pub struct Given { pub leader: Kind, pub worths: Vec<(Kind, i64)> }

#[derive(Debug, Clone, Copy)]
pub struct Params { pub k: u32, pub end_nodes: u64, pub tree_nodes: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Why { OwnLeader, TheirLeader, OwnUnit { kind: Kind, at: Place }, TheirUnit { kind: Kind, at: Place } }

/// One root: what it is about, its stake, why it is ticked (None: it asks something), and the alternatives asked (each ONE goal).
#[derive(Debug, Clone)]
pub struct Root { pub why: Why, pub label: String, pub stake: Stake, pub ticked: Option<String>, pub ends: Vec<Goal>, pub notes: Vec<String> }

fn lit(rel: &str, neg: bool, args: &[&str]) -> Lit { let l = Lit::pos(rel, args); if neg { l.negated() } else { l } }

/// The rows that put a defect into a plan of the other side (`plan`: its steps), asked of the asker: a place of the line of a step that a unit of ours may stand on, a unit of ours bearing on a stop, the taking of the unit about to move. Read at the position as it stands.
fn rows_against<G: Game + Placed>(g: &G, board: &Static, foe_state: &G::State, us: Role, foe: Role, plan: &[(Place, Place)]) -> Vec<Lit> {
    let (places, kinds, roles) = (g.place_names(), g.kind_names(), g.roles());
    let cells = g.cells(foe_state);
    let mut rows: Vec<Lit> = vec![];
    let mut push = |l: Lit| if !rows.contains(&l) { rows.push(l) };
    for &(from, to) in plan {
        for line in board.board().common_lines(from, to) { for q in board.board().strictly_between(line, from, to) { if !cells.iter().any(|c| c.2 == q) { push(lit(UNIT, false, &[roles[us].as_str(), "?k", places[q as usize].as_str()])); } } }
        push(lit(BEAR, false, &[roles[us].as_str(), "?k", "?p", places[to as usize].as_str()]));
        if let Some(c) = cells.iter().find(|c| c.2 == from && c.0 == foe) { push(lit(UNIT, true, &[roles[foe].as_str(), kinds[c.1 as usize].as_str(), places[from as usize].as_str()])); }
    }
    rows
}

fn bear_goal(g: &impl Game, side: Role, at: Place, places: &[String]) -> Lit { lit(BEAR, false, &[g.roles()[side].as_str(), "?k", "?p", places[at as usize].as_str()]) }

/// Whether a goal of one row holds on the board as it stands (layer 1's rows of it).
fn holds_now<G: Game + Placed>(g: &G, board: &Static, s: &G::State, goal: &Goal) -> bool { let idx = index_of(g, board, s, &goal.says); parse(g, &goal.says).parts.iter().all(|p| p.holds_in(g, &idx)) }

/// The other side's goal read by the same analysis from its side: the shown goal.
fn foe_reading<G: Game + Placed, J: Judge>(g: &G, board: &Static, foe_state: &G::State, foe: Role, goal: Goal, p: &Params, judge: &J) -> Shown {
    analyse_goals(g, board, foe_state, foe, &[goal], &HOPEFUL_PRIORITY, judge, Limits::new(p.k, p.tree_nodes), &mut WorkingMemory::new(), None).shown.remove(0)
}

fn end_of<G: Game + Placed>(g: &G, side: Role, leader: Kind, e: &ImaginedEnd) -> Goal { end_goal(g, side, leader, e) }

/// PLAN 79.82: THE ROOTS OF THE STAKE `Win` ALONE (part (2) of `roots`, the one body): the other side's leader, our end of it as ONE goal. Made first by `analyse_staged`: what the end of the game for us in one own move needs is these roots and nothing else.
pub fn win_roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let foe = g.other(asker);
    let (places, kinds) = (g.place_names(), g.kind_names());
    let mut out: Vec<Root> = vec![];
    let Some(mine) = start_of(g, state, asker) else { return out };
    let Some(theirs) = start_of(g, state, foe) else { return out };
    let own_units = |s: &G::State, side: Role, kind: Kind| -> Vec<Place> { g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() };
    let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
    for at in own_units(&theirs, foe, given.leader) {
        let mut r = Root { why: Why::TheirLeader, label: format!("their {} on {}: our end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Win, ticked: None, ends: vec![], notes: vec![] };
        let list = imagine_nearest(&EndAsk { game: g, board, state: &mine, asker, target: Target { side: foe, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
        match list.ends.first() {
            None => r.ticked = Some("no end of it is imagined within k own moves".into()),
            Some(e) => {
                r.notes.push(format!("nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[given.leader as usize], e.at_name, e.price, e.lack_count));
                r.ends = vec![end_of(g, asker, given.leader, e).staking(Stake::Win)];
            }
        }
        out.push(r);
    }
    out
}

/// THE ROOTS (see the head).
pub fn roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let foe = g.other(asker);
    let (places, kinds, _roles) = (g.place_names(), g.kind_names(), g.roles());
    let mut out: Vec<Root> = vec![];
    let Some(mine) = start_of(g, state, asker) else { return out };
    let Some(theirs) = start_of(g, state, foe) else { return out };
    let own_units = |s: &G::State, side: Role, kind: Kind| -> Vec<Place> { g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() };
    let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
    // (1) our own leader, read from the other side
    for at in own_units(&mine, asker, given.leader) {
        let mut r = Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: None, ends: vec![], notes: vec![] };
        let list = imagine_nearest(&EndAsk { game: g, board, state: &theirs, asker: foe, target: Target { side: asker, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
        match list.ends.first() {
            None => r.ticked = Some("the other side imagines no end of it within its own moves (safe as far as read)".into()),
            Some(e) => {
                let goal = end_of(g, foe, given.leader, e);
                r.notes.push(format!("the other side's nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[given.leader as usize], e.at_name, e.price, e.lack_count));
                let t = foe_reading(g, board, &theirs, foe, goal, p, judge);
                r.notes.push(format!("its end: {}{}", t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default()));
                if !t.verdict.said() { r.ticked = Some("its end has no plan the analysis finds within k own moves: safe as far as read".into()); }
                else {
                    let mut rows: Vec<Lit> = vec![];
                    for l in rows_against(g, board, &theirs, asker, foe, &t.plan) { if !rows.contains(&l) { rows.push(l); } }
                    r.ends = rows.into_iter().map(|l| Goal::new(asker, l).staking(Stake::Royal)).collect();
                    if r.ends.is_empty() { r.notes.push("its plan has no row we can put a defect into".into()); }
                }
            }
        }
        out.push(r);
    }
    // (2) the other side's leader
    out.extend(win_roots(g, board, state, asker, given, p, judge));
    // (3) down the given worths: each unit of ours, then each of theirs, of one worth
    let mut worths = given.worths.clone();
    worths.sort_by_key(|w| std::cmp::Reverse(w.1));
    let mut i = 0;
    while i < worths.len() {
        let w = worths[i].1;
        let group: Vec<Kind> = worths[i..].iter().take_while(|x| x.1 == w).map(|x| x.0).collect();
        i += group.len();
        for side in [asker, foe] {
            for &kind in &group {
                for at in own_units(&mine, side, kind) {
                    let stake = Stake::Worth(w);
                    if side == asker {
                        let mut r = Root { why: Why::OwnUnit { kind, at }, label: format!("our {} on {} (worth {w})", kinds[kind as usize], places[at as usize], ), stake, ticked: None, ends: vec![], notes: vec![] };
                        let row = Goal::new(foe, bear_goal(g, foe, at, &places));
                        let bears = holds_now(g, board, &theirs, &row);
                        let lost = exchange(g, &theirs, at, judge, &kinds);
                        r.notes.push(format!("the other side bears on it now: {bears}; the exchange it wins there now: {lost}"));
                        if bears && lost > 0 {
                            let bearers: Vec<Place> = g.cells(&theirs).into_iter().filter(|c| c.0 == foe && g.bearing_from(&theirs, c.0, c.1, c.2).contains(&at)).map(|c| c.2).collect();
                            for b in bearers { r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[b as usize].as_str()])).staking(stake)); }
                            r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[at as usize].as_str()])).staking(stake));
                        } else if bears { r.ticked = Some("borne on, and the exchange there is not lost".into()); }
                        else {
                            let t = foe_reading(g, board, &theirs, foe, row.clone(), p, judge);
                            r.notes.push(format!("its goal: {}{}", t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default()));
                            if !t.verdict.said() { r.ticked = Some("the other side cannot bear on it within k own moves: safe as far as read".into()); }
                            else {
                                let mut rows: Vec<Lit> = vec![];
                                for l in rows_against(g, board, &theirs, asker, foe, &t.plan) { if !rows.contains(&l) { rows.push(l); } }
                                r.ends = rows.into_iter().map(|l| Goal::new(asker, l).staking(stake)).collect();
                            }
                        }
                        out.push(r);
                    } else {
                        let mut r = Root { why: Why::TheirUnit { kind, at }, label: format!("their {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), stake, ticked: None, ends: vec![], notes: vec![] };
                        let goal = Goal::new(asker, bear_goal(g, asker, at, &places));
                        let bears = holds_now(g, board, &mine, &goal);
                        let won = exchange(g, &mine, at, judge, &kinds);
                        r.notes.push(format!("we bear on it now: {bears}; the exchange we win there now (Ask::Won): {won}"));
                        if bears && won > 0 { r.ticked = Some("borne on and the exchange is won now: a gain on offer".into()); }
                        else { r.ends = vec![goal.staking(stake)]; }
                        out.push(r);
                    }
                }
            }
        }
    }
    out
}

/// The roots and the one analysis of their ends.
#[derive(Debug, Clone)]
pub struct Analysis { pub roots: Vec<Root>, pub read: Read, /** per root: the index of its first end among the goals read */ pub first_end: Vec<usize> }

impl Analysis {
    /// The shown goals of the ends of root `i`.
    pub fn shown(&self, i: usize) -> &[Shown] { let a = self.first_end[i]; &self.read.shown[a..a + self.roots[i].ends.len()] }
    /// The first root, in the order of the stake, that is not ticked and has an end with a plan: (root, end, the cost in own moves).
    pub fn first(&self) -> Option<(usize, usize, u32)> {
        for (i, r) in self.roots.iter().enumerate() {
            if r.ticked.is_some() { continue; }
            let mut best: Option<(usize, u32)> = None;
            for (e, t) in self.shown(i).iter().enumerate() { if let Some(c) = t.verdict.cost() { if c > 0 && best.is_none_or(|b| c < b.1) { best = Some((e, c)); } } }
            if let Some((e, c)) = best { return Some((i, e, c)); }
        }
        None
    }
}

/// THE ROOTS AND THEIR ANALYSIS (see the head): every end of every root a root of ONE analysis.
#[allow(clippy::too_many_arguments)]
pub fn analyse<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory) -> Analysis {
    let rs = roots(g, board, state, asker, given, p, judge);
    let mut all: Vec<Goal> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, None);
    Analysis { roots: rs, read, first_end }
}

/// PLAN 79.82: THE ROOTS AND THEIR ANALYSIS, THE END OF THE GAME FIRST (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", the roots from the stake down; ledger rows 73, 71): the roots of the stake `Win` are made and read alone first; where one has the end of the game for us in one own move (`Analysis::won`) nothing can happen before it and no other root is made; otherwise every root is made and ALL their ends are the roots of ONE analysis (the first reading is carried in `mem`, the memory held, not read again). `stretch`: the stretch search of the driver, asked of the first root as `subgoal::analyse` asks it.
#[allow(clippy::too_many_arguments)]
pub fn analyse_staged<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    let win = win_roots(g, board, state, asker, given, p, judge);
    let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
    if !ends.is_empty() {
        let read = analyse_goals(g, board, state, asker, &ends, &HOPEFUL_PRIORITY, judge, limits, mem, None);
        if read.won.is_some() {
            let mut first_end = vec![];
            let mut at = 0;
            for r in &win { first_end.push(at); at += r.ends.len(); }
            return Analysis { roots: win, read, first_end };
        }
    }
    let rs = roots(g, board, state, asker, given, p, judge);
    let mut all: Vec<Goal> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, stretch);
    Analysis { roots: rs, read, first_end }
}

/// Whether a shown goal has a verdict that says a plan.
pub fn end_said(t: &Shown) -> bool { t.verdict.said() }

#[allow(dead_code)]
fn _formula_used(_: &Formula) {}
