//! PLAN 79.70 PART G, LAYER 4: THE ROOT GOALS OF A POSITION FOR BOTH SIDES, FROM THE STAKE DOWN (SYSTEM_SPEC 11 block "The analysis goes from the stake down"; ledger rows 73, 72, 71, 70; piece: tactical reasoner). Game-free: no kind, place or side is named; the leader's kind and the worths are arguments (`Given`), read as data by the driver
//! from rules/given/<game>/royal.json and worth.json.
//!
//! THE WORK. For the side to move (the asker) the roots of every target of both sides, in the order of the stake, the asker's own before the other side's at one stake: (1) the asker's own leader (stake `Royal`): the other side's imagined end of it (`endpicture::imagine_end` asked from the other side), read by the same
//! tree from its side; where that says one move or needs, the asker's goals are the rows that put a defect into that plan (a place of its line that a unit of ours stands on, a place from which a unit of ours bears on its stop, the taking of its unit); where it has no plan the root is ticked safe; (2) the other side's leader, as built
//! (79.68): the lacks of its first imagined end, all of them one end; (3) down the given worths, each unit of the asker then each unit of the other side of that worth: for the other side's unit the goal that a unit of the asker bears on its place, with the exchange there won (`arrival::exchange`: asked now
//! of the position, `Ask::Won`); for the asker's own unit, read from the other side: the other side's bearing on it and the exchange there (lost for us if it wins something), and our goals are the rows that put a defect into its plan, or the taking of the bearer. The stake only orders the reading; it is never the value of a move.
//!
//! INTERFACE (written before the body).
//!   `Given { leader, worths }`          the royal kind and the worths by kind (data of the given knowledge layer; the leader carries none: its stake is `Stake::Royal`).
//!   `Params { k, end_nodes, tree_nodes }`   the caller's limits: own moves, arrival's budget for an imagined end, the tree's budget for one analysis of the other side.
//!   `roots(game, board, state, asker, given, params, judge) -> Vec<Root>`   the roots in the order of the stake (`Root { why, label, stake, ticked, ends, notes }`: `ticked` says why nothing is asked; `ends` are alternatives, each a list of goals that must all hold, every goal with the root's stake).
//!   `analyse(game, board, state, asker, given, params, mode, judge, limits) -> Analysis`   the roots and ONE heap over the ends of all of them (`subgoal::expand_ends`), with, per root, its ends' trees; `Analysis::first()` the first root not ticked that has a plan and its best end.
//!   Called by: tactics/examples/subgoal_print.rs (`analyse`), tests/subgoal_79_70.rs. Nothing in the wake calls it.
use crate::arrival::exchange;
use crate::endpicture::{imagine_end, Ask, EndAsk, ImaginedEnd, Limits as EndLimits, Target};
use crate::ledger::Judge;
use crate::subgoal::{expand_ends, replay, row_holds, start_of, FewestOwnMoves, Forest, Goal, Limits, Mode, Stake, Tree, Verdict};
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};

/// The given knowledge the roots are made from: the leader's kind and the worths of the other kinds.
#[derive(Debug, Clone)]
pub struct Given { pub leader: Kind, pub worths: Vec<(Kind, i64)> }

#[derive(Debug, Clone, Copy)]
pub struct Params { pub k: u32, pub end_nodes: u64, pub tree_nodes: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Why { OwnLeader, TheirLeader, OwnUnit { kind: Kind, at: Place }, TheirUnit { kind: Kind, at: Place } }

/// One root: what it is about, its stake, why it is ticked (None: it asks something), and the alternatives asked.
#[derive(Debug, Clone)]
pub struct Root { pub why: Why, pub label: String, pub stake: Stake, pub ticked: Option<String>, pub ends: Vec<Vec<Goal>>, pub notes: Vec<String> }

fn lit(rel: &str, neg: bool, args: &[&str]) -> Lit { let l = Lit::pos(rel, args); if neg { l.negated() } else { l } }

/// The rows that put a defect into a plan of the other side (`plan`: its steps), asked of the asker: a place of the line of a step that a unit of ours may stand on, a unit of ours bearing on a stop, the taking of the unit about to move. Read at the position as it stands.
fn plan_rows<G: Game + Placed>(g: &G, board: &Static, foe_state: &G::State, us: Role, foe: Role, plan: &[(Place, Place)]) -> Vec<Lit> {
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

/// The goals of an imagined end: its lacks that are plain bear rows, the closed places kept closed.
pub fn end_goals(side: Role, e: &ImaginedEnd) -> Vec<Goal> {
    let kept: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
    e.need.unmet[..e.lack_count].iter().filter(|r| r.relation == BEAR && !r.neg && matches!(r.args.get(1), Some(Arg::Var(v)) if v.starts_with('k'))).map(|r| Goal::new(side, r.clone()).keeping(kept.clone())).collect()
}

fn bear_goal(g: &impl Game, side: Role, at: Place, places: &[String]) -> Lit { lit(BEAR, false, &[g.roles()[side].as_str(), "?k", "?p", places[at as usize].as_str()]) }

#[allow(clippy::too_many_arguments)]
fn foe_reading<G: Game + Placed, J: Judge>(g: &G, board: &Static, foe_state: &G::State, foe: Role, goals: Vec<Goal>, p: &Params, judge: &J) -> (Vec<Tree>, bool) {
    let f = expand_ends(g, board, foe_state, &[goals], Mode::BestFirst, &FewestOwnMoves, judge, Limits { k: p.k, nodes: p.tree_nodes }, &mut cs_rep::working::WorkingMemory::new());
    let trees = f.ends.into_iter().next().unwrap_or_default();
    let _ = (board, foe);
    let said = !trees.is_empty() && trees.iter().all(|t| t.verdict.said());
    (trees, said)
}

/// THE ROOTS (see the header).
pub fn roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let foe = g.other(asker);
    let (places, kinds, roles) = (g.place_names(), g.kind_names(), g.roles());
    let mut out: Vec<Root> = vec![];
    let Some(mine) = start_of(g, state, asker) else { return out };
    let Some(theirs) = start_of(g, state, foe) else { return out };
    let own_units = |s: &G::State, side: Role, kind: Kind| -> Vec<Place> { g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() };
    let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
    // (1) our own leader, read from the other side
    for at in own_units(&mine, asker, given.leader) {
        let mut r = Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: None, ends: vec![], notes: vec![] };
        let list = imagine_end(&EndAsk { game: g, board, state: &theirs, asker: foe, target: Target { side: asker, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
        match list.ends.first() {
            None => r.ticked = Some("the other side imagines no end of it within its own moves (safe as far as read)".into()),
            Some(e) => {
                let goals = end_goals(foe, e);
                r.notes.push(format!("the other side's nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[given.leader as usize], e.at_name, e.price, e.lack_count));
                if goals.is_empty() { r.ticked = Some("its end has no lack the tree reads".into()); }
                else {
                    let (trees, said) = foe_reading(g, board, &theirs, foe, goals, p, judge);
                    for t in &trees { r.notes.push(format!("its lack {} : {}{}", t.words, t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default())); }
                    if !said { r.ticked = Some("its end has no plan the tree finds within k own moves: safe as far as read".into()); }
                    else {
                        let mut rows: Vec<Lit> = vec![];
                        for t in &trees { for l in plan_rows(g, board, &theirs, asker, foe, &t.plan()) { if !rows.contains(&l) { rows.push(l); } } }
                        r.ends = rows.into_iter().map(|l| vec![Goal::new(asker, l).staking(Stake::Royal)]).collect();
                        if r.ends.is_empty() { r.notes.push("its plan has no row we can put a defect into".into()); }
                    }
                }
            }
        }
        out.push(r);
    }
    // (2) the other side's leader
    for at in own_units(&theirs, foe, given.leader) {
        let mut r = Root { why: Why::TheirLeader, label: format!("their {} on {}: our end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: None, ends: vec![], notes: vec![] };
        let list = imagine_end(&EndAsk { game: g, board, state: &mine, asker, target: Target { side: foe, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
        match list.ends.first() {
            None => r.ticked = Some("no end of it is imagined within k own moves".into()),
            Some(e) => {
                r.notes.push(format!("nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[given.leader as usize], e.at_name, e.price, e.lack_count));
                let goals: Vec<Goal> = end_goals(asker, e).into_iter().map(|x| x.staking(Stake::Royal)).collect();
                if goals.is_empty() { r.ticked = Some("its end has no lack the tree reads".into()); } else { r.ends = vec![goals]; }
            }
        }
        out.push(r);
    }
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
                        // our unit, read from the other side: does it bear on the place, and is the exchange there lost for us?
                        let mut r = Root { why: Why::OwnUnit { kind, at }, label: format!("our {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), stake, ticked: None, ends: vec![], notes: vec![] };
                        let row = bear_goal(g, foe, at, &places);
                        let bears = row_holds(g, &theirs, &row, None);
                        let lost = exchange(g, &theirs, at, judge, &kinds);
                        r.notes.push(format!("the other side bears on it now: {bears}; the exchange it wins there now: {lost}"));
                        if bears && lost > 0 {
                            // borne on and not held: take a bearer, or hold the place the exchange is on, or leave
                            let bearers: Vec<Place> = g.cells(&theirs).into_iter().filter(|c| c.0 == foe && g.bearing_from(&theirs, c.0, c.1, c.2).contains(&at)).map(|c| c.2).collect();
                            for b in bearers { r.ends.push(vec![Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[b as usize].as_str()])).staking(stake)]); }
                            r.ends.push(vec![Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[at as usize].as_str()])).staking(stake)]);
                        } else if bears { r.ticked = Some("borne on, and the exchange there is not lost".into()); }
                        else {
                            let (trees, said) = foe_reading(g, board, &theirs, foe, vec![Goal::new(foe, row.clone())], p, judge);
                            for t in &trees { r.notes.push(format!("its goal {} : {}{}", t.words, t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default())); }
                            if !said { r.ticked = Some("the other side cannot bear on it within k own moves: safe as far as read".into()); }
                            else {
                                let mut rows: Vec<Lit> = vec![];
                                for t in &trees { for l in plan_rows(g, board, &theirs, asker, foe, &t.plan()) { if !rows.contains(&l) { rows.push(l); } } }
                                r.ends = rows.into_iter().map(|l| vec![Goal::new(asker, l).staking(stake)]).collect();
                            }
                        }
                        out.push(r);
                    } else {
                        // their unit: a unit of ours must bear on its place and the exchange there must be won
                        let mut r = Root { why: Why::TheirUnit { kind, at }, label: format!("their {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), stake, ticked: None, ends: vec![], notes: vec![] };
                        let row = bear_goal(g, asker, at, &places);
                        let bears = row_holds(g, &mine, &row, None);
                        let won = exchange(g, &mine, at, judge, &kinds);
                        r.notes.push(format!("we bear on it now: {bears}; the exchange we win there now (Ask::Won): {won}"));
                        if bears && won > 0 { r.ticked = Some("borne on and the exchange is won now: a gain on offer".into()); }
                        else { r.ends = vec![vec![Goal::new(asker, row).staking(stake)]]; }
                        out.push(r);
                    }
                }
            }
        }
    }
    out
}

/// The roots and the trees of their ends, read from one heap.
#[derive(Debug, Clone)]
pub struct Analysis { pub roots: Vec<Root>, pub forest: Forest, /** per root: the index of its first end in the forest */ pub first_end: Vec<usize> }

impl Analysis {
    /// The trees of the ends of root `i`.
    pub fn trees(&self, i: usize) -> &[Vec<Tree>] { let a = self.first_end[i]; &self.forest.ends[a..a + self.roots[i].ends.len()] }
    /// The first root, in the order of the stake, that is not ticked and has an end whose goals all have a plan: (root, end, the cost in own moves).
    pub fn first(&self) -> Option<(usize, usize, u32)> {
        for (i, r) in self.roots.iter().enumerate() {
            if r.ticked.is_some() { continue; }
            let mut best: Option<(usize, u32)> = None;
            for (e, goals) in self.trees(i).iter().enumerate() {
                let cost: Option<u32> = goals.iter().map(|t| t.verdict.cost()).sum();
                if let Some(c) = cost { if c > 0 && best.is_none_or(|b| c < b.1) { best = Some((e, c)); } }
            }
            if let Some((e, c)) = best { return Some((i, e, c)); }
        }
        None
    }
}

/// THE ROOTS AND THEIR ANALYSIS (see the header).
#[allow(clippy::too_many_arguments)]
pub fn analyse<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, mode: Mode, judge: &J, limits: Limits) -> Analysis {
    let rs = roots(g, board, state, asker, given, p, judge);
    let mut all: Vec<Vec<Goal>> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let start = start_of(g, state, asker);
    let forest = match start { Some(s) => expand_ends(g, board, &s, &all, mode, &FewestOwnMoves, judge, limits, &mut cs_rep::working::WorkingMemory::new()), None => Forest { ends: vec![], log: vec![], stats: Default::default(), read: Default::default() } };
    Analysis { roots: rs, forest, first_end }
}

/// The names of the moves of a tree's plan, replayed (the other side passing).
pub fn plan_names<G: Game + Placed, J: Judge>(g: &G, state: &G::State, tree: &Tree, judge: &J) -> Vec<String> { replay(g, state, &tree.goal, &tree.plan(), judge).names }

/// Whether every goal of an end has a verdict that says a plan.
pub fn end_said(trees: &[Tree]) -> bool { !trees.is_empty() && trees.iter().all(|t| matches!(t.verdict, Verdict::OneMove { .. } | Verdict::Needs { .. } | Verdict::Holds)) }
