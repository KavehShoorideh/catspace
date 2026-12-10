//! PLAN 79.75 STEP 4, LAYER 4: THE ROOT GOALS OF A POSITION FOR BOTH SIDES, FROM THE STAKE DOWN, AS GOALS (SYSTEM_SPEC 11 blocks "The analysis goes from the stake down", "THE ANALYSIS CORE, ONE DESIGN" table row "Which goals a position has"; ledger rows 73, 72, 70, 82; piece: tactical reasoner). Game-free: no kind, place or side is named; the leader's kind and the worths are arguments (`Given`).
//! A MAKER: it returns GOALS and nothing plans in it. For the side to move (the asker) the roots of every target of both sides, in the order of the stake, the asker's own before the other side's at one stake: (1) the asker's own leader (stake `Royal`): the other side's imagined end of it, read by the SAME analysis from its side (one memory); where that says one move or needs, the asker's goals are the rows that
//! put a defect into that plan; (2) the other side's leader: its first imagined end as ONE goal (an 'and', had together); (3) down the given worths, each unit of the asker then each unit of the other side of that worth. ALL the roots of the asker go into ONE `subgoal::analyse` (one arena, one heap, one memory). The stake only orders the reading.
//! INTERFACE.
//!   `Given { leader, worths }`, `Params { k, end_nodes, tree_nodes }`   as before.
//!   `roots(game, board, state, asker, given, params, judge) -> Vec<Root>`   `Root { why, label, stake, ticked, ends, notes }`: `ends` are alternatives, each ONE `Goal` of the asker.
//!   `analyse(game, board, state, asker, given, params, judge, limits, memory) -> Analysis`   the roots and ONE analysis over the ends of all of them; `Analysis::first()` the first root not ticked that has a plan and its best end.
//!   Called by: tactics/examples/subgoal_print.rs (`analyse`), tests/roots_79_75.rs.
//!   PLAN 79.92 (SYSTEM_SPEC 11 "What is known from having read a position is held in the working memory" (a); ledger row 93): every maker that imagines the end (`nearest_end`, `end_maker`'s closure, `win_roots`, `Seat::own_leader`, `roots`, `Cx::end_proposal`) takes the working memory first and asks `subgoal::kept::imagined`; the proposers' `top`, `make` and `below` take it too.
use crate::arrival::exchange;
use crate::endpicture::{end_goal, Ask, EndAsk, ImaginedEnd, Limits as EndLimits, Target};
use crate::subgoal::kept::{imagined, Imagining};
use crate::ledger::Judge;
use crate::subgoal::reading::{ends_without_our_win, parse, start_of};
use crate::subgoal::replies::{end_had, gain_kept, state_left};
use crate::subgoal::entries::keep_held as keep_entry;
use crate::assembly::Assembly;
use crate::subgoal::shell::{mixture, step_outcomes, Against, StandsAgainst, At, Bounds, Decider, Found, Gathering, Making, Near, Outcomes, Proposal, Proposer, Searched, Searcher, KindCard, KindStanding, Spent, Standing, Stop, TooFar, Unread, Way, Worth};
use crate::subgoal::{Priority, analyse as analyse_goals, analyse_until, Keep, Long, index_of, single_moves, Analysis as Read, Chance, Drop, Goal, Key, Limits, Numbers, Outlook, PictureAsk, Plan, Read as Reading, Shown, Step, Stretching, Strat, Verdict, HOPEFUL_PRIORITY};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::Lit;
use cs_rep::working::{EntryId, HowFar, WorkingMemory};

/// The given knowledge the roots are made from: the leader's kind and the worths of the other kinds.
#[derive(Debug, Clone)]
pub struct Given { pub leader: Kind, pub worths: Vec<(Kind, i64)> }

#[derive(Debug, Clone, Copy)]
pub struct Params { pub k: u32, pub end_nodes: u64, pub tree_nodes: u64 }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Why { OwnLeader, TheirLeader, OwnUnit { kind: Kind, at: Place }, TheirUnit { kind: Kind, at: Place } }

/// One root: what it is about, its stake, why it is ticked (None: it asks something), and the alternatives asked (each ONE goal).
#[derive(Debug, Clone)]
pub struct Root { pub why: Why, pub label: String, /** PLAN 79.93: the given worth of the group of units the root is about (the exchange's table; None for the end and for our leader) */ pub worth: Option<i64>, /** PLAN 79.93: the own moves of the nearest imagined end the root is about (None where it is not an end) */ pub near: Option<u32>, pub ticked: Option<String>, pub ends: Vec<Goal>, pub notes: Vec<String>, /** PLAN 79.84: for a root about our own leader or one of our units, the own moves the other side needs for what it wants of it, where its reading says (for a unit: 0 it holds now and the exchange is lost; 1 it has still to move before it takes; for the leader: 1 it has the end in one own move) */ pub threat: Option<u32> }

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
pub(crate) fn holds_now<G: Game + Placed>(g: &G, board: &Static, s: &G::State, goal: &Goal) -> bool { let idx = index_of(g, board, s, &goal.says); parse(g, &goal.says).parts.iter().all(|p| p.holds_in(g, &idx)) }

/// The other side's goal read by the same analysis from its side: the shown goal.
fn foe_reading<G: Game + Placed, J: Judge>(g: &G, board: &Static, foe_state: &G::State, foe: Role, goal: Goal, p: &Params, judge: &J) -> Shown {
    analyse_goals(g, board, foe_state, foe, &[goal], &HOPEFUL_PRIORITY, judge, Limits::new(p.k, p.tree_nodes), &mut WorkingMemory::new(), None).shown.remove(0)
}

fn end_of<G: Game + Placed>(g: &G, side: Role, leader: Kind, e: &ImaginedEnd) -> Goal { end_goal(g, side, leader, e) }

/// PLAN 79.83: THE END OF THE GAME FOR US AT A POSITION, as ONE goal, said once: the other side's leader's nearest imagined end read from `mine` (a position with `asker` to move), the goal staked `Win`, and the words that say it. Called by `win_roots` (the root's end) and by `win_stage` (the end at any position of the stretch for the roots of the end: `Stretching::end_at`).
pub fn nearest_end<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, mine: &G::State, asker: Role, leader: Kind, end_limits: EndLimits, judge: &J) -> Option<(Goal, String, u32)> {
    nearest_end_ways(mem, g, board, mine, asker, leader, end_limits, judge).map(|(goal, note, price, _)| (goal, note, price))
}

/// PLAN 79.119 (A), THE END AND ITS WAYS, the one body of `nearest_end` (which calls it): what `nearest_end` gives and, with it, the ways of that end (`endpicture::ImaginedEnd::ways`: arrival's ways, each one list of our own moves after which every part of the end holds, the other side passing). Takes what `nearest_end` takes; gives `(goal, words, price in own moves, ways)` of the first imagined end, None where none is. Called by `nearest_end` and by the setter kind `end_first_hand_made`.
#[allow(clippy::too_many_arguments)]
pub fn nearest_end_ways<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, mine: &G::State, asker: Role, leader: Kind, end_limits: EndLimits, judge: &J) -> Option<(Goal, String, u32, Vec<crate::arrival::Way>)> {
    let foe = g.other(asker);
    let kinds = g.kind_names();
    let list = imagined(mem, &EndAsk { game: g, board, state: mine, asker, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true }, Imagining::Nearest);
    let e = list.ends.first()?;
    Some((end_of(g, asker, leader, e), format!("nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[leader as usize], e.at_name, e.price, e.lack_count), e.price, e.ways.clone()))
}

/// PLAN 79.83: THE END AT A POSITION, for the driver's `Stretching::end_at` (the floor of the stretch for the roots of the end): a function from a position of the stretch (our move) to the end of the game for us there, as ONE goal (`nearest_end` read there with the limits of `p`), None where no end is imagined. The driver gives it beside its pictures; the first stage uses it at the last own move of the stretch.
pub fn end_maker<'a, G: Game + Placed, J: Judge>(g: &'a G, board: &'a Static, asker: Role, leader: Kind, p: &Params, judge: &'a J) -> impl Fn(&mut WorkingMemory, &G::State) -> Option<Goal> + 'a {
    // at the last own move of the stretch ONE own move is left: the end is imagined as far as one own move (`limits::END_LEAF_K`), not as far as the root's end is
    let end_limits = EndLimits { k: crate::limits::END_LEAF_K.min(p.k), nodes: p.end_nodes };
    move |m: &mut WorkingMemory, x: &G::State| { let mine = start_of(g, x, asker)?; nearest_end(m, g, board, &mine, asker, leader, end_limits, judge).map(|e| e.0) }
}

/// PLAN 79.82: THE ROOTS OF THE STAKE `Win` ALONE (part (2) of `roots`, the one body): the other side's leader, our end of it as ONE goal. Made first by `analyse_staged`: what the end of the game for us in one own move needs is these roots and nothing else.
pub fn win_roots<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let foe = g.other(asker);
    let (places, kinds) = (g.place_names(), g.kind_names());
    let mut out: Vec<Root> = vec![];
    let Some(mine) = start_of(g, state, asker) else { return out };
    // PLAN 79.84: where the leader stands is read from the cells, which do not depend on who is to move (the other side may have no move to be given here)
    let own_units = |s: &G::State, side: Role, kind: Kind| -> Vec<Place> { g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() };
    let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
    for at in own_units(state, foe, given.leader) {
        let mut r = Root { why: Why::TheirLeader, label: format!("their {} on {}: our end", kinds[given.leader as usize], places[at as usize]), worth: None, near: None, ticked: None, ends: vec![], notes: vec![], threat: None };
        match nearest_end(&mut *mem, g, board, &mine, asker, given.leader, end_limits, judge) {
            None => r.ticked = Some("no end of it is imagined within k own moves".into()),
            Some((goal, note, price)) => { r.notes.push(note); r.ends = vec![goal]; r.near = Some(price.max(1)); }
        }
        out.push(r);
    }
    out
}

/// PLAN 79.84: THE SEAT OF A POSITION'S ROOTS, the one maker of them (SYSTEM_SPEC 11 "The analysis goes from the stake down", "THE ANALYSIS CORE, ONE DESIGN" row "Which goals a position has"; ledger rows 73, 90). `mine`: the position with the asker to move; `theirs`: the same with the other side to move, None where the rules give the other side no move there (the roots that read the other side's reading of ours are then not made and say so; those that need only our own move are). `own_leader` and `worth` are the roots of ONE stake each, in the order of the stake; `roots` is every stake in that order.
pub struct Seat<'a, G: Game + Placed, J: Judge> { g: &'a G, board: &'a Static, asker: Role, foe: Role, given: &'a Given, p: &'a Params, judge: &'a J, mine: G::State, theirs: Option<G::State> }

impl<'a, G: Game + Placed, J: Judge> Seat<'a, G, J> {
    /// The seat of a position (None where the asker cannot be given the move).
    pub fn new(g: &'a G, board: &'a Static, state: &G::State, asker: Role, given: &'a Given, p: &'a Params, judge: &'a J) -> Option<Self> {
        let foe = g.other(asker);
        let mine = start_of(g, state, asker)?;
        let theirs = start_of(g, state, foe);
        Some(Seat { g, board, asker, foe, given, p, judge, mine, theirs })
    }

    fn units(&self, s: &G::State, side: Role, kind: Kind) -> Vec<Place> { self.g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() }

    /// ONE root about our own leader standing on `at`, read from the other side at `theirs` (the position with it to move): the other side's imagined end of it by the same analysis; where that has a plan, our goals are the rows that put a defect into it.
    fn leader_root(&self, mem: &mut WorkingMemory, theirs: &G::State, at: Place) -> Root {
        let (g, board, p, judge) = (self.g, self.board, self.p, self.judge);
        let (places, kinds) = (g.place_names(), g.kind_names());
        let (asker, foe, given) = (self.asker, self.foe, self.given);
        let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
        let mut r = Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[given.leader as usize], places[at as usize]), worth: None, near: None, ticked: None, ends: vec![], notes: vec![], threat: None };
        let list = imagined(mem, &EndAsk { game: g, board, state: theirs, asker: foe, target: Target { side: asker, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true }, Imagining::Nearest);
        match list.ends.first() {
            None => r.ticked = Some("the other side imagines no end of it within its own moves (safe as far as read)".into()),
            Some(e) => {
                let goal = end_of(g, foe, given.leader, e);
                r.notes.push(format!("the other side's nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[given.leader as usize], e.at_name, e.price, e.lack_count));
                let t = foe_reading(g, board, theirs, foe, goal, p, judge);
                r.notes.push(format!("its end: {}{}", t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default()));
                r.threat = t.verdict.cost();
                if !t.verdict.said() { r.ticked = Some("its end has no plan the analysis finds within k own moves: safe as far as read".into()); }
                else {
                    let mut rows: Vec<Lit> = vec![];
                    for l in rows_against(g, board, theirs, asker, foe, &t.plan) { if !rows.contains(&l) { rows.push(l); } }
                    r.ends = rows.into_iter().map(|l| Goal::new(asker, l)).collect();
                    if r.ends.is_empty() { r.notes.push("its plan has no row we can put a defect into".into()); }
                }
            }
        }
        r
    }

    /// The roots of the stake `Royal`: our own leader, read from the other side.
    pub fn own_leader(&self, mem: &mut WorkingMemory) -> Vec<Root> {
        let (places, kinds) = (self.g.place_names(), self.g.kind_names());
        let mut out = vec![];
        for at in self.units(&self.mine, self.asker, self.given.leader) {
            match &self.theirs {
                Some(t) => out.push(self.leader_root(&mut *mem, t, at)),
                None => out.push(Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[self.given.leader as usize], places[at as usize]), worth: None, near: None, ticked: Some("the other side cannot be given the move here: not read".into()), ends: vec![], notes: vec![], threat: None }),
            }
        }
        out
    }

    /// The roots of the stake `Worth(w)`: each unit of ours, then each of theirs, of the given worth `w` (the kinds that have it, in the order given).
    pub fn worth(&self, w: i64) -> Vec<Root> {
        let mut out = self.own_units(w);
        out.extend(self.their_units(w).into_iter().map(|x| x.0));
        out
    }

    /// PLAN 79.86: the roots of THEIR units of worth `w` alone (the ones `worth` ends with), without the other side's reading of ours: what a stage of gain asks about (`gain_stage`) and what the table of causes prints.
    pub fn their_roots(&self, w: i64) -> Vec<Root> { self.their_units(w).into_iter().map(|x| x.0).collect() }

    /// The kinds of the given worth `w`, in the order given.
    fn group(&self, w: i64) -> Vec<Kind> { self.given.worths.iter().filter(|x| x.1 == w).map(|x| x.0).collect() }

    /// The roots of the units of OURS of worth `w` (the other side's reading of each, as `worth` always made them).
    fn own_units(&self, w: i64) -> Vec<Root> {
        let (g, board, p, judge) = (self.g, self.board, self.p, self.judge);
        let (places, kinds) = (g.place_names(), g.kind_names());
        let (asker, foe) = (self.asker, self.foe);
        let mut out: Vec<Root> = vec![];
        for kind in self.group(w) {
            for at in self.units(&self.mine, asker, kind) {
                let mut r = Root { why: Why::OwnUnit { kind, at }, label: format!("our {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), worth: Some(w), near: None, ticked: None, ends: vec![], notes: vec![], threat: None };
                let Some(theirs) = &self.theirs else { r.ticked = Some("the other side cannot be given the move here: not read".into()); out.push(r); continue };
                let row = Goal::new(foe, bear_goal(g, foe, at, &places));
                let bears = holds_now(g, board, theirs, &row);
                let lost = exchange(g, theirs, at, judge, &kinds);
                r.notes.push(format!("the other side bears on it now: {bears}; the exchange it wins there now: {lost}"));
                if bears && lost > 0 {
                    r.threat = Some(0);
                    let bearers: Vec<Place> = g.cells(theirs).into_iter().filter(|c| c.0 == foe && g.bearing_from(theirs, c.0, c.1, c.2).contains(&at)).map(|c| c.2).collect();
                    for b in bearers { r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[b as usize].as_str()]))); }
                    r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[at as usize].as_str()])));
                } else if bears { r.ticked = Some("borne on, and the exchange there is not lost".into()); }
                else {
                    let t = foe_reading(g, board, theirs, foe, row.clone(), p, judge);
                    r.notes.push(format!("its goal: {}{}", t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default()));
                    r.threat = t.verdict.cost();
                    if !t.verdict.said() { r.ticked = Some("the other side cannot bear on it within k own moves: safe as far as read".into()); }
                    else {
                        let mut rows: Vec<Lit> = vec![];
                        for l in rows_against(g, board, theirs, asker, foe, &t.plan) { if !rows.contains(&l) { rows.push(l); } }
                        r.ends = rows.into_iter().map(|l| Goal::new(asker, l)).collect();
                    }
                }
                out.push(r);
            }
        }
        out
    }

    /// PLAN 79.86: THE ROOTS OF THE UNITS OF THEIRS of worth `w`, the one body (`worth` composes it), each with whether a GAIN IS ON OFFER in it (a unit of ours bears on it now and the exchange there is won): its end is then that a unit of ours stands where theirs stands (taken); else its end is that a unit of ours bears on it (a threat). Called by `worth`, `their_roots` and `gains_on_offer`.
    fn their_units(&self, w: i64) -> Vec<(Root, bool)> {
        let (g, board, judge) = (self.g, self.board, self.judge);
        let (places, kinds) = (g.place_names(), g.kind_names());
        let asker = self.asker;
        let mut out: Vec<(Root, bool)> = vec![];
        for kind in self.group(w) {
            for at in self.units(&self.mine, self.foe, kind) {
                let mut r = Root { why: Why::TheirUnit { kind, at }, label: format!("their {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), worth: Some(w), near: None, ticked: None, ends: vec![], notes: vec![], threat: None };
                let goal = Goal::new(asker, bear_goal(g, asker, at, &places));
                let bears = holds_now(g, board, &self.mine, &goal);
                let won = exchange(g, &self.mine, at, judge, &kinds);
                r.notes.push(format!("we bear on it now: {bears}; the exchange we win there now (Ask::Won): {won}"));
                // PLAN 79.84: a gain on offer is a root, not a tick: its end is that a unit of ours stands where theirs stands (taken); its first step is what the one generator of means gives, and the floor (`replies::gain_kept`) says whether the gain is kept
                let on_offer = bears && won > 0;
                if on_offer { r.ends = vec![Goal::new(asker, lit(UNIT, false, &[g.roles()[asker].as_str(), "?k", places[at as usize].as_str()]))]; }
                else { r.ends = vec![goal]; }
                out.push((r, on_offer));
            }
        }
        out
    }

    /// PLAN 79.86: THE GAINS ON OFFER AT THIS POSITION (our move), as goals: for every given worth of at least `least`, the ends of the roots of theirs where a gain is on offer (a unit of ours stands where theirs stands), staked as the root is. The position's units are read as the roots read them (`their_units`): no kind is named. Called by `gain_floors` (the floor of the stretch for a root of gain).
    pub fn gains_on_offer(&self, least: i64) -> Vec<Goal> {
        let mut out = vec![];
        for w in worths_down(self.given).into_iter().filter(|w| *w >= least) { for (r, on) in self.their_units(w) { if on { out.extend(r.ends); } } }
        out
    }
}

/// The distinct given worths, the greatest first: the stages below the leader's, one stake each.
pub fn worths_down(given: &Given) -> Vec<i64> {
    let mut v: Vec<i64> = given.worths.iter().map(|w| w.1).collect();
    v.sort_by_key(|w| std::cmp::Reverse(*w));
    v.dedup();
    v
}

/// THE ROOTS (see the head): every stake in order, made by the one `Seat`.
pub fn roots<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let _m = cs_base::meter::span(&crate::meter_points::ROOTS_MADE);
    let _t = cs_base::meter::told(&crate::meter_points::ROOTS_MADE, || "the roots of a goal made".into());
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return vec![] };
    let mut out = seat.own_leader(&mut *mem);
    out.extend(win_roots(&mut *mem, g, board, state, asker, given, p, judge));
    for w in worths_down(given) { out.extend(seat.worth(w)); }
    out
}

/// The roots and the one analysis of their ends.
#[derive(Debug, Clone)]
pub struct Analysis { pub roots: Vec<Root>, pub read: Read, /** per root: the index of its first end among the goals read */ pub first_end: Vec<usize>, /** PLAN 79.89: what the decision read of both sides and its answer (empty where no decision was made) */ pub decision: Decision }

impl Analysis {
    /// The shown goals of the ends of root `i`.
    pub fn shown(&self, i: usize) -> &[Shown] { let a = self.first_end[i]; self.read.shown.get(a..a + self.roots[i].ends.len()).unwrap_or(&[]) }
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
    let _m = cs_base::meter::span(&crate::meter_points::ANALYSE);
    let _t = cs_base::meter::told(&crate::meter_points::ANALYSE, || "a goal's tree read".into());
    let rs = roots(&mut *mem, g, board, state, asker, given, p, judge);
    let mut all: Vec<Goal> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, None);
    Analysis { roots: rs, read, first_end, decision: Decision::default() }
}

/// PLAN 79.83, NAMED FOR WHAT IT READS IN 79.89: THE END OF THE GAME FOR US, READ. The roots of the end (`win_roots`) and ONE analysis of their ends with the stretch for the end asked (`Limits::win_depth` own moves, `win_nodes` positions): the floor of the stretch is the end had with no answer (`replies::end_had`), the candidates of our step are the steps toward every picture of the end, every legal reply is read. Returns the roots and the analysis (None where no root has an end to ask); `Read::won` says the end of the game for us is PROVEN (forced in up to `win_depth` own moves) and the plan's first step is its first step. It says nothing of the order in which this and any other root are answered: that is the key's (`decide`). `stretch`: the stretch search of the driver.
#[allow(clippy::too_many_arguments)]
pub fn read_end<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> (Vec<Root>, Option<Read>) {
    let win = win_roots(&mut *mem, g, board, state, asker, given, p, judge);
    let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
    if ends.is_empty() { return (win, None); }
    let read = read_end_made(g, board, state, asker, &ends, &HOPEFUL_PRIORITY, judge, limits, limits.win_first, mem, stretch, Long::of(stretch), None, &mut Keep::empty()).0;
    (win, Some(read))
}

/// PLAN 79.91: the reading half of `read_end`, for the roots of the end already made (by the proposer, `shell::Proposer::make`): ONE analysis of their ends with the stretch for the end asked (`within` own moves, `win_nodes` positions). Called by `read_end` and by `RootsReading`.
#[allow(clippy::too_many_arguments)]
fn read_end_made<'k, G: Game + Placed, J: Judge>(g: &'k G, board: &'k Static, state: &G::State, asker: Role, ends: &[Goal], prio: &'k dyn Priority, judge: &'k J, limits: Limits, within: u32, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>, long: Long<'k, G::State>, until: Option<Key>, keep: &mut Keep<'k, G, J>) -> (Read, Option<Key>) {
    let _m = cs_base::meter::span(&crate::meter_points::END_READ);
    let _t = cs_base::meter::told(&crate::meter_points::END_READ, || "the end of the game read".into());
    // PLAN 79.94: the own moves the stretch reads to are the asking's (`within`), not a limit of the layer
    let first = Limits { stretch_depth: within, stretch_nodes: limits.win_nodes, ..limits };
    analyse_until(g, board, state, asker, ends, prio, judge, first, mem, stretch, long, until, keep)
}

/// The roots and the analysis that read them (the ends of all of them the roots of ONE analysis).
fn roots_analysis(rs: Vec<Root>, read: Read) -> Analysis {
    let mut first_end = vec![];
    let mut at = 0;
    for r in &rs { first_end.push(at); at += r.ends.len(); }
    Analysis { roots: rs, read, first_end, decision: Decision::default() }
}

/// PLAN 79.94, WHAT A READING OF AN END THAT DID NOT PROVE IT SAYS (SYSTEM_SPEC 11 "No depth number", (b); ledger row 98): `Unread` where a whole plan stands that no reply was read against (its own moves), or where a limit of own moves or of positions ended some line of the stretch (the end needs more than `within` own moves: `within + 1` at least); `Refuted` only where every line ended naturally. Returns the outlook and the own moves to say.
pub(crate) fn unproven(read: &Read, within: u32) -> (Outlook, u32) {
    let cost = read.shown.iter().filter_map(|s| s.verdict.cost()).filter(|c| *c > 0).min();
    let limit = read.stretch_stats.as_ref().is_some_and(|s| s.limit);
    match (cost, limit) {
        (Some(c), _) => (Outlook::Unread, c),
        (None, true) => (Outlook::Unread, within + 1),
        (None, false) => (Outlook::Refuted /* NATURAL: every line of the stretch ended by the rules or by a reply, none by a limit */, 1),
    }
}

/// The analysis of the ends of some roots (all their ends the roots of ONE analysis; the memory `mem` is carried).
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, rs: Vec<Root>, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    read_roots_until(g, board, state, asker, rs, &HOPEFUL_PRIORITY, judge, limits, mem, stretch, Long::of(stretch), None, &mut Keep::empty()).0
}

/// PLAN 79.98: `read_roots` that may be set aside (`analyse_until`): the analysis as it stands and the key it was left at.
#[allow(clippy::too_many_arguments)]
fn read_roots_until<'k, G: Game + Placed, J: Judge>(g: &'k G, board: &'k Static, state: &G::State, asker: Role, rs: Vec<Root>, prio: &'k dyn Priority, judge: &'k J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>, long: Long<'k, G::State>, until: Option<Key>, keep: &mut Keep<'k, G, J>) -> (Analysis, Option<Key>) {
    let mut all: Vec<Goal> = vec![];
    for r in &rs { all.extend(r.ends.iter().cloned()); }
    let (read, aside) = analyse_until(g, board, state, asker, &all, prio, judge, limits, mem, stretch, long, until, keep);
    (roots_analysis(rs, read), aside)
}

impl<'a, G: Game + Placed, J: Judge> Seat<'a, G, J> {
    /// PLAN 79.86, THE STRETCH FOR A ROOT OF GAIN, asked of a worth `w` (SYSTEM_SPEC 11 "The roots are made and read stage by stage from the stake down", "The end of the game for us, forced within the limit", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 68). The roots of THEIR units of the worth (`their_roots`) are the roots of ONE analysis; each one's end is the picture of the stretch (the root's own goal, no end is imagined), so the candidates of our first step are the first steps of the ways of those roots, from the memory, and no other; every legal reply is read by the stretch (`subgoal::stretch`, the one stretch search, the one heap, the mirror); the floor of a position after a reply is a taking by us that keeps its gain (`replies::gain_taken`) where the units stand THEN: the gains on offer there are the roots' own maker at that position (`gains_on_offer`), so a step that bears on two is found because whichever the other side saves the other is taken, and nothing here says two. Takes: the worth, the limits (`gain_nodes`), the own moves of this asking (`within`), the memory. Returns the analysis of those roots where the stretch is settled and its first step is not one after which the game ends without our win, else Err: whether a limit of own moves left a line unread (a deeper asking could pass it). PLAN 79.89: whether the other side then has a goal of its own is not asked here (a line settled against every reply has read them all); the decision reads it for a step that is not such a line. The tree of replies is in `Analysis::read.stretches[0]`, the least gain over the replies in `Found::gain`.
    fn gain_read(&'a self, rs: Vec<Root>, prio: &'a dyn Priority, w: i64, limits: Limits, within: u32, mem: &mut WorkingMemory, tried: &mut Vec<(crate::subgoal::record::Tried, Option<Strat>)>, settled_kept: bool, keep: &mut Keep<'a, G, J>, turn: &mut Option<(u64, Vec<u64>)>) -> Result<Analysis, bool> {
        let (g, board, judge) = (self.g, self.board, self.judge);
        let places = g.place_names();
        let mut pics: Vec<(String, Place, Goal)> = vec![];
        for r in &rs { if let Why::TheirUnit { at, .. } = r.why { for e in &r.ends { pics.push((places[at as usize].clone(), at, e.clone())); } } }
        if pics.is_empty() { return Err(false); }
        // PLAN 79.87: THE OTHER SIDE'S LEADER is a root too: a step of ours that bears on it forces the other side's reply (it has to answer for its leader), so the replies to it are few and every one is read; its picture is that a unit of ours bears on the place the leader stands on. Its steps are candidates of the first own move only (the leader moves, its place is stale after a reply).
        for at in self.units(&self.mine, self.foe, self.given.leader) { pics.push((places[at as usize].clone(), at, Goal::new(self.asker, bear_goal(g, self.asker, at, &places)))); }
        let pictures = |_m: &mut WorkingMemory, _s: &G::State| -> Vec<PictureAsk<G::State>> {
            pics.iter().map(|(name, place, goal)| {
                let idx = index_of(g, board, &self.mine, &goal.says);
                let (unmet, parts) = cs_rep::working::parts_count(&goal.says, &idx);
                let own = goal.clone();
                PictureAsk { name: name.clone(), place: *place, goal: goal.clone(), numbers: Numbers { unmet, parts, own_needed: None, maker: vec![] }, reader: Box::new(move |_m: &mut WorkingMemory, _x: &G::State| Reading::Goal { goal: own.clone(), maker: vec![], steps: vec![] }) }
            }).collect()
        };
        // PLAN 79.107: the gains on offer are OWNED by the arena (shared), made once of the seat and the worth, so that the arena of a gain outlives this call: it holds the seat (`&'a`) and the worth, nothing of the call
        let seat: &'a Seat<'a, G, J> = self;
        let gains: std::rc::Rc<dyn Fn(&G::State) -> Vec<Goal> + 'a> = std::rc::Rc::new(move |x: &G::State| -> Vec<Goal> { match Seat::new(seat.g, seat.board, x, seat.asker, seat.given, seat.p, seat.judge) { Some(s) => s.gains_on_offer(w), None => vec![] } });
        let gains_ref: &dyn Fn(&G::State) -> Vec<Goal> = &*gains;
        let st = Stretching { key: "gain".into(), goal_kind: "gain".into(), target: None, technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: Some(gains_ref) };
        let lim = Limits { stretch_depth: within, stretch_nodes: limits.gain_nodes, gain_least: w, settled_kept, ..limits };
        let long: Long<'a, G::State> = Long { end_at: None, gain_at: Some(gains.clone()) };
        let an = read_roots_until(g, board, &self.mine, self.asker, rs, prio, judge, lim, mem, Some(&st), long, None, keep).0;
        // PLAN 79.107: the positions this turn opened, kept for the record whether or not the reading goes on (a measure: nothing below reads it)
        if limits.record { if let Some(s) = an.read.stretch_stats.as_ref() { *turn = Some((s.expanded, s.opened_keys.clone())); } }
        // PLAN 79.102: the first steps the stretch met, kept for the record whether or not the reading goes on (a measure: nothing below reads it)
        if limits.record { match an.read.stretches.first() { Some(Some(Drop::Found(f))) => tried.extend(f.stats.tried.iter().cloned()), Some(Some(Drop::Silent { stats, .. })) => tried.extend(stats.tried.iter().cloned()), _ => {} } }
        let Some(Some(Drop::Found(f))) = an.read.stretches.first() else { return Err(an.read.deeper_could()) };
        let (from, to) = f.first;
        let Some(m) = g.find_step(&self.mine, from, to) else { return Err(false) };
        let after = g.apply(&self.mine, &m);
        if ends_without_our_win(g, &after, self.asker).is_some() { return Err(false); }
        Ok(an)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.89: THE ANSWER COMES OUT OF THE KEY; PLAN 79.93: THE KEY IS THE ORDER OF READING, THE CHOICE IS BY THE OUTCOMES OF THE GAME

/// A GOAL OF EITHER SIDE AS THE DECISION READS IT (SYSTEM_SPEC 11 "The answer comes out of the key", "What is known from having read a position is held in the working memory; ... a decision reads both sides"; ledger rows 92, 93; PLAN 79.93: "What is at stake is said in the outcomes of the game", row 100): whose it is, what it is, whether it is the end of the game (`end`), what having it adds to the score of the game (`gain`: for an end of ours one less the score now, for an end of theirs the score now, for a unit the score of the state the step leaves less the score now; None where `Worth` is unanswered), what the reading said of it (`outlook`), the own moves it takes, the SINGLE moves of the one scale (`moves`), the chance that gives (`chance`: proven 1, refuted 0, unread `Limits::unread_per_move` to the power of the own moves), the step of ours it is read for (ours: the first step it is served by; theirs: the step of ours after which it stands), whether it was settled inside a line proven against every reply (`forced`), and `line`: where the step is the first of a gain the stretch proved kept, the outcomes of the state at the end of that line against the reply that leaves us least (`Cx::line_left`).
#[derive(Debug, Clone)]
pub struct Held { pub side: Role, pub label: String, pub end: bool, pub gain: Option<f64>, pub outlook: Outlook, pub own_moves: u32, pub moves: u32, pub chance: f64, pub step: Option<(Place, Place)>, pub forced: bool, pub line: Option<Outcomes>, /** PLAN 79.108: the key of the goal, made by the kind behind the door `priority` (`Priority::goal_key`); None where the gain is not had */ pub keyed: Option<Key>, /** PLAN 79.94: where the outlook is unread because a limit of own moves ran out: the own moves it was read to (None: not unread by a limit, or not read at all) */ pub read_to: Option<u32> }

impl Held {
    /// The same, said to have been read to `to` own moves (an unread answer at a limit).
    pub fn read_to(mut self, to: u32) -> Self { self.read_to = Some(to); self }
    /// The key of the goal, the ORDER of reading it (made by the kind behind the door `priority`: `Cx::held`); None where the gain is not had.
    pub fn key(&self) -> Option<Key> { self.keyed }
}

/// ONE CANDIDATE STEP'S OUTCOMES, as the choice reads them: `p` the chance our end is had through it (and `p_moves` its single moves), `q` the chance their end is had after it (`q_read`: whether their reading after it was made; unread, q stands at nought and the outcomes are the best the step can have), `ours_first` which end lands first on the scale of single moves, `left` the outcomes of the state it leaves (the exchange on its landing played out), `outcomes` the mixture of the three, `moves` its single moves.
#[derive(Debug, Clone)]
pub struct StepRow { pub step: (Place, Place), pub name: String, pub p: f64, pub q: f64, pub q_read: bool, pub ours_first: bool, pub left: Option<Outcomes>, pub outcomes: Option<Outcomes>, /** the outcomes the step would have if their end after it were nought (a reading that proves a line against every reply gives the other side no move): the most a reading not yet made could lift it to */ pub best_case: Option<Outcomes>, pub moves: u32, /** PLAN 79.96 (D): the goals NOT YET READ that the step serves (ours) or that stand against it (theirs), each with its chance by nearness: an ESTIMATE NOT USED IN THE CHOICE (p and q are had from proven readings only; the chance orders the reading and enters the stop's best case) */ pub unread: Vec<(String, f64)> }

/// A step of ours chosen or next best: its row and the goals of both sides that made it.
#[derive(Debug, Clone)]
pub struct Choice { pub step: (Place, Place), pub name: String, pub row: StepRow, pub serving: Vec<Held>, pub against: Vec<Held> }

/// ONE PROPOSAL AS THE DECISION HELD IT (for the print): what kind of goal it was (`aim`), whose, its nearness in own moves, the gain it would give if had, the chance its nearness gives, its key (chance times gain over its single moves) and the order it was read in (None: not read, nothing in the order asked for it).
#[derive(Debug, Clone)]
pub struct ProposalRow { pub aim: String, pub by: &'static str, pub ours: bool, pub near: u32, /** PLAN 79.94: the own moves this asking reads to (0: not read by a depth) */ pub within: u32, pub gain: Option<f64>, pub chance: Option<f64>, pub moves: Option<u32>, pub key: Option<f64>, pub read: Option<usize>, /** PLAN 79.98: what the proposer gathered of it (the end: its rank in lacks beside its priced nearness), for the print only */ pub note: String, /** PLAN 79.98: how often the reading was SET ASIDE (left, unread, for a proposal of a higher key) and how often it was taken up again */ pub asides: u32, /** one line for each time: the key it was left at and the proposal that was read next, behind which it waits */ pub aside_log: Vec<String>, pub resumed: u32 }

/// WHAT THE DECISION GIVES TO WHOEVER DECIDES: every goal of ours read, the goals of theirs read after the steps looked at, every candidate step with its mixture (`steps`, in the order they were made), the outcomes of the state now, the answer and the next best step.
#[derive(Debug, Clone, Default)]
pub struct Decision { pub proposals: Vec<ProposalRow>, /** PLAN 79.94: the proposals left unread when the decider stopped, with their keys (the clock's cut is reported here) */ pub unread: Vec<ProposalRow>, /** PLAN 79.94: why the decider stopped */ pub stop: Stop, pub ours: Vec<Held>, pub theirs: Vec<Held>, pub steps: Vec<StepRow>, pub now: Option<Outcomes>, pub answer: Option<Choice>, pub next: Option<Choice>, /** PLAN 79.102: the decider's standard record (its stop and seconds are put by the loop), and the one value the decision gives when asked for it (`record::DecisionTrace`); None unless gathering is on. Read by no decision */ pub record: Option<crate::subgoal::record::DecisionRecord>, pub trace: Option<crate::subgoal::record::DecisionTrace>, /** PLAN 79.117: the sequences the door `setter` gave, which worked and why the others did not (None where the setter is `proposers_as_before`: no sequence of its own); read by no decision */ pub sequence: Option<crate::subgoal::setter::SequenceNote> }

/// What the decider's `choose` returns (plan 79.91, `shell::Decider`): the candidates best first (those whose outcomes are not had last), the index of the answer among them, and the whole `Decision` made of them.
#[derive(Debug, Clone)]
pub struct Chosen { pub order: Vec<usize>, pub answer: Option<usize>, pub decision: Decision }

fn blank_far() -> HowFar { HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 } }

/// The goal of the other side is kept in the memory's part for it (`entries::keep_held`), depending on the entries of the reading that set its chance, so that a move marking what that reading read marks it.
pub(crate) fn keep_held(mem: &mut WorkingMemory, h: &Held, depends: &[EntryId]) {
    let _ = keep_entry(mem, h.side, &h.label, h.gain, h.outlook, h.own_moves, h.moves, h.step, depends);
}

/// A step of ours with the goals it serves and the reading whose plan it is: what the decider reads (the ways of the searcher, merged by their first step).
#[derive(Debug, Clone)]
pub struct Candidate { pub step: (Place, Place), pub plan: Vec<(Place, Place)>, pub reading: usize, pub serves: EntryId, pub held: Vec<Held>, /** PLAN 79.103: the bounds of the step where a searcher gave them; where several ways serve the step, the bounds of the greatest `least` */ pub bounds: Option<Bounds> }

impl Candidate {
    /// The chance our end is had through the step and its single moves (the best of the ends it serves that are PROVEN; nought and one single move where it serves none: PLAN 79.96 (D), a goal not yet read gives nought here, its chance stays in the key and in the decider's stop).
    fn end_chance(&self) -> (f64, u32) {
        self.held.iter().filter(|h| h.end && h.outlook == Outlook::Proven).map(|h| (h.chance, h.moves)).fold((0.0, 1), |a, b| if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { b } else { a })
    }
    fn forced(&self) -> bool { self.held.iter().any(|h| h.forced && h.outlook == Outlook::Proven) }
}

fn add_cand(cands: &mut Vec<Candidate>, step: (Place, Place), plan: Vec<(Place, Place)>, reading: usize, serves: EntryId, held: Option<Held>, bounds: Option<Bounds>) {
    match cands.iter_mut().find(|c| c.step == step) {
        Some(c) => { if let Some(b) = bounds { if c.bounds.is_none_or(|x| b.least.score() > x.least.score()) { c.bounds = Some(b); } } if let Some(h) = held { if c.held.iter().any(|x| x.label == h.label && x.outlook == h.outlook) { return; } if c.held.iter().all(|x| x.key() < h.key()) { c.plan = plan; c.reading = reading; c.serves = serves; } c.held.push(h); } }
        None => cands.push(Candidate { step, plan, reading, serves, held: held.into_iter().collect(), bounds }),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.91: THE DOORS OF A DECISION (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN"; ledger rows 96, 98, 92); PLAN 79.93: WORTH

/// THE CONTEXT OF ONE DECISION: what `decide` is given and its seat. The proposer's makers, the searcher's reading of roots and the decider all hold the one `Cx` (nothing of it is copied). PLAN 79.93: it holds the worth door (`Worth`), the outcomes of the state now, and the outcomes of the state each step leaves (kept: asked once for a step).
pub struct Cx<'a, G: Game + Placed, J: Judge> {
    pub g: &'a G, pub board: &'a Static, pub state: &'a G::State, pub asker: Role, pub given: &'a Given, pub p: &'a Params, pub judge: &'a J, pub limits: Limits, pub seat: &'a Seat<'a, G, J>,
    /// whether the caller gave a stretch (else no stretch is asked and the other side's end is read by the tree only)
    pub asked: bool,
    /// the stretch for a gain is asked wherever the limits allow it: a step that only bears on a unit is read, not left to the placeholder
    pub gain_asked: bool,
    /// PLAN 79.93: the one function from a state to the outcomes of the game, and what it said of the state now (None: unanswered)
    pub worth: &'a dyn Worth<G>,
    pub now: Option<Outcomes>,
    /// PLAN 79.108: THE KIND BEHIND THE DOOR `priority` (the assembly names it; `Assembly::priority`): it makes every key of the decision, the goals' here and the items' in the arenas it is lent to (`Priority` head)
    pub priority: &'a dyn crate::subgoal::Priority,
    /// PLAN 79.116: THE KIND BEHIND THE DOOR `aim` (the assembly names it; `Assembly::aim`): what each side is after, read by the proposers where they make that side's goals (`Cx::aim_of`)
    pub aim: &'a dyn crate::subgoal::aim::Aim,
    lefts: std::cell::RefCell<std::collections::HashMap<(Place, Place), Option<Outcomes>>>,
}

impl<'a, G: Game + Placed, J: Judge> Cx<'a, G, J> {
    /// PLAN 79.114: THE ONE MAKER of the decision's context (lifted out of `decide_through_assembly` so that `subgoal::first_steps` makes it the same way and not by a copy): `asked` is whether a stretch was given; `gain_asked` follows from the limits.
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'a G, board: &'a Static, state: &'a G::State, asker: Role, given: &'a Given, p: &'a Params, judge: &'a J, limits: Limits, seat: &'a Seat<'a, G, J>, asked: bool, worth: &'a dyn Worth<G>, now: Option<Outcomes>, priority: &'a dyn crate::subgoal::Priority, aim: &'a dyn crate::subgoal::aim::Aim) -> Self {
        Cx { g, board, state, asker, given, p, judge, limits, seat, asked, gain_asked: limits.gain_first > 0, worth, now, priority, aim, lefts: Default::default() }
    }
    /// PLAN 79.116: what the side whose goal a proposal is (`ours`: the asker's; else the other side's) is after, from the door `aim`.
    pub fn aim_of(&self, ours: bool) -> crate::subgoal::aim::AimKind { self.aim.of(if ours { self.asker } else { self.g.other(self.asker) }) }
    /// The position after our step, where the step is legal and the game does not end without our win.
    pub fn step_ok(&self, f: Place, t: Place) -> Option<G::State> {
        let m = self.g.find_step(&self.seat.mine, f, t)?;
        let after = self.g.apply(&self.seat.mine, &m);
        if ends_without_our_win(self.g, &after, self.asker).is_some() { None } else { Some(after) }
    }

    /// THE OUTCOMES OF THE STATE A STEP LEAVES, for our side (SYSTEM_SPEC 11 "What is at stake ...", (e)): the position after the step with the exchange on its landing played out (`replies::state_left`: the exchange that exists). None where the step is not legal or `Worth` is unanswered.
    pub fn left(&self, step: (Place, Place)) -> Option<Outcomes> {
        if let Some(v) = self.lefts.borrow().get(&step) { return *v; }
        let v = (|| {
            let after = self.step_ok(step.0, step.1)?;
            let st = state_left(self.g, self.judge, &after, self.asker);
            self.worth.of(self.g, &st, self.asker).ok()
        })();
        self.lefts.borrow_mut().insert(step, v);
        v
    }

    /// THE OUTCOMES OF THE STATE A PROVEN LINE LEAVES (SYSTEM_SPEC 11 "What is at stake ...", (e): "the gain kept that the stretch proved"): the strategy the stretch settled against every reply, followed from the position now: at each position of the other side the reply that leaves our side the least (by `score()` of the outcomes `Worth` gives where the line ends: the position after the last step with the exchange on its landing played out, or after the reply where a reply ends it). None where a step or a reply of the strategy cannot be played or `Worth` is unanswered.
    pub fn line_left(&self, strat: &Strat) -> Option<Outcomes> { self.follow(&self.seat.mine, strat) }

    fn follow(&self, s: &G::State, st: &Strat) -> Option<Outcomes> {
        let m = self.g.find_step(s, st.step.0, st.step.1)?;
        let after = self.g.apply(s, &m);
        if st.replies.is_empty() || self.g.outcome(&after).is_some() {
            let left = state_left(self.g, self.judge, &after, self.asker);
            return self.worth.of(self.g, &left, self.asker).ok();
        }
        let mut worst: Option<Outcomes> = None;
        for r in &st.replies {
            let rm = self.g.find_move(&after, &r.name)?;
            let s2 = self.g.apply(&after, &rm);
            let o = match &r.next { Some(n) => self.follow(&s2, n)?, None => self.worth.of(self.g, &s2, self.asker).ok()? };
            if worst.is_none_or(|w| o.score() < w.score()) { worst = Some(o); }
        }
        worst
    }

    /// A GOAL AS THE DECISION READS IT, made once: its single moves (a goal proven forced has the moves of its first step), its chance (`Chance::set_by`), its gain.
    #[allow(clippy::too_many_arguments)]
    pub fn held(&self, side: Role, ours: bool, label: String, end: bool, outlook: Outlook, own_moves: u32, step: Option<(Place, Place)>, forced: bool, line: Option<Outcomes>) -> Held {
        let moves = single_moves(ours, own_moves, outlook == Outlook::Proven);
        let chance = crate::subgoal::Hopeful.set_by(outlook, own_moves, self.limits.unread_per_move);
        let now = self.now.map(|n| n.score());
        let gain = if end { now.map(|s| if ours { 1.0 - s } else { s }) } else { line.or_else(|| step.and_then(|st| self.left(st))).zip(now).map(|(l, s)| if ours { l.score() - s } else { s - l.score() }) };
        let keyed = gain.map(|g| self.priority.goal_key(g, chance, own_moves, moves));
        Held { side, label, end, gain, outlook, own_moves, moves, chance, step, forced, line, keyed, read_to: None }
    }

    /// THE PROPOSAL OF A KIND NOT YET MADE: its gain, its nearness in own moves (the chance it is had: `Chance::unread_by_near`), its key (that chance times the gain over its single moves on the one scale; None where the gain is not had).
    fn proposal<'p, S>(&self, by: &'static str, aim: Making, gain: Option<f64>, ours: bool, near: u32) -> Proposal<'p, S> {
        // PLAN 79.116: the proposer reads the aim of the side whose goal this is, where it makes the goal; one kind, to win (a match with one arm: the kinds a planner may set later are arms to write, none is faked)
        match self.aim_of(ours) { crate::subgoal::aim::AimKind::ToWin => self.proposal_to_win(by, aim, gain, ours, near) }
    }

    /// The proposal of a goal of a side that is after the win (the one aim built): see `proposal`.
    fn proposal_to_win<'p, S>(&self, by: &'static str, aim: Making, gain: Option<f64>, ours: bool, near: u32) -> Proposal<'p, S> {
        let chance = crate::subgoal::Hopeful.unread_by_near(near, self.limits.unread_per_move);
        // PLAN 79.94: the own moves the FIRST asking of a kind reads to (the proposer's word; a later asking is `deeper`)
        let within = match aim { Making::End => self.limits.win_first, Making::Gain(_) => self.limits.gain_first, _ => 0 };
        let mut p = Proposal::target(by, aim, gain, ours, gain.map(|g| self.priority.goal_key(g, chance, near, single_moves(ours, near, false))), Near { moves: near, read: false }).within(within);
        // PLAN 79.102: the proposer's standard record (a measure, made only where `Limits::record` is on)
        if self.limits.record { p.record = Some(crate::subgoal::record::ProposalRecord { goal: format!("{aim:?}"), by: by.into(), ours, near_own_moves: near, single_moves: single_moves(ours, near, false), gain, chance: Some(chance), key: p.key.map(|k| k.shown()), read_as: None, asked_to: within }); }
        p
    }

    /// PLAN 79.94, THE SAME KIND ONE OWN MOVE DEEPER (SYSTEM_SPEC 11 "How \"no depth number\" is to be built on what exists", (a); ledger rows 98, 95): the proposal of a goal that came back unread at `read_to` own moves, asked again to `read_to + 1`; its nearness is at least that many own moves, so its chance is the product along the line (`Chance::unread_by_near`) and its key is lower. It waits in the one agenda among the proposals of both sides. Called by the proposers' `below`.
    pub fn deeper<'p, S>(&self, by: &'static str, goal: &Proposal<'p, S>, read_to: u32) -> Proposal<'p, S> {
        let within = read_to + 1;
        let mut p = self.proposal(by, goal.aim, goal.gain, goal.ours, goal.near.moves.max(within)).within(within);
        p.roots = goal.roots.clone();
        p
    }

    /// PLAN 79.93: THE PROPOSAL OF OUR END (`drive::EndInstances`): the nearest imagined end of their leader (`win_roots`: the nearest instance speaks for the kind), made now since its nearness is what the proposal is ordered by; the reading of it (the arena with the stretch for the end) is the searcher's and is made only when the order asks. None where no end is imagined. Gain: one less the score now. PLAN 79.98 (follow-up): the RANK of the end's picture (`kept::rank`, the count of lacks, no price) is GATHERED here beside the priced nearness, in the proposal's `note`, for the print; no ordering and no decision reads it (a count of lacks is not a count of moves: ordering by it broke earlier plans' tests and saved nothing).
    pub fn end_proposal<'p, S>(&self, mem: &mut WorkingMemory, by: &'static str) -> Option<Proposal<'p, S>> {
        let roots = { let _m = cs_base::meter::span(&crate::meter_points::END_ROOTS_MADE); win_roots(mem, self.g, self.board, self.state, self.asker, self.given, self.p, self.judge) };
        let near = roots.iter().filter(|r| r.ticked.is_none()).filter_map(|r| r.near).min()?;
        let a = EndAsk { game: self.g, board: self.board, state: &self.seat.mine, asker: self.asker, target: Target { side: self.g.other(self.asker), kind: self.given.leader, ask: Ask::Ended }, limits: EndLimits { k: 0, nodes: 0 }, judge: self.judge, prior: None, xray: true };
        let rank = crate::subgoal::kept::rank(mem, &a);
        let mut p = self.proposal(by, Making::End, self.now.map(|n| 1.0 - n.score()), true, near);
        p.note = match rank { Some(r) => format!("rank {} lacks of the picture (a count, gathered, not used in the order); priced nearness {} own moves", r.lacks, near), None => format!("no picture ranked; priced nearness {} own moves", near) };
        p.roots = roots;
        Some(p)
    }

    /// The gain and nearness of the units of one given worth: ours or theirs; the gain is the greatest over the units of what the position without the unit is worth, against now (what the unit would add: to us where it is theirs, to them where it is ours); the nearness is one own move where the side that would take it bears on it now, else two. None where no unit of the group stands (or the other side cannot move).
    fn units_of(&self, w: i64, theirs: bool) -> Option<(Option<f64>, u32)> {
        let seat = self.seat;
        let (owner, striker, at_state) = if theirs { (seat.foe, self.asker, &seat.mine) } else { (self.asker, seat.foe, seat.theirs.as_ref()?) };
        let mut found = false;
        let mut gain: Option<f64> = None;
        let mut near = crate::limits::NEAR_UNIT_FAR;
        for kind in seat.group(w) {
            for at in seat.units(&seat.mine, owner, kind) {
                found = true;
                if self.g.strikes_place(at_state, striker, at) { near = crate::limits::NEAR_UNIT_BEARING; }
                let s0 = self.now.map(|n| n.score());
                let without = self.g.without(&seat.mine, at).and_then(|x| self.worth.of(self.g, &x, self.asker).ok()).map(|o| o.score());
                if let (Some(s), Some(x)) = (s0, without) { let d = if theirs { x - s } else { s - x }; gain = Some(gain.map_or(d, |b: f64| b.max(d))); }
            }
        }
        if found { Some((gain, near)) } else { None }
    }
}

/// THE PROPOSER OF TARGETS BY GAIN (DEBT, on Kaveh's word of 2026-12-05 that the gain of material is a hand-given stand-in: `shell::TARGETS_BY_GAIN_DEBT`): both sides' targets, each a root not yet made (`Making`: the roots that meet a danger to our leader, the units of theirs of a worth, the stretch for a gain forced in two own moves, the units of ours of a worth), each waiting with the key its gain and nearness give (`Cx::proposal`: the chance by nearness times what it would add to the score, over its single moves); made by the one maker, the `Seat`, when its turn comes. The kinds proposed are the end (`drive::EndInstances`'s) and the gain of a unit after the exchanges, given by hand; the groups of units are those of the given worths (the roots' maker reads them). Body: `Seat` above.
pub struct TargetsByGain<'a, G: Game + Placed, J: Judge> { pub cx: &'a Cx<'a, G, J> }

/// PLAN 79.104: the card of `TargetsByGain` (door `proposer`): USED, its debt in `why`.
pub const TARGETS_BY_GAIN_CARD: KindCard = KindCard { door: "proposer", name: "targets_by_gain", why: "the goals of both sides at the top of a position by what each would add to the score: the end, the units of either side of a given worth, the gain of a unit after the exchanges; DEBT: the kinds proposed are given by hand, to be replaced by learned sub-goals (ledger rows 99, 94)", standing: KindStanding::Used, reason: "", evidence: "" };

impl<'a, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for TargetsByGain<'a, G, J> {
    fn card(&self) -> KindCard { TARGETS_BY_GAIN_CARD }
    fn name(&self) -> &'static str { "targets_by_gain" }
    fn debt(&self) -> Option<&'static str> { Some(crate::subgoal::shell::TARGETS_BY_GAIN_DEBT) }
    fn top(&self, _at: &At<G, J>, _mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> {
        let (cx, by) = (self.cx, self.name());
        let mut out: Vec<Proposal<'p, G::State>> = vec![];
        // their end of our leader: its nearness is guessed at one own move (what imagining it from their side would say costs more than all the rest of a decision: the guess says `read: false`; the reading of it is made only when the order asks)
        if cx.seat.theirs.is_some() && !cx.seat.units(&cx.seat.mine, cx.asker, cx.given.leader).is_empty() { out.push(cx.proposal(by, Making::Safety, cx.now.map(|n| n.score()), false, crate::limits::NEAR_THEIR_END)); }
        for w in worths_down(cx.given) {
            if let Some((gain, near)) = cx.units_of(w, true) {
                out.push(cx.proposal(by, Making::TheirUnits(w), gain, true, near));
                if cx.gain_asked { out.push(cx.proposal(by, Making::Gain(w), gain, true, cx.limits.gain_first)); }
            }
            if let Some((gain, near)) = cx.units_of(w, false) { out.push(cx.proposal(by, Making::OwnUnits(w), gain, false, near)); }
        }
        out.sort_by(|a, b| b.key.cmp(&a.key));
        out
    }
    fn make(&self, _at: &At<G, J>, mem: &mut WorkingMemory, mut p: Proposal<'p, G::State>) -> Proposal<'p, G::State> {
        let seat = self.cx.seat;
        p.roots = match p.aim { Making::Safety => seat.own_leader(mem), Making::TheirUnits(w) | Making::Gain(w) => seat.their_roots(w), Making::OwnUnits(w) => seat.own_units(w), _ => return p };
        p
    }
    /// PLAN 79.94: a gain that came back unread at `read_to` own moves is offered again one own move deeper; nothing else is the proposer's to offer here.
    fn below(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> {
        match (goal.aim, got.read_to) { (Making::Gain(_), Some(r)) => vec![self.cx.deeper(self.name(), goal, r)], _ => vec![] }
    }
}

/// A way of the searcher, as `decide` reads it: the first step, the steps, the goal of ours it is read as (None: it gives a step only).
fn way_of(step: (Place, Place), plan: Vec<(Place, Place)>, serves: EntryId, held: Option<Held>) -> Way {
    Way { first: step, single_moves: held.as_ref().map(|h| h.moves).unwrap_or_else(|| single_moves(true, plan.len() as u32, false)), gives_up: 0, chance: held.as_ref().map(|h| h.outlook).unwrap_or(Outlook::Unread), plan, serves, held, bounds: None }
}

/// PLAN 79.103: a way with the bounds of its first step.
fn with_bounds(mut w: Way, bounds: Option<Bounds>) -> Way { w.bounds = bounds; w }

/// THE ARENA'S READING OF THE ROOTS A PROPOSAL MADE (the body of `ArenaSearcher::search` for a root not yet made): the roots are read in ONE analysis (the end with the stretch for the end asked, the units of a worth plain, the stretch for a gain) and each step of their plans is a way, with the goal of ours it is read as and the chance the reading sets (`Outlook`: proven where the gain is kept after every reply or the end is had with no answer, refuted where the reading found none, else unread). Called by `ArenaSearcher`.
pub struct RootsReading<'a, G: Game + Placed, J: Judge> {
    pub cx: &'a Cx<'a, G, J>,
    /// PLAN 79.98: the arenas of the readings SET ASIDE, by the proposal's id in the agenda (`Proposal::id`); taken out when the proposal is read again, dropped with the reading at the end of the decision (the walk makes none: its searcher has no roots)
    pub kept: std::cell::RefCell<std::collections::BTreeMap<usize, Keep<'a, G, J>>>,
    /// PLAN 79.102: the first steps the last stretch for a gain met (with the strategy of each that settled), for the searcher's record; made only where `Limits::record` is on, emptied by the searcher
    pub tried: std::cell::RefCell<Vec<(crate::subgoal::record::Tried, Option<Strat>)>>,
    /** PLAN 79.107: the positions the last reading of a gain opened (and their keys), for the searcher's record: a reading that settled nothing gives no `read`, so its count is kept here; made only where `Limits::record` is on */
    pub gain_turn: std::cell::RefCell<Option<(u64, Vec<u64>)>>,
    /// PLAN 79.103: the reading is made BY BOUNDS (`BoundsSearcher`): the stretch for a gain keeps every first step that settles with its net (`Limits::settled_kept`), the ways carry bounds, and a later gain at the same position is answered from the settled first steps kept in the working memory where they suffice. false: today's reading (`FirstProofSearcher`).
    pub bounds: bool,
    /// PLAN 79.103: the last reading of a gain the stretch made, kept to give the decision a reading when a later gain is answered from the memory (the memory holds the settled steps; the reading is what the decision's candidates point to)
    pub replay: std::cell::RefCell<Option<Read>>,
    /// PLAN 79.103: the last answer was given from the settled first steps kept in the working memory (read by the searcher's record)
    pub from_kept: std::cell::Cell<bool>,
    /// PLAN 79.106 (SYSTEM_SPEC 11 "The goals take turns ...", step (a)): THE READINGS KEPT FOR THE LENGTH OF THE DECISION, under the goal (its aim, its side, its ends: `goal_key`); a deeper asking of the same goal takes the reading and CONTINUES it (`Arena::deepen`). Only the end of the game is kept this way (a gain's functions are local to its call).
    pub continued: std::cell::RefCell<std::collections::BTreeMap<String, Keep<'a, G, J>>>,
    /// PLAN 79.106: the last reading continued a reading kept (read by the searcher's record)
    pub continued_last: std::cell::Cell<bool>,
    /// PLAN 79.109: the decision's table of positions, where the end of the game is read by proof-number search (set by the kind `searchers::proof_number`, None on every other kind): the end's reading is given it through the `Keep` (`Keep::proof`), with the hash of the goal asked
    pub proof: Option<std::rc::Rc<std::cell::RefCell<crate::subgoal::proof_table::Table<crate::subgoal::proof_table::TableKey>>>>,
}

impl<'a, G: Game + Placed, J: Judge> RootsReading<'a, G, J> {
    /// PLAN 79.106: THE GOAL A READING IS KEPT UNDER: its aim, whose it is, and the ends of its roots (the position is the decision's).
    pub fn goal_key<S>(p: &Proposal<'_, S>) -> String { format!("{:?}|{}|{:?}", p.aim, p.ours, p.roots.iter().flat_map(|r| r.ends.iter()).collect::<Vec<_>>()) }
    /// PLAN 79.104: a reading of the roots over the decision's context, `bounds` true for the searcher by bounds (called by `Assembly::build` only).
    pub fn new(cx: &'a Cx<'a, G, J>, bounds: bool) -> Self { RootsReading { cx, kept: Default::default(), tried: Default::default(), gain_turn: Default::default(), bounds, replay: Default::default(), from_kept: Default::default(), continued: Default::default(), continued_last: Default::default(), proof: None } }
    /// PLAN 79.93 (4b), THE STABILITY GATHERED (SYSTEM_SPEC 11 "How it is known whether the worth read from facts is good", (d); ledger row 101): for a proposal the searcher answered, the outcomes `Worth` gave for the state now and the outcomes of the best way's mixture after the reading (the p the reading set, no reading of theirs, the state it leaves). Called only where gathering is on; it changes no decision.
    pub fn moved<'p>(&self, found: &Found) -> Option<(Outcomes, Outcomes)> {
        let cx = self.cx;
        let before = cx.now?;
        let Found::Options(ways) = found else { return None };
        let mut best: Option<Outcomes> = None;
        for w in ways {
            let (p, line) = match &w.held { Some(h) => (if h.end { h.chance } else { 0.0 }, h.line), None => (0.0, None) };
            if let Some(o) = step_outcomes(p, 0.0, true, line.or_else(|| cx.left(w.first))) { if best.is_none_or(|b| o.score() > b.score()) { best = Some(o); } }
        }
        best.map(|a| (before, a))
    }

    /// The answer to a made proposal. `stretch`: the caller's stretch, its pictures those the proposer gave (`SameButNearer`).
    #[allow(clippy::too_many_arguments)]
    pub fn read<'p>(&self, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, limits: &Limits, stretch: Option<&Stretching<G::State>>, long: Long<'a, G::State>, until: Option<Key>, keep: &mut Keep<'a, G, J>) -> Searched {
        let cx = self.cx;
        let (g, board, judge, asker, state) = (cx.g, cx.board, cx.judge, cx.asker, cx.state);
        let limits = *limits;
        let asked = stretch.is_some();
        match p.aim {
            Making::End => {
                let win = p.roots.clone();
                let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
                if ends.is_empty() { return Searched { aside: None, found: Found::Options(vec![]), read: None, deeper: None }; }
                let within = p.within.max(1);
                if let Some(t) = &self.proof { keep.proof = Some((t.clone(), crate::subgoal::proof_table::asked_hash(&Self::goal_key(p)))); }
                let (read, aside) = read_end_made(g, board, state, asker, &ends, cx.priority, judge, limits, within, mem, stretch, long, until, keep);
                let an = roots_analysis(win, read);
                let mut ways: Vec<Way> = vec![];
                // the end in ONE own move is proven where the other side has no answer after the step (`replies::end_had`, the one question the stretch asks at its floors): the reading sets the chance and no rule answers it first. The ways of the root are those the arena read (`read.plans`, the cheapest first).
                let end_goal = an.roots.iter().find(|r| r.ticked.is_none()).and_then(|r| r.ends.first().cloned().map(|e| (r.label.clone(), e)));
                if let Some((label, eg)) = &end_goal {
                    for pl in an.read.plans.iter().filter(|pl| pl.len() == 1) {
                        let step = pl[0];
                        let Some(after) = cx.step_ok(step.0, step.1) else { continue };
                        if !end_had(g, board, judge, &after, eg) { continue; }
                        let serves = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|s| s.serves).unwrap_or(0);
                        ways.push(with_bounds(way_of(step, vec![step], serves, Some(cx.held(asker, true, label.clone(), true, Outlook::Proven, 1, Some(step), true, None))), self.end_bounds(&after)));
                    }
                }
                // the end forced in more own moves: the stretch settled against every reply
                let proven_step = if an.read.won.is_some() { an.read.plan.as_ref().and_then(|pl| pl.steps.first()).map(|s| ((s.from, s.to), s.serves)) } else { None };
                if let Some((step, serves)) = proven_step {
                    let own = match an.read.shown.first().map(|s| &s.verdict) { Some(Verdict::Drop { own_moves, .. }) => *own_moves, _ => 1 };
                    ways.push(with_bounds(way_of(step, vec![step], serves, Some(cx.held(asker, true, an.roots.first().map(|r| r.label.clone()).unwrap_or_default(), true, Outlook::Proven, own, Some(step), true, None))), cx.step_ok(step.0, step.1).and_then(|after| self.end_bounds(&after))));
                }
                // the other whole ways of the end: no reply was read against them (refuted where the stretch for the end was asked and found none forced, else unread)
                for (i, r) in an.roots.iter().enumerate() {
                    if r.ticked.is_some() { continue; }
                    for (e, sh) in an.shown(i).iter().enumerate() {
                        let Some(c) = sh.verdict.cost().filter(|c| *c > 0) else { continue };
                        let Some(&step) = sh.plan.first() else { continue };
                        if cx.step_ok(step.0, step.1).is_none() { continue; }
                        let serves = an.read.root_ids.get(an.first_end[i] + e).copied().unwrap_or(0);
                        ways.push(way_of(step, sh.plan.clone(), serves, Some(cx.held(asker, true, r.label.clone(), true, Outlook::Unread, c, Some(step), false, None).read_to(if asked { within } else { 0 }))));
                    }
                }
                // PLAN 79.94: nothing proven and a limit of own moves left a line unread: the same kind is to be asked one own move deeper
                let deeper = if aside.is_none() && an.read.won.is_none() && !ways.iter().any(|w| w.chance == Outlook::Proven) && an.read.deeper_could() { Some(TooFar { near: Near { moves: within, read: true }, read_to: Some(within), why: format!("the end is not proven within {within} own moves and a line was left unread at that limit") }) } else { None };
                let found = Found::of_reading(&an.read, ways, &limits);
                Searched { aside, found, read: Some(an.read), deeper }
            }
            Making::Safety | Making::TheirUnits(_) | Making::OwnUnits(_) => {
                let (an, aside) = read_roots_until(g, board, state, asker, p.roots.clone(), cx.priority, judge, limits, mem, None, long, until, keep);
                let ways = self.plain_ways(&an);
                let found = Found::of_reading(&an.read, ways, &limits);
                Searched { aside, found, read: Some(an.read), deeper: None }
            }
            Making::Gain(w) => {
                let within = p.within.max(1);
                let far = |why: &str, deeper: bool| { let tf = TooFar { near: Near { moves: within, read: true }, read_to: Some(within), why: why.into() }; Searched { aside: None, found: Found::TooFar(tf.clone()), read: None, deeper: if deeper { Some(tf) } else { None } } };
                // PLAN 79.103 (4), ONE READING FOR EVERY WORTH: a gain asked at a position whose settled first steps are kept in the working memory is answered from them where one of a net at least `w` was proven; else the stretch is read
                self.from_kept.set(false);
                if self.bounds { if let Some(s) = self.recalled(mem, w, within) { self.from_kept.set(true); return s; } }
                let mut met = vec![];
                let mut turn = None;
                let read = cx.seat.gain_read(p.roots.clone(), cx.priority, w, limits, within, mem, &mut met, self.bounds, keep, &mut turn);
                if limits.record { *self.tried.borrow_mut() = met; *self.gain_turn.borrow_mut() = turn; }
                let an = match read { Ok(an) => an, Err(limit) => return far(&format!("no gain is forced within {within} own moves of the gain stretch"), limit) };
                let Some(Some(Drop::Found(f))) = an.read.stretches.first() else { return far("the stretch for a gain settled nothing", false) };
                let gain = f.gain.unwrap_or(0);
                if gain <= 0 { return far("the stretch for a gain found no gain", false) }
                let serves = an.read.root_ids.first().copied().unwrap_or(0);
                if !self.bounds {
                    // today's reading: the one step the stretch kept, no bounds
                    let (step, own) = (f.first, f.own_moves);
                    let held = if gain == i64::MAX { cx.held(asker, true, format!("the game ends in our win (found with the gain of worth {w})"), true, Outlook::Proven, own, Some(step), true, None) } else { cx.held(asker, true, format!("a gain of {gain} forced against every reply (worth {w})"), false, Outlook::Proven, own, Some(step), true, cx.line_left(&f.strat)) };
                    let way = way_of(step, vec![step], serves, Some(held));
                    return Searched { aside: None, found: Found::Options(vec![way]), read: Some(an.read), deeper: None };
                }
                // BY BOUNDS: every first step that settled is a way with its bounds: the net its worst line keeps (proven, in the measure) and the outcomes the worth reads of the state that line leaves (the estimate)
                let mut ways: Vec<Way> = vec![];
                let mut kept = crate::subgoal::kept::KeptGains { within, steps: vec![] };
                for sf in &f.settled {
                    let step = sf.first;
                    let Some(after) = cx.step_ok(step.0, step.1) else { continue };
                    let line = cx.line_left(&sf.strat);
                    let held = match sf.net {
                        None => cx.held(asker, true, format!("the game ends in our win (found with the gain of worth {w})"), true, Outlook::Proven, sf.own_moves, Some(step), true, None),
                        Some(n) => cx.held(asker, true, format!("a gain of {n} forced against every reply (worth {w})"), false, Outlook::Proven, sf.own_moves, Some(step), true, line),
                    };
                    let against = sf.strat.replies.len() as u32;
                    let bounds = match (sf.net, line) { (None, _) => Some(Bounds::of_end(against)), (Some(n), Some(l)) => Some(Bounds::of_net(n, l, against)), (Some(_), None) => None };
                    kept.steps.push(crate::subgoal::kept::KeptStep { first: step, net: sf.net, own_moves: sf.own_moves, least: line.map(|l| [l.win, l.draw, l.loss]), against });
                    ways.push(with_bounds(way_of(step, vec![step], serves, Some(held)), bounds));
                }
                if ways.is_empty() { return far("no first step that settled can be played without the game ending against us", false); }
                crate::subgoal::kept::gains_keep(mem, g, state, asker, &kept);
                *self.replay.borrow_mut() = Some(an.read.clone());
                Searched { aside: None, found: Found::Options(ways), read: Some(an.read), deeper: None }
            }
            Making::Whole => Searched { aside: None, found: Found::Options(vec![]), read: None, deeper: None },
        }
    }

    /// PLAN 79.103: the bounds of a way that has the end of the game for us: the line ends the game by the rules, both bounds the win; `against` the replies the other side has after the step. None where the searcher is not by bounds.
    fn end_bounds(&self, after: &G::State) -> Option<Bounds> { if self.bounds { Some(Bounds::of_end(crate::subgoal::replies::reply_count(self.cx.g, after))) } else { None } }

    /// PLAN 79.103 (4), ONE READING FOR EVERY WORTH (the addition to the plan; SYSTEM_SPEC 11 "A searcher answers in bounds ..."): the settled first steps kept in the working memory under this position for this asker (`kept::gains_recall`, found again where nothing it read was marked) answer a gain of worth `w` asked to `within` own moves where they were read to at least `within` own moves and one of them proved a net of at least `w`: the answer is the steps whose net is at least `w`, best first, each with the bounds its net and the outcomes of its worst line give. Else None and the stretch is read. The decision's reading is the last reading of a gain the stretch made (`replay`).
    fn recalled(&self, mem: &mut WorkingMemory, w: i64, within: u32) -> Option<Searched> {
        let cx = self.cx;
        let kept = crate::subgoal::kept::gains_recall(mem, cx.g, cx.state, cx.asker)?;
        if kept.within < within { return None; }
        let read = self.replay.borrow().clone()?;
        let serves = read.root_ids.first().copied().unwrap_or(0);
        let mut hits: Vec<&crate::subgoal::kept::KeptStep> = kept.steps.iter().filter(|k| k.net.is_none_or(|n| n >= w)).collect();
        if hits.is_empty() { return None; }
        hits.sort_by(|a, b| b.net.unwrap_or(i64::MAX).cmp(&a.net.unwrap_or(i64::MAX)).then(a.own_moves.cmp(&b.own_moves)));
        let mut ways = vec![];
        for k in hits {
            let step = k.first;
            let Some(after) = cx.step_ok(step.0, step.1) else { continue };
            let line = k.least.map(|l| Outcomes { win: l[0], draw: l[1], loss: l[2] });
            let held = match k.net {
                None => cx.held(cx.asker, true, format!("the game ends in our win (found with the gain of worth {w})"), true, Outlook::Proven, k.own_moves, Some(step), true, None),
                Some(n) => cx.held(cx.asker, true, format!("a gain of {n} forced against every reply (worth {w})"), false, Outlook::Proven, k.own_moves, Some(step), true, line),
            };
            let against = k.against;
            let bounds = match (k.net, line) { (None, _) => Some(Bounds::of_end(against)), (Some(n), Some(l)) => Some(Bounds::of_net(n, l, against)), (Some(_), None) => None };
            ways.push(with_bounds(way_of(step, vec![step], serves, Some(held)), bounds));
        }
        if ways.is_empty() { return None; }
        Some(Searched { aside: None, found: Found::Options(ways), read: Some(read), deeper: None })
    }

    /// THE WAYS OF A PLAIN READING OF ROOTS (one arena): each step of a root's plan is a way; where the root is about a unit of theirs it is a goal of ours with the chance the reading sets (the taking: proven where the gain is kept after every reply, `replies::gain_kept`, refuted where it is not; a step that only bears on the unit: refuted where the stretch for gain was asked, else unread); where the root only meets a danger to us the way serves no goal of ours.
    fn plain_ways(&self, an: &Analysis) -> Vec<Way> {
        let cx = self.cx;
        let mut ways = vec![];
        for (i, r) in an.roots.iter().enumerate() {
            if r.ticked.is_some() { continue; }
            for (e, sh) in an.shown(i).iter().enumerate() {
                let Some(c) = sh.verdict.cost().filter(|c| *c > 0) else { continue };
                let Some(&step) = sh.plan.first() else { continue };
                let Some(after) = cx.step_ok(step.0, step.1) else { continue };
                let serves = an.read.root_ids.get(an.first_end[i] + e).copied().unwrap_or(0);
                let held = match (&r.why, r.worth) {
                    (Why::TheirUnit { at, .. }, Some(w)) => {
                        // PLAN 79.94: a taking whose gain is not kept is refuted by a reply (a natural end); a step that only bears on the unit has no reply read against it: unread
                        let (outlook, own) = if step.1 == *at { (if gain_kept(cx.g, cx.judge, &after, cx.asker, *at, w) { Outlook::Proven } else { Outlook::Refuted /* NATURAL: the exchange reads every reply */ }, 1) } else { (Outlook::Unread, c) };
                        let h = cx.held(cx.asker, true, r.label.clone(), false, outlook, own, Some(step), false, None);
                        Some(if outlook == Outlook::Unread { h.read_to(0) } else { h })
                    }
                    _ => None,
                };
                ways.push(way_of(step, sh.plan.clone(), serves, held));
            }
        }
        ways
    }
}

/// THE DECIDER BY THE OUTCOMES OF THE GAME (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game", (e) and (g); ledger row 100; PLAN 79.93): a step's outcomes are the MIXTURE of the chance our end is had through it (p), the chance their end is had after it (q) and the state it leaves (`shell::mixture`); the choice is the step of the greatest `score()`, among equals the lesser loss, then the fewer single moves, then the one made first. The criterion is this one function (`better`) so that another (not losing first) can be set later; none other is built. Their end after a step (q) is read only for the step that leads, in the order of the scores the steps would have if it were nought (every step's outcomes are best at q nought): a step is read until the step that leads has had its q read. `enough`: no proposal still unread could, at its chance and gain, lift any step's score above the choice's.
pub struct ByOutcomes<'a, G: Game + Placed, J: Judge> {
    pub cx: &'a Cx<'a, G, J>,
    /** PLAN 79.103: the readings of the other side's goals after a candidate this decider has made (a count, read by the record) */
    pub their_readings: std::cell::Cell<usize>,
    /** PLAN 79.105: THE DOOR `against`: what stands against a step of ours (the kind the assembly names) */
    pub against: Box<dyn Against<G, J> + 'a>,
    /** PLAN 79.105: what the door answered for each step asked (by the step), read by `reading` (the outcomes the other side's best step leaves) and by the record */
    stands: std::cell::RefCell<std::collections::HashMap<(Place, Place), StandsAgainst>>,
}

/// One candidate as the choice reads it.
struct StepReading { row: StepRow, forced: bool }

fn better(a: &StepReading, ia: usize, b: &StepReading, ib: usize) -> std::cmp::Ordering {
    match (&a.row.outcomes, &b.row.outcomes) {
        (Some(x), Some(y)) => x.score().total_cmp(&y.score()).then(y.loss.total_cmp(&x.loss)).then(b.row.moves.cmp(&a.row.moves)).then(ib.cmp(&ia)),
        (Some(_), None) => std::cmp::Ordering::Greater,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (None, None) => ib.cmp(&ia),
    }
}

impl<'a, G: Game + Placed, J: Judge> ByOutcomes<'a, G, J> {
    /// The decider with the kind of the door `against` the assembly named (made by `Assembly::build`).
    pub fn new(cx: &'a Cx<'a, G, J>, against: Box<dyn Against<G, J> + 'a>) -> Self { ByOutcomes { cx, their_readings: Default::default(), against, stands: Default::default() } }

    /// PLAN 79.105 (f): THE BOUND TO BEAT for the step `l`: the score, for the other side, at which the step is already below the asker's next best candidate (a score of its own is not asked for: None where there is no next best or the step's score does not depend on what the other side leaves). The outcomes of a step are linear in the state it leaves (`shell::mixture`), so the score of the state left at which the step's score equals the next best's is solved from two probes; the chance of their end after the step is taken at nought (unread), which only makes the bound reach less far than it could, never further.
    fn bound_for(&self, rd: &[StepReading], cands: &[Candidate], l: usize) -> Option<f64> {
        let next = (0..rd.len()).filter(|&i| i != l).filter_map(|i| rd[i].row.outcomes.map(|o| o.score())).fold(None, |a: Option<f64>, b| Some(a.map_or(b, |x| x.max(b))))?;
        let (p, _) = cands[l].end_chance();
        let of = rd[l].row.ours_first;
        let base = mixture(p, 0.0, of, Outcomes { win: 0.0, draw: 0.0, loss: 0.0 }).score();
        let slope = mixture(p, 0.0, of, Outcomes { win: 1.0, draw: 0.0, loss: 0.0 }).score() - base;
        if slope <= 0.0 { return None; }
        let t = (next - base) / slope;
        if t > 0.0 && t < 1.0 { Some(1.0 - t) } else { None }
    }

    /// PLAN 79.105 (6): asks the door what stands against candidate `l`, keeps the whole answer, gives the goals of the other side.
    fn ask(&self, mem: &mut WorkingMemory, cands: &[Candidate], l: usize, to_beat: Option<f64>) -> Vec<Held> {
        let cx = self.cx;
        match cx.step_ok(cands[l].step.0, cands[l].step.1) {
            Some(after) => {
                self.their_readings.set(self.their_readings.get() + 1);
                let s = self.against.against(cx, &after, cands[l].step, to_beat, mem);
                let held = s.held.clone();
                self.stands.borrow_mut().insert(cands[l].step, s);
                held
            }
            None => vec![],
        }
    }

    /// One candidate's row: p from the ends it serves, q from their end after it where that was read (else nought), the state it leaves, the mixture.
    fn reading(&self, c: &Candidate, th: &Option<Vec<Held>>) -> StepReading {
        let cx = self.cx;
        let places = cx.g.place_names();
        let (p, p_moves) = c.end_chance();
        let forced = c.forced();
        let (q, q_moves, q_read) = match th {
            Some(v) => match v.iter().filter(|h| h.end && h.outlook == Outlook::Proven).max_by(|a, b| a.chance.total_cmp(&b.chance)) { Some(h) => (h.chance, h.moves, true), None => (0.0, 2, true) },
            None => (0.0, 2, forced),
        };
        // a goal had inside a line proven against every reply gives the other side no move: q is nought there
        let q = if forced { 0.0 } else { q };
        let ours_first = p_moves < q_moves;
        // PLAN 79.103: where a searcher by bounds gave the step a net proven (a gain), the outcomes it scores by are its `least` (the state its worst line leaves; where several ways serve the step, the greatest `least`); else the outcomes of the state the proven line leaves, as before
        let line = c.bounds.filter(|b| b.least_net.is_some()).map(|b| b.least).or_else(|| c.held.iter().filter(|h| h.outlook == Outlook::Proven).find_map(|h| h.line));
        let left = line.or_else(|| cx.left(c.step));
        // PLAN 79.105 (3) (ii): where the door gave the outcomes the other side's best step leaves, the state the step leaves is the LESSER, for us, of that state and those outcomes (turned to our seat)
        let reached = if th.is_some() { self.stands.borrow().get(&c.step).and_then(|s| s.reached) } else { None };
        let left = match (left, reached) { (Some(l), Some(r)) => Some(if r.score() < l.score() { r } else { l }), (l, _) => l };
        let outcomes = step_outcomes(p, q, ours_first, left);
        let best_case = if q > 0.0 { step_outcomes(p, 0.0, ours_first, left) } else { outcomes };
        let moves = c.held.iter().map(|h| h.moves).min().unwrap_or(1);
        let unread: Vec<(String, f64)> = c.held.iter().filter(|h| h.end && h.outlook == Outlook::Unread).map(|h| (format!("ours: {}", h.label), h.chance)).chain(th.iter().flatten().filter(|h| h.end && h.outlook == Outlook::Unread).map(|h| (format!("theirs: {}", h.label), h.chance))).collect();
        StepReading { row: StepRow { step: c.step, name: format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]), p, q, q_read, ours_first, left, outcomes, best_case, moves, unread }, forced }
    }
}

/// PLAN 79.104: the card of `ByOutcomes` (door `decider`): USED.
pub const BY_OUTCOMES_CARD: KindCard = KindCard { door: "decider", name: "by_outcomes", why: "chooses the step of greatest score of its mixture of outcomes (the chance of our end, of theirs, and the state the step leaves); stops when no proposal left could lift a step above the choice, or the seconds of the move are used", standing: KindStanding::Used, reason: "", evidence: "" };

impl<'a, G: Game + Placed, J: Judge> Decider<G, J> for ByOutcomes<'a, G, J> {
    fn card(&self) -> KindCard { BY_OUTCOMES_CARD }
    fn name(&self) -> &'static str { "by_outcomes" }
    fn standing(&self, cands: &[Candidate], theirs: &[Option<Vec<Held>>]) -> Standing {
        let rd: Vec<StepReading> = cands.iter().enumerate().map(|(i, c)| self.reading(c, theirs.get(i).unwrap_or(&None))).collect();
        let lead = (0..rd.len()).filter(|&i| rd[i].row.outcomes.is_some()).max_by(|&a, &b| better(&rd[a], a, &rd[b], b));
        let Some(l) = lead else { return Standing { best: None, rival: self.cx.now.map(|n| n.score()), hope: None } };
        let rival = (0..rd.len()).filter(|&i| i != l).filter_map(|i| rd[i].row.outcomes.map(|o| o.score())).fold(self.cx.now.map(|n| n.score()), |a: Option<f64>, b| Some(a.map_or(b, |x| x.max(b))));
        // the most a reading not yet made could lift a step to whose line a reading may yet prove (their end after it, read, stands): its outcomes with their end at nought
        let hope = (0..rd.len()).filter(|&i| i != l && !rd[i].forced && rd[i].row.q_read && rd[i].row.q > 0.0).filter_map(|i| rd[i].row.best_case.map(|o| o.score())).fold(None, |a: Option<f64>, b| Some(a.map_or(b, |x| x.max(b))));
        Standing { best: rd[l].row.outcomes.map(|o| o.score()), rival, hope }
    }
    fn choose(&self, _at: &At<G, J>, mem: &mut WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> Chosen {
        let cx = self.cx;
        while theirs.len() < cands.len() { theirs.push(None); }
        // PLAN 79.105 (8): the switch for the print and the tests asks the door of EVERY candidate
        if cx.limits.against_all { for l in 0..cands.len() { if theirs[l].is_none() { let th = self.ask(mem, cands, l, None); theirs[l] = Some(th); } } }
        // the step that leads is asked what stands against it (their end after it) until the step that leads has been asked
        let rd = loop {
            let rd: Vec<StepReading> = cands.iter().enumerate().map(|(i, c)| self.reading(c, &theirs[i])).collect();
            let lead = (0..rd.len()).filter(|&i| rd[i].row.outcomes.is_some()).max_by(|&a, &b| better(&rd[a], a, &rd[b], b));
            match lead {
                Some(l) if !rd[l].row.q_read && !rd[l].forced => {
                    let bound = self.bound_for(&rd, cands, l);
                    let th = self.ask(mem, cands, l, bound);
                    theirs[l] = Some(th);
                }
                _ => break rd,
            }
        };
        let mut order: Vec<usize> = (0..rd.len()).collect();
        order.sort_by(|&a, &b| better(&rd[b], b, &rd[a], a));
        let answer = order.first().copied().filter(|&i| rd[i].row.outcomes.is_some());
        let choice = |ci: usize| -> Choice { let c = &cands[ci]; Choice { step: c.step, name: rd[ci].row.name.clone(), row: rd[ci].row.clone(), serving: c.held.clone(), against: theirs.get(ci).cloned().flatten().unwrap_or_default() } };
        let next = answer.and_then(|a| order.iter().copied().find(|&x| x != a && rd[x].row.outcomes.is_some()));
        let record = if cx.limits.record {
            // PLAN 79.102: the decider's standard record: every candidate, best first, with the goals it serves, what its state left was asked of, their answer after it, its mixture; the choice and the next best
            use crate::subgoal::record::{CandidateRecord, DecisionRecord};
            let candidates = order.iter().map(|&ci| {
                let (c, r) = (&cands[ci], &rd[ci].row);
                let proven_line = c.held.iter().any(|h| h.outlook == Outlook::Proven && h.line.is_some());
                CandidateRecord { step: r.name.clone(), from_goals: c.held.iter().map(|h| format!("{} ({})", h.label, h.outlook.word())).collect(), left_asked_of: if proven_line { "the end of the line the stretch proved, against the reply that leaves us least".into() } else { "the position after the step, the exchange on its landing played out".into() }, left: r.left, p: r.p, q: r.q, q_read: r.q_read, their_goals: theirs.get(ci).cloned().flatten().unwrap_or_default().iter().map(|h| format!("{} ({}, chance {:.3})", h.label, h.outlook.word(), h.chance)).collect(), outcomes: r.outcomes, score: r.outcomes.map(|o| o.score()), against: if theirs.get(ci).is_some_and(|t| t.is_some()) { self.stands.borrow().get(&c.step).map(|s| crate::subgoal::record::AgainstRecord { kind: s.kind.into(), their_step: s.their_step.clone(), theirs: s.theirs, ours: s.reached, to_beat: s.bound, stopped_by_bound: s.stopped_by_bound, trace: s.trace.clone(), reading: s.reading.clone() }) } else { None } }
            }).collect();
            // PLAN 79.103 (5): the candidates, the readings of the other side made, and the candidates whose reading was not needed (the other side's goals after them were never asked: a step proven against every reply gives the other side no move, or a step that never led)
            let skipped = (0..rd.len()).filter(|&i| !rd[i].row.q_read && !rd[i].forced).count();
            Some(DecisionRecord { candidates, their_readings: self.their_readings.get(), their_skipped: skipped, chosen: answer.map(|i| rd[i].row.name.clone()), next_best: next.map(|i| rd[i].row.name.clone()), stop: String::new(), seconds: 0.0 })
        } else { None };
        let decision = Decision { proposals: vec![], unread: vec![], stop: Stop::NothingCouldChange, ours: cands.iter().flat_map(|c| c.held.iter().cloned()).collect(), theirs: theirs.iter().flatten().flatten().cloned().collect(), steps: rd.iter().map(|r| r.row.clone()).collect(), now: cx.now, answer: answer.map(choice), next: next.map(choice), record, trace: None, sequence: None };
        Chosen { order, answer, decision }
    }
    /// WHEN IT IS ENOUGH (PLAN 79.94; SYSTEM_SPEC 11 "No depth number ...", (e); ledger row 98): `Certain` where the choice is proven at the best score; `NothingCouldChange` where no proposal left, AT ITS BEST CASE (its goal had for certain, chance one: never the expected lift, which the placeholder chance would turn into a threshold), could lift any step above the choice, and no goal of theirs left unread could, at its worst case for us, pull the choice below the next step; `Clock` where the seconds of the move are used (the last safety: read from `Spent`, given once by the loop), and what was left is listed unread by the loop. The closest rival is the one asked, and the state now is always one (a step a proposal has yet to give starts from it).
    fn stop(&self, st: &Standing, unread: Unread, spent: &Spent) -> Option<Stop> {
        let Some(best) = st.best else { return if unread == Unread::None { Some(Stop::NothingCouldChange) } else { None } };
        if best >= 1.0 { return Some(Stop::Certain); }
        let none_could = match unread {
            Unread::None => true,
            Unread::Unknown => false,
            Unread::Lift { ours, theirs } => st.hope.is_none_or(|h| h <= best) && match st.rival { Some(r) => (r + ours).min(1.0) <= best && best - theirs >= r.min(best), None => false },
        };
        if none_could { Some(Stop::NothingCouldChange) } else if spent.seconds >= self.cx.limits.move_seconds { Some(Stop::Clock) } else { None }
    }
    fn enough(&self, st: &Standing, unread: Unread, spent: &Spent) -> bool { self.stop(st, unread, spent).is_some() }
    /// PLAN 79.105 (5): a step PROVEN to reach the bound: a proven end (it is the end of the game, which is the most there is), or a net proven by the searcher by bounds whose `least` reaches it.
    fn beaten(&self, cands: &[Candidate], bound: f64) -> bool {
        cands.iter().any(|c| c.end_chance().0 >= 1.0 || c.bounds.is_some_and(|b| b.least_net.is_some() && b.least.score() >= bound))
    }
}

/// THE THREE DOORS OF A DECISION, standing in for what `decide` is made of: the proposer, the searcher, the decider. `decide` gives the standard three; a test or a replacement changes one and leaves the rest (`decide_through`). The fourth door, `Worth`, is given to `decide_through` beside them (the standard proposer, searcher and decider all read it through the one `Cx`).
pub struct Doors<'d, 'p: 'd, G: Game + Placed, J: Judge> {
    pub proposer: Box<dyn Proposer<'p, G, J> + 'd>,
    pub searcher: Box<dyn Searcher<'p, G, J> + 'd>,
    pub decider: Box<dyn Decider<G, J> + 'd>,
    /// PLAN 79.117: the door `setter` (the tenth): asked where the loop asked the proposers for the agenda
    pub setter: Box<dyn crate::subgoal::setter::GoalSetter<'p, G, J> + 'd>,
}

/// THE DECISION (SYSTEM_SPEC 11 "The answer comes out of the key"; "What is at stake is said in the outcomes of the game"; ledger rows 92, 93, 100, 99; PLAN 79.93: through the doors of the shell and the worth door). Nothing here says that the end of the game comes first, that a gain kept comes before a threat, or that a danger is met: each is a comparison of outcomes, the mixture of the chance of our end, the chance of theirs and the state the step leaves.
///   THE PROPOSALS (`shell::Proposer::top`: `TargetsByGain`, `drive::EndInstances`, `drive::SameButNearer`) are the kinds of goal, each by its NEAREST instance: our end, their end of our leader, the units of theirs and of ours of a given worth, the stretch for a gain forced in two own moves. Each waits with its KEY: the chance that a goal of its nearness is had (`Limits::unread_per_move` to the power of its own moves) times what having it would add to the score of the game (`Worth`, layer 3's value), over its single moves. A kind is not read until the order asks for it: the end is read (the arena with the stretch for the end) only when the proposal of the end comes up, and their end after a step only for the step that leads.
///   THE CHOICE (`ByOutcomes::choose`) is the step of greatest score of its mixture. THE STOP (`ByOutcomes::enough`): no proposal left could lift a step above the choice. Returns the analysis (roots and reading) that holds the answer's plan, with the whole `Decision` in it. `stretch`: the stretch search of the driver (its `end_at` asks the end; where it is None no stretch is asked). `worth`: the one function from a state to the outcomes of the game.
#[allow(clippy::too_many_arguments)]
pub fn decide<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    decide_through(g, board, state, asker, given, p, judge, worth, limits, mem, stretch, Gathering::Off, &|d| d)
}

/// `decide` through doors a caller may change (PLAN 79.91, the door tests): `change` is given the standard proposer, searcher and decider and gives back the three to use; `worth` is the fourth door. `gather`: the switch of the gatherer (`Gathering::Off` writes nothing).
#[allow(clippy::too_many_arguments)]
pub fn decide_through<'p, G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<'p, G::State>>, gather: Gathering<'_>, change: &dyn for<'d> Fn(Doors<'d, 'p, G, J>) -> Doors<'d, 'p, G, J>) -> Analysis {
    decide_through_assembly(&Assembly::main(), g, board, state, asker, given, p, judge, worth, limits, mem, stretch, gather, change)
}

/// PLAN 79.104: `decide_through` with the assembly said (`assembly::Assembly`, which names one kind for each door): the kinds are made by `Assembly::build`, the ONE place that makes them, and handed to the loop. The worth object is the caller's (a driver makes it with `Assembly::worth_of`; a test may give a stand-in).
#[allow(clippy::too_many_arguments)]
pub fn decide_through_assembly<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<'p, G::State>>, gather: Gathering<'_>, change: &dyn for<'d> Fn(Doors<'d, 'p, G, J>) -> Doors<'d, 'p, G, J>) -> Analysis {
    let _m = cs_base::meter::span(&crate::meter_points::DECIDE);
    let _t = cs_base::meter::told(&crate::meter_points::DECIDE, || format!("a decision for side {:?}", asker));
    mem.set_us(asker);
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return read_roots(g, board, state, asker, vec![], judge, limits, mem, None) };
    let now = worth.of(g, state, asker).ok();
    let started = std::time::Instant::now();
    // the instant the move's seconds end, given down to the stretches so that no one asking uses more than the move has (it decides no answer: what it cuts is unread); PLAN 79.92 (D): where the seconds are unbounded (infinite: the clock off, for a comparison of answers) there is no instant
    // PLAN 79.102: the gathering switch is the record switch given down to the pieces
    let record = gather.is_on();
    let limits = Limits { record, read_until: if limits.move_seconds.is_finite() { Some(started + std::time::Duration::from_secs_f64(limits.move_seconds.max(0.0))) } else { None }, ..limits };
    // PLAN 79.108: the kind behind the door `priority`, made by the assembly (outlives the context that holds it)
    let priority = assembly.priority(worth.name());
    // PLAN 79.116: the kind behind the door `aim`, made by the assembly (the proposers read it in the context)
    let aim = assembly.aim();
    let cx = Cx::new(g, board, state, asker, given, p, judge, limits, &seat, stretch.is_some(), worth, now, &*priority, &*aim);
    let standard = assembly.build(&cx, stretch, gather);
    let Doors { proposer, mut searcher, decider, setter } = change(standard);
    let at = At { g, board, judge, state, side: asker, left: limits.k };
    let mut readings: Vec<Analysis> = vec![];
    let mut cands: Vec<Candidate> = vec![];
    let mut theirs: Vec<Option<Vec<Held>>> = vec![];
    let mut spent = Spent::default();
    // THE CLOCK, read in this one place and given to the decider in `spent.seconds` (PLAN 79.94)

    let row_of = |x: &Proposal<'p, G::State>| ProposalRow { aim: format!("{:?}", x.aim), by: x.by, ours: x.ours, near: x.near.moves, within: x.within, gain: x.gain, chance: x.key.map(|k| k.chance), moves: x.key.map(|k| k.moves), key: x.key.map(|k| k.shown()), read: None, note: x.note.clone(), asides: 0, aside_log: vec![], resumed: 0 };
    // THE ONE AGENDA: the proposals not yet made, each with the key of its chance and gain (a proposal's id is its row in `proposals`); opened in the order of that key (equal keys in the order listed); a goal that came back unread at a limit comes back into it one own move deeper (`Proposer::below`)
    // PLAN 79.117: THE DOOR `setter` is asked where the proposers were asked. `proposers_as_before` asks them (inside the same meter point as before) and gives each proposal as a sequence of one segment: no such sequence works, and the agenda is its proposals. A setter that sets sequences of its own (`end_first_hand_made`) gives them first: where one WORKS (`setter::works`: its first segment proven on the real position, the rest planned or better, the whole shown or, at stage 1, planned, and no goal of theirs sooner) the decision plays its first step and asks NOTHING ELSE (no other goal made, searched or ranked, the door `against` not asked); where none works the agenda is the proposers' and the decision is what `main` does.
    let before_set = started.elapsed();
    let sets = setter.set(&at, asker, aim.of(asker), &mut *mem, &*proposer);
    let set_seconds = (started.elapsed() - before_set).as_secs_f64();
    let mut sequence_note: Option<crate::subgoal::setter::SequenceNote> = None;
    if setter.proposers_follow() {
        use crate::subgoal::setter::{shape_works, their_soonest, works_why, SequenceNote, TheirSoonest};
        let mut nt = SequenceNote { setter: setter.name(), sequences: sets.iter().map(|x| x.sequence.clone()).collect(), ..Default::default() };
        let mut read_theirs: Option<((Place, Place), TheirSoonest)> = None;
        for (i, set) in sets.iter().enumerate() {
            if let Err(why) = shape_works(&set.sequence) { nt.why_not.push(format!("{} (sequence {})", why, i + 1)); continue; }
            let Some(step) = set.sequence.first_step() else { continue };
            // their soonest, read ONCE for a first step, after that step, them to move
            let theirs = match &read_theirs {
                Some((s0, t)) if *s0 == step => t.clone(),
                _ => {
                    let t = match cx.step_ok(step.0, step.1) { Some(after) => their_soonest::<G, J>(assembly, g, board, &after, g.other(asker), given, p, judge, worth, limits), None => TheirSoonest { open: vec![], uncounted: 1, no_gain: 0 } };
                    read_theirs = Some((step, t.clone()));
                    t
                }
            };
            nt.theirs = Some(theirs.clone());
            match works_why(&set.sequence, &theirs) { Ok(()) => { nt.worked = Some(i); break; } Err(why) => nt.why_not.push(format!("{} (sequence {})", why, i + 1)) }
        }
        nt.seconds = set_seconds;
        if let Some(i) = nt.worked {
            let set = sets.into_iter().nth(i).expect("the sequence that worked");
            return committed(&cx, set, nt);
        }
        sequence_note = Some(nt);
    }
    let tops: Vec<Proposal<'p, G::State>> = if setter.proposers_follow() { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP); let _t = cs_base::meter::told(&crate::meter_points::PROPOSER_TOP, || "which goals are there".into()); proposer.top(&at, &mut *mem) } else { sets.into_iter().filter_map(|x| x.proposal).collect() };
    let mut agenda: std::collections::VecDeque<(usize, Proposal<'p, G::State>)> = tops.into_iter().enumerate().collect();
    let mut proposals: Vec<ProposalRow> = agenda.iter().map(|(_, x)| row_of(x)).collect();
    // PLAN 79.102: the proposers' notes, parallel to `proposals`, and the searcher's notes, one for each answer
    let mut proposal_records: Vec<Option<crate::subgoal::record::ProposalRecord>> = agenda.iter().map(|(_, x)| x.record.clone()).collect();
    let mut search_records: Vec<crate::subgoal::record::SearchRecord> = vec![];
    let mut taken = 0usize;
    // PLAN 79.98: the readings SET ASIDE (by the proposal's id): the reading's index in `readings` and what it put into `cands`, to be taken back where the reading is taken up again
    let mut set_aside: std::collections::BTreeMap<usize, AsideRow> = Default::default();
    // PLAN 79.94: what the proposals left could do at their BEST case (the goal had for certain): the greatest gain of ours that would be had, the greatest of theirs that would be taken from us
    let unread_of = |agenda: &std::collections::VecDeque<(usize, Proposal<'p, G::State>)>| -> Unread {
        if agenda.is_empty() { return Unread::None; }
        if agenda.iter().any(|(_, x)| x.key.is_none()) { return Unread::Unknown; }
        let best_of = |ours: bool| agenda.iter().filter(|(_, x)| x.ours == ours).filter_map(|(_, x)| x.gain).fold(0.0, f64::max);
        Unread::Lift { ours: best_of(true), theirs: best_of(false) }
    };
    let mut stop = Stop::NothingCouldChange;
    let chosen = loop {
        spent.seconds = started.elapsed().as_secs_f64();
        // no proposal left to read could change the choice (or the clock is out): the steps are asked what stands against them
        // PLAN 79.101: the whole reading (`Limits::whole_reading`) is not ended by the decider's stop: every proposal is read, until the agenda is empty or the seconds of the move end it (the items one reading may open are its arena's budgets, `Limits::nodes` and the stretch's)
        let whole = limits.whole_reading;
        // PLAN 79.105 (5): the bound to beat, where one was given down: the reading stops when a step of its own is proven to reach it
        let beaten = |cands: &[Candidate]| -> Option<Stop> { limits.to_beat.filter(|b| decider.beaten(cands, *b)).map(|_| Stop::Beaten) };
        let enough = if whole { None } else { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_ENOUGH); beaten(&cands).or_else(|| decider.stop(&decider.standing(&cands, &theirs), unread_of(&agenda), &spent)) };
        if let Some(first_stop) = enough {
            let c = { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_CHOOSE); let _t = cs_base::meter::told(&crate::meter_points::DECIDER_CHOOSE, || format!("what stands against each of {} steps", cands.len())); decider.choose(&at, mem, &cands, &mut theirs) };
            spent.seconds = started.elapsed().as_secs_f64();
            let again = beaten(&cands).or_else(|| decider.stop(&decider.standing(&cands, &theirs), unread_of(&agenda), &spent));
            if agenda.is_empty() || (c.answer.is_some() && again.is_some()) { stop = again.unwrap_or(first_stop); break c; }
        }
        let bound = whole && spent.seconds >= limits.move_seconds;
        let Some((id, mut proposal)) = (if bound { None } else { agenda.pop_front() }) else { break { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_CHOOSE); let _t = cs_base::meter::told(&crate::meter_points::DECIDER_CHOOSE, || format!("what stands against each of {} steps", cands.len())); decider.choose(&at, mem, &cands, &mut theirs) } };
        // PLAN 79.98: a proposal set aside is MADE already (its roots, its arena kept by the searcher): it is not made again
        let resumed = set_aside.contains_key(&id);
        if let Some(row) = proposals.get_mut(id) { if resumed { row.resumed += 1; } else { row.read = Some(taken + 1); } }
        if !resumed { if let Some(Some(r)) = proposal_records.get_mut(id) { r.read_as = Some(taken + 1); } }
        if resumed { spent.resumed += 1; let _t = cs_base::meter::span(&crate::meter_points::ASIDE_TAKEN_UP); } else { taken += 1; }
        let mut proposal = if resumed { proposal } else { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_MAKE); let _t = cs_base::meter::told(&crate::meter_points::PROPOSER_MAKE, || format!("{:?} of {} by {}", proposal.aim, if proposal.ours { "ours" } else { "theirs" }, proposal.by)); proposer.make(&at, &mut *mem, proposal) };
        proposal.id = id;
        // PLAN 79.98: the key of the next proposal in the agenda: the reading is left, unread, where its best item falls below it (a single proposal has none to give way to, and is read as before)
        let until: Option<Key> = if limits.aside_between { agenda.front().and_then(|(_, x)| x.key) } else { None };
        // the nearer sub-goals are asked by the searcher where its reading needs them (what did not fit (a), shell.rs): the proposer's `below` at a position
        let below = |m: &mut WorkingMemory, x: &G::State| -> Vec<Proposal<'p, G::State>> { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_BELOW); proposer.below(&at.at(x), m, &proposal, &TooFar { near: Near { moves: limits.k, read: false }, read_to: None, why: "asked with the goal: the arena reads the stretch in the same heap".into() }) };
        let searched = { let _m = cs_base::meter::span(&crate::meter_points::SEARCHER_SEARCH); let _t = cs_base::meter::told(&crate::meter_points::SEARCHER_SEARCH, || format!("{:?} of {} by {}", proposal.aim, if proposal.ours { "ours" } else { "theirs" }, proposal.by)); searcher.search_until(&at, mem, &proposal, &below, &limits, until) };
        spent.searched += 1;
        if record { if let Some(r) = searcher.take_record() { search_records.push(r); } }
        // PLAN 79.94, "too far goes back to the proposer": a goal that came back unread at a limit of own moves is offered again one own move deeper, with the lower key of its nearness, and waits in the agenda among the proposals of both sides
        if let Some(tf) = &searched.deeper {
            for np in { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_BELOW); proposer.below(&at, &mut *mem, &proposal, tf) } {
                let id = proposals.len();
                proposals.push(row_of(&np));
                proposal_records.push(np.record.clone());
                let at_ix = agenda.iter().position(|(_, x)| x.key < np.key).unwrap_or(agenda.len());
                agenda.insert(at_ix, (id, np));
            }
        }
        // PLAN 79.98: what a reading set aside put into the candidates is taken back when it is taken up again (its final ways replace the ways it had so far)
        let before = set_aside.remove(&id);
        if let Some(b) = &before { take_back(&mut cands, &mut theirs, &b.put); }
        let aside = searched.aside;
        if let Some(read) = searched.read {
            let ri = match &before { Some(b) => b.ri, None => readings.len() };
            let mut put: Vec<AsidePut> = vec![];
            if let Found::Options(ways) = &searched.found {
                for w in ways {
                    let created = !cands.iter().any(|c| c.step == w.first);
                    add_cand(&mut cands, w.first, w.plan.clone(), ri, w.serves, w.held.clone(), w.bounds);
                    put.push(AsidePut { step: w.first, held: w.held.as_ref().map(|h| (h.label.clone(), h.outlook)), created });
                }
            }
            let an = roots_analysis(proposal.roots.clone(), read);
            if ri < readings.len() { readings[ri] = an; } else { readings.push(an); }
            if let Some(best) = aside { set_aside.insert(id, AsideRow { ri, put }); let _ = best; }
        }
        // PLAN 79.98: a reading set aside goes back into the agenda at its best item's key, by the rule of insertion of `below`'s proposals, with the same id
        if let Some(best) = aside {
            spent.aside += 1;
            { let _t = cs_base::meter::span(&crate::meter_points::ASIDE_SET); }
            let behind = agenda.front().map(|(_, x)| format!("{:?} of {}", x.aim, if x.ours { "ours" } else { "theirs" })).unwrap_or_else(|| "nothing".into());
            if let Some(row) = proposals.get_mut(id) { row.asides += 1; row.aside_log.push(format!("set aside at key {:.4}, behind {behind}", best.shown())); }
            proposal.key = Some(best);
            let at_ix = agenda.iter().position(|(_, x)| x.key < proposal.key).unwrap_or(agenda.len());
            agenda.insert(at_ix, (id, proposal));
        }
    };
    let Chosen { answer, mut decision, .. } = chosen;
    decision.unread = agenda.iter().filter_map(|(id, _)| proposals.get(*id).cloned()).collect();
    decision.stop = stop;
    decision.proposals = proposals;
    decision.sequence = sequence_note;
    if record {
        // PLAN 79.102: the one value a decision gives when asked for it: the worth's record of the state now, the proposers', the searchers', the decider's with the stop and the clock this loop owns
        let mut d = decision.record.take().unwrap_or_default();
        d.stop = match stop { Stop::Certain => "proven", Stop::NothingCouldChange => "nothing_left", Stop::Clock => "clock", Stop::Beaten => "beaten_by_bound" }.into();
        d.seconds = started.elapsed().as_secs_f64();
        decision.trace = Some(crate::subgoal::record::DecisionTrace { worth_now: worth.record(g, state, asker, "the position now"), proposals: proposal_records.into_iter().flatten().collect(), searches: search_records, decision: d });
    }
    let Some(a) = answer else {
        let mut an = readings.pop().unwrap_or_else(|| read_roots(g, board, state, asker, vec![], judge, limits, mem, None));
        an.decision = decision;
        return an;
    };
    let c = &cands[a];
    let mut an = readings.swap_remove(c.reading);
    an.read.plan = Some(Plan { steps: c.plan.iter().map(|&(from, to)| Step { from, to, serves: c.serves }).collect() });
    an.read.plans = vec![c.plan.clone()];
    an.decision = decision;
    an
}

/// PLAN 79.98: a reading set aside: its index in the decision's readings, and what it put into the candidates.
struct AsideRow { ri: usize, put: Vec<AsidePut> }
/// One way a reading set aside gave: its step, the goal it held (label and outlook; None where the way holds none) and whether the candidate was made by it.
struct AsidePut { step: (Place, Place), held: Option<(String, Outlook)>, created: bool }

/// PLAN 79.98: TAKE BACK what a reading set aside put into the candidates: its goals are removed from the candidates it gave a goal to, and a candidate it made and that holds nothing else is removed (with its row of `theirs`, which is parallel to the candidates).
/// PLAN 79.117: THE DECISION THAT A SEQUENCE WORKED GIVES (see `setter.rs`): the first step of its first segment, the reading that segment was made of, and nothing else (no other goal was made, searched or ranked, `against` was not asked). The row of the step holds no chance and no outcomes (none was read: `outcomes` is None, `p` and `q` are the nought of an unread chance, `q_read` false); the answer says what it rests on in `Decision::sequence` (shown how: "planned, not shown" at stage 1).
fn committed<'a, 'p, G: Game + Placed, J: Judge>(cx: &Cx<'a, G, J>, set: crate::subgoal::setter::Set<'p, G::State>, note: crate::subgoal::setter::SequenceNote) -> Analysis {
    let places = cx.g.place_names();
    let step = set.sequence.first_step().expect("a sequence that worked has a first step");
    let first = &set.sequence.segments[0];
    let reading = set.reading.expect("a sequence that worked has the reading of its first segment");
    let mut an = roots_analysis(reading.roots, reading.read);
    an.read.plan = Some(Plan { steps: vec![Step { from: step.0, to: step.1, serves: reading.serves }] });
    an.read.plans = vec![vec![step]];
    let name = format!("{}{}", places[step.0 as usize], places[step.1 as usize]);
    let held = cx.held(cx.asker, true, format!("{}: {}", first.words, set.sequence.says()), false, Outlook::Proven, first.own_moves.max(1), Some(step), false, None);
    let row = StepRow { step, name: name.clone(), p: 0.0, q: 0.0, q_read: false, ours_first: true, left: None, outcomes: None, best_case: None, moves: held.moves, unread: vec![] };
    let choice = Choice { step, name, row: row.clone(), serving: vec![held.clone()], against: vec![] };
    an.decision = Decision { steps: vec![row], ours: vec![held], now: cx.now, answer: Some(choice), stop: Stop::NothingCouldChange, sequence: Some(note), ..Default::default() };
    an
}

fn take_back(cands: &mut Vec<Candidate>, theirs: &mut Vec<Option<Vec<Held>>>, put: &[AsidePut]) {
    for x in put {
        let Some(i) = cands.iter().position(|c| c.step == x.step) else { continue };
        if let Some((label, outlook)) = &x.held { if let Some(k) = cands[i].held.iter().position(|h| &h.label == label && h.outlook == *outlook) { cands[i].held.remove(k); } }
        if x.created && cands[i].held.is_empty() { cands.remove(i); if i < theirs.len() { theirs.remove(i); } }
    }
}

/// Whether a shown goal has a verdict that says a plan.
pub fn end_said(t: &Shown) -> bool { t.verdict.said() }

#[allow(dead_code)]
fn _formula_used(_: &Formula) {}
