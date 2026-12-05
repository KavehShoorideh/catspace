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
use crate::subgoal::reading::{ends_without_our_win, parse, start_of};
use crate::subgoal::replies::{end_had, exchange_loss, gain_kept};
use crate::subgoal::entries::keep_held as keep_entry;
use crate::drive::{EndInstances, SameButNearer};
use crate::subgoal::shell::{At, Decider, Found, Gathering, Making, Near, Proposal, Proposer, Proposers, Searched, Searcher, Spent, TooFar, Way};
use crate::subgoal::{analyse as analyse_goals, ArenaSearcher, index_of, single_moves, Analysis as Read, Drop, Goal, Key, Limits, Numbers, Open, Opening, Outlook, PictureAsk, Plan, Priority, Read as Reading, Shown, Step, Stake, Stretching, Verdict, HOPEFUL_PRIORITY};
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
pub struct Root { pub why: Why, pub label: String, pub stake: Stake, pub ticked: Option<String>, pub ends: Vec<Goal>, pub notes: Vec<String>, /** PLAN 79.84: for a root about our own leader or one of our units, the own moves the other side needs for what it wants of it, where its reading says (for a unit: 0 it holds now and the exchange is lost; 1 it has still to move before it takes; for the leader: 1 it has the end in one own move) */ pub threat: Option<u32> }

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
pub fn nearest_end<G: Game + Placed, J: Judge>(g: &G, board: &Static, mine: &G::State, asker: Role, leader: Kind, end_limits: EndLimits, judge: &J) -> Option<(Goal, String)> {
    let foe = g.other(asker);
    let kinds = g.kind_names();
    let list = imagine_nearest(&EndAsk { game: g, board, state: mine, asker, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
    let e = list.ends.first()?;
    Some((end_of(g, asker, leader, e).staking(Stake::Royal), format!("nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[leader as usize], e.at_name, e.price, e.lack_count)))
}

/// PLAN 79.83: THE END AT A POSITION, for the driver's `Stretching::end_at` (the floor of the stretch for the roots of the end): a function from a position of the stretch (our move) to the end of the game for us there, as ONE goal (`nearest_end` read there with the limits of `p`), None where no end is imagined. The driver gives it beside its pictures; the first stage uses it at the last own move of the stretch.
pub fn end_maker<'a, G: Game + Placed, J: Judge>(g: &'a G, board: &'a Static, asker: Role, leader: Kind, p: &Params, judge: &'a J) -> impl Fn(&G::State) -> Option<Goal> + 'a {
    // at the last own move of the stretch ONE own move is left: the end is imagined as far as one own move (`limits::END_LEAF_K`), not as far as the root's end is
    let end_limits = EndLimits { k: crate::limits::END_LEAF_K.min(p.k), nodes: p.end_nodes };
    move |x: &G::State| { let mine = start_of(g, x, asker)?; nearest_end(g, board, &mine, asker, leader, end_limits, judge).map(|e| e.0) }
}

/// PLAN 79.82: THE ROOTS OF THE STAKE `Win` ALONE (part (2) of `roots`, the one body): the other side's leader, our end of it as ONE goal. Made first by `analyse_staged`: what the end of the game for us in one own move needs is these roots and nothing else.
pub fn win_roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let foe = g.other(asker);
    let (places, kinds) = (g.place_names(), g.kind_names());
    let mut out: Vec<Root> = vec![];
    let Some(mine) = start_of(g, state, asker) else { return out };
    // PLAN 79.84: where the leader stands is read from the cells, which do not depend on who is to move (the other side may have no move to be given here)
    let own_units = |s: &G::State, side: Role, kind: Kind| -> Vec<Place> { g.cells(s).into_iter().filter(|c| c.0 == side && c.1 == kind).map(|c| c.2).collect() };
    let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
    for at in own_units(state, foe, given.leader) {
        let mut r = Root { why: Why::TheirLeader, label: format!("their {} on {}: our end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: None, ends: vec![], notes: vec![], threat: None };
        match nearest_end(g, board, &mine, asker, given.leader, end_limits, judge) {
            None => r.ticked = Some("no end of it is imagined within k own moves".into()),
            Some((goal, note)) => { r.notes.push(note); r.ends = vec![goal]; }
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
    fn leader_root(&self, theirs: &G::State, at: Place) -> Root {
        let (g, board, p, judge) = (self.g, self.board, self.p, self.judge);
        let (places, kinds) = (g.place_names(), g.kind_names());
        let (asker, foe, given) = (self.asker, self.foe, self.given);
        let end_limits = EndLimits { k: p.k, nodes: p.end_nodes };
        let mut r = Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: None, ends: vec![], notes: vec![], threat: None };
        let list = imagine_nearest(&EndAsk { game: g, board, state: theirs, asker: foe, target: Target { side: asker, kind: given.leader, ask: Ask::Ended }, limits: end_limits, judge, prior: None, xray: true });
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
                    r.ends = rows.into_iter().map(|l| Goal::new(asker, l).staking(Stake::Royal)).collect();
                    if r.ends.is_empty() { r.notes.push("its plan has no row we can put a defect into".into()); }
                }
            }
        }
        r
    }

    /// The roots of the stake `Royal`: our own leader, read from the other side.
    pub fn own_leader(&self) -> Vec<Root> {
        let (places, kinds) = (self.g.place_names(), self.g.kind_names());
        let mut out = vec![];
        for at in self.units(&self.mine, self.asker, self.given.leader) {
            match &self.theirs {
                Some(t) => out.push(self.leader_root(t, at)),
                None => out.push(Root { why: Why::OwnLeader, label: format!("our {} on {}: the other side's end", kinds[self.given.leader as usize], places[at as usize]), stake: Stake::Royal, ticked: Some("the other side cannot be given the move here: not read".into()), ends: vec![], notes: vec![], threat: None }),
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
        let stake = Stake::Worth(w);
        let mut out: Vec<Root> = vec![];
        for kind in self.group(w) {
            for at in self.units(&self.mine, asker, kind) {
                let mut r = Root { why: Why::OwnUnit { kind, at }, label: format!("our {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), stake, ticked: None, ends: vec![], notes: vec![], threat: None };
                let Some(theirs) = &self.theirs else { r.ticked = Some("the other side cannot be given the move here: not read".into()); out.push(r); continue };
                let row = Goal::new(foe, bear_goal(g, foe, at, &places));
                let bears = holds_now(g, board, theirs, &row);
                let lost = exchange(g, theirs, at, judge, &kinds);
                r.notes.push(format!("the other side bears on it now: {bears}; the exchange it wins there now: {lost}"));
                if bears && lost > 0 {
                    r.threat = Some(0);
                    let bearers: Vec<Place> = g.cells(theirs).into_iter().filter(|c| c.0 == foe && g.bearing_from(theirs, c.0, c.1, c.2).contains(&at)).map(|c| c.2).collect();
                    for b in bearers { r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[b as usize].as_str()])).staking(stake)); }
                    r.ends.push(Goal::new(asker, lit(UNIT, true, &["?o", "?k", places[at as usize].as_str()])).staking(stake));
                } else if bears { r.ticked = Some("borne on, and the exchange there is not lost".into()); }
                else {
                    let t = foe_reading(g, board, theirs, foe, row.clone(), p, judge);
                    r.notes.push(format!("its goal: {}{}", t.verdict.word(), t.verdict.cost().map(|c| format!(" in {c} own moves")).unwrap_or_default()));
                    r.threat = t.verdict.cost();
                    if !t.verdict.said() { r.ticked = Some("the other side cannot bear on it within k own moves: safe as far as read".into()); }
                    else {
                        let mut rows: Vec<Lit> = vec![];
                        for l in rows_against(g, board, theirs, asker, foe, &t.plan) { if !rows.contains(&l) { rows.push(l); } }
                        r.ends = rows.into_iter().map(|l| Goal::new(asker, l).staking(stake)).collect();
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
        let stake = Stake::Worth(w);
        let mut out: Vec<(Root, bool)> = vec![];
        for kind in self.group(w) {
            for at in self.units(&self.mine, self.foe, kind) {
                let mut r = Root { why: Why::TheirUnit { kind, at }, label: format!("their {} on {} (worth {w})", kinds[kind as usize], places[at as usize]), stake, ticked: None, ends: vec![], notes: vec![], threat: None };
                let goal = Goal::new(asker, bear_goal(g, asker, at, &places));
                let bears = holds_now(g, board, &self.mine, &goal);
                let won = exchange(g, &self.mine, at, judge, &kinds);
                r.notes.push(format!("we bear on it now: {bears}; the exchange we win there now (Ask::Won): {won}"));
                // PLAN 79.84: a gain on offer is a root, not a tick: its end is that a unit of ours stands where theirs stands (taken); its first step is what the one generator of means gives, and the floor (`replies::gain_kept`) says whether the gain is kept
                let on_offer = bears && won > 0;
                if on_offer { r.ends = vec![Goal::new(asker, lit(UNIT, false, &[g.roles()[asker].as_str(), "?k", places[at as usize].as_str()])).staking(stake)]; }
                else { r.ends = vec![goal.staking(stake)]; }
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
pub fn roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let _m = cs_base::meter::span(&crate::meter_points::ROOTS_MADE);
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return vec![] };
    let mut out = seat.own_leader();
    out.extend(win_roots(g, board, state, asker, given, p, judge));
    for w in worths_down(given) { out.extend(seat.worth(w)); }
    out
}

/// The roots and the one analysis of their ends.
#[derive(Debug, Clone)]
pub struct Analysis { pub roots: Vec<Root>, pub read: Read, /** per root: the index of its first end among the goals read */ pub first_end: Vec<usize>, /** PLAN 79.89: what the decision read of both sides and its answer (empty where no decision was made) */ pub decision: Decision }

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
    let _m = cs_base::meter::span(&crate::meter_points::ANALYSE);
    let rs = roots(g, board, state, asker, given, p, judge);
    let mut all: Vec<Goal> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, None);
    Analysis { roots: rs, read, first_end, decision: Decision::default() }
}

/// PLAN 79.83, NAMED FOR WHAT IT READS IN 79.89: THE END OF THE GAME FOR US, READ. The roots of the end (`win_roots`) and ONE analysis of their ends with the stretch for the end asked (`Limits::win_depth` own moves, `win_nodes` positions): the floor of the stretch is the end had with no answer (`replies::end_had`), the candidates of our step are the steps toward every picture of the end, every legal reply is read. Returns the roots and the analysis (None where no root has an end to ask); `Read::won` says the end of the game for us is PROVEN (forced in up to `win_depth` own moves) and the plan's first step is its first step. It says nothing of the order in which this and any other root are answered: that is the key's (`decide`). `stretch`: the stretch search of the driver.
#[allow(clippy::too_many_arguments)]
pub fn read_end<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> (Vec<Root>, Option<Read>) {
    let win = win_roots(g, board, state, asker, given, p, judge);
    let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
    if ends.is_empty() { return (win, None); }
    let read = read_end_made(g, board, state, asker, &ends, judge, limits, mem, stretch);
    (win, Some(read))
}

/// PLAN 79.91: the reading half of `read_end`, for the roots of the end already made (by the proposer, `shell::Proposer::make`): ONE analysis of their ends with the stretch for the end asked (`win_depth`, `win_nodes`). Called by `read_end` and by `RootsReading`.
#[allow(clippy::too_many_arguments)]
fn read_end_made<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, ends: &[Goal], judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Read {
    let _m = cs_base::meter::span(&crate::meter_points::END_READ);
    let first = Limits { stretch_depth: limits.win_depth, stretch_nodes: limits.win_nodes, ..limits };
    analyse_goals(g, board, state, asker, ends, &HOPEFUL_PRIORITY, judge, first, mem, stretch)
}

/// The roots and the analysis that read them (the ends of all of them the roots of ONE analysis).
fn roots_analysis(rs: Vec<Root>, read: Read) -> Analysis {
    let mut first_end = vec![];
    let mut at = 0;
    for r in &rs { first_end.push(at); at += r.ends.len(); }
    Analysis { roots: rs, read, first_end, decision: Decision::default() }
}

/// The analysis of the ends of some roots (all their ends the roots of ONE analysis; the memory `mem` is carried).
#[allow(clippy::too_many_arguments)]
fn read_roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, rs: Vec<Root>, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    let mut all: Vec<Goal> = vec![];
    for r in &rs { all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, stretch);
    roots_analysis(rs, read)
}

impl<'a, G: Game + Placed, J: Judge> Seat<'a, G, J> {
    /// PLAN 79.86, THE STRETCH FOR A ROOT OF GAIN, asked of a worth `w` (SYSTEM_SPEC 11 "The roots are made and read stage by stage from the stake down", "The end of the game for us, forced within the limit", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 68). The roots of THEIR units of the worth (`their_roots`) are the roots of ONE analysis; each one's end is the picture of the stretch (the root's own goal, no end is imagined), so the candidates of our first step are the first steps of the ways of those roots, from the memory, and no other; every legal reply is read by the stretch (`subgoal::stretch`, the one stretch search, the one heap, the mirror); the floor of a position after a reply is a taking by us that keeps its gain (`replies::gain_taken`) where the units stand THEN: the gains on offer there are the roots' own maker at that position (`gains_on_offer`), so a step that bears on two is found because whichever the other side saves the other is taken, and nothing here says two. Takes: the worth, the limits (`gain_depth`, `gain_nodes`), the memory. Returns the analysis of those roots where the stretch is settled and its first step is not one after which the game ends without our win, else None. PLAN 79.89: whether the other side then has a goal of its own is not asked here (a line settled against every reply has read them all); the decision reads it for a step that is not such a line. The tree of replies is in `Analysis::read.stretches[0]`, the least gain over the replies in `Found::gain`.
    fn gain_read(&self, rs: Vec<Root>, w: i64, limits: Limits, mem: &mut WorkingMemory) -> Option<Analysis> {
        let (g, board, judge) = (self.g, self.board, self.judge);
        let places = g.place_names();
        let mut pics: Vec<(String, Place, Goal)> = vec![];
        for r in &rs { if let Why::TheirUnit { at, .. } = r.why { for e in &r.ends { pics.push((places[at as usize].clone(), at, e.clone())); } } }
        if pics.is_empty() { return None; }
        // PLAN 79.87: THE OTHER SIDE'S LEADER is a root too: a step of ours that bears on it forces the other side's reply (it has to answer for its leader), so the replies to it are few and every one is read; its picture is that a unit of ours bears on the place the leader stands on. Its steps are candidates of the first own move only (the leader moves, its place is stale after a reply).
        for at in self.units(&self.mine, self.foe, self.given.leader) { pics.push((places[at as usize].clone(), at, Goal::new(self.asker, bear_goal(g, self.asker, at, &places)).staking(Stake::Worth(w)))); }
        let pictures = |_s: &G::State| -> Vec<PictureAsk<G::State>> {
            pics.iter().map(|(name, place, goal)| {
                let idx = index_of(g, board, &self.mine, &goal.says);
                let (unmet, parts) = cs_rep::working::parts_count(&goal.says, &idx);
                let own = goal.clone();
                PictureAsk { name: name.clone(), place: *place, goal: goal.clone(), numbers: Numbers { unmet, parts, own_needed: None, maker: vec![] }, reader: Box::new(move |_x: &G::State| Reading::Goal { goal: own.clone(), maker: vec![], steps: vec![] }) }
            }).collect()
        };
        let gains = |x: &G::State| -> Vec<Goal> { match Seat::new(g, board, x, self.asker, self.given, self.p, judge) { Some(seat) => seat.gains_on_offer(w), None => vec![] } };
        let st = Stretching { key: "gain".into(), goal_kind: "gain".into(), target: None, technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: Some(&gains) };
        let lim = Limits { stretch_depth: limits.gain_depth, stretch_nodes: limits.gain_nodes, ..limits };
        let an = read_roots(g, board, &self.mine, self.asker, rs, judge, lim, mem, Some(&st));
        let Some(Some(Drop::Found(f))) = an.read.stretches.first() else { return None };
        let (from, to) = f.first;
        let m = g.find_step(&self.mine, from, to)?;
        let after = g.apply(&self.mine, &m);
        if ends_without_our_win(g, &after, self.asker).is_some() { return None; }
        Some(an)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.89: THE ANSWER COMES OUT OF THE KEY

/// A GOAL OF EITHER SIDE AS THE DECISION READS IT (SYSTEM_SPEC 11 "The answer comes out of the key", "What is known from having read a position is held in the working memory; ... a decision reads both sides"; ledger rows 92, 93): whose it is, what it is, its stake, what the reading said of it (`outlook`), the own moves it takes, the SINGLE moves of the one scale (`single_moves`), the key those make (stake times chance over moves, the chance `Chance::of` gives the outlook), the step of ours it is read for (ours: the first step it is served by; theirs: the step of ours after which it stands), and whether it was settled inside a line proven against every reply (`forced`).
#[derive(Debug, Clone)]
pub struct Held { pub side: Role, pub label: String, pub stake: Stake, pub outlook: Outlook, pub own_moves: u32, pub moves: u32, pub key: Key, pub step: Option<(Place, Place)>, pub forced: bool }

/// A step of ours chosen or next best: its keys as the answer's rule reads them (ours: the greatest key of a goal of ours it serves, None where it serves none that is an end or a gain; theirs: the greatest key of a goal of theirs still standing after it, None where none stands) and the goals of both sides that made them.
#[derive(Debug, Clone)]
pub struct Choice { pub step: (Place, Place), pub name: String, pub ours: Option<Key>, pub theirs: Option<Key>, pub serving: Vec<Held>, pub against: Vec<Held> }

/// WHAT THE DECISION GIVES TO WHOEVER DECIDES: every goal of ours read (with its key), the goals of theirs read after the steps looked at (with their keys), the answer and the next best step.
#[derive(Debug, Clone, Default)]
pub struct Decision { pub ours: Vec<Held>, pub theirs: Vec<Held>, pub answer: Option<Choice>, pub next: Option<Choice> }

/// What the decider's `choose` returns (plan 79.91, `shell::Decider`): the candidates in the order of `ours`, the index of the answer among them, whether it passed (no goal of theirs after it has a key above its own), and the whole `Decision` made of them.
#[derive(Debug, Clone)]
pub struct Chosen { pub order: Vec<usize>, pub answer: Option<usize>, pub passed: bool, pub decision: Decision }

fn blank_far() -> HowFar { HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 } }

/// The key of a goal, said once: stake times the chance the outlook gives over the single moves (`single_moves`). `unread_chance` says the key the goal would have had unread (the placeholder chance), which orders what the reading refuted among themselves.
fn held_of(side: Role, ours: bool, label: String, stake: Stake, outlook: Outlook, own_moves: u32, step: Option<(Place, Place)>, forced: bool) -> Held {
    let moves = single_moves(ours, own_moves, outlook == Outlook::Proven);
    let o = Open { what: Opening::Position, alts: 0, stake, outlook, made: 0, distance: moves, depth: 0, replies: 0, numbers: Numbers::default() };
    Held { side, label, stake, outlook, own_moves, moves, key: HOPEFUL_PRIORITY.key(&o, &blank_far()), step, forced }
}

/// The goal of the other side is kept in the memory's part for it (`entries::keep_held`), depending on the entries of the reading that set its chance, so that a move marking what that reading read marks it.
fn keep_held(mem: &mut WorkingMemory, h: &Held, depends: &[EntryId]) {
    let _ = keep_entry(mem, h.side, &h.label, h.stake, h.outlook, h.own_moves, h.moves, h.step, depends);
}

fn hope_of(h: &Held) -> Key {
    let o = Open { what: Opening::Position, alts: 0, stake: h.stake, outlook: Outlook::Unread, made: 0, distance: h.moves, depth: 0, replies: 0, numbers: Numbers::default() };
    HOPEFUL_PRIORITY.key(&o, &blank_far())
}

/// A step of ours with the goals it serves and the reading whose plan it is: what the decider reads (the ways of the searcher, merged by their first step).
#[derive(Debug, Clone)]
pub struct Candidate { pub step: (Place, Place), pub plan: Vec<(Place, Place)>, pub reading: usize, pub serves: EntryId, pub held: Vec<Held> }

impl Candidate {
    fn ours(&self) -> Option<Key> { self.held.iter().map(|h| h.key).max() }
    fn hope(&self) -> Option<Key> { self.held.iter().map(hope_of).max() }
    fn forced(&self) -> bool { self.held.iter().any(|h| h.forced && h.outlook == Outlook::Proven) }
}

fn add_cand(cands: &mut Vec<Candidate>, step: (Place, Place), plan: Vec<(Place, Place)>, reading: usize, serves: EntryId, held: Option<Held>) {
    match cands.iter_mut().find(|c| c.step == step) {
        Some(c) => { if let Some(h) = held { if c.held.iter().any(|x| x.label == h.label && x.outlook == h.outlook) { return; } if c.held.iter().all(|x| x.key < h.key) { c.plan = plan; c.reading = reading; c.serves = serves; } c.held.push(h); } }
        None => cands.push(Candidate { step, plan, reading, serves, held: held.into_iter().collect() }),
    }
}

/// THE GOALS OF THE OTHER SIDE STANDING AFTER OUR STEP, read at that position (SYSTEM_SPEC 11 "The answer comes out of the key", (e)): its end of our leader (the stretch for the end asked FROM ITS SIDE at `after`: proven where forced within `win_depth` of its own moves against every reply of ours, refuted where the reading found none) and its gain of a unit of ours (the exchange it wins at once, `replies::exchange_loss`, proven, one own move). Each is kept in the memory's part for the other side (`entries::keep_held`). The functions it uses are the ones the roots use. `asked`: whether stretches are asked at all (else its end is read by the tree only, unread beyond one own move).
#[allow(clippy::too_many_arguments)]
pub fn theirs_after<G: Game + Placed, J: Judge>(g: &G, board: &Static, after: &G::State, step: (Place, Place), asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, asked: bool) -> Vec<Held> {
    let _m = cs_base::meter::span(&crate::meter_points::THEIRS_AFTER);
    let foe = g.other(asker);
    let mut out: Vec<Held> = vec![];
    if g.outcome(after).is_some() { return out; }
    let loss = exchange_loss(g, judge, after, asker);
    if loss > 0 { out.push(held_of(foe, false, "their gain of a unit of ours by the exchange".into(), Stake::Worth(loss), Outlook::Proven, 1, Some(step), false)); }
    if asked {
        let leader = given.leader;
        let pictures = |x: &G::State| crate::drive::picture_asks(g, board, judge, foe, leader, x).1;
        let end_at = end_maker(g, board, foe, leader, p, judge);
        let st = Stretching { key: "theirs".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        let (rs, first) = read_end(g, board, after, foe, given, p, judge, limits, mem, Some(&st));
        if rs.iter().any(|r| r.ticked.is_none()) {
            let (outlook, own, ids) = match &first { Some(read) if read.won.is_some() => (Outlook::Proven, match read.shown.first().map(|s| &s.verdict) { Some(Verdict::Drop { own_moves, .. }) => *own_moves, _ => 1 }, read.root_ids.clone()), Some(read) => (Outlook::Refuted, 1, read.root_ids.clone()), None => (Outlook::Refuted, 1, vec![]) };
            let h = held_of(foe, false, "their end of our leader, read from their side".into(), Stake::Royal, outlook, own, Some(step), false);
            keep_held(mem, &h, &ids);
            out.push(h);
        }
    } else {
        let rs = win_roots(g, board, after, foe, given, p, judge);
        if rs.iter().any(|r| r.ticked.is_none()) {
            let an = read_roots(g, board, after, foe, rs, judge, limits, mem, None);
            let c = an.read.shown.iter().filter_map(|s| s.verdict.cost()).filter(|c| *c > 0).min();
            if let Some(c) = c {
                // no stretch was asked: the only reply read is none at all, so the moves allowed are their next own move: an end of theirs in one own move is proven (they play it), a longer one is beyond the moves allowed and refuted
                let h = held_of(foe, false, "their end of our leader, the tree only".into(), Stake::Royal, if c == 1 { Outlook::Proven } else { Outlook::Refuted }, c, Some(step), false);
                keep_held(mem, &h, &an.read.root_ids);
                out.push(h);
            }
        }
    }
    out
}

/// THE KEY A ROOT NOT YET MADE HAS (SYSTEM_SPEC 11 "The answer comes out of the key", (h); ledger row 92): its stake, the placeholder chance and ONE own move, on the one scale of single moves (`ours`: a goal of ours, one move; a goal of theirs, two); nothing else orders the making of the roots. So a danger to us that is not yet read is below an end of ours that is proven, and above every gain.
pub(crate) fn agenda_key(stake: Stake, ours: bool) -> Key {
    let o = Open { what: Opening::Position, alts: 0, stake, outlook: Outlook::Unread, made: 0, distance: single_moves(ours, 1, false), depth: 0, replies: 0, numbers: Numbers::default() };
    HOPEFUL_PRIORITY.key(&o, &blank_far())
}

/// PLAN 79.91: the proposal of a root not yet made, as the agenda of `decide` held it (its key `agenda_key`, the guess of nearness one own move on the one scale).
pub(crate) fn target_proposal<'p, S>(by: &'static str, aim: Making, stake: Stake, ours: bool) -> Proposal<'p, S> {
    Proposal::target(by, aim, stake, ours, agenda_key(stake, ours), Near { moves: single_moves(ours, 1, false), read: false })
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.91: THE DOORS OF A DECISION (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN"; ledger rows 96, 98, 92)

/// THE CONTEXT OF ONE DECISION: what `decide` is given and its seat. The proposer's makers, the searcher's reading of roots and the decider all hold the one `Cx` (nothing of it is copied).
pub struct Cx<'a, G: Game + Placed, J: Judge> {
    pub g: &'a G, pub board: &'a Static, pub state: &'a G::State, pub asker: Role, pub given: &'a Given, pub p: &'a Params, pub judge: &'a J, pub limits: Limits, pub seat: &'a Seat<'a, G, J>,
    /// whether the caller gave a stretch (else no stretch is asked and the other side's end is read by the tree only)
    pub asked: bool,
    /// the stretch for a gain is asked wherever the limits allow it: a step that only bears on a unit is read, not left to the placeholder
    pub gain_asked: bool,
}

impl<'a, G: Game + Placed, J: Judge> Cx<'a, G, J> {
    /// The position after our step, where the step is legal and the game does not end without our win.
    pub fn step_ok(&self, f: Place, t: Place) -> Option<G::State> {
        let m = self.g.find_step(&self.seat.mine, f, t)?;
        let after = self.g.apply(&self.seat.mine, &m);
        if ends_without_our_win(self.g, &after, self.asker).is_some() { None } else { Some(after) }
    }
}

/// THE PROPOSER OF TARGETS BY STAKE (no debt): both sides' targets from the stake down, each a root not yet made (`Making`: the roots that meet a danger to our leader, the units of theirs of a worth, the stretch for a gain forced in two own moves, the units of ours of a worth), waiting with the key of its stake (`agenda_key`); made by the one maker, the `Seat`, when its turn comes. The end of their leader is `drive::EndInstances`'s. Body: `Seat` above.
pub struct TargetsByStake<'a, G: Game + Placed, J: Judge> { pub cx: &'a Cx<'a, G, J> }

impl<'a, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for TargetsByStake<'a, G, J> {
    fn name(&self) -> &'static str { "targets_by_stake" }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, _at: &At<G, J>) -> Vec<Proposal<'p, G::State>> {
        let by = self.name();
        let mut out: Vec<Proposal<'p, G::State>> = vec![target_proposal(by, Making::Safety, Stake::Royal, false)];
        for w in worths_down(self.cx.given) {
            out.push(target_proposal(by, Making::TheirUnits(w), Stake::Worth(w), true));
            if self.cx.gain_asked { out.push(target_proposal(by, Making::Gain(w), Stake::Worth(w), true)); }
            out.push(target_proposal(by, Making::OwnUnits(w), Stake::Worth(w), false));
        }
        out.sort_by(|a, b| b.key.cmp(&a.key));
        out
    }
    fn make(&self, _at: &At<G, J>, mut p: Proposal<'p, G::State>) -> Proposal<'p, G::State> {
        let seat = self.cx.seat;
        p.roots = match p.aim { Making::Safety => seat.own_leader(), Making::TheirUnits(w) | Making::Gain(w) => seat.their_roots(w), Making::OwnUnits(w) => seat.own_units(w), _ => return p };
        p
    }
    fn below(&self, _at: &At<G, J>, _goal: &Proposal<'p, G::State>, _got: &TooFar) -> Vec<Proposal<'p, G::State>> { vec![] }
}

/// A way of the searcher, as `decide` reads it: the first step, the steps, the goal of ours it is read as (None: it gives a step only).
fn way_of(step: (Place, Place), plan: Vec<(Place, Place)>, serves: EntryId, held: Option<Held>) -> Way {
    Way { first: step, single_moves: held.as_ref().map(|h| h.moves).unwrap_or_else(|| single_moves(true, plan.len() as u32, false)), gives_up: 0, chance: held.as_ref().map(|h| h.outlook).unwrap_or(Outlook::Unread), plan, serves, held }
}

/// THE ARENA'S READING OF THE ROOTS A PROPOSAL MADE (the body of `ArenaSearcher::search` for a root not yet made): the roots are read in ONE analysis (the end with the stretch for the end asked, the units of a worth plain, the stretch for a gain) and each step of their plans is a way, with the goal of ours it is read as and the chance the reading sets (`Outlook`: proven where the gain is kept after every reply or the end is had with no answer, refuted where the reading found none, else unread). Called by `ArenaSearcher`.
pub struct RootsReading<'a, G: Game + Placed, J: Judge> { pub cx: &'a Cx<'a, G, J> }

impl<'a, G: Game + Placed, J: Judge> RootsReading<'a, G, J> {
    /// The answer to a made proposal. `stretch`: the caller's stretch, its pictures those the proposer gave (`SameButNearer`).
    pub fn read<'p>(&self, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, limits: &Limits, stretch: Option<&Stretching<G::State>>) -> Searched {
        let cx = self.cx;
        let (g, board, judge, asker, state) = (cx.g, cx.board, cx.judge, cx.asker, cx.state);
        let limits = *limits;
        let asked = stretch.is_some();
        match p.aim {
            Making::End => {
                let win = p.roots.clone();
                let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
                if ends.is_empty() { return Searched { found: Found::Options(vec![]), read: None }; }
                let read = read_end_made(g, board, state, asker, &ends, judge, limits, mem, stretch);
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
                        ways.push(way_of(step, vec![step], serves, Some(held_of(asker, true, label.clone(), Stake::Royal, Outlook::Proven, 1, Some(step), true))));
                    }
                }
                // the end forced in more own moves: the stretch settled against every reply
                let proven_step = if an.read.won.is_some() { an.read.plan.as_ref().and_then(|pl| pl.steps.first()).map(|s| ((s.from, s.to), s.serves)) } else { None };
                if let Some((step, serves)) = proven_step {
                    let own = match an.read.shown.first().map(|s| &s.verdict) { Some(Verdict::Drop { own_moves, .. }) => *own_moves, _ => 1 };
                    ways.push(way_of(step, vec![step], serves, Some(held_of(asker, true, an.roots.first().map(|r| r.label.clone()).unwrap_or_default(), Stake::Royal, Outlook::Proven, own, Some(step), true))));
                }
                // the other whole ways of the end: no reply was read against them (refuted where the stretch for the end was asked and found none forced, else unread)
                for (i, r) in an.roots.iter().enumerate() {
                    if r.ticked.is_some() { continue; }
                    for (e, sh) in an.shown(i).iter().enumerate() {
                        let Some(c) = sh.verdict.cost().filter(|c| *c > 0) else { continue };
                        let Some(&step) = sh.plan.first() else { continue };
                        if cx.step_ok(step.0, step.1).is_none() { continue; }
                        let serves = an.read.root_ids.get(an.first_end[i] + e).copied().unwrap_or(0);
                        ways.push(way_of(step, sh.plan.clone(), serves, Some(held_of(asker, true, r.label.clone(), Stake::Royal, if asked { Outlook::Refuted } else { Outlook::Unread }, c, Some(step), false))));
                    }
                }
                let found = Found::of_reading(&an.read, ways, &limits);
                Searched { found, read: Some(an.read) }
            }
            Making::Safety | Making::TheirUnits(_) | Making::OwnUnits(_) => {
                let an = read_roots(g, board, state, asker, p.roots.clone(), judge, limits, mem, None);
                let ways = plain_ways(g, judge, &an, asker, cx.gain_asked, &|f, t| cx.step_ok(f, t));
                let found = Found::of_reading(&an.read, ways, &limits);
                Searched { found, read: Some(an.read) }
            }
            Making::Gain(w) => {
                let far = |why: &str| Searched { found: Found::TooFar(TooFar { near: Near { moves: limits.gain_depth, read: true }, why: why.into() }), read: None };
                let Some(an) = cx.seat.gain_read(p.roots.clone(), w, limits, mem) else { return far("no gain is forced within the own moves of the gain stretch") };
                let Some(Some(Drop::Found(f))) = an.read.stretches.first() else { return far("the stretch for a gain settled nothing") };
                let gain = f.gain.unwrap_or(0);
                if gain <= 0 { return far("the stretch for a gain found no gain") }
                let (step, own) = (f.first, f.own_moves);
                let serves = an.read.root_ids.first().copied().unwrap_or(0);
                let (stake, words) = if gain == i64::MAX { (Stake::Royal, format!("the game ends in our win (found with the gain of worth {w})")) } else { (Stake::Worth(gain), format!("a gain of {gain} forced against every reply (worth {w})")) };
                let way = way_of(step, vec![step], serves, Some(held_of(asker, true, words, stake, Outlook::Proven, own, Some(step), true)));
                Searched { found: Found::Options(vec![way]), read: Some(an.read) }
            }
            Making::Whole => Searched { found: Found::Options(vec![]), read: None },
        }
    }
}

/// THE WAYS OF A PLAIN READING OF ROOTS (one arena): each step of a root's plan is a way; where the root is about a unit of theirs it is a goal of ours with the chance the reading sets (the taking: proven where the gain is kept after every reply, `replies::gain_kept`, refuted where it is not; a step that only bears on the unit: refuted where the stretch for gain was asked, else unread); where the root only meets a danger to us the way serves no goal of ours.
fn plain_ways<G: Game + Placed, J: Judge>(g: &G, judge: &J, an: &Analysis, asker: Role, gain_asked: bool, step_ok: &dyn Fn(Place, Place) -> Option<G::State>) -> Vec<Way> {
    let mut ways = vec![];
    for (i, r) in an.roots.iter().enumerate() {
        if r.ticked.is_some() { continue; }
        for (e, sh) in an.shown(i).iter().enumerate() {
            let Some(c) = sh.verdict.cost().filter(|c| *c > 0) else { continue };
            let Some(&step) = sh.plan.first() else { continue };
            let Some(after) = step_ok(step.0, step.1) else { continue };
            let serves = an.read.root_ids.get(an.first_end[i] + e).copied().unwrap_or(0);
            let held = match (&r.why, r.stake) {
                (Why::TheirUnit { at, .. }, Stake::Worth(w)) => {
                    let (outlook, own) = if step.1 == *at { (if gain_kept(g, judge, &after, asker, *at, w) { Outlook::Proven } else { Outlook::Refuted }, 1) } else { (if gain_asked { Outlook::Refuted } else { Outlook::Unread }, c) };
                    Some(held_of(asker, true, r.label.clone(), r.stake, outlook, own, Some(step), false))
                }
                _ => None,
            };
            ways.push(way_of(step, sh.plan.clone(), serves, held));
        }
    }
    ways
}

/// THE DECIDER BY THE KEY (SYSTEM_SPEC 11 "The answer comes out of the key"; ledger row 92): holds exactly what `decide` did before plan 79.91: `choose` (`choose_by_key`) and the stop of its loop (`enough`: no proposal left with a key not below the greatest key of ours). Nothing about its behaviour changed.
pub struct ByKey<'a, G: Game + Placed, J: Judge> { pub cx: &'a Cx<'a, G, J> }

impl<'a, G: Game + Placed, J: Judge> Decider<G, J> for ByKey<'a, G, J> {
    fn name(&self) -> &'static str { "by_key" }
    fn choose(&self, _at: &At<G, J>, mem: &mut WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> Chosen {
        let cx = self.cx;
        let (order, answer, passed) = choose_by_key(cx, mem, cands, theirs);
        let places = cx.g.place_names();
        let choice = |ci: usize, theirs: &Vec<Option<Vec<Held>>>| -> Choice { let c = &cands[ci]; let against = theirs.get(ci).cloned().flatten().unwrap_or_default(); Choice { step: c.step, name: format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]), ours: c.ours(), theirs: against.iter().map(|h| h.key).max().filter(|k| k.chance > 0.0), serving: c.held.clone(), against } };
        let next_ci = answer.and_then(|a| order.iter().copied().find(|&x| x != a));
        let decision = Decision { ours: cands.iter().flat_map(|c| c.held.iter().cloned()).collect(), theirs: theirs.iter().flatten().flatten().cloned().collect(), answer: answer.map(|a| choice(a, theirs)), next: next_ci.map(|x| choice(x, theirs)) };
        Chosen { order, answer, passed, decision }
    }
    /// A proposal not below the greatest key of ours is still read: two goals of one key differ in what they give when had (a gain beside a gain), a key below cannot better it.
    fn enough(&self, best: Option<Key>, unread: Option<Key>, _spent: &Spent) -> bool {
        let can_better = match (unread, best) { (None, _) => false, (Some(_), None) => true, (Some(t), Some(o)) => t >= o };
        !can_better
    }
}

/// THE ANSWER'S RULE, said once (SYSTEM_SPEC 11 "The answer comes out of the key", (g)): the candidates in the order of `ours` (the greatest key of a goal of ours a step serves, then the key it would have had unread, then the order they were made in); for each in that order the goals of the other side standing after it (`theirs_after`, read once and kept in `theirs`; none for a step that begins a line proven against every reply); the first whose `theirs` is not above its `ours` answers. Where none does, the answer is the step of least `theirs`, and among equals the earlier in that order. Returns the order, the answer and whether it passed.
fn choose_by_key<G: Game + Placed, J: Judge>(cx: &Cx<G, J>, mem: &mut WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> (Vec<usize>, Option<usize>, bool) {
    while theirs.len() < cands.len() { theirs.push(None); }
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&a, &b| cands[b].ours().cmp(&cands[a].ours()).then(cands[b].hope().cmp(&cands[a].hope())).then(a.cmp(&b)));
    let tmax = |th: &Option<Vec<Held>>| -> Option<Key> { th.as_ref().and_then(|v| v.iter().map(|h| h.key).max()).filter(|k| k.chance > 0.0) };
    let mut looked: Vec<usize> = vec![];
    for &ci in &order {
        if theirs[ci].is_none() {
            let th = if cands[ci].forced() { vec![] } else {
                match cx.step_ok(cands[ci].step.0, cands[ci].step.1) {
                    Some(after) => theirs_after(cx.g, cx.board, &after, cands[ci].step, cx.asker, cx.given, cx.p, cx.judge, cx.limits, mem, cx.asked),
                    None => vec![],
                }
            };
            theirs[ci] = Some(th);
        }
        looked.push(ci);
        let ok = match (tmax(&theirs[ci]), cands[ci].ours()) { (None, _) => true, (Some(t), Some(o)) => t <= o, (Some(_), None) => false };
        if ok { return (order, Some(ci), true); }
    }
    let least = looked.iter().copied().min_by(|&a, &b| tmax(&theirs[a]).cmp(&tmax(&theirs[b])).then(order.iter().position(|&x| x == a).cmp(&order.iter().position(|&x| x == b))));
    (order, least, false)
}

/// THE THREE DOORS OF A DECISION, standing in for what `decide` is made of: the proposer, the searcher, the decider. `decide` gives the standard three; a test or a replacement changes one and leaves the rest (`decide_through`).
pub struct Doors<'d, 'p: 'd, G: Game + Placed, J: Judge> {
    pub proposer: Box<dyn Proposer<'p, G, J> + 'd>,
    pub searcher: Box<dyn Searcher<'p, G, J> + 'd>,
    pub decider: Box<dyn Decider<G, J> + 'd>,
}

/// THE DECISION (SYSTEM_SPEC 11 "The answer comes out of the key"; "What is known from having read a position ... a decision reads both sides"; ledger rows 92, 93; plan 79.89; PLAN 79.91: through the doors of the shell, behaviour unchanged). Nothing here says that the end of the game comes first, that a gain kept comes before a threat, or that a danger is met: each is a comparison of keys, stake times chance over the single moves, the chance what the reading set (`Outlook`).
///   THE ROOTS are proposals (`shell::Proposer::top`: `TargetsByStake`, `drive::EndInstances`, `drive::SameButNearer`), made when their turn comes, in the order of their key (`agenda_key`: the stake, the placeholder chance, one own move): the end of their leader and the roots that meet a danger to our leader (royal), then each given worth from the greatest, the roots of its units and the stretch for a gain forced in two own moves (`Making`). Nothing but the key orders the making.
///   THE GOALS OF OURS that are ends or gains are read when made (`ArenaSearcher`, through `RootsReading`): the end of their leader (the stretch for the end: proven where forced, and proven in one own move where the other side has no answer after the step, `replies::end_had`), each unit of theirs (the plain reading of its root: the taking is proven where the gain is kept after every reply, refuted where it is not; a step that only bears on the unit is refuted where the stretch for gain was asked and found no forced gain, else unread) and the stretch for a gain forced in two own moves (`Seat::gain_read`: proven). The roots that only meet a danger to us (our leader's safety, a unit of ours borne on) give steps and no key of ours.
///   EACH STEP of those readings has `ours`: the greatest key of a goal of ours it serves. THE ANSWER (`ByKey::choose`) is the step of greatest `ours` unless the goals of the other side standing after it have a key above it; then the step with the least `theirs`, and among equals the greatest `ours`. A step that begins a line proven against every reply has no `theirs` (every reply was read).
///   THE STOP (`ByKey::enough`), in the key's terms: the reading goes on while a proposal not yet made has a key not below the greatest `ours` (strictly above was the plan's word: it left five of the units won unanswered, see the BUILT note), and while the answer is a step with a goal of theirs above it and proposals are left to make; then it ends. `theirs` is read for a step only in the order of `ours`, and for no step below the first that passes.
///   Returns the analysis (roots and reading) that holds the answer's plan, with the whole `Decision` in it. `stretch`: the stretch search of the driver (its `end_at` asks the end; where it is None no stretch is asked).
#[allow(clippy::too_many_arguments)]
pub fn decide<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    decide_through(g, board, state, asker, given, p, judge, limits, mem, stretch, Gathering::Off, &|d| d)
}

/// `decide` through doors a caller may change (PLAN 79.91, the three door tests): `change` is given the standard proposer, searcher and decider and gives back the three to use. `gather`: the switch of the gatherer (`Gathering::Off` writes nothing).
#[allow(clippy::too_many_arguments)]
pub fn decide_through<'p, G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<'p, G::State>>, gather: Gathering<'_>, change: &dyn for<'d> Fn(Doors<'d, 'p, G, J>) -> Doors<'d, 'p, G, J>) -> Analysis {
    let _m = cs_base::meter::span(&crate::meter_points::DECIDE);
    mem.set_us(asker);
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return read_roots(g, board, state, asker, vec![], judge, limits, mem, None) };
    let cx = Cx { g, board, state, asker, given, p, judge, limits, seat: &seat, asked: stretch.is_some(), gain_asked: limits.gain_depth > 0 };
    let pictures = stretch.map(|s| s.pictures);
    let standard = Doors::<G, J> {
        proposer: Box::new(Proposers::new(vec![Box::new(TargetsByStake { cx: &cx }), Box::new(EndInstances::roots(&cx)), Box::new(SameButNearer::new(pictures))])),
        searcher: Box::new(ArenaSearcher { stretch, roots: Some(RootsReading { cx: &cx }), gather }),
        decider: Box::new(ByKey { cx: &cx }),
    };
    let Doors { proposer, mut searcher, decider } = change(standard);
    let at = At { g, board, judge, state, side: asker, left: limits.k };
    let mut readings: Vec<Analysis> = vec![];
    let mut cands: Vec<Candidate> = vec![];
    let mut theirs: Vec<Option<Vec<Held>>> = vec![];
    let mut spent = Spent::default();
    // the proposals not yet made, each with the key of its stake, the placeholder chance and one own move; made in the order of that key (equal keys in the order listed)
    let mut agenda: std::collections::VecDeque<Proposal<'p, G::State>> = { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP); proposer.top(&at).into() };
    let chosen = loop {
        // no proposal left to make has a key above the greatest key of ours: the steps are asked what stands against them
        let best = cands.iter().filter_map(|c| c.ours()).max();
        let top = agenda.front().and_then(|x| x.key);
        let enough = { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_ENOUGH); decider.enough(best, top, &spent) };
        if enough {
            let c = { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_CHOOSE); decider.choose(&at, mem, &cands, &mut theirs) };
            if c.passed || agenda.is_empty() { break c; }
        }
        let Some(proposal) = agenda.pop_front() else { break { let _m = cs_base::meter::span(&crate::meter_points::DECIDER_CHOOSE); decider.choose(&at, mem, &cands, &mut theirs) } };
        let proposal = { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP); proposer.make(&at, proposal) };
        // the nearer sub-goals are asked by the searcher where its reading needs them (what did not fit (a), shell.rs): the proposer's `below` at a position
        let below = |x: &G::State| -> Vec<Proposal<'p, G::State>> { let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_BELOW); proposer.below(&at.at(x), &proposal, &TooFar { near: Near { moves: limits.k, read: false }, why: "asked with the goal: the arena reads the stretch in the same heap".into() }) };
        let searched = { let _m = cs_base::meter::span(&crate::meter_points::SEARCHER_SEARCH); searcher.search(&at, mem, &proposal, &below, &limits) };
        spent.searched += 1;
        if let Some(read) = searched.read {
            let ri = readings.len();
            if let Found::Options(ways) = &searched.found { for w in ways { add_cand(&mut cands, w.first, w.plan.clone(), ri, w.serves, w.held.clone()); } }
            readings.push(roots_analysis(proposal.roots.clone(), read));
        }
    };
    let Chosen { answer, decision, .. } = chosen;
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

/// Whether a shown goal has a verdict that says a plan.
pub fn end_said(t: &Shown) -> bool { t.verdict.said() }

#[allow(dead_code)]
fn _formula_used(_: &Formula) {}
