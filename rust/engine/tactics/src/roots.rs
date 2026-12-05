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
use crate::subgoal::replies::{exchange_loss, gain_kept};
use crate::subgoal::{analyse as analyse_goals, index_of, Analysis as Read, Drop, Goal, Limits, Numbers, PictureAsk, Plan, Read as Reading, Shown, Step, Stake, Stretching, HOPEFUL_PRIORITY};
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
fn holds_now<G: Game + Placed>(g: &G, board: &Static, s: &G::State, goal: &Goal) -> bool { let idx = index_of(g, board, s, &goal.says); parse(g, &goal.says).parts.iter().all(|p| p.holds_in(g, &idx)) }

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
    Some((end_of(g, asker, leader, e).staking(Stake::Win), format!("nearest imagined end: {} at {}, price {} own moves, {} lacks", kinds[leader as usize], e.at_name, e.price, e.lack_count)))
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
        let mut r = Root { why: Why::TheirLeader, label: format!("their {} on {}: our end", kinds[given.leader as usize], places[at as usize]), stake: Stake::Win, ticked: None, ends: vec![], notes: vec![], threat: None };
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

    /// PLAN 79.84: whether the other side has the end of our leader in ONE own move at `after` (the position our step leaves, the other side to move): the same root, made at that position (`leader_root`), says it has.
    pub fn threatened_after(&self, after: &G::State) -> bool {
        self.units(after, self.asker, self.given.leader).into_iter().any(|at| self.leader_root(after, at).threat == Some(1))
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
        for w in worth_stages(self.given).into_iter().filter(|w| *w >= least) { for (r, on) in self.their_units(w) { if on { out.extend(r.ends); } } }
        out
    }
}

/// The distinct given worths, the greatest first: the stages below the leader's, one stake each.
pub fn worth_stages(given: &Given) -> Vec<i64> {
    let mut v: Vec<i64> = given.worths.iter().map(|w| w.1).collect();
    v.sort_by_key(|w| std::cmp::Reverse(*w));
    v.dedup();
    v
}

/// THE ROOTS (see the head): every stake in order, made by the one `Seat`.
pub fn roots<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J) -> Vec<Root> {
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return vec![] };
    let mut out = seat.own_leader();
    out.extend(win_roots(g, board, state, asker, given, p, judge));
    for w in worth_stages(given) { out.extend(seat.worth(w)); }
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

/// PLAN 79.83: THE FIRST STAGE, the roots of the stake `Win` made and ONE analysis of their ends with the stretch for the end asked (`Limits::win_depth` own moves, `win_nodes` positions): the floor of the stretch is the end had in one own move with no answer (`replies::end_had`, the question `won_at_once` asks), the candidates of our step are the steps toward every picture of the end (`stretch`'s pictures), every legal reply is read. Returns the roots and the analysis (None where no root has an end to ask); `Read::won` says the end of the game for us is had (in one own move, or forced in up to `win_depth`), and then the plan's first step is the answer and `stretches[0]` holds the strategy tree (each reply and the end after it). `stretch`: the stretch search of the driver, as `analyse_staged` gets it.
#[allow(clippy::too_many_arguments)]
pub fn win_stage<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> (Vec<Root>, Option<Read>) {
    let win = win_roots(g, board, state, asker, given, p, judge);
    let ends: Vec<Goal> = win.iter().flat_map(|r| r.ends.iter().cloned()).collect();
    if ends.is_empty() { return (win, None); }
    let first = Limits { stretch_depth: limits.win_depth, stretch_nodes: limits.win_nodes, ..limits };
    let read = analyse_goals(g, board, state, asker, &ends, &HOPEFUL_PRIORITY, judge, first, mem, stretch);
    (win, Some(read))
}

/// The analysis of the roots of the end alone, where the end of the game for us is had.
fn won_analysis(win: Vec<Root>, read: Read) -> Analysis {
    let mut first_end = vec![];
    let mut at = 0;
    for r in &win { first_end.push(at); at += r.ends.len(); }
    Analysis { roots: win, read, first_end }
}

/// The analysis of the ends of one stage's roots (all their ends the roots of ONE analysis; the memory `mem` is carried).
#[allow(clippy::too_many_arguments)]
fn read_stage<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, rs: Vec<Root>, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    let mut all: Vec<Goal> = vec![];
    let mut first_end = vec![];
    for r in &rs { first_end.push(all.len()); all.extend(r.ends.iter().cloned()); }
    let read = analyse_goals(g, board, state, asker, &all, &HOPEFUL_PRIORITY, judge, limits, mem, stretch);
    Analysis { roots: rs, read, first_end }
}

impl<'a, G: Game + Placed, J: Judge> Seat<'a, G, J> {
    /// PLAN 79.84, THE STOP OF A STAGE, SAID ONCE: the first root of the stage, in the order of the stake, with an end that has a plan whose first step is an answer; None where the stage leaves the answer open. A step is an answer when (1) the rules do not end the game without our win after it, (2) where it takes the unit its root is about, the gain is KEPT (`replies::gain_kept`: no reply of the other side wins back as much), and (3) where `urgent` (the other side has the end of our leader in one own move, or the rules give it no move to read), the other side has not that end after it either (`threatened_after`). Returns (root, end, the plan, whether it is a threat).
    fn answer_of(&self, an: &Analysis, urgent: bool, threats: bool) -> Option<(usize, usize, Vec<(Place, Place)>, bool, i64)> {
        let mut best: Option<(usize, usize, Vec<(Place, Place)>, bool, i64)> = None;
        for (i, r) in an.roots.iter().enumerate() {
            if r.ticked.is_some() { continue; }
            let mut cands: Vec<(u32, usize)> = an.shown(i).iter().enumerate().filter(|(_, t)| !t.plan.is_empty()).filter_map(|(e, t)| t.verdict.cost().filter(|c| *c > 0).map(|c| (c, e))).collect();
            cands.sort();
            for (_, e) in cands {
                let plan = &an.shown(i)[e].plan;
                let (f, t) = plan[0];
                let Some(m) = self.g.find_step(&self.mine, f, t) else { continue };
                let after = self.g.apply(&self.mine, &m);
                if ends_without_our_win(self.g, &after, self.asker).is_some() { continue; }
                // PLAN 79.86: a step for a unit of ours that the other side bears on NOW (the exchange lost) is a floor only where what our units lose by the exchange after it (`replies::exchange_loss`) is not more than the step took: saving the unit by a step that gives more up than it takes is not a floor
                if matches!(r.why, Why::OwnUnit { .. }) && r.threat == Some(0) {
                    let kinds = self.g.kind_names();
                    let took = self.g.move_info(&self.mine, &m).1.map(|k| self.judge.worth(&kinds[k as usize])).unwrap_or(0);
                    if exchange_loss(self.g, self.judge, &after, self.asker) > took { continue; }
                }
                let mut is_threat = matches!(r.why, Why::OwnUnit { .. }) && r.threat.is_some_and(|c| c >= 1);
                if is_threat && !threats { continue; }
                if let (Why::TheirUnit { at, .. }, Stake::Worth(w)) = (&r.why, r.stake) {
                    // a step that does not take the unit is a THREAT, not a gain: nothing says yet that the other side has no reply that saves it (that is the stretch's floor, owed); it is an answer only as the last resort (`threats`)
                    if t != *at && !threats { continue; }
                    is_threat = t != *at;
                    if t == *at && !gain_kept(self.g, self.judge, &after, self.asker, *at, w) { continue; }
                }
                if urgent && self.threatened_after(&after) { continue; }
                // PLAN 79.87: the floor's NET GAIN: what the step took less what the other side wins by the exchange at any unit of ours after it (`replies::exchange_loss`, the one function). Where a last resort is asked (`threats`) or the floor is a threat the first found answers as it did; else the stage's answer is the floor of the GREATEST net gain, the earlier root (ours before theirs) at a tie: the first floor found is not taken because it was found first.
                let took = self.g.move_info(&self.mine, &m).1.map(|k| self.judge.worth(&self.g.kind_names()[k as usize])).unwrap_or(0);
                let net = took - exchange_loss(self.g, self.judge, &after, self.asker);
                if threats || is_threat { return Some((i, e, plan.clone(), is_threat, net)); }
                if best.as_ref().is_none_or(|b| net > b.4) { best = Some((i, e, plan.clone(), is_threat, net)); }
                break;
            }
        }
        best
    }
}

impl<'a, G: Game + Placed, J: Judge> Seat<'a, G, J> {
    /// PLAN 79.86, THE STRETCH FOR A ROOT OF GAIN, asked of a worth stage `w` that has no floor in one own move (SYSTEM_SPEC 11 "The roots are made and read stage by stage from the stake down", "The end of the game for us, forced within the limit", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 68). The roots of THEIR units of the worth (`their_roots`) are the roots of ONE analysis; each one's end is the picture of the stretch (the root's own goal, no end is imagined: it is not a maker of pictures of a new kind), so the candidates of our first step are the first steps of the ways of those roots, from the memory, and no other; every legal reply is read by the stretch (`subgoal::stretch`, the one stretch search, the one heap, the mirror); the floor of a position after a reply is a taking by us that keeps its gain (`replies::gain_taken`) where the units stand THEN: the gains on offer there are the roots' own maker at that position (`gains_on_offer`), so a step that bears on two is found because whichever the other side saves the other is taken, and nothing here says two. Takes: the worth, whether the danger to our leader is urgent, the limits (`gain_depth`, `gain_nodes`), the memory. Returns the analysis of those roots where the stretch is settled and its first step passes the stage's own tests (the game does not end without our win after it; where urgent the other side has not its end of our leader in one own move after it), else None. The tree of replies is in `Analysis::read.stretches[0]`, the least gain over the replies in `Found::gain`.
    fn gain_stage(&self, w: i64, urgent: bool, limits: Limits, mem: &mut WorkingMemory) -> Option<Analysis> {
        let (g, board, judge) = (self.g, self.board, self.judge);
        let rs = self.their_roots(w);
        let places = g.place_names();
        let mut pics: Vec<(String, Place, Goal)> = vec![];
        for r in &rs { if let Why::TheirUnit { at, .. } = r.why { for e in &r.ends { pics.push((places[at as usize].clone(), at, e.clone())); } } }
        if pics.is_empty() { return None; }
        // PLAN 79.87: THE OTHER SIDE'S LEADER is a root too (the stake `Win`, the root of `win_roots`): a step of ours that bears on it forces the other side's reply (it has to answer for its leader), so the replies to it are few and every one is read; its picture is that a unit of ours bears on the place the leader stands on. Its steps are candidates of the first own move only (the leader moves, its place is stale after a reply).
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
        let an = read_stage(g, board, &self.mine, self.asker, rs, judge, lim, mem, Some(&st));
        let Some(Some(Drop::Found(f))) = an.read.stretches.first() else { return None };
        let (from, to) = f.first;
        let m = g.find_step(&self.mine, from, to)?;
        let after = g.apply(&self.mine, &m);
        if ends_without_our_win(g, &after, self.asker).is_some() { return None; }
        if urgent && self.threatened_after(&after) { return None; }
        Some(an)
    }
}

/// PLAN 79.82, 79.84: THE ROOTS AND THEIR ANALYSIS, STAGE BY STAGE FROM THE STAKE DOWN (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", the roots from the stake down; ledger rows 73, 71, 79, 90). The roots of ONE stake are made and read at a time, and a later stage is made only where the earlier ones leave the answer open:
///   (1) the end of the game for us (`win_stage`): had in one or forced within `win_depth` own moves: it is the answer and nothing else is made.
///   (2) the stake `Royal`: our leader's safety, read with no stretch (the pictures the driver gives are the other leader's ends: they say nothing of our safety; the stretch is asked of the roots of the end in stage (1) only). Its answer does not stop the reading where the danger is not urgent: a danger that needs an answer (`urgent`: the other side has its end of our leader in one own move, or the rules give it no move) is not skipped by a gain below it, but the gain must meet it (the stop of (3)); where the other side's end needs more than one own move the stage leaves the answer open and its plan is kept as the last resort.
///   (3) each given worth, the greatest first, our units before theirs (`Seat::worth`, no stretch: the pictures of the driver are the other leader's): the stage answers where `answer_of` finds a root with a plan whose first step the floor of its stake holds. A stage that does not answer leaves the next stage to be made. THE STOP PER STAGE, in words: a stage answers only with a step that is a floor of its stake: the taking of a unit whose gain is kept after every reply, a step for a unit of ours that the other side bears on NOW with the exchange lost (it holds now), and, where the danger to our leader is urgent, a step after which the other side has not its end in one. A step that only bears on a unit of theirs (a threat: it may step away) or that only guards a unit of ours that nothing bears on yet (the other side needs a move first) is NOT a floor: the first such step is kept as the last resort while the stages below are made for a floor; the answer of the stage `Royal` is the last of all.
///   Where no stage answers the answer of (2) stands (its plan or its hold). `stretch`: the stretch search of the driver, asked of the roots of the end in stage (1) only. The returned `Analysis` is that of the stage that answered.
#[allow(clippy::too_many_arguments)]
pub fn analyse_staged<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, asker: Role, given: &Given, p: &Params, judge: &J, limits: Limits, mem: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    let (win, first) = win_stage(g, board, state, asker, given, p, judge, limits, mem, stretch);
    // the roots of the end are read ONCE, in the first stage: a plan they have that does not force the end is kept as the last resort, not read again with the stakes below
    let end_plan: Option<Analysis> = match first { Some(read) => { if read.won.is_some() { return won_analysis(win, read); } if read.plan.is_some() { Some(won_analysis(win, read)) } else { None } } None => None };
    let Some(seat) = Seat::new(g, board, state, asker, given, p, judge) else { return end_plan.unwrap_or_else(|| read_stage(g, board, state, asker, vec![], judge, limits, mem, None)) };
    let royal = read_stage(g, board, state, asker, seat.own_leader(), judge, limits, mem, None);
    let urgent = seat.theirs.is_none() || royal.roots.iter().any(|r| r.threat == Some(1));
    // the first threat that answers a stage (the last resort: a step toward a gain that nothing yet holds), kept while the stages below are read for a floor that holds
    let mut threat: Option<Analysis> = None;
    for w in worth_stages(given) {
        let rs = seat.worth(w);
        let mut an = read_stage(g, board, state, asker, rs, judge, limits, mem, None);
        let mut found = seat.answer_of(&an, urgent, false);
        // PLAN 79.86: where the stage has no floor in one own move, the stretch for its roots of gain is asked (where the caller asks stretches at all): it ranks below a floor of the stage and above a threat and every lower stage.
        // PLAN 79.87: it is asked where the stage HAS a floor too, and the GREATER least gain answers (a save of a unit of ours gains nothing; a floor's net gain is what it took less what the exchange then wins at our units, `replies::exchange_loss`; a tie is the floor, which is read in one own move): the first floor found is not taken because it was found first.
        if stretch.is_some() && limits.gain_depth > 0 {
            if let Some(gan) = seat.gain_stage(w, urgent, limits, mem) {
                let line = match gan.read.stretches.first() { Some(Some(Drop::Found(f))) => f.gain.unwrap_or(0), _ => 0 };
                if found.as_ref().map_or(true, |f| line > f.4) { return gan; }
            }
        }
        if found.is_none() && threat.is_none() { found = seat.answer_of(&an, urgent, true); }
        if let Some((i, e, plan, is_threat, _)) = found {
            let serves = an.read.root_ids.get(an.first_end[i] + e).copied().unwrap_or(0);
            an.read.plan = Some(Plan { steps: plan.iter().map(|&(from, to)| Step { from, to, serves }).collect() });
            an.read.plans = vec![plan];
            if !is_threat { return an; }
            threat = Some(an);
        }
    }
    threat.unwrap_or_else(|| if royal.read.plan.is_none() { end_plan.unwrap_or(royal) } else { royal })
}

/// Whether a shown goal has a verdict that says a plan.
pub fn end_said(t: &Shown) -> bool { t.verdict.said() }

#[allow(dead_code)]
fn _formula_used(_: &Formula) {}
