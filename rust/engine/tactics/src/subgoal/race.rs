//! PLAN 79.115 STAGE 1, THE RACE AS A RECORD (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ..." with its correction; ledger row 114; piece: tactical reasoner, layer 4). MEASURE ONLY: nothing decides by it, no kind of any door reads it, `main` is unchanged.
//! WHAT IT SAYS. For a first step of ours (the other side to move after it): `a`, THE FREE DISTANCE of our goal (the least number of OUR OWN moves after which the goal holds, the other side passing between them: `Game::pass`; Thomsen's starting quantity, "lambda search", ICGA 23(4), 2000, the order of a threat is this count); `b`, the least free distance over the other side's goals there (the same call with the side changed: one reasoning for a side); and who is FIRST. They move first after our step, so they are first where `b <= a`, we where `a < b`.
//!   IT IS A LEAST, NOT A PROOF. It is the least count with the other side passing; its real replies can only make the way longer (the plan's statement). It is NOT the lambda value (whether the goal is forced with threats of an order): that is stage 2. Every record carries this in its own text (`Race::words`).
//!   THE SOUND COMPARISON. A distance not found inside the limit `k` is said `NotFound(k)`: the free distance is more than `k`, nothing else. So a distance is an interval: `Found(n)` is `[n, n]`, `NotFound(k)` is `[k+1, infinity)`. THEIRS is first, certain, where the least FOUND distance of theirs is at most the lower end of ours (`b_hi <= a_lo`); OURS is first, certain, where our upper end is below the lower end of the least of theirs (`a_hi < b_lo`, which holds where they have no goal at all and ours is found); otherwise `First::Unknown`. Nothing is said where the intervals overlap.
//! INTERFACE (written before the body).
//!   (i) THE GAME-FREE CORE (no game, no position, no row).
//!       `trait Reach { fn within(&mut self, k: u32) -> Result<bool, String> }`: "is there a way of AT MOST k own moves, the other side passing between them, after which the goal holds?" (`Err`: the question cannot be said, with why). THIS IS ARRIVAL'S QUESTION AND ITS ONE ALGORITHM (`arrival::arrive_rows`: the walk over own moves with `Game::pass` between them); the core does not repeat that walk, so a graph made for a test implements `Reach` with its own few lines, and a position implements it by a call into arrival (below).
//!       `free_distance(&mut impl Reach, limit) -> Result<FreeDistance, String>`: asks `within(0)`, `within(1)`, ... up to `limit`; the first yes is `Found(k)`, no yes is `NotFound(limit)`. (Asked one by one on purpose: arrival keeps for one landing the cheapest way, not the shortest, so the least is read from the smallest k that has any way.)
//!       `enum FreeDistance { Found(u32), NotFound(u32) }`, `enum First { Ours, Theirs, Unknown }`, `race(a: FreeDistance, bs: &[FreeDistance]) -> Race { ours, theirs: Option<FreeDistance>, first }` (`theirs`: the least FOUND of `bs`, else `NotFound` of the smallest limit; None where `bs` is empty). Called by the adapter below and by the tests.
//!   (ii) THE ADAPTER FOR A REAL POSITION (through what exists; no second searcher, no second proposer).
//!       `free_distance_of_goal(g, board, state, side, goal, limit, judge) -> Result<FreeDistance, String>`: the goal's formula read as rows (one row, a conjunction of rows, or a choice of those: the least over the choices; any other formula is `Err`, said) and `arrival::arrive_rows` for `side` through `Reach`.
//!       `goals_of_side(assembly, g, board, state, side, given, p, judge, worth, limits) -> Vec<OfSide>`: the goals the proposers of the assembly make for `side` at `state`: `Proposer::top` of the seat of `side` there, the proposals that are `ours` there (the side's own targets), `Proposer::make`, their goals. The other side is the same call with the side changed. No stretch is given, so no stretch is asked.
//!       `races_of_steps(assembly, g, board, state, side, given, p, judge, worth, limits, steps, stretch) -> Vec<StepRace>`: for each step given (the steps the decision of `main` considers, taken by the caller from its record): OUR goals are those of the proposals whose first steps include the step (`first_steps::first_steps_through_assembly`, which gives the goals with the steps), kept where the step BRINGS THE GOAL ONE OWN MOVE NEARER (its free distance at the position now, our move, is `n >= 1` and after the step it is `n - 1`: the goal the step serves, found by the same count and not by a rule); THEIRS are `goals_of_side` for the other side at the position after the step, their free distances with them to move. `limits.k` is the limit of own moves of every count here (the caller's: no number of this file's own).
//!   CALLED BY the example `decision/examples/race_print.rs` and the test `decision/tests/race_79_115.rs`; by nothing that decides.
use crate::arrival::{arrive_rows, play_way, Roll, Said};
use crate::assembly::Assembly;
use crate::ledger::Judge;
use crate::limits::Limits;
use crate::roots::{Cx, Doors, Given, Params, Seat};
use crate::subgoal::first_steps::{first_steps_through_assembly, FirstStepsBudget};
use crate::subgoal::shell::{At, Gathering, Making, Proposal, Worth};
use crate::subgoal::{formula_words, Goal, Stretching};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;

// ------------------------------------------------------------------------------------------------------------------------------ the game-free core

/// The free distance of a goal: the least own moves after which it holds with the other side passing, or not found within the limit (then it is MORE than the limit, nothing else is said).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreeDistance { Found(u32), NotFound(u32) }

impl FreeDistance {
    /// The least the distance can be: `n` where found, `k + 1` where not found within `k`.
    pub fn lower(self) -> u32 { match self { FreeDistance::Found(n) => n, FreeDistance::NotFound(k) => k + 1 } }
    /// The most it can be: `Some(n)` where found, None where it is only known to be more than the limit.
    pub fn upper(self) -> Option<u32> { match self { FreeDistance::Found(n) => Some(n), FreeDistance::NotFound(_) => None } }
    /// In words, with the unit.
    pub fn words(self) -> String { match self { FreeDistance::Found(n) => format!("{n} own moves"), FreeDistance::NotFound(k) => format!("not found within {k} own moves") } }
}

/// ARRIVAL'S QUESTION for one goal: is there a way of at most `k` own moves, the other side passing between them, after which the goal holds? `Err`: it cannot be said, with why.
pub trait Reach { fn within(&mut self, k: u32) -> Result<bool, String>; }

/// THE COUNT: the smallest `k <= limit` for which `within(k)` is yes, `Found(k)`; else `NotFound(limit)`.
pub fn free_distance<R: Reach>(r: &mut R, limit: u32) -> Result<FreeDistance, String> {
    for k in 0..=limit { if r.within(k)? { return Ok(FreeDistance::Found(k)); } }
    Ok(FreeDistance::NotFound(limit))
}

/// A choice of goals (one holds): reaches within `k` where any of them does.
pub struct AnyOf<R: Reach>(pub Vec<R>);
impl<R: Reach> Reach for AnyOf<R> {
    fn within(&mut self, k: u32) -> Result<bool, String> {
        let mut any = false;
        for r in self.0.iter_mut() { if r.within(k)? { any = true; } }
        Ok(any)
    }
}

/// Who is first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum First { Ours, Theirs, Unknown }

impl First { pub fn word(self) -> &'static str { match self { First::Ours => "ours first", First::Theirs => "theirs first", First::Unknown => "unknown" } } }

/// THE RACE COUNT after a step of ours (the other side to move): `ours` is `a`; `theirs` is `b`, the least FOUND free distance over their goals (else the `NotFound` of the smallest limit; None where they have no goal); `first` by the sound comparison in the head of this file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Race { pub ours: FreeDistance, pub theirs: Option<FreeDistance>, pub first: First }

impl Race {
    /// The record in words. The text says what the count is.
    pub fn words(&self) -> String {
        let b = match self.theirs { Some(b) => b.words(), None => "no goal of theirs".to_string() };
        format!("a = {} (ours); b = {} (theirs); {}. This is a LEAST count of own moves with the other side passing, not a proof: the other side's real replies can only make a way longer; a distance not found inside the limit is only said to be more than it.", self.ours.words(), b, self.first.word())
    }
}

/// THE RACE of our free distance against the free distances of their goals (see the head for the comparison).
pub fn race(a: FreeDistance, bs: &[FreeDistance]) -> Race {
    let found = bs.iter().filter_map(|b| b.upper()).min();
    let b_lo = bs.iter().map(|b| b.lower()).min();
    let theirs = match (found, bs.iter().map(|b| if let FreeDistance::NotFound(k) = b { Some(*k) } else { None }).flatten().min()) { (Some(n), _) => Some(FreeDistance::Found(n)), (None, Some(k)) => Some(FreeDistance::NotFound(k)), (None, None) => None };
    let first = if found.is_some_and(|b_hi| b_hi <= a.lower()) { First::Theirs }
        else if a.upper().is_some_and(|a_hi| b_lo.is_none_or(|lo| a_hi < lo)) { First::Ours }
        else { First::Unknown };
    Race { ours: a, theirs, first }
}

// ------------------------------------------------------------------------------------------------------------------------------ the adapter: a goal of a side at a real position, through arrival

/// ARRIVAL for a conjunction of rows, as `Reach`. `way`: the moves (the game's names) of the first way arrival gave at the last successful `within` (None after a failed one).
struct RowsReach<'a, G: Game + Placed, J: Judge> { g: &'a G, board: &'a Static, state: &'a G::State, side: Role, rows: Vec<Lit>, judge: &'a J, way: Option<Vec<String>> }

impl<'a, G: Game + Placed, J: Judge> Reach for RowsReach<'a, G, J> {
    fn within(&mut self, k: u32) -> Result<bool, String> {
        self.way = None;
        match arrive_rows(self.g, self.board, self.state, self.side, &self.rows, k, self.judge, Roll::any()).said {
            Said::Ways(w) => { self.way = w.first().map(|x| x.moves.clone()); Ok(!w.is_empty()) }
            Said::NoWay => Ok(false),
            Said::NotSaid(why) => Err(why),
        }
    }
}

/// The goal's formula as choices of conjunctions of rows (one row, an 'and' of rows, an 'or' of those); anything else is said.
fn choices(f: &Formula) -> Result<Vec<Vec<Lit>>, String> {
    fn conj(f: &Formula, out: &mut Vec<Lit>) -> Result<(), String> {
        match f { Formula::Lit(l) => { out.push(l.clone()); Ok(()) } Formula::And(p) => { for x in p { conj(x, out)?; } Ok(()) } other => Err(format!("a formula arrival takes no row of: {}", formula_words(other))) }
    }
    match f {
        Formula::Or(p) => { let mut all = vec![]; for x in p { all.extend(choices(x)?); } Ok(all) }
        other => { let mut rows = vec![]; conj(other, &mut rows)?; Ok(vec![rows]) }
    }
}

/// THE ONE BODY of the free distance of a goal and of its way (PLAN 79.119 (D)): the least over the goal's choices, each counted by arrival; with the distance, the moves (the game's names) of the first way of the choice that holds first (empty where the goal holds already). Called by `free_distance_of_goal` and `free_way_of_goal`.
fn walk_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, goal: &Goal, limit: u32, judge: &J) -> Result<(FreeDistance, Option<Vec<String>>), String> {
    let alts = choices(&goal.says)?;
    let mut any = AnyOf(alts.into_iter().map(|rows| RowsReach { g, board, state, side, rows, judge, way: None }).collect());
    let d = free_distance(&mut any, limit)?;
    let way = if matches!(d, FreeDistance::Found(_)) { any.0.iter_mut().find_map(|r| r.way.take()) } else { None };
    Ok((d, way))
}

/// THE FREE DISTANCE OF A GOAL for `side` at `state` (see the head): the least over the goal's choices, each counted by arrival.
#[allow(clippy::too_many_arguments)]
pub fn free_distance_of_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, goal: &Goal, limit: u32, judge: &J) -> Result<FreeDistance, String> { walk_goal(g, board, state, side, goal, limit, judge).map(|x| x.0) }

/// PLAN 79.119 (D): THE WAY OF A GOAL, beside its distance (one body: `walk_goal`). Takes what `free_distance_of_goal` takes. Gives `Ok(Some((d, after)))`: the free distance `d` and the position after the first way of that many own moves, the other side passing, with `side` to move again (where the goal holds already: `state` itself, `d` nought); `Ok(None)` where no way is found within the limit; `Err` as `free_distance_of_goal`, or where the way cannot be played. Called by `setter::their_soonest`.
#[allow(clippy::too_many_arguments)]
pub fn free_way_of_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, goal: &Goal, limit: u32, judge: &J) -> Result<Option<(u32, G::State)>, String> {
    let (d, way) = walk_goal(g, board, state, side, goal, limit, judge)?;
    let FreeDistance::Found(n) = d else { return Ok(None) };
    let Some(names) = way else { return Err("a way was counted and not kept".into()) };
    if names.is_empty() { return Ok(Some((n, state.clone()))); }
    let played = play_way(g, state, side, &names).ok_or_else(|| "the way cannot be played".to_string())?;
    let last = played.last().ok_or_else(|| "the way cannot be played".to_string())?;
    let back = g.pass(&last.after).ok_or_else(|| "the game has no pass".to_string())?;
    Ok(Some((n, back)))
}

/// THE MOVES OF A GOAL'S FIRST WAY (one body: `walk_goal`). Takes what `free_distance_of_goal` takes. Gives `Ok(Some(moves))`: the moves of the first way of the least own moves, each (the place it starts from, the place it ends on), the other side passing between them (empty where the goal holds already); `Ok(None)` where no way is found within the limit; `Err` as `free_distance_of_goal`, or where the way cannot be played. Called by the arena (`Arena::widen`).
#[allow(clippy::too_many_arguments)]
pub fn free_moves_of_goal<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, goal: &Goal, limit: u32, judge: &J) -> Result<Option<Vec<(Place, Place)>>, String> {
    let (d, way) = walk_goal(g, board, state, side, goal, limit, judge)?;
    if !matches!(d, FreeDistance::Found(_)) { return Ok(None); }
    let Some(names) = way else { return Err("a way was counted and not kept".into()) };
    let played = play_way(g, state, side, &names).ok_or_else(|| "the way cannot be played".to_string())?;
    Ok(Some(played.iter().map(|p| g.move_ends(&p.before, &p.mv)).collect()))
}

/// A goal of a side with who proposed it.
#[derive(Debug, Clone)]
pub struct OfSide { pub by: &'static str, pub label: String, pub goal: Goal, /** PLAN 79.119 (D): the proposal's aim is a unit of the other side or a gain (from `Proposal::aim`): the goal is about winning a unit */ pub for_unit: bool }

/// THE GOALS OF A SIDE AT A POSITION (see the head): the proposers of the assembly asked from the seat of `side`, the proposals that are its own, made, their goals.
#[allow(clippy::too_many_arguments)]
pub fn goals_of_side<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, state: &G::State, side: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits) -> Vec<OfSide> where G::State: 'p {
    let Some(seat) = Seat::new(g, board, state, side, given, p, judge) else { return vec![] };
    let now = worth.of(g, state, side).ok();
    let limits = Limits { read_until: None, record: false, to_beat: None, against_all: false, ..limits };
    let priority = assembly.priority(worth.name());
    let aim = assembly.aim();
    let cx = Cx::new(g, board, state, side, given, p, judge, limits, &seat, false, worth, now, &*priority, &*aim);
    let Doors { proposer, .. } = assembly.build(&cx, None::<&Stretching<'p, G::State>>, Gathering::Off);
    let at = At { g, board, judge, state, side, left: limits.k };
    let mut mem = WorkingMemory::new();
    mem.set_us(side);
    let listed: Vec<Proposal<'p, G::State>> = proposer.top(&at, &mut mem);
    let mut out = vec![];
    for proposal in listed.into_iter().filter(|x| x.ours && x.refused.is_none()) {
        let by = proposal.by;
        let for_unit = matches!(proposal.aim, Making::TheirUnits(_) | Making::Gain(_));
        let label = format!("{} {:?}", proposal.by, proposal.aim);
        let made = proposer.make(&at, &mut mem, proposal);
        for goal in made.goals() { out.push(OfSide { by, label: label.clone(), goal: goal.clone(), for_unit }); }
    }
    out
}

/// One goal with its free distance (or why it could not be said).
#[derive(Debug, Clone)]
pub struct Dist { pub by: String, pub label: String, pub goal: String, pub d: Result<FreeDistance, String> }

/// THE RECORD OF ONE FIRST STEP.
#[derive(Debug, Clone)]
pub struct StepRace {
    pub step: (Place, Place),
    /// the goals of ours the step serves (brought one own move nearer by the step), with their free distance after it
    pub served: Vec<Dist>,
    /// how many goals the proposals that gave the step carried, and how many of them could not be counted (said, not dropped)
    pub carried: usize,
    pub uncounted: usize,
    /// their goals at the position after the step, with their free distances (them to move)
    pub theirs: Vec<Dist>,
    /// the race of the NEAREST served goal of ours against theirs (None where no goal of ours is served by the step, or the position after it is not one a count can be made at)
    pub race: Option<Race>,
    /// the indices (in `served` and `theirs`) of the goals the race was made of
    pub nearest_ours: Option<usize>,
    pub nearest_theirs: Option<usize>,
    /// A SECOND VIEW, beside the race (not instead of it): their goals that ALREADY HOLD after the step (distance 0: the goal is had, nothing is left to reach, so it is no count of a race) are counted, and the race is made again of the others only. Nothing decides by either; the first is the definition of the plan, this is for the reader.
    pub theirs_holding: usize,
    pub race_open: Option<Race>,
    pub nearest_theirs_open: Option<usize>,
    /// where there is no race: why
    pub why_none: String,
}

fn least(ds: &[Dist]) -> Option<usize> {
    // the nearest: the least found distance; where none is found, none (the caller says so)
    ds.iter().enumerate().filter_map(|(i, d)| match d.d { Ok(FreeDistance::Found(n)) => Some((n, i)), _ => None }).min().map(|x| x.1)
}

/// THE RACES OF THE STEPS GIVEN (see the head).
#[allow(clippy::too_many_arguments)]
pub fn races_of_steps<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, state: &G::State, side: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits, steps: &[(Place, Place)], stretch: Option<&Stretching<'p, G::State>>) -> Vec<StepRace> {
    let k = limits.k;
    let foe = g.other(side);
    let mut mem = WorkingMemory::new();
    mem.set_us(foe);
    let fs = first_steps_through_assembly(assembly, g, board, state, side, given, p, judge, worth, limits, FirstStepsBudget { own_moves: k, seconds: limits.move_seconds }, &mut mem, stretch);
    let mut before: std::collections::HashMap<String, Result<FreeDistance, String>> = Default::default();
    let mut out = vec![];
    for &step in steps {
        let mut rec = StepRace { step, served: vec![], carried: 0, uncounted: 0, theirs: vec![], race: None, nearest_ours: None, nearest_theirs: None, theirs_holding: 0, race_open: None, nearest_theirs_open: None, why_none: String::new() };
        let Some(m) = g.find_step(state, step.0, step.1) else { rec.why_none = "the step is not legal at the position".into(); out.push(rec); continue };
        let after = g.apply(state, &m);
        // OUR goals: those of the proposals whose first steps include the step, once each, counted before and after the step
        let mut seen: Vec<String> = vec![];
        for fstep in fs.steps.iter().filter(|x| x.step == step) {
            for goal in &fstep.goals {
                let key = format!("{:?}", goal);
                if seen.contains(&key) { continue; }
                seen.push(key.clone());
                rec.carried += 1;
                let dist_before = before.entry(key).or_insert_with(|| free_distance_of_goal(g, board, state, side, goal, k, judge)).clone();
                let dist_after = free_distance_of_goal(g, board, &after, side, goal, k, judge);
                match (&dist_before, &dist_after) {
                    (Ok(FreeDistance::Found(n)), Ok(FreeDistance::Found(m1))) if *n >= 1 && *m1 + 1 == *n => rec.served.push(Dist { by: fstep.goal.clone(), label: fstep.goal.clone(), goal: goal.says_words(), d: dist_after }),
                    (Err(_), _) | (_, Err(_)) => rec.uncounted += 1,
                    _ => {}
                }
            }
        }
        if rec.served.is_empty() { rec.why_none = format!("no goal of the {} the proposals carried for this step is brought one own move nearer by it ({} could not be counted)", rec.carried, rec.uncounted); out.push(rec); continue; }
        // THEIR goals at the position after the step, the same call with the side changed
        for sg in goals_of_side::<G, J>(assembly, g, board, &after, foe, given, p, judge, worth, limits) {
            let d = free_distance_of_goal(g, board, &after, foe, &sg.goal, k, judge);
            rec.theirs.push(Dist { by: sg.by.to_string(), label: sg.label, goal: sg.goal.says_words(), d });
        }
        rec.nearest_ours = least(&rec.served);
        rec.nearest_theirs = least(&rec.theirs);
        let a = rec.nearest_ours.map(|i| rec.served[i].d.clone().expect("found")).unwrap_or(FreeDistance::NotFound(k));
        let bs: Vec<FreeDistance> = rec.theirs.iter().filter_map(|d| d.d.clone().ok()).collect();
        let said_all = rec.theirs.iter().all(|d| d.d.is_ok());
        let r = race(a, &bs);
        // a goal of theirs that could not be counted may be nearer than any counted: nothing certain about who is first where one stands
        rec.race = Some(if said_all { r } else { Race { first: if r.first == First::Theirs { First::Theirs } else { First::Unknown }, ..r } });
        rec.theirs_holding = rec.theirs.iter().filter(|d| d.d == Ok(FreeDistance::Found(0))).count();
        let open: Vec<usize> = (0..rec.theirs.len()).filter(|&i| rec.theirs[i].d != Ok(FreeDistance::Found(0))).collect();
        let open_ds: Vec<FreeDistance> = open.iter().filter_map(|&i| rec.theirs[i].d.clone().ok()).collect();
        rec.nearest_theirs_open = open.iter().copied().filter_map(|i| match rec.theirs[i].d { Ok(FreeDistance::Found(n)) => Some((n, i)), _ => None }).min().map(|x| x.1);
        let open_said = open.iter().all(|&i| rec.theirs[i].d.is_ok());
        let r2 = race(a, &open_ds);
        rec.race_open = Some(if open_said { r2 } else { Race { first: if r2.first == First::Theirs { First::Theirs } else { First::Unknown }, ..r2 } });
        out.push(rec);
    }
    out
}
