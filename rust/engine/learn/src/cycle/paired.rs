//! PLAN 88 stage S21 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (b) `PairedGames`; it serves the
//! loop, SYSTEM_SPEC 9, "The gate and the ledger of the sleep": the step "play again"). AN EXPERIMENT ON A BRANCH. Game-free: a match is played behind a door
//! the harness fills (the other side, the kits, the threads); an opening is a seed and a seat; the one place a game is read (a goal's level at an opening) goes
//! through `Game`, `Placed` and the source of goals. Nothing here names an object of any game.
//!
//! WHAT IT ANSWERS. Does the engine that plays with the goals `kept` and a subject goal score more against a fixed other side than the engine with `kept`
//! alone, at the same number of positions a decision? Nothing approximated: the engine's own games, played for each assembly, on the same openings and seats.
//!
//! INTERFACE, written before the bodies; who calls whom.
//!   `Opening { seed, seat }`  THE POSITION OF THE GATE (`P`): ONE OPENING WITH OUR SEAT. The opening is the position `player::play` reaches from the game's
//!                     start by its random plies (`PairedLimits::random_plies`, drawn by the hash of `seed`); `seat` is the role our engine plays there (0 or 1:
//!                     `player::play` seats two movers). The other seat is the door's other side.
//!   `PairedGames::choosing(seeds) -> Result<Choosing<Opening>, String>`  THE CHOOSING SET: each seed from both seats, a gate game a position, its id
//!                     `opening <seed> seat <s>`, its twin the game of the same seed with the seats changed, so the two are one counting unit (Fishtest's pair:
//!                     one opening, colours reversed); its key the hash of the seeds, the seats and the random plies. Err on no seed or a seed named twice.
//!   THE DOOR `PlaysOpenings` (`card() -> String`, `play(&MatchAsked) -> Result<MatchPlayed, String>`): A MATCH. TAKES `MatchAsked`: the estimate `model`, a
//!                     goals file (`goals`, the form `HandGoals` reads) holding EXACTLY the far goals the estimate reads, the openings, the random plies that make
//!                     an opening. PLAYS each opening once: our engine (the working space's decision over `model`, its far goals from `goals`) at the opening's
//!                     seat, the door's own fixed other side at the other, from the opening's position (`player::play` with the seed and the random plies), to
//!                     the end or the door's most plies. RETURNS `MatchPlayed`: one `OpeningPlayed` an opening, in the order asked (the outcome by the rules, None
//!                     where the game was stopped at the most plies; the plies), and over the whole call our engine's decisions and the positions they read.
//!                     `card` names everything of the match the estimate does not hold (the other side, the most plies, our engine's kept facts, limits and
//!                     kinds, its share of positions a decision); it is in the measure's key. It may play the openings on every core. WHO FILLS IT: the harness
//!                     (`tests/space_88.rs`, `the_paired_games`: the outside program held to an Elo or a mover at random, one kit and one other side a thread);
//!                     a fast test fills it with a made-up player. Err: it could not play (the measure's `grade` errs with it).
//!   `FarGoalAtOpenings::of(goal, goals file, kit, openings, paired limits)`  A CANDIDATE, `impl gate::Candidate<Opening>`: the far goal `goal` of a log
//!                     (`keep::FarGoal`) read at openings. Its name, key and what it rests on are the `FarGoal`'s (one goal, one key, whatever the measure). Its
//!                     reading at an opening is THE GOAL'S LEVEL AT THE OPENING'S POSITION FOR OUR SEAT (`space::far_value`: our count less the others'), the
//!                     goal's definition read from the goals file, rounded to a whole number, `Absent` where that is 0; Err at an opening it was not made for.
//!                     Err where the goals file has no definition of the goal.
//!   `PairedGames::new(rows, start, goals file, door, limits, paired limits)`  A MEASURE (piece 3 (b)), `impl gate::Measure<Opening>`. TAKES a log read once
//!                     (`LogRows`), the goals held at the start (by name), the goals file the log was played with, the door, the limits of the fits and its own.
//!                     `grade(kept, games, seed)`: THE ASSEMBLY of `kept` is the estimate fitted with the goals held at the start and then the kept candidates'
//!                     goals, in that order, as far columns, on the log's fitting games (`LogRows::fit_on`, the fit `OwnOrderOnTheLog` makes), with a goals file
//!                     of exactly those goals (`space::found_goals_file`); the door plays every opening of `games` not yet played by that assembly; the grade of
//!                     a position is THE GAME'S SCORE FOR OUR SEAT (`score_of`: 1 won, 1/2 drawn or not ended, 0 lost). `score`: the grade is 1. MEMOISED BY THE
//!                     LIST OF KEPT KEYS, in order: an assembly is fitted once and plays each opening once (the check `gain` grades `kept` and then `kept` with the
//!                     subject; the next subject's `kept` is graded from the memory). The seed is not read: the openings are the positions. KEY: the sha256 of the
//!                     log's text and labels, its split, the goals held at the start, the kinds and limits of the fit, the paired limits, the door's card, the
//!                     goals file. `assemblies()` the record of every assembly played, for the harness's print.
//!   `score_of(outcome, seat)`  the score of a game for a seat, the one rule: 1 where its outcome is above every other seat's, 0 below the best other, 1/2 equal
//!                     or not ended (with two seats what `the_games` counts).
//! WHO CALLS IT: the harness `the_paired_games` hands the measure to `gate::runner::judge`; `TheGateSays` could be handed it later (it is made over
//! `OwnOrderOnTheLog` now). Asked only of the one candidate a step of the selection takes, never of all (SYSTEM_SPEC 11): a match is dear.
//! IT DOES NOT: replay the log; fit on any game it plays; choose the openings (the caller hands the seeds); change `OwnOrderOnTheLog`, `TheGateSays` or `gain`.
//!
//! THE CANDIDATE'S CHOICE AND ITS LIMIT, named (the gate's cheap checks `runs`, `two_instances`, `not_a_repeat` read a candidate on the positions of the
//! choosing set, and a position here is an opening). CHOICE: a far goal is read at the opening's position, for our seat, as a person would count it there; it
//! is the one position-only reading an opening has (the games played from it depend on the assembly and the other side). LIMIT: those positions are a few
//! random plies from the start. A goal whose count no move of those plies can change (a unit that cannot leave its start in them, the balance of worth before
//! any unit can be taken) reads ONE VALUE AT EVERY OPENING, so under `core` the check `two_instances` refuses it (`one_value_everywhere`) before `gain` asks
//! for a single game; with few openings two different goals easily split them alike and `not_a_repeat` refuses the second. The reading says nothing of what
//! the goal does past the opening; that is the measure's, not the reading's.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::time::Instant;

use cs_game::placed::Placed;
use cs_game::Game;
use serde_json::{json, Value};

use super::corpus::Kit;
use super::keep::{hash_of, FarGoal};
use super::limits::{Limits, PairedLimits};
use super::player::{play, Mover, Seat};
use super::space::{far_value, found_goals_file, HandGoals, LogRows, SpaceModel};
use super::Spot;
use crate::gate::{Candidate, Choosing, GameGrade, GameOf, GameScore, Grade, Measure, Reading, Score};

/// The seats of a game of the measure: `player::play` seats two movers (`players: [&dyn Mover<G>; 2]`), ours and the door's other side.
pub const SEATS: usize = 2;

// ------------------------------------------------------------------------------------------------------------------------------------------ the position

/// THE POSITION OF THE GATE FOR `PairedGames` (see the head): the opening made by `seed` with our seat `seat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Opening { pub seed: u64, pub seat: usize }

impl Opening {
    /// The id of its gate game, `opening <seed> seat <seat>`.
    pub fn id(&self) -> String { format!("opening {} seat {}", self.seed, self.seat) }
}

/// The score of a game for `seat` (see the head): None (not ended) 1/2; else 1 where the seat's outcome is above every other seat's, 0 where it is below the
/// best other, 1/2 where equal. Err where the outcome has no entry for the seat or no other seat.
pub fn score_of(outcome: &Option<Vec<i64>>, seat: usize) -> Result<f64, String> {
    let Some(o) = outcome else { return Ok(0.5) };
    let ours = *o.get(seat).ok_or_else(|| format!("the outcome {o:?} has no entry for the seat {seat}"))?;
    let best_other = o.iter().enumerate().filter(|(i, _)| *i != seat).map(|(_, v)| *v).max().ok_or_else(|| format!("the outcome {o:?} has no other seat than {seat}"))?;
    Ok(if ours > best_other { 1.0 } else if ours < best_other { 0.0 } else { 0.5 })
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the door

/// What the measure asks the door to play (see the head).
pub struct MatchAsked<'a> {
    /// the estimate our engine reads
    pub model: &'a SpaceModel,
    /// a goals file holding exactly the far goals `model` reads (the form `HandGoals::of_text` reads)
    pub goals: &'a Value,
    /// the openings, each played once from its seat, in this order
    pub openings: &'a [Opening],
    /// the plies drawn at random from the start that make an opening (`player::play`'s `random_plies`)
    pub random_plies: usize,
}

/// One game the door played: the outcome by the rules (None where it was stopped at the door's most plies) and its plies.
#[derive(Clone, Debug, PartialEq)]
pub struct OpeningPlayed { pub outcome: Option<Vec<i64>>, pub plies: usize }

/// What the door answers for one asking (see the head): a game an opening, in the order asked; over the call, our engine's decisions and the positions they read.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchPlayed { pub games: Vec<OpeningPlayed>, pub decisions: u64, pub positions: u64 }

/// THE DOOR OF A MATCH (see the head). WHO FILLS IT: the harness; a fast test with a made-up player.
pub trait PlaysOpenings: Send + Sync {
    /// Everything of the match the estimate does not hold, in words (in the measure's key).
    fn card(&self) -> String;
    fn play(&self, asked: &MatchAsked) -> Result<MatchPlayed, String>;
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the candidate

/// A mover that is never asked: the two seats of `player::play` when it is stopped at its random plies.
struct NeverAsked;
impl<G: Game + Placed> Mover<G> for NeverAsked {
    fn name(&self) -> String { "never asked".into() }
    fn seat<'k>(&'k self, _kit: &'k Kit<G>) -> Box<dyn Seat<G> + 'k> { Box::new(NeverAsked) }
}
impl<G: Game> Seat<G> for NeverAsked {
    fn choose(&self, _s: &G::State, _moves: &[G::Move], _salt: u64) -> usize { panic!("the opening is played by its random plies alone: no seat is asked") }
}

/// THE OPENING'S POSITION: the last position of `player::play` stopped at its random plies (`most_plies` = `random_plies`), so it is, by construction, the
/// position every game of that seed is played from, and the drawing of the plies is not written a second time.
fn opening_state<G: Game + Placed>(kit: &Kit<G>, seed: u64, random_plies: usize) -> G::State {
    play(kit, [&NeverAsked, &NeverAsked], seed, random_plies, random_plies).last
}

/// A FAR GOAL OF A LOG READ AT OPENINGS, A CANDIDATE OF THE GATE (see the head). `levels`: its level at each opening it was made for, for that opening's seat.
#[derive(Clone, Debug, PartialEq)]
pub struct FarGoalAtOpenings { name: String, key: String, rests_on: Vec<String>, levels: BTreeMap<Opening, f64> }

impl FarGoalAtOpenings {
    /// The far goal `goal` read at `openings` (see the head): its definition from `goals` (the goals file the log was played with), the opening's position by
    /// `paired.random_plies`, read on `kit`. Err where `goals` has no definition of the goal or it cannot be read as a goals file, or an opening's seat is not a
    /// role of the game.
    pub fn of<G: Game + Placed>(goal: &FarGoal, goals: &Value, kit: &Kit<G>, openings: &[Opening], paired: &PairedLimits) -> Result<FarGoalAtOpenings, String> {
        let name = Candidate::<Spot>::name(goal);
        let one = found_goals_file(goals, std::slice::from_ref(&name))?;
        let source = HandGoals::of_text(&one.to_string(), &kit.game)?;
        let roles = kit.game.roles().len();
        let mut states: BTreeMap<u64, G::State> = BTreeMap::new();
        let mut levels = BTreeMap::new();
        for o in openings {
            if o.seat >= roles { return Err(format!("the opening {} has the seat {}, and the game has {roles} roles", o.seed, o.seat)); }
            let s = states.entry(o.seed).or_insert_with(|| opening_state(kit, o.seed, paired.random_plies));
            let v = far_value(kit, &source, s, o.seat);
            levels.insert(*o, *v.first().ok_or_else(|| format!("the source of the goal `{name}` gives no level"))?);
        }
        Ok(FarGoalAtOpenings { key: Candidate::<Spot>::key(goal), rests_on: Candidate::<Spot>::rests_on(goal), name, levels })
    }
}

impl Candidate<Opening> for FarGoalAtOpenings {
    fn name(&self) -> String { self.name.clone() }
    fn key(&self) -> String { self.key.clone() }
    fn rests_on(&self) -> Vec<String> { self.rests_on.clone() }
    /// Its level at the opening for our seat, rounded to a whole number; `Absent` where that is 0. Err at an opening it was not made for.
    fn read(&self, at: &Opening) -> Result<Reading, String> {
        let level = *self.levels.get(at).ok_or_else(|| format!("the far goal `{}` was not read at {}", self.name, at.id()))?;
        if !level.is_finite() { return Err(format!("the far goal `{}` has the level {level} at {}", self.name, at.id())); }
        let r = level.round() as i64;
        Ok(if r == 0 { Reading::Absent } else { Reading::Value(r) })
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the measure

/// What the measure records of one assembly (for the harness's print): the far goals of its estimate (the start first), the games played, won, drawn, not
/// ended, lost (for our seat), the score (their mean grade), our engine's decisions and the positions they read, the seconds of the fit and of the play, the
/// askings of the door.
#[derive(Clone, Debug, PartialEq)]
pub struct AssemblyRecord {
    pub goals: Vec<String>,
    pub games: usize,
    pub won: usize,
    pub drawn: usize,
    pub not_ended: usize,
    pub lost: usize,
    pub score: f64,
    pub decisions: u64,
    pub positions: u64,
    pub fit_seconds: f64,
    pub play_seconds: f64,
    pub calls: usize,
}

/// One assembly in the memory: the kept keys it is of, the far goals of its estimate, the estimate, its goals file, the games played (by opening) and what the
/// record counts.
struct Assembly { kept: Vec<String>, goals: Vec<String>, model: SpaceModel, goals_file: Value, played: BTreeMap<Opening, OpeningPlayed>, decisions: u64, positions: u64, fit_seconds: f64, play_seconds: f64, calls: usize }

/// THE MEASURE OF A FAR GOAL BY PAIRED GAMES (see the head; SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece
/// 3 (b); dear: the engine's own play, nothing approximated).
pub struct PairedGames<'r> {
    rows: &'r LogRows,
    goals: Value,
    start: Vec<usize>,
    limits: Limits,
    paired: PairedLimits,
    door: &'r dyn PlaysOpenings,
    key: String,
    memory: Mutex<Vec<Assembly>>,
}

impl<'r> PairedGames<'r> {
    /// Err where a goal of `start` is not a far goal of the log or is named twice, or a far goal of the log has no definition in `goals`.
    pub fn new(rows: &'r LogRows, start: &[String], goals: &Value, door: &'r dyn PlaysOpenings, l: &Limits, paired: &PairedLimits) -> Result<Self, String> {
        let mut held: Vec<usize> = vec![];
        for n in start {
            let k = rows.far.iter().position(|f| f == n).ok_or_else(|| format!("the goal `{n}` held at the start is not a far goal of the log"))?;
            if held.contains(&k) { return Err(format!("the goal `{n}` is held at the start twice")); }
            held.push(k);
        }
        found_goals_file(goals, &rows.far).map_err(|e| format!("the goals file and the log's far goals: {e}"))?;
        let kinds = rows.kinds();
        let goals_text = serde_json::to_string(goals).map_err(|e| format!("the goals file: {e}"))?;
        let key = hash_of(&[
            "paired games, plan 88 stage S21", &rows.log_key, &rows.labels_key(), &rows.fit_games().to_string(), &start.join("\n"),
            kinds.target.name(), kinds.list.name(), kinds.reading.name(), kinds.far.name(), kinds.fitting.name(), &format!("{l:?}"), &format!("{paired:?}"),
            &door.card(), &goals_text,
        ]);
        Ok(PairedGames { rows, goals: goals.clone(), start: held, limits: *l, paired: *paired, door, key, memory: Mutex::new(vec![]) })
    }

    /// THE CHOOSING SET (see the head). Err on no seed or a seed named twice.
    pub fn choosing(&self, seeds: &[u64]) -> Result<Choosing<Opening>, String> {
        if seeds.is_empty() { return Err("no opening: the choosing set of paired games needs a seed".into()); }
        let mut seen = BTreeSet::new();
        if let Some(s) = seeds.iter().find(|s| !seen.insert(**s)) { return Err(format!("the seed {s} is named twice")); }
        let games: Vec<GameOf<Opening>> = seeds.iter().flat_map(|seed| (0..SEATS).map(move |seat| {
            let o = Opening { seed: *seed, seat };
            GameOf { id: o.id(), twin: Some(Opening { seed: *seed, seat: SEATS - 1 - seat }.id()), positions: vec![o] }
        })).collect();
        let listed: String = games.iter().map(|g| format!("{}\n", g.id)).collect();
        let key = hash_of(&["the choosing set of paired games", &self.paired.random_plies.to_string(), &listed]);
        let name = format!("{} openings of {} plies at random (the seeds {} to {}), each played from both seats", seeds.len(), self.paired.random_plies, seeds[0], seeds[seeds.len() - 1]);
        Ok(Choosing { name, key, games })
    }

    /// The record of every assembly played so far, in the order first asked.
    pub fn assemblies(&self) -> Vec<AssemblyRecord> {
        self.memory.lock().unwrap().iter().map(|a| {
            let scores: Vec<f64> = a.played.iter().map(|(o, p)| score_of(&p.outcome, o.seat).unwrap_or(f64::NAN)).collect();
            let count = |x: f64| scores.iter().filter(|s| **s == x).count();
            let not_ended = a.played.values().filter(|p| p.outcome.is_none()).count();
            AssemblyRecord {
                goals: a.goals.clone(), games: scores.len(), won: count(1.0), drawn: count(0.5) - not_ended, not_ended, lost: count(0.0),
                score: if scores.is_empty() { f64::NAN } else { scores.iter().sum::<f64>() / scores.len() as f64 },
                decisions: a.decisions, positions: a.positions, fit_seconds: a.fit_seconds, play_seconds: a.play_seconds, calls: a.calls,
            }
        }).collect()
    }

    /// The far goals fitted for `kept`: the goals held at the start, then each kept candidate's goal, matched by name. Err where a kept candidate is no far goal
    /// of the log, is one held at the start, or comes twice.
    fn list_of(&self, kept: &[&dyn Candidate<Opening>]) -> Result<Vec<usize>, String> {
        let mut list = self.start.clone();
        for c in kept {
            let name = c.name();
            let k = self.rows.far.iter().position(|f| *f == name).ok_or_else(|| format!("the candidate `{name}` is no far goal of the log"))?;
            if list.contains(&k) { return Err(format!("the far goal `{name}` is held at the start or kept twice")); }
            list.push(k);
        }
        Ok(list)
    }
}

impl Measure<Opening> for PairedGames<'_> {
    fn key(&self) -> String { self.key.clone() }
    fn score(&self, kept: &[&dyn Candidate<Opening>], games: &[GameOf<Opening>], seed: u64) -> Result<Score, String> {
        let g = self.grade(kept, games, seed)?;
        Ok(Score { by_game: g.by_game.into_iter().map(|x| GameScore { game: x.game, right: x.grade.iter().map(|v| *v == 1.0).collect() }).collect() })
    }
    /// See `PairedGames`. Err where a position's seat is not one of `SEATS`, a kept candidate cannot be matched (`list_of`), the fit errs, the door errs or
    /// answers for another count of openings, or an outcome cannot be scored for its seat.
    fn grade(&self, kept: &[&dyn Candidate<Opening>], games: &[GameOf<Opening>], _seed: u64) -> Result<Grade, String> {
        let list = self.list_of(kept)?;
        let keys: Vec<String> = kept.iter().map(|c| c.key()).collect();
        // the openings asked, each once, in the order first met
        let mut asked: Vec<Opening> = vec![];
        let mut seen = BTreeSet::new();
        for g in games {
            for o in &g.positions {
                if o.seat >= SEATS { return Err(format!("game `{}`: the seat {} is not one of the {SEATS} seats of a game", g.id, o.seat)); }
                if seen.insert(*o) { asked.push(*o); }
            }
        }
        let mut memory = self.memory.lock().unwrap();
        let i = match memory.iter().position(|a| a.kept == keys) {
            Some(i) => i,
            None => {
                let t = Instant::now();
                let (model, _) = self.rows.fit_on(&list, &self.limits)?;
                let goals: Vec<String> = list.iter().map(|k| self.rows.far[*k].clone()).collect();
                let mut goals_file = found_goals_file(&self.goals, &goals)?;
                goals_file["what"] = json!("PLAN 88 stage S21 (SYSTEM_SPEC 11, piece 3 (b) `PairedGames`): the far goals of one assembly, those its estimate reads and no other, the goals held at the start first. Written by a program; not a hand list.");
                memory.push(Assembly { kept: keys, goals, model, goals_file, played: BTreeMap::new(), decisions: 0, positions: 0, fit_seconds: t.elapsed().as_secs_f64(), play_seconds: 0.0, calls: 0 });
                memory.len() - 1
            }
        };
        let a = &mut memory[i];
        let todo: Vec<Opening> = asked.iter().filter(|o| !a.played.contains_key(o)).copied().collect();
        if !todo.is_empty() {
            let t = Instant::now();
            let m = self.door.play(&MatchAsked { model: &a.model, goals: &a.goals_file, openings: &todo, random_plies: self.paired.random_plies })?;
            if m.games.len() != todo.len() { return Err(format!("the door `{}` answered {} games for {} openings", self.door.card(), m.games.len(), todo.len())); }
            for (o, p) in todo.iter().zip(&m.games) { score_of(&p.outcome, o.seat).map_err(|e| format!("{}: {e}", o.id()))?; }
            a.played.extend(todo.iter().copied().zip(m.games));
            a.decisions += m.decisions;
            a.positions += m.positions;
            a.play_seconds += t.elapsed().as_secs_f64();
            a.calls += 1;
        }
        let by_game = games.iter().map(|g| -> Result<GameGrade, String> {
            let grade = g.positions.iter().map(|o| score_of(&a.played[o].outcome, o.seat)).collect::<Result<Vec<f64>, String>>()?;
            Ok(GameGrade { game: g.id.clone(), grade })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Grade { by_game })
    }
}
