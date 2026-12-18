//! PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"; it serves the loop, SYSTEM_SPEC 9, "The gate
//! and the ledger of the sleep"). AN EXPERIMENT ON A BRANCH. Game-free: a far goal is read through a log of `cycle::space::play` and its name, and nothing here
//! names an object of any game.
//!
//! WHY. The finder of far goals (`cycle::space::find_goals`, plan 88 stage S17) picked first the goal a person had found by hand, and its own stop refused it.
//! That stop had three debts: it judged by the estimate alone (the estimate's own order of the moves, where the engine puts the calculated balance first), on
//! people's games (the held-out games of a corpus people played), and by two numbers with no test (a fall of the fitted loss and of the held-out given up, of any
//! size, with no test of luck and no count of the candidates tried). Without a keep that answers these the loop can refit the weights of the goals it holds and
//! cannot add one. So the stop becomes a door, and its new kind hands the question to the gate, the one owner of "is this candidate kept".
//!
//! INTERFACE, written before the bodies; who calls whom.
//!   THE DOOR `Keep` (`name`, `keep(asked) -> Result<KeepAnswer, String>`): THE FINDER'S STOP. `find_goals` asks it once a step, of the candidate the step took,
//!                     handing `KeepAsked` (the log read once, the goals held with how many of them are the start's, the candidate, the fitted loss before and with
//!                     it, the held-out expected score given up a decision by the estimate's own order before and with it). It answers `KeepAnswer`: kept; refused,
//!                     with what refused it and the reason; not decided, with why (never said as refused). `words()` is the answer as the finder prints it.
//!                     Err: it could not ask (a candidate it cannot make, a ledger that refuses or cannot be written), which ends the finder with the error.
//!   KIND KEPT, `TheHeldOutFalls`: the rule of stage S17, unchanged (kept where the fitted loss and the held-out given up both fall). Its why-not at its head.
//!   KIND `TheGateSays::new(rows, start, goals file, profile, gate limits, ledger, limits, run)`: `gate::runner::judge` under the profile, with the measure
//!                     `OwnOrderOnTheLog` over the same log, on its choosing set (the held-out games); kept on `Verdict::Kept`. Every verdict is a row of the ledger
//!                     it is handed (a file of the run, never the real store). `ledger()`, `measure()`, `choosing()` for the print of the harness.
//!   `FarGoal::of(rows, goals file, name)`  A CANDIDATE, `impl gate::Candidate<Spot>`: a far goal of the log. Its key: the hash of its definition in the goals file
//!                     and of the source of the count kinds (`space::COUNT_KINDS_SOURCE`); it rests on the key of the log's kept facts; its reading at a decision
//!                     of the log (`Spot { decision, option: None }`, the decision's index in the log) is its level there (`far_before`), a whole number.
//!   `OwnOrderOnTheLog::new(rows, start, limits)`  A MEASURE (piece 3 (a)), `impl gate::Measure<Spot>`: the grade of a held-out decision is 1 less the expected
//!                     score the engine gives up there by its own order of the moves (`LogRows::given_up_by_engine`) under the estimate fitted with the goals held at
//!                     the start and the kept candidates' goals (`LogRows::fit_on`) on the measure's own fitting games (the log's games numbered below
//!                     `fit_games`). `choosing()` its choosing set, the rest of the log's games; `missing_labels()` the decisions of it graded 1 in both arms for a
//!                     move with no label; `fitted()` the fits made (a fit is made once a list of goals held and read again from a memory).
//! NOT HERE: piece 3 (b), `PairedGames` (the engine's own play of an opening, the twin with the seats changed), which is `cycle::paired` (plan 88 stage S21);
//! piece 1, the engine's own games made into a corpus (the harness's work). A goal kept is written to a goals file and read by play only after a person has
//! seen the table (the harness's).
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::limits::Limits;
use super::space::{LogRows, COUNT_KINDS_SOURCE};
use super::Spot;
use crate::gate::ledger::Ledger;
use crate::gate::limits::Limits as GateLimits;
use crate::gate::runner::judge;
use crate::gate::{Candidate, Choosing, GameGrade, GameOf, GameScore, Grade, Measure, Profile, Reading, Score, Verdict};

/// The sha256 of some parts, each written with its length first, so that no two lists of parts give the same text (the form of `gate::registry::profile_hash`).
/// Also the key of the measure `cycle::paired::PairedGames` and of its choosing set (plan 88 stage S21).
pub(super) fn hash_of(parts: &[&str]) -> String {
    let mut text = String::new();
    for p in parts { text.push_str(&format!("{}:{};", p.len(), p)); }
    cs_rep::sha::sha256_hex(text.as_bytes())
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the door

/// What the finder hands its keep at one step (see the head).
pub struct KeepAsked<'a> {
    /// the log read once, the fits and the far goals of the selection
    pub rows: &'a LogRows,
    /// the far goals held before this step, as the log numbers them (`LogRows::far`), the goals held at the start first, then those kept in the order found
    pub held: &'a [usize],
    /// how many of `held` are the goals held at the start
    pub start: usize,
    /// the far goal the step took, as the log numbers it
    pub candidate: usize,
    /// the fitted loss with the goals held, and with the candidate too (the fitting kind's own unit)
    pub loss_before: f64,
    pub loss_after: f64,
    /// the held-out expected score given up a decision by the estimate's own order of the moves, with the goals held and with the candidate too
    pub held_before: f64,
    pub held_after: f64,
}

/// What a keep answered (see the head). `by` names what refused it or could not decide (a check of the gate), None where it is the keep's own rule.
#[derive(Clone, Debug, PartialEq)]
pub enum KeepAnswer {
    Kept,
    Refused { by: Option<String>, reason: String },
    NotDecided { by: Option<String>, why: String },
}

impl KeepAnswer {
    /// Whether the candidate is held; the selection ends at the first that is not.
    pub fn kept(&self) -> bool { matches!(self, KeepAnswer::Kept) }
    /// The answer in the words of the finder's printed line. A refusal by the keep's own rule reads "NOT KEPT: <reason>; the selection ends" (the words of stage
    /// S17); one by a check names the check; a gap reads "NOT DECIDED", never as a refusal.
    pub fn words(&self) -> String {
        match self {
            KeepAnswer::Kept => "KEPT".to_string(),
            KeepAnswer::Refused { by: None, reason } => format!("NOT KEPT: {reason}; the selection ends"),
            KeepAnswer::Refused { by: Some(check), reason } => format!("NOT KEPT: refused by the check `{check}`, {reason}; the selection ends"),
            KeepAnswer::NotDecided { by: None, why } => format!("NOT DECIDED: {why}; not kept, the selection ends"),
            KeepAnswer::NotDecided { by: Some(check), why } => format!("NOT DECIDED by the check `{check}`: {why}; not kept, the selection ends"),
        }
    }
}

/// THE DOOR OF THE FINDER'S STOP (see the head). WHO CALLS IT: `find_goals`, once a step. A kind may hold state across the steps of one selection (a ledger).
pub trait Keep {
    fn name(&self) -> &'static str;
    fn keep(&mut self, asked: &KeepAsked) -> Result<KeepAnswer, String>;
}

/// KIND OF `Keep`, KEPT (the rule of plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"): THE HELD-OUT FALLS. The candidate is kept where it
/// lowers the fitted loss and the held-out expected score given up a decision by the estimate's own order falls with it; else it is refused by this rule with
/// the words of stage S17. WHY NOT (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"; the finder's first run, plan 88
/// stage S17 run once, picked the goal a person had found and this rule refused it), its three debts: it judges by the estimate alone, where the engine puts the
/// calculated balance first and the estimate only among equals; on people's games, not the engine's own; and by two numbers with no test, a fall of any size,
/// with no test of luck and no count of the candidates tried against the same held-out games.
#[derive(Clone, Copy, Debug, Default)]
pub struct TheHeldOutFalls;

impl Keep for TheHeldOutFalls {
    fn name(&self) -> &'static str { "the held-out falls" }
    fn keep(&mut self, asked: &KeepAsked) -> Result<KeepAnswer, String> {
        // the comparisons of stage S17, as they were written there
        let lowers = asked.loss_after < asked.loss_before;
        let falls = asked.held_after < asked.held_before;
        Ok(match (lowers, falls) {
            (true, true) => KeepAnswer::Kept,
            (false, _) => KeepAnswer::Refused { by: None, reason: "it does not lower the fitted loss".into() },
            (true, false) => KeepAnswer::Refused { by: None, reason: "the held-out given up does not fall".into() },
        })
    }
}

/// KIND OF `Keep` (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", THE FINDER'S STOP IS A DOOR): THE GATE SAYS.
/// Each step, the candidate and the goals kept so far are made `FarGoal`s from the log and the goals file, and `gate::runner::judge` is asked under `profile`
/// with `limits`, the measure `OwnOrderOnTheLog` over the same log (the goals held at the start inside it, the kept goals as `kept`), on the measure's choosing
/// set; one verdict row is appended to `ledger`, whose `at` is `run` and the step. Kept on `Verdict::Kept`; a refusal names its check and reason; not decided
/// says why and is never said as a refusal. It does NOT read the fitted loss or the held-out given up the finder hands it (they stay in the finder's print).
pub struct TheGateSays<'r> {
    measure: OwnOrderOnTheLog<'r>,
    choosing: Choosing<Spot>,
    goals: Value,
    profile: Profile<Spot>,
    limits: GateLimits,
    ledger: Ledger,
    run: String,
    asked: usize,
}

impl<'r> TheGateSays<'r> {
    /// `rows` the log read once (it must give the engine's own order, `LogRows::engine_order_readable`); `start` the names of the goals held at the start;
    /// `goals` the goals file the log was played with (every far goal of the log must have its definition there); `profile`, `limits` and `ledger` the gate's;
    /// `l` the limits of the fits; `run` the words every row's `at` begins with (the gate reads no clock). Err where the measure cannot be made or a far goal of
    /// the log has no definition in `goals`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(rows: &'r LogRows, start: &[String], goals: &Value, profile: Profile<Spot>, limits: GateLimits, ledger: Ledger, l: &Limits, run: &str) -> Result<Self, String> {
        let measure = OwnOrderOnTheLog::new(rows, start, l)?;
        for name in &rows.far { definition_of(goals, name)?; }
        let choosing = measure.choosing();
        Ok(TheGateSays { measure, choosing, goals: goals.clone(), profile, limits, ledger, run: run.to_string(), asked: 0 })
    }
    pub fn ledger(&self) -> &Ledger { &self.ledger }
    pub fn measure(&self) -> &OwnOrderOnTheLog<'r> { &self.measure }
    pub fn choosing(&self) -> &Choosing<Spot> { &self.choosing }
}

impl Keep for TheGateSays<'_> {
    fn name(&self) -> &'static str { "the gate says" }
    fn keep(&mut self, asked: &KeepAsked) -> Result<KeepAnswer, String> {
        let rows = asked.rows;
        if rows.log_key != self.measure.rows.log_key { return Err("the keep `the gate says` was made over another log than the finder reads".into()); }
        if asked.held.get(..asked.start) != Some(&self.measure.start[..]) {
            return Err(format!("the goals held at the start of the finder ({:?}) are not those of the keep's measure ({:?})", asked.held.get(..asked.start), self.measure.start));
        }
        let goal = |k: usize| -> Result<FarGoal, String> { FarGoal::of(rows, &self.goals, rows.far.get(k).ok_or_else(|| format!("no far goal numbered {k} in the log"))?) };
        let subject = goal(asked.candidate)?;
        let kept: Vec<FarGoal> = asked.held[asked.start..].iter().map(|k| goal(*k)).collect::<Result<_, _>>()?;
        let kept_refs: Vec<&dyn Candidate<Spot>> = kept.iter().map(|g| g as &dyn Candidate<Spot>).collect();
        self.asked += 1;
        let at = format!("{}, step {}", self.run, self.asked);
        let verdict = judge(&subject, &kept_refs, &self.choosing, &self.measure, &self.profile, &self.limits, &mut self.ledger, &at)?;
        let by = |check: String| if check.is_empty() { None } else { Some(check) };
        Ok(match verdict {
            Verdict::Kept => KeepAnswer::Kept,
            Verdict::Refused { check, reason, .. } => KeepAnswer::Refused { by: by(check), reason },
            Verdict::NotDecided { check, why } => KeepAnswer::NotDecided { by: by(check), why },
        })
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the candidate

/// The definition of the goal `name` in a goals file (its object in the array `goals`); Err where the file has none of that name.
fn definition_of<'v>(goals: &'v Value, name: &str) -> Result<&'v Value, String> {
    goals["goals"].as_array().ok_or("the goals file has no array `goals`")?.iter().find(|g| g["name"].as_str() == Some(name)).ok_or_else(|| format!("the goals file has no goal `{name}`"))
}

/// A FAR GOAL OF A LOG AS A CANDIDATE OF THE GATE (see the head). `levels`: its level at each decision of the log, in the log's order.
#[derive(Clone, Debug, PartialEq)]
pub struct FarGoal { name: String, key: String, rests_on: Vec<String>, levels: Vec<f64> }

impl FarGoal {
    /// The far goal `name` of the log `rows`, its definition read from `goals` (the goals file the log was played with). Err where the log or the file has no
    /// goal of that name.
    pub fn of(rows: &LogRows, goals: &Value, name: &str) -> Result<FarGoal, String> {
        let definition = definition_of(goals, name)?;
        let k = rows.far.iter().position(|f| f == name).ok_or_else(|| format!("the log has no far goal `{name}`"))?;
        let text = serde_json::to_string(definition).map_err(|e| format!("the definition of `{name}`: {e}"))?;
        let key = hash_of(&["far goal", &text, &cs_rep::sha::sha256_hex(COUNT_KINDS_SOURCE.as_bytes())]);
        let facts = serde_json::to_string(&rows.facts).map_err(|e| format!("the kept facts of the log: {e}"))?;
        Ok(FarGoal { name: name.to_string(), key, rests_on: vec![hash_of(&["the kept facts of a log", &facts])], levels: rows.far_levels(k)? })
    }
}

impl Candidate<Spot> for FarGoal {
    fn name(&self) -> String { self.name.clone() }
    fn key(&self) -> String { self.key.clone() }
    fn rests_on(&self) -> Vec<String> { self.rests_on.clone() }
    /// Its level at the decision (the mover's count less the others' at the position, `far_before`), rounded to a whole number; `Absent` where that is 0. Err
    /// where the position is one option of a decision or the log has no such decision.
    fn read(&self, at: &Spot) -> Result<Reading, String> {
        if at.option.is_some() { return Err(format!("the far goal `{}` is read on a whole decision, not on one option", self.name)); }
        let level = *self.levels.get(at.decision as usize).ok_or_else(|| format!("the log has no decision {} (it has {})", at.decision, self.levels.len()))?;
        if !level.is_finite() { return Err(format!("the far goal `{}` has the level {level} at decision {}", self.name, at.decision)); }
        let r = level.round() as i64;
        Ok(if r == 0 { Reading::Absent } else { Reading::Value(r) })
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the measure

/// THE MEASURE OF A FAR GOAL BY THE ENGINE'S OWN ORDER ON THE LOG (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games",
/// piece 3 (a); cheap: no position is read again). TAKES a log read once (`LogRows`, which must give the engine's own order), the goals held at the start (by
/// name) and the limits of the fits. ITS FITTING GAMES are the log's games numbered below `LogRows::fit_games`; ITS CHOOSING SET (`choosing`) the rest. `grade`:
/// the estimate is fitted with the goals held at the start and then the kept candidates' goals, in that order, as far columns (`LogRows::fit_on`); at each
/// decision asked, the grade is 1 less the teacher's expected score the move THE ENGINE puts first gives up (`LogRows::given_up_by_engine`: the calculated
/// balance of each column as the decision read it plus the estimate among equals, by `space::first_value`); a decision where a move has no label grades 1 in
/// both arms (no difference; counted, `missing_labels`). `score`: the grade is 1, nothing given up. A kept candidate is matched to the log's far goal of its
/// name (the log names its far goals, one name each). Fits are kept in a memory by the list of goals fitted, in order (`gain` grades twice a judging, and the
/// kept list of one step is the list with the subject of the step before), so a permuted list is fitted again. KEY: the sha256 of the log's text, its labels,
/// the split, the goals held at the start, the kinds of the fit and the limits. NAMED LIMIT (the spec's): the standings are those the decision read under the
/// estimate it was played with; a goal changes what is read only through the order of reading, which this measure does not replay.
pub struct OwnOrderOnTheLog<'r> {
    rows: &'r LogRows,
    start: Vec<usize>,
    limits: Limits,
    key: String,
    games: Vec<usize>,
    missing: usize,
    memory: Mutex<HashMap<Vec<usize>, Arc<Vec<Option<f64>>>>>,
}

impl<'r> OwnOrderOnTheLog<'r> {
    /// Err where the log cannot give the engine's own order (a log written before plan 88 stage S19 has no calculated balance), or a goal of `start` is not a far
    /// goal of the log or is named twice.
    pub fn new(rows: &'r LogRows, start: &[String], l: &Limits) -> Result<Self, String> {
        rows.engine_order_readable().map_err(|e| format!("the measure `own order on the log`: {e}"))?;
        let mut held: Vec<usize> = vec![];
        for n in start {
            let k = rows.far.iter().position(|f| f == n).ok_or_else(|| format!("the goal `{n}` held at the start is not a far goal of the log"))?;
            if held.contains(&k) { return Err(format!("the goal `{n}` is held at the start twice")); }
            held.push(k);
        }
        let kinds = rows.kinds();
        let fit_games = rows.fit_games().to_string();
        let start_names = start.join("\n");
        let limits = format!("{l:?}");
        let labels = rows.labels_key();
        let key = hash_of(&[
            "own order on the log, plan 88 stage S19", &rows.log_key, &labels, &fit_games, &start_names,
            kinds.target.name(), kinds.list.name(), kinds.reading.name(), kinds.far.name(), kinds.fitting.name(), &limits,
        ]);
        let games = rows.decision_games();
        let labelled = rows.labelled();
        let missing = games.iter().zip(&labelled).filter(|(g, l)| **g >= rows.fit_games() && !**l).count();
        Ok(OwnOrderOnTheLog { rows, start: held, limits: *l, key, games, missing, memory: Mutex::new(HashMap::new()) })
    }

    /// THE CHOOSING SET: the log's games numbered `fit_games` and on, each game's positions its decisions in the log's order (`Spot { decision: its index in the
    /// log, option: None }`), its id `game <n>`, no twin; its key the hash of the log's text, the split and the positions.
    pub fn choosing(&self) -> Choosing<Spot> {
        let mut by_game: BTreeMap<usize, Vec<Spot>> = BTreeMap::new();
        for (i, g) in self.games.iter().enumerate().filter(|(_, g)| **g >= self.rows.fit_games()) {
            by_game.entry(*g).or_default().push(Spot { decision: i as u32, option: None });
        }
        let games: Vec<GameOf<Spot>> = by_game.into_iter().map(|(g, positions)| GameOf { id: format!("game {g}"), twin: None, positions }).collect();
        let listed: String = games.iter().map(|g| format!("{} {:?}\n", g.id, g.positions.iter().map(|s| s.decision).collect::<Vec<_>>())).collect();
        let key = hash_of(&["the choosing set of the own order on the log", &self.rows.log_key, &self.rows.fit_games().to_string(), &listed]);
        Choosing { name: format!("the held-out games of the log (games numbered {} and on)", self.rows.fit_games()), key, games }
    }

    /// The decisions of the choosing set where a move has no label: graded 1 in both arms, so they add no difference.
    pub fn missing_labels(&self) -> usize { self.missing }

    /// How many fits the measure has made (each list of goals fitted once; the rest read from its memory).
    pub fn fitted(&self) -> usize { self.memory.lock().unwrap().len() }

    /// The expected score given up at every decision of the log by the engine's own order under the estimate fitted with the far goals `list` (the log's
    /// numbers), from the memory where it was fitted before.
    fn given_up_with(&self, list: &[usize]) -> Result<Arc<Vec<Option<f64>>>, String> {
        if let Some(v) = self.memory.lock().unwrap().get(list) { return Ok(v.clone()); }
        let (model, _) = self.rows.fit_on(list, &self.limits)?;
        let v = Arc::new(self.rows.given_up_by_engine(&model)?);
        self.memory.lock().unwrap().insert(list.to_vec(), v.clone());
        Ok(v)
    }

    /// The far goals fitted for `kept`: the goals held at the start, then each kept candidate's goal, matched by name. Err where a kept candidate is no far goal
    /// of the log, is one held at the start, or comes twice.
    fn list_of(&self, kept: &[&dyn Candidate<Spot>]) -> Result<Vec<usize>, String> {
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

impl Measure<Spot> for OwnOrderOnTheLog<'_> {
    fn key(&self) -> String { self.key.clone() }
    fn score(&self, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], seed: u64) -> Result<Score, String> {
        let g = self.grade(kept, games, seed)?;
        Ok(Score { by_game: g.by_game.into_iter().map(|x| GameScore { game: x.game, right: x.grade.iter().map(|v| *v == 1.0).collect() }).collect() })
    }
    /// See `OwnOrderOnTheLog`. Err where a position is one option of a decision, is no decision of the log, or is of the measure's own fitting games; or where a
    /// kept candidate cannot be matched (`list_of`) or the fit errs. The seed is not read: the grade is a function of the log, the goals and the limits.
    fn grade(&self, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], _seed: u64) -> Result<Grade, String> {
        let given = self.given_up_with(&self.list_of(kept)?)?;
        let by_game = games.iter().map(|g| -> Result<GameGrade, String> {
            let grade = g.positions.iter().map(|at| -> Result<f64, String> {
                if at.option.is_some() { return Err(format!("game `{}`: the measure grades whole decisions, not one option", g.id)); }
                let d = at.decision as usize;
                let game = *self.games.get(d).ok_or_else(|| format!("game `{}`: the log has no decision {d}", g.id))?;
                if game < self.rows.fit_games() { return Err(format!("game `{}`: the decision {d} is of the game {game}, one of the measure's own fitting games", g.id)); }
                Ok(1.0 - given[d].unwrap_or(0.0))
            }).collect::<Result<Vec<f64>, String>>()?;
            Ok(GameGrade { game: g.id.clone(), grade })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Grade { by_game })
    }
}
