//! PLAN 88 stage L (SYSTEM_SPEC 11, the blocks on the working space; SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE WHOLE CYCLE; ledger row 145;
//! piece: the learning that fits the working space's estimate, and the loop around it). AN EXPERIMENT ON A BRANCH. Game-free: a game is read through `Game`,
//! `Placed` and `StateText`, the facts through the cycle's rows; nothing here names an object of any game.
//!
//! WHAT IT IS. The kinds the working space (`cs_workspace`) is handed by the learning, the assembly of a working space, a mover that plays by it, and THE LOOP
//! that fits its estimate, built whole before anything is asked of it (Kaveh 2026-12-16: "the loop has to exist before we can expect anything of it"). The loop
//! is turned by hand; nothing here measures how well anything plays.
//!
//! INTERFACE, written before the bodies; who calls whom.
//!   `KeptFacts::new(bodies, definitions, fuse)`  the kept facts (their bodies in the ledger's order, and their texts), the definitions in force, the matcher's fuse.
//!   `Marks::new(kit, kept)`, `at(state) -> Arc<At>`  for each legal move of a position, the kept facts that mark it, read as `player::Player` reads them
//!                     (`pattern::RowMaker` over the union of the bodies, `pattern::holds`), held by the key of the position while the holder lives.
//!   `SpaceFacts { marks }`  A KIND OF THE DOOR `cs_workspace::Facts`: the texts of the kept facts that mark at least one legal move of the position (none at an
//!                     ended one). It feeds only the printed record of a decision.
//!   `SpaceModel`      the fitted weights, a row a column, an entry a class (win, draw, loss); `spread(x)`; `write(path)`, `read(path)`: one text file, a line a
//!                     column with its name, so that a person can read it; `lines()`: the print "column, weight win, weight draw, weight loss".
//!   `SpaceEstimate::new(model, marks)`  A KIND OF THE DOOR `cs_workspace::Estimate` (see THE ESTIMATE). Send and Sync.
//!   `parts(goal kit, facts, estimate, limits) -> Parts`  THE ASSEMBLY, written in this one place.
//!   `SpaceMover::new(model, kept, make, limits, cycle limits)`  A KIND OF THE BONE `player::Mover`: at a position, `cs_workspace::decide` over `parts`.
//!   THE LOOP, four stages, each usable alone, each printing lines `OBS 88 <tag> ...` with its own seconds and its counts:
//!     `seed(corpus, make, kept, teacher, games, out, ..)`  the first estimate, before any log exists: the fit with no columns of what stands, from the corpus.
//!     `play(corpus, make, kept, model, games, log, ..)`    the working space decides at every position of the first games, in the order of play; a line of JSON a decision.
//!     `compare(corpus, kit, log, teacher, ..)`             the log beside the teacher: counts only, each with its denominator.
//!     `fit(log, teacher, out, ..)`                         the estimate fitted again on the logged columns, written where `play` reads it.
//!   One turn of the crank: seed (once), then play, compare, fit, and round again with the new file. The harness: `tests/space_88.rs`, `the_crank`.
//!
//! THE ESTIMATE. A multinomial logistic regression over three classes, win, draw and loss for the side that moves (Theil 1969, "A multinomial extension of the
//! linear logit model"), fitted by maximum likelihood with a ridge (le Cessie and van Houwelingen 1992, "Ridge estimators in logistic regression") by Newton's
//! method with halving: the method of `claim::fit_outcomes`, written again here (`fit_logit`) because that fit takes one move a decision, through a `Design`
//! of a corpus, with columns that are only present or absent, while these rows are several moves a position with counts among the columns; the Cholesky solve
//! is the cycle's own (`student::solve`). The class draw is the reference (its weights are 0). THE COLUMNS: always (1); each kept fact (1 where it marks the
//! move, else 0); and from what stands in the move's column of the table, for each goal of the assembly (`GOALS`), of ours and of theirs, the greatest chance
//! among the standing items of that goal and side, and their count. `of_move` is that model for the side that moves; asked for another side, win and loss are
//! exchanged. `of_state(s)`: at an ended position the rules' class for the deciding side (its entry above every other side's: win; below one: loss; else
//! draw), with all its weight; else the side to move plays its best move by the model with nothing standing (the greatest win + draw / 2, a tie to the earlier
//! move: one ply of lookahead on the estimate), and where that side is not the deciding one, win and loss are exchanged.
//! THE TARGET OF THE FIT. The teacher's memory (`teach::Remembered`) holds, for a position, the lines of its multi-line mode: for each, the first move, a score in
//! the teacher's own unit, and its expected score of the game for the side to move (0 lost, a half drawn, 1 won). A move among the lines is SCORED; its class
//! is read off its expected score by the two thresholds `Limits::space_win_at` and `space_loss_at` (INVENTED). The expected score is read, not the score in the
//! teacher's unit, for it is on the scale of the three outcomes and asks no unit of worth. A move outside the lines has no class in the fit. In `compare`
//! alone, a move outside the lines is read as no better than the teacher's last line (the multi-line mode lists its best lines first), so it is counted as
//! losing where that line is.
//! WHICH READING OF A COLUMN IS FITTED. The log keeps both lists of a column (its unanswered cells taken against us, and for us); the fit reads the list taken
//! against us, the reading behind the move's low, which is the one the controller holds a move by.
//! DETERMINISTIC: a decision of `play` is a function of its position, the estimate and the limits (the parts are made afresh for each); the games run on all
//! cores, each thread with its own kit and parts, and the lines are written in the order of the games and of their plies.
//! IT DOES NOT: measure how well anything plays; ask the outside engine (the memory alone: a position it does not hold is skipped and counted); read senses;
//! fit the clock; fit on moves the teacher did not score; read the list of a column taken for us in the fit; build producers for more than two sides.
use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cs_game::placed::Placed;
use cs_game::rules::StateText;
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::matcher::FactIndex;
use cs_workspace::aim::ToWin;
use cs_workspace::clock::EvenShare;
use cs_workspace::kinds::by_order::{ByOrderCalculator, ByOrderProducer, Goal};
use cs_workspace::kinds::ends::{EndsCalculator, EndsProducer};
use cs_workspace::kinds::Both;
use cs_workspace::record::line_names;
use cs_workspace::table::standing_rows;
use cs_workspace::{decide, Calculator, Estimate, Facts, How, Parts, Producer, Standing, Stop, Time, Wdl};
use serde_json::{json, Value};

use super::corpus::{Corpus, Decision, Kit, MakeKit};
use super::limits::Limits;
use super::pattern::{holds, text_of, Definition, RowMaker};
use super::player::{Mover, Seat};
use super::student::solve;
use super::teach::ByText;

/// The limits of the working space's own decision (its one limits file, `cs_workspace::limits`).
pub type WsLimits = cs_workspace::Limits;

/// The names of the producers of the assembly (an item's `from`) and of their goals: plain words.
pub const BY_ORDER_FIRST: &str = "by order for the first side";
pub const BY_ORDER_SECOND: &str = "by order for the second side";
pub const ENDS_FIRST: &str = "ends for the first side";
pub const ENDS_SECOND: &str = "ends for the second side";
pub const GOAL_TAKES: &str = "takes a unit";
pub const GOAL_WON: &str = "won";
pub const GOAL_SHARED: &str = "shared";
/// The goals of the assembly, in the order of the estimate's columns of what stands.
/// The goal "takes a unit and keeps it" (the kind used of the near goal of the producers by order; see `near_goal`).
pub const GOAL_KEEPS: &str = "takes a unit and keeps it";
pub const GOALS: [&str; 4] = [GOAL_KEEPS, GOAL_TAKES, GOAL_WON, GOAL_SHARED];

/// The classes, in the order of a `Wdl` and of a row of weights.
pub const CLASS_WIN: usize = 0;
pub const CLASS_DRAW: usize = 1;
pub const CLASS_LOSS: usize = 2;

/// The class of a move by the teacher's expected score of the game for the mover after it (see THE TARGET OF THE FIT).
pub fn class_of(expected: f64, l: &Limits) -> usize {
    if expected >= l.space_win_at { CLASS_WIN } else if expected <= l.space_loss_at { CLASS_LOSS } else { CLASS_DRAW }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the kept facts read

/// THE KEPT FACTS AND HOW THEY ARE READ: their bodies (in the ledger's order), their texts, the definitions in force (the base set and one for each kept fact,
/// as the cycle's harnesses make them), the matcher's fuse.
pub struct KeptFacts { pub bodies: Vec<Vec<Lit>>, pub texts: Vec<String>, pub defs: Vec<Definition>, pub fuse: u64, union: Vec<Lit> }

impl KeptFacts {
    pub fn new(bodies: Vec<Vec<Lit>>, defs: Vec<Definition>, fuse: u64) -> KeptFacts {
        let texts = bodies.iter().map(|b| text_of(b)).collect();
        let union = bodies.iter().flatten().cloned().collect();
        KeptFacts { bodies, texts, defs, fuse, union }
    }
}

/// What the kept facts mark at one position: its legal moves, and for each the kept facts (by index) that mark it.
pub struct At<G: Game> { pub moves: Vec<G::Move>, pub marks: Vec<Vec<u16>> }

/// The kept facts on each legal move of `s`, read as the player of the kept facts reads them (`player::Player`). An ended position has no move.
pub fn read_marks<G: Game + Placed>(kit: &Kit<G>, kept: &KeptFacts, s: &G::State) -> At<G> {
    let g = &kit.game;
    if g.outcome(s).is_some() { return At { moves: vec![], marks: vec![] }; }
    let moves = g.moves(s);
    if kept.bodies.is_empty() || moves.is_empty() { let n = moves.len(); return At { moves, marks: vec![vec![]; n] }; }
    let maker = RowMaker::new(kit, Some(&kept.union), &kept.defs, kept.fuse);
    let d = Decision::new(s.clone(), moves.clone(), None, 0, 0, 0);
    let mut at = maker.at(&d);
    let mut cut = 0u64;
    let marks = (0..moves.len()).map(|i| {
        let idx = FactIndex::from_facts(maker.option(&mut at, &d, i));
        (0..kept.bodies.len()).filter(|f| holds(&kept.bodies[*f], &idx, kept.fuse, &mut cut)).map(|f| f as u16).collect()
    }).collect();
    At { moves, marks }
}

/// The marks of the positions met, held by the key of the position (a function of the position, so holding them changes no answer).
pub struct Marks<'k, G: Game> { pub kit: &'k Kit<G>, pub kept: &'k KeptFacts, held: Mutex<HashMap<u64, Arc<At<G>>>> }

impl<'k, G: Game + Placed> Marks<'k, G> {
    pub fn new(kit: &'k Kit<G>, kept: &'k KeptFacts) -> Self { Marks { kit, kept, held: Mutex::new(HashMap::new()) } }
    pub fn at(&self, s: &G::State) -> Arc<At<G>> {
        let key = self.kit.game.key(s);
        if let Some(a) = self.held.lock().unwrap().get(&key) { return a.clone(); }
        let a = Arc::new(read_marks(self.kit, self.kept, s));
        self.held.lock().unwrap().insert(key, a.clone());
        a
    }
}

/// THE KIND `SpaceFacts` OF THE DOOR `Facts` (see the head).
pub struct SpaceFacts<'a, G: Game> { pub marks: &'a Marks<'a, G> }

impl<G: Game + Placed> Facts<G> for SpaceFacts<'_, G> {
    fn of(&self, _g: &G, s: &G::State, _deciding: Role) -> Vec<String> {
        let at = self.marks.at(s);
        let mut on = vec![false; self.marks.kept.texts.len()];
        for m in &at.marks { for f in m { on[*f as usize] = true; } }
        self.marks.kept.texts.iter().zip(&on).filter(|(_, x)| **x).map(|(t, _)| t.clone()).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the model

/// THE FITTED WEIGHTS (see THE ESTIMATE): `facts` the texts of the fact columns, `goals` the goals of the columns of what stands (none: no such columns), `w`
/// a row a column in the order of `columns()`, an entry a class.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceModel { pub facts: Vec<String>, pub goals: Vec<String>, pub w: Vec<[f64; 3]>, pub reading: &'static str }

const ALWAYS: &str = "always";
const FACT: &str = "fact";
const READING: &str = "# reading: ";

/// THE DOOR OF HOW A COLUMN OF THE TABLE IS READ BY THE ESTIMATE (Kaveh 2026-12-16: "this should be an abstract class"; "As should all modifications of this sort").
/// What stands in a move's column, for one goal, becomes a few named numbers of the model. `columns` names them in order; `read` is handed the standing items of
/// that goal, ours and theirs, and gives one value for each name. A kind is named in the estimate's file, so a file is always read by the kind it was fitted with.
/// WHO CALLS IT: `SpaceModel` only (the width, the names, `standing_x`); the stage `fit` is told which kind to fit.
pub trait ColumnReading: Send + Sync {
    fn name(&self) -> &'static str;
    fn columns(&self) -> &'static [&'static str];
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64>;
}

/// KIND, THE ONE USED: each item counts on its own, as its stake times the chance that it comes true, added up over the items of the goal for each side. So the
/// answer to ONE question moves the number by that item's stake, and the controller's worth of a question (the width its answer could take from a move's range)
/// follows the stake: the table ordered by stake, as Kaveh laid it out. An item whose stake was not asked counts nothing. The stake is itself read from the
/// estimate of the round before (the score at the line's end less the score today), so this column leans on the last turn of the crank.
pub struct StakeByChance;
/// KIND, KEPT AND NOT USED: the greatest chance among the items of the goal and how many there are, for each side (the first build of plan 88). WHY NOT: with
/// several items standing, the answer to one question changes neither number, so the controller's rule finds no question worth asking and calculates almost
/// nothing (traced 2026-12-16: a median of 145 questions open at the stop of 243 decisions, one run).
pub struct MostAndCount;

impl ColumnReading for StakeByChance {
    fn name(&self) -> &'static str { "stake by chance" }
    fn columns(&self) -> &'static [&'static str] { &["stake by chance ours", "stake by chance theirs"] }
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64> {
        let sum = |v: &[&Standing]| v.iter().map(|s| s.stake.unwrap_or(0.0) * s.chance).sum::<f64>();
        vec![sum(ours), sum(theirs)]
    }
}
impl ColumnReading for MostAndCount {
    fn name(&self) -> &'static str { "most and count" }
    fn columns(&self) -> &'static [&'static str] { &["most chance ours", "count ours", "most chance theirs", "count theirs"] }
    fn read(&self, ours: &[&Standing], theirs: &[&Standing]) -> Vec<f64> {
        let most = |v: &[&Standing]| v.iter().map(|s| s.chance).fold(0.0, f64::max);
        vec![most(ours), ours.len() as f64, most(theirs), theirs.len() as f64]
    }
}
/// The kinds, the one used first.
pub fn readings() -> [&'static dyn ColumnReading; 2] { [&StakeByChance, &MostAndCount] }
/// The kind of a name; None where no kind has it.
pub fn reading_of(name: &str) -> Option<&'static dyn ColumnReading> { readings().into_iter().find(|r| r.name() == name) }
const HEAD: &str = "# space estimate v1: a multinomial logit over win, draw, loss for the side that moves (draw the reference); a line a column: kind, name, weight win, weight draw, weight loss, a tab between";

impl SpaceModel {
    /// Every weight 0: the even spread.
    pub fn nothing(facts: Vec<String>, goals: Vec<String>) -> SpaceModel { SpaceModel::nothing_read(facts, goals, readings()[0]) }
    /// Every weight 0, with the columns of what stands read by the kind `reading`.
    pub fn nothing_read(facts: Vec<String>, goals: Vec<String>, reading: &'static dyn ColumnReading) -> SpaceModel { let mut m = SpaceModel { facts, goals, w: vec![], reading: reading.name() }; m.w = vec![[0.0; 3]; m.width()]; m }
    /// The kind that reads this model's columns of what stands.
    pub fn how_read(&self) -> &'static dyn ColumnReading { reading_of(self.reading).expect("a model is made only with the name of a kind") }
    pub fn width(&self) -> usize { 1 + self.facts.len() + self.how_read().columns().len() * self.goals.len() }
    /// The kind and the name of each column, in order: always, the facts, then the four columns of each goal.
    pub fn columns(&self) -> Vec<(&'static str, String)> {
        let mut c = vec![(ALWAYS, "-".to_string())];
        c.extend(self.facts.iter().map(|f| (FACT, f.clone())));
        for g in &self.goals { for k in self.how_read().columns() { c.push((*k, g.clone())); } }
        c
    }
    /// The spread for the side that moves, of a move whose columns other than always are `x` (column, value).
    pub fn spread(&self, x: &[(usize, f64)]) -> Wdl {
        let mut z = self.w[0];
        for (j, v) in x { for (k, zk) in z.iter_mut().enumerate() { *zk += self.w[*j][k] * v; } }
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let e = z.map(|v| (v - top).exp());
        let sum: f64 = e.iter().sum();
        Wdl { win: e[CLASS_WIN] / sum, draw: e[CLASS_DRAW] / sum, loss: e[CLASS_LOSS] / sum }
    }
    /// The columns of what stands in a move's column (see THE ESTIMATE); a column whose value is 0 is left out. An item of a goal the model has no column for is not read.
    pub fn standing_x(&self, standing: &[Standing]) -> Vec<(usize, f64)> {
        let (how, mut x) = (self.how_read(), vec![]);
        for (gi, goal) in self.goals.iter().enumerate() {
            let base = 1 + self.facts.len() + how.columns().len() * gi;
            let of = |ours: bool| -> Vec<&Standing> { standing.iter().filter(|s| s.ours == ours && &s.goal == goal).collect() };
            for (k, v) in how.read(&of(true), &of(false)).into_iter().enumerate() { if v != 0.0 { x.push((base + k, v)); } }
        }
        x
    }
    /// The text of the file: a head line, then a line a column.
    pub fn text(&self) -> String {
        let mut out = format!("{HEAD}\n{READING}{}\n", self.reading);
        for ((kind, name), w) in self.columns().iter().zip(&self.w) { out.push_str(&format!("{kind}\t{name}\t{}\t{}\t{}\n", w[0], w[1], w[2])); }
        out
    }
    /// The model a text gives; Err where a line is not a column or the columns are not in their order.
    pub fn of_text(text: &str) -> Result<SpaceModel, String> {
        let (mut facts, mut goals, mut w, mut kinds) = (vec![], vec![], vec![], vec![]);
        // a file with no line of the reading is one of the first build: the kind it was fitted with
        let named = text.lines().find_map(|l| l.strip_prefix(READING)).unwrap_or(MostAndCount.name());
        let how = reading_of(named.trim()).ok_or_else(|| format!("the estimate names a reading `{named}` that no kind has"))?;
        for (n, line) in text.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 { return Err(format!("estimate line {}: {} fields, 5 wanted", n + 1, f.len())); }
            let num = |i: usize| f[i].parse::<f64>().map_err(|e| format!("estimate line {}: the weight `{}`: {e}", n + 1, f[i]));
            w.push([num(2)?, num(3)?, num(4)?]);
            if f[0] == FACT { facts.push(f[1].to_string()); }
            if f[0] == how.columns()[0] { goals.push(f[1].to_string()); }
            kinds.push((f[0].to_string(), f[1].to_string()));
        }
        let m = SpaceModel { facts, goals, w, reading: how.name() };
        let want: Vec<(String, String)> = m.columns().into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        if want != kinds { return Err("the estimate's columns are not in their order (always, the facts, then the four columns of each goal)".into()); }
        Ok(m)
    }
    pub fn write(&self, path: &Path) -> Result<(), String> { std::fs::write(path, self.text()).map_err(|e| format!("{}: {e}", path.display())) }
    pub fn read(path: &Path) -> Result<SpaceModel, String> { SpaceModel::of_text(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?) }
    /// The print, a line a column: "column, weight win, weight draw, weight loss".
    pub fn lines(&self) -> Vec<String> {
        self.columns().iter().zip(&self.w).map(|((kind, name), w)| {
            let col = if *kind == ALWAYS { ALWAYS.to_string() } else { format!("{kind} `{name}`") };
            format!("{col}, {:+.4}, {:+.4}, {:+.4}", w[0], w[1], w[2])
        }).collect()
    }
}

/// For each kept fact (by its index), the model's column of it (None: the model has none). Err where a fact column of the model is not a kept fact.
pub fn column_map(model: &SpaceModel, kept: &KeptFacts) -> Result<Vec<Option<usize>>, String> {
    if let Some(f) = model.facts.iter().find(|f| !kept.texts.contains(f)) { return Err(format!("the estimate has a column for the fact `{f}`, which is not among the kept facts")); }
    Ok(kept.texts.iter().map(|t| model.facts.iter().position(|x| x == t).map(|f| 1 + f)).collect())
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the estimate

/// THE KIND `SpaceEstimate` OF THE DOOR `Estimate` (see THE ESTIMATE).
pub struct SpaceEstimate<'a, G: Game> { pub model: Arc<SpaceModel>, marks: &'a Marks<'a, G>, column: Vec<Option<usize>> }

impl<'a, G: Game + Placed> SpaceEstimate<'a, G> {
    /// Err where a fact column of the model is not among the kept facts the marks read.
    pub fn new(model: Arc<SpaceModel>, marks: &'a Marks<'a, G>) -> Result<Self, String> { let column = column_map(&model, marks.kept)?; Ok(SpaceEstimate { model, marks, column }) }
    fn facts_x(&self, marks: &[u16]) -> Vec<(usize, f64)> { marks.iter().filter_map(|f| self.column[*f as usize]).map(|c| (c, 1.0)).collect() }
    pub fn write(&self, path: &Path) -> Result<(), String> { self.model.write(path) }
    pub fn lines(&self) -> Vec<String> { self.model.lines() }
}

/// The expected score of a spread for the side it is of, win + draw / 2: the measure of the best move in `of_state` (the sum the aim `ToWin` makes, written
/// here because one piece calls no other door).
fn expected(w: &Wdl) -> f64 { w.win + w.draw / 2.0 }
/// A spread for the side that moves, said for the deciding side.
fn for_side(w: Wdl, mover: Role, deciding: Role) -> Wdl { if mover == deciding { w } else { Wdl { win: w.loss, draw: w.draw, loss: w.win } } }

/// The rules' class of an ended position for `side`, with all the weight on it.
pub fn of_outcome(o: &[i64], side: Role) -> Wdl {
    let mine = o.get(side).copied().unwrap_or(i64::MIN);
    match o.iter().enumerate().filter(|(r, _)| *r != side).map(|(_, x)| *x).max() {
        Some(t) if mine > t => Wdl { win: 1.0, draw: 0.0, loss: 0.0 },
        Some(t) if mine < t => Wdl { win: 0.0, draw: 0.0, loss: 1.0 },
        _ => Wdl { win: 0.0, draw: 1.0, loss: 0.0 },
    }
}

impl<G: Game + Placed> Estimate<G> for SpaceEstimate<'_, G> {
    fn name(&self) -> &'static str { "space logit" }
    fn of_move(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing], _senses: &[(&'static str, f64)]) -> Wdl {
        let at = self.marks.at(s);
        let mut x = at.moves.iter().position(|y| y == m).map(|i| self.facts_x(&at.marks[i])).unwrap_or_default();
        x.extend(self.model.standing_x(standing));
        for_side(self.model.spread(&x), g.turn(s), deciding)
    }
    fn of_state(&self, g: &G, s: &G::State, deciding: Role) -> Wdl {
        if let Some(o) = g.outcome(s) { return of_outcome(&o, deciding); }
        let at = self.marks.at(s);
        let mut best: Option<Wdl> = None;
        for marks in &at.marks {
            let w = self.model.spread(&self.facts_x(marks));
            if best.is_none_or(|b| expected(&w) > expected(&b)) { best = Some(w); }
        }
        for_side(best.unwrap_or_else(|| self.model.spread(&[])), g.turn(s), deciding)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the assembly and the mover

/// The goal "this move takes a unit". The door of a goal (`by_order::Goal`) owns what it reads, so it holds the game through a shared kit.
fn takes<G: Game + 'static>(kit: &Arc<Kit<G>>) -> Goal<G> where Kit<G>: Send + Sync {
    let k = kit.clone();
    Box::new(move |s: &G::State, m: &G::Move| !k.game.captured(s, m).is_empty())
}

/// THE NEAR GOAL OF THE PRODUCERS BY ORDER, BY ITS NAME (the goals come through a door, set by hand for now: ledger row 150; a change of how a piece does its
/// job is a kind: row 147). The door is the cycle's own `line::Goal` ("is the goal reached by this move"). KIND USED, `GOAL_KEEPS`: the move takes a unit and
/// comes out ahead by the exchange on the place it ends on, by the kit's table of worths (`line::TakesAUnitAndKeepsIt`, the exchange of layer 4, Lean's
/// exchange law). KIND KEPT AND NOT USED, `GOAL_TAKES`: the move takes a unit. WHY NOT: it posts every line that takes something, kept or not (read
/// 2026-12-16, one run: 2414 of 2964 items of ours were worth one point, and of 7112 questions about their items 7080 came back "still stands").
pub fn near_goal<G: Game + Placed + 'static>(kit: &Arc<Kit<G>>, name: &str) -> Goal<G> where Kit<G>: Send + Sync {
    if name == GOAL_TAKES { return takes(kit); }
    assert_eq!(name, GOAL_KEEPS, "no kind of near goal `{name}`");
    use super::line::Goal as Reached;
    let (k, how) = (kit.clone(), super::line::TakesAUnitAndKeepsIt::by_worth(kit.worth.clone()));
    Box::new(move |s: &G::State, m: &G::Move| how.reached(&k, s, m))
}

/// The kinds the assembly is made of where there is a choice, each by its name; the default is the kind used of each.
#[derive(Debug, Clone, PartialEq)]
pub struct Kinds { pub stake: String, pub goal: String }
impl Default for Kinds { fn default() -> Self { Kinds { stake: STAKES[0].into(), goal: GOAL_KEEPS.into() } } }

/// THE ASSEMBLY: two producers by order (one for each side) whose goal is "this move takes a unit", two producers of ends, the calculator `Both` routing each
/// item to the calculator of its kind, the facts and the estimate handed in, no senses, the clock `EvenShare`, the aim `ToWin`. `goals`: the kit the goal
/// doors read the game through.
/// The names of the kinds of stake the assembly can make, the one used first (`cs_workspace::stake`).
pub const STAKES: [&str; 2] = ["by balance", "by estimate"];
/// The balance of worth of a position for a side: the worth of its units less the worth of the others', by the kit's table of worths (a kind the table does
/// not name counts nothing; with no table every unit counts one).
pub fn balance<G: Game + Placed>(kit: &Kit<G>, s: &G::State, side: Role) -> f64 {
    let names = kit.game.kind_names();
    kit.game.cells(s).into_iter().map(|(owner, kind, _)| {
        let w = match &kit.worth { Some(t) => t.get(&names[kind as usize]).copied().unwrap_or(0) as f64, None => 1.0 };
        if owner == side { w } else { -w }
    }).sum()
}

pub fn parts<'a, G: Game + Placed + 'static>(goals: &Arc<Kit<G>>, facts: &'a dyn Facts<G>, estimate: &'a dyn Estimate<G>, l: &WsLimits, kinds: &Kinds) -> Parts<'a, G> where Kit<G>: Send + Sync {
    let (stake, goal) = (kinds.stake.as_str(), kinds.goal.as_str());
    let goal_name: &str = if goal == GOAL_TAKES { GOAL_TAKES } else { GOAL_KEEPS };
    let how: Box<dyn cs_workspace::Stake<G> + 'a> = if stake == STAKES[1] { Box::new(cs_workspace::stake::ByEstimate) }
        else { assert_eq!(stake, STAKES[0], "no kind of stake `{stake}`"); let k = goals.clone(); Box::new(cs_workspace::stake::ByBalance { balance: Box::new(move |s, side| balance(&k, s, side)) }) };
    let mut routes: Vec<(Vec<&'static str>, Box<dyn Calculator<G> + 'a>)> = vec![];
    routes.push((vec![BY_ORDER_FIRST, BY_ORDER_SECOND], Box::new(ByOrderCalculator::new(near_goal(goals, goal), l))));
    routes.push((vec![ENDS_FIRST, ENDS_SECOND], Box::new(EndsCalculator::new(GOAL_SHARED, l))));
    let mut producers: Vec<Box<dyn Producer<G> + 'a>> = vec![];
    producers.push(Box::new(ByOrderProducer::new(BY_ORDER_FIRST, goal_name, near_goal(goals, goal), 0, l)));
    producers.push(Box::new(ByOrderProducer::new(BY_ORDER_SECOND, goal_name, near_goal(goals, goal), 1, l)));
    producers.push(Box::new(EndsProducer::new(ENDS_FIRST, GOAL_WON, GOAL_SHARED, 0, l)));
    producers.push(Box::new(EndsProducer::new(ENDS_SECOND, GOAL_WON, GOAL_SHARED, 1, l)));
    Parts {
        producers,
        calculator: Box::new(Both { routes }),
        facts,
        estimate,
        stake: how,
        senses: vec![],
        clock: Box::new(EvenShare::new(l)),
        aim: Box::new(ToWin),
    }
}

/// THE KIND `SpaceMover` OF THE BONE `Mover`: at each position, `cs_workspace::decide` for the side to move over `parts`, with `Time { left: space_left, spent: 0,
/// played: the choices this seat made before }`. The parts are made afresh for each choice. The goal doors read the game through a kit of the mover's own
/// (made once by `make`), for the door of a goal must own what it reads; the facts are read through the kit the seat is given.
pub struct SpaceMover<G: Game> { pub model: Arc<SpaceModel>, pub kept: Arc<KeptFacts>, goals: Arc<Kit<G>>, ws: WsLimits, left: u64 }

impl<G: Game + Placed + 'static> SpaceMover<G> where Kit<G>: Send + Sync {
    /// Err where a fact column of the model is not among the kept facts.
    pub fn new(model: Arc<SpaceModel>, kept: Arc<KeptFacts>, make: &MakeKit<G>, ws: WsLimits, l: &Limits) -> Result<Self, String> {
        column_map(&model, &kept)?;
        Ok(SpaceMover { model, kept, goals: Arc::new(make()), ws, left: l.space_left })
    }
}

impl<G: Game + Placed + 'static> Mover<G> for SpaceMover<G> where Kit<G>: Send + Sync {
    fn name(&self) -> String { format!("the working space's decision over an estimate of {} columns", self.model.width()) }
    fn seat<'k>(&'k self, kit: &'k Kit<G>) -> Box<dyn Seat<G> + 'k> { Box::new(SpaceSeat { mover: self, marks: Marks::new(kit, &self.kept), played: Cell::new(0) }) }
}

struct SpaceSeat<'k, G: Game> { mover: &'k SpaceMover<G>, marks: Marks<'k, G>, played: Cell<u32> }

impl<G: Game + Placed + 'static> Seat<G> for SpaceSeat<'_, G> where Kit<G>: Send + Sync {
    fn choose(&self, state: &G::State, moves: &[G::Move], _salt: u64) -> usize {
        let m = self.mover;
        // the columns were matched when the mover was made
        let Ok(est) = SpaceEstimate::new(m.model.clone(), &self.marks) else { return 0 };
        let facts = SpaceFacts { marks: &self.marks };
        let mut p = parts(&m.goals, &facts, &est, &m.ws, &Kinds::default());
        let g = &self.marks.kit.game;
        let time = Time { left: m.left, spent: 0, played: self.played.get() };
        self.played.set(self.played.get() + 1);
        let d = decide(g, state, g.turn(state), &mut p, &time, &m.ws);
        moves.iter().position(|x| *x == d.played).unwrap_or(0)
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the loop

/// `f(i, kit)` for i in 0..n on `threads` threads, each with its own kit (the way the cycle's harnesses spread work); the results in the order of i.
fn spread_over<G: Game, T: Send>(make: &MakeKit<G>, n: usize, threads: usize, f: impl Fn(usize, &Arc<Kit<G>>) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.clamp(1, n.max(1))).map(|_| sc.spawn(|| {
            let k = Arc::new(make());
            let mut v = vec![];
            loop { let i = next.fetch_add(1, Ordering::Relaxed); if i >= n { break; } v.push((i, f(i, &k))); }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().expect("a worker of the working space's loop")).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn how_word(h: How) -> &'static str { match h { How::Calculated => "calculated", How::Estimated => "estimated", How::NotAsked => "not asked" } }
fn how_of(w: &str) -> How { match w { "calculated" => How::Calculated, "estimated" => How::Estimated, _ => How::NotAsked } }
fn stop_word(s: Stop) -> &'static str { match s { Stop::OneMove => "one move", Stop::Separated => "separated", Stop::NothingLeft => "nothing left", Stop::TimeRisk => "time" } }

/// The line of the log for one decision (see `play`).
fn decision_line<G: Game + StateText>(g: &G, gi: usize, d: &Decision<G>, dd: &cs_workspace::Decision<G>, at: &At<G>, facts: &[String]) -> String {
    let s = &d.state;
    let deciding = g.turn(s);
    let t = &dd.table;
    let names: Vec<String> = t.moves.iter().map(|m| g.move_name(s, m)).collect();
    let items: Vec<Value> = t.items.iter().map(|it| json!({
        "id": it.id, "side": if it.side == deciding { "ours" } else { "theirs" }, "goal": it.goal, "from": it.from,
        "line": line_names(g, s, it).split(' ').filter(|x| !x.is_empty()).collect::<Vec<_>>(), "stake": it.stake,
    })).collect();
    let columns: Vec<Value> = (0..t.moves.len()).map(|j| {
        let list = |against: bool| -> Vec<Value> {
            standing_rows(t, deciding, j, against).into_iter().map(|(i, st)| json!({ "item": t.items[i].id, "goal": st.goal, "ours": st.ours, "chance": st.chance, "how": how_word(st.how) })).collect()
        };
        let range: Vec<f64> = dd.ranges.get(j).map(|r| vec![r.low, r.high]).unwrap_or_default();
        let spread: Vec<f64> = dd.spreads.get(j).map(|w| vec![w.win, w.draw, w.loss]).unwrap_or_default();
        let holds: Vec<u16> = at.moves.iter().position(|m| *m == t.moves[j]).map(|i| at.marks[i].clone()).unwrap_or_default();
        json!({ "move": names[j], "range": range, "spread": spread, "against": list(true), "for": list(false), "holds": holds })
    }).collect();
    json!({
        "game": gi, "ply": d.ply, "position": g.state_text(s), "moves": names, "chosen": g.move_name(s, &dd.played), "stop": stop_word(dd.stop),
        "spent": dd.spent, "facts": facts, "items": items, "columns": columns,
    }).to_string()
}

/// What `play` counted.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlayCount { pub games: usize, pub decisions: usize, pub positions: u64, pub items: usize, pub stops: [usize; 4], pub seconds: f64, pub decision_seconds: f64 }

/// STAGE PLAY. For the first `games` games of the corpus, at EVERY position of the game in the order of play (both sides), `cs_workspace::decide` for the side to move over `parts` with the estimate
/// of `model`, `Time { left: l.space_left, spent: 0, played: the ply over the count of sides }`; one line of JSON a decision is written to `log`: the game (its
/// number in the corpus) and the ply, the position as the corpus words it, the legal moves by name, the move chosen, why it stopped, the positions spent, the
/// kept facts' texts, the items (side ours or theirs, goal, producer, line by move names, stake) and for every column its move, range, spread, standing list
/// taken against us and for us, and the kept facts (by index) that mark that move. On `threads` threads; the lines in the order of the games and plies.
#[allow(clippy::too_many_arguments)]
pub fn play<G>(corpus: &Corpus<G>, make: &MakeKit<G>, kept: &KeptFacts, model: &Arc<SpaceModel>, games: usize, log: &Path, l: &Limits, ws: &WsLimits, kinds: &Kinds, threads: usize, tag: &str) -> Result<PlayCount, String>
where G: Game + Placed + StateText + 'static, Kit<G>: Send + Sync, G::State: Send + Sync, G::Move: Send + Sync {
    let t0 = Instant::now();
    column_map(model, kept)?;
    let n = games.min(corpus.games.len());
    let per_game: Vec<Vec<(String, u64, Stop, usize, f64)>> = spread_over(make, n, threads, |gi, kit| {
        let marks = Marks::new(kit.as_ref(), kept);
        let est = SpaceEstimate::new(model.clone(), &marks).expect("the columns were matched before the threads");
        let facts = SpaceFacts { marks: &marks };
        let g = &kit.game;
        let sides = g.roles().len().max(1) as u32;
        let span = &corpus.games[gi];
        let mut out = vec![];
        // EVERY position of the game in the order of play, for both sides (Kaveh 2026-12-16: a sequence is gone over from its start, not sampled); the stage
        // `compare` and the stage `fit` use the ones the teacher's memory holds and count the rest.
        for d in corpus.decisions[span.from..span.to].iter() {
            let t = Instant::now();
            let mut p = parts(kit, &facts, &est, ws, kinds);
            let time = Time { left: l.space_left, spent: 0, played: d.ply / sides };
            let dd = decide(g, &d.state, g.turn(&d.state), &mut p, &time, ws);
            let at = marks.at(&d.state);
            out.push((decision_line(g, gi, d, &dd, &at, &kept.texts), dd.spent, dd.stop, dd.table.items.len(), t.elapsed().as_secs_f64()));
        }
        out
    });
    let mut c = PlayCount::default();
    let mut text = String::new();
    for v in &per_game {
        if !v.is_empty() { c.games += 1; }
        for (line, spent, stop, items, secs) in v {
            text.push_str(line);
            text.push('\n');
            c.decisions += 1;
            c.positions += spent;
            c.items += items;
            c.stops[match stop { Stop::OneMove => 0, Stop::Separated => 1, Stop::NothingLeft => 2, Stop::TimeRisk => 3 }] += 1;
            c.decision_seconds += secs;
        }
    }
    std::fs::write(log, text).map_err(|e| format!("{}: {e}", log.display()))?;
    c.seconds = t0.elapsed().as_secs_f64();
    let per = |x: f64| x / c.decisions.max(1) as f64;
    println!("OBS 88 {tag} play: {} games, {} decisions at every position of the games in the order of play; positions spent {} in all ({:.0} a decision); items in the tables {} in all ({:.1} a decision); stopped: one move {}, separated {}, nothing left {}, time {}; {:.1} s wall on {threads} threads, {:.1} s of decisions summed over the threads ({:.2} s a decision); the log {}",
        c.games, c.decisions, c.positions, per(c.positions as f64), c.items, per(c.items as f64), c.stops[0], c.stops[1], c.stops[2], c.stops[3], c.seconds, c.decision_seconds, per(c.decision_seconds), log.display());
    Ok(c)
}

/// One column of a logged decision, as `compare` and `fit` read it.
struct LoggedColumn { mv: String, against: Vec<Standing>, holds: Vec<usize> }
/// One logged decision, as `compare` and `fit` read it. `ours_first`: the first move of each item of ours.
struct Logged { game: usize, ply: u32, position: String, moves: Vec<String>, chosen: String, facts: Vec<String>, ours_first: Vec<String>, columns: Vec<LoggedColumn> }

fn logged(line: &str, n: usize) -> Result<Logged, String> {
    let v: Value = serde_json::from_str(line).map_err(|e| format!("log line {n}: {e}"))?;
    let bad = |what: &str| format!("log line {n}: no {what}");
    let text = |x: &Value, what: &str| x.as_str().map(str::to_string).ok_or_else(|| bad(what));
    let texts = |x: &Value, what: &str| -> Result<Vec<String>, String> { x.as_array().ok_or_else(|| bad(what))?.iter().map(|y| text(y, what)).collect() };
    let items = v["items"].as_array().ok_or_else(|| bad("items"))?;
    let ours_first = items.iter().filter(|it| it["side"] == "ours").filter_map(|it| it["line"].get(0).and_then(|x| x.as_str()).map(str::to_string)).collect();
    let mut columns = vec![];
    for c in v["columns"].as_array().ok_or_else(|| bad("columns"))? {
        let against = c["against"].as_array().ok_or_else(|| bad("against"))?.iter().map(|e| -> Result<Standing, String> { Ok(Standing {
            goal: text(&e["goal"], "goal")?, ours: e["ours"].as_bool().ok_or_else(|| bad("ours"))?,
            stake: e["item"].as_u64().and_then(|id| items.iter().find(|it| it["id"].as_u64() == Some(id))).and_then(|it| it["stake"].as_f64()),
            chance: e["chance"].as_f64().ok_or_else(|| bad("chance"))?, how: how_of(e["how"].as_str().unwrap_or("")),
        }) }).collect::<Result<Vec<_>, String>>()?;
        let holds = c["holds"].as_array().ok_or_else(|| bad("holds"))?.iter().map(|x| x.as_u64().map(|u| u as usize).ok_or_else(|| bad("holds"))).collect::<Result<Vec<_>, String>>()?;
        columns.push(LoggedColumn { mv: text(&c["move"], "move")?, against, holds });
    }
    Ok(Logged {
        game: v["game"].as_u64().ok_or_else(|| bad("game"))? as usize, ply: v["ply"].as_u64().ok_or_else(|| bad("ply"))? as u32,
        position: text(&v["position"], "position")?, moves: texts(&v["moves"], "moves")?, chosen: text(&v["chosen"], "chosen")?,
        facts: texts(&v["facts"], "facts")?, ours_first, columns,
    })
}

fn read_log(path: &Path) -> Result<Vec<Logged>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines().enumerate().filter(|(_, l)| !l.is_empty()).map(|(i, l)| logged(l, i + 1)).collect()
}

/// What `compare` counted (see `compare`).
#[derive(Debug, Default, Clone, Copy)]
pub struct CompareCount {
    pub decisions: usize, pub labelled: usize, pub accepted: usize, pub not_held: usize,
    pub best_wins: usize, pub opportunity_missed: usize,
    pub loses_by_line: usize, pub loses_by_bound: usize, pub threat_missed: usize, pub class_unknown: usize,
    pub seconds: f64,
}

/// STAGE COMPARE. Each logged decision beside the teacher; counts only, each with its denominator. ACCEPTED: the move chosen is one the corpus's labels accept
/// (the decision of that game and ply). Then, at a position the teacher's memory holds: A MISS OF THE OPPORTUNITY SIDE, the teacher's best move (its first
/// line) is in its class win and no item of ours has it as its first move; A MISS OF THE THREAT SIDE, the move chosen is in the teacher's class loss (by its
/// own line, or, outside the lines, by the teacher's last line) and no item of theirs stood in its column with chance above 0 in the list taken against us.
pub fn compare<G: Game>(corpus: &Corpus<G>, kit: &Kit<G>, log: &Path, teacher: &dyn ByText, l: &Limits, tag: &str) -> Result<CompareCount, String> {
    let t0 = Instant::now();
    let mut c = CompareCount::default();
    for d in read_log(log)? {
        c.decisions += 1;
        let labelled = corpus.games.get(d.game).and_then(|sp| corpus.decisions[sp.from..sp.to].iter().find(|x| x.ply == d.ply)).filter(|x| x.labelled());
        if let Some(dec) = labelled {
            c.labelled += 1;
            if dec.moves.iter().zip(dec.accepted()).any(|(m, a)| *a && kit.game.move_name(&dec.state, m) == d.chosen) { c.accepted += 1; }
        }
        let Some(lines) = teacher.told(&d.position).filter(|x| !x.is_empty()) else { c.not_held += 1; continue };
        let lines = &lines[..];
        let best = &lines[0];
        if class_of(best.expected, l) == CLASS_WIN {
            c.best_wins += 1;
            if !d.ours_first.iter().any(|f| *f == best.mv) { c.opportunity_missed += 1; }
        }
        // the class of the move chosen: its own line; outside the lines, no better than the last line, so losing where that line is
        let chosen = match lines.iter().find(|x| x.mv == d.chosen) {
            Some(x) => Some((class_of(x.expected, l), false)),
            None if lines.len() < d.moves.len() => lines.last().map(|x| class_of(x.expected, l)).filter(|k| *k == CLASS_LOSS).map(|k| (k, true)),
            None => None,
        };
        match chosen {
            None => c.class_unknown += 1,
            Some((CLASS_LOSS, by_bound)) => {
                if by_bound { c.loses_by_bound += 1 } else { c.loses_by_line += 1 }
                let threatened = d.columns.iter().find(|x| x.mv == d.chosen).is_some_and(|x| x.against.iter().any(|st| !st.ours && st.chance > 0.0));
                if !threatened { c.threat_missed += 1; }
            }
            Some(_) => {}
        }
    }
    c.seconds = t0.elapsed().as_secs_f64();
    println!("OBS 88 {tag} compare: {} decisions in the log; the move chosen is one the teacher's labels accept at {} of the {} decisions with a label; {} decisions at a position the teacher's memory does not hold (skipped below); {:.2} s",
        c.decisions, c.accepted, c.labelled, c.not_held, c.seconds);
    println!("OBS 88 {tag} compare: misses of the opportunity side: {} of the {} decisions where the teacher's best move is in its class win (expected score at or above {}) and no item of ours has it as its first move",
        c.opportunity_missed, c.best_wins, l.space_win_at);
    println!("OBS 88 {tag} compare: misses of the threat side: {} of the {} decisions where the move chosen is in the teacher's class loss (expected score at or below {}; {} by the move's own line, {} by the teacher's last line, the move being outside its lines) and no item of theirs stood in its column with chance above 0 (the list taken against us); the class of the move chosen is not known at {} decisions (outside the teacher's lines, its last line not in the class loss)",
        c.threat_missed, c.loses_by_line + c.loses_by_bound, l.space_loss_at, c.loses_by_line, c.loses_by_bound, c.class_unknown);
    Ok(c)
}

/// What a fit counted (`seed`, `fit`).
#[derive(Debug, Default, Clone, Copy)]
pub struct FitCount { pub positions: usize, pub not_held: usize, pub rows: usize, pub by_class: [usize; 3], pub columns: usize, pub steps: usize, pub loss: f64, pub seconds: f64 }

/// A row of the fit: the columns other than always as (column, value), and the class.
type Row = (Vec<(usize, f64)>, usize);

/// The classes with weights of their own; draw is the reference (its weights are 0).
const FREE: [usize; 2] = [CLASS_WIN, CLASS_LOSS];

/// THE FIT (see THE ESTIMATE): maximum likelihood with a ridge (`student_ridge`), Newton's method with halving (at most `student_steps` steps of at most
/// `space_halvings` halvings; it stops when no weight moves by more than `student_still`), the likelihood being concave. Returns the weights (a row a column of
/// `width`), the steps, and the mean negative log likelihood of a row at the end (nats; 0 with no row).
fn fit_logit(rows: &[Row], width: usize, l: &Limits) -> (Vec<[f64; 3]>, usize, f64) {
    let n = FREE.len() * width;
    let at = |s: usize, j: usize| s * width + j;
    let xs: Vec<Vec<(usize, f64)>> = rows.iter().map(|(x, _)| { let mut v = vec![(0usize, 1.0)]; v.extend(x.iter().cloned()); v }).collect();
    let chances = |th: &[f64], x: &[(usize, f64)]| -> [f64; 3] {
        let mut z = [0.0; 3];
        for (s, k) in FREE.iter().enumerate() { z[*k] = x.iter().map(|(j, v)| th[at(s, *j)] * v).sum(); }
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let e = z.map(|v| (v - top).exp());
        let sum: f64 = e.iter().sum();
        e.map(|v| v / sum)
    };
    let fit_of = |th: &[f64]| -> f64 { xs.iter().zip(rows).map(|(x, (_, y))| chances(th, x)[*y].max(f64::MIN_POSITIVE).ln()).sum::<f64>() };
    let like = |th: &[f64]| -> f64 { fit_of(th) - 0.5 * l.student_ridge * th.iter().map(|v| v * v).sum::<f64>() };
    let mut th = vec![0.0; n];
    let mut steps = 0;
    if !rows.is_empty() {
        let mut now = like(&th);
        for _ in 0..l.student_steps {
            steps += 1;
            let mut grad: Vec<f64> = th.iter().map(|v| -l.student_ridge * v).collect();
            let mut a = vec![vec![0.0; n]; n];
            for (i, row) in a.iter_mut().enumerate() { row[i] = l.student_ridge; }
            for (x, (_, y)) in xs.iter().zip(rows) {
                let p = chances(&th, x);
                for (s, k) in FREE.iter().enumerate() {
                    let gk = (if y == k { 1.0 } else { 0.0 }) - p[*k];
                    for (j, v) in x { grad[at(s, *j)] += gk * v; }
                    for (t, m) in FREE.iter().enumerate() {
                        let h = p[*k] * ((if k == m { 1.0 } else { 0.0 }) - p[*m]);
                        for (j, vj) in x { for (i, vi) in x { a[at(s, *j)][at(t, *i)] += h * vj * vi; } }
                    }
                }
            }
            let step = solve(a, &grad);
            let mut t = 1.0;
            let mut moved = false;
            for _ in 0..l.space_halvings {
                let next: Vec<f64> = th.iter().zip(&step).map(|(v, s)| v + t * s).collect();
                let ln = like(&next);
                if ln >= now { let far = step.iter().map(|s| (t * s).abs()).fold(0.0, f64::max); th = next; now = ln; moved = far > l.student_still; break; }
                t *= 0.5;
            }
            if !moved { break; }
        }
    }
    let mut w = vec![[0.0; 3]; width];
    for (j, wj) in w.iter_mut().enumerate() { for (s, k) in FREE.iter().enumerate() { wj[*k] = th[at(s, j)]; } }
    let loss = if rows.is_empty() { 0.0 } else { -fit_of(&th) / rows.len() as f64 };
    (w, steps, loss)
}

/// The model of `skeleton`'s columns fitted on `rows`, written to `out`, and the counts.
fn fit_and_write(mut skeleton: SpaceModel, rows: &[Row], out: &Path, l: &Limits, c: &mut FitCount) -> Result<SpaceModel, String> {
    let (w, steps, loss) = fit_logit(rows, skeleton.width(), l);
    skeleton.w = w;
    c.rows = rows.len();
    c.columns = skeleton.width();
    c.steps = steps;
    c.loss = loss;
    for r in rows { c.by_class[r.1] += 1; }
    skeleton.write(out)?;
    Ok(skeleton)
}

fn print_fit(tag: &str, stage: &str, m: &SpaceModel, c: &FitCount, l: &Limits, also: &str, out: &Path) {
    println!("OBS 88 {tag} {stage}: {} positions ({} not held by the teacher's memory, skipped); {} rows, a row a move the teacher scored ({} win, {} draw, {} loss by the thresholds {} and {} on its expected score); {} columns ({} kept facts, {} goals by {} columns of what stands, and always); {} steps of Newton's method; final loss {:.4} nats a row (the mean negative log likelihood); {:.2} s{also}; written {}",
        c.positions, c.not_held, c.rows, c.by_class[CLASS_WIN], c.by_class[CLASS_DRAW], c.by_class[CLASS_LOSS], l.space_win_at, l.space_loss_at, c.columns, m.facts.len(), m.goals.len(), m.how_read().columns().len(), c.steps, c.loss, c.seconds, out.display());
}

/// STAGE FIT. The estimate fitted again on a log: for each logged decision at a position the teacher's memory holds, a row for each move the teacher scored
/// that is a column of the decision: the kept facts that mark it and the columns of what stood in its column (the list taken against us), its class by the
/// teacher (see THE TARGET OF THE FIT). The columns: always, the log's kept facts, the four columns of each goal of `GOALS`. Written to `out`.
pub fn fit(log: &Path, teacher: &dyn ByText, reading: &'static dyn ColumnReading, out: &Path, l: &Limits, tag: &str) -> Result<(SpaceModel, FitCount), String> {
    let t0 = Instant::now();
    let logged = read_log(log)?;
    let facts = logged.first().map(|d| d.facts.clone()).unwrap_or_default();
    if let Some(d) = logged.iter().find(|d| d.facts != facts) { return Err(format!("the log names two lists of kept facts (game {}, ply {})", d.game, d.ply)); }
    let skeleton = SpaceModel::nothing_read(facts.clone(), GOALS.iter().map(|g| g.to_string()).collect(), reading);
    let mut c = FitCount::default();
    let mut rows: Vec<Row> = vec![];
    for d in &logged {
        c.positions += 1;
        let Some(lines) = teacher.told(&d.position).filter(|x| !x.is_empty()) else { c.not_held += 1; continue };
        for t in &lines {
            let Some(col) = d.columns.iter().find(|x| x.mv == t.mv) else { continue };
            if let Some(f) = col.holds.iter().find(|f| **f >= facts.len()) { return Err(format!("the log marks a fact {f} of {} (game {}, ply {})", facts.len(), d.game, d.ply)); }
            let mut x: Vec<(usize, f64)> = col.holds.iter().map(|f| (1 + f, 1.0)).collect();
            x.extend(skeleton.standing_x(&col.against));
            rows.push((x, class_of(t.expected, l)));
        }
    }
    let model = fit_and_write(skeleton, &rows, out, l, &mut c)?;
    c.seconds = t0.elapsed().as_secs_f64();
    print_fit(tag, "fit", &model, &c, l, "", out);
    Ok((model, c))
}

/// STAGE SEED. The first estimate, before any log: for each labelled position of the first `games` games of the corpus that the teacher's memory holds, a row
/// for each move the teacher scored: the kept facts that mark it, its class by the teacher. No columns of what stands. The facts are read on `threads` threads.
#[allow(clippy::too_many_arguments)]
pub fn seed<G>(corpus: &Corpus<G>, make: &MakeKit<G>, kept: &KeptFacts, teacher: &dyn ByText, games: usize, out: &Path, l: &Limits, threads: usize, tag: &str) -> Result<(SpaceModel, FitCount), String>
where G: Game + Placed + StateText + 'static, G::State: Send + Sync, G::Move: Send + Sync {
    let t0 = Instant::now();
    let n = games.min(corpus.games.len());
    let ids: Vec<usize> = corpus.games[..n].iter().flat_map(|sp| sp.from..sp.to).filter(|d| corpus.decisions[*d].labelled()).collect();
    let read: Vec<(String, Vec<String>, Vec<Vec<u16>>)> = spread_over(make, ids.len(), threads, |i, kit| {
        let d = &corpus.decisions[ids[i]];
        let at = read_marks(kit, kept, &d.state);
        (kit.game.state_text(&d.state), at.moves.iter().map(|m| kit.game.move_name(&d.state, m)).collect(), at.marks)
    });
    let s_read = t0.elapsed().as_secs_f64();
    let skeleton = SpaceModel::nothing(kept.texts.clone(), vec![]);
    let mut c = FitCount::default();
    let mut rows: Vec<Row> = vec![];
    for (text, names, marks) in &read {
        c.positions += 1;
        let Some(lines) = teacher.told(text).filter(|x| !x.is_empty()) else { c.not_held += 1; continue };
        for t in &lines {
            if let Some(i) = names.iter().position(|x| *x == t.mv) { rows.push((marks[i].iter().map(|f| (1 + *f as usize, 1.0)).collect(), class_of(t.expected, l))); }
        }
    }
    let model = fit_and_write(skeleton, &rows, out, l, &mut c)?;
    c.seconds = t0.elapsed().as_secs_f64();
    print_fit(tag, "seed", &model, &c, l, &format!(" ({s_read:.2} s reading the facts of {} games on {threads} threads)", n), out);
    Ok((model, c))
}

/// The positions of a log, as the corpus words them, in the log's order: what the teacher is asked on demand before the stages `compare` and `fit` read it.
pub fn positions_of(log: &Path) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
    text.lines().enumerate().filter(|(_, x)| !x.trim().is_empty()).map(|(n, x)| logged(x, n).map(|d| d.position)).collect()
}
