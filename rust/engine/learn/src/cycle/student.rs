//! PLAN 81 piece 3, THE STUDENT: A SMALL FITTED SCORER OF MOVES (Kaveh 2026-12-14: "Sure, small fitted scorer"; SYSTEM_SPEC 9, THE WHOLE CYCLE; ledger row 123).
//! METHOD, the standard one: a choice among alternatives by a conditional logit (McFadden 1974, "Conditional logit analysis of qualitative choice behavior"). Each
//! kept fact has one weight; the score of a move is the sum of the weights of the facts that mark it; the chance of a move is the exponential of its score over the
//! sum of those of all legal moves. The weights are fitted to the teacher's first move by maximum likelihood with a ridge, by Newton's method with halving (the
//! likelihood is concave, so the fit has one answer). The student PICKS the move of the greatest score; equal scores are settled by a hash of the seed, the decision
//! and the move, so that the order the game lists its moves in tells it nothing. It is RIGHT where its pick is a move the teacher accepts.
//! With no kept fact every score is equal and the pick is that hash: the student of nothing picks at random.
//! INTERFACE.
//!   `Design::of(corpus, decisions, kept) -> Result<Design, String>`: which kept facts mark each option of those decisions (read through `Candidate::read` on options).
//!   THE BONE `Reader` (PLAN 85): `Reader::fit(&design, limits) -> Arc<dyn Fitted>`; `Fitted::scores(&[Seen]) -> Vec<f64>` the options of one decision. The kind
//!       built: `SumOfWeights`, whose fitted form is `Student` (`fit(&design, limits) -> Student`, the method above).
//!   `pick(&fitted, &design, k, seed) -> usize`; `chances(&fitted, &design, k)`; `right(&design, &fitted, seed) -> (Vec<bool>, picks)`: the same for every kind.
//!   `StudentMeasure::new(readings, fitting decisions)` the measure of `SumOfWeights`, `of_reader(reader, ...)` of any kind: `impl gate::Measure<Spot>`; it
//!       holds its own fitting games. `clock()`: what its scores cost.
//! Called by the gate (through `Measure`), by `propose` (the proposer fits its own student on its own games) and by the harness.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cs_game::placed::Placed;
use cs_game::{Game, Sym};

use super::corpus::Corpus;
use super::limits::Limits;
use super::pattern::Readings;
use super::{fnv, Spot};
use crate::gate::{Candidate, GameOf, GameScore, Measure, Reading, Score};

/// For some decisions: the facts (by their index in `kept`) that mark each option. Decision `k` has the options `at[k].0 .. at[k].0 + at[k].1`; `at[k].2` is the
/// teacher's first move among them and `at[k].3` the decision's number in the corpus.
/// PLAN 87: `bound`, where a source gave it (`bind`): the instances of the facts on each option with what they bound to; option `o` has `bound[bound_start[o] .. bound_start[o + 1]]`.
pub struct Design { pub facts: usize, start: Vec<u32>, active: Vec<u16>, pub at: Vec<(usize, usize, usize, u32)>, accepted: Vec<bool>, bound: Vec<Instance>, bound_start: Vec<u32> }

impl Design {
    pub fn of<G: Game>(corpus: &Corpus<G>, decisions: &[u32], kept: &[&dyn Candidate<Spot>]) -> Result<Design, String> {
        let mut d = Design { facts: kept.len(), start: vec![0], active: vec![], at: vec![], accepted: vec![], bound: vec![], bound_start: vec![] };
        for &k in decisions {
            let dec = corpus.decisions.get(k as usize).ok_or_else(|| format!("no decision {k}"))?;
            d.at.push((d.start.len() - 1, dec.moves.len(), dec.best(), k));
            for i in 0..dec.moves.len() {
                for (f, c) in kept.iter().enumerate() { if let Reading::Value(_) = c.read(&Spot { decision: k, option: Some(i as u16) })? { d.active.push(f as u16); } }
                d.start.push(d.active.len() as u32);
                d.accepted.push(dec.accepted()[i]);
            }
        }
        Ok(d)
    }
    fn facts_of(&self, option: usize) -> &[u16] { &self.active[self.start[option] as usize..self.start[option + 1] as usize] }
    /// What a reader is handed of the options of decision `k` of the design.
    pub fn seen(&self, k: usize) -> Vec<Seen<'_>> { let (from, n, _, _) = self.at[k]; (from..from + n).map(|o| Seen { facts: self.facts_of(o), bound: self.bound_of(o) }).collect() }
    /// The instances on an option (empty where no source bound the design).
    pub fn bound_of(&self, option: usize) -> &[Instance] { if self.bound_start.is_empty() { &[] } else { &self.bound[self.bound_start[option] as usize..self.bound_start[option + 1] as usize] } }
    /// How many options the design holds.
    pub fn options(&self) -> usize { self.start.len() - 1 }
    /// PLAN 87: FILL WHAT THE FACTS BOUND TO: for each option of the design, in its order, the instances there (`pattern::Readings::instances` gives them for the
    /// design's decisions and the kept facts' bodies).
    pub fn bind(&mut self, per_option: Vec<Vec<(u16, Vec<(Sym, Sym)>)>>) -> Result<(), String> {
        if per_option.len() != self.options() { return Err(format!("{} options bound, the design holds {}", per_option.len(), self.options())); }
        self.bound.clear();
        self.bound_start = vec![0];
        for o in per_option { self.bound.extend(o.into_iter().map(|(fact, bound)| Instance { fact, bound })); self.bound_start.push(self.bound.len() as u32); }
        Ok(())
    }
    /// The same decisions with `more[o]` added to the facts of option `o` (indices at or above `self.facts`, ascending), `facts` in all: how a kind of reader
    /// that makes columns of its own (from what was bound) hands them to the one fit.
    pub fn with_more(&self, more: &[Vec<u16>], facts: usize) -> Design {
        let mut d = Design { facts, start: vec![0], active: vec![], at: self.at.clone(), accepted: self.accepted.clone(), bound: vec![], bound_start: vec![] };
        for o in 0..self.options() { d.active.extend_from_slice(self.facts_of(o)); d.active.extend_from_slice(&more[o]); d.start.push(d.active.len() as u32); }
        d
    }
}

/// ONE INSTANCE OF A FACT ON A MOVE: the fact (its index among the kept ones) and what its placeholders were bound to there (an owner, a kind, a place).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Instance { pub fact: u16, pub bound: Vec<(Sym, Sym)> }

/// WHAT A READER IS HANDED OF ONE OPTION. `facts`: the kept facts that mark it, by index, ascending. `bound`: their instances with what they bound to.
/// PLAN 87: filled where the design was bound (`Design::bind`, from `pattern::Readings::instances`); empty where it was not (the measures of the gate and the
/// player do not bind yet, said so). The kind that reads it: `bound::SumByWhatWasBound`.
#[derive(Clone, Copy)]
pub struct Seen<'a> { pub facts: &'a [u16], pub bound: &'a [Instance] }

/// THE BONE `READER` (PLAN 85; the table is at the head of `cycle/mod.rs`). The question: given the facts on each move, how good is each move?
/// A KIND OF READER is fitted on a design and gives a `Fitted`; a `Fitted` scores the options of one decision. The pick, the chances and the share right are
/// the same for every kind (`pick`, `chances`, `right` below): the greatest score, equal scores settled by a hash.
/// TO ADD A KIND (trees over the facts, pairs, a network in the learning): write a struct, `impl Reader` and `impl Fitted`; hand it to `StudentMeasure::with_reader`
/// and to the proposer. `may_play`: whether a decision may read it (Kaveh 2026-10-20, 2026-12-07: the decision is interpretable and reads no network); a
/// player refuses a kind that says no.
pub trait Reader: Send + Sync {
    /// Its name and everything its fit depends on, as the text a measure is keyed by.
    fn card(&self, l: &Limits) -> String;
    fn may_play(&self) -> bool;
    fn fit(&self, d: &Design, l: &Limits) -> Arc<dyn Fitted>;
}
pub trait Fitted: Send + Sync {
    /// The score of each option of one decision.
    fn scores(&self, options: &[Seen]) -> Vec<f64>;
    fn may_play(&self) -> bool;
    /// One weight a kept fact, where the kind has such (for the printed list of what was kept).
    fn weights(&self) -> Option<&[f64]> { None }
}

/// The chance a fitted reader gives each option of decision `k` of the design (the exponential of the score over the sum of those of all options).
pub fn chances(f: &dyn Fitted, d: &Design, k: usize) -> Vec<f64> {
    let s = f.scores(&d.seen(k));
    let top = s.iter().cloned().fold(f64::MIN, f64::max);
    let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
    s.iter().map(|x| (x - top).exp() / z).collect()
}
/// The option a fitted reader picks at decision `k` of the design (an index among the decision's options).
pub fn pick(f: &dyn Fitted, d: &Design, k: usize, seed: u64) -> usize {
    let (_, n, _, id) = d.at[k];
    let s = f.scores(&d.seen(k));
    let mut best = (f64::MIN, u64::MAX, 0usize);
    for i in 0..n {
        let mut b = seed.to_le_bytes().to_vec(); b.extend(id.to_le_bytes()); b.extend((i as u32).to_le_bytes());
        let h = fnv(&b);
        if s[i] > best.0 || (s[i] == best.0 && h < best.1) { best = (s[i], h, i); }
    }
    best.2
}

/// KIND OF READER: THE SUM OF ONE WEIGHT A FACT (the conditional logit at the head of this file). It may play: its score is a sum a person can read.
#[derive(Clone, Copy, Debug, Default)]
pub struct SumOfWeights;
impl Reader for SumOfWeights {
    fn card(&self, l: &Limits) -> String { format!("student measure v1: conditional logit on the teacher's first move, ridge {}, steps {}, still {}; right = the pick is accepted", l.student_ridge, l.student_steps, l.student_still) }
    fn may_play(&self) -> bool { true }
    fn fit(&self, d: &Design, l: &Limits) -> Arc<dyn Fitted> { Arc::new(fit(d, l)) }
}

pub struct Student { pub w: Vec<f64>, pub steps: usize }
impl Fitted for Student {
    fn scores(&self, options: &[Seen]) -> Vec<f64> { options.iter().map(|o| o.facts.iter().map(|f| self.w[*f as usize]).sum()).collect() }
    fn may_play(&self) -> bool { true }
    fn weights(&self) -> Option<&[f64]> { Some(&self.w) }
}

/// The log likelihood of the teacher's first moves under `w`, less the ridge.
fn likelihood(d: &Design, w: &[f64], ridge: f64) -> f64 {
    let mut l = 0.0;
    for &(from, n, best, _) in &d.at {
        let s: Vec<f64> = (from..from + n).map(|o| d.facts_of(o).iter().map(|f| w[*f as usize]).sum()).collect();
        let top = s.iter().cloned().fold(f64::MIN, f64::max);
        l += s[best] - top - s.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
    }
    l - 0.5 * ridge * w.iter().map(|x| x * x).sum::<f64>()
}

/// `a x = b` for a symmetric positive definite `a` (Cholesky). `a` is consumed.
pub(super) fn solve(mut a: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    for j in 0..n {
        for k in 0..j { let v = a[j][k]; for i in j..n { a[i][j] -= a[i][k] * v; } }
        let p = a[j][j].max(1e-12).sqrt();
        for row in a.iter_mut().skip(j) { row[j] /= p; }
    }
    let mut y = b.to_vec();
    for i in 0..n { for k in 0..i { y[i] -= a[i][k] * y[k]; } y[i] /= a[i][i]; }
    for i in (0..n).rev() { for k in i + 1..n { y[i] -= a[k][i] * y[k]; } y[i] /= a[i][i]; }
    y
}

pub fn fit(d: &Design, l: &Limits) -> Student {
    let f = d.facts;
    let mut w = vec![0.0; f];
    if f == 0 { return Student { w, steps: 0 }; }
    let mut now = likelihood(d, &w, l.student_ridge);
    let mut steps = 0;
    for _ in 0..l.student_steps {
        steps += 1;
        let mut grad: Vec<f64> = w.iter().map(|x| -l.student_ridge * x).collect();
        let mut a = vec![vec![0.0; f]; f];
        for (i, row) in a.iter_mut().enumerate() { row[i] = l.student_ridge; }
        let mut mean = vec![0.0; f];
        for &(from, n, best, _) in &d.at {
            let s: Vec<f64> = (from..from + n).map(|o| d.facts_of(o).iter().map(|k| w[*k as usize]).sum()).collect();
            let top = s.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
            for k in d.facts_of(from + best) { grad[*k as usize] += 1.0; }
            let mut touched: Vec<u16> = vec![];
            for (i, o) in (from..from + n).enumerate() {
                let p = (s[i] - top).exp() / z;
                let fs = d.facts_of(o);
                for x in fs { if mean[*x as usize] == 0.0 { touched.push(*x); } mean[*x as usize] += p; grad[*x as usize] -= p; }
                for x in fs { for y in fs { a[*x as usize][*y as usize] += p; } }
            }
            for x in &touched { for y in &touched { a[*x as usize][*y as usize] -= mean[*x as usize] * mean[*y as usize]; } }
            for x in touched { mean[x as usize] = 0.0; }
        }
        let step = solve(a, &grad);
        let mut t = 1.0;
        let mut moved = false;
        for _ in 0..20 {
            let next: Vec<f64> = w.iter().zip(&step).map(|(x, s)| x + t * s).collect();
            let ln = likelihood(d, &next, l.student_ridge);
            if ln >= now { let far = step.iter().map(|s| (t * s).abs()).fold(0.0, f64::max); w = next; now = ln; moved = far > l.student_still; break; }
            t *= 0.5;
        }
        if !moved { break; }
    }
    Student { w, steps }
}

/// Decision by decision of the design, whether the student's pick is a move the teacher accepts. With it, the picks.
pub fn right(d: &Design, s: &dyn Fitted, seed: u64) -> (Vec<bool>, Vec<usize>) {
    let picks: Vec<usize> = (0..d.at.len()).map(|k| pick(s, d, k, seed)).collect();
    (picks.iter().enumerate().map(|(k, p)| d.accepted[d.at[k].0 + p]).collect(), picks)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ScoreClock { pub scores: u64, pub from_memory: u64, pub seconds: f64 }

/// THE MEASURE: the share of decisions on which the student that reads the kept facts picks a move the teacher accepts. It holds its own fitting decisions.
/// `ask_labels`: called with the decisions a score is about to read, before it reads them (PLAN 82 part A: a measure that makes its labels only when asked).
pub struct StudentMeasure<G: Game> { readings: Arc<Readings<G>>, reader: Arc<dyn Reader>, fitting: Vec<u32>, key: String, limits: Limits, memory: Mutex<HashMap<String, Score>>, clock: Mutex<ScoreClock>, ask_labels: Option<Box<dyn Fn(&[u32]) + Send + Sync>> }

impl<G: Game + Placed + 'static> StudentMeasure<G> where G::State: Send + Sync, G::Move: Send + Sync {
    /// The measure of the reader `SumOfWeights`.
    pub fn new(readings: &Arc<Readings<G>>, fitting: Vec<u32>, limits: Limits) -> Self { Self::of_reader(Arc::new(SumOfWeights), readings, fitting, limits) }
    /// The measure of any kind of reader. Its key says the reader's card, so a verdict under one kind is never read as a verdict under another.
    pub fn of_reader(reader: Arc<dyn Reader>, readings: &Arc<Readings<G>>, fitting: Vec<u32>, limits: Limits) -> Self {
        let ids: Vec<String> = fitting.iter().map(|d| d.to_string()).collect();
        let key = cs_rep::sha::sha256_hex(format!("{}\ncorpus {}\nfitting {}", reader.card(&limits), readings.corpus.key, ids.join(",")).as_bytes());
        StudentMeasure { readings: readings.clone(), reader, fitting, key, limits, memory: Mutex::new(HashMap::new()), clock: Mutex::new(ScoreClock::default()), ask_labels: None }
    }
    pub fn reader(&self) -> Arc<dyn Reader> { self.reader.clone() }
    /// The measure with a maker of labels: it is called with the decisions about to be read.
    pub fn with_labels(mut self, ask: Box<dyn Fn(&[u32]) + Send + Sync>) -> Self { self.ask_labels = Some(ask); self }
    fn labels_for(&self, decisions: &[u32]) { if let Some(ask) = &self.ask_labels { ask(decisions); } }
    pub fn clock(&self) -> ScoreClock { *self.clock.lock().unwrap() }
    /// The student fitted on the measure's own games with `kept`.
    pub fn student(&self, kept: &[&dyn Candidate<Spot>]) -> Result<Arc<dyn Fitted>, String> { self.labels_for(&self.fitting); Ok(self.reader.fit(&Design::of(&self.readings.corpus, &self.fitting, kept)?, &self.limits)) }
    /// (right, of) on some decisions for the student fitted with `kept` (a report for a reader; no proposer is handed it).
    pub fn share(&self, kept: &[&dyn Candidate<Spot>], decisions: &[u32], seed: u64) -> Result<(u64, u64), String> {
        let s = self.student(kept)?;
        self.labels_for(decisions);
        let (r, _) = right(&Design::of(&self.readings.corpus, decisions, kept)?, s.as_ref(), seed);
        Ok((r.iter().filter(|x| **x).count() as u64, r.len() as u64))
    }
}

impl<G: Game + Placed + 'static> Measure<Spot> for StudentMeasure<G> where G::State: Send + Sync, G::Move: Send + Sync {
    fn key(&self) -> String { self.key.clone() }
    fn score(&self, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], seed: u64) -> Result<Score, String> {
        let t0 = std::time::Instant::now();
        let mut text = format!("{seed}\n");
        for c in kept { text.push_str(&c.key()); text.push('\n'); }
        for g in games { text.push_str(&g.id); text.push(' '); }
        let memo = cs_rep::sha::sha256_hex(text.as_bytes());
        if let Some(s) = self.memory.lock().unwrap().get(&memo) { let mut c = self.clock.lock().unwrap(); c.scores += 1; c.from_memory += 1; c.seconds += t0.elapsed().as_secs_f64(); return Ok(s.clone()); }
        let mut decisions = vec![];
        for g in games { for s in &g.positions { if s.option.is_some() { return Err(format!("game `{}`: the measure scores whole decisions, not one option", g.id)); } decisions.push(s.decision); } }
        let student = self.student(kept)?;
        self.labels_for(&decisions);
        let (r, _) = right(&Design::of(&self.readings.corpus, &decisions, kept)?, student.as_ref(), seed);
        let mut at = 0;
        let score = Score { by_game: games.iter().map(|g| { let n = g.positions.len(); at += n; GameScore { game: g.id.clone(), right: r[at - n..at].to_vec() } }).collect() };
        self.memory.lock().unwrap().insert(memo, score.clone());
        let mut c = self.clock.lock().unwrap(); c.scores += 1; c.seconds += t0.elapsed().as_secs_f64();
        Ok(score)
    }
}
