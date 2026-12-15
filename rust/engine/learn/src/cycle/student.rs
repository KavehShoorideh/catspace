//! PLAN 81 piece 3, THE STUDENT: A SMALL FITTED SCORER OF MOVES (Kaveh 2026-12-14: "Sure, small fitted scorer"; SYSTEM_SPEC 9, THE WHOLE CYCLE; ledger row 123).
//! METHOD, the standard one: a choice among alternatives by a conditional logit (McFadden 1974, "Conditional logit analysis of qualitative choice behavior"). Each
//! kept fact has one weight; the score of a move is the sum of the weights of the facts that mark it; the chance of a move is the exponential of its score over the
//! sum of those of all legal moves. The weights are fitted to the teacher's first move by maximum likelihood with a ridge, by Newton's method with halving (the
//! likelihood is concave, so the fit has one answer). The student PICKS the move of the greatest score; equal scores are settled by a hash of the seed, the decision
//! and the move, so that the order the game lists its moves in tells it nothing. It is RIGHT where its pick is a move the teacher accepts.
//! With no kept fact every score is equal and the pick is that hash: the student of nothing picks at random.
//! INTERFACE.
//!   `Design::of(corpus, decisions, kept) -> Result<Design, String>`: which kept facts mark each option of those decisions (read through `Candidate::read` on options).
//!   `fit(&design, limits) -> Student`; `Student::pick(&design, k, seed) -> usize`; `right(&design, &student, seed) -> Vec<bool>`.
//!   `StudentMeasure::new(readings, fitting decisions)`: `impl gate::Measure<Spot>`; it holds its own fitting games. `clock()`: what its scores cost.
//! Called by the gate (through `Measure`), by `propose` (the proposer fits its own student on its own games) and by the harness.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cs_game::placed::Placed;
use cs_game::Game;

use super::corpus::Corpus;
use super::limits::Limits;
use super::pattern::Readings;
use super::{fnv, Spot};
use crate::gate::{Candidate, GameOf, GameScore, Measure, Reading, Score};

/// For some decisions: the facts (by their index in `kept`) that mark each option. Decision `k` has the options `at[k].0 .. at[k].0 + at[k].1`; `at[k].2` is the
/// teacher's first move among them and `at[k].3` the decision's number in the corpus.
pub struct Design { pub facts: usize, start: Vec<u32>, active: Vec<u16>, pub at: Vec<(usize, usize, usize, u32)>, accepted: Vec<bool> }

impl Design {
    pub fn of<G: Game>(corpus: &Corpus<G>, decisions: &[u32], kept: &[&dyn Candidate<Spot>]) -> Result<Design, String> {
        let mut d = Design { facts: kept.len(), start: vec![0], active: vec![], at: vec![], accepted: vec![] };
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
}

pub struct Student { pub w: Vec<f64>, pub steps: usize }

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
fn solve(mut a: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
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

impl Student {
    /// The chance the student gives each option of decision `k` of the design.
    pub fn chances(&self, d: &Design, k: usize) -> Vec<f64> {
        let (from, n, _, _) = d.at[k];
        let s: Vec<f64> = (from..from + n).map(|o| d.facts_of(o).iter().map(|f| self.w[*f as usize]).sum()).collect();
        let top = s.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
        s.iter().map(|x| (x - top).exp() / z).collect()
    }
    /// The option the student picks at decision `k` of the design (an index among the decision's options).
    pub fn pick(&self, d: &Design, k: usize, seed: u64) -> usize {
        let (from, n, _, id) = d.at[k];
        let mut best = (f64::MIN, u64::MAX, 0usize);
        for i in 0..n {
            let s: f64 = d.facts_of(from + i).iter().map(|f| self.w[*f as usize]).sum();
            let mut b = seed.to_le_bytes().to_vec(); b.extend(id.to_le_bytes()); b.extend((i as u32).to_le_bytes());
            let h = fnv(&b);
            if s > best.0 || (s == best.0 && h < best.1) { best = (s, h, i); }
        }
        best.2
    }
}

/// Decision by decision of the design, whether the student's pick is a move the teacher accepts. With it, the picks.
pub fn right(d: &Design, s: &Student, seed: u64) -> (Vec<bool>, Vec<usize>) {
    let picks: Vec<usize> = (0..d.at.len()).map(|k| s.pick(d, k, seed)).collect();
    (picks.iter().enumerate().map(|(k, p)| d.accepted[d.at[k].0 + p]).collect(), picks)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ScoreClock { pub scores: u64, pub from_memory: u64, pub seconds: f64 }

/// THE MEASURE: the share of decisions on which the student that reads the kept facts picks a move the teacher accepts. It holds its own fitting decisions.
/// `ask_labels`: called with the decisions a score is about to read, before it reads them (PLAN 82 part A: a measure that makes its labels only when asked).
pub struct StudentMeasure<G: Game> { readings: Arc<Readings<G>>, fitting: Vec<u32>, key: String, limits: Limits, memory: Mutex<HashMap<String, Score>>, clock: Mutex<ScoreClock>, ask_labels: Option<Box<dyn Fn(&[u32]) + Send + Sync>> }

impl<G: Game + Placed + 'static> StudentMeasure<G> where G::State: Send + Sync, G::Move: Send + Sync {
    pub fn new(readings: &Arc<Readings<G>>, fitting: Vec<u32>, limits: Limits) -> Self {
        let ids: Vec<String> = fitting.iter().map(|d| d.to_string()).collect();
        let key = cs_rep::sha::sha256_hex(format!("student measure v1: conditional logit on the teacher's first move, ridge {}, steps {}, still {}; right = the pick is accepted\ncorpus {}\nfitting {}", limits.student_ridge, limits.student_steps, limits.student_still, readings.corpus.key, ids.join(",")).as_bytes());
        StudentMeasure { readings: readings.clone(), fitting, key, limits, memory: Mutex::new(HashMap::new()), clock: Mutex::new(ScoreClock::default()), ask_labels: None }
    }
    /// The measure with a maker of labels: it is called with the decisions about to be read.
    pub fn with_labels(mut self, ask: Box<dyn Fn(&[u32]) + Send + Sync>) -> Self { self.ask_labels = Some(ask); self }
    fn labels_for(&self, decisions: &[u32]) { if let Some(ask) = &self.ask_labels { ask(decisions); } }
    pub fn clock(&self) -> ScoreClock { *self.clock.lock().unwrap() }
    /// The student fitted on the measure's own games with `kept`.
    pub fn student(&self, kept: &[&dyn Candidate<Spot>]) -> Result<Student, String> { self.labels_for(&self.fitting); Ok(fit(&Design::of(&self.readings.corpus, &self.fitting, kept)?, &self.limits)) }
    /// (right, of) on some decisions for the student fitted with `kept` (a report for a reader; no proposer is handed it).
    pub fn share(&self, kept: &[&dyn Candidate<Spot>], decisions: &[u32], seed: u64) -> Result<(u64, u64), String> {
        let s = self.student(kept)?;
        self.labels_for(decisions);
        let (r, _) = right(&Design::of(&self.readings.corpus, decisions, kept)?, &s, seed);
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
        let (r, _) = right(&Design::of(&self.readings.corpus, &decisions, kept)?, &student, seed);
        let mut at = 0;
        let score = Score { by_game: games.iter().map(|g| { let n = g.positions.len(); at += n; GameScore { game: g.id.clone(), right: r[at - n..at].to_vec() } }).collect() };
        self.memory.lock().unwrap().insert(memo, score.clone());
        let mut c = self.clock.lock().unwrap(); c.scores += 1; c.seconds += t0.elapsed().as_secs_f64();
        Ok(score)
    }
}
