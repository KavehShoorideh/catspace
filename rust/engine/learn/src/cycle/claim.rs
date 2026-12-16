//! PLAN 86, THE NINTH BONE: A CLAIM (SYSTEM_SPEC 9, "A CLAIM IS A FACT JOINED TO WHAT FOLLOWS, WITH A COUNT BEHIND IT"; ledger row 138; piece: the sleep).
//! Kaveh 2026-12-15: "What about claims? Any room for claims here? Kind of like facts"; "Maybe more probabilistic"; "I like this"; "Make it happen".
//! AN EXPERIMENT ON A BRANCH: no decision reads anything here. Game-free.
//!
//! IN PLAIN WORDS. A FACT says something is true of a move now ("this move takes a unit nothing guards"); the board settles it at once. A CLAIM says what
//! FOLLOWS, how likely, and what is at stake ("after such a move the mover is a unit up once the line is quiet, so many times in ten"); only reading on or
//! playing settles it, so it can fail. Until now a kept fact had one fitted weight, which names no outcome and no chance (SYSTEM_SPEC 9, "A KEPT FACT IS NOT
//! YET A CLAIM"). Here a kept fact is joined to: an OUTCOME read at the end of the forced line after the move (the reader of plan 83 and its stop quiet for both
//! sides, plan 84), a COUNT of how often each outcome followed in records, and the STAKE of each outcome.
//!
//! THE METHODS, the standard ones, named:
//!   A CLAIM'S SPREAD: counts with a prior (the Dirichlet-multinomial model; for two outcomes the Beta-Binomial). The chance of an outcome is
//!       (its count + strength x the base rate) / (all counts + strength): a claim seen a few times stays near the base rate, one seen often says its own count.
//!       THE STRENGTH IS NOT A HAND NUMBER: it is the one that makes the counts of all the claims most likely (empirical Bayes, the marginal likelihood of the
//!       Dirichlet-multinomial; Efron and Morris 1973 is the classical use). How sure: the standard deviation of that chance under the model.
//!   SEVERAL CLAIMS ON ONE MOVE are not independent, so their chances are not multiplied. They are combined by a fitted model of the outcome given WHICH facts
//!       mark the move: multinomial logistic regression (one weight a fact and an outcome, a ridge, Newton's method). It is the student's own form (a log-linear
//!       model over the facts), aimed at what happened after the move in place of what the teacher would play.
//!   A MOVE'S SCORE BY ITS CLAIMS: the expected stake, the sum over outcomes of chance x stake (SYSTEM_SPEC 11: the order of the reading is stake x weight).
//!   WHETHER A CLAIM IS TO BE BELIEVED: calibration on games it was not counted on. The Brier score (Brier 1950), and its skill against the base rate; the
//!       reliability table (of the moves it gave a chance near p, the share on which the outcome came).
//! A LIMIT, said: the counts are of moves PEOPLE PLAYED. A person plays a move for reasons the facts do not hold, so a count is of "such a move, when a person
//! chose it", not of "such a move".
//!
//! THE INTERFACE, written before the bodies.
//!   `Outcomes<G>`   THE DOOR OF WHAT FOLLOWS: `classes()` the outcomes by name, `stakes()` what each is worth to the owner of the line, `of(kit, start, end,
//!                   owner) -> usize` which one came between two positions. Kind: `UnitsBy` (the owner's units less the others' fell, stayed, rose; each unit one).
//!   `follow_all(corpus, text, make, doors, outcomes, most_plies, threads) -> (Followed, FollowClock)`: for every decision of the corpus, the move the RECORD played
//!                   there and the outcome at the end of its forced line (`line::follow` with the doors given). `text` is the text the corpus was read from.
//!   `Tally::of(design, followed, classes)`: for the decisions of a design, the outcomes over all moves played (the base) and over those each fact marks.
//!   `Tally::strength()` the prior's strength by empirical Bayes; `Tally::spread(fact, strength) -> Vec<f64>`; `Tally::sd(fact, class, strength) -> f64`.
//!   `ByClaims { followed, stakes, classes }`: A KIND OF `student::Reader`. Fitted on a design it is an `OutcomeModel`: `spread(facts) -> Vec<f64>` the chance of each
//!                   outcome for a move those facts mark; its score of a move is the expected stake. It may play: a weight a fact and an outcome is readable.
//!   `brier(predicted, came) -> f64`.
//! Called by the harness (`tests/cycle_81.rs`, `the_claims`).
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cs_game::Game;

use super::corpus::{Corpus, Kit, MakeKit};
use super::limits::Limits;
use super::line::{follow, Card, Doors};
use super::student::{solve, Design, Fitted, Reader, Seen};

pub trait Outcomes<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    fn classes(&self) -> Vec<&'static str>;
    /// What each outcome is worth to the owner of the line, in the unit the kind counts in.
    fn stakes(&self) -> Vec<f64>;
    fn of(&self, kit: &Kit<G>, start: &G::State, end: &G::State, owner: usize) -> usize;
}

/// KIND OF OUTCOME: the owner's count of units less the other sides', at the end against the start: fell, the same, rose. Every unit counts one.
pub struct UnitsBy;
impl<G: Game> Outcomes<G> for UnitsBy {
    fn card(&self) -> Card { Card { name: "units_by", method: "none: the event of plan 82 part B read three ways", numbers: "stakes -1, 0, +1: a unit, each counted as one".into(), cost: "nothing" } }
    fn classes(&self) -> Vec<&'static str> { vec!["fell", "the same", "rose"] }
    fn stakes(&self) -> Vec<f64> { vec![-1.0, 0.0, 1.0] }
    fn of(&self, kit: &Kit<G>, start: &G::State, end: &G::State, owner: usize) -> usize {
        let lead = |s: &G::State| { let u = kit.game.units(s); u.iter().filter(|x| x.0 == owner).count() as i64 - u.iter().filter(|x| x.0 != owner).count() as i64 };
        match lead(end).cmp(&lead(start)) { std::cmp::Ordering::Less => 0, std::cmp::Ordering::Equal => 1, std::cmp::Ordering::Greater => 2 }
    }
}

/// What followed the move a record played at one decision: which option it was, the outcome at the end of its forced line, the plies of that line.
#[derive(Debug, Clone, Copy)]
pub struct After { pub played: u16, pub class: u8, pub plies: u16 }
/// By the number of a decision in its corpus.
pub type Followed = HashMap<u32, After>;

#[derive(Debug, Default, Clone, Copy)]
pub struct FollowClock { pub games: usize, pub decisions: usize, pub followed: usize, pub plies: u64, pub seconds: f64 }

/// See the head. A decision whose record ends before its ply, or whose played move is not among its legal moves, is left out.
pub fn follow_all<G: Game + 'static>(corpus: &Corpus<G>, text: &str, make: &MakeKit<G>, doors: &Doors<G>, outcomes: &dyn Outcomes<G>, most_plies: usize, threads: usize) -> (Followed, FollowClock)
where G::State: Send + Sync, G::Move: Send + Sync {
    let t0 = std::time::Instant::now();
    let moves_of: HashMap<&str, &str> = text.lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); if f.len() == 3 { Some((f[0], f[1])) } else { None } }).collect();
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(u32, After)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(|| {
            let kit = make();
            let g = &kit.game;
            let mut out = vec![];
            loop {
                let gi = next.fetch_add(1, Ordering::Relaxed);
                if gi >= corpus.games.len() { break; }
                let span = &corpus.games[gi];
                let Some(names) = moves_of.get(span.id.as_str()) else { continue };
                // the record replayed: the position before each move, the legal moves there and the one played
                let mut states = vec![g.initial()];
                let mut picks: Vec<(Vec<G::Move>, usize)> = vec![];
                for name in names.split_whitespace() {
                    let s = states.last().unwrap();
                    if g.outcome(s).is_some() { break; }
                    let legal = g.moves(s);
                    let Some(i) = legal.iter().position(|m| g.move_name(s, m) == name) else { break };
                    let after = g.apply(s, &legal[i]);
                    picks.push((legal, i));
                    states.push(after);
                }
                for d in span.from..span.to {
                    let at = corpus.decisions[d].ply as usize;
                    if at >= picks.len() || picks[at].0.len() != corpus.decisions[d].moves.len() { continue; }
                    let st = follow(&kit, &states, &picks, at, doors, most_plies);
                    let end = (at + 1 + st.plies).min(states.len() - 1);
                    let class = outcomes.of(&kit, &states[at], &states[end], g.turn(&states[at]));
                    out.push((d as u32, After { played: picks[at].1 as u16, class: class as u8, plies: st.plies as u16 }));
                }
            }
            out
        })).collect();
        hs.into_iter().map(|h| h.join().expect("a thread following the records")).collect()
    });
    let followed: Followed = parts.into_iter().flatten().collect();
    let clock = FollowClock { games: corpus.games.len(), decisions: corpus.decisions.len(), followed: followed.len(), plies: followed.values().map(|a| a.plies as u64).sum(), seconds: t0.elapsed().as_secs_f64() };
    (followed, clock)
}

/// The natural logarithm of the gamma function (Lanczos, g = 7, nine terms), for the marginal likelihood below.
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
    if x < 0.5 { return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x); }
    let x = x - 1.0;
    let mut a = C[0];
    for (i, c) in C.iter().enumerate().skip(1) { a += c / (x + i as f64); }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// THE COUNTS OF THE CLAIMS on the decisions of a design: over every move played (`base`) and over those each fact marks (`by_fact`), an entry an outcome.
#[derive(Debug, Clone)]
pub struct Tally { pub base: Vec<u64>, pub by_fact: Vec<Vec<u64>> }

impl Tally {
    pub fn of(d: &Design, followed: &Followed, classes: usize) -> Tally {
        let mut t = Tally { base: vec![0; classes], by_fact: vec![vec![0; classes]; d.facts] };
        for k in 0..d.at.len() {
            let Some(a) = followed.get(&d.at[k].3) else { continue };
            t.base[a.class as usize] += 1;
            for f in d.seen(k)[a.played as usize].facts { t.by_fact[*f as usize][a.class as usize] += 1; }
        }
        t
    }
    pub fn base_rate(&self) -> Vec<f64> { let n: u64 = self.base.iter().sum(); self.base.iter().map(|c| *c as f64 / n.max(1) as f64).collect() }
    /// The log of the chance of the counts of all the claims under a Dirichlet prior of strength `m` centred on the base rate (the multinomial's own count of
    /// orders left out: it does not depend on m).
    fn marginal(&self, m: f64) -> f64 {
        let b = self.base_rate();
        self.by_fact.iter().map(|c| { let n: u64 = c.iter().sum(); ln_gamma(m) - ln_gamma(n as f64 + m) + c.iter().zip(&b).filter(|(_, bk)| **bk > 0.0).map(|(ck, bk)| ln_gamma(*ck as f64 + m * bk) - ln_gamma(m * bk)).sum::<f64>() }).sum()
    }
    /// THE STRENGTH OF THE PRIOR BY EMPIRICAL BAYES: the m that makes the counts of all the claims most likely, sought on the logarithm of m between a hundredth
    /// and a million (a golden-section search; the two ends are the bounds of the search and not a choice of m).
    pub fn strength(&self) -> f64 {
        let (mut lo, mut hi) = ((0.01f64).ln(), (1e6f64).ln());
        let r = 0.5 * (5.0f64.sqrt() - 1.0);
        let (mut a, mut b) = (hi - r * (hi - lo), lo + r * (hi - lo));
        let (mut fa, mut fb) = (self.marginal(a.exp()), self.marginal(b.exp()));
        for _ in 0..80 {
            if fa < fb { lo = a; a = b; fa = fb; b = lo + r * (hi - lo); fb = self.marginal(b.exp()); } else { hi = b; b = a; fb = fa; a = hi - r * (hi - lo); fa = self.marginal(a.exp()); }
        }
        (0.5 * (lo + hi)).exp()
    }
    /// The chance of each outcome after a move the fact marks: its counts drawn toward the base rate by the prior.
    pub fn spread(&self, fact: usize, strength: f64) -> Vec<f64> { let (c, b) = (&self.by_fact[fact], self.base_rate()); let n: u64 = c.iter().sum(); c.iter().zip(&b).map(|(ck, bk)| (*ck as f64 + strength * bk) / (n as f64 + strength)).collect() }
    /// How sure: the standard deviation of the chance of one outcome under the model.
    pub fn sd(&self, fact: usize, class: usize, strength: f64) -> f64 { let p = self.spread(fact, strength)[class]; let n: u64 = self.by_fact[fact].iter().sum(); (p * (1.0 - p) / (n as f64 + strength + 1.0)).sqrt() }
}

/// KIND OF READER: THE CLAIMS COMBINED (see the head). `followed`: what followed the moves played, by decision of the corpus the design is of.
pub struct ByClaims { pub followed: Arc<Followed>, pub stakes: Vec<f64>, pub outcome: String }

/// The fitted form: `w[k][f]` the weight of fact f for outcome k and `w[k][facts]` the outcome's own weight; outcome 0 is the reference (all nothing).
pub struct OutcomeModel { pub w: Vec<Vec<f64>>, pub stakes: Vec<f64>, pub samples: usize, pub steps: usize }

impl OutcomeModel {
    /// The chance of each outcome for a move marked by these facts.
    pub fn spread(&self, facts: &[u16]) -> Vec<f64> {
        let z: Vec<f64> = self.w.iter().map(|wk| wk[wk.len() - 1] + facts.iter().map(|f| wk[*f as usize]).sum::<f64>()).collect();
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let s: f64 = z.iter().map(|x| (x - top).exp()).sum();
        z.iter().map(|x| (x - top).exp() / s).collect()
    }
}
impl Fitted for OutcomeModel {
    fn scores(&self, options: &[Seen]) -> Vec<f64> { options.iter().map(|o| self.spread(o.facts).iter().zip(&self.stakes).map(|(p, s)| p * s).sum()).collect() }
    fn may_play(&self) -> bool { true }
}

impl Reader for ByClaims {
    fn card(&self, l: &Limits) -> String { format!("reader by claims v1: multinomial logistic regression of the outcome `{}` of the forced line after the move a record played, on the facts that mark it, ridge {}, steps {}, still {}; a move's score is its expected stake, stakes {:?}; {} moves followed; right = the pick is accepted", self.outcome, l.student_ridge, l.student_steps, l.student_still, self.stakes, self.followed.len()) }
    fn may_play(&self) -> bool { true }
    fn fit(&self, d: &Design, l: &Limits) -> Arc<dyn Fitted> { Arc::new(fit_outcomes(d, &self.followed, &self.stakes, l)) }
}

/// The fit: maximum likelihood with a ridge, Newton's method with halving (the likelihood is concave).
pub fn fit_outcomes(d: &Design, followed: &Followed, stakes: &[f64], l: &Limits) -> OutcomeModel {
    let (kk, cols) = (stakes.len(), d.facts + 1);
    // the samples: the facts on the move played (and the outcome's own feature, the last), and the outcome
    let samples: Vec<(Vec<usize>, usize)> = (0..d.at.len()).filter_map(|k| { let a = followed.get(&d.at[k].3)?; let mut x: Vec<usize> = d.seen(k)[a.played as usize].facts.iter().map(|f| *f as usize).collect(); x.push(d.facts); Some((x, a.class as usize)) }).collect();
    let n = (kk - 1) * cols;
    let at = |k: usize, j: usize| (k - 1) * cols + j;
    let chances = |th: &[f64], x: &[usize]| -> Vec<f64> { let z: Vec<f64> = (0..kk).map(|k| if k == 0 { 0.0 } else { x.iter().map(|j| th[at(k, *j)]).sum() }).collect(); let top = z.iter().cloned().fold(f64::MIN, f64::max); let s: f64 = z.iter().map(|v| (v - top).exp()).sum(); z.iter().map(|v| (v - top).exp() / s).collect() };
    let like = |th: &[f64]| -> f64 { samples.iter().map(|(x, y)| chances(th, x)[*y].max(1e-300).ln()).sum::<f64>() - 0.5 * l.student_ridge * th.iter().map(|v| v * v).sum::<f64>() };
    let mut th = vec![0.0; n];
    let mut steps = 0;
    if !samples.is_empty() && n > 0 {
        let mut now = like(&th);
        for _ in 0..l.student_steps {
            steps += 1;
            let mut grad: Vec<f64> = th.iter().map(|v| -l.student_ridge * v).collect();
            let mut a = vec![vec![0.0; n]; n];
            for (i, row) in a.iter_mut().enumerate() { row[i] = l.student_ridge; }
            for (x, y) in &samples {
                let p = chances(&th, x);
                for k in 1..kk {
                    let gk = (if *y == k { 1.0 } else { 0.0 }) - p[k];
                    for j in x { grad[at(k, *j)] += gk; }
                    for m in 1..kk { let h = p[k] * ((if k == m { 1.0 } else { 0.0 }) - p[m]); for j in x { for i in x { a[at(k, *j)][at(m, *i)] += h; } } }
                }
            }
            let step = solve(a, &grad);
            let mut t = 1.0;
            let mut moved = false;
            for _ in 0..20 {
                let next: Vec<f64> = th.iter().zip(&step).map(|(v, s)| v + t * s).collect();
                let ln = like(&next);
                if ln >= now { let far = step.iter().map(|s| (t * s).abs()).fold(0.0, f64::max); th = next; now = ln; moved = far > l.student_still; break; }
                t *= 0.5;
            }
            if !moved { break; }
        }
    }
    let w = (0..kk).map(|k| if k == 0 { vec![0.0; cols] } else { th[at(k, 0)..at(k, 0) + cols].to_vec() }).collect();
    OutcomeModel { w, stakes: stakes.to_vec(), samples: samples.len(), steps }
}

/// The Brier score: the mean of the square of (the chance said, less 1 where the outcome came and 0 where not). Less is better; the base rate said every time
/// scores the base rate x (1 - the base rate).
pub fn brier(said: &[f64], came: &[bool]) -> f64 { said.iter().zip(came).map(|(p, y)| { let e = p - if *y { 1.0 } else { 0.0 }; e * e }).sum::<f64>() / said.len().max(1) as f64 }
