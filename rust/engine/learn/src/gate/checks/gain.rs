//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep": THE CHECKS 4 and 5, items 7 and 9, REVISED AFTER TWO SWEEPS (ii), (iii), (v), THE BUILD (1);
//! ledger row 118; piece: the sleep). THE CHECK `gain`: is the student that reads `kept` followed by the subject right more often than the student that reads
//! `kept` alone, on the choosing set, beyond what luck gives, when GAMES and not positions are the independent cases and when MANY candidates are judged one
//! after another against one set. The reason is our own: a sleep on 2026-11-06 kept eight lemmas on development cases and lost all eight held out.
//! PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 2: A GRADE, NOT ONLY RIGHT OR WRONG): the
//! check reads the measure's GRADE (`Measure::grade`), a number in [0, 1] a position, 1 the best that could be had there, so "right more often" is the special
//! case of "graded higher": a measure that answers only right or wrong is read through the default of `grade`, right 1 and wrong 0. WHAT CHANGED AND WHAT DID
//! NOT, said honestly: step 1's difference of a position is now the grade with the subject less the grade without, in [-1, 1], where it was +1, -1 or 0; steps 2
//! to 4 were already stated for bounded observations (a unit's observation in [-1, 1], mapped onto [0, 1] for the betting) and are unchanged, so with grades of
//! 0 and 1 every number the check computes is what it was (the tests of this file and of the planted world, unchanged, hold it, and a test lays the evidence
//! through the grade beside the arithmetic of before). What a degree adds is only finer observations; what it does not add is any new assumption.
//!
//! INTERFACE (written before the body). `Gain` implements `Check<P>` for every `P`; `GAIN_CARD` is its card. Called by `runner::judge` through a profile, and
//! alone when a kept key is asked a check it lacks (`Row::Asked`).
//!   takes    the subject, `asked.kept`, `asked.choosing`, `asked.measure` (two calls of `grade`, with `asked.limits.seed`), `asked.stream` and the limits of
//!            "piece F". It never looks into a position; it knows no other check, no ledger file, no profile and nothing of any game.
//!   returns  `Passed` when the e-value reaches the level of its place in the stream; `Failed { reason: "no_gain", rules_out: Nothing }` when the sum of the
//!            units' differences is not above nothing; `NotDecided` when it is above nothing and the e-value is below the level (more games, or an earlier place
//!            in the stream, might decide: a gap, never a refusal and never a pass), and when the limits are out of range, the measure errs, a grade is not
//!            shaped as the games or holds a number outside [0, 1], the set holds no unit with a position, or the set has fewer units than the least count with
//!            which the method could reach its level at all. Every evidence is a small JSON object with the positions BETTERED and WORSENED as two counts
//!            (`newly_right`, `newly_wrong`: for a measure of right and wrong, the newly right and the newly wrong, as before) and BY HOW MUCH, their two sums
//!            (`bettered_by`, `worsened_by`, each at or above 0; with grades of 0 and 1 equal to the two counts), the units helped and hurt, and, once the
//!            e-value is reached, the e-value, the level, the place in the stream. `sum_difference` stays the count bettered less the count worsened.
//!   THE STREAM'S DUTY (the caller's, not this check's): every asking of this check against one choosing set takes its own place `t = judged + 1`; `judged`
//!            counts every earlier asking whatever its answer, `kept` the earlier keeps. Two askings at one place spend one weight twice, and the bound on false
//!            keeps no longer holds.
//!
//! THE METHOD, step by step, each a published one, looked up 2026-12-14; every deviation is named.
//! 1. DROP AND FIT AGAIN. `without = grade(kept)`, `with = grade(kept ++ [subject])` (the subject LAST); the measure fits its student again inside each call, on
//!    its own fitting games. This is LOCO, leave one covariate out (Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, "Distribution-free predictive inference for
//!    regression", JASA 2018, arXiv 1604.04173, section 6: the excess prediction error Delta_j = |Y - mu_hat^(-j)(X)| - |Y - mu_hat(X)| of the model refitted
//!    without covariate j; section 6.2: the one-sided test of H0: theta_j <= 0, theta_j = E[Delta_j | D1], on data the models were not fitted on). Matched
//!    with the loss 1 - grade of the answer chosen: per position Delta = (1 - grade without) - (1 - grade with) = grade with - grade without, in [-1, 1]; with
//!    grades of 0 and 1 that is the 0-1 loss of the answer chosen, +1 newly right, -1 newly wrong, 0 unchanged (plan 88 stage S19: before it, only that case was
//!    read). DEVIATIONS: the one left out is the subject, the rest are the kept; the positions are not taken as independent points (step 2); the z, sign or
//!    Wilcoxon test of 6.2 is replaced by an e-value (step 3).
//! 2. PAIRED BY UNIT. The counting unit is a game joined with its twin, and a twin of a twin: the colour-reversed pair of the engine testing of Fishtest (games
//!    in pairs, one opening, colours reversed, the pair's score one observation). A unit's observation is the sum of its positions' Delta divided by ITS OWN
//!    count of positions, x_u in [-1, 1]. THE CHOICE, named: the unit's own count is the a priori bound of its sum (n_u terms, each in [-1, 1]), known before
//!    any outcome, so every unit is one bounded case of equal weight; dividing by the largest unit of the set would keep the null on the plain sum but spend
//!    the betting range of every smaller unit. So THE NULL is on the mean over units of the per-position difference within a unit, theta = E[x_u | the
//!    measure's fitting games] <= 0; it is the null on the summed difference whenever the gain per position does not depend on a unit's length. A unit with
//!    no position is no observation.
//! 3. AN E-VALUE BY BETTING (Waudby-Smith and Ramdas, "Estimating means of bounded random variables by betting", JRSSB 2024, arXiv 2010.09686 v7). X_u =
//!    (1 + x_u) / 2 in [0, 1], the null mean m = 1/2 (the image of 0). The capital K_t = prod_{i <= t} (1 + lambda_i (X_i - m)), K_0 = 1 (eq. 23; the
//!    one-sided K^+ of eq. 24, bets in [0, c/m]). Under H0, E[X_i | the past] <= m, and any predictable lambda_i >= 0, each factor has conditional mean
//!    1 + lambda_i (E[X_i | past] - m) <= 1, so K is a nonnegative supermartingale (proposition 2 states it for the mean exactly m; DEVIATION: the composite
//!    one-sided null, which the sign of the bets covers). THE BETS, aGRAPA (appendix B.3, the cheap form of the growth-rate bet GRAPA of B.2):
//!    lambda_t = 0 v (mu_hat_{t-1} - m) / (sigma2_hat_{t-1} + (mu_hat_{t-1} - m)^2) ^ c/m, with mu_hat_t = (w mu_0 + sum_{i <= t} X_i) / (w + t) and
//!    sigma2_hat_t = (w v_0 + sum_{i <= t} (X_i - mu_hat_i)^2) / (w + t) (eq. 15 with w = 1, mu_0 = 1/2, v_0 = 1/4; the same in its authors' code of this
//!    bet, confseq `lambda_aKelly`, whose default cap is c = 1). PREDICTABLE: lambda_t reads X_1 .. X_{t-1} only. DEVIATION: the lower clip is 0, not
//!    -c/(1 - m), since only K^+ is played (the test is one-sided). Why aGRAPA and not the predictable plug-in of eq. 26: the plug-in is shaped for the width
//!    of a confidence sequence; a test wants the growth of the wealth (Kelly), which GRAPA aims at and aGRAPA approximates. THE E-VALUE is K stopped at tau,
//!    the first unit after which K >= 1/alpha_t, else the last unit: exactly the e-values of the e-LOND paper's own simulations (arXiv 2311.06412, appendix
//!    B, eqs. 66-69, E_t = M_t^{tau_t}). By optional stopping of a nonnegative supermartingale at a bounded time E[K_tau] <= 1 under the null: an e-value
//!    (eq. 5 of that paper). THE ORDER the units are fed in: by the sha256 of the unit's id (its games' ids sorted and joined), then the id; fixed by the set
//!    alone, never by an outcome. ONE ORDER, not an average over several: an average of e-values is an e-value (linearity of expectation, under any
//!    dependence between them), but each order's value is stopped at the level, and an average of stopped values reaches the level only when most orders do;
//!    the luck of one order is left in and said.
//! 4. THE ONLINE BUDGET OF FALSE KEEPS, e-LOND (Xu and Ramdas, "Online multiple testing with e-values", AISTATS 2024, arXiv 2311.06412, eq. 11):
//!    alpha_t = alpha gamma_t (|R_{t-1}| + 1), keep when E_t >= 1/alpha_t (eq. 6), R_0 empty; here t = `judged + 1`, |R_{t-1}| = `kept`, alpha =
//!    `gain_false_keep_rate`. THE WEIGHTS gamma_t = 1 / (t (t + 1)), the paper's own (appendix B: "In all our simulations, we let gamma_t = 1/(t(t+1))"):
//!    they sum to exactly 1 (1/t - 1/(t + 1) telescopes) and put half the budget on the first place, which suits a choosing set that is renewed when its count
//!    makes the check too dear (SYSTEM_SPEC 9, check 5); the price is a level that falls as 1/t^2 between keeps. Theorem 1: the expected share of false keeps
//!    among the kept is at most alpha at every t, under arbitrary dependence between the e-values. A keep refused by another check, or a pass here also asked
//!    the sign of answer (c), keeps the bound: for each kept null t, 1{kept} <= alpha_t E_t, and the kept at the end are at least `kept` + 1, so
//!    alpha_t / |kept at the end| <= alpha gamma_t, and the share is at most alpha sum gamma_t E[E_t] <= alpha, as long as `kept` counts the keeps whose share
//!    is bounded.
//! 5. HARM COUNTED APART (SYSTEM_SPEC 9, item 7; plans 78.68, 78.78): every evidence carries the newly right and the newly wrong as two counts, and the units
//!    helped and the units hurt, never only their difference. With a grade (plan 88 stage S19), the positions bettered and worsened as two counts and by how
//!    much as two sums, the two never netted.
//!
//! THE ANSWERS, in the order given. (a) limits out of range, the measure erring, a grade not shaped as the games or outside [0, 1]: `NotDecided`. (b) no unit holding a
//! position: `NotDecided` (nothing to compare). (c) the sum of the units' observations not above nothing: `Failed { no_gain, Nothing }` (the sign on this set,
//! which the level does not enter). (d) fewer units than THE LEAST COUNT: `NotDecided`. The least count is worked out from the method: the first bet lambda_1
//! is fixed before any data, every later bet is at most c/m, and X <= 1, so after n units K <= (1 + lambda_1 (1 - m)) (1 + c (1 - m) / m)^(n - 1) whatever
//! the candidate; the least n at which that bound reaches 1/alpha_t is the least count (with the paper's priors lambda_1 = 0 and m = 1/2, it is
//! 1 + ceil(ln(1/alpha_t) / ln(1 + c))). (e) the e-value at or above 1/alpha_t: `Passed`; below it: `NotDecided`.
#[cfg(test)]
use std::collections::HashMap;

use serde_json::{json, Value};

use crate::gate::limits::Limits;
#[cfg(test)]
use crate::gate::Score;
use crate::gate::{units_of, Asked, Candidate, Check, CheckCard, CheckState, Cost, GameOf, Grade, Outcome, RulesOut, Stream};

/// the reason of a refusal: the units' differences sum to nothing or less
pub const NO_GAIN: &str = "no_gain";

/// THE CARD of the check `gain`.
pub const GAIN_CARD: CheckCard = CheckCard {
    name: "gain",
    guards: "a keep made on luck or on dependent positions: a gain counted over positions of the same games, or found by trying many candidates against one set (the sleep of 2026-11-06 kept eight lemmas on development cases and lost all eight held out)",
    source: "drop and fit again, LOCO (Lei et al., JASA 2018, arXiv 1604.04173, section 6); the game with its colour-reversed twin as one unit (Fishtest); an e-value by betting, the one-sided capital process with aGRAPA bets (Waudby-Smith and Ramdas, JRSSB 2024, arXiv 2010.09686, eqs. 23-24 and appendix B.3), stopped at the level as in arXiv 2311.06412 appendix B; the online budget of false keeps, e-LOND with gamma_t = 1/(t(t+1)) (Xu and Ramdas, AISTATS 2024, arXiv 2311.06412, eq. 11, theorem 1); harm counted apart (plans 78.68, 78.78)",
    reasons: &[NO_GAIN],
    cost: Cost::Fit,
    state: CheckState::Gating,
    why_state: "gating in the first build by SYSTEM_SPEC 9, THE BUILD (the core; the first by importance); not yet read on real candidates, which THE FRAMEWORK REVISED 1 asks of a new check before it gates",
    src: include_str!("gain.rs"),
};

/// WHAT OF A COUNTING UNIT IS THE OBSERVATION the betting is fed (plan 88 stage S20; SYSTEM_SPEC 9, the block "The gain by the sign"). The door between the two
/// kinds of the check; everything else of the method (steps 1, 3, 4, 5, the answers) is one body, `ask_observing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Observed {
    /// the unit's summed difference over its own count of positions (step 2 as written above): the check `gain`, THE KIND KEPT
    TheMeanDifference,
    /// +1 a unit helped (its summed difference above nothing), -1 a unit hurt, 0 neither: the check `gain_by_sign` (its own file says why and what it gives up)
    TheSign,
}

impl Observed {
    fn name(self) -> &'static str { match self { Observed::TheMeanDifference => "the mean difference of a unit", Observed::TheSign => "the sign of a unit" } }
    /// the observation of a unit whose positions' differences sum to `graded` over `positions` positions, in [-1, 1]
    fn of(self, graded: f64, positions: u64) -> f64 {
        match self {
            Observed::TheMeanDifference => graded / positions as f64,
            Observed::TheSign => if graded > 0.0 { 1.0 } else if graded < 0.0 { -1.0 } else { 0.0 },
        }
    }
}

/// THE CHECK `gain`. It holds nothing; every answer comes from the two scores of the measure, the stream and the limits.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gain;

// ------------------------------------------------------------------------------------------------------------------------------ step 2: the counting units

/// One counting unit's share of the two grades.
#[derive(Clone, Debug)]
struct UnitSum {
    /// its games' ids, sorted, joined by a space
    id: String,
    positions: u64,
    /// its positions bettered less its positions worsened, a count (with grades of 0 and 1, newly right less newly wrong); read by the tally's own test, the
    /// check reads `graded`
    #[cfg_attr(not(test), allow(dead_code))]
    sum: i64,
    /// the sum over its positions of the grade with the subject less the grade without (plan 88 stage S19; with grades of 0 and 1, `sum` exactly)
    graded: f64,
}

/// The two grades laid side by side: steps 1, 2 and 5.
#[derive(Clone, Debug)]
struct Tally {
    positions: u64,
    /// the positions bettered (the grade with the subject above the grade without): with grades of 0 and 1, the newly right
    newly_right: u64,
    /// the positions worsened: with grades of 0 and 1, the newly wrong
    newly_wrong: u64,
    /// by how much the positions bettered were bettered, summed (plan 88 stage S19)
    bettered_by: f64,
    /// by how much the positions worsened were worsened, summed, at or above 0 (plan 88 stage S19)
    worsened_by: f64,
    /// the units that hold a position, in the order first met
    units: Vec<UnitSum>,
}

impl Tally {
    fn helped(&self) -> usize { self.units.iter().filter(|u| u.graded > 0.0).count() }
    fn hurt(&self) -> usize { self.units.iter().filter(|u| u.graded < 0.0).count() }
    /// each unit's observation x_u, in [-1, 1] (step 2), as `observed` names it
    fn observations(&self, observed: Observed) -> Vec<f64> { self.units.iter().map(|u| observed.of(u.graded, u.positions)).collect() }
    /// the counts of step 5, beside the units: the part of every evidence
    fn counts(&self) -> Value {
        json!({
            "positions": self.positions,
            "newly_right": self.newly_right,
            "newly_wrong": self.newly_wrong,
            "bettered_by": self.bettered_by,
            "worsened_by": self.worsened_by,
            "units": self.units.len(),
            "units_helped": self.helped(),
            "units_hurt": self.hurt(),
        })
    }
}

/// Whether a grade is shaped as the games: one entry per game, in the order given, with the game's id and one number per position, each in [0, 1].
fn shaped_as<P>(grade: &Grade, games: &[GameOf<P>]) -> Result<(), String> {
    if grade.by_game.len() != games.len() {
        return Err(format!("{} games graded for {} games", grade.by_game.len(), games.len()));
    }
    for (s, g) in grade.by_game.iter().zip(games) {
        if s.game != g.id { return Err(format!("game `{}` graded in the place of `{}`", s.game, g.id)); }
        if s.grade.len() != g.positions.len() {
            return Err(format!("game `{}`: {} grades for {} positions", g.id, s.grade.len(), g.positions.len()));
        }
        if let Some((i, x)) = s.grade.iter().enumerate().find(|(_, x)| !(0.0..=1.0).contains(*x)) {
            return Err(format!("game `{}`: the grade of position {i} is {x}, not in [0, 1]", g.id));
        }
    }
    Ok(())
}

/// THE TALLY of two scores of right and wrong: the tally of their grades (`Grade::of_score`). Kept for the tally's own test, which was written for scores.
#[cfg(test)]
fn tally<P>(games: &[GameOf<P>], without: &Score, with: &Score) -> Result<Tally, String> { tally_graded(games, &Grade::of_score(without), &Grade::of_score(with)) }

/// THE TALLY (steps 1, 2, 5): per position the difference of `with` over `without`, the positions bettered and worsened counted apart (and by how much, summed
/// apart), and per counting unit the count bettered less the count worsened and the sum of the differences.
fn tally_graded<P>(games: &[GameOf<P>], without: &Grade, with: &Grade) -> Result<Tally, String> {
    shaped_as(without, games).map_err(|e| format!("the grade of the kept: {e}"))?;
    shaped_as(with, games).map_err(|e| format!("the grade of the kept and the subject: {e}"))?;
    let unit = units_of(games);
    let n_units = unit.iter().max().map_or(0, |u| u + 1);
    let mut ids: Vec<Vec<&str>> = vec![Vec::new(); n_units];
    let mut sums = vec![(0u64, 0i64, 0.0f64); n_units];
    let (mut positions, mut newly_right, mut newly_wrong, mut bettered_by, mut worsened_by) = (0u64, 0u64, 0u64, 0.0f64, 0.0f64);
    for (g, game) in games.iter().enumerate() {
        ids[unit[g]].push(game.id.as_str());
        for (before, after) in without.by_game[g].grade.iter().zip(&with.by_game[g].grade) {
            positions += 1;
            let s = &mut sums[unit[g]];
            s.0 += 1;
            let d = after - before;
            if d > 0.0 {
                newly_right += 1;
                bettered_by += d;
                s.1 += 1;
                s.2 += d;
            } else if d < 0.0 {
                newly_wrong += 1;
                worsened_by -= d;
                s.1 -= 1;
                s.2 += d;
            }
        }
    }
    let units = ids
        .into_iter()
        .zip(sums)
        .filter(|(_, (n, _, _))| *n > 0)
        .map(|(mut members, (positions, sum, graded))| {
            members.sort_unstable();
            UnitSum { id: members.join(" "), positions, sum, graded }
        })
        .collect();
    Ok(Tally { positions, newly_right, newly_wrong, bettered_by, worsened_by, units })
}

/// THE ORDER the units are fed in (step 3): by the sha256 of the unit's id, then the id. It reads the ids only, never an outcome.
fn order(units: &[UnitSum]) -> Vec<usize> {
    let mut keyed: Vec<(String, &str, usize)> = units.iter().enumerate().map(|(i, u)| (cs_rep::sha::sha256_hex(u.id.as_bytes()), u.id.as_str(), i)).collect();
    keyed.sort();
    keyed.into_iter().map(|(_, _, i)| i).collect()
}

// ------------------------------------------------------------------------------------------------------------------------------ step 3: the e-value by betting

/// the map of an observation x in [-1, 1] onto [0, 1]: X = (1 + x) / 2 (step 3)
fn onto_unit_interval(x: f64) -> f64 { (1.0 + x) / 2.0 }

/// the null mean on [0, 1]: the image of no difference
fn null_mean() -> f64 { onto_unit_interval(0.0) }

/// The limits of piece F, checked: the rate in (0, 1), the cap in (0, 1], the prior mean in [0, 1], the prior variance and weight above nothing.
fn limits_in_range(l: &Limits) -> Result<(), String> {
    let ok = l.gain_false_keep_rate > 0.0
        && l.gain_false_keep_rate < 1.0
        && l.gain_bet_cap > 0.0
        && l.gain_bet_cap <= 1.0
        && (0.0..=1.0).contains(&l.gain_prior_mean)
        && l.gain_prior_variance > 0.0
        && l.gain_prior_weight > 0.0;
    if ok {
        Ok(())
    } else {
        Err(format!(
            "the limits of piece F are out of range: rate {} (in (0, 1)), cap {} (in (0, 1]), prior mean {} (in [0, 1]), prior variance {} and weight {} (above 0)",
            l.gain_false_keep_rate, l.gain_bet_cap, l.gain_prior_mean, l.gain_prior_variance, l.gain_prior_weight
        ))
    }
}

/// The running estimates the bet is made from (arXiv 2010.09686, eq. 15, with the priors of the limits).
struct Running { sum: f64, squares: f64, seen: f64 }

impl Running {
    fn new() -> Running { Running { sum: 0.0, squares: 0.0, seen: 0.0 } }
    fn mean(&self, l: &Limits) -> f64 { (l.gain_prior_weight * l.gain_prior_mean + self.sum) / (l.gain_prior_weight + self.seen) }
    fn variance(&self, l: &Limits) -> f64 { (l.gain_prior_weight * l.gain_prior_variance + self.squares) / (l.gain_prior_weight + self.seen) }
    /// take one observation: the mean is updated first, so that its squared deviation is from mu_hat_i, the mean that includes it (eq. 15)
    fn push(&mut self, x: f64, l: &Limits) {
        self.sum += x;
        self.seen += 1.0;
        let mean = self.mean(l);
        self.squares += (x - mean) * (x - mean);
    }
    /// THE BET, aGRAPA (appendix B.3), one-sided: 0 v (mu_hat - m) / (sigma2_hat + (mu_hat - m)^2) ^ c/m, from what was seen before (predictable)
    fn bet(&self, l: &Limits) -> f64 {
        let m = null_mean();
        let d = self.mean(l) - m;
        let denominator = self.variance(l) + d * d;
        // a denominator of nothing, or not a number, bets nothing
        if denominator.is_nan() || denominator <= 0.0 || !d.is_finite() { return 0.0; }
        (d / denominator).max(0.0).min(l.gain_bet_cap / m)
    }
}

/// THE STOPPED CAPITAL (step 3): K fed the observations in the order given, stopped at the first unit after which K >= `threshold`. Returns the e-value
/// K_tau and tau, the count of units fed.
fn stopped_capital(observations: &[f64], threshold: f64, l: &Limits) -> (f64, usize) {
    let m = null_mean();
    let mut capital = 1.0;
    if capital >= threshold { return (capital, 0); }
    let mut running = Running::new();
    for (i, x) in observations.iter().enumerate() {
        let big_x = onto_unit_interval(*x);
        capital *= 1.0 + running.bet(l) * (big_x - m);
        running.push(big_x, l);
        if capital >= threshold { return (capital, i + 1); }
    }
    (capital, observations.len())
}

/// THE LEAST COUNT (answer (d)): the fewest units with which ANY sequence of observations could bring K to `threshold`. The first bet is fixed before any
/// data, every later bet is at most c/m, and X <= 1, so after n units K <= (1 + lambda_1 (1 - m)) (1 + c (1 - m) / m)^(n - 1). `None`: no count can.
fn least_count(threshold: f64, l: &Limits) -> Option<u64> {
    if !threshold.is_finite() { return None; }
    if threshold <= 1.0 { return Some(0); }
    let m = null_mean();
    let first = 1.0 + Running::new().bet(l) * (1.0 - m);
    if first >= threshold { return Some(1); }
    let later = 1.0 + l.gain_bet_cap / m * (1.0 - m);
    if later <= 1.0 { return None; }
    let more = ((threshold / first).ln() / later.ln()).ceil();
    // a bound that holds exactly at an integer power is reached at that count; the ceil of a ratio of logs can only overshoot by rounding, checked here
    let more = if first * later.powf(more - 1.0) >= threshold { more - 1.0 } else { more };
    Some(1 + more as u64)
}

// ------------------------------------------------------------------------------------------------------------------------------ step 4: e-LOND

/// THE WEIGHT of place t (t >= 1): gamma_t = 1 / (t (t + 1)), the e-LOND paper's own (arXiv 2311.06412, appendix B); they sum to 1.
fn weight(t: u64) -> f64 {
    let t = t as f64;
    1.0 / (t * (t + 1.0))
}

/// THE LEVEL of the next place of `stream` (arXiv 2311.06412, eq. 11): alpha_t = alpha gamma_t (|R_{t-1}| + 1), with t = judged + 1 and |R_{t-1}| = kept.
fn level(rate: f64, stream: Stream) -> (u64, f64) {
    let t = stream.judged.saturating_add(1);
    (t, rate * weight(t) * (stream.kept as f64 + 1.0))
}

// ------------------------------------------------------------------------------------------------------------------------------ the check

impl<P: Clone> Check<P> for Gain {
    fn card(&self) -> CheckCard { GAIN_CARD }

    /// THE GAMES ARE READ ONLY AS FAR AS NEEDED (PLAN 82 part A; SYSTEM_SPEC 9, the gate block; ledger row 127). The counting units are put in their fixed order
    /// first (by the hash of their ids: no outcome is read for it) and the measure is asked for them a part at a time: `gain_first_units`, then twice as many, and
    /// so on, up to `gain_budget_units`. After each part the capital is fed and the check stops as soon as it can say kept, which the test allows at any time
    /// (arXiv 2010.09686). A measure that makes its labels only when asked for them so pays for no game that was not needed. With both limits at nothing (the
    /// default) every game is asked for at once, as before this plan.
    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome { ask_observing(Observed::TheMeanDifference, subject, asked) }
}

/// THE ONE BODY of the check `gain` and of its kind `gain_by_sign`: the method of the head of this file, fed the observation `observed` names.
pub(super) fn ask_observing<P: Clone>(observed: Observed, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome {
    {
        let l = asked.limits;
        let games = &asked.choosing.games;
        let set = &asked.choosing.name;
        // (a) the limits, the measure, the shape
        if let Err(why) = limits_in_range(l) {
            return Outcome::NotDecided { why, evidence: json!({}) };
        }
        let (place, alpha_t) = level(l.gain_false_keep_rate, asked.stream);
        let threshold = 1.0 / alpha_t;
        let stream = json!({ "place": place, "kept_before": asked.stream.kept, "level": alpha_t, "threshold": threshold });
        let mut with_subject: Vec<&dyn Candidate<P>> = asked.kept.to_vec();
        with_subject.push(subject);
        // the units in the order they are fed: by the hash of the unit's id (its games' ids, sorted, joined), then the id
        let unit = units_of(games);
        let n_units = unit.iter().max().map_or(0, |u| u + 1);
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_units];
        for (g, u) in unit.iter().enumerate() { members[*u].push(g); }
        let mut keyed: Vec<(String, String, usize)> = members.iter().enumerate().map(|(u, gs)| { let mut ids: Vec<&str> = gs.iter().map(|g| games[*g].id.as_str()).collect(); ids.sort_unstable(); let id = ids.join(" "); (cs_rep::sha::sha256_hex(id.as_bytes()), id, u) }).collect();
        keyed.sort();
        let budget = if l.gain_budget_units == 0 { n_units } else { (l.gain_budget_units as usize).min(n_units) };
        let mut part = if l.gain_first_units == 0 { budget } else { l.gain_first_units as usize };
        let mut all = Tally { positions: 0, newly_right: 0, newly_wrong: 0, bettered_by: 0.0, worsened_by: 0.0, units: vec![] };
        let mut read = 0;
        let mut evidence = json!({});
        let mut reached: Option<(f64, usize)> = None;
        while read < budget {
            let upto = (read + part.max(1)).min(budget);
            let chunk: Vec<GameOf<P>> = keyed[read..upto].iter().flat_map(|k| members[k.2].iter().map(|g| games[*g].clone())).collect();
            // step 1: drop and fit again; the subject goes last; the measure's grade (its score read as 0 and 1 where it has no grade of its own)
            let without = match asked.measure.grade(asked.kept, &chunk, l.seed) {
                Ok(s) => s,
                Err(e) => return Outcome::NotDecided { why: format!("the measure erred on the kept: {e}"), evidence: json!({ "stream": stream }) },
            };
            let with = match asked.measure.grade(&with_subject, &chunk, l.seed) {
                Ok(s) => s,
                Err(e) => return Outcome::NotDecided { why: format!("the measure erred on the kept and the subject: {e}"), evidence: json!({ "stream": stream }) },
            };
            // steps 2 and 5: the units, harm counted apart
            let t = match tally_graded(&chunk, &without, &with) {
                Ok(t) => t,
                Err(e) => return Outcome::NotDecided { why: format!("a grade is not shaped as the games of `{set}`: {e}"), evidence: json!({ "stream": stream }) },
            };
            all.positions += t.positions; all.newly_right += t.newly_right; all.newly_wrong += t.newly_wrong;
            all.bettered_by += t.bettered_by; all.worsened_by += t.worsened_by;
            let in_order = order(&t.units);
            all.units.extend(in_order.into_iter().map(|i| t.units[i].clone()));
            read = upto;
            part *= 2;
            evidence = all.counts();
            evidence["units_in_set"] = json!(n_units);
            evidence["units_read"] = json!(read);
            evidence["sum_difference"] = json!(all.newly_right as i64 - all.newly_wrong as i64);
            evidence["stream"] = stream.clone();
            evidence["observed"] = json!(observed.name());
            if all.units.is_empty() { continue; }
            // (e) the e-value by betting, fed in the fixed order, stopped at the level
            let (e, tau) = stopped_capital(&all.observations(observed), threshold, l);
            reached = Some((e, tau));
            if e >= threshold { break; }
        }
        // (b) nothing to compare
        if all.units.is_empty() {
            evidence["stream"] = stream;
            return Outcome::NotDecided { why: format!("the choosing set `{set}` holds no counting unit with a position: nothing to compare"), evidence };
        }
        let observations = all.observations(observed);
        let total: f64 = observations.iter().sum();
        let means = all.observations(Observed::TheMeanDifference);
        evidence["mean_unit_difference"] = json!(means.iter().sum::<f64>() / means.len() as f64);
        let (e, tau) = reached.expect("a unit was fed");
        if e >= threshold {
            evidence["least_units"] = json!(least_count(threshold, l));
            evidence["e_value"] = json!(e);
            evidence["units_fed"] = json!(tau);
            return Outcome::Passed { evidence };
        }
        // (c) no gain: the sign on what was read
        if total <= 0.0 {
            return Outcome::Failed { reason: NO_GAIN, rules_out: RulesOut::Nothing, evidence };
        }
        // (d) the least count of the method at this place
        let least = least_count(threshold, l);
        evidence["least_units"] = json!(least);
        match least {
            Some(n) if (all.units.len() as u64) >= n => {}
            _ => {
                let need = least.map_or("no count of units".to_string(), |n| format!("{n} units"));
                return Outcome::NotDecided {
                    why: format!(
                        "the choosing set `{set}` has {} counting units; at place {place} of its stream the level is {alpha_t:.3e} and the method needs {need} to reach it whatever the candidate",
                        all.units.len()
                    ),
                    evidence,
                };
            }
        }
        evidence["e_value"] = json!(e);
        evidence["units_fed"] = json!(tau);
        Outcome::NotDecided {
            why: format!("the gain is above nothing but its e-value {e:.3} is below {threshold:.3}, the level of place {place}: more games, or an earlier place, might decide"),
            evidence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::planted::{cases, nulls, PlantedMeasure, Spot, Truth, World};
    use crate::gate::{Choosing, GameScore, Measure};

    /// the seeds of the standard planted world the check's own tests run on (those of the other checks' tests)
    const SEEDS: [u64; 2] = [80, 1];
    /// how many standard worlds the shares are taken over, and the first of their seeds: those of the planted test `the_swayed_one_fools_a_count_by_spots_only`,
    /// so that the numbers can be laid side by side
    const WORLDS: u64 = 200;
    const FIRST_WORLD: u64 = 1000;
    /// THE ALLOWANCE of a share over `WORLDS` worlds held to a level q: q plus this many standard errors of a share, sqrt(q (1 - q) / WORLDS)
    const ALLOWANCE_SE: f64 = 3.0;
    /// the plain one-sided test the planted test lays beside this check, recomputed here on the same worlds: level 0.05, z above the normal quantile
    const PLAIN_LEVEL: f64 = 0.05;
    const PLAIN_Z: f64 = 1.6449;
    /// the stream test: how many null candidates, from which seed of `nulls`, and the places (from 1) of the good large and the good small among them
    const STREAM_NULLS: usize = 20;
    const NULLS_SEED: u64 = 7;
    const PLACE_GOOD_LARGE: usize = 3;
    const PLACE_GOOD_SMALL: usize = 12;
    /// the seed of the shuffle of the labels in the control on shuffled labels
    const SHUFFLE_SEED: u64 = 99;
    /// the share of positions that the harmful candidate's newly right and newly wrong must each reach to count as large (the planted test's own bar)
    const HARM_LARGE: f64 = 0.03;
    /// the method on made-up observations: how many runs, of how many units
    const SIMULATED_RUNS: usize = 20_000;
    const SIMULATED_UNITS: usize = 40;

    fn allowance(level: f64, n: u64) -> f64 { level + ALLOWANCE_SE * (level * (1.0 - level) / n as f64).sqrt() }

    fn truth_word(t: &Truth) -> String { format!("{t:?}").split(' ').next().unwrap_or_default().to_string() }

    fn answer_word(o: &Outcome) -> String {
        match o {
            Outcome::Passed { evidence } => format!("passed {evidence}"),
            Outcome::Failed { reason, evidence, .. } => format!("failed {reason} {evidence}"),
            Outcome::NotDecided { why, evidence } => format!("not decided ({why}) {evidence}"),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kind { Passed, NoGain, NotDecided }

    fn kind(o: &Outcome) -> Kind {
        match o {
            Outcome::Passed { .. } => Kind::Passed,
            Outcome::Failed { reason, rules_out, .. } => {
                assert_eq!((*reason, *rules_out), (NO_GAIN, RulesOut::Nothing), "the one refusal of `gain`");
                Kind::NoGain
            }
            Outcome::NotDecided { .. } => Kind::NotDecided,
        }
    }

    fn evidence(o: &Outcome) -> &Value {
        match o { Outcome::Passed { evidence } | Outcome::Failed { evidence, .. } | Outcome::NotDecided { evidence, .. } => evidence }
    }

    /// One world, ready to judge on: its choosing set, its measure and the default limits.
    struct Judge { choosing: Choosing<Spot>, measure: PlantedMeasure, limits: Limits }

    impl Judge {
        fn new(world: &World) -> Judge { Judge { choosing: world.choosing(), measure: world.measure(), limits: Limits::default() } }
        fn ask(&self, kept: &[&dyn Candidate<Spot>], subject: &dyn Candidate<Spot>, stream: Stream) -> Outcome {
            Gain.ask(subject, &Asked { kept, choosing: &self.choosing, measure: &self.measure, stream, limits: &self.limits })
        }
    }

    /// `f` of every world seed from `FIRST_WORLD`, over all cores; the answers in the order of the seeds
    fn over_worlds<T: Send>(f: impl Fn(u64) -> T + Sync) -> Vec<T> {
        let seeds: Vec<u64> = (FIRST_WORLD..FIRST_WORLD + WORLDS).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let chunk = seeds.len().div_ceil(threads);
        let f = &f;
        std::thread::scope(|s| {
            let handles: Vec<_> = seeds.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|&seed| f(seed)).collect::<Vec<T>>())).collect();
            handles.into_iter().flat_map(|h| h.join().expect("a thread of worlds")).collect()
        })
    }

    /// the level of the first place of a stream under the default limits
    fn first_level() -> f64 { level(Limits::default().gain_false_keep_rate, Stream::default()).1 }

    /// PLAN 82 part A: read a part at a time, the check answers as it does when it reads every game at once (the same kind of answer for every planted case; where
    /// it passes, the same e-value after the same count of units), and where it passes early it has asked the measure for fewer games.
    #[test]
    fn read_a_part_at_a_time_it_answers_the_same_and_asks_for_fewer_games() {
        let (mut cases_n, mut early) = (0, 0);
        for seed in SEEDS {
            let w = World::standard(seed);
            let whole = Judge::new(&w);
            let parts = Judge { limits: Limits { gain_first_units: 5, ..Limits::default() }, ..Judge::new(&w) };
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            for c in cases(&w) {
                let (a, b) = (whole.ask(&kept, c.candidate.as_ref(), Stream::default()), parts.ask(&kept, c.candidate.as_ref(), Stream::default()));
                assert_eq!(kind(&a), kind(&b), "seed {seed}, {}: whole {} ; in parts {}", c.candidate.name(), answer_word(&a), answer_word(&b));
                cases_n += 1;
                if kind(&a) == Kind::Passed {
                    assert_eq!((&evidence(&a)["e_value"], &evidence(&a)["units_fed"]), (&evidence(&b)["e_value"], &evidence(&b)["units_fed"]));
                    if evidence(&b)["units_read"].as_u64() < evidence(&b)["units_in_set"].as_u64() { early += 1; }
                }
            }
        }
        println!("OBS 82 gain in parts: {cases_n} planted cases over {} worlds answered alike; {early} keeps were reached before every game was asked for", SEEDS.len());
        assert!(early > 0, "no keep was reached early");
        // a budget below the set: what is not decided within it is not read further
        let w = World::standard(SEEDS[0]);
        let small = Judge { limits: Limits { gain_first_units: 5, gain_budget_units: 10, ..Limits::default() }, ..Judge::new(&w) };
        let base = w.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        for c in cases(&w) { let o = small.ask(&kept, c.candidate.as_ref(), Stream::default()); if let Some(r) = evidence(&o)["units_read"].as_u64() { assert!(r <= 10, "{} units read under a budget of 10", r); } }
    }

    /// ITS OWN TWO TESTS (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS), on the standard world: the trap it exists for, the swayed one, is not passed; the good
    /// large one is passed.
    #[test]
    fn gain_does_not_pass_the_swayed_one_and_passes_a_sound_one() {
        let w = World::standard(SEEDS[0]);
        let judge = Judge::new(&w);
        let base = w.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let cs = cases(&w);
        let swayed = cs.iter().find(|c| c.truth == Truth::SwayedByGame).expect("planted");
        let o = judge.ask(&kept, swayed.candidate.as_ref(), Stream::default());
        println!("OBS 80 gain (seed {}): swayed by game; {}", SEEDS[0], answer_word(&o));
        assert_ne!(kind(&o), Kind::Passed, "{}", answer_word(&o));
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted");
        let o = judge.ask(&kept, good.candidate.as_ref(), Stream::default());
        println!("OBS 80 gain (seed {}): good large; {}", SEEDS[0], answer_word(&o));
        assert_eq!(kind(&o), Kind::Passed, "{}", answer_word(&o));
        assert_eq!(<Gain as Check<Spot>>::card(&Gain).name, "gain");
        assert!(GAIN_CARD.src.contains("pub const GAIN_CARD"), "the card's src is this file");
        assert_eq!(GAIN_CARD.reasons, &[NO_GAIN]);
        assert_eq!((GAIN_CARD.cost, GAIN_CARD.state), (Cost::Fit, CheckState::Gating));
    }

    /// The plain one-sided z test the planted test lays beside this check: items taken as independent, the sd with divisor n - 1.
    fn plain_z(items: &[f64]) -> f64 {
        let n = items.len() as f64;
        let mean = items.iter().sum::<f64>() / n;
        let var = items.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        if var == 0.0 { 0.0 } else { mean / (var / n).sqrt() }
    }

    /// The plain test on positions and on units for `subject` over `kept` on the choosing set: (z by positions, z by units).
    fn plain_by_positions_and_units(judge: &Judge, kept: &[&dyn Candidate<Spot>], subject: &dyn Candidate<Spot>) -> (f64, f64) {
        let games = &judge.choosing.games;
        let before = judge.measure.score(kept, games, 0).expect("the planted measure scores");
        let mut k = kept.to_vec();
        k.push(subject);
        let after = judge.measure.score(&k, games, 0).expect("the planted measure scores");
        let unit = units_of(games);
        let mut per_unit = vec![0.0; unit.iter().max().map_or(0, |u| u + 1)];
        let mut per_position = Vec::new();
        for (g, (b, a)) in before.by_game.iter().zip(&after.by_game).enumerate() {
            for (p, q) in b.right.iter().zip(&a.right) {
                let d = f64::from(u8::from(*q)) - f64::from(u8::from(*p));
                per_position.push(d);
                per_unit[unit[g]] += d;
            }
        }
        (plain_z(&per_position), plain_z(&per_unit))
    }

    /// Over `WORLDS` standard worlds at the start of a stream: the share of worlds on which each planted case is passed, refused for no gain, or not decided.
    /// THE SWAYED ONE is held to the level of the first place (with the allowance for `WORLDS` worlds), printed beside the plain test counting positions and
    /// counting units on the same worlds; every empty case likewise; the good large one is passed on most worlds; the good small one is printed, not asserted.
    #[test]
    fn over_many_worlds_at_the_start_of_a_stream() {
        let per_world = over_worlds(|seed| {
            let w = World::standard(seed);
            let judge = Judge::new(&w);
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            let cs = cases(&w);
            let answers: Vec<(String, String, Kind, Option<f64>, u64)> = cs
                .iter()
                .map(|c| {
                    let o = judge.ask(&kept, c.candidate.as_ref(), Stream::default());
                    let units = evidence(&o)["units"].as_u64().unwrap_or(0);
                    (c.candidate.name(), truth_word(&c.truth), kind(&o), evidence(&o)["e_value"].as_f64(), units)
                })
                .collect();
            let swayed = cs.iter().find(|c| c.truth == Truth::SwayedByGame).expect("planted");
            (answers, plain_by_positions_and_units(&judge, &kept, swayed.candidate.as_ref()))
        });
        let n = per_world.len() as f64;
        let q = first_level();
        let bar = allowance(q, WORLDS);
        let units: Vec<u64> = per_world.iter().map(|(a, _)| a.iter().map(|x| x.4).max().unwrap_or(0)).collect();
        println!(
            "OBS 80 gain: {WORLDS} standard worlds (seeds {FIRST_WORLD} and up), place 1 of a stream: level {q:.4} (e-value at least {:.1}); counting units in the choosing set: least {} most {} mean {:.1}; allowance for {WORLDS} worlds {bar:.4}",
            1.0 / q,
            units.iter().min().unwrap_or(&0),
            units.iter().max().unwrap_or(&0),
            units.iter().sum::<u64>() as f64 / n
        );
        let names: Vec<(String, String)> = per_world[0].0.iter().map(|(name, truth, ..)| (name.clone(), truth.clone())).collect();
        let mut passed_share: HashMap<String, f64> = HashMap::new();
        for (i, (name, truth)) in names.iter().enumerate() {
            let count = |k: Kind| per_world.iter().filter(|(a, _)| a[i].2 == k).count() as f64 / n;
            let (p, f, d) = (count(Kind::Passed), count(Kind::NoGain), count(Kind::NotDecided));
            let mut es: Vec<f64> = per_world.iter().filter_map(|(a, _)| a[i].3).collect();
            es.sort_by(f64::total_cmp);
            let median = es.get(es.len() / 2).map_or("-".to_string(), |e| format!("{e:.3}"));
            println!("OBS 80 gain ({WORLDS} worlds): {name}; truth {truth}; passed {p:.3}, refused no_gain {f:.3}, not decided {d:.3}; median e-value where computed {median}");
            passed_share.insert(truth.clone() + " " + name, p);
            match truth.as_str() {
                "Null" | "Shuffled" | "Constant" | "NeverFires" | "Repeat" | "Complement" | "Harmful" | "GameMemoriser" | "Degenerate" | "SwayedByGame" => {
                    assert!(p <= bar, "{name}: passed on {p:.3} of worlds, above {bar:.4}")
                }
                "Breaks" => assert_eq!(d, 1.0, "{name}: the measure errs, never decided"),
                _ => {}
            }
        }
        let swayed = per_world[0].0.iter().position(|a| a.1 == "SwayedByGame").expect("planted");
        let p = per_world.iter().filter(|(a, _)| a[swayed].2 == Kind::Passed).count() as f64 / n;
        let by_positions = per_world.iter().filter(|(_, (zs, _))| *zs > PLAIN_Z).count() as f64 / n;
        let by_units = per_world.iter().filter(|(_, (_, zu))| *zu > PLAIN_Z).count() as f64 / n;
        println!(
            "OBS 80 gain: swayed by game over {WORLDS} worlds: passed by `gain` on {p:.3} (its level {q:.4}, allowance {bar:.4}); the plain one-sided z test at level {PLAIN_LEVEL} on the same worlds calls it real on {by_positions:.3} counting positions, {by_units:.3} counting units"
        );
        let large = passed_share["Good planted: good large"];
        let small = passed_share["Good planted: good small"];
        println!("OBS 80 gain: power over {WORLDS} worlds at place 1: good large passed on {large:.3}, good small on {small:.3}");
        assert!(p <= bar, "the swayed one passed on {p:.3} of worlds");
        assert!(large > 0.5, "the good large one is passed on most worlds: {large:.3}");
    }

    /// The candidates of one stream: the nulls in order, with the good large and the good small put at their places (from 1) when `goods` is given.
    fn mixed<'a>(ns: &'a [Box<dyn Candidate<Spot>>], goods: Option<(&'a dyn Candidate<Spot>, &'a dyn Candidate<Spot>)>) -> Vec<(&'a dyn Candidate<Spot>, bool)> {
        let mut out: Vec<(&dyn Candidate<Spot>, bool)> = Vec::new();
        let mut rest = ns.iter();
        let total = ns.len() + if goods.is_some() { 2 } else { 0 };
        for place in 1..=total {
            match goods {
                Some((large, _)) if place == PLACE_GOOD_LARGE => out.push((large, true)),
                Some((_, small)) if place == PLACE_GOOD_SMALL => out.push((small, true)),
                _ => out.push((rest.next().expect("a null for every other place").as_ref(), false)),
            }
        }
        out
    }

    /// One world's stream: every candidate judged in turn with the counts carried forward (judged + 1 each, kept + 1 on each pass), and each pass joining the
    /// kept, last, as the gate would. Returns (false keeps, true keeps).
    fn run_stream(seed: u64, with_goods: bool) -> (u64, u64) {
        let w = World::standard(seed);
        let judge = Judge::new(&w);
        let base = w.baseline();
        let cs = cases(&w);
        let large = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted").candidate.as_ref();
        let small = cs.iter().find(|c| c.candidate.name() == "planted: good small").expect("planted").candidate.as_ref();
        let ns = nulls(&w, STREAM_NULLS + if with_goods { 0 } else { 2 }, NULLS_SEED);
        let order = mixed(&ns, if with_goods { Some((large, small)) } else { None });
        let mut kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let mut stream = Stream::default();
        let (mut false_keeps, mut true_keeps) = (0, 0);
        for (c, good) in order {
            let o = judge.ask(&kept, c, stream);
            stream.judged += 1;
            if kind(&o) == Kind::Passed {
                stream.kept += 1;
                kept.push(c);
                if good { true_keeps += 1 } else { false_keeps += 1 }
            }
        }
        (false_keeps, true_keeps)
    }

    /// THE STREAM: in each world the nulls and the two good ones judged one after another, the counts carried forward. Over the worlds: the false keeps, the
    /// true keeps, the share of false among the kept (the false discovery rate e-LOND bounds by the rate of false keeps) within its allowance. Then the same
    /// with every candidate null: the share of worlds with any keep, within the same allowance.
    #[test]
    fn a_stream_of_candidates_keeps_few_false() {
        let rate = Limits::default().gain_false_keep_rate;
        let bar = allowance(rate, WORLDS);
        let mixed_runs = over_worlds(|seed| run_stream(seed, true));
        let (false_keeps, true_keeps): (u64, u64) = mixed_runs.iter().fold((0, 0), |(f, t), (a, b)| (f + a, t + b));
        let fdp: Vec<f64> = mixed_runs.iter().map(|(f, t)| if f + t == 0 { 0.0 } else { *f as f64 / (f + t) as f64 }).collect();
        let fdr = fdp.iter().sum::<f64>() / fdp.len() as f64;
        let pooled = if false_keeps + true_keeps == 0 { 0.0 } else { false_keeps as f64 / (false_keeps + true_keeps) as f64 };
        let large_kept = mixed_runs.iter().filter(|(_, t)| *t > 0).count();
        println!(
            "OBS 80 gain stream: {WORLDS} worlds, {STREAM_NULLS} nulls with the good large at place {PLACE_GOOD_LARGE} and the good small at place {PLACE_GOOD_SMALL}: false keeps {false_keeps}, true keeps {true_keeps} (worlds with a true keep {large_kept}); share of false among the kept, mean over worlds {fdr:.4}, pooled {pooled:.4}; rate of false keeps {rate}, allowance {bar:.4}"
        );
        assert!(fdr <= bar, "the share of false among the kept {fdr:.4} is above {bar:.4}");
        let null_runs = over_worlds(|seed| run_stream(seed, false));
        let any = null_runs.iter().filter(|(f, _)| *f > 0).count() as f64 / null_runs.len() as f64;
        let all_false: u64 = null_runs.iter().map(|(f, _)| f).sum();
        println!(
            "OBS 80 gain stream: {WORLDS} worlds, {} nulls only: worlds with any keep {any:.4} ({all_false} keeps in all); allowance {bar:.4}",
            STREAM_NULLS + 2
        );
        assert!(any <= bar, "worlds with any keep of a null {any:.4} above {bar:.4}");
    }

    /// the places (from 1, no keep before) at which the power on the good ones is printed
    const PLACES: [u64; 5] = [1, 2, 3, 5, 10];

    /// WHAT THIS SIZE OF SET CANNOT DECIDE: the share of worlds on which the good large and the good small are passed at later places of a stream with no keep
    /// before them, beside the level and the least count of each place. Printed, not asserted (a finding, not a target).
    #[test]
    fn power_by_place_in_the_stream() {
        let per_world = over_worlds(|seed| {
            let w = World::standard(seed);
            let judge = Judge::new(&w);
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            let cs = cases(&w);
            let pick = |name: &str| cs.iter().find(|c| c.candidate.name() == name).expect("planted").candidate.as_ref();
            let (large, small) = (pick("planted: good large"), pick("planted: good small"));
            PLACES
                .iter()
                .map(|&t| {
                    let at = Stream { judged: t - 1, kept: 0 };
                    (kind(&judge.ask(&kept, large, at)) == Kind::Passed, kind(&judge.ask(&kept, small, at)) == Kind::Passed)
                })
                .collect::<Vec<_>>()
        });
        let l = Limits::default();
        for (i, &t) in PLACES.iter().enumerate() {
            let (_, alpha_t) = level(l.gain_false_keep_rate, Stream { judged: t - 1, kept: 0 });
            let large = per_world.iter().filter(|r| r[i].0).count() as f64 / per_world.len() as f64;
            let small = per_world.iter().filter(|r| r[i].1).count() as f64 / per_world.len() as f64;
            let least = least_count(1.0 / alpha_t, &l).map_or("-".to_string(), |n| n.to_string());
            println!(
                "OBS 80 gain power by place ({WORLDS} worlds, no keep before): place {t}: level {alpha_t:.5} (e-value at least {:.0}), least count {least} units; good large passed on {large:.3}, good small on {small:.3}",
                1.0 / alpha_t
            );
        }
    }

    /// THE CONTROL ON SHUFFLED LABELS: on every world with its right answers shuffled, no planted case is passed at the start of a stream.
    #[test]
    fn under_shuffled_labels_nothing_is_passed() {
        let per_world = over_worlds(|seed| {
            let w = World::standard(seed).with_shuffled_labels(SHUFFLE_SEED);
            let judge = Judge::new(&w);
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            cases(&w).iter().map(|c| (c.candidate.name(), kind(&judge.ask(&kept, c.candidate.as_ref(), Stream::default())))).collect::<Vec<_>>()
        });
        let all: Vec<&(String, Kind)> = per_world.iter().flatten().collect();
        let count = |k: Kind| all.iter().filter(|(_, x)| *x == k).count();
        let passed: Vec<&String> = all.iter().filter(|(_, x)| *x == Kind::Passed).map(|(n, _)| n).collect();
        println!(
            "OBS 80 gain shuffled labels: {WORLDS} worlds, {} judgings: passed {}, refused no_gain {}, not decided {}; passed: {passed:?}",
            all.len(),
            count(Kind::Passed),
            count(Kind::NoGain),
            count(Kind::NotDecided)
        );
        assert!(passed.is_empty(), "passed under shuffled labels: {passed:?}");
    }

    /// HARM COUNTED APART: on the harmful one the evidence holds two large counts, newly right and newly wrong, with a small difference, and the units helped
    /// and hurt.
    #[test]
    fn harm_is_counted_apart() {
        for seed in [SEEDS[0], SEEDS[1], 2, 3] {
            let w = World::standard(seed);
            let judge = Judge::new(&w);
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            let cs = cases(&w);
            let harm = cs.iter().find(|c| c.truth == Truth::Harmful).expect("planted");
            let o = judge.ask(&kept, harm.candidate.as_ref(), Stream::default());
            let e = evidence(&o);
            println!("OBS 80 gain harm apart (seed {seed}): {}", answer_word(&o));
            let (up, down, all) = (e["newly_right"].as_u64().unwrap(), e["newly_wrong"].as_u64().unwrap(), e["positions"].as_u64().unwrap());
            let (u, d) = (up as f64 / all as f64, down as f64 / all as f64);
            assert!(u >= HARM_LARGE && d >= HARM_LARGE, "both counts large: {u:.4} {d:.4}");
            assert!((u - d).abs() < u.min(d) / 2.0, "their difference is small: {u:.4} {d:.4}");
            assert!(e["units_helped"].as_u64().unwrap() > 0 && e["units_hurt"].as_u64().unwrap() > 0, "units helped and hurt both counted");
            assert_eq!(e["sum_difference"].as_i64().unwrap(), up as i64 - down as i64);
            assert_ne!(kind(&o), Kind::Passed);
        }
    }

    /// A measure that answers one position fewer in every game: a score not shaped as the games.
    struct Short(PlantedMeasure);

    impl Measure<Spot> for Short {
        fn key(&self) -> String { self.0.key() }
        fn score(&self, kept: &[&dyn Candidate<Spot>], games: &[GameOf<Spot>], seed: u64) -> Result<Score, String> {
            let mut s = self.0.score(kept, games, seed)?;
            for g in s.by_game.iter_mut() { g.right.pop(); }
            Ok(s)
        }
    }

    /// THE GAPS: an empty set, a set of one unit, a place deep in the stream, a score of the wrong shape, a measure that errs and limits out of range are
    /// not decided; the order of the games in the set changes nothing.
    #[test]
    fn what_it_cannot_decide_is_not_decided() {
        let w = World::standard(SEEDS[0]);
        let judge = Judge::new(&w);
        let base = w.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let cs = cases(&w);
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted").candidate.as_ref();
        let ask_on = |choosing: &Choosing<Spot>, measure: &dyn Measure<Spot>, stream: Stream, limits: &Limits| {
            Gain.ask(good, &Asked { kept: &kept, choosing, measure, stream, limits })
        };
        let d = Limits::default();
        let empty = Choosing { name: "empty".into(), key: "empty".into(), games: vec![] };
        let o = ask_on(&empty, &judge.measure, Stream::default(), &d);
        println!("OBS 80 gain gaps: empty set; {}", answer_word(&o));
        assert_eq!(kind(&o), Kind::NotDecided);
        let first = &judge.choosing.games[0];
        let one: Vec<GameOf<Spot>> = judge.choosing.games.iter().filter(|g| g.id == first.id || Some(&g.id) == first.twin.as_ref()).cloned().collect();
        let one = Choosing { name: "one unit".into(), key: "one unit".into(), games: one };
        let o = ask_on(&one, &judge.measure, Stream::default(), &d);
        println!("OBS 80 gain gaps: one unit of {} games; {}", one.games.len(), answer_word(&o));
        assert_eq!(kind(&o), Kind::NotDecided);
        let deep = Stream { judged: 1_000_000_000, kept: 0 };
        let o = ask_on(&judge.choosing, &judge.measure, deep, &d);
        println!("OBS 80 gain gaps: good large at place {}; {}", deep.judged + 1, answer_word(&o));
        assert_eq!(kind(&o), Kind::NotDecided);
        assert!(evidence(&o)["least_units"].as_u64().unwrap() > evidence(&o)["units"].as_u64().unwrap());
        let o = ask_on(&judge.choosing, &Short(judge.measure.clone()), Stream::default(), &d);
        println!("OBS 80 gain gaps: a score one position short; {}", answer_word(&o));
        assert_eq!(kind(&o), Kind::NotDecided);
        let breaks = cs.iter().find(|c| c.truth == Truth::Breaks).expect("planted");
        let o = judge.ask(&kept, breaks.candidate.as_ref(), Stream::default());
        println!("OBS 80 gain gaps: breaks; {}", answer_word(&o));
        assert_eq!(kind(&o), Kind::NotDecided);
        for bad in [Limits { gain_false_keep_rate: 0.0, ..d }, Limits { gain_bet_cap: 1.5, ..d }, Limits { gain_prior_weight: 0.0, ..d }] {
            assert_eq!(kind(&ask_on(&judge.choosing, &judge.measure, Stream::default(), &bad)), Kind::NotDecided);
        }
        // the order of the games changes nothing: the units are fed by the hash of their ids
        let mut reversed = judge.choosing.clone();
        reversed.games.reverse();
        let a = ask_on(&judge.choosing, &judge.measure, Stream::default(), &d);
        let b = ask_on(&reversed, &judge.measure, Stream::default(), &d);
        assert_eq!(a, b, "the same answer whatever the order of the games");
        // a later place with keeps before it: the level of e-LOND, alpha gamma_t (kept + 1)
        let (t, a5) = level(d.gain_false_keep_rate, Stream { judged: 4, kept: 2 });
        assert_eq!(t, 5);
        assert!((a5 - d.gain_false_keep_rate * 3.0 / 30.0).abs() < 1e-15);
        let sum: f64 = (1..=1_000_000u64).map(weight).sum();
        assert!(sum < 1.0 && sum > 1.0 - 1e-5, "the weights sum to 1: {sum}");
    }

    /// SplitMix64, for the made-up observations below.
    struct Mix(u64);
    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    }

    /// one made-up observation in [-1, 1]
    type Draw = Box<dyn Fn(&mut Mix) -> f64>;

    /// THE METHOD ON MADE-UP OBSERVATIONS, no world: no difference leaves the wealth at 1; under two bounded nulls of mean nothing (a fair coin of -1 and +1,
    /// the widest, and a uniform draw in [-1, 1]) the stopped e-value has mean at most 1 and crosses the level of place 1 at most at that level; all +1 crosses
    /// no sooner than the least count.
    #[test]
    fn the_betting_is_an_e_value() {
        let l = Limits::default();
        let threshold = 1.0 / first_level();
        assert_eq!(stopped_capital(&[0.0; SIMULATED_UNITS], threshold, &l), (1.0, SIMULATED_UNITS));
        let mut rng = Mix(80);
        let draws: [(&str, Draw); 2] =
            [("fair coin of -1 and +1", Box::new(|r: &mut Mix| if r.next().is_multiple_of(2) { -1.0 } else { 1.0 })), ("uniform in [-1, 1]", Box::new(|r: &mut Mix| 2.0 * r.unit() - 1.0))];
        for (name, draw) in draws.iter() {
            let (mut sum, mut sq, mut crossed) = (0.0, 0.0, 0usize);
            for _ in 0..SIMULATED_RUNS {
                let xs: Vec<f64> = (0..SIMULATED_UNITS).map(|_| draw(&mut rng)).collect();
                let (e, _) = stopped_capital(&xs, threshold, &l);
                sum += e;
                sq += e * e;
                if e >= threshold { crossed += 1; }
            }
            let n = SIMULATED_RUNS as f64;
            let mean = sum / n;
            let se = ((sq / n - mean * mean) / n).sqrt();
            let share = crossed as f64 / n;
            println!(
                "OBS 80 gain method: null {name}, {SIMULATED_RUNS} runs of {SIMULATED_UNITS} units: mean stopped e-value {mean:.4} (se {se:.4}); crossed {threshold:.1} on {share:.4} (level {:.4})",
                1.0 / threshold
            );
            assert!(mean <= 1.0 + ALLOWANCE_SE * se, "an e-value has mean at most 1");
            assert!(share <= 1.0 / threshold + ALLOWANCE_SE * ((1.0 / threshold) / n).sqrt(), "Ville: it crosses at most at the level");
        }
        let (e, tau) = stopped_capital(&[1.0; SIMULATED_UNITS], threshold, &l);
        let least = least_count(threshold, &l).expect("reachable");
        println!("OBS 80 gain method: all +1 crosses {threshold:.1} after {tau} units (e-value {e:.2}); the least count by the cap {least}");
        assert!(e >= threshold && tau as u64 >= least);
        let mut few = vec![1.0; (least - 1) as usize];
        assert!(stopped_capital(&few, threshold, &l).0 < threshold, "fewer than the least count cannot cross");
        few.push(1.0);
        println!("OBS 80 gain method: all +1 over exactly the least count {least}: e-value {:.2}", stopped_capital(&few, threshold, &l).0);
    }

    /// A score built by hand, for the tally alone: two games that are twins and one game alone.
    #[test]
    fn the_tally_counts_harm_apart_by_unit() {
        let game = |id: &str, twin: Option<&str>, n: usize| GameOf::<u8> { id: id.into(), twin: twin.map(String::from), positions: vec![0; n] };
        let games = vec![game("a", Some("b"), 2), game("c", None, 2), game("b", Some("a"), 2)];
        let score = |rs: [[bool; 2]; 3]| Score {
            by_game: games.iter().zip(rs).map(|(g, r)| GameScore { game: g.id.clone(), right: r.to_vec() }).collect(),
        };
        let without = score([[false, true], [true, true], [false, false]]);
        let with = score([[true, true], [false, true], [true, false]]);
        let t = tally(&games, &without, &with).unwrap();
        assert_eq!((t.positions, t.newly_right, t.newly_wrong), (6, 2, 1));
        let by_id: HashMap<&str, (u64, i64)> = t.units.iter().map(|u| (u.id.as_str(), (u.positions, u.sum))).collect();
        assert_eq!(by_id["a b"], (4, 2));
        assert_eq!(by_id["c"], (2, -1));
        assert_eq!((t.helped(), t.hurt()), (1, 1));
        // each unit's sum over its own count of positions, the units in the order first met
        assert_eq!(t.observations(Observed::TheMeanDifference), vec![0.5, -0.5]);
        assert_eq!(t.observations(Observed::TheSign), vec![1.0, -1.0]);
        let short = Score { by_game: without.by_game[..2].to_vec() };
        assert!(tally(&games, &short, &with).is_err());
    }

    // -------------------------------------------------------------------------------------------------------------------------- plan 88 stage S19: the grade

    /// PLAN 88 stage S19: A MEASURE OF RIGHT AND WRONG, READ THROUGH THE GRADE, GIVES THE EVIDENCE OF BEFORE. On two standard planted worlds, for every planted
    /// case the measure can score, the numbers of the evidence are laid beside the arithmetic of the check as it was before the grade, made here again from the
    /// two scores alone: the positions, the newly right and the newly wrong, the units helped and hurt, the count difference, the mean of the units' observations
    /// and, where the check computed one, the e-value (each unit's observation its integer sum over its own count, the units fed in the order of the hash of
    /// their ids). Equal to the bit; and the two sums of the grade equal the two counts.
    #[test]
    fn a_measure_of_right_and_wrong_gives_the_evidence_of_before_through_the_grade() {
        let mut compared = 0;
        for seed in SEEDS {
            let w = World::standard(seed);
            let judge = Judge::new(&w);
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            let games = &judge.choosing.games;
            let threshold = 1.0 / first_level();
            for c in cases(&w) {
                let o = judge.ask(&kept, c.candidate.as_ref(), Stream::default());
                let e = evidence(&o);
                let mut with = kept.clone();
                with.push(c.candidate.as_ref());
                let (Ok(before), Ok(after)) = (judge.measure.score(&kept, games, 0), judge.measure.score(&with, games, 0)) else { continue };
                // the arithmetic of before: integer sums by unit
                let unit = units_of(games);
                let n_units = unit.iter().max().map_or(0, |u| u + 1);
                let mut members: Vec<Vec<&str>> = vec![vec![]; n_units];
                let mut sums = vec![(0u64, 0i64); n_units];
                let (mut positions, mut up, mut down) = (0u64, 0u64, 0u64);
                for (g, game) in games.iter().enumerate() {
                    members[unit[g]].push(game.id.as_str());
                    for (b, a) in before.by_game[g].right.iter().zip(&after.by_game[g].right) {
                        positions += 1;
                        sums[unit[g]].0 += 1;
                        match (b, a) { (false, true) => { up += 1; sums[unit[g]].1 += 1; } (true, false) => { down += 1; sums[unit[g]].1 -= 1; } _ => {} }
                    }
                }
                let mut keyed: Vec<(String, String, (u64, i64))> = members.into_iter().zip(sums).filter(|(_, (n, _))| *n > 0).map(|(mut m, s)| { m.sort_unstable(); let id = m.join(" "); (cs_rep::sha::sha256_hex(id.as_bytes()), id, s) }).collect();
                keyed.sort();
                let observations: Vec<f64> = keyed.iter().map(|(_, _, (n, s))| *s as f64 / *n as f64).collect();
                let total: f64 = observations.iter().sum();
                let name = c.candidate.name();
                assert_eq!((e["positions"].as_u64(), e["newly_right"].as_u64(), e["newly_wrong"].as_u64()), (Some(positions), Some(up), Some(down)), "{name}");
                assert_eq!((e["bettered_by"].as_f64(), e["worsened_by"].as_f64()), (Some(up as f64), Some(down as f64)), "{name}: with grades of 0 and 1 the sums are the counts");
                assert_eq!(e["sum_difference"].as_i64(), Some(up as i64 - down as i64), "{name}");
                assert_eq!(e["units"].as_u64(), Some(keyed.len() as u64), "{name}");
                assert_eq!(e["units_helped"].as_u64(), Some(keyed.iter().filter(|k| k.2 .1 > 0).count() as u64), "{name}");
                assert_eq!(e["units_hurt"].as_u64(), Some(keyed.iter().filter(|k| k.2 .1 < 0).count() as u64), "{name}");
                assert_eq!(e["mean_unit_difference"].as_f64(), Some(total / observations.len() as f64), "{name}");
                if let Some(ev) = e["e_value"].as_f64() {
                    let (old, tau) = stopped_capital(&observations, threshold, &Limits::default());
                    assert_eq!((ev, e["units_fed"].as_u64()), (old, Some(tau as u64)), "{name}");
                }
                compared += 1;
            }
        }
        println!("OBS 88 S19 gain through the grade: {compared} planted cases over {} worlds give the evidence of before, to the bit", SEEDS.len());
        assert!(compared > 10, "{compared}");
    }

    /// A position of the graded made-up world: (game, position).
    type At = (u32, u32);

    /// A candidate of the graded made-up world: known by its name alone, read as nothing (the made-up measure looks only at which are kept).
    struct Named(&'static str);
    impl Candidate<At> for Named {
        fn name(&self) -> String { self.0.to_string() }
        fn key(&self) -> String { self.0.to_string() }
        fn rests_on(&self) -> Vec<String> { vec![] }
        fn read(&self, _p: &At) -> Result<crate::gate::Reading, String> { Ok(crate::gate::Reading::Absent) }
    }

    /// THE GRADED MADE-UP WORLD: a grade a position from what is kept. With nothing kept, a base in [0.25, 0.65] drawn for the position; with `real` kept, the
    /// base raised by 0.25 give or take 0.05; with `noise` kept, the base moved by a draw in [-0.2, 0.2] of mean nothing; with `outside` kept, 1.5 at every
    /// position (a grade outside [0, 1]). Every draw is fixed by the position and the salt, so a grade is a function of its arguments.
    struct GradedWorld { salt: u64 }
    impl GradedWorld {
        fn draw(&self, (g, p): At, which: u64) -> f64 { let mut m = Mix(self.salt ^ (u64::from(g) << 32) ^ (u64::from(p) << 8) ^ which); m.next(); m.unit() }
    }
    impl crate::gate::Measure<At> for GradedWorld {
        fn key(&self) -> String { format!("the graded made-up world {}", self.salt) }
        fn score(&self, kept: &[&dyn Candidate<At>], games: &[GameOf<At>], seed: u64) -> Result<Score, String> {
            let g = self.grade(kept, games, seed)?;
            Ok(Score { by_game: g.by_game.into_iter().map(|x| crate::gate::GameScore { game: x.game, right: x.grade.iter().map(|v| *v == 1.0).collect() }).collect() })
        }
        fn grade(&self, kept: &[&dyn Candidate<At>], games: &[GameOf<At>], _seed: u64) -> Result<Grade, String> {
            let has = |n: &str| kept.iter().any(|k| k.key() == n);
            Ok(Grade { by_game: games.iter().map(|game| crate::gate::GameGrade { game: game.id.clone(), grade: game.positions.iter().map(|at| {
                if has("outside") { return 1.5; }
                let mut x = 0.25 + 0.4 * self.draw(*at, 1);
                if has("real") { x += 0.25 + 0.1 * (self.draw(*at, 2) - 0.5); }
                if has("noise") { x += 0.4 * (self.draw(*at, 3) - 0.5); }
                x
            }).collect() }).collect() })
        }
    }

    /// the games of the graded made-up world: how many, of how many positions each
    const GRADED_GAMES: u32 = 60;
    const GRADED_POSITIONS: u32 = 8;

    /// PLAN 88 stage S19: A GRADED MEASURE, the check's own two tests for the grade. On the graded made-up world (`GRADED_GAMES` games of `GRADED_POSITIONS`
    /// positions, each game its own unit), at the first place of a stream: a gain that is real (a quarter of the scale at every position) is passed; a change of
    /// zero mean (a draw in [-0.2, 0.2] a position) is not passed, and its evidence counts positions bettered and worsened apart with their two sums; a measure
    /// whose grade leaves [0, 1] is not decided.
    #[test]
    fn a_graded_gain_that_is_real_passes_and_graded_noise_does_not() {
        let games: Vec<GameOf<At>> = (0..GRADED_GAMES).map(|g| GameOf { id: format!("g{g}"), twin: None, positions: (0..GRADED_POSITIONS).map(|p| (g, p)).collect() }).collect();
        let choosing = Choosing { name: "graded".into(), key: "graded".into(), games };
        let measure = GradedWorld { salt: 88 };
        let limits = Limits::default();
        let ask = |subject: &dyn Candidate<At>| Gain.ask(subject, &Asked { kept: &[], choosing: &choosing, measure: &measure, stream: Stream::default(), limits: &limits });
        let real = ask(&Named("real"));
        println!("OBS 88 S19 gain graded: a real gain of 0.25 a position; {}", answer_word(&real));
        assert_eq!(kind(&real), Kind::Passed, "{}", answer_word(&real));
        let e = evidence(&real);
        assert!(e["bettered_by"].as_f64().unwrap() > 0.0 && e["worsened_by"].as_f64() == Some(0.0), "{e}");
        let noise = ask(&Named("noise"));
        println!("OBS 88 S19 gain graded: a change of zero mean; {}", answer_word(&noise));
        assert_ne!(kind(&noise), Kind::Passed, "{}", answer_word(&noise));
        let e = evidence(&noise);
        let (up, down) = (e["newly_right"].as_u64().unwrap(), e["newly_wrong"].as_u64().unwrap());
        let (by, worse) = (e["bettered_by"].as_f64().unwrap(), e["worsened_by"].as_f64().unwrap());
        assert!(up > 0 && down > 0 && by > 0.0 && worse > 0.0, "harm counted apart: {e}");
        assert!(by < up as f64 && worse < down as f64, "a degree, not a count: {e}");
        let outside = ask(&Named("outside"));
        assert_eq!(kind(&outside), Kind::NotDecided, "{}", answer_word(&outside));
        assert!(answer_word(&outside).contains("not in [0, 1]"), "{}", answer_word(&outside));
    }
}
