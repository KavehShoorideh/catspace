//! PLAN 88 stage S20 (SYSTEM_SPEC 9, the block "The gain by the sign"; ledger row 167; piece: the sleep). THE CHECK `gain_by_sign`: A KIND of the check `gain`
//! (the kind kept; `gain.rs` holds the method and the one body, `ask_observing`), differing in ONE thing, what of a counting unit is the observation.
//!
//! WHY IT EXISTS (the why-not of the kind kept, on a measure that GRADES): `gain` feeds the betting a unit's mean difference of grade, x_u in [-1, 1]. With a
//! measure of right and wrong a unit's mean moves by whole positions; with a grade (plan 88 stage S19: the expected score the engine's first move gives up) the
//! differences are small beside the range the bet must cover, so the capital hardly grows though most units are helped: on the engine's own 200 games (one run,
//! a guide) 67 units of 100 were helped and 33 hurt, the mean unit difference was near 0.006, and the e-value was 1.2 against the 40 of the first place.
//!
//! INTERFACE (written before the body). `GainBySign` implements `Check<P>` for every `P`; `GAIN_BY_SIGN_CARD` is its card. Called by `runner::judge` through a
//! profile that asks it (`core_by_sign`), never beside `gain` in one profile (two askings of one stream would each need their own place).
//!   takes    what `gain` takes: the subject, `asked.kept`, `asked.choosing`, `asked.measure` (two calls of `grade`), `asked.stream`, the limits of piece F.
//!   returns  what `gain` returns, with the observation of a unit s_u = +1 when the unit's summed difference of grade is above nothing (helped), -1 when below
//!            (hurt), 0 when nothing: `Passed` when the e-value of the signs reaches the level of the place; `Failed { no_gain }` when the units helped are not
//!            more than the units hurt; `NotDecided` otherwise as in `gain`. The evidence is `gain`'s, with `observed` naming the kind; `mean_unit_difference`
//!            stays the mean of the units' mean differences, so the size of the gain is printed beside a pass by the sign.
//!
//! THE METHOD: steps 1, 3, 4 and 5 of `gain.rs`, unchanged. Step 2's unit is unchanged; its observation is the sign. That is THE SIGN TEST of the same source
//! as step 1 (Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, JASA 2018, arXiv 1604.04173, section 6.2, which gives the sign test beside the z and the Wilcoxon
//! test for the excess error of the model without a covariate), here on the unit's summed excess and not on a position's, and as an e-value by betting and not
//! a p-value: X_u = (1 + s_u) / 2 in {0, 1/2, 1}, a bounded variable, the null mean 1/2, the same capital and the same aGRAPA bets (arXiv 2010.09686).
//! THE NULL, said honestly, IS ANOTHER ONE: E[s_u] <= 0, a unit is not helped more often than it is hurt. It is not the null of `gain` (the mean gain is not
//! above nothing): a subject that helps most units a little and hurts a few much can pass here with a mean gain below nothing. So a pass here says HOW OFTEN,
//! not HOW MUCH; the evidence prints the mean beside it, and the profile that asks this check is not the full one (no standing that play may read).
//! DEVIATIONS, named: a unit neither helped nor hurt is kept as the observation 0 (X = 1/2, which moves the capital by nothing), where the sign test of the
//! textbooks drops ties; the null covers it (E[s_u] <= 0 still bounds each factor's mean by 1).
use crate::gate::checks::gain::{ask_observing, Observed, NO_GAIN};
use crate::gate::{Asked, Candidate, Check, CheckCard, CheckState, Cost, Outcome};

/// THE CARD of the check `gain_by_sign`. Its source is this file and the file of the body it shares, so mending either expires its answers.
pub const GAIN_BY_SIGN_CARD: CheckCard = CheckCard {
    name: "gain_by_sign",
    guards: "what `gain` guards (a keep made on luck, on dependent positions, or by trying many candidates against one set), where the measure grades by degrees and a unit's mean difference is small beside the range of the bet, so that `gain` cannot decide",
    source: "the check `gain` with the unit's observation replaced by its sign: the sign test of LOCO (Lei et al., JASA 2018, arXiv 1604.04173, section 6.2) on the counting unit, as an e-value by betting (Waudby-Smith and Ramdas, JRSSB 2024, arXiv 2010.09686, aGRAPA) under e-LOND (Xu and Ramdas, AISTATS 2024, arXiv 2311.06412)",
    reasons: &[NO_GAIN],
    cost: Cost::Fit,
    state: CheckState::Gating,
    why_state: "gating within the profile `core_by_sign`, which is not the full profile: its null is how often a unit is helped, not how much, so a keep under it gives no standing that play may read (plan 88 stage S20)",
    src: concat!(include_str!("gain_by_sign.rs"), include_str!("gain.rs")),
};

/// THE CHECK `gain_by_sign`. It holds nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct GainBySign;

impl<P: Clone> Check<P> for GainBySign {
    fn card(&self) -> CheckCard { GAIN_BY_SIGN_CARD }
    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome { ask_observing(Observed::TheSign, subject, asked) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::checks::gain::Gain;
    use crate::gate::limits::Limits;
    use crate::gate::planted::{cases, Spot, Truth, World};
    use crate::gate::{Choosing, GameGrade, GameOf, GameScore, Grade, Measure, Score, Stream};

    type At = (u32, u32);

    fn passed(o: &Outcome) -> bool { matches!(o, Outcome::Passed { .. }) }

    /// ITS OWN TWO TESTS (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS), on the standard world: the swayed one is not passed; the good large one is passed.
    #[test]
    fn gain_by_sign_does_not_pass_the_swayed_one_and_passes_a_sound_one() {
        let w = World::standard(80);
        let (choosing, measure, limits) = (w.choosing(), w.measure(), Limits::default());
        let base = w.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let ask = |c: &dyn Candidate<Spot>| GainBySign.ask(c, &Asked { kept: &kept, choosing: &choosing, measure: &measure, limits: &limits, stream: Stream::default() });
        let cs = cases(&w);
        let swayed = cs.iter().find(|c| c.truth == Truth::SwayedByGame).expect("planted");
        assert!(!passed(&ask(swayed.candidate.as_ref())), "the swayed one is passed by the sign");
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted");
        assert!(passed(&ask(good.candidate.as_ref())), "the good large one is not passed by the sign");
    }

    /// A made-up measure that grades by degrees: with the subject every game's grade moves by `shift` of its sign pattern.
    struct Slight { helped_of_ten: u32, by: f64 }
    impl Measure<At> for Slight {
        fn key(&self) -> String { format!("slight {} {}", self.helped_of_ten, self.by) }
        fn score(&self, _kept: &[&dyn Candidate<At>], games: &[GameOf<At>], _seed: u64) -> Result<Score, String> {
            Ok(Score { by_game: games.iter().map(|g| GameScore { game: g.id.clone(), right: vec![true; g.positions.len()] }).collect() })
        }
        fn grade(&self, kept: &[&dyn Candidate<At>], games: &[GameOf<At>], _seed: u64) -> Result<Grade, String> {
            Ok(Grade { by_game: games.iter().map(|g| {
                // the game's number, read from its id; the first `helped_of_ten` of every ten games are helped by `by`, the rest hurt by `by`
                let n: u32 = g.id.trim_start_matches("g").parse().unwrap();
                let d = if kept.is_empty() { 0.0 } else if n % 10 < self.helped_of_ten { self.by } else { -self.by };
                GameGrade { game: g.id.clone(), grade: vec![0.5 + d; g.positions.len()] }
            }).collect() })
        }
    }
    struct Named;
    impl Candidate<At> for Named {
        fn name(&self) -> String { "the subject".into() }
        fn key(&self) -> String { "the subject".into() }
        fn rests_on(&self) -> Vec<String> { vec![] }
        fn read(&self, _p: &At) -> Result<crate::gate::Reading, String> { Ok(crate::gate::Reading::Absent) }
    }

    /// WHAT THE KIND IS FOR, and what it must still refuse: 100 games, a difference of grade of 0.01 a position. Seven games of ten helped: the sign passes at
    /// the first place where the mean cannot decide. Five of ten helped: neither passes.
    #[test]
    fn a_slight_gain_in_most_units_is_passed_by_the_sign_and_an_even_split_is_not() {
        let games: Vec<GameOf<At>> = (0..100u32).map(|g| GameOf { id: format!("g{g}"), twin: None, positions: (0..20u32).map(|p| (g, p)).collect() }).collect();
        let choosing = Choosing { name: "made up".into(), key: "made up".into(), games };
        let limits = Limits::default();
        let ask = |m: &Slight, sign: bool| {
            let asked = Asked { kept: &[], choosing: &choosing, measure: m, limits: &limits, stream: Stream::default() };
            if sign { GainBySign.ask(&Named, &asked) } else { Check::<At>::ask(&Gain, &Named, &asked) }
        };
        let most = Slight { helped_of_ten: 7, by: 0.01 };
        assert!(passed(&ask(&most, true)), "seven of ten helped is not passed by the sign: {:?}", ask(&most, true));
        assert!(!passed(&ask(&most, false)), "the mean decides a difference of 0.01: the kind would not be needed");
        let even = Slight { helped_of_ten: 5, by: 0.01 };
        assert!(!passed(&ask(&even, true)), "an even split is passed by the sign");
    }
}
