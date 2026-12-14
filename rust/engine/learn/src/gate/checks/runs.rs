//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE CHECKS 1 and THE BUILD, the core; ledger row 118; piece: the sleep). THE CHECK `runs`: the
//! candidate gives a reading on every position of the choosing set.
//!
//! INTERFACE (written before the body). `Runs` implements `Check<P>` for every `P`; `RUNS_CARD` is its card. Called by `runner::judge` through a profile, and
//! alone when a kept key is asked a check it lacks (`Row::Asked`).
//!   takes    the subject and `asked.choosing`; it reads nothing else of `Asked` (no kept candidate, no measure, no stream, no limit) and never looks into a position.
//!   returns  `Passed` when `read` gives `Ok` on every position of every game of the choosing set;
//!            `Failed { reason: "cannot_be_read", rules_out: Nothing }` when it gives `Err` on any, with how many positions failed, where the first failed and its
//!            error text (a narrower or a wider form may read where this one errs, so nothing is ruled out);
//!            `NotDecided` when the choosing set has no position (nothing was asked of the candidate).
//! WHAT IT DOES NOT CHECK, said so that it is not assumed. "In time" (SYSTEM_SPEC 9, THE CHECKS 1): the gate reads no clock and no budget of seconds is named
//! yet. "Of the fact language's kinds" and "a finite number" (the guard of arXiv 2510.14825): the type `Reading` gives both, an absent reading or an integer.
use serde_json::json;

use crate::gate::{Asked, Candidate, Check, CheckCard, CheckState, Cost, Outcome, RulesOut};

/// the reason of a refusal: a reading errs on some position of the choosing set
pub const CANNOT_BE_READ: &str = "cannot_be_read";

/// THE CARD of the check `runs`.
pub const RUNS_CARD: CheckCard = CheckCard {
    name: "runs",
    guards: "a candidate that cannot be read on every position of the choosing set: its reading errs where it is asked, so it can be neither scored nor played",
    source: "the execution contract of arXiv 2510.14825 (LeaPR: it runs and gives a finite number) and arXiv 2607.28538 (ScaFE)",
    reasons: &[CANNOT_BE_READ],
    cost: Cost::Cheap,
    state: CheckState::Gating,
    why_state: "gating in the first build by SYSTEM_SPEC 9, THE BUILD (the core of four); not yet read on real candidates, which THE FRAMEWORK REVISED 1 asks of a new check before it gates",
    src: include_str!("runs.rs"),
};

/// THE CHECK `runs`. It holds nothing; every answer comes from the subject's readings on the choosing set.
#[derive(Clone, Copy, Debug, Default)]
pub struct Runs;

impl<P> Check<P> for Runs {
    fn card(&self) -> CheckCard { RUNS_CARD }

    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome {
        let mut positions: u64 = 0;
        let mut failed: u64 = 0;
        // the game, the index in it and the error text of the first position that could not be read
        let mut first: Option<(String, u64, String)> = None;
        for game in &asked.choosing.games {
            for (index, position) in game.positions.iter().enumerate() {
                positions += 1;
                if let Err(error) = subject.read(position) {
                    failed += 1;
                    if first.is_none() { first = Some((game.id.clone(), index as u64, error)); }
                }
            }
        }
        if positions == 0 {
            return Outcome::NotDecided {
                why: format!("the choosing set `{}` has no position: nothing was read", asked.choosing.name),
                evidence: json!({ "games": asked.choosing.games.len(), "positions": 0 }),
            };
        }
        match first {
            None => Outcome::Passed { evidence: json!({ "positions": positions }) },
            Some((game, index, error)) => Outcome::Failed {
                reason: CANNOT_BE_READ,
                rules_out: RulesOut::Nothing,
                evidence: json!({ "positions": positions, "failed": failed, "first_game": game, "first_index": index, "first_error": error }),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::limits::Limits;
    use crate::gate::planted::{cases, Spot, Truth, World};
    use crate::gate::{Choosing, Stream};

    /// the seeds of the standard planted world these tests run on
    const SEEDS: [u64; 2] = [80, 1];

    fn truth_word(t: &Truth) -> String { format!("{t:?}").split(' ').next().unwrap_or_default().to_string() }

    fn answer_word(o: &Outcome) -> String {
        match o {
            Outcome::Passed { evidence } => format!("passed {evidence}"),
            Outcome::Failed { reason, evidence, .. } => format!("failed {reason} {evidence}"),
            Outcome::NotDecided { why, evidence } => format!("not decided ({why}) {evidence}"),
        }
    }

    /// The answer of `runs` for `subject` on the choosing set `choosing` of `world`, with the world's baseline kept.
    fn ask(world: &World, choosing: &Choosing<Spot>, subject: &dyn Candidate<Spot>) -> Outcome {
        let base = world.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let measure = world.measure();
        let limits = Limits::default();
        Runs.ask(subject, &Asked { kept: &kept, choosing, measure: &measure, stream: Stream::default(), limits: &limits })
    }

    /// ITS OWN TWO TESTS (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS): the breaking case fails with `cannot_be_read`, the good large case passes.
    #[test]
    fn runs_fails_the_breaking_case_and_passes_a_sound_one() {
        let w = World::standard(SEEDS[0]);
        let choosing = w.choosing();
        let cs = cases(&w);
        let breaks = cs.iter().find(|c| c.truth == Truth::Breaks).expect("the breaking case is planted");
        match ask(&w, &choosing, breaks.candidate.as_ref()) {
            Outcome::Failed { reason, rules_out, evidence } => {
                assert_eq!(reason, CANNOT_BE_READ);
                assert_eq!(rules_out, RulesOut::Nothing);
                assert!(evidence["failed"].as_u64().unwrap() > 0 && evidence["failed"].as_u64() < evidence["positions"].as_u64(), "{evidence}");
                assert!(!evidence["first_error"].as_str().unwrap().is_empty(), "{evidence}");
            }
            other => panic!("the breaking case: {}", answer_word(&other)),
        }
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("the good large case is planted");
        assert!(matches!(ask(&w, &choosing, good.candidate.as_ref()), Outcome::Passed { .. }));
        assert_eq!(<Runs as Check<Spot>>::card(&Runs).name, "runs");
        assert!(RUNS_CARD.src.contains("pub const RUNS_CARD"), "the card's src is this file");
    }

    /// Every planted case: `runs` fails `Breaks` and passes every other case, on two seeds.
    #[test]
    fn runs_on_every_planted_case() {
        for seed in SEEDS {
            let w = World::standard(seed);
            let choosing = w.choosing();
            for c in cases(&w) {
                let o = ask(&w, &choosing, c.candidate.as_ref());
                println!("OBS 80 check runs (seed {seed}): {}; truth {}; {}", c.candidate.name(), truth_word(&c.truth), answer_word(&o));
                if c.truth == Truth::Breaks {
                    assert!(matches!(o, Outcome::Failed { reason: CANNOT_BE_READ, rules_out: RulesOut::Nothing, .. }), "{}", c.candidate.name());
                } else {
                    assert!(matches!(o, Outcome::Passed { .. }), "{}: {}", c.candidate.name(), answer_word(&o));
                }
            }
        }
    }

    /// A choosing set with no position: not decided, for a sound candidate and a breaking one alike.
    #[test]
    fn runs_on_an_empty_choosing_set_is_not_decided() {
        let w = World::standard(SEEDS[0]);
        let empty = Choosing { name: "empty".to_string(), key: "empty".to_string(), games: vec![] };
        for c in cases(&w) {
            let o = ask(&w, &empty, c.candidate.as_ref());
            assert!(matches!(o, Outcome::NotDecided { .. }), "{}: {}", c.candidate.name(), answer_word(&o));
        }
        println!("OBS 80 check runs (empty choosing set): every planted case not decided");
    }
}
