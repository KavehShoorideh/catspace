//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE CHECKS 3 and THE BUILD, the core; ledger row 118; piece: the sleep). THE CHECK
//! `not_a_repeat`: the candidate does not split the choosing set's positions as one kept candidate does.
//!
//! INTERFACE (written before the body). `NotARepeat` implements `Check<P>` for every `P`; `NOT_A_REPEAT_CARD` is its card. Called by `runner::judge` through a
//! profile, and alone when a kept key is asked a check it lacks (`Row::Asked`).
//!   takes    the subject, `asked.kept` and `asked.choosing`; it reads no measure, no stream and no limit, and never looks into a position. `kept` is taken as
//!            given: the caller leaves the subject out of it (`Measure` scores a subject as `kept` followed by the subject); a kept candidate with the subject's
//!            own key is a repeat like any other, and its evidence says `same_key`.
//!   returns  `Failed { reason: "same_partition_as_kept", rules_out: Nothing }` when some ONE kept candidate splits the positions as the subject does (the first
//!            such in the order of `kept`), with its name and key; `Passed` when none does, and when nothing is kept; `NotDecided` when the set has no
//!            position, when the subject cannot be read on a position (the check `runs` refuses that), and when a kept candidate cannot be read on some
//!            positions and splits all the others as the subject does (on the positions it errs on the two could still differ).
//! THE RULE, with no number. Two readings make the same partition of the positions when one map from the subject's values to the kept one's values, and one
//! map back, hold on every position (`Absent` is a value). So one rule catches a repeat (the same readings under another key), a renaming of the values (a
//! reformed form) and the complement of a two-valued kept thing. NO PUBLISHED GUARD checks a proposal against what is already kept (SYSTEM_SPEC 9, THE CHECKS
//! 3); this one is ours. A refusal rules out nothing: another form of the same idea that splits the positions otherwise is a new subject.
//! WHAT IT DOES NOT CATCH, said so that it is not assumed: a thing that is a function of two or more kept things together, and a thing that merges values of
//! one kept thing (a coarser partition) or splits them (a finer one). The check `gain` refuses those that add nothing.
use std::collections::HashMap;

use serde_json::json;

use crate::gate::{Asked, Candidate, Check, CheckCard, CheckState, Cost, Outcome, Reading, RulesOut};

/// the reason of a refusal: the subject splits the positions as one kept candidate does
pub const SAME_PARTITION_AS_KEPT: &str = "same_partition_as_kept";

/// THE CARD of the check `not_a_repeat`.
pub const NOT_A_REPEAT_CARD: CheckCard = CheckCard {
    name: "not_a_repeat",
    guards: "a candidate that splits the choosing set's positions exactly as ONE kept candidate does: a repeat, a renaming of its values, the complement of a two-valued one; NOT caught: a function of two or more kept things together, nor a merging or a splitting of one kept thing's values (the check gain refuses those that add nothing)",
    source: "ours (2026-12-14): no published guard checks a proposal against what is already kept (docs/IDEAS.md, \"What others have published on the gap of empty work\"; LeaPR's own listing holds one feature twice, arXiv 2510.14825)",
    reasons: &[SAME_PARTITION_AS_KEPT],
    cost: Cost::Cheap,
    state: CheckState::Gating,
    why_state: "gating in the first build by SYSTEM_SPEC 9, THE BUILD (the core of four): gain would refuse a repeat too, this check hands the proposer the reason that helps; not yet read on real candidates, which THE FRAMEWORK REVISED 1 asks of a new check before it gates",
    src: include_str!("not_a_repeat.rs"),
};

/// THE CHECK `not_a_repeat`. It holds nothing; every answer comes from the readings of the subject and of the kept candidates on the choosing set.
#[derive(Clone, Copy, Debug, Default)]
pub struct NotARepeat;

/// How the partition of one kept candidate stands to the subject's.
enum Same {
    /// it splits every position as the subject does
    Yes,
    /// some two positions are split by one and not by the other
    No,
    /// it cannot be read on this many positions, and splits all the others as the subject does
    Unsure(u64),
}

/// Whether `kept` splits `positions` as the readings `mine` (of the subject, on the same positions in the same order) do: a map from the subject's values to
/// the kept one's and a map back, consistent on every position the kept one can be read on.
fn same_partition<P>(mine: &[Reading], kept: &dyn Candidate<P>, positions: &[&P]) -> Same {
    let mut forth: HashMap<Reading, Reading> = HashMap::new();
    let mut back: HashMap<Reading, Reading> = HashMap::new();
    let mut unreadable = 0u64;
    for (m, p) in mine.iter().zip(positions) {
        let Ok(k) = kept.read(p) else {
            unreadable += 1;
            continue;
        };
        if *forth.entry(*m).or_insert(k) != k || *back.entry(k).or_insert(*m) != *m { return Same::No; }
    }
    if unreadable == 0 { Same::Yes } else { Same::Unsure(unreadable) }
}

impl<P> Check<P> for NotARepeat {
    fn card(&self) -> CheckCard { NOT_A_REPEAT_CARD }

    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome {
        let positions: Vec<&P> = asked.choosing.games.iter().flat_map(|g| g.positions.iter()).collect();
        if positions.is_empty() {
            return Outcome::NotDecided {
                why: format!("the choosing set `{}` has no position: there is no partition to compare", asked.choosing.name),
                evidence: json!({ "games": asked.choosing.games.len(), "positions": 0, "kept": asked.kept.len() }),
            };
        }
        if asked.kept.is_empty() {
            return Outcome::Passed { evidence: json!({ "positions": positions.len(), "kept": 0 }) };
        }
        let mut mine: Vec<Reading> = Vec::with_capacity(positions.len());
        let mut failed = 0u64;
        let mut first_error: Option<String> = None;
        for p in &positions {
            match subject.read(p) {
                Ok(r) => mine.push(r),
                Err(e) => {
                    failed += 1;
                    if first_error.is_none() { first_error = Some(e); }
                }
            }
        }
        if failed > 0 {
            return Outcome::NotDecided {
                why: format!("the candidate cannot be read on {failed} of {} positions (the check `runs` refuses that)", positions.len()),
                evidence: json!({ "positions": positions.len(), "failed": failed, "first_error": first_error, "kept": asked.kept.len() }),
            };
        }
        let mut cells: Vec<Reading> = mine.clone();
        cells.sort();
        cells.dedup();
        let mut unsure = Vec::new();
        for k in asked.kept {
            match same_partition(&mine, *k, &positions) {
                Same::Yes => {
                    return Outcome::Failed {
                        reason: SAME_PARTITION_AS_KEPT,
                        rules_out: RulesOut::Nothing,
                        evidence: json!({
                            "kept_name": k.name(),
                            "kept_key": k.key(),
                            "same_key": k.key() == subject.key(),
                            "positions": positions.len(),
                            "cells": cells.len(),
                            "kept": asked.kept.len(),
                        }),
                    };
                }
                Same::No => {}
                Same::Unsure(unreadable) => unsure.push(json!({ "kept_name": k.name(), "kept_key": k.key(), "unreadable": unreadable })),
            }
        }
        if !unsure.is_empty() {
            return Outcome::NotDecided {
                why: format!("{} kept candidate(s) cannot be read on some positions and split all the others as the candidate does", unsure.len()),
                evidence: json!({ "positions": positions.len(), "cells": cells.len(), "kept": asked.kept.len(), "unsure": unsure }),
            };
        }
        Outcome::Passed { evidence: json!({ "positions": positions.len(), "cells": cells.len(), "kept": asked.kept.len() }) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::limits::Limits;
    use crate::gate::planted::{cases, Case, Spot, Truth, World};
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

    /// The answer of `not_a_repeat` for `subject` on `choosing`, with `kept` kept.
    fn ask(world: &World, choosing: &Choosing<Spot>, kept: &[&dyn Candidate<Spot>], subject: &dyn Candidate<Spot>) -> Outcome {
        let measure = world.measure();
        let limits = Limits::default();
        NotARepeat.ask(subject, &Asked { kept, choosing, measure: &measure, stream: Stream::default(), limits: &limits })
    }

    /// Whether `o` refuses as a repeat of the kept candidate whose key is `of`.
    fn repeat_of(o: &Outcome, of: &str) -> bool {
        matches!(o, Outcome::Failed { reason: SAME_PARTITION_AS_KEPT, rules_out: RulesOut::Nothing, evidence } if evidence["kept_key"] == of)
    }

    fn find<'a>(cs: &'a [Case], name: &str) -> &'a dyn Candidate<Spot> {
        cs.iter().find(|c| c.candidate.name() == name).expect("the case is planted").candidate.as_ref()
    }

    /// ITS OWN TWO TESTS (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS): the repeat of the baseline's `base` fails with `same_partition_as_kept`, naming `base`;
    /// the good large case passes.
    #[test]
    fn not_a_repeat_fails_the_repeat_and_passes_a_sound_one() {
        let w = World::standard(SEEDS[0]);
        let choosing = w.choosing();
        let base = w.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let cs = cases(&w);
        let repeat = cs.iter().find(|c| matches!(c.truth, Truth::Repeat { .. })).expect("planted");
        let Truth::Repeat { of } = &repeat.truth else { unreachable!() };
        let o = ask(&w, &choosing, &kept, repeat.candidate.as_ref());
        assert!(repeat_of(&o, of), "{}", answer_word(&o));
        let Outcome::Failed { evidence, .. } = &o else { unreachable!() };
        assert_eq!(evidence["kept_name"], "baseline: base");
        assert_eq!(evidence["same_key"], false);
        let o = ask(&w, &choosing, &kept, find(&cs, "planted: good large"));
        assert!(matches!(o, Outcome::Passed { .. }), "{}", answer_word(&o));
        assert_eq!(<NotARepeat as Check<Spot>>::card(&NotARepeat).name, "not_a_repeat");
        assert!(NOT_A_REPEAT_CARD.src.contains("pub const NOT_A_REPEAT_CARD"), "the card's src is this file");
    }

    /// Every planted case, on two seeds, with the baseline kept: it fails `Repeat` and `Complement`, naming the baseline candidate each is made from; it passes
    /// the good ones, `Null`, `Shuffled`, and `Constant` and `NeverFires` (one cell, and every baseline candidate has more than one on the choosing set); it
    /// passes `Reformed` while its original is not kept and fails it, naming the original, once it is; `Breaks` is not decided (the check `runs`' to refuse).
    /// `Degenerate`, the game memoriser and the harmful one are printed and not asserted: their truth does not settle this check's answer.
    #[test]
    fn not_a_repeat_on_every_planted_case() {
        for seed in SEEDS {
            let w = World::standard(seed);
            let choosing = w.choosing();
            let base = w.baseline();
            let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
            for k in &kept {
                let mut r: Vec<Reading> = choosing.games.iter().flat_map(|g| g.positions.iter()).map(|s| k.read(s).expect("the baseline reads")).collect();
                r.sort();
                r.dedup();
                assert!(r.len() > 1, "{} has more than one cell on the choosing set", k.name());
            }
            let cs = cases(&w);
            for c in &cs {
                let o = ask(&w, &choosing, &kept, c.candidate.as_ref());
                let name = c.candidate.name();
                println!("OBS 80 check not_a_repeat (seed {seed}, baseline kept): {name}; truth {}; {}", truth_word(&c.truth), answer_word(&o));
                match &c.truth {
                    Truth::Repeat { of } | Truth::Complement { of } => assert!(repeat_of(&o, of), "{name}: {}", answer_word(&o)),
                    Truth::Good { .. } | Truth::Null | Truth::Shuffled { .. } | Truth::Constant | Truth::NeverFires | Truth::Reformed { .. } => {
                        assert!(matches!(o, Outcome::Passed { .. }), "{name}: {}", answer_word(&o))
                    }
                    Truth::Breaks => assert!(matches!(o, Outcome::NotDecided { .. }), "{name}: {}", answer_word(&o)),
                    Truth::Degenerate | Truth::GameMemoriser | Truth::Harmful | Truth::SwayedByGame => {}
                }
            }
            // the reformed good large once the good large is kept: a repeat of it
            let reformed = cs.iter().find(|c| matches!(c.truth, Truth::Reformed { .. })).expect("planted");
            let Truth::Reformed { of } = &reformed.truth else { unreachable!() };
            let original = cs.iter().find(|c| &c.candidate.key() == of).expect("the original of the reformed one is planted").candidate.as_ref();
            let mut with_original = kept.clone();
            with_original.push(original);
            let o = ask(&w, &choosing, &with_original, reformed.candidate.as_ref());
            println!(
                "OBS 80 check not_a_repeat (seed {seed}, baseline and {} kept): {}; truth {}; {}",
                original.name(),
                reformed.candidate.name(),
                truth_word(&reformed.truth),
                answer_word(&o)
            );
            assert!(repeat_of(&o, of), "{}", answer_word(&o));
        }
    }

    /// The edges: nothing kept passes; an empty choosing set is not decided; a kept candidate that cannot be read on some positions leaves a subject that
    /// matches it on all the others not decided, a subject that differs passes, and a kept candidate that matches outright still refuses.
    #[test]
    fn not_a_repeat_at_its_edges() {
        let w = World::standard(SEEDS[0]);
        let choosing = w.choosing();
        let base = w.baseline();
        let cs = cases(&w);
        let repeat = cs.iter().find(|c| matches!(c.truth, Truth::Repeat { .. })).expect("planted").candidate.as_ref();
        let breaks = cs.iter().find(|c| c.truth == Truth::Breaks).expect("planted").candidate.as_ref();
        let large = find(&cs, "planted: good large");
        assert!(matches!(ask(&w, &choosing, &[], repeat), Outcome::Passed { .. }), "nothing kept: passed");
        let empty = Choosing { name: "empty".to_string(), key: "empty".to_string(), games: vec![] };
        assert!(matches!(ask(&w, &empty, &[base[0].as_ref()], repeat), Outcome::NotDecided { .. }));
        // `breaks` reads `base` where it can be read, as `repeat` does
        let o = ask(&w, &choosing, &[breaks], repeat);
        println!("OBS 80 check not_a_repeat (kept: the breaking case): {}; {}", repeat.name(), answer_word(&o));
        assert!(matches!(o, Outcome::NotDecided { .. }), "{}", answer_word(&o));
        assert!(matches!(ask(&w, &choosing, &[breaks], large), Outcome::Passed { .. }));
        let o = ask(&w, &choosing, &[breaks, base[0].as_ref()], repeat);
        assert!(repeat_of(&o, &base[0].key()), "{}", answer_word(&o));
        // a kept candidate with the subject's own key is a repeat, and the evidence says so
        let o = ask(&w, &choosing, &[large], large);
        assert!(matches!(&o, Outcome::Failed { evidence, .. } if evidence["same_key"] == true), "{}", answer_word(&o));
    }
}
