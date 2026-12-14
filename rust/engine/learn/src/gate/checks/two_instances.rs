//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE CHECKS 2 and THE BUILD, the core; ledger row 118; piece: the sleep). THE CHECK
//! `two_instances`: the candidate says one thing on some positions and another on others, and neither side is found only within one counting unit.
//!
//! INTERFACE (written before the body). `TwoInstances` implements `Check<P>` for every `P`; `TWO_INSTANCES_CARD` is its card. Called by `runner::judge` through a
//! profile, and alone when a kept key is asked a check it lacks (`Row::Asked`).
//!   takes    the subject and `asked.choosing`; it reads nothing else of `Asked` and never looks into a position.
//!   returns  `Failed { reason: "one_value_everywhere", rules_out: Narrower }` when its readings take one value on the whole choosing set (`Absent` is a value);
//!            `Failed { reason: "differs_in_one_game_only", rules_out: Narrower }` when there is a value it reads everywhere but within one counting unit;
//!            `Passed` otherwise; `NotDecided` when the set has no position, when a position cannot be read (the check `runs` refuses that), and when the set
//!            has fewer than two counting units that hold a position (then no side can be found in more than one, whatever the candidate).
//!            A narrower form of a candidate refused here (one that says its value on fewer positions) is as empty, so a refusal rules out every narrower form.
//! THE RULE, with no number but the rule's own "one game only". THE GAME IS THE UNIT OF COUNTING (`GameOf`): a game and its twin, and a twin of a twin, are one
//! unit. For every value `a` the candidate reads, the units in which it reads something other than `a` must be more than one. That is the two obligations of
//! arXiv 2611.06962 (an instance where it holds and one where it fails) with the trivial witness banned: for a candidate of two values, each side is found in
//! more than one unit, so a thing true, or false, in one game only does not pass. For more values it refuses exactly the candidate that says one value
//! everywhere but within one unit; a value found in one unit only is no refusal while the candidate still varies outside that unit.
use std::collections::{BTreeMap, HashMap};

use serde_json::json;

use crate::gate::{Asked, Candidate, Check, CheckCard, CheckState, Cost, GameOf, Outcome, Reading, RulesOut};

/// the reason of a refusal: one value on the whole choosing set
pub const ONE_VALUE_EVERYWHERE: &str = "one_value_everywhere";
/// the reason of a refusal: one value everywhere but within one counting unit (a game with its twin)
pub const DIFFERS_IN_ONE_GAME_ONLY: &str = "differs_in_one_game_only";

/// THE CARD of the check `two_instances`.
pub const TWO_INSTANCES_CARD: CheckCard = CheckCard {
    name: "two_instances",
    guards: "the empty statement: a candidate that says one thing everywhere, or says something else only within one game (a game and its twin one unit), so that it holds or fails only on degenerate positions",
    source: "the two obligations of arXiv 2611.06962 (an instance where it holds and one where it fails), trivial witnesses banned; the game as the unit of counting (plan 78.14; SYSTEM_SPEC 9, REVISED (ii))",
    reasons: &[ONE_VALUE_EVERYWHERE, DIFFERS_IN_ONE_GAME_ONLY],
    cost: Cost::Cheap,
    state: CheckState::Gating,
    why_state: "gating in the first build by SYSTEM_SPEC 9, THE BUILD (the core of four); not yet read on real candidates, which THE FRAMEWORK REVISED 1 asks of a new check before it gates",
    src: include_str!("two_instances.rs"),
};

/// THE CHECK `two_instances`. It holds nothing; every answer comes from the subject's readings on the choosing set.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoInstances;

/// The root of `x` in a forest of parents, halving the path on the way.
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// THE COUNTING UNITS of some games: for each game, in the order given, the index of its unit (from 0, in the order units are first met). A game and the game
/// its `twin` names are one unit, and so is a twin of a twin, so that a twin named from one side only still joins.
fn units_of<P>(games: &[GameOf<P>]) -> Vec<usize> {
    let mut index: HashMap<&str, usize> = HashMap::new();
    for g in games {
        for id in std::iter::once(g.id.as_str()).chain(g.twin.as_deref()) {
            let next = index.len();
            index.entry(id).or_insert(next);
        }
    }
    let mut parent: Vec<usize> = (0..index.len()).collect();
    for g in games {
        if let Some(t) = &g.twin {
            let (a, b) = (root(&mut parent, index[g.id.as_str()]), root(&mut parent, index[t.as_str()]));
            if a != b { parent[a.max(b)] = a.min(b); }
        }
    }
    let mut compact: HashMap<usize, usize> = HashMap::new();
    games
        .iter()
        .map(|g| {
            let r = root(&mut parent, index[g.id.as_str()]);
            let next = compact.len();
            *compact.entry(r).or_insert(next)
        })
        .collect()
}

impl<P> Check<P> for TwoInstances {
    fn card(&self) -> CheckCard { TWO_INSTANCES_CARD }

    fn ask(&self, subject: &dyn Candidate<P>, asked: &Asked<P>) -> Outcome {
        let games = &asked.choosing.games;
        let unit = units_of(games);
        let n_units = unit.iter().max().map_or(0, |u| u + 1);
        // for each unit, how many of its positions read each value; and the same over the whole set
        let mut in_unit: Vec<BTreeMap<Reading, u64>> = vec![BTreeMap::new(); n_units];
        let mut overall: BTreeMap<Reading, u64> = BTreeMap::new();
        let (mut positions, mut failed) = (0u64, 0u64);
        let mut first_error: Option<String> = None;
        for (g, game) in games.iter().enumerate() {
            for position in &game.positions {
                positions += 1;
                match subject.read(position) {
                    Ok(r) => {
                        *in_unit[unit[g]].entry(r).or_default() += 1;
                        *overall.entry(r).or_default() += 1;
                    }
                    Err(e) => {
                        failed += 1;
                        if first_error.is_none() { first_error = Some(e); }
                    }
                }
            }
        }
        if positions == 0 {
            return Outcome::NotDecided {
                why: format!("the choosing set `{}` has no position: nothing was read", asked.choosing.name),
                evidence: json!({ "games": games.len(), "positions": 0 }),
            };
        }
        if failed > 0 {
            return Outcome::NotDecided {
                why: format!("the candidate cannot be read on {failed} of {positions} positions (the check `runs` refuses that)"),
                evidence: json!({ "positions": positions, "failed": failed, "first_error": first_error }),
            };
        }
        // the units that hold a position
        let held: Vec<usize> = (0..n_units).filter(|u| !in_unit[*u].is_empty()).collect();
        if overall.len() == 1 {
            return Outcome::Failed {
                reason: ONE_VALUE_EVERYWHERE,
                rules_out: RulesOut::Narrower,
                evidence: json!({ "positions": positions, "units": held.len(), "values": 1 }),
            };
        }
        if held.len() < 2 {
            return Outcome::NotDecided {
                why: format!("the choosing set `{}` has {} counting unit holding a position: no side can be found in more than one", asked.choosing.name, held.len()),
                evidence: json!({ "positions": positions, "units": held.len(), "values": overall.len() }),
            };
        }
        // for each value a, the units that read a and nothing else; the units that read something other than a are the rest
        let mut only: BTreeMap<Reading, u64> = BTreeMap::new();
        for &u in &held {
            if in_unit[u].len() == 1 {
                let (&r, _) = in_unit[u].iter().next().expect("a held unit reads a value");
                *only.entry(r).or_default() += 1;
            }
        }
        // the value read alone by the most units (the first in the order of readings on a tie), and how many units read something other than it
        let (everywhere, alone) = only.iter().fold((None, 0u64), |best, (r, n)| if *n > best.1 { (Some(*r), *n) } else { best });
        let otherwise = held.len() as u64 - alone;
        // THE RULE: more than one unit reads something other than any one value (the 1 is the rule's own "one game only", not a limit)
        if otherwise > 1 {
            return Outcome::Passed {
                evidence: json!({ "positions": positions, "units": held.len(), "values": overall.len(), "fewest_units_otherwise": otherwise }),
            };
        }
        let everywhere = everywhere.expect("with two values and two units, a refusal has a value read alone by every other unit");
        let odd = *held.iter().find(|u| in_unit[**u].keys().any(|r| *r != everywhere)).expect("two values: some unit reads another");
        let odd_games: Vec<&str> = games.iter().zip(&unit).filter(|(_, u)| **u == odd).map(|(g, _)| g.id.as_str()).collect();
        let positions_otherwise: u64 = in_unit[odd].iter().filter(|(r, _)| **r != everywhere).map(|(_, n)| *n).sum();
        Outcome::Failed {
            reason: DIFFERS_IN_ONE_GAME_ONLY,
            rules_out: RulesOut::Narrower,
            evidence: json!({
                "positions": positions,
                "units": held.len(),
                "values": overall.len(),
                "units_otherwise": otherwise,
                "positions_otherwise": positions_otherwise,
                "games_otherwise": odd_games,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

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

    /// The answer of `two_instances` for `subject` on `choosing`, with the world's baseline kept.
    fn ask(world: &World, choosing: &Choosing<Spot>, subject: &dyn Candidate<Spot>) -> Outcome {
        let base = world.baseline();
        let kept: Vec<&dyn Candidate<Spot>> = base.iter().map(|c| c.as_ref()).collect();
        let measure = world.measure();
        let limits = Limits::default();
        TwoInstances.ask(subject, &Asked { kept: &kept, choosing, measure: &measure, stream: Stream::default(), limits: &limits })
    }

    fn failed_with(o: &Outcome, why: &str) -> bool { matches!(o, Outcome::Failed { reason, rules_out: RulesOut::Narrower, .. } if *reason == why) }

    /// A test candidate: 1 on the listed spots, 0 elsewhere.
    struct OnSpots { ids: HashSet<u64> }

    impl Candidate<Spot> for OnSpots {
        fn name(&self) -> String { format!("test: 1 on {} spots", self.ids.len()) }
        fn key(&self) -> String { self.name() }
        fn rests_on(&self) -> Vec<String> { vec![] }
        fn read(&self, position: &Spot) -> Result<Reading, String> { Ok(Reading::Value(i64::from(self.ids.contains(&position.id)))) }
    }

    /// ITS OWN TWO TESTS (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS): the degenerate case fails with `differs_in_one_game_only` (and the constant with
    /// `one_value_everywhere`), the good large case passes.
    #[test]
    fn two_instances_fails_the_degenerate_case_and_passes_a_sound_one() {
        let w = World::standard(SEEDS[0]);
        let choosing = w.choosing();
        let cs = cases(&w);
        let degenerate = cs.iter().find(|c| c.truth == Truth::Degenerate).expect("planted");
        let o = ask(&w, &choosing, degenerate.candidate.as_ref());
        assert!(failed_with(&o, DIFFERS_IN_ONE_GAME_ONLY), "{}", answer_word(&o));
        let Outcome::Failed { evidence, .. } = &o else { unreachable!() };
        assert_eq!(evidence["games_otherwise"][0], choosing.games[0].id.as_str(), "the odd unit is the first choosing game's");
        let constant = cs.iter().find(|c| c.truth == Truth::Constant).expect("planted");
        let o = ask(&w, &choosing, constant.candidate.as_ref());
        assert!(failed_with(&o, ONE_VALUE_EVERYWHERE), "{}", answer_word(&o));
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted");
        let o = ask(&w, &choosing, good.candidate.as_ref());
        assert!(matches!(o, Outcome::Passed { .. }), "{}", answer_word(&o));
        assert_eq!(<TwoInstances as Check<Spot>>::card(&TwoInstances).name, "two_instances");
        assert!(TWO_INSTANCES_CARD.src.contains("pub const TWO_INSTANCES_CARD"), "the card's src is this file");
    }

    /// Every planted case, on two seeds: it fails `Constant` and `NeverFires` (one value) and `Degenerate` (one game); it passes the good ones, `Reformed`,
    /// `Repeat`, `Complement`, `Shuffled` and `Null`; `Breaks` is not decided (its positions that cannot be read are the check `runs`' to refuse). The game
    /// memoriser and the harmful one are printed and not asserted: their truth does not settle this check's answer.
    #[test]
    fn two_instances_on_every_planted_case() {
        for seed in SEEDS {
            let w = World::standard(seed);
            let choosing = w.choosing();
            for c in cases(&w) {
                let o = ask(&w, &choosing, c.candidate.as_ref());
                println!("OBS 80 check two_instances (seed {seed}): {}; truth {}; {}", c.candidate.name(), truth_word(&c.truth), answer_word(&o));
                let name = c.candidate.name();
                match &c.truth {
                    Truth::Constant | Truth::NeverFires => assert!(failed_with(&o, ONE_VALUE_EVERYWHERE), "{name}"),
                    Truth::Degenerate => assert!(failed_with(&o, DIFFERS_IN_ONE_GAME_ONLY), "{name}"),
                    Truth::Good { .. } | Truth::Reformed { .. } | Truth::Repeat { .. } | Truth::Complement { .. } | Truth::Shuffled { .. } | Truth::Null => {
                        assert!(matches!(o, Outcome::Passed { .. }), "{name}: {}", answer_word(&o))
                    }
                    Truth::Breaks => assert!(matches!(o, Outcome::NotDecided { .. }), "{name}"),
                    Truth::GameMemoriser | Truth::Harmful | Truth::SwayedByGame => {}
                }
            }
        }
    }

    /// A game and its twin are one unit: a candidate that reads 1 on every spot of one game and of its twin, and 0 elsewhere, differs in one game only; the
    /// same on two games that are not twins passes.
    #[test]
    fn a_game_and_its_twin_are_one_unit() {
        for seed in SEEDS {
            let w = World::standard(seed);
            let choosing = w.choosing();
            let g = choosing.games.iter().find(|g| g.twin.is_some()).expect("a choosing game with a twin");
            let t = choosing.games.iter().find(|x| Some(&x.id) == g.twin.as_ref()).expect("the twin is in the choosing set");
            let pair = OnSpots { ids: g.positions.iter().chain(&t.positions).map(|s| s.id).collect() };
            let o = ask(&w, &choosing, &pair);
            println!("OBS 80 check two_instances (seed {seed}): 1 on {} and its twin {}; {}", g.id, t.id, answer_word(&o));
            assert!(failed_with(&o, DIFFERS_IN_ONE_GAME_ONLY), "{}", answer_word(&o));
            let other = choosing.games.iter().find(|x| x.id != g.id && x.id != t.id).expect("a game of another unit");
            let two = OnSpots { ids: g.positions.iter().chain(&other.positions).map(|s| s.id).collect() };
            let o = ask(&w, &choosing, &two);
            println!("OBS 80 check two_instances (seed {seed}): 1 on {} and {} (two units); {}", g.id, other.id, answer_word(&o));
            assert!(matches!(o, Outcome::Passed { .. }), "{}", answer_word(&o));
        }
    }

    /// A choosing set of no position, and one of one unit: not decided, but a constant is still one value everywhere.
    #[test]
    fn too_small_a_choosing_set_is_not_decided() {
        let w = World::standard(SEEDS[0]);
        let full = w.choosing();
        let cs = cases(&w);
        let good = cs.iter().find(|c| c.candidate.name() == "planted: good large").expect("planted");
        let constant = cs.iter().find(|c| c.truth == Truth::Constant).expect("planted");
        let empty = Choosing { name: "empty".to_string(), key: "empty".to_string(), games: vec![] };
        assert!(matches!(ask(&w, &empty, good.candidate.as_ref()), Outcome::NotDecided { .. }));
        assert!(matches!(ask(&w, &empty, constant.candidate.as_ref()), Outcome::NotDecided { .. }));
        let first = &full.games[0];
        let unit: Vec<GameOf<Spot>> = full.games.iter().filter(|g| g.id == first.id || Some(&g.id) == first.twin.as_ref()).cloned().collect();
        let one = Choosing { name: "one unit".to_string(), key: "one unit".to_string(), games: unit };
        let o = ask(&w, &one, good.candidate.as_ref());
        println!("OBS 80 check two_instances (one unit of {} games): good large; {}", one.games.len(), answer_word(&o));
        assert!(matches!(o, Outcome::NotDecided { .. }), "{}", answer_word(&o));
        assert!(failed_with(&ask(&w, &one, constant.candidate.as_ref()), ONE_VALUE_EVERYWHERE));
    }
}
