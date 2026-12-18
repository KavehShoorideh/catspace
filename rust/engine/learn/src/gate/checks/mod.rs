//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS; ledger row 118). THE CHECKS, one a file. A check is added with its
//! card and its own two tests on the planted world: one planted case it must fail and one sound case it must pass.
pub mod gain;
pub mod gain_by_sign;
pub mod not_a_repeat;
pub mod runs;
pub mod two_instances;

use crate::gate::registry::ProfileCard;
use crate::gate::{Check, CheckCard, Profile};

/// The card of every check there is, in the order of the table of `docs/GATES.md`. The one list the registry reads.
pub fn cards() -> Vec<CheckCard> { vec![runs::RUNS_CARD, two_instances::TWO_INSTANCES_CARD, not_a_repeat::NOT_A_REPEAT_CARD, gain::GAIN_CARD, gain_by_sign::GAIN_BY_SIGN_CARD] }

/// A check by its name, for any position type. `None`: no check of that name is built. THE ONE PLACE a name becomes a check.
pub fn by_name<P: Clone + 'static>(name: &str) -> Option<Box<dyn Check<P>>> {
    match name {
        "runs" => Some(Box::new(runs::Runs)),
        "two_instances" => Some(Box::new(two_instances::TwoInstances)),
        "not_a_repeat" => Some(Box::new(not_a_repeat::NotARepeat)),
        "gain" => Some(Box::new(gain::Gain)),
        "gain_by_sign" => Some(Box::new(gain_by_sign::GainBySign)),
        _ => None,
    }
}

/// The typed profile of a profile's card: its checks in the order the card asks them. An error names every check the card asks that is not built.
pub fn profile_of<P: Clone + 'static>(card: &ProfileCard) -> Result<Profile<P>, String> {
    let mut checks: Vec<Box<dyn Check<P>>> = vec![];
    let mut missing: Vec<&str> = vec![];
    for name in card.checks {
        match by_name::<P>(name) { Some(c) => checks.push(c), None => missing.push(name) }
    }
    if !missing.is_empty() { return Err(format!("the profile {} asks checks that are not built: {}", card.name, missing.join(", "))); }
    Ok(Profile { name: card.name, checks, left_out: card.left_out.to_vec(), full: card.full })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::registry::PROFILES;

    #[test]
    fn every_card_has_its_check_and_every_profile_is_built_from_its_card() {
        for c in cards() {
            let check = by_name::<u8>(c.name).unwrap_or_else(|| panic!("no check is built for the card {}", c.name));
            assert_eq!(check.card().name, c.name);
            assert_eq!(check.card().hash(), c.hash());
        }
        for p in PROFILES {
            let typed = profile_of::<u8>(p).unwrap();
            let names: Vec<&str> = typed.checks.iter().map(|c| c.card().name).collect();
            assert_eq!(names, p.checks.to_vec());
            assert_eq!(typed.full, p.full);
        }
    }
}
