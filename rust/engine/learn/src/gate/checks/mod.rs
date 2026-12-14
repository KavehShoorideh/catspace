//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS; ledger row 118). THE CHECKS, one a file. A check is added with its
//! card and its own two tests on the planted world: one planted case it must fail and one sound case it must pass.
pub mod gain;
pub mod not_a_repeat;
pub mod runs;
pub mod two_instances;

use crate::gate::CheckCard;

/// The card of every check there is, in the order of the table of `docs/GATES.md`. The one list the registry reads. Filled at assembly.
pub fn cards() -> Vec<CheckCard> { vec![] }
