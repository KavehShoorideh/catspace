//! PLAN 79.103: THE KINDS OF SEARCHER behind the one door (`shell::Searcher`; SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats"; ledger rows 107, 96). One file for each kind, each with a head comment that says why it is or is not the one used.
//!   `first_proof::FirstProofSearcher`   today's searcher kept under its name: a yes or no, the first proof returned. NOT the one used for a decision; the reference, and right for the end of the game.
//!   `by_bounds::BoundsSearcher`         the one used: every first step settled, with its bounds.
//! The kind is chosen in ONE place, `roots::decide_through_kind` (`roots::STANDARD_SEARCHER`).
pub mod by_bounds;
pub mod first_proof;
pub mod proof_number;
