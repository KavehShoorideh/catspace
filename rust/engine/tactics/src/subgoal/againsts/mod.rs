//! PLAN 79.105: THE KINDS OF THE DOOR `against` (`shell::Against`; SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round; what stands against a step is a door"; ledger rows 110, 108). One file for each kind, each with a head comment that says why it is or is not the one used.
//!   `end_and_exchange::EndAndExchange`   today's `theirs_after` kept under its name: the other side's end of our leader and the exchange it wins at once. The REFERENCE.
//!   `same_decision::SameDecision`        the one used: the decision itself, asked of the other side at the position after the step, its outcomes turned to the asker's seat.
//!   `negamax::NegamaxAgainst`            PLAN 79.111, a CANDIDATE: the other side read as alpha-beta in the negamax form with a table, deepening and quiescence (the assembly `with_negamax`).
//! The kind is chosen in ONE place, `assembly::Assembly::build`.
pub mod end_and_exchange;
pub mod negamax;
pub mod same_decision;
