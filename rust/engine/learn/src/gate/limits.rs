//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", LIMITS; SYSTEM_SPEC 11, every numbered limit a named variable in one file of its crate; ledger rows
//! 87, 118). THE ONE LIMITS FILE OF THE GATE. Every number of the gate is a named field HERE with one line saying what it bounds; none is written bare in a body. A
//! limit stays a debt against the rule of principled limits: this file makes each visible, it does not justify any.

/// The limits of one judging. A builder adds the fields of its piece under its own heading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// the seed handed to the measure
    pub seed: u64,
}

impl Default for Limits {
    fn default() -> Self { Limits { seed: 0 } }
}
