//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 141 to 145). THE ONE LIMITS FILE OF THIS CRATE. Every number that bounds work here is a named field with one line saying what it
//! bounds. EVERY DEFAULT BELOW IS INVENTED (branch `exp/workspace-controller`, an experiment): none is derived, none is tuned; each is a debt against the rule of principled limits (2026-10-10).

/// The limits of one decision of the controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// the positions one step of a producer may read before it hands the turn back to the controller
    pub producer_step: u64,
    /// the positions one asking of the calculator may read before it answers "not yet known" (it is asked again with more when the controller comes back to the cell)
    pub ask_step: u64,
    /// the factor by which the allowance of a cell grows each time the controller comes back to it
    pub ask_grow: u64,
    /// the own moves a line of an item may hold
    pub line_moves: u32,
    /// the moves the game is taken to last still, by which the simple rule for time shares what is left (the kind `EvenShare` of the door `Clock`)
    pub moves_to_go: u32,
    /// the items the table may hold in one decision
    pub items: usize,
    /// THE SLICE FITS THE SHARE (plan 88 stage S18; ledger row 165), a kind, not a number. True, the kind used: where a slice of `producer_step` is too dear
    /// for the clock, the controller asks for half of it, and half again, down to one position, and stops the decision only where one position is too dear.
    /// False, the kind kept: a slice too dear stops the decision at once. WHY NOT: with a share of positions below one slice nothing was read at all and the
    /// move was chosen blind (read 2026-12-17, 200 games against an outside program held to a strength, a share of 1000 positions a decision: 0 positions read,
    /// 197 games lost; a share of 3000: one slice read, the clock stopping 93 decisions in 100).
    pub slice_fits: bool,
}

impl Default for Limits {
    fn default() -> Self { Limits { producer_step: 2_000, ask_step: 500, ask_grow: 4, line_moves: 2, moves_to_go: 30, items: 64, slice_fits: true } }
}
