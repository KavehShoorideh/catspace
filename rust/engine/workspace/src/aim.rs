//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KIND `ToWin` OF THE DOOR `Aim` (ledger row 114): the worth of a spread for a side that
//! plays to win: a win is worth 1, a draw one half, a loss 0, so the worth is `win + draw / 2`, the expected score of the outcome. No published method beyond the expected score.
//! It does NOT weigh a draw by the standing of the game or the match (another kind of aim would).
use crate::doors::{Aim, Score, Wdl};

/// Play to win: worth = win + draw / 2.
pub struct ToWin;

impl Aim for ToWin {
    fn name(&self) -> &'static str { "to_win" }
    fn worth(&self, spread: &Wdl) -> Score { spread.win + spread.draw / 2.0 }
}
