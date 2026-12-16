//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KIND `EvenShare` OF THE DOOR `Clock`: the simplest rule for time, what is left shared evenly
//! over the moves the game is taken to last still (`Limits::moves_to_go`, INVENTED). The share of this decision is `time.left / moves_to_go`; the risk of a slice is 0 while the decision's
//! positions with the slice stay inside the share, and 1 (the whole scale of the score) beyond it, so the controller's crossing of risks stops it at the share whatever the gap.
//! It does NOT price a slice by the state of the game (a learned clock does, later), and reads no clock of the wall: time is positions read.
use crate::doors::{Clock, Score, Time};
use crate::limits::Limits;
use cs_game::Game;

/// The share of what is left, even over the moves still to go.
pub struct EvenShare { pub moves_to_go: u32 }

impl EvenShare {
    pub fn new(l: &Limits) -> Self { EvenShare { moves_to_go: l.moves_to_go } }
    /// The positions this decision may read: what is left over the moves still to go (a limit of 0 moves is read as this move alone).
    pub fn share(&self, time: &Time) -> u64 { time.left / (self.moves_to_go.max(1) as u64) }
}

impl<G: Game> Clock<G> for EvenShare {
    fn name(&self) -> &'static str { "even_share" }
    fn risk(&self, _g: &G, _s: &G::State, time: &Time, slice: u64) -> Score {
        if time.spent.saturating_add(slice) <= self.share(time) { 0.0 } else { 1.0 }
    }
}
