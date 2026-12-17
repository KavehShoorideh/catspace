//! PLAN 88, THE REPAIR OF THE UNREAD COLUMN (SYSTEM_SPEC 11, the blocks on the working space; Kaveh 2026-12-16: a change of how a piece does its job is a kind behind a
//! door). THE KINDS OF THE DOOR `Unread`: what the controller takes a move's column to hold while a producer has not finished reading under that move. Game-free: a
//! kind reads the `Game` trait and what the assembly hands it; no object of any game is named here.
//!
//! THE DEFECT THEY ANSWER (read 2026-12-16, one printed game): the controller stepped each producer once, then stopped by separation as soon as the held move's low
//! was not below any other move's high. The producer of the other side's threats after each of our moves had read under a few moves only; a column it had not read
//! held no item, so it looked clean, its range had no width, and it was chosen. The deciding side's most valuable unit went to a place where a step of one of the
//! other side's least units cut it off: one step of 2000 positions, 37 items under other moves, none under the move played, stopped by separation at 8720
//! positions.
//!
//! PUBLISHED METHODS. B* (H. Berliner, "The B* tree search algorithm: a best-first proof procedure", Artificial Intelligence 12 (1979)): a node not yet expanded
//! carries an OPTIMISTIC and a PESSIMISTIC bound, and the search stops only when the pessimistic bound of the best is not below the optimistic bound of every other;
//! an unread column taken as holding nothing gives it a pessimistic bound it has not earned. The kind used gives an unread column the pessimistic bound of what the
//! reading could still find, so that the stop by separation cannot be reached through what was not read; the controller then reads under the held move (B*'s
//! "prove the best") or under the contender of the greatest high ("disprove the rest"). Russell and Wefald ("Do the Right Thing", 1991, the value of a
//! computation): a reading is worth doing where its answer could change the move held; a column whose worst case is still above every other move's best needs no
//! reading, and separation still ends the decision there.
use cs_game::{Game, Role};

use crate::doors::{How, Score, Standing, Unread};

/// KIND, THE ONE USED: THE WORST STANDS. While a producer of the OTHER side has not finished reading under a move, the controller takes that move's column, against
/// us, to hold one item of that side, sure to come true (chance 1), whose stake is the greatest worth the other side could take from the deciding side at the
/// position: `worst(g, s, deciding)`, handed in by the assembly (the crate names no unit of any game), in the unit of the stakes of the items (the kind of the door
/// `Stake` the assembly uses); the stake carries the sign the stakes of the other side's items carry (below 0 where the deciding side loses), so it is
/// `-worst`. The goal is the one the producer's items carry (`Producer::unread`), so the estimate reads it in the same columns as those items. `How::NotAsked`.
/// For a producer of the deciding side (its unread items would be opportunities of ours) it gives None: the unread opportunities of our own are OWED (what an
/// unread opportunity holds taken against us is nothing, and taken for us is not built).
pub struct WorstUnread<'a, G: Game> { pub worst: Box<dyn Fn(&G, &G::State, Role) -> Score + 'a> }

/// KIND, KEPT AND NOT USED: NOTHING STANDS. An unread column holds nothing (the build before this door: the controller added nothing for what was not read). WHY NOT:
/// an unread column looked clean, its range had no width, and it was chosen (read 2026-12-16, one printed game: the most valuable unit moved where a step of the
/// other side cut it off; the column of that move had not been read; see the head of this file).
pub struct NothingUnread;

impl<G: Game> Unread<G> for WorstUnread<'_, G> {
    fn name(&self) -> &'static str { "the worst stands" }
    fn stands(&self, g: &G, s: &G::State, deciding: Role, side: Role, goal: &str) -> Option<Standing> {
        // an unread opportunity of our own is OWED (see the kind's comment)
        if side == deciding { return None; }
        Some(Standing { goal: goal.to_string(), ours: false, stake: Some(-(self.worst)(g, s, deciding)), chance: 1.0, how: How::NotAsked })
    }
}

impl<G: Game> Unread<G> for NothingUnread {
    fn name(&self) -> &'static str { "nothing stands" }
    fn stands(&self, _g: &G, _s: &G::State, _deciding: Role, _side: Role, _goal: &str) -> Option<Standing> { None }
}
