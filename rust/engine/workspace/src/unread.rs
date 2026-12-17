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
//! reading, and separation still ends the decision there. PLAN 88 stage S8: the same for the OPTIMISTIC bound: a column where the deciding side's own producer has
//! not finished reading is given, for us, the best that reading could still find, so that another move's low cannot separate from it through what was not read.
use cs_game::{Game, Role};

use crate::doors::{How, Score, Standing, Unread};

/// KIND, THE ONE USED: THE WORST STANDS, AND (plan 88 stage S8) THE BEST STANDS FOR US. `worst(g, s, side)`, handed in by the assembly (the crate names no unit of
/// any game), is the greatest worth that could be taken from `side` at the position, in the unit of the stakes of the items (the kind of the door `Stake` the
/// assembly uses). TWO HALVES:
/// (1) THE OTHER SIDE'S PRODUCER UNREAD. While a producer of another side has not finished reading under a move, the controller takes that move's column, AGAINST
/// us, to hold one item of that side, sure to come true (chance 1), whose stake is the greatest worth that side could take from the deciding side,
/// `worst(g, s, deciding)`, with the sign the stakes of another side's items carry (below 0 where the deciding side loses): `-worst`.
/// (2) OUR OWN PRODUCER UNREAD (plan 88 stage S8; before, OWED and None). While a producer of the deciding side has not finished reading under a move (its unread
/// items would be opportunities of ours), the controller takes that column, FOR us (the list behind the high), to hold one item of ours, sure to come true,
/// whose stake is the greatest worth the deciding side could take from another side: the greatest `worst(g, s, r)` over the other sides `r`, `+` that. So a move
/// whose own lines are not read yet keeps a high above its low, and the decision cannot separate before our own producer is read there or the clock stops it.
/// In both the goal is the one the producer's items carry (`Producer::unread`), so the estimate reads it in the same columns as those items; `How::NotAsked`.
/// `at_the_clock` (plan 88 stage S10): false in the kind used. What stands for the unread is there to say what is still worth reading (B*); when the clock stops
/// the decision before that reading is done, the move is chosen by what is KNOWN, the lows read without it. WHY NOT true (the kind kept, "the worst stands, also
/// at the clock"): with every column still unread each low is the same worst, so the move was chosen by the estimate alone, whatever was already known to be lost
/// under it (read 2026-12-16, one match of 200 games with lines of three moves: 14 of 46 stops of the printed game by the clock, score 0.040 against 0.292).
pub struct WorstUnread<'a, G: Game> { pub worst: Box<dyn Fn(&G, &G::State, Role) -> Score + 'a>, pub at_the_clock: bool }

/// KIND, KEPT AND NOT USED: NOTHING STANDS. An unread column holds nothing (the build before this door: the controller added nothing for what was not read). WHY NOT:
/// an unread column looked clean, its range had no width, and it was chosen (read 2026-12-16, one printed game: the most valuable unit moved where a step of the
/// other side cut it off; the column of that move had not been read; see the head of this file).
pub struct NothingUnread;

impl<G: Game> Unread<G> for WorstUnread<'_, G> {
    fn name(&self) -> &'static str { if self.at_the_clock { "the worst stands, also at the clock" } else { "the worst stands" } }
    fn at_the_clock(&self) -> bool { self.at_the_clock }
    fn stands(&self, g: &G, s: &G::State, deciding: Role, side: Role, goal: &str) -> Option<Standing> {
        if side == deciding {
            // (2) an unread opportunity of our own: the most we could take from another side, for us
            let best = (0..g.roles().len()).filter(|r| *r != deciding).map(|r| (self.worst)(g, s, r)).fold(0.0, f64::max);
            return Some(Standing { goal: goal.to_string(), ours: true, stake: Some(best), chance: 1.0, how: How::NotAsked, soon: 1 });
        }
        // (1) an unread threat of another side: the most it could take from us, against us
        Some(Standing { goal: goal.to_string(), ours: false, stake: Some(-(self.worst)(g, s, deciding)), chance: 1.0, how: How::NotAsked, soon: 1 })
    }
}

impl<G: Game> Unread<G> for NothingUnread {
    fn name(&self) -> &'static str { "nothing stands" }
    fn stands(&self, _g: &G, _s: &G::State, _deciding: Role, _side: Role, _goal: &str) -> Option<Standing> { None }
}
