//! THE ORDER OF THE READING, AND OUR OWN UNCERTAINTY (SYSTEM_SPEC 11 "The order of the reading is the expected change of the game's score: the stake times the weight, with no division by the moves; what an outcome is worth is said by the game layer"; ledger rows 105, 104, 101). Layer 4, the tactical reasoner. Written 2026-12-06 on Kaveh's word: "put in the shell for the piece that needs to come with enough comments for it to be picked up ... create an abstraction and then let it be filled in later", then "create a dumb implementation of it now, one that's not optimized, and then we create an optimized one later".
//!
//! THIS FILE IS THE ONE SMALL EXPOSED FILE OF THE TACTICAL LAYER FOR THE ORDER. Whoever picks it up reads this head first.
//!
//! WHAT IS DECIDED (Kaveh 2026-12-06, row 105):
//!   the order of an item of the reading = STAKE x WEIGHT x CERTAINTY, the greater first; between equals, the fewer moves first.
//!   STAKE      the change of the game's score the item's goal would bring: the outcomes (win, draw, loss) it leaves less the outcomes now, made one number by what each outcome is worth. What an outcome is worth is to be SAID BY THE GAME LAYER (layer 2) and exposed there; until that door exists `Outcomes::score` of layer 3 (win plus half the draw) is read: DEBT, `SCORE_DEBT`.
//!   WEIGHT     the weight of the item's line (row 104): the product along it of one over the count of replies at each move of the defending side; plan 79.99 makes it (`Open::weight`). 1 for a goal with no line yet.
//!   CERTAINTY  our own uncertainty (this file's door, below): the chance that what we estimate at the end of the line still holds when the position there is read further. Measured from the engine's own rows, never assumed. 1 where the end is said by the rules of the game (nothing is estimated there).
//!   NO DIVISION BY THE MOVES. The count of moves is read in two places only: the tie-break between items of equal order (a proven end now before a proven end later: else nothing prefers ending the game), and the race of row 93 (a goal of theirs had before ours is a threat to be met). Neither is in this file's product.
//!
//! WHAT IS HERE NOW:
//!   `trait Certainty { name, debt, holds(&EndOfLine) -> f64 }`     THE DOOR. Takes what is known of the end of a line, gives a chance in [0, 1]. Called by: `expected` below and by nothing else. To be called (the plan after 79.99) from the ONE place a key is made (`subgoal/mod.rs` `GainChanceOverMoves::key` for the items, `roots.rs` `Cx::proposal` for the goals not yet read), through `expected`.
//!   `EndOfLine { own_moves, by_rules, worth }`                      what the door is asked about: the own moves from the position the decision is made at to the end of the line; whether the end is the rules' own (then certainty is 1); the name of the `Worth` that made the estimate (a table is counted for ONE worth and must not be read for another).
//!   `NotCounted`                                                    the stand-in: certainty 1 everywhere, with its debt. THE DEFAULT until a counted table is given: no discount stands in place of a measured one (row 105 (h)).
//!   `ByMeanShift`                                                   THE DUMB IMPLEMENTATION (Kaveh's word): for each count of own moves, one less the mean distance the score moved between the estimate and the reading made further. Counted from rows in memory by `from_rows`; no file, no smoothing, no holding out. Not optimized and not wired.
//!   `expected(stake, weight, certainty) -> f64`                     the product. The one place it is written.
//!
//! WHAT IS TO COME, in this order (each a plan; do not do them out of order):
//!   (1) THE ROWS. The gatherer of the shell (`subgoal/shell.rs` `Label::Simulation { moved: Some((before, after)), single_moves, .. }`, plan 79.93 (4b)) already writes, for a proposal the searcher answered, the outcomes the worth gave before the reading and the outcomes after it. A measure script (sleep side, not the decision path) runs the decisions of a set of positions with gathering on and writes the rows to a file. The own moves of a row: its `single_moves` halved and rounded up (the one scale counts both sides' moves): CONFIRM against `roots::single_moves` before relying on it.
//!   (2) THE TABLE. `ByMeanShift::from_rows` over those rows, written as a small record beside the fitted worth (the same kind of file `ByUnits::from_record` reads), with the name of the worth and the count of rows behind each cell. HELD OUT BY POSITION: the positions the table is counted from are not the positions it is judged on.
//!   (3) THE CALIBRATION, printed before anything reads it: for each count of own moves, the certainty the table says against the share of held-out rows whose estimate held. Only if it holds is it wired.
//!   (4) THE WIRING: the key of an item and of a goal not yet read is `expected(stake, weight, certainty)`; `Key::cmp` no longer divides by the moves and reads them as the tie-break only; every item carries the stake of its goal (on main an item has gain one). The scan (`scripts/check_analysis_one_design.py`) then holds that the product is written here and nowhere else.
//!   (5) THE OPTIMIZED ONE, later: certainty by more than the count of own moves (the facts at the end of the line, the kind of the goal), learned from the same rows. It is another implementation of the same door; nothing else changes.
//!
//! WHAT THIS IS NOT: not the value (AGENTS.md rule 7: it orders the reading and never enters the value); not the weight (the weight is the branching of the other side, the certainty is our own error); not a depth limit (nothing is refused by it, a light item waits).

use crate::subgoal::shell::{KindCard, KindStanding, Outcomes};

/// DEBT of the stake's one number: the worth of an outcome is read from layer 3's `Outcomes::score` (win plus half the draw) until the game layer says it (row 105 (b)).
pub const SCORE_DEBT: &str = "the worth of an outcome is layer 3's score (win plus half the draw); to be said by the game layer and exposed there, ledger row 105";
/// DEBT of the stand-in certainty.
pub const NOT_COUNTED_DEBT: &str = "our own uncertainty is not counted yet: certainty one everywhere; to be counted from the gathered rows of how far the outcomes moved when read further, ledger rows 105 and 101";
/// DEBT of the dumb implementation.
pub const BY_MEAN_SHIFT_DEBT: &str = "certainty by the count of own moves only, the mean shift of the score, no smoothing and no holding out; to be replaced by a certainty learned from the facts at the end of the line, ledger row 105";

/// PLAN 79.104: the card of the stand-in (door `certainty`): USED. No decision reads the door yet (`Certainty::holds` is called by no key), so its answer of one changes nothing.
pub const NOT_COUNTED_CARD: KindCard = KindCard { door: "certainty", name: "not_counted", why: "our own uncertainty is not counted: certainty one everywhere; DEBT: to be counted from the gathered rows of how far the outcomes moved when read further (ledger rows 105, 101)", standing: KindStanding::Used, reason: "", evidence: "" };
/// PLAN 79.104: the card of the dumb implementation (door `certainty`): CANDIDATE.
pub const BY_MEAN_SHIFT_CARD: KindCard = KindCard { door: "certainty", name: "by_mean_shift", why: "certainty by the count of own moves only: one less the mean distance the score moved between the estimate before a reading and the outcomes after it; DEBT: no smoothing and no holding out", standing: KindStanding::Candidate, reason: "not yet compared: its table is to be counted from the gathered rows and its calibration printed before anything reads it, and no decision reads the door yet; its unit tests stand", evidence: "" };

/// What the door is asked about: the end of one line of the reading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndOfLine {
    /// the own moves from the position the decision is made at to the end of the line (0: the position itself)
    pub own_moves: u32,
    /// the end is said by the rules of the game (the game is over there): nothing is estimated, certainty is one
    pub by_rules: bool,
    /// the name of the `Worth` that made the estimate at the end (`Worth::name`): a table counted for one worth is not read for another
    pub worth: &'static str,
}

/// THE DOOR OF OUR OWN UNCERTAINTY: the chance, in [0, 1], that what is estimated at the end of a line still holds when the position there is read further. `debt`: what a stand-in stands for (None: no debt). An implementation gives 1 where `by_rules`, and 1 where it has no count for what it is asked (it says nothing rather than guess).
pub trait Certainty {
    fn name(&self) -> &'static str;
    /// PLAN 79.104: what this kind says of itself (door `certainty`).
    fn card(&self) -> KindCard;
    fn debt(&self) -> Option<&'static str>;
    fn holds(&self, end: &EndOfLine) -> f64;
}

/// THE STAND-IN, the default: nothing is counted, certainty one everywhere.
pub struct NotCounted;

impl Certainty for NotCounted {
    fn name(&self) -> &'static str { "not_counted" }
    fn card(&self) -> KindCard { NOT_COUNTED_CARD }
    fn debt(&self) -> Option<&'static str> { Some(NOT_COUNTED_DEBT) }
    fn holds(&self, _end: &EndOfLine) -> f64 { 1.0 }
}

/// One cell of the dumb table: the rows seen for a count of own moves and the sum of the distances their score moved.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cell { pub rows: u64, pub shift: f64 }

/// THE DUMB IMPLEMENTATION (DEBT: `BY_MEAN_SHIFT_DEBT`): for each count of own moves, certainty = one less the mean distance the score moved between the estimate before the reading and the outcomes after it. A score lies in [0, 1], so the distance does and the certainty does. No threshold says what "held" means: the distance itself is the measure. A count of own moves with no row gives 1 (nothing is known, nothing is guessed).
pub struct ByMeanShift { worth: &'static str, cells: Vec<Cell> }

impl ByMeanShift {
    /// Counted from rows: (the own moves of the line, the outcomes estimated before the reading, the outcomes after it). `worth`: the name of the worth the estimates came from.
    pub fn from_rows(worth: &'static str, rows: impl IntoIterator<Item = (u32, Outcomes, Outcomes)>) -> ByMeanShift {
        let mut cells: Vec<Cell> = vec![];
        for (own_moves, before, after) in rows {
            let i = own_moves as usize;
            if cells.len() <= i { cells.resize(i + 1, Cell::default()); }
            cells[i].rows += 1;
            cells[i].shift += (before.score() - after.score()).abs();
        }
        ByMeanShift { worth, cells }
    }
    /// The cells, by the count of own moves (for the print of the calibration and for writing the table).
    pub fn cells(&self) -> &[Cell] { &self.cells }
}

impl Certainty for ByMeanShift {
    fn name(&self) -> &'static str { "by_mean_shift" }
    fn card(&self) -> KindCard { BY_MEAN_SHIFT_CARD }
    fn debt(&self) -> Option<&'static str> { Some(BY_MEAN_SHIFT_DEBT) }
    fn holds(&self, end: &EndOfLine) -> f64 {
        if end.by_rules || end.worth != self.worth { return 1.0; }
        match self.cells.get(end.own_moves as usize) { Some(c) if c.rows > 0 => (1.0 - c.shift / c.rows as f64).clamp(0.0, 1.0), _ => 1.0 }
    }
}

/// THE ORDER OF AN ITEM: the stake times the weight of its line times our certainty of its end. The one place the product is written. Not divided by the moves (row 105 (d)).
pub fn expected(stake: f64, weight: f64, certainty: f64) -> f64 { stake * weight * certainty }

#[cfg(test)]
mod tests {
    use super::*;

    fn o(win: f64, draw: f64) -> Outcomes { Outcomes { win, draw, loss: 1.0 - win - draw } }
    fn end(own_moves: u32, by_rules: bool) -> EndOfLine { EndOfLine { own_moves, by_rules, worth: "w" } }

    #[test]
    fn the_stand_in_says_one_everywhere_and_names_its_debt() {
        assert_eq!(NotCounted.holds(&end(5, false)), 1.0);
        assert!(NotCounted.debt().is_some());
    }

    #[test]
    fn the_dumb_table_is_one_less_the_mean_shift_of_the_score_by_own_moves() {
        // one own move: the score moved by 0.1 and by 0.3 (mean 0.2); two own moves: by 0.5
        let t = ByMeanShift::from_rows("w", vec![(1, o(0.5, 0.0), o(0.6, 0.0)), (1, o(0.5, 0.0), o(0.2, 0.0)), (2, o(0.0, 0.0), o(0.5, 0.0))]);
        assert!((t.holds(&end(1, false)) - 0.8).abs() < 1e-9);
        assert!((t.holds(&end(2, false)) - 0.5).abs() < 1e-9);
        assert_eq!(t.cells()[1].rows, 2);
    }

    #[test]
    fn nothing_is_guessed_where_nothing_was_counted_and_the_rules_end_is_certain() {
        let t = ByMeanShift::from_rows("w", vec![(1, o(0.5, 0.0), o(0.0, 0.0))]);
        assert_eq!(t.holds(&end(7, false)), 1.0, "no row for seven own moves");
        assert_eq!(t.holds(&end(1, true)), 1.0, "the rules' own end");
        assert_eq!(t.holds(&EndOfLine { own_moves: 1, by_rules: false, worth: "other" }), 1.0, "a table of another worth is not read");
    }

    #[test]
    fn the_order_is_the_product_and_a_certain_far_line_is_not_behind_a_less_certain_near_one() {
        assert_eq!(expected(0.5, 0.5, 1.0), 0.25);
        // the same stake: a forced line of five own moves (weight one) against a line of one own move behind a reply out of three
        assert!(expected(0.4, 1.0, 1.0) > expected(0.4, 1.0 / 3.0, 1.0));
    }
}
