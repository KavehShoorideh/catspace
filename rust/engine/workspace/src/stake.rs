//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 145, 147, 149). THE KINDS OF THE DOOR `Stake`: how much an item changes the game for the
//! deciding side. Game-free: a kind reads the `Game` trait and what the assembly hands it; no object of any game is named here.
use cs_game::{Game, Role};

use crate::doors::{Aim, Estimate, Stake};

/// KIND, THE ONE USED (Kaveh 2026-12-16: "use the standard piece values"): the balance of worth at the end of the line less the balance today. The balance of a
/// position for a side is handed in by the assembly as a function (the worth of the side's units less the worth of the others', by a table of worths the game's
/// own layer gives); this kind only takes the difference. The unit is the table's own (points of worth). It reads what the line WON, and nothing of who is to
/// move at its end.
pub struct ByBalance<'a, G: Game> { pub balance: Box<dyn Fn(&G::State, Role) -> f64 + 'a> }

/// KIND, KEPT AND NOT USED (the first build of plan 88): the aim's worth of the estimate at the end of the line less the same today. WHY NOT: the estimate of a
/// position is how good the best next move looks for whoever is to move, and counts no unit taken; so the sign followed who was to move at the line's end
/// (read 2026-12-16, one run: of 2964 items of ours the stake was below 0 at 2863; of 3096 items of theirs it was above 0 at 1751).
pub struct ByEstimate;

impl<G: Game> Stake<G> for ByBalance<'_, G> {
    fn name(&self) -> &'static str { "by balance" }
    fn unit(&self) -> &'static str { "points of worth" }
    fn of(&self, _g: &G, now: &G::State, end: &G::State, deciding: Role, _e: &dyn Estimate<G>, _a: &dyn Aim) -> Option<f64> { Some((self.balance)(end, deciding) - (self.balance)(now, deciding)) }
}

impl<G: Game> Stake<G> for ByEstimate {
    fn name(&self) -> &'static str { "by estimate" }
    fn unit(&self) -> &'static str { "score" }
    fn of(&self, g: &G, now: &G::State, end: &G::State, deciding: Role, e: &dyn Estimate<G>, a: &dyn Aim) -> Option<f64> { Some(a.worth(&e.of_state(g, end, deciding)) - a.worth(&e.of_state(g, now, deciding))) }
}
