//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 145, 147, 149). THE KINDS OF THE DOOR `Stake`: how much an item changes the game for the
//! deciding side. Game-free: a kind reads the `Game` trait and what the assembly hands it; no object of any game is named here.
use cs_game::{Game, Role};

use crate::doors::{Aim, Estimate, Stake};

/// KIND, THE ONE USED (plan 88 stage S1; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 149): A STAKE THAT SEES THE END OF THE GAME.
/// Where the position at the end of the item's line is over by the rules (`Game::outcome` is Some), the stake is `+top` where the outcome is better for the
/// deciding side than for every other side, `-top` where it is worse than for some other side, and 0 where it is equal; elsewhere the balance of worth at the
/// end less the balance today, as `ByBalance`. `balance` and `top` are handed in by the assembly: `top` is a worth above all the units of the start position
/// together, so that an end of the game outweighs any count of units won or lost. The unit is the table's own (points of worth).
pub struct ByBalanceAndEnd<'a, G: Game> { pub balance: Box<dyn Fn(&G::State, Role) -> f64 + 'a>, pub top: f64 }

/// KIND, KEPT AND NOT USED (Kaveh 2026-12-16: "use the standard piece values"): the balance of worth at the end of the line less the balance today. The balance
/// of a position for a side is handed in by the assembly as a function (the worth of the side's units less the worth of the others', by a table of worths the
/// game's own layer gives); this kind only takes the difference. The unit is the table's own (points of worth). It reads what the line WON, and nothing of who
/// is to move at its end. WHY NOT: the balance of worth does not change where the game is won, so an end of the game, the greatest stake there is, gets 0 (read
/// 2026-12-16, one run: 11 items whose goal was an end won had a stake of 0).
pub struct ByBalance<'a, G: Game> { pub balance: Box<dyn Fn(&G::State, Role) -> f64 + 'a> }

/// KIND, KEPT AND NOT USED (the first build of plan 88): the aim's worth of the estimate at the end of the line less the same today. WHY NOT: the estimate of a
/// position is how good the best next move looks for whoever is to move, and counts no unit taken; so the sign followed who was to move at the line's end
/// (read 2026-12-16, one run: of 2964 items of ours the stake was below 0 at 2863; of 3096 items of theirs it was above 0 at 1751).
pub struct ByEstimate;

/// The stake of an ended position for `side` (see `ByBalanceAndEnd`): `+top` where its entry is above every other side's, `-top` where some other side's is
/// above it, 0 otherwise.
pub fn of_end(o: &[i64], side: Role, top: f64) -> f64 {
    let mine = o.get(side).copied().unwrap_or(i64::MIN);
    match o.iter().enumerate().filter(|(r, _)| *r != side).map(|(_, x)| *x).max() {
        Some(t) if mine > t => top,
        Some(t) if mine < t => -top,
        _ => 0.0,
    }
}

impl<G: Game> Stake<G> for ByBalanceAndEnd<'_, G> {
    fn name(&self) -> &'static str { "by balance and end" }
    fn unit(&self) -> &'static str { "points of worth" }
    fn of(&self, g: &G, now: &G::State, end: &G::State, deciding: Role, _e: &dyn Estimate<G>, _a: &dyn Aim) -> Option<f64> {
        match g.outcome(end) {
            Some(o) => Some(of_end(&o, deciding, self.top)),
            None => Some((self.balance)(end, deciding) - (self.balance)(now, deciding)),
        }
    }
}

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
