//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KINDS BUILT BEHIND THE DOORS `Producer` AND `Calculator`, and what they share:
//!   `by_order`  a producer and a calculator over lambda search's trees as published (Thomsen 2000), orders 0 and 1 by default (`Limits::line_moves` own moves), the goal a door of one move.
//!   `ends`      a producer of the ends the rules give within `Limits::line_moves` own moves, a shared end included, and its own small calculator (the trees of `by_order` read an end only
//!               as an own move that ends the game won, not "every reply leaves a won end one move away" nor a shared end, so they cannot answer its items).
//!   `after_each` (plan 88 stage S2b) a producer of the other side's threats AFTER EACH FIRST MOVE of the deciding side, by the same scan as `by_order` (shared, not copied);
//!               its items are found under one first move (`Item::under`), take part only in that move's column and come true there, so no calculator answers them.
//!   `Both`      a calculator that routes an item to the calculator of the producer named in `item.from` (the assembly hands it the two).
//!   `Grow`      the allowance of a cell (`Calculator::cost`): `limits.ask_step`, times `limits.ask_grow` for each time the cell came back not yet known (df-pn's growing thresholds in
//!               their plainest form).
//! Who is the deciding side is read off the position the calculator is asked at (`Game::turn`): an item of that side is an opportunity, asked only under its own first move; an item of
//! another side is a threat, asked under every move. Nothing here names an object of any game.
pub mod after_each;
pub mod by_order;
pub mod ends;

use crate::doors::{Answer, Calculator, How, Item};
use crate::limits::Limits;
use cs_game::{Game, Role};
use std::collections::HashMap;

/// Is the end `o` won for `side`: its entry is above every other side's (as the trees of lambda search read an end).
pub fn won(o: &[i64], side: Role) -> bool { o.iter().enumerate().all(|(r, x)| r == side || o[side] > *x) }
/// Is the end `o` shared: every side's entry is the same.
pub fn shared(o: &[i64]) -> bool { o.windows(2).all(|w| w[0] == w[1]) }

/// An answer from a reading: true 1 and 1, false 0 and 0 (calculated), None (the allowance ran out) 0 and 1 with what it spent.
pub fn answer(v: Option<bool>, spent: u64) -> Answer {
    match v {
        Some(true) => Answer { low: 1.0, high: 1.0, how: How::Calculated, spent },
        Some(false) => Answer { low: 0.0, high: 0.0, how: How::Calculated, spent },
        None => Answer { low: 0.0, high: 1.0, how: How::NotAsked, spent },
    }
}

/// Does the question of `item` under move `m` make sense: a threat under every move, an opportunity only under its own first move.
pub fn asks<G: Game>(g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> bool {
    item.side != g.turn(s) || item.line.first() == Some(m)
}

/// A cell, as a calculator keys it across askings: the position, the item's side, goal and line, and the first move.
type CellKey<G> = (u64, Role, String, Vec<<G as Game>::Move>, <G as Game>::Move);

/// The allowance of each cell: `ask_step`, times `ask_grow` for each time it came back not yet known.
pub struct Grow<G: Game> { step: u64, grow: u64, unknown: HashMap<CellKey<G>, u32> }

impl<G: Game> Grow<G> {
    pub fn new(l: &Limits) -> Self { Grow { step: l.ask_step, grow: l.ask_grow, unknown: HashMap::new() } }
    fn key(g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> CellKey<G> { (g.key(s), item.side, item.goal.clone(), item.line.clone(), m.clone()) }
    /// The allowance the next asking of this cell is given.
    pub fn cost(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> u64 {
        let n = self.unknown.get(&Self::key(g, s, item, m)).copied().unwrap_or(0);
        self.step.saturating_mul(self.grow.saturating_pow(n))
    }
    /// Note what an asking of this cell came back with.
    pub fn note(&mut self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move, a: &Answer) {
        if a.low < a.high { *self.unknown.entry(Self::key(g, s, item, m)).or_insert(0) += 1; }
    }
}

/// A calculator that routes an item to the calculator of the producer named in `item.from`: each route is the names of the producers whose items it answers, and the calculator.
/// An item of a producer no route names is not asked.
pub struct Both<'a, G: Game> { pub routes: Vec<(Vec<&'static str>, Box<dyn Calculator<G> + 'a>)> }

impl<'a, G: Game> Both<'a, G> {
    fn route(&self, item: &Item<G>) -> Option<usize> { self.routes.iter().position(|(names, _)| names.contains(&item.from)) }
}

impl<'a, G: Game> Calculator<G> for Both<'a, G> {
    fn name(&self) -> &'static str { "both" }
    fn asks(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> bool { self.route(item).is_some_and(|r| self.routes[r].1.asks(g, s, item, m)) }
    fn cost(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> u64 { self.route(item).map_or(0, |r| self.routes[r].1.cost(g, s, item, m)) }
    fn ask(&mut self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move, allowance: u64) -> Answer {
        match self.route(item) { Some(r) => self.routes[r].1.ask(g, s, item, m, allowance), None => answer(None, 0) }
    }
}
