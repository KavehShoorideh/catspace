//! PLAN 88 stage S2b (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150). THE KIND "AFTER EACH MOVE" OF THE DOOR `Producer`: THE OTHER SIDE'S
//! THREATS AFTER EACH FIRST MOVE OF THE DECIDING SIDE. Game-free: it reads the `Game` trait and the goal door it is handed; no object of any game is named here.
//!
//! WHAT IT IS. The classical test of a move against what it leaves to be taken: for each legal move `m` of the deciding side, at the position after `m` (the side this kind
//! works for to move there), the first moves of that side that have the goal, read by the orders of lambda search as published (T. Thomsen, "Lambda-search in game trees, with
//! application to Go", ICGA Journal 23 (2000), definitions 1 and 2), order 0 and, where `limits.line_moves` allows, order 1, with the SAME reading the producer by order uses: the
//! scan of a root's first moves (`by_order::Scan`, over `by_order::Reader` and `cs_tactics::reacher::Trees`), shared and not copied. Each one found is posted as an item with
//! `under: Some(m)` (`Item::under`): it takes part only in `m`'s column, where it comes true (the table holds its cell as calculated from the start); `line` is this side's moves
//! from the position after `m` (the deciding side passing between, as a line by order is read); `end` the position at the end of the line, so the stake by the balance says what is
//! lost; `from` the producer's name; `goal` the goal name it is made with.
//! MADE FOR ONE SIDE, like the producer by order (the same reasoning for every side, 2026-12-07); the assembly makes one for each side, and the one whose side is deciding posts
//! nothing and is done at once. A move after which the game is over, or after which this side is not the one to move (a game of more than two sides), gets nothing.
//! THE ORDER OF READING, A CHOICE MADE HERE AND SAID SO: the orders are read in rising order over every move (order 0 under every move in the game's order, then order 1 under
//! every move), as the trees of lambda search are tried from the lowest order up; so a step that runs out leaves every move read at the lower order before any is read at the
//! higher. (Read move by move, a step of the default allowance would read order 1 under one or two moves only, and leave the other columns with nothing, not even order 0.)
//! STEPPED AND RESUMABLE: each step reads at most its allowance (the positions after the moves and those the trees make, counted together); it goes on from the move, the order
//! and the first move of the scan it stopped at. What the trees answered is kept in a `Known` held across steps and decisions (an answer is a function of the position for one
//! goal and one side).
//! THE KIND BEFORE IT: none of its own; the assembly's choice between looking for the other side's threats at the root only and at the root and after each move is named in the
//! learning (`cs_learn::cycle::space`, `THREATS`), with the why-not of the kind kept there.
//! It does NOT read the deciding side's own goals after its move, a reply of the deciding side after the line, or a line of order 2 or more.
use super::by_order::{Goal, Reader, Scan};
use crate::doors::{Item, Producer, Step};
use crate::limits::Limits;
use cs_game::{Game, Role};
use cs_tactics::reacher::{Known, OneMove};

/// THE PRODUCER (see the head comment).
pub struct AfterEachMove<G: Game> {
    name: &'static str,
    goal_name: String,
    goal: Goal<G>,
    side: Role,
    orders: u32,
    known: Known,
    /// the deciding side's legal moves at the position, in the game's order; none where this side is the deciding one
    moves: Vec<G::Move>,
    /// the order being read under every move
    order: u32,
    /// the next move of `moves` not yet read at `order`
    next: usize,
    /// the scan under `moves[next]` at `order`, where begun and not finished
    scan: Option<Scan<G>>,
}

impl<G: Game> AfterEachMove<G> {
    /// `name`: the producer's name (an item's `from`); `goal_name`: the item's `goal`; `goal`: the door of one move; `side`: the side it works for (not the deciding side, else
    /// it posts nothing).
    pub fn new(name: &'static str, goal_name: &str, goal: Goal<G>, side: Role, l: &Limits) -> Self {
        AfterEachMove { name, goal_name: goal_name.to_string(), goal, side, orders: l.line_moves, known: Known::new(), moves: vec![], order: 0, next: 0, scan: None }
    }
    fn done(&self) -> bool { self.moves.is_empty() || self.order >= self.orders }
}

impl<G: Game> Producer<G> for AfterEachMove<G> {
    fn name(&self) -> &'static str { self.name }
    fn start(&mut self, g: &G, s: &G::State, deciding: Role) {
        self.moves = if self.side == deciding || g.outcome(s).is_some() { vec![] } else { g.moves(s) };
        self.order = 0;
        self.next = 0;
        self.scan = None;
    }
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> {
        if self.done() { return Step { items: vec![], spent: 0, done: true }; }
        let goal: &OneMove<G> = &*self.goal;
        let mut r = Reader { g, goal, attacker: self.side, left: allowance, made: 0, known: std::mem::take(&mut self.known) };
        let mut items = vec![];
        'read: while self.order < self.orders {
            while self.next < self.moves.len() {
                let m = &self.moves[self.next];
                if self.scan.is_none() {
                    let Some(c) = r.make(s, m) else { break 'read };
                    if g.outcome(&c).is_some() || g.turn(&c) != self.side { self.next += 1; continue; }
                    self.scan = Some(Scan::new(g, c));
                }
                let Some(scan) = self.scan.as_mut() else { break 'read };
                let mut found = vec![];
                scan.run(&mut r, self.order, self.order + 1, &mut found);
                items.extend(found.into_iter().map(|(line, end)| Item {
                    id: 0, at: g.key(s), side: self.side, line, end, goal: self.goal_name.clone(), now: vec![], then: vec![], stake: None, from: self.name, under: Some(m.clone()),
                }));
                if !scan.done() { break 'read; }
                self.scan = None;
                self.next += 1;
            }
            self.order += 1;
            self.next = 0;
        }
        self.known = std::mem::take(&mut r.known);
        Step { items, spent: r.made, done: self.done() }
    }
}
