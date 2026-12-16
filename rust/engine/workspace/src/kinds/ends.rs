//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KIND "ENDS" OF THE DOORS `Producer` AND `Calculator`: items whose goal is an end the rules give
//! (`Game::outcome`), found by a plain bounded search of at most `limits.line_moves` own moves for the side the kind works for (an AND-OR search over the game's moves to a fixed depth:
//! a minimax proof to the depth, the plainest published form; no ordering, no numbers). An end is WON for a side where its entry of the outcome is above every other side's, SHARED
//! where every entry is equal; nothing else of an outcome is read, and no game's word is written.
//!
//! PRODUCER. At the position, its side to move (after a pass of the other side where its side is not the one to move; where the game gives no pass it posts nothing and is done), each
//! first move in the game's order: an item of goal `goal` (the name for a won end) where the position after it is a won end for the side, or not ended and every reply leaves either a
//! won end or (within the own moves left) a position where the side again has such a first move; an item of goal `shared` (the name for a shared end) where the position after it is a
//! shared end. `line` = the first move only (what follows depends on the reply); `end` = the position after it. Stepped by allowance like `by_order`: the positions it makes are counted
//! against the allowance; what a search answered is held by (position, own moves left) across steps and decisions; a later step goes on from the first move it stopped at.
//!
//! CALCULATOR (its own: the trees of `by_order` cannot answer these items, see `kinds/mod.rs`; the assembly routes by `kinds::Both`). A threat under every move `m`: after `m`, a won
//! end for the item's side (the game ended so: 1; ended otherwise: 0) or, that side to move, a first move as the producer finds (1, else 0); a shared threat: after `m` the game ended
//! shared, or that side has a move to a shared end at once. An opportunity under its own first move: the position after it is still a won end or every reply leaves one (the producer's
//! question, with the allowance given); a shared one: the move ends the game shared. `cost` is the cell's allowance (`kinds::Grow`).
//! It does NOT read a game where a side moves twice in a row as anything but replies (its AND is then over its own moves, which says "not found" more often, never "found" wrongly), nor
//! an end reached through a shared end, nor a game of more than two sides where the item's side is not to move after `m` (such a cell answers "not yet known" having read nothing).
use super::{answer, asks, shared, won, Grow};
use crate::doors::{Answer, Calculator, Item, Producer, Step};
use crate::kinds::by_order::root_for;
use crate::limits::Limits;
use cs_game::{Game, Role};
use std::collections::HashMap;

/// What a search answered, by (key of the position, own moves left), for one side and the won end.
type Held = HashMap<(u64, u32), bool>;

/// One reading, with its fuse.
struct Reading<'r, G: Game> { g: &'r G, side: Role, left: u64, made: u64, held: &'r mut Held }

impl<'r, G: Game> Reading<'r, G> {
    fn make(&mut self, s: &G::State, m: &G::Move) -> Option<G::State> {
        if self.left == 0 { return None; }
        self.left -= 1;
        self.made += 1;
        Some(self.g.apply(s, m))
    }
    /// The side, to move at `s`, has a first move after which a won end follows within `k` own moves. None: the fuse.
    fn wins_within(&mut self, s: &G::State, k: u32) -> Option<bool> {
        let g = self.g;
        if k == 0 || g.outcome(s).is_some() { return Some(false); }
        let key = (g.key(s), k);
        if let Some(v) = self.held.get(&key) { return Some(*v); }
        for m in g.moves(s) {
            let c = self.make(s, &m)?;
            if self.after_first(&c, k)? { self.held.insert(key, true); return Some(true); }
        }
        self.held.insert(key, false);
        Some(false)
    }
    /// After a first move that led to `c` (`k` own moves counted with it), a won end follows: it is one, or every reply leaves one or a position won within `k - 1` own moves.
    fn after_first(&mut self, c: &G::State, k: u32) -> Option<bool> {
        let g = self.g;
        if let Some(o) = g.outcome(c) { return Some(won(&o, self.side)); }
        if k <= 1 { return Some(false); }
        for r in g.moves(c) {
            let q = self.make(c, &r)?;
            match g.outcome(&q) {
                Some(o) => if !won(&o, self.side) { return Some(false); },
                None => if !self.wins_within(&q, k - 1)? { return Some(false); },
            }
        }
        Some(true)
    }
    /// The side, to move at `s`, has a move to a shared end. None: the fuse.
    fn shares_at_once(&mut self, s: &G::State) -> Option<bool> {
        let g = self.g;
        for m in g.moves(s) {
            let c = self.make(s, &m)?;
            if g.outcome(&c).is_some_and(|o| shared(&o)) { return Some(true); }
        }
        Some(false)
    }
}

/// THE PRODUCER (see the head comment).
pub struct EndsProducer<G: Game> {
    name: &'static str,
    goal: String,
    shared: String,
    side: Role,
    own_moves: u32,
    held: Held,
    root: Option<G::State>,
    firsts: Vec<G::Move>,
    next: usize,
}

impl<G: Game> EndsProducer<G> {
    /// `name`: the producer's name (an item's `from`); `goal`: the goal of an item that ends won; `shared`: the goal of an item that ends shared; `side`: the side it works for.
    pub fn new(name: &'static str, goal: &str, shared: &str, side: Role, l: &Limits) -> Self {
        EndsProducer { name, goal: goal.to_string(), shared: shared.to_string(), side, own_moves: l.line_moves, held: Held::new(), root: None, firsts: vec![], next: 0 }
    }
}

impl<G: Game> Producer<G> for EndsProducer<G> {
    fn name(&self) -> &'static str { self.name }
    fn start(&mut self, g: &G, s: &G::State, _deciding: Role) {
        self.root = root_for(g, s, self.side);
        self.firsts = self.root.as_ref().map(|r| g.moves(r)).unwrap_or_default();
        self.next = 0;
    }
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> {
        let Some(root) = self.root.clone() else { return Step { items: vec![], spent: 0, done: true } };
        let mut r = Reading { g, side: self.side, left: allowance, made: 0, held: &mut self.held };
        let mut items = vec![];
        while self.next < self.firsts.len() {
            if self.own_moves == 0 { self.next = self.firsts.len(); break; }
            let m = &self.firsts[self.next];
            let Some(c) = r.make(&root, m) else { break };
            let goal = match g.outcome(&c) {
                Some(o) if won(&o, self.side) => Some(&self.goal),
                Some(o) if shared(&o) => Some(&self.shared),
                Some(_) => None,
                None => match r.after_first(&c, self.own_moves) { None => break, Some(true) => Some(&self.goal), Some(false) => None },
            };
            if let Some(goal) = goal {
                items.push(Item { id: 0, at: g.key(s), side: self.side, line: vec![m.clone()], end: c, goal: goal.clone(), now: vec![], then: vec![], stake: None, from: self.name });
            }
            self.next += 1;
        }
        Step { items, spent: r.made, done: self.next >= self.firsts.len() }
    }
}

/// THE CALCULATOR (see the head comment). `shared` is the name its producers give a shared end; every other item it is handed is read as a won end.
pub struct EndsCalculator<G: Game> { shared: String, own_moves: u32, grow: Grow<G>, held: HashMap<Role, Held> }

impl<G: Game> EndsCalculator<G> {
    pub fn new(shared: &str, l: &Limits) -> Self { EndsCalculator { shared: shared.to_string(), own_moves: l.line_moves, grow: Grow::new(l), held: HashMap::new() } }
}

impl<G: Game> Calculator<G> for EndsCalculator<G> {
    fn name(&self) -> &'static str { "ends" }
    fn asks(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> bool { asks(g, s, item, m) }
    fn cost(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> u64 { self.grow.cost(g, s, item, m) }
    fn ask(&mut self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move, allowance: u64) -> Answer {
        let is_shared = item.goal == self.shared;
        let own_moves = self.own_moves;
        let held = self.held.entry(item.side).or_default();
        let mut r = Reading { g, side: item.side, left: allowance, made: 0, held };
        let v: Option<bool> = match r.make(s, m) {
            None => None,
            Some(c) => match g.outcome(&c) {
                Some(o) => Some(if is_shared { shared(&o) } else { won(&o, item.side) }),
                None if item.side == g.turn(s) => if is_shared { Some(false) } else { r.after_first(&c, own_moves) },
                None if g.turn(&c) == item.side => if is_shared { r.shares_at_once(&c) } else { r.wins_within(&c, own_moves) },
                // a game of more than two sides where the item's side is not to move after `m`: not said, nothing counted
                None => { r.made = 0; None }
            },
        };
        let a = answer(v, r.made);
        self.grow.note(g, s, item, m, &a);
        a
    }
}
