//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KIND "ENDS" OF THE DOORS `Producer` AND `Calculator`: items whose goal is an end the rules give
//! (`Game::outcome`), found by a plain bounded search of at most `limits.line_moves` own moves for the side the kind works for (an AND-OR search over the game's moves to a fixed depth:
//! a minimax proof to the depth, the plainest published form; no ordering, no numbers). An end is WON for a side where its entry of the outcome is above every other side's, SHARED
//! where every entry is equal; nothing else of an outcome is read, and no game's word is written.
//!
//! PRODUCER. At the position, its side to move (after a pass of the other side where its side is not the one to move; where the game gives no pass it posts nothing and is done), each
//! first move in the game's order: an item of goal `goal` (the name for a won end) where the position after it is a won end for the side, or not ended and every reply leaves either a
//! won end or (within the own moves left) a position where the side again has such a first move; an item of goal `shared` (the name for a shared end) where the position after it is a
//! shared end. THE LINE OF AN ITEM REACHES ITS END (plan 88 stage S2, a repair of a label; ledger row 149): where the first move ends the game, `line` = the first move and `end` = the
//! position after it; where it does not (an end forced within more own moves), `line` = one whole line in order of play that reaches the end: the first move, then the other side's reply
//! that comes FIRST IN THE GAME'S ORDER OF MOVES (the proof holds for every reply, so the first is taken), then the own move that comes first in the game's order for which the proof holds
//! after that reply (an end won at once, or every reply leaves one within the own moves left), and so on until the game is over; `end` = that ended position. (The build before posted
//! the first move only and the position after it, where the game is not over, so the stake kind that sees the end gave such an item 0: read 2026-12-16, one run, 11 items whose goal
//! is an end won, all at stake 0.) The calculator reads only an item's side, goal and first move, so its answers do not change. Stepped by allowance like `by_order`: the positions it
//! makes, those of the whole line included, are counted against the allowance; what a search answered is held by (position, own moves left) across steps and decisions; a later step
//! goes on from the first move it stopped at.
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
    /// THE WHOLE LINE OF A FIRST MOVE PROVED WON (see the head comment): `c` is the position after `first`, for which `after_first(c, k)` said true. Hands back the
    /// line from `first` to an ended position, and that position: the other side's first reply in the game's order, then the first own move in the game's order
    /// for which `after_first` holds with the own moves left, until the game is over. None: the fuse.
    fn to_the_end(&mut self, first: &G::Move, c: &G::State, k: u32) -> Option<(Vec<G::Move>, G::State)> {
        let g = self.g;
        let (mut line, mut cur, mut k) = (vec![first.clone()], c.clone(), k);
        while g.outcome(&cur).is_none() {
            // the proof holds for every reply: the first in the game's order is taken (a position with no reply and not over ends the line where it stands)
            let Some(r) = g.moves(&cur).into_iter().next() else { break };
            let q = self.make(&cur, &r)?;
            line.push(r);
            if g.outcome(&q).is_some() || k <= 1 { cur = q; break; }
            k -= 1;
            let mut next = None;
            for m in g.moves(&q) {
                let after_own = self.make(&q, &m)?;
                if self.after_first(&after_own, k)? { next = Some((m, after_own)); break; }
            }
            // the proof says such an own move exists; were none found the line would end at the reply
            let Some((m, after_own)) = next else { cur = q; break };
            line.push(m);
            cur = after_own;
        }
        Some((line, cur))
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
    /// the deciding side of the decision it was started for (plan 88 stage S8)
    deciding: Option<Role>,
}

impl<G: Game> EndsProducer<G> {
    /// `name`: the producer's name (an item's `from`); `goal`: the goal of an item that ends won; `shared`: the goal of an item that ends shared; `side`: the side it works for.
    pub fn new(name: &'static str, goal: &str, shared: &str, side: Role, l: &Limits) -> Self {
        EndsProducer { name, goal: goal.to_string(), shared: shared.to_string(), side, own_moves: l.line_moves, held: Held::new(), root: None, firsts: vec![], next: 0, deciding: None }
    }
}

impl<G: Game> Producer<G> for EndsProducer<G> {
    fn name(&self) -> &'static str { self.name }
    fn side(&self) -> Option<Role> { Some(self.side) }
    /// PLAN 88 stage S8 (SYSTEM_SPEC 11, the block "A column not yet read under is not a clean column"; ledger row 155): while this producer works for a side
    /// other than the deciding one and has not gone over every first move of its side, a won end of that side may yet be found, and an item it posts takes part
    /// in every column; so every column is unread for it until it is done. (Traced in one printed game: stopped by separation with this producer not done after one
    /// step of 2000 positions, and the move played left an end in two moves.)
    fn unread(&self, _m: &G::Move) -> Option<&str> {
        if self.deciding.is_some_and(|d| d != self.side) && self.root.is_some() && self.next < self.firsts.len() { Some(&self.goal) } else { None }
    }
    fn start(&mut self, g: &G, s: &G::State, deciding: Role) {
        self.deciding = Some(deciding);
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
            let found = match g.outcome(&c) {
                Some(o) if won(&o, self.side) => Some((&self.goal, vec![m.clone()], c)),
                Some(o) if shared(&o) => Some((&self.shared, vec![m.clone()], c)),
                Some(_) => None,
                None => match r.after_first(&c, self.own_moves) {
                    None => break,
                    Some(false) => None,
                    // the whole line to the end (plan 88 stage S2): where the fuse breaks in it, this first move is gone over again at the next step
                    Some(true) => match r.to_the_end(m, &c, self.own_moves) { None => break, Some((line, end)) => Some((&self.goal, line, end)) },
                },
            };
            if let Some((goal, line, end)) = found {
                items.push(Item { id: 0, at: g.key(s), side: self.side, soon: ((line.len() + 1) / 2) as u32, line, end, goal: goal.clone(), now: vec![], then: vec![], stake: None, from: self.name, under: None });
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
