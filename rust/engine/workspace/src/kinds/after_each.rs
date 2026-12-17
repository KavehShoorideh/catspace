//! PLAN 88 stage S2b (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150). THE KIND "AFTER EACH MOVE" OF THE DOOR `Producer`: THE OTHER SIDE'S
//! THREATS AFTER EACH FIRST MOVE OF THE DECIDING SIDE. Game-free: it reads the `Game` trait and the goal door it is handed; no object of any game is named here.
//!
//! WHAT IT IS. The classical test of a move against what it leaves to be taken: for each legal move `m` of the deciding side, at the position after `m` (the side this kind
//! works for to move there), the first moves of that side that have the goal, read by the orders of lambda search as published (T. Thomsen, "Lambda-search in game trees, with
//! application to Go", ICGA Journal 23 (2000), definitions 1 and 2), orders 0 to `limits.line_moves - 1` (0 and 1 by default), with the SAME reading the producer by order uses: the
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
//! PROGRESS KEPT FOR EACH MOVE (plan 88, the repair of the unread column; SYSTEM_SPEC 11, the blocks on the working space): for each of the deciding side's moves, the next order
//! not yet read under it and the scan in progress there, if any (the build before kept one order, one next move and one scan for all). So the controller can ask under which
//! moves it has not finished reading (`unread`: Some(the goal name its items carry) until every order is read under the move) and step it under one move first (`step_under`:
//! under that move only, order after order, until the move is fully read or the allowance is out), as B* reads under the best move and its contenders (Berliner 1979) where
//! an answer could change the move held (Russell and Wefald 1991). The undirected `step` keeps the order of reading said above: the lowest order not yet read under some move,
//! under the first such move in the game's order, which, with no step under a move between, is the order of the build before, position for position; what a step under a
//! move has read is skipped. A move after which the game is over or this side is not to move is passed at each order as before (the position after it made and counted
//! again at each order). No order is read twice under a move; `done` is every move read at every order.
//! THE KIND BEFORE IT: none of its own; the assembly's choice between looking for the other side's threats at the root only and at the root and after each move is named in the
//! learning (`cs_learn::cycle::space`, `THREATS`), with the why-not of the kind kept there.
//! A KIND KEPT (plan 88 stage S8): WHY NOT, a line of two moves is found with one boolean goal ("after every reply of ours the side still has SOME move that has the
//! goal") and its stake is left to the door `Stake`: it is priced by the line against a pass, not by what was proven. The kind used is
//! `levels::AfterEachMoveByLevels` (the same reading, one tree for each level of worth, the stake the level proven).
//! It does NOT read the deciding side's own goals after its move, a reply of the deciding side after the line, or a line of order `limits.line_moves` or more.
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
    known: Known,
    /// what has been read under each move
    progress: Progress<G>,
}

/// What has been read under each of the deciding side's moves (see the head comment): the moves, in the game's order (none where the producer's side is the deciding
/// one); for each, the next order not yet read under it (`orders` once every order is) and the scan under it at that order, where begun and not finished.
struct Progress<G: Game> { orders: u32, moves: Vec<G::Move>, next: Vec<u32>, scans: Vec<Option<Scan<G>>> }

impl<G: Game> Progress<G> {
    /// Every move read at every order (at once where there is no move).
    fn done(&self) -> bool { self.next.iter().all(|o| *o >= self.orders) }
    /// The index of `m` among the moves, where it is one.
    fn index(&self, m: &G::Move) -> Option<usize> { self.moves.iter().position(|x| x == m) }
    /// Some order is not yet read under `moves[k]`.
    fn open(&self, k: usize) -> bool { self.next[k] < self.orders }
    /// The move the undirected reading reads next: the lowest order not yet read under some move, the first such move in the game's order.
    fn lowest(&self) -> Option<usize> { (0..self.moves.len()).filter(|k| self.open(*k)).min_by_key(|k| (self.next[*k], *k)) }
    /// Read under `moves[k]` at its next order with the reader's fuse, each line found written as an item of the producer (`name`, `goal`, `r.attacker`'s side) under
    /// that move into `items`. True where that order was finished under it (its next order moved on); false where the fuse ran out first (the scan in progress kept).
    fn read_one(&mut self, g: &G, s: &G::State, r: &mut Reader<G>, k: usize, (name, goal): (&'static str, &str), items: &mut Vec<Item<G>>) -> bool {
        let order = self.next[k];
        if self.scans[k].is_none() {
            let Some(c) = r.make(s, &self.moves[k]) else { return false };
            // a move after which the game is over, or this side is not to move: passed at this order, as the build before passed it
            if g.outcome(&c).is_some() || g.turn(&c) != r.attacker { self.next[k] += 1; return true; }
            self.scans[k] = Some(Scan::new(g, c));
        }
        let Some(scan) = self.scans[k].as_mut() else { return false };
        let mut found = vec![];
        scan.run(r, order, order + 1, &mut found);
        let m = &self.moves[k];
        items.extend(found.into_iter().map(|(line, end)| Item {
            id: 0, at: g.key(s), side: r.attacker, soon: line.len() as u32, line, end, goal: goal.to_string(), now: vec![], then: vec![], stake: None, from: name, under: Some(m.clone()),
        }));
        if !scan.done() { return false; }
        self.scans[k] = None;
        self.next[k] += 1;
        true
    }
}

impl<G: Game> AfterEachMove<G> {
    /// `name`: the producer's name (an item's `from`); `goal_name`: the item's `goal`; `goal`: the door of one move; `side`: the side it works for (not the deciding side, else
    /// it posts nothing).
    pub fn new(name: &'static str, goal_name: &str, goal: Goal<G>, side: Role, l: &Limits) -> Self {
        AfterEachMove { name, goal_name: goal_name.to_string(), goal, side, known: Known::new(), progress: Progress { orders: l.line_moves, moves: vec![], next: vec![], scans: vec![] } }
    }
    /// One step of at most `allowance` positions: `which` names the move to read under next (None: this step reads no more), until it says None or the fuse runs out.
    fn read(&mut self, g: &G, s: &G::State, allowance: u64, which: impl Fn(&Progress<G>) -> Option<usize>) -> Step<G> {
        if self.progress.done() { return Step { items: vec![], spent: 0, done: true }; }
        let goal: &OneMove<G> = &*self.goal;
        let mut r = Reader { g, goal, attacker: self.side, left: allowance, made: 0, known: std::mem::take(&mut self.known) };
        let mut items = vec![];
        while let Some(k) = which(&self.progress) {
            if !self.progress.read_one(g, s, &mut r, k, (self.name, &self.goal_name), &mut items) { break; }
        }
        self.known = std::mem::take(&mut r.known);
        Step { items, spent: r.made, done: self.progress.done() }
    }
}

impl<G: Game> Producer<G> for AfterEachMove<G> {
    fn name(&self) -> &'static str { self.name }
    fn start(&mut self, g: &G, s: &G::State, deciding: Role) {
        let p = &mut self.progress;
        p.moves = if self.side == deciding || g.outcome(s).is_some() { vec![] } else { g.moves(s) };
        p.next = vec![0; p.moves.len()];
        p.scans = p.moves.iter().map(|_| None).collect();
    }
    /// The undirected reading (see the head comment).
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> { self.read(g, s, allowance, Progress::lowest) }
    fn side(&self) -> Option<Role> { Some(self.side) }
    fn unread(&self, m: &G::Move) -> Option<&str> { self.progress.index(m).filter(|k| self.progress.open(*k)).map(|_| self.goal_name.as_str()) }
    /// Under `m` only, order after order, until every order is read under it or the allowance is out; a move that is not one of the deciding side's reads nothing.
    fn step_under(&mut self, g: &G, s: &G::State, m: &G::Move, allowance: u64) -> Step<G> {
        let Some(k) = self.progress.index(m) else { return Step { items: vec![], spent: 0, done: self.progress.done() } };
        self.read(g, s, allowance, move |p: &Progress<G>| p.open(k).then_some(k))
    }
}
