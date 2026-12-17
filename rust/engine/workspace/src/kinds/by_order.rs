//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE KIND "BY ORDER" OF THE DOORS `Producer` AND `Calculator`: items whose goal is had by lambda search
//! as published (T. Thomsen, "Lambda-search in game trees, with application to Go", ICGA Journal 23 (2000); definitions 1 and 2), through `cs_tactics::reacher::Trees` and only through its
//! public calls (`new`, `holding`, `into_known`, `below`, `tree`, `made`). The goal is a door of one move (`Goal<G>`: does this move of the side to move have the goal), handed in by the
//! assembly; the side the kind works for is given at construction, and the assembly makes one for each side.
//!
//! ORDERS AND PLIES. A tree of order n is a line of n + 1 own moves (the paper's note 3), so the orders read are 0 to `limits.line_moves - 1` (0 and 1 by default); a tree of order n is read
//! to 2n + 1 plies (own move, reply, ..., own move: the 3 plies of order 1 that `cs_learn`'s `forces` reads).
//! A FIRST MOVE OF ORDER n (`after_first`): the position after it ends won for the side; or the other side, passing, leaves a tree of an order below n with value 1 (the move threatens;
//! where the game gives no pass the other side must answer and the move threatens), and after every reply the side has a tree of order n or below with value 1. This is the body of
//! `Trees::tree` for one first move, said through `Trees::below`, because the trees give no answer per first move; nothing of the trees is copied.
//!
//! PRODUCER. At the position, its side to move (after a pass of the other side where its side is not the one to move; where the game gives no pass it posts nothing and is done), each
//! first move in the game's order is tried: order 0 (the move has the goal), then orders 1 and up. An item per first move found: `line` = the first move and, for an order of 1 or more
//! where the game gives a pass, the move that has the goal once the other side passes (the threat that makes the first move one of order 1: found by the goal door alone, nothing
//! read); else the first move only. `end` = the position after the line (the other side passing between). Stepped: each step reads at most its allowance (the fuse of the trees, the
//! positions it makes itself counted in it), keeps what the trees answered in a `Known` it holds across steps and decisions (an answer is a function of the position for one goal and one
//! attacker), and goes on from the first move it stopped at (a first move whose order was found keeps it, and the position after it, until its line is written). A step whose allowance is
//! below what the top of one first move's tree reads (the move and its replies: what is below them is held in the `Known`) makes no progress; the controller's clock then ends it.
//!
//! THE SCAN OF A ROOT'S FIRST MOVES (`Scan`, plan 88 stage S2b) is the part of the producer that is shared: the first moves of one root in the game's order, each read for its least
//! order with the reading above and written as a line and an end, stepped and resumable. `ByOrderProducer` scans the position (its side to move); the producer `after_each::AfterEachMove`
//! scans the position after each first move of the deciding side, through the same `Scan` and `Reader`; nothing of the search is copied there.
//!
//! CALCULATOR. `asks`: a threat under every move, an opportunity under its own first move only. `ask(item, m)`: a threat (the item's side is not the side to move): after `m`, does that
//! side still have the goal by a tree of an order below `line_moves` (yes 1, no 0; the game ended under `m`: 0, as the trees read an ended position); an opportunity under its first
//! move: is that move still a first move of order 0 or more (the producer's question, now with the allowance given). One `Known` per attacker (the calculator holds one goal) is kept
//! across askings and decisions. `cost` is the cell's allowance (`kinds::Grow`).
//! It does NOT read the relevance zone, the paper's other orders' pruning, or a game of more than two sides where the item's side is not to move after `m` (such a cell answers "not yet
//! known" having read nothing, and the controller closes it).
//! THE PRODUCER IS A KIND KEPT (plan 88 stage S8): its line is found with one boolean goal ("after every reply the side still has SOME move that has the goal") and
//! its stake is left to the door `Stake`, which prices the line played against a pass: WHY NOT, its stake is priced by the line against a pass, not by what was
//! proven. The kind used is `levels::ByOrderByLevels` (the same trees, one for each level of worth, the stake the level proven). The calculator is still the one
//! used for the items of this producer, and the `Scan` and `Reader` here are shared by the kinds by levels.
use super::{answer, asks, won, Grow};
use crate::doors::{Answer, Calculator, Item, Producer, Step};
use crate::limits::Limits;
use cs_game::{Game, Role};
use cs_tactics::reacher::{Known, OneMove, Trees};
use std::collections::HashMap;

/// The goal: does this move of the side to move at the state have it (the door's type, `doors::Goal`; named here as well).
pub use crate::doors::Goal;

/// The plies a tree of order `n` is read to: n + 1 own moves with the n replies between them.
fn plies(n: u32) -> u32 { 2 * n + 1 }

/// One reading over the trees, with one fuse across every tree it asks and every position it makes itself. Shared with `after_each` (plan 88 stage S2b).
pub(crate) struct Reader<'r, G: Game> { pub(crate) g: &'r G, pub(crate) goal: &'r OneMove<'r, G>, pub(crate) attacker: Role, pub(crate) left: u64, pub(crate) made: u64, pub(crate) known: Known }

impl<'r, G: Game> Reader<'r, G> {
    /// The position after `m` at `s`, counted against the fuse; None where the fuse is spent.
    pub(crate) fn make(&mut self, s: &G::State, m: &G::Move) -> Option<G::State> {
        if self.left == 0 { return None; }
        self.left -= 1;
        self.made += 1;
        Some(self.g.apply(s, m))
    }
    /// `Trees::below(n, s, d)` with what is left of the fuse and what is known.
    fn below(&mut self, n: u32, s: &G::State, d: u32) -> Option<bool> {
        let mut t = Trees::new(self.g, self.goal, self.attacker, self.left).holding(std::mem::take(&mut self.known));
        let v = t.below(n, s, d);
        self.left = self.left.saturating_sub(t.made);
        self.made += t.made;
        self.known = t.into_known();
        v
    }
}

/// Is the first move that led to `c` (the other side to move) one of order `n` (see the head comment). None: the fuse.
fn after_first<G: Game>(r: &mut Reader<G>, c: &G::State, n: u32) -> Option<bool> {
    let g = r.g;
    if let Some(o) = g.outcome(c) { return Some(won(&o, r.attacker)); }
    let rest = plies(n).saturating_sub(2);
    let threatens = match g.pass(c) { None => true, Some(p) => r.below(n, &p, rest)? };
    if !threatens { return Some(false); }
    for reply in g.moves(c) {
        let q = r.make(c, &reply)?;
        if let Some(o) = g.outcome(&q) { if won(&o, r.attacker) { continue; } return Some(false); }
        if !r.below(n + 1, &q, rest)? { return Some(false); }
    }
    Some(true)
}

/// The least order (below `orders`) of which `m` is a first move at `root` (the attacker to move), with the position after `m` where it was made (an order of 1 or more); None where
/// it is of none, or where its least order is below `least` (plan 88 stage S2b: a scan that reads the orders in rising order over every first move asks each order once; the
/// producer by order asks from 0). Outer None: the fuse.
fn order_of<G: Game>(r: &mut Reader<G>, root: &G::State, m: &G::Move, least: u32, orders: u32) -> Option<Option<(u32, Option<G::State>)>> {
    if orders == 0 || least >= orders { return Some(None); }
    if (r.goal)(root, m) { return Some(if least == 0 { Some((0, None)) } else { None }); }
    if orders == 1 { return Some(None); }
    let c = r.make(root, m)?;
    for n in 1..orders { if after_first(r, &c, n)? { return Some(if n >= least { Some((n, Some(c))) } else { None }); } }
    Some(None)
}

/// THE SCAN OF THE FIRST MOVES OF ONE ROOT (see the head comment; plan 88 stage S2b, shared by `ByOrderProducer` and `after_each::AfterEachMove`): the root (its attacker to move),
/// its first moves in the game's order, the next one to read, and what was found of it before a step ran out while writing its line (its order and the position after it).
pub(crate) struct Scan<G: Game> { root: G::State, firsts: Vec<G::Move>, next: usize, found: Option<(u32, Option<G::State>)> }

impl<G: Game> Scan<G> {
    /// A scan of every first move of `root`, from the first.
    pub(crate) fn new(g: &G, root: G::State) -> Self { let firsts = g.moves(&root); Scan::over(root, firsts) }
    /// A scan of the first moves `firsts` of `root` only, from the first (plan 88 stage S8: the producer by levels at the root reads one first move at a time).
    pub(crate) fn over(root: G::State, firsts: Vec<G::Move>) -> Self { Scan { root, firsts, next: 0, found: None } }
    /// Every first move was read.
    pub(crate) fn done(&self) -> bool { self.next >= self.firsts.len() }
    /// Read on from the first move it stopped at, each for an order from `least` to below `orders` (`order_of`), and write, for each found, its line and the position at the end
    /// of it into `out`: the first move and, for an order of 1 or more where the game gives a pass, the move that has the goal once the other side passes (found by the goal door
    /// alone); the end after the line (the other side passing between). It stops where the reader's fuse runs out, keeping what it had found of the move it stopped at.
    pub(crate) fn run(&mut self, r: &mut Reader<G>, least: u32, orders: u32, out: &mut Vec<(Vec<G::Move>, G::State)>) { self.run_but(r, least, orders, &|_| false, out) }
    /// `run`, passing over every first move `skip` names without reading it (plan 88 stage S8: the producers by levels pass over a first move already posted at
    /// this level or a higher one, whose answer at this level is known).
    pub(crate) fn run_but(&mut self, r: &mut Reader<G>, least: u32, orders: u32, skip: &dyn Fn(&G::Move) -> bool, out: &mut Vec<(Vec<G::Move>, G::State)>) {
        let g = r.g;
        while self.next < self.firsts.len() {
            let m = &self.firsts[self.next];
            if self.found.is_none() {
                if skip(m) { self.next += 1; continue; }
                match order_of(r, &self.root, m, least, orders) {
                    None => break,
                    Some(None) => { self.next += 1; continue; }
                    Some(found) => self.found = found,
                }
            }
            // the line: the first move, and for an order of 1 or more the move that has the goal once the other side passes; the end after it
            let Some((n, after)) = self.found.as_mut() else { break };
            let c = match after.take() { Some(c) => c, None => match r.make(&self.root, m) { Some(c) => c, None => break } };
            let mut line = vec![m.clone()];
            let mut end = c.clone();
            if *n >= 1 {
                if let Some(p) = g.pass(&c).filter(|p| g.outcome(p).is_none()) {
                    if let Some(m2) = g.moves(&p).into_iter().find(|x| (r.goal)(&p, x)) {
                        let Some(e) = r.make(&p, &m2) else { *after = Some(c); break };
                        line.push(m2);
                        end = e;
                    }
                }
            }
            out.push((line, end));
            self.found = None;
            self.next += 1;
        }
    }
}

/// The position where `side` is to move: `s` itself, or `s` after a pass of the side to move; None where neither (the game is over, or gives no pass).
pub fn root_for<G: Game>(g: &G, s: &G::State, side: Role) -> Option<G::State> {
    if g.outcome(s).is_some() { return None; }
    if g.turn(s) == side { return Some(s.clone()); }
    g.pass(s).filter(|p| g.outcome(p).is_none() && g.turn(p) == side)
}

/// THE PRODUCER (see the head comment).
pub struct ByOrderProducer<G: Game> {
    name: &'static str,
    goal_name: String,
    goal: Goal<G>,
    side: Role,
    orders: u32,
    known: Known,
    /// the scan of the root's first moves (see `Scan`); None where the side has no root at the position
    scan: Option<Scan<G>>,
}

impl<G: Game> ByOrderProducer<G> {
    /// `name`: the producer's name (an item's `from`); `goal_name`: the item's `goal`; `goal`: the door of one move; `side`: the side it works for.
    pub fn new(name: &'static str, goal_name: &str, goal: Goal<G>, side: Role, l: &Limits) -> Self {
        ByOrderProducer { name, goal_name: goal_name.to_string(), goal, side, orders: l.line_moves, known: Known::new(), scan: None }
    }
}

impl<G: Game> Producer<G> for ByOrderProducer<G> {
    fn name(&self) -> &'static str { self.name }
    fn start(&mut self, g: &G, s: &G::State, _deciding: Role) {
        self.scan = root_for(g, s, self.side).map(|root| Scan::new(g, root));
    }
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> {
        let Some(scan) = self.scan.as_mut() else { return Step { items: vec![], spent: 0, done: true } };
        let goal: &OneMove<G> = &*self.goal;
        let mut r = Reader { g, goal, attacker: self.side, left: allowance, made: 0, known: std::mem::take(&mut self.known) };
        let mut found = vec![];
        scan.run(&mut r, 0, self.orders, &mut found);
        let items = found.into_iter().map(|(line, end)| Item { id: 0, at: g.key(s), side: self.side, soon: line.len() as u32, line, end, goal: self.goal_name.clone(), now: vec![], then: vec![], stake: None, from: self.name, under: None }).collect();
        let done = scan.done();
        self.known = std::mem::take(&mut r.known);
        Step { items, spent: r.made, done }
    }
}

/// THE CALCULATOR (see the head comment).
pub struct ByOrderCalculator<G: Game> { goal: Goal<G>, orders: u32, grow: Grow<G>, known: HashMap<Role, Known> }

impl<G: Game> ByOrderCalculator<G> {
    pub fn new(goal: Goal<G>, l: &Limits) -> Self { ByOrderCalculator { goal, orders: l.line_moves, grow: Grow::new(l), known: HashMap::new() } }
}

impl<G: Game> Calculator<G> for ByOrderCalculator<G> {
    fn name(&self) -> &'static str { "by_order" }
    fn asks(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> bool { asks(g, s, item, m) }
    fn cost(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> u64 { self.grow.cost(g, s, item, m) }
    fn ask(&mut self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move, allowance: u64) -> Answer {
        let goal: &OneMove<G> = &*self.goal;
        let known = self.known.remove(&item.side).unwrap_or_default();
        let mut r = Reader { g, goal, attacker: item.side, left: allowance, made: 0, known };
        let v: Option<bool> = if item.side == g.turn(s) {
            order_of(&mut r, s, m, 0, self.orders).map(|o| o.is_some())
        } else {
            match r.make(s, m) {
                None => None,
                Some(c) if g.outcome(&c).is_some() => Some(false),
                Some(c) if g.turn(&c) == item.side => {
                    let top = self.orders.saturating_sub(1);
                    r.below(self.orders, &c, plies(top))
                }
                // a game of more than two sides where the item's side is not to move after `m`: not said, nothing counted
                Some(_) => { r.made = 0; None }
            }
        };
        let a = answer(v, r.made);
        self.known.insert(item.side, std::mem::take(&mut r.known));
        self.grow.note(g, s, item, m, &a);
        a
    }
}
