//! PLAN 84 STAGE 0, THE REACHER: ONE QUESTION, ITS ALGORITHMS AS KINDS (SYSTEM_SPEC 11 block "A goal is a fact set, and reaching it, holding it and bearing it out are one question";
//! ledger rows 134, 135; piece: tactical reasoner, layer 4). Game-free. Kaveh 2026-12-15: "can we make them into abstract interfaces with different algorithms to slot in?";
//! of lambda search: "moved down into the tactics layer so the engine can call it. Sure". NOTHING DECIDES BY THIS YET: no kind of any door of the assembly reads it.
//!
//! THE QUESTION: can `side`, to move at a position, make a goal hold, in how few of its own moves, and is that proven. The goal is held by the kind (a test of one move,
//! or rows of the graph). The same question asked for the other side on the opposite of a goal is "can it be undone" (HELD); asked with real replies and not passes it is
//! "is it borne out". How far the other side's undoing is read is the STOP of a forcing line (Kaveh 2026-12-15: "as far as the forcingness goes"), the caller's.
//!
//! INTERFACE (written before the bodies).
//!   `Budget { own_moves, plies, positions }`: the most own moves (for lambda search: the orders 0 to own_moves - 1), the depth in plies of a tree, the positions that may be made (a fuse).
//!   `Reached { least, proven, ways, landmarks, read, positions }`: `least` is `FreeDistance` of `subgoal::race` (`Found(k)`: k own moves; `NotFound(k)`: more than k, nothing else);
//!       `proven`: `Yes` (against every reply), `No` (a least with the other side passing, or no way found inside the budget), `NotSaid` (the fuse stopped the reading);
//!       `ways`: the moves of the ways found; `landmarks`: what every way passes through; `read`: what the answer read. The last three are empty until the stages that fill them (84 S3, S4).
//!   (The older `reach.rs` is plan 78's reading of one need and is not this; `subgoal::race::Reach` is arrival's question in its barest form and `ForwardWithPasses` asks through it.)
//!   `trait Reacher<G> { name; ask(game, state, side, budget) -> Reached }`. Kinds:
//!       `ByOrder`  LAMBDA SEARCH AS PUBLISHED (Thomsen 2000, definitions 1 and 2; the depth of section 3.1): the trees of order 0, 1, ... in turn; the first with value 1 is
//!                  `Found(order + 1)` (the paper's note 3: a tree of order n won means n + 1 moves the other side could have passed on), `proven: Yes` (theorem 1).
//!       `ForwardWithPasses`  ARRIVAL (`subgoal::race::free_distance_of_goal`: own moves, the other side passing between them): a least, `proven: No`.
//!       (to come: `backward`, regression over the graph's relations with no position made; `by_the_teacher`, in learning only.)
//!   `Trees`: the trees of lambda search themselves, for a caller that asks them directly (the learning's threat by order, `cs_learn::cycle::line::OfOrder`).
//!       `Trees::new(game, goal, attacker, fuse)`; `tree(n, state, d) -> Option<bool>` (the value of the tree of order n, the attacker to move, to d plies; None: the fuse);
//!       `below(n, state, d)` (has a tree of an order below n value 1). OURS, not the paper's: where the game gives no pass the other side must answer and the move is a threat;
//!       a move that ends the game is read by its outcome. Called by `ByOrder` and by `cs_learn`.
use crate::ledger::Judge;
pub use crate::subgoal::race::FreeDistance;
use crate::subgoal::race::free_distance_of_goal;
use crate::subgoal::Goal;
use cs_game::graph::Static;
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget { pub own_moves: u32, pub plies: u32, pub positions: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proven { Yes, No, NotSaid }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reached { pub least: FreeDistance, pub proven: Proven, pub ways: Vec<Vec<String>>, pub landmarks: Vec<String>, pub read: Vec<String>, pub positions: u64 }

pub trait Reacher<G: Game> {
    fn name(&self) -> &'static str;
    /// `side` is the side to move at `state`.
    fn ask(&self, game: &G, state: &G::State, side: Role, budget: &Budget) -> Reached;
}

/// Does this one move of the side to move at the state obtain the goal directly (the tree of order 0).
pub type OneMove<'a, G> = dyn Fn(&<G as Game>::State, &<G as Game>::Move) -> bool + 'a;

/// One reading of the trees of lambda search for one attacker. `left`: the positions that may still be made; `made`: those made.
/// PLAN 87: WHAT THE TREES HAVE ANSWERED, by (key of the position, order, plies): an answer held as a fact of the position. It holds for one goal and for questions whose attacker is the side to move at the root (then the attacker is to move at every position a tree is asked of, and the value is a function of the position).
/// A caller may keep it between questions (`Trees::holding`, `into_known`) so that an answer met again is not read again. The tree of order 0 does not read its plies beyond the first, so it is held under plies 1.
pub type Known = HashMap<(u64, u32, u32), bool>;

pub struct Trees<'a, G: Game> { game: &'a G, goal: &'a OneMove<'a, G>, attacker: Role, left: u64, pub made: u64, known: HashMap<(u64, u32, u32), bool> }

impl<'a, G: Game> Trees<'a, G> {
    pub fn new(game: &'a G, goal: &'a OneMove<'a, G>, attacker: Role, fuse: u64) -> Self { Trees { game, goal, attacker, left: fuse, made: 0, known: HashMap::new() } }
    /// PLAN 87: start from the answers already held (see `Known`).
    pub fn holding(mut self, known: Known) -> Self { self.known = known; self }
    /// PLAN 87: the answers held now, for the next question.
    pub fn into_known(self) -> Known { self.known }
    fn make(&mut self, s: &G::State, m: &G::Move) -> Option<G::State> { if self.left == 0 { return None; } self.left -= 1; self.made += 1; Some(self.game.apply(s, m)) }
    /// Is the game over at `s` in the attacker's favour (None: it is not over).
    fn over(&self, s: &G::State) -> Option<bool> { self.game.outcome(s).map(|o| o.iter().enumerate().all(|(r, x)| r == self.attacker || o[self.attacker] > *x)) }
    /// Has a tree of an order below `n`, searched to `d` plies, value 1 at `s` (the attacker to move). None: the fuse.
    pub fn below(&mut self, n: u32, s: &G::State, d: u32) -> Option<bool> { for i in 0..n { if self.tree(i, s, d)? { return Some(true); } } Some(false) }
    /// The value of the tree of order `n` at `s`, the attacker to move, searched to `d` plies. None: the fuse.
    pub fn tree(&mut self, n: u32, s: &G::State, d: u32) -> Option<bool> {
        let g = self.game;
        if d == 0 || g.outcome(s).is_some() { return Some(false); }
        let key = (g.key(s), n, if n == 0 { 1 } else { d });
        if let Some(v) = self.known.get(&key) { return Some(*v); }
        let moves = g.moves(s);
        if n == 0 { let v = moves.iter().any(|m| (self.goal)(s, m)); self.known.insert(key, v); return Some(v); }
        // the moves at depths 1 and 2 of this tree; what follows them is searched to d - 2
        let rest = d.saturating_sub(2);
        let mut value = false;
        'own: for m in &moves {
            let c = self.make(s, m)?;
            if let Some(won) = self.over(&c) { if won { value = true; break; } continue; }
            // a move of order n: the other side passing, a tree of a lower order has value 1 (no pass: the other side must answer)
            let threatens = match g.pass(&c) { None => true, Some(p) => self.below(n, &p, rest)? };
            if !threatens { continue; }
            // the other side's moves of order n are those after which no tree of a lower order has value 1; the attacker must have the tree after each
            for r in g.moves(&c) {
                let q = self.make(&c, &r)?;
                if let Some(won) = self.over(&q) { if won { continue; } continue 'own; }
                if self.below(n, &q, rest)? { continue; }
                if !self.tree(n, &q, rest)? { continue 'own; }
            }
            value = true;
            break;
        }
        self.known.insert(key, value);
        Some(value)
    }
}

/// Lambda search as a kind of the question. The goal is a test of one move.
pub struct ByOrder<G: Game> { pub goal: Box<dyn Fn(&G::State, &G::Move) -> bool + Send + Sync> }
impl<G: Game> Reacher<G> for ByOrder<G> {
    fn name(&self) -> &'static str { "by_order" }
    fn ask(&self, game: &G, state: &G::State, side: Role, budget: &Budget) -> Reached {
        let goal = |s: &G::State, m: &G::Move| (self.goal)(s, m);
        let mut t = Trees::new(game, &goal, side, budget.positions);
        let mut said = (FreeDistance::NotFound(budget.own_moves), Proven::No);
        for n in 0..budget.own_moves {
            match t.tree(n, state, budget.plies) { None => { said = (FreeDistance::NotFound(n), Proven::NotSaid); break; } Some(true) => { said = (FreeDistance::Found(n + 1), Proven::Yes); break; } Some(false) => {} }
        }
        Reached { least: said.0, proven: said.1, ways: vec![], landmarks: vec![], read: vec![], positions: t.made }
    }
}

/// Arrival as a kind of the question. The goal is a formula over the rows of the graph.
pub struct ForwardWithPasses<'a, J: Judge> { pub board: &'a Static, pub goal: Goal, pub judge: &'a J }
impl<G: Game + Placed, J: Judge> Reacher<G> for ForwardWithPasses<'_, J> {
    fn name(&self) -> &'static str { "forward_with_passes" }
    fn ask(&self, game: &G, state: &G::State, side: Role, budget: &Budget) -> Reached {
        let (least, proven) = match free_distance_of_goal(game, self.board, state, side, &self.goal, budget.own_moves, self.judge) { Ok(d) => (d, Proven::No), Err(_) => (FreeDistance::NotFound(0), Proven::NotSaid) };
        Reached { least, proven, ways: vec![], landmarks: vec![], read: vec![], positions: 0 }
    }
}
