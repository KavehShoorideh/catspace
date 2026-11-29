//! PLAN 79.64 PARTS A AND B, LAYER 4: THE OUTCOME AS A GOAL OF THE SOUND READING, AND ITS PROOF TREE (SYSTEM_SPEC 11 block "An exact frame is read off a proof"; ledger rows 64, 36; piece: the fact engine's exact frames over layer 4's tactical reasoner; sleep only).
//! Game-free: it names no object of a game; amounts come from the caller, which takes them from a record of layer 3, and a reading is asked by the name the caller gives it.
//!
//! INTERFACE (written before the bodies).
//!   `Amounts { readings, name, side }`   the caller's handle on layer 3: the reading named `name` of `readings` is asked for `side`; `delta(game, state, root)` is the reading at `state` less its value at `root` (None: the reading cannot answer, a gap).
//!   `prove(&Settings) -> Proved<S>`      THE QUESTION: the asker (`side`, to move at `state`) wants the reading to have risen by at least an amount over `root_value`. The goals are the amounts, ascending (the caller lists them from the smallest worth in the record upward);
//!                                        ONE tree of `reach` serves them all (`reach::read_inner` with a `Rising`; HELD there as for a pattern: the asker to move or the game over, so a unit won and given back counts at its worth). The answer is the largest amount reached within the depth read in full:
//!       `Proved::Reached { index, amount, plies, tree, nodes }`   `tree` is the proof (part B), `plies` what it needs;
//!       `Proved::Out { depth }`                       every line of that many plies read, none reaches the smallest amount (a statement of that depth only);
//!       `Proved::Unsettled { depth }`                  the budget cut the reading before any amount was reached: a gap, never a verdict. A tree that could not be completed inside its own budget is `Proved::Gap`.
//!   `Node<S>`                            THE PROOF TREE (part B): the position (`state`), the plies the proof has left there, and its `body`:
//!       `Body::Held`                                   the goal holds at the position (the asker to move, or the game over);
//!       `Body::Own { name, from, to, below }`          the asker's move at its position (the first that the reading finds reaches the goal) and the node of the position it makes;
//!       `Body::Replies(Vec<Reply<S>>)`                 EVERY legal reply of the other side, each with the node below it (the reading read every move; a reply that did not reach the goal would have made the parent not reached).
//!   Called by: `exact` (the support read off this tree), the harness tests/exact_79_64.rs and the gate. `reach::read` and `ask` are not changed: `read` is `read_inner(a, None)`.
use crate::ledger::Judge;
use crate::reach::{read_inner, Ask, Outcome, Rising, Tree};
use cs_base::choice::fold::Node as _;
use cs_base::choice::walk::{Ask as Open, Cut, Out};
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::names::Place;
use cs_value::readings::Readings;

const NONE: u8 = u8::MAX;

/// The handle on a reading of layer 3 chosen by name.
pub struct Amounts<'a, G: Game> { pub readings: &'a Readings<G>, pub name: &'a str, pub side: Role }

impl<'a, G: Game> Amounts<'a, G> {
    /// The reading's first number at `state` for the side asked, None when the reading cannot answer.
    pub fn value(&self, game: &G, state: &G::State) -> Option<f64> {
        self.readings.ask(self.name, &cs_value::Question { game, state, side: self.side }).answer.ok().and_then(|a| a.rank.first().copied())
    }
    pub fn delta(&self, game: &G, state: &G::State, root: f64) -> Option<f64> { self.value(game, state).map(|v| v - root) }
}

/// One reply of the other side and the proof below it.
#[derive(Debug, Clone)]
pub struct Reply<S> { pub name: String, pub from: Place, pub to: Place, pub below: Node<S> }

#[derive(Debug, Clone)]
pub enum Body<S> {
    Held,
    Own { name: String, from: Place, to: Place, below: Box<Node<S>> },
    Replies(Vec<Reply<S>>),
}

#[derive(Debug, Clone)]
pub struct Node<S> { pub state: S, pub plies: i32, pub body: Body<S> }

impl<S> Node<S> {
    /// How many positions of the tree where the other side replies, and how many replies they hold in all.
    pub fn reply_positions(&self) -> (usize, usize) {
        match &self.body {
            Body::Held => (0, 0),
            Body::Own { below, .. } => below.reply_positions(),
            Body::Replies(rs) => { let mut t = (1, rs.len()); for r in rs { let b = r.below.reply_positions(); t.0 += b.0; t.1 += b.1; } t }
        }
    }
}

/// What a question of this kind answers.
pub enum Proved<S> {
    Reached { index: usize, amount: f64, plies: i32, tree: Node<S>, nodes: u64 },
    Out { depth: i32 },
    Unsettled { depth: i32 },
    /// the reading reached an amount but the tree could not be completed inside its own budget (or met a repeat on its line)
    Gap { index: usize, amount: f64, plies: i32 },
}

/// Why a tree was not completed.
#[derive(Debug)]
enum Fail { Cut, Repeat }

/// What a call settles: the game, the board, the position, the asker, the amounts (ascending), the budget of the reading and the budget of the tree beside it, the deepest depth in plies, and the history.
pub struct Settings<'a, G: Game + Placed, J: Judge> {
    pub game: &'a G,
    pub board: &'a cs_game::graph::Static,
    pub state: &'a G::State,
    pub judge: &'a J,
    pub side: Role,
    pub amounts: Vec<f64>,
    pub root_value: f64,
    pub read: &'a Readings<G>,
    pub name: &'a str,
    pub nodes: u64,
    pub tree_nodes: u64,
    pub max_depth: i32,
    pub history: std::sync::Arc<cs_rep::history::Seen>,
}

/// THE QUESTION (see the header). The root's value is `root_value`: the amounts are read over it, and a call asked fresh at a later position says the same root so that the goal is the same goal.
pub fn prove<G: Game + Placed, J: Judge>(s: &Settings<G, J>) -> Proved<G::State> {
    let am = Amounts { readings: s.read, name: s.name, side: s.side };
    let (game, root) = (s.game, s.root_value);
    let rising = Rising::<G> { delta: Box::new(move |st: &G::State| am.delta(game, st, root)), at_least: s.amounts.clone() };
    let a = Ask { game: s.game, board: s.board, state: s.state, judge: s.judge, side: s.side, goals: &[], nodes: s.nodes, seconds: None, max_depth: s.max_depth, history: s.history.clone(), narrow: crate::reach::NARROWED };
    let (read, mut t) = read_inner(&a, Some(rising));
    let top = (0..s.amounts.len()).rev().find(|&j| matches!(read.outcomes[j], Outcome::Reached(_)));
    let Some(j) = top else {
        return match read.outcomes.first() {
            Some(Outcome::Unsettled { depth }) => Proved::Unsettled { depth: *depth },
            Some(Outcome::Out { depth }) => Proved::Out { depth: *depth },
            _ => Proved::Out { depth: read.depth },
        };
    };
    let Outcome::Reached(line) = &read.outcomes[j] else { unreachable!() };
    let plies = line.plies;
    t.w.steer.fuse = t.w.steer.nodes.saturating_add(s.tree_nodes);
    match build(&mut t, j, plies as u8) {
        Ok(tree) => Proved::Reached { index: j, amount: s.amounts[j], plies, tree, nodes: t.w.steer.nodes },
        Err(_) => Proved::Gap { index: j, amount: s.amounts[j], plies },
    }
}

/// THE JUDGE'S QUESTION (plan 79.64 part F): the goal asked fresh at a position, nothing else kept: reached within the depth, not reached with every line of the depth read (WRONG when a claim said it holds), or cut by the budget (a GAP, never counted either way).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fresh { Stood(i32), Wrong(i32), Gap }

/// `Settings` with one amount: asked fresh (the table is new, the history the one given).
pub fn fresh<G: Game + Placed, J: Judge>(s: &Settings<G, J>) -> Fresh {
    let am = Amounts { readings: s.read, name: s.name, side: s.side };
    let (game, root) = (s.game, s.root_value);
    let rising = Rising::<G> { delta: Box::new(move |st: &G::State| am.delta(game, st, root)), at_least: s.amounts.clone() };
    let a = Ask { game: s.game, board: s.board, state: s.state, judge: s.judge, side: s.side, goals: &[], nodes: s.nodes, seconds: None, max_depth: s.max_depth, history: s.history.clone(), narrow: crate::reach::NARROWED };
    let (read, _t) = read_inner(&a, Some(rising));
    match read.outcomes.first() {
        Some(Outcome::Reached(l)) => Fresh::Stood(l.plies),
        Some(Outcome::Out { .. }) => Fresh::Wrong(read.depth),
        _ => Fresh::Gap,
    }
}

/// The proof of goal `gi` at the position the tree is at, `left` plies to spend (the goal is known to be reached within them). The walk is left where it was.
fn build<G: Game + Placed, J: Judge>(t: &mut Tree<G, J>, gi: usize, left: u8) -> Result<Node<G::State>, Fail> {
    let one = 1u64 << gi;
    let state = t.w.space.top().state.clone();
    let bound = t.w.space.bound();
    let held = t.w.space.held_of(&state, bound);
    if held & one != 0 { return Ok(Node { state, plies: 0, body: Body::Held }); }
    if left == 0 { return Err(Fail::Repeat); }
    let (g, me) = (t.w.space.g, t.w.space.me);
    let own = g.mover(&state) == Some(me);
    let key = t.w.space.top().key;
    t.w.line_push(key);
    let moves = g.moves(&state);
    let mut result: Result<Body<G::State>, Fail> = Err(Fail::Repeat);
    if own {
        for m in moves {
            let mut sub = Out::<u8>::none();
            let before = t.w.taint;
            t.w.space.enter(&m);
            let r = t.w.go(left - 1, Open { strict: one, loose: 0 }, true, true, &mut sub);
            t.w.taint = before;
            if let Err(Cut) = r { t.w.space.leave(); result = Err(Fail::Cut); break; }
            if sub.strict[gi] != NONE {
                let (from, to) = g.move_ends(&state, &m);
                let name = g.move_name(&state, &m);
                let below = build(t, gi, sub.strict[gi]);
                t.w.space.leave();
                result = below.map(|b| Body::Own { name, from, to, below: Box::new(b) });
                break;
            }
            t.w.space.leave();
        }
    } else {
        let mut replies = vec![];
        let mut failed = None;
        for m in moves {
            let mut sub = Out::<u8>::none();
            let before = t.w.taint;
            t.w.space.enter(&m);
            let r = t.w.go(left - 1, Open { strict: one, loose: 0 }, true, false, &mut sub);
            t.w.taint = before;
            if let Err(Cut) = r { t.w.space.leave(); failed = Some(Fail::Cut); break; }
            if sub.strict[gi] == NONE { t.w.space.leave(); failed = Some(Fail::Repeat); break; }
            let (from, to) = g.move_ends(&state, &m);
            let name = g.move_name(&state, &m);
            let below = build(t, gi, sub.strict[gi]);
            t.w.space.leave();
            match below { Ok(b) => replies.push(Reply { name, from, to, below: b }), Err(e) => { failed = Some(e); break; } }
        }
        result = match failed { Some(e) => Err(e), None => Ok(Body::Replies(replies)) };
    }
    t.w.line_pop();
    result.map(|body| Node { state, plies: left as i32, body })
}
