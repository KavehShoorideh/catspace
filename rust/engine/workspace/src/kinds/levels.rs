//! PLAN 88 stage S8 (SYSTEM_SPEC 11, the blocks on the working space; the block "The calculated balance comes first", its owed "a proven stake for lines of two
//! moves and more (a tree for each level of worth)"). THE KINDS "BY LEVELS" OF THE DOOR `Producer`: A STAKE IS PROVEN BY A GOAL THAT NAMES IT. Game-free: they read
//! the `Game` trait and the door `Levels` they are handed; no object of any game is named here.
//!
//! WHAT THEY ARE. Lambda search as published (T. Thomsen, "Lambda-search in game trees, with application to Go", ICGA Journal 23 (2000), definitions 1 and 2), its
//! goals left boolean and read exactly as the producer by order reads them (`by_order::Scan` over `by_order::Reader` and `cs_tactics::reacher::Trees`, shared, not
//! copied), but read ONCE FOR EACH LEVEL OF WORTH: the door `Levels` gives, at the start of a decision, for the decision's position (today) and the producer's side,
//! the goals of each level in falling order of stake (`Level { stake, goal }`). A first move whose tree over the goal of level `w` has value 1 is a proof that the
//! side reaches that level, so the item it posts carries the level's stake, SET BY THE PRODUCER: `+stake` where the producer's side is the deciding side, `-stake`
//! elsewhere (the sign an item of another side carries). The kinds before (`by_order::ByOrderProducer`, `after_each::AfterEachMove`) post a line found with one
//! boolean goal and leave its stake to the door `Stake`, which prices the line played against a pass, not what was proven; they are kept under their names.
//! A first move found at a level is not posted again at that level or a lower one under the same move of the deciding side (a lower level holds wherever a higher
//! one does: a tree over a smaller goal set that has value 1 has it over a larger one), and it is passed over without being read there (`Scan::run_but`); it is
//! posted again only where a later reading finds it at a HIGHER level (a line of order 1 above the line of order 0 read before it), as a second item.
//!
//!   `AfterEachMoveByLevels` (the other side's lines AFTER EACH FIRST MOVE of the deciding side): for each legal move `m` of the deciding side, at the position after
//!               `m` (this side to move there), the first moves of this side found at each level, each posted UNDER `m` (`Item::under`: it takes part only in `m`'s
//!               column, where it comes true; the table holds its cell as calculated from the start); `line` is this side's moves from the position after `m` (the
//!               deciding side passing between), `end` the position at the end of it, as `AfterEachMove` writes them. Made for the deciding side it posts nothing.
//!   `ByOrderByLevels` (the deciding side's own lines AT THE ROOT): for each first move `x` of the deciding side, whether `x` is a first move of a tree over each
//!               level's goal; each found is posted UNDER `x` itself (so it takes part only in `x`'s column and comes true there, as an item found under a move
//!               does), its `line` the rest of the line after `x` (empty for a line of order 0, or where the game gives no pass after `x`), its `end` the position
//!               at the end of the whole line. Made for a side that is not deciding it posts nothing (the assembly wraps it in `InItsOwnDecision` as well).
//!
//! THE ORDER OF READING, CHOSEN AND SAID: for each move of the deciding side, the STAGES are read in rising order, a stage an order and a level: order 0 at every
//! level, highest first, then order 1 at every level, highest first (orders 0 to `limits.line_moves - 1`). The undirected `step` reads the lowest stage not yet read
//! under some move, under the first such move in the game's order (so order 0 at every level under every move comes before any order 1, the largest stake first);
//! `step_under(m)` reads under `m` only, stage after stage. A tree of order 0 makes no position (its goal is asked of each move) and is not counted against the
//! allowance; the positions after the first moves, the replies and those the trees make are. `unread(m)`: Some(the goal name the items carry) while some stage is
//! not read under `m`; `done`: every stage read under every move.
//! THE ORDER OF THE LEVELS WITHIN AN ORDER, A KIND (plan 88 stage S12; ledger row 159). KIND USED, THE LOWEST LEVEL FIRST: within an order the levels are read
//! from the lowest stake up, and a first move is read at a level only where it holds the level below within the orders read so far. This is exact: the goals of
//! the levels are nested (the door gives them so: a move that has the goal of a level has that of every lower one, the won end being inside them all), and a tree
//! over a smaller goal set that has value 1 has it over a larger one, so a first move that fails the lowest level fails every level and is read once. The items
//! found read to the end are the same; a first move that holds several levels is posted once for each, lowest first. KIND KEPT, THE HIGHEST LEVEL FIRST
//! (`highest_first()` on either producer; the paragraph above describes it): WHY NOT, every first move was read once for each level, and most hold none (read
//! 2026-12-17, 130 positions, one decision each: the positions read are printed by the test `the_position`).
//! WHAT IS KEPT, AND FOR HOW LONG: a level's goal is made from today (the decision's position), so what its trees answered holds for that decision only: the
//! answers (`Known`, one a level) are CLEARED at each `start`, and nothing carries from one decision to the next (the kinds before keep their `Known` across
//! decisions, their goal reading no root).
//! A move after which the game is over, or this side is not to move (a game of more than two sides), has nothing under it at any level.
//! It does NOT read a line of `limits.line_moves` own moves or more, a level the door does not give, or a reply of the deciding side after the line.
use super::by_order::{Reader, Scan};
use crate::doors::{Item, Level, Levels, Producer, Score, Step};
use crate::limits::Limits;
use cs_game::{Game, Role};
use cs_tactics::reacher::{Known, OneMove};
use std::sync::Arc;

/// Where the first moves of a column are read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Root {
    /// at the position after the deciding side's move, every first move of this side (`AfterEachMoveByLevels`)
    AfterEach,
    /// at the decision's position, the deciding side's move itself (`ByOrderByLevels`)
    AtTheRoot,
}

/// What has been read under each of the deciding side's moves (see the head): the moves, in the game's order (none where the producer posts nothing); for each,
/// the next stage not yet read (`stages` once every stage is), the position after it where made (`AfterEach`), the scan of the stage in progress where begun, and
/// each first move posted with the index of the highest level it was posted at (the levels in falling order, so the least index).
struct Progress<G: Game> { stages: u32, moves: Vec<G::Move>, next: Vec<u32>, after: Vec<Option<G::State>>, scans: Vec<Option<Scan<G>>>, posted: Vec<Vec<(G::Move, usize)>> }

impl<G: Game> Progress<G> {
    fn empty() -> Self { Progress { stages: 0, moves: vec![], next: vec![], after: vec![], scans: vec![], posted: vec![] } }
    /// Every move read at every stage (at once where there is no move).
    fn done(&self) -> bool { self.next.iter().all(|x| *x >= self.stages) }
    /// The index of `m` among the moves, where it is one.
    fn index(&self, m: &G::Move) -> Option<usize> { self.moves.iter().position(|x| x == m) }
    /// Some stage is not yet read under `moves[k]`.
    fn open(&self, k: usize) -> bool { self.next[k] < self.stages }
    /// The move the undirected reading reads next: the lowest stage not yet read under some move, the first such move in the game's order.
    fn lowest(&self) -> Option<usize> { (0..self.moves.len()).filter(|k| self.open(*k)).min_by_key(|k| (self.next[*k], *k)) }
}

/// THE BODY THE TWO KINDS SHARE (see the head).
struct ByLevels<'a, G: Game> {
    name: &'static str,
    goal_name: String,
    side: Role,
    orders: u32,
    root: Root,
    door: Arc<dyn Levels<G> + 'a>,
    /// the levels of this decision, made at `start` from today
    levels: Vec<Level<G>>,
    /// what the trees answered, one for each level, cleared at `start`
    known: Vec<Known>,
    deciding: Role,
    progress: Progress<G>,
    /// the kind of the order of the levels within an order (see the head)
    lowest_first: bool,
}

impl<'a, G: Game> ByLevels<'a, G> {
    fn new(name: &'static str, goal_name: &str, door: Arc<dyn Levels<G> + 'a>, side: Role, root: Root, l: &Limits) -> Self {
        ByLevels { name, goal_name: goal_name.to_string(), side, orders: l.line_moves, root, door, levels: vec![], known: vec![], deciding: side, progress: Progress::empty(), lowest_first: true }
    }

    fn start(&mut self, g: &G, s: &G::State, deciding: Role) {
        self.deciding = deciding;
        // the levels of this decision, from today; what the trees of another decision answered is not kept (see the head)
        self.levels = self.door.of(g, s, self.side);
        self.known = self.levels.iter().map(|_| Known::new()).collect();
        let posts = match self.root { Root::AfterEach => self.side != deciding, Root::AtTheRoot => self.side == deciding };
        let moves = if posts && g.outcome(s).is_none() { g.moves(s) } else { vec![] };
        let n = moves.len();
        self.progress = Progress { stages: self.orders * self.levels.len() as u32, moves, next: vec![0; n], after: vec![None; n], scans: (0..n).map(|_| None).collect(), posted: vec![vec![]; n] };
    }

    /// Read the next stage under `moves[k]` with at most `left` positions, each item found written into `items`. Hands back whether that stage was finished under
    /// it (its next stage moved on; false where the allowance ran out first, the scan in progress kept) and the positions read.
    fn read_one(&mut self, g: &G, s: &G::State, k: usize, left: u64, items: &mut Vec<Item<G>>) -> (bool, u64) {
        let ByLevels { name, goal_name, side, root, levels, known, deciding, progress: p, lowest_first, .. } = self;
        let lowest_first = *lowest_first;
        let n = levels.len() as u32;
        let stage = p.next[k];
        // the levels are held in falling order of stake: the lowest first reads the last index first
        let (order, li) = (stage / n, if lowest_first { (n - 1 - stage % n) as usize } else { (stage % n) as usize });
        let last = levels.len() - 1;
        let level = &levels[li];
        let goal: &OneMove<G> = &*level.goal;
        let mut r = Reader { g, goal, attacker: *side, left, made: 0, known: std::mem::take(&mut known[li]) };
        let finished = 'read: {
            if p.scans[k].is_none() {
                let (at, firsts) = match root {
                    Root::AtTheRoot => (s.clone(), vec![p.moves[k].clone()]),
                    Root::AfterEach => {
                        if p.after[k].is_none() {
                            let Some(c) = r.make(s, &p.moves[k]) else { break 'read false };
                            // a move after which the game is over, or this side is not to move: nothing under it at any level
                            if g.outcome(&c).is_some() || g.turn(&c) != *side { p.next[k] = p.stages; break 'read true; }
                            p.after[k] = Some(c);
                        }
                        let Some(c) = p.after[k].clone() else { break 'read false };
                        let firsts = g.moves(&c);
                        (c, firsts)
                    }
                };
                p.scans[k] = Some(Scan::over(at, firsts));
            }
            let Some(scan) = p.scans[k].as_mut() else { break 'read false };
            let posted = &p.posted[k];
            // a first move posted at this level or a higher one under this move: its answer here is known, it is not read again
            // the lowest first: above the lowest level, a first move not posted at the level below (within the orders read so far) cannot hold this one
            let skip = |x: &G::Move| {
                let at = posted.iter().find(|(y, _)| y == x).map(|(_, at)| *at);
                at.is_some_and(|at| at <= li) || (lowest_first && li < last && !at.is_some_and(|at| at <= li + 1))
            };
            let mut found = vec![];
            scan.run_but(&mut r, order, order + 1, &skip, &mut found);
            let stake: Score = if *side == *deciding { level.stake } else { -level.stake };
            let m = &p.moves[k];
            for (line, end) in found {
                let Some(x) = line.first().cloned() else { continue };
                match p.posted[k].iter_mut().find(|(y, _)| *y == x) { Some(e) => e.1 = e.1.min(li), None => p.posted[k].push((x, li)) }
                // after each move: the line from the position after `m`; at the root: the line after its first move, which is `m` itself
                // how soon: a first move of a tree of order n reaches the goal in n + 1 moves of the side. NOT the length of the line written, which names at most
                // two moves whatever the order (traced 2026-12-17: a won end three moves off stood as one move off, above a won end in two, turn after turn)
                let soon = order + 1;
                let line = match root { Root::AfterEach => line, Root::AtTheRoot => line[1..].to_vec() };
                items.push(Item { id: 0, at: g.key(s), side: *side, line, end, goal: goal_name.clone(), now: vec![], then: vec![], stake: Some(stake), from: *name, under: Some(m.clone()), soon });
            }
            if !scan.done() { break 'read false; }
            p.scans[k] = None;
            p.next[k] += 1;
            true
        };
        known[li] = std::mem::take(&mut r.known);
        (finished, r.made)
    }

    /// One step of at most `allowance` positions: `which` names the move to read under next (None: this step reads no more), until it says None or the allowance
    /// runs out.
    fn read(&mut self, g: &G, s: &G::State, allowance: u64, which: impl Fn(&Progress<G>) -> Option<usize>) -> Step<G> {
        if self.progress.done() { return Step { items: vec![], spent: 0, done: true }; }
        let (mut left, mut spent, mut items) = (allowance, 0u64, vec![]);
        while let Some(k) = which(&self.progress) {
            let (finished, made) = self.read_one(g, s, k, left, &mut items);
            left = left.saturating_sub(made);
            spent = spent.saturating_add(made);
            if !finished { break; }
        }
        Step { items, spent, done: self.progress.done() }
    }

    fn unread(&self, m: &G::Move) -> Option<&str> { self.progress.index(m).filter(|k| self.progress.open(*k)).map(|_| self.goal_name.as_str()) }

    fn step_under(&mut self, g: &G, s: &G::State, m: &G::Move, allowance: u64) -> Step<G> {
        let Some(k) = self.progress.index(m) else { return Step { items: vec![], spent: 0, done: self.progress.done() } };
        self.read(g, s, allowance, move |p: &Progress<G>| p.open(k).then_some(k))
    }
}

/// THE OTHER SIDE'S LINES AFTER EACH FIRST MOVE OF THE DECIDING SIDE, BY LEVELS OF WORTH (see the head).
pub struct AfterEachMoveByLevels<'a, G: Game>(ByLevels<'a, G>);

impl<'a, G: Game> AfterEachMoveByLevels<'a, G> {
    /// `name`: the producer's name (an item's `from`); `goal_name`: the item's `goal`; `levels`: the door of the levels; `side`: the side it works for (not the
    /// deciding side, else it posts nothing).
    pub fn new(name: &'static str, goal_name: &str, levels: Arc<dyn Levels<G> + 'a>, side: Role, l: &Limits) -> Self { AfterEachMoveByLevels(ByLevels::new(name, goal_name, levels, side, Root::AfterEach, l)) }
    /// The kind kept of the order of the levels (see the head).
    pub fn highest_first(mut self) -> Self { self.0.lowest_first = false; self }
}

impl<G: Game> Producer<G> for AfterEachMoveByLevels<'_, G> {
    fn name(&self) -> &'static str { self.0.name }
    fn start(&mut self, g: &G, s: &G::State, deciding: Role) { self.0.start(g, s, deciding) }
    /// The undirected reading (see the head).
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> { self.0.read(g, s, allowance, Progress::lowest) }
    fn side(&self) -> Option<Role> { Some(self.0.side) }
    fn unread(&self, m: &G::Move) -> Option<&str> { self.0.unread(m) }
    /// Under `m` only, stage after stage, until every stage is read under it or the allowance is out; a move that is not one of the deciding side's reads nothing.
    fn step_under(&mut self, g: &G, s: &G::State, m: &G::Move, allowance: u64) -> Step<G> { self.0.step_under(g, s, m, allowance) }
}

/// THE DECIDING SIDE'S OWN LINES AT THE ROOT, BY LEVELS OF WORTH (see the head).
pub struct ByOrderByLevels<'a, G: Game>(ByLevels<'a, G>);

impl<'a, G: Game> ByOrderByLevels<'a, G> {
    /// `name`: the producer's name (an item's `from`); `goal_name`: the item's `goal`; `levels`: the door of the levels; `side`: the side it works for (the deciding
    /// side, else it posts nothing).
    pub fn new(name: &'static str, goal_name: &str, levels: Arc<dyn Levels<G> + 'a>, side: Role, l: &Limits) -> Self { ByOrderByLevels(ByLevels::new(name, goal_name, levels, side, Root::AtTheRoot, l)) }
    /// The kind kept of the order of the levels (see the head).
    pub fn highest_first(mut self) -> Self { self.0.lowest_first = false; self }
}

impl<G: Game> Producer<G> for ByOrderByLevels<'_, G> {
    fn name(&self) -> &'static str { self.0.name }
    fn start(&mut self, g: &G, s: &G::State, deciding: Role) { self.0.start(g, s, deciding) }
    /// The undirected reading (see the head).
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G> { self.0.read(g, s, allowance, Progress::lowest) }
    fn side(&self) -> Option<Role> { Some(self.0.side) }
    fn unread(&self, m: &G::Move) -> Option<&str> { self.0.unread(m) }
    /// `m` only, stage after stage, until every stage is read for it or the allowance is out; a move that is not one of the deciding side's reads nothing.
    fn step_under(&mut self, g: &G, s: &G::State, m: &G::Move, allowance: u64) -> Step<G> { self.0.step_under(g, s, m, allowance) }
}
