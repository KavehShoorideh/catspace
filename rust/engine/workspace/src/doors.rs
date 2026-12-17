//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 141 to 145). THE DOORS OF THE WORKING SPACE: every type that crosses between two pieces, and every interface a kind slots
//! in behind. Nothing here has a body that decides anything. The pieces talk only through these.
//!
//! THE BONES (Kaveh 2026-12-16): (1) the table of near items for both sides; (2) one estimate of win, draw, loss for a move; (3) the controller with its stop; (4) a simple rule for time.
//! AN ITEM is a concrete line with a stake, made by calculation, held in the table. A SENSE is a number about the whole position, estimated, read by the controller beside the table.
//! THE UNIT OF COMPUTATION is a question asked of an item ("if we play this first move, does the item come true?"); a cell of the table is the answer, with how it was got.
//! TIME is counted in positions read, never in seconds, so that two runs of one position give the same lines; the driver of a real game turns its clock into positions by a measured rate.
//!
//! WHO CALLS WHAT: the controller (`controller::decide`) steps the producers, which post items; it asks the calculator about a cell; it asks the estimate for the spread of a move given what stands
//! in that move's column; it asks the clock what the next slice of thought risks; it reads the aim to turn a spread into a score; it asks the door `Unread` what stands in a column
//! a producer has not finished reading under (plan 88, the repair of the unread column). A producer, a calculator, an estimate, a sense, a clock, an aim and a kind of `Unread`
//! never call one another. PLAN 88 stage S8 (a stake is proven by a goal that names it): the door `Levels` gives, for a position and a side, the goals of each level
//! of worth with the stake each proves; the assembly makes a kind of it and hands it to the producers by levels, which ask it once at the start of a decision.

use cs_game::{Game, Role};

/// The expected worth of the game's outcome for the deciding side under the aim, from 0 (the worst outcome) to 1 (the best).
pub type Score = f64;

/// A spread over the three classes of outcome for the deciding side; the three sum to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wdl { pub win: f64, pub draw: f64, pub loss: f64 }

/// How an answer was got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How { Calculated, Estimated, NotAsked }

/// The answer to one question about an item: the chance that the item comes true lies between `low` and `high`. A calculation that finished gives 0 and 0 or 1 and 1; one that ran out of its
/// allowance gives 0 and 1 with what it spent; a cell not yet asked is 0 and 1 with nothing spent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Answer { pub low: f64, pub high: f64, pub how: How, pub spent: u64 }

/// AN ITEM: a line that one side can play toward a goal, found at one position. `side` is the side that gains if it comes true: an item of the deciding side is an opportunity, an item of another
/// side is a threat. `line` is in order of play from the position `at`, for a threat as it would go if the deciding side passed or played beside the point; it may hold only the item's side's
/// moves (the other side passing between, as a search by order reads it) or the other side's replies as well (the kind `ends` since plan 88 stage S2). `end` is the position the line reaches.
/// `now` and `then` are the facts that hold today and at the end, as the door `Facts` words them. `stake` is how much the item changes the game for the deciding side, filled by the
/// controller through the door `Stake` in that kind's unit (None until asked); the table is ordered by its size. PLAN 88 stage S8: a producer may set it itself
/// (the producers by levels set the stake of the level proven, in the unit of the stakes); the controller then keeps it (`controller::fill`).
/// `under` (plan 88 stage S2b; SYSTEM_SPEC 11, the blocks on the working space; ledger rows 147 and 150): None for an item found at the position as it stands;
/// Some(m) for an item FOUND UNDER THIS FIRST MOVE `m` OF THE DECIDING SIDE: its `line` is played from the position after `m`, the item takes part only in
/// `m`'s column, and its answer there is already calculated (it comes true), so no calculator is asked of it.
pub struct Item<G: Game> {
    pub id: u32,
    pub at: u64,
    pub side: Role,
    pub line: Vec<G::Move>,
    pub end: G::State,
    pub goal: String,
    pub now: Vec<String>,
    pub then: Vec<String>,
    pub stake: Option<Score>,
    pub from: &'static str,
    pub under: Option<G::Move>,
    /// HOW SOON (plan 88 stage S11; ledger row 158): the moves of the item's own side until its goal comes true, the move it stands under counted where that
    /// move is its side's. Set by the producer, which alone knows what its `line` holds: the producers by levels set the order of the tree plus one; the
    /// producers kept (`by_order`, `after_each`) set the length of the line they write, which is right for orders 0 and 1 only.
    pub soon: u32,
}

/// THE TABLE: the items down the side, the deciding side's candidate first moves across; `cells[i][j]` answers "if we play `moves[j]`, does `items[i]` come true?".
pub struct Table<G: Game> { pub items: Vec<Item<G>>, pub moves: Vec<G::Move>, pub cells: Vec<Vec<Answer>> }

// A copy of an item and of a table (plan 88 stage S2c: the learning finishes a copy of a decision's table). Written out rather than derived: the derive would ask
// the game itself to be `Clone`, where only its positions and moves are copied (and `Game` already asks those to be).
impl<G: Game> Clone for Item<G> {
    fn clone(&self) -> Self {
        Item { id: self.id, at: self.at, side: self.side, line: self.line.clone(), end: self.end.clone(), goal: self.goal.clone(), now: self.now.clone(), then: self.then.clone(), stake: self.stake, from: self.from, under: self.under.clone(), soon: self.soon }
    }
}
impl<G: Game> Clone for Table<G> {
    fn clone(&self) -> Self { Table { items: self.items.clone(), moves: self.moves.clone(), cells: self.cells.clone() } }
}

/// What one step of a producer hands back: the items it found, the positions it read, and whether it has nothing more to look for at this position.
pub struct Step<G: Game> { pub items: Vec<Item<G>>, pub spent: u64, pub done: bool }

/// THE DOOR OF A PRODUCER. A producer finds items at a position. It is a task that is stepped: `start` is called once for a decision, then `step` as often as the controller chooses, each time with
/// an allowance of positions. The same reasoning is asked for every side (2026-12-07): a producer is made for a side, and the assembly makes one for each.
/// WHAT IS NOT YET READ UNDER A MOVE (plan 88, the repair of the unread column; SYSTEM_SPEC 11, the blocks on the working space): a producer that finds items UNDER
/// one first move of the deciding side (`Item::under`) says, through `unread`, under which moves it has not finished reading, and can be stepped under one move
/// first (`step_under`), so that the controller can read where an answer could change the move held. A producer that says nothing of the sort keeps the three
/// defaults: it works for no side it names, nothing is unread, and a step under a move is its ordinary step.
pub trait Producer<G: Game> {
    fn name(&self) -> &'static str;
    fn start(&mut self, g: &G, s: &G::State, deciding: Role);
    fn step(&mut self, g: &G, s: &G::State, allowance: u64) -> Step<G>;
    /// The side whose items it posts (the side it was made for); None where it does not say.
    fn side(&self) -> Option<Role> { None }
    /// Some(the goal name its items carry) where a further step could still post an item UNDER the deciding side's first move `m` (it has not finished reading under
    /// `m`); None otherwise. Asked after `start`.
    fn unread(&self, _m: &G::Move) -> Option<&str> { None }
    /// A step that reads under the deciding side's first move `m` first, with at most `allowance` positions.
    fn step_under(&mut self, g: &G, s: &G::State, _m: &G::Move, allowance: u64) -> Step<G> { self.step(g, s, allowance) }
}

/// THE DOOR OF THE CALCULATOR. It answers one cell: if the deciding side plays `m` at `s`, does `item` come true? `asks` says whether the question has any sense for that move (an opportunity is
/// asked only under its own first move; an item found under one first move, `Item::under`, is never asked: the table holds its answer from the start). `cost` is the positions the next asking is expected to read. An asking that runs out of `allowance` answers 0 and 1 and may be asked again with more;
/// what it learned is kept by the calculator, keyed by the position, so nothing is read twice.
pub trait Calculator<G: Game> {
    fn name(&self) -> &'static str;
    fn asks(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> bool;
    fn cost(&self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move) -> u64;
    fn ask(&mut self, g: &G, s: &G::State, item: &Item<G>, m: &G::Move, allowance: u64) -> Answer;
}

/// THE DOOR OF THE FACTS OF A POSITION, as rows of text, for the `now` and `then` of an item. The fact language lives in the learning; this crate only carries what it is handed.
pub trait Facts<G: Game> {
    fn of(&self, g: &G, s: &G::State, deciding: Role) -> Vec<String>;
}

/// What stands in one move's column, handed to the estimate: an item's goal, whether it is the deciding side's, its stake if asked, and the chance it comes true under that move.
#[derive(Debug, Clone, PartialEq)]
pub struct Standing { pub goal: String, pub ours: bool, pub stake: Option<Score>, pub chance: f64, pub how: How, pub soon: u32 }

/// THE DOOR OF A SENSE: one named number about the whole position, with its unit. Senses plug in; the gate of section 9 decides by a printed table which earn a place.
pub trait Sense<G: Game> {
    fn name(&self) -> &'static str;
    fn unit(&self) -> &'static str;
    fn read(&self, g: &G, s: &G::State, deciding: Role, table: &Table<G>) -> f64;
}

/// THE DOOR OF THE ESTIMATE: the spread of win, draw, loss for the deciding side. `of_move` is asked for a candidate first move with what stands in its column and what the senses read;
/// `of_state` is asked of a position alone (the end of an item's line, for its stake). The estimate is fitted in the learning over facts and is readable; no network.
pub trait Estimate<G: Game> {
    fn name(&self) -> &'static str;
    fn of_move(&self, g: &G, s: &G::State, deciding: Role, m: &G::Move, standing: &[Standing], senses: &[(&'static str, f64)]) -> Wdl;
    fn of_state(&self, g: &G, s: &G::State, deciding: Role) -> Wdl;
}

/// THE DOOR OF THE AIM (ledger row 114): what the deciding side plays for, as the worth of a spread. Only the kind "to win" is built.
pub trait Aim {
    fn name(&self) -> &'static str;
    fn worth(&self, spread: &Wdl) -> Score;
}

/// Time, in positions read: what the deciding side has left for the game, what this decision has spent, and the own moves it has played in the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Time { pub left: u64, pub spent: u64, pub played: u32 }

/// THE DOOR OF THE CLOCK: the score the deciding side is expected to lose later by spending `slice` more positions now. A simple published rule first; learned last.
pub trait Clock<G: Game> {
    fn name(&self) -> &'static str;
    fn risk(&self, g: &G, s: &G::State, time: &Time, slice: u64) -> Score;
}

/// THE DOOR OF THE STAKE OF AN ITEM (Kaveh 2026-12-16: a change of how a piece does its job is a kind behind a door): how much the item changes the game for the
/// deciding side if it comes true, from the position today and the position at the end of the item's line; above 0 is good for the deciding side. `unit` says
/// what the number is in. WHO CALLS IT: the controller, once for each item when it enters the table. The estimate and the aim are handed in for a kind that reads them.
pub trait Stake<G: Game> {
    fn name(&self) -> &'static str;
    fn unit(&self) -> &'static str;
    fn of(&self, g: &G, now: &G::State, end: &G::State, deciding: Role, estimate: &dyn Estimate<G>, aim: &dyn Aim) -> Option<f64>;
}

/// THE GOAL OF ONE MOVE (the goal door of lambda search's trees, Thomsen 2000): does this move of the side to move at the state have the goal. It owns what it
/// reads (Send and Sync), so a producer may hold it across steps. (Plan 88 stage S8: moved here from `kinds::by_order`, which still names it, because the door
/// `Levels` hands one out.)
pub type Goal<G> = Box<dyn Fn(&<G as Game>::State, &<G as Game>::Move) -> bool + Send + Sync>;

/// ONE LEVEL OF WORTH (plan 88 stage S8; SYSTEM_SPEC 11, the blocks on the working space): `goal` is a goal of one move that a side has where its line reaches
/// the level, and `stake` is what reaching it is worth, in the unit of the stakes of the items (positive; the top level's is the assembly's top worth, above
/// every count of units). A tree of lambda search over `goal` that has value 1 proves the stake.
pub struct Level<G: Game> { pub stake: Score, pub goal: Goal<G> }

/// THE DOOR OF THE LEVELS OF WORTH (plan 88 stage S8: a stake is proven by a goal that names it; SYSTEM_SPEC 11, the blocks on the working space). `of` is asked
/// for a position `root` (the decision's position, today) and a side: the levels of that side, in falling order of stake, each a goal of one move made for
/// that root and that side (a goal may read what stands at the root, so the levels of one root are not the levels of another). WHO CALLS IT: the producers by
/// levels (`kinds::levels`), once at the start of each decision. The kinds: in the learning, which knows the game's table of worths.
pub trait Levels<G: Game> {
    fn name(&self) -> &'static str;
    fn of(&self, g: &G, root: &G::State, side: Role) -> Vec<Level<G>>;
}

/// THE DOOR OF WHAT AN UNREAD COLUMN HOLDS (plan 88, the repair of the unread column; SYSTEM_SPEC 11, the blocks on the working space; Kaveh 2026-12-16: a change
/// of how a piece does its job is a kind behind a door): what the controller takes a move's column to hold while a producer has not finished reading under that
/// move. `stands` is asked for a producer of side `side` whose `Producer::unread(m)` is Some(`goal`): Some(a standing), or None (nothing is added). A standing of
/// another side's (`ours` false) is added to the column's list taken AGAINST us, the list behind the low; plan 88 stage S8: a standing of the deciding side's
/// (`ours` true) is added to the list taken FOR us, the list behind the high. WHO CALLS IT: the controller, for each column and each producer unread under its
/// move, each time it reads the ranges. The kinds: `crate::unread`.
pub trait Unread<G: Game> {
    fn name(&self) -> &'static str;
    fn stands(&self, g: &G, s: &G::State, deciding: Role, side: Role, goal: &str) -> Option<Standing>;
    /// PLAN 88 stage S10 (SYSTEM_SPEC 11, the block "At the clock the move is chosen by what is known"; ledger row 157): when the CLOCK stops the decision, is
    /// the move still chosen with what stands for the unread counted (true: the build before, the default), or by what is known alone (false).
    fn at_the_clock(&self) -> bool { true }
}

/// A move's score lies between `low` and `high`: the estimate read with every unanswered cell of its column taken against us, and with every one taken for us. Where
/// a producer has not finished reading under the move, the low is also read with what the door `Unread` says stands there for another side taken against us, and
/// (plan 88 stage S8) the high with what it says stands there for the deciding side taken for us (see `controller`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range { pub low: Score, pub high: Score }

/// Why the controller stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop { OneMove, Separated, NothingLeft, TimeRisk }

/// One thing the controller did, in order: the record a decision can be explained from. `Produced::under` (plan 88, the repair of the unread column): the column a
/// producer was stepped under (`Producer::step_under`), None for a step of a round.
#[derive(Debug, Clone, PartialEq)]
pub enum Did { Produced { who: &'static str, items: usize, spent: u64, under: Option<usize> }, Asked { item: u32, column: usize, answer: Answer }, Held { column: usize, at: u64 } }

/// WHAT A DECISION HANDS BACK: the move, the table as it stood, each move's range, each move's spread as last estimated, why it stopped, what it did in order, and the positions it spent.
/// `unread` (plan 88, the repair of the unread column): for each column, the names of the producers that had not finished reading under its move when the decision
/// stopped (`Producer::unread`), in the parts' order, whatever the door `Unread` made of them; empty where every producer had.
pub struct Decision<G: Game> { pub played: G::Move, pub table: Table<G>, pub ranges: Vec<Range>, pub spreads: Vec<Wdl>, pub stop: Stop, pub trace: Vec<Did>, pub spent: u64, pub unread: Vec<Vec<&'static str>> }

/// The parts a controller is assembled from. `unread` (plan 88, the repair of the unread column): what a column holds while a producer has not finished reading under
/// its move.
pub struct Parts<'a, G: Game> {
    pub producers: Vec<Box<dyn Producer<G> + 'a>>,
    pub calculator: Box<dyn Calculator<G> + 'a>,
    pub facts: &'a dyn Facts<G>,
    pub estimate: &'a dyn Estimate<G>,
    pub stake: Box<dyn Stake<G> + 'a>,
    pub senses: Vec<Box<dyn Sense<G> + 'a>>,
    pub clock: Box<dyn Clock<G> + 'a>,
    pub aim: Box<dyn Aim + 'a>,
    pub unread: Box<dyn Unread<G> + 'a>,
}
