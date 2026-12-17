//! PLAN 83, THE READER OF A FORCING LINE (SYSTEM_SPEC 9, "Where the count of a fact's chance is taken" and "The measure of forcing is taken from the literature";
//! ledger rows 129, 130, 131; piece: the sleep). Kaveh 2026-12-14: "We need it to be generic as to how we define forcing or how we define spread"; then, of the
//! three published measures: "Again, an interface with multiple compatible implementations". AN EXPERIMENT ON A BRANCH: no decision reads anything here. Game-free.
//!
//! THE QUESTION: from a move of a record, how far does the line stay forced, and where does it end. What is counted at that end is the chance table's event.
//! In plain words: a fact about a move has a chance of paying off, and to count it the position must be looked at some point after the move. A fixed number of
//! plies is wrong: a unit takes, the defender retakes, a second unit takes back; looked at after 1 ply the taker's side seems ahead, after 2 behind, and only
//! after 3 is the trade settled. This piece is to say "stop after 3" by itself. It picks no move.
//!
//! THE THREE PUBLISHED ANSWERS TO "IS THE LINE STILL FORCING", each a kind below:
//!   | Method                                      | The line is forcing while                                               | Kinds                              |
//!   |---------------------------------------------|-------------------------------------------------------------------------|------------------------------------|
//!   | Variation entropy (Barthelemy 2025)         | the teacher's best move is far ahead of its second best                 | `ByTheTeacher` + `ByBits`          |
//!   | Realization probability (Tsuruoka 2002)     | the moves taken are of categories that records usually take             | `ByCategory` + `ByBits`            |
//!   | Lambda search (Thomsen 2000)                | a threat stands: the side to move loses something if it passes          | `OfOrder` + `WhileAThreatStands`   |
//!   (`FallUnderPass` + `WhileAThreatStands` borrows lambda search's pass and reads the loss from the teacher: it is NOT lambda search as published.)
//!
//! THE INTERFACE, written before the bodies. FIVE DOORS, each a trait; every kind says what it is on a `Card` (its name, the published method it is, the numbers
//! it holds, what it costs). A kind that needs the teacher holds it; the reader knows no teacher.
//!   `Teacher<G>`  what an outside engine says of a position: its lines, best first, each with a score. Held by the kinds that need it. TRAINING ONLY.
//!   `Spread<G>`   HOW WIDE A POSITION IS: for each legal move the chance that it is the one taken. Kinds:
//!                   `EveryLegalMove`   equal chances (the engine's own weight of a line, SYSTEM_SPEC 11, row 104).
//!                   `ByTheTeacher`     a logit of the teacher's scores over a scale: THE VARIATION ENTROPY (Barthelemy 2025, arXiv 2505.03251, equation 2).
//!                   `ByCategory`       the chance of the move's category counted from records, the greatest of its categories: REALIZATION PROBABILITY SEARCH
//!                                      (Tsuruoka, Yokoyama, Chikayama 2002). The categories are facts of the fact language. These chances do not sum to one.
//!   `Threat<G>`   THE SIZE OF THE THREAT STANDING AGAINST THE SIDE TO MOVE, on the scale of the game's score (0 none). Kinds:
//!                   `FallUnderPass`    Kaveh's definition (2026-12-14): what the side to move can count on with its best move, less what it can count on if it
//!                                      passes; LAMBDA SEARCH's threat of order one (Thomsen 2000) read from the teacher. Where the game gives no pass the side
//!                                      must answer: the size is the whole score.
//!                   `OfOrder`          LAMBDA SEARCH AS PUBLISHED (Thomsen 2000, definitions 1 and 2), no teacher: a threat of order n stands against the side to
//!                                      move when, that side passing, the other side has a tree of some order below n with value 1. The tree of order 0 has
//!                                      value 1 when one legal move of the attacker obtains the goal directly. A move of the attacker is of order n when, the
//!                                      defender passing, a tree of an order below n has value 1; a move of the defender is of order n when after it no tree of
//!                                      an order below n has value 1; the tree of order n holds only such moves, and a position with none is 1 with the
//!                                      defender to move and 0 with the attacker to move. "How far" is TWO whole numbers, as in the paper: the order n, and the
//!                                      depth d in plies the trees are searched to (the paper's section 3.1: after the moves at depths 1 and 2 of a tree the
//!                                      trees below and the tree itself go on to depth d - 2; a tree with no ply left is 0). A threat of order n needs d of
//!                                      at least 2n - 1 to be seen (the paper's theorem 2: n <= (d - 1) / 2 for a tree won in d plies).
//!                                      The size is 1 where the threat stands and 0 where not. THE GOAL is a door of its own, `Goal<G>`: does this move of the
//!                                      attacker obtain the goal directly. Kinds: `TakesAUnit` (the move takes a unit); `TakesAUnitAndKeepsIt` (it takes one
//!                                      and the other side wins nothing back by the exchange on that place, every unit counted as one: the exchange of layer
//!                                      4, `cs_tactics::arrival::exchange`). OURS, not the paper's, each said on the card: where the game gives no pass the
//!                                      side must answer and the threat stands (the paper's own example words a move the defender must answer as order 1);
//!                                      a move that ends the game is 1 where the attacker's outcome is the greater;
//!                                      a fuse on the positions made (`Limits::line_order_fuse`), and past it nothing is said.
//!   `Stop`        GIVEN THE STEPS OF THE LINE SO FAR, IS IT READ ON. Kinds:
//!                   `ByBits`           on while the sum of minus log2 of the chance of each move taken is at most a budget (the entropy of the line, in bits;
//!                                      the product of the chances at least a floor is the same rule). `Plies`: both sides' moves count (the paper) or only the
//!                                      moves of the side that does not own the line (row 104).
//!                   `ByCount`          on while the effective count of options at the position is at most n ("a handful", said literally; the reference).
//!                   `WhileAThreatStands` on while, after each move of the owner, a threat of at least a floor stands against the other side: the tree of
//!                                      lambda search and threat-space search (Allis 1994), and quiescence's "until quiet" (SYSTEM_SPEC 6, QUIET).
//!                   `WhileNotQuiet`    the same read for BOTH sides (plan 84 S2): on while the other side is threatened or can itself obtain something by force.
//!                   `ByPlies`          a fixed number of plies: the table of plan 82 part B, kept as the reference.
//!   `Certain<G>`  IS THE MOVE THE LINE TAKES ONE TO STAND ON. Kinds: `AsPlayed` (the record's own move); `TeacherAccepts` (its score equals the teacher's best).
//!   `Event<G>`    WHAT IS COUNTED AT THE END for the owner of the line. Kinds: `AUnitAhead`; `TheTeacherRose` (plan 84 S2: the teacher's judgement of the owner's side rose).
//! THE READER `follow(kit, states, picks, at, doors, most_plies) -> Stretch`: the line is THE RECORD'S OWN CONTINUATION after the move `picks[at]` (the owner's).
//!   Ply by ply it asks the spread, the threat where the stop needs it, the certainty, then the stop; it ends where the stop says, at the end of the game or of the
//!   record, at a move not certain, at a number a kind could not give, or at `most_plies`. No branching, no search. A reader that branches is a later piece.
//! Called by the harness (`tests/cycle_81.rs`, `the_lines`).
use std::sync::Arc;

use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::matcher::FactIndex;

use super::corpus::{Decision, Kit};
use super::pattern::{holds, Definition, RowMaker};

/// What a kind says of itself: its name, the published method it is, its numbers as text, what one call costs.
#[derive(Debug, Clone)]
pub struct Card { pub name: &'static str, pub method: &'static str, pub numbers: String, pub cost: &'static str }

/// One line of the teacher at a position: its first move by the game's own name, its score in the teacher's own unit for the side to move (greater is better;
/// the unit the scale of `ByTheTeacher` is in), and the expected score of the game for the side to move (0 lost, a half drawn, 1 won).
#[derive(Debug, Clone)]
pub struct Told { pub mv: String, pub score: f64, pub expected: f64 }

/// The teacher: its lines at a state, the best first; None where it cannot say.
pub trait Teacher<G: Game>: Send + Sync { fn lines(&self, kit: &Kit<G>, state: &G::State) -> Option<Vec<Told>>; }

/// A position of the line: the state, its legal moves and their names.
pub struct Here<'a, G: Game> { pub state: &'a G::State, pub moves: &'a [G::Move], pub names: &'a [String] }

pub trait Spread<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    /// For each legal move the chance that it is the one taken; None where the kind cannot say.
    fn chances(&self, kit: &Kit<G>, here: &Here<G>) -> Option<Vec<f64>>;
}

pub trait Threat<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    /// The size of the threat standing against the side to move at `state`, on the scale of the game's score; None where the kind cannot say.
    fn size(&self, kit: &Kit<G>, state: &G::State) -> Option<f64>;
    /// PLAN 84 S2: what the side TO MOVE at `state` can itself obtain by force, on the same scale (0 none); None where the kind cannot say. A kind that reads only
    /// the threat against the side to move says 0. With `size` this makes QUIET two-sided: nothing stands against the side to move and it can obtain nothing.
    fn gain(&self, _kit: &Kit<G>, _state: &G::State) -> Option<f64> { Some(0.0) }
}

/// One step of a line: the position met and the move the line takes from it.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// the side to move here is the owner of the line (the side whose move began it)
    pub owner_moves: bool,
    /// the chance of the move taken, by the spread
    pub chance: f64,
    /// the effective count of options here: one over the sum of the squares of the chances made to sum to one
    pub effective: f64,
    /// the size of the threat against the side to move here (asked only where the stop needs it)
    pub threat: Option<f64>,
    /// what the side to move here can itself obtain by force (asked only where the stop needs it)
    pub gain: Option<f64>,
}

pub trait Stop: Send + Sync {
    fn card(&self) -> Card;
    fn needs_threat(&self) -> bool { false }
    fn needs_gain(&self) -> bool { false }
    /// Is the line read on through its last step (the move of the last step is then taken).
    fn on(&self, steps: &[Step]) -> bool;
}

pub trait Certain<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    /// None where the kind cannot say.
    fn stands(&self, kit: &Kit<G>, here: &Here<G>, taken: usize) -> Option<bool>;
}

pub trait Event<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    fn happened(&self, kit: &Kit<G>, start: &G::State, end: &G::State, owner: usize) -> bool;
}

pub struct Doors<G: Game> { pub spread: Box<dyn Spread<G>>, pub threat: Option<Box<dyn Threat<G>>>, pub stop: Box<dyn Stop>, pub certain: Box<dyn Certain<G>>, pub event: Box<dyn Event<G>> }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why { TheStop, TheGameEnded, TheRecordEnded, NotCertain, NotSaid, MostPlies }
pub const WHYS: [Why; 6] = [Why::TheStop, Why::TheGameEnded, Why::TheRecordEnded, Why::NotCertain, Why::NotSaid, Why::MostPlies];

/// What the reader gives for one move of a record: how many plies were taken after it, the bits of the owner's moves and of the other side's among them, why it
/// ended, and whether the event happened between the position before the move and the position the line ended at.
#[derive(Debug, Clone, Copy)]
pub struct Stretch { pub plies: usize, pub bits_owner: f64, pub bits_other: f64, pub why: Why, pub event: bool }

/// The effective count of some chances.
pub fn effective(chances: &[f64]) -> f64 { let s: f64 = chances.iter().sum(); if s <= 0.0 { return 0.0; } 1.0 / chances.iter().map(|c| (c / s) * (c / s)).sum::<f64>() }

/// THE READER THAT FOLLOWS THE RECORD. `states[i]` is the position before the move `picks[i]` = (the legal moves there, the index of the one played);
/// `states` may hold one more position, the one after the last move. `at` is the move the line begins with.
pub fn follow<G: Game>(kit: &Kit<G>, states: &[G::State], picks: &[(Vec<G::Move>, usize)], at: usize, doors: &Doors<G>, most_plies: usize) -> Stretch {
    let g = &kit.game;
    let owner = g.turn(&states[at]);
    let mut steps: Vec<Step> = vec![];
    let (mut bits_owner, mut bits_other) = (0.0, 0.0);
    let mut i = at + 1;
    let why = loop {
        if i >= states.len() || i >= picks.len() { break if i < states.len() && g.outcome(&states[i]).is_some() { Why::TheGameEnded } else { Why::TheRecordEnded }; }
        if g.outcome(&states[i]).is_some() { break Why::TheGameEnded; }
        if steps.len() >= most_plies { break Why::MostPlies; }
        let (moves, taken) = (&picks[i].0, picks[i].1);
        let names: Vec<String> = moves.iter().map(|m| g.move_name(&states[i], m)).collect();
        let here = Here { state: &states[i], moves, names: &names };
        let Some(chances) = doors.spread.chances(kit, &here) else { break Why::NotSaid };
        let threat = if doors.stop.needs_threat() { match doors.threat.as_ref().and_then(|t| t.size(kit, &states[i])) { Some(x) => Some(x), None => break Why::NotSaid } } else { None };
        match doors.certain.stands(kit, &here, taken) { None => break Why::NotSaid, Some(false) => break Why::NotCertain, Some(true) => {} }
        let gain = if doors.stop.needs_gain() { match doors.threat.as_ref().and_then(|t| t.gain(kit, &states[i])) { Some(x) => Some(x), None => break Why::NotSaid } } else { None };
        let step = Step { owner_moves: g.turn(&states[i]) == owner, chance: chances[taken], effective: effective(&chances), threat, gain };
        steps.push(step);
        if !doors.stop.on(&steps) { steps.pop(); break Why::TheStop; }
        let b = -step.chance.log2();
        if step.owner_moves { bits_owner += b } else { bits_other += b }
        i += 1;
    };
    let end = (at + 1 + steps.len()).min(states.len() - 1);
    Stretch { plies: steps.len(), bits_owner, bits_other, why, event: doors.event.happened(kit, &states[at], &states[end], owner) }
}

// ============================================================================================================================ the kinds of the spread

pub struct EveryLegalMove;
impl<G: Game> Spread<G> for EveryLegalMove {
    fn card(&self) -> Card { Card { name: "every_legal_move", method: "the engine's own weight of a line (SYSTEM_SPEC 11, row 104)", numbers: String::new(), cost: "nothing" } }
    fn chances(&self, _: &Kit<G>, here: &Here<G>) -> Option<Vec<f64>> { Some(vec![1.0 / here.moves.len().max(1) as f64; here.moves.len()]) }
}

/// THE VARIATION ENTROPY's chance of a move: exp(score / scale) over the sum of the same over the teacher's lines (the paper's equation 2; with two lines it is
/// its equation 3). A legal move the teacher gave no line for has chance 0: the line then left what the teacher reads.
pub struct ByTheTeacher<G: Game> { pub teacher: Arc<dyn Teacher<G>>, pub scale: f64 }
impl<G: Game> Spread<G> for ByTheTeacher<G> {
    fn card(&self) -> Card { Card { name: "by_the_teacher", method: "variation entropy (Barthelemy 2025, arXiv 2505.03251, eq. 2)", numbers: format!("scale {} in the teacher's unit of score", self.scale), cost: "one call of the teacher a position, remembered" } }
    fn chances(&self, kit: &Kit<G>, here: &Here<G>) -> Option<Vec<f64>> {
        let lines = self.teacher.lines(kit, here.state)?;
        let best = lines.iter().map(|l| l.score).fold(f64::MIN, f64::max);
        let all: f64 = lines.iter().map(|l| ((l.score - best) / self.scale).exp()).sum();
        Some(here.names.iter().map(|n| lines.iter().find(|l| &l.mv == n).map(|l| ((l.score - best) / self.scale).exp() / all).unwrap_or(0.0)).collect())
    }
}

/// REALIZATION PROBABILITY's chance of a move: the greatest of the rates of the categories it is in; the rate of a category is the times a move of it was played
/// over the times one was there to play, counted from records by the harness. A move in no category has the rate `none`. The categories are bodies of the fact
/// language, read on the rows of one legal move.
pub struct ByCategory { pub bodies: Vec<Vec<Lit>>, pub rates: Vec<f64>, pub none: f64, union: Vec<Lit>, pub defs: Vec<Definition>, pub fuse: u64,
    /// AS PUBLISHED (false) the rate of a category is given whole to each of its moves: an upper bound of a move's chance, near 1 for a category that holds
    /// nearly every legal move. SHARED (true; ours, not the paper's) it is divided among the legal moves of the category at the position.
    pub shared: bool }
impl ByCategory {
    pub fn new(bodies: Vec<Vec<Lit>>, rates: Vec<f64>, none: f64, defs: Vec<Definition>, fuse: u64) -> ByCategory { let union = bodies.iter().flatten().cloned().collect(); ByCategory { bodies, rates, none, union, defs, fuse, shared: false } }
    pub fn shared(mut self) -> ByCategory { self.shared = true; self }
    /// For each legal move, which categories it is in.
    pub fn marks<G: Game + Placed>(&self, kit: &Kit<G>, state: &G::State, moves: &[G::Move]) -> Vec<Vec<bool>> {
        let maker = RowMaker::new(kit, Some(&self.union), &self.defs, self.fuse);
        let d = Decision::new(state.clone(), moves.to_vec(), None, 0, 0, 0);
        let mut at = maker.at(&d);
        let mut cut = 0;
        (0..moves.len()).map(|i| { let idx = FactIndex::from_facts(maker.option(&mut at, &d, i)); self.bodies.iter().map(|b| holds(b, &idx, self.fuse, &mut cut)).collect() }).collect()
    }
}
impl<G: Game + Placed> Spread<G> for ByCategory {
    fn card(&self) -> Card { Card { name: "by_category", method: "realization probability search (Tsuruoka, Yokoyama, Chikayama 2002)", numbers: format!("{} categories, their rates counted from records; {}", self.bodies.len(), if self.shared { "a rate shared among the category's legal moves (ours)" } else { "a rate given whole to each move (as published)" }), cost: "the rows of every legal move of the position" } }
    fn chances(&self, kit: &Kit<G>, here: &Here<G>) -> Option<Vec<f64>> {
        let marks = self.marks(kit, here.state, here.moves);
        // how many legal moves here are in each category, and in none
        let among: Vec<f64> = (0..self.bodies.len()).map(|f| if self.shared { marks.iter().filter(|m| m[f]).count().max(1) as f64 } else { 1.0 }).collect();
        let among_none = if self.shared { marks.iter().filter(|m| !m.iter().any(|x| *x)).count().max(1) as f64 } else { 1.0 };
        Some(marks.iter().map(|m| (0..self.bodies.len()).filter(|f| m[*f]).map(|f| self.rates[f] / among[f]).fold(None, |a: Option<f64>, r| Some(a.map_or(r, |x| x.max(r)))).unwrap_or(self.none / among_none)).collect())
    }
}

/// Any spread, its answers remembered by the game's key of the state (lines that begin at neighbouring moves of one record meet the same positions).
pub struct Remembered<G: Game> { pub inner: Box<dyn Spread<G>>, memory: std::sync::Mutex<std::collections::HashMap<u64, Option<Vec<f64>>>> }
impl<G: Game> Remembered<G> { pub fn new(inner: Box<dyn Spread<G>>) -> Self { Remembered { inner, memory: Default::default() } } }
impl<G: Game> Spread<G> for Remembered<G> {
    fn card(&self) -> Card { self.inner.card() }
    fn chances(&self, kit: &Kit<G>, here: &Here<G>) -> Option<Vec<f64>> {
        let k = kit.game.key(here.state);
        if let Some(x) = self.memory.lock().unwrap().get(&k) { return x.clone(); }
        let x = self.inner.chances(kit, here);
        self.memory.lock().unwrap().insert(k, x.clone());
        x
    }
}

// ============================================================================================================================ the kinds of the threat

/// A kind held by several readers at once (its memory and its count of cost shared) is a kind.
impl<G: Game, T: Threat<G> + ?Sized> Threat<G> for Arc<T> {
    fn card(&self) -> Card { (**self).card() }
    fn size(&self, kit: &Kit<G>, state: &G::State) -> Option<f64> { (**self).size(kit, state) }
    fn gain(&self, kit: &Kit<G>, state: &G::State) -> Option<f64> { (**self).gain(kit, state) }
}

/// Kaveh's definition: what the side to move can count on with its best move, less what it can count on if it passes (the other side's best after the pass, turned
/// round). Not below 0: a pass that is better than every move is no threat. Where the game gives no pass here the side must answer: the size is 1.
pub struct FallUnderPass<G: Game> { pub teacher: Arc<dyn Teacher<G>> }
impl<G: Game> Threat<G> for FallUnderPass<G> {
    fn card(&self) -> Card { Card { name: "fall_under_pass", method: "lambda search's threat of order one (Thomsen 2000), the outcome read from the teacher (Kaveh 2026-12-14)", numbers: String::new(), cost: "two calls of the teacher a position, remembered" } }
    fn size(&self, kit: &Kit<G>, state: &G::State) -> Option<f64> {
        let Some(passed) = kit.game.pass(state) else { return Some(1.0) };
        let with = self.teacher.lines(kit, state)?.first()?.expected;
        let theirs = self.teacher.lines(kit, &passed)?.first()?.expected;
        Some((with - (1.0 - theirs)).max(0.0))
    }
}

/// THE GOAL OF A THREAT BY ORDER: does the move `mv` of the side to move at `state` obtain the goal directly (the tree of order 0 of lambda search).
pub trait Goal<G: Game>: Send + Sync {
    fn card(&self) -> Card;
    fn reached(&self, kit: &Kit<G>, state: &G::State, mv: &G::Move) -> bool;
}

/// The move takes a unit.
pub struct TakesAUnit;
impl<G: Game + Placed> Goal<G> for TakesAUnit {
    fn card(&self) -> Card { Card { name: "takes_a_unit", method: "none: the plainest goal, a unit taken by the move", numbers: String::new(), cost: "nothing" } }
    fn reached(&self, kit: &Kit<G>, state: &G::State, mv: &G::Move) -> bool { kit.game.move_info(state, mv).1.is_some() }
}

/// Every unit counted as one (the event `AUnitAhead` counts so: no worth is assumed).
struct EachUnitOne;
impl cs_tactics::ledger::Judge for EachUnitOne {
    fn delta(&self, me: cs_game::Role, owner: cs_game::Role, _: &str) -> i64 { if me == owner { -1 } else { 1 } }
    fn change(&self, _: cs_game::Role, _: cs_game::Role, _: &str, _: &str) -> i64 { 0 }
    fn name(&self) -> String { "each unit one".into() }
    fn worth(&self, _: &str) -> i64 { 1 }
}

/// PLAN 84 (the misses traced: the count of units reads a unit of great worth taken for one of little worth and retaken as "not kept"): THE WORTH OF A KIND OF
/// UNIT FROM A FITTED TABLE (layer 3's table of the kinds, fitted on the results of games: never assumed). A kind the table does not hold is worth more than all
/// it holds together (the unit the rules never let be taken).
pub struct ByTable<'a>(pub &'a std::collections::HashMap<String, i64>);
impl cs_tactics::ledger::Judge for ByTable<'_> {
    fn delta(&self, me: cs_game::Role, owner: cs_game::Role, kind: &str) -> i64 { if me == owner { -self.worth(kind) } else { self.worth(kind) } }
    fn change(&self, _: cs_game::Role, _: cs_game::Role, _: &str, _: &str) -> i64 { 0 }
    fn name(&self) -> String { "by a fitted table of the kinds".into() }
    fn worth(&self, kind: &str) -> i64 { self.0.get(kind).copied().unwrap_or_else(|| 1 + 16 * self.0.values().map(|w| w.abs()).sum::<i64>()) }
}

/// The move takes a unit and comes out ahead by the exchange on the place it ends on: the worth of what it takes is more than what the other side then wins
/// there. `worth`: None counts every unit as one (then: it takes a unit and the other side wins nothing back); Some: the fitted table.
#[derive(Default)]
pub struct TakesAUnitAndKeepsIt { kinds: std::sync::OnceLock<Vec<String>>, pub worth: Option<Arc<std::collections::HashMap<String, i64>>> }
impl TakesAUnitAndKeepsIt {
    pub fn by_worth(worth: Option<Arc<std::collections::HashMap<String, i64>>>) -> Self { TakesAUnitAndKeepsIt { kinds: Default::default(), worth } }
    /// PLAN 88 stage S8 (shared with the levels of worth of the working space, `space::LevelsOfWorth`): WHAT THE OTHER SIDE THEN WINS BACK by the exchange on the
    /// place `mv` ends on, at `after` (the position after `mv` at `state`, the other side to move): `arrival::exchange` there, by the table of worths (every unit
    /// one with no table). Never below 0. The one reading of the exchange this goal and the levels make.
    pub fn won_back<G: Game + Placed>(&self, kit: &Kit<G>, state: &G::State, mv: &G::Move, after: &G::State) -> i64 {
        let g = &kit.game;
        let kinds = self.kinds.get_or_init(|| g.kind_names());
        let to = g.move_ends(state, mv).1;
        match &self.worth {
            None => cs_tactics::arrival::exchange(g, after, to, &EachUnitOne, kinds),
            Some(t) => cs_tactics::arrival::exchange(g, after, to, &ByTable(t), kinds),
        }
    }
}
impl<G: Game + Placed> Goal<G> for TakesAUnitAndKeepsIt {
    fn card(&self) -> Card { Card { name: "takes_a_unit_and_keeps_it", method: "the exchange on one place (layer 4's `arrival::exchange`, Lean's exchange law)", numbers: if self.worth.is_some() { "the worth of a kind from the fitted table".into() } else { "every unit counted as one".into() }, cost: "the takings on one place" } }
    fn reached(&self, kit: &Kit<G>, state: &G::State, mv: &G::Move) -> bool {
        let g = &kit.game;
        let Some(taken) = g.move_info(state, mv).1 else { return false };
        let after = g.apply(state, mv);
        if g.outcome(&after).is_some() { return true; }
        let back = self.won_back(kit, state, mv, &after);
        match &self.worth {
            None => back < 1,
            Some(t) => { use cs_tactics::ledger::Judge; let kinds = self.kinds.get_or_init(|| g.kind_names()); ByTable(t).worth(&kinds[taken as usize]) > back }
        }
    }
}

/// What a threat by order has cost so far: questions asked, of them answered from its memory, of them stopped by the fuse, and the positions made.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrderCost { pub asked: u64, pub remembered: u64, pub fused: u64, pub positions: u64 }

/// LAMBDA SEARCH'S THREAT, as published (see the header; the trees are layer 4's, `cs_tactics::reacher::Trees`, plan 84 stage 0): 1 where a threat of an order up to `order` stands against the side to move, 0 where none does.
pub struct OfOrder<G: Game> { pub goal: Box<dyn Goal<G>>, pub order: u32, pub depth: u32, pub fuse: u64, memory: std::sync::Mutex<std::collections::HashMap<u64, Option<f64>>>, gains: std::sync::Mutex<std::collections::HashMap<u64, Option<f64>>>, cost: std::sync::Mutex<OrderCost> }
impl<G: Game> OfOrder<G> {
    pub fn new(goal: Box<dyn Goal<G>>, order: u32, depth: u32, fuse: u64) -> Self { OfOrder { goal, order, depth, fuse, memory: Default::default(), gains: Default::default(), cost: Default::default() } }
    pub fn cost(&self) -> OrderCost { *self.cost.lock().unwrap() }
}

impl<G: Game> Threat<G> for OfOrder<G> {
    fn card(&self) -> Card { Card { name: "of_order", method: "lambda search (Thomsen 2000, definitions 1 and 2): a tree of an order below n has value 1 if the side to move passes; ours: no pass means the threat stands, a move ending the game is read by its outcome", numbers: format!("order {}; depth {} plies; goal {}; fuse {} positions a question", self.order, self.depth, self.goal.card().name, self.fuse), cost: "the trees of the orders below n, remembered by position" } }
    fn size(&self, kit: &Kit<G>, state: &G::State) -> Option<f64> {
        let key = kit.game.key(state);
        if let Some(v) = self.memory.lock().unwrap().get(&key) { let mut c = self.cost.lock().unwrap(); c.asked += 1; c.remembered += 1; return *v; }
        let (said, made) = match kit.game.pass(state) {
            None => (Some(1.0), 0),
            Some(p) => { let goal = |s: &G::State, m: &G::Move| self.goal.reached(kit, s, m); let mut t = cs_tactics::reacher::Trees::new(&kit.game, &goal, kit.game.turn(&p), self.fuse); (t.below(self.order, &p, self.depth).map(|v| if v { 1.0 } else { 0.0 }), t.made) }
        };
        self.memory.lock().unwrap().insert(key, said);
        let mut c = self.cost.lock().unwrap();
        c.asked += 1; c.positions += made; if said.is_none() { c.fused += 1; }
        said
    }
    /// 1 where the side to move has itself a tree of an order below `order` with value 1 (it obtains the goal by force of that order), else 0.
    fn gain(&self, kit: &Kit<G>, state: &G::State) -> Option<f64> {
        let key = kit.game.key(state);
        if let Some(v) = self.gains.lock().unwrap().get(&key) { return *v; }
        let goal = |s: &G::State, m: &G::Move| self.goal.reached(kit, s, m);
        let said = cs_tactics::reacher::Trees::new(&kit.game, &goal, kit.game.turn(state), self.fuse).below(self.order, state, self.depth).map(|v| if v { 1.0 } else { 0.0 });
        self.gains.lock().unwrap().insert(key, said);
        said
    }
}

// ============================================================================================================================ the kinds of the stop

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plies { Both, TheOtherSide }

pub struct ByBits { pub budget: f64, pub plies: Plies }
impl Stop for ByBits {
    fn card(&self) -> Card { Card { name: "by_bits", method: "the entropy of the line (Barthelemy 2025, eq. 5); the same rule as a floor on realization probability (Tsuruoka 2002)", numbers: format!("budget {} bits; the plies counted: {:?}", self.budget, self.plies), cost: "nothing" } }
    fn on(&self, steps: &[Step]) -> bool { steps.iter().filter(|s| self.plies == Plies::Both || !s.owner_moves).map(|s| -s.chance.log2()).sum::<f64>() <= self.budget }
}

pub struct ByCount { pub most: f64 }
impl Stop for ByCount {
    fn card(&self) -> Card { Card { name: "by_count", method: "none: \"a handful\" said literally, the reference", numbers: format!("at most {} options, effective", self.most), cost: "nothing" } }
    fn on(&self, steps: &[Step]) -> bool { steps.last().is_none_or(|s| s.effective <= self.most) }
}

/// On while the owner's last move left a threat standing: at a position where the other side is to move the threat against it must be at least the floor.
pub struct WhileAThreatStands { pub floor: f64 }
impl Stop for WhileAThreatStands {
    fn card(&self) -> Card { Card { name: "while_a_threat_stands", method: "the tree of lambda search (Thomsen 2000) and threat-space search (Allis 1994); quiescence's until quiet", numbers: format!("floor {} of the game's score", self.floor), cost: "the threat at every position" } }
    fn needs_threat(&self) -> bool { true }
    fn on(&self, steps: &[Step]) -> bool { steps.last().is_none_or(|s| s.owner_moves || s.threat.unwrap_or(0.0) >= self.floor) }
}

/// PLAN 84 S2, THE STOP QUIET FOR BOTH SIDES: on while, after a move of the owner, the other side is threatened OR can itself obtain something by force (a taking
/// back is such a gain: the one-sided stop ends a line between a taking and its answer). Dual lambda search's idea (Soeda, Kaneko, Tanaka 2005: both sides' threats).
pub struct WhileNotQuiet { pub floor: f64 }
impl Stop for WhileNotQuiet {
    fn card(&self) -> Card { Card { name: "while_not_quiet", method: "the stop of `while_a_threat_stands` read for both sides (dual lambda search, Soeda and others 2005)", numbers: format!("floor {} of the game's score", self.floor), cost: "the threat and the gain at every position" } }
    fn needs_threat(&self) -> bool { true }
    fn needs_gain(&self) -> bool { true }
    fn on(&self, steps: &[Step]) -> bool { steps.last().is_none_or(|s| s.owner_moves || s.threat.unwrap_or(0.0) >= self.floor || s.gain.unwrap_or(0.0) >= self.floor) }
}

pub struct ByPlies { pub plies: usize }
impl Stop for ByPlies {
    fn card(&self) -> Card { Card { name: "by_plies", method: "none: the fixed count of plan 82 part B, the reference", numbers: format!("{} plies", self.plies), cost: "nothing" } }
    fn on(&self, steps: &[Step]) -> bool { steps.len() <= self.plies }
}

// ============================================================================================================================ the kinds of the certainty

pub struct AsPlayed;
impl<G: Game> Certain<G> for AsPlayed {
    fn card(&self) -> Card { Card { name: "as_played", method: "none: the record's own move", numbers: String::new(), cost: "nothing" } }
    fn stands(&self, _: &Kit<G>, _: &Here<G>, _: usize) -> Option<bool> { Some(true) }
}

pub struct TeacherAccepts<G: Game> { pub teacher: Arc<dyn Teacher<G>> }
impl<G: Game> Certain<G> for TeacherAccepts<G> {
    fn card(&self) -> Card { Card { name: "teacher_accepts", method: "the accepted moves of plan 81: a line whose score equals the best line's", numbers: String::new(), cost: "one call of the teacher a position, remembered" } }
    fn stands(&self, kit: &Kit<G>, here: &Here<G>, taken: usize) -> Option<bool> {
        let lines = self.teacher.lines(kit, here.state)?;
        let best = lines.first()?.score;
        Some(lines.iter().any(|l| l.score == best && l.mv == here.names[taken]))
    }
}

// ============================================================================================================================ the kinds of the event

/// The owner has more units against the other sides' at the end than at the start.
pub struct AUnitAhead;
impl<G: Game> Event<G> for AUnitAhead {
    fn card(&self) -> Card { Card { name: "a_unit_ahead", method: "none: the event of plan 82 part B", numbers: String::new(), cost: "nothing" } }
    fn happened(&self, kit: &Kit<G>, start: &G::State, end: &G::State, owner: usize) -> bool {
        let lead = |s: &G::State| { let u = kit.game.units(s); u.iter().filter(|x| x.0 == owner).count() as i64 - u.iter().filter(|x| x.0 != owner).count() as i64 };
        lead(end) > lead(start)
    }
}

/// PLAN 84 S2: the teacher's judgement of the owner's side rose by at least `by` (on the scale of the game's score) between the start and the end. Where the
/// teacher cannot say at either, the event did not happen.
pub struct TheTeacherRose<G: Game> { pub teacher: Arc<dyn Teacher<G>>, pub by: f64 }
impl<G: Game> Event<G> for TheTeacherRose<G> {
    fn card(&self) -> Card { Card { name: "the_teacher_rose", method: "none: the teacher's expected score for the owner, the end less the start", numbers: format!("by at least {} of the game's score (INVENTED)", self.by), cost: "two calls of the teacher, remembered" } }
    fn happened(&self, kit: &Kit<G>, start: &G::State, end: &G::State, owner: usize) -> bool {
        let of = |s: &G::State| self.teacher.lines(kit, s).and_then(|l| l.first().map(|x| if kit.game.turn(s) == owner { x.expected } else { 1.0 - x.expected }));
        match (of(start), of(end)) { (Some(a), Some(b)) => b - a >= self.by, _ => false }
    }
}
