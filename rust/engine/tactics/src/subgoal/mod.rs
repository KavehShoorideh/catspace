//! PLAN 79.75, LAYER 4: THE METHOD WRITTEN ONCE -- FROM A GOAL TO ITS MEANS, TO WHAT STANDS AGAINST EACH MEANS, TO THE GOAL THAT REMOVES EACH DEFECT, WITH NO SEARCH OF MOVES (SYSTEM_SPEC 11 block "THE ANALYSIS CORE, ONE DESIGN" with its table, and the blocks it gathers: "The reading under a need is a means-ends
//! search over defects", "The defects of every subgoal wait in one heap", "The heap's key is weighted by the stake", "The analysis goes from the stake down", "One tree and not a second planner; a working memory", "A defect is an edge with a gap", "How far, and the detection of loops and spirals";
//! ledger rows 82, 77, 78, 79, 81, 75, 70 to 73; piece: tactical reasoner, layer 4). Game-free: it names no object of a game; a row is a literal over the graph's relations, a place, a kind and a side are what the game named.
//!
//! WHAT THIS MODULE IS. ONE directory, ONE public face. the second planner of plan 79.71 (with its own heap), the memory's entries of plan 79.74, the first tree (expanded by recursion), the record writer and the tree's own goal form are folded into it or removed.
//!   reading.rs   the game's answers as means and defects (moved from the 79.70 tree: `means_lazy`, `defects`, `reread`, `play_plan`, `replay`); the one place they are written.
//!   entries.rs   every goal, means and defect as an entry of `cs_rep::working` (owner "tactics"); `change_of`, `index_of`.
//!   arena.rs     THE ONE ARENA AND THE ONE HEAP: goals, means, defects; an 'and' had together; verdicts as the ways a goal is carried out.
//!   show.rs      the read-out of the arena for a print or a test (`Shown`: a view, never a second structure that plans).
//!   drop.rs      PLAN 79.76 (types kept by 79.78): `Numbers`, `Value`, `Measure`, `Technique`, the strategy `Strat` and the verdict `Drop` of a goal that cannot be had whole: October's technique rule, a stretch of our moves that, against every legal reply, ends with a measure below a TARGET carried in the memory.
//!   stretch.rs   PLAN 79.78: THE SEARCH FOR A STRETCH THAT ENDS NEARER, IN THE ONE HEAP (SYSTEM_SPEC 11 block "The search for a stretch that ends nearer is in the one heap and can be left for a better line"; ledger rows 85, 86): every picture of a root is a goal put in at once, every position on a stretch an open item of the arena's heap, the verdict settled upward;
//!                the search is left whenever another item's key is better. `analyse(.., Some(&Stretching))` asks it; the verdict is `Drop { first, own_moves }` (the plan is that step) or `Silent { why }` (not a no). Its interface is in stretch.rs's head.
//!   limits.rs    PLAN 79.78 (ledger row 87): the ONE file of the numbers that bound work (`Limits` and the named constants).
//!
//! THE INTERFACE (as the plan wrote it, with the changes marked CHANGED and the reason in the BUILT note).
//!   `Goal { side: Role, says: Formula }`   the ONE form of a goal. A lack is a formula of one literal; an end is an 'and'; a row that must go on holding is a conjunct that holds; "another unit than this one" is said with layer 0's `differ`; the other side's goal is `Not` of ours. Nothing else.
//!   `analyse(game, board, state, side, roots, priority, judge, limits, memory, stretch) -> Analysis`   (CHANGED: `judge`, the given worths for the exchange, is an argument; the plan left it out; 79.78: `stretch: Option<&Stretching>` is the stretch search of 79.76 and 79.77, asked beside the analysis then and now an argument of it) reads the position into the memory and returns `Analysis { root_ids, plan, left_in_heap, stats, goals, stretches, .. }`.
//!       Asked again after `memory.step(change)` it reads again only what the change marked and what the heap then reaches.
//!   PLAN 79.98 `analyse_until(game, board, state, side, roots, priority, judge, limits, memory, stretch, long, until: Option<Key>, keep: &mut Keep) -> (Analysis, Option<Key>)`   `analyse` that may be LEFT (`Arena::run(asks, until) -> Ran { Done, Aside { best } }`): the second answer is the key the best item fell to, the arena stays in `keep` (`Keep::of(gain, ours)` puts item keys on the proposal's scale; `Long::of(stretch)` the functions of the stretch that outlive the call) and the next call with the same `keep` takes it up again (the stretch's `pictures` asked anew, no goal made twice). The arena's working memory is lent for each use (`Arena::lend`). `analyse` is this with no `until` and nothing kept. Called by `roots.rs` (`read_end_made`, `read_roots_until`) for the proposals of the decision, and by `analyse`.
//!   STEP 0 OF PLAN 79.98, READ: an item's key on a stretch is `Priority::key(&Open)`: gain times chance over `Open::moves()` = own moves made (`Pos::own`) plus the distance still to go (`Numbers::total`, else the parts unmet = the count of lacks of the picture there); so an own move made with the count of lacks not falling raises `moves` by one and the key falls, and a move after which it falls by one leaves the key as it was. The key is the progress as a difference; no formula was written for it.
//!   PLAN 79.99 (SYSTEM_SPEC 11 "The weight of a line: what a position is worth reading is divided among the replies of the side that defends; a forced reply keeps it whole"; ledger rows 104, 103, 92, 102), THE WEIGHT OF A LINE ORDERS THE READING OF A STRETCH:
//!       `Open::weight: f64`   the weight of the line the item stands on, in (0, 1]; 1 for an item with no line of replies below the position the reading started at (a picture, a defect, a position put in by a proposal).
//!       `Pos::weight: f64` (stretch.rs)   on a stretch: the root position 1; a position made after a reply to a step of the asker's: its parent's weight over the count of legal replies the defending side (the side that is not the stretch's asker, whoever that is) had there, those that end the game at once counted. MADE ONLY by `stretch::weight_below`; a single reply keeps it whole.
//!       `Chance::of_line(outlook, weight) -> f64`   the ONE door: proven 1, refuted 0, unread the weight. `GainChanceOverMoves::key` reads it for a position of a stretch (`Opening::Position`) and nowhere else is the weight read: not the mixture, not the choice, not the decider's stop. `Limits::weight_orders` false puts weight 1 into the item (the placeholder's value), so the order is as before; the weight itself and its calibration rows (`DropStats::weight_read`, `weight_proven`, by halvings of the weight; meter points `tactics.weight_read_<n>`, `tactics.weight_proven_<n>`) are gathered either way and read by no decision.
//!       DEBT: a picture, a defect and a proposal not yet made have no line of replies: they keep their chance (`Hopeful`, `unread_by_near`).
//!   `Plan { steps: Vec<Step> }`, `Step { from, to, serves: EntryId }`   every step playable on the board the steps before it leave, read there.
//!   `how_far(id, memory) -> Option<HowFar>`   the memory's, asked for any goal of the arena.
//!   `Priority::key(&Open, &HowFar) -> Key`   the one order; `GainChanceOverMoves { chance }` the one implementation (79.78: stake, 79.93: gain, times chance over the own moves made plus the distance still to go; the replies a gap takes for granted and the own moves since the best enter the key here and nowhere else).
//!   `Chance::of(kind, &Numbers) -> f64`   the chance of an opening coming out (ledger row 86); `Hopeful` is the one implementation and returns one: a PLACEHOLDER, to be replaced by the table sleep counts. No other place in the layer holds a chance or a discount.
//!   `Outcome { kind, numbers, made, became }` and `outcomes_of(memory, &ids)`   what became of every goal opened (`Became::Had { own_moves } | NotHad | Left`), read from the memory's entries (a goal's verdict is part of its entry); the driver writes the rows.
//!       (CHANGED: the 79.70 `order` of the means inside a goal is gone: there is no second expansion order.)
//!   `replies(game, board, after, goal, rest, target, judge) -> (Vec<Reply>, usize)`   (replies.rs) the other side's means toward `Not(goal.says)`, every legal reply classed once.
//!   NOT BUILT (said, failing loudly where reached): GAPS (a condition with the board beyond it, `step_gap` of the memory is not called), KEEP as a goal that holds and the move is ours (the stretch asks the memory for the moves that keep; the arena does not), 'or' of formulas that are not rows, a stretch under a goal that is not a root.
//!   (PLAN 79.76: what takes the place of the greedy part of an 'and' that cannot be had whole is the DROP, the memory's `parts_count`, `would_mark` and `target_of` under it.)
//!
//! INSIDE. A node is a GOAL (a literal has MEANS; an 'and' has parts HAD TOGETHER), a MEANS with its DEFECTS (each an answer of the game or of the exchange, each with the goals that remove it), all in ONE arena; everything open waits in ONE `BinaryHeap` with the one key; every defect becomes a goal and nothing is refused for a defect.
pub mod arena;
pub mod asked;
pub mod bench;
pub mod drop;
pub mod entries;
pub mod kept;
pub mod record;
pub mod reading;
pub mod replies;
pub mod shell;
pub mod show;
pub mod stretch;

pub use arena::{assign_stops, Cand, Ran};
pub use drop::{Drop, DropStats, Found, Measure, NodeReader, Numbers, Read, Strat, StratReply, Technique, Value};
pub use crate::limits::Limits;
pub use stretch::{Answer, MoveTrace, PicTrace, PictureAsk, PosTrace, Probe, ReplyTrace, StretchTrace, Stretching};
pub use entries::{change_of, facts_of, goal_id, index_of, outcome_of, outcomes_of, ReadStats};
pub use reading::{defects, defects_asked, means_asked, means_lazy, stops_lazy, parse, Shape, play_plan, replay, reread, start_of, DefectKind, Defect, How, Means, Part, Replay};
pub use show::{render, Shown, ShownDefect, ShownMeans, Status};

use crate::ledger::Judge;
use crate::need::row_words;
use arena::{Arena, Up};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::working::{EntryId, HowFar, WorkingMemory};

// ------------------------------------------------------------------------------------------------------------------------------ the goal

/// A goal: a side and what it says (a formula of layer 0 over layer 1's rows). The ONE form. PLAN 79.93: it carries no stake: what having a goal gives is the outcomes of the state in which it is had (`shell::Worth`), said where goals are compared (the proposals and the choice of `roots.rs`), never in the goal.
#[derive(Debug, Clone, PartialEq)]
pub struct Goal { pub side: Role, pub says: Formula }

impl Goal {
    /// A goal of one literal row.
    pub fn new(side: Role, row: Lit) -> Goal { Goal { side, says: Formula::Lit(row) } }
    /// A goal that says a formula.
    pub fn says(side: Role, says: Formula) -> Goal { Goal { side, says } }
    /// The same goal with rows that must go on holding as conjuncts (rows that hold now are kept; a row that does not is a lack of the goal).
    pub fn keeping(mut self, rows: Vec<Lit>) -> Goal {
        if rows.is_empty() { return self; }
        let mut parts = match self.says { Formula::And(p) => p, f => vec![f] };
        parts.extend(rows.into_iter().map(Formula::Lit));
        self.says = Formula::And(parts);
        self
    }
    /// The goal said in words.
    pub fn says_words(&self) -> String { formula_words(&self.says) }
}

pub fn formula_words(f: &Formula) -> String {
    match f {
        Formula::Lit(l) => row_words(l),
        Formula::And(p) => p.iter().map(formula_words).collect::<Vec<_>>().join(" & "),
        Formula::Or(p) => format!("({})", p.iter().map(formula_words).collect::<Vec<_>>().join(" | ")),
        Formula::Not(b) => format!("not [{}]", formula_words(b)),
        other => format!("{other:?}"),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the priority

/// PLAN 79.89, WHAT THE READING SAYS OF A GOAL (SYSTEM_SPEC 11 "The answer comes out of the key"; ledger row 92): `Proven` (had against every reply the mirror reads: the stretch reached its floor on every reply, or the goal holds now), `Refuted` (no way, or some reply leaves no way within the moves allowed), `Unread` (nothing was read against the replies: the placeholder `Hopeful` gives, the one place where the counted table of row 86 will come). It is set by the reading, kept with the goal's entry in the memory, and read by `Chance::of`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outlook { Proven, Refuted, Unread }

impl Outlook {
    pub fn word(self) -> &'static str { match self { Outlook::Proven => "proven", Outlook::Refuted => "refuted", Outlook::Unread => "unread" } }
    pub fn from_word(w: &str) -> Outlook { match w { "proven" => Outlook::Proven, "refuted" => Outlook::Refuted, _ => Outlook::Unread } }
}

/// PLAN 79.89, THE ONE SCALE OF SINGLE MOVES FOR BOTH SIDES (SYSTEM_SPEC 11 "The answer comes out of the key", (c) and (f)): a goal of ours in `own_moves` own moves is had `own_moves - 1` replies from now (`2n - 1` single moves); a goal of the other side in `own_moves` own moves is had after that many of our moves (`2m`); a goal PROVEN forced has the moves of its first step only (`n = 1`: "that distance effectively becomes 1"). It is said here once; nothing else converts.
pub fn single_moves(ours: bool, own_moves: u32, proven: bool) -> u32 {
    let n = if proven { 1 } else { own_moves.max(1) };
    if ours { 2 * n - 1 } else { 2 * n }
}

/// What an open item of the heap is: a defect of a means (as before), a PICTURE of a root (a stretch is to be looked for toward it), or a POSITION on a stretch (PLAN 79.78).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opening { Defect(DefectKind), Picture, Position }

impl Opening {
    pub fn word(self) -> String { match self { Opening::Defect(k) => format!("defect:{}", k.word()), Opening::Picture => "picture".into(), Opening::Position => "position".into() } }
}

/// What the priority is shown of an open item: the whole chain above it (a means needs ALL its defects removed, a goal needs ONE of its means), how many rows could remove it, the own moves MADE on the way to it and the DISTANCE still to go (for a defect: the own moves of the cheapest plan through it, none made; for a position on a stretch: the total of the picture's distance there, the own moves of the stretch made), and (from a gap) the replies taken for granted. `numbers` are what its maker named (empty for a defect).
#[derive(Debug, Clone)]
pub struct Open { pub what: Opening, pub alts: usize, /** PLAN 79.89: what the reading says of the goal this item belongs to (`Chance::of` turns it into the chance of the key) */ pub outlook: Outlook, /** PLAN 79.99: the weight of the line the item stands on, in (0, 1]; 1 where it has no line of replies (`Chance::of_line`); `Limits::weight_orders` false puts 1 here */ pub weight: f64, /** own moves made on the way */ pub made: u32, /** the distance in moves still to go */ pub distance: u32, pub depth: u32, pub replies: u32, pub numbers: Numbers }

impl Open {
    /// The own moves made and the distance still to go.
    pub fn moves(&self) -> u32 { self.made.saturating_add(self.distance) }
}

/// The key: gain times chance over moves (the greater ratio first), then, inside one means, the defect with fewer rows that could remove it (the least likely to be removed) first. PLAN 79.93: `gain` is what having the goal adds to the score of the game (`Outcomes::score`, SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game"): the key is the ORDER of reading and never the value of a move. Inside the arena (one reading, whose goals are all of one proposal) every item has gain one, so it orders by chance over moves as it always did; the proposals and the goals of the decision carry their own gain (`Key::of`). A goal of chance nought or of gain not above nought has the least key.
#[derive(Debug, Clone, Copy)]
pub struct Key { pub gain: f64, pub chance: f64, pub moves: u32, pub within: u32 }

impl Key {
    /// The key of a goal of this gain and chance, over this many single moves.
    pub fn of(gain: f64, chance: f64, moves: u32) -> Key { Key { gain, chance, moves, within: 0 } }
    /// The expected gain, before it is divided by the moves.
    pub fn expected(&self) -> f64 { self.gain * self.chance }
    /// Whether the key is of a goal that can add nothing (chance nought, or a gain not above nought).
    pub fn dead(&self) -> bool { self.chance <= 0.0 || self.gain <= 0.0 }
}

impl Ord for Key {
    fn cmp(&self, o: &Key) -> std::cmp::Ordering {
        use std::cmp::Ordering::*;
        let (sm, om) = (self.moves as f64, o.moves as f64);
        let first = match (self.dead(), o.dead()) {
            (true, true) => Equal,
            (true, false) => Less,
            (false, true) => Greater,
            _ => (self.expected() * om).partial_cmp(&(o.expected() * sm)).unwrap_or(Equal),
        };
        first.then(o.within.cmp(&self.within))
    }
}
impl PartialOrd for Key { fn partial_cmp(&self, o: &Key) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl PartialEq for Key { fn eq(&self, o: &Key) -> bool { self.cmp(o) == std::cmp::Ordering::Equal } }
impl Eq for Key {}

/// THE CHANCE OF AN OPENING COMING OUT (ledger row 86): ONE place behind the `Priority` interface, the kind of the opening (`Opening::word`) and the numbers its maker named. It orders the reading and never enters a value; no oracle.
pub trait Chance {
    fn name(&self) -> &'static str;
    /// The chance of a goal the reading has not settled (`Outlook::Unread`): the one place the counted table will come.
    fn unread(&self, kind: &str, numbers: &Numbers) -> f64;
    /// PLAN 79.89: the chance the reading sets: one where it is proven, nought where it is refuted, `unread` where it is not read.
    fn of(&self, outlook: Outlook, kind: &str, numbers: &Numbers) -> f64 { match outlook { Outlook::Proven => 1.0, Outlook::Refuted => 0.0, Outlook::Unread => self.unread(kind, numbers) } }
    /// PLAN 79.93: the chance of a goal not yet read, by its nearness: `per_move` (`Limits::unread_per_move`) to the power of the own moves its proposer says it needs. Used by the proposals and the decision, never by the arena's own heap (that is `unread`).
    fn unread_by_near(&self, near: u32, per_move: f64) -> f64 { per_move.powi(near as i32) }
    /// PLAN 79.93: the chance a reading sets for a goal that needs `near` own moves: one proven, nought refuted, `unread_by_near` unread.
    fn set_by(&self, outlook: Outlook, near: u32, per_move: f64) -> f64 { match outlook { Outlook::Proven => 1.0, Outlook::Refuted => 0.0, Outlook::Unread => self.unread_by_near(near, per_move) } }
    /// PLAN 79.99, THE ONE DOOR OF THE WEIGHT (ledger row 104): the chance of a position on a line of replies: one proven, nought refuted, the weight of the line where it is unread. It orders the reading and never enters a value.
    fn of_line(&self, outlook: Outlook, weight: f64) -> f64 { match outlook { Outlook::Proven => 1.0, Outlook::Refuted => 0.0, Outlook::Unread => weight } }
}

/// PLACEHOLDER: the chance is one for everything, said so. To be replaced by the table every sleep counts from the written-out outcomes (`Outcome`); a goal with no count starts hopeful so that it is tried. This is the ONE implementation of `Chance` in the layer.
pub struct Hopeful;

impl Chance for Hopeful {
    fn name(&self) -> &'static str { "hopeful (PLACEHOLDER: one for everything)" }
    fn unread(&self, _kind: &str, _numbers: &Numbers) -> f64 { 1.0 }
}

/// THE ORDER OF READING: the one key. Never a value and never a cut.
pub trait Priority {
    fn name(&self) -> &'static str;
    /// The key of an open item (the greater is read first): `how_far` is the memory's answer for the goal it belongs to.
    fn key(&self, open: &Open, far: &HowFar) -> Key;
}

/// Gain times chance over moves: the own moves made plus the distance still to go, the replies a gap takes for granted and the own moves made since the best the goal reached. The ONE implementation of `Priority`.
pub struct GainChanceOverMoves<'a> { pub chance: &'a dyn Chance }

/// The priority with the placeholder chance (what every caller that has no table gives).
pub const HOPEFUL_PRIORITY: GainChanceOverMoves<'static> = GainChanceOverMoves { chance: &Hopeful };

impl Priority for GainChanceOverMoves<'_> {
    fn name(&self) -> &'static str { "gain_chance_over_moves" }
    fn key(&self, o: &Open, far: &HowFar) -> Key {
        let numbers = match o.what { Opening::Defect(_) => Numbers { unmet: far.unmet, parts: far.parts, own_needed: far.own_needed, maker: vec![] }, _ => o.numbers.clone() };
        let chance = if o.what == Opening::Position { self.chance.of_line(o.outlook, o.weight) } else { self.chance.of(o.outlook, &o.what.word(), &numbers) };
        Key { gain: 1.0, chance, moves: o.moves().saturating_add(o.replies).saturating_add(far.since), within: o.alts as u32 }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ verdicts and counts

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutWhy { Limit, Budget, NoPass, Unread, Heap }

impl CutWhy { pub fn word(self) -> &'static str { match self { CutWhy::Limit => "limit", CutWhy::Budget => "budget", CutWhy::NoPass => "no_pass", CutWhy::Unread => "unread", CutWhy::Heap => "heap" } } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leaf { NoMeans, NoRemedy, Loop, NoJoint }

impl Leaf { pub fn word(self) -> &'static str { match self { Leaf::NoMeans => "no_means", Leaf::NoRemedy => "no_remedy", Leaf::Loop => "loop", Leaf::NoJoint => "no_joint_plan" } } }

/// Why a goal is no: the defects from the goal down (each with the places that make it so) and the leaf where the chain ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cause { pub chain: Vec<(DefectKind, Vec<Place>)>, pub leaf: Leaf }

impl Cause {
    /// The deepest word: the last defect of the chain, else the leaf.
    pub fn deepest(&self) -> String { match self.chain.last() { Some((k, _)) => format!("{}/{}", k.word(), self.leaf.word()), None => self.leaf.word().to_string() } }
    pub fn words(&self) -> String { let mut v: Vec<&str> = self.chain.iter().map(|c| c.0.word()).collect(); v.push(self.leaf.word()); v.join(" > ") }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Holds,
    /// a means with no defect: the unit's step
    OneMove { from: Place, to: Place },
    /// the steps in order carry out in this many own moves
    Needs { own_moves: u32 },
    No(Cause),
    Cut(CutWhy),
    /// PLAN 79.76: the goal cannot be had whole within the limit and a DROP was found: the plan is its first step
    Drop { first: (Place, Place), own_moves: u32 },
    /// PLAN 79.76: no drop was found (the cause said); not a no
    Silent { why: String },
    /// PLAN 79.81: the stretch is silent and there is no whole plan: the tree gives a HOLDING step (the KEEP), with its cause
    Hold { first: (Place, Place), why: String },
}

impl Verdict {
    pub fn word(&self) -> &'static str { match self { Verdict::Holds => "holds", Verdict::OneMove { .. } => "one_move", Verdict::Needs { .. } => "needs", Verdict::No(_) => "no", Verdict::Cut(_) => "cut", Verdict::Drop { .. } => "drop", Verdict::Silent { .. } => "silent", Verdict::Hold { .. } => "hold" } }
    /// The own moves the verdict says (None for no and cut).
    pub fn cost(&self) -> Option<u32> { match self { Verdict::Holds => Some(0), Verdict::OneMove { .. } => Some(1), Verdict::Needs { own_moves } => Some(*own_moves), _ => None } }
    pub fn said(&self) -> bool { self.cost().is_some() }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats { pub goals: u64, pub means: u64, pub defects: u64, pub cut_limit: u64, pub cut_budget: u64, pub loops: u64, /** defects read, defects left in the heap, defects dropped because their key was no better than a plan found */ pub read: u64, pub heap_left: u64, pub pruned: u64, /** two-step means made because no one-move means was free of defects */ pub far_made: u64, /** readings of an 'and' whose assignments hit the named fuse */ pub assign_fuse: u64, /** PLAN 79.78: the pictures and the positions of stretches opened, and the items of stretches left in the heap */ pub stretch_opened: u64, pub stretch_left: u64, /** PLAN 79.81: defects not read because their key was no better than the key of what their root had settled */ pub stopped: u64 }

/// One opening in the order of the heap's giving: the root it belongs to, what it is (a defect, a picture, a position), the picture it is on (the place's name, empty for a defect), the goal, the own moves made and the distance to go, and the chance.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadLog { pub order: usize, pub end: usize, pub what: Opening, pub picture: String, pub goal: String, pub made: u32, pub distance: u32, pub chance: f64 }

// ------------------------------------------------------------------------------------------------------------------------------ what became of a goal

/// WHAT BECAME OF A GOAL (SYSTEM_SPEC 11 "The search for a stretch ... is in the one heap", decided (3); ledger row 86): had (after how many own moves), not had when the line ended (the search found no way, within what it was allowed), or left (the search went to a better item and did not come back, or the budget ended it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Became { Had { own_moves: u32 }, NotHad, Left }

impl Became {
    pub fn word(self) -> &'static str { match self { Became::Had { .. } => "had", Became::NotHad => "not_had", Became::Left => "left" } }
}

/// One goal opened, given back: its kind (`removal:<defect>`, `part`, `picture`, `root`), the numbers its maker named, the own moves made on the way to it, and what became of it. The driver writes these as rows; sleep counts them into the table that replaces `Hopeful`. Nothing is written to the real store.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome { pub kind: String, pub numbers: Numbers, pub made: u32, pub became: Became, /** PLAN 79.89: what the reading said of the goal, kept in its entry */ pub outlook: Outlook }

impl Outcome {
    /// The row as one JSON line.
    pub fn line(&self) -> String { entries::outcome_json(self).to_string() }
}

// ------------------------------------------------------------------------------------------------------------------------------ the analysis

/// A step of a plan: the unit moves from one place to another; `serves` is the entry of the root goal the plan is for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step { pub from: Place, pub to: Place, pub serves: EntryId }

/// The plan of the first root, in the order given, that has a way to be carried out in at least one own move: every step playable on the board the steps before it leave, read there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan { pub steps: Vec<Step> }

/// What one reading of a position returns.
#[derive(Debug, Clone)]
pub struct Analysis {
    /// the entry of each root goal, in the order given
    pub root_ids: Vec<EntryId>,
    pub plan: Option<Plan>,
    /// the open defects left in the heap, unread (counted and said)
    pub left_in_heap: u64,
    pub stats: Stats,
    /// what was asked of the memory and what it held (carried and read again)
    pub read: ReadStats,
    /// the arena read out, one per root, for a print or a test
    pub shown: Vec<Shown>,
    /// PLAN 79.76: the first steps of the tree's means toward any unmet part of the first root (each legal now)
    pub steps: Vec<(Place, Place)>,
    /// PLAN 79.77: every way the first root with a plan is carried out (cheapest first), each the steps in order: the walk asks the next best when the first step brings the line round
    pub plans: Vec<Vec<(Place, Place)>>,
    /// PLAN 79.78: the stretch asked of each root whose verdict is no only because it cannot be had whole (None: not asked)
    pub stretches: Vec<Option<Drop>>,
    /// PLAN 79.78: the entries of every goal opened in this reading (roots, parts, removals, pictures), in the order they were made: `outcomes_of` reads what became of each from the memory
    pub goals: Vec<EntryId>,
    /// the openings in the order the heap gave them
    pub log: Vec<ReadLog>,
    /// PLAN 79.81: the holding step the tree gives where the root's stretch is silent and there is no whole plan (the verdict is then `Hold`; the plan is that step; the carried target is not changed)
    pub hold: Option<Hold>,
    /// PLAN 79.82: the root (an index into the roots given) that has the end of the game for us in one own move, after which the other side has no answer: its plan is the answer and nothing was read after it
    pub won: Option<usize>,
    /// PLAN 79.83 STEP 1: the stretch read out for a print or a test (None where none was asked)
    pub trace: Option<StretchTrace>,
    /// PLAN 79.94: what the stretch asked of the first root counted, whether it settled or not (None where none was asked): `limit` says a line was left unread at a limit of own moves or of positions, `spent` that the budget of positions was used, `read_to` the own moves it was asked to read to
    pub stretch_stats: Option<DropStats>,
    /// PLAN 79.101: the number of the recorder's reading this analysis was made in (`bench::Recorder`), where `Limits::whole_reading` is on; None else. Read by the bench driver only.
    pub bench_reading: Option<u32>,
}

impl Analysis {
    /// PLAN 79.94, used by PLAN 79.100 (2) too: whether the reading ended unread at a limit of own moves that a deeper asking could pass (the budget of positions or the clock being spent is not one: the same would be spent again). THE ONE PLACE of the question; the decision's agenda (`roots.rs`, one own move deeper through the proposer) and the walk's widening (`plantree.rs`, one own move wider in place) both ask it here.
    pub fn deeper_could(&self) -> bool { self.stretch_stats.as_ref().is_some_and(|s| s.limit && !s.spent) }
}

/// PLAN 79.81: A HOLDING STEP (the KEEP of the design; SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"): among our steps at the root position (the stretch's candidates), one after which, against EVERY legal reply, the measure's first number is not above its value now, no unit of ours is lost, the game does not end without our win and the position has not come round; the one with the lowest worst value after the replies (the measure's tuple: the total, then ours), then the fewest steps the other side's unit of the target kind can still make. `picture` is the picture whose value was held, `worst` the greatest value after any reply, `now` the value at the root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hold { pub first: (Place, Place), pub name: String, pub picture: String, pub worst: Value, pub now: Value, pub cause: String }

/// PLAN 79.98: the rows of progress of a finished reading, counted as meter calls (`tactics.progress_kept`: positions whose count of lacks fell, `tactics.progress_lost`: those whose did not; `_proven`: of those, the ones under a proven goal). Gathered, read by no decision.
fn progress_counted(s: &DropStats) {
    use crate::meter_points::{PROGRESS_KEPT, PROGRESS_KEPT_PROVEN, PROGRESS_LOST, PROGRESS_LOST_PROVEN};
    for _ in 0..s.progress_fell { cs_base::meter::count(&PROGRESS_KEPT); }
    for _ in 0..s.progress_fell_proven { cs_base::meter::count(&PROGRESS_KEPT_PROVEN); }
    for _ in 0..s.progress_not_fell { cs_base::meter::count(&PROGRESS_LOST); }
    for _ in 0..s.progress_not_fell_proven { cs_base::meter::count(&PROGRESS_LOST_PROVEN); }
    // PLAN 79.99: the rows of calibration of the weight, one call of the meter for each position, by halvings
    for (r, n) in s.weight_read.iter().enumerate() { for _ in 0..*n { cs_base::meter::count(crate::meter_points::WEIGHT_READ[r]); } }
    for (r, n) in s.weight_proven.iter().enumerate() { for _ in 0..*n { cs_base::meter::count(crate::meter_points::WEIGHT_PROVEN[r]); } }
}

/// PLAN 79.98: THE FUNCTIONS OF A STRETCH THAT OUTLIVE ONE CALL: `end_at` and `gain_at` of a `Stretching`, given with the lifetime of the arena that is kept (a reading set aside is taken up again by a later call, when the call's own `Stretching` is gone, whose `pictures` are asked again then).
pub struct Long<'k, S> { pub end_at: Option<&'k dyn Fn(&mut WorkingMemory, &S) -> Option<Goal>>, pub gain_at: Option<&'k dyn Fn(&S) -> Vec<Goal>> }
impl<'k, S> Clone for Long<'k, S> { fn clone(&self) -> Self { *self } }
impl<'k, S> Copy for Long<'k, S> {}
impl<'k, S> Long<'k, S> {
    /// The functions of the caller's stretch (none where none is asked).
    pub fn of(stretch: Option<&Stretching<'k, S>>) -> Long<'k, S> { Long { end_at: stretch.and_then(|s| s.end_at), gain_at: stretch.and_then(|s| s.gain_at) } }
}

/// PLAN 79.98: THE KEPT ARENA OF ONE PROPOSAL'S READING (SYSTEM_SPEC 11 "Progress is a rank on the goal ..."; ledger row 103). `Keep::of(gain, ours)` is the keep of a proposal that is to be read for `gain` (None: the reading yields to nothing); `analyse_until` puts the arena into it when a run is set aside, and takes it out when the proposal is taken up again. The searcher holds one per proposal set aside, by the proposal's id, and drops it at the end of the decision. The arena's working memory is lent at each use (`Arena::lend`).
pub struct Keep<'k, G: Game + Placed, J: Judge> { held: Option<Box<Arena<'k, G, J>>>, scale: Option<(f64, bool)> }
impl<'k, G: Game + Placed, J: Judge> Keep<'k, G, J> {
    /// A keep that holds nothing, for a reading made in one run (the key is not compared to any).
    pub fn empty() -> Self { Keep { held: None, scale: None } }
    /// A keep for a reading of a proposal of this gain and side: the item keys are compared on the proposal's scale.
    pub fn of(gain: Option<f64>, ours: bool) -> Self { Keep { held: None, scale: gain.map(|g| (g, ours)) } }
    /// Whether a reading is kept in it (set aside, to be taken up again).
    pub fn is_set(&self) -> bool { self.held.is_some() }
}

/// READ A POSITION (see the head): `roots` are goals of `side`, each read in ONE arena from ONE heap; `state` is the position (the side to move, or the other side's turn passed). PLAN 79.78: `stretch` is the ask of the search for a stretch that ends nearer: for the first root, where it cannot be had whole within the limit (`no_joint_plan`, or cut by the limit), every picture of the root is a goal of the same arena and every position on a stretch an open item of the same heap (stretch.rs); found: the verdict is `Drop` with the first step and the plan is that step; silent: the verdict says why and is not a no. PLAN 79.98: `analyse` is `analyse_until` with no `until` and nothing kept: the arena is run to its end.
#[allow(clippy::too_many_arguments)]
pub fn analyse<G: Game + Placed, J: Judge>(game: &G, board: &Static, state: &G::State, side: Role, roots: &[Goal], priority: &dyn Priority, judge: &J, limits: Limits, memory: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>) -> Analysis {
    analyse_until(game, board, state, side, roots, priority, judge, limits, memory, stretch, Long::of(stretch), None, &mut Keep::empty()).0
}

/// PLAN 79.98, `analyse` THAT MAY BE LEFT (the arena's `run(asks, until)`): where `until` is given and the best item's key (on the keep's scale) falls below it, the run ends with `Some(best)` as the second answer; the Analysis is then the reading as it stands (what is read, the rest unread: `settle` says `Left` of it as it does where the budget ends a reading), and the arena stays in `keep` to be taken up again by a call with the same `keep`, which asks the stretch's `pictures` anew and runs on; no goal is made twice. Whether it is taken up or not, nothing is written of what was not read.
#[allow(clippy::too_many_arguments)]
pub fn analyse_until<'k, G: Game + Placed, J: Judge>(game: &'k G, board: &'k Static, state: &G::State, side: Role, roots: &[Goal], priority: &'k dyn Priority, judge: &'k J, limits: Limits, memory: &mut WorkingMemory, stretch: Option<&Stretching<G::State>>, long: Long<'k, G::State>, until: Option<Key>, keep: &mut Keep<'k, G, J>) -> (Analysis, Option<Key>) {
    let Some(s0) = start_of(game, state, side) else {
        let shown = roots.iter().map(|r| Shown::cut(r.clone(), limits.k, CutWhy::NoPass)).collect();
        return (Analysis { root_ids: vec![], plan: None, left_in_heap: 0, stats: Stats::default(), read: ReadStats::default(), shown, steps: vec![], plans: vec![], stretches: vec![], goals: vec![], log: vec![], hold: None, won: None, trace: None, stretch_stats: None, bench_reading: None }, None);
    };
    let asking = stretch.filter(|_| limits.stretch_depth > 0 && !roots.is_empty());
    let taken = keep.held.take();
    // the pictures are asked of the memory at the position the reading began at (a reading taken up again asks them anew, the same)
    let asks: Vec<PictureAsk<G::State>> = match asking { Some(st) => (st.pictures)(&mut *memory, &taken.as_ref().map(|a| a.s.clone()).unwrap_or_else(|| s0.clone())), None => vec![] };
    let (root_ids, mut plan, mut shown, steps, mut plans, left_in_heap, stats, read, log, goals, mut stretched, held, mut won_at, trace, ran, bench_reading) = {
        let resumed = taken.is_some();
        let mut a: Arena<'k, G, J> = match taken { Some(b) => *b, None => Arena::new(game, judge, priority, board, s0.clone(), side, roots, limits) };
        a.lend(&mut *memory);
        if !resumed {
            a.scale = keep.scale;
            for r in roots { let i = a.make_goal(r.clone(), limits.k, Up::Root, None, 0); a.roots.push(i); }
            a.end_at = long.end_at.filter(|_| asking.is_some());
            a.gain_at = long.gain_at.filter(|_| asking.is_some());
            if let Some(st) = asking { if !asks.is_empty() { let root = a.roots[0]; a.begin_stretch(st, &asks, root); } }
        }
        let ran = a.run(&asks, until);
        a.choose_stretch();
        a.settle();
        let shown: Vec<Shown> = a.roots.iter().map(|&i| a.shown_g(i)).collect();
        let root_ids: Vec<EntryId> = a.roots.iter().filter_map(|&i| a.gn[i].eid).collect();
        let mut plan = None;
        let mut plans: Vec<Vec<(Place, Place)>> = vec![];
        // PLAN 79.89 (SYSTEM_SPEC 11 "The answer comes out of the key"): the root whose way is the plan is the root of the GREATEST KEY (stake times chance over the single moves of its cheapest way: `Arena::root_key`), the first given where keys are equal; nothing is taken from a list in its order and nothing is answered first by a rule
        let mut plan_chain: Option<Vec<usize>> = None;
        let mut best: Option<(usize, Vec<Cand>, Key)> = None;
        for &i in &a.roots {
            let cs: Vec<Cand> = a.cands_g(i).into_iter().filter(|c| c.cost > 0).collect();
            let Some(c0) = cs.first() else { continue };
            let k = a.root_key(i, c0.cost);
            if best.as_ref().is_none_or(|b| k > b.2) { best = Some((i, cs, k)); }
        }
        if let Some((i, cs, _)) = best {
            let serves = a.gn[i].eid.unwrap_or(0);
            plan_chain = Some(cs[0].chain.clone());
            plan = Some(Plan { steps: cs[0].plan.iter().map(|&(from, to)| Step { from, to, serves }).collect() });
            plans = cs.iter().map(|c| c.plan.clone()).collect();
        }
        let steps = a.first_steps();
        let won_at: Option<usize> = None;
        let stretched = a.finish_stretch(asking, &asks);
        let held = if matches!(stretched, Some(Drop::Silent { .. })) { a.find_hold() } else { None };
        let trace = a.trace();
        let bench_reading = a.bench_finish(plan_chain.as_deref());
        let mut goals: Vec<EntryId> = vec![];
        for n in &a.gn { if let Some(e) = n.eid { if !goals.contains(&e) { goals.push(e); } } }
        let aside = matches!(ran, Ran::Aside { .. });
        // PLAN 79.98: the rows of progress of a reading that is over are counted (the meter), once; read by no decision
        if !aside { if let Some(Drop::Found(f)) = &stretched { progress_counted(&f.stats); } else if let Some(Drop::Silent { stats, .. }) = &stretched { progress_counted(stats); } }
        let log = if aside { a.log.clone() } else { std::mem::take(&mut a.log) };
        let out = (root_ids, plan, shown, steps, plans, a.stats.heap_left, a.stats, a.rd, log, goals, stretched, held, won_at, trace, ran, bench_reading);
        a.lend(&mut *memory);
        if aside { keep.held = Some(Box::new(a)); }
        out
    };
    let stretch_stats: Option<DropStats> = match &stretched { Some(Drop::Found(f)) => Some(f.stats.clone()), Some(Drop::Silent { stats, .. }) => Some(stats.clone()), None => None };
    let mut asked: Vec<Option<Drop>> = vec![None; roots.len()];
    let mut hold: Option<Hold> = None;
    // PLAN 79.83: a root of the end (the caller gave `Stretching::end_at`) whose stretch is settled (against every reply the end of the game for us is had within the own moves allowed) is the end of the game forced: the stretch's first step is the plan whatever a whole plan of the root says (a whole plan answers no reply), `won` says so, and the strategy tree is the stretch's
    let win_forced = !roots.is_empty() && asking.is_some_and(|s| s.end_at.is_some()) && won_at.is_none() && matches!(stretched, Some(Drop::Found(_)));
    // PLAN 79.86: the same for a stretch for a root of GAIN (a worth stage): settled, its first step is the plan whatever a whole plan of the root says (the whole plan of a root of gain only bears on the unit: it answers no reply); `won` is not said, it is the end of the game that says it
    let gain_forced = !roots.is_empty() && asking.is_some_and(|s| s.gain_at.is_some()) && matches!(stretched, Some(Drop::Found(_)));
    if win_forced {
        if let Some(Drop::Found(f)) = &stretched {
            shown[0].verdict = Verdict::Drop { first: f.first, own_moves: f.own_moves };
            shown[0].plan = vec![f.first];
            plan = Some(Plan { steps: vec![Step { from: f.first.0, to: f.first.1, serves: root_ids.first().copied().unwrap_or(0) }] });
            plans = vec![vec![f.first]];
            won_at = Some(0);
        }
    }
    if gain_forced {
        if let Some(Drop::Found(f)) = &stretched {
            shown[0].verdict = Verdict::Drop { first: f.first, own_moves: f.own_moves };
            shown[0].plan = vec![f.first];
            plan = Some(Plan { steps: vec![Step { from: f.first.0, to: f.first.1, serves: root_ids.first().copied().unwrap_or(0) }] });
            plans = vec![vec![f.first]];
        }
    }
    if let Some(d) = stretched.take() {
        let whole_fails = win_forced || gain_forced || match &shown[0].verdict { Verdict::No(c) => matches!(c.leaf, Leaf::NoJoint | Leaf::NoMeans) && c.chain.is_empty(), Verdict::Cut(CutWhy::Limit) | Verdict::Cut(CutWhy::Heap) => true, _ => false };
        if whole_fails {
            match &d {
                Drop::Found(f) => {
                    shown[0].verdict = Verdict::Drop { first: f.first, own_moves: f.own_moves };
                    shown[0].plan = vec![f.first];
                    if plan.is_none() { plan = Some(Plan { steps: vec![Step { from: f.first.0, to: f.first.1, serves: root_ids.first().copied().unwrap_or(0) }] }); }
                }
                Drop::Silent { why, .. } => match &held {
                    // PLAN 79.81: silent is never a no and never nothing: the tree holds
                    Some(h) => {
                        shown[0].verdict = Verdict::Hold { first: h.first, why: format!("{} (the stretch is silent: {why})", h.cause) };
                        shown[0].plan = vec![h.first];
                        if plan.is_none() { plan = Some(Plan { steps: vec![Step { from: h.first.0, to: h.first.1, serves: root_ids.first().copied().unwrap_or(0) }] }); }
                        hold = held.clone();
                    }
                    None => shown[0].verdict = Verdict::Silent { why: why.clone() },
                },
            }
            asked[0] = Some(d);
        }
    }
    (Analysis { root_ids, plan, left_in_heap, stats, read, shown, steps, plans, stretches: asked, goals, log, hold, won: won_at, trace, stretch_stats, bench_reading }, match ran { Ran::Aside { best } => Some(best), Ran::Done => None })
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.91: THE SEARCHER (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (3); ledger rows 96, 95)

/// THE SEARCHER ON MAIN, ONE (`shell::Searcher`): the arena's plan and the stretch against every reply. `search` takes a made proposal and answers with the three answers of the shell and the reading they were taken from. A proposal that is a goal (the walk's) is read by `analyse` (the one arena, the one heap, the stretch asked of the nearer pictures the proposer gave); a proposal of roots (a root of `decide`) is read by `roots::RootsReading`. Behaviour is `analyse`'s: nothing is read that was not read before. Rows: where the gatherer is on, one SIMULATION row is written when the searcher answers.
pub struct ArenaSearcher<'g, 'r, 'p, G: Game + Placed, J: Judge> {
    /// the caller's stretch, whose pictures are the proposer's `below`
    pub stretch: Option<&'r Stretching<'p, G::State>>,
    /// the reading of roots (`decide` gives it; the walk does not)
    pub roots: Option<crate::roots::RootsReading<'r, G, J>>,
    pub gather: shell::Gathering<'g>,
    /// PLAN 79.102: the standard record of the last proposal answered (made only where `Limits::record` is on; taken by `Searcher::take_record`)
    pub record: Option<record::SearchRecord>,
}

/// The ways a reading of one goal gives: each whole plan of the goal (the cheapest first), its chance proven where a stretch was settled against every reply, else unread (nothing was read against the replies).
fn ways_of_reading(an: &Analysis) -> Vec<shell::Way> {
    let chance = if matches!(an.stretches.first(), Some(Some(Drop::Found(_)))) { Outlook::Proven } else { Outlook::Unread };
    let serves = an.root_ids.first().copied().unwrap_or(0);
    let mut plans: Vec<Vec<(Place, Place)>> = an.plans.clone();
    if plans.is_empty() { if let Some(p) = &an.plan { plans.push(p.steps.iter().map(|s| (s.from, s.to)).collect()); } }
    plans.into_iter().filter(|p| !p.is_empty()).map(|plan| shell::Way { first: plan[0], single_moves: single_moves(true, plan.len() as u32, false), gives_up: 0, chance, plan, serves, held: None }).collect()
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> ArenaSearcher<'g, 'r, 'p, G, J> {
    /// PLAN 79.102: THE SEARCHER'S STANDARD RECORD of one answer (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106). The goal and what it was asked to, the verdict the answer says, the first step given to the decider, and EVERY first step the reading met: those the stretch listed at the roots of its pictures (`DropStats::tried`, with the outcomes the worth gives the end of a settled step's worst line, asked here where the reading's door holds the worth) and then the first steps of the ways the answer gave that the stretch did not list, each with what became of it. Reads nothing the answer did not read (the worth, asked again of a line, is a measure: no decision reads it).
    fn record_of(&self, at: &shell::At<G, J>, p: &shell::Proposal<'p, G::State>, s: &shell::Searched) -> record::SearchRecord {
        use record::{step_name, Fate, SearchRecord, SearchVerdict, Tried};
        let places = at.g.place_names();
        let aim = format!("{:?} of {}", p.aim, if p.ours { "ours" } else { "theirs" });
        let goal = match p.aim { shell::Making::Whole => format!("{aim}: {}", shell::proposal_text(p, &places)), _ => aim };
        let ways: &[shell::Way] = match &s.found { shell::Found::Options(w) => w, _ => &[] };
        let verdict = match &s.found {
            shell::Found::Options(w) if w.iter().any(|x| x.chance == Outlook::Proven) => SearchVerdict::Proven,
            shell::Found::Options(w) if w.is_empty() => SearchVerdict::Refuted,
            shell::Found::Options(_) => SearchVerdict::Unread,
            shell::Found::TooFar(tf) => SearchVerdict::TooFar(tf.why.clone()),
            shell::Found::Uncertain { .. } => SearchVerdict::Unread,
        };
        let returned = ways.first().map(|w| step_name(&places, w.first));
        // the first steps the stretch met: kept by the roots' reading where the answer is a gain (a reading that failed keeps them too), else in the stretch's own verdict
        let from_gain = self.roots.as_ref().map(|r| std::mem::take(&mut *r.tried.borrow_mut())).unwrap_or_default();
        let from_read = || -> Vec<(Tried, Option<Strat>)> { match s.read.as_ref().and_then(|r| r.stretches.first()) { Some(Some(Drop::Found(f))) => f.stats.tried.clone(), Some(Some(Drop::Silent { stats, .. })) => stats.tried.clone(), _ => vec![] } };
        let met = if from_gain.is_empty() { from_read() } else { from_gain };
        let mut tried: Vec<Tried> = met.into_iter().map(|(mut t, strat)| {
            if let (Some(st), Some(r)) = (&strat, &self.roots) { t.left = r.cx.line_left(st); }
            t
        }).collect();
        for w in ways {
            let name = step_name(&places, w.first);
            if tried.iter().any(|t| t.first_step == name) { continue; }
            let mut t = Tried { first_step: name, ..Default::default() };
            match (&w.held, w.chance) {
                (Some(h), Outlook::Proven) => { t.became = Fate::Settled; t.why = format!("the reading kept the goal after every reply: {}", h.label); }
                (Some(h), Outlook::Refuted /* NATURAL: read, not written here */) => { t.became = Fate::Dead; t.why = format!("a reply leaves the goal not kept: {}", h.label); }
                (Some(h), Outlook::Unread) => { t.became = Fate::NotRead; t.why = format!("no reply was read against it (a way that bears on the goal): {}", h.label); }
                (None, c) => { t.became = if c == Outlook::Proven { Fate::Settled } else { Fate::NotRead }; t.why = "a step of a plan that serves no goal of ours as a way of its own".into(); }
            }
            if let Some(h) = &w.held { t.own_moves = Some(h.own_moves); t.worst = h.gain.map(|g| format!("gain {g:+.3} in score")).unwrap_or_else(|| "not had".into()); t.left = h.line; }
            tried.push(t);
        }
        // the step given to the decider: the stretch's own mark where it names that step, else the first of that name
        if let Some(r) = &returned {
            if !tried.iter().any(|t| t.returned && &t.first_step == r) { for t in tried.iter_mut() { t.returned = false; } if let Some(t) = tried.iter_mut().find(|t| &t.first_step == r) { t.returned = true; } }
        } else { for t in tried.iter_mut() { t.returned = false; } }
        SearchRecord { goal, asked_to: p.within, verdict, returned, tried }
    }
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> shell::Searcher<'p, G, J> for ArenaSearcher<'g, 'r, 'p, G, J> {
    fn name(&self) -> &'static str { "arena" }
    fn take_record(&mut self) -> Option<record::SearchRecord> { self.record.take() }
    fn search(&mut self, at: &shell::At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits) -> shell::Searched { self.search_until(at, mem, p, below, limits, None) }
    /// PLAN 79.98: a proposal of roots (the end's, the plain readings of units) is read by `RootsReading::read` through `analyse_until` and may be set aside; the arena is kept in the roots' reading (`RootsReading::kept`) under `p.id` and taken up again by the next call for the same proposal (no goal made twice). A goal of the walk (`Making::Whole`) and the stretch for a gain (their functions are local to the reading) are read in one run, as before.
    fn search_until(&mut self, at: &shell::At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> shell::Searched {
        // the stretch of the caller, its pictures the nearer sub-goals the proposer gives where the arena asks for them
        let pictures = |m: &mut WorkingMemory, s: &G::State| -> Vec<PictureAsk<G::State>> { below(m, s).into_iter().filter_map(|q| q.ask).collect() };
        let st = self.stretch.map(|st| Stretching { key: st.key.clone(), goal_kind: st.goal_kind.clone(), target: st.target, technique: st.technique.clone(), measure: st.measure.clone(), pictures: &pictures, show: st.show, end_at: st.end_at, gain_at: st.gain_at });
        let searched = match p.aim {
            shell::Making::Whole => match &p.goal {
                Some(goal) => {
                    let an = analyse(at.g, at.board, at.state, at.side, std::slice::from_ref(goal), &HOPEFUL_PRIORITY, at.judge, *limits, mem, st.as_ref());
                    let found = shell::Found::of_reading(&an, ways_of_reading(&an), limits);
                    shell::Searched { aside: None, found, read: Some(an), deeper: None }
                }
                None => shell::Searched { aside: None, found: shell::Found::Options(vec![]), read: None, deeper: None },
            },
            _ => match &self.roots {
                Some(r) => {
                    // the functions of the caller's stretch that outlive this call (the arena kept holds them)
                    let long: Long<'r, G::State> = Long::of(self.stretch);
                    let yielding = matches!(p.aim, shell::Making::End | shell::Making::Safety | shell::Making::TheirUnits(_) | shell::Making::OwnUnits(_));
                    let mut keep = match r.kept.borrow_mut().remove(&p.id) { Some(k) => k, None => Keep::of(p.gain, p.ours) };
                    let s = r.read(mem, p, limits, st.as_ref(), long, if yielding { until } else { None }, &mut keep);
                    if s.aside.is_some() { r.kept.borrow_mut().insert(p.id, keep); }
                    s
                }
                None => shell::Searched { aside: None, found: shell::Found::Options(vec![]), read: None, deeper: None },
            },
        };
        if limits.record { self.record = Some(self.record_of(at, p, &searched)); }
        if !p.goals().is_empty() { let found = &searched.found; self.gather.write(|| shell::simulation_row(p, found, &at.g.place_names(), self.roots.as_ref().and_then(|r| r.moved(found)))); }
        searched
    }
}

/// How far a goal is, asked of the memory for ANY goal of the arena by its entry (the goal's progress read from its formula, where it started, its best on the line).
pub fn how_far(id: EntryId, memory: &WorkingMemory) -> Option<HowFar> { memory.far_of(id) }

/// The plan played on the counterfactual boards, every step's defects read again, and whether the goal's rows hold after it (mended is not assumed).
pub fn replay_plan<G: Game + Placed, J: Judge>(game: &G, board: &Static, state: &G::State, goal: &Goal, plan: &[(Place, Place)], judge: &J) -> Replay {
    let wide = Formula::And(vec![goal.says.clone(), Formula::Lit(Lit::pos(cs_rep::fact::UNIT, &["?o", "?k", "?p"])), Formula::Lit(Lit::pos(cs_game::graph_facts::BEAR, &["?o", "?k", "?p", "?q"]))]);
    replay(game, state, goal, plan, judge, &|st: &G::State| index_of(game, board, st, &wide))
}
