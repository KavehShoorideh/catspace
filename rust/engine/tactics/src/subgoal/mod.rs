//! PLAN 79.75, LAYER 4: THE METHOD WRITTEN ONCE -- FROM A GOAL TO ITS MEANS, TO WHAT STANDS AGAINST EACH MEANS, TO THE GOAL THAT REMOVES EACH DEFECT, WITH NO SEARCH OF MOVES (SYSTEM_SPEC 11 block "THE ANALYSIS CORE, ONE DESIGN" with its table, and the blocks it gathers: "The reading under a need is a means-ends
//! search over defects", "The defects of every subgoal wait in one heap", "The heap's key is weighted by the stake", "The analysis goes from the stake down", "One tree and not a second planner; a working memory", "A defect is an edge with a gap", "How far, and the detection of loops and spirals";
//! ledger rows 82, 77, 78, 79, 81, 75, 70 to 73; piece: tactical reasoner, layer 4). Game-free: it names no object of a game; a row is a literal over the graph's relations, a place, a kind and a side are what the game named.
//!
//! WHAT THIS MODULE IS. ONE directory, ONE public face. the second planner of plan 79.71 (with its own heap), the memory's entries of plan 79.74, the first tree (expanded by recursion), the record writer and the tree's own goal form are folded into it or removed.
//!   reading.rs   the game's answers as means and defects (moved from the 79.70 tree: `means_lazy`, `defects`, `reread`, `play_plan`, `replay`); the one place they are written.
//!   entries.rs   every goal, means and defect as an entry of `cs_rep::working` (owner "tactics"); `change_of`, `index_of`.
//!   arena.rs     THE ONE ARENA AND THE ONE HEAP: goals, means, defects; an 'and' had together; verdicts as the ways a goal is carried out.
//!   show.rs      the read-out of the arena for a print or a test (`Shown`: a view, never a second structure that plans).
//!   drop.rs      PLAN 79.76: THE DROP, October's technique rule on this tree: a goal that cannot be had whole within the limit asks for a stretch of our moves (the steps of the tree's means and the moves that keep) that, against every legal reply, ends with a measure below a TARGET carried in the memory; the measure is composed from `Numbers` (the goal's own parts unmet and in all, the own moves needed, what the maker names);
//!                a `Technique` (a measure and a depth, read from a file under artifacts) is mined in sleep by the same graph (`Probe`). `analyse_with(.., Some(&DropWith))` asks it; the verdict is `Drop { first, own_moves }` (the plan is that step) or `Silent { why }` (not a no). Its interface is in drop.rs's head.
//!
//! THE INTERFACE (as the plan wrote it, with the changes marked CHANGED and the reason in the BUILT note).
//!   `Goal { side: Role, says: Formula, stake: Stake }`   the ONE form of a goal. A lack is a formula of one literal; an end is an 'and'; a row that must go on holding is a conjunct that holds; "another unit than this one" is said with layer 0's `differ`; the other side's goal is `Not` of ours. Nothing else.
//!   `analyse(game, board, state, side, roots, priority, judge, limits, memory) -> Analysis`   (CHANGED: `judge`, the given worths for the exchange, is an argument; the plan left it out) reads the position into the memory and returns `Analysis { root_ids, plan, left_in_heap, stats, .. }`.
//!       Asked again after `memory.step(change)` it reads again only what the change marked and what the heap then reaches.
//!   `Plan { steps: Vec<Step> }`, `Step { from, to, serves: EntryId }`   every step playable on the board the steps before it leave, read there.
//!   `how_far(id, memory) -> Option<HowFar>`   the memory's, asked for any goal of the arena.
//!   `Priority::key(&Open, &HowFar) -> Key`   the one order; `FewestOwnMoves` the one implementation (stake over own moves; the replies a gap takes for granted and the own moves since the best enter the key here and nowhere else).
//!       (CHANGED: the 79.70 `order` of the means inside a goal is gone: there is no second expansion order.)
//!   `replies(game, board, after, goal, rest, target, judge) -> (Vec<Reply>, usize)`   (replies.rs) the other side's means toward `Not(goal.says)`, every legal reply classed once.
//!   `analyse_with(game, board, state, side, roots, priority, judge, limits, memory, drops: Option<&DropWith>) -> Analysis`   (PLAN 79.76) `analyse` and, for a root that cannot be had whole within the limit (`no_joint_plan`, or cut by the limit), the DROP (drop.rs); `Analysis` gains `steps` (the first steps of the tree's means) and `drops`.
//!   NOT BUILT (said, failing loudly where reached): GAPS (a condition with the board beyond it, `step_gap` of the memory is not called), KEEP as a goal that holds and the move is ours (the drop asks the memory for the moves that keep; the arena does not), 'or' of formulas that are not rows, the drop's own moves in the heap's key through `Priority::key`, a drop under a goal that is not a root.
//!   (PLAN 79.76: what takes the place of the greedy part of an 'and' that cannot be had whole is the DROP, the memory's `parts_count`, `would_mark` and `target_of` under it.)
//!
//! INSIDE. A node is a GOAL (a literal has MEANS; an 'and' has parts HAD TOGETHER), a MEANS with its DEFECTS (each an answer of the game or of the exchange, each with the goals that remove it), all in ONE arena; everything open waits in ONE `BinaryHeap` with the one key; every defect becomes a goal and nothing is refused for a defect.
pub mod arena;
pub mod drop;
pub mod entries;
pub mod reading;
pub mod replies;
pub mod show;

pub use arena::{assign_stops, Cand};
pub use drop::{drop_search, Answer, Drop, DropStats, DropWith, Found, Measure, NodeReader, Numbers, Probe, Read, Technique, Value};
pub use entries::{change_of, goal_entry, goal_id, index_of, ReadStats};
pub use reading::{defects, means_lazy, stops_lazy, parse, Shape, play_plan, replay, reread, start_of, DefectKind, Defect, How, Means, Part, Replay};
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

/// A goal: a side, what it says (a formula of layer 0 over layer 1's rows) and what having it gives. The ONE form.
#[derive(Debug, Clone, PartialEq)]
pub struct Goal { pub side: Role, pub says: Formula, pub stake: Stake }

/// WHAT HAVING THE GOAL GIVES (SYSTEM_SPEC 11, "The heap's key is weighted by the stake"): a worth (the caller's, from the given worths) or `Royal`, above every sum of worths (an ordered pair, no large number chosen). It orders the reading only; it is never the value of a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stake { Worth(i64), Royal }

impl Stake {
    /// The neutral weight a goal has when the caller gives none.
    pub const UNIT: Stake = Stake::Worth(1);
    /// What is left of the stake after the plan gives up `price` on the way.
    pub fn less(self, price: i64) -> Stake { match self { Stake::Worth(w) => Stake::Worth((w - price).max(0)), Stake::Royal => Stake::Royal } }
    pub fn words(self) -> String { match self { Stake::Worth(w) => w.to_string(), Stake::Royal => "royal".into() } }
}

impl Goal {
    /// A goal of one literal row.
    pub fn new(side: Role, row: Lit) -> Goal { Goal { side, says: Formula::Lit(row), stake: Stake::UNIT } }
    /// A goal that says a formula.
    pub fn says(side: Role, says: Formula) -> Goal { Goal { side, says, stake: Stake::UNIT } }
    /// The same goal with the stake.
    pub fn staking(mut self, stake: Stake) -> Goal { self.stake = stake; self }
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

/// What the priority is shown of an open defect: the whole chain above it (a means needs ALL its defects removed, a goal needs ONE of its means), the stake of the root, how many rows could remove it, and (from a gap) the replies taken for granted.
#[derive(Debug, Clone, Copy)]
pub struct Open { pub kind: DefectKind, pub alts: usize, pub stake: Stake, /** the own moves of the cheapest plan through the defect */ pub moves: u32, pub depth: u32, pub replies: u32 }

/// The key: stake over own moves for now (the greater ratio first; the royal stake above every worth, among royal ones the fewer moves), then, inside one means, the defect with fewer rows that could remove it (the least likely to be removed) first.
#[derive(Debug, Clone, Copy)]
pub struct Key { pub stake: Stake, pub moves: u32, pub within: u32 }

impl Ord for Key {
    fn cmp(&self, o: &Key) -> std::cmp::Ordering {
        use std::cmp::Ordering::*;
        let first = match (self.stake, o.stake) {
            (Stake::Royal, Stake::Royal) => o.moves.cmp(&self.moves),
            (Stake::Royal, _) => Greater,
            (_, Stake::Royal) => Less,
            (Stake::Worth(a), Stake::Worth(b)) => (a as i128 * o.moves as i128).cmp(&(b as i128 * self.moves as i128)),
        };
        first.then(o.within.cmp(&self.within))
    }
}
impl PartialOrd for Key { fn partial_cmp(&self, o: &Key) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl PartialEq for Key { fn eq(&self, o: &Key) -> bool { self.cmp(o) == std::cmp::Ordering::Equal } }
impl Eq for Key {}

/// THE ORDER OF READING: the one key. Never a value and never a cut. The learned chance of success is the second implementation: owed and not built.
pub trait Priority {
    fn name(&self) -> &'static str;
    /// The key of an open defect (the greater is read first): `how_far` is the memory's answer for the goal it belongs to.
    fn key(&self, open: &Open, far: &HowFar) -> Key;
}

/// Stake over own moves: the own moves of the cheapest plan through the defect, the replies a gap takes for granted and the own moves made since the best the goal reached.
pub struct FewestOwnMoves;

impl Priority for FewestOwnMoves {
    fn name(&self) -> &'static str { "fewest_own_moves" }
    fn key(&self, o: &Open, far: &HowFar) -> Key { Key { stake: o.stake, moves: o.moves.saturating_add(o.replies).saturating_add(far.since), within: o.alts as u32 } }
}

// ------------------------------------------------------------------------------------------------------------------------------ verdicts and counts

/// The caller's limits: own moves and goals read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits { pub k: u32, pub nodes: u64 }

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
}

impl Verdict {
    pub fn word(&self) -> &'static str { match self { Verdict::Holds => "holds", Verdict::OneMove { .. } => "one_move", Verdict::Needs { .. } => "needs", Verdict::No(_) => "no", Verdict::Cut(_) => "cut", Verdict::Drop { .. } => "drop", Verdict::Silent { .. } => "silent" } }
    /// The own moves the verdict says (None for no and cut).
    pub fn cost(&self) -> Option<u32> { match self { Verdict::Holds => Some(0), Verdict::OneMove { .. } => Some(1), Verdict::Needs { own_moves } => Some(*own_moves), _ => None } }
    pub fn said(&self) -> bool { self.cost().is_some() }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats { pub goals: u64, pub means: u64, pub defects: u64, pub cut_limit: u64, pub cut_budget: u64, pub loops: u64, /** defects read, defects left in the heap, defects dropped because their key was no better than a plan found */ pub read: u64, pub heap_left: u64, pub pruned: u64, /** two-step means made because no one-move means was free of defects */ pub far_made: u64, /** readings of an 'and' whose assignments hit the named fuse */ pub assign_fuse: u64 }

/// One reading in the order of reading: the root it belongs to, the goal, the defect, the key it had when it was read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadLog { pub order: usize, pub end: usize, pub goal: String, pub defect: DefectKind, pub stake: Stake, pub moves: u32 }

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
    /// PLAN 79.76: the first steps of the tree's means toward any unmet part of the first root (each legal now), and the drop asked of each root whose verdict was no for want of a whole plan (None: not asked)
    pub steps: Vec<(Place, Place)>,
    /// PLAN 79.77: every way the first root with a plan is carried out (cheapest first), each the steps in order: the walk asks the next best when the first step brings the line round
    pub plans: Vec<Vec<(Place, Place)>>,
    pub drops: Vec<Option<Drop>>,
    /// the readings in order
    pub log: Vec<ReadLog>,
}

/// READ A POSITION (see the head): `roots` are goals of `side`, each read in ONE arena from ONE heap; `state` is the position (the side to move, or the other side's turn passed).
#[allow(clippy::too_many_arguments)]
pub fn analyse<G: Game + Placed, J: Judge>(game: &G, board: &Static, state: &G::State, side: Role, roots: &[Goal], priority: &dyn Priority, judge: &J, limits: Limits, memory: &mut WorkingMemory) -> Analysis {
    analyse_with(game, board, state, side, roots, priority, judge, limits, memory, None)
}

/// READ A POSITION, AND ASK A DROP (PLAN 79.76, `drop.rs`): as `analyse`; a root whose verdict is no only because it cannot be had whole within the limit (`no_joint_plan`) or is cut by the limit asks `drop_search` (the technique whose key matches, else the plain measure); found: the verdict is `Drop` with the first step and the plan is that step; silent: the verdict says why and is not a no.
#[allow(clippy::too_many_arguments)]
pub fn analyse_with<G: Game + Placed, J: Judge>(game: &G, board: &Static, state: &G::State, side: Role, roots: &[Goal], priority: &dyn Priority, judge: &J, limits: Limits, memory: &mut WorkingMemory, drops: Option<&DropWith<G::State>>) -> Analysis {
    let Some(s0) = start_of(game, state, side) else {
        let shown = roots.iter().map(|r| Shown::cut(r.clone(), limits.k, CutWhy::NoPass)).collect();
        return Analysis { root_ids: vec![], plan: None, left_in_heap: 0, stats: Stats::default(), read: ReadStats::default(), shown, steps: vec![], plans: vec![], drops: vec![], log: vec![] };
    };
    let (root_ids, mut plan, mut shown, steps, plans, left_in_heap, stats, read, log) = {
        let mut a = Arena::new(game, judge, priority, board, memory, s0.clone(), side, roots, limits);
        for r in roots { let i = a.make_goal(r.clone(), limits.k, Up::Root, None, 0); a.roots.push(i); }
        a.run();
        a.settle();
        let shown: Vec<Shown> = a.roots.iter().map(|&i| a.shown_g(i)).collect();
        let root_ids: Vec<EntryId> = a.roots.iter().filter_map(|&i| a.gn[i].eid).collect();
        let mut plan = None;
        let mut plans: Vec<Vec<(Place, Place)>> = vec![];
        for &i in &a.roots {
            let cs: Vec<Cand> = a.cands_g(i).into_iter().filter(|c| c.cost > 0).collect();
            if let Some(c) = cs.first() {
                let serves = a.gn[i].eid.unwrap_or(0);
                plan = Some(Plan { steps: c.plan.iter().map(|&(from, to)| Step { from, to, serves }).collect() });
                plans = cs.iter().map(|c| c.plan.clone()).collect();
                break;
            }
        }
        let steps = a.first_steps();
        (root_ids, plan, shown, steps, plans, a.stats.heap_left, a.stats, a.rd, a.log)
    };
    let mut asked: Vec<Option<Drop>> = vec![None; roots.len()];
    if let Some(setup) = drops.filter(|d| d.depth > 0) {
        for (i, r) in roots.iter().enumerate() {
            let whole_fails = match &shown[i].verdict { Verdict::No(c) => matches!(c.leaf, Leaf::NoJoint | Leaf::NoMeans) && c.chain.is_empty(), Verdict::Cut(CutWhy::Limit) => true, _ => false };
            if !whole_fails { continue; }
            let d = drop_search(game, board, &s0, side, r, setup, judge, limits, memory);
            match &d {
                Drop::Found(f) => {
                    shown[i].verdict = Verdict::Drop { first: f.first, own_moves: f.own_moves };
                    shown[i].plan = vec![f.first];
                    if plan.is_none() { plan = Some(Plan { steps: vec![Step { from: f.first.0, to: f.first.1, serves: root_ids.get(i).copied().unwrap_or(0) }] }); }
                }
                Drop::Silent { why, .. } => shown[i].verdict = Verdict::Silent { why: why.clone() },
            }
            asked[i] = Some(d);
        }
    }
    Analysis { root_ids, plan, left_in_heap, stats, read, shown, steps, plans, drops: asked, log }
}

/// How far a goal is, asked of the memory for ANY goal of the arena by its entry (the goal's progress read from its formula, where it started, its best on the line).
pub fn how_far(id: EntryId, memory: &WorkingMemory) -> Option<HowFar> { memory.far_of(id) }

/// The plan played on the counterfactual boards, every step's defects read again, and whether the goal's rows hold after it (mended is not assumed).
pub fn replay_plan<G: Game + Placed, J: Judge>(game: &G, board: &Static, state: &G::State, goal: &Goal, plan: &[(Place, Place)], judge: &J) -> Replay {
    let wide = Formula::And(vec![goal.says.clone(), Formula::Lit(Lit::pos(cs_rep::fact::UNIT, &["?o", "?k", "?p"])), Formula::Lit(Lit::pos(cs_game::graph_facts::BEAR, &["?o", "?k", "?p", "?q"]))]);
    replay(game, state, goal, plan, judge, &|st: &G::State| index_of(game, board, st, &wide))
}
