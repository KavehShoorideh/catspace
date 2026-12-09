//! PLAN 79.91, THE SHELL'S INTERFACES (SYSTEM_SPEC 11 block "THE SHELL, ONE DESIGN" (1) to (6), "A proposer of sub-goals and a searcher that verifies them", "The answer comes out of the key", "What is known from having read a position ...", "No depth number ... the decider says when it is enough"; ledger rows 96, 95, 94, 93, 92, 98, 86; piece: tactical reasoner, layer 4). Game-free: it names no object of a game.
//! THIS FILE ADDS NO REASONING. It gives the parts that exist their names and their doors (traits), so that one can be replaced without touching the rest. Behaviour is unchanged: the bodies stay in the files that own them today and are reached through the doors below.
//!
//! THE LOOP, said once (it is `roots::decide_through`'s for a position asked for its answer, and the walk's `Walker::our_turn` for a position of a line; both go through the SAME traits):
//!   the PROPOSER gives the proposals of a position (`top`: the goals of both sides, each a heap item for a goal not yet read, ordered by its key); the heap opens a proposal (its goals are made when its turn comes: `make`); the SEARCHER answers it (`search`: OPTIONS, each way with its first step, single moves and chance; TOO FAR; or UNCERTAIN with the chance and what was spent; never a no unless every way was read and refuted, then the options are empty); options set the goal's chance and are candidates of the DECIDER; too far goes to `Proposer::below` and what comes back enters the list serving it; uncertain keeps its chance. The DECIDER (`choose`: the key over both sides' goals; `enough`: when the reading may stop) is plan 79.89's, untouched. The GATHERER writes one row per proposal answered, behind a switch that is off.
//!
//! THE OWNER TABLE (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN", given back as the builder reads it; each line names the piece on main that it IS, and the door in front of it).
//!   the proposal as a heap item          `Proposal` here; the roots not yet made of plan 79.89 are its `aim` (`Making`), their goals are made by `Proposer::make`
//!   the proposer: targets by gain        `roots.rs` `Seat` (the one maker of roots), behind `TargetsByGain`          (DEBT, below; PLAN 79.93: ordered by chance by nearness times the gain in the outcomes of the game, no stake)
//!   the proposer: instances of the end   `drive.rs` (`held_goal`, `goal_at`) and `roots.rs` `win_roots` (which asks `endpicture`), behind `EndInstances`   (DEBT, below)
//!   the proposer: the same, nearer       `drive.rs` `picture_asks` (the pictures of a position, the stretch's items), behind `SameButNearer`                   (DEBT, below)
//!   the searcher                         `subgoal/searchers/` (PLAN 79.103: `first_proof::FirstProofSearcher`, the former `ArenaSearcher` moved and renamed, the reference; `by_bounds::BoundsSearcher`, the one used; PLAN 79.104: the choice is the assembly's, `assembly::Assembly`): the arena's plan (`analyse`, arena.rs, the ONE heap) and the stretch against every reply (stretch.rs, with the mirror replies.rs); the reading of roots is `roots.rs` `RootsReading`
//!   the chance                           `subgoal/mod.rs` `Outlook` (the type of a way's chance and of an uncertain answer's: no second type), `Chance`, `Priority`
//!   the decider                          `roots.rs` `ByOutcomes` (`choose`: the step of the greatest score of its mixture; `standing`, `enough`: the stop of the loop; `theirs_after`: their end after the step that leads); its output types `Decision`, `Held`, `Choice`, `StepRow`, `ProposalRow` are roots.rs's
//!   the worth (PLAN 79.93)               `Worth` here, behind it `ByUnits` (layer 3's `Value` through `Assess`, its table fitted on results); the state a step leaves: `replies.rs` `state_left` (the exchange played out: `arrival::exchange_played`) and `roots.rs` `Cx::line_left` (the strategy the stretch proved, followed against the reply that leaves us least); the mixture `mixture` and `step_outcomes` here
//!   the memory                           `cs_rep::working` (the other side's part is an owner of it); a proposal and its answer are entries as goals and their verdicts are; nothing is stored beside it
//!   the gatherer                         here: `Gathering`, `Sink`, `Row`, `Label`, `label_in_game`; ONE writer of rows
//!   the meter                            `cs_base::meter`; points `tactics.proposer_top`, `proposer_below`, `searcher_search`, `decider_choose`, `decider_enough`, `gather_row` (meter_points.rs)
//! THE DEBTS (stand-ins with a known training; what replaces each):
//!   `TargetsByGain` "the kinds proposed are the end and the gain of a unit after the exchanges, given by hand; to be replaced by learned sub-goals, ledger rows 99 and 94" (Kaveh 2026-12-05)
//!   `ByUnits`       "reads the count of each kind of unit only; to be replaced by the worth learned from sets of facts, ledger row 94"
//!   `Limits::unread_per_move` "stands for the counted chance that a goal of this kind at this nearness is had, from the gathered in-game rows, ledger rows 86 and 95"
//!   `EndInstances`  "one hand-written statement about the leader; to be replaced by instances of any statement, ledger row 94"
//!   `SameButNearer` "stands where mined sub-goals are proposed, ledger row 94"
//! WHAT DID NOT FIT, and how it is said (each is a debt of a later plan, none is bent to fit):
//!   (a) The arena reads the whole plan and the stretch in ONE heap: the nearer pictures are asked WITH the goal (`Searcher::search` is handed `below`, and calls it where the arena called the caller's pictures), not after a `TooFar` has come back. `Found::TooFar` is the mapping of what the reading says; the loop calls `below` on it too (it gives nothing on main).
//!   (b) The decider asks the other side's goals after a step (`theirs_after`: a reading from their side through the same arena) itself; it does not go through `Searcher`. A decider that asks no more takes the ways only.
//!   (c) The stretch's floors ask the roots' makers at deeper positions (`Stretching::end_at`, `gain_at`): the searcher is handed them with the stretch; a replaced proposer does not reach them.
//!   (d) The walk's choice among alternatives (a loop or a spiral drops a way) is the walk's, not the decider's; making it go through the decider changes the lines and is the first step of the plan after 79.92.
//!   (e) A `Way` carries no tree of replies: the tree is in the reading (`Searched::read`, `Analysis::stretches`), one per answer. `gives_up` is not read by anything on main: it is 0.
//!   (f) The old rows of row 86 (one per goal opened in the arena: part, removal, picture) are not proposals; `Tree::outcomes` keeps them in memory for the counting of sleep, the rows written are one per proposal.
//!   (g) The pictures of the stretch for a gain are the roots' own ends: `RootsReading` builds them from the roots the proposer made; they do not come through `SameButNearer`. The pictures of the stretch for the end and of the walk's goal do.
//!   (h) `roots::analyse` (the roots of a position read in one analysis, called by the print `subgoal_print` only) is a third entry that is not put behind the traits; it is neither door of the plan.
//!   (i) A `refuted` that stands for a limit that ran out (79.89's defect, ledger row 98) is kept: the way carries `Outlook::Refuted` as before, the label of the answer is not changed to `TooFar` or `Uncertain` where an answer would change. The places are listed in the BUILT note of plan 79.91.
//!   (j) The meter's point `tactics.end_read` no longer holds the making of the roots of the end (`win_roots`): that is the proposer's, `tactics.proposer_top`.
//!
//! PLAN 79.93 (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game" with its confirmation; ledger rows 100, 99, 101): `Outcomes` is layer 3's `Chance { win, draw, loss }` (no second type); `trait Worth<G> { name, debt, of(g, state, side) -> Result<Outcomes, Unanswered> }` is the one function from a state to outcomes, `ByUnits` its one implementation; `mixture(p, q, ours_first, left) -> Outcomes` is a step's outcomes (never a sum of stakes); `Proposal` carries `gain` (what it would add to the score) in place of a stake; `Decider::standing`/`enough` are told what the proposals left could add (`Unread`); `Label::Simulation { moved }` gathers the stability. The doors are the three of 79.91 and the fourth, `Worth`, given to `decide_through` beside them.
//!
//! PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal; the reading goes over every item first and goes deep where progress is seen; a goal on which no progress is made is set aside for the next"; ledger rows 103, 98, 96): THE SEARCHER MAY LEAVE A READING. `Searcher::search_until(at, mem, p, below, limits, until: Option<Key>) -> Searched` is `search` that, where `until` is given and the best item's key (on the proposal's scale: its gain times the item's chance over single moves) falls below it, SETS THE READING ASIDE: `Searched::aside: Some(best)`, the reading as it stands (unread, never refuted: nowhere is `Outlook::Refuted` written for it) and its arena kept under the proposal's id (`Proposal::id`, set by `decide_through`); the next `search_until` for the same id takes it up again, no root made twice. ONE searcher call (`search_until`); `search` is `search_until(.., None)`, kept for the walk (`plantree.rs`, which this plan does not touch). Called only by `roots::decide_through`, which gives `until` as the key of the head of its agenda after the proposal is taken (None where the agenda is empty or `Limits::aside_between` is false) and puts a reading set aside back into the agenda at `best`, by the rule of insertion of `below`'s proposals, with the same id. `Spent::{aside, resumed}` count them. A proposal's own `make` is not made again on taking up.
//! THE INTERFACE (the doors; what each takes, returns, who calls it).
//!   `At { g, board, judge, state, side, left }`   the position a door is asked at: the game, its board, the judge of worths, the position, the side to move, the own moves left.
//!   `Proposal { aim, goal, roots, stake, ours, key, serves, near, by, note, refused, ask }`   a goal not yet read: `aim` what it is (a root not yet made, `Making`); `goal` the goal where it is one (the walk's goal, a nearer picture's); `roots` the roots made for a target (plan 79.89's `Root`s); `near` the approximate own moves to have it; `by` the proposer's name; `refused` why a proposer made nothing. Called by: the loops.
//!   `trait Proposer { top, make, below, name, debt }`   `top(at)`: the proposals of both sides at a position, in the order of their key; `make(at, p)`: the goals of a proposal when its turn comes; `below(at, p, got)`: the nearer sub-goals that serve a goal found too far; `debt`: what a stand-in stands for. On main three, composed by `Proposers` in the order `TargetsByStake`, `EndInstances`, `SameButNearer`.
//!   `trait Searcher { search, name, answers_in_bounds, why }`   `search(at, mem, p, below, limits) -> Searched`: the answer to a made proposal, with the reading it came from (the print and the walk read it). PLAN 79.103: the contract of a searcher of any kind is the head of the trait below; the ways it gives carry `Bounds`; on main two kinds, `FirstProofSearcher` and `BoundsSearcher` (the one used).
//!   `trait Decider { choose, enough, name }`   `choose(at, mem, candidates, theirs) -> Chosen`: the key over the goals of both sides; `enough(best, unread, spent) -> bool`: whether the reading may stop. On main one: `ByKey`.
//!   `Gathering { Off, On(&mut dyn Sink) }`, `Sink::write(Row)`, `Row`, `Label`, `label_in_game`: the rows, behind the switch.
use crate::limits::Limits;
use crate::roots::{holds_now, Candidate, Chosen, Cx, Held, Root};
use crate::subgoal::{Analysis as Read, Goal, Key, Outlook, PictureAsk, Verdict};
use cs_base::logic::{Arg, Formula};
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::serde_json::{json, Value};
use cs_rep::working::{EntryId, WorkingMemory};
use cs_value::worth::KindModel;
use cs_value::{Assess, Question};
pub use cs_value::{Chance as Outcomes, Unanswered};
use std::collections::BTreeSet;

/// The debt text of `EndInstances` (ledger row 94): said where the stand-in is named, and by `check_analysis_one_design.py`.
pub const END_INSTANCES_DEBT: &str = "one hand-written statement about the leader; to be replaced by instances of any statement, ledger row 94";
/// The debt text of `SameButNearer` (ledger row 94).
pub const SAME_BUT_NEARER_DEBT: &str = "stands where mined sub-goals are proposed, ledger row 94";

// ------------------------------------------------------------------------------------------------------------------------------ the types

/// The approximate own moves to have a goal: a number, and whether it is a guess (`read` false) or was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Near { pub moves: u32, pub read: bool }

/// What a proposal is about, said without making it: `Whole` a goal already made (the walk's goal, a nearer picture's); the others are the roots not yet made of plan 79.89 (they are made when their turn comes): the end of their leader, the roots that meet a danger to our leader, the units of theirs of a worth (our gains), the units of ours of a worth (their gains), and the stretch for a gain forced in two own moves at a worth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Making { Whole, End, Safety, TheirUnits(i64), OwnUnits(i64), Gain(i64) }

/// A PROPOSAL: the heap's item for a goal not yet read. `ours`: a goal of ours (else of the other side's); `gain`: what having it would add to the score of the game (the outcomes of the state it leaves less the outcomes now, `Worth`; None where the worth is unanswered: its gain is not had); `key`: the key it waits with (its chance by nearness, `Limits::unread_per_move`, times its gain, over its single moves on the one scale), None where the caller orders by nothing; `serves`: the entry of the goal it serves (None on main: a nearer picture's root is not made when it is proposed); `note`: how it was made; `refused`: why a proposer made nothing; `ask`: a nearer picture's ask for the stretch, which the arena opens.
pub struct Proposal<'p, S> {
    /// PLAN 79.98: the proposal's id in the decision's agenda (its row in `Decision::proposals`), set by `decide_through` when it takes the proposal; the searcher keeps a reading set aside under it. 0 where the proposal is not in an agenda (the walk's).
    pub id: usize,
    pub aim: Making,
    /// PLAN 79.94: the own moves the proposal is to be read to (its asking: the first asking starts from `Limits::win_first` or `gain_first`, a later one is one own move deeper than the unread answer before it, `Proposer::below`); 0 where a proposal is not read by a depth
    pub within: u32,
    pub goal: Option<Goal>,
    pub roots: Vec<Root>,
    pub gain: Option<f64>,
    pub ours: bool,
    pub key: Option<Key>,
    pub serves: Option<EntryId>,
    pub near: Near,
    pub by: &'static str,
    pub note: String,
    pub refused: Option<String>,
    pub ask: Option<PictureAsk<'p, S>>,
    /// PLAN 79.102: the proposer's standard record of this proposal (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."), made only where `Limits::record` is on; read by no decision.
    pub record: Option<crate::subgoal::record::ProposalRecord>,
}

impl<'p, S> Proposal<'p, S> {
    /// A proposal of a goal already made.
    pub fn whole(by: &'static str, goal: Goal, near: Near, note: String) -> Self {
        Proposal { id: 0, aim: Making::Whole, within: 0, gain: None, goal: Some(goal), roots: vec![], ours: true, key: None, serves: None, near, by, note, refused: None, ask: None, record: None }
    }
    /// A target not yet made (a root of plan 79.89): waits with its key.
    pub fn target(by: &'static str, aim: Making, gain: Option<f64>, ours: bool, key: Option<Key>, near: Near) -> Self {
        Proposal { id: 0, aim, within: 0, goal: None, roots: vec![], gain, ours, key, serves: None, near, by, note: String::new(), refused: None, ask: None, record: None }
    }
    /// The same proposal, to be read to `within` own moves.
    pub fn within(mut self, within: u32) -> Self { self.within = within; self }
    /// A proposer that made nothing, and why.
    pub fn refused(by: &'static str, why: String) -> Self {
        Proposal { id: 0, aim: Making::Whole, within: 0, goal: None, roots: vec![], gain: None, ours: true, key: None, serves: None, near: Near { moves: 0, read: false }, by, note: String::new(), refused: Some(why), ask: None, record: None }
    }
    /// The goals the proposal says, made or not: the goal, else the ends of the roots.
    pub fn goals(&self) -> Vec<&Goal> {
        match &self.goal { Some(g) => vec![g], None => self.roots.iter().flat_map(|r| r.ends.iter()).collect() }
    }
    /// What outlives the proposal: its goals with who proposed them (for the in-game label and the rows).
    pub fn proposed(&self) -> Vec<Proposed> {
        self.goals().into_iter().map(|g| Proposed { goal: g.clone(), by: self.by, near: self.near }).collect()
    }
}

/// A proposal's goal and who proposed it, the part of it that is kept (`label_in_game` reads it).
#[derive(Debug, Clone)]
pub struct Proposed { pub goal: Goal, pub by: &'static str, pub near: Near }

/// What a searcher says of a goal it found too far: how near it got and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TooFar { pub near: Near, /** PLAN 79.94: the own moves the reading got to where it said unread at a limit (None: a proposer's own question, or the arena asking for the pictures that serve a goal) */ pub read_to: Option<u32>, pub why: String }

/// PLAN 79.103: THE BOUNDS OF ONE FIRST STEP, for the side that asks (SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats", (a) and its corrections of 2026-12-07 (i) and (ii); ledger row 107; literature: B* (Berliner 1979), Score Bounded search (Cazenave and Saffidine 2010), the backed-up value of a forcing tree).
///   `least_net`  WHAT IS PROVEN, in the measure: the net of units (what our steps took less what the replies took from us) that the step keeps against EVERY reply the stretch read (the least over the replies, the greatest over our steps); None where the line ends the game by the rules (no net is said then).
///   `least`      the outcomes the worth reads of the state the worst line leaves: an ESTIMATE, except where the line ends the game by the rules (`ends_by_rules`: then it is the result the rules give and a bound in the outcomes too).
///   `most`       what the step could still reach: the rules' best outcome for the asker (the win) wherever something below the step is unread, NEVER the goal's worth (a line toward a goal of one worth can end with more than that worth had); equal to `least` only where the line ends the game by the rules.
///   `against`    the replies the proof was made against, at the first step (a count).
/// A yes or no is the special case in which the two meet. The stop by separation of bounds (the least of the best step no lower than the most of every other) is sound in the measure only, and is not built in this plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds { pub least_net: Option<i64>, pub least: Outcomes, pub most: Outcomes, pub ends_by_rules: bool, pub against: u32 }

impl Bounds {
    /// The rules' best outcome for the asker (the win): `most` wherever something below a step is unread.
    pub fn rules_best() -> Outcomes { Outcomes { win: 1.0, draw: 0.0, loss: 0.0 } }
    /// A forced gain of `net` units against `against` replies, the state its worst line leaves read by the worth as `least`; below the line nothing is read, so `most` is the rules' best.
    pub fn of_net(net: i64, least: Outcomes, against: u32) -> Bounds { Bounds { least_net: Some(net), least, most: Bounds::rules_best(), ends_by_rules: false, against } }
    /// A line that ends the game with our win by the rules: both bounds are the win and they meet.
    pub fn of_end(against: u32) -> Bounds { Bounds { least_net: None, least: Bounds::rules_best(), most: Bounds::rules_best(), ends_by_rules: true, against } }
    /// Whether the bounds meet: `least` equals `most` (nothing below the step is unread).
    pub fn met(&self) -> bool { self.least == self.most }
    /// WHAT EACH SIDE OF THE BOUND RESTS ON, in words: (the least, the most).
    pub fn sound_from(&self) -> (String, String) {
        let least = match (self.least_net, self.ends_by_rules) {
            (_, true) => format!("the rules: the line ends the game (proven against {} replies)", self.against),
            (Some(n), false) => format!("proven in the measure: a net of {n} against {} replies; the outcomes are the worth's estimate of the state the worst line leaves", self.against),
            (None, false) => "not proven (an estimate of the worth only)".to_string(),
        };
        let most = if self.met() { "the rules: nothing below the step is unread".to_string() } else { "unread: the rules' best outcome for the asker (the win)".to_string() };
        (least, most)
    }
}

/// One way a goal can be had, as the decider reads it: its first step and the steps of the way, the single moves (one scale for both sides), what it gives up by the exchange (0: nothing on main reads it), its chance (`Outlook`: the type of row 92, no second one), the entry of the goal it serves, and the goal of ours the decision reads it as (None: it serves no goal of ours, it gives a step only).
#[derive(Debug, Clone)]
pub struct Way { pub first: (Place, Place), pub plan: Vec<(Place, Place)>, pub single_moves: u32, pub gives_up: i64, pub chance: Outlook, pub serves: EntryId, pub held: Option<Held>, /** PLAN 79.103: the bounds of the first step (None only from a searcher that does not answer in bounds, or for a step whose worst line the worth cannot read; said in the searcher's head and in its record) */ pub bounds: Option<Bounds> }

/// The chance of a way, said once: row 92's `Outlook`.
pub type ChanceOf = Outlook;

/// THE THREE ANSWERS of a searcher. `Options`: the ways (empty: every way was read and none had); `TooFar`; `Uncertain`: the chance as the reading left it and what was spent (the nodes the reading opened).
#[derive(Debug, Clone)]
pub enum Found { Options(Vec<Way>), TooFar(TooFar), Uncertain { chance: ChanceOf, spent: u64 } }

impl Found {
    pub fn kind(&self) -> &'static str { match self { Found::Options(_) => "options", Found::TooFar(_) => "too_far", Found::Uncertain { .. } => "uncertain" } }
    /// The answer a reading's verdict gives with its ways: the ways if there are any; else uncertain where the budget ended the reading, too far where the reading was silent or stopped by its limits, else the empty options (every way read, none had).
    pub fn of_reading(read: &Read, ways: Vec<Way>, limits: &Limits) -> Found {
        if !ways.is_empty() { return Found::Options(ways); }
        let verdicts: Vec<&Verdict> = read.shown.iter().map(|s| &s.verdict).collect();
        if verdicts.iter().any(|v| matches!(v, Verdict::Cut(crate::subgoal::CutWhy::Budget))) { return Found::Uncertain { chance: Outlook::Unread, spent: read.stats.goals }; }
        let far = verdicts.iter().any(|v| matches!(v, Verdict::Silent { .. } | Verdict::Hold { .. } | Verdict::Cut(crate::subgoal::CutWhy::Limit) | Verdict::Cut(crate::subgoal::CutWhy::Heap)) || matches!(v, Verdict::No(c) if matches!(c.leaf, crate::subgoal::Leaf::NoJoint | crate::subgoal::Leaf::NoMeans) && c.chain.is_empty()));
        if far { return Found::TooFar(TooFar { near: Near { moves: limits.k, read: true }, read_to: None, why: "no way within the own moves allowed".into() }); }
        Found::Options(vec![])
    }
}

/// What a searcher gives back: the answer, and the reading it was taken from (the arena's `Analysis`, which the print and the walk read; None where nothing was read).
pub struct Searched { /** PLAN 79.98: Some(best): the reading was SET ASIDE with its best item at this key (on the proposal's scale); its `found` and `read` are what stood when it was left (unread, never refuted), and the searcher keeps its arena under the proposal's id to take it up again at the next `search` of the same proposal; None: the reading ended as before */ pub aside: Option<Key>, pub found: Found, pub read: Option<Read>, /** PLAN 79.94: where the reading ended unread at a limit of own moves (the budget of positions being spent is not this): how far it got, so that the proposer may offer the same kind one own move deeper (`Proposer::below`); None otherwise */ pub deeper: Option<TooFar> }

/// What was spent so far: the proposals searched, and the seconds the decision has used (read in one place, `roots::decide_through`'s loop).
#[derive(Debug, Clone, Copy, Default)]
pub struct Spent { pub searched: usize, pub seconds: f64, /** PLAN 79.98: the readings set aside, and the times one was taken up again */ pub aside: usize, pub resumed: usize }

/// PLAN 79.94: WHY THE DECIDER STOPPED (SYSTEM_SPEC 11 "No depth number ... the decider says when it is enough", (e)): `Certain` the choice is proven at the best score and nothing can pass it; `NothingCouldChange` no proposal left, at its best case, could lift a step above the choice and no goal of theirs unread could pull it below the next step (or none is left); `Clock` the seconds of the move (`Limits::move_seconds`) are used and what was left is listed unread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stop { Certain, #[default] NothingCouldChange, Clock, /** PLAN 79.105: a step of the decision's own is PROVEN to reach the bound to beat (`Limits::to_beat`): the asker's step it was asked about is already below the asker's next best candidate */ Beaten }

impl Stop {
    pub fn word(self) -> &'static str { match self { Stop::Certain => "the choice is proven and cannot be passed", Stop::NothingCouldChange => "nothing left could change the choice", Stop::Clock => "stopped by the clock", Stop::Beaten => "a step of its own is proven to reach the bound to beat" } }
}

/// The position a door is asked at.
pub struct At<'a, G: Game + Placed, J: crate::ledger::Judge> { pub g: &'a G, pub board: &'a Static, pub judge: &'a J, pub state: &'a G::State, pub side: Role, pub left: u32 }
impl<'a, G: Game + Placed, J: crate::ledger::Judge> Clone for At<'a, G, J> { fn clone(&self) -> Self { *self } }
impl<'a, G: Game + Placed, J: crate::ledger::Judge> Copy for At<'a, G, J> {}
impl<'a, G: Game + Placed, J: crate::ledger::Judge> At<'a, G, J> {
    /// The same asked at another position.
    pub fn at<'b>(&self, state: &'b G::State) -> At<'b, G, J> where 'a: 'b { At { g: self.g, board: self.board, judge: self.judge, state, side: self.side, left: self.left } }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.104: THE CARD OF A KIND

/// PLAN 79.104 (SYSTEM_SPEC 11 block "The pieces of a decision are building blocks: kinds behind doors ...", (b); ledger row 108): THE STANDING OF A KIND, one of four. (`Standing` of this file is the decider's reading of the candidates, so the name here is `KindStanding`.)
///   USED       the kind a decision on main runs (`assembly::Assembly::named("main")`).
///   REFERENCE  kept and tested, not used, with the reason.
///   REJECTED   kept and tested, with the reason and where the evidence is printed.
///   CANDIDATE  not yet compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KindStanding { Used, Reference, Rejected, Candidate }

impl KindStanding {
    pub fn word(self) -> &'static str { match self { KindStanding::Used => "used", KindStanding::Reference => "reference", KindStanding::Rejected => "rejected", KindStanding::Candidate => "candidate" } }
}

/// PLAN 79.104: WHAT A KIND SAYS OF ITSELF, in code, for the table `docs/KINDS.md` (made by `compare_print cards` from these, so the doc and the code cannot drift). `door`: which door it stands behind (`worth`, `certainty`, `proposer`, `chance`, `priority`, `searcher`, `decider`). `name`: the name an assembly gives it. `why`: one sentence, what it is for. `reason`: why it has the standing it has (empty for USED). `evidence`: where its evidence is printed, a section of `docs/ANALYST_PLAN.md` or a file under `artifacts/` (empty where none is printed yet: the table then says "none yet"). A card says only what the code and the ledger already say; the debts are the reasons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KindCard { pub door: &'static str, pub name: &'static str, pub why: &'static str, pub standing: KindStanding, pub reason: &'static str, pub evidence: &'static str }

impl KindCard {
    /// The card of a kind made for a test or a driver (not a kind of main): a CANDIDATE that says so, so that a test's own implementation of a door needs no more than this line.
    pub const fn stand_in(door: &'static str, name: &'static str) -> KindCard { KindCard { door, name, why: "a stand-in made by a test or a driver", standing: KindStanding::Candidate, reason: "not a kind of main", evidence: "" } }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.93: THE WORTH DOOR AND THE MIXTURE (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game" with its confirmation; ledger rows 100, 99, 30, 60)

/// The debt of the proposer of targets by gain (ledger rows 99 and 94, on Kaveh's word of 2026-12-05 that the gain of material is a hand-given stand-in): said by its `debt`, and by `check_analysis_one_design.py`.
pub const TARGETS_BY_GAIN_DEBT: &str = "the kinds proposed are the end and the gain of a unit after the exchanges, given by hand; to be replaced by learned sub-goals, ledger rows 99 and 94";

/// The debt of `ByUnits` (ledger row 94): said by its `debt`, and by `check_analysis_one_design.py`.
pub const BY_UNITS_DEBT: &str = "reads the count of each kind of unit only; to be replaced by the worth learned from sets of facts, ledger row 94";

/// THE WORTH DOOR: the one function from a state to the three chances of the game's outcomes for a side (layer 3's `Chance`, here `Outcomes`: no second type). `Unanswered` is a gap: the step's outcomes are then not had and it is said so, never a number. `debt`: what a stand-in stands for (None: no debt). Called by the proposer (the gain of a kind of goal), the searcher's gatherer (`moved`) and the decider (the state a step leaves).
pub trait Worth<G: Game> {
    fn name(&self) -> &'static str;
    fn debt(&self) -> Option<&'static str>;
    /// PLAN 79.104: what this kind says of itself (door `worth`).
    fn card(&self) -> KindCard;
    /// The positions the worth's table was fitted on and what it was fitted on, in words, for a print (None: a worth with no table; the default).
    fn fitted_on(&self) -> Option<(u64, String)> { None }
    fn of(&self, g: &G, state: &G::State, side: Role) -> Result<Outcomes, Unanswered>;
    /// PLAN 79.102: THE WORTH'S STANDARD RECORD (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106): what it was asked of (`asked_of`, in words), what it read of the state (`counts`: a worth says it; the default says nothing), and what it answered. A measure: the same answer `of` gives, no decision reads it.
    fn record(&self, g: &G, state: &G::State, side: Role, asked_of: &str) -> crate::subgoal::record::WorthRecord where G: Placed {
        let got = self.of(g, state, side);
        crate::subgoal::record::WorthRecord { name: self.name().into(), asked_of: asked_of.into(), counts: self.counts(g, state, side), score: got.as_ref().ok().map(|o| o.score()), gap: got.as_ref().err().map(|u| u.0.clone()), outcomes: got.ok() }
    }
    /// What this worth reads of a state, in words, for the record (the default says nothing).
    fn counts(&self, g: &G, state: &G::State, side: Role) -> String where G: Placed { let _ = (g, state, side); String::new() }
}

/// PLAN 79.104: the card of `ByUnits` (door `worth`). Used; its debt is said in `why`.
pub const BY_UNITS_CARD: KindCard = KindCard { door: "worth", name: "by_units", why: "the count of each kind of unit, ours less theirs, read through a table fitted on the results of games; DEBT: to be replaced by the worth learned from sets of facts (ledger row 94)", standing: KindStanding::Used, reason: "", evidence: "" };

/// THE ONE IMPLEMENTATION ON MAIN (DEBT: `BY_UNITS_DEBT`): layer 3's `Value` asked through `Assess`: the count of each kind of unit, ours less theirs, fitted on the RESULTS of games (`KindModel`, never assumed); a position the game has ended is not a value but the result of the game, said by the rules. Its table is made by `from_record` from a record that holds the fitted `KindModel`; none is written here.
pub struct ByUnits { value: cs_value::worth::Value }

impl ByUnits {
    /// From a fitted table.
    pub fn new(model: KindModel) -> ByUnits { ByUnits { value: cs_value::worth::Value { model } } }
    /// From a record text that holds the table as a line `model<TAB>kind<TAB><json>` (the form of layer 3's fixture of the stored head: the count of the positions it was fitted on and its source are in the json). A record with no such line is `Unanswered`.
    pub fn from_record(text: &str) -> Result<ByUnits, Unanswered> {
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() == 3 && f[0] == "model" && f[1] == "kind" {
                let v: Value = cs_rep::serde_json::from_str(f[2]).map_err(|e| Unanswered(format!("the table is not json: {e}")))?;
                return KindModel::from_json(&v).map(ByUnits::new).map_err(Unanswered);
            }
        }
        Err(Unanswered("the record holds no table of the kinds".into()))
    }
    /// The positions the table was fitted on and what it was fitted on, in words (for a print).
    pub fn fitted_on(&self) -> (u64, &str) { (self.value.model.count, &self.value.model.source) }
}

impl<G: Game> Worth<G> for ByUnits {
    fn name(&self) -> &'static str { "by_units" }
    fn debt(&self) -> Option<&'static str> { Some(BY_UNITS_DEBT) }
    fn card(&self) -> KindCard { BY_UNITS_CARD }
    fn fitted_on(&self) -> Option<(u64, String)> { let (n, s) = ByUnits::fitted_on(self); Some((n, s.to_string())) }
    fn of(&self, g: &G, state: &G::State, side: Role) -> Result<Outcomes, Unanswered> {
        let _m = cs_base::meter::span(&crate::meter_points::WORTH_OF);
        if let Some(out) = g.outcome(state) {
            // the end of the game is the state where it is: the result the rules give
            let mine = out.get(side).copied().unwrap_or(0);
            let theirs = out.iter().enumerate().filter(|(r, _)| *r != side).map(|(_, v)| *v).max().unwrap_or(0);
            return Ok(if mine > theirs { Outcomes { win: 1.0, draw: 0.0, loss: 0.0 } } else if mine < theirs { Outcomes { win: 0.0, draw: 0.0, loss: 1.0 } } else { Outcomes { win: 0.0, draw: 1.0, loss: 0.0 } });
        }
        Assess::<G>::assess(&self.value, &Question { game: g, state, side })?.chance.ok_or_else(|| Unanswered("the table gave no chances".into()))
    }
    /// What the table reads: the count of each kind of unit, ours and theirs (the leader included where the game has one).
    fn counts(&self, g: &G, state: &G::State, side: Role) -> String where G: Placed {
        let kinds = g.kind_names();
        let cells = g.cells(state);
        kinds.iter().enumerate().filter_map(|(k, name)| {
            let ours = cells.iter().filter(|c| c.0 == side && c.1 as usize == k).count();
            let theirs = cells.iter().filter(|c| c.0 != side && c.1 as usize == k).count();
            if ours + theirs == 0 { None } else { Some(format!("{name} {ours} v {theirs}")) }
        }).collect::<Vec<_>>().join(", ")
    }
}

/// A STEP'S OUTCOMES ARE A MIXTURE, NEVER A SUM OF STAKES (SYSTEM_SPEC 11, (e)): `p` the chance that our end is had through the step, `q` the chance that their end is had after it, `left` the outcomes of the state the step leaves. The one that lands earlier on the scale of single moves takes its share first: ours first gives p(1,0,0) + (1-p)[q(0,0,1) + (1-q) left]; theirs first gives q(0,0,1) + (1-q)[p(1,0,0) + (1-p) left]. The three chances sum to one where `left` does.
pub fn mixture(p: f64, q: f64, ours_first: bool, left: Outcomes) -> Outcomes {
    let (first, second) = if ours_first { (p, q) } else { (q, p) };
    let after_first = 1.0 - first;
    let after_both = after_first * (1.0 - second);
    // `first` is the chance of the end that lands first, `second` of the other: an end of ours is a win, an end of theirs a loss
    let (w1, l1) = if ours_first { (1.0, 0.0) } else { (0.0, 1.0) };
    Outcomes { win: first * w1 + after_first * second * l1 + after_both * left.win, draw: after_both * left.draw, loss: first * l1 + after_first * second * w1 + after_both * left.loss }
}

/// The outcomes of a step, or none where `left` is not had and the state it leaves has a share in them (`Worth` unanswered: never a number in its place).
pub fn step_outcomes(p: f64, q: f64, ours_first: bool, left: Option<Outcomes>) -> Option<Outcomes> {
    match left {
        Some(l) => Some(mixture(p, q, ours_first, l)),
        None if (1.0 - p) * (1.0 - q) <= 0.0 => Some(mixture(p, q, ours_first, Outcomes { win: 0.0, draw: 0.0, loss: 0.0 })),
        None => None,
    }
}

/// What the proposals still unread could add, as the decider's `stop` is told (PLAN 79.94: the BEST CASE, the goal had for certain, never the expected lift: the placeholder chance orders the reading and never ends it): none left; the greatest gain a proposal of ours would give if had (`ours`) and the greatest a proposal of theirs would take from us if had (`theirs`); or a proposal whose gain is not had (nothing can then be said to be out of reach).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unread { None, Lift { ours: f64, theirs: f64 }, Unknown }

/// What the decider reads of the candidates so far: the score of the step that leads (None: no step has outcomes), the greatest score of any other step (or of the state now where there is none), and what a reading yet to be made could lift a dangerous step to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Standing { pub best: Option<f64>, pub rival: Option<f64>, /** the greatest score a step other than the leading one could be lifted to by a reading that proves its line against every reply (its their-end read and standing): the proposals left are not enough while it is above the leading one's */ pub hope: Option<f64> }

// ------------------------------------------------------------------------------------------------------------------------------ the doors

/// THE PROPOSER (see the head).
pub trait Proposer<'p, G: Game + Placed, J: crate::ledger::Judge> {
    fn name(&self) -> &'static str;
    /// PLAN 79.104: what this kind says of itself (door `proposer`).
    fn card(&self) -> KindCard;
    /// What a stand-in stands for (None: no debt).
    fn debt(&self) -> Option<&'static str>;
    /// The proposals of a position, in the order of their key.
    fn top(&self, at: &At<G, J>, mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>>;
    /// The goals of a proposal when its turn comes (a proposal that is made already is given back).
    fn make(&self, at: &At<G, J>, mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State>;
    /// The nearer sub-goals that serve a goal the searcher found too far.
    fn below(&self, at: &At<G, J>, mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>>;
}

/// THE SEARCHER, THE CONTRACT OF A SEARCHER OF ANY KIND (SYSTEM_SPEC 11 "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats"; plan 79.103; ledger rows 107, 96). Nothing above this door knows which kind answers.
///   TAKES  `search_until(at, mem, p, below, limits, until)`: the position (`At`), the working memory, a MADE proposal (a goal of one side, or roots not yet read), `below` (the proposer's nearer sub-goals at a position), the limits.
///   GIVES  `Searched { found, read, deeper, aside }`. `found` is `Options(ways)`: EVERY first step the searcher settled, each a `Way` with its `Bounds` where the kind answers in bounds (`answers_in_bounds`), not the first alone; or `TooFar`, or `Uncertain` (never a no unless every way was read and refuted: then the options are empty).
///   WHAT MUST HOLD OF THE BOUNDS (sound): `least_net` is only what is proven against every reply read, never above it; `least` is the worth's reading of the state the worst line leaves and says so (an estimate unless the line ends the game by the rules); `most` is the rules' best for the asker wherever something below the step is unread, never the goal's worth and never an estimate; a way whose bounds the kind cannot give has `bounds: None` and the record says why.
///   WHO CALLS `roots::decide_through` (the decision) and the walk (`plantree.rs`, through the same trait). `why()` is one sentence for a reader coming to the kind cold: what it is for and why it is or is not the one used. THE KINDS ON MAIN: `searchers::first_proof::FirstProofSearcher` (the reference, not the one used for a decision's gains) and `searchers::by_bounds::BoundsSearcher` (the one used: the searcher of the assembly `main`).
/// `below` is the proposer's `below` at a position, handed to it so that it asks for nearer sub-goals where it needs them (what did not fit (a)).
pub trait Searcher<'p, G: Game + Placed, J: crate::ledger::Judge> {
    fn name(&self) -> &'static str;
    /// PLAN 79.104: what this kind says of itself (door `searcher`); its `why` is `why()`.
    fn card(&self) -> KindCard;
    /// PLAN 79.103: whether the ways it gives carry `Way::bounds` (a kind that does not says so here and in its head).
    fn answers_in_bounds(&self) -> bool;
    /// PLAN 79.103: one sentence: what this kind is for and why it is or is not the one used.
    fn why(&self) -> &'static str;
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits) -> Searched;
    /// PLAN 79.98: `search` that may SET THE READING ASIDE: where `until` is given and the best item's key falls below it, the reading is left (`Searched::aside`) and kept under the proposal's id, and the next `search_until` of the same proposal takes it up again. A searcher that cannot leave a reading ignores `until` (the default). Called only by `roots::decide_through`; the walk (`plantree.rs`) calls `search`, which is this with no `until` (the walk's file is not touched by this plan).
    #[allow(clippy::too_many_arguments)]
    fn search_until(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> Searched { let _ = until; self.search(at, mem, p, below, limits) }
    /// PLAN 79.102: THE SEARCHER'S STANDARD RECORD of the last proposal it answered (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106): the goal, what it was asked to, its verdict, the first step returned and EVERY first step it tried with what became of it and why. Made only where `Limits::record` is on; taken (and so emptied) by `roots::decide_through`, which gives it to the trace. A searcher that makes none gives None (the default).
    fn take_record(&mut self) -> Option<crate::subgoal::record::SearchRecord> { None }
}

/// THE DECIDER (see the head): the key over both sides' goals; the stop belongs to it (SYSTEM_SPEC 11 "No depth number", (e)).
pub trait Decider<G: Game + Placed, J: crate::ledger::Judge> {
    fn name(&self) -> &'static str;
    /// PLAN 79.104: what this kind says of itself (door `decider`).
    fn card(&self) -> KindCard;
    /// PLAN 79.93: where the candidates stand now (the leading step's score and the closest rival's), the ones whose their-end reading was not made at the best they could have.
    fn standing(&self, cands: &[Candidate], theirs: &[Option<Vec<Held>>]) -> Standing;
    /// The step to answer among the candidates the ways made (in the order they were made), the goals of the other side after a step read once and kept in `theirs`.
    fn choose(&self, at: &At<G, J>, mem: &mut WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> Chosen;
    /// Whether the reading may go no further (PLAN 79.93): `best` the score of the step that leads, `rival` the greatest score of any other step (or of the state now where there is none), `unread` the proposals left, `spent` what was searched. Enough when no proposal left could, at its chance and gain, lift any step's score above the choice's.
    fn enough(&self, standing: &Standing, unread: Unread, spent: &Spent) -> bool;
    /// PLAN 79.94: why the reading may stop, None where it may not (`enough` is `stop(..).is_some()`; a decider that says only `enough` stops as `NothingCouldChange`). The loop reads the clock once and gives it in `spent.seconds`.
    fn stop(&self, standing: &Standing, unread: Unread, spent: &Spent) -> Option<Stop> { if self.enough(standing, unread, spent) { Some(Stop::NothingCouldChange) } else { None } }
    /// PLAN 79.105 (f): whether a candidate step is PROVEN to reach `bound` (a score for the side that decides): a proven end, or a net proven by the searcher by bounds whose `least` reaches it. The loop stops with `Stop::Beaten` where one is. The default says none is.
    fn beaten(&self, cands: &[Candidate], bound: f64) -> bool { let _ = (cands, bound); false }
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.105: THE DOOR `against`
//
// INTERFACE (written before the body; SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round; what stands against a step is a door"; ledger row 110).
//   THE QUESTION. `Against::against(cx, after, step, to_beat, mem) -> StandsAgainst`: given the position AFTER a step of the asker (`after`, the other side to move; `step` the step, for the record), the asker's side and the limits (both held by `cx`, the decision's one context: `cx.asker`, `cx.limits`, and the worth, the judge and the given the asker's decision was made with) and an optional bound to beat (`to_beat`: the score, for the side to move at `after`, at which the step asked about is already below the asker's next best candidate), what stands against the step.
//   THE ANSWER. `StandsAgainst`: the goals of the other side standing (`held`: the list the decider reads, in the meaning it has had since plan 79.89: the other side's end of our leader, proven or not, and the exchange it wins at once, for the print); and, where the kind gives it, the outcomes for the OTHER side that its best step leaves (`theirs`) and the same turned to the ASKER's seat (`reached`, by `turned_round`), the step (`their_step`), the kind's name, the bound and whether it stopped the reading (`stopped_by_bound`), and the inner decision's own trace (`trace`, only where the record is on).
//   WHO CALLS. `roots::ByOutcomes::choose` (the decider), of a step that leads and is not proven against every reply, and nobody else. WHO MAKES THE KIND. `assembly::Assembly::build`, the one place. KINDS. `againsts::end_and_exchange` (REFERENCE), `againsts::same_decision` (USED).

/// What stands against a step of the asker, as a kind of the door `against` answers (see the interface above).
#[derive(Debug, Clone)]
pub struct StandsAgainst { pub held: Vec<Held>, /** the outcomes, for the OTHER side, its best step leaves (None where the kind gives none or the other side has no step) */ pub theirs: Option<Outcomes>, /** the same turned to the asker's seat (`turned_round`) */ pub reached: Option<Outcomes>, /** the other side's best step, in words */ pub their_step: Option<String>, pub kind: &'static str, /** the bound that was given down */ pub bound: Option<f64>, /** whether a step of the other side was proven to reach the bound and the reading stopped there */ pub stopped_by_bound: bool, /** the inner decision's own trace (None where the record is off or the kind reads no decision) */ pub trace: Option<Box<crate::subgoal::record::DecisionTrace>>, /** PLAN 79.111: what the kind says of its own reading in one line (the value and its kind of bound, the depth finished, the table's counts); None where the kind says nothing */ pub reading: Option<String> }

impl StandsAgainst {
    /// An answer that holds only the goals of the other side (the reference kind).
    pub fn of_held(kind: &'static str, held: Vec<Held>) -> StandsAgainst { StandsAgainst { held, theirs: None, reached: None, their_step: None, kind, bound: None, stopped_by_bound: false, trace: None, reading: None } }
}

/// THE TURNING ROUND, the ONE place the outcomes of one side are read from the seat of the other (SYSTEM_SPEC 11, the block of this door, (d) and (e)). DEBT: this is the fact of a game of TWO sides, that a win of one is the loss of the other and a draw is a draw; nothing else in the reasoner turns outcomes. With more sides the outcomes are one per side and each side takes the most of its own (max-n); this function is then replaced, not patched. Turned twice is the same outcomes.
pub fn turned_round(o: Outcomes) -> Outcomes { Outcomes { win: o.loss, draw: o.draw, loss: o.win } }

/// THE DOOR `against` (PLAN 79.105): what stands against a step of the asker (see the interface above).
pub trait Against<G: Game + Placed, J: crate::ledger::Judge> {
    fn name(&self) -> &'static str;
    /// What this kind says of itself (door `against`).
    fn card(&self) -> KindCard;
    /// What stands against the step `step`, which left the position `after` (the other side to move). `to_beat`: see the interface; `mem`: the decision's working memory.
    fn against(&self, cx: &Cx<G, J>, after: &G::State, step: (Place, Place), to_beat: Option<f64>, mem: &mut WorkingMemory) -> StandsAgainst;
}

// ------------------------------------------------------------------------------------------------------------------------------ the composition of proposers

/// THE LIST OF PROPOSERS, in the order given (on main: `TargetsByStake`, `EndInstances`, `SameButNearer`). `top` is each one's proposals, put in the order of their key (equal keys keep the order of the list); `make` is the proposer named by the proposal's `by`; `below` is every proposer's.
pub struct Proposers<'p, 'd, G: Game + Placed, J: crate::ledger::Judge> { pub list: Vec<Box<dyn Proposer<'p, G, J> + 'd>> }

impl<'p, 'd, G: Game + Placed, J: crate::ledger::Judge> Proposers<'p, 'd, G, J> {
    pub fn new(list: Vec<Box<dyn Proposer<'p, G, J> + 'd>>) -> Self { Proposers { list } }
    /// The debts of the list, each with its proposer.
    pub fn debts(&self) -> Vec<(&'static str, &'static str)> { self.list.iter().filter_map(|p| p.debt().map(|d| (p.name(), d))).collect() }
}

impl<'p, 'd, G: Game + Placed, J: crate::ledger::Judge> Proposer<'p, G, J> for Proposers<'p, 'd, G, J> {
    fn name(&self) -> &'static str { "proposers" }
    fn card(&self) -> KindCard { KindCard { door: "proposer", name: "proposers", why: "the list of the proposers an assembly names, asked in order", standing: KindStanding::Used, reason: "", evidence: "" } }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, at: &At<G, J>, mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> {
        let mut all: Vec<Proposal<'p, G::State>> = self.list.iter().flat_map(|p| p.top(at, &mut *mem)).collect();
        all.sort_by(|a, b| b.key.cmp(&a.key));
        all
    }
    fn make(&self, at: &At<G, J>, mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> {
        match self.list.iter().find(|x| x.name() == p.by) { Some(x) => x.make(at, mem, p), None => p }
    }
    fn below(&self, at: &At<G, J>, mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> {
        self.list.iter().flat_map(|p| p.below(at, &mut *mem, goal, got)).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the gatherer

/// What a row is labelled with (SYSTEM_SPEC 11 "A proposer of sub-goals and a searcher ...", two labels): SIMULATION, the searcher's calculation (interim data): what it answered, the single moves of its best way, what it gave up, the chance; or IN-GAME, what became of the goal in a game played or consumed (the real training data, not always there): had or not, after how many single moves.
#[derive(Debug, Clone, PartialEq)]
pub enum Label { Simulation { found: &'static str, single_moves: Option<u32>, gives_up: Option<i64>, chance: Outlook, /** PLAN 79.93 (4b): the outcomes `Worth` gave for the state before the reading and the outcomes of the mixture after it (the p the reading set, the state it leaves): the stability of the worth, ledger row 101 */ moved: Option<(Outcomes, Outcomes)> }, InGame { had: bool, after_single_moves: Option<u32> } }

/// One row: the proposal's formula free of place (the memory's own way of saying a read set free of place: every place a placeholder), who proposed it, how near it was said to be, its stake, and the label.
#[derive(Debug, Clone, PartialEq)]
pub struct Row { pub goal: String, pub by: &'static str, pub near: Near, pub gain: Option<f64>, pub label: Label }

impl Row {
    /// The row as one JSON value.
    pub fn json(&self) -> Value {
        let label = match &self.label {
            Label::Simulation { found, single_moves, gives_up, chance, moved } => json!({"kind": "simulation", "found": found, "single_moves": single_moves, "gives_up": gives_up, "chance": chance.word(), "moved": moved.map(|(b, a)| json!({"before": [b.win, b.draw, b.loss], "after": [a.win, a.draw, a.loss]}))}),
            Label::InGame { had, after_single_moves } => json!({"kind": "in_game", "had": had, "after_single_moves": after_single_moves}),
        };
        json!({"goal": self.goal, "by": self.by, "near": {"moves": self.near.moves, "read": self.near.read}, "gain": self.gain.map(|g| format!("{g:.4}")), "label": label})
    }
    /// The row as one JSON line.
    pub fn line(&self) -> String { self.json().to_string() }
}

/// Where rows go. The driver gives one; the layer writes none of its own.
pub trait Sink { fn write(&mut self, row: Row); }

/// A sink that keeps the rows (for a test or a print).
#[derive(Debug, Default)]
pub struct Rows(pub Vec<Row>);
impl Sink for Rows { fn write(&mut self, row: Row) { self.0.push(row); } }

/// THE SWITCH: off unless asked. With it off nothing is made and nothing is written.
pub enum Gathering<'a> { Off, On(&'a mut dyn Sink) }

impl<'a> Gathering<'a> {
    pub fn is_on(&self) -> bool { matches!(self, Gathering::On(_)) }
    /// PLAN 79.105: the gathering of an inner decision (the door `against`): on, into a sink of its own, where the record is on; else off. The inner decision's rows are not the caller's rows (they are rows about the other side's position), so the caller's sink is not shared.
    pub fn inner(record: bool, sink: &'a mut dyn Sink) -> Gathering<'a> { if record { Gathering::On(sink) } else { Gathering::Off } }
    /// The one place a row is written.
    pub fn write(&mut self, row: impl FnOnce() -> Row) {
        if let Gathering::On(sink) = self {
            let _m = cs_base::meter::span(&crate::meter_points::GATHER_ROW);
            sink.write(row());
        }
    }
}

/// The rows of a formula free of place: every constant that is a place a placeholder, a variable a question mark (the convention of the stretch's read sets).
pub fn free_of_place(f: &Formula, places: &BTreeSet<String>) -> String {
    match f {
        Formula::Lit(l) => {
            let args: Vec<String> = l.args.iter().map(|a| match a { Arg::Const(c) if places.contains(c.text()) => "_".to_string(), Arg::Const(c) => c.to_string(), Arg::Var(_) => "?".to_string() }).collect();
            format!("{}{}({})", if l.neg { "not " } else { "" }, l.relation, args.join(","))
        }
        Formula::And(p) => p.iter().map(|x| free_of_place(x, places)).collect::<Vec<_>>().join(" & "),
        Formula::Or(p) => format!("({})", p.iter().map(|x| free_of_place(x, places)).collect::<Vec<_>>().join(" | ")),
        Formula::Not(b) => format!("not [{}]", free_of_place(b, places)),
        Formula::Some { var, body, .. } => format!("some {var}: [{}]", free_of_place(body, places)),
        Formula::Every { var, body, .. } => format!("every {var}: [{}]", free_of_place(body, places)),
        Formula::AtLeast { count, var, body, .. } => format!("at least {count} {var}: [{}]", free_of_place(body, places)),
    }
}

/// A proposal's goals free of place, joined: what a row says of it.
pub fn proposal_text<S>(p: &Proposal<S>, places: &[String]) -> String {
    let set: BTreeSet<String> = places.iter().cloned().collect();
    p.goals().iter().map(|g| free_of_place(&g.says, &set)).collect::<Vec<_>>().join(" ; ")
}

/// THE SIMULATION ROW, written when the searcher answers (the one place it is made): the proposal and what the searcher said.
pub fn simulation_row<S>(p: &Proposal<S>, found: &Found, places: &[String], moved: Option<(Outcomes, Outcomes)>) -> Row {
    let (single_moves, gives_up, chance) = match found {
        Found::Options(ways) => (ways.iter().map(|w| w.single_moves).min(), ways.iter().map(|w| w.gives_up).max(), ways.iter().map(|w| w.chance).max_by_key(|c| match c { Outlook::Proven => 2, Outlook::Unread => 1, Outlook::Refuted => 0 }).unwrap_or(Outlook::Refuted)),
        Found::TooFar(_) => (None, None, Outlook::Unread),
        Found::Uncertain { chance, .. } => (None, None, *chance),
    };
    Row { goal: proposal_text(p, places), by: p.by, near: p.near, gain: p.gain, label: Label::Simulation { found: found.kind(), single_moves, gives_up, chance, moved } }
}

/// THE IN-GAME LABEL, one function (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (6)): `proposed` are the proposals of a position; `reached` the positions actually reached after it, one single move apart (`reached[0]` after one single move). A proposal is HAD at the first later position where its formula holds (layer 0's rows on that position's facts), with the single moves it took; it needs no searcher.
pub fn label_in_game<G: Game + Placed>(g: &G, board: &Static, proposed: &[Proposed], reached: &[G::State]) -> Vec<Row> {
    let places = g.place_names();
    let set: BTreeSet<String> = places.iter().cloned().collect();
    proposed.iter().map(|p| {
        let at = reached.iter().position(|s| holds_now(g, board, s, &p.goal));
        Row { goal: free_of_place(&p.goal.says, &set), by: p.by, near: p.near, gain: None, label: Label::InGame { had: at.is_some(), after_single_moves: at.map(|i| i as u32 + 1) } }
    }).collect()
}
