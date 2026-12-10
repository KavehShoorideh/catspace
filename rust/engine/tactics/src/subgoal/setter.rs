//! PLAN 79.117 STAGE 1, THE DOOR `setter` (the tenth door; SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ...", part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115; piece: tactical reasoner, layer 4). Game-free: it names no object of a game.
//! INTERFACE (written before the body).
//!   WHAT IT TAKES. `GoalSetter::set(at, side, aim, mem, proposers) -> Vec<Set>`: the position (`At`), the side whose goals are set, the aim of that side (`AimKind`, the door `aim`), the working memory, and the door `proposer` (a setter may ask it; the setter `proposers_as_before` does and nothing else).
//!   WHAT IT GIVES. A list of `Set`: each a `Sequence` (the top goal of the side and the SEGMENTS that lead to it, in the order they are to be had), and where the sequence is one proposal of a proposer, that `Proposal` (the agenda of the decision's loop is made of them), and where a segment was read, the reading of its FIRST segment (`roots`, `Read`, the way's `serves`) so that the decision can play its first step.
//!     `Segment { words, goal, supposes, state, first, own_moves, seconds }`: one sub-goal; `supposes` are the places whose units are SUPPOSED TAKEN AWAY (the position it was read on is the real position with those units off, `Game::without`, the earlier segments' units); `state: SegmentState = Done | Proven | Planned | Broken(why) | Unread(why)`. `Proven` is said ONLY of a segment read on the REAL position (`supposes` empty) by the searcher of the assembly and proven against every reply; a segment read on an imagined position is at most `Planned` (`Segment::read_on_imagined` is the one place that says so, and a test holds it). `Unread` (not in the plan's list: the plan's four did not say what a reading that came back too far or uncertain is; it is neither `Planned` nor `Broken`).
//!     `Shown = Proven | ByFrame { frame, hand_made } | Planned | NotShown`: how the WHOLE sequence is shown to work. `ByFrame` is for stage 2 (the door `frame`); nothing makes it yet.
//!   THE RULE OF COMMITTING, ONE FUNCTION. `works(&Sequence, &TheirSoonest) -> bool` (and `works_why`, which says which clause fails): the first segment is `Proven`; every later segment is `Planned` or better; the whole is `Proven` or `ByFrame` (a whole only `Planned` does NOT work: the stage 1 allowance was dropped 2026-12-10); and no goal of the other side lands before the WHOLE sequence is had (PLAN 79.118 (B): the own moves of all its segments less the first step already made, not the first segment's; their soonest, read ONCE by the decision through `their_soonest`, which is `race::goals_of_side` and `race::free_distance_of_goal`, compared with them by `race::race`). `shape_works` is the clauses that need no reading of theirs (the loop reads theirs only where they hold).
//!   PLAN 79.118 (SYSTEM_SPEC 11 "ONE WAY, THEN A BETTER ONE ONLY IF NEEDED"): a kind finds ONE way to the top goal and tries another only where the shape of the first fails (`end_first_hand_made::in_the_way_of`, `limits::SETTER_WAYS_MOST`); PLAN 79.119: a way is arrival's way to the whole goal to the end (`roots::nearest_end_ways`), not a means for each part; `Sequence` says how many ways were tried, the moves of the way played, the way and the own moves the end was found at.
//!   WHO CALLS. `roots::decide_through_assembly`, where it asked the proposers for the agenda: it asks the setter; where a sequence works it plays that sequence's first step and asks NOTHING ELSE (no other goal made, searched or ranked; the door `against` not asked), else it takes the agenda (the sets' proposals where `proposers_follow` is false, else the proposers' own `top`) and runs as before.
//!   KINDS. `setters::proposers_as_before` (USED: the proposers that exist, each proposal a sequence of one segment; the decision's answers do not change) and `setters::end_first_hand_made` (CANDIDATE, HAND-MADE: the end against the other side's leader, the units of theirs that stand in its way taken away first). `Assembly::setter()` is NOT a maker: the kinds are made in `Assembly::build`, the one place, because a kind reads the decision's context.
use crate::ledger::Judge;
use crate::roots::Root;
use crate::subgoal::aim::AimKind;
use crate::subgoal::race::{free_distance_of_goal, free_way_of_goal, goals_of_side, race, First, FreeDistance};
use crate::subgoal::replies::exchange_loss;
use crate::subgoal::shell::{At, KindCard, KindStanding, Proposal, Proposer, Worth};
use crate::subgoal::Goal;
use crate::assembly::Assembly;
use crate::limits::Limits;
use crate::roots::{Given, Params};
use cs_game::graph::Static;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::{EntryId, WorkingMemory};

/// What became of one segment (see the head).
#[derive(Debug, Clone, PartialEq)]
pub enum SegmentState {
    /// the goal of the segment holds at the position it was read on
    Done,
    /// read on the REAL position by the searcher and proven against every reply
    Proven,
    /// a way was found (read on an imagined position, or on the real one with a reply left unread)
    Planned,
    /// every way was read and none had, or the position without the units could not be made
    Broken(String),
    /// the reading did not settle (too far inside its own moves, or uncertain), or the segment was not read at all
    Unread(String),
}

impl SegmentState {
    /// The state in a word, for a print.
    pub fn word(&self) -> String {
        match self { SegmentState::Done => "done".into(), SegmentState::Proven => "proven".into(), SegmentState::Planned => "planned".into(), SegmentState::Broken(w) => format!("broken ({w})"), SegmentState::Unread(w) => format!("unread ({w})") }
    }
    /// `Planned` or better.
    pub fn planned_or_better(&self) -> bool { matches!(self, SegmentState::Done | SegmentState::Proven | SegmentState::Planned) }
}

/// ONE SEGMENT of a sequence (see the head).
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// the segment's goal in words (the proposer's words, or "that unit taken away"), with no object of a game named
    pub words: String,
    /// the goal as a formula where it is one (None: a proposal not yet made)
    pub goal: Option<Goal>,
    /// the places of the units SUPPOSED TAKEN AWAY on the position it was read on (empty: the real position)
    pub supposes: Vec<Place>,
    pub state: SegmentState,
    /// the first step of its way, where it has one (on an imagined position it is a step THERE)
    pub first: Option<(Place, Place)>,
    /// the own moves of its way (0 where none)
    pub own_moves: u32,
    /// the seconds its reading took
    pub seconds: f64,
}

impl Segment {
    /// THE ONE PLACE A STATE IS SET FOR A READING: a segment read on an imagined position (`supposes` not empty) is never `Proven`; its proven reading is `Planned`.
    pub fn read_on_imagined(supposes: &[Place], read: SegmentState) -> SegmentState {
        if supposes.is_empty() { read } else if read == SegmentState::Proven { SegmentState::Planned } else { read }
    }
}

/// How the whole sequence is shown to work (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shown {
    Proven,
    ByFrame { frame: &'static str, hand_made: bool },
    Planned,
    NotShown,
}

impl Shown {
    pub fn word(self) -> String {
        match self { Shown::Proven => "proven".into(), Shown::ByFrame { frame, hand_made } => format!("by the frame {frame}{}", if hand_made { " (hand-made, not proven)" } else { "" }), Shown::Planned => "planned, not shown".into(), Shown::NotShown => "not shown".into() }
    }
}

/// THE TOP GOAL OF A SIDE AND THE SEGMENTS THAT LEAD TO IT (see the head).
#[derive(Debug, Clone, PartialEq)]
pub struct Sequence {
    /// the kind that set it
    pub by: &'static str,
    /// the top goal as a formula (None where the proposal is not yet made) and in words
    pub top: Option<Goal>,
    pub top_words: String,
    pub segments: Vec<Segment>,
    pub shown: Shown,
    /// PLAN 79.118 (A): how many ways to the top goal were tried (way number 0 is the first; a way is the choice of ONE means for each part of the goal that does not hold); 0 where the kind does not try ways
    pub ways_tried: u32,
    /// PLAN 79.119 (B): the moves of the way played to find the units in its way (arrival's way to the top goal)
    pub moves_read: usize,
    /// PLAN 79.119 (A): the moves of the way the sequence is built on, by the game's names (empty where the end has no way listed)
    pub way: Vec<String>,
    /// PLAN 79.118 (C): the own moves the nearest end was asked with when it was found for the top goal (None where the kind does not ask it)
    pub end_at: Option<u32>,
}

impl Sequence {
    /// PLAN 79.118 (B): the own moves of the WHOLE sequence: the sum of its segments' own moves (the first step is one of them).
    pub fn own_moves_whole(&self) -> u32 { self.segments.iter().map(|s| s.own_moves).sum() }
    /// What an answer that rests on the sequence says of how it is shown ("planned, not shown" at stage 1).
    pub fn says(&self) -> String { format!("{} -> {} ({})", self.by, self.top_words, self.shown.word()) }
    /// The first step to play: the first segment's, where it has one.
    pub fn first_step(&self) -> Option<(Place, Place)> { self.segments.first().and_then(|s| s.first) }
}

/// What the loop keeps of the reading of the first segment, so that it can play its step: the roots read, the reading, the entry the step serves.
#[derive(Debug, Clone)]
pub struct FirstReading { pub roots: Vec<Root>, pub read: crate::subgoal::Analysis, pub serves: EntryId }

/// ONE THING A SETTER GIVES: a sequence, the proposal it is where it is one, and the reading of its first segment where it was made.
pub struct Set<'p, S> { pub sequence: Sequence, pub proposal: Option<Proposal<'p, S>>, pub reading: Option<FirstReading> }

/// THE DOOR (see the head).
pub trait GoalSetter<'p, G: Game + Placed, J: Judge> {
    fn name(&self) -> &'static str;
    /// What this kind says of itself (door `setter`).
    fn card(&self) -> KindCard;
    /// The sequences of `side` at the position. May ask `proposers`.
    fn set(&self, at: &At<G, J>, side: Role, aim: AimKind, mem: &mut WorkingMemory, proposers: &dyn Proposer<'p, G, J>) -> Vec<Set<'p, G::State>>;
    /// Whether, where no sequence of the setter works, the loop asks the door `proposer` for the agenda (true) or takes the sets' own proposals (false: the setter asked the proposers itself).
    fn proposers_follow(&self) -> bool;
}

/// THE CARD of `proposers_as_before` (door `setter`): USED.
pub const PROPOSERS_AS_BEFORE_CARD: KindCard = KindCard { door: "setter", name: "proposers_as_before", why: "the proposers that exist, each proposal a sequence of one segment: the decision's agenda and answers are what they were before the door existed", standing: KindStanding::Used, reason: "", evidence: "" };

/// THE CARD of `end_first_hand_made` (door `setter`): a CANDIDATE, HAND-MADE.
pub const END_FIRST_HAND_MADE_CARD: KindCard = KindCard { door: "setter", name: "end_first_hand_made", why: "HAND-MADE, not proven: the top goal is the end against the other side's leader; the units of the other side that stand in its way are taken away first, each a segment (the first read on the real position, the later ones and the end on the position with the earlier units off); where a sequence works the decision plays its first step and asks nothing else; where none works it does what `main` does (SYSTEM_SPEC 11, ledger row 115)", standing: KindStanding::Candidate, reason: "a sequence commits only where the whole is shown by a proof or by a frame, and no frame exists yet; the hand-made part is the choice of the end as the top goal and of the units in its way as the segments", evidence: "" };

// ------------------------------------------------------------------------------------------------------------------------------ the rule of committing

/// What the other side's goals say after the first step, read once: the distances of their goals that do not hold already (a goal that holds is not a race, except a goal for a unit of ours, PLAN 79.119 (D)), how many goals could not be counted, and how many goals for a unit of ours were found and win nothing by the exchange (left out).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TheirSoonest { pub open: Vec<FreeDistance>, pub uncounted: usize, /** PLAN 79.119 (D): goals for a unit of ours found within the limit where the other side wins nothing by the exchange after its way: not counted */ pub no_gain: usize }

impl TheirSoonest {
    /// In words, with the unit.
    pub fn words(&self) -> String {
        let least = self.open.iter().filter_map(|d| d.upper()).min();
        let not_found = self.open.iter().filter(|d| d.upper().is_none()).count();
        format!("their goals counted: {} (of them {} not found within the limit); the least found distance {}; {} goals found that win nothing by the exchange, left out; {} goals could not be counted", self.open.len(), not_found, least.map(|n| format!("{n} own moves")).unwrap_or_else(|| "none found".into()), self.no_gain, self.uncounted)
    }
}

/// WHETHER THE SEGMENTS SERVE: the first segment `Proven` with a first step, every later segment `Planned` or better. `Err` says which clause fails. What a kind asks before it looks for another way (a way whose segments serve is not traded); the first clauses of `shape_works`.
pub fn segments_serve(seq: &Sequence) -> Result<(), String> {
    let Some(first) = seq.segments.first() else { return Err("the sequence has no segment".into()) };
    if first.state != SegmentState::Proven { return Err(format!("the first segment is {}, not proven on the real position", first.state.word())); }
    if first.first.is_none() { return Err("the first segment has no first step".into()); }
    if let Some((i, s)) = seq.segments.iter().enumerate().skip(1).find(|(_, s)| !s.state.planned_or_better()) { return Err(format!("segment {} is {}, not planned or better", i + 1, s.state.word())); }
    Ok(())
}

/// THE CLAUSES OF THE RULE THAT NEED NO READING OF THE OTHER SIDE: the segments serve (`segments_serve`) and the WHOLE is shown to work, by a proof or by a frame. A whole that is only planned does not work (Kaveh 2026-12-10: the stage 1 allowance is dropped; a planned end is not a goal that cannot be stopped). `Err` says which clause fails.
pub fn shape_works(seq: &Sequence) -> Result<(), String> {
    segments_serve(seq)?;
    match seq.shown {
        Shown::Proven | Shown::ByFrame { .. } => Ok(()),
        Shown::Planned => Err("the whole is only planned: shown by no proof and by no frame".into()),
        Shown::NotShown => Err("the whole sequence is not shown to work".into()),
    }
}

/// THE RULE OF COMMITTING (see the head): `Ok` where the sequence works, else `Err` with the clause that fails. `theirs` is read once by the caller. Their goals are counted after the first step (them to move); PLAN 79.118 (B): our side is the own moves of the WHOLE sequence (`Sequence::own_moves_whole`) less the first step already made (`race::race`): a goal of theirs found at that distance or nearer is first, and where ours is not below every lower bound of theirs it is not known, so the sequence does not work; theirs first, or not known to be after (a goal of theirs that could not be counted), is a no.
pub fn works_why(seq: &Sequence, theirs: &TheirSoonest) -> Result<(), String> {
    shape_works(seq)?;
    // PLAN 79.118 (B): our side of the race is the own moves of the WHOLE sequence less the first step already made, not the first segment's
    let own = seq.own_moves_whole().max(1);
    let r = race(FreeDistance::Found(own - 1), &theirs.open);
    let first = if theirs.uncounted > 0 && r.first != First::Theirs { First::Unknown } else { r.first };
    match first {
        First::Ours => Ok(()),
        First::Theirs => Err(format!("a goal of theirs lands no later than the whole sequence ({} own moves less the first step; {})", own, theirs.words())),
        First::Unknown => Err(format!("it is not known that no goal of theirs lands before the whole sequence ({} own moves less the first step; {})", own, theirs.words())),
    }
}

/// THE RULE OF COMMITTING as a yes or no.
pub fn works(seq: &Sequence, theirs: &TheirSoonest) -> bool { works_why(seq, theirs).is_ok() }

/// THEIR SOONEST, READ ONCE: the goals the proposers of the assembly make for `foe` at `after` (the position after our first step, them to move), each counted by `race::free_distance_of_goal`; a goal that holds already (distance 0) is not a race.
/// PLAN 79.119 (D), A GOAL OF THEIRS COUNTS WHERE IT WINS BY THE EXCHANGE. Interface: takes what it took; gives `TheirSoonest`; called by `roots::decide_through_assembly` once for a first step. For a goal made for a unit of ours (`OfSide::for_unit`): d is its free distance and the position after their way to it (`race::free_way_of_goal`, us passing, them to move again; where it holds already, `after` itself); it counts only where there the other side wins by the exchange (`replies::exchange_loss` above nought), at distance d + 1 (the move the unit is taken with; d nought counts at 1); a goal found that wins nothing is left out and counted in `no_gain`; a goal not found within the limit stays `NotFound`. Every other goal of theirs is counted as before.
#[allow(clippy::too_many_arguments)]
pub fn their_soonest<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, after: &G::State, foe: Role, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits) -> TheirSoonest where G::State: 'p {
    let mut out = TheirSoonest::default();
    let us = g.other(foe);
    for sg in goals_of_side::<G, J>(assembly, g, board, after, foe, given, p, judge, worth, limits) {
        if sg.for_unit {
            match free_way_of_goal(g, board, after, foe, &sg.goal, limits.k, judge) {
                Ok(Some((d, there))) => { if exchange_loss(g, judge, &there, us) > 0 { out.open.push(FreeDistance::Found(d + 1)); } else { out.no_gain += 1; } }
                Ok(None) => out.open.push(FreeDistance::NotFound(limits.k)),
                Err(_) => out.uncounted += 1,
            }
            continue;
        }
        match free_distance_of_goal(g, board, after, foe, &sg.goal, limits.k, judge) {
            Ok(FreeDistance::Found(0)) => {}
            Ok(d) => out.open.push(d),
            Err(_) => out.uncounted += 1,
        }
    }
    out
}

/// What the decision keeps of the sequences it was given, for the print: every sequence, the one that worked (its index), why each did not, their soonest where it was read, and the seconds.
#[derive(Debug, Clone, Default)]
pub struct SequenceNote { pub setter: &'static str, pub sequences: Vec<Sequence>, pub worked: Option<usize>, pub why_not: Vec<String>, pub theirs: Option<TheirSoonest>, pub seconds: f64 }
