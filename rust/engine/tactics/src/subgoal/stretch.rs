//! PLAN 79.78, THE SEARCH FOR A STRETCH THAT ENDS NEARER, IN THE ONE HEAP (SYSTEM_SPEC 11 blocks "The search for a stretch that ends nearer is in the one heap and can be left for a better line", "The number that must fall is the distance to the nearest imagined end", "A technique is a stretch of moves that ends nearer the goal though it may stand still between" and "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 85, 86, 84, 83; piece: tactical reasoner, layer 4).
//! Game-free: it names no object of a game. It is part of the arena (`impl Arena` below): no heap, no table of positions, no history and no goal form beside the arena's and the memory's. It replaces the search of 79.76 and 79.77 that ran beside the heap (with a table of its own, and was tried picture after picture under a fuse).
//!
//! INTERFACE (written before the body).
//!   `Stretching { key, goal_kind, target, technique, measure, pictures, show }`   what the caller gives `analyse` to ask a stretch of its first root: the name of the root's line (the target is kept in the memory under it), the kind of the goal (the technique's key), the kind of the unit the goal is about (the other side's step of it is labelled when replies are classed), a technique if the caller holds one, a measure to use in its place, `pictures`
//!       (made at the root's position: one `PictureAsk` for every picture of the root that has a distance) and `show` (a position said in words, for a print). The depth of a stretch and the budget of positions are `Limits::stretch_depth` and `Limits::stretch_nodes` (limits.rs).
//!   `PictureAsk { name, place, goal, numbers, reader }`   one picture: its place's name, the goal that is the picture (what is had when the stretch ends in it), the numbers its maker read at the root (its distance is `total` where it names one, else the parts unmet), and the maker's reading of ANY position toward it (`Read`).
//!   THE OPEN ITEMS (all of the one heap, `Opening`): a PICTURE of the root (put in at once, each with its goal made in the arena and its distance); a POSITION on a stretch (our move, a node of the memory's tree of changes reached by our steps and the other side's replies, with the own moves made on the way and its distance). Opening a picture opens the position at the root. Opening a position reads, at the node
//!       (memory stepped to it), our candidate steps (the steps the maker names toward the picture, the first steps of the tree's means toward the parts the position's goal lacks, `means_lazy`, and the keeping moves, asked of the memory's `would_mark`) and for each step every legal reply; each reply's position is a new open item with its own distance, or is nearer at once (its value is below the target, or it is the floor), or is dead.
//!   THE VERDICT is settled upward as the arena settles an 'or' of 'and's: a position is NEARER when its value is below the target carried for the root, or it is the floor, or SOME step of ours is nearer; a step is nearer when EVERY reply's position is nearer within the own moves allowed. Refusals: a unit of ours lost by the exchange, the other side without a move where it is not the end, the rules end it without our win,
//!       slack spent, the memory says the position came round. The root's verdict is DROP with the first step when a picture's stretch is settled, SILENT with its cause when the items of every picture are spent or the budget is. THE SEARCH IS LEFT: after every opening the heap gives the next best item of any picture; nothing runs to its end before another may start.
//!   PLAN 79.83, THE STRETCH FOR A ROOT OF THE STAKE `Win` (the end of the game for us forced within `Limits::win_depth` own moves; ledger row 90): the same search with three differences, all read from the root's stake. (1) THE FLOOR is the end had in one own move with no answer (`replies::end_had`, the question the arena's `won_at_once` asks), never the picture's count at nought; (2) at the LAST own move the end is read at the position's own leader (`Stretching::end_at`, the roots' own maker) and its candidates are the first steps of the means toward its lacks; before it, the candidates are the steps toward the pictures; the moves that keep are not candidates and a unit lost by the exchange does not refuse a step; (3) a reply's position is put in the heap UNREAD (with its parent's distance) and read when it comes out, so a step that fails after one reply is never read after the others; a step another picture's root already holds is not read again. A whole plan does not let the stretch go. Settled (against every reply the end is had): `analyse` sets `Analysis::won`, the plan's first step is the stretch's, and the strategy tree is in `Analysis::stretches`.
//!   PLAN 79.100 (1), THE BEST STRETCH, NOT THE FIRST (SYSTEM_SPEC 11 "The weight of a line", "Progress is a rank on the goal"; ledger rows 104, 103): where the stretch is NOT forced (a measure and a target: the walk's) the reading goes on after the first stretch settles, until no open item of it is left or its budget of positions or the clock ends it (what is left is counted, `Stats::stretch_left`), and `choose_stretch` keeps the BEST of the stretches settled. THE ONE ORDER of two settled stretches is `order_key`: the lower worst value of the measure after it (as `Value` compares), then the fewer own moves, then the earlier first step in the order of the rules' moves at the position (arbitrary, said so: it makes the choice independent of the order of the reading); the same order picks the step at every position below the root (`best_step`). No weight, no kind of unit, no number is in it. A forced stretch is as before: any settled one is a proof and the reading stops at it.
//!   `Probe` (the miner's door) asks the same search of one picture and a given measure.
//!   Called by: `analyse` (mod.rs) only. The floor of a position is the maker's (`Read::Floor`): a whole plan at a position would be an arena of its own and is not made (said in the BUILT note).
use super::arena::{Arena, Gn, Gs, Item, Up, What};
use super::bench::{Answer as BenchAnswer, Recorder};
use super::drop::{Drop, DropStats, Found, Measure, NodeReader, Numbers, Read, SettledFirst, Strat, StratReply, Technique, Value};
use super::replies::{replies, Class};
use super::entries::means_at;
use super::reading::{ends_without_our_win, parse, How};
use super::{change_of, facts_of, index_of, Analysis, Became, Goal, Limits, Open, Opening, Outlook, Priority, HOPEFUL_PRIORITY};
use crate::ledger::Judge;
use crate::progress::whole_key;
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_base::logic::Formula;
use cs_rep::lemma::Lit;
use cs_rep::statement::Change;
use cs_rep::working::{parts_count, Visit, WorkingMemory};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;


/// PLAN 79.109 (lifted from two literals of `expand_pos`): the two refusals that rest on the LINE coming round (path-dependent: a position met again on the line, not a fact of the position). `proof_number`'s problem reads them to tell a disproof that rests on the path from one that rests on the rules (method step 14).
pub(super) const LOOP_AFTER_STEP: &str = "the memory says a loop: the position after our step was met before on the line";
pub(super) const LOOP_ON_REPLY: &str = "the memory says a loop: the same facts met again on the line";

/// PLAN 79.83 STEP 1, THE STRETCH READ OUT (a print's and a test's door; nothing reads it back): what the search opened, picture by picture, position by position, in the tree's own words.
#[derive(Debug, Clone)]
pub struct StretchTrace { pub used: u64, pub budget: u64, pub depth: u32, pub win: bool, pub pictures: Vec<PicTrace> }
#[derive(Debug, Clone)]
pub struct PicTrace { pub name: String, pub state: &'static str, pub root: Option<PosTrace> }
#[derive(Debug, Clone)]
pub struct PosTrace { /** PLAN 79.112 (read-only): what proof-number search says of the node after the turn (`proven`, `disproven_rules`, `disproven_count`, `disproven_path`, `undecided`; empty where the stretch was not read by it) */ pub proof: &'static str, /** PLAN 79.112 (read-only, for the sleep side's mining): the goal the position is read against, as the layers' formula in words (`formula_terms`), and whether the position is dead by the count of own moves (the mark `limit`) and not by the rules */ pub says: String, pub limit: bool, /** PLAN 79.99 (the print): the weight of the position's line and the counts it was divided by from the root */ pub weight: f64, pub divided: Vec<usize>, pub own: u32, pub value: String, pub status: String, pub expanded: bool, pub moves: Vec<MoveTrace> }
#[derive(Debug, Clone)]
pub struct MoveTrace { /** PLAN 79.112 (read-only): the same for a step */ pub proof: &'static str, /** PLAN 79.112 (read-only): the step is dead by the count of own moves, not by the rules; and the maker named it toward the picture (`Pos::toward`) */ pub limit: bool, pub toward: bool, pub from: Place, pub to: Place, pub name: String, pub keep: bool, pub refused: Option<&'static str>, pub win: bool, pub status: String, pub replies: Vec<ReplyTrace> }
#[derive(Debug, Clone)]
pub struct ReplyTrace { pub name: String, pub ended: Option<bool>, pub child: Option<Box<PosTrace>>, /** PLAN 79.96: the line standing that answered the reply (its step's name) */ pub answered: Option<String> }

/// One picture of the root, as the caller reads it.
pub struct PictureAsk<'a, S> {
    /// the place the picture is at, in words
    pub name: String,
    pub place: Place,
    /// the picture as a goal of the arena (its rows: what is had where the stretch ends in it)
    pub goal: Goal,
    /// what the maker read at the root: its distance is `total` where it names one
    pub numbers: Numbers,
    /// the maker's reading of any position toward this picture
    pub reader: NodeReader<'a, S>,
}

/// What the caller gives `analyse` to ask a stretch of its first root (see the head).
pub struct Stretching<'a, S> {
    pub key: String,
    pub goal_kind: String,
    pub target: Option<Kind>,
    pub technique: Option<Technique>,
    pub measure: Option<Measure>,
    pub pictures: &'a dyn Fn(&mut WorkingMemory, &S) -> Vec<PictureAsk<'a, S>>,
    pub show: Option<&'a dyn Fn(&S) -> String>,
    /// PLAN 79.83: for a root of the stake `Win` (the end of the game for us): the end of the other side's leader AT A POSITION of the stretch, as ONE goal of ours (the roots' own maker, `roots::win_roots`, read at that position). The floor of the stretch is read against it at the last own move: the candidates there are the first steps of the means toward its lacks, and the end is had when the goal holds and the other side has no answer (`replies::end_had`). Where it is None the floor is read against the picture's goal.
    pub end_at: Option<&'a dyn Fn(&mut WorkingMemory, &S) -> Option<Goal>>,
    /// PLAN 79.86: for a stretch for a root of GAIN (a worth stage of the roots): the gains on offer AT A POSITION of the stretch (our move), as goals of ours (the roots' own maker, `roots::Seat::gains_on_offer`, read at that position). The stretch is then read as that of the end is (its own moves are `Limits::stretch_depth`, a whole plan does not let it go, a reply's position is read when it comes out), but its floor at the last own move is a taking by us that keeps its gain (`replies::gain_taken`) of at least the stake of the root and, with what we took before and what the replies took from us, a gain above nought; the candidates there are the first steps of the means toward those goals. Where it is None the stretch is the end's or the drive's.
    pub gain_at: Option<&'a dyn Fn(&S) -> Vec<Goal>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PS { Pending, Nearer, Dead }

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PicState { Waiting, Open, Dead, Found }

pub(super) struct Pic { pub ask: usize, pub gn: usize, pub state: PicState, pub root_pos: Option<usize>, /** PLAN 79.94: the picture is dead only because a limit of own moves ended a line unread (not a natural end of every line) */ pub limit: bool }

/// PLAN 79.96 (A), A LINE STANDING after a step of ours (SYSTEM_SPEC 11 "Several goals pursued at once: the other side has one reply ..."; ledger rows 102, 98): our step at the position with the other side given NO move (`Game::pass`) that reaches the floor of the stretch (the end had with no answer, or a taking that keeps its gain); `gain` is, for a stretch for a gain, what the line gains (at the pass: what it takes; where it answers a reply: the net gain of the line so far with it), None where the rules end the game for us or the floor is the end.
#[derive(Clone, Debug)]
pub(super) struct StandingLine { from: Place, to: Place, name: String, gain: Option<i64> }

/// A reply to a step of ours: opened (`child`), ended by the rules, or ANSWERED by a line standing (`answered_by`: not made a position of the stretch).
pub(super) struct Rp { name: String, ended: Option<bool>, child: Option<usize>, /** PLAN 79.96 (A) */ answered_by: Option<StandingLine> }

pub(super) struct Mv<S> { from: Place, to: Place, name: String, keep: bool, refused: Option<&'static str>, win: bool, s1: Option<S>, replies: Vec<Rp>, status: PS, pending: usize, /** PLAN 79.94: dead because a limit of own moves ran out on its line, not by a natural end */ limit: bool, /** PLAN 79.86: the gain of the line where this step is the floor of a stretch for a root of gain */ gain: Option<i64>, /** PLAN 79.96 (C): the step was read with one own move left after it (its replies are counted) */ counted: bool, /** PLAN 79.103 (3), THE CUT: the step was closed because a reply read leaves it a net no greater than the best net proven so far; the greatest net it could still have (None: not closed) */ cut: Option<i64> }

pub(super) struct Pos<S> {
    pic: usize, state: S, own: u32, trail: Vec<(Change, S)>, parent: Option<(usize, usize)>,
    goal: Option<Goal>, value: Value, by_value: bool, status: PS, expanded: bool, moves: Vec<Mv<S>>, toward: Vec<(Place, Place)>, numbers_cache: Option<Numbers>,
    /** PLAN 79.83: the maker has not read this position yet (a reply's position on a stretch for the end is read when the heap opens it, not when the step is made: a step that fails after one reply is never read after the others); `hint` is the distance it is put in the heap with until it is read */ read: bool, hint: u32,
    /** PLAN 79.86: for a stretch for a root of gain: the gain of the line so far at this position (what our steps took less what the replies took from us), and the gains on offer here (the goals the last own move is read against) */ net: i64, floors: Vec<Goal>,
    /** PLAN 79.94: dead because a limit of own moves ran out below it (a natural end of every line below it is not a limit) */ limit: bool,
    /** PLAN 79.99: the weight of the line this position stands on (`weight_below`): the root 1, else its parent's over the legal replies the defending side had; `was_read`: the maker read it (what the calibration rows count) */ weight: f64, was_read: bool,
    /** PLAN 79.106: the turn (the asking of the goal, 0 the first) this position was last expanded in; what a turn's record counts as its own */ opened_in: u32,
    /** PLAN 79.107: LET GO: the position hung below a position that `Arena::deepen` opened again, whose steps were cleared; nothing refers to it any more, it is never put in the heap, never opened and no scan of the positions counts it (`pos_live` says no) */ gone: bool,
}

/// The stretch search of a root: its pictures and the positions opened so far (the nodes of the strategies; every one is also a node of the memory's tree of changes through `step`, `back`), the target, the budget, the verdict.
pub(super) struct StretchRun<S> {
    pub root: usize, /** PLAN 79.86: the stretch is for a root of GAIN (`Stretching::gain_at`) */ pub gain: bool, /** PLAN 79.83: the root is of the stake `Win` (the end of the game for us): the floor is the end had in one own move with no answer (`replies::end_had`), not the picture's count at nought */ pub win: bool, key: String, target_kind: Option<Kind>, measure: Measure, tech: bool,
    depth: u32, budget: u64, used: u64, target: Value, carried: bool, now: Value, root_key: u64,
    pub pics: Vec<Pic>, pos: Vec<Pos<S>>, numbers: Vec<Numbers>, names: Vec<String>,
    /** (picture, step at the root, own moves of the strategy) once a stretch is settled */ pub found: Option<(usize, usize, u32)>,
    stats: DropStats, opened: usize,
    /** PLAN 79.103 (3): for a stretch for a gain read with `Limits::settled_kept`: the greatest net the rules allow here (the worths of the other side's units standing); the reading ends when a net meets it */ ceiling: i64, /** PLAN 79.103 (3): the greatest net proven at the root so far, and whether it met the ceiling (the reading of the stretch ends) */ best: Option<i64>, met: bool,
    /** PLAN 79.100 (f): the settled stretches the choice compared (`choose_stretch`) */ compared: Vec<super::drop::Compared>,
    /** PLAN 79.106: the turn of this stretch (0 the first asking; `Arena::deepen` makes the next) */ turn: u32,
}

/// PLAN 79.99, THE WEIGHT OF A LINE (SYSTEM_SPEC 11 "The weight of a line ..."; ledger row 104): the weight of a position made after a reply is its parent's weight over the count of legal replies the defending side had there (the replies that end the game at once counted); a single reply keeps it whole. The ONE place the weight is made; the defending side is whoever replies to the stretch's asker, and nothing here says whose it is.
pub(super) fn weight_below(parent: f64, replies: usize) -> f64 { parent / replies.max(1) as f64 }

/// The row of the calibration of a weight: 0 where it is 1, else the number of halvings (1: from a half up to under 1; 2: from a quarter up to under a half; and so on), the last row holding every lighter weight (`limits::WEIGHT_ROWS`). A row of a print, read by no decision.
pub(super) fn weight_row(w: f64) -> usize { if w >= 1.0 { return 0; } (((1.0 / w).log2().floor() as usize) + 1).min(crate::limits::WEIGHT_ROWS - 1) }

/// The distance of a position, in moves: the maker's `total` where it names one, else the parts unmet.
fn dist_of(n: &Numbers) -> u32 { n.get("total").unwrap_or(n.unmet as i64).max(0) as u32 }

impl<'a, G: Game + Placed, J: Judge> Arena<'a, G, J> {
    // ------------------------------------------------------------------------------------------------------------------------------ the start: every picture a goal, at once

    /// Put every picture of the root into the arena at once: its goal (with the root's stake) is made and has its entry in the memory, and an item of the picture goes into the one heap with its distance. The target is the carried one where the value now is not below it, else the value now of the nearest picture.
    pub(super) fn begin_stretch(&mut self, st: &Stretching<G::State>, asks: &[PictureAsk<G::State>], root: usize) {
        let units: Vec<String> = { let kinds = self.g.kind_names(); let mut v: Vec<String> = self.g.cells(&self.s).into_iter().map(|c| kinds[c.1 as usize].clone()).collect(); v.sort(); v };
        let gain = st.gain_at.is_some();
        let tech = st.technique.as_ref().filter(|t| t.goal_kind == st.goal_kind && t.units == units && st.end_at.is_none() && !gain);
        let depth = tech.map(|t| t.depth.min(self.lim.stretch_depth).max(1)).unwrap_or(self.lim.stretch_depth);
        let measure = st.measure.clone().or_else(|| tech.map(|t| t.measure.clone())).unwrap_or_else(|| if asks.iter().any(|a| a.numbers.get("total").is_some()) { Measure::distance() } else { Measure::plain() });
        let now = asks.iter().map(|a| measure.value(&a.numbers)).filter(|v| matches!(v, Value::At(_))).min().unwrap_or(Value::Unknown);
        let (target, carried) = match self.mem.target_of(&st.key).map(Value::At) { Some(t) if now >= t => (t, true), _ => (now.clone(), false) };
        let mut run = StretchRun { root, gain, win: st.end_at.is_some(), key: st.key.clone(), target_kind: st.target, measure, tech: tech.is_some(), depth, budget: self.lim.stretch_nodes, used: 0, target, carried, now, root_key: whole_key(self.g, &self.s), pics: vec![], pos: vec![], numbers: vec![], names: vec![], found: None, stats: DropStats::default(), opened: 0, ceiling: i64::MAX, best: None, met: false, compared: vec![], turn: 0 };
        // PLAN 79.103 (3): the greatest net the rules allow here: the worths of the other side's units standing
        if gain && self.lim.settled_kept { let kinds = self.g.kind_names(); run.ceiling = self.g.cells(&self.s).iter().filter(|c| c.0 != self.side).map(|c| self.judge.worth(&kinds[c.1 as usize])).sum(); }
        for (i, a) in asks.iter().enumerate() {
            let gi = self.make_picture_goal(Goal { side: a.goal.side, says: a.goal.says.clone() });
            run.pics.push(Pic { ask: i, gn: gi, state: PicState::Waiting, root_pos: None, limit: false });
            run.numbers.push(a.numbers.clone());
            run.names.push(a.name.clone());
        }
        let items: Vec<(usize, Open)> = asks.iter().enumerate().map(|(i, a)| (i, Open { what: Opening::Picture, alts: 0, outlook: Outlook::Unread, weight: 1.0, made: 0, distance: dist_of(&a.numbers), depth: 0, replies: 0, numbers: a.numbers.clone() })).collect();
        self.st = Some(run);
        for (i, o) in items { let k = self.push_item(&o, What::Picture(i)); self.bench_item(What::Picture(i), None, &o, k, Some(o.numbers.unmet)); }
    }

    /// The distance of the nearest picture of the root (its total where the maker names one, else the parts unmet), None where the root has no picture still standing: what a defect of that root is counted at (arena.rs `open`).
    pub(super) fn picture_distance(&self, root: usize) -> Option<u32> {
        let st = self.st.as_ref()?;
        if st.root != root { return None; }
        st.pics.iter().filter(|p| p.state != PicState::Dead).map(|p| dist_of(&st.numbers[p.ask])).min()
    }

    /// A picture's goal in the arena: a goal node that is not read (a stretch is looked for toward it), with its entry in the memory.
    fn make_picture_goal(&mut self, goal: Goal) -> usize {
        let eid = super::entries::goal_id(&mut self.mem, &goal).ok().map(|x| x.0);
        let i = self.gn.len();
        self.gn.push(Gn { goal, left: self.lim.k, depth: 0, up: Up::Root, state: Gs::Picture, parsed: Default::default(), lack: None, keeps: vec![], parts: vec![], means: vec![], read_key: None, read_order: 0, eid, given: vec![], asked: false });
        i
    }

    // ------------------------------------------------------------------------------------------------------------------------------ opening an item of a stretch

    /// An item of a stretch comes out of the heap: its picture or its position is opened, or it is let go (the root has a whole plan, a stretch is settled, it hangs below a step that is dead) or parked (the budget of positions is spent).
    pub(super) fn stretch_item(&mut self, item: Item, asks: &[PictureAsk<G::State>], parked: &mut Vec<Item>, until: Option<super::Key>) -> Option<super::Key> {
        let Item(k, sq, what) = item;
        let root = match &self.st { Some(st) => st.root, None => return None };
        // PLAN 79.100 (1): a stretch that is NOT forced keeps reading after the first stretch settles (the best is chosen where the reading ends, `choose_stretch`); a forced one is as before (a settled one is a proof); a whole plan of the root ends either
        // PLAN 79.101: the whole reading (`Limits::whole_reading`) is not ended by a settled stretch or a whole plan, and keeps no bound from the rules' end
        let whole = self.lim.whole_reading;
        if !whole && (self.forced_done() || self.st.as_ref().is_some_and(|s| !s.forced() && self.exact_g(root).is_some())) { return None; }
        if let What::Position(n) = what { if !self.pos_live(n) { return None; } }
        // PLAN 79.100 FOLLOW-UP, THE RULES' END AS A BOUND: a settled stretch every line of which ends the game for the asker by the rules in N own moves cannot be bettered by an item that has made N or more own moves (nothing is below the end of the game, and the own moves are the second key); such an item is not read and is counted as left
        if let Some(n) = self.rules_end_bound().filter(|_| !whole) {
            let made = match what { What::Position(p) => self.st.as_ref().map(|s| s.pos[p].own).unwrap_or(0), _ => 0 };
            if made >= n { self.stats.stopped += 1; parked.push(Item(k, sq, what)); return None; }
        }
        if self.stretch_spent() { parked.push(Item(k, sq, what)); return None; }
        // PLAN 79.98: the item is to be opened and its key is below `until`: it goes back, unread, and the run is set aside
        if let Some(best) = self.yields(k, until) { self.heap.push(Item(k, sq, what)); return Some(best); }
        self.open_item(what, k.chance, asks);
        None
    }

    /// PLAN 79.109 (lifted from `stretch_item`: ONE owner of what opening a position costs): whether the stretch's budget of positions is used or the asker's clock (`Limits::read_until`) has run out. Asked before an item is opened, by the heap's reading and by the proof-number driver alike.
    pub(super) fn stretch_spent(&self) -> bool { self.st.as_ref().is_some_and(|s| s.used >= s.budget) || self.lim.read_until.is_some_and(|t| std::time::Instant::now() >= t) }

    /// PLAN 79.109 (lifted from `stretch_item`): OPEN one item of the stretch: the log row, the counts, the picture or the position opened, the cut of a stretch for a gain. `chance` is the key's chance as the heap gave it (the log row says it; the proof-number driver, which has no key, says 1). The tests (budget, clock, yielding) are the caller's.
    pub(super) fn open_item(&mut self, what: What, chance: f64, asks: &[PictureAsk<G::State>]) {
        let (pic, made, distance) = match what {
            What::Picture(p) => (p, 0, self.st.as_ref().map(|s| dist_of(&s.numbers[p])).unwrap_or(0)),
            What::Position(n) => { let st = self.st.as_ref().expect("a stretch"); let p = &st.pos[n]; (p.pic, p.own, p.numbers_dist()) }
            What::Defect(_) => return,
        };
        let name = self.st.as_ref().map(|s| s.names[pic].clone()).unwrap_or_default();
        let order = self.log.len() + 1;
        self.log.push(super::ReadLog { order, end: 0, what: if matches!(what, What::Picture(_)) { Opening::Picture } else { Opening::Position }, picture: name, goal: String::new(), made, distance, chance });
        self.stats.stretch_opened += 1;
        self.bench_opened(what);
        if let Some(s) = self.st.as_mut() { s.used += 1; }
        match what {
            What::Picture(p) => self.open_picture(p, asks),
            What::Position(n) => self.expand_pos(n, asks),
            What::Defect(_) => {}
        }
        self.after_opening();
    }

    /// Whether a position still matters: it is undecided, and no step or position above it is closed. Where the stretch is forced a position or step already SETTLED is closed too (a settled one is a proof: what hangs below it is let go); where it is not forced only a DEAD one is (PLAN 79.100 (1): the reading goes on below what has settled, for a stretch that is better by `order_key`).
    fn pos_live(&self, n: usize) -> bool {
        let st = self.st.as_ref().expect("a stretch");
        if st.pos[n].gone || st.pos[n].status != PS::Pending { return false; }
        let forced = st.forced();
        // PLAN 79.101: in the whole reading nothing is closed by what hangs above it (the tree must not depend on the order the items were opened in)
        if self.lim.whole_reading { return true; }
        let closed = |s: PS| if forced { s != PS::Pending } else { s == PS::Dead };
        // PLAN 79.103: where the settled first steps are kept (a stretch for a gain), the root position's own settling closes nothing (its other first steps are still read), and a first step closed by the cut closes what hangs below it
        let kept = self.keeps_settled();
        let mut at = n;
        while let Some((pp, mi)) = st.pos[at].parent {
            let at_root = st.pos[pp].parent.is_none();
            if (!(kept && at_root) && closed(st.pos[pp].status)) || closed(st.pos[pp].moves[mi].status) || (kept && at_root && st.pos[pp].moves[mi].cut.is_some()) { return false; }
            at = pp;
        }
        true
    }

    fn open_picture(&mut self, p: usize, asks: &[PictureAsk<G::State>]) {
        let _m = cs_base::meter::span(&crate::meter_points::PICTURE_OPENED);
        {
            let st = self.st.as_mut().expect("a stretch");
            st.pics[p].state = PicState::Open;
            st.opened += 1;
        }
        let state = self.s.clone();
        let pi = self.make_pos(asks, p, state, 0, vec![], None, 1.0);
        if let Some(st) = self.st.as_mut() { st.pics[p].root_pos = Some(pi); }
        if let Some(r) = self.bench.as_mut() { r.alias((1, pi), (0, p)); }
        self.expand_pos(pi, asks);
    }

    // ------------------------------------------------------------------------------------------------------------------------------ the memory put at a node

    fn visit_of(&self, s: &G::State) -> Visit {
        let k = whole_key(self.g, s);
        let key = self.st.as_ref().map(|x| x.key.clone()).unwrap_or_default();
        Visit { goal: key, facts: k, proj: k, mover: self.g.mover(s).map_or(u64::MAX, |r| r as u64), count: self.g.moves_before_draw(s), own_moves: (self.mem.depth() / 2) as u32 }
    }

    /// The memory is put at the node: each change of the path a `step`, the position of each a visit (so the loop is asked of the memory).
    fn enter(&mut self, n: usize) {
        let trail: Vec<(Change, G::State)> = self.st.as_ref().expect("a stretch").pos[n].trail.clone();
        for (c, s) in trail { self.mem.step(c); let v = self.visit_of(&s); self.mem.visit(v); }
    }
    fn leave(&mut self, n: usize) { let k = self.st.as_ref().expect("a stretch").pos[n].trail.len(); for _ in 0..k { self.mem.back(); } }

    /// PLAN 79.99: the weight an item is put in the heap with: the position's weight where `Limits::weight_orders`, else 1 (the placeholder's value; the order is as before). Read by the key only.
    fn open_weight(&self, w: f64) -> f64 { if self.lim.weight_orders { w } else { 1.0 } }

    fn refuse(&mut self, why: &'static str) { if let Some(st) = self.st.as_mut() { *st.stats.refused.entry(why.to_string()).or_insert(0) += 1; } }

    fn lost_unit(&self, s1: &G::State) -> bool { super::replies::unit_lost(self.g, self.judge, s1, self.side) }

    fn won_by_us(&self, o: &[i64]) -> bool { o[self.side] > o[self.g.other(self.side)] }

    // ------------------------------------------------------------------------------------------------------------------------------ a position

    /// A position of ours on the stretch of picture `pic`, read by the picture's maker: its goal, its numbers, its value, its status (nearer at once: below the target or the floor; dead: unreadable, beyond the own moves allowed, or no own move left by the game's count; else open, and an item of the heap with the one key). The root position is open whatever its value.
    fn make_pos(&mut self, asks: &[PictureAsk<G::State>], pic: usize, state: G::State, own: u32, trail: Vec<(Change, G::State)>, parent: Option<(usize, usize)>, weight: f64) -> usize {
        let ask = &asks[self.st.as_ref().expect("a stretch").pics[pic].ask];
        // PLAN 79.83: for the roots of the end the own moves allowed are the stretch's: a position beyond them is dead and is not read (only an end counts there, and it is found by the step that makes it)
        if parent.is_some() && self.st.as_ref().is_some_and(|s| s.forced() && own >= s.depth) {
            let st = self.st.as_mut().expect("a stretch");
            let i = st.pos.len();
            st.pos.push(Pos { pic, state, own, trail, parent, goal: None, value: Value::Unknown, by_value: false, status: PS::Dead, expanded: false, moves: vec![], toward: vec![], numbers_cache: None, read: true, hint: 0, net: 0, floors: vec![], limit: true, weight, was_read: false, opened_in: 0, gone: false });
            st.stats.nodes += 1;
            return i;
        }
        // PLAN 79.83: a reply's position on a stretch for the end is put in the heap unread, with its parent's distance, and read when it comes out (`read_pos`)
        if let Some((pp, _)) = parent {
            if self.st.as_ref().is_some_and(|s| s.forced()) {
                let st = self.st.as_mut().expect("a stretch");
                let hint = st.pos[pp].hint_dist();
                let i = st.pos.len();
                st.pos.push(Pos { pic, state, own, trail, parent, goal: None, value: Value::Unknown, by_value: false, status: PS::Pending, expanded: false, moves: vec![], toward: vec![], numbers_cache: None, read: false, hint, net: 0, floors: vec![], limit: false, weight, was_read: false, opened_in: 0, gone: false });
                let o = Open { what: Opening::Position, alts: 0, outlook: Outlook::Unread, weight: self.open_weight(weight), made: own, distance: hint, depth: own, replies: 0, numbers: Numbers::default() };
                let k = self.push_item(&o, What::Position(i));
                self.bench_item(What::Position(i), parent.map(|(pp, _)| What::Position(pp)), &o, k, None);
                return i;
            }
        }
        let (numbers, goal, toward, floor) = match (ask.reader)(&mut self.mem, &state) {
            Read::Goal { goal, maker, steps } => {
                let idx = index_of(self.g, self.board, &state, &goal.says);
                let (unmet, parts) = parts_count(&goal.says, &idx);
                (Some(Numbers { unmet, parts, own_needed: None, maker }), Some(goal), steps, false)
            }
            Read::Floor => (None, None, vec![], true),
            Read::Unknown => (None, None, vec![], false),
        };
        let (value, target, depth) = {
            let st = self.st.as_ref().expect("a stretch");
            let value = if floor { Value::Floor } else { match &numbers { Some(n) => st.measure.value(n), None => Value::Unknown } };
            (value, st.target.clone(), st.depth)
        };
        // PLAN 79.83: for the roots of the end the picture's count at nought is not the floor
        let by_value = !self.st.as_ref().is_some_and(|s| s.forced()) && (floor || value < target);
        let mut status = if parent.is_none() { PS::Pending } else if by_value { PS::Nearer } else if value == Value::Unknown || own >= depth { PS::Dead } else { PS::Pending };
        // the game's count: a position that needs one more own move of ours, with none left before it calls a draw, is dead
        if status == PS::Pending && parent.is_some() { if let Some(left) = self.g.moves_before_draw(&state) { if (left + 1) / 2 < 1 { status = PS::Dead; self.refuse("slack is spent"); } } }
        let dist = numbers.as_ref().map(dist_of).unwrap_or(0);
        // PLAN 79.94: a position dead because the own moves allowed are spent is a limit's hit (unread), not a natural end
        let limit = status == PS::Dead && parent.is_some() && own >= depth && value != Value::Unknown;
        let st = self.st.as_mut().expect("a stretch");
        let i = st.pos.len();
        st.pos.push(Pos { pic, state, own, trail, parent, goal, value, by_value, status, expanded: false, moves: vec![], toward, numbers_cache: numbers.clone(), read: true, hint: 0, net: 0, floors: vec![], limit, weight, was_read: true, opened_in: 0, gone: false });
        st.stats.nodes += 1;
        if status == PS::Pending && parent.is_some() {
            let lacks = numbers.as_ref().map(|n| n.unmet);
            let o = Open { what: Opening::Position, alts: 0, outlook: Outlook::Unread, weight: self.open_weight(weight), made: own, distance: dist, depth: own, replies: 0, numbers: numbers.unwrap_or_default() };
            let k = self.push_item(&o, What::Position(i));
            self.bench_item(What::Position(i), parent.map(|(pp, _)| What::Position(pp)), &o, k, lacks);
        }
        i
    }


    /// PLAN 79.83: read a position that was put in the heap unread (see `Pos::read`): the maker's reading of it, its numbers and its steps. Unreadable: the position is dead and the step above it with it. Returns whether the position is still to be expanded.
    fn read_pos(&mut self, pi: usize, asks: &[PictureAsk<G::State>]) -> bool {
        let _m = cs_base::meter::span(&crate::meter_points::STRETCH_POSITION_READ);
        self.st.as_mut().expect("a stretch").pos[pi].was_read = true;
        let (pic, state, own) = { let p = &self.st.as_ref().expect("a stretch").pos[pi]; (p.pic, p.state.clone(), p.own) };
        // PLAN 79.83: a position of the last own move of a stretch for the end is read against the end of the game at THAT position (the roots' own maker), not against a picture: whatever a reply made of the other side's leader, the end is where it stands
        if self.st.as_ref().is_some_and(|s| s.win && own + 1 >= s.depth) {
            if let Some(end_at) = self.end_at {
                let goal = end_at(&mut self.mem, &state);
                let mut dead = goal.is_none();
                if !dead { if let Some(left) = self.g.moves_before_draw(&state) { if (left + 1) / 2 < 1 { dead = true; self.refuse("slack is spent"); } } }
                let st = self.st.as_mut().expect("a stretch");
                st.stats.nodes += 1;
                let p = &mut st.pos[pi];
                p.read = true;
                p.goal = goal;
                if dead { p.status = PS::Dead; }
                return !dead;
            }
        }
        // PLAN 79.86: a position of the last own move of a stretch for a root of gain is read against the gains on offer AT THAT position (the roots' own maker): whatever a reply made of their units, the gain is where it stands; none on offer: the position is dead
        if self.st.as_ref().is_some_and(|s| s.gain && own + 1 >= s.depth) {
            if let Some(gain_at) = self.gain_at.clone() {
                let goals = gain_at(&state);
                let mut dead = goals.is_empty();
                if !dead { if let Some(left) = self.g.moves_before_draw(&state) { if (left + 1) / 2 < 1 { dead = true; self.refuse("slack is spent"); } } }
                let st = self.st.as_mut().expect("a stretch");
                st.stats.nodes += 1;
                let p = &mut st.pos[pi];
                p.read = true;
                p.goal = goals.first().cloned();
                p.floors = goals;
                if dead { p.status = PS::Dead; }
                return !dead;
            }
        }
        let ask = &asks[self.st.as_ref().expect("a stretch").pics[pic].ask];
        let (numbers, goal, toward, floor) = match (ask.reader)(&mut self.mem, &state) {
            Read::Goal { goal, maker, steps } => {
                let idx = index_of(self.g, self.board, &state, &goal.says);
                let (unmet, parts) = parts_count(&goal.says, &idx);
                (Some(Numbers { unmet, parts, own_needed: None, maker }), Some(goal), steps, false)
            }
            Read::Floor => (None, None, vec![], true),
            Read::Unknown => (None, None, vec![], false),
        };
        if let (Some(r), Some(n)) = (self.bench.as_mut(), numbers.as_ref()) { r.set_lacks((1, pi), n.unmet); }
        let (measure_value, depth) = { let st = self.st.as_ref().expect("a stretch"); (if floor { Value::Floor } else { match &numbers { Some(n) => st.measure.value(n), None => Value::Unknown } }, st.depth) };
        let mut dead = measure_value == Value::Unknown || own >= depth;
        let limit = own >= depth && measure_value != Value::Unknown;
        if !dead { if let Some(left) = self.g.moves_before_draw(&state) { if (left + 1) / 2 < 1 { dead = true; self.refuse("slack is spent"); } } }
        let st = self.st.as_mut().expect("a stretch");
        st.stats.nodes += 1;
        let p = &mut st.pos[pi];
        p.read = true;
        p.goal = goal;
        p.toward = toward;
        p.value = measure_value;
        p.numbers_cache = numbers;
        if dead { p.status = PS::Dead; p.limit = limit; }
        !dead
    }

    /// Expand a position: our candidate steps (the maker's, the tree's means toward the parts the position's goal lacks, and the moves that keep), each read for the refusals, each with every legal reply and the position after it. The memory is put at the node for the reading and left as it was.
    fn expand_pos(&mut self, pi: usize, asks: &[PictureAsk<G::State>]) {
        let _m = cs_base::meter::span(&crate::meter_points::STRETCH_POSITION_EXPANDED);
        {
            let st = self.st.as_mut().expect("a stretch");
            if st.pos[pi].expanded { return; }
            st.pos[pi].expanded = true;
            st.pos[pi].opened_in = st.turn;
            st.stats.expanded += 1;
        }
        if !self.st.as_ref().expect("a stretch").pos[pi].read && !self.read_pos(pi, asks) { self.settle_up(pi); return; }
        let (state, own, trail, pic, goal, toward, floors, net) = { let p = &self.st.as_ref().expect("a stretch").pos[pi]; (p.state.clone(), p.own, p.trail.clone(), p.pic, p.goal.clone(), p.toward.clone(), p.floors.clone(), p.net) };
        let (gain_mode, depth, stake_w) = { let st = self.st.as_ref().expect("a stretch"); (st.gain, st.depth, self.lim.gain_least) };
        let kinds = self.g.kind_names();
        let judge = self.judge;
        let worth_of = |k: Option<Kind>| -> i64 { k.map(|k| judge.worth(&kinds[k as usize])).unwrap_or(0) };
        // PLAN 79.86: at the last own move of a stretch for a root of gain the candidates are the first steps of the means toward the gains on offer here
        let cand_goals: Vec<Goal> = if gain_mode && own + 1 >= depth { floors.clone() } else { goal.clone().into_iter().collect() };
        let side = self.side;
        let left = self.lim.k.saturating_sub(own);
        // the entries the arena's goals read (their means and defects): a move that marks none of them keeps what the goal depends on
        let watched: BTreeSet<u64> = self.mn.iter().filter_map(|m| m.eid).chain(self.dn.iter().filter_map(|d| d.eid)).collect();
        self.enter(pi);
        // the rows of this position, read once for the change of every step asked from it (at the first step that asks)
        let before_rows: std::cell::OnceCell<Vec<cs_rep::fact::Fact>> = std::cell::OnceCell::new();
        let (gref, bref) = (self.g, self.board);
        let before_facts = || before_rows.get_or_init(|| facts_of(gref, bref, &state));
        let mut cands: Vec<(Place, Place, bool)> = vec![];
        for &(f, t) in toward.iter() { if self.g.find_step(&state, f, t).is_some() && !cands.iter().any(|c| c.0 == f && c.1 == t) { cands.push((f, t, false)); } }
        for goal in &cand_goals {
            // the first steps of the tree's means toward the parts the goal lacks here, FROM THE MEMORY at this node (PLAN 79.79 step 4: the goal's entry is held from the node above and is listed again only where the steps and the replies marked what its list read; the stretch does not call the means generator)
            let idx = index_of(self.g, self.board, &state, &goal.says);
            let parsed = parse(self.g, &goal.says);
            let keeps: Vec<Lit> = parsed.parts.iter().filter(|p| p.holds_in(self.g, &idx)).map(|p| p.row.clone()).collect();
            let lacks: Vec<&super::reading::Part> = parsed.parts.iter().filter(|p| !p.holds_in(self.g, &idx)).collect();
            for part in lacks.iter().copied() {
                // the goal the arena would read for this lack: the whole goal where one row lacks, the row with the rows that hold where several do
                let asked = if lacks.len() == 1 { goal.clone() } else { let mut conj = vec![part.formula(self.g)]; conj.extend(keeps.iter().cloned().map(Formula::Lit)); Goal { side: goal.side, says: if conj.len() == 1 { conj.remove(0) } else { Formula::And(conj) } } };
                let listed = means_at(&mut self.mem, &mut self.rd, self.g, &self.terms, self.board, &state, &idx, &asked, part, &keeps, left).unwrap_or_default();
                for m in listed {
                    let st1 = match m.how { How::Step => (m.from, m.stop), How::Far { via } => (m.from, via), How::Stay { .. } => continue };
                    if self.g.find_step(&state, st1.0, st1.1).is_some() && !cands.iter().any(|c| c.0 == st1.0 && c.1 == st1.1) { cands.push((st1.0, st1.1, false)); }
                }
            }
        }
        let tree_steps = cands.len();
        let win_mode = self.st.as_ref().is_some_and(|s| s.win);
        let forced = self.st.as_ref().is_some_and(|s| s.forced());
        // PLAN 79.83: the candidates of the end are the steps toward its pictures; the moves that keep are the hold's, not the end's
        if goal.is_some() && !forced {
            for m in self.g.moves(&state) {
                let (f, t) = self.g.move_ends(&state, &m);
                if cands.iter().any(|c| c.0 == f && c.1 == t) { continue; }
                let s1 = self.g.apply(&state, &m);
                let c = Change::between_sorted(before_facts(), &facts_of(self.g, self.board, &s1));
                if self.mem.would_mark(&c).iter().all(|id| !watched.contains(id)) { cands.push((f, t, true)); }
            }
        }
        if let Some(st) = self.st.as_mut() { st.stats.own_candidates += tree_steps as u64; st.stats.keeps += (cands.len() - tree_steps) as u64; }
        let mut moves: Vec<Mv<G::State>> = vec![];
        for (f, t, keep) in cands {
            // PLAN 79.83: for the roots of the end the verdict of a step does not depend on the picture it was named by (the last own move reads the end at its position), so a step another picture's root already holds is not read again: its verdict is that one's
            if forced && own == 0 && self.st.as_ref().expect("a stretch").pos.iter().any(|q| q.parent.is_none() && q.pic != pic && q.moves.iter().any(|m| m.from == f && m.to == t)) { continue; }
            if let Some(st) = self.st.as_mut() { st.stats.moves_seen += 1; }
            let Some(m) = self.g.find_step(&state, f, t) else { continue };
            let name = self.g.move_name(&state, &m);
            let s1 = self.g.apply(&state, &m);
            let mut mv = Mv { from: f, to: t, name, keep, refused: None, win: false, s1: None, replies: vec![], status: PS::Pending, pending: 0, limit: false, gain: None, counted: false, cut: None };
            // PLAN 79.81: the ONE test of a step after which the game ends without our win (`ends_without_our_win`, reading.rs), the same for a whole plan's step, a stretch's and a hold's
            if let Some(w) = ends_without_our_win(self.g, &s1, side) { mv.refused = Some(w); mv.status = PS::Dead; self.refuse(w); mv.s1 = Some(s1); moves.push(mv); continue; }
            if self.g.outcome(&s1).is_some() { mv.win = true; mv.status = PS::Nearer; mv.s1 = Some(s1); moves.push(mv); continue; }
            if gain_mode && own + 1 >= depth {
                // PLAN 79.86: the floor of a stretch for a root of gain: our step takes a unit and the gain is KEPT (`replies::gain_taken`), of at least the stake of the root and, with the line so far, a gain above nought
                match super::replies::gain_taken(self.g, self.judge, &state, &m, &s1, side) {
                    Some(w) if w >= stake_w && net + w > 0 => { mv.win = true; mv.gain = Some(net + w); mv.status = PS::Nearer; mv.s1 = Some(s1); moves.push(mv); continue; }
                    _ => { let w = "the gain is not kept and no own move is left"; mv.refused = Some(w); mv.status = PS::Dead; mv.limit = true; self.refuse(w); mv.s1 = Some(s1); moves.push(mv); continue; }
                }
            }
            if win_mode {
                // PLAN 79.83: the floor of a stretch for the end: the end of the picture had after this step with no answer (`replies::end_had`, the question `won_at_once` asks); where it is not, a step on the last own move allowed leads nowhere
                if own + 1 >= self.st.as_ref().expect("a stretch").depth {
                    let end_goal = if self.end_at.is_some() { goal.clone() } else { Some(asks[self.st.as_ref().expect("a stretch").pics[pic].ask].goal.clone()) };
                    if end_goal.as_ref().is_some_and(|eg| super::replies::end_had(self.g, self.board, self.judge, &s1, eg)) { mv.win = true; mv.status = PS::Nearer; mv.s1 = Some(s1); moves.push(mv); continue; }
                    let w = "the end is not had and no own move is left"; mv.refused = Some(w); mv.status = PS::Dead; mv.limit = true; self.refuse(w); mv.s1 = Some(s1); moves.push(mv); continue;
                }
            }
            let reps = self.g.moves(&s1);
            // PLAN 79.83: a unit lost by the exchange does not refuse a step on the way to the end of the game (the end is the stake above every worth, ledger row 90)
            let refused: Option<&'static str> = if !forced && self.lost_unit(&s1) { Some("a unit of ours is lost by the exchange") } else {
                // the position after our step met before on the line (a position with the other side to move): the line comes round
                let k1 = whole_key(self.g, &s1);
                let key = self.st.as_ref().expect("a stretch").key.clone();
                if self.mem.round_of(&Visit { goal: key, facts: k1, proj: k1, mover: self.g.mover(&s1).map_or(u64::MAX, |r| r as u64), count: self.g.moves_before_draw(&s1), own_moves: (self.mem.depth() / 2) as u32 + 1 }).looped.is_some() { Some(LOOP_AFTER_STEP) } else { None }
            };
            if let Some(w) = refused { mv.refused = Some(w); mv.status = PS::Dead; self.refuse(w); mv.s1 = Some(s1); moves.push(mv); continue; }
            // every reply: the rules end it, or the position after it (our move) is read
            let facts_s1 = facts_of(self.g, self.board, &s1);
            let edge_ours = Change::between_sorted(before_facts(), &facts_s1);
            let root_key = self.st.as_ref().expect("a stretch").root_key;
            let mut ends: Vec<(String, G::State, Option<bool>, i64)> = vec![];
            let took_w = if gain_mode { worth_of(self.g.move_info(&state, &m).1) } else { 0 };
            let mut why: Option<&'static str> = None;
            for r in reps {
                let rname = self.g.move_name(&s1, &r);
                let s2 = self.g.apply(&s1, &r);
                if let Some(o) = self.g.outcome(&s2) {
                    let ours = self.won_by_us(&o);
                    if !ours { why = Some("the rules end it without our win"); break; }
                    ends.push((rname, s2, Some(true), 0));
                    continue;
                }
                let Some(sm2) = (if self.g.mover(&s2) == Some(side) { Some(s2.clone()) } else { self.g.pass(&s2) }) else { why = Some("the rules end it without our win"); break };
                let key2 = whole_key(self.g, &sm2);
                let key = self.st.as_ref().expect("a stretch").key.clone();
                let looped = key2 == root_key || self.mem.round_of(&Visit { goal: key, facts: key2, proj: key2, mover: self.g.mover(&sm2).map_or(u64::MAX, |x| x as u64), count: self.g.moves_before_draw(&sm2), own_moves: (self.mem.depth() / 2) as u32 + 1 }).looped.is_some();
                if looped { why = Some(LOOP_ON_REPLY); break; }
                let lost = if gain_mode { worth_of(self.g.move_info(&s1, &r).1) } else { 0 };
                ends.push((rname, s2, None, lost));
            }
            if let Some(w) = why { mv.refused = Some(w); mv.status = PS::Dead; self.refuse(w); mv.s1 = Some(s1); moves.push(mv); continue; }
            // PLAN 79.96 (A), (C): a step of a stretch for the end or a gain after which ONE own move is left (the position after any reply is the floor's) has its replies counted; with `Limits::lines_first` its lines standing are read first, with the other side given no move
            let counted = forced && own + 2 == depth;
            mv.counted = counted;
            let pic_goal: Option<Goal> = Some(asks[self.st.as_ref().expect("a stretch").pics[pic].ask].goal.clone());
            let lines: Vec<StandingLine> = if counted && self.lim.lines_first { self.lines_standing(&s1, net + took_w, &pic_goal) } else { vec![] };
            // PLAN 79.99: the weight of every position after a reply to this step (the replies were counted above, those that end the game at once among them)
            let below = weight_below(self.st.as_ref().expect("a stretch").pos[pi].weight, ends.len());
            let mut rps: Vec<Rp> = vec![];
            let mut dead = false;
            let mut dead_natural = false;
            for (rname, s2, ended, lost) in ends {
                if ended.is_some() { rps.push(Rp { name: rname, ended, child: None, answered_by: None }); continue; }
                let sm2 = if self.g.mover(&s2) == Some(side) { s2.clone() } else { self.g.pass(&s2).expect("a pass was found") };
                if counted {
                    if let Some(st) = self.st.as_mut() { st.stats.replies += 1; }
                    // PLAN 79.96 (A): the lines standing are tried in the position after the reply, in their order; the first that holds answers it and the reply is not opened
                    let eg = if lines.is_empty() { None } else { self.floor_goal(&sm2, &pic_goal) };
                    if !lines.is_empty() && self.reply_alive(&sm2, &eg) {
                        let net2 = net + took_w - lost;
                        let mut hit: Option<StandingLine> = None;
                        for l in &lines { if let Some(g) = self.line_holds(&sm2, l, eg.as_ref(), net2) { hit = Some(StandingLine { gain: g, ..l.clone() }); break; } }
                        if let Some(l) = hit {
                            if let Some(st) = self.st.as_mut() { st.stats.replies_answered += 1; }
                            let _a = cs_base::meter::span(&crate::meter_points::REPLY_ANSWERED);
                            rps.push(Rp { name: rname, ended: None, child: None, answered_by: Some(l) });
                            continue;
                        }
                    }
                    if let Some(st) = self.st.as_mut() { st.stats.defences_opened += 1; }
                    let _o = cs_base::meter::span(&crate::meter_points::DEFENCE_OPENED);
                }
                let _m = cs_base::meter::span(&crate::meter_points::STRETCH_REPLY);
                let edge_theirs = Change::between_sorted(&facts_s1, &facts_of(self.g, self.board, &s2));
                let mut tr = trail.clone();
                tr.push((edge_ours.clone(), s1.clone()));
                tr.push((edge_theirs, s2.clone()));
                let c = self.make_pos(asks, pic, sm2, own + 1, tr, Some((pi, moves.len())), below);
                if gain_mode { if let Some(st) = self.st.as_mut() { st.pos[c].net = net + took_w - lost; } }
                match self.st.as_ref().expect("a stretch").pos[c].status { PS::Dead => { dead = true; if !self.st.as_ref().expect("a stretch").pos[c].limit { dead_natural = true; } if counted { if let Some(st) = self.st.as_mut() { st.stats.defences_broke += 1; } let _b = cs_base::meter::span(&crate::meter_points::DEFENCE_BROKE); } }, PS::Pending => mv.pending += 1, PS::Nearer => {} }
                rps.push(Rp { name: rname, ended: None, child: Some(c), answered_by: None });
            }
            if let Some(r) = self.bench.as_mut() { let n = rps.len(); for rp in &rps { if let Some(c) = rp.child { r.set_replies((1, c), n); } } }
            mv.replies = rps;
            mv.s1 = Some(s1);
            mv.status = if dead { PS::Dead } else if mv.pending == 0 { PS::Nearer } else { PS::Pending };
            // PLAN 79.94: a step is refuted by a natural end where some reply leaves no way by the rules; else its failure is a limit's
            mv.limit = dead && !dead_natural;
            moves.push(mv);
        }
        self.leave(pi);
        let status = if moves.iter().any(|m| m.status == PS::Nearer) { PS::Nearer } else if moves.iter().all(|m| m.status == PS::Dead) { PS::Dead } else { PS::Pending };
        {
            let st = self.st.as_mut().expect("a stretch");
            // PLAN 79.94: a position with no way is refuted naturally only where every step of it was
            st.pos[pi].limit = status == PS::Dead && moves.iter().any(|m| m.limit);
            st.pos[pi].moves = moves;
            st.pos[pi].status = status;
        }
        if status != PS::Pending { self.settle_up(pi); }
    }

    // ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.106: a deeper asking CONTINUES the reading kept

    /// PLAN 79.106: whether the reading this arena holds can be continued to `depth` own moves, the pictures asked now being `pictures` in number: it is a stretch for the end (not a gain: a gain's functions are local to its call), nothing was settled by it (a settled one is a proof and is not asked deeper), it was read to fewer own moves than asked, and the same pictures stand.
    pub(super) fn can_deepen(&self, depth: u32, pictures: usize) -> bool {
        self.st.as_ref().is_some_and(|s| s.forced() && s.found.is_none() && s.depth < depth && s.pics.len() == pictures)
    }

    /// PLAN 79.106, THE CONTINUING (SYSTEM_SPEC 11 "The goals take turns ...", step (a); ledger row 111): the reading kept (a finished one, not spent) is carried to `depth` own moves. WHAT STAYS: every position and step settled by the rules or by a proof (Nearer), every position dead below the last own move level (its steps were refused by the rules, or every reply was read), every position expanded below that level. WHAT IS OPENED AGAIN: the positions of the LAST own move level of the old count (`own + 1 == old depth`) that are not proven: they were read in the form of the last own move (against the end at that position; a step tested at the floor) and a deeper count reads them in the form of a move that is not the last. What hangs above them is settled again from its children (a step is dead where a reply's position is, nearer where every reply's is, else pending; a position is nearer where a step is, dead where every step is), and a position that was let go under a step that was dead and lives again gets its item back. The turn's own count starts at nought (`DropStats`, `Pos::opened_in`); the budget of positions is the turn's.
    pub(super) fn deepen(&mut self, depth: u32) {
        let budget = self.lim.stretch_nodes;
        let frontier: Vec<usize> = {
            let st = self.st.as_mut().expect("a stretch");
            let old = st.depth;
            st.depth = depth; st.budget = budget; st.used = 0; st.stats = DropStats::default(); st.turn += 1;
            (0..st.pos.len()).filter(|&i| { let p = &st.pos[i]; !p.gone && p.expanded && p.own + 1 >= old && p.status != PS::Nearer }).collect()
        };
        {
            let st = self.st.as_mut().expect("a stretch");
            // PLAN 79.107: what hangs below a position opened again is LET GO (every position below it, by its steps' replies), before its steps are cleared
            for &q in &frontier {
                let mut below: Vec<usize> = st.pos[q].moves.iter().flat_map(|m| m.replies.iter().filter_map(|r| r.child)).collect();
                while let Some(c) = below.pop() {
                    if st.pos[c].gone { continue; }
                    st.pos[c].gone = true;
                    below.extend(st.pos[c].moves.iter().flat_map(|m| m.replies.iter().filter_map(|r| r.child)));
                }
            }
            for &q in &frontier {
                let p = &mut st.pos[q];
                p.expanded = false; p.moves.clear(); p.status = PS::Pending; p.limit = false;
                if p.parent.is_some() { p.read = false; p.goal = None; p.toward.clear(); p.numbers_cache = None; p.floors.clear(); p.value = Value::Unknown; p.by_value = false; p.was_read = false; }
            }
            // the ancestors of the positions opened again, settled again from their children, the deepest first
            let mut dirty: BTreeSet<usize> = BTreeSet::new();
            for &q in &frontier { let mut at = q; while let Some((pp, _)) = st.pos[at].parent { dirty.insert(pp); at = pp; } }
            for &i in dirty.iter().rev() {
                for mi in 0..st.pos[i].moves.len() {
                    if st.pos[i].moves[mi].win || st.pos[i].moves[mi].refused.is_some() { continue; }
                    let (mut pending, mut dead, mut natural) = (0usize, false, false);
                    for r in &st.pos[i].moves[mi].replies {
                        let Some(c) = r.child else { continue };
                        match st.pos[c].status { PS::Pending => pending += 1, PS::Dead => { dead = true; if !st.pos[c].limit { natural = true; } } PS::Nearer => {} }
                    }
                    let mv = &mut st.pos[i].moves[mi];
                    mv.pending = pending;
                    mv.status = if dead { PS::Dead } else if pending == 0 { PS::Nearer } else { PS::Pending };
                    mv.limit = dead && !natural;
                }
                let p = &mut st.pos[i];
                if p.moves.iter().any(|m| m.status == PS::Nearer) { p.status = PS::Nearer; p.limit = false; }
                else if p.moves.iter().all(|m| m.status == PS::Dead) { p.status = PS::Dead; p.limit = p.moves.iter().any(|m| m.limit); }
                else { p.status = PS::Pending; p.limit = false; }
            }
            for k in 0..st.pics.len() {
                let Some(rp) = st.pics[k].root_pos else { continue };
                match st.pos[rp].status { PS::Pending => { st.pics[k].state = PicState::Open; st.pics[k].limit = false; } PS::Dead => { st.pics[k].state = PicState::Dead; st.pics[k].limit = st.pos[rp].limit; } PS::Nearer => {} }
            }
        }
        // the positions that are to be read and have no item in the heap get one (those let go under a step that was dead, and those opened again)
        let in_heap: BTreeSet<usize> = self.heap.iter().filter_map(|it| match it.2 { What::Position(n) => Some(n), _ => None }).collect();
        let n = self.st.as_ref().expect("a stretch").pos.len();
        for i in 0..n {
            let (want, parent, o) = {
                let st = self.st.as_ref().expect("a stretch");
                let p = &st.pos[i];
                if p.status != PS::Pending || p.expanded || in_heap.contains(&i) { continue; }
                (self.pos_live(i), p.parent.map(|(pp, _)| What::Position(pp)), Open { what: Opening::Position, alts: 0, outlook: Outlook::Unread, weight: self.open_weight(p.weight), made: p.own, distance: p.numbers_dist(), depth: p.own, replies: 0, numbers: Numbers::default() })
            };
            if !want { continue; }
            let k = self.push_item(&o, What::Position(i));
            self.bench_item(What::Position(i), parent, &o, k, None);
        }
    }

    // ------------------------------------------------------------------------------------------------------------------------------ the lines standing (PLAN 79.96 (A))

    /// The goal of the end that the floor of a stretch for the end is read against at a position of ours (the roots' own maker at that position, or the picture's goal where the caller gave none); None where there is none or the stretch is not for the end.
    fn floor_goal(&mut self, sm: &G::State, picture: &Option<Goal>) -> Option<Goal> {
        if !self.st.as_ref().is_some_and(|s| s.win) { return None; }
        match self.end_at { Some(f) => f(&mut self.mem, sm), None => picture.clone() }
    }

    /// Whether a position after a reply is one the stretch would read at all (the tests `read_pos` makes: the game's count of moves before a draw; a gain on offer there; for the end, the goal of the end there, `end_goal`, read once by the caller with `floor_goal`).
    fn reply_alive(&mut self, sm: &G::State, end_goal: &Option<Goal>) -> bool {
        if let Some(left) = self.g.moves_before_draw(sm) { if (left + 1) / 2 < 1 { return false; } }
        let (win, gain) = { let s = self.st.as_ref().expect("a stretch"); (s.win, s.gain) };
        if win && self.end_at.is_some() { return end_goal.is_some(); }
        if gain { if let Some(ga) = &self.gain_at { return !ga(sm).is_empty(); } }
        true
    }

    /// THE FLOOR TEST of the stretch for one step `m` of ours at `sm` (the position with us to move), the same test `expand_pos` makes at the last own move: the rules refuse it (`ends_without_our_win`: no), the rules end the game with our win (yes), a taking that keeps its gain of at least the stake and a net gain above nought (gain), the end had with no answer (`replies::end_had`, end). Returns Some(gain) where it holds (gain: the net gain of the line, None where there is none to say).
    fn floor_of(&self, sm: &G::State, m: &G::Move, end_goal: Option<&Goal>, net: i64) -> Option<Option<i64>> {
        let side = self.side;
        let s1 = self.g.apply(sm, m);
        if ends_without_our_win(self.g, &s1, side).is_some() { return None; }
        if self.g.outcome(&s1).is_some() { return Some(None); }
        let (win, gain) = { let s = self.st.as_ref().expect("a stretch"); (s.win, s.gain) };
        if gain {
            return match super::replies::gain_taken(self.g, self.judge, sm, m, &s1, side) { Some(w) if w >= self.lim.gain_least && net + w > 0 => Some(Some(net + w)), _ => None };
        }
        if win { return if end_goal.is_some_and(|eg| super::replies::end_had(self.g, self.board, self.judge, &s1, eg)) { Some(None) } else { None }; }
        None
    }

    /// THE LINES STANDING after our step (`s1`, the other side to move): read with the other side given NO move (`Game::pass`: where the game gives none there are no lines), our steps there that reach the floor, best first (a gain: the greater first; the end of the game for us, before any gain). `net` is the net gain of the line up to and with the step that led here.
    fn lines_standing(&mut self, s1: &G::State, net: i64, picture: &Option<Goal>) -> Vec<StandingLine> {
        let Some(sm1) = self.g.pass(s1) else { return vec![] };
        let eg = self.floor_goal(&sm1, picture);
        let mut out: Vec<StandingLine> = vec![];
        for m in self.g.moves(&sm1) {
            if let Some(g) = self.floor_of(&sm1, &m, eg.as_ref(), net) {
                let (f, t) = self.g.move_ends(&sm1, &m);
                out.push(StandingLine { from: f, to: t, name: self.g.move_name(&sm1, &m), gain: g });
            }
        }
        out.sort_by(|a, b| b.gain.unwrap_or(i64::MAX).cmp(&a.gain.unwrap_or(i64::MAX)));
        out
    }

    /// Whether a line standing holds in the position `sm2` after a reply: the step is still a step of the rules there and the SAME floor test holds there. Returns Some(gain of the line there) where it holds.
    fn line_holds(&mut self, sm2: &G::State, line: &StandingLine, end_goal: Option<&Goal>, net: i64) -> Option<Option<i64>> {
        let m = self.g.find_step(sm2, line.from, line.to)?;
        self.floor_of(sm2, &m, end_goal, net)
    }

    /// The verdict goes UP: a position that is nearer or dead settles the step above it (a step is nearer when every reply's position is; dead when one is), and that step settles its position (nearer when some step is, dead when all are), as far as it goes. At the root of a picture it settles the picture.
    fn settle_up(&mut self, mut pi: usize) {
        loop {
            let (status, parent, pic, limit) = { let p = &self.st.as_ref().expect("a stretch").pos[pi]; (p.status, p.parent, p.pic, p.limit) };
            if status == PS::Pending { return; }
            let Some((pp, mi)) = parent else { self.settle_picture(pic, pi, status); return };
            {
                let st = self.st.as_mut().expect("a stretch");
                let mv = &mut st.pos[pp].moves[mi];
                if mv.status != PS::Pending { return; }
                let counted_break = status == PS::Dead && mv.counted;
                if status == PS::Dead { mv.status = PS::Dead; mv.limit = limit; } else { mv.pending -= 1; if mv.pending == 0 { mv.status = PS::Nearer; } }
                if mv.status == PS::Pending { return; }
                if counted_break { st.stats.defences_broke += 1; let _b = cs_base::meter::span(&crate::meter_points::DEFENCE_BROKE); }
                if st.pos[pp].status != PS::Pending { return; }
                let ms = st.pos[pp].moves[mi].status;
                if ms == PS::Nearer { st.pos[pp].status = PS::Nearer; }
                else if st.pos[pp].moves.iter().all(|m| m.status == PS::Dead) && st.pos[pp].expanded { st.pos[pp].status = PS::Dead; st.pos[pp].limit = st.pos[pp].moves.iter().any(|m| m.limit); }
                else { return; }
            }
            pi = pp;
        }
    }

    /// The root position of a picture is settled: its stretch is found (the first nearer step, the own moves of the strategy), or it is dead.
    fn settle_picture(&mut self, pic: usize, root_pos: usize, status: PS) {
        if status == PS::Nearer {
            let mi = self.st.as_ref().expect("a stretch").pos[root_pos].moves.iter().position(|m| m.status == PS::Nearer).expect("a nearer step settles the root");
            let own = self.worst_and_own(root_pos, mi).1;
            let st = self.st.as_mut().expect("a stretch");
            st.pics[pic].state = PicState::Found;
            // the first picture to settle is the stretch for now; where the reading ends `choose_stretch` takes the best of all (PLAN 79.100 (1))
            if st.found.is_none() { st.found = Some((pic, mi, own)); }
        } else if let Some(st) = self.st.as_mut() { st.pics[pic].state = PicState::Dead; st.pics[pic].limit = st.pos[root_pos].limit; }
    }

    /// PLAN 79.100 (1), THE ORDER OF TWO SETTLED STRETCHES, the ONE place two of them are compared (SYSTEM_SPEC 11 "Progress is a rank on the goal"; ledger rows 103, 104): the LOWER WORST VALUE of the measure after it (the measure's own order, as `Value` compares), then the FEWER OWN MOVES, then the EARLIER FIRST STEP in the order of the rules' moves at the position (arbitrary, said plainly: it only makes the choice independent of the order of the reading). Nothing else: no weight, no kind of unit, no number. Returns (worst value, own moves, the step's place in the rules' order).
    fn order_key(&self, pi: usize, mi: usize) -> (Value, u32, usize) {
        let (mut worst, own) = self.worst_and_own(pi, mi);
        // PLAN 79.103: for a stretch for a gain whose settled first steps are kept the worst value is the NEGATED NET (so the lower is the greater net); the order of two settled steps is still this one
        if self.keeps_settled() { worst = Value::At(vec![-self.gain_of(pi, mi).min(i64::MAX - 1)]); }
        let st = self.st.as_ref().expect("a stretch");
        let (p, mv) = (&st.pos[pi], &st.pos[pi].moves[mi]);
        let rules = self.g.moves(&p.state).iter().position(|m| self.g.move_ends(&p.state, m) == (mv.from, mv.to)).unwrap_or(usize::MAX);
        (worst, own, rules)
    }

    /// The step of settled position `pi` the strategy takes: where the stretch is forced the first that is nearer (a settled one is a proof), else the best of the nearer steps by `order_key`.
    fn best_step(&self, pi: usize) -> Option<usize> {
        let st = self.st.as_ref().expect("a stretch");
        let mut nearer = st.pos[pi].moves.iter().enumerate().filter(|(_, m)| m.status == PS::Nearer).map(|(i, _)| i);
        // PLAN 79.103: where the settled steps are kept the step taken is the one of the greatest net (the greatest over our steps), the first among equals
        if st.forced() { if self.keeps_settled() { nearer.max_by_key(|&i| (self.gain_of(pi, i), std::cmp::Reverse(i))) } else { nearer.next() } } else { nearer.min_by_key(|&i| self.order_key(pi, i)) }
    }

    /// The worst value the strategy that starts with step `mi` of position `pi` can end at, and the own moves of it (this one and the most any reply needs after it), the inner steps being those `best_step` takes.
    fn worst_and_own(&self, pi: usize, mi: usize) -> (Value, u32) {
        let st = self.st.as_ref().expect("a stretch");
        let mv = &st.pos[pi].moves[mi];
        let mut worst = Value::Floor;
        let mut most = 0u32;
        for r in &mv.replies {
            if r.answered_by.is_some() { most = most.max(1); continue; }
            let Some(c) = r.child else { continue };
            let p = &st.pos[c];
            if p.by_value { if p.value > worst { worst = p.value.clone(); } continue; }
            match self.best_step(c) {
                Some(k) => { let (w, o) = self.worst_and_own(c, k); if w > worst { worst = w; } most = most.max(o); }
                None => worst = Value::Unknown,
            }
        }
        (worst, 1 + most)
    }

    /// PLAN 79.100 FOLLOW-UP, THE ONE TRUE BOUND OF THE READING THAT GOES ON BELOW WHAT HAS SETTLED, from the rules of the game and not from the measure: the own moves N of the fewest-moved settled stretch of which EVERY line ends the game for the asker by the rules' own outcome (`rules_end_of`); None while none does, and for a stretch that is forced (it stops at the first settled one). No bound is made for a stretch that does not end the game.
    fn rules_end_bound(&self) -> Option<u32> {
        let st = self.st.as_ref()?;
        if st.forced() || st.found.is_none() { return None; }
        st.pics.iter().filter_map(|p| p.root_pos).filter(|&rp| st.pos[rp].status == PS::Nearer)
            .flat_map(|rp| (0..st.pos[rp].moves.len()).filter(move |&m| st.pos[rp].moves[m].status == PS::Nearer).map(move |m| (rp, m)))
            .filter_map(|(rp, m)| self.rules_end_of(rp, m)).min()
    }

    /// The own moves of the strategy that starts with step `mi` of position `pi` where every line of it (the inner steps being those `best_step` takes) ends by the rules with our win: our step ends the game, or every reply ends it with our win, or leads to a position whose strategy does; None where some line ends by a value of the measure or by the maker's floor.
    fn rules_end_of(&self, pi: usize, mi: usize) -> Option<u32> {
        let st = self.st.as_ref().expect("a stretch");
        let mv = &st.pos[pi].moves[mi];
        if mv.win { return Some(1); }
        let mut most = 0u32;
        for r in &mv.replies {
            if r.answered_by.is_some() { return None; }
            let Some(c) = r.child else { if r.ended == Some(true) { continue; } else { return None; } };
            let p = &st.pos[c];
            if p.by_value { return None; }
            let k = self.best_step(c)?;
            most = most.max(self.rules_end_of(c, k)?);
        }
        Some(1 + most)
    }

    /// PLAN 79.100 (1): where the reading ends, the stretch of a stretch that is not forced is the BEST of all the pictures settled and, below each, of the steps settled (`order_key`; pictures equal in it by their place in the ask). Sets `found`. A forced stretch keeps the first (a settled one is a proof); none settled: nothing.
    pub(super) fn choose_stretch(&mut self) {
        let Some(st) = self.st.as_ref() else { return };
        if (st.forced() && !self.keeps_settled()) || st.found.is_none() { return; }
        let mut best: Option<((Value, u32, usize), usize, usize)> = None;
        for (pic, p) in st.pics.iter().enumerate() {
            let Some(rp) = p.root_pos else { continue };
            if st.pos[rp].status != PS::Nearer { continue; }
            let Some(mi) = self.best_step(rp) else { continue };
            let key = self.order_key(rp, mi);
            if best.as_ref().is_none_or(|b| key < b.0) { best = Some((key, pic, mi)); }
        }
        let Some((key, pic, mi)) = best else { return };
        let mut compared: Vec<(super::drop::Compared, usize)> = vec![];
        for (pc, p) in st.pics.iter().enumerate() {
            let Some(rp) = p.root_pos else { continue };
            for (m, mv) in st.pos[rp].moves.iter().enumerate() {
                if mv.status != PS::Nearer { continue; }
                let k = self.order_key(rp, m);
                compared.push((super::drop::Compared { first: (mv.from, mv.to), name: mv.name.clone(), picture: st.names[p.ask].clone(), own_moves: k.1, worst: k.0, rules: k.2, chosen: (pc, m) == (pic, mi) }, pc));
            }
        }
        compared.sort_by(|a, b| (&a.0.worst, a.0.own_moves, a.0.rules, a.1).cmp(&(&b.0.worst, b.0.own_moves, b.0.rules, b.1)));
        let compared: Vec<super::drop::Compared> = compared.into_iter().map(|c| c.0).collect();
        if let Some(st) = self.st.as_mut() { st.found = Some((pic, mi, key.1)); st.compared = compared; }
    }

    // ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.103: the stretch for a gain read on after a first step settles, and the cut

    /// Whether this is a stretch for a gain read with its settled first steps kept (`Limits::settled_kept`, set by the searcher by bounds).
    pub(super) fn keeps_settled(&self) -> bool { self.lim.settled_kept && self.st.as_ref().is_some_and(|s| s.gain) }

    /// Whether a FORCED stretch has done reading: it has settled and (a settled one is a proof) it stops there; where the settled first steps are kept it stops only when a net met the greatest the rules allow (`StretchRun::ceiling`), else when no open item is left or the budget or the clock ends it.
    pub(super) fn forced_done(&self) -> bool {
        let Some(s) = self.st.as_ref() else { return false };
        if !s.forced() || s.found.is_none() { return false; }
        if self.keeps_settled() { s.met } else { true }
    }

    /// The root steps (position, move) of every picture, whatever became of them.
    fn root_steps(&self) -> Vec<(usize, usize)> {
        let st = self.st.as_ref().expect("a stretch");
        st.pics.iter().filter_map(|p| p.root_pos).flat_map(|rp| (0..st.pos[rp].moves.len()).map(move |m| (rp, m))).collect()
    }

    /// The most a first step could still net, from what is read (alpha-beta's upper bound): a settled or floor step its net, a dead one nothing, a step with a reply not yet read no bound (`i64::MAX`), else the least over its replies of the most their positions could net.
    fn net_ub_move(&self, pi: usize, mi: usize) -> i64 {
        let st = self.st.as_ref().expect("a stretch");
        let mv = &st.pos[pi].moves[mi];
        if mv.status == PS::Dead { return i64::MIN; }
        if let Some(g) = mv.gain { return g; }
        mv.replies.iter().map(|r| if let Some(l) = &r.answered_by { l.gain.unwrap_or(i64::MAX) } else { match r.child { None => i64::MAX, Some(c) => self.net_ub_pos(c) } }).min().unwrap_or(i64::MAX)
    }

    /// The most a position of ours could net: the greatest over its steps of their upper bound; none read yet, no bound.
    fn net_ub_pos(&self, pi: usize) -> i64 {
        let st = self.st.as_ref().expect("a stretch");
        let p = &st.pos[pi];
        if p.status == PS::Dead { return i64::MIN; }
        if !p.expanded { return i64::MAX; }
        (0..p.moves.len()).map(|m| self.net_ub_move(pi, m)).max().unwrap_or(i64::MIN)
    }

    /// THE CUT, called after every opening of a stretch for a gain whose settled first steps are kept (SYSTEM_SPEC 11 "A searcher answers in bounds ...", correction (iii); plan 79.103 addition (3)): the best net proven so far at the root is kept; a first step is closed as soon as what is read of its replies leaves it a net no greater than that best; the reading of the stretch ends when the best meets the greatest net the rules allow. This is alpha-beta's cut at the root and the first reply; no number is in it.
    fn after_opening(&mut self) {
        if !self.keeps_settled() { return; }
        let steps = self.root_steps();
        let mut best: Option<i64> = None;
        for &(rp, mi) in &steps { if self.st.as_ref().expect("a stretch").pos[rp].moves[mi].status == PS::Nearer { let g = self.gain_of(rp, mi); best = Some(best.map_or(g, |b: i64| b.max(g))); } }
        let Some(best) = best else { return };
        let mut closing: Vec<(usize, usize, i64)> = vec![];
        for &(rp, mi) in &steps {
            let mv = &self.st.as_ref().expect("a stretch").pos[rp].moves[mi];
            if mv.status != PS::Pending || mv.cut.is_some() { continue; }
            let ub = self.net_ub_move(rp, mi);
            if ub <= best { closing.push((rp, mi, ub)); }
        }
        let st = self.st.as_mut().expect("a stretch");
        st.best = Some(best);
        if best >= st.ceiling { st.met = true; }
        for (rp, mi, ub) in closing { st.pos[rp].moves[mi].cut = Some(ub); }
    }

    // ------------------------------------------------------------------------------------------------------------------------------ what came of it

    /// PLAN 79.101: what the reading says of each item of the stretch at the end of it (a picture: its state; a position: nearer is proven, dead by a natural end refuted, the rest unread) and the marks of the answers it can give: the strategy of the stretch settled (`under_proven`: from the root that was proven, at a step of ours the step that was taken, at a reply of the other side every reply), and the roots of the pictures a holding step is taken among. Read by no decision.
    pub(super) fn bench_stretch(&self, rec: &mut Recorder) {
        let Some(st) = self.st.as_ref() else { return };
        for (i, p) in st.pics.iter().enumerate() {
            rec.end_outlook((0, i), match p.state { PicState::Found => "proven", PicState::Dead if !p.limit => "refuted", _ => "unread" });
            if p.root_pos.is_some() { rec.mark((0, i), BenchAnswer::Hold); }
        }
        for (i, p) in st.pos.iter().enumerate() {
            if p.parent.is_some() && !p.gone { rec.end_outlook((1, i), match p.status { PS::Nearer => "proven", PS::Dead if !p.limit => "refuted", _ => "unread" }); }
        }
        for (i, on) in self.under_proven().iter().enumerate() { if *on { rec.mark((1, i), BenchAnswer::Proof); } }
    }


    /// PLAN 79.83 STEP 1: the stretch read out (see `StretchTrace`). None where no stretch was asked.
    pub(super) fn trace(&self) -> Option<StretchTrace> {
        let st = self.st.as_ref()?;
        let pictures = st.pics.iter().map(|p| PicTrace { name: st.names[p.ask].clone(), state: match p.state { PicState::Waiting => "waiting", PicState::Open => "open", PicState::Dead => "dead", PicState::Found => "found" }, root: p.root_pos.map(|r| self.pos_trace(r)) }).collect();
        Some(StretchTrace { used: st.used, budget: st.budget, depth: st.depth, win: st.win, pictures })
    }

    fn pos_trace(&self, pi: usize) -> PosTrace {
        let st = self.st.as_ref().expect("a stretch");
        let p = &st.pos[pi];
        PosTrace { proof: self.proof_verdicts.as_ref().and_then(|v| v.get(&PNode::Pos(pi)).copied()).unwrap_or(""), says: p.goal.as_ref().map(|g| formula_terms(&g.says)).unwrap_or_default(), limit: p.limit, weight: p.weight, divided: self.divided_by(pi), own: p.own, value: p.value.words(), status: format!("{:?}", p.status), expanded: p.expanded, moves: p.moves.iter().enumerate().map(|(mi, m)| MoveTrace { proof: self.proof_verdicts.as_ref().and_then(|v| v.get(&PNode::Step(pi, mi)).copied()).unwrap_or(""), limit: m.limit, toward: p.toward.contains(&(m.from, m.to)), from: m.from, to: m.to, name: m.name.clone(), keep: m.keep, refused: m.refused, win: m.win, status: format!("{:?}", m.status), replies: m.replies.iter().map(|r| ReplyTrace { name: r.name.clone(), ended: r.ended, child: r.child.map(|c| Box::new(self.pos_trace(c))), answered: r.answered_by.as_ref().map(|l| l.name.clone()) }).collect() }).collect() }
    }

    /// What became of the picture's goal, or of the root whose pictures were asked (None: not a goal of the stretch).
    pub(super) fn stretch_became(&self, i: usize) -> Option<Became> {
        let st = self.st.as_ref()?;
        if i == st.root { return st.found.map(|f| Became::Had { own_moves: f.2 }); }
        let p = st.pics.iter().find(|p| p.gn == i)?;
        Some(match p.state { PicState::Found => Became::Had { own_moves: st.found.map(|f| f.2).unwrap_or(0) }, PicState::Dead if !p.limit => Became::NotHad, PicState::Dead => Became::Left, PicState::Open | PicState::Waiting => Became::Left })
    }

    /// The numbers its maker read at the root, for the goal of a picture.
    pub(super) fn picture_numbers(&self, i: usize) -> Option<Numbers> {
        let st = self.st.as_ref()?;
        st.pics.iter().find(|p| p.gn == i).map(|p| st.numbers[p.ask].clone())
    }

    /// The strategy as a tree of names and values (read back from the settled positions), each reply classed by the mirror.
    fn strat_of(&self, pi: usize, mi: usize, show: Option<&dyn Fn(&G::State) -> String>) -> Strat {
        let st = self.st.as_ref().expect("a stretch");
        let pos = &st.pos[pi];
        let mv = &pos.moves[mi];
        let after = match (&mv.s1, show) { (Some(s), Some(f)) => f(s), _ => String::new() };
        let classes: HashMap<String, (Class, Vec<String>)> = match (&mv.s1, &pos.goal) {
            (Some(s1), Some(goal)) if !mv.win => {
                let (rs, _) = replies(self.g, self.board, s1, goal, &[], st.target_kind, self.judge);
                rs.into_iter().map(|r| (r.name.clone(), (r.class, r.labels.iter().map(|(l, w)| format!("kind {}: {} [{}]", l.kind(), l.word(), w)).collect()))).collect()
            }
            _ => HashMap::new(),
        };
        let mut reps: Vec<StratReply> = vec![];
        for r in &mv.replies {
            let (class, labels) = classes.get(&r.name).map(|(c, l)| (Some(*c), l.clone())).unwrap_or((None, vec![]));
            let value = r.child.map(|c| st.pos[c].value.clone()).unwrap_or(Value::Floor);
            let ended = r.ended.map(|w| if w { "the rules declare our win".to_string() } else { "the rules end it without our win".to_string() });
            let next = r.child.and_then(|c| { let p = &st.pos[c]; if p.by_value { None } else { self.best_step(c).map(|k| Box::new(self.strat_of(c, k, show))) } });
            let position = match (r.child, show) { (Some(c), Some(f)) => f(&st.pos[c].state), _ => String::new() };
            let next = next.or_else(|| r.answered_by.as_ref().map(|l| Box::new(Strat { step: (l.from, l.to), name: l.name.clone(), keep: false, win: true, after: String::new(), replies: vec![], node: pi, mv: mi })));
            reps.push(StratReply { name: r.name.clone(), value, class, labels, ended, position, child: r.child, next, answered: r.answered_by.as_ref().map(|l| format!("{}{}", l.name, l.gain.map(|g| format!(" (gain {g})")).unwrap_or_default())), weight: weight_below(pos.weight, mv.replies.len()), divided: { let mut d = self.divided_by(pi); d.push(mv.replies.len()); d } });
        }
        Strat { step: (mv.from, mv.to), name: mv.name.clone(), keep: mv.keep, win: mv.win, after, replies: reps, node: pi, mv: mi }
    }

    /// PLAN 79.99 (the print): the counts of legal replies a position's weight was divided by, along the line from the root (read back from the steps' replies); words for the print only.
    fn divided_by(&self, pi: usize) -> Vec<usize> {
        let st = self.st.as_ref().expect("a stretch");
        let mut out = vec![];
        let mut at = pi;
        while let Some((pp, mi)) = st.pos[at].parent { out.push(st.pos[pp].moves[mi].replies.len()); at = pp; }
        out.reverse();
        out
    }

    /// PLAN 79.86: the LEAST gain over the replies of the strategy that starts with step `mi` of position `pi` (the gain of the line at its floors: what our steps took less what the replies took from us); where the rules end the game for us it is as great as can be said.
    fn gain_of(&self, pi: usize, mi: usize) -> i64 {
        let st = self.st.as_ref().expect("a stretch");
        let mv = &st.pos[pi].moves[mi];
        if let Some(g) = mv.gain { return g; }
        mv.replies.iter().map(|r| if let Some(l) = &r.answered_by { return l.gain.unwrap_or(i64::MAX); } else { match r.child { None => i64::MAX, Some(c) => self.best_step(c).map(|k| self.gain_of(c, k)).unwrap_or(i64::MAX) } }).min().unwrap_or(i64::MAX)
    }

    /// The rows of the means and defects the arena's goals read, free of place (every place a placeholder): the material for saying where a technique applies without naming units. No matcher is built on it.
    fn shapes_of(&self) -> Vec<String> {
        let places: BTreeSet<String> = self.g.place_names().iter().cloned().collect();
        let mut out: BTreeSet<String> = BTreeSet::new();
        for id in self.mn.iter().filter_map(|m| m.eid).chain(self.dn.iter().filter_map(|d| d.eid)) {
            let Some(e) = self.mem.get(id) else { continue };
            for l in &e.statement.pattern {
                if l.relation == "with" || l.is_differ() { continue; }
                let args: Vec<String> = l.args.iter().map(|a| match a { cs_base::logic::Arg::Const(c) if places.contains(c.text()) => "_".to_string(), cs_base::logic::Arg::Const(c) => c.to_string(), cs_base::logic::Arg::Var(_) => "?".to_string() }).collect();
                out.insert(format!("{}|{}{}({})", e.kind, if l.neg { "not " } else { "" }, l.relation, args.join(",")));
            }
        }
        out.into_iter().collect()
    }

    /// The positions that lie in the strategy of a settled stretch (reached from the settled step by the replies and, at each position, the step that is nearer): "under a proven goal". The one place it is made (the rows of progress and the rows of the weight read it).
    fn under_proven(&self) -> Vec<bool> {
        let Some(st) = self.st.as_ref() else { return vec![] };
        let mut proven = vec![false; st.pos.len()];
        if let Some((pic, mi, _)) = st.found {
            if let Some(rp) = st.pics[pic].root_pos {
                proven[rp] = true;
                let mut stack = vec![(rp, mi)];
                while let Some((pi, mi)) = stack.pop() {
                    for r in &st.pos[pi].moves[mi].replies {
                        let Some(c) = r.child else { continue };
                        proven[c] = true;
                        let p = &st.pos[c];
                        if !p.by_value { if let Some(k) = self.best_step(c) { stack.push((c, k)); } }
                    }
                }
            }
        }
        proven
    }

    /// PLAN 79.99, THE ROWS OF CALIBRATION OF THE WEIGHT (gathered, read by no decision, on with the switch off too): over the positions of the stretch that the maker read, by halvings of their weight (`weight_row`), how many were read and how many of them lie under the settled strategy of a proven goal. Returns (read, proven) by row.
    pub(super) fn weight_rows(&self) -> ([u64; crate::limits::WEIGHT_ROWS], [u64; crate::limits::WEIGHT_ROWS]) {
        let (mut read, mut proven) = ([0u64; crate::limits::WEIGHT_ROWS], [0u64; crate::limits::WEIGHT_ROWS]);
        let Some(st) = self.st.as_ref() else { return (read, proven) };
        let under = self.under_proven();
        for (i, p) in st.pos.iter().enumerate() {
            if p.gone || !p.was_read { continue; }
            let r = weight_row(p.weight);
            read[r] += 1;
            if under[i] { proven[r] += 1; }
        }
        (read, proven)
    }

    /// PLAN 79.98, THE ROWS OF PROGRESS (gathered, read by no decision; see `DropStats::progress_fell`): for every position of the stretch that was read and has a parent that was read, the count of lacks (`Numbers::unmet`) at the parent (before our step) against the count at it (after the step and the reply); and whether the position lies in the strategy of a settled stretch (reached from the settled step by the replies and, at each position, the step that is nearer). Returns (fell, fell under a proven goal, not fell, not fell under a proven goal).
    pub(super) fn progress_rows(&self) -> [u64; 4] {
        let Some(st) = self.st.as_ref() else { return [0; 4] };
        let proven = self.under_proven();
        // the count of lacks at a position: the picture's unmet parts where the maker read it, else (a position of the last own move of a stretch for the end or a gain is read against the goal AT that position, not a picture) the unmet parts of that goal; None where the position was not read
        let lacks = |i: usize| -> Option<u32> {
            let p = &st.pos[i];
            if let Some(n) = p.numbers_cache.as_ref() { return Some(n.unmet); }
            let goal = p.goal.as_ref()?;
            if !p.read { return None; }
            let idx = index_of(self.g, self.board, &p.state, &goal.says);
            Some(parts_count(&goal.says, &idx).0)
        };
        let mut out = [0u64; 4];
        for (i, p) in st.pos.iter().enumerate() {
            let Some((pp, _)) = p.parent else { continue };
            if p.gone { continue; }
            let (Some(a), Some(b)) = (lacks(pp), lacks(i)) else { continue };
            let k = if b < a { 0 } else { 2 };
            out[k] += 1;
            if proven[i] { out[k + 1] += 1; }
        }
        out
    }

    /// PLAN 79.81, THE HOLD (the KEEP of the design): where no stretch was settled, a step at the root of a picture that HOLDS the value now. The steps are the ones the stretch read (its candidates: the tree's means toward the picture and the moves that keep), each already refused for a unit lost, the game ended without our win (`ends_without_our_win`, asked there for a hold as for a stretch) and a position come round (`round_of` of the memory); of the rest, those after which EVERY reply's position has the measure's first number not above the root's. The best has the lowest worst value after the replies (the measure's tuple), then the fewest steps the other side's unit of the target kind can still make, then the steps' order. The carried target is not touched.
    pub(super) fn find_hold(&self) -> Option<super::Hold> {
        let st = self.st.as_ref()?;
        if st.found.is_some() { return None; }
        let mut best: Option<((Value, usize, Place, Place), usize, usize, Value)> = None;
        for (pic, p) in st.pics.iter().enumerate() {
            let Some(rp) = p.root_pos else { continue };
            let root = &st.pos[rp];
            let Value::At(now) = &root.value else { continue };
            for mv in &root.moves {
                if mv.refused.is_some() || mv.win || mv.replies.is_empty() { continue; }
                let mut worst = Value::Floor;
                let mut holds = true;
                for r in &mv.replies {
                    let v = match r.child { None => Value::Floor, Some(c) => st.pos[c].value.clone() };
                    let ok = match &v { Value::Floor => true, Value::At(x) => x.first() <= now.first(), Value::Unknown => false };
                    if !ok { holds = false; break; }
                    if v > worst { worst = v; }
                }
                if !holds { continue; }
                let leader_steps = match &mv.s1 { Some(s1) => self.g.moves(s1).iter().filter(|m| { let (f, _) = self.g.move_ends(s1, m); st.target_kind.is_none_or(|k| self.g.kind_at(s1, f) == Some(k)) }).count(), None => usize::MAX };
                let key = (worst.clone(), leader_steps, mv.from, mv.to);
                if best.as_ref().is_none_or(|b| key < b.0) { best = Some((key, pic, 0, worst)); }
            }
        }
        let ((worst, leader_steps, from, to), pic, _, _) = best?;
        let p = &st.pics[pic];
        let root = &st.pos[p.root_pos?];
        let name = root.moves.iter().find(|m| m.from == from && m.to == to).map(|m| m.name.clone()).unwrap_or_default();
        Some(super::Hold { first: (from, to), name, picture: st.names[pic].clone(), cause: format!("against every reply the measure {} stays at most {} (worst {}); the other side's {} can still make {} steps", st.measure.term(), root.value.words(), worst.words(), "unit of the target kind", leader_steps), worst, now: root.value.clone() })
    }

    /// PLAN 79.103: EVERY first step of the stretch that settled, best first by `order_key` (for a stretch for a gain read with its settled steps kept: the greater net, then the fewer own moves, then the rules' order), each with its net, own moves and strategy: what the searcher by bounds turns into ways with bounds.
    fn settled_firsts(&self) -> Vec<SettledFirst> {
        let st = self.st.as_ref().expect("a stretch");
        let mut all: Vec<((Value, u32, usize), usize, usize, usize)> = vec![];
        for (pc, p) in st.pics.iter().enumerate() {
            let Some(rp) = p.root_pos else { continue };
            for (mi, mv) in st.pos[rp].moves.iter().enumerate() { if mv.status == PS::Nearer { all.push((self.order_key(rp, mi), pc, rp, mi)); } }
        }
        all.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
        all.into_iter().map(|(key, pc, rp, mi)| {
            let mv = &st.pos[rp].moves[mi];
            let g = self.gain_of(rp, mi);
            SettledFirst { first: (mv.from, mv.to), name: mv.name.clone(), net: if g == i64::MAX { None } else { Some(g) }, own_moves: key.1, strat: self.strat_of(rp, mi, None), picture: st.names[st.pics[pc].ask].clone() }
        }).collect()
    }

    /// PLAN 79.102 (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106), THE FIRST STEPS THE STRETCH MET, listed (a measure: it reads what the run already holds, no position is read for it): at the root of each picture, every first step with what became of it (settled, refused by a test with its reason, dead by a reply, not read), the reply that broke it or the limit that ran out, the worst line it leaves (the net gain where the stretch is for a gain), its own moves and the positions opened below it. A settled step gives its strategy too (the searcher may ask the worth of the end of its worst line). Where a forced stretch settled more than one step, the one returned is the first (`settle_picture`, `best_step`) and the others say so.
    fn tried_of(&self) -> Vec<(super::record::Tried, Option<Strat>)> {
        use super::record::{step_name, Fate, Tried};
        let st = self.st.as_ref().expect("a stretch");
        let places = self.g.place_names();
        let mut out = vec![];
        for (pc, p) in st.pics.iter().enumerate() {
            let Some(rp) = p.root_pos else { continue };
            for (mi, mv) in st.pos[rp].moves.iter().enumerate() {
                let returned = st.found.is_some_and(|f| (f.0, f.1) == (pc, mi));
                let mut t = Tried { first_step: step_name(&places, (mv.from, mv.to)), toward: st.names[p.ask].clone(), returned, positions_opened: self.opened_below(rp, mi), ..Default::default() };
                let mut strat = None;
                if let Some(r) = mv.refused {
                    t.became = Fate::Refused;
                    t.why = r.to_string();
                    t.worst = "not read: refused before its replies".into();
                } else {
                    match mv.status {
                        PS::Nearer => {
                            t.became = Fate::Settled;
                            let (w, own) = self.worst_and_own(rp, mi);
                            t.own_moves = Some(own);
                            if st.gain {
                                let g = self.gain_of(rp, mi);
                                if g == i64::MAX { t.worst = "the rules end the game with our win".into(); } else { t.net = Some(g); t.worst = format!("net gain {g} in the given worth"); }
                            } else { t.worst = format!("worst value {}", w.words()); }
                            t.why = match (returned, st.forced()) {
                                (true, true) if self.keeps_settled() => "returned: the settled first step of the greatest net (the stretch for a gain keeps every first step that settles and compares their nets)".into(),
                                (false, true) if self.keeps_settled() => "not returned as the first: a settled first step of a greater net (or an equal net and fewer own moves) ranks before it; it is given too, with its bounds".into(),
                                (true, true) => "returned: the first step that settled (a forced stretch keeps the first, a settled one is a proof; the settled steps are not compared)".into(),
                                (true, false) => "returned: the best of the settled steps (lower worst value, then fewer own moves, then the rules' order)".into(),
                                (false, true) => "not returned: another step settled first (a forced stretch keeps the first that settles and does not compare the settled steps)".into(),
                                (false, false) => "not returned: another settled step ranked before it (lower worst value, then fewer own moves, then the rules' order)".into(),
                            };
                            strat = Some(self.strat_of(rp, mi, None));
                        }
                        PS::Dead => {
                            t.became = Fate::Dead;
                            t.worst = "broken by a reply".into();
                            let cause = mv.replies.iter().find_map(|r| match (r.child, r.ended) {
                                (Some(c), _) if st.pos[c].status == PS::Dead => Some(format!("the reply {} leaves no line forced (its position settled dead{})", r.name, if st.pos[c].limit { ": a limit of own moves ran out below it" } else { "" })),
                                (None, Some(false)) => Some(format!("the reply {} ends the game without our win", r.name)),
                                _ => None,
                            });
                            t.why = cause.unwrap_or_else(|| "no reply is listed for it".into());
                        }
                        PS::Pending if mv.cut.is_some() => {
                            t.became = Fate::Closed;
                            let ub = mv.cut.unwrap_or(i64::MAX);
                            t.worst = if ub == i64::MIN { "closed: no line is left".to_string() } else { format!("net at most {ub} in the given worth (not settled)") };
                            t.why = format!("closed by the cut: a reply read leaves it a net of at most {ub}, no greater than the best net proven so far ({}); {} of its {} replies were not settled", st.best.map(|b| b.to_string()).unwrap_or_else(|| "none".into()), mv.pending, mv.replies.len());
                        }
                        PS::Pending => {
                            t.became = Fate::NotRead;
                            t.worst = "not settled".into();
                            t.why = if st.forced() && st.found.is_some() { format!("the reading stopped when another step settled (a forced stretch stops at the first settled one: `Limits::whole_reading` off); {} of its {} replies were not settled", mv.pending, mv.replies.len()) } else { format!("the reading ended with {} of its {} replies not settled", mv.pending, mv.replies.len()) };
                        }
                    }
                }
                out.push((t, strat));
            }
        }
        out
    }

    /// The positions made below step `mi` of position `pi` (the replies' positions and all below them).
    fn opened_below(&self, pi: usize, mi: usize) -> u64 {
        let st = self.st.as_ref().expect("a stretch");
        st.pos[pi].moves[mi].replies.iter().filter_map(|r| r.child).map(|c| 1 + (0..st.pos[c].moves.len()).map(|k| self.opened_below(c, k)).sum::<u64>()).sum()
    }

    /// After the run: the verdict of the root's stretch. Found: the first step, the strategy, the target kept in the memory. Silent: the cause. None where no stretch was asked.
    pub(super) fn finish_stretch(&mut self, asking: Option<&Stretching<G::State>>, asks: &[PictureAsk<G::State>]) -> Option<Drop> {
        let st = self.st.as_ref()?;
        let show = asking.and_then(|a| a.show);
        let measure = st.measure.clone();
        let (target, carried, now, key, tech) = (st.target.clone(), st.carried, st.now.clone(), st.key.clone(), st.tech);
        let mut stats = st.stats.clone();
        stats.spent = (st.used >= st.budget || self.lim.read_until.is_some_and(|t| std::time::Instant::now() >= t)) && st.found.is_none() && self.stats.stretch_left > 0;
        // PLAN 79.94: nothing was settled and some line was left unread by a limit of own moves (or the budget): the answer is unread, never refuted
        stats.limit = st.found.is_none() && (stats.spent || st.pics.iter().any(|p| p.limit || matches!(p.state, PicState::Open | PicState::Waiting)));
        stats.read_to = st.depth;
        [stats.progress_fell, stats.progress_fell_proven, stats.progress_not_fell, stats.progress_not_fell_proven] = self.progress_rows();
        (stats.weight_read, stats.weight_proven) = self.weight_rows();
        if self.lim.record { stats.tried = self.tried_of(); stats.opened_keys = st.pos.iter().filter(|p| !p.gone && p.expanded && p.opened_in == st.turn).map(|p| whole_key(self.g, &p.state)).collect(); }
        let silent = |why: String| Some(Drop::Silent { why, stats: stats.clone() });
        let win = st.forced();
        let now_t = match (&now, win) { (Value::At(v), _) => Some(v.clone()), (_, true) => None, _ => return silent(format!("the measure {} cannot be read at the position ({})", measure.term(), now.words())) };
        let Some((pic, mi, own)) = st.found else {
            let why = if stats.spent { format!("the budget of {} positions was spent within {} own moves (measure {}), {} of {} pictures opened", st.budget, st.depth, measure.term(), st.opened, st.pics.len()) } else { format!("no stretch of at most {} own moves brings {} below the target {} against every reply ({} of {} pictures opened)", st.depth, measure.term(), target.words(), st.opened, st.pics.len()) };
            return silent(why);
        };
        let root_pos = st.pics[pic].root_pos.expect("a settled picture was opened");
        let strat = self.strat_of(root_pos, mi, show);
        let worst = self.worst_and_own(root_pos, mi).0;
        let (opened, name, compared) = (st.opened, st.names[pic].clone(), st.compared.clone());
        let gain = if st.gain { Some(self.gain_of(root_pos, mi)) } else { None };
        let settled: Vec<SettledFirst> = if self.keeps_settled() { self.settled_firsts() } else { vec![] };
        let (first, mname) = { let mv = &st.pos[root_pos].moves[mi]; ((mv.from, mv.to), mv.name.clone()) };
        let read = self.shapes_of();
        if let Some(now_t) = now_t.filter(|_| !win) { self.mem.set_target(&key, target.tuple().unwrap_or(now_t)); }
        let _ = asks;
        Some(Drop::Found(Box::new(Found { first, name: mname, own_moves: own, target, carried, now, worst, strat, measure, technique: tech, stats, read, last_read: None, last_position: String::new(), picture: name, pictures_opened: opened, gain, compared, settled })))
    }
}

/// PLAN 79.109 PART (C): A NODE OF THE PROOF-NUMBER PROBLEM over the stretch's tree: `Pics` the root of all the pictures (the asker chooses a picture), `Pic(p)` a picture's root (the asker chooses a first step), `Pos(i)` a position of ours (`Pos` of the stretch: the asker chooses a step), `Step(i, m)` the step `m` of position `i` (the defender chooses a reply). The arena owns the tree; a node is an index into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PNode { Pics, Pic(usize), Pos(usize), Step(usize, usize) }

/// PLAN 79.109 PART (C): THE STRETCH FOR THE END AS THE PROBLEM OF `proof_number::solve`. It owns nothing: it reads and drives the arena. The steps, the replies and the test of the goal at a position are made by `expand_pos` (and `read_pos`) as they always are; opening a position is `Arena::open_item`; the resource is `Arena::stretch_spent`. WHAT IT ADDS is the reading of the tree as an AND/OR problem: which node is whose, what a node is by itself (a step the rules refuse, a floor reached, a position the maker cannot read), and the children of a node.
struct StretchProblem<'x, 'a, 'b, G: Game + Placed, J: Judge> { arena: &'x mut Arena<'a, G, J>, asks: &'x [PictureAsk<'b, G::State>], asked: u64, root_key: u64 }

impl<'x, 'a, 'b, G: Game + Placed, J: Judge> StretchProblem<'x, 'a, 'b, G, J> {
    /// Why a position of ours that nothing can come of is disproven: BY THE COUNT where the arena says so (`limit`) or where it stands at the last own move (a position there is read in the floor form, which a deeper count does not read it in: 79.107 (ii), `Arena::deepen`'s frontier), else by the rules.
    fn pos_disproof(&self, pi: usize) -> super::proof_number::Disproof { let st = self.arena.st.as_ref().expect("a stretch"); if st.pos[pi].limit || st.pos[pi].own + 1 >= st.depth { super::proof_number::Disproof::Limit } else { super::proof_number::Disproof::Rules } }
    /// The steps of position `pi` as nodes.
    fn steps_of(&self, pi: usize) -> super::proof_number::Expansion<PNode> {
        use super::proof_number::{Expansion, Status};
        let n = self.arena.st.as_ref().expect("a stretch").pos[pi].moves.len();
        if n == 0 { Expansion::Decided(Status::Disproven(self.pos_disproof(pi))) } else { Expansion::Children((0..n).map(|m| PNode::Step(pi, m)).collect()) }
    }
}

impl<'x, 'a, 'b, G: Game + Placed, J: Judge> super::proof_number::Problem for StretchProblem<'x, 'a, 'b, G, J> {
    type Node = PNode;
    type Key = super::proof_table::TableKey;
    fn key(&self, n: &PNode) -> Self::Key {
        use super::proof_table::table_key;
        let st = self.arena.st.as_ref().expect("a stretch");
        match *n {
            PNode::Pics => table_key(self.root_key, self.asked, 1),
            PNode::Pic(p) => table_key(self.root_key, self.asked, 2 + p as u32),
            PNode::Pos(i) => table_key(whole_key(self.arena.g, &st.pos[i].state), self.asked, 0),
            PNode::Step(i, m) => table_key(whole_key(self.arena.g, st.pos[i].moves[m].s1.as_ref().expect("a step has its position after it")), self.asked, 0),
        }
    }
    fn mover(&self, n: &PNode) -> super::proof_number::Mover { if matches!(n, PNode::Step(..)) { super::proof_number::Mover::Defender } else { super::proof_number::Mover::Asker } }
    /// The own moves left to read this node with: the stretch's count less the own moves made on the way to it.
    fn reach(&self, n: &PNode) -> u32 {
        let st = self.arena.st.as_ref().expect("a stretch");
        match *n { PNode::Pics | PNode::Pic(_) => st.depth, PNode::Pos(i) | PNode::Step(i, _) => st.depth.saturating_sub(st.pos[i].own) }
    }
    fn status(&mut self, n: &mut PNode) -> super::proof_number::Status {
        use super::proof_number::{Disproof, Status};
        let st = self.arena.st.as_ref().expect("a stretch");
        match *n {
            PNode::Pics | PNode::Pic(_) => Status::Open,
            // a position is decided by itself where it was MADE dead (the own moves allowed are spent) and has not been opened, or where opening it found no step; whatever the arena settled above it is not read here (the numbers say it)
            PNode::Pos(i) => { let p = &st.pos[i]; if !p.expanded { match p.status { PS::Dead => Status::Disproven(self.pos_disproof(i)), PS::Nearer => Status::Proven, PS::Pending => Status::Open } } else if p.moves.is_empty() { Status::Disproven(self.pos_disproof(i)) } else { Status::Open } }
            // a step is decided by itself where the rules refuse it, or it ends the game with our win or reaches the floor
            PNode::Step(i, m) => {
                let mv = &st.pos[i].moves[m];
                match mv.refused {
                    Some(w) if w == LOOP_AFTER_STEP || w == LOOP_ON_REPLY => Status::Disproven(Disproof::Path),
                    Some(_) => Status::Disproven(if mv.limit { Disproof::Limit } else { Disproof::Rules }),
                    None if mv.win => Status::Proven,
                    None => Status::Open,
                }
            }
        }
    }
    fn children(&mut self, n: &mut PNode) -> super::proof_number::Expansion<PNode> {
        use super::proof_number::{Disproof, Expansion, Status};
        match *n {
            PNode::Pics => Expansion::Children((0..self.arena.st.as_ref().expect("a stretch").pics.len()).map(PNode::Pic).collect()),
            PNode::Pic(p) => {
                if self.arena.st.as_ref().expect("a stretch").pics[p].state == PicState::Waiting { self.arena.open_item(What::Picture(p), 1.0, self.asks); }
                match self.arena.st.as_ref().expect("a stretch").pics[p].root_pos { Some(rp) => self.steps_of(rp), None => Expansion::Decided(Status::Disproven(Disproof::Rules)) }
            }
            PNode::Pos(i) => {
                let open = { let p = &self.arena.st.as_ref().expect("a stretch").pos[i]; !p.expanded && p.status == PS::Pending };
                if open { self.arena.open_item(What::Position(i), 1.0, self.asks); }
                self.steps_of(i)
            }
            PNode::Step(i, m) => {
                let st = self.arena.st.as_ref().expect("a stretch");
                // a reply the rules end with our win, or that a line standing answers, is proven and is not a child; the others are positions of ours
                Expansion::Children(st.pos[i].moves[m].replies.iter().filter(|r| r.answered_by.is_none()).filter_map(|r| r.child).filter(|&c| !st.pos[c].gone).map(PNode::Pos).collect())
            }
        }
    }
    fn spent(&mut self) -> bool { self.arena.stretch_spent() }
}

impl<'x, 'a, 'b, G: Game + Placed, J: Judge> StretchProblem<'x, 'a, 'b, G, J> {
    /// PLAN 79.112 (a READ-ONLY door; no decision reads it): what the search says of every position and step of the tree after the turn. A node the table holds is as the table says (numbers: a proof, a disproof by the rules or by the count, else undecided); a node the table does not hold is what it is by itself (`status`), else undecided. Nothing is changed.
    fn verdicts(&mut self, table: &mut super::proof_table::Table<super::proof_table::TableKey>) -> HashMap<PNode, &'static str> {
        use super::proof_number::{Disproof, Problem, Status};
        let mut out = HashMap::new();
        let shape: Vec<(usize, usize, bool)> = { let st = self.arena.st.as_ref().expect("a stretch"); st.pos.iter().enumerate().map(|(i, p)| (i, p.moves.len(), p.gone)).collect() };
        for (i, n_moves, gone) in shape {
            if gone { continue; }
            let nodes: Vec<PNode> = std::iter::once(PNode::Pos(i)).chain((0..n_moves).map(|m| PNode::Step(i, m))).collect();
            for mut n in nodes {
                let (key, reach) = (self.key(&n), self.reach(&n));
                let word = match table.peek(&key, reach) {
                    Some(h) if h.numbers.pn == 0 => "proven",
                    Some(h) if h.numbers.dn == 0 => if h.by_limit { "disproven_count" } else { "disproven_rules" },
                    Some(_) => "undecided",
                    None => match self.status(&mut n) { Status::Proven => "proven", Status::Disproven(Disproof::Rules) => "disproven_rules", Status::Disproven(Disproof::Limit) => "disproven_count", Status::Disproven(Disproof::Path) => "disproven_path", Status::Open => "undecided" },
                };
                out.insert(n, word);
            }
        }
        // a picture's root position is the node `Pic(p)` of the problem (the problem skips the position itself): it says what the picture's node says
        let roots: Vec<(usize, usize)> = self.arena.st.as_ref().expect("a stretch").pics.iter().enumerate().filter_map(|(p, pic)| pic.root_pos.map(|rp| (p, rp))).collect();
        for (p, rp) in roots {
            let n = PNode::Pic(p);
            let word = match table.peek(&self.key(&n), self.reach(&n)) { Some(h) if h.numbers.pn == 0 => "proven", Some(h) if h.numbers.dn == 0 => if h.by_limit { "disproven_count" } else { "disproven_rules" }, _ => "undecided" };
            out.insert(PNode::Pos(rp), word);
        }
        out
    }
    /// THE PROOF IS READ AGAIN where the table held it from an earlier turn (the debt said in the BUILT note): the arena of this turn has no tree below a position the table proved, and the answer is made from the tree. Along the proving line only: at a node of ours the first step the table (or the rules) hold proven, at a step every reply. The positions opened here are counted as opened; the budget and the clock are not asked (the proof is paid for).
    fn replay(&mut self, n: PNode, table: &mut super::proof_table::Table<super::proof_table::TableKey>) {
        use super::proof_number::{Expansion, Problem, Status};
        match n {
            PNode::Pics => {}
            PNode::Pic(_) | PNode::Pos(_) => {
                if let PNode::Pos(i) = n { let p = &self.arena.st.as_ref().expect("a stretch").pos[i]; if p.status == PS::Nearer && p.expanded { return; } }
                let mut me = n;
                let Expansion::Children(steps) = self.children(&mut me) else { return };
                for mut s in steps {
                    let (key, reach) = (self.key(&s), self.reach(&s));
                    let proven = table.lookup(&key, reach).is_some_and(|h| h.numbers.pn == 0) || self.status(&mut s) == Status::Proven;
                    if proven { self.replay(s, table); return; }
                }
            }
            PNode::Step(..) => {
                let mut me = n;
                if let Expansion::Children(kids) = self.children(&mut me) { for k in kids { self.replay(k, table); } }
            }
        }
    }
}

impl<'a, G: Game + Placed, J: Judge> Arena<'a, G, J> {
    /// PLAN 79.109 PART (C), THE STRETCH FOR THE END READ BY PROOF-NUMBER SEARCH (interface written before the body; docs/ANALYST_PLAN.md `## 79.109 BUILT`, (2) and (3)).
    ///   TAKES `asks` (the pictures, as `run` takes them), `table` (the decision's table), `asked` (`proof_table::asked_hash` of the goal's key).
    ///   GIVES `Ran::Done`: the stretch is left as `run` leaves it (the positions opened through `open_item`, statuses settled by `settle_up`, `st.found` set where the root is proven), so that `choose_stretch`, `settle` and `finish_stretch` make the answer as for any reading. The heap is not read: `proof_number::solve` chooses what is opened.
    ///   CALLED BY `analyse_until` where the `Keep` carries a table (the kind `searchers::proof_number`) and the stretch is for the end; `run` is called otherwise.
    pub(super) fn run_proof_number(&mut self, asks: &[PictureAsk<'_, G::State>], table: &mut super::proof_table::Table<super::proof_table::TableKey>, asked: u64) -> super::arena::Ran {
        use super::proof_number::solve;
        let root_key = whole_key(self.g, &self.s);
        // the arena's goals and means (the whole plans of the roots) are read by the heap as ever; the items of the stretch are let go, `solve` opens its positions
        self.proof_driven = true;
        let _ = self.run(asks, None);
        self.proof_driven = false;
        let answer = { let mut problem = StretchProblem { arena: &mut *self, asks, asked, root_key }; solve(&mut problem, table, PNode::Pics) };
        if answer.numbers.pn == 0 && self.st.as_ref().is_some_and(|s| s.found.is_none()) {
            let mut problem = StretchProblem { arena: &mut *self, asks, asked, root_key };
            if let Some(PNode::Pic(p)) = answer.proving { problem.replay(PNode::Pic(p), table); }
        }
        // PLAN 79.112: what the search says of each node, for the print of the trees (read-only)
        let verdicts = { let mut problem = StretchProblem { arena: &mut *self, asks, asked, root_key }; problem.verdicts(table) };
        self.proof_verdicts = Some(verdicts);
        let st = self.st.as_mut().expect("a stretch");
        // a root disproven (by the rules, or by the count of own moves) closes every picture left: the verdict of the stretch is then dead, with the mark `limit` where the count did it
        if answer.numbers.dn == 0 { for p in st.pics.iter_mut() { if !matches!(p.state, PicState::Found | PicState::Dead) { p.state = PicState::Dead; p.limit = answer.by_limit; } } }
        // what the reading left unopened: the positions waiting and the pictures not opened (the print and `finish_stretch` read it)
        let waiting = st.pos.iter().filter(|p| !p.gone && !p.expanded && p.status == PS::Pending).count() + st.pics.iter().filter(|p| p.state == PicState::Waiting).count();
        self.stats.stretch_left = if answer.spent { waiting.max(1) as u64 } else { 0 };
        self.stats.heap_left = 0;
        super::arena::Ran::Done
    }
}

/// PLAN 79.112 (a read-only door for the sleep side): a goal's formula in words, game-free: `(row a b)`, `(not ...)`, `(and ...)`, `(or ...)`, `(some v ...)`, `(every v ...)`, `(atleast n v ...)`. Read by no decision; the print and the mining of proofs read it.
pub fn formula_terms(f: &Formula) -> String {
    let lit = |l: &cs_base::logic::Lit| { let body = std::iter::once(l.relation.to_string()).chain(l.args.iter().map(|a| a.text())).collect::<Vec<_>>().join(" "); if l.neg { format!("(not ({body}))") } else { format!("({body})") } };
    match f {
        Formula::Lit(l) => lit(l),
        Formula::And(v) => format!("(and {})", v.iter().map(formula_terms).collect::<Vec<_>>().join(" ")),
        Formula::Or(v) => format!("(or {})", v.iter().map(formula_terms).collect::<Vec<_>>().join(" ")),
        Formula::Not(b) => format!("(not {})", formula_terms(b)),
        Formula::Some { var, body, .. } => format!("(some {var} {})", formula_terms(body)),
        Formula::Every { var, body, .. } => format!("(every {var} {})", formula_terms(body)),
        Formula::AtLeast { count, var, body, .. } => format!("(atleast {count} {var} {})", formula_terms(body)),
    }
}

impl<S> StretchRun<S> {
    /// PLAN 79.86: a stretch that is asked of a root to be FORCED against every reply (the end of the game, or a gain): a whole plan of the root does not let it go, a reply's position is read when it comes out, the moves that keep are not candidates, a unit lost by the exchange does not refuse a step (the replies are read).
    pub fn forced(&self) -> bool { self.win || self.gain }
}

impl<S> Pos<S> {
    fn numbers_dist(&self) -> u32 { self.numbers_cache.as_ref().map(dist_of).unwrap_or(self.hint) }
    /** the distance a position's own reply positions are put in the heap with while they are unread */
    fn hint_dist(&self) -> u32 { self.numbers_dist() }
}

// ------------------------------------------------------------------------------------------------------------------------------ the miner's door

/// What a probe says for one measure at one depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer { Drop(u32), None, Unreadable }

/// ONE SAMPLE POSITION ASKED OF MANY MEASURES (the miner of the sleep, `examples/drop_mine.rs`): the same search, one picture (the goal given), a given measure; whether a stretch exists within d at the position when the target is the measure's own value there. Each ask is a whole search (79.78 removed the table of nodes the 79.76 probe shared across measures).
pub struct Probe<'x, G: Game + Placed, J: Judge> {
    g: &'x G, board: &'x Static, judge: &'x J, side: Role, state: G::State, goal: Goal, reader: Rc<dyn Fn(&mut WorkingMemory, &G::State) -> Read + 'x>, limits: Limits, mem: &'x mut WorkingMemory, nodes: u64, last: DropStats, asked: u64,
}

impl<'x, G: Game + Placed, J: Judge> Probe<'x, G, J> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &'x G, board: &'x Static, judge: &'x J, side: Role, state: &G::State, goal: &Goal, reader: Option<NodeReader<'x, G::State>>, limits: Limits, mem: &'x mut WorkingMemory, nodes: u64) -> Probe<'x, G, J> {
        let plain = goal.clone();
        let reader: Rc<dyn Fn(&mut WorkingMemory, &G::State) -> Read + 'x> = match reader { Some(r) => Rc::from(r), None => Rc::new(move |_m: &mut WorkingMemory, _s: &G::State| Read::Goal { goal: plain.clone(), maker: vec![], steps: vec![] }) };
        Probe { g, board, judge, side, state: state.clone(), goal: goal.clone(), reader, limits, mem, nodes, last: DropStats::default(), asked: 0 }
    }
    fn root_read(&mut self) -> Option<Numbers> {
        match (self.reader)(&mut *self.mem, &self.state) {
            Read::Goal { goal, maker, .. } => { let idx = index_of(self.g, self.board, &self.state, &goal.says); let (unmet, parts) = parts_count(&goal.says, &idx); Some(Numbers { unmet, parts, own_needed: None, maker }) }
            _ => None,
        }
    }
    /// The atoms the root offers by name.
    pub fn atoms(&mut self) -> Vec<String> { self.root_read().map(|n| n.names()).unwrap_or_default() }
    pub fn root_numbers(&mut self) -> Option<Numbers> { self.root_read() }
    /// The fewest own moves, up to `d`, of a stretch of the measure with the target its value at the root; Answer::None where there is none (or the budget was spent: `spent()`).
    pub fn ask(&mut self, m: &Measure, d: u32) -> Answer {
        let Some(root) = self.root_read() else { return Answer::Unreadable };
        if m.value(&root) == Value::Unknown { return Answer::Unreadable; }
        self.asked += 1;
        let reader = self.reader.clone();
        let (place, name) = (0 as Place, "probe".to_string());
        let numbers = root;
        let goal = self.goal.clone();
        let make = move |_m: &mut WorkingMemory, _s: &G::State| -> Vec<PictureAsk<G::State>> { let r = reader.clone(); vec![PictureAsk { name: name.clone(), place, goal: goal.clone(), numbers: numbers.clone(), reader: Box::new(move |m: &mut WorkingMemory, s: &G::State| r(m, s)) }] };
        let st = Stretching { key: format!("probe{}", self.asked), goal_kind: "probe".into(), target: None, technique: None, measure: Some(m.clone()), pictures: &make, show: None, end_at: None, gain_at: None };
        let lim = Limits { stretch_depth: d, stretch_nodes: self.nodes, ..self.limits };
        let an: Analysis = super::analyse(self.g, self.board, &self.state, self.side, &[Goal { side: self.side, says: self.goal.says.clone(), }], &HOPEFUL_PRIORITY as &dyn Priority, self.judge, lim, self.mem, Some(&st));
        match an.stretches.into_iter().next().flatten() {
            Some(Drop::Found(f)) => { self.last = f.stats.clone(); Answer::Drop(f.own_moves) }
            Some(Drop::Silent { stats, .. }) => { self.last = stats; Answer::None }
            None => Answer::None,
        }
    }
    pub fn spent(&self) -> bool { self.last.spent }
    pub fn stats(&self) -> DropStats { self.last.clone() }
}
