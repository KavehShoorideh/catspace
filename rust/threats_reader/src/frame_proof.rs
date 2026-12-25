//! A GOAL OF OURS PROVEN UNDER A FRAME BY PROOF NUMBER (stage L; SYSTEM_SPEC 9, the bullet "DERIVED FACTS", (20); docs/ANALYST_PLAN.md, the note
//! of 2026-12-23 "THE GAME GIVEN TO THE PROOF-NUMBER SOLVER"). A child of `ask.rs`: a second KIND of the opening of the game under a frame
//! (`frame_game.rs`, the door `Opening`), beside the opening breadth first.
//!
//! THE METHOD is proof-number search with thresholds (df-pn, Nagai 2002) and is NOT WRITTEN AGAIN HERE: the algorithm and its table are the
//! game-free piece of the layer crate (`cs_tactics::subgoal::proof_number::solve`, `proof_table::Table`), as `mate.rs` uses them. This file gives
//! it THE PROBLEM only:
//!   a node is a position with the units our goals follow, the scope, and the own moves left; we move at ours (the asker), they at theirs;
//!   PROVEN: a goal of ours is met (`goals.rs`): the other side mated; a unit brought to its place by the move just made; at a position of ours
//!     a gain that stands;
//!   DISPROVEN BY THE RULES: we are mated or have no move; the other side has no move and is not in check (its goal, the draw);
//!   DISPROVEN BY THE LIMIT: no own move is left; no move of the scope meets the standing threat;
//!   THE STEPS (`goals.rs`, stage M): a node carries how many steps are met and the count of units where the step now asked began. A step met
//!     that is not the last makes the next the one asked, with the own moves left set again to `moves` (the limit is A STEP'S); the last met is
//!     PROVEN. A step `unit` is met by the move that brings the unit there, a step `gain` at the position of ours a reply comes to. A last
//!     step `mate` (2026-12-24) is met by the mate alone. A `gain` among the goals that end it is counted from where the step now asked began.
//!   the children at a position of ours: the moves of the scope (and, where `gain` is a goal, a taking or a promotion by any unit) that MEET
//!     every standing threat of the other side (`frame_game.rs`, (b)), those that give check first; at a position of theirs: every legal move.
//!   NO COUNT OF MOVES (stage R, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (27); the kind asked with `moves` 0 and no steps): the own moves
//!     left are then no part of a node and never run out. What ends a line against us is then: the rules (we are mated, a side has no move);
//!     A POSITION MET AGAIN ON ITS OWN PATH, which the method itself counts as disproven and never stores (`Disproof::Path`: the other side
//!     brings the position back, the draw by repetition); and A GOAL OF THEIRS `gain:<n>` (`goals.rs`): at a position where they are to move,
//!     not in check, no mate of ours standing were they to pass, they are n ahead of the start with what hangs taken off. A root DISPROVEN
//!     with no fuse met then says more than "not within n moves": THE OTHER SIDE HOLDS, under the goals given (`Proof::never`).
//!     WHY NOT this kind always: with no count a proof may be long and the search has no bound but its fuse; the kind with a count stays the
//!     default and is what the steps are read by.
//! Every position is asked through the one table of questions (`walk.rs`, `Seer`), ONCE: what it answered is kept by the position's key, since
//! the method comes back to a node many times.
//!
//! INTERFACE (written before the body; who calls: `frame_game.rs`, `frame_game_by` under `Opening::Proof`).
//!   `prove(seer, root, goals, scope, moves, most, order) -> Proof { proven, line, by, verified, opened, spent }`
//!     `moves`: the most own moves; `line`: our proving move at each turn and the longest defence in the proof (A proof, not the shortest);
//!     `by`: the goal the line ends on; `verified`: every legal reply of the other side at every position of the proof is in it, and where the
//!     end is a mate the rules say mate; `opened`: nodes whose children were made; `refuted`, `refuted_why`: where it is not proven and no fuse was met, the line that
//!     gets furthest before it fails (`untold`); `spent`: the fuse was met: of the table's probes, or `most`, the times the
//!     children of a node were made (INVENTED: `limits::FRAME_PROOF_OPENINGS` times the fuse of probes).
//!   THE COUNT OF THE QUESTIONS (stage W, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (32); Kaveh: "What are the questions that are asked?
//!     And how many times is it asked?"): `Proof::census`, a count and no part of any answer. `stages[k]`, for the nodes where step k is the
//!     one asked: the times the children of a node were made by the method, the distinct positions of ours whose children were made and the
//!     children they had, the same two for positions of theirs. `asked`: the positions put to the table afresh, by the question that put
//!     them: `CENSUS_ASKED` names them.
//!   THE ORDER OF OUR MOVES AT A POSITION, A DOOR, `Try` (stage AH, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (44)): the method takes the first
//!     of equal numbers, so the order the children are handed in is what it tries first. `Checks`, the kind before, kept: a goal met by the
//!     move, then a check. `Progress`: a goal met, then THE STEP'S OWN PROGRESS, then a check (the decision of 2026-12-06, the rank on the goal
//!     orders reading only): at a step `unit`, how many moves of its kind the unit is from its place once the move is made (`ends.rs`, `far`;
//!     a move of another unit leaves it where it was); at a step `gain`, the count of units after the move less what then hangs, the greatest
//!     first. It orders, it cuts nothing. WHY NOT `Checks` always: at a step whose unit is many moves from its place it tries about sixteen
//!     moves a position with nothing saying which unit or where (the census of stage W). WHY NOT `Progress` always, MEASURED (the queen
//!     sacrifice, the teacher's 13 steps, one run each): 103395 probes and 297286 openings against 91951 and 285183, won in 39 against 44: the
//!     order does not move the count, so `Checks` stays the default. WHAT DOES, TRACED (`Census::boards`): at the heavy steps a board is opened
//!     3.7 to 4.8 times, as nodes that differ in the own moves left. A node known by its board alone was TRIED and is not kept: the children
//!     kept by a node's key then carry a stale count and a disproof by a position met again is never stored, and the search span (3000000
//!     openings on 3134 positions of ours at one step, nothing proven): the graph-history interaction of the literature (Kishimoto and
//!     Mueller 2004), to be solved by its method and not by a key.
//! WHY NOT THE OPENING BREADTH FIRST for this question: it opens every permitted move of ours at every position where a proof needs one; measured
//! on the queen sacrifice, about thirty times the probes for each own move of depth. It stays for what this kind does not say: HELD, and the
//! whole table of our moves at the start.
use super::frame_game::{same, threats_of};
use super::goals::{balance, hangs, Goal, Goals};
use super::walk::{left, Left, Seer};
use super::*;
use crate::rules::key;
use cs_tactics::subgoal::proof_number::{solve, Disproof, Expansion, Mover, Problem, Status};
use cs_tactics::subgoal::proof_table::Table as ProofTable;
use rustc_hash::FxHashMap;

#[derive(Clone)]
pub struct Node { pos: Chess, units: Vec<Option<Square>>, scope: Option<Vec<Square>>, left: u32, by: Option<Move>, /** the goal the move just made met */ met: Option<String>, /** how many of the steps are met, and the count of units where the step now asked began */ stage: usize, base: i32 }

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seen { Mate, NoMove, Moves }

/// THE ORDER OF OUR MOVES AT A POSITION (the head).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Try { #[default] Checks, Progress }

/// The questions that put a position to the table afresh, in the order of `Census::asked` (the head).
pub const CENSUS_ASKED: [&str; 6] = ["a node of the search: mated, no move, or moves", "a move of ours, then their mate that stood: is it still mate", "a unit brought to its place, then each check of theirs: is it mate", "a reply, at a step of gain: does the gain stand", "were the side to pass: what mates at once", "other"];
#[derive(Clone, Debug, Default)]
pub struct Census { pub stages: Vec<[u64; 5]>, pub asked: [u64; 6], /** for each step: the distinct BOARDS among the positions of ours whose children were made, and of theirs (a node is a board with the own moves left and the units followed; stage AH) */ pub boards: Vec<[u64; 2]> }

struct Game<'a> {
    seer: &'a mut Seer,
    us: Color,
    /// no count of moves (the head): the moves left are no part of a node
    unbounded: bool,
    /// the gain that is a goal of theirs, and their count at the start
    their_gain: Option<i32>,
    their_start: i32,
    places: Vec<(Square, Square)>,
    gain: Option<i32>,
    mate_is_ours: bool,
    /// the steps (`goals.rs`), for a step `unit` the index of its unit among `Node::units`, and the own moves each step may take
    steps: Vec<(Goal, usize)>,
    moves: u32,
    step_moves: Vec<u32>,
    seen: FxHashMap<u128, (Seen, bool)>,
    threats: FxHashMap<u128, Vec<Move>>,
    opened: u64,
    kept: FxHashMap<u128, Vec<Node>>,
    /// the most times the children of a node may be made (the method comes back to a node many times; the probes alone do not bound it)
    most: u64,
    census: Census,
    /// which question is asking now (an index of `CENSUS_ASKED`)
    why: usize,
    order: Try,
    boards: rustc_hash::FxHashSet<(usize, bool, u128)>,
}

impl Game<'_> {
    fn tally(&mut self, stage: usize, what: usize, by: u64) { if self.census.stages.len() <= stage { self.census.stages.resize(stage + 1, [0; 5]); } self.census.stages[stage][what] += by; }
    /// The own moves step `k` may take: its own count where it says one, else the caller's.
    fn limit(&self, k: usize) -> u32 { self.step_moves.get(k).copied().filter(|n| *n > 0).unwrap_or(self.moves) }
    fn see(&mut self, pos: &Chess) -> (Seen, bool) {
        let k = key(pos);
        if let Some(v) = self.seen.get(&k) { return *v; }
        self.census.asked[self.why] += 1;
        let (l, chk, _) = left(self.seer, pos);
        let v = (match l { Left::Mate => Seen::Mate, Left::NoMove => Seen::NoMove, _ => Seen::Moves }, chk);
        self.seen.insert(k, v);
        v
    }
    fn threats(&mut self, pos: &Chess) -> Vec<Move> {
        let k = key(pos);
        if let Some(v) = self.threats.get(&k) { return v.clone(); }
        self.census.asked[4] += 1;
        let v = threats_of(self.seer, pos);
        self.threats.insert(k, v.clone());
        v
    }
    /// A gain that stands at a position of ours (`goals.rs`): the count ahead of where the step now asked began (`base`; with no steps, the
    /// start), where the goal is met.
    fn gained(&mut self, pos: &Chess, chk: bool, base: i32) -> Option<i32> {
        if chk { return None; }
        let ahead = balance(pos, self.us) - base;
        if !self.gain.is_some_and(|by| ahead >= by && ahead - hangs(pos) >= by) { return None; }
        self.threats(pos).is_empty().then_some(ahead)
    }
    fn status_of(&mut self, n: &Node) -> (Status, Option<String>) {
        if let Some(what) = &n.met { return (Status::Proven, Some(what.clone())); }
        self.why = 0;
        let (seen, chk) = self.see(&n.pos);
        if n.pos.turn() != self.us {
            // a goal of theirs, their gain that stands: our win is refuted there
            if let (Seen::Moves, false, Some(by)) = (seen, chk, self.their_gain) {
                let ahead = balance(&n.pos, !self.us) - self.their_start;
                if ahead >= by && ahead - hangs(&n.pos) >= by && self.threats(&n.pos).is_empty() { return (Status::Disproven(Disproof::Rules), Some(format!("their gain, {ahead} ahead of the start"))); }
            }
            return match seen {
                Seen::Mate if self.mate_is_ours => (Status::Proven, Some("mate".into())),
                Seen::Mate | Seen::NoMove => (Status::Disproven(Disproof::Rules), None),
                Seen::Moves => (Status::Open, None),
            };
        }
        if seen != Seen::Moves { return (Status::Disproven(Disproof::Rules), None); }
        if n.by.is_some() { if let Some(ahead) = self.gained(&n.pos, chk, n.base) { return (Status::Proven, Some(format!("gain, {ahead} ahead of {}", if self.steps.is_empty() { "the start" } else { "where the step began" }))); } }
        if n.left == 0 && !self.unbounded { return (Status::Disproven(Disproof::Limit), None); }
        (Status::Open, None)
    }
    /// The children of a node, made once and kept by the node's key: the method comes back to a node many times.
    fn kids(&mut self, n: &Node) -> Vec<Node> {
        let k = self.key(n);
        if let Some(v) = self.kept.get(&k) { return v.clone(); }
        let v = self.kids_made(n);
        self.why = 5;
        let ours = n.pos.turn() == self.us;
        self.tally(n.stage, if ours { 1 } else { 3 }, 1);
        if self.boards.insert((n.stage, ours, key(&n.pos))) { if self.census.boards.len() <= n.stage { self.census.boards.resize(n.stage + 1, [0; 2]); } self.census.boards[n.stage][if ours { 0 } else { 1 }] += 1; }
        self.tally(n.stage, if ours { 2 } else { 4 }, v.len() as u64);
        self.kept.insert(k, v.clone());
        v
    }
    fn kids_made(&mut self, n: &Node) -> Vec<Node> {
        let pos = &n.pos;
        if pos.turn() != self.us {
            let mut out = vec![];
            for r in &pos.legal_moves() {
                let mut c = Node {
                    pos: play(pos, r),
                    units: n.units.iter().map(|x| x.filter(|q| *q != r.to())).collect(),
                    scope: n.scope.as_ref().map(|s| s.iter().copied().filter(|x| *x != r.to()).collect()),
                    left: n.left, by: Some(r.clone()), met: None, stage: n.stage, base: n.base,
                };
                // a step `gain` is read here, at the position of ours the reply comes to: ahead of where the step began, and it stands
                if let Some((Goal::Gain { by }, _)) = self.steps.get(n.stage).cloned() {
                    let now = balance(&c.pos, self.us);
                    if now - n.base >= by {
                        self.why = 3;
                        let (seen, chk) = self.see(&c.pos);
                        if seen == Seen::Moves && !chk && now - n.base - hangs(&c.pos) >= by && self.threats(&c.pos).is_empty() {
                            if n.stage + 1 == self.steps.len() { c.met = Some(format!("the last step, gain:{by}")); } else { c.stage += 1; c.base = now; c.left = self.limit(c.stage); }
                        }
                    }
                }
                out.push(c);
            }
            return out;
        }
        self.why = 0;
        let (_, chk) = self.see(pos);
        let th = if chk { vec![] } else { self.threats(pos) };
        let mut out: Vec<(bool, i64, Node)> = vec![];
        for m in &pos.legal_moves() {
            let gains = self.gain.is_some() && (m.is_capture() || m.is_promotion());
            if !gains && n.scope.as_ref().is_some_and(|s| !m.from().is_some_and(|f| s.contains(&f))) { continue; }
            let after = play(pos, m);
            self.why = 1;
            if th.iter().any(|t| after.legal_moves().iter().find(|x| same(x, t)).is_some_and(|x| self.see(&play(&after, x)).0 == Seen::Mate)) { continue; }
            self.why = 2;
            let mut met = self.places.iter().zip(&n.units).find(|((_, to), now)| **now == m.from() && m.to() == *to).map(|((f, t), _)| Goal::UnitOn { from: *f, to: *t }.text());
            // a unit brought to its place is the goal met only where the other side has no mate at once (a threat the move itself opened)
            if met.is_some() && after.legal_moves().iter().any(|r| { let q = play(&after, r); q.is_check() && self.see(&q).0 == Seen::Mate }) { met = None; }
            let moved = |x: &Square| if Some(*x) == m.from() { m.to() } else { *x };
            // a step `unit` is met by the move that brings the unit to its place, under the same condition
            let (mut stage, mut base, mut left_now) = (n.stage, n.base, if self.unbounded { n.left } else { n.left - 1 });
            if let Some((Goal::UnitOn { from, to }, i)) = self.steps.get(n.stage).cloned() {
                if n.units[i] == m.from() && m.to() == to && !after.legal_moves().iter().any(|r| { let q = play(&after, r); q.is_check() && self.see(&q).0 == Seen::Mate }) {
                    if n.stage + 1 == self.steps.len() { met = met.or(Some(format!("the last step, {}", Goal::UnitOn { from, to }.text()))); } else { stage += 1; base = balance(&after, self.us); left_now = self.limit(stage); }
                }
            }
            // the step's own progress once the move is made (the head, `Try::Progress`); the least first
            let rank: i64 = if self.order == Try::Checks { 0 } else { match self.steps.get(n.stage) {
                Some((Goal::UnitOn { to, .. }, i)) => match n.units[*i].map(|x| moved(&x)) {
                    Some(at) if at == *to => 0,
                    Some(at) => after.board().role_at(at).and_then(|role| super::ends::far(after.board(), at, role, self.us, *to)).map_or(99, |d| d as i64),
                    None => 99,
                },
                Some((Goal::Gain { .. }, _)) => -((balance(&after, self.us) - after.legal_moves().iter().filter(|x| x.is_capture()).map(|x| crate::reader::exchange_gain(&after, x)).max().unwrap_or(0).max(0)) as i64),
                _ => 0,
            } };
            out.push((after.is_check(), rank, Node {
                units: n.units.iter().map(|x| x.as_ref().map(moved)).collect(),
                scope: n.scope.as_ref().map(|s| { let mut v: Vec<Square> = s.iter().map(moved).collect(); v.sort(); v }),
                pos: after, left: left_now, by: Some(m.clone()), met, stage, base,
            }));
        }
        // a goal met by the move, then a check, first: the method takes the first of equal numbers
        out.sort_by_key(|(chk, rank, x)| (x.met.is_none(), *rank, !*chk));
        out.into_iter().map(|(_, _, x)| x).collect()
    }
}

impl Problem for Game<'_> {
    type Node = Node;
    type Key = u128;
    fn key(&self, n: &Node) -> u128 {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        // the own moves left are part of the node: the same position with fewer moves left is another question, and no node is then met again on
        // its own path (a move of ours always lowers the count)
        (&n.units, n.met.is_some(), if self.unbounded { 0 } else { n.left }, n.stage, n.base).hash(&mut h);
        key(&n.pos) ^ ((h.finish() as u128) << 64 | h.finish() as u128)
    }
    fn mover(&self, n: &Node) -> Mover { if n.pos.turn() == self.us { Mover::Asker } else { Mover::Defender } }
    fn reach(&self, n: &Node) -> u32 { n.left }
    fn status(&mut self, n: &mut Node) -> Status { self.status_of(n).0 }
    fn children(&mut self, n: &mut Node) -> Expansion<Node> {
        if self.seer.spent() || self.opened >= self.most { return Expansion::Decided(Status::Disproven(Disproof::Path)); }
        self.opened += 1;
        self.tally(n.stage, 0, 1);
        let kids = self.kids(n);
        // no move of the scope meets the threat: not read further, a disproof that rests on the limit (the scope), never one by the rules
        if kids.is_empty() && n.pos.turn() == self.us { return Expansion::Decided(Status::Disproven(Disproof::Limit)); }
        Expansion::Children(kids)
    }
    fn spent(&mut self) -> bool { self.seer.spent() || self.opened >= self.most }
    /// The weak sum (`proof_number.rs`, the door): the positions of a frame are a graph where a few units shuffle, and the plain sum met infinity.
    fn weak(&self) -> bool { true }
}

#[derive(Clone, Debug, Default)]
pub struct Proof { pub proven: bool, pub line: Vec<Move>, pub by: Option<String>, pub verified: bool, pub opened: u64, pub spent: bool, /** where it is NOT proven and the fuse was not met: the line that gets furthest through the steps before it fails, the other side's refuting reply at each of its turns, and why it ends */ pub refuted: Vec<Move>, pub refuted_why: String, /** asked with no count of moves and disproven with no fuse met: the other side holds, under the goals given */ pub never: bool, /** the count of the questions (the head) */ pub census: Census }

type Told = Option<(u32, Vec<Move>, String)>;

/// The line of the proof below a node: our shortest proving move, their longest defence; None where the node is not proven in the table.
fn told(g: &mut Game, table: &ProofTable<u128>, n: &Node, memo: &mut FxHashMap<(u128, u32), Told>, whole: &mut bool, path: &mut Vec<u128>, cuts: &mut u64) -> Told {
    let k = (g.key(n), n.left);
    if let Some(v) = memo.get(&k) { return v.clone(); }
    // with no count of moves a proven node may be met again below itself (another proven move of ours leads back): that way is not a line
    // of the proof; what was told with such a way cut below it is not kept
    if path.contains(&k.0) { *cuts += 1; return None; }
    let cuts_before = *cuts;
    path.push(k.0);
    let out = match g.status_of(n) {
        (Status::Proven, what) => {
            if what.as_deref() == Some("mate") && !n.pos.is_checkmate() { *whole = false; }
            Some((0, vec![], what.unwrap_or_default()))
        }
        (Status::Disproven(_), _) => None,
        (Status::Open, _) => {
            let ours = n.pos.turn() == g.us;
            let kids = g.kids(n);
            let mut best: Told = None;
            let mut all = !kids.is_empty();
            for c in &kids {
                let proven = c.met.is_some() || table.peek(&g.key(c), c.left).is_some_and(|h| h.numbers.pn == 0) || g.status_of(c).0 == Status::Proven;
                let t = if proven { told(g, table, c, memo, whole, path, cuts) } else { None };
                match t {
                    Some((len, mut line, by)) => {
                        let len = len + u32::from(ours);
                        if best.as_ref().is_none_or(|(b, _, _)| if ours { len < *b } else { len > *b }) {
                            line.insert(0, c.by.clone().expect("a child is reached by a move"));
                            best = Some((len, line, by));
                        }
                    }
                    None => { all = false; if !ours { break; } }
                }
            }
            if ours || all { best } else { None }
        }
    };
    path.pop();
    if *cuts == cuts_before { memo.insert(k, out.clone()); }
    out
}

type Untold = (usize, u32, Vec<Move>, String);

/// THE LINE THAT REFUTES (2026-12-23, asked for by a plan of steps that failed with no word of where): below a node that is not proven, our
/// move that gets furthest (the most steps met, then the longest), the other side's reply that is not proven at each of its turns, and why the
/// line ends. It reads the proof table and the problem only.
fn untold(g: &mut Game, table: &ProofTable<u128>, n: &Node, memo: &mut FxHashMap<u128, Untold>, depth: u32, path: &mut Vec<u128>) -> Untold {
    let k = g.key(n);
    if path.contains(&k) { return (n.stage, 0, vec![], "the position comes back".into()); }
    if let Some(v) = memo.get(&k) { return v.clone(); }
    let ours = n.pos.turn() == g.us;
    let out: Untold = match g.status_of(n) {
        (Status::Proven, _) => (n.stage, 0, vec![], "proven".into()),
        (Status::Disproven(Disproof::Limit), _) => (n.stage, 0, vec![], format!("no own move is left for step {}", n.stage + 1)),
        (Status::Disproven(_), Some(why)) => (n.stage, 0, vec![], why),
        (Status::Disproven(_), _) => (n.stage, 0, vec![], if ours { "we are mated or have no move".into() } else { "the other side is left no move".into() }),
        (Status::Open, _) if depth > 400 => (n.stage, 0, vec![], "too deep to tell".into()),
        (Status::Open, _) => {
            let kids = g.kids(n);
            if kids.is_empty() { (n.stage, 0, vec![], if ours { format!("no move of the scope meets the threat, at step {}", n.stage + 1) } else { "no reply".into() }) } else {
                let proven = |g: &mut Game, c: &Node| c.met.is_some() || table.peek(&g.key(c), c.left).is_some_and(|h| h.numbers.pn == 0) || g.status_of(c).0 == Status::Proven;
                let mut best: Option<Untold> = None;
                path.push(k);
                for c in &kids {
                    if proven(g, c) { continue; }
                    // only what the search DISPROVED is followed: a node it never read says nothing
                    let known = table.peek(&g.key(c), c.left).is_some_and(|h| h.numbers.dn == 0) || matches!(g.status_of(c).0, Status::Disproven(_)) || path.contains(&g.key(c));
                    if !known { if best.is_none() { best = Some((n.stage, 1, vec![c.by.clone().expect("a child is reached by a move")], "not read further by the search".into())); } continue; }
                    let (st, len, mut line, why) = untold(g, table, c, memo, depth + 1, path);
                    line.insert(0, c.by.clone().expect("a child is reached by a move"));
                    let cand = (st, len + 1, line, why);
                    // ours: the furthest; theirs: the first reply not proven is enough
                    if best.as_ref().is_none_or(|b| ours && (cand.0, cand.1) > (b.0, b.1)) { best = Some(cand); }
                    if !ours { break; }
                }
                path.pop();
                best.unwrap_or((n.stage, 0, vec![], "every move here is proven, the table does not say why this is not".into()))
            }
        }
    };
    if out.3 != "the position comes back" { memo.insert(k, out.clone()); }
    out
}

/// A GOAL OF OURS PROVEN UNDER A FRAME (see the head).
pub fn prove(seer: &mut Seer, root: &Chess, goals: &Goals, scope: Option<Vec<Square>>, moves: u32, most: u64, order: Try) -> Proof {
    // the method goes as deep as a line is long, and with no count of moves a line may be thousands of moves: its own thread, with room
    // (traced 2026-12-24: the first asking with no count ended in the thread's stack overrun)
    std::thread::scope(|sc| {
        std::thread::Builder::new().stack_size(L::FRAME_PROOF_STACK).spawn_scoped(sc, || prove_here(seer, root, goals, scope, moves, most, order)).expect("a thread").join().expect("the proof ends")
    })
}

fn prove_here(seer: &mut Seer, root: &Chess, goals: &Goals, scope: Option<Vec<Square>>, moves: u32, most: u64, order: Try) -> Proof {
    let us = root.turn();
    let places: Vec<(Square, Square)> = goals.ours.iter().filter_map(|x| match x { Goal::UnitOn { from, to } => Some((*from, *to)), _ => None }).collect();
    // the units followed: those of the goals that end it, then one for each step `unit` (its place at the start)
    let mut units: Vec<Option<Square>> = places.iter().map(|(f, _)| Some(*f)).collect();
    let steps: Vec<(Goal, usize)> = goals.steps.iter().map(|x| { if let Goal::UnitOn { from, .. } = x { units.push(Some(*from)); } (x.clone(), units.len().saturating_sub(1)) }).collect();
    let unbounded = moves == 0 && goals.steps.is_empty();
    let first = if unbounded { 1 } else { goals.step_moves.first().copied().filter(|n| *n > 0).unwrap_or(moves) };
    let start = Node { pos: root.clone(), units, scope, left: first, by: None, met: None, stage: 0, base: balance(root, us) };
    let mut g = Game {
        seer, us, unbounded, their_gain: goals.theirs.iter().find_map(|x| match x { Goal::Gain { by } => Some(*by), _ => None }), their_start: balance(root, !us), places,
        gain: goals.ours.iter().find_map(|x| match x { Goal::Gain { by } => Some(*by), _ => None }),
        mate_is_ours: goals.ours.contains(&Goal::Mate) || goals.steps.last() == Some(&Goal::Mate), steps, moves, step_moves: goals.step_moves.clone(),
        seen: FxHashMap::default(), threats: FxHashMap::default(), opened: 0, kept: FxHashMap::default(), most, census: Census::default(), why: 5, order, boards: Default::default(),
    };
    let mut table: ProofTable<u128> = ProofTable::new();
    let a = solve(&mut g, &mut table, start.clone());
    let census = g.census.clone();
    // not proven and not disproven is NOT DECIDED, whatever ended the search: said as the fuse met, never as a disproof
    let mut out = Proof { proven: a.numbers.pn == 0, opened: g.opened, spent: a.spent || g.seer.spent() || g.opened >= most || (a.numbers.pn != 0 && a.numbers.dn != 0), ..Default::default() };
    if out.proven {
        let mut whole = true;
        if let Some((_, line, by)) = told(&mut g, &table, &start, &mut FxHashMap::default(), &mut whole, &mut vec![], &mut 0) {
            out.line = line;
            out.by = Some(by);
            out.verified = whole;
        }
    } else if !out.spent {
        let (stage, _, line, why) = untold(&mut g, &table, &start, &mut FxHashMap::default(), 0, &mut vec![]);
        out.never = unbounded;
        out.refuted = line;
        out.refuted_why = format!("{why} ({stage} steps met)");
    }
    out.census = census;
    out
}

#[cfg(test)]
mod tests {
    use super::super::frame_game::{frame_game_by, Opening, Scope, Threats};
    use super::super::goals::{Given, Goals};
    use super::*;

    fn given(ours: &[&str], steps: &[&str]) -> Given {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        Given(Goals::parse(&v(ours), &v(&["mate", "no move"])).and_then(|g| g.with_steps(&v(steps))).expect("goals"))
    }

    #[test]
    fn the_order_by_the_steps_own_progress_proves_the_same() {
        // stage AH: the door `Try`; the order changes what is tried first, never what is proven
        use super::super::frame_game::frame_game_within;
        let goals = given(&["mate"], &["unit:b2:b5", "unit:b3:f7"]);
        const LATE: &str = "1k1r4/pPpP2P1/P1P5/8/8/1K6/1P6/8 w - - 0 1";
        let by = |o: Try| frame_game_within(LATE, 20_000, Scope::Every, Threats::Asked, &goals, Opening::Proof, 6, None, o).expect("a position");
        let (a, b) = (by(Try::Checks), by(Try::Progress));
        assert!(a.won_in.is_some() && b.won_in.is_some() && a.verified && b.verified, "{:?} {:?}", a.won_in, b.won_in);
        // the trace: the distinct boards among the positions of ours opened, a step at a time, never more than the positions
        assert!(a.census.2.iter().zip(&a.census.0).all(|(bd, st)| bd[0] <= st[1] && bd[1] <= st[3]) && !a.census.2.is_empty());
        println!("OBS proof order, the late position: checks {} probes, progress {} probes", a.positions, b.positions);
    }

    #[test]
    fn the_knight_is_brought_to_f6_against_every_reply_and_the_king_alone_supplies_the_move_to_spare() {
        // the queen sacrifice after the queen is taken; the goal is hand-given
        const TAKEN: &str = "1k3r2/pPpP2p1/P1P3P1/8/8/1p6/1P6/K6N w - - 0 2";
        let goals = given(&["mate", "gain:3", "unit:h1:f6"], &[]);
        let knight = frame_game_by(TAKEN, 20_000, Scope::Meeting, Threats::Asked, &goals, Opening::Proof, 8).expect("a position");
        let every = frame_game_by(TAKEN, 20_000, Scope::Every, Threats::Asked, &goals, Opening::Proof, 8).expect("a position");
        println!("OBS frame proof, the queen taken, the knight alone: won in {:?}, {} probes, {} nodes opened, fused {}", knight.won_in, knight.positions, knight.states, knight.fused);
        println!("OBS frame proof, the queen taken, every unit: won in {:?} by {:?}, verified {}, line {:?}, {} probes, {} nodes opened, fused {}, {:.0} microseconds", every.won_in, every.by, every.verified, every.line, every.positions, every.states, every.fused, every.microseconds);
        // with the knight alone the other side answers in step for ever: no proof, and not for want of probes
        assert!(knight.won_in.is_none());
        assert!(every.won_in.is_some() && every.verified && every.chosen.as_deref() == Some("h1f2"));
        assert!(every.line.iter().any(|m| m == "a1b1"), "a move of the king to spare is in the line: {:?}", every.line);
    }

    /// THE WHOLE QUEEN SACRIFICE from the first move, the plan in seven hand-given steps; about a minute, so asked for by name.
    #[test]
    #[ignore]
    fn the_queen_sacrifice_is_won_from_the_first_move_by_seven_steps_each_proven_against_every_reply() {
        const START: &str = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1";
        let plan = ["unit:h1:f6@10", "gain:-2", "gain:1", "unit:b2:b5", "unit:a1:f7", "unit:b2:b6", "gain:3"];
        let g = frame_game_by(START, 3_000_000, Scope::Every, Threats::Asked, &given(&["mate"], &plan), Opening::Proof, 9).expect("a position");
        println!("OBS frame proof, the queen sacrifice from the first move, steps {:?}: won in {:?} by {:?}, verified {}, chosen {:?}, {} probes, {} nodes opened, fused {}, {:.1} s; line {}", g.steps, g.won_in, g.by, g.verified, g.chosen, g.positions, g.states, g.fused, g.microseconds / 1e6, g.line.join(" "));
        assert!(g.won_in.is_some() && g.verified && !g.fused);
        assert_eq!(g.chosen.as_deref(), Some("a3f8"), "the queen is given on f8");
    }

    #[test]
    fn steps_are_met_in_their_order_each_against_every_reply_and_a_step_gain_counts_from_where_it_began() {
        // after the b pawn is taken: the pawn to b5, then the king to f7
        const LATE: &str = "1k1r4/pPpP2P1/P1P5/8/8/1K6/1P6/8 w - - 0 1";
        let g = frame_game_by(LATE, 20_000, Scope::Every, Threats::Asked, &given(&["mate"], &["unit:b2:b5", "unit:b3:f7"]), Opening::Proof, 6).expect("a position");
        println!("OBS frame proof, steps the pawn to b5 then the king to f7: won in {:?} by {:?}, verified {}, {} probes, {} nodes opened, line {:?}", g.won_in, g.by, g.verified, g.positions, g.states, g.line);
        assert!(g.won_in.is_some() && g.verified && g.steps == vec!["unit:b2:b5".to_string(), "unit:b3:f7".to_string()]);
        // the king on f7: the last step is a gain of three counted from here, though White is far behind the start of the game
        let h = frame_game_by("1k4r1/1PpP1KP1/PpP5/8/8/8/8/8 w - - 0 1", 5_000, Scope::Every, Threats::Asked, &given(&["mate"], &["gain:3"]), Opening::Proof, 6).expect("a position");
        assert_eq!((h.won_in, h.by.as_deref(), h.verified), (Some(1), Some("the last step, gain:3"), true));
        assert!(Goals::parse(&["mate".into()], &["mate".into()]).and_then(|g| g.with_steps(&["mate".into(), "gain:1".into()])).is_err(), "mate may be the last step only");
    }
}
