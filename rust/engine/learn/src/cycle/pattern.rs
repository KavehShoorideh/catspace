//! PLAN 81 pieces 2 and 4, THE FACT LANGUAGE OF A MOVE AND A CANDIDATE IN IT (SYSTEM_SPEC 9, THE WHOLE CYCLE). Game-free: the rows are layer 2's
//! (`cs_game::graph_facts::FactReader`), the literals are the lemma language's (`cs_rep::lemma::Lit`), the binding is layer 0's matcher.
//! THE ROWS OF ONE OPTION (one legal move of a decision), all in the words of the layers:
//!   the rows of the position AFTER the move as `FactReader` gives them (`unit`, `bear`, `may_move`, `tempo`, and the static ones);
//!   the rows of the position BEFORE it, their relation renamed: `was_unit`, `was_bear`, `was_may_move`;
//!   `played(owner kind from to)` the move itself, and `took(owner kind place)` the unit it takes, if any.
//! THE RULES OF THE GAME AS ROWS (Kaveh 2026-12-14: "the game rules are also facts"), each asked of the game through `Game`, none written for one game:
//!   `leader(owner kind place)`, `was_leader(...)`  the unit the game's goal is about (its kind read from the game's description), after and before the move;
//!   `won(owner)`      the move ends the game and that side has the greatest goal; `drawn()` it ends the game and no side has;
//!   PLAN 84: `can_keep`, `threatens`, `can_force`, `threatens_force`, `was_can_keep`, `was_threatened` (owner): the answers of lambda search's trees of order 0 and 1 as rows (see the constants).
//!   `one_reply(owner)` the side to move after the move has one legal move; `can_win(owner)` it has a move that ends the game with its win.
//! FACTS ON FACTS: a DEFINITION `head :- body` adds rows of a new relation, one for each binding of its body over the rows so far (definitions are read in their
//! order, so one may stand on an earlier one). A human may give definitions (the base set), and every KEPT fact becomes one, so that later facts can stand on it.
//!   `sides(owner other)` the side that moves and each other side (so that a body can name the other side where no row of its own does).
//! LAYER 0 BESIDE THE FACTS (Kaveh 2026-12-14: "we created a set of mathematical concepts at layer 0 ... use that alongside the facts ... negations and things like
//! that"). Two of layer 0's words are read here by a fast path, each TESTED EQUAL to layer 0's own formula (`cs_base::logic::formula`, which is the meaning):
//!   NOT: a negated literal in a body. A placeholder only it names stands for anything: `not bear(?o ?k ?p ?q)` with `?k ?p` named nowhere else says no unit of
//!       `?o` bears on `?q`. In layer 0's words: not (some k, some p: bear(o k p q)). Read by layer 0's matcher.
//!   AT LEAST SO MANY: a definition `head :- atleast N ?v : body` has a row for each binding of its head's placeholders under which at least N values of `?v`
//!       satisfy the body. In layer 0's words: at least N v: some (the rest): body. Read as one join and a count.
//! A FACT is a body of literals over these rows. It MARKS an option when the body has a binding there.
//! INTERFACE.
//!   `Definition::new(head, body)`. `RowMaker::new(kit, Some(body) | None, definitions, fuse)`; `at(decision) -> AtDecision`; `option(&mut at, decision, i) -> Vec<Fact>`.
//!   `Readings::new(corpus, make, threads, limits)`; `define(definition)`, `definitions()`; `ensure(&[(key, body)])` one pass over the corpus on all cores for the facts not yet read;
//!       `bits(key, body) -> Arc<Vec<u64>>` a bit an option; `clock()` what the passes cost.
//!   `PatternFact::new(body, readings)`: `impl Candidate<Spot>`. On an option: `Value(1)` where it marks it, else `Absent`. On a whole decision: `Absent` where it
//!       marks none or all of the options (it tells no two apart there), else `Value(h)`, h a hash of WHICH options it marks, the same for a marking and for its
//!       complement (a fact and its complement tell the same options apart; the check `not_a_repeat` then reads them as one).
//!   `text_of(body)`, `lit_text`: the text a fact is named and hashed by.
//! Called by `student`, `propose` and the harness.
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use cs_game::graph_facts::{FactReader, BEAR, MAY_MOVE};
use cs_game::keeper::GraphKeeper;
use cs_game::placed::Placed;
use cs_game::{Fact, Game, Sym};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::matcher::{bindings_fused, Binding, FactIndex};

use super::corpus::{Corpus, Decision, Kit, MakeKit};
use super::limits::Limits;
use super::Spot;
use crate::gate::{Candidate, Reading};

pub const PLAYED: &str = "played";
pub const TOOK: &str = "took";
pub const WAS_UNIT: &str = "was_unit";
pub const WAS_BEAR: &str = "was_bear";
pub const WAS_MAY_MOVE: &str = "was_may_move";
/// The key of this fact language: a fact rests on it, and a change of the rows expires what was kept under it.
pub const LEADER: &str = "leader";
pub const WAS_LEADER: &str = "was_leader";
pub const WON: &str = "won";
pub const DRAWN: &str = "drawn";
pub const ONE_REPLY: &str = "one_reply";
pub const CAN_WIN: &str = "can_win";
pub const SIDES: &str = "sides";
// PLAN 84 (Kaveh 2026-12-15: "the result of each level of lambda or backwards search can also become a fact of its own ... these moves are available ... these
// threats are available"): THE ANSWERS OF THE SEARCH AS ROWS, the goal "a unit taken and kept" (`line::TakesAUnitAndKeepsIt`), the trees layer 4's
// (`cs_tactics::reacher::Trees`). Each names ONE owner. After the move, `them` the side then to move, `me` the mover:
//   `can_keep(them)`        them can take a unit and keep it at once (the tree of order 0 is theirs);
//   `threatens(me)`         were them to pass, me could take a unit and keep it (a threat of order 1 stands against them; no pass: it stands);
//   `can_force(them)`       them has a tree of order 0 or 1, to 3 plies, with value 1;
//   `threatens_force(me)`   were them to pass, me would have such a tree (a threat of order 2 to 3 plies).
// Before the move: `was_can_keep(me)`, `was_threatened(me)` (were me to pass, the other side could take a unit and keep it).
pub const CAN_KEEP: &str = "can_keep";
pub const THREATENS: &str = "threatens";
pub const CAN_FORCE: &str = "can_force";
pub const THREATENS_FORCE: &str = "threatens_force";
pub const WAS_CAN_KEEP: &str = "was_can_keep";
pub const WAS_THREATENED: &str = "was_threatened";
pub const SEARCH_ROWS: [&str; 6] = [CAN_KEEP, THREATENS, CAN_FORCE, THREATENS_FORCE, WAS_CAN_KEEP, WAS_THREATENED];
/// THE CLOCK OF THE SEARCH ROWS (Kaveh: "and time it"): the questions asked, and the nanoseconds spent, summed over the threads.
pub static SEARCH_CLOCK: (std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
/// PLAN 87: the answers of order 0 read afresh, and those found held, summed over the threads.
static HELD_CLOCK: (std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
pub fn held_clock() -> (u64, u64) { (HELD_CLOCK.0.load(Ordering::Relaxed), HELD_CLOCK.1.load(Ordering::Relaxed)) }
pub fn search_clock() -> (u64, f64) { use std::sync::atomic::Ordering::Relaxed; (SEARCH_CLOCK.0.load(Relaxed), SEARCH_CLOCK.1.load(Relaxed) as f64 / 1e9) }
pub const LANGUAGE: &str = "cycle 81 rows v4 (sides(owner other); not; atleast; the answers of the search can_keep threatens can_force threatens_force was_can_keep was_threatened (owner)): after rows of FactReader; was_unit was_bear was_may_move; played(owner kind from to); took(owner kind place); leader was_leader (owner kind place); won(owner) drawn() one_reply(owner) can_win(owner); definitions";

/// A DEFINITION: the rows of `head`'s relation are the bindings of `body`. `key` is a hash of its text.
#[derive(Clone, Debug)]
/// `at_least`: Some((n, v)): a row of the head needs at least n values of the placeholder v (see the head of this file).
pub struct Definition { pub head: Lit, pub body: Vec<Lit>, pub at_least: Option<(usize, Sym)>, pub key: String }
impl Definition {
    pub fn new(head: Lit, body: Vec<Lit>) -> Definition { Definition::counted(head, body, None) }
    pub fn counted(head: Lit, body: Vec<Lit>, at_least: Option<(usize, Sym)>) -> Definition { let mut d = Definition { head, body, at_least, key: String::new() }; d.key = cs_rep::sha::sha256_hex(format!("definition v2\n{}", d.text()).as_bytes()); d }
    pub fn text(&self) -> String { format!("{} :- {}{}", lit_text(&self.head), self.at_least.map(|(n, v)| format!("atleast {n} ?{v} : ")).unwrap_or_default(), text_of(&self.body)) }
    /// The rows of the head over an index of rows (see the head of this file). At most `most` rows.
    pub fn rows(&self, idx: &FactIndex, fuse: u64, most: usize) -> Vec<Fact> {
        let mut steps = 0u64;
        let limit = if self.at_least.is_some() { most * 16 } else if self.head.args.is_empty() { 1 } else { most };
        let (found, _) = bindings_fused(&self.body, &Binding::new(), idx, limit, &mut steps, fuse);
        let args_of = |b: &Binding| -> Option<Vec<Sym>> { self.head.args.iter().map(|a| match a { Arg::Const(c) => Some(*c), Arg::Var(v) => b.get(*v) }).collect() };
        let mut by: std::collections::BTreeMap<Vec<Sym>, std::collections::BTreeSet<Sym>> = Default::default();
        for b in &found { if let Some(args) = args_of(b) { let e = by.entry(args).or_default(); if let Some((_, v)) = self.at_least { if let Some(x) = b.get(v) { e.insert(x); } } } }
        let need = self.at_least.map(|x| x.0).unwrap_or(0);
        by.into_iter().filter(|(_, vs)| vs.len() >= need).take(most).map(|(args, _)| Fact { relation: self.head.relation, args }).collect()
    }
}
/// The most rows one definition adds at one option.
const DEFINED_ROWS: usize = 64;

/// The words of the rows made here, as numbers.
#[derive(Clone, Copy)]
struct Words { sides: Sym, unit: Sym, bear: Sym, may_move: Sym, was_unit: Sym, was_bear: Sym, was_may_move: Sym, played: Sym, took: Sym, leader: Sym, was_leader: Sym, won: Sym, drawn: Sym, one_reply: Sym, can_win: Sym, search: [Sym; 6] }
fn words() -> Words { Words { sides: Sym::of(SIDES), unit: Sym::of(UNIT), bear: Sym::of(BEAR), may_move: Sym::of(MAY_MOVE), was_unit: Sym::of(WAS_UNIT), was_bear: Sym::of(WAS_BEAR), was_may_move: Sym::of(WAS_MAY_MOVE), played: Sym::of(PLAYED), took: Sym::of(TOOK), leader: Sym::of(LEADER), was_leader: Sym::of(WAS_LEADER), won: Sym::of(WON), drawn: Sym::of(DRAWN), one_reply: Sym::of(ONE_REPLY), can_win: Sym::of(CAN_WIN), search: SEARCH_ROWS.map(Sym::of) } }

/// What an argument of a row is: an owner, a kind of unit, a place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sort { Owner, Kind, Place }

/// THE BONE `ROWS` (PLAN 85; the table is at the head of `cycle/mod.rs`): ONE SOURCE OF ROWS. The question: what is true of this position, and of this move?
/// A kind writes rows of its own relations and of no other kind's. `RowMaker` asks every kind in the order of `kinds` and joins what they say: for each kind,
/// its rows of the position (made once a decision), then its rows of the move.
/// TO ADD A KIND (the rows of a backward search, rows kept across moves): write a struct, `impl Rows`, and name it in `kinds`. Nothing else names a kind.
pub trait Rows<G: Game + Placed> {
    fn name(&self) -> &'static str;
    /// The relations of it that the proposer may mine, each with the sorts of its arguments (a relation not said here is written but never proposed on).
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)>;
    /// The rows that hold at the decision whatever move is made. `keeper`: the kept graph at the decision.
    fn of_position(&self, _kit: &Kit<G>, _d: &Decision<G>, _keeper: &GraphKeeper) -> Vec<Fact> { vec![] }
    /// The rows of option `i`. `after`: the position after the move. A kind that steps the kept graph steps it back.
    fn of_move(&self, _kit: &Kit<G>, _d: &Decision<G>, _i: usize, _after: &G::State, _keeper: &mut GraphKeeper) -> Vec<Fact> { vec![] }
}

/// KIND: the rows of layer 2's graph of the position AFTER the move, and the unit the game's goal is about (`leader`).
struct BoardAfter { reader: FactReader, w: Words, leader: bool }
impl<G: Game + Placed> Rows<G> for BoardAfter {
    fn name(&self) -> &'static str { "the board after the move" }
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { use Sort::*; vec![(self.w.unit, vec![Owner, Kind, Place]), (self.w.leader, vec![Owner, Kind, Place]), (self.w.bear, vec![Owner, Kind, Place, Place]), (self.w.may_move, vec![Owner, Kind, Place, Place])] }
    fn of_move(&self, kit: &Kit<G>, _d: &Decision<G>, _i: usize, after: &G::State, keeper: &mut GraphKeeper) -> Vec<Fact> {
        let w = self.w;
        keeper.make(&kit.st, &kit.game, after);
        let mut rows = self.reader.rows(keeper.live());
        keeper.undo();
        if self.leader { if let Some(k) = kit.leader { let more: Vec<Fact> = rows.iter().filter(|f| f.relation == w.unit && f.args[1] == k).map(|f| Fact { relation: w.leader, args: f.args.clone() }).collect(); rows.extend(more); } }
        rows
    }
}

/// KIND: the rows of layer 2's graph of the position BEFORE the move, their relation renamed (`was_*`).
struct BoardBefore { reader: FactReader, w: Words, was_leader: bool }
impl<G: Game + Placed> Rows<G> for BoardBefore {
    fn name(&self) -> &'static str { "the board before the move" }
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { use Sort::*; vec![(self.w.was_unit, vec![Owner, Kind, Place]), (self.w.was_leader, vec![Owner, Kind, Place]), (self.w.was_bear, vec![Owner, Kind, Place, Place]), (self.w.was_may_move, vec![Owner, Kind, Place, Place])] }
    fn of_position(&self, kit: &Kit<G>, _d: &Decision<G>, keeper: &GraphKeeper) -> Vec<Fact> {
        let w = self.w;
        let mut before = vec![];
        for f in self.reader.rows(keeper.live()) {
            let r = if f.relation == w.unit { w.was_unit } else if f.relation == w.bear { w.was_bear } else if f.relation == w.may_move { w.was_may_move } else { continue };
            if self.was_leader && r == w.was_unit && Some(f.args[1]) == kit.leader { before.push(Fact { relation: w.was_leader, args: f.args.clone() }); }
            before.push(Fact { relation: r, args: f.args });
        }
        before
    }
}

/// KIND: the move itself: `sides`, `played`, `took`.
struct TheMove { w: Words, sides: bool, played: bool, took: bool }
impl<G: Game + Placed> Rows<G> for TheMove {
    fn name(&self) -> &'static str { "the move" }
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { use Sort::*; vec![(self.w.played, vec![Owner, Kind, Place, Place]), (self.w.took, vec![Owner, Kind, Place])] }
    fn of_move(&self, kit: &Kit<G>, d: &Decision<G>, i: usize, _after: &G::State, _keeper: &mut GraphKeeper) -> Vec<Fact> {
        let (g, w, m) = (&kit.game, self.w, &d.moves[i]);
        let names = &kit.st.board().names;
        let mut rows = vec![];
        if self.sides { let me = g.turn(&d.state); for (r, name) in names.role_syms().iter().enumerate() { if r != me { rows.push(Fact { relation: w.sides, args: vec![names.role_syms()[me], *name] }); } } }
        if self.played || self.took {
            let me = g.turn(&d.state);
            let (from, to) = g.move_ends(&d.state, m);
            let (kind, taken) = g.move_info(&d.state, m);
            if self.played { rows.push(Fact { relation: w.played, args: vec![names.role_syms()[me], names.kind_syms()[kind as usize], names.place_syms()[from as usize], names.place_syms()[to as usize]] }); }
            if let (true, Some(k)) = (self.took, taken) {
                // whose unit it was: the game says who loses a unit by the move; the kind and the place are the board's own numbers
                if let Some((owner, _)) = g.captured(&d.state, m).first() { rows.push(Fact { relation: w.took, args: vec![names.role_syms()[*owner], names.kind_syms()[k as usize], names.place_syms()[to as usize]] }); }
            }
        }
        rows
    }
}

/// The side with the greatest goal at an ended state, if one has it alone.
fn winner(o: &[i64]) -> Option<usize> { let top = *o.iter().max()?; let mut it = o.iter().enumerate().filter(|x| *x.1 == top); let first = it.next()?; if it.next().is_none() { Some(first.0) } else { None } }

/// KIND: the rules of the game as rows: how the move ends the game, and what the side to move after it may do.
struct TheRules { w: Words, ended: bool, one_reply: bool, can_win: bool }
impl<G: Game + Placed> Rows<G> for TheRules {
    fn name(&self) -> &'static str { "the rules of the game" }
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { use Sort::*; vec![(self.w.won, vec![Owner]), (self.w.one_reply, vec![Owner]), (self.w.can_win, vec![Owner]), (self.w.drawn, vec![])] }
    fn of_move(&self, kit: &Kit<G>, _d: &Decision<G>, _i: usize, after: &G::State, _keeper: &mut GraphKeeper) -> Vec<Fact> {
        let (g, w) = (&kit.game, self.w);
        let names = &kit.st.board().names;
        let mut rows = vec![];
        if self.ended || self.one_reply || self.can_win {
            match g.outcome(after) {
                Some(o) => if self.ended { match winner(&o) { Some(r) => rows.push(Fact { relation: w.won, args: vec![names.role_syms()[r]] }), None => rows.push(Fact { relation: w.drawn, args: vec![] }) } },
                None => if self.one_reply || self.can_win {
                    let them = g.turn(after);
                    let replies = g.moves(after);
                    if self.one_reply && replies.len() == 1 { rows.push(Fact { relation: w.one_reply, args: vec![names.role_syms()[them]] }); }
                    if self.can_win && replies.iter().any(|r| g.outcome(&g.apply(after, r)).is_some_and(|o| winner(&o) == Some(them))) { rows.push(Fact { relation: w.can_win, args: vec![names.role_syms()[them]] }); }
                }
            }
        }
        rows
    }
}

/// KIND: the answers of the search as rows (plan 84), asked of the position before the move (`before`: `was_can_keep`, `was_threatened`) or of the position
/// after it (`can_keep`, `threatens`, `can_force`, `threatens_force`). Two of this kind stand in `kinds`, one for each, so that the rows keep their order.
/// PLAN 87, AN ANSWER HELD AS A FACT OF A POSITION: `held` keeps what the trees answered (`cs_tactics::reacher::Known`, by position, order and plies) for the
/// length of ONE DECISION (`of_position` starts a decision and empties it), so every option of the decision and every question of an option reads an answer met
/// again from it. An answer is a function of the position, so the rows are the same as asked afresh, but for a question the fuse stopped: with answers held
/// fewer positions are made, and the fuse stops fewer. None: every answer is asked afresh (kept for the measure of what holding saves).
struct Answers { w: Words, before: bool, wants: [bool; 6], keeps: super::line::TakesAUnitAndKeepsIt, order_fuse: u64, held: Option<Mutex<cs_tactics::reacher::Known>> }
impl Answers {
    fn clock(t: std::time::Instant) { use std::sync::atomic::Ordering::Relaxed; SEARCH_CLOCK.0.fetch_add(1, Relaxed); SEARCH_CLOCK.1.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); }
    /// The tree of order 0: the side to move at `s` has a move that takes a unit and keeps it.
    fn keeps_at_once<G: Game + Placed>(&self, kit: &Kit<G>, s: &G::State) -> bool {
        use super::line::Goal;
        let Some(held) = &self.held else { return kit.game.moves(s).iter().any(|m| self.keeps.reached(kit, s, m)) };
        let key = (kit.game.key(s), 0, 1);
        if let Some(v) = held.lock().unwrap().get(&key) { HELD_CLOCK.1.fetch_add(1, Ordering::Relaxed); return *v; }
        HELD_CLOCK.0.fetch_add(1, Ordering::Relaxed);
        let v = kit.game.moves(s).iter().any(|m| self.keeps.reached(kit, s, m));
        held.lock().unwrap().insert(key, v);
        v
    }
    /// The side to move at `s` has a tree of order 0 or 1, to 3 plies, with value 1 (the fuse: no).
    fn forces<G: Game + Placed>(&self, kit: &Kit<G>, s: &G::State) -> bool {
        use super::line::Goal;
        let goal = |x: &G::State, m: &G::Move| self.keeps.reached(kit, x, m);
        let mut trees = cs_tactics::reacher::Trees::new(&kit.game, &goal, kit.game.turn(s), self.order_fuse);
        let Some(held) = &self.held else { return trees.below(2, s, 3) == Some(true) };
        trees = trees.holding(std::mem::take(&mut *held.lock().unwrap()));
        let v = trees.below(2, s, 3) == Some(true);
        *held.lock().unwrap() = trees.into_known();
        v
    }
}
impl<G: Game + Placed> Rows<G> for Answers {
    fn name(&self) -> &'static str { if self.before { "the answers of the search before the move" } else { "the answers of the search after the move" } }
    fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { let of = if self.before { &self.w.search[4..] } else { &self.w.search[..4] }; of.iter().map(|s| (*s, vec![Sort::Owner])).collect() }
    fn of_position(&self, kit: &Kit<G>, d: &Decision<G>, _keeper: &GraphKeeper) -> Vec<Fact> {
        let w = self.w;
        let mut rows = vec![];
        if let Some(held) = &self.held { held.lock().unwrap().clear(); }
        if self.before && (self.wants[4] || self.wants[5]) {
            let t = std::time::Instant::now();
            let (g, me) = (&kit.game, kit.game.turn(&d.state));
            let me_sym = kit.st.board().names.role_syms()[me];
            if self.wants[4] && self.keeps_at_once(kit, &d.state) { rows.push(Fact { relation: w.search[4], args: vec![me_sym] }); }
            if self.wants[5] && g.pass(&d.state).is_none_or(|p| self.keeps_at_once(kit, &p)) { rows.push(Fact { relation: w.search[5], args: vec![me_sym] }); }
            Self::clock(t);
        }
        rows
    }
    fn of_move(&self, kit: &Kit<G>, d: &Decision<G>, _i: usize, after: &G::State, _keeper: &mut GraphKeeper) -> Vec<Fact> {
        let (g, w) = (&kit.game, self.w);
        let names = &kit.st.board().names;
        let mut rows = vec![];
        if !self.before && self.wants[..4].iter().any(|x| *x) && g.outcome(after).is_none() {
            let t = std::time::Instant::now();
            let (me, them) = (names.role_syms()[g.turn(&d.state)], names.role_syms()[g.turn(after)]);
            let passed = g.pass(after);
            if self.wants[0] && self.keeps_at_once(kit, after) { rows.push(Fact { relation: w.search[0], args: vec![them] }); }
            if self.wants[1] && passed.as_ref().is_none_or(|p| self.keeps_at_once(kit, p)) { rows.push(Fact { relation: w.search[1], args: vec![me] }); }
            if self.wants[2] && self.forces(kit, after) { rows.push(Fact { relation: w.search[2], args: vec![them] }); }
            if self.wants[3] && passed.as_ref().is_none_or(|p| self.forces(kit, p)) { rows.push(Fact { relation: w.search[3], args: vec![me] }); }
            Self::clock(t);
        }
        rows
    }
}

/// THE KINDS OF ROWS IN FORCE, in the order their rows are joined. `need`: with the literals some reader will ask, each kind makes only the rows one of them
/// could unify with; None: every row. THIS LIST IS THE ONE PLACE A KIND OF ROWS IS NAMED.
pub fn kinds<G: Game + Placed>(kit: &Kit<G>, need: Option<&[Lit]>) -> Vec<Box<dyn Rows<G>>> { kinds_holding(kit, need, true) }
/// `held`: whether the answers of the search are held for the length of a decision (see `Answers`); false only for the measure of what holding saves.
pub fn kinds_holding<G: Game + Placed>(kit: &Kit<G>, need: Option<&[Lit]>, held: bool) -> Vec<Box<dyn Rows<G>>> {
    let w = words();
    let board = kit.st.board();
    let has = |r: Sym| need.is_none_or(|n| n.iter().any(|l| l.relation == r));
    let (after, before) = match need {
        None => (FactReader::new(board, None), FactReader::new(board, None)),
        Some(n) => {
            // a leader row is read off the unit rows, so a body that names the leader needs every unit row
            let mut after: Vec<Lit> = n.iter().filter(|l| !l.is_differ()).cloned().collect();
            let mut before: Vec<Lit> = n.iter().filter_map(|l| { let r = if l.relation == w.was_unit { w.unit } else if l.relation == w.was_bear { w.bear } else if l.relation == w.was_may_move { w.may_move } else { return None }; Some(Lit { neg: l.neg, relation: r, args: l.args.clone() }) }).collect();
            let any_unit = Lit { neg: false, relation: w.unit, args: vec![Arg::Var(Sym::of("o")), Arg::Var(Sym::of("k")), Arg::Var(Sym::of("p"))] };
            if has(w.leader) { after.push(any_unit.clone()); }
            if has(w.was_leader) { before.push(any_unit); }
            (FactReader::new(board, Some(&after)), FactReader::new(board, Some(&before)))
        }
    };
    let wants = w.search.map(has);
    let answers = |before: bool| Answers { w, before, wants, keeps: super::line::TakesAUnitAndKeepsIt::by_worth(kit.worth.clone()), order_fuse: super::limits::Limits::default().line_order_fuse, held: held.then(Default::default) };
    vec![
        Box::new(BoardAfter { reader: after, w, leader: has(w.leader) }),
        Box::new(BoardBefore { reader: before, w, was_leader: has(w.was_leader) }),
        Box::new(answers(true)),
        Box::new(TheMove { w, sides: has(w.sides), played: has(w.played), took: has(w.took) }),
        Box::new(TheRules { w, ended: has(w.won) || has(w.drawn), one_reply: has(w.one_reply), can_win: has(w.can_win) }),
        Box::new(answers(false)),
    ]
}

/// The maker of the rows of options: it asks every kind of `kinds`, then adds the rows of the definitions. With a body, only the rows some literal of it (or
/// of a definition it stands on) could unify with are made.
pub struct RowMaker<'k, G: Game + Placed> { kit: &'k Kit<G>, kinds: Vec<Box<dyn Rows<G>>>, defs: Vec<Definition>, fuse: u64 }

/// What is shared by the options of one decision: the kept graph at the decision and, kind by kind, the rows of the position.
pub struct AtDecision { keeper: GraphKeeper, shared: Vec<Vec<Fact>> }

impl<'k, G: Game + Placed> RowMaker<'k, G> {
    /// `defs`: the definitions in force, in their order. `fuse`: the rows one matching of a definition may examine.
    pub fn new(kit: &'k Kit<G>, body: Option<&[Lit]>, defs: &[Definition], fuse: u64) -> Self { RowMaker::holding(kit, body, defs, fuse, true) }
    /// As `new`; `held` false asks every answer of the search afresh (for the measure of what holding saves).
    pub fn holding(kit: &'k Kit<G>, body: Option<&[Lit]>, defs: &[Definition], fuse: u64, held: bool) -> Self {
        match body {
            None => RowMaker { kit, kinds: kinds_holding(kit, None, held), defs: defs.to_vec(), fuse },
            Some(b) => {
                // the literals that are needed: the body's, and those of every definition it stands on (the later definitions first, for they may stand on earlier ones)
                let mut need: Vec<Lit> = b.to_vec();
                let mut used = vec![];
                for d in defs.iter().rev() { if need.iter().any(|l| l.relation == d.head.relation) { need.extend(d.body.iter().cloned()); used.push(d.clone()); } }
                used.reverse();
                RowMaker { kit, kinds: kinds_holding(kit, Some(&need), held), defs: used, fuse }
            }
        }
    }

    /// The relations the proposer may mine, with their sorts, as the kinds in force say them.
    pub fn mined(&self) -> Vec<(Sym, Vec<Sort>)> { self.kinds.iter().flat_map(|k| k.mined()).collect() }
    /// The names of the kinds in force, in their order.
    pub fn kinds_named(&self) -> Vec<&'static str> { self.kinds.iter().map(|k| k.name()).collect() }

    pub fn at(&self, d: &Decision<G>) -> AtDecision {
        let keeper = GraphKeeper::new(&self.kit.st, &self.kit.game, &d.state);
        let shared = self.kinds.iter().map(|k| k.of_position(self.kit, d, &keeper)).collect();
        AtDecision { keeper, shared }
    }

    /// The rows of option `i` of the decision (see the head): kind by kind its rows of the position and of the move, then the definitions.
    pub fn option(&self, at: &mut AtDecision, d: &Decision<G>, i: usize) -> Vec<Fact> {
        let after = self.kit.game.apply(&d.state, &d.moves[i]);
        let mut rows = vec![];
        for (k, kind) in self.kinds.iter().enumerate() {
            rows.extend(at.shared[k].iter().cloned());
            rows.extend(kind.of_move(self.kit, d, i, &after, &mut at.keeper));
        }
        // the definitions, in their order: each adds the rows of its head
        for def in &self.defs { let more = def.rows(&FactIndex::new(&rows), self.fuse, DEFINED_ROWS); rows.extend(more); }
        rows
    }
}

/// Whether the body has a binding over the rows. `cut` is counted where the matcher's fuse stopped a matching (read as no binding).
pub fn holds(body: &[Lit], idx: &FactIndex, fuse: u64, cut: &mut u64) -> bool {
    let mut steps = 0u64;
    let (found, truncated) = bindings_fused(body, &Binding::new(), idx, 1, &mut steps, fuse);
    if found.is_empty() && truncated { *cut += 1; }
    !found.is_empty()
}

pub fn lit_text(l: &Lit) -> String { format!("{}{}({})", if l.neg { "not " } else { "" }, l.relation, l.args.iter().map(Arg::text).collect::<Vec<_>>().join(" ")) }
pub fn text_of(body: &[Lit]) -> String { body.iter().map(lit_text).collect::<Vec<_>>().join(" & ") }
pub fn key_of(body: &[Lit]) -> String { cs_rep::sha::sha256_hex(format!("pattern fact v1\n{LANGUAGE}\n{}", text_of(body)).as_bytes()) }

/// What the reading passes cost so far.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReadClock { pub passes: u64, pub facts: u64, pub seconds: f64, pub cut: u64 }

/// THE ONE MEMORY OF WHAT EVERY FACT MARKS: for a fact's key, a bit an option of the corpus.
pub struct Readings<G: Game> { pub corpus: Arc<Corpus<G>>, make: MakeKit<G>, pub threads: usize, pub limits: Limits, bits: RwLock<HashMap<String, Arc<Vec<u64>>>>, clock: Mutex<ReadClock>, defs: RwLock<Vec<Definition>> }

impl<G: Game + Placed + 'static> Readings<G> where G::State: Send + Sync, G::Move: Send + Sync {
    pub fn new(corpus: Arc<Corpus<G>>, make: MakeKit<G>, threads: usize, limits: Limits) -> Arc<Self> {
        Arc::new(Readings { corpus, make, threads: threads.max(1), limits, bits: RwLock::new(HashMap::new()), clock: Mutex::new(ReadClock::default()), defs: RwLock::new(vec![]) })
    }
    pub fn clock(&self) -> ReadClock { *self.clock.lock().unwrap() }
    pub fn kit(&self) -> Kit<G> { (self.make)() }
    /// The definitions in force, in their order. A definition is only ever added at the end, so what was read before it stays true.
    pub fn definitions(&self) -> Vec<Definition> { self.defs.read().unwrap().clone() }
    pub fn define(&self, d: Definition) { let mut v = self.defs.write().unwrap(); if !v.iter().any(|x| x.key == d.key) { v.push(d); } }

    /// One pass over every decision of the corpus, on all threads, for those of the facts not read yet.
    pub fn ensure(&self, facts: &[(String, Vec<Lit>)]) {
        let todo: Vec<&(String, Vec<Lit>)> = { let have = self.bits.read().unwrap(); let mut seen = std::collections::HashSet::new(); facts.iter().filter(|f| !have.contains_key(&f.0) && seen.insert(f.0.clone())).collect() };
        if todo.is_empty() { return; }
        let t0 = std::time::Instant::now();
        let union: Vec<Lit> = todo.iter().flat_map(|f| f.1.iter().cloned()).collect();
        let words = self.corpus.options.div_ceil(64);
        let defs = self.definitions();
        let next = AtomicUsize::new(0);
        let n = self.corpus.decisions.len();
        let parts: Vec<(Vec<Vec<u64>>, u64)> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..self.threads).map(|_| sc.spawn(|| {
                let kit = (self.make)();
                let maker = RowMaker::new(&kit, Some(&union), &defs, self.limits.match_fuse);
                let mut out = vec![vec![0u64; words]; todo.len()];
                let mut cut = 0u64;
                loop {
                    let from = next.fetch_add(16, Ordering::Relaxed);
                    if from >= n { break; }
                    for d in &self.corpus.decisions[from..(from + 16).min(n)] {
                        let mut at = maker.at(d);
                        for i in 0..d.moves.len() {
                            let idx = FactIndex::from_facts(maker.option(&mut at, d, i));
                            for (k, f) in todo.iter().enumerate() { if holds(&f.1, &idx, self.limits.match_fuse, &mut cut) { let o = d.first + i; out[k][o / 64] |= 1 << (o % 64); } }
                        }
                    }
                }
                (out, cut)
            })).collect();
            handles.into_iter().map(|h| h.join().expect("a reading thread")).collect()
        });
        let mut have = self.bits.write().unwrap();
        let mut cut = 0;
        for (k, f) in todo.iter().enumerate() {
            let mut all = vec![0u64; words];
            for p in &parts { for (a, b) in all.iter_mut().zip(&p.0[k]) { *a |= *b; } }
            have.insert(f.0.clone(), Arc::new(all));
        }
        for p in &parts { cut += p.1; }
        let mut c = self.clock.lock().unwrap();
        c.passes += 1; c.facts += todo.len() as u64; c.seconds += t0.elapsed().as_secs_f64(); c.cut += cut;
    }

    /// PLAN 87, WHAT THE FACTS BOUND TO (the source of `student::Seen::bound`). For each option of `decisions` (in their order, the options in theirs): for each
    /// body (by its index) that has a binding there, up to `most` bindings; of each binding the pairs (placeholder, value) whose value is one of `keep(kit)`
    /// (the kinds of unit, the places, as the caller says), in the order of the placeholders' text; no instance twice on one option. One pass on all cores.
    pub fn instances(&self, decisions: &[u32], bodies: &[Vec<Lit>], keep: &(dyn Fn(&Kit<G>) -> Vec<Sym> + Sync), most: usize) -> Vec<Vec<(u16, Vec<(Sym, Sym)>)>> {
        let union: Vec<Lit> = bodies.iter().flat_map(|b| b.iter().cloned()).collect();
        let defs = self.definitions();
        let next = AtomicUsize::new(0);
        let n = decisions.len();
        let mut parts: Vec<(usize, Vec<Vec<(u16, Vec<(Sym, Sym)>)>>)> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..self.threads).map(|_| sc.spawn(|| {
                let kit = (self.make)();
                let kept = keep(&kit);
                let maker = RowMaker::new(&kit, Some(&union), &defs, self.limits.match_fuse);
                let mut out = vec![];
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= n { break; }
                    let d = &self.corpus.decisions[decisions[k] as usize];
                    let mut at = maker.at(d);
                    let mut of_decision = Vec::with_capacity(d.moves.len());
                    for i in 0..d.moves.len() {
                        let idx = FactIndex::from_facts(maker.option(&mut at, d, i));
                        let mut here: Vec<(u16, Vec<(Sym, Sym)>)> = vec![];
                        for (f, body) in bodies.iter().enumerate() {
                            let mut steps = 0u64;
                            for b in bindings_fused(body, &Binding::new(), &idx, most, &mut steps, self.limits.match_fuse).0 {
                                let inst = (f as u16, b.iter().filter(|(_, v)| kept.contains(v)).collect::<Vec<_>>());
                                if !here.contains(&inst) { here.push(inst); }
                            }
                        }
                        of_decision.push(here);
                    }
                    out.push((k, of_decision));
                }
                out
            })).collect();
            handles.into_iter().flat_map(|h| h.join().expect("a reading thread")).collect()
        });
        parts.sort_by_key(|p| p.0);
        parts.into_iter().flat_map(|p| p.1).collect()
    }

    pub fn bits(&self, key: &str, body: &[Lit]) -> Arc<Vec<u64>> {
        if let Some(b) = self.bits.read().unwrap().get(key) { return b.clone(); }
        self.ensure(&[(key.to_string(), body.to_vec())]);
        self.bits.read().unwrap().get(key).expect("read just now").clone()
    }
}

/// A CANDIDATE FACT: a body of literals over the rows of an option.
pub struct PatternFact<G: Game> { pub body: Vec<Lit>, pub text: String, pub key: String, readings: Arc<Readings<G>>, mine: OnceLock<Arc<Vec<u64>>> }

impl<G: Game + Placed + 'static> PatternFact<G> where G::State: Send + Sync, G::Move: Send + Sync {
    pub fn new(body: Vec<Lit>, readings: &Arc<Readings<G>>) -> Self { PatternFact { text: text_of(&body), key: key_of(&body), body, readings: readings.clone(), mine: OnceLock::new() } }
    fn my_bits(&self) -> &Arc<Vec<u64>> { self.mine.get_or_init(|| self.readings.bits(&self.key, &self.body)) }
    /// Whether it marks option `o` (a number among all options of the corpus).
    pub fn marks(&self, o: usize) -> bool { self.my_bits()[o / 64] >> (o % 64) & 1 == 1 }
}

impl<G: Game + Placed + 'static> Candidate<Spot> for PatternFact<G> where G::State: Send + Sync, G::Move: Send + Sync {
    fn name(&self) -> String { self.text.clone() }
    fn key(&self) -> String { self.key.clone() }
    /// The fact language, and the definitions its body names (a kept fact it stands on is one of them).
    fn rests_on(&self) -> Vec<String> { let mut v = vec![cs_rep::sha::sha256_hex(LANGUAGE.as_bytes())]; v.extend(self.readings.definitions().into_iter().filter(|d| self.body.iter().any(|l| l.relation == d.head.relation)).map(|d| d.key)); v }
    fn read(&self, spot: &Spot) -> Result<Reading, String> {
        let d = self.readings.corpus.decisions.get(spot.decision as usize).ok_or_else(|| format!("no decision {}", spot.decision))?;
        match spot.option {
            Some(i) => { if i as usize >= d.moves.len() { return Err(format!("decision {} has no option {i}", spot.decision)); } Ok(if self.marks(d.first + i as usize) { Reading::Value(1) } else { Reading::Absent }) }
            None => {
                let n = d.moves.len();
                let marked = (0..n).filter(|i| self.marks(d.first + i)).count();
                if marked == 0 || marked == n { return Ok(Reading::Absent); }
                // the marking, turned so that the first option is unmarked: a marking and its complement give one hash
                let turn = self.marks(d.first);
                let mut h: u64 = 0xcbf29ce484222325;
                for i in 0..n { h ^= (self.marks(d.first + i) != turn) as u64 + 1; h = h.wrapping_mul(0x100000001b3); }
                Ok(Reading::Value((h >> 1) as i64))
            }
        }
    }
}
