//! PLAN 81 pieces 2 and 4, THE FACT LANGUAGE OF A MOVE AND A CANDIDATE IN IT (SYSTEM_SPEC 9, THE WHOLE CYCLE). Game-free: the rows are layer 2's
//! (`cs_game::graph_facts::FactReader`), the literals are the lemma language's (`cs_rep::lemma::Lit`), the binding is layer 0's matcher.
//! THE ROWS OF ONE OPTION (one legal move of a decision), all in the words of the layers:
//!   the rows of the position AFTER the move as `FactReader` gives them (`unit`, `bear`, `may_move`, `tempo`, and the static ones);
//!   the rows of the position BEFORE it, their relation renamed: `was_unit`, `was_bear`, `was_may_move`;
//!   `played(owner kind from to)` the move itself, and `took(owner kind place)` the unit it takes, if any.
//! A FACT is a body of literals over these rows. It MARKS an option when the body has a binding there.
//! INTERFACE.
//!   `RowMaker::new(kit, Some(body) | None)`; `at(decision) -> AtDecision`; `option(&mut at, decision, i) -> Vec<Fact>`.
//!   `Readings::new(corpus, make, threads, limits)`; `ensure(&[(key, body)])` one pass over the corpus on all cores for the facts not yet read;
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
pub const LANGUAGE: &str = "cycle 81 rows v1: after rows of FactReader; was_unit was_bear was_may_move; played(owner kind from to); took(owner kind place)";

/// The words of the rows made here, as numbers.
#[derive(Clone, Copy)]
struct Words { unit: Sym, bear: Sym, may_move: Sym, was_unit: Sym, was_bear: Sym, was_may_move: Sym, played: Sym, took: Sym }
fn words() -> Words { Words { unit: Sym::of(UNIT), bear: Sym::of(BEAR), may_move: Sym::of(MAY_MOVE), was_unit: Sym::of(WAS_UNIT), was_bear: Sym::of(WAS_BEAR), was_may_move: Sym::of(WAS_MAY_MOVE), played: Sym::of(PLAYED), took: Sym::of(TOOK) } }

/// The maker of the rows of options. With a body, only the rows some literal of it could unify with are made (the bindings are the same as over every row).
pub struct RowMaker<'k, G: Game + Placed> { kit: &'k Kit<G>, after: FactReader, before: FactReader, w: Words, wants_played: bool, wants_took: bool }

/// What is shared by the options of one decision: the kept graph at the decision and the rows before the move.
pub struct AtDecision { keeper: GraphKeeper, before: Vec<Fact> }

impl<'k, G: Game + Placed> RowMaker<'k, G> {
    pub fn new(kit: &'k Kit<G>, body: Option<&[Lit]>) -> Self {
        let w = words();
        let board = kit.st.board();
        match body {
            None => RowMaker { kit, after: FactReader::new(board, None), before: FactReader::new(board, None), w, wants_played: true, wants_took: true },
            Some(b) => {
                let was = |l: &Lit| if l.relation == w.was_unit { Some(w.unit) } else if l.relation == w.was_bear { Some(w.bear) } else if l.relation == w.was_may_move { Some(w.may_move) } else { None };
                let before: Vec<Lit> = b.iter().filter_map(|l| was(l).map(|r| Lit { neg: l.neg, relation: r, args: l.args.clone() })).collect();
                let after: Vec<Lit> = b.iter().filter(|l| was(l).is_none() && !l.is_differ() && l.relation != w.played && l.relation != w.took).cloned().collect();
                RowMaker { kit, after: FactReader::new(board, Some(&after)), before: FactReader::new(board, Some(&before)), w, wants_played: b.iter().any(|l| l.relation == w.played), wants_took: b.iter().any(|l| l.relation == w.took) }
            }
        }
    }

    pub fn at(&self, d: &Decision<G>) -> AtDecision {
        let keeper = GraphKeeper::new(&self.kit.st, &self.kit.game, &d.state);
        let w = self.w;
        let before = self.before.rows(keeper.live()).into_iter().filter_map(|f| {
            let r = if f.relation == w.unit { w.was_unit } else if f.relation == w.bear { w.was_bear } else if f.relation == w.may_move { w.was_may_move } else { return None };
            Some(Fact { relation: r, args: f.args })
        }).collect();
        AtDecision { keeper, before }
    }

    /// The rows of option `i` of the decision (see the head). The kept graph is stepped to the position after the move and stepped back.
    pub fn option(&self, at: &mut AtDecision, d: &Decision<G>, i: usize) -> Vec<Fact> {
        let (g, st) = (&self.kit.game, &self.kit.st);
        let m = &d.moves[i];
        let after = g.apply(&d.state, m);
        at.keeper.make(st, g, &after);
        let mut rows = self.after.rows(at.keeper.live());
        at.keeper.undo();
        rows.extend(at.before.iter().cloned());
        let names = &st.board().names;
        if self.wants_played || self.wants_took {
            let me = g.turn(&d.state);
            let (from, to) = g.move_ends(&d.state, m);
            let (kind, taken) = g.move_info(&d.state, m);
            if self.wants_played { rows.push(Fact { relation: self.w.played, args: vec![names.role_syms()[me], names.kind_syms()[kind as usize], names.place_syms()[from as usize], names.place_syms()[to as usize]] }); }
            if let (true, Some(k)) = (self.wants_took, taken) {
                // whose unit it was: the game says who loses a unit by the move; the kind and the place are the board's own numbers
                if let Some((owner, _)) = g.captured(&d.state, m).first() { rows.push(Fact { relation: self.w.took, args: vec![names.role_syms()[*owner], names.kind_syms()[k as usize], names.place_syms()[to as usize]] }); }
            }
        }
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
pub struct Readings<G: Game> { pub corpus: Arc<Corpus<G>>, make: MakeKit<G>, pub threads: usize, pub limits: Limits, bits: RwLock<HashMap<String, Arc<Vec<u64>>>>, clock: Mutex<ReadClock> }

impl<G: Game + Placed + 'static> Readings<G> where G::State: Send + Sync, G::Move: Send + Sync {
    pub fn new(corpus: Arc<Corpus<G>>, make: MakeKit<G>, threads: usize, limits: Limits) -> Arc<Self> {
        Arc::new(Readings { corpus, make, threads: threads.max(1), limits, bits: RwLock::new(HashMap::new()), clock: Mutex::new(ReadClock::default()) })
    }
    pub fn clock(&self) -> ReadClock { *self.clock.lock().unwrap() }
    pub fn kit(&self) -> Kit<G> { (self.make)() }

    /// One pass over every decision of the corpus, on all threads, for those of the facts not read yet.
    pub fn ensure(&self, facts: &[(String, Vec<Lit>)]) {
        let todo: Vec<&(String, Vec<Lit>)> = { let have = self.bits.read().unwrap(); let mut seen = std::collections::HashSet::new(); facts.iter().filter(|f| !have.contains_key(&f.0) && seen.insert(f.0.clone())).collect() };
        if todo.is_empty() { return; }
        let t0 = std::time::Instant::now();
        let union: Vec<Lit> = todo.iter().flat_map(|f| f.1.iter().cloned()).collect();
        let words = self.corpus.options.div_ceil(64);
        let next = AtomicUsize::new(0);
        let n = self.corpus.decisions.len();
        let parts: Vec<(Vec<Vec<u64>>, u64)> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..self.threads).map(|_| sc.spawn(|| {
                let kit = (self.make)();
                let maker = RowMaker::new(&kit, Some(&union));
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
    fn rests_on(&self) -> Vec<String> { vec![cs_rep::sha::sha256_hex(LANGUAGE.as_bytes()), self.readings.corpus.key.clone()] }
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
