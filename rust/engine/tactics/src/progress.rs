//! PLAN 79.71 PART D, LAYER 4: THE END AS A FORMULA, ITS PROGRESS READ FROM ITS FORM, ITS PROJECTION FOR THE SPIRAL (SYSTEM_SPEC 11 blocks "The progress of a subgoal is read from the form of the goal", "The reading under a need is a means-ends search over defects"; ledger rows 70, 74; piece: tactical
//! reasoner). Game-free. Everything is said through the lower layers' interfaces: the end is a `cs_base::logic::Formula` over layer 1's rows (`FactReader` through `FactIndex`, as `need.rs` reads them); the other side's goal is that formula negated by the Formula's own `Not`; the line's history of projections is
//! `cs_rep::history::Seen` (layer 1's count of keys met).
//!
//! INTERFACE (written before the body).
//!   `end_formula(rows) -> Formula`                  the end: an `And` of its rows (the lacks that must hold, the kept rows, the row that the leader stands where the end puts it).
//!   `mirror(&Formula) -> Formula`                   the other side's goal: `Not` of the end (the Formula's own constructor; no second structure).
//!   `index_of(game, board, state, &Formula) -> FactIndex`   layer 1's rows at a position, restricted to what the formula's literals read.
//!   `row_true(&Lit, &FactIndex) -> bool`, `formula_true(&Formula, &FactIndex) -> bool`   a row and a formula read by layer 0 (`holds`).
//!   `progress(&Formula, &FactIndex) -> f64`         between 0 and 1, FROM THE FORM ONLY: a row is 0 or 1; `And` the share of its parts' progress; `Or` and `Some` the best branch; `Every` the share of the members of the set; `AtLeast` the count over the number (members holding, over `count`, at most 1);
//!                                                   `Not` is one minus the progress of what it negates (the mirror: the side that wants the draw). Nothing written for a goal.
//!   `falsifiers(&Formula) -> Vec<Lit>`              the rows whose failing makes the formula fail (every row of an `And`, recursively; an `Or` only where one branch is left; a `Not` none): the rows the other side's reading asks its means of making false.
//!   `Projection { key, rows }`, `project(game, board, state, &Formula) -> Projection`   the state projected on what the formula reads: for each row of the formula its truth and the units its binding names (who bears), the units standing on the places the rows name, and whose move it is, as one key. A projection met again on a line is a SPIRAL (`Line`).
//!   `Line`                                          the projections along one line of the plan tree: `Seen` of layer 1, `enter(key) -> bool` (true where the key was met before on this line: a spiral), `leave(key)`.
//!   Called by: tactics/src/plantree.rs, tactics/src/joint.rs, the print driver. Nothing in the wake calls it.
pub use cs_base::logic::{falsifiers, lits_of, progress, subst};
use cs_base::logic::{answers, holds, Binding, FactIndex, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::lemma::{Arg, Lit};
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

/// The end as an `And` of its rows.
pub fn end_formula(rows: &[Lit]) -> Formula { Formula::And(rows.iter().cloned().map(Formula::Lit).collect()) }

/// The other side's goal: the end negated, by the Formula's own `Not`.
pub fn mirror(f: &Formula) -> Formula { Formula::Not(Box::new(f.clone())) }

/// Layer 1's rows at a position, as far as the formula's literals read them.
pub fn index_of<G: Game + Placed>(game: &G, board: &Static, state: &G::State, f: &Formula) -> FactIndex {
    let keeper = GraphKeeper::new(board, game, state);
    let rows = FactReader::new(board.board(), Some(&lits_of(f))).rows(keeper.live());
    FactIndex::new(&rows)
}

pub fn row_true(l: &Lit, idx: &FactIndex) -> bool { holds(&Formula::Lit(l.clone()), &Binding::new(), idx).unwrap_or(false) }

pub fn formula_true(f: &Formula, idx: &FactIndex) -> bool { holds(f, &Binding::new(), idx).unwrap_or(false) }

/// The rows the other side must make false to reach ITS goal, the mirror of the end (`Not` of the end's formula): read from the form of the negated formula, so that the other side's goal is the end's formula and nothing written beside it.
pub fn made_false_by(mirror_goal: &Formula) -> Vec<Lit> { match mirror_goal { Formula::Not(f) => falsifiers(f), _ => vec![] } }

/// The state projected on what a formula reads (see the header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Projection { pub key: u64, pub rows: Vec<bool> }

pub fn project<G: Game + Placed>(game: &G, board: &Static, state: &G::State, f: &Formula) -> Projection {
    let idx = index_of(game, board, state, f);
    let mut h = FxHasher::default();
    let mut rows = vec![];
    for l in lits_of(f) {
        let t = row_true(&l, &idx);
        rows.push(t);
        // (PLAN 79.72: the row itself is part of the key: a hash of truth values alone is the same for any number of false rows)
        l.hash(&mut h);
        t.hash(&mut h);
        // who bears (the units its binding names)
        let mut steps = 0u64;
        if let Ok((bs, _)) = answers(&Formula::Lit(Lit { neg: false, ..l.clone() }), &Binding::new(), &idx, 64, &mut steps) {
            let mut v: Vec<Vec<(String, String)>> = bs.iter().map(|b| b.iter().map(|(k, x)| (k.clone(), x.clone())).collect()).collect();
            v.sort();
            v.hash(&mut h);
        }
    }
    // the units that stand on the places the rows name, and whose move it is
    let places = game.place_names();
    let named: Vec<usize> = lits_of(f).iter().flat_map(|l| l.args.iter().filter_map(|a| if let Arg::Const(c) = a { places.iter().position(|p| p == c) } else { None }).collect::<Vec<_>>()).collect();
    let mut stand: Vec<(usize, u8, u32)> = game.cells(state).into_iter().filter(|c| named.contains(&(c.2 as usize))).map(|c| (c.0, c.1, c.2 as u32)).collect();
    stand.sort();
    stand.hash(&mut h);
    // PLAN 79.72: and where every unit stands (a goal whose rows all fail reads nothing else, so a line that only moves units would be called a spiral at once; with the units' places a spiral is the same facts with the same units on the same places, the line gone round)
    let mut all: Vec<(usize, u8, u32)> = game.cells(state).into_iter().map(|c| (c.0, c.1, c.2 as u32)).collect();
    all.sort();
    all.hash(&mut h);
    game.mover(state).hash(&mut h);
    Projection { key: h.finish(), rows }
}

/// The projections met along one line of the plan tree (layer 1's `Seen`).
#[derive(Debug, Clone, Default)]
pub struct Line { seen: Seen }

impl Line {
    pub fn new() -> Line { Line::default() }
    /// Whether the key was met before on this line (a spiral); the key is counted either way.
    pub fn enter(&mut self, key: u64) -> bool { let met = self.seen.contains(&key); self.seen.add(key); met }
    pub fn leave(&mut self, key: u64) { self.seen.remove(key); }
    pub fn met(&self, key: u64) -> bool { self.seen.contains(&key) }
}
