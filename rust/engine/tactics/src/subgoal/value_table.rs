//! PLAN 79.111 PART (B), THE TABLE OF VALUES UNDER A POSITION (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method", part "THE OTHER SIDE'S READING, THE FORM DECIDED"; ledger row 112; piece: tactical reasoner, layer 4; audit piece 1).
//! Game-free: it names no object of a game; a node is an opaque key.
//!
//! METHOD AND SOURCE (looked up; the numbered steps are in docs/ANALYST_PLAN.md, `## 79.111 BUILT`, (1)): the transposition table of alpha-beta, chessprogramming.org "Transposition Table" (an entry: key, best move, depth, score, node type exact / lower bound / upper bound) and its use in a search (a probe may cut when the entry's depth suffices and the bound allows it; the best move is tried first); Knuth and Moore 1975 for the bounds (a value found at or below the window's floor is an upper bound, at or above its ceiling a lower bound).
//! THE RULE OF USE, DECIDED IN THE PLAN (a departure from the page, with its reason): an entry answers only at the SAME depth it was read with. The page lets an entry of a depth at least the asked depth answer; on graphs whose paths to a node differ in length the value read deeper is not the depth-limited value asked for, and the reference of this plan found that "read deeper is enough" does not give the exact depth-limited value there. An entry of another depth gives only its best move, for the order.
//! WHAT IS KEPT OF AN ENTRY: the depth it was read at, the kind of bound, the value, the best move (as the KEY of the child it leads to: the moves of a node are made anew at each visit, so a move is named by where it leads).
//!
//! INTERFACE (written before the body).
//!   `Table<K>::new() -> Table<K>`                                       an empty table.
//!   `Table::probe(&mut self, key: &K, depth: u32, alpha: i64, beta: i64) -> Probe<K>`   what is held for the node asked at `depth` with the window (alpha, beta): `Probe { value: Some((value, bound))` where the entry may answer (same depth, and the bound allows it: exact; a lower bound at or above beta; an upper bound at or below alpha), `best: Some(key)` of the move to try first (from an entry of ANY depth)`}`.
//!   `Table::store(&mut self, key: K, entry: Entry<K>)`                  put or replace the entry of a node (always replaced: no replacement scheme in this plan). Called by `negamax` only.
//!   `Table::stats(&self) -> TableStats`                                 the entries, the stores, the probes, the probes that answered and the probes that gave a best move, counted and printed (the debt below).
//! WHO CALLS. `negamax::Negamax` (part A) reads and writes it; the kind `againsts::negamax` (part C) makes it, keeps it for the length of the decision it serves and prints its `stats`. Nothing else touches it.
//! DEBT, said: there is NO replacement and NO bound on the memory in this plan; the entries are counted (`TableStats::entries`) so that the size is seen.
use std::collections::HashMap;
use std::hash::Hash;

/// The kind of a value: exact, or a bound (a value found at or above the window's ceiling is a LOWER bound of the true value, one at or below its floor an UPPER bound).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound { Exact, Lower, Upper }

/// One entry: the depth read, the kind of bound, the value (the mover's), and the best move as the key of the child it leads to.
#[derive(Debug, Clone, Copy)]
pub struct Entry<K> { pub depth: u32, pub bound: Bound, pub value: i64, pub best: Option<K> }

/// What a probe gives (see the head).
#[derive(Debug, Clone, Copy)]
pub struct Probe<K> { pub value: Option<(i64, Bound)>, pub best: Option<K> }

/// What the table counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TableStats { pub entries: usize, pub stores: u64, pub probes: u64, pub answered: u64, pub best_given: u64 }

/// The table (see the head).
pub struct Table<K: Copy + Eq + Hash> { map: HashMap<K, Entry<K>>, stores: u64, probes: u64, answered: u64, best_given: u64 }

impl<K: Copy + Eq + Hash> Default for Table<K> { fn default() -> Self { Table::new() } }

impl<K: Copy + Eq + Hash> Table<K> {
    pub fn new() -> Self { Table { map: HashMap::new(), stores: 0, probes: 0, answered: 0, best_given: 0 } }

    /// See the head: the same-depth rule of use, and the best move from an entry of any depth.
    pub fn probe(&mut self, key: &K, depth: u32, alpha: i64, beta: i64) -> Probe<K> {
        self.probes += 1;
        let Some(e) = self.map.get(key) else { return Probe { value: None, best: None } };
        let value = if e.depth != depth { None } else {
            match e.bound {
                Bound::Exact => Some((e.value, Bound::Exact)),
                Bound::Lower if e.value >= beta => Some((e.value, Bound::Lower)),
                Bound::Upper if e.value <= alpha => Some((e.value, Bound::Upper)),
                _ => None,
            }
        };
        let best = e.best;
        if value.is_some() { self.answered += 1; }
        if best.is_some() { self.best_given += 1; }
        Probe { value, best }
    }

    pub fn store(&mut self, key: K, entry: Entry<K>) { self.stores += 1; self.map.insert(key, entry); }

    /// The entry held for a node (for a print of the line; the rule of use is `probe`'s, this gives what is held).
    pub fn entry(&self, key: &K) -> Option<&Entry<K>> { self.map.get(key) }

    pub fn stats(&self) -> TableStats { TableStats { entries: self.map.len(), stores: self.stores, probes: self.probes, answered: self.answered, best_given: self.best_given } }
}
