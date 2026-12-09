//! PLAN 79.109 PART (B), THE TABLE OF POSITIONS OF THE PROOF-NUMBER SEARCH (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107, 111; piece: tactical reasoner, layer 4; audit piece 2, "the reading kept between turns": a table under a position).
//! Game-free: it names no object of a game; a node is an opaque key.
//!
//! METHOD AND SOURCE: the transposition table of df-pn (docs/ANALYST_PLAN.md, `## 79.109 BUILT`, (1), steps 5 to 9 and 14: Song, Iida and Herik 2016 algorithms 1 and 2 "Look up" and "Put in the table"; Herik and Winands, section 2.5; Kishimoto and Mueller 2004). An entry holds the two numbers of a node; a node not found has the numbers 1 and 1.
//! WHAT IS OURS (not in the sources): the count of own moves an entry was read with (`reach`) and whether a disproof came from that count (`by_limit`). THE RULE OF USE, written once, here: a PROOF holds at any greater reach (more own moves cannot undo a proof); a disproof BY THE LIMIT holds only at that reach or a smaller one (with more own moves the position may be won); a disproof BY THE RULES holds always. Numbers of an open node are an estimate and are used as they stand. A disproof that rests on a position met again on the line (`Disproof::Path`, proof_number.rs) is NEVER stored (method step 14).
//!
//! INTERFACE (written before the body).
//!   `Table<K>::new() -> Table<K>`                                   an empty table.
//!   `Table::lookup(&mut self, key: &K, reach: u32) -> Option<Held>`   the numbers held for the node as they may be used at `reach` own moves (the rule above), with whether a disproof held is by the limit (a disproof built on it is by the limit too); None where nothing is held or what is held may not be used (the caller then takes 1 and 1).
//!   `Table::store(&mut self, key: K, numbers: Numbers, reach: u32, by_limit: bool)`   put or replace the entry of a node. Called by `proof_number::solve` only.
//!   `Table::stats(&self) -> TableStats`                             the entries, the stores and the lookups answered, counted and printed (the debt below).
//! WHO CALLS. `proof_number::solve` (part A) reads and writes it; the kind `searchers::proof_number` (part C) makes it, keeps it for the length of the decision (one for each goal asked) and prints its `stats`. Nothing else touches it.
//! DEBT, said: there is NO replacement and NO bound on the memory in this plan; the entries are counted (`TableStats::entries`) so that the size is seen.
use std::collections::HashMap;
use std::hash::Hash;

/// The proof and disproof number of a node (method steps 1 to 3). `INF` is infinity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Numbers { pub pn: u64, pub dn: u64 }

/// Infinity of the proof numbers (a sentinel, not a limit: limits.rs says so of every sentinel of this kind).
pub const INF: u64 = u64::MAX;

/// THE KEY of a node in the layer's table: the position (`progress::whole_key`, the key the layer already makes: the units and whose move it is), what is asked there (a hash of the goal's key, which carries the goal and whose it is) and the part (0 for a position, 1 for the root of all the pictures, 2 and up for a picture of the root: nodes that stand at the one root position and are not it). ONE function makes it.
pub type TableKey = (u64, u64, u32);
/// The key of a node: `position` is the layer's `whole_key` of the state, `asked` the hash of the goal and side asked (`asked_hash`), `part` as said above.
pub fn table_key(position: u64, asked: u64, part: u32) -> TableKey { (position, asked, part) }
/// The hash of what is asked (the goal's key text), stable across runs.
pub fn asked_hash(goal_key: &str) -> u64 { use std::hash::Hasher; let mut h = rustc_hash::FxHasher::default(); goal_key.hash(&mut h); h.finish() }

/// What the table holds of one node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry { pub numbers: Numbers, /** the own moves the node was read with */ pub reach: u32, /** a disproof that came from the count of own moves, not from the rules */ pub by_limit: bool }

/// What `lookup` gives: the numbers and whether a disproof among them is by the limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Held { pub numbers: Numbers, pub by_limit: bool }

/// What the table counts, for the print.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TableStats { pub entries: u64, pub stored: u64, pub looked_up: u64, pub answered: u64 }

/// THE TABLE (see the head).
pub struct Table<K: Copy + Eq + Hash> { map: HashMap<K, Entry>, stats: TableStats }

impl<K: Copy + Eq + Hash> Default for Table<K> { fn default() -> Self { Self::new() } }

impl<K: Copy + Eq + Hash> Table<K> {
    pub fn new() -> Self { Table { map: HashMap::new(), stats: TableStats::default() } }
    /// The numbers held for a node as they may be used at `reach` own moves (THE RULE OF USE, see the head).
    pub fn lookup(&mut self, key: &K, reach: u32) -> Option<Held> {
        self.stats.looked_up += 1;
        let h = self.peek(key, reach)?;
        self.stats.answered += 1;
        Some(h)
    }
    /// PLAN 79.112 (a read-only door, interface: `peek(&self, &key, reach) -> Option<Held>`): what `lookup` gives, with the counts left as they are (the print of the proof trees reads the table after the turn and must not change what the table says of itself). The rule of use is the one above, written once, here.
    pub fn peek(&self, key: &K, reach: u32) -> Option<Held> {
        let e = self.map.get(key)?;
        let usable = if e.numbers.pn == 0 { true } else if e.numbers.dn == 0 { !e.by_limit || reach <= e.reach } else { true };
        if !usable { return None; }
        Some(Held { numbers: e.numbers, by_limit: e.by_limit && e.numbers.dn == 0 })
    }
    /// Put or replace the entry of a node. A final entry that holds at every reach (a proof, a disproof by the rules) is never replaced by another; everything else is.
    pub fn store(&mut self, key: K, numbers: Numbers, reach: u32, by_limit: bool) {
        if let Some(old) = self.map.get(&key) { if (old.numbers.pn == 0 || old.numbers.dn == 0) && !old.by_limit { return; } }
        self.stats.stored += 1;
        if self.map.insert(key, Entry { numbers, reach, by_limit }).is_none() { self.stats.entries += 1; }
    }
    pub fn stats(&self) -> TableStats { self.stats }
}
