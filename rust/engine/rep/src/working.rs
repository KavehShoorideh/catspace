//! PLAN 79.73: THE CONTAINER OF THE WORKING MEMORY IN LAYER 1 (SYSTEM_SPEC 11 "Layer 1 holds the observables and the one container", "The working memory is kept true by events", "One tree and not a second planner; a working memory"; "A defect is an edge with a gap";
//! ledger rows 80, 78, 79; piece: the memory, layer 1). Game-free: it knows nothing of what an entry means, who derives it or what a formula is about; it depends on no layer above. Written to be driven beside `LiveGraph::make` and `undo`, never tied to them.
//!
//! WHICH CONTAINER. A NEW STORE BESIDE `GameMemory`, NOT `GameMemory` EXTENDED, and the one FORM stays the same: an entry holds a `Statement` (pattern, what it says, standing, holder, what it read beside the facts). Why a store beside: `GameMemory` is keyed by the statement's text id, is `Clone`, logs by text and
//! is emptied by `end()`; this one has ids it hands out, an index, marks, a journal for exact undo and a tree of changes, none of which `GameMemory` has, and adding them would change a type every layer above holds. A caller that wants one container per game keeps this next to its `GameMemory`.
//!
//! INTERFACE (all of it in this file; nothing of layer 0 or 1 is copied: `Statement`, `Read`/`falls_by`, `Change`, `Fact`, `Lit` and `Formula` are used as they are; a formula has no JSON in layer 0, so `formula_to_json` and `formula_from_json` are here, the one place a form of layer 0 is written):
//!   `EntryId = u64`                                    the id the store hands out; never reused while an entry holding it can be undone.
//!   `Entry { statement: Statement, owner: String, kind: String, depends_on: Vec<EntryId>, supposed: bool }`
//!       the OWNER is the name of the layer that derived it, the KIND a text its owner gives; the store reads neither beyond equality and the two lookups. `depends_on` are other entries it relies on, beside the facts and keys its statement reads. `supposed` is set by the STORE
//!       (true when put under a supposed node); a caller's value is ignored. `Entry::new(statement, owner, kind)`, `.depending_on(&[ids])`, `to_json`, `from_json` (written and read back identical).
//!   `WorkingMemory::new()`                              starts empty (depth 0, the root).
//!   `put(Entry) -> Result<EntryId, String>`             refuses a statement that does not validate and a dependence on an id not held. An entry EQUAL in pattern, kind, owner and supposed mark to one held is not put twice: the held id comes back and the meeting is counted (`meetings`).
//!                                                       (`supposed` is in the equality although the plan lists three: a supposed entry and a real one are not the same thing.)
//!   `get(id)`, `by_kind(&str)`, `by_owner(&str)`, `len()`, `meetings(id)`, `meetings_total()`, `dependents_of(id)`, `readers_of(&Fact)`   (the last two read the INDEX).
//!   THE INDEX, kept by every put, replace and removal: from a row (relation, arity, and which arguments of a literal are bound with their values) to the entries that read it; from a key to the entries that read it; from an entry to the entries that depend on it.
//!   `remove(id) -> Result<Entry, String>`               refused while another entry depends on it.
//!   EVENTS.  `touch(&Change) -> Touched { marked, looked_at }`   the entries whose statement reads what the change touches are MARKED (not removed, not recomputed), then, through the index, every entry that depends on a marked one, to the end of the chain. `marked` lists those newly marked;
//!       `looked_at` counts the index candidates tested plus the dependents visited -- never a pass over the store. `marked(id)`, `marked_ids()`; `clear(id) -> Result<bool, String>` (the owner read it again and it stands; true if it was marked);
//!       `replace(id, Entry) -> Result<Touched, String>` (the owner read it again and it changed: the dependents of it, to the end of the chain, are marked; its own mark is cleared; it keeps its id and its meetings).
//!   THE TREE OF CHANGES.  `step(Change) -> Stepped { node, touched }`   goes one edge down by a known change: records the change, TOUCHES with it and records the ids marked, and records every put, clear, replace and removal made until the next step or `back`. `node` is the depth (root 0).
//!       `back() -> bool`   undoes the last node exactly (the store after `step` then `back` has the same written form as before; false at the root). Work done at the root, before any step, is not recorded and cannot be undone.
//!       `step_gap(Gap) -> usize`   goes one edge down by a GAP: `Gap { formula: Formula (the rows that must come to hold), own_moves: u32 (own moves it is thought to need), replies: u32 (the other side's replies taken for granted) }`. A gap touches nothing: no change is known.
//!       The node beyond is SUPPOSED, and so is every node below it while the gap is open; every entry put under a supposed node carries `supposed = true`. `close_gap(depth, steps: Vec<Change>)` replaces the open gap of that node of the path by known steps (`Edge::Closed`); what stands beyond
//!       is NOT unmarked by it: an entry's `supposed` mark is taken off only when its owner reads it again (`clear` or `replace`), which sets it to what the tree now says. `depth()`, `edge(depth)`, `is_supposed(depth)`.
//!   `to_json() -> Value`, `from_json(&Value) -> Result<WorkingMemory, String>`   the whole written form (entries, marks, meetings, the path with its edges and its journals).
//! HOW A CALLER KEEPS THIS IN STEP WITH THE GRAPH: for each move down, `let c = <the game's change>; graph.make(edit); mem.step(c)`; for each move back, `mem.back(); graph.undo()`. Both are stacks of the same depth; the caller owns that pairing, and `mem.depth()` and `graph.depth()` may be compared. A gap has no graph edit:
//! the caller keeps the graph where it is (or makes the supposed board its own way) and calls `step_gap`, `back` as with a move. Nothing here calls the graph and the graph does not know this.
use crate::fact::Fact;
use crate::lemma::{Lit, LitJson};
use crate::statement::{unifies, Change, Statement};
use cs_base::logic::{Domain, Formula, IdMap};
use cs_base::meter::{self, Point};

/// PLAN 79.90 THE METER, layer 1: the memory's interface (a change touches, a step down and back up, what a change would mark, the reader asked, an entry found again or made anew).
static TOUCH: Point = Point::new("memory.touch", 1);
static STEP: Point = Point::new("memory.step", 1);
static BACK: Point = Point::new("memory.back", 1);
static WOULD_MARK: Point = Point::new("memory.would_mark", 1);
static READER_ASKED: Point = Point::new("memory.reader_asked", 1);
static ENTRY_FOUND: Point = Point::new("memory.entry_found_again", 1);
static ENTRY_MADE: Point = Point::new("memory.entry_made_anew", 1);
use cs_base::sets::Set;
use cs_base::logic::Sym;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub type EntryId = u64;

/// A working entry: a statement with its owner, its kind and the entries it depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry { pub statement: Statement, pub owner: String, pub kind: String, pub depends_on: Vec<EntryId>, pub supposed: bool }

impl Entry {
    pub fn new(statement: Statement, owner: &str, kind: &str) -> Entry { Entry { statement, owner: owner.to_string(), kind: kind.to_string(), depends_on: vec![], supposed: false } }
    pub fn depending_on(mut self, ids: &[EntryId]) -> Entry { self.depends_on = ids.to_vec(); self.depends_on.sort(); self.depends_on.dedup(); self }
    pub fn to_json(&self) -> Value { json!({"statement": self.statement.to_json(), "owner": self.owner, "kind": self.kind, "depends_on": self.depends_on, "supposed": self.supposed}) }
    pub fn from_json(v: &Value) -> Result<Entry, String> {
        let text = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string()).ok_or_else(|| format!("an entry has {k}"));
        let depends_on = v.get("depends_on").and_then(|x| x.as_array()).ok_or("an entry has depends_on")?.iter().map(|x| x.as_u64().ok_or("an id is a number")).collect::<Result<Vec<_>, _>>()?;
        Ok(Entry { statement: Statement::from_json(v.get("statement").ok_or("an entry has a statement")?)?, owner: text("owner")?, kind: text("kind")?, depends_on, supposed: v.get("supposed").and_then(|x| x.as_bool()).ok_or("an entry has supposed")? })
    }
}

/// A condition that must come to hold, with the moves between undetermined.
#[derive(Debug, Clone, PartialEq)]
pub struct Gap { pub formula: Formula, pub own_moves: u32, pub replies: u32 }

/// An edge of the tree of changes.
#[derive(Debug, Clone, PartialEq)]
pub enum Edge {
    /// a known change
    Move(Change),
    /// a gap, open
    Gap(Gap),
    /// a gap that was closed by known steps
    Closed { gap: Gap, steps: Vec<Change> },
}

/// What a touch did: the entries newly marked and how many things it looked at to find them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Touched { pub marked: Vec<EntryId>, pub looked_at: usize }

/// What a step did.
#[derive(Debug, Clone, PartialEq)]
pub struct Stepped { pub node: usize, pub touched: Touched }

#[derive(Debug, Clone, PartialEq)]
struct Slot { entry: Entry, meetings: u64, marked: bool, /** marked by a change of a row it read (not only through what it depends on) */ direct: bool, at: usize }

#[derive(Debug, Clone, PartialEq)]
struct Node { edge: Edge, journal: Vec<(EntryId, Option<Slot>)>, next_before: EntryId, marked: Vec<EntryId> }

/// A row as the index knows it: the relation, the number of arguments, which arguments are bound (a mask, at most the first 64) and their values.
type RowKey = (Sym, usize, u64, Vec<Sym>);

#[derive(Debug, Clone, Default)]
pub struct WorkingMemory {
    slots: BTreeMap<EntryId, Slot>,
    next: EntryId,
    marked: BTreeSet<EntryId>,
    by_kind: BTreeMap<String, BTreeSet<EntryId>>,
    by_owner: BTreeMap<String, BTreeSet<EntryId>>,
    by_row: IdMap<RowKey, BTreeSet<EntryId>>,
    /// per (relation, arity), the masks of bound arguments in use, with how many literals use each
    masks: IdMap<(Sym, usize), BTreeMap<u64, usize>>,
    by_key: BTreeMap<String, BTreeSet<EntryId>>,
    /** PLAN 79.79: an entry by its name (kind, owner, statement id, supposed): `put_named` finds it without comparing patterns, since an entry's pattern is what it read, not what it is */
    by_name: BTreeMap<(String, String, String, bool), EntryId>,
    /** PLAN 79.79: the causes of the `wide` calls an entry's last reading made (a table for the print and the test; overwritten at each reading) */
    wides: BTreeMap<EntryId, Vec<String>>,
    dependents: BTreeMap<EntryId, BTreeSet<EntryId>>,
    path: Vec<Node>,
    /// PLAN 79.74 J, I: what the walk keeps beside the path (kept in step with it: one `Aux` a node), the goals being asked now, the visits of the walk, the entries said to need themselves
    aux: Vec<Aux>,
    visits: Vec<(usize, Visit)>,
    far: BTreeMap<EntryId, Far>,
    circular: BTreeSet<EntryId>,
    /** PLAN 79.76: the best value of a measure kept for a root, carried until got below (undone by `back`) */
    targets: BTreeMap<String, Vec<i64>>,
    /** PLAN 79.89 (SYSTEM_SPEC 11, ledger row 93): the side this memory is kept FOR; what the memory knows about the other side is marked as theirs by its owner (the part of their own, `by_owner`): the owner of an entry is chosen by whose it is through `owner_of_side`. None: every entry is ours (as before). */
    us: Option<usize>,
}

fn row_key(l: &Lit) -> RowKey {
    let (mut mask, mut vals) = (0u64, vec![]);
    for (i, a) in l.args.iter().enumerate().take(64) { if let crate::lemma::Arg::Const(c) = a { mask |= 1 << i; vals.push(*c); } }
    (l.relation, l.args.len(), mask, vals)
}

impl WorkingMemory {
    pub fn new() -> WorkingMemory { WorkingMemory::default() }
    /// PLAN 79.89: say which side the memory is kept for (the asker's); the entries about the other side are then marked as theirs (`owner_of_side`).
    pub fn set_us(&mut self, side: usize) { self.us = Some(side); }
    pub fn us(&self) -> Option<usize> { self.us }
    /// PLAN 79.89: the owner an entry about `side` is put under: `ours` where the side is the one the memory is kept for (or none is said), else `theirs`: the part of the memory for the other side and everything about it. The same entry form and the same readers; only the owner differs, so `by_owner(theirs)` lists the other side's part.
    pub fn owner_of_side<'a>(&self, side: usize, ours: &'a str, theirs: &'a str) -> &'a str { match self.us { Some(us) if us != side => theirs, _ => ours } }
    pub fn len(&self) -> usize { self.slots.len() }
    pub fn is_empty(&self) -> bool { self.slots.is_empty() }
    pub fn depth(&self) -> usize { self.path.len() }
    pub fn get(&self, id: EntryId) -> Option<&Entry> { self.slots.get(&id).map(|s| &s.entry) }
    pub fn by_kind(&self, kind: &str) -> Vec<EntryId> { self.by_kind.get(kind).map(|s| s.iter().copied().collect()).unwrap_or_default() }
    pub fn by_owner(&self, owner: &str) -> Vec<EntryId> { self.by_owner.get(owner).map(|s| s.iter().copied().collect()).unwrap_or_default() }
    pub fn meetings(&self, id: EntryId) -> u64 { self.slots.get(&id).map_or(0, |s| s.meetings) }
    pub fn meetings_total(&self) -> u64 { self.slots.values().map(|s| s.meetings).sum() }
    pub fn dependents_of(&self, id: EntryId) -> Vec<EntryId> { self.dependents.get(&id).map(|s| s.iter().copied().collect()).unwrap_or_default() }
    pub fn marked(&self, id: EntryId) -> bool { self.marked.contains(&id) }
    /// Whether the entry was marked by a change of a row it itself read (not only because an entry it depends on was marked): a goal marked only through its means reads again only those.
    pub fn marked_directly(&self, id: EntryId) -> bool { self.slots.get(&id).is_some_and(|s| s.marked && s.direct) }
    pub fn marked_ids(&self) -> Vec<EntryId> { self.marked.iter().copied().collect() }
    /// The edge into the node at `depth` (1 is the first step; None at the root or beyond the path).
    pub fn edge(&self, depth: usize) -> Option<&Edge> { depth.checked_sub(1).and_then(|i| self.path.get(i)).map(|n| &n.edge) }
    /// Whether the node at `depth` stands beyond an open gap (the root never does).
    pub fn is_supposed(&self, depth: usize) -> bool { self.path[..depth.min(self.path.len())].iter().any(|n| matches!(n.edge, Edge::Gap(_))) }

    // ------------------------------------------------------------------------------------------------ the index

    fn candidates(&self, f: &Fact) -> BTreeSet<EntryId> {
        let mut out = BTreeSet::new();
        for mask in self.masks.get(&(f.relation, f.args.len())).into_iter().flat_map(|m| m.keys()) {
            let vals: Vec<Sym> = f.args.iter().enumerate().take(64).filter(|(i, _)| mask >> i & 1 == 1).map(|(_, a)| *a).collect();
            if let Some(s) = self.by_row.get(&(f.relation, f.args.len(), *mask, vals)) { out.extend(s.iter().copied()); }
        }
        out
    }

    /// PLAN 79.88: the entries a change touches, and how many were looked at: the candidates the index gives for each fact of the change, and for each key it names, kept when the fact (or key) that named them is read by their statement.
    /// An entry the index gave for a fact is tested against the facts that gave it and no others (a fact that did not give it cannot unify with a literal of its pattern: the index holds every literal by the arguments it binds); the result is that of `Statement::falls_by` over the whole change, in the order of the ids.
    fn falling(&self, c: &Change) -> (usize, Vec<EntryId>) {
        let mut by_fact: BTreeMap<EntryId, Vec<&Fact>> = BTreeMap::new();
        let mut by_name: BTreeSet<EntryId> = BTreeSet::new();
        let mut vals: Vec<Sym> = vec![];
        for f in c.added.iter().chain(c.removed.iter()) {
            for mask in self.masks.get(&(f.relation, f.args.len())).into_iter().flat_map(|m| m.keys()) {
                vals.clear();
                vals.extend(f.args.iter().enumerate().take(64).filter(|(i, _)| mask >> i & 1 == 1).map(|(_, a)| *a));
                let key = (f.relation, f.args.len(), *mask, std::mem::take(&mut vals));
                if let Some(ids) = self.by_row.get(&key) { for id in ids { by_fact.entry(*id).or_default().push(f); } }
                vals = key.3;
            }
        }
        for k in &c.keys { if let Some(ids) = self.by_key.get(k) { by_name.extend(ids.iter().copied()); } }
        let mut all: BTreeSet<EntryId> = by_fact.keys().copied().collect();
        all.extend(by_name.iter().copied());
        let looked = all.len();
        let hit = all.into_iter().filter(|id| by_name.contains(id) || by_fact.get(id).is_some_and(|fs| { let pat = &self.slots[id].entry.statement.pattern; fs.iter().any(|f| pat.iter().any(|l| unifies(l, f))) })).collect();
        (looked, hit)
    }

    /// A DRY RUN OF `touch` FOR ONE ENTRY: whether the change touches what this entry's statement reads (a fact of it unifies with a literal of the
    /// pattern, or a key of it is one the entry is held under). Nothing is marked; no other entry is looked at.
    pub fn would_touch(&self, id: EntryId, c: &Change) -> bool {
        let Some(s) = self.slots.get(&id) else { return false };
        let pat = &s.entry.statement.pattern;
        c.added.iter().chain(c.removed.iter()).any(|f| pat.iter().any(|l| unifies(l, f))) || c.keys.iter().any(|k| self.by_key.get(k).is_some_and(|ids| ids.contains(&id)))
    }

    /// The entries whose statement reads this row (a literal of its pattern unifies with it), found through the index.
    pub fn readers_of(&self, f: &Fact) -> Vec<EntryId> {
        self.candidates(f).into_iter().filter(|id| self.slots[id].entry.statement.pattern.iter().any(|l| unifies(l, f))).collect()
    }

    fn index(&mut self, id: EntryId, s: &Slot) {
        for l in &s.entry.statement.pattern {
            let k = row_key(l);
            *self.masks.entry((k.0, k.1)).or_default().entry(k.2).or_insert(0) += 1;
            self.by_row.entry(k).or_default().insert(id);
        }
        for k in &s.entry.statement.also { self.by_key.entry(k.clone()).or_default().insert(id); }
        for d in &s.entry.depends_on { self.dependents.entry(*d).or_default().insert(id); }
        self.by_name.insert((s.entry.kind.clone(), s.entry.owner.clone(), s.entry.statement.id.clone(), s.entry.supposed), id);
        self.by_kind.entry(s.entry.kind.clone()).or_default().insert(id);
        self.by_owner.entry(s.entry.owner.clone()).or_default().insert(id);
        if s.marked { self.marked.insert(id); }
    }

    fn unindex(&mut self, id: EntryId, s: &Slot) {
        fn drop_from<K: Ord + Clone>(m: &mut BTreeMap<K, BTreeSet<EntryId>>, k: &K, id: EntryId) { if let Some(set) = m.get_mut(k) { set.remove(&id); if set.is_empty() { m.remove(k); } } }
        for l in &s.entry.statement.pattern {
            let k = row_key(l);
            if let Some(m) = self.masks.get_mut(&(k.0, k.1)) { if let Some(n) = m.get_mut(&k.2) { *n -= 1; if *n == 0 { m.remove(&k.2); } } if m.is_empty() { self.masks.remove(&(k.0, k.1)); } }
            if let Some(set) = self.by_row.get_mut(&k) { set.remove(&id); if set.is_empty() { self.by_row.remove(&k); } }
        }
        for k in &s.entry.statement.also { drop_from(&mut self.by_key, k, id); }
        for d in &s.entry.depends_on { drop_from(&mut self.dependents, d, id); }
        { let k = (s.entry.kind.clone(), s.entry.owner.clone(), s.entry.statement.id.clone(), s.entry.supposed); if self.by_name.get(&k) == Some(&id) { self.by_name.remove(&k); } }
        drop_from(&mut self.by_kind, &s.entry.kind, id);
        drop_from(&mut self.by_owner, &s.entry.owner, id);
        self.marked.remove(&id);
    }

    /// The one place a slot is changed (index and marks follow); returns what was there.
    fn set_slot(&mut self, id: EntryId, new: Option<Slot>) -> Option<Slot> {
        let old = self.slots.remove(&id);
        if let Some(o) = &old { self.unindex(id, o); }
        if let Some(n) = new { self.index(id, &n); self.slots.insert(id, n); }
        old
    }

    /// The one place a slot is changed by the caller's work: what was there is saved in the journal of the node at the end of the path.
    fn write_slot(&mut self, id: EntryId, new: Option<Slot>) {
        let old = self.set_slot(id, new);
        if let Some(n) = self.path.last_mut() { n.journal.push((id, old)); }
    }

    // ------------------------------------------------------------------------------------------------ put, remove

    fn check_depends(&self, deps: &[EntryId]) -> Result<(), String> {
        match deps.iter().find(|d| !self.slots.contains_key(d)) { Some(d) => Err(format!("an entry depends on {d}, which is not held")), None => Ok(()) }
    }

    pub fn put(&mut self, mut e: Entry) -> Result<EntryId, String> {
        e.statement.validate()?;
        e.depends_on.sort();
        e.depends_on.dedup();
        self.check_depends(&e.depends_on)?;
        e.supposed = self.is_supposed(self.depth());
        let held = self.by_kind.get(&e.kind).into_iter().flatten().copied().find(|id| { let h = &self.slots[id].entry; h.owner == e.owner && h.supposed == e.supposed && h.statement.pattern == e.statement.pattern });
        if let Some(id) = held {
            meter::count(&ENTRY_FOUND);
            let mut s = self.slots[&id].clone();
            s.meetings += 1;
            self.write_slot(id, Some(s));
            return Ok(id);
        }
        meter::count(&ENTRY_MADE);
        let id = self.next;
        self.next += 1;
        if e.statement.id.is_empty() { e.statement.id = format!("e{id}"); }
        let at = self.depth();
        self.write_slot(id, Some(Slot { entry: e, meetings: 0, marked: false, direct: false, at }));
        Ok(id)
    }

    pub fn remove(&mut self, id: EntryId) -> Result<Entry, String> {
        if !self.slots.contains_key(&id) { return Err(format!("{id}: no such entry")); }
        if self.dependents.get(&id).is_some_and(|d| !d.is_empty()) { return Err(format!("{id}: other entries depend on it")); }
        let e = self.slots[&id].entry.clone();
        self.write_slot(id, None);
        Ok(e)
    }

    // ------------------------------------------------------------------------------------------------ events

    fn mark_chain(&mut self, roots: Vec<EntryId>, mut t: Touched, direct: bool) -> Touched {
        let direct_ids: BTreeSet<EntryId> = if direct { roots.iter().copied().collect() } else { BTreeSet::new() };
        let mut seen: BTreeSet<EntryId> = BTreeSet::new();
        let mut todo = roots;
        while let Some(id) = todo.pop() {
            if !seen.insert(id) { continue; }
            t.looked_at += 1;
            let is_direct = direct_ids.contains(&id);
            if !self.slots[&id].marked || (is_direct && !self.slots[&id].direct) {
                let newly = !self.slots[&id].marked;
                let mut s = self.slots[&id].clone();
                s.marked = true;
                s.direct |= is_direct;
                self.write_slot(id, Some(s));
                if newly { t.marked.push(id); }
            }
            todo.extend(self.dependents.get(&id).into_iter().flatten().copied());
        }
        t
    }

    /// A change of facts: mark the entries that read what it touched, then what depends on them, to the end of the chain. Nothing is removed or recomputed.
    pub fn touch(&mut self, c: &Change) -> Touched {
        let _m = meter::span(&TOUCH);
        let (looked, hit) = self.falling(c);
        let t = Touched { marked: vec![], looked_at: looked };
        self.mark_chain(hit, t, true)
    }

    /// The owner read the entry again and it stands (true if it was marked). Its `supposed` mark is set to what the tree now says.
    pub fn clear(&mut self, id: EntryId) -> Result<bool, String> {
        let mut s = self.slots.get(&id).cloned().ok_or_else(|| format!("{id}: no such entry"))?;
        let was = s.marked;
        s.marked = false;
        s.direct = false;
        s.entry.supposed = self.is_supposed(s.at);
        if s != self.slots[&id] { self.write_slot(id, Some(s)); }
        Ok(was)
    }

    /// The owner read the entry again and it changed: the new entry takes its place (same id, same meetings), its own mark is cleared, and what depends on it, to the end of the chain, is marked.
    pub fn replace(&mut self, id: EntryId, mut e: Entry) -> Result<Touched, String> {
        let old = self.slots.get(&id).cloned().ok_or_else(|| format!("{id}: no such entry"))?;
        e.statement.validate()?;
        e.depends_on.sort();
        e.depends_on.dedup();
        self.check_depends(&e.depends_on)?;
        let mut below: BTreeSet<EntryId> = BTreeSet::new();
        let mut todo = vec![id];
        while let Some(x) = todo.pop() { if below.insert(x) { todo.extend(self.dependents.get(&x).into_iter().flatten().copied()); } }
        if e.depends_on.iter().any(|d| below.contains(d)) { return Err(format!("{id}: it would depend on itself")); }
        e.supposed = self.is_supposed(old.at);
        self.write_slot(id, Some(Slot { entry: e, meetings: old.meetings, marked: false, direct: false, at: old.at }));
        let roots: Vec<EntryId> = self.dependents.get(&id).into_iter().flatten().copied().collect();
        Ok(self.mark_chain(roots, Touched::default(), false))
    }

    // ------------------------------------------------------------------------------------------------ the tree of changes

    /// One edge down by a known change; the change touches, and the node records it all.
    pub fn step(&mut self, c: Change) -> Stepped {
        let _m = meter::span(&STEP);
        self.path.push(Node { edge: Edge::Move(c.clone()), journal: vec![], next_before: self.next, marked: vec![] });
        self.aux.push(Aux::default());
        let touched = self.touch(&c);
        self.path.last_mut().unwrap().marked = touched.marked.clone();
        Stepped { node: self.depth(), touched }
    }

    /// One edge down by a gap: nothing is touched (no change is known); what stands beyond is supposed.
    pub fn step_gap(&mut self, g: Gap) -> usize {
        self.path.push(Node { edge: Edge::Gap(g), journal: vec![], next_before: self.next, marked: vec![] });
        self.aux.push(Aux::default());
        self.depth()
    }

    /// Close the open gap of the node at `depth` by known steps (what stands beyond keeps its supposed marks until its owner reads it again).
    pub fn close_gap(&mut self, depth: usize, steps: Vec<Change>) -> Result<(), String> {
        let n = depth.checked_sub(1).and_then(|i| self.path.get_mut(i)).ok_or_else(|| format!("no node at depth {depth}"))?;
        match &n.edge {
            Edge::Gap(g) => { n.edge = Edge::Closed { gap: g.clone(), steps }; Ok(()) }
            _ => Err(format!("the edge at depth {depth} is not an open gap")),
        }
    }

    /// Undo the last node exactly (false at the root).
    pub fn back(&mut self) -> bool {
        let _m = meter::span(&BACK);
        let Some(n) = self.path.pop() else { return false };
        self.back_walk();
        for (id, old) in n.journal.into_iter().rev() { self.set_slot(id, old); }
        self.next = n.next_before;
        true
    }

    // ------------------------------------------------------------------------------------------------ the written form

    pub fn to_json(&self) -> Value {
        let slot = |s: &Slot, id: EntryId| json!({"id": id, "entry": s.entry.to_json(), "meetings": s.meetings, "marked": s.marked, "direct": s.direct, "at": s.at});
        json!({"format": 1, "next": self.next,
               "entries": self.slots.iter().map(|(id, s)| slot(s, *id)).collect::<Vec<_>>(),
               "path": self.path.iter().map(|n| json!({"edge": edge_to_json(&n.edge), "next_before": n.next_before, "marked": n.marked,
                   "journal": n.journal.iter().map(|(id, old)| json!({"id": id, "old": old.as_ref().map(|s| slot(s, *id))})).collect::<Vec<_>>()})).collect::<Vec<_>>()})
    }

    pub fn from_json(v: &Value) -> Result<WorkingMemory, String> {
        fn slot_from(v: &Value) -> Result<(EntryId, Slot), String> {
            let id = v.get("id").and_then(|x| x.as_u64()).ok_or("a slot has an id")?;
            Ok((id, Slot { entry: Entry::from_json(v.get("entry").ok_or("a slot has an entry")?)?, meetings: v.get("meetings").and_then(|x| x.as_u64()).ok_or("a slot has meetings")?,
                           marked: v.get("marked").and_then(|x| x.as_bool()).ok_or("a slot has marked")?, direct: v.get("direct").and_then(|x| x.as_bool()).unwrap_or(false), at: v.get("at").and_then(|x| x.as_u64()).ok_or("a slot has at")? as usize }))
        }
        if v.get("format").and_then(|x| x.as_u64()) != Some(1) { return Err("the working memory format is 1".into()); }
        let mut m = WorkingMemory { next: v.get("next").and_then(|x| x.as_u64()).ok_or("a memory has next")?, ..WorkingMemory::default() };
        for s in v.get("entries").and_then(|x| x.as_array()).ok_or("a memory has entries")? { let (id, s) = slot_from(s)?; m.set_slot(id, Some(s)); }
        for s in m.slots.values() { m.check_depends(&s.entry.depends_on)?; }
        for n in v.get("path").and_then(|x| x.as_array()).ok_or("a memory has a path")? {
            let ids = |k: &str| n.get(k).and_then(|x| x.as_array()).ok_or_else(|| format!("a node has {k}")).and_then(|a| a.iter().map(|x| x.as_u64().ok_or("an id is a number".to_string())).collect::<Result<Vec<_>, _>>());
            let journal = n.get("journal").and_then(|x| x.as_array()).ok_or("a node has a journal")?.iter().map(|j| {
                let id = j.get("id").and_then(|x| x.as_u64()).ok_or("a journal line has an id")?;
                let old = match j.get("old") { None | Some(Value::Null) => None, Some(s) => Some(slot_from(s)?.1) };
                Ok((id, old))
            }).collect::<Result<Vec<_>, String>>()?;
            m.aux.push(Aux::default());
            m.path.push(Node { edge: edge_from_json(n.get("edge").ok_or("a node has an edge")?)?, journal, next_before: n.get("next_before").and_then(|x| x.as_u64()).ok_or("a node has next_before")?, marked: ids("marked")? });
        }
        Ok(m)
    }
}

// ---------------------------------------------------------------------------------------------------- JSON of the edges, the changes and the formula

fn fact_json(f: &Fact) -> Value { json!([f.relation.text(), f.args.iter().map(|a| a.text()).collect::<Vec<_>>()]) }
fn fact_from(v: &Value) -> Result<Fact, String> {
    let r = v.as_array().filter(|r| r.len() == 2).ok_or("a fact is [relation, args]")?;
    Ok(Fact { relation: Sym::of(r[0].as_str().ok_or("a relation is text")?), args: r[1].as_array().ok_or("args are a list")?.iter().map(|a| a.as_str().map(Sym::of).ok_or("an argument is text")).collect::<Result<Vec<_>, _>>()? })
}
fn change_to_json(c: &Change) -> Value { json!({"added": c.added.iter().map(fact_json).collect::<Vec<_>>(), "removed": c.removed.iter().map(fact_json).collect::<Vec<_>>(), "keys": c.keys}) }
fn change_from_json(v: &Value) -> Result<Change, String> {
    let facts = |k: &str| v.get(k).and_then(|x| x.as_array()).ok_or_else(|| format!("a change has {k}")).and_then(|a| a.iter().map(fact_from).collect::<Result<Vec<_>, _>>());
    Ok(Change { added: facts("added")?, removed: facts("removed")?, keys: v.get("keys").and_then(|x| x.as_array()).ok_or("a change has keys")?.iter().map(|k| k.as_str().map(|s| s.to_string()).ok_or("a key is text")).collect::<Result<Vec<_>, _>>()? })
}

fn gap_to_json(g: &Gap) -> Value { json!({"formula": formula_to_json(&g.formula), "own_moves": g.own_moves, "replies": g.replies}) }
fn gap_from_json(v: &Value) -> Result<Gap, String> {
    Ok(Gap { formula: formula_from_json(v.get("formula").ok_or("a gap has a formula")?)?, own_moves: v.get("own_moves").and_then(|x| x.as_u64()).ok_or("a gap has own_moves")? as u32, replies: v.get("replies").and_then(|x| x.as_u64()).ok_or("a gap has replies")? as u32 })
}

fn edge_to_json(e: &Edge) -> Value {
    match e {
        Edge::Move(c) => json!({"kind": "move", "change": change_to_json(c)}),
        Edge::Gap(g) => json!({"kind": "gap", "gap": gap_to_json(g)}),
        Edge::Closed { gap, steps } => json!({"kind": "closed", "gap": gap_to_json(gap), "steps": steps.iter().map(change_to_json).collect::<Vec<_>>()}),
    }
}
fn edge_from_json(v: &Value) -> Result<Edge, String> {
    match v.get("kind").and_then(|x| x.as_str()).ok_or("an edge has a kind")? {
        "move" => Ok(Edge::Move(change_from_json(v.get("change").ok_or("a move has a change")?)?)),
        "gap" => Ok(Edge::Gap(gap_from_json(v.get("gap").ok_or("a gap edge has a gap")?)?)),
        "closed" => Ok(Edge::Closed { gap: gap_from_json(v.get("gap").ok_or("a closed edge has its gap")?)?, steps: v.get("steps").and_then(|x| x.as_array()).ok_or("a closed edge has steps")?.iter().map(change_from_json).collect::<Result<Vec<_>, _>>()? }),
        k => Err(format!("no edge {k}")),
    }
}

fn domain_to_json(d: &Domain) -> Value { match d { Domain::Set(s) => json!({"set": s.iter().map(|x| x.text()).collect::<Vec<_>>()}), Domain::Relation(r) => json!({"relation": r.text()}) } }
fn domain_from_json(v: &Value) -> Result<Domain, String> {
    if let Some(a) = v.get("set").and_then(|x| x.as_array()) { return Ok(Domain::Set(Set::from_items(a.iter().map(|x| x.as_str().map(Sym::of).ok_or("a member is text")).collect::<Result<Vec<_>, _>>()?))); }
    Ok(Domain::Relation(Sym::of(v.get("relation").and_then(|x| x.as_str()).ok_or("a domain is a set or a relation")?)))
}

/// A formula of layer 0 as JSON (layer 0 has none; this is the one place it is written).
pub fn formula_to_json(f: &Formula) -> Value {
    match f {
        Formula::Lit(l) => json!({"op": "lit", "lit": l.to_json()}),
        Formula::And(p) => json!({"op": "and", "parts": p.iter().map(formula_to_json).collect::<Vec<_>>()}),
        Formula::Or(p) => json!({"op": "or", "parts": p.iter().map(formula_to_json).collect::<Vec<_>>()}),
        Formula::Not(b) => json!({"op": "not", "body": formula_to_json(b)}),
        Formula::Some { var, over, body } => json!({"op": "some", "var": var.text(), "over": domain_to_json(over), "body": formula_to_json(body)}),
        Formula::Every { var, over, body } => json!({"op": "every", "var": var.text(), "over": domain_to_json(over), "body": formula_to_json(body)}),
        Formula::AtLeast { count, var, over, body } => json!({"op": "at_least", "count": count, "var": var.text(), "over": domain_to_json(over), "body": formula_to_json(body)}),
    }
}

pub fn formula_from_json(v: &Value) -> Result<Formula, String> {
    let parts = || v.get("parts").and_then(|x| x.as_array()).ok_or("a formula has parts".to_string()).and_then(|a| a.iter().map(formula_from_json).collect::<Result<Vec<_>, _>>());
    let body = || formula_from_json(v.get("body").ok_or("a formula has a body")?).map(Box::new);
    let var = || v.get("var").and_then(|x| x.as_str()).map(Sym::of).ok_or("a quantifier has a variable".to_string());
    let over = || domain_from_json(v.get("over").ok_or("a quantifier has a domain")?);
    match v.get("op").and_then(|x| x.as_str()).ok_or("a formula has an op")? {
        "lit" => Ok(Formula::Lit(Lit::from_json(v.get("lit").ok_or("a literal formula has a literal")?)?)),
        "and" => Ok(Formula::And(parts()?)),
        "or" => Ok(Formula::Or(parts()?)),
        "not" => Ok(Formula::Not(body()?)),
        "some" => Ok(Formula::Some { var: var()?, over: over()?, body: body()? }),
        "every" => Ok(Formula::Every { var: var()?, over: over()?, body: body()? }),
        "at_least" => Ok(Formula::AtLeast { count: v.get("count").and_then(|x| x.as_u64()).ok_or("at_least has a count")? as usize, var: var()?, over: over()?, body: body()? }),
        o => Err(format!("no formula op {o}")),
    }
}

// ---------------------------------------------------------------------------------------------------- PLAN 79.74 J AND I: THE WALK COMES ROUND, AND HOW FAR (methods of the core object; added only)
// INTERFACE (written before the body; game-free: the caller hands keys, rows and numbers, nothing here reads a game).
//   `ask(id, chain) -> bool`   a GOAL THAT NEEDS ITSELF: the entry is among those that asked for it on the way down (a cycle among entries); true on a cycle; the caller does not expand it again and
//                                                           `mark_circular(id)` says so on its entry (`is_circular`).
//   `visit(Visit) -> Round`   the walk is at the current node with `Visit { goal, facts, proj, mover, count, own_moves }`: `facts` = a key of all the facts of the position, `proj` = a key of the projection on what the goal reads, `mover` = whose move, `count` = the moves the game
//                             allows before its count draws (None where it has none), `own_moves` = own moves made on the line. A LOOP: the same `facts` met on the path from the root (the node where). A SPIRAL, for one goal: the same `goal`, `proj` and `mover`
//                             met on the path while the count moved on (or both None), later in own moves: the node where and the own moves between. A spiral drops the MEANS, not the goal. Visits are forgotten by `back`, like the entries.
//   `how_far(id, formula, index, own_needed, slack, own_moves) -> HowFar`   the progress of the goal's formula by layer 0's `progress` and nothing else, the own moves needed, the slack, the progress when the goal was first asked, the best on the line and where, and own moves since the best.
//                             Kept per entry and undone by `back`. `far_of(id)` reads it again without making it.
#[derive(Debug, Clone, Default)]
struct Aux { far: Vec<(EntryId, Option<Far>)>, /** PLAN 79.76: the targets kept for the roots, as they were before this node */ targets: Vec<(String, Option<Vec<i64>>)> }

#[derive(Debug, Clone, Copy, PartialEq)]
struct Far { start: f64, best: f64, best_node: usize, best_moves: u32, unmet: u32, parts: u32 }

#[derive(Debug, Clone, PartialEq)]
pub struct Visit { pub goal: String, pub facts: u64, pub proj: u64, pub mover: u64, pub count: Option<u32>, pub own_moves: u32 }

#[derive(Debug, Clone, PartialEq)]
pub struct Spiral { pub at: usize, pub own_between: u32, pub count_then: Option<u32>, pub count_now: Option<u32> }

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Round { pub looped: Option<usize>, pub spiral: Option<Spiral> }

#[derive(Debug, Clone, PartialEq)]
pub struct HowFar { pub progress: f64, pub own_needed: Option<u32>, pub slack: Option<i64>, pub at_start: f64, pub best: f64, pub best_at: usize, pub since: u32,
    /** PLAN 79.76: the parts of the formula unmet now and the parts in all, read from the form (`parts_count`) beside the share */
    pub unmet: u32, pub parts: u32 }

impl WorkingMemory {
    fn back_walk(&mut self) {
        let a = self.aux.pop().unwrap_or_default();
        let d = self.path.len();
        self.visits.retain(|(at, _)| *at <= d);
        for (id, old) in a.far.into_iter().rev() { match old { Some(f) => { self.far.insert(id, f); } None => { self.far.remove(&id); } } }
        for (k, old) in a.targets.into_iter().rev() { match old { Some(v) => { self.targets.insert(k, v); } None => { self.targets.remove(&k); } } }
    }
    /// A goal that needs itself: entry `id` is asked for by the entries `chain` (those that asked, from the root of this reading down to the entry that asks now). A cycle among the entries: true when `id` is one of them; the caller does not expand it again and calls `mark_circular`.
    pub fn ask(&self, id: EntryId, chain: &[EntryId]) -> bool { chain.contains(&id) }
    pub fn mark_circular(&mut self, id: EntryId) { self.circular.insert(id); }
    pub fn is_circular(&self, id: EntryId) -> bool { self.circular.contains(&id) }
    pub fn visit(&mut self, v: Visit) -> Round {
        let r = self.round_of(&v);
        let depth = self.depth();
        self.visits.push((depth, v));
        r
    }
    /// What `visit` would answer, without recording the visit (the walk asks it of a means before taking it).
    pub fn round_of(&self, v: &Visit) -> Round {
        let mut r = Round::default();
        for (at, o) in self.visits.iter() {
            if r.looped.is_none() && o.facts == v.facts { r.looped = Some(*at); }
            if r.spiral.is_none() && o.goal == v.goal && o.proj == v.proj && o.mover == v.mover && v.own_moves > o.own_moves && (o.count != v.count || (o.count.is_none() && v.count.is_none())) {
                r.spiral = Some(Spiral { at: *at, own_between: v.own_moves - o.own_moves, count_then: o.count, count_now: v.count });
            }
        }
        r
    }
    /// The visits of the walk now (node, own moves, goal): for a print.
    pub fn visits_now(&self) -> Vec<(usize, u32, String)> { self.visits.iter().map(|(a, v)| (*a, v.own_moves, v.goal.clone())).collect() }
    pub fn far_of(&self, id: EntryId) -> Option<HowFar> { self.far.get(&id).map(|f| HowFar { progress: f.best, own_needed: None, slack: None, at_start: f.start, best: f.best, best_at: f.best_node, since: 0, unmet: f.unmet, parts: f.parts }) }
    pub fn how_far(&mut self, id: EntryId, formula: &Formula, idx: &cs_base::logic::FactIndex, own_needed: Option<u32>, slack: Option<i64>, own_moves: u32) -> Result<HowFar, String> {
        if !self.slots.contains_key(&id) { return Err(format!("{id}: no such entry")); }
        let p = cs_base::logic::progress(formula, idx);
        let (unmet, parts) = parts_count(formula, idx);
        let node = self.depth();
        let old = self.far.get(&id).copied();
        let f = match old {
            None => Far { start: p, best: p, best_node: node, best_moves: own_moves, unmet, parts },
            Some(o) if p > o.best => Far { best: p, best_node: node, best_moves: own_moves, unmet, parts, ..o },
            Some(o) => Far { unmet, parts, ..o },
        };
        if old != Some(f) { if let Some(a) = self.aux.last_mut() { a.far.push((id, old)); } self.far.insert(id, f); }
        Ok(HowFar { progress: p, own_needed, slack, at_start: f.start, best: f.best, best_at: f.best_node, since: own_moves.saturating_sub(f.best_moves), unmet, parts })
    }
}

// ---------------------------------------------------------------------------------------------------- PLAN 79.76: THE COUNTS, WHAT WOULD MARK, THE TARGET OF A ROOT (methods of the core object; added only)
// INTERFACE (written before the body; game-free: the caller hands formulas, changes, keys and numbers).
//   `parts_count(&Formula, &FactIndex) -> (unmet, parts)`  the parts of a formula and how many do not hold, read from its FORM (layer 0 has no count: `progress` is a share; layer 0 is not changed): an 'and' is its conjuncts, an 'every' over a set (or the members of a
//                                                          relation) is its body for each member, anything else is one part that holds or does not.
//   `how_far(..)` carries them in `HowFar { unmet, parts }`.
//   `would_mark(&Change) -> BTreeSet<EntryId>`             the entries a change WOULD mark (the readers it falls, then what depends on them, to the end of the chain), WITHOUT marking anything: a move is a KEEP for a goal when none of the entries the goal depends on is among them.
//   `target_of(key) -> Option<Vec<i64>>`, `set_target(key, value)`   THE TARGET: the value (a measure's number or tuple) to get below, kept for the ROOT a goal serves under the caller's key, so it lasts when the goal's formula changes with the position; undone by `back` like the entries.
fn conjunct_parts(f: &Formula, idx: &cs_base::logic::FactIndex) -> (u32, u32) {
    use cs_base::logic::{holds, Binding};
    match f {
        Formula::And(v) => v.iter().map(|x| conjunct_parts(x, idx)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)),
        Formula::Every { var, over, body } => {
            let members: Vec<Sym> = match over { Domain::Set(s) => s.iter().cloned().collect(), Domain::Relation(r) => { let mut v: Vec<Sym> = idx.rows(r).iter().filter(|row| row.len() == 1).map(|row| row[0]).collect(); v.sort(); v.dedup(); v } };
            members.iter().map(|m| conjunct_parts(&cs_base::logic::subst(body, var, m), idx)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        }
        other => (!holds(other, &Binding::new(), idx).unwrap_or(false) as u32, 1),
    }
}

/// The parts of a formula unmet, and the parts in all (see the interface above).
pub fn parts_count(f: &Formula, idx: &cs_base::logic::FactIndex) -> (u32, u32) { conjunct_parts(f, idx) }

impl WorkingMemory {
    /// What a change would mark, with nothing marked (the same walk as `touch`, read only).
    pub fn would_mark(&self, c: &Change) -> BTreeSet<EntryId> {
        let _m = meter::span(&WOULD_MARK);
        let mut todo: Vec<EntryId> = self.falling(c).1;
        let mut seen: BTreeSet<EntryId> = BTreeSet::new();
        while let Some(id) = todo.pop() {
            if !seen.insert(id) { continue; }
            todo.extend(self.dependents.get(&id).into_iter().flatten().copied());
        }
        seen
    }
    /// The entries an entry depends on, to the end of the chain (itself not listed).
    pub fn depends_closure(&self, id: EntryId) -> BTreeSet<EntryId> {
        let mut out: BTreeSet<EntryId> = BTreeSet::new();
        let mut todo: Vec<EntryId> = self.slots.get(&id).map(|s| s.entry.depends_on.clone()).unwrap_or_default();
        while let Some(x) = todo.pop() { if out.insert(x) { if let Some(s) = self.slots.get(&x) { todo.extend(s.entry.depends_on.iter().copied()); } } }
        out
    }
    pub fn target_of(&self, key: &str) -> Option<Vec<i64>> { self.targets.get(key).cloned() }
    pub fn set_target(&mut self, key: &str, value: Vec<i64>) {
        let old = self.targets.get(key).cloned();
        if old.as_ref() == Some(&value) { return; }
        if let Some(a) = self.aux.last_mut() { a.targets.push((key.to_string(), old)); }
        self.targets.insert(key.to_string(), value);
    }
}

// ---------------------------------------------------------------------------------------------------- PLAN 79.79: THE RECORDING READER (methods of the core object; added only)
// SYSTEM_SPEC 11 block "A fact is held as numbers, not as text ... an entry's read set is what it asked, recorded by the memory, not what it declares"; ledger row 89; piece: the memory, layer 1.
// INTERFACE (written before the body; game-free: it knows rows and relations, nothing of what an entry means).
//   `WorkingMemory::reader(&self, idx: &FactIndex) -> Reader`   handed out while an entry is being read. An entry never reads the rows itself: it asks the reader, and the reader RECORDS what was asked.
//   POINTED questions (the only ones an entry of kind means or defect may ask):
//     `Reader::rows(relation, &[Option<Sym>]) -> Vec<Vec<Sym>>`   the rows of a relation with the given arguments fixed (a None is left open); records that literal.
//     `Reader::holds(&Fact) -> bool`                              whether one row holds; records it.
//     `Reader::note(relation, &[Option<Sym>])`                    an answer layer 2 gave about another place (reach, bearing, a step) named by the rows it depended on: the caller says which rows; the reader records them. Where layer 2 cannot name them the caller notes the places the question ranged over.
//   `Reader::wide(cause, relation, arity) -> Vec<Vec<Sym>>`        a question over a WHOLE relation or a whole side: a separate call, COUNTED and named with its cause; recorded as the literal with no argument fixed. `wide_note(cause, relation, fixed)` is the same over an answer of layer 2.
//   `Reader::finish() -> Read { pattern: Vec<Lit>, wides: Vec<String> }`  the record. `WorkingMemory::finish_read(id, &Read)` keeps the causes of the wide calls beside the entry (`wide_causes_of`, `wide_entries`); the owner writes `Read::pattern` as the entry's pattern (what it read), so that `touch` marks it.
//   `put_named(Entry) -> (EntryId, bool)`   an entry known by its name (kind, owner, statement id, supposed), put once, meetings counted; its pattern is not compared, because the pattern is what it read and changes at each reading. `marked_directly(id)`: marked by a row it read, not only through what it depends on.
use crate::lemma::Arg;

/// What a reading recorded: the literals of the rows asked (a fixed argument a constant, an open one a placeholder, none repeated) and the causes of its wide calls.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Read { pub pattern: Vec<Lit>, pub wides: Vec<String> }

/// The reader of one entry's reading (see the interface above). It answers from the rows of a position and records every question.
pub struct Reader<'a> { idx: &'a cs_base::logic::FactIndex, rec: std::cell::RefCell<Recorded> }

#[derive(Default)]
struct Recorded { seen: IdMap<RowKey, ()>, lits: Vec<Lit>, wides: Vec<String>, sec_seen: IdMap<RowKey, ()>, sec_lits: Vec<Lit> }

impl<'a> Reader<'a> {
    pub fn new(idx: &'a cs_base::logic::FactIndex) -> Reader<'a> { Reader { idx, rec: std::cell::RefCell::new(Recorded::default()) } }
    fn lit(relation: Sym, fixed: &[Option<Sym>]) -> Lit {
        let args = fixed.iter().enumerate().map(|(i, a)| match a { Some(c) => Arg::Const(*c), None => Arg::Var(Sym::of(&format!("r{i}"))) }).collect();
        Lit { neg: false, relation, args }
    }
    fn record(&self, relation: Sym, fixed: &[Option<Sym>]) {
        meter::count(&READER_ASKED);
        let l = Reader::lit(relation, fixed);
        let k = row_key(&l);
        let mut r = self.rec.borrow_mut();
        if r.sec_seen.insert(k.clone(), ()).is_none() { r.sec_lits.push(l.clone()); }
        if r.seen.insert(k, ()).is_none() { r.lits.push(l); }
    }
    /// Record the rows an answer of another place depended on (see the interface).
    pub fn note(&self, relation: Sym, fixed: &[Option<Sym>]) { self.record(relation, fixed); }
    /// The rows of a relation with the given arguments fixed; the literal is recorded.
    pub fn rows(&self, relation: Sym, fixed: &[Option<Sym>]) -> Vec<Vec<Sym>> {
        self.record(relation, fixed);
        self.idx.rows(relation).iter().filter(|r| r.len() == fixed.len() && fixed.iter().zip(r.iter()).all(|(f, v)| f.is_none_or(|c| c == *v))).cloned().collect()
    }
    /// Whether one row holds; the row is recorded.
    pub fn holds(&self, f: &Fact) -> bool {
        let fixed: Vec<Option<Sym>> = f.args.iter().map(|a| Some(*a)).collect();
        self.record(f.relation, &fixed);
        self.idx.contains(f.relation, &f.args)
    }
    /// A question over a whole relation: counted, named with its cause, recorded as the literal with nothing fixed.
    pub fn wide(&self, cause: &str, relation: Sym, arity: usize) -> Vec<Vec<Sym>> {
        self.record(relation, &vec![None; arity]);
        self.rec.borrow_mut().wides.push(cause.to_string());
        self.idx.rows(relation).iter().filter(|r| r.len() == arity).cloned().collect()
    }
    /// A wide call made over an answer of layer 2 (a whole side, a whole board): counted and named, the literal recorded.
    pub fn wide_note(&self, cause: &str, relation: Sym, fixed: &[Option<Sym>]) {
        self.record(relation, fixed);
        self.rec.borrow_mut().wides.push(cause.to_string());
    }
    /// Start a SECTION of the record (what one defect of a means read): what is asked from here on is also kept apart, whether or not it was asked before.
    pub fn section_begin(&self) { let mut r = self.rec.borrow_mut(); r.sec_seen.clear(); r.sec_lits.clear(); }
    /// What was asked since `section_begin`, in the order asked.
    pub fn section(&self) -> Vec<Lit> { self.rec.borrow().sec_lits.clone() }
    /// The record: what was asked, in the order it was first asked.
    pub fn finish(self) -> Read { let r = self.rec.into_inner(); Read { pattern: r.lits, wides: r.wides } }
}

impl WorkingMemory {
    /// The reader handed out while an entry is read, over the rows of the position `idx`.
    pub fn reader<'a>(&self, idx: &'a cs_base::logic::FactIndex) -> Reader<'a> { Reader::new(idx) }

    /// An entry known by its name (kind, owner, statement id, supposed): put once, the meeting counted when it is met again. Returns the id and whether it was new. Its pattern is NOT compared (it is what the entry read and changes with each reading).
    pub fn put_named(&mut self, mut e: Entry) -> Result<(EntryId, bool), String> {
        e.statement.validate()?;
        e.depends_on.sort();
        e.depends_on.dedup();
        self.check_depends(&e.depends_on)?;
        e.supposed = self.is_supposed(self.depth());
        let key = (e.kind.clone(), e.owner.clone(), e.statement.id.clone(), e.supposed);
        if let Some(&id) = self.by_name.get(&key) {
            meter::count(&ENTRY_FOUND);
            let mut s = self.slots[&id].clone();
            s.meetings += 1;
            self.write_slot(id, Some(s));
            return Ok((id, false));
        }
        meter::count(&ENTRY_MADE);
        let id = self.next;
        self.next += 1;
        let at = self.depth();
        self.write_slot(id, Some(Slot { entry: e, meetings: 0, marked: false, direct: false, at }));
        Ok((id, true))
    }

    /// Keep the causes of the wide calls of an entry's last reading (replacing those of the reading before).
    pub fn finish_read(&mut self, id: EntryId, read: &Read) {
        if read.wides.is_empty() { self.wides.remove(&id); } else { self.wides.insert(id, read.wides.clone()); }
    }
    /// The causes of the wide calls the entry's last reading made.
    pub fn wide_causes_of(&self, id: EntryId) -> &[String] { self.wides.get(&id).map(|v| v.as_slice()).unwrap_or(&[]) }
    /// Every entry held that made a wide call, with its kind and causes.
    pub fn wide_entries(&self) -> Vec<(EntryId, String, Vec<String>)> { self.wides.iter().filter_map(|(id, c)| self.slots.get(id).map(|s| (*id, s.entry.kind.clone(), c.clone()))).collect() }
}
