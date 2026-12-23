//! THE TABLE OF QUESTIONS, STAGE A OF THE BONES OF REASONING THAT ITERATES (SYSTEM_SPEC 9, the bullet "DERIVED FACTS", its part on interacting frames
//! resolved as questions in the one working memory and Kaveh's decisions of 2026-12-22: in Rust, all the information in one table, every way of
//! answering behind one door `Way`; docs/ANALYST_PLAN.md, the notes of 2026-12-22 "THE BONES OF REASONING THAT ITERATES" and "THE BUILD IN THREE
//! STAGES"; SYSTEM_SPEC 11, the table "THE ANALYSIS CORE, ONE DESIGN", row "The memory of an analysis": the owner is `cs_rep::working`, used here and
//! not copied). Game-free: it knows questions by name, rows by relation and numbers by value, and nothing of what any of them means.
//!
//! WHAT IT IS. A question is an entry of ONE `WorkingMemory`, known by its NAME (its kind, its arguments, the side it is asked for and what it
//! supposes): the name is the query and the key in one, so the same name is the same entry and one answer serves every asker (`put_named`, the
//! meeting counted). An answer is BOUNDS WITH A BASIS. A question asked and not yet answered is itself an entry, held at its widest bounds and
//! `How::NotAsked`: that entry is the mark "someone waits on this". Asking is depending: a way that asks another question while it reads one gets the
//! other's answer as it stands and the entry it reads comes to depend on it; what it read of the rows is recorded by the store's `Reader`, never
//! declared. A changed answer marks what depends on it, to the end of the chain (`replace`); a change of rows marks what read them (`step`, `touch`);
//! nothing is read again until its turn by priority. Work goes by expected gain over expected cost.
//!
//! INTERFACE (all of it here; written before the body).
//!   `Name { kind: String, args: Vec<String>, side: usize, supposing: Vec<String> }`   a question. `Name::new(kind, &args, side, &supposing)`;
//!       `text()` is its ONE written form, `kind(arg,arg)@side` and, where it supposes anything, `|if(s,s)`; the characters `\ ( ) , @ |` inside a part
//!       are written after a `\`, so the form is read one way only; the suppositions are a set (written sorted, each once). The text is the
//!       statement id of the question's entry.
//!   `How { Forced, Estimate, NotAsked }`   Forced: sound bounds (the answer lies in them); Estimate: a guess that bounds nothing; NotAsked: no way
//!       has answered (the bounds are the widest).
//!   `Answer { least: i64, most: i64, how: How, by: String, spent: u64, why_not: Vec<String> }`   bounds in the question's own whole-number unit, how
//!       they were got, the way that gave them (two ways met are written `a+b`), what was spent, and why it does not stand exactly.
//!   `trait Way`  THE ONE DOOR of a way of answering (after the door `Calculator` of the working space; game-free, in this crate):
//!       `name()`, `asks(&Name) -> bool`, `widest(&Name) -> (least, most)` (the widest bounds the way allows; a function of the name alone),
//!       `cost(&Name) -> u64` (what the next asking is expected to spend), `ask(&mut self, &Name, &mut Asker, allowance) -> Answer`,
//!       `ask_group(&mut self, &[Name], &mut Asker, allowance) -> Vec<Answer>` (the names of a loop answered whole: one answer each, in order).
//!   `Asker`  the only way a `Way` touches anything while it reads: `rows(relation, fixed)` and `holds(fact)` through the store's recording
//!       `Reader` (the read set is recorded, never declared), and `ask(&Name) -> Answer`, which hands back the other question's answer AS IT STANDS and
//!       records that the question being read depends on it. A name never seen is put at once, NotAsked, with its widest bounds.
//!   `Table`  over one `WorkingMemory`: `new()`; `want(Name, stake)` (a question the caller wants, with what it is worth to the caller; asked again,
//!       the greater stake is kept); `round(ways, rows, allowance) -> Option<Round>` (one reading; None when nothing is left to read);
//!       `run(ways, rows, budget) -> Ran { rounds, spent, left }`; `answer(&Name) -> Option<Answer>`; `step(Change) -> Moved` and `back() -> bool`
//!       (a change of rows and its undoing: marks only, nothing recomputed); `waiting() -> Vec<(Name, Vec<Name>)>` (each question with the names it
//!       depends on that do not yet stand); `counts() -> Counts`. Beside these, read only: `names()`, `marked()`, `meetings(&Name)`,
//!       `unit_of(&Name)` (the names of the loop a name was made one with), `memory()` (the store itself, for its written form).
//!   WHO CALLS IT: stage B's door, outside the layer crates, with the ways of a game (named in the plan, not built); today the tests of this crate.
//!
//! THE RULES OF THE TABLE.
//!   (1) A ROUND takes, among the entries that are CANDIDATES and READY, the one of greatest priority, and has it read by the way of least `cost`
//!       among those whose `asks` is true and that have not yet been tried on it since it was last made to stand anew (ties: the way's name, then
//!       its place in the slice). A candidate is an entry that is marked, or NotAsked, with a way left to try; or (so that two ways can meet, rule 3)
//!       an answered entry whose priority is above nothing and that has a way of its kind not yet tried. READY: none of the entries it depends on
//!       is itself a candidate (the bones B5: an entry is read when what it depends on stands; an entry read on a stale input would be read again).
//!       PRIORITY = stake x width / cost: the stake is the greatest of what is wanted of it and of everything that depends on it, to the end of the
//!       chain (none below nothing); the width is `most - least` of the bounds that still hold: the held ones for a Forced answer that stands and for
//!       NotAsked, the widest for a marked entry (its held bounds no longer stand) and for an Estimate (it bounds nothing); the cost is that of the
//!       way chosen, at least `LEAST_COST`. Ties: the name's text, the smaller first, so runs repeat exactly.
//!   (2) If what the new answer shows a reader (least, most, how) differs from the held answer, the entry is `replace`d and the store marks its
//!       dependents; if it is the same, the entry is `clear`ed (and rewritten without marking anyone where only what it read or who gave it changed).
//!   (3) MEETING. Two Forced answers to one name, the second given while the first still stands, are MET: least the greater least, most the lesser
//!       most, read sets and dependences joined; if they cannot meet (the greater least above the lesser most) the held one is kept with a why-not
//!       and the disagreement counted. An Estimate never narrows a Forced answer; an Estimate or a Forced answer replaces an Estimate or a NotAsked.
//!       An answer read again because the entry was marked REPLACES the held one, whatever its basis: a marked answer no longer stands. A way that
//!       answers NotAsked leaves a standing answer as it is, and leaves a marked one NotAsked at its widest.
//!   (4) A LOOP. When the way reading X asks Y and Y is X or already depends on X (to the end of the chain), the reading of X is abandoned (its
//!       answer is not kept) and the names ON the loop (every entry on a chain from Y down to X; a member of a loop made earlier brings its whole
//!       loop) are handed to `ask_group` of the same way. HOW IT IS HELD IN THE STORE, which refuses a cycle: the loop becomes ONE ENTRY of kind
//!       `UNIT_KIND`, named by its members' texts (sorted), whose pattern is what the whole reading read and which depends on what it asked outside
//!       the loop; every member is rewritten to read nothing itself and to depend on that entry ONLY, and holds its own answer. So the edges run
//!       member -> unit -> outside and no cycle is written. A row the whole reading read marks the unit and through it every member and everything
//!       that depends on a member. A member is never read alone again: when the unit is marked, the unit is the candidate and is read whole again
//!       (by the way that made it, else the least costly that asks every member). Inside a whole reading, asking a member gives its answer as it
//!       stands and records no dependence. A loop met while a unit is read makes a larger unit of the two (the old unit entry is removed); a unit
//!       is not broken up again when the loop it came from no longer holds.
//!   (5) `step(Change)` marks through the store's `step` and recomputes nothing; `back()` undoes it through the store's journal: entries, marks,
//!       meetings and answers (an answer is held in its entry) come back exactly. The tallies of `counts()` are of work done and are not undone.
//!   (6) `run` stops when no candidate is left (nothing marked or NotAsked that a way can still read) or when `spent` reaches the budget; each round
//!       is given what is left of the budget as its allowance; the names still marked or NotAsked come back in `left`.
//!   (7) Everything is deterministic: entries are walked by id or by text (the store's maps are ordered), ways by their place in the slice, the
//!       priority is a product of whole numbers read as a float the same way every time.
//!
//! WHERE AN ANSWER IS HELD: in its own entry, as the term of `Says::Lower` (a JSON text: the name, the answer, the ways tried since it last came to
//! stand anew, the readings, the unit it belongs to or the members it holds), the idiom of `cs_tactics::subgoal::entries`: the written form
//! (`to_json`) shows the answers, and `replace` carries the new answer in the same write that marks the dependents. THE STAKE WANTED of a name is
//! kept apart, in the store's journaled targets (`set_target`, key `asking.wanted|<text>`, undone by `back`): the store has no write that keeps an
//! entry's mark (`replace` clears it), so a caller wanting a marked question again must not rewrite its entry.
//!
//! WHAT A WAY CANNOT BE ASKED WHILE IT READS. The way now reading is borrowed for its reading, so its own `widest` cannot be asked for a name it
//! meets for the first time. The `Asker` hands such a name the widest of the OTHER ways that ask it (or `NO_WAY_WIDEST`); when the reading is over,
//! the name's widest is taken over every way, and if it differs from what was handed out the reading is done again at once (at most
//! `AGAIN_AT_ONCE` times; counted as `again`), now with the entry held; past that the entry is rewritten with `replace`, which marks the reader.
//! A name wanted before any round is held at `NO_WAY_WIDEST` until the next round reads its widest from the ways. Names first met in a round that
//! nothing depends on at its end (met by a reading abandoned at a loop, done again, or whose answer was not kept), not wanted and never read, are
//! removed at the end of the round.
//!
//! NOT IN IT, named: any way of any game (stage B); which question to ask first beyond the priority (learning it); an eviction rule (Kaveh: room is
//! made by one, never by a private store; not needed yet); a growing allowance for a way that ran out; cutting off a reading whose inputs were all
//! read again and stood (each marked entry is read again, as the bones say; the tallies `rereadings` and `changed` show what that costs); the
//! store's supposed nodes (`step_gap`): a supposition is part of a name here (the plan's answer (c)); a door from Python.
use crate::fact::Fact;
use crate::lemma::Lit;
use crate::statement::{Change, Holder, Says, Standing, Statement};
use crate::working::{Entry, EntryId, Reader, WorkingMemory};
use cs_base::logic::{FactIndex, Sym};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The owner of every entry the table writes (the store reads it only for equality).
pub const OWNER: &str = "asking";
/// The kind of the entry that holds a loop as one unit (the bones' `group(names)`); a question of a caller should not use it.
pub const UNIT_KIND: &str = "group";
/// The bounds held for a name no way asks (it can never be answered, and `How::NotAsked` says so), and handed for a name met first by the way now
/// reading when no other way asks it (the reading is then done again, see the head): a placeholder, no number is meant by it.
pub const NO_WAY_WIDEST: (i64, i64) = (0, 0);
/// The least expected cost a priority divides by (a way may say 0; the priority is then the gain itself).
pub const LEAST_COST: u64 = 1;
/// How many times one reading is done again at once because it met a name whose widest only the way now reading knew (see the head).
pub const AGAIN_AT_ONCE: u32 = 1;

const NOT_YET: &str = "not yet asked";
const NO_WAY: &str = "no way asks it";

// ---------------------------------------------------------------------------------------------------- the name, the answer

/// A question: its kind, its arguments, the side it is asked for, and what it supposes (a set).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name { pub kind: String, pub args: Vec<String>, pub side: usize, pub supposing: Vec<String> }

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() { if "\\(),@|".contains(ch) { out.push('\\'); } out.push(ch); }
    out
}

impl Name {
    pub fn new(kind: &str, args: &[&str], side: usize, supposing: &[&str]) -> Name {
        Name { kind: kind.to_string(), args: args.iter().map(|a| a.to_string()).collect(), side, supposing: supposing.iter().map(|s| s.to_string()).collect() }.canonical()
    }
    /// The same question with its suppositions sorted and each once.
    pub fn canonical(&self) -> Name {
        let mut n = self.clone();
        n.supposing.sort();
        n.supposing.dedup();
        n
    }
    /// The one written form (see the head).
    pub fn text(&self) -> String {
        let mut t = format!("{}({})@{}", escape(&self.kind), self.args.iter().map(|a| escape(a)).collect::<Vec<_>>().join(","), self.side);
        let c = self.canonical();
        if !c.supposing.is_empty() { t.push_str(&format!("|if({})", c.supposing.iter().map(|s| escape(s)).collect::<Vec<_>>().join(","))); }
        t
    }
    pub fn to_json(&self) -> Value { json!({"kind": self.kind, "args": self.args, "side": self.side, "supposing": self.canonical().supposing}) }
    pub fn from_json(v: &Value) -> Result<Name, String> {
        let texts = |k: &str| -> Result<Vec<String>, String> { v.get(k).and_then(|x| x.as_array()).ok_or_else(|| format!("a name has {k}"))?.iter().map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("{k} are texts"))).collect() };
        Ok(Name { kind: v.get("kind").and_then(|x| x.as_str()).ok_or("a name has a kind")?.to_string(), args: texts("args")?, side: v.get("side").and_then(|x| x.as_u64()).ok_or("a name has a side")? as usize, supposing: texts("supposing")? }.canonical())
    }
}

impl std::fmt::Display for Name { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.text()) } }

/// How an answer was got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How { Forced, Estimate, NotAsked }

impl How {
    pub fn word(self) -> &'static str { match self { How::Forced => "forced", How::Estimate => "estimate", How::NotAsked => "not_asked" } }
    pub fn from_word(w: &str) -> Option<How> { match w { "forced" => Some(How::Forced), "estimate" => Some(How::Estimate), "not_asked" => Some(How::NotAsked), _ => None } }
}

/// The answer to a question: bounds, how they were got, by which way, what was spent, and why it does not stand exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer { pub least: i64, pub most: i64, pub how: How, pub by: String, pub spent: u64, pub why_not: Vec<String> }

impl Answer {
    pub fn forced(least: i64, most: i64, by: &str, spent: u64) -> Answer { Answer { least, most, how: How::Forced, by: by.to_string(), spent, why_not: vec![] } }
    pub fn estimate(least: i64, most: i64, by: &str, spent: u64) -> Answer { Answer { least, most, how: How::Estimate, by: by.to_string(), spent, why_not: vec![] } }
    pub fn not_asked(least: i64, most: i64, why: &str) -> Answer { Answer { least, most, how: How::NotAsked, by: String::new(), spent: 0, why_not: vec![why.to_string()] } }
    /// What a reader of the answer sees: its bounds and its basis (rule 2 compares these).
    pub fn seen(&self) -> (i64, i64, How) { (self.least, self.most, self.how) }
    pub fn to_json(&self) -> Value { json!({"least": self.least, "most": self.most, "how": self.how.word(), "by": self.by, "spent": self.spent, "why_not": self.why_not}) }
    pub fn from_json(v: &Value) -> Result<Answer, String> {
        Ok(Answer {
            least: v.get("least").and_then(|x| x.as_i64()).ok_or("an answer has least")?,
            most: v.get("most").and_then(|x| x.as_i64()).ok_or("an answer has most")?,
            how: How::from_word(v.get("how").and_then(|x| x.as_str()).ok_or("an answer has how")?).ok_or("no such how")?,
            by: v.get("by").and_then(|x| x.as_str()).ok_or("an answer has by")?.to_string(),
            spent: v.get("spent").and_then(|x| x.as_u64()).ok_or("an answer has spent")?,
            why_not: v.get("why_not").and_then(|x| x.as_array()).ok_or("an answer has why_not")?.iter().map(|x| x.as_str().map(|s| s.to_string()).ok_or("a why-not is text")).collect::<Result<Vec<_>, _>>()?,
        })
    }
}

// ---------------------------------------------------------------------------------------------------- the door

/// THE ONE DOOR of a way of answering (see the head).
pub trait Way {
    fn name(&self) -> &'static str;
    fn asks(&self, q: &Name) -> bool;
    fn widest(&self, q: &Name) -> (i64, i64);
    fn cost(&self, q: &Name) -> u64;
    fn ask(&mut self, q: &Name, a: &mut Asker, allowance: u64) -> Answer;
    fn ask_group(&mut self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer>;
}

/// The widest bounds of the ways that ask the name (the least of their leasts, the greatest of their mosts); None when none asks it.
fn widest_of<'w>(ways: impl Iterator<Item = &'w dyn Way>, q: &Name) -> Option<(i64, i64)> {
    ways.filter(|w| w.asks(q)).map(|w| w.widest(q)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

fn span(least: i64, most: i64) -> f64 { (most as i128 - least as i128).max(0) as f64 }

// ---------------------------------------------------------------------------------------------------- what an entry holds

/// The term of a question's entry (or of a unit's).
#[derive(Debug, Clone, PartialEq)]
struct Held { name: Name, answer: Answer, tried: Vec<String>, filled: bool, readings: u64, unit: Option<String>, members: Vec<String> }

impl Held {
    fn new(name: Name, answer: Answer, filled: bool) -> Held { Held { name, answer, tried: vec![], filled, readings: 0, unit: None, members: vec![] } }
    fn is_unit(&self) -> bool { !self.members.is_empty() }
    fn to_json(&self) -> Value {
        json!({"name": self.name.to_json(), "answer": self.answer.to_json(), "tried": self.tried, "filled": self.filled, "readings": self.readings, "unit": self.unit, "members": self.members})
    }
    fn from_json(v: &Value) -> Result<Held, String> {
        let texts = |k: &str| -> Result<Vec<String>, String> { v.get(k).and_then(|x| x.as_array()).ok_or_else(|| format!("a held term has {k}"))?.iter().map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("{k} are texts"))).collect() };
        Ok(Held {
            name: Name::from_json(v.get("name").ok_or("a held term has a name")?)?,
            answer: Answer::from_json(v.get("answer").ok_or("a held term has an answer")?)?,
            tried: texts("tried")?,
            filled: v.get("filled").and_then(|x| x.as_bool()).ok_or("a held term has filled")?,
            readings: v.get("readings").and_then(|x| x.as_u64()).ok_or("a held term has readings")?,
            unit: v.get("unit").and_then(|x| x.as_str()).map(|s| s.to_string()),
            members: texts("members")?,
        })
    }
    /// The entry that holds this term, reading `pattern` and depending on `deps`.
    fn entry(&self, pattern: Vec<Lit>, deps: &[EntryId]) -> Entry {
        let st = Statement { id: self.name.text(), pattern, says: Says::Lower { term: self.to_json().to_string(), within: 0 }, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
        Entry::new(st, OWNER, &self.name.kind).depending_on(deps)
    }
}

fn must<T>(r: Result<T, String>, what: &str) -> T { r.unwrap_or_else(|e| panic!("asking: the store refused the table's own {what}: {e}")) }

fn held(mem: &WorkingMemory, id: EntryId) -> Held {
    let e = mem.get(id).unwrap_or_else(|| panic!("asking: no entry {id}"));
    match &e.statement.says {
        Says::Lower { term, .. } => must(serde_json::from_str::<Value>(term).map_err(|x| x.to_string()).and_then(|v| Held::from_json(&v)), "term"),
        _ => panic!("asking: the entry {id} holds no term of the table"),
    }
}

fn find_text(mem: &WorkingMemory, kind: &str, text: &str) -> Option<EntryId> {
    mem.by_kind(kind).into_iter().find(|&id| mem.get(id).is_some_and(|e| e.owner == OWNER && e.statement.id == text))
}

fn find(mem: &WorkingMemory, q: &Name) -> Option<EntryId> { find_text(mem, &q.kind, &q.text()) }

/// Count a meeting with a held name (the store's `put_named` finds it and counts; the entry handed is not written).
fn meet(mem: &mut WorkingMemory, q: &Name) { must(mem.put_named(Held::new(q.clone(), Answer::not_asked(0, 0, NOT_YET), false).entry(vec![], &[])), "meeting"); }

/// The key under which the stake wanted of a name is kept in the store's journaled targets (undone by `back` like the entries).
fn wanted_key(text: &str) -> String { format!("{OWNER}.wanted|{text}") }

fn wanted(mem: &WorkingMemory, text: &str) -> i64 { mem.target_of(&wanted_key(text)).and_then(|v| v.first().copied()).unwrap_or(0) }

/// Write an entry anew: `replace` where what a reader sees changed (the store marks its dependents); `clear` where nothing changed; else a rewrite
/// that marks no one (the store's `replace`, then the entries it newly marked are cleared again).
fn write(mem: &mut WorkingMemory, id: EntryId, e: Entry, changed: bool) {
    if changed { must(mem.replace(id, e), "replace"); return; }
    if mem.get(id) == Some(&e) { must(mem.clear(id), "clear"); return; }
    let t = must(mem.replace(id, e), "rewrite");
    for m in t.marked { must(mem.clear(m), "clear after a rewrite"); }
}

/// Every entry that depends on `id`, to the end of the chain.
fn dependents_closure(mem: &WorkingMemory, id: EntryId) -> BTreeSet<EntryId> {
    let mut out = BTreeSet::new();
    let mut todo = mem.dependents_of(id);
    while let Some(x) = todo.pop() { if out.insert(x) { todo.extend(mem.dependents_of(x)); } }
    out
}

/// The entries on a chain from `from` down to `to` (both counted): what `from` reaches and what reaches `to`.
fn on_paths(mem: &WorkingMemory, from: EntryId, to: EntryId) -> BTreeSet<EntryId> {
    let mut down = mem.depends_closure(from);
    down.insert(from);
    let mut up = dependents_closure(mem, to);
    up.insert(to);
    down.intersection(&up).copied().collect()
}

// ---------------------------------------------------------------------------------------------------- the asker

/// What one reading recorded.
struct Record { pattern: Vec<Lit>, asked: BTreeSet<EntryId>, fresh: Vec<(EntryId, (i64, i64))>, looped: Option<BTreeSet<EntryId>> }

/// The only way a `Way` touches anything while it reads (see the head).
pub struct Asker<'a> {
    mem: &'a mut WorkingMemory,
    reader: Reader<'a>,
    others: Vec<&'a dyn Way>,
    /// the entry being read: the question's, or the unit's
    unit: EntryId,
    /// the members of the unit being read (empty for one question)
    members: BTreeSet<EntryId>,
    asked: BTreeSet<EntryId>,
    fresh: Vec<(EntryId, (i64, i64))>,
    looped: Option<BTreeSet<EntryId>>,
}

impl<'a> Asker<'a> {
    /// The rows of a relation with the given arguments fixed (a None is left open); recorded as what the question read.
    pub fn rows(&self, relation: Sym, fixed: &[Option<Sym>]) -> Vec<Vec<Sym>> { self.reader.rows(relation, fixed) }
    /// Whether one row holds; recorded.
    pub fn holds(&self, f: &Fact) -> bool { self.reader.holds(f) }
    /// The answer of another question as it stands; the question being read comes to depend on it (see the head and rule 4).
    pub fn ask(&mut self, q: &Name) -> Answer {
        let q = q.canonical();
        if let Some(id) = find(self.mem, &q) {
            meet(self.mem, &q);
            if self.members.contains(&id) { return held(self.mem, id).answer; }
            if self.looped.is_none() && (id == self.unit || self.mem.depends_closure(id).contains(&self.unit)) { self.looped = Some(on_paths(self.mem, id, self.unit)); }
            self.asked.insert(id);
            return held(self.mem, id).answer;
        }
        let (least, most) = widest_of(self.others.iter().copied(), &q).unwrap_or(NO_WAY_WIDEST);
        let h = Held::new(q, Answer::not_asked(least, most, NOT_YET), false);
        let (id, _) = must(self.mem.put_named(h.entry(vec![], &[])), "put of a name met first");
        self.fresh.push((id, (least, most)));
        self.asked.insert(id);
        h.answer
    }
    fn finish(self) -> Record { Record { pattern: self.reader.finish().pattern, asked: self.asked, fresh: self.fresh, looped: self.looped } }
}

/// One reading by the way at `i`: of one question (`names` holds it alone) or of a unit's members whole.
#[allow(clippy::too_many_arguments)]
fn call(mem: &mut WorkingMemory, ways: &mut [&mut dyn Way], i: usize, rows: &FactIndex, unit: EntryId, members: &BTreeSet<EntryId>, names: &[Name], whole: bool, allowance: u64) -> (Vec<Answer>, Record) {
    let reader = mem.reader(rows);
    let (left, rest) = ways.split_at_mut(i);
    let (cur, right) = rest.split_first_mut().expect("asking: a way of the slice");
    let others: Vec<&dyn Way> = left.iter().chain(right.iter()).map(|w| &**w as &dyn Way).collect();
    let mut a = Asker { mem, reader, others, unit, members: members.clone(), asked: BTreeSet::new(), fresh: vec![], looped: None };
    let out = if whole { cur.ask_group(names, &mut a, allowance) } else { vec![cur.ask(&names[0], &mut a, allowance)] };
    (out, a.finish())
}

// ---------------------------------------------------------------------------------------------------- what the table hands back

/// One round: what was read (a question, or a unit), by which way, at what priority; the members of the unit read or made (empty for one
/// question); the answer held after it (None for a unit); the names whose answer a reader sees changed; whether it had been read before; what was
/// spent; whether a loop was met (the reading handed to `ask_group`); whether the reading was done again at once (see the head).
#[derive(Debug, Clone, PartialEq)]
pub struct Round { pub read: Name, pub way: String, pub priority: f64, pub unit: Vec<Name>, pub answer: Option<Answer>, pub changed: Vec<Name>, pub reread: bool, pub spent: u64, pub looped: bool, pub again: bool }

/// What `run` did: its rounds in order, what they spent, and the names still marked or NotAsked.
#[derive(Debug, Clone, PartialEq)]
pub struct Ran { pub rounds: Vec<Round>, pub spent: u64, pub left: Vec<Name> }

/// What a change of rows did: the depth of the store's path, the names it marked (by text), and what the store looked at.
#[derive(Debug, Clone, PartialEq)]
pub struct Moved { pub depth: usize, pub marked: Vec<Name>, pub looked_at: usize }

/// The tallies: entries held (units among them), meetings, rounds, re-readings (a round of an entry or unit read before), re-readings after which
/// some answer a reader sees changed, loops made one unit, readings abandoned at a loop, readings done again at once, forced answers that did not meet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts { pub entries: usize, pub meetings: u64, pub rounds: u64, pub rereadings: u64, pub changed: u64, pub units: u64, pub abandoned: u64, pub again: u64, pub disagreed: u64 }

#[derive(Debug, Clone, Copy, Default)]
struct Tally { rounds: u64, rereadings: u64, changed: u64, units: u64, abandoned: u64, again: u64, disagreed: u64 }

#[derive(Debug, Clone)]
struct Cand { id: EntryId, way: usize, priority: f64, text: String, unit: bool }

enum Got { Done(Vec<Answer>, Record), Looped(BTreeSet<EntryId>) }

#[derive(Debug, Clone, Copy, PartialEq)]
enum Keep { New, Held, Union }

/// Rule 3: the answer to hold, given the one held and the one just given (see the head); what it read is that of the new reading, of the held one,
/// or of both; and whether two forced answers failed to meet.
fn combine(held: &Answer, new: Answer, stale: bool, widest: (i64, i64)) -> (Answer, Keep, bool) {
    if stale || held.how == How::NotAsked {
        if new.how == How::NotAsked { return (Answer { least: widest.0, most: widest.1, ..new }, Keep::New, false); }
        return (new, Keep::New, false);
    }
    match (held.how, new.how) {
        (_, How::NotAsked) | (How::Forced, How::Estimate) => (held.clone(), Keep::Held, false),
        (How::Forced, How::Forced) => {
            let (least, most) = (held.least.max(new.least), held.most.min(new.most));
            if least > most {
                let mut a = held.clone();
                a.why_not.push(format!("the forced answer of {} ({}..{}) does not meet this one", new.by, new.least, new.most));
                return (a, Keep::Held, true);
            }
            let mut why: Vec<String> = if least == most { vec![] } else { held.why_not.iter().chain(new.why_not.iter()).cloned().collect() };
            why.dedup();
            (Answer { least, most, how: How::Forced, by: join_by(&held.by, &new.by), spent: held.spent + new.spent, why_not: why }, Keep::Union, false)
        }
        _ => (new, Keep::New, false),
    }
}

fn join_by(a: &str, b: &str) -> String {
    let mut all: Vec<&str> = a.split('+').chain(b.split('+')).filter(|s| !s.is_empty()).collect();
    all.sort();
    all.dedup();
    all.join("+")
}

// ---------------------------------------------------------------------------------------------------- the table

/// The table of questions over one working memory (see the head).
#[derive(Debug, Clone, Default)]
pub struct Table { mem: WorkingMemory, tally: Tally }

impl Table {
    pub fn new() -> Table { Table::default() }

    /// The store the table is held in (read only: for its written form and its own questions).
    pub fn memory(&self) -> &WorkingMemory { &self.mem }

    /// A question the caller wants, with what it is worth to the caller; a name asked again keeps the greater stake.
    pub fn want(&mut self, q: Name, stake: i64) {
        let q = q.canonical();
        match find(&self.mem, &q) {
            Some(_) => meet(&mut self.mem, &q),
            None => { must(self.mem.put_named(Held::new(q.clone(), Answer::not_asked(NO_WAY_WIDEST.0, NO_WAY_WIDEST.1, NOT_YET), false).entry(vec![], &[])), "put of a wanted name"); }
        }
        let text = q.text();
        if stake > wanted(&self.mem, &text) { self.mem.set_target(&wanted_key(&text), vec![stake]); }
    }

    /// The answer held for a name (None where it is not held, or is a unit's name).
    pub fn answer(&self, q: &Name) -> Option<Answer> {
        let h = held(&self.mem, find(&self.mem, &q.canonical())?);
        (!h.is_unit()).then_some(h.answer)
    }

    /// How often a held name was met again (asked or wanted after it was put).
    pub fn meetings(&self, q: &Name) -> u64 { find(&self.mem, &q.canonical()).map_or(0, |id| self.mem.meetings(id)) }

    /// Every question held, by text (the units left out).
    pub fn names(&self) -> Vec<Name> { self.questions().into_iter().map(|(_, h)| h.name).collect() }

    /// Every name marked now, questions and units, by text.
    pub fn marked(&self) -> Vec<Name> {
        let mut v: Vec<Name> = self.mem.marked_ids().into_iter().map(|id| held(&self.mem, id).name).collect();
        v.sort_by_key(|n| n.text());
        v
    }

    /// The names of the loop a question was made one unit with (None where it is in none).
    pub fn unit_of(&self, q: &Name) -> Option<Vec<Name>> {
        let h = held(&self.mem, find(&self.mem, &q.canonical())?);
        let u = find_text(&self.mem, UNIT_KIND, h.unit.as_deref()?)?;
        Some(self.members_of(u).into_iter().map(|m| held(&self.mem, m).name).collect())
    }

    /// Each question (and unit) with the names it depends on that do not yet stand (marked, or NotAsked), by text.
    pub fn waiting(&self) -> Vec<(Name, Vec<Name>)> {
        let mut out: Vec<(Name, Vec<Name>)> = vec![];
        for id in self.mem.by_owner(OWNER) {
            let mut waits: Vec<Name> = self.mem.get(id).map(|e| e.depends_on.clone()).unwrap_or_default().into_iter().filter(|&d| !self.stands(d)).map(|d| held(&self.mem, d).name).collect();
            if waits.is_empty() { continue; }
            waits.sort_by_key(|n| n.text());
            out.push((held(&self.mem, id).name, waits));
        }
        out.sort_by_key(|(n, _)| n.text());
        out
    }

    pub fn counts(&self) -> Counts {
        let t = self.tally;
        Counts { entries: self.mem.len(), meetings: self.mem.meetings_total(), rounds: t.rounds, rereadings: t.rereadings, changed: t.changed, units: t.units, abandoned: t.abandoned, again: t.again, disagreed: t.disagreed }
    }

    /// A change of rows: the store marks what read them and what depends on that; nothing is read again here.
    pub fn step(&mut self, c: Change) -> Moved {
        let s = self.mem.step(c);
        let mut marked: Vec<Name> = s.touched.marked.iter().map(|&id| held(&self.mem, id).name).collect();
        marked.sort_by_key(|n| n.text());
        Moved { depth: s.node, marked, looked_at: s.touched.looked_at }
    }

    /// Undo the last change and everything done since, exactly (false at the root).
    pub fn back(&mut self) -> bool { self.mem.back() }

    /// Rounds until no candidate is left or the budget is spent (rule 6).
    pub fn run(&mut self, ways: &mut [&mut dyn Way], rows: &FactIndex, budget: u64) -> Ran {
        let (mut rounds, mut spent) = (vec![], 0u64);
        while spent < budget {
            match self.round(ways, rows, budget - spent) { Some(r) => { spent += r.spent; rounds.push(r); } None => break }
        }
        Ran { rounds, spent, left: self.left() }
    }

    /// One reading (rules 1 to 4); None when no candidate is left.
    pub fn round(&mut self, ways: &mut [&mut dyn Way], rows: &FactIndex, allowance: u64) -> Option<Round> {
        self.fill(ways);
        let c = self.choose(ways)?;
        self.tally.rounds += 1;
        let way = ways[c.way].name().to_string();
        let h = held(&self.mem, c.id);
        let mut round = Round { read: h.name.clone(), way: way.clone(), priority: c.priority, unit: vec![], answer: None, changed: vec![], reread: h.readings > 0, spent: 0, looped: false, again: false };
        let mut fresh_all: Vec<EntryId> = vec![];
        if c.unit {
            let members = self.members_of(c.id);
            self.read_unit(ways, rows, c.way, c.id, members, allowance, &mut round, &mut fresh_all);
        } else {
            let stale = self.mem.marked(c.id);
            match self.read(ways, rows, c.way, c.id, &BTreeSet::new(), std::slice::from_ref(&h.name), false, allowance, &mut round, &mut fresh_all) {
                Got::Looped(p) => {
                    self.tally.abandoned += 1;
                    round.looped = true;
                    let (uid, members) = self.form_unit(&way, p);
                    self.read_unit(ways, rows, c.way, uid, members, allowance, &mut round, &mut fresh_all);
                }
                Got::Done(out, rec) => {
                    self.settle_one(ways, c.id, stale, out, &rec, &way, &mut round);
                    self.fill_fresh(ways, &rec.fresh);
                }
            }
            round.answer = self.answer(&h.name);
        }
        if round.reread { self.tally.rereadings += 1; if !round.changed.is_empty() { self.tally.changed += 1; } }
        self.sweep(fresh_all);
        Some(round)
    }

    // ------------------------------------------------------------------------------------------------ inside a round

    fn questions(&self) -> Vec<(EntryId, Held)> {
        let mut v: Vec<(EntryId, Held)> = self.mem.by_owner(OWNER).into_iter().map(|id| (id, held(&self.mem, id))).filter(|(_, h)| !h.is_unit()).collect();
        v.sort_by_key(|(_, h)| h.name.text());
        v
    }

    fn left(&self) -> Vec<Name> {
        self.questions().into_iter().filter(|(id, h)| self.mem.marked(*id) || h.answer.how == How::NotAsked).map(|(_, h)| h.name).collect()
    }

    fn stands(&self, id: EntryId) -> bool { !self.mem.marked(id) && { let h = held(&self.mem, id); h.is_unit() || h.answer.how != How::NotAsked } }

    /// The members of a unit, in the order of their text.
    fn members_of(&self, uid: EntryId) -> Vec<EntryId> {
        let mut v: Vec<(String, EntryId)> = self.mem.dependents_of(uid).into_iter().map(|m| (held(&self.mem, m).name.text(), m)).collect();
        v.sort();
        v.into_iter().map(|(_, m)| m).collect()
    }

    /// The widest of every NotAsked entry put without it (a name wanted before the ways were at hand) is read from the ways.
    fn fill(&mut self, ways: &[&mut dyn Way]) {
        for id in self.mem.by_owner(OWNER) {
            let mut h = held(&self.mem, id);
            if h.filled || h.is_unit() { continue; }
            let (w, why) = match widest_of(ways.iter().map(|w| &**w as &dyn Way), &h.name) { Some(w) => (w, NOT_YET), None => (NO_WAY_WIDEST, NO_WAY) };
            let changed = (h.answer.least, h.answer.most) != w;
            h.answer = Answer::not_asked(w.0, w.1, why);
            h.filled = true;
            let e = self.mem.get(id).cloned().expect("held");
            write(&mut self.mem, id, h.entry(e.statement.pattern, &e.depends_on), changed);
        }
    }

    /// The names first met by a reading get the widest of every way (the way that read is free again); where that differs from what was handed out,
    /// the entry is replaced, which marks whoever came to depend on it.
    fn fill_fresh(&mut self, ways: &[&mut dyn Way], fresh: &[(EntryId, (i64, i64))]) {
        for &(id, handed) in fresh {
            if self.mem.get(id).is_none() { continue; }
            let mut h = held(&self.mem, id);
            if h.filled { continue; }
            let (w, why) = match widest_of(ways.iter().map(|w| &**w as &dyn Way), &h.name) { Some(w) => (w, NOT_YET), None => (NO_WAY_WIDEST, NO_WAY) };
            h.answer = Answer::not_asked(w.0, w.1, why);
            h.filled = true;
            let e = self.mem.get(id).cloned().expect("held");
            write(&mut self.mem, id, h.entry(e.statement.pattern, &e.depends_on), w != handed);
        }
    }

    fn differs(&self, ways: &[&mut dyn Way], fresh: &[(EntryId, (i64, i64))]) -> bool {
        fresh.iter().any(|(id, handed)| self.mem.get(*id).is_some() && widest_of(ways.iter().map(|w| &**w as &dyn Way), &held(&self.mem, *id).name).unwrap_or(NO_WAY_WIDEST) != *handed)
    }

    /// Names first met in this round that nothing came to depend on, not wanted and never read, are taken out again.
    fn sweep(&mut self, mut fresh: Vec<EntryId>) {
        fresh.sort();
        fresh.dedup();
        for id in fresh {
            if self.mem.get(id).is_none() || !self.mem.dependents_of(id).is_empty() { continue; }
            let h = held(&self.mem, id);
            if wanted(&self.mem, &h.name.text()) <= 0 && h.answer.how == How::NotAsked && h.readings == 0 && !h.is_unit() && h.unit.is_none() { must(self.mem.remove(id).map(|_| ()), "removal of a name nothing waits on"); }
        }
    }

    /// Rule 1: the candidate to read, and by which way.
    fn choose(&self, ways: &[&mut dyn Way]) -> Option<Cand> {
        let all: Vec<&dyn Way> = ways.iter().map(|w| &**w as &dyn Way).collect();
        let helds: BTreeMap<EntryId, Held> = self.mem.by_owner(OWNER).into_iter().map(|id| (id, held(&self.mem, id))).collect();
        let mut stake: BTreeMap<EntryId, i64> = BTreeMap::new();
        for (&id, h) in &helds {
            let w = wanted(&self.mem, &h.name.text());
            if w <= 0 { continue; }
            for z in std::iter::once(id).chain(self.mem.depends_closure(id)) { let s = stake.entry(z).or_insert(0); *s = (*s).max(w); }
        }
        let mut unit_of: BTreeMap<EntryId, EntryId> = BTreeMap::new();
        for (&id, h) in &helds { if h.is_unit() { for m in self.mem.dependents_of(id) { unit_of.insert(m, id); } } }
        let widest_width = |q: &Name| widest_of(all.iter().copied(), q).map_or(0.0, |(l, m)| span(l, m));
        let mut cands: Vec<Cand> = vec![];
        for (&id, h) in &helds {
            if h.unit.is_some() { continue; }
            let marked = self.mem.marked(id);
            let st = stake.get(&id).copied().unwrap_or(0).max(0) as f64;
            if h.is_unit() {
                if !marked { continue; }
                let members: Vec<Name> = self.members_of(id).into_iter().map(|m| helds[&m].name.clone()).collect();
                let by_maker = all.iter().position(|w| w.name() == h.answer.by);
                let by_cost = (0..all.len()).filter(|&i| members.iter().all(|m| all[i].asks(m))).min_by_key(|&i| (members.iter().map(|m| all[i].cost(m)).sum::<u64>(), all[i].name(), i));
                let Some(i) = by_maker.or(by_cost) else { continue };
                let cost = members.iter().map(|m| all[i].cost(m)).sum::<u64>().max(LEAST_COST);
                let width: f64 = members.iter().map(&widest_width).sum();
                cands.push(Cand { id, way: i, priority: st * width / cost as f64, text: h.name.text(), unit: true });
                continue;
            }
            let tried: &[String] = if marked { &[] } else { &h.tried };
            let Some(i) = (0..all.len()).filter(|&i| all[i].asks(&h.name) && !tried.iter().any(|t| t == all[i].name())).min_by_key(|&i| (all[i].cost(&h.name), all[i].name(), i)) else { continue };
            let by_rule = marked || h.answer.how == How::NotAsked;
            let width = if marked || h.answer.how == How::Estimate { widest_width(&h.name) } else { span(h.answer.least, h.answer.most) };
            let priority = st * width / all[i].cost(&h.name).max(LEAST_COST) as f64;
            if !by_rule && priority <= 0.0 { continue; }
            cands.push(Cand { id, way: i, priority, text: h.name.text(), unit: false });
        }
        let ids: BTreeSet<EntryId> = cands.iter().map(|c| c.id).collect();
        let blocks = |d: &EntryId| ids.contains(d) || unit_of.get(d).is_some_and(|u| ids.contains(u));
        let ready: Vec<&Cand> = cands.iter().filter(|c| !self.mem.get(c.id).is_some_and(|e| e.depends_on.iter().any(blocks))).collect();
        let pool: Vec<&Cand> = if ready.is_empty() { cands.iter().collect() } else { ready };
        pool.into_iter().max_by(|a, b| a.priority.partial_cmp(&b.priority).unwrap_or(std::cmp::Ordering::Equal).then_with(|| b.text.cmp(&a.text))).cloned()
    }

    /// One reading, done again at once where it met a name whose widest only the way now reading knew (see the head).
    #[allow(clippy::too_many_arguments)]
    fn read(&mut self, ways: &mut [&mut dyn Way], rows: &FactIndex, i: usize, unit: EntryId, members: &BTreeSet<EntryId>, names: &[Name], whole: bool, allowance: u64, round: &mut Round, fresh_all: &mut Vec<EntryId>) -> Got {
        let mut again = 0;
        loop {
            let (out, mut rec) = call(&mut self.mem, ways, i, rows, unit, members, names, whole, allowance.saturating_sub(round.spent));
            round.spent += out.iter().map(|a| a.spent).sum::<u64>();
            fresh_all.extend(rec.fresh.iter().map(|f| f.0));
            if let Some(p) = rec.looped.take() { self.fill_fresh(ways, &rec.fresh); return Got::Looped(p); }
            if again < AGAIN_AT_ONCE && self.differs(ways, &rec.fresh) {
                self.fill_fresh(ways, &rec.fresh);
                again += 1;
                round.again = true;
                self.tally.again += 1;
                continue;
            }
            return Got::Done(out, rec);
        }
    }

    /// Rules 2 and 3 for one question read.
    #[allow(clippy::too_many_arguments)]
    fn settle_one(&mut self, ways: &[&mut dyn Way], id: EntryId, stale: bool, out: Vec<Answer>, rec: &Record, way: &str, round: &mut Round) {
        let mut h = held(&self.mem, id);
        let new = out.into_iter().next().unwrap_or_else(|| Answer::not_asked(h.answer.least, h.answer.most, "the way gave no answer"));
        let widest = widest_of(ways.iter().map(|w| &**w as &dyn Way), &h.name).unwrap_or(NO_WAY_WIDEST);
        let (answer, keep, disagreed) = combine(&h.answer, new, stale, widest);
        if disagreed { self.tally.disagreed += 1; }
        let e = self.mem.get(id).cloned().expect("held");
        let (pattern, deps): (Vec<Lit>, Vec<EntryId>) = match keep {
            Keep::New => (rec.pattern.clone(), rec.asked.iter().copied().collect()),
            Keep::Held => (e.statement.pattern.clone(), e.depends_on.clone()),
            Keep::Union => {
                let mut p = e.statement.pattern.clone();
                for l in &rec.pattern { if !p.contains(l) { p.push(l.clone()); } }
                (p, e.depends_on.iter().copied().chain(rec.asked.iter().copied()).collect())
            }
        };
        let changed = h.answer.seen() != answer.seen();
        h.answer = answer;
        if stale { h.tried.clear(); }
        if !h.tried.iter().any(|t| t == way) { h.tried.push(way.to_string()); }
        h.readings += 1;
        h.filled = true;
        write(&mut self.mem, id, h.entry(pattern, &deps), changed);
        if changed { round.changed.push(h.name); }
    }

    /// Rule 4: the entries on a loop become one unit (see the head); returns the unit's entry and its members in the order of their text.
    fn form_unit(&mut self, way: &str, on_loop: BTreeSet<EntryId>) -> (EntryId, Vec<EntryId>) {
        let (mut members, mut old) = (BTreeSet::new(), BTreeSet::new());
        for z in on_loop {
            let h = held(&self.mem, z);
            if h.is_unit() { old.insert(z); members.extend(self.mem.dependents_of(z)); continue; }
            members.insert(z);
            if let Some(u) = h.unit.as_deref().and_then(|t| find_text(&self.mem, UNIT_KIND, t)) { old.insert(u); members.extend(self.mem.dependents_of(u)); }
        }
        let mut ms: Vec<(String, EntryId)> = members.into_iter().map(|m| (held(&self.mem, m).name.text(), m)).collect();
        ms.sort();
        let first_side = held(&self.mem, ms[0].1).name.side;
        let uname = Name { kind: UNIT_KIND.to_string(), args: ms.iter().map(|(t, _)| t.clone()).collect(), side: first_side, supposing: vec![] };
        let mut uh = Held::new(uname.clone(), Answer { least: 0, most: 0, how: How::NotAsked, by: way.to_string(), spent: 0, why_not: vec![] }, true);
        uh.members = ms.iter().map(|(t, _)| t.clone()).collect();
        let (uid, _) = must(self.mem.put_named(uh.entry(vec![], &[])), "put of a unit");
        for &(_, m) in &ms {
            let mut h = held(&self.mem, m);
            h.unit = Some(uname.text());
            write(&mut self.mem, m, h.entry(vec![], &[uid]), false);
        }
        for u in old { if u != uid { must(self.mem.remove(u).map(|_| ()), "removal of a unit taken into a larger one"); } }
        self.tally.units += 1;
        (uid, ms.into_iter().map(|(_, m)| m).collect())
    }

    /// A unit read whole; a loop met on the way makes a larger unit, read whole in its turn.
    #[allow(clippy::too_many_arguments)]
    fn read_unit(&mut self, ways: &mut [&mut dyn Way], rows: &FactIndex, i: usize, mut uid: EntryId, mut members: Vec<EntryId>, allowance: u64, round: &mut Round, fresh_all: &mut Vec<EntryId>) {
        let way = ways[i].name().to_string();
        loop {
            let names: Vec<Name> = members.iter().map(|&m| held(&self.mem, m).name).collect();
            let set: BTreeSet<EntryId> = members.iter().copied().collect();
            round.unit = names.clone();
            match self.read(ways, rows, i, uid, &set, &names, true, allowance, round, fresh_all) {
                Got::Looped(p) => {
                    self.tally.abandoned += 1;
                    round.looped = true;
                    (uid, members) = self.form_unit(&way, p);
                }
                Got::Done(out, rec) => {
                    self.settle_unit(ways, uid, &members, out, &rec, &way, round);
                    self.fill_fresh(ways, &rec.fresh);
                    round.unit = members.iter().map(|&m| held(&self.mem, m).name).collect();
                    return;
                }
            }
        }
    }

    /// Rules 2 and 3 for a unit read whole: the unit's entry holds what the reading read and asked; each member its answer (a member's answer is
    /// always replaced: it was given while the loop was open, or the unit was marked).
    #[allow(clippy::too_many_arguments)]
    fn settle_unit(&mut self, ways: &[&mut dyn Way], uid: EntryId, members: &[EntryId], out: Vec<Answer>, rec: &Record, way: &str, round: &mut Round) {
        let mut uh = held(&self.mem, uid);
        uh.tried = vec![way.to_string()];
        uh.readings += 1;
        uh.answer.by = way.to_string();
        uh.answer.spent = out.iter().map(|a| a.spent).sum();
        let deps: Vec<EntryId> = rec.asked.iter().copied().collect();
        write(&mut self.mem, uid, uh.entry(rec.pattern.clone(), &deps), false);
        for (k, &m) in members.iter().enumerate() {
            let mut h = held(&self.mem, m);
            let a = out.get(k).cloned().unwrap_or_else(|| Answer::not_asked(0, 0, "the way gave no answer for it"));
            let widest = widest_of(ways.iter().map(|w| &**w as &dyn Way), &h.name).unwrap_or(NO_WAY_WIDEST);
            let (answer, _, _) = combine(&h.answer, a, true, widest);
            let changed = h.answer.seen() != answer.seen();
            h.answer = answer;
            h.tried = vec![way.to_string()];
            h.readings += 1;
            h.filled = true;
            write(&mut self.mem, m, h.entry(vec![], &[uid]), changed);
            if changed { round.changed.push(h.name); }
        }
    }
}
