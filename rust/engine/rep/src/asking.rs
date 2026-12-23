//! THE TABLE OF QUESTIONS, STAGE A OF THE BONES OF REASONING THAT ITERATES, WITH ITS FOUR REPAIRS (SYSTEM_SPEC 9, the bullet "DERIVED FACTS", its
//! part on interacting frames resolved as questions in the one working memory and Kaveh's decisions of 2026-12-22: in Rust, all the information in
//! one table, every way of answering behind one door `Way`; docs/ANALYST_PLAN.md, the notes of 2026-12-22 "THE BONES OF REASONING THAT ITERATES" and
//! "THE BUILD IN THREE STAGES"; SYSTEM_SPEC 11, the table "THE ANALYSIS CORE, ONE DESIGN", row "The memory of an analysis": the owner is
//! `cs_rep::working`, used here and not copied). Game-free: it knows questions by name, rows by relation and numbers by value, and nothing of what
//! any of them means. The repairs (2026-12-22, after stage A was merged): the door takes `&self`; what STANDS; the EARLY CUTOFF; the cost of a round
//! does not grow with the table.
//!
//! WHAT IT IS. A question is an entry of ONE `WorkingMemory`, known by its NAME (its kind, its arguments, the side it is asked for and what it
//! supposes): the name is the query and the key in one, so the same name is the same entry and one answer serves every asker (`put_named`, the
//! meeting counted). An answer is BOUNDS WITH A BASIS. A question asked and not yet answered is itself an entry, held at its widest bounds and
//! `How::NotAsked`: that entry is the mark "someone waits on this". Asking is depending: a way that asks another question while it reads one gets the
//! other's answer as it stands and the entry it reads comes to depend on it; what it read of the rows is recorded by the store's `Reader`, never
//! declared. A changed answer marks what depends on it, to the end of the chain (`replace`); a change of rows marks what read them (`step`, `touch`);
//! nothing is read again until its turn by priority, and an entry whose inputs were all verified unchanged is verified without being read.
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
//!   `trait Way`  THE ONE DOOR of a way of answering (after the door `Calculator` of the working space; game-free, in this crate). EVERY METHOD TAKES
//!       `&self`; a way that keeps something of its own (a count, a cache of its own reading) keeps it behind its own interior mutability.
//!       `name()`, `asks(&Name) -> bool`, `widest(&Name) -> (least, most)` (the widest bounds the way allows; a function of the name alone),
//!       `cost(&Name) -> u64` (what the next asking is expected to spend), `ask(&self, &Name, &mut Asker, allowance) -> Answer`,
//!       `ask_group(&self, &[Name], &mut Asker, allowance) -> Vec<Answer>` (the names of a loop answered whole: one answer each, in order).
//!       A way is taken to answer the same from the same rows read and the same answers asked (the early cutoff rests on it).
//!   `Asker`  the only way a `Way` touches anything while it reads: `rows(relation, fixed)` and `holds(fact)` through the store's recording
//!       `Reader` (the read set is recorded, never declared), and `ask(&Name) -> Answer`, which hands back the other question's answer AS IT STANDS and
//!       records that the question being read depends on it. A name never seen is put at once, NotAsked, with its TRUE widest: the widest over
//!       every way that asks it, the way now reading included (the Asker holds the ways).
//!   `Table`  over one `WorkingMemory`: `new()`; `want(Name, stake)` (a question the caller wants, with what it is worth to the caller; asked again,
//!       the greater stake is kept; it takes no ways, so a name wanted and never seen is held at `NO_WAY_WIDEST` until the next round reads its
//!       widest); `round(ways: &[&dyn Way], rows, allowance) -> Option<Round>` (one reading; None when nothing is left to read);
//!       `run(ways, rows, budget) -> Ran { rounds, spent, left }`; `answer(&Name) -> Option<Answer>` (the bounds held, standing or not);
//!       `stands(&Name) -> bool`; `left() -> Vec<Name>` (every question that does not stand); `step(Change) -> Moved` and `back() -> bool` (a change
//!       of rows and its undoing: marks only, nothing recomputed); `waiting() -> Vec<(Name, Vec<Name>)>` (each entry with the names it depends on
//!       that do not stand); `counts() -> Counts`; `work()` (readings and cutoffs by kind of question); `inputs(&Name)` (what an entry depends on). Beside these, read only: `names()`, `marked()`, `meetings(&Name)`, `unit_of(&Name)` (the names of
//!       the loop a name was made one with), `memory()` (the store itself, for its written form), and for tests `views_agree(ways)` (the views
//!       beside the store rebuilt from the store alone and compared with those kept).
//!   WHO CALLS IT: stage B's door, outside the layer crates, with the ways of a game (named in the plan, not built); today the tests of this crate.
//!
//! WHAT STANDS. An answer STANDS when its entry is not marked, is not NotAsked (a loop's unit entry has no answer of its own and stands when it is not
//! marked), and everything it depends on, to the end of the chain, stands. `answer` gives the bounds held whether they stand or not; `left` lists
//! every question that does not stand, so a reader that used a stale or a waiting answer is in `left` when the budget ends first.
//!
//! THE RULES OF THE TABLE.
//!   (1) A ROUND takes, among the entries that are CANDIDATES and READY, the one of greatest priority, and has it read by the way of least `cost`
//!       among those whose `asks` is true and that have not yet been tried on it since it was last made to stand anew (ties: the way's name, then
//!       its place in the slice). A candidate is an entry that is marked, or NotAsked, with a way left to try; or (so that two ways can meet, rule 3)
//!       an answered entry whose priority is above nothing and that has a way of its kind not yet tried. READY: nothing it depends on, to the end of
//!       the chain, is a candidate (the bones B5: an entry is read when what it depends on stands or cannot be helped; an entry read on an input that
//!       is still to be read would be read again).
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
//!       stands and records no dependence. A loop met while a unit is read makes a larger unit of the two (the old unit entry is removed).
//!   (5) THE EARLY CUTOFF (the rule of incremental computation: an entry all of whose inputs were verified unchanged is verified without being
//!       read). A marked entry that was not marked directly (`WorkingMemory::marked_directly` is false: no row it read itself changed), everything
//!       it depends on standing, and none of whose direct dependences shows another (least, most, how) than when this entry was last read, is
//!       `clear`ed without calling any way (a unit so cut clears its members with it); counted as `cut`, named in the round's `cut`. What an entry saw
//!       of each direct dependence when it was last read is kept in the store's journaled targets (`set_target`, key `asking.seen|<id>`, the numbers
//!       id, least, most, how for each), so `back` leaves it right. Cutoffs are made between readings (at the start and the end of each round),
//!       never while a `back` is undone.
//!       THE KIND `Cutoff::Read` (stage F, 2026-12-23; SYSTEM_SPEC 9, 'DERIVED FACTS', (15); the door `Table::cutoff`, the kind used): the rule
//!       also holds for an entry whose own rows changed AND CAME BACK. When a marked question's turn has come (it is the round's choice),
//!       everything it depends on standing and showing what it showed at its last reading, and the literals its last reading recorded, asked
//!       of the rows now, give the rows they gave then, it is cleared without calling any way and the round chooses again (counted in `cut` and
//!       in `cut_read`). What the reading read is kept as one number beside the entry (key `asking.rows|<id>`, journaled). The verifying trace
//!       of the build systems (Mokhov, Mitchell, Peyton Jones, "Build systems a la carte"): ONE reading is remembered, not several.
//!       THE ORDER OF TWO MARKED ENTRIES, ONE ABOVE THE OTHER, is a door (`Table::order`, `Order`): `Below` (rule 1 as it stands, the default) and
//!       `Above` (an entry whose own rows changed is read before what it depended on; see the door).
//!   (6) `step(Change)` marks through the store's `step` and recomputes nothing; `back()` undoes it through the store's journal: entries, marks,
//!       meetings, answers, stakes wanted and what each entry saw come back exactly. The tallies of `counts()` are of work done and are not undone.
//!   (7) `run` stops when no candidate is left (nothing marked or NotAsked that a way can still read) or when `spent` reaches the budget; each round
//!       is given what is left of the budget as its allowance; `left` comes back with the names that do not stand.
//!   (8) Everything is deterministic: entries are walked by id or by text (every map is ordered), ways by their place in the slice, the priority is a
//!       product of whole numbers read as a float the same way every time.
//!
//! WHERE AN ANSWER IS HELD: in its own entry, as the term of `Says::Lower` (a JSON text: the name, the answer, the ways tried since it last came to
//! stand anew, the readings, the unit it belongs to or the members it holds), the idiom of `cs_tactics::subgoal::entries`: the written form
//! (`to_json`) shows the answers, and `replace` carries the new answer in the same write that marks the dependents. THE STAKE WANTED of a name is
//! kept in the store's journaled targets (key `asking.wanted|<text>`): the store has no write that keeps an entry's mark (`replace` clears it), so
//! wanting a marked question again must not rewrite its entry.
//!
//! THE VIEWS BESIDE THE STORE (derived, never the source; rebuildable from the store and the ways alone, `views_agree`): the term of each entry as
//! parsed (parsed once at each write: the writer hands the parsed form; after a `back`, the entries written under the undone node are parsed again
//! from the store and nothing else is trusted), its dependences and its text; the stake of each entry; whether it stands; the candidates with their
//! way and priority; the entries with a candidate below them; and the READY candidates in an ordered set, so that choosing a round is the first
//! element of that set. Each is kept by its own worklist: a write marks what it may have changed (the entry, what the store newly marked, the
//! dependences gained or lost) and the worklists go up or down the chain only as far as a value changes. The candidates' priorities need the ways:
//! they are valued at the start and the end of each round (and again from nothing when the names of the ways handed in differ from the last).
//! WHERE A ROUND'S TIME STILL GOES: the store's `Reader::rows` filters every row of the relation asked (layer 0's `FactIndex` keeps the rows of a
//! relation in one list with no index by argument), so a reading costs as many rows as its relation has; the test of a loop walks the dependences
//! of each answer asked, down to the leaves; the store's `replace` walks the dependents of the entry written, to the end of the chain.
//!
//! NOT IN IT, named: any way of any game (stage B); which question to ask first beyond the priority (learning it); an eviction rule (Kaveh: room is
//! made by one, never by a private store; not needed yet); a growing allowance for a way that ran out; BREAKING UP A UNIT whose loop no longer
//! holds (a unit stays one); the store's supposed nodes (`step_gap`): a supposition is part of a name here (the plan's answer (c)); a door from
//! Python; an index of the rows by argument (layer 0's).
use crate::fact::Fact;
use crate::lemma::{Arg, Lit};
use crate::statement::{Change, Holder, Says, Standing, Statement};
use crate::working::{Entry, EntryId, Reader, WorkingMemory};
use cs_base::logic::{FactIndex, Sym};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// The owner of every entry the table writes (the store reads it only for equality).
pub const OWNER: &str = "asking";
/// The kind of the entry that holds a loop as one unit (the bones' `group(names)`); a question of a caller should not use it.
pub const UNIT_KIND: &str = "group";
/// The bounds held for a name no way asks (it can never be answered, and `How::NotAsked` says so), and for a name wanted before the next round
/// reads its widest: a placeholder, no number is meant by it.
pub const NO_WAY_WIDEST: (i64, i64) = (0, 0);
/// The least expected cost a priority divides by (a way may say 0; the priority is then the gain itself).
pub const LEAST_COST: u64 = 1;

const NOT_YET: &str = "not yet asked";
const NO_WAY: &str = "no way asks it";
const WIDEST_LATER: &str = "not yet asked; its widest is read at the next round";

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
    fn code(self) -> i64 { match self { How::Forced => 0, How::Estimate => 1, How::NotAsked => 2 } }
}

/// The answer to a question: bounds, how they were got, by which way, what was spent, and why it does not stand exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer { pub least: i64, pub most: i64, pub how: How, pub by: String, pub spent: u64, pub why_not: Vec<String> }

impl Answer {
    pub fn forced(least: i64, most: i64, by: &str, spent: u64) -> Answer { Answer { least, most, how: How::Forced, by: by.to_string(), spent, why_not: vec![] } }
    pub fn estimate(least: i64, most: i64, by: &str, spent: u64) -> Answer { Answer { least, most, how: How::Estimate, by: by.to_string(), spent, why_not: vec![] } }
    pub fn not_asked(least: i64, most: i64, why: &str) -> Answer { Answer { least, most, how: How::NotAsked, by: String::new(), spent: 0, why_not: vec![why.to_string()] } }
    /// What a reader of the answer sees: its bounds and its basis (rule 2 compares these; the early cutoff too).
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

/// THE ONE DOOR of a way of answering (see the head). Every method takes `&self`.
/// THE CONTRACT the table leans on: `name`, `asks`, `widest` and `cost` are functions of the NAME alone for as long as a way of that name is given
/// to one table (the candidates are valued once a name and a set of ways' names, and not again until an entry is touched). A way that can answer a
/// name in one state of the world and not in another says so in `ask`, with `NotAsked`, after reading what would change its mind, so that the
/// change marks the entry (found in stage C, 2026-12-22: a referee that refused a side in `asks` was never asked again when the turn came back).
pub trait Way {
    fn name(&self) -> &'static str;
    fn asks(&self, q: &Name) -> bool;
    fn widest(&self, q: &Name) -> (i64, i64);
    fn cost(&self, q: &Name) -> u64;
    fn ask(&self, q: &Name, a: &mut Asker, allowance: u64) -> Answer;
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer>;
}

/// The widest bounds of the ways that ask the name (the least of their leasts, the greatest of their mosts); None when none asks it.
fn widest_of(ways: &[&dyn Way], q: &Name) -> Option<(i64, i64)> {
    ways.iter().filter(|w| w.asks(q)).map(|w| w.widest(q)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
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

/// The term of an entry read from the store (the one place it is parsed: after a `back`, and when the views are rebuilt).
fn held(mem: &WorkingMemory, id: EntryId) -> Held {
    let e = mem.get(id).unwrap_or_else(|| panic!("asking: no entry {id}"));
    match &e.statement.says {
        Says::Lower { term, .. } => must(serde_json::from_str::<Value>(term).map_err(|x| x.to_string()).and_then(|v| Held::from_json(&v)), "term"),
        _ => panic!("asking: the entry {id} holds no term of the table"),
    }
}

/// The key under which the stake wanted of a name is kept in the store's journaled targets.
fn wanted_key(text: &str) -> String { format!("{OWNER}.wanted|{text}") }
fn wanted(mem: &WorkingMemory, text: &str) -> i64 { mem.target_of(&wanted_key(text)).and_then(|v| v.first().copied()).unwrap_or(0) }
/// The key under which what an entry saw of its direct dependences when it was last read is kept (rule 5).
fn seen_key(id: EntryId) -> String { format!("{OWNER}.seen|{id}") }

/// The record of what the dependences show now: id, least, most, how for each, in the order of the ids.
fn seen_of(v: &Views, deps: &[EntryId]) -> Vec<i64> {
    let mut out = Vec::with_capacity(deps.len() * 4);
    for d in deps { let a = &v.parsed[d].answer; out.extend([*d as i64, a.least, a.most, a.how.code()]); }
    out
}

/// The entries on a chain from `from` down to `to` (both counted): what `from` reaches and what reaches `to`.
fn on_paths(mem: &WorkingMemory, from: EntryId, to: EntryId) -> BTreeSet<EntryId> {
    let mut down = mem.depends_closure(from);
    down.insert(from);
    let mut up = BTreeSet::new();
    let mut todo = vec![to];
    while let Some(x) = todo.pop() { if up.insert(x) { todo.extend(mem.dependents_of(x)); } }
    down.intersection(&up).copied().collect()
}

// ---------------------------------------------------------------------------------------------------- the views beside the store

/// A candidate: the way to read it by, its priority, whether it is a unit, whether it is ready (and so in the ordered set), its text.
#[derive(Debug, Clone, PartialEq)]
struct Cand { way: usize, priority: f64, unit: bool, ready: bool, text: String }

/// The order of the ready set: the greatest priority first, then the smaller text, then the id.
#[derive(Debug, Clone, PartialEq)]
struct Key { priority: f64, text: String, id: EntryId }
impl Eq for Key {}
impl Ord for Key { fn cmp(&self, o: &Key) -> Ordering { o.priority.total_cmp(&self.priority).then_with(|| self.text.cmp(&o.text)).then_with(|| self.id.cmp(&o.id)) } }
impl PartialOrd for Key { fn partial_cmp(&self, o: &Key) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Key { fn of(c: &Cand, id: EntryId) -> Key { Key { priority: c.priority, text: c.text.clone(), id } } }

/// The derived views (see the head).
#[derive(Debug, Clone, Default, PartialEq)]
struct Views {
    parsed: BTreeMap<EntryId, Held>,
    deps: BTreeMap<EntryId, Vec<EntryId>>,
    by_text: BTreeMap<String, EntryId>,
    unfilled: BTreeSet<EntryId>,
    stake: BTreeMap<EntryId, i64>,
    stands: BTreeMap<EntryId, bool>,
    not_standing: BTreeSet<EntryId>,
    cand: BTreeMap<EntryId, Cand>,
    below: BTreeSet<EntryId>,
    ready: BTreeSet<Key>,
}

/// WHAT IS DONE WITH A MARKED OR UNASKED ENTRY THAT NO ONE WANTS (its stake is nothing: it is not wanted and nothing wanted depends on it). A door
/// with two kinds (`Table::unwanted`).
///   `Read`   the first kind (stage A): it is a candidate all the same, at priority 0, and is read when nothing better is left. WHY NOT: along a
///            game the questions of earlier positions stay in the table (nothing is thrown away) and every move marks many of them; reading them
///            again was most of the work of a move (`ask_judge`, 2026-12-22), for answers no one waits on.
///   `Left`   it is not a candidate: it stays marked (it does not stand, and is in `left`) and is read when someone wants it again, its stake then
///            above nothing. The bones: an unanswered question is the mark that SOMEONE WAITS; where no one waits nothing is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Unwanted { Read, #[default] Left }

/// WHAT IS DONE WITH A UNIT OF A LOOP WHEN IT IS MARKED. A door with two kinds (`Table::units`).
///   `Kept`        the first kind (stage A, rule 4): a unit is never broken up; marked, it is read whole again by `ask_group`. WHY NOT: a loop is a
///                 fact of ONE state of the rows. Along a game a unit made at an earlier position stays one unit where its loop no longer holds,
///                 and its members were answered as members of a loop (`ask_judge`, 2026-12-22: the table kept along a game answered otherwise
///                 than a fresh one on 47 of 17268 positions, traced to units of earlier positions; a way's own repair of the order inside
///                 `ask_group` did not reach them all).
///   `Dissolved`   a marked unit is taken apart before anything is read: its entry is removed and each member is an ordinary question again,
///                 unanswered at its widest, depending on nothing. The loops that still hold are met again by the readings (rule 4) and made units
///                 again; those that do not are not. So the table kept along a change answers as a fresh one does. The cost: a loop that still
///                 holds is met and abandoned once more each time its unit is marked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Units { Kept, #[default] Dissolved }

/// HOW FAR THE EARLY CUTOFF GOES (rule 5). A door with two kinds (`Table::cutoff`).
///   `Asked`   the first kind (the repairs of stage A): only an entry that was not marked directly (no row of its own reading changed) and whose
///             dependences show what they showed is verified without being read. WHY NOT: a change that is undone (a unit steps away and steps
///             back; a line closed and opened again) marks every entry that read its places, and each was read again for the answer it had.
///   `Read`    THE KIND USED. An entry whose turn has come and whose whole reading would be the same (its dependences show what they showed AND
///             the literals it recorded give, of the rows now, the rows they gave) is cleared without calling any way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cutoff { Asked, #[default] Read }

/// WHICH OF TWO MARKED ENTRIES IS READ FIRST, ONE THAT DEPENDS ON THE OTHER. A door with two kinds (`Table::order`).
///   `Below`   the first kind and the default (rule 1, READY): the one depended on, always; an entry is read when everything below it stands.
///             WHY NOT, where the rows of a state come and go (stage I, 2026-12-23, traced on the rook puzzle's walk): an entry whose OWN rows
///             changed will be read again whatever its dependences say, and it may then ask other questions altogether; read first, the
///             questions it asked in the state that is gone were all read again (each answering for a state no one asks of any more), and
///             that reading replaced the one they held, so that when the state came back nothing of it was remembered.
///   `Above`   where the entry the round would read is wanted only through entries whose own rows changed (marked directly, and the literals
///             they recorded give other rows now), the highest such entry above it is read first, on its dependences as they stand. What it no
///             longer asks loses its stake and is left as it was (its reading kept for the day its state comes back); what it still asks is
///             read after it, and it is read once more only if one of those answers changes. The order of demand of incremental computation
///             (a changed input re-runs its reader, which asks for what it needs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Order { #[default] Below, Above }

/// The key under which what an entry's last reading read of the rows is kept (rule 5, the kind `Cutoff::Read`).
fn rows_key(id: EntryId) -> String { format!("{OWNER}.rows|{id}") }

/// WHAT A PATTERN READS OF THE ROWS NOW, as one number: for each literal in order, the rows of its relation that agree with its fixed arguments
/// (sorted, so the order the rows are held in does not matter), hashed by their written form with a hasher of fixed keys.
fn rows_sig(rows: &FactIndex, pattern: &[Lit]) -> i64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in pattern {
        l.relation.text().hash(&mut h);
        l.neg.hash(&mut h);
        let mut found: Vec<Vec<String>> = vec![];
        for r in rows.rows(l.relation) {
            if r.len() != l.args.len() { continue; }
            if l.args.iter().zip(r.iter()).all(|(a, v)| match a { Arg::Const(c) => c == v, _ => true }) { found.push(r.iter().map(|x| x.text().to_string()).collect()); }
        }
        found.sort();
        for a in &l.args { match a { Arg::Const(c) => { 1u8.hash(&mut h); c.text().hash(&mut h); } _ => 0u8.hash(&mut h) } }
        found.hash(&mut h);
    }
    h.finish() as i64
}

/// Whether an entry is a candidate, and how it would be read (rule 1).
fn cand_of(mem: &WorkingMemory, v: &Views, ways: &[&dyn Way], id: EntryId, unwanted: Unwanted) -> Option<Cand> {
    let h = v.parsed.get(&id)?;
    if h.unit.is_some() { return None; }
    let marked = mem.marked(id);
    let st = v.stake.get(&id).copied().unwrap_or(0).max(0) as f64;
    if unwanted == Unwanted::Left && st <= 0.0 { return None; }
    let widest_width = |q: &Name| widest_of(ways, q).map_or(0.0, |(l, m)| span(l, m));
    let text = h.name.text();
    if h.is_unit() {
        if !marked { return None; }
        let members: Vec<&Name> = h.members.iter().filter_map(|t| v.by_text.get(t).and_then(|m| v.parsed.get(m)).map(|x| &x.name)).collect();
        let by_maker = ways.iter().position(|w| w.name() == h.answer.by);
        let by_cost = (0..ways.len()).filter(|&i| members.iter().all(|m| ways[i].asks(m))).min_by_key(|&i| (members.iter().map(|m| ways[i].cost(m)).sum::<u64>(), ways[i].name(), i));
        let i = by_maker.or(by_cost)?;
        let cost = members.iter().map(|m| ways[i].cost(m)).sum::<u64>().max(LEAST_COST);
        let width: f64 = members.iter().map(|m| widest_width(m)).sum();
        return Some(Cand { way: i, priority: st * width / cost as f64, unit: true, ready: false, text });
    }
    let tried: &[String] = if marked { &[] } else { &h.tried };
    let i = (0..ways.len()).filter(|&i| ways[i].asks(&h.name) && !tried.iter().any(|t| t == ways[i].name())).min_by_key(|&i| (ways[i].cost(&h.name), ways[i].name(), i))?;
    let by_rule = marked || h.answer.how == How::NotAsked;
    let width = if marked || h.answer.how == How::Estimate { widest_width(&h.name) } else { span(h.answer.least, h.answer.most) };
    let priority = st * width / ways[i].cost(&h.name).max(LEAST_COST) as f64;
    if !by_rule && priority <= 0.0 { return None; }
    Some(Cand { way: i, priority, unit: false, ready: false, text })
}

/// The views made from nothing but the store and the ways (what the kept views must equal).
fn rebuilt(mem: &WorkingMemory, ways: &[&dyn Way], unwanted: Unwanted) -> Views {
    let mut v = Views::default();
    for id in mem.by_owner(OWNER) {
        let h = held(mem, id);
        v.deps.insert(id, mem.get(id).map(|e| e.depends_on.clone()).unwrap_or_default());
        v.by_text.insert(h.name.text(), id);
        if !h.filled && !h.is_unit() { v.unfilled.insert(id); }
        v.parsed.insert(id, h);
    }
    let ids: Vec<EntryId> = v.parsed.keys().copied().collect();
    for &id in &ids { v.stake.insert(id, 0); }
    for &id in &ids {
        let w = wanted(mem, &v.parsed[&id].name.text());
        if w <= 0 { continue; }
        for z in std::iter::once(id).chain(mem.depends_closure(id)) { let s = v.stake.get_mut(&z).expect("held"); *s = (*s).max(w); }
    }
    fn stand(mem: &WorkingMemory, v: &Views, memo: &mut BTreeMap<EntryId, bool>, id: EntryId) -> bool {
        if let Some(&s) = memo.get(&id) { return s; }
        let h = &v.parsed[&id];
        let own = !mem.marked(id) && (h.is_unit() || h.answer.how != How::NotAsked);
        let s = own && v.deps[&id].clone().into_iter().all(|d| stand(mem, v, memo, d));
        memo.insert(id, s);
        s
    }
    let mut memo = BTreeMap::new();
    for &id in &ids { let s = stand(mem, &v, &mut memo, id); v.stands.insert(id, s); if !s { v.not_standing.insert(id); } }
    for &id in &ids { if let Some(c) = cand_of(mem, &v, ways, id, unwanted) { v.cand.insert(id, c); } }
    fn below(v: &Views, memo: &mut BTreeMap<EntryId, bool>, id: EntryId) -> bool {
        if let Some(&b) = memo.get(&id) { return b; }
        let b = v.deps[&id].iter().any(|d| v.cand.contains_key(d) || below(v, memo, *d));
        memo.insert(id, b);
        b
    }
    let mut memo = BTreeMap::new();
    for &id in &ids { if below(&v, &mut memo, id) { v.below.insert(id); } }
    let below_set = v.below.clone();
    let mut ready = BTreeSet::new();
    for (id, c) in v.cand.iter_mut() { c.ready = !below_set.contains(id); if c.ready { ready.insert(Key::of(c, *id)); } }
    v.ready = ready;
    v
}

// ---------------------------------------------------------------------------------------------------- the asker

/// What one reading recorded.
struct Record { pattern: Vec<Lit>, asked: BTreeSet<EntryId>, fresh: Vec<EntryId>, looped: Option<BTreeSet<EntryId>> }

/// The only way a `Way` touches anything while it reads (see the head).
pub struct Asker<'a> {
    t: &'a mut Table,
    ways: &'a [&'a dyn Way],
    reader: Reader<'a>,
    /// the entry being read: the question's, or the unit's
    unit: EntryId,
    /// the members of the unit being read (empty for one question)
    members: BTreeSet<EntryId>,
    asked: BTreeSet<EntryId>,
    fresh: Vec<EntryId>,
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
        if let Some(&id) = self.t.v.by_text.get(&q.text()) {
            self.t.meet(&q);
            let a = self.t.v.parsed[&id].answer.clone();
            if self.members.contains(&id) { return a; }
            if self.looped.is_none() && (id == self.unit || self.t.reaches(id, self.unit)) { self.looped = Some(on_paths(&self.t.mem, id, self.unit)); }
            self.asked.insert(id);
            return a;
        }
        let (w, why) = match widest_of(self.ways, &q) { Some(w) => (w, NOT_YET), None => (NO_WAY_WIDEST, NO_WAY) };
        let answer = Answer::not_asked(w.0, w.1, why);
        let id = self.t.put_new(Held::new(q, answer.clone(), true));
        self.fresh.push(id);
        self.asked.insert(id);
        answer
    }
    /// THE ANSWER UNDER A SUPPOSITION THAT CHANGES NOTHING IT READ IS THE SAME ANSWER (stage E, 2026-12-22). A supposition is a change of rows;
    /// where the question as it stands is held and stands, and the change would mark neither its entry nor anything it depends on, to the end of
    /// the chain, its answer is the answer under the supposition: asked here under its standing name (the dependence recorded), no new name made.
    /// None otherwise (nothing asked, nothing recorded): the caller asks the supposed name. Right as far as the read sets are whole, which is what
    /// marking by a move already leans on.
    pub fn unchanged_by(&mut self, standing: &Name, c: &Change) -> Option<Answer> {
        let q = standing.canonical();
        let &id = self.t.v.by_text.get(&q.text())?;
        if self.t.v.stands.get(&id) != Some(&true) { return None; }
        let (mut seen, mut todo) = (BTreeSet::new(), vec![id]);
        while let Some(x) = todo.pop() {
            if !seen.insert(x) { continue; }
            if self.t.mem.would_touch(x, c) { return None; }
            todo.extend(self.t.v.deps.get(&x).into_iter().flatten().copied());
        }
        Some(self.ask(&q))
    }
    fn finish(self) -> Record { Record { pattern: self.reader.finish().pattern, asked: self.asked, fresh: self.fresh, looped: self.looped } }
}

// ---------------------------------------------------------------------------------------------------- what the table hands back

/// One round: what was read (a question, or a unit), by which way, at what priority; the members of the unit read or made (empty for one
/// question); the answer held after it (None for a unit); the names whose answer a reader sees changed; the names cleared by the early cutoff in
/// this round (before or after the reading); whether it had been read before; what was spent; whether a loop was met.
#[derive(Debug, Clone, PartialEq)]
pub struct Round { pub read: Name, pub way: String, pub priority: f64, pub unit: Vec<Name>, pub answer: Option<Answer>, pub changed: Vec<Name>, pub cut: Vec<Name>, pub reread: bool, pub spent: u64, pub looped: bool }

/// What `run` did: its rounds in order, what they spent, and the names that do not stand.
#[derive(Debug, Clone, PartialEq)]
pub struct Ran { pub rounds: Vec<Round>, pub spent: u64, pub left: Vec<Name> }

/// What a change of rows did: the depth of the store's path, the names it marked (by text), and what the store looked at.
#[derive(Debug, Clone, PartialEq)]
pub struct Moved { pub depth: usize, pub marked: Vec<Name>, pub looked_at: usize }

/// The tallies: entries held (units among them), meetings, rounds, re-readings (a round of an entry or unit read before), re-readings after which
/// some answer a reader sees changed, entries cleared by the early cutoff (a unit counted once), loops made one unit, readings abandoned at a loop,
/// forced answers that did not meet, and (of `cut`) the cutoffs made by the kind `Cutoff::Read`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts { pub entries: usize, pub meetings: u64, pub rounds: u64, pub rereadings: u64, pub changed: u64, pub cut: u64, pub units: u64, pub abandoned: u64, pub disagreed: u64, pub cut_read: u64 }

#[derive(Debug, Clone, Copy, Default)]
struct Tally { rounds: u64, rereadings: u64, changed: u64, cut: u64, units: u64, abandoned: u64, disagreed: u64, cut_read: u64 }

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
pub struct Table {
    mem: WorkingMemory,
    tally: Tally,
    v: Views,
    /// the entries written under each node of the store's path (parsed again from the store when the node is undone)
    path: Vec<BTreeSet<EntryId>>,
    /// the names of the ways the candidates were last valued with
    ways_sig: Option<Vec<String>>,
    /// the worklists of the views
    stake_dirty: BTreeSet<EntryId>,
    stands_dirty: BTreeSet<EntryId>,
    pending: BTreeSet<EntryId>,
    cut_queue: BTreeSet<EntryId>,
    cut_log: Vec<Name>,
    /// the kind of the door `Unwanted`
    unwanted: Unwanted,
    /// the kind of the door `Units`
    units: Units,
    /// the kind of the door `Cutoff`
    cutoff: Cutoff,
    /// the kind of the door `Order`
    order: Order,
    /// the work done on each kind of question: readings by a way, cutoffs (of work done, not undone by `back`)
    by_kind: BTreeMap<String, (u64, u64)>,
}

impl Table {
    pub fn new() -> Table { Table::default() }

    /// The kind of the door `Units`.
    pub fn units(&mut self, kind: Units) { self.units = kind; }

    /// The kind of the door `Cutoff`.
    pub fn cutoff(&mut self, kind: Cutoff) { self.cutoff = kind; }

    /// The kind of the door `Order`.
    pub fn order(&mut self, kind: Order) { self.order = kind; }

    /// Whether an entry's own rows changed since it was last read: it is marked directly and the literals it recorded give other rows now.
    fn own_rows_differ(&self, rows: &FactIndex, id: EntryId) -> bool {
        let Some(h) = self.v.parsed.get(&id) else { return false };
        if h.is_unit() || h.unit.is_some() || h.readings == 0 || !self.mem.marked_directly(id) { return false; }
        let Some(e) = self.mem.get(id) else { return false };
        self.mem.target_of(&rows_key(id)).is_some_and(|t| t.as_slice() != [rows_sig(rows, &e.statement.pattern)])
    }

    /// The door `Order`, kind `Above`: the entry to read in place of `id`, where `id` is wanted only through entries whose own rows changed
    /// (None: `id` is wanted as it is). The highest such entry on the first way up; `id` itself is never given.
    fn above(&self, rows: &FactIndex, id: EntryId) -> Option<EntryId> {
        let h = self.v.parsed.get(&id)?;
        if h.unit.is_some() || h.is_unit() || wanted(&self.mem, &h.name.text()) > 0 { return None; }
        let ps: Vec<EntryId> = self.mem.dependents_of(id).into_iter().filter(|p| self.v.stake.get(p).copied().unwrap_or(0) > 0).collect();
        let mut first = None;
        for p in ps {
            let r = if self.own_rows_differ(rows, p) { Some(self.above(rows, p).unwrap_or(p)) } else { self.above(rows, p) };
            match r { None => return None, Some(x) => { if first.is_none() { first = Some(x); } } }
        }
        first.filter(|x| self.v.cand.contains_key(x))
    }

    /// The work done on each kind of question since the table was empty: (kind, readings by a way, cutoffs), by kind.
    pub fn work(&self) -> Vec<(String, u64, u64)> { self.by_kind.iter().map(|(k, (r, c))| (k.clone(), *r, *c)).collect() }

    /// The names an entry depends on as it was last read, by text (empty for a name not held).
    pub fn inputs(&self, q: &Name) -> Vec<Name> {
        let Some(id) = self.v.by_text.get(&q.canonical().text()) else { return vec![] };
        let mut v: Vec<Name> = self.v.deps.get(id).into_iter().flatten().filter_map(|d| self.v.parsed.get(d)).map(|h| h.name.clone()).collect();
        v.sort_by_cached_key(|n| n.text());
        v
    }

    /// Rule 5, the kind `Cutoff::Read`: whether the reading of this marked question would read what its last reading read.
    fn same_reading(&self, rows: &FactIndex, id: EntryId) -> bool {
        let Some(h) = self.v.parsed.get(&id) else { return false };
        if h.is_unit() || h.unit.is_some() || h.readings == 0 || !self.mem.marked(id) { return false; }
        let deps = self.v.deps.get(&id).cloned().unwrap_or_default();
        if !deps.iter().all(|x| self.v.stands.get(x) == Some(&true)) { return false; }
        if self.mem.target_of(&seen_key(id)).as_deref() != Some(seen_of(&self.v, &deps).as_slice()) { return false; }
        let Some(e) = self.mem.get(id) else { return false };
        self.mem.target_of(&rows_key(id)).as_deref() == Some(&[rows_sig(rows, &e.statement.pattern)][..])
    }

    /// The door `Units`, kind `Dissolved`: the unit's entry removed, each member an ordinary question again, unanswered at its widest.
    fn dissolve(&mut self, ways: &[&dyn Way], uid: EntryId) {
        for m in self.members_of(uid) {
            let mut h = self.v.parsed[&m].clone();
            let w = widest_of(ways, &h.name).unwrap_or(NO_WAY_WIDEST);
            h.unit = None;
            h.tried.clear();
            h.answer = Answer::not_asked(w.0, w.1, NOT_YET);
            self.write(m, h, vec![], &[], true);
        }
        self.remove(uid);
    }

    /// The kind of the door `Unwanted` (every entry is valued again).
    pub fn unwanted(&mut self, kind: Unwanted) {
        self.unwanted = kind;
        let all: Vec<EntryId> = self.v.parsed.keys().copied().collect();
        self.pending.extend(all);
    }

    /// The store the table is held in (read only: for its written form and its own questions).
    pub fn memory(&self) -> &WorkingMemory { &self.mem }

    /// A question the caller wants, with what it is worth to the caller; a name asked again keeps the greater stake. Takes no ways: a name never
    /// seen is held at `NO_WAY_WIDEST` until the next round reads its widest.
    pub fn want(&mut self, q: Name, stake: i64) {
        let q = q.canonical();
        let text = q.text();
        let id = match self.v.by_text.get(&text) {
            Some(&id) => { self.meet(&q); id }
            None => self.put_new(Held::new(q, Answer::not_asked(NO_WAY_WIDEST.0, NO_WAY_WIDEST.1, WIDEST_LATER), false)),
        };
        if stake > wanted(&self.mem, &text) {
            self.mem.set_target(&wanted_key(&text), vec![stake]);
            self.stake_dirty.insert(id);
            self.note(id);
        }
        self.flush(None, false);
    }

    /// The bounds held for a name, standing or not (None where it is not held, or is a unit's name).
    pub fn answer(&self, q: &Name) -> Option<Answer> {
        let h = self.v.parsed.get(self.v.by_text.get(&q.canonical().text())?)?;
        (!h.is_unit()).then(|| h.answer.clone())
    }

    /// Whether the answer of a name stands (see the head); false for a name not held.
    pub fn stands(&self, q: &Name) -> bool { self.v.by_text.get(&q.canonical().text()).is_some_and(|id| self.v.stands.get(id) == Some(&true)) }

    /// Every question that does not stand, by text (the units left out).
    pub fn left(&self) -> Vec<Name> {
        // under the kind `Unwanted::Left` an entry no one waits on is not left by any budget: it is not listed
        let waited = |id: &EntryId| self.unwanted == Unwanted::Read || self.v.stake.get(id).copied().unwrap_or(0) > 0;
        let mut v: Vec<Name> = self.v.not_standing.iter().filter(|id| waited(id)).filter_map(|id| self.v.parsed.get(id)).filter(|h| !h.is_unit()).map(|h| h.name.clone()).collect();
        v.sort_by_cached_key(|n| n.text());
        v
    }

    /// How often a held name was met again (asked or wanted after it was put).
    pub fn meetings(&self, q: &Name) -> u64 { self.v.by_text.get(&q.canonical().text()).map_or(0, |id| self.mem.meetings(*id)) }

    /// Every question held, by text (the units left out).
    pub fn names(&self) -> Vec<Name> {
        let mut v: Vec<Name> = self.v.parsed.values().filter(|h| !h.is_unit()).map(|h| h.name.clone()).collect();
        v.sort_by_cached_key(|n| n.text());
        v
    }

    /// Every name marked now, questions and units, by text.
    pub fn marked(&self) -> Vec<Name> {
        let mut v: Vec<Name> = self.mem.marked_ids().into_iter().filter_map(|id| self.v.parsed.get(&id)).map(|h| h.name.clone()).collect();
        v.sort_by_cached_key(|n| n.text());
        v
    }

    /// The names of the loop a question was made one unit with (None where it is in none).
    pub fn unit_of(&self, q: &Name) -> Option<Vec<Name>> {
        let h = self.v.parsed.get(self.v.by_text.get(&q.canonical().text())?)?;
        let u = *self.v.by_text.get(h.unit.as_deref()?)?;
        Some(self.members_of(u).into_iter().map(|m| self.v.parsed[&m].name.clone()).collect())
    }

    /// Each entry (questions and units) with the names it depends on that do not stand, by text.
    pub fn waiting(&self) -> Vec<(Name, Vec<Name>)> {
        let mut out: Vec<(Name, Vec<Name>)> = vec![];
        for (id, h) in &self.v.parsed {
            let mut waits: Vec<Name> = self.v.deps[id].iter().filter(|d| self.v.stands.get(d) != Some(&true)).map(|d| self.v.parsed[d].name.clone()).collect();
            if waits.is_empty() { continue; }
            waits.sort_by_cached_key(|n| n.text());
            out.push((h.name.clone(), waits));
        }
        out.sort_by_key(|(n, _)| n.text());
        out
    }

    pub fn counts(&self) -> Counts {
        let t = self.tally;
        Counts { entries: self.mem.len(), meetings: self.mem.meetings_total(), rounds: t.rounds, rereadings: t.rereadings, changed: t.changed, cut: t.cut, units: t.units, abandoned: t.abandoned, disagreed: t.disagreed, cut_read: t.cut_read }
    }

    /// A change of rows: the store marks what read them and what depends on that; nothing is read again here.
    pub fn step(&mut self, c: Change) -> Moved {
        let s = self.mem.step(c);
        self.path.push(BTreeSet::new());
        for &id in &s.touched.marked { self.touched(id); }
        self.flush(None, false);
        let mut marked: Vec<Name> = s.touched.marked.iter().filter_map(|id| self.v.parsed.get(id)).map(|h| h.name.clone()).collect();
        marked.sort_by_cached_key(|n| n.text());
        Moved { depth: s.node, marked, looked_at: s.touched.looked_at }
    }

    /// Undo the last change and everything done since, exactly (false at the root); the views of what was written under it are made again from the
    /// store.
    pub fn back(&mut self) -> bool {
        if !self.mem.back() { return false; }
        let ids = self.path.pop().unwrap_or_default();
        for id in ids { self.resync(id); }
        self.flush(None, false);
        true
    }

    /// Rounds until no candidate is left or the budget is spent (rule 7).
    pub fn run(&mut self, ways: &[&dyn Way], rows: &FactIndex, budget: u64) -> Ran {
        let (mut rounds, mut spent) = (vec![], 0u64);
        while spent < budget {
            match self.round(ways, rows, budget - spent) { Some(r) => { spent += r.spent; rounds.push(r); } None => break }
        }
        Ran { rounds, spent, left: self.left() }
    }

    /// One reading (rules 1 to 5); None when no candidate is left.
    pub fn round(&mut self, ways: &[&dyn Way], rows: &FactIndex, allowance: u64) -> Option<Round> {
        self.cut_log.clear();
        self.prepare(ways);
        let (id, c) = loop {
            let (id, c) = self.pick()?;
            if c.unit && self.units == Units::Dissolved { self.dissolve(ways, id); self.flush(Some(ways), true); continue; }
            let (id, c) = match (self.order, c.unit) {
                (Order::Above, false) => match self.above(rows, id) { Some(x) if !self.v.cand[&x].unit => (x, self.v.cand[&x].clone()), _ => (id, c) },
                _ => (id, c),
            };
            if !c.unit && self.cutoff == Cutoff::Read && self.same_reading(rows, id) {
                let name = self.v.parsed[&id].name.clone();
                self.clear(id);
                self.by_kind.entry(name.kind.clone()).or_default().1 += 1;
                self.tally.cut += 1;
                self.tally.cut_read += 1;
                self.cut_log.push(name);
                self.flush(Some(ways), true);
                continue;
            }
            break (id, c);
        };
        self.tally.rounds += 1;
        let way = ways[c.way].name().to_string();
        let h = self.v.parsed[&id].clone();
        self.by_kind.entry(h.name.kind.clone()).or_default().0 += 1;
        let mut round = Round { read: h.name.clone(), way: way.clone(), priority: c.priority, unit: vec![], answer: None, changed: vec![], cut: vec![], reread: h.readings > 0, spent: 0, looped: false };
        let mut fresh: Vec<EntryId> = vec![];
        if c.unit {
            let members = self.members_of(id);
            self.read_unit(ways, rows, c.way, id, members, allowance, &mut round, &mut fresh);
        } else {
            let stale = self.mem.marked(id);
            match self.read(ways, rows, c.way, id, &BTreeSet::new(), std::slice::from_ref(&h.name), false, allowance, &mut round, &mut fresh) {
                Got::Looped(p) => {
                    self.tally.abandoned += 1;
                    round.looped = true;
                    let (uid, members) = self.form_unit(&way, p);
                    self.read_unit(ways, rows, c.way, uid, members, allowance, &mut round, &mut fresh);
                }
                Got::Done(out, rec) => { self.settle_one(ways, id, stale, out, &rec, &way, &mut round); self.set_rows(rows, id); }
            }
            round.answer = self.answer(&h.name);
        }
        if round.reread { self.tally.rereadings += 1; if !round.changed.is_empty() { self.tally.changed += 1; } }
        self.sweep(fresh);
        self.flush(Some(ways), true);
        round.cut = std::mem::take(&mut self.cut_log);
        Some(round)
    }

    /// FOR TESTS: settle what the views still owe (with these ways), rebuild them from the store alone and say where they differ from those kept.
    pub fn views_agree(&mut self, ways: &[&dyn Way]) -> Result<(), String> {
        self.align(ways);
        self.flush(Some(ways), false);
        let r = rebuilt(&self.mem, ways, self.unwanted);
        let v = &self.v;
        let fields: [(&str, bool); 10] = [("parsed", v.parsed == r.parsed), ("deps", v.deps == r.deps), ("by_text", v.by_text == r.by_text), ("unfilled", v.unfilled == r.unfilled), ("stake", v.stake == r.stake),
            ("stands", v.stands == r.stands), ("not_standing", v.not_standing == r.not_standing), ("cand", v.cand == r.cand), ("below", v.below == r.below), ("ready", v.ready == r.ready)];
        match fields.iter().find(|(_, same)| !same) {
            None => Ok(()),
            Some((f, _)) => Err(format!("the kept view `{f}` differs from the one rebuilt from the store: kept {}, rebuilt {}", view_text(v, f), view_text(&r, f))),
        }
    }

    // ------------------------------------------------------------------------------------------------ the writes (every write keeps the views' worklists)

    fn note(&mut self, id: EntryId) { if let Some(top) = self.path.last_mut() { top.insert(id); } }

    /// Something of the entry's store state changed (its mark, its answer): what stands and the candidates are looked at again.
    fn touched(&mut self, id: EntryId) {
        self.stands_dirty.insert(id);
        self.pending.insert(id);
        self.note(id);
    }

    /// The entry was written with this term and these dependences: the parsed view takes them as they are (no parse).
    fn sync(&mut self, id: EntryId, h: Held, deps: Vec<EntryId>) {
        let old = self.v.deps.insert(id, deps.clone()).unwrap_or_default();
        if old != deps { for x in old.iter().chain(deps.iter()) { if !(old.contains(x) && deps.contains(x)) { self.stake_dirty.insert(*x); } } }
        self.stake_dirty.insert(id);
        self.v.by_text.insert(h.name.text(), id);
        if !h.filled && !h.is_unit() { self.v.unfilled.insert(id); } else { self.v.unfilled.remove(&id); }
        self.v.parsed.insert(id, h);
        self.touched(id);
    }

    /// Write an entry anew: `replace` where what a reader sees changed (the store marks its dependents); `clear` where nothing changed; else a
    /// rewrite that marks no one (the store's `replace`, then the entries it newly marked are cleared again).
    fn write(&mut self, id: EntryId, h: Held, pattern: Vec<Lit>, deps: &[EntryId], changed: bool) {
        let e = h.entry(pattern, deps);
        let d = e.depends_on.clone();
        let newly = if changed {
            must(self.mem.replace(id, e), "replace").marked
        } else if self.mem.get(id) == Some(&e) {
            must(self.mem.clear(id), "clear");
            vec![]
        } else {
            let t = must(self.mem.replace(id, e), "rewrite");
            for m in &t.marked { must(self.mem.clear(*m), "clear after a rewrite"); }
            t.marked
        };
        self.sync(id, h, d);
        for m in newly { self.touched(m); }
    }

    fn put_new(&mut self, h: Held) -> EntryId {
        let (id, new) = must(self.mem.put_named(h.entry(vec![], &[])), "put");
        debug_assert!(new, "asking: a name put anew was held already");
        self.sync(id, h, vec![]);
        id
    }

    fn clear(&mut self, id: EntryId) { must(self.mem.clear(id), "clear"); self.touched(id); }

    fn remove(&mut self, id: EntryId) {
        let old = self.v.deps.remove(&id).unwrap_or_default();
        if let Some(h) = self.v.parsed.remove(&id) { let t = h.name.text(); if self.v.by_text.get(&t) == Some(&id) { self.v.by_text.remove(&t); } }
        self.v.unfilled.remove(&id);
        must(self.mem.remove(id).map(|_| ()), "removal");
        self.stake_dirty.extend(old);
        self.stake_dirty.insert(id);
        self.touched(id);
    }

    /// Count a meeting with a held name (the store's `put_named` finds it and counts; nothing of the entry handed is written).
    fn meet(&mut self, q: &Name) {
        let st = Statement { id: q.text(), pattern: vec![], says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
        must(self.mem.put_named(Entry::new(st, OWNER, &q.kind)).map(|_| ()), "meeting");
    }

    /// After a `back`: the entry is read again from the store (parsed), or dropped where the store no longer holds it.
    fn resync(&mut self, id: EntryId) {
        let old = self.v.deps.remove(&id).unwrap_or_default();
        if let Some(h) = self.v.parsed.remove(&id) { let t = h.name.text(); if self.v.by_text.get(&t) == Some(&id) { self.v.by_text.remove(&t); } }
        self.v.unfilled.remove(&id);
        let mut now = vec![];
        if self.mem.get(id).is_some() {
            let h = held(&self.mem, id);
            now = self.mem.get(id).map(|e| e.depends_on.clone()).unwrap_or_default();
            self.v.by_text.insert(h.name.text(), id);
            if !h.filled && !h.is_unit() { self.v.unfilled.insert(id); }
            self.v.parsed.insert(id, h);
            self.v.deps.insert(id, now.clone());
        }
        self.stake_dirty.extend(old.iter().chain(now.iter()).copied());
        self.stake_dirty.insert(id);
        self.stands_dirty.insert(id);
        self.pending.insert(id);
    }

    /// What an entry saw of its direct dependences now that it has been read (rule 5).
    fn set_seen(&mut self, id: EntryId) {
        let deps = self.v.deps.get(&id).cloned().unwrap_or_default();
        let rec = seen_of(&self.v, &deps);
        self.mem.set_target(&seen_key(id), rec);
    }

    /// What an entry's reading read of the rows, now that it has been read (rule 5, the kind `Cutoff::Read`).
    fn set_rows(&mut self, rows: &FactIndex, id: EntryId) {
        let Some(e) = self.mem.get(id) else { return };
        let sig = rows_sig(rows, &e.statement.pattern);
        self.mem.set_target(&rows_key(id), vec![sig]);
    }

    // ------------------------------------------------------------------------------------------------ the views' worklists

    /// Settle the worklists: stakes, what stands, the early cutoff (where `act`), and the candidates (where the ways are given).
    fn flush(&mut self, ways: Option<&[&dyn Way]>, act: bool) {
        loop {
            self.flush_stakes();
            self.flush_stands();
            if act && !self.cut_queue.is_empty() && self.cut() { continue; }
            break;
        }
        if let Some(w) = ways { self.value(w); }
    }

    fn flush_stakes(&mut self) {
        while let Some(id) = self.stake_dirty.pop_first() {
            let Some(h) = self.v.parsed.get(&id) else { self.v.stake.remove(&id); continue };
            let mut s = wanted(&self.mem, &h.name.text()).max(0);
            for d in self.mem.dependents_of(id) { s = s.max(self.v.stake.get(&d).copied().unwrap_or(0)); }
            if self.v.stake.get(&id) != Some(&s) {
                self.v.stake.insert(id, s);
                self.pending.insert(id);
                self.stake_dirty.extend(self.v.deps.get(&id).cloned().unwrap_or_default());
            }
        }
    }

    fn flush_stands(&mut self) {
        while let Some(id) = self.stands_dirty.pop_first() {
            let Some(h) = self.v.parsed.get(&id) else { self.v.stands.remove(&id); self.v.not_standing.remove(&id); continue };
            let st = !self.mem.marked(id) && (h.is_unit() || h.answer.how != How::NotAsked) && self.v.deps[&id].iter().all(|d| self.v.stands.get(d) == Some(&true));
            if self.v.stands.get(&id) != Some(&st) {
                self.v.stands.insert(id, st);
                if st { self.v.not_standing.remove(&id); } else { self.v.not_standing.insert(id); }
                for d in self.mem.dependents_of(id) { self.stands_dirty.insert(d); if st { self.cut_queue.insert(d); } }
            }
        }
    }

    /// Rule 5 over the entries queued; true when something was cut.
    fn cut(&mut self) -> bool {
        let mut did = false;
        while let Some(d) = self.cut_queue.pop_first() {
            let Some(h) = self.v.parsed.get(&d) else { continue };
            if h.unit.is_some() || !self.mem.marked(d) || self.mem.marked_directly(d) { continue; }
            let deps = self.v.deps.get(&d).cloned().unwrap_or_default();
            if deps.is_empty() || !deps.iter().all(|x| self.v.stands.get(x) == Some(&true)) { continue; }
            if self.mem.target_of(&seen_key(d)).as_deref() != Some(seen_of(&self.v, &deps).as_slice()) { continue; }
            let (name, unit) = (h.name.clone(), h.is_unit());
            let members = if unit { self.mem.dependents_of(d) } else { vec![] };
            self.clear(d);
            for m in members { self.clear(m); }
            self.by_kind.entry(name.kind.clone()).or_default().1 += 1;
            self.tally.cut += 1;
            self.cut_log.push(name);
            did = true;
        }
        did
    }

    /// The candidates of the entries pending, their priorities, what has a candidate below it, and the ready set (rule 1).
    fn value(&mut self, ways: &[&dyn Way]) {
        let pending = std::mem::take(&mut self.pending);
        let (mut affected, mut below_dirty) = (BTreeSet::new(), BTreeSet::new());
        for id in pending {
            let new = cand_of(&self.mem, &self.v, ways, id, self.unwanted);
            let old = self.v.cand.remove(&id);
            if let Some(c) = &old { if c.ready { self.v.ready.remove(&Key::of(c, id)); } }
            if old.is_some() != new.is_some() { below_dirty.extend(self.mem.dependents_of(id)); }
            if let Some(c) = new { self.v.cand.insert(id, c); }
            below_dirty.insert(id);
            affected.insert(id);
        }
        while let Some(r) = below_dirty.pop_first() {
            let b = self.v.parsed.contains_key(&r) && self.v.deps.get(&r).is_some_and(|ds| ds.iter().any(|d| self.v.cand.contains_key(d) || self.v.below.contains(d)));
            if b != self.v.below.contains(&r) {
                if b { self.v.below.insert(r); } else { self.v.below.remove(&r); }
                below_dirty.extend(self.mem.dependents_of(r));
            }
            affected.insert(r);
        }
        for id in affected {
            let ready = !self.v.below.contains(&id);
            if let Some(c) = self.v.cand.get_mut(&id) {
                if c.ready { self.v.ready.remove(&Key::of(c, id)); }
                c.ready = ready;
                if ready { self.v.ready.insert(Key::of(c, id)); }
            }
        }
    }

    /// When the names of the ways differ from those the candidates were valued with, every entry is valued again.
    fn align(&mut self, ways: &[&dyn Way]) {
        let sig: Vec<String> = ways.iter().map(|w| w.name().to_string()).collect();
        if self.ways_sig.as_ref() != Some(&sig) {
            self.ways_sig = Some(sig);
            let all: Vec<EntryId> = self.v.parsed.keys().copied().collect();
            self.pending.extend(all);
        }
    }

    /// Before a choice: the ways aligned, the widest of every name wanted before the ways were at hand, the views settled, the cutoffs made.
    fn prepare(&mut self, ways: &[&dyn Way]) {
        self.align(ways);
        let unfilled: Vec<EntryId> = self.v.unfilled.iter().copied().collect();
        for id in unfilled {
            let mut h = self.v.parsed[&id].clone();
            let (w, why) = match widest_of(ways, &h.name) { Some(w) => (w, NOT_YET), None => (NO_WAY_WIDEST, NO_WAY) };
            let changed = (h.answer.least, h.answer.most) != w;
            h.answer = Answer::not_asked(w.0, w.1, why);
            h.filled = true;
            let e = self.mem.get(id).cloned().expect("held");
            self.write(id, h, e.statement.pattern, &e.depends_on, changed);
        }
        self.flush(Some(ways), true);
    }

    /// The first of the ready set (a table with no cycle always has one where it has a candidate; else the greatest candidate).
    fn pick(&self) -> Option<(EntryId, Cand)> {
        if let Some(k) = self.v.ready.first() { return Some((k.id, self.v.cand[&k.id].clone())); }
        self.v.cand.iter().max_by(|a, b| a.1.priority.total_cmp(&b.1.priority).then_with(|| b.1.text.cmp(&a.1.text))).map(|(id, c)| (*id, c.clone()))
    }

    // ------------------------------------------------------------------------------------------------ inside a round

    /// Whether `to` lies below `from` (a walk down the dependences, stopping where it is met).
    fn reaches(&self, from: EntryId, to: EntryId) -> bool {
        let (mut seen, mut todo) = (BTreeSet::new(), vec![from]);
        while let Some(x) = todo.pop() {
            for &d in self.v.deps.get(&x).map(|v| v.as_slice()).unwrap_or(&[]) {
                if d == to { return true; }
                if seen.insert(d) { todo.push(d); }
            }
        }
        false
    }

    /// The members of a unit, in the order of their text.
    fn members_of(&self, uid: EntryId) -> Vec<EntryId> {
        let mut v: Vec<(String, EntryId)> = self.mem.dependents_of(uid).into_iter().map(|m| (self.v.parsed[&m].name.text(), m)).collect();
        v.sort();
        v.into_iter().map(|(_, m)| m).collect()
    }

    /// Names first met in this round that nothing came to depend on, not wanted and never read, are taken out again.
    fn sweep(&mut self, mut fresh: Vec<EntryId>) {
        fresh.sort();
        fresh.dedup();
        for id in fresh {
            let Some(h) = self.v.parsed.get(&id) else { continue };
            if !self.mem.dependents_of(id).is_empty() { continue; }
            if wanted(&self.mem, &h.name.text()) <= 0 && h.answer.how == How::NotAsked && h.readings == 0 && !h.is_unit() && h.unit.is_none() { self.remove(id); }
        }
    }

    /// One reading by the way at `i`: of one question (`names` holds it alone) or of a unit's members whole.
    #[allow(clippy::too_many_arguments)]
    fn call(&mut self, ways: &[&dyn Way], i: usize, rows: &FactIndex, unit: EntryId, members: &BTreeSet<EntryId>, names: &[Name], whole: bool, allowance: u64) -> (Vec<Answer>, Record) {
        let reader = self.mem.reader(rows);
        let mut a = Asker { t: self, ways, reader, unit, members: members.clone(), asked: BTreeSet::new(), fresh: vec![], looped: None };
        let out = if whole { ways[i].ask_group(names, &mut a, allowance) } else { vec![ways[i].ask(&names[0], &mut a, allowance)] };
        (out, a.finish())
    }

    #[allow(clippy::too_many_arguments)]
    fn read(&mut self, ways: &[&dyn Way], rows: &FactIndex, i: usize, unit: EntryId, members: &BTreeSet<EntryId>, names: &[Name], whole: bool, allowance: u64, round: &mut Round, fresh: &mut Vec<EntryId>) -> Got {
        let (out, mut rec) = self.call(ways, i, rows, unit, members, names, whole, allowance.saturating_sub(round.spent));
        round.spent += out.iter().map(|a| a.spent).sum::<u64>();
        fresh.extend(rec.fresh.iter().copied());
        match rec.looped.take() { Some(p) => Got::Looped(p), None => Got::Done(out, rec) }
    }

    /// Rules 2 and 3 for one question read; what it saw of its dependences is kept for rule 5.
    #[allow(clippy::too_many_arguments)]
    fn settle_one(&mut self, ways: &[&dyn Way], id: EntryId, stale: bool, out: Vec<Answer>, rec: &Record, way: &str, round: &mut Round) {
        let mut h = self.v.parsed[&id].clone();
        let new = out.into_iter().next().unwrap_or_else(|| Answer::not_asked(h.answer.least, h.answer.most, "the way gave no answer"));
        let widest = widest_of(ways, &h.name).unwrap_or(NO_WAY_WIDEST);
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
        let name = h.name.clone();
        self.write(id, h, pattern, &deps, changed);
        self.set_seen(id);
        if changed { round.changed.push(name); }
    }

    /// Rule 4: the entries on a loop become one unit (see the head); returns the unit's entry and its members in the order of their text.
    fn form_unit(&mut self, way: &str, on_loop: BTreeSet<EntryId>) -> (EntryId, Vec<EntryId>) {
        let (mut members, mut old) = (BTreeSet::new(), BTreeSet::new());
        for z in on_loop {
            let h = self.v.parsed[&z].clone();
            if h.is_unit() { old.insert(z); members.extend(self.mem.dependents_of(z)); continue; }
            members.insert(z);
            if let Some(u) = h.unit.as_ref().and_then(|t| self.v.by_text.get(t).copied()) { old.insert(u); members.extend(self.mem.dependents_of(u)); }
        }
        let mut ms: Vec<(String, EntryId)> = members.into_iter().map(|m| (self.v.parsed[&m].name.text(), m)).collect();
        ms.sort();
        let side = self.v.parsed[&ms[0].1].name.side;
        let uname = Name { kind: UNIT_KIND.to_string(), args: ms.iter().map(|(t, _)| t.clone()).collect(), side, supposing: vec![] };
        let mut uh = Held::new(uname.clone(), Answer { least: 0, most: 0, how: How::NotAsked, by: way.to_string(), spent: 0, why_not: vec![] }, true);
        uh.members = ms.iter().map(|(t, _)| t.clone()).collect();
        let uid = self.put_new(uh);
        for &(_, m) in &ms {
            let mut h = self.v.parsed[&m].clone();
            h.unit = Some(uname.text());
            self.write(m, h, vec![], &[uid], false);
        }
        for u in old { if u != uid { self.remove(u); } }
        self.tally.units += 1;
        (uid, ms.into_iter().map(|(_, m)| m).collect())
    }

    /// A unit read whole; a loop met on the way makes a larger unit, read whole in its turn.
    #[allow(clippy::too_many_arguments)]
    fn read_unit(&mut self, ways: &[&dyn Way], rows: &FactIndex, i: usize, mut uid: EntryId, mut members: Vec<EntryId>, allowance: u64, round: &mut Round, fresh: &mut Vec<EntryId>) {
        let way = ways[i].name().to_string();
        loop {
            let names: Vec<Name> = members.iter().map(|m| self.v.parsed[m].name.clone()).collect();
            let set: BTreeSet<EntryId> = members.iter().copied().collect();
            round.unit = names.clone();
            match self.read(ways, rows, i, uid, &set, &names, true, allowance, round, fresh) {
                Got::Looped(p) => {
                    self.tally.abandoned += 1;
                    round.looped = true;
                    (uid, members) = self.form_unit(&way, p);
                }
                Got::Done(out, rec) => {
                    self.settle_unit(ways, uid, &members, out, &rec, &way, round);
                    round.unit = members.iter().map(|m| self.v.parsed[m].name.clone()).collect();
                    return;
                }
            }
        }
    }

    /// Rules 2 and 3 for a unit read whole: the unit's entry holds what the reading read and asked, and what it saw of that (rule 5); each member
    /// its answer (a member's answer is always replaced: it was given while the loop was open, or the unit was marked).
    #[allow(clippy::too_many_arguments)]
    fn settle_unit(&mut self, ways: &[&dyn Way], uid: EntryId, members: &[EntryId], out: Vec<Answer>, rec: &Record, way: &str, round: &mut Round) {
        let mut uh = self.v.parsed[&uid].clone();
        uh.tried = vec![way.to_string()];
        uh.readings += 1;
        uh.answer.by = way.to_string();
        uh.answer.spent = out.iter().map(|a| a.spent).sum();
        let deps: Vec<EntryId> = rec.asked.iter().copied().collect();
        self.write(uid, uh, rec.pattern.clone(), &deps, false);
        self.set_seen(uid);
        for (k, &m) in members.iter().enumerate() {
            let mut h = self.v.parsed[&m].clone();
            let a = out.get(k).cloned().unwrap_or_else(|| Answer::not_asked(0, 0, "the way gave no answer for it"));
            let widest = widest_of(ways, &h.name).unwrap_or(NO_WAY_WIDEST);
            let (answer, _, _) = combine(&h.answer, a, true, widest);
            let changed = h.answer.seen() != answer.seen();
            h.answer = answer;
            h.tried = vec![way.to_string()];
            h.readings += 1;
            h.filled = true;
            let name = h.name.clone();
            self.write(m, h, vec![], &[uid], changed);
            if changed { round.changed.push(name); }
        }
    }
}

/// A view written short, for the message of `views_agree`.
fn view_text(v: &Views, field: &str) -> String {
    match field {
        "parsed" => format!("{} entries", v.parsed.len()),
        "deps" => format!("{:?}", v.deps),
        "by_text" => format!("{:?}", v.by_text),
        "unfilled" => format!("{:?}", v.unfilled),
        "stake" => format!("{:?}", v.stake),
        "stands" => format!("{:?}", v.stands),
        "not_standing" => format!("{:?}", v.not_standing),
        "cand" => format!("{:?}", v.cand),
        "below" => format!("{:?}", v.below),
        _ => format!("{:?}", v.ready),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A way that reads one row of a place and answers its number; `top` adds the answer of `low`.
    struct One;
    impl Way for One {
        fn name(&self) -> &'static str { "one" }
        fn asks(&self, q: &Name) -> bool { q.kind == "n" }
        fn widest(&self, _q: &Name) -> (i64, i64) { (0, 9) }
        fn cost(&self, _q: &Name) -> u64 { 1 }
        fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
            let n = a.rows(Sym::of("v"), &[Some(Sym::of(&q.args[0])), None]).first().map(|r| r[1].text().parse::<i64>().unwrap()).unwrap_or(0);
            if q.args[0] == "top" { let below = a.ask(&Name::new("n", &["low"], 0, &[])); return Answer::forced(n + below.least, n + below.most, "one", 1); }
            Answer::forced(n, n, "one", 1)
        }
        fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
    }

    #[test]
    fn the_rebuilt_views_see_a_kept_view_that_was_spoiled() {
        let rows = FactIndex::new(&[Fact::new("v", &["top", "2"]), Fact::new("v", &["low", "3"])]);
        let ways: [&dyn Way; 1] = [&One];
        let mut t = Table::new();
        t.want(Name::new("n", &["top"], 0, &[]), 4);
        t.run(&ways, &rows, 100);
        assert_eq!(t.answer(&Name::new("n", &["top"], 0, &[])).map(|a| a.seen()), Some((5, 5, How::Forced)));
        assert!(t.views_agree(&ways).is_ok());
        let low = t.v.by_text[&Name::new("n", &["low"], 0, &[]).text()];
        for spoil in 0..5 {
            let mut s = t.clone();
            match spoil {
                0 => { s.v.stake.insert(low, 99); }
                1 => { s.v.stands.insert(low, false); }
                2 => { s.v.parsed.get_mut(&low).unwrap().answer.most = 8; }
                3 => { s.v.deps.insert(low + 100, vec![]); }
                _ => { s.v.cand.insert(low, Cand { way: 0, priority: 1.0, unit: false, ready: true, text: "x".into() }); }
            }
            assert!(s.views_agree(&ways).is_err(), "spoiling view {spoil} is seen");
        }
    }
}
