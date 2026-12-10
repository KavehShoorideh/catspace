//! PLAN 79.116, AN INSTANCE FOR EACH SIDE (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ...", point (2): "an instance of the goals and of the state they are read from, kept between moves and brought forward by what each move changes, never asked afresh at every position"; stage 3 of plan 79.115; ledger row 114; piece: tactical reasoner, layer 4). A CANDIDATE BESIDE `main`: NO DECISION READS IT, no kind of any door reads it; its property is that the goals it gives EQUAL the goals made fresh at every position (the main agent's gate), and until that holds and a comparison is traced nothing may read it.
//! INTERFACE (written before the body).
//!   THE GAME-FREE CORE (no game, no position: a made stand-in implements the maker).
//!     `Item { side, by, aim, target, gain, key }`   one proposal of the proposers' list, as the instance keeps it: WHOSE goal it is (`side`), the proposer (`by`), what it is about (`aim`, `target`: the same words at every position where it is the same goal), what having it would add (`gain`) and the key it waits with (`key`, the key's text). `Item::name()` is what it is known by in the memory: NO position in it, so that it can be found again after a move. `Item::same_goal(&other)` is the identity (side, proposer, aim, target); `==` compares the value too.
//!     `Made { record, read }`                        a record made now with the record of what its making READ (`cs_rep::working::Read`: the rows asked), which is what marks it later.
//!     `ListMade { made, list_read }`                 the whole list made now, with what listing it read (a proposal that appears from nothing is a change of what the listing read).
//!     `Listing { proposals, found_again, made_anew }`  the list the instance gives and how many of its proposals were found again (their entry stood unmarked) and how many were made anew.
//!     `Rolled { marked, kept }`                      what a move did to the proposals held: how many it marked (to be made again), how many stand unmarked.
//!     `Instance::new(side, aim: &dyn Aim) -> Instance`   an instance of `side` that knows no position yet and holds no goal; it owns a `WorkingMemory` kept for that side (`set_us`), and the entry of its aim (the kind the door `aim` gives that side), on which every proposal entry DEPENDS.
//!     `Instance::roll_change(&mut self, &Change) -> Rolled`   the memory's `touch`: the entries whose read sets the change touches are marked (and what depends on them); nothing is removed or made again here.
//!     `Instance::goals_with(&mut self, stamp: &str, make: impl FnOnce(AimKind) -> ListMade) -> Listing`   THE LIST: where the list entry stands unmarked with the same stamp and every proposal entry it names stands unmarked with the same stamp, the list is served from the entries and `make` is NOT called; else `make` is called (THE ONE PROPOSER PATH, below) and each proposal is FOUND AGAIN where its entry stands unmarked with the same stamp (the kept record is served, so a read set that left something out shows as a difference) and MADE ANEW otherwise (the entry is replaced with the new record and its read set). `stamp` is what the proposals read that is not a row (the side to move's clock, the limits, the assembly): an entry made under another stamp is never found again.
//!     `Instance::set_aim(&mut self, kind: AimKind)`      the aim of the side is set: the entry of the aim is replaced, so that EVERY proposal entry of the side (all depend on it) is marked and made again at the next `goals`. With one kind this is the same kind again and marks all the same.
//!     `Instances::of(sides, aim) -> Instances`            one instance for each side; `Instances::roll(g, board, before, after)` rolls them together by a move (the change is read once); `goals`, `set_aim(side, kind)`, `get(side)`.
//!   THE ADAPTER FOR A REAL POSITION (through what exists: no second proposer, no second reading of a position).
//!     `fresh(assembly, g, board, state, side, kind, given, p, judge, worth, limits) -> Vec<Item>`   THE ONE PROPOSER PATH: the proposers of the assembly asked from the seat of `side` at `state`, `Assembly::build` then `Proposer::top` (the path `roots::decide_through_assembly` takes to its list; the way `subgoal::race::goals_of_side` and `subgoal::first_steps` reach it from outside a decision), made into items. Each proposal (those of `side` and the ones that are goals of the other side, `ours: false`) is a record whose `side` says whose; a proposal a proposer refused is not a record. No `Proposer::make`: the list is `top`'s.
//!     `Instance::roll(&mut self, g, board, before: Option<&State>, after: &State) -> Rolled`   the change between the two positions (`entries::change_of`) is given to the memory; with no position before, or a position before that is not where the instance stands, NOTHING is kept (the memory is made new).
//!     `Instance::goals(&mut self, assembly, g, board, state, given, p, judge, worth, limits) -> Listing`   `goals_with` with `fresh` as the maker and the position's stamp; at a position that is not where the instance stands, nothing is kept (as `roll` with no position before).
//!   WHO CALLS. A print (`decision/examples/instance_print.rs`) and the tests of this piece (`tactics/tests/instance_79_116_core.rs`, `decision/tests/instance_79_116.rs`). No decision.
//! THE READ SET OF A PROPOSAL (the stop rule of the plan, said so that it is not read as more than it is). The proposers read the position through the rules directly (the units, who bears on a place, the worth of the position and of the position without a unit), not through a `Reader`, so no narrower record of what they read can be had from what they read. The adapter therefore gives every proposal and the list THE WIDE READ: every relation the layer's rows have (`unit`, `bear`, `may_move`, `tempo`, `on_edge`, `on_line`) with nothing fixed, its cause said (`Reader::wide_note`, as `kept.rs` does for the imagined ends). That is a superset of what is read, never a guess and never empty; its price is that a move that changes any row marks every proposal, so after a move that moved a unit the adapter finds NOTHING again (the print says how many it found). A narrower set is the work of a proposer that reads through a reader; the core takes any set a maker gives (the core's tests make narrow ones). What is read that is NOT a row is in the stamp (the side to move's clock, the limits, the given, the assembly, the worth's name) and a mismatch of the stamp is a remake.
//! NOT HERE: any decision reading the instance; the race inside the search; a second aim; goals made (`Proposer::make`) and kept.
use super::aim::{Aim, AimKind};
use super::entries::{change_of, owner_for_side};
use super::kept::{keep_with, standing, wide_read_of};
use super::shell::{At, Gathering, Proposal, Worth};
use super::{formula_words, Stretching};
use crate::assembly::Assembly;
use crate::ledger::Judge;
use crate::limits::Limits;
use crate::roots::{Cx, Doors, Given, Params, Seat};
use cs_game::graph::Static;
use cs_game::graph_facts::{BEAR, MAY_MOVE, TEMPO};
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::fact::{ON_EDGE, ON_LINE, UNIT};
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::Change;
use cs_rep::working::{EntryId, Read, WorkingMemory};

/// The kind of the entry of a proposal.
pub const KIND_PROPOSAL: &str = "proposal";
/// The kind of the entry of the list of proposals.
pub const KIND_LIST: &str = "proposals_list";
/// The kind of the entry of the aim of a side.
pub const KIND_AIM: &str = "aim";

// ------------------------------------------------------------------------------------------------------------------------------ the game-free core

/// ONE PROPOSAL, as the instance keeps it (see the head).
#[derive(Debug, Clone, PartialEq)]
pub struct Item { pub side: Role, pub by: String, pub aim: String, pub target: String, pub gain: Option<f64>, pub key: Option<String> }

impl Item {
    /// What the record is known by in the memory: the goal, with no position in it.
    pub fn name(&self) -> String { format!("proposal|{}|{}|{}|{}", self.side, self.by, self.aim, self.target) }
    /// Whether this is the same goal as another (side, proposer, aim, target): the value (gain, key) is not compared.
    pub fn same_goal(&self, o: &Item) -> bool { self.side == o.side && self.by == o.by && self.aim == o.aim && self.target == o.target }
    /// The record in the form the memory keeps it in.
    pub fn form(&self) -> Value { json!({"side": self.side, "by": self.by, "aim": self.aim, "target": self.target, "gain": self.gain, "key": self.key}) }
    /// The record read back from its form (None where the form is not a record).
    pub fn of_form(v: &Value) -> Option<Item> {
        let text = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string());
        Some(Item { side: v.get("side")?.as_u64()? as Role, by: text("by")?, aim: text("aim")?, target: text("target")?, gain: match v.get("gain")? { Value::Null => None, x => Some(x.as_f64()?) }, key: match v.get("key")? { Value::Null => None, x => Some(x.as_str()?.to_string()) } })
    }
    /// The record in one line, for a print.
    pub fn words(&self) -> String { format!("[side {} by {} aim {} target {} gain {:?} key {:?}]", self.side, self.by, self.aim, self.target, self.gain, self.key) }
}

/// A record made now and what its making read (see the head).
#[derive(Debug, Clone)]
pub struct Made { pub record: Item, pub read: Read }

/// The list made now, and what listing it read.
#[derive(Debug, Clone, Default)]
pub struct ListMade { pub made: Vec<Made>, pub list_read: Read }

/// The list the instance gives (see the head).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Listing { pub proposals: Vec<Item>, pub found_again: usize, pub made_anew: usize }

/// What a move did to the proposals held (see the head).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rolled { pub marked: usize, pub kept: usize }

/// THE INSTANCE OF ONE SIDE (see the head).
pub struct Instance {
    side: Role,
    kind: AimKind,
    mem: WorkingMemory,
    aim_id: EntryId,
    /// the key of the position the instance stands at (what `roll` brought it to), None where it knows no position
    stands: Option<u64>,
}

fn aim_name(side: Role) -> String { format!("aim|{side}") }
fn list_name(side: Role) -> String { format!("proposals_list|{side}") }

impl Instance {
    /// An instance of `side` that knows no position and holds no goal (see the head).
    pub fn new(side: Role, aim: &dyn Aim) -> Instance {
        let kind = aim.of(side);
        let (mem, aim_id) = Instance::fresh_memory(side, kind);
        Instance { side, kind, mem, aim_id, stands: None }
    }

    fn fresh_memory(side: Role, kind: AimKind) -> (WorkingMemory, EntryId) {
        let mut mem = WorkingMemory::new();
        mem.set_us(side);
        let owner = owner_for_side(&mem, side);
        let (id, _) = standing_put(&mut mem, owner, &aim_name(side), KIND_AIM, &json!({"kind": kind.word()}), &[]);
        (mem, id)
    }

    /// Everything held is let go (the instance knows no position).
    fn reset(&mut self) {
        let (mem, id) = Instance::fresh_memory(self.side, self.kind);
        self.mem = mem;
        self.aim_id = id;
        self.stands = None;
    }

    pub fn side(&self) -> Role { self.side }
    pub fn kind(&self) -> AimKind { self.kind }
    /// The memory the instance owns (a print and a test read it; nothing writes it from outside).
    pub fn memory(&self) -> &WorkingMemory { &self.mem }
    /// How many proposal entries are held.
    pub fn held(&self) -> usize { self.mem.by_kind(KIND_PROPOSAL).len() }
    /// How many proposal entries are held and marked (to be made again).
    pub fn held_marked(&self) -> usize { self.mem.by_kind(KIND_PROPOSAL).into_iter().filter(|id| self.mem.marked(*id)).count() }

    /// THE MEMORY'S `touch` (see the head): what a change marks of the proposals held.
    pub fn roll_change(&mut self, c: &Change) -> Rolled {
        let t = self.mem.touch(c);
        let marked = t.marked.iter().filter(|id| self.mem.get(**id).is_some_and(|e| e.kind == KIND_PROPOSAL)).count();
        Rolled { marked, kept: self.held() - self.held_marked() }
    }

    /// The instance is brought to the position of key `after` by the change `c` from the position of key `before` (None: no position before). Where it did not stand at `before`, nothing is kept.
    fn roll_known(&mut self, before: Option<u64>, c: &Change, after: u64) -> Rolled {
        let r = match before {
            Some(b) if self.stands == Some(b) => self.roll_change(c),
            _ => { self.reset(); Rolled::default() }
        };
        self.stands = Some(after);
        r
    }

    /// THE AIM OF THE SIDE IS SET (see the head): every proposal entry of the side is marked to be made again.
    pub fn set_aim(&mut self, kind: AimKind) {
        self.kind = kind;
        let owner = owner_for_side(&self.mem, self.side);
        let e = super::entries::named_entry(owner, aim_name(self.side), KIND_AIM, &json!({"kind": kind.word()}), None, &[]);
        let _ = self.mem.replace(self.aim_id, e);
    }

    /// THE LIST (see the head).
    pub fn goals_with(&mut self, stamp: &str, make: impl FnOnce(AimKind) -> ListMade) -> Listing {
        let owner = owner_for_side(&self.mem, self.side);
        let lname = list_name(self.side);
        let (lid, lfound) = standing(&mut self.mem, owner, &lname, KIND_LIST);
        // the list entry stands and every proposal it names stands: served from the entries, `make` is not called
        if let Some(f) = lfound.filter(|f| f.get("stamp").and_then(|s| s.as_str()) == Some(stamp)) {
            let names: Vec<String> = f.get("names").and_then(|n| n.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
            let mut served: Vec<Item> = vec![];
            for n in &names {
                match self.found(n, stamp) { Some(r) => served.push(r), None => break }
            }
            if served.len() == names.len() { let n = served.len(); return Listing { proposals: served, found_again: n, made_anew: 0 }; }
        }
        let ListMade { made, list_read } = make(self.kind);
        let mut out = Listing::default();
        let mut names: Vec<String> = vec![];
        for m in made {
            let mut name = m.record.name();
            let mut n = 1;
            while names.contains(&name) { n += 1; name = format!("{}#{n}", m.record.name()); }
            names.push(name.clone());
            match self.found(&name, stamp) {
                Some(kept) => { out.found_again += 1; out.proposals.push(kept); }
                None => {
                    out.made_anew += 1;
                    let owner = owner_for_side(&self.mem, m.record.side);
                    let (id, _) = standing(&mut self.mem, owner, &name, KIND_PROPOSAL);
                    keep_with(&mut self.mem, owner, &name, KIND_PROPOSAL, id, json!({"by": m.record.by, "aim": m.record.aim}), json!({"stamp": stamp, "record": m.record.form()}), &m.read, &[self.aim_id]);
                    out.proposals.push(m.record);
                }
            }
        }
        // the entries of proposals that are no longer proposed are let go
        for id in self.mem.by_kind(KIND_PROPOSAL) {
            let gone = self.mem.get(id).is_some_and(|e| !names.contains(&e.statement.id));
            if gone { let _ = self.mem.remove(id); }
        }
        keep_with(&mut self.mem, owner, &lname, KIND_LIST, lid, json!({"proposals": names.len()}), json!({"stamp": stamp, "names": names}), &list_read, &[self.aim_id]);
        out
    }

    /// The record of an entry that stands unmarked under the same stamp (None: it is not held, is marked, or was made under another stamp).
    fn found(&mut self, name: &str, stamp: &str) -> Option<Item> {
        let held = self.mem.by_kind(KIND_PROPOSAL).into_iter().find(|id| self.mem.get(*id).is_some_and(|e| e.statement.id == name))?;
        let owner = self.mem.get(held)?.owner.clone();
        let (_, answer) = standing(&mut self.mem, &owner, name, KIND_PROPOSAL);
        let a = answer?;
        if a.get("stamp").and_then(|s| s.as_str()) != Some(stamp) { return None; }
        Item::of_form(a.get("record")?)
    }
}

/// An entry put by its name (the aim's): its id and whether it was new.
fn standing_put(mem: &mut WorkingMemory, owner: &str, name: &str, kind: &str, term: &Value, depends: &[EntryId]) -> (EntryId, bool) {
    let e = super::entries::named_entry(owner, name.to_string(), kind, term, None, depends);
    mem.put_named(e).expect("an entry with no dependence is put")
}

/// ONE INSTANCE FOR EACH SIDE, rolled together by a move (see the head).
pub struct Instances { list: Vec<Instance> }

impl Instances {
    /// An instance for each side given, each with the aim the door gives it.
    pub fn of(sides: &[Role], aim: &dyn Aim) -> Instances { Instances { list: sides.iter().map(|s| Instance::new(*s, aim)).collect() } }
    pub fn get(&mut self, side: Role) -> Option<&mut Instance> { self.list.iter_mut().find(|i| i.side == side) }
    pub fn sides(&self) -> Vec<Role> { self.list.iter().map(|i| i.side).collect() }
    /// The aim of one side is set (see `Instance::set_aim`).
    pub fn set_aim(&mut self, side: Role, kind: AimKind) { if let Some(i) = self.get(side) { i.set_aim(kind); } }
    /// ROLLED TOGETHER BY A MOVE: the change between the positions is read once and given to every instance; with no position before nothing is kept.
    pub fn roll<G: Game + Placed>(&mut self, g: &G, board: &Static, before: Option<&G::State>, after: &G::State) -> Vec<(Role, Rolled)> {
        let change = before.map(|b| change_of(g, board, b, after)).unwrap_or_default();
        let (bk, ak) = (before.map(|b| g.key(b)), g.key(after));
        self.list.iter_mut().map(|i| (i.side, i.roll_known(bk, &change, ak))).collect()
    }
    /// The goals of every side at the position they stand at.
    #[allow(clippy::too_many_arguments)]
    pub fn goals<G: Game + Placed, J: Judge>(&mut self, assembly: &Assembly, g: &G, board: &Static, state: &G::State, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits) -> Vec<(Role, Listing)> {
        self.list.iter_mut().map(|i| (i.side, i.goals(assembly, g, board, state, given, p, judge, worth, limits))).collect()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the adapter for a real position

/// Carries the kind an instance holds to the proposers as a door value: not a kind of the door `aim` (it names none and no assembly names it), only what the instance was set to.
struct Carried(AimKind);
impl Aim for Carried {
    fn of(&self, _side: Role) -> AimKind { self.0 }
    fn name(&self) -> &'static str { "carried_by_instance" }
}

/// The relations the layer's rows have, with their number of arguments (layer 1 and 2's).
const ROWS: [(&str, usize); 6] = [(UNIT, 3), (BEAR, 4), (MAY_MOVE, 4), (TEMPO, 1), (ON_EDGE, 2), (ON_LINE, 2)];

/// THE WIDE READ (see the head): every relation with nothing fixed, its cause said (made by `kept::wide_read_of`, the one place).
fn wide_read() -> Read { wide_read_of(&ROWS, "the proposers read the position through the rules (the units, who bears on a place, the worth of the position and of the position without a unit), not through a reader: no narrower record of what they read can be had, so the whole position is the read") }

/// What the proposals read that is not a row (see the head): the side to move's clock, the limits, the given, the assembly, the worth, the aim.
#[allow(clippy::too_many_arguments)]
fn stamp_of<G: Game + Placed>(assembly: &Assembly, g: &G, state: &G::State, side: Role, kind: AimKind, given: &Given, p: &Params, worth: &str, limits: &Limits) -> String {
    format!("{}|side {side}|{}|{:?}|{:?}|{:?}|{:?}|mover {:?}|draw {:?}", assembly.describe(), kind.word(), given, p, worth, limits, g.mover(state), g.moves_before_draw(state))
}

fn record_of<'p, S>(side: Role, other: Role, x: &Proposal<'p, S>) -> Item {
    let goals: Vec<String> = x.goals().into_iter().map(|g| format!("{}:{}", g.side, formula_words(&g.says))).collect();
    Item { side: if x.ours { side } else { other }, by: x.by.to_string(), aim: format!("{:?}", x.aim), target: goals.join(" | "), gain: x.gain, key: x.key.map(|k| format!("{k:?}")) }
}

/// THE ONE PROPOSER PATH (see the head): the proposals of the assembly's proposers asked from the seat of `side` at `state`, made into items.
#[allow(clippy::too_many_arguments)]
pub fn fresh<'p, G: Game + Placed, J: Judge>(assembly: &Assembly, g: &G, board: &Static, state: &G::State, side: Role, kind: AimKind, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits) -> Vec<Item> where G::State: 'p {
    let Some(seat) = Seat::new(g, board, state, side, given, p, judge) else { return vec![] };
    let now = worth.of(g, state, side).ok();
    let limits = Limits { read_until: None, record: false, to_beat: None, against_all: false, ..limits };
    let priority = assembly.priority(worth.name());
    let aim = Carried(kind);
    let cx = Cx::new(g, board, state, side, given, p, judge, limits, &seat, false, worth, now, &*priority, &aim);
    let Doors { proposer, .. } = assembly.build(&cx, None::<&Stretching<'p, G::State>>, Gathering::Off);
    let at = At { g, board, judge, state, side, left: limits.k };
    let mut mem = WorkingMemory::new();
    mem.set_us(side);
    let other = g.other(side);
    let listed: Vec<Proposal<'p, G::State>> = proposer.top(&at, &mut mem);
    listed.iter().filter(|x| x.refused.is_none()).map(|x| record_of(side, other, x)).collect()
}

impl Instance {
    /// THE INSTANCE ROLLED BY A MOVE (see the head).
    pub fn roll<G: Game + Placed>(&mut self, g: &G, board: &Static, before: Option<&G::State>, after: &G::State) -> Rolled {
        let change = before.map(|b| change_of(g, board, b, after)).unwrap_or_default();
        self.roll_known(before.map(|b| g.key(b)), &change, g.key(after))
    }

    /// THE GOALS AT A POSITION (see the head).
    #[allow(clippy::too_many_arguments)]
    pub fn goals<G: Game + Placed, J: Judge>(&mut self, assembly: &Assembly, g: &G, board: &Static, state: &G::State, given: &Given, p: &Params, judge: &J, worth: &dyn Worth<G>, limits: Limits) -> Listing {
        if self.stands != Some(g.key(state)) { self.reset(); self.stands = Some(g.key(state)); }
        let limits = Limits { read_until: None, record: false, to_beat: None, against_all: false, ..limits };
        let stamp = stamp_of(assembly, g, state, self.side, self.kind, given, p, worth.name(), &limits);
        let side = self.side;
        self.goals_with(&stamp, |kind| {
            let read = wide_read();
            ListMade { made: fresh(assembly, g, board, state, side, kind, given, p, judge, worth, limits).into_iter().map(|record| Made { record, read: read.clone() }).collect(), list_read: read }
        })
    }
}
