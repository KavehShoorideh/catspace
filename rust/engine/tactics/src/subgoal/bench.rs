//! PLAN 79.101, THE RECORDER OF THE BENCH (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105 the order, 104 the weight, 103 progress, 98 one frontier; piece: tactical reasoner, layer 4). Game-free: it names no object of a game.
//!
//! WHAT IT IS. The measuring side of the one heap: where `Limits::whole_reading` is on, every item the reading MAKES (opened or not) is written down with what is known of it, so that any order of reading can be scored afterwards, offline, over the saved tree (`scripts/bench_score.py`). It decides nothing and nothing on the decision path reads it back: the arena and the stretch call the `Recorder` (write only) and the driver `decision/examples/bench_print.rs` takes the items out with `take`.
//! WHY NOT THE GATHERER. The gatherer of `subgoal/shell.rs` (plan 79.91) writes ONE row per PROPOSAL answered; the items of the heap are made inside one reading, below the door the gatherer stands at. There is no second log of openings either: `ReadLog` (mod.rs) notes the openings only, with no parent and none of the items left in the heap, so the recorder stands beside it, in the same places (`Arena::read_defect`, `Arena::stretch_item`) and makes no log of its own that a decision could use.
//!
//! INTERFACE.
//!   `Recorder::new(ours_is) -> Recorder`   one per arena (one per READING of the decision: the arenas of every proposal and of the other side's replies); it takes a number `reading` from the sink. Called by `Arena::new` where `Limits::whole_reading` is on, and by nothing else.
//!   `Recorder::made(key, parent, fields) -> u32`, `alias`, `set_replies`, `set_lacks`, `opened`, `end_outlook`, `mark`   called by the arena (arena.rs) and its stretch (stretch.rs) at the place an item is put into the heap, opened, and where the reading of the arena ends. `key` is the arena's own name of the thing the item stands for (`(0, picture)`, `(1, position)`, `(2, defect)`), which the arena gives and nothing else interprets.
//!   `reset()`, `take() -> Vec<Item>`, `opened_total()`, `left_unread()`   the sink of the thread (one position is read on one thread): the driver clears it before a position and takes the items after it.
//!   `settle_answer(items, chosen, how)`   the driver's one call to say WHICH marks are the answer's (see `Answer`).
//!   `Item::json()`   the item as one JSON value, the form of the file.
//!
//! THE FILE, one per position, written by the driver (`bench_print record`):
//!   { "id": the record's id, "whole": bool (the heap was empty everywhere: no budget, clock or bound left an item unread), "settled": "proof" | "estimate" | "none", "answer_right": bool (the first step equals the set's answer; the driver compares, the recorder does not know it), "opened": the count of items opened, "left": the items left unread, "items": [Item] }
//! AN ITEM { id, reading (the arena it was made in), parent (the id of the item whose opening made it; null for a root of a reading), what (the `Opening` word: `defect:<kind>`, `picture`, `position`), goal (the root goal it belongs to: unique over the file), goal_side ("ours" | "theirs": whose goal), to_move ("ours" | "theirs": whose move it is at the item), made (own moves made), distance, alts (`Open::alts`), replies (the count of replies of the defending side at the last move of that side on the line; null where there is none), weight (`Open::weight`: 1 where `Limits::weight_orders` is off), lacks (the count of what the picture lacks, null where no picture was read there), key { gain, chance, moves } (the key main gave it when it was made), estimate (the outcomes of the `Worth` where one was asked: always null here, the arena asks none), stake (the gain of the proposal the reading is for where it carried one, else null), opened, order (the place in the order of opening over the whole file, null if never opened), outlook ("proven" | "refuted" | "unread" at the end of the reading), same_as (the id of an earlier item of the same arena that stands for the same entry of the working memory, else null), on_answer }.
//!   `lacks` and `replies` are written where the thing they count is known; an item put in the heap unread (a reply's position of a stretch for the end) has `lacks` from the moment it is read.
//! THE OPENING IS A ROOT-TO-ITEM TREE. A defect's parent is the defect whose reading made the goal it hangs under (through the parts of an 'and'); a position's parent is the item of the position above it, the picture's item standing for the picture's root position (which is never an item of its own: opening the picture opens it); a picture is a root. A position that is nearer or dead at once (by value or by the rules) is not made an item: it needs no opening.
use super::{Key, Open};
use std::cell::RefCell;
use std::collections::HashMap;

/// What the arena calls an item's thing: (kind, index): 0 a picture, 1 a position of a stretch, 2 a defect.
pub type Thing = (u8, usize);

/// What the arena tells at the moment an item is made.
#[derive(Debug, Clone)]
pub struct Fields {
    /// the item as the heap's key was made from it (its kind, own moves made, distance, alternatives, the weight of its line)
    pub open: Open,
    /// the arena's number of the root goal the item belongs to
    pub root: usize,
    pub goal_ours: bool,
    pub to_move_ours: bool,
    pub lacks: Option<u32>,
    pub key: Key,
    pub stake: Option<f64>,
    /// the entry of the working memory the item stands for (a defect's), for `same_as`
    pub entry: Option<u64>,
}

/// One item made (see the head).
#[derive(Debug, Clone)]
pub struct Item {
    pub id: u32, pub reading: u32, pub parent: Option<u32>, pub what: String, pub goal: u32, pub goal_side: &'static str, pub to_move: &'static str,
    pub made: u32, pub distance: u32, pub alts: usize, pub replies: Option<u32>, pub weight: f64, pub lacks: Option<u32>, pub key: (f64, f64, u32),
    pub stake: Option<f64>, pub opened: bool, pub order: Option<u32>, pub outlook: &'static str, pub same_as: Option<u32>, pub on_answer: bool,
    /// the marks of the three kinds of answer a reading can give; the driver picks the one that is the answer (`settle_answer`)
    pub marks: [bool; 3],
}

/// Which kind of answer the chosen reading gave: PROOF (a stretch settled against every reply: the items of its strategy), PLAN (a whole plan, no reply read against it: the defects on its chain), HOLD (the holding step: the roots of the pictures it was taken among), NONE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer { Proof, Plan, Hold, None }

impl Answer {
    pub fn index(self) -> Option<usize> { match self { Answer::Proof => Some(0), Answer::Plan => Some(1), Answer::Hold => Some(2), Answer::None => None } }
    /// the word the file's `settled` says: a proof is a proof, everything else an estimate (or none)
    pub fn settled(self) -> &'static str { match self { Answer::Proof => "proof", Answer::Plan | Answer::Hold => "estimate", Answer::None => "none" } }
}

impl Item {
    pub fn json(&self) -> cs_rep::serde_json::Value {
        use cs_rep::serde_json::json;
        json!({ "id": self.id, "reading": self.reading, "parent": self.parent, "what": self.what, "goal": self.goal, "goal_side": self.goal_side, "to_move": self.to_move,
            "made": self.made, "distance": self.distance, "alts": self.alts, "replies": self.replies, "weight": self.weight, "lacks": self.lacks,
            "key": { "gain": self.key.0, "chance": self.key.1, "moves": self.key.2 }, "estimate": null, "stake": self.stake,
            "opened": self.opened, "order": self.order, "outlook": self.outlook, "same_as": self.same_as, "on_answer": self.on_answer })
    }
}

#[derive(Default)]
struct Sink { items: Vec<Item>, readings: u32, goals: u32, opened: u64, left: u64 }

thread_local! { static SINK: RefCell<Sink> = RefCell::new(Sink::default()); }

/// Clear the sink of this thread (before a position is read).
pub fn reset() { SINK.with(|s| *s.borrow_mut() = Sink::default()); }
/// Take the items out (after a position is read).
pub fn take() -> Vec<Item> { SINK.with(|s| std::mem::take(&mut s.borrow_mut().items)) }
/// The items opened so far on this thread, over all the arenas of the decision: what `BENCH_NODES` bounds.
pub fn opened_total() -> u64 { SINK.with(|s| s.borrow().opened) }
/// The items an arena left unread (in its heap, parked by a budget, a bound or the clock) when its reading ended, summed over the arenas: nought where the reading was whole.
pub fn left_unread() -> u64 { SINK.with(|s| s.borrow().left) }

/// The driver's one call: which marks are the answer's. `chosen` is the reading whose analysis the decision returned (`Analysis::bench_reading`); only its items can be on the answer, and only the marks of `how`.
pub fn settle_answer(items: &mut [Item], chosen: Option<u32>, how: Answer) {
    for it in items.iter_mut() { it.on_answer = match (how.index(), chosen) { (Some(k), Some(r)) => it.reading == r && it.marks[k], _ => false }; }
}

/// One per arena (see the head).
pub struct Recorder {
    reading: u32,
    by: HashMap<Thing, u32>,
    goals: HashMap<usize, u32>,
    entries: HashMap<u64, u32>,
}

impl Recorder {
    pub fn new() -> Recorder { let reading = SINK.with(|s| { let mut s = s.borrow_mut(); s.readings += 1; s.readings }); Recorder { reading, by: HashMap::new(), goals: HashMap::new(), entries: HashMap::new() } }
    pub fn reading(&self) -> u32 { self.reading }

    /// An item is made (put into the heap): `parent` is the arena's name of the thing whose opening made it.
    pub fn made(&mut self, key: Thing, parent: Option<Thing>, f: Fields) -> u32 {
        let parent = parent.and_then(|p| self.by.get(&p).copied());
        let goal = *self.goals.entry(f.root).or_insert_with(|| SINK.with(|s| { let mut s = s.borrow_mut(); s.goals += 1; s.goals }));
        let same_as = f.entry.and_then(|e| match self.entries.get(&e) { Some(&first) => Some(first), None => None });
        let id = SINK.with(|s| {
            let mut s = s.borrow_mut();
            let id = s.items.len() as u32;
            s.items.push(Item { id, reading: self.reading, parent, what: f.open.what.word(), goal, goal_side: if f.goal_ours { "ours" } else { "theirs" }, to_move: if f.to_move_ours { "ours" } else { "theirs" }, made: f.open.made, distance: f.open.distance, alts: f.open.alts, replies: None, weight: f.open.weight, lacks: f.lacks, key: (f.key.gain, f.key.chance, f.key.moves), stake: f.stake, opened: false, order: None, outlook: "unread", same_as, on_answer: false, marks: [false; 3] });
            id
        });
        if let Some(e) = f.entry { self.entries.entry(e).or_insert(id); }
        self.by.insert(key, id);
        id
    }
    /// The same item under a second name (the root position of a picture is the picture's item).
    pub fn alias(&mut self, key: Thing, of: Thing) { if let Some(&id) = self.by.get(&of) { self.by.insert(key, id); } }
    fn with<F: FnOnce(&mut Item)>(&self, key: Thing, f: F) { if let Some(&id) = self.by.get(&key) { SINK.with(|s| f(&mut s.borrow_mut().items[id as usize])); } }
    pub fn set_replies(&mut self, key: Thing, n: usize) { self.with(key, |i| i.replies = Some(n as u32)); }
    pub fn set_lacks(&mut self, key: Thing, n: u32) { self.with(key, |i| i.lacks = Some(n)); }
    /// The item is opened: its place in the order of opening over the whole decision.
    pub fn opened(&mut self, key: Thing) {
        let order = SINK.with(|s| { let mut s = s.borrow_mut(); s.opened += 1; s.opened as u32 });
        self.with(key, |i| { i.opened = true; i.order = Some(order); });
    }
    /// What the reading says of the item at the end of it (the words of `Outlook`).
    pub fn end_outlook(&mut self, key: Thing, outlook: &'static str) { self.with(key, |i| i.outlook = outlook); }
    /// The item is on the answer of kind `how` (0 proof, 1 plan, 2 hold).
    pub fn mark(&mut self, key: Thing, how: Answer) { if let Some(k) = how.index() { self.with(key, |i| i.marks[k] = true); } }
    /// The arena's reading ended with this many items left unread.
    pub fn left(&mut self, n: u64) { SINK.with(|s| s.borrow_mut().left += n); }
}

impl Default for Recorder { fn default() -> Self { Recorder::new() } }
