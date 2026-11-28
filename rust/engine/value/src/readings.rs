//! PLAN 79.60 PART A: THE LIST OF READINGS OF LAYER 3 (SYSTEM_SPEC 11 last block, "layer 3 offers several readings of the same thing, by name"; ledger rows 60, 35; piece: the value and the measure of progress). Game-free.
//! Kaveh 2026-11-27: "all of these different ways should be available as options in the layer so that we can look at one of them or multiples of them or all of them".
//!
//! INTERFACE (written before the bodies).
//!   `Readings<G>`                    a list that holds readings under NAMES: a reading is anything that is `Assess<G>` (the value, the plain count, the measure toward a goal, the simple readings of `simple`, a fitted table read as a reading).
//!                                    The `Assess` trait is NOT changed; the list only holds what implements it. A name is the key the list was given at `add`, unique in the list (a second `add` of a name is refused); the reading's own `name()` stays
//!                                    what it says of itself (the table it read) and is put in `Given::reading`.
//!     `Readings::new()`               the empty list.
//!     `add(name, reading)`            puts a reading in the list under `name`; Err when the name is taken or empty.
//!     `names()`                       the names, in the order they were added.
//!     `ask(name, &Question)`          one reading asked: its `Given`. A name the list does not hold answers `Unanswered` (a cut is a gap, never a number) and says which names it holds.
//!     `ask_some(&[names], &Question)` the named readings, in the order asked, each with its `Given`.
//!     `ask_all(&Question)`            every reading, in the order added.
//!   `Given { name, reading, answer }` what a reading said: the name it is listed under, the reading's own name, and its answer, or the `Unanswered` it returned IN ITS PLACE: a reading that cannot answer does not stop the others.
//! WHO CALLS. The layer's tests and print; nothing above layer 3 yet (which reading the layers above use is the next layers' plans: the wake and the search read what they read today).
use crate::{Answer, Assess, Question, Unanswered};
use cs_game::Game;

/// What one reading said, under the name it is listed by.
#[derive(Debug, Clone, PartialEq)]
pub struct Given {
    /// the name the reading is listed under
    pub name: String,
    /// the reading's own name (what it says of itself: the table it read)
    pub reading: String,
    /// its answer, or the `Unanswered` it returned in its place
    pub answer: Result<Answer, Unanswered>,
}

/// A list of readings of one game's positions, asked by name.
pub struct Readings<G: Game> { items: Vec<(String, Box<dyn Assess<G>>)> }

impl<G: Game> Default for Readings<G> { fn default() -> Self { Readings { items: vec![] } } }

impl<G: Game> Readings<G> {
    pub fn new() -> Readings<G> { Readings::default() }

    /// Put a reading in the list under `name` (not empty, not taken).
    pub fn add(&mut self, name: &str, reading: impl Assess<G> + 'static) -> Result<(), String> {
        if name.is_empty() { return Err("a reading is listed under a name".into()); }
        if self.items.iter().any(|(n, _)| n == name) { return Err(format!("the list already holds a reading named {name}")); }
        self.items.push((name.to_string(), Box::new(reading)));
        Ok(())
    }

    /// The names, in the order the readings were added.
    pub fn names(&self) -> Vec<String> { self.items.iter().map(|(n, _)| n.clone()).collect() }

    pub fn len(&self) -> usize { self.items.len() }

    pub fn is_empty(&self) -> bool { self.items.is_empty() }

    /// One reading asked by name; a name not in the list is `Unanswered`.
    pub fn ask(&self, name: &str, q: &Question<G>) -> Given {
        match self.items.iter().find(|(n, _)| n == name) {
            Some((n, r)) => Given { name: n.clone(), reading: r.name(), answer: r.assess(q) },
            None => Given { name: name.to_string(), reading: String::new(), answer: Err(Unanswered(format!("the list holds no reading named {name} (it holds: {})", self.names().join(", ")))) },
        }
    }

    /// Some of the readings, in the order asked.
    pub fn ask_some(&self, names: &[&str], q: &Question<G>) -> Vec<Given> { names.iter().map(|n| self.ask(n, q)).collect() }

    /// Every reading, in the order added.
    pub fn ask_all(&self, q: &Question<G>) -> Vec<Given> { self.items.iter().map(|(n, r)| Given { name: n.clone(), reading: r.name(), answer: r.assess(q) }).collect() }
}
