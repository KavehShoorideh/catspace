//! PLAN 79.103, THE SEARCHER BY BOUNDS, THE ONE USED (SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats", (a), (b), (c) first half, and the corrections of 2026-12-07; ledger rows 107, 96; piece: tactical reasoner, layer 4; literature: B* (Berliner 1979), Score Bounded search (Cazenave and Saffidine 2010), the backed-up value of a forcing tree, alpha-beta's cut at the root).
//! WHY IT IS THE ONE USED. The decision needs an AMOUNT, not a yes: for a forced gain the proofs differ in size, and the searcher that returns the first proof (`first_proof::FirstProofSearcher`) gave the decider one step and no amount, so a gain of 1 was returned before a gain of 7 (record 8jpRQ). The stop needs a BOUND: a stop that rests on an estimate is unsound, and the stop by separation of bounds (the plan after this one) needs `least` and `most` it can trust. One CURRENCY lets the pieces be compared and learned: a step is `Bounds { least_net, least, most }`, the same for every kind of searcher, whatever the goal.
//! WHAT IT DOES. It reads with the SAME arena and the SAME stretch as the first-proof kind (one owner of the reading; no second search is written: it wraps `FirstProofSearcher` and sets `RootsReading::bounds`). What differs is what is settled and what is given back.
//!   (1) The stretch for a gain is read with `Limits::settled_kept`: it does not stop at the first first step that settles; every first step that settles is kept with the NET its worst line keeps (the least over the replies, the greatest over our steps: `stretch.rs` `choose_stretch`, `best_step`, `settled_firsts`). The stretch for the end may still stop at the first (its bounds meet at the win).
//!   (2) THE CUT keeps the reading from going on to its budget: the best net proven so far is kept at the root; a first step is closed as soon as one reply is read that leaves it a net no greater than that best (`stretch.rs` `after_opening`: alpha-beta's cut at the root); the reading ends when a net meets the greatest net the rules allow here (the worths of the other side's units standing) or no open item is left. No new number.
//!   (3) Each settled first step becomes a `Way` with `Bounds`: `least_net` the net proven in the measure; `least` the outcomes the worth reads of the state the worst line leaves (an ESTIMATE, except where the line ends the game by the rules); `most` the rules' best outcome for the asker wherever something below the step is unread, never the goal's worth. A step read and not settled (closed by the cut, or its replies not all read) is NOT given as a way: the stretch holds no worst reply for an unsettled line, so no `least` can be said of it; the record lists it with the reason (`record::Fate::Closed`, `NotRead`).
//!   (4) ONE READING FOR EVERY WORTH: the gain is asked once for each worth of unit standing; the settled first steps with their nets are kept under the position in the working memory (`kept::gains_keep`) and a later gain at the same position is answered from them where a net of at least its worth was proven (`RootsReading::recalled`); else the stretch is read.
//!   Ways of a plain reading of units carry no bounds (nothing was read against a reply, and no `least` is proven); the ways that have the end of the game for us carry `Bounds::of_end` (the rules).
//! THE DECIDER reads it: a step with a net proven scores by its `least` (`roots::ByOutcomes::reading`); where several ways serve a step, the greatest `least`. The stop is not touched here.
//! INTERFACE. `BoundsSearcher::new(stretch, roots, gather)`; implements `shell::Searcher`; chosen by the assembly (PLAN 79.104: `assembly::Assembly`; the drivers take `--assembly <name>` and `--with searcher=<kind>`).
use super::first_proof::FirstProofSearcher;

/// PLAN 79.104: the card of the kind by bounds (door `searcher`): USED.
pub const BY_BOUNDS_CARD: shell::KindCard = shell::KindCard { door: "searcher", name: "by_bounds", why: "answers in bounds: every first step that settles, with the net its worst line keeps (proven), the outcomes that line leaves (the worth's estimate) and the rules' best, so that the decider has an amount and the stop can have a bound", standing: shell::KindStanding::Used, reason: "", evidence: "docs/ANALYST_PLAN.md: 79.103 BUILT" };
use crate::ledger::Judge;
use crate::limits::Limits;
use crate::roots::RootsReading;
use crate::subgoal::shell::{self, At, Gathering, Searched, Searcher};
use crate::subgoal::{record, Key, Stretching};
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;

/// THE SEARCHER BY BOUNDS (see the head of this file).
pub struct BoundsSearcher<'g, 'r, 'p, G: Game + Placed, J: Judge> { inner: FirstProofSearcher<'g, 'r, 'p, G, J> }

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> BoundsSearcher<'g, 'r, 'p, G, J> {
    /// The searcher by bounds reading `roots` (its reading is made by bounds: `RootsReading::bounds` is set here) with the caller's stretch and gatherer.
    pub fn new(stretch: Option<&'r Stretching<'p, G::State>>, mut roots: RootsReading<'r, G, J>, gather: Gathering<'g>) -> Self {
        roots.bounds = true;
        BoundsSearcher { inner: FirstProofSearcher { record: None, stretch, roots: Some(roots), gather } }
    }
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for BoundsSearcher<'g, 'r, 'p, G, J> {
    fn name(&self) -> &'static str { "by_bounds" }
    fn card(&self) -> shell::KindCard { BY_BOUNDS_CARD }
    fn answers_in_bounds(&self) -> bool { true }
    fn why(&self) -> &'static str { "the one used: the decision needs an amount and the stop needs a bound, so every first step that settles is given with the net its worst line keeps (proven, in the measure), the outcomes that line leaves (the worth's estimate) and the rules' best; one currency for every goal, read with the same arena and stretch as the first-proof kind" }
    fn take_record(&mut self) -> Option<record::SearchRecord> { self.inner.take_record() }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits) -> Searched { self.inner.search(at, mem, p, below, limits) }
    fn search_until(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> Searched { self.inner.search_until(at, mem, p, below, limits, until) }
}
