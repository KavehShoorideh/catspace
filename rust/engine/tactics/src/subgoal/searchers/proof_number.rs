//! PLAN 79.109 PART (C), THE SEARCHER KIND BY PROOF-NUMBER SEARCH, behind the door `searcher` (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107, 111; piece: tactical reasoner, layer 4).
//! A CANDIDATE: `Assembly::named("with_proof_number")` is `main` with `searcher = proof_number`; `main` is not changed.
//!
//! INTERFACE (written before the body).
//!   `ProofNumberSearcher::new(stretch, roots, gather) -> Self`   the kind, made by `Assembly::build` only (as `BoundsSearcher::new`). It implements `shell::Searcher`.
//!   WHAT IT TAKES: the proposal (`Making`) and the position, as every searcher. WHAT IT GIVES: `Searched` and the standard record, as every searcher. For a proposal of the END OF THE GAME (`Making::End`) the stretch of the end is read by proof-number search with thresholds (df-pn): the arena is made and finished as for the kind by bounds, and only the choice of which position is opened next is made by `proof_number::solve` over the table, instead of the arena's heap (the arena's `Arena::run_proof_number`, written in stretch.rs next to the generators it drives, is the problem that part A is given). For every other proposal (a gain, units, safety) the kind by bounds reads, unchanged: the scope of the plan is the end.
//!   WHAT IT KEEPS: one `proof_table::Table` for each goal asked (the goal's key as `RootsReading::goal_key` makes it), for the length of the decision; a deeper asking of the same goal reads with it (it replaces `Arena::deepen` for this kind). The asker's clock (`Limits::read_until`) and the turn's budget of positions are kept by the lifted `Arena::open_position`.
//! WHO CALLS. `roots::decide_through_assembly` through the door; nothing else.
use super::by_bounds::BoundsSearcher;
use crate::ledger::Judge;
use crate::limits::Limits;
use crate::roots::RootsReading;
use crate::subgoal::shell::{self, At, Gathering, Searched, Searcher};
use crate::subgoal::proof_table::Table;
use crate::subgoal::{record, Key, Stretching};
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;

/// The card of the kind by proof-number search (door `searcher`): a CANDIDATE.
pub const PROOF_NUMBER_CARD: shell::KindCard = shell::KindCard { door: "searcher", name: "proof_number", why: "reads the end of the game by proof-number search with thresholds (df-pn) over a table of positions (Nagai's df-pn): the most proving position is opened next, and what a turn proved or disproved stays in the table for the next, deeper turn; the other goals are read by the kind by bounds", standing: shell::KindStanding::Candidate, reason: "built from the published method (docs/ANALYST_PLAN.md 79.109 BUILT) and tested against the kind by bounds on the held fixtures that ask the end; not used by main until its cost and its answers are measured after assembly", evidence: "docs/ANALYST_PLAN.md: 79.109 BUILT" };

/// THE SEARCHER BY PROOF-NUMBER SEARCH (see the head of this file).
pub struct ProofNumberSearcher<'g, 'r, 'p, G: Game + Placed, J: Judge> { inner: BoundsSearcher<'g, 'r, 'p, G, J> }

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> ProofNumberSearcher<'g, 'r, 'p, G, J> {
    /// The kind reading `roots` (given the decision's table here: `RootsReading::proof`, which makes the reading of the end go through `proof_number::solve`) with the caller's stretch and gatherer. The other proposals are read by the kind by bounds that this one wraps (one owner of the reading; nothing is written twice).
    pub fn new(stretch: Option<&'r Stretching<'p, G::State>>, mut roots: RootsReading<'r, G, J>, gather: Gathering<'g>) -> Self {
        roots.proof = Some(std::rc::Rc::new(std::cell::RefCell::new(Table::new())));
        ProofNumberSearcher { inner: BoundsSearcher::new(stretch, roots, gather) }
    }
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for ProofNumberSearcher<'g, 'r, 'p, G, J> {
    fn name(&self) -> &'static str { "proof_number" }
    fn card(&self) -> shell::KindCard { PROOF_NUMBER_CARD }
    fn answers_in_bounds(&self) -> bool { true }
    fn why(&self) -> &'static str { "the candidate for the end of the game: proof-number search with thresholds (df-pn) over a table of positions, from the published method; the other goals are read by the kind by bounds" }
    fn take_record(&mut self) -> Option<record::SearchRecord> { self.inner.take_record() }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits) -> Searched { self.search_until(at, mem, p, below, limits, None) }
    /// The end of the game is read with the table in the place of the arena kept (`Arena::deepen` is not used by this kind: `Limits::continue_reading` is off for this proposal only); every other proposal is read by the kind by bounds as it stands.
    fn search_until(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> Searched {
        if matches!(p.aim, shell::Making::End) { let l = Limits { continue_reading: false, ..*limits }; return self.inner.search_until(at, mem, p, below, &l, until); }
        self.inner.search_until(at, mem, p, below, limits, until)
    }
}
