//! PLAN 79.74, LAYER 4: THE ANALYSIS OBJECT -- THE METHOD THAT READS A POSITION AND WRITES INTO THE WORKING MEMORY (SYSTEM_SPEC 11 blocks "THE ANALYSIS CORE, ONE DESIGN", "One tree and not a second planner; a working memory", "How far, and the detection of loops and spirals, are basic methods of the core object";
//! ledger rows 74, 75, 77 to 82; piece: tactical reasoner). Game-free. Owner of nothing the table gives to another piece: the memory is layer 1's `cs_rep::working`, the rows are layer 1's, the move's change is layer 1's `Change::between` of the rows of the two boards.
//!
//! INTERFACE (written before the body).
//!   `change_of(game, board, before, after) -> Change`     what a move changed in the rows of the position (layer 1's `Change::between` over layer 1's rows of the two boards): the memory's `step` is handed this beside the graph's own make.
//!   `goal_entry(mem, formula, kind, depends) -> EntryId`    a goal said as an entry of the memory: its pattern the rows its formula reads (a row is read the same whether it must hold or must not), owner `OWNER`; an equal goal is not put twice (the meeting is counted by the memory).
//!   Called by: tactics/src/plantree.rs, tactics/src/subgoal.rs, the print drivers.
use cs_base::logic::{lits_of, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
use cs_rep::working::{Entry, EntryId, WorkingMemory};

/// The owner of every entry this layer writes.
pub const OWNER: &str = "tactics";

/// What a move changed in the rows of the position.
pub fn change_of<G: Game + Placed>(g: &G, board: &Static, before: &G::State, after: &G::State) -> Change {
    let reader = FactReader::new(board.board(), None);
    let (a, b) = (GraphKeeper::new(board, g, before), GraphKeeper::new(board, g, after));
    Change::between(&reader.facts(a.live()), &reader.facts(b.live()))
}

/// A goal as an entry: its formula's rows as the pattern (positive, so that it reads the facts whatever the polarity), `kind` and the entries it depends on.
pub fn goal_entry(mem: &mut WorkingMemory, formula: &Formula, kind: &str, depends: &[EntryId]) -> Result<EntryId, String> {
    let mut pattern: Vec<Lit> = lits_of(formula).into_iter().map(|l| Lit { neg: false, ..l }).collect();
    pattern.sort_by_key(|l| format!("{l:?}"));
    pattern.dedup();
    let text: Vec<String> = pattern.iter().map(|l| format!("{l:?}")).collect();
    let st = Statement { id: format!("{kind}:{}", text.join("&")), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    mem.put(Entry::new(st, OWNER, kind).depending_on(depends))
}
