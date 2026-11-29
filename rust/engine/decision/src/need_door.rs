//! PLAN 79.65 PART F, THE WAKE'S DOOR FOR NEEDS (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (v); SYSTEM_SPEC 8 rules of entry; AGENTS rule 7; ledger rows 65, 50; piece: the wake). Game-free: it reads a need only through `cs_tactics::need::Need` and the game through `Game` and `Placed`.
//!
//! INTERFACE (written before the body).
//!   `NeedDoor { needs, k, nodes, depth }`   what `WakeInputs::needs` carries: the needs the caller gives (from a fixture written by hand, or from a reading in hindsight in sleep: never from the wake itself, the imagining is not built), `k` (the own moves arrival may use), `nodes` (the fuse of the
//!                                           sound reading's question, a named cap and a cut is a gap) and `depth` (its plies). None in `WakeInputs` is the default: the door is OFF and a decision is what it was.
//!   `read(st, g, s, history, judge, door) -> (Vec<String>, Vec<NeedLog>)`   for each need whose side is the side to move at `s` and which is well formed there (part A's test of the need at the position, `Need::holding`): the need is asked as a goal of the sound reading (part C, `needask::ask_need`), and the first moves of its ways of arrival (part B), the
//!                                           joint ways first, are returned in the order of the needs; each need is logged with its answer (by force, if left alone, cannot arrive, gap) and its cause. A need of the other side, or one that is not well formed, is logged as skipped and names nothing.
//!   Called by: `wake::decide_seen`, which reads the names FIRST through the order the search already takes (`Search::named`: read first and in full, never reduced). They are an ORDER and never a value: nothing here adds to a judge's sum (rule 7); the search's value at its finished depth is what it would be with the names left out (the test says so).
use crate::log::NeedLog;
use cs_rep::history::Seen;
use cs_tactics::ledger::Judge;
use cs_tactics::need::{row_words, Need};
use cs_tactics::needask::{ask_need, NeedAsk};
use cs_game::graph::Static;
use cs_game::placed::Placed;
use cs_game::Game;
use std::sync::Arc;

/// The needs the wake is given and how they are asked (see the header).
#[derive(Debug, Clone)]
pub struct NeedDoor { pub needs: Vec<Need>, pub k: u32, pub nodes: u64, pub depth: i32 }

/// The names to read first and the log of each need (see the header).
pub fn read<G: Game + Placed, J: Judge>(st: &Static, g: &G, s: &G::State, history: &Arc<Seen>, judge: &J, door: &NeedDoor) -> (Vec<String>, Vec<NeedLog>) {
    let mut names: Vec<String> = vec![];
    let mut logs: Vec<NeedLog> = vec![];
    let mover = g.mover(s);
    for need in &door.needs {
        let rows: Vec<String> = need.unmet.iter().map(row_words).collect();
        let mut log = NeedLog { id: need.id.clone(), side: need.side.clone(), unmet: rows, ..NeedLog::default() };
        let Some(side) = need.role(g) else { log.verdict = "skipped".into(); log.cause = "the need's side is not a side of the game".into(); logs.push(log); continue };
        if mover != Some(side) { log.verdict = "skipped".into(); log.cause = "the side of the need is not the side to move".into(); logs.push(log); continue; }
        let ck = need.holding(g, st, s);
        if !ck.well_formed() { log.verdict = "skipped".into(); log.cause = "the need is not well formed at the position: a met row does not hold or an unmet row does".into(); logs.push(log); continue; }
        let a = ask_need(&NeedAsk { game: g, board: st, state: s, need, side, k: door.k, nodes: door.nodes, depth: door.depth, judge, history: history.clone(), ordered: true });
        log.verdict = a.verdict.word().into();
        log.cause = a.cause.clone();
        log.nodes = a.nodes;
        log.named = a.order.clone();
        for m in &a.order { if !names.contains(m) { names.push(m.clone()); } }
        logs.push(log);
    }
    (names, logs)
}
