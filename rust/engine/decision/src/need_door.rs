//! PLAN 79.65 PART F, THE WAKE'S DOOR FOR NEEDS (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (v); SYSTEM_SPEC 8 rules of entry; AGENTS rule 7; ledger rows 65, 50; piece: the wake). Game-free: it reads a need only through `cs_tactics::need::Need` and the game through `Game` and `Placed`.
//!
//! PLAN 79.66 PART E (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in", (v); ledger rows 66, 65): THE DOOR ON. `ImagineDoor { frames, kit, names, steps, share, k, nodes, depth }` is what `WakeInputs::imagine` carries: the frames the caller gives (read from a file by the caller), the kit made once for the game
//! (`cs_tactics::imagine::Kit`), the names of the game, the budget of the imagining in matcher steps, the SHARE of the decision's clock the door may take (a fraction of the wake's seconds), and how each need is asked (as `NeedDoor`). `read_imagined(st, g, s, history, judge, door, seconds, wake_seconds)`
//! makes the needs by `cs_tactics::imagine::Session` at the position the wake decides (never before: it needs the position and the side to move), ONE FRAME AT A TIME in the order given: a frame is supposed and its needs are read through `ask_need` (part C of 79.65, the first moves of the ways of one unit as an order) before the next frame is
//! supposed, until the share is spent (so the clock goes to the frames given first; the needs and frames left are counted, not read: a cut is a gap), and names the first move of a frame that HOLDS NOW first among its frame's names. It returns the names, in the order of the frames given, and the log of each need and of the imagining. Called by `wake::decide_seen`. An order of moves and never a value (rule 7); with none given nothing here runs and a decision is
//! what it was. The need is not tested by `Need::holding` here: the imagining makes it from the position it is asked at, and the test of 79.65 builds a graph the wake need not build again.
//! PLAN 79.65 PART F, THE WAKE'S DOOR FOR NEEDS (the first door, needs from the caller).
//! INTERFACE (written before the body).
//!   `NeedDoor { needs, k, nodes, depth }`   what `WakeInputs::needs` carries: the needs the caller gives (from a fixture written by hand, or from a reading in hindsight in sleep: never from the wake itself, the imagining is not built), `k` (the own moves arrival may use), `nodes` (the fuse of the
//!                                           sound reading's question, a named cap and a cut is a gap) and `depth` (its plies). None in `WakeInputs` is the default: the door is OFF and a decision is what it was.
//!   `read(st, g, s, history, judge, door) -> (Vec<String>, Vec<NeedLog>)`   for each need whose side is the side to move at `s` and which is well formed there (part A's test of the need at the position, `Need::holding`): the need is asked as a goal of the sound reading (part C, `needask::ask_need`), and the first moves of its ways of arrival (part B), the
//!                                           joint ways first, are returned in the order of the needs; each need is logged with its answer (by force, if left alone, cannot arrive, gap) and its cause. A need of the other side, or one that is not well formed, is logged as skipped and names nothing.
//!   Called by: `wake::decide_seen`, which reads the names FIRST through the order the search already takes (`Search::named`: read first and in full, never reduced). They are an ORDER and never a value: nothing here adds to a judge's sum (rule 7); the search's value at its finished depth is what it would be with the names left out (the test says so).
use crate::log::{ImagineLog, NeedLog};
use cs_tactics::imagine::{FrameGiven, Imagining, Kit, Session};
use cs_rep::names::Names;
use cs_rep::history::Seen;
use cs_tactics::ledger::Judge;
use cs_tactics::need::{row_words, Need};
use cs_tactics::needask::{ask_need, NeedAsk};
use cs_tactics::arrival::{arrive_rows, Roll};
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

/// PLAN 79.66 E: the frames the caller gave and how the door reads what the imagining makes of them (see the header). The kit and the names are made once for the game and shared.
#[derive(Debug, Clone)]
pub struct ImagineDoor { pub frames: Arc<Vec<FrameGiven>>, pub kit: Arc<Kit>, pub names: Arc<Names>, pub steps: u64, pub share: f64, pub k: u32, pub nodes: u64, pub depth: i32,
    /// PLAN 79.66 addendum: true (the default of the binding): a way names its first move only if it STANDS where it ends (left-out rows hold, the absent part is true, the landing is priced nought), a need none of whose ways does is skipped before the reading, and a need answered cannot_arrive names nothing. false: the first version (the first moves of every one-unit way).
    pub strict: bool }

/// THE NAMES a need gives the search (the builder's choice, see `read_imagined`): the first moves of the ways in which one unit makes every move, in the order of the ways.
pub fn names_of(a: &cs_tactics::needask::NeedAnswer) -> Vec<String> {
    let mut own: Vec<String> = vec![];
    for w in a.joint.ways().iter().filter(|w| w.one_unit) { if let Some(mv) = w.moves.first() { if !own.contains(mv) { own.push(mv.clone()); } } }
    own
}

/// The names to read first, the log of each need, and the log of the imagining (see the header). `wake_seconds` is the clock of the decision, of which the door takes at most `door.share`.
pub fn read_imagined<G: Game + Placed, J: Judge>(st: &Static, g: &G, s: &G::State, history: &Arc<Seen>, judge: &J, door: &ImagineDoor, wake_seconds: f64) -> (Vec<String>, Vec<NeedLog>, ImagineLog) {
    let t0 = std::time::Instant::now();
    let deadline = t0 + std::time::Duration::from_secs_f64((wake_seconds * door.share).max(0.0));
    let mut log = ImagineLog { frames: door.frames.len(), ..ImagineLog::default() };
    let mut logs: Vec<NeedLog> = vec![];
    let mut names: Vec<String> = vec![];
    let Some(side) = g.mover(s) else { return (names, logs, log) };
    let ctx = Imagining { game: g, board: st, names: &door.names, state: s, side, frames: &[], kit: &door.kit, budget: door.steps, deadline: Some(deadline) };
    let Some(mut sess) = Session::new(&ctx) else { return (names, logs, log) };
    let binding_words = |b: &cs_rep::matcher::Binding| b.iter().filter(|(_, v)| door.names.place(v.text()).is_ok()).map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
    // THE FRAMES IN THE ORDER GIVEN, each supposed and then read before the next is supposed: the clock is spent in that order, so a frame given early is served first
    let (mut seen_made, mut seen_holds) = (0usize, 0usize);
    for (fi, f) in door.frames.iter().enumerate() {
        if sess.spent() { sess.out.cut = true; sess.out.unread = door.frames[fi..].iter().map(|x| x.id.clone()).collect(); break; }
        sess.frame(f);
        // a frame that holds now names its first move
        let holds: Vec<_> = sess.out.holds[seen_holds..].to_vec();
        seen_holds = sess.out.holds.len();
        for h in &holds {
            let mut nl = NeedLog { id: format!("{}#holds", f.id), side: g.roles()[side].clone(), verdict: "holds_now".into(), frame: f.id.clone(), standing: f.standing.to_json().to_string(), binding: binding_words(&h.binding), ..NeedLog::default() };
            if let Some(m) = &h.first { nl.named = vec![m.clone()]; if !names.contains(m) { names.push(m.clone()); } } else { nl.cause = "the frame's first move is not a legal move here".into(); }
            logs.push(nl);
        }
        let made: Vec<_> = sess.out.made[seen_made..].to_vec();
        seen_made = sess.out.made.len();
        for m in &made {
            let mut nl = NeedLog { id: m.need.id.clone(), side: m.need.side.clone(), unmet: m.need.unmet.iter().map(row_words).collect(), frame: f.id.clone(), standing: f.standing.to_json().to_string(), binding: binding_words(&m.binding), ..NeedLog::default() };
            if std::time::Instant::now() >= deadline { nl.verdict = "unasked".into(); nl.cause = "the share of the clock was spent".into(); log.unasked_clock += 1; logs.push(nl); continue; }
            // THE STRICT RULE: the ways of one unit that stand where they end; with none the need is skipped before the sound reading is asked, and said why
            let mut standing: Vec<String> = vec![];
            if door.strict {
                let ar = arrive_rows(g, st, s, side, &m.need.unmet, door.k, judge, Roll::any());
                let own: Vec<&cs_tactics::arrival::Way> = ar.ways().iter().filter(|w| w.one_unit && !w.moves.is_empty()).collect();
                let mut first_fail: Option<&str> = None;
                for w in &own {
                    match m.way_check(g, st, s, side, &door.kit, w) {
                        Ok(()) => { if let Some(mv) = w.moves.first() { if !standing.contains(mv) { standing.push(mv.clone()); } } }
                        Err(e) => { if first_fail.is_none() { first_fail = Some(e.word()); } }
                    }
                }
                if standing.is_empty() {
                    let why = match first_fail { None => { log.no_way += 1; "no way of one unit" } Some("left_out") => { log.fail_left_out += 1; "a row left out of the need does not hold where the first way ends" } Some("absent") => { log.fail_absent += 1; "the form's absent part is false where the first way ends" } _ => { log.fail_price += 1; "the landing of the first way has a price" } };
                    nl.verdict = "skipped".into();
                    nl.cause = format!("no way stands where it ends: {why}; the reading was not asked");
                    log.skipped += 1;
                    logs.push(nl);
                    continue;
                }
                log.passing += 1;
            }
            let a = ask_need(&NeedAsk { game: g, board: st, state: s, need: &m.need, side, k: door.k, nodes: door.nodes, depth: door.depth, judge, history: history.clone(), ordered: true });
            nl.verdict = a.verdict.word().into();
            nl.cause = a.cause.clone();
            nl.nodes = a.nodes;
            // THE BUILDER'S CHOICE (not in the plan): the names are the first moves of the ways in which ONE unit makes every move (the unit that fills the open place); a way that begins with a move of another unit (a quiet move that changes nothing the rows read, found because the other side passes) names nothing
            let own = if !door.strict { names_of(&a) } else if matches!(a.verdict, cs_tactics::needask::Verdict::CannotArrive { .. }) { log.cannot_unnamed += 1; vec![] } else { standing };
            nl.named = own.clone();
            log.asked += 1;
            log.nodes += a.nodes;
            for mv in &own { if !names.contains(mv) { names.push(mv.clone()); } }
            logs.push(nl);
        }
    }
    let im = &sess.out;
    log.made = im.made.len();
    log.holds_now = im.holds.len();
    (log.unbound, log.elsewhere, log.absent_false, log.steps, log.cut, log.unread) = (im.unbound, im.elsewhere, im.absent_false, im.steps, im.cut, im.unread.len());
    log.seconds = t0.elapsed().as_secs_f64();
    (names, logs, log)
}
