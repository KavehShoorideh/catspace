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

// ------------------------------------------------------------------------------------------------------------------------------ the reading of a goal, kept in the memory (PLAN 79.74 B, C)
// THE READING OF A GOAL. Every goal, means and defect the tree reads is an ENTRY of the working memory, owned by this layer, reading as little as it can, and a goal met again is read once:
//   GOAL entry (kind "goal")     pattern: its row, its context (side, the unit not counted, the kept rows, the aim, the stake), our own units' rows and the places a line to the target runs over; its content: the entries of its means.
//   MEANS entry (kind "means")   pattern: the unit, its step's row, the places on the step's line, the stop; content: the means and the entries of its defects.
//   DEFECT entry (kind "defect") pattern: the rows of the places that make it so (who stands there, who bears on them); depends on its means; content: the defect.
//   VERDICT entry (kind "verdict") written after a tree is read (`write_verdict`): depends on the goal, its means, their defects and the verdicts of the goals that remove them; content: the cost (or no, or cut).
// A move marks the entries that read what it changed (the memory's `touch`, through `step`); `read_goal` reads again ONLY a marked one: a marked list of means gives `means_lazy` again, a marked means or defect gives that means' `defects` again. The count of what was read and what was held is in `ReadStats`.
// The two-step means (`Far`) are made by the tree directly each time (not kept: debt).
use crate::ledger::Judge;
use crate::subgoal::{defects, means_lazy, Defect, DefectKind, Goal, How, Means, Stake};
use cs_game::graph_facts::{BEAR, MAY_MOVE};
use cs_game::placed::Place;
use cs_game::Role;
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, LitJson};
use cs_rep::serde_json::{json, Value};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadStats {
    /// goals asked of the memory
    pub asked: u64,
    /// goals whose entry was new (read for the first time)
    pub fresh: u64,
    /// goals whose list of means was held and not marked
    pub held: u64,
    /// lists of means read (`means_lazy` calls), the first time or again
    pub lists: u64,
    /// means whose defects were read (`defects` calls), the first time or again
    pub means_read: u64,
    /// means whose entries were held and unmarked
    pub means_held: u64,
    /// marked entries read again (a list, a means, a defect)
    pub reread: u64,
    /// goals that asked for themselves (a cycle among the entries)
    pub circular: u64,
}

/// What `read_goal` returns for one means: its entry, the means, and the defects each with its entry.
#[derive(Debug, Clone)]
pub struct ReadMeans { pub id: EntryId, pub means: Means, pub defects: Vec<(EntryId, Defect)> }

fn goal_json(g: &Goal) -> Value { json!({"side": g.side, "row": g.row.to_json(), "except": g.except, "keep": g.keep.iter().map(|l| l.to_json()).collect::<Vec<_>>(), "then": g.then.iter().map(|l| l.to_json()).collect::<Vec<_>>(), "stake": match g.stake { Stake::Royal => json!("royal"), Stake::Worth(w) => json!(w) }}) }

fn goal_from(v: &Value) -> Result<Goal, String> {
    let lits = |k: &str| -> Result<Vec<Lit>, String> { v.get(k).and_then(|x| x.as_array()).ok_or_else(|| "a goal has lists".to_string())?.iter().map(Lit::from_json).collect() };
    Ok(Goal { side: v.get("side").and_then(|x| x.as_u64()).ok_or("a goal has a side")? as Role, row: Lit::from_json(v.get("row").ok_or("a goal has a row")?)?, except: v.get("except").and_then(|x| x.as_u64()).map(|p| p as Place), keep: lits("keep")?, then: lits("then")?,
        stake: match v.get("stake") { Some(Value::String(_)) => Stake::Royal, Some(x) => Stake::Worth(x.as_i64().ok_or("a stake is a number")?), None => Stake::UNIT } })
}

fn means_json(m: &Means, defects: &[EntryId]) -> Value {
    let how = match m.how { How::Step => json!({"k": "step"}), How::Far { via } => json!({"k": "far", "via": via}), How::Stay { shut_by } => json!({"k": "stay", "by": shut_by}) };
    json!({"kind": m.kind, "from": m.from, "stop": m.stop, "how": how, "defects": defects})
}

fn means_from(v: &Value) -> Result<(Means, Vec<EntryId>), String> {
    let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).ok_or_else(|| format!("a means has {k}"));
    let h = v.get("how").ok_or("a means has how")?;
    let how = match h.get("k").and_then(|x| x.as_str()) { Some("step") => How::Step, Some("far") => How::Far { via: h.get("via").and_then(|x| x.as_u64()).ok_or("far has via")? as Place }, Some("stay") => How::Stay { shut_by: h.get("by").and_then(|x| x.as_u64()).ok_or("stay has by")? as Place }, _ => return Err("a how".into()) };
    let ids = v.get("defects").and_then(|x| x.as_array()).ok_or("a means has defects")?.iter().map(|x| x.as_u64().ok_or("an id")).collect::<Result<Vec<_>, _>>()?;
    Ok((Means { kind: n("kind")? as u8, from: n("from")? as Place, stop: n("stop")? as Place, how }, ids))
}

fn defect_json(d: &Defect) -> Value { json!({"kind": d.kind.word(), "at": d.at, "held": d.held, "price": d.price, "alts": d.alts.iter().map(goal_json).collect::<Vec<_>>()}) }

fn defect_from(v: &Value) -> Result<Defect, String> {
    let kind = DefectKind::from_word(v.get("kind").and_then(|x| x.as_str()).ok_or("a defect has a kind")?).ok_or("a defect kind")?;
    let at = v.get("at").and_then(|x| x.as_array()).ok_or("at")?.iter().map(|x| x.as_u64().map(|p| p as Place).ok_or("a place")).collect::<Result<Vec<_>, _>>()?;
    let held = v.get("held").and_then(|x| x.as_array()).ok_or("held")?.iter().map(|x| { let a = x.as_array().ok_or("a unit")?; Ok((a[0].as_u64().ok_or("o")? as Role, a[1].as_u64().ok_or("k")? as u8, a[2].as_u64().ok_or("p")? as Place)) }).collect::<Result<Vec<_>, &str>>()?;
    let alts = v.get("alts").and_then(|x| x.as_array()).ok_or("alts")?.iter().map(goal_from).collect::<Result<Vec<_>, _>>()?;
    Ok(Defect { kind, at, held, price: v.get("price").and_then(|x| x.as_i64()).ok_or("price")?, alts })
}

fn term_of(e: &Entry) -> Result<Value, String> { match &e.statement.says { Says::Lower { term, .. } => cs_rep::serde_json::from_str(term).map_err(|x| x.to_string()), _ => Err("an entry of this layer says a term".into()) } }

fn text_entry(id: String, pattern: Vec<Lit>, kind: &str, term: &Value, depends: &[EntryId]) -> Entry {
    let st = Statement { id, pattern, says: Says::Lower { term: term.to_string(), within: 0 }, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    Entry::new(st, OWNER, kind).depending_on(depends)
}

struct Words { roles: Vec<String>, places: Vec<String> }

fn place_lits(w: &Words, p: Place) -> [Lit; 2] { [Lit::pos(UNIT, &["?o", "?k", w.places[p as usize].as_str()]), Lit::pos(BEAR, &["?o", "?k", "?p", w.places[p as usize].as_str()])] }

/// The places a line to the target runs over: the units standing there can shut a bearer's line to it.
fn block_set(board: &Static, nplaces: usize, target: Place) -> Vec<Place> {
    let mut v: Vec<Place> = vec![target];
    for a in 0..nplaces as Place { if a == target { continue; } for l in board.board().common_lines(a, target) { for q in board.board().strictly_between(l, a, target) { if !v.contains(&q) { v.push(q); } } } }
    v
}

fn target_place<G: Game + Placed>(g: &G, row: &Lit) -> Option<Place> { match row.args.last() { Some(Arg::Const(c)) => g.place_names().iter().position(|p| p == c).map(|p| p as Place), _ => None } }

fn ctx_text(goal: &Goal) -> String { format!("goal|{}|{:?}|{:?}|{:?}|{:?}|{}", goal.side, goal.except, goal.keep, goal.then, goal.row, goal.stake.words()) }

fn pos_row(l: &Lit) -> Lit { Lit { neg: false, ..l.clone() } }

/// The goal's own entry (no reading): its id, and whether it was new.
pub fn goal_id<G: Game + Placed>(mem: &mut WorkingMemory, g: &G, board: &Static, goal: &Goal) -> Result<(EntryId, bool), String> {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let ctx = ctx_text(goal);
    let mut pattern = vec![pos_row(&goal.row), Lit::pos("with", &[ctx.as_str()]), Lit::pos(UNIT, &[w.roles[goal.side].as_str(), "?k", "?p"]), Lit::pos(BEAR, &[w.roles[goal.side].as_str(), "?k", "?p", "?q"]), Lit::pos(MAY_MOVE, &[w.roles[goal.side].as_str(), "?k", "?p", "?q"])];
    if let Some(t) = target_place(g, &goal.row) { for x in block_set(board, w.places.len(), t) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[x as usize].as_str()])); } }
    let before = mem.len();
    let id = mem.put(text_entry(ctx, pattern, "goal", &json!({"means": null}), &[])).map_err(|e| format!("goal: {e}"))?;
    Ok((id, mem.len() > before))
}

fn means_entry<G: Game + Placed>(g: &G, board: &Static, goal: &Goal, m: &Means, defects_ids: &[EntryId], depends: &[EntryId]) -> Entry {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let kinds = g.kind_names();
    let ctx = format!("{}|{:?}", ctx_text(goal), m);
    let (from, stop) = (w.places[m.from as usize].as_str(), w.places[m.stop as usize].as_str());
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()]), Lit::pos(UNIT, &[w.roles[goal.side].as_str(), kinds[m.kind as usize].as_str(), from]), Lit::pos(MAY_MOVE, &[w.roles[goal.side].as_str(), kinds[m.kind as usize].as_str(), from, stop]), Lit::pos(UNIT, &["?o", "?k", stop])];
    for l in board.board().common_lines(m.from, m.stop) { for q in board.board().strictly_between(l, m.from, m.stop) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[q as usize].as_str()])); } }
    match m.how { How::Far { via } => pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[via as usize].as_str()])), How::Stay { shut_by } => pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[shut_by as usize].as_str()])), How::Step => {} }
    text_entry(ctx, pattern, "means", &means_json(m, defects_ids), depends)
}

fn defect_entry<G: Game + Placed>(g: &G, board: &Static, goal: &Goal, m: &Means, d: &Defect, depends: &[EntryId]) -> Entry {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let ctx = format!("{}|{:?}|{:?}", ctx_text(goal), m, d);
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()])];
    for &p in d.at.iter().chain([m.stop].iter()) { pattern.extend(place_lits(&w, p)); }
    pattern.extend(goal.keep.iter().chain(goal.then.iter()).map(pos_row));
    if matches!(d.kind, DefectKind::LetsFall | DefectKind::NotMended) { if let Some(t) = target_place(g, &goal.row) { for x in block_set(board, w.places.len(), t) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[x as usize].as_str()])); } } }
    text_entry(ctx, pattern, "defect", &defect_json(d), depends)
}

/// The defects of one means read (the game's `defects`) and written as entries under the means' entry; the means' entry says them.
#[allow(clippy::too_many_arguments)]
fn write_defects<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, s: &G::State, goal: &Goal, mid: EntryId, m: &Means, judge: &J, st: &mut ReadStats) -> Result<Vec<(EntryId, Defect)>, String> {
    st.means_read += 1;
    let ds = defects(g, s, goal, m, judge);
    let mut out = vec![];
    for d in ds { let id = mem.put(defect_entry(g, board, goal, m, &d, &[mid]))?; mem.clear(id)?; out.push((id, d)); }
    let ids: Vec<EntryId> = out.iter().map(|x| x.0).collect();
    mem.replace(mid, means_entry(g, board, goal, m, &ids, &[]))?;
    for id in &ids { mem.clear(*id)?; }
    Ok(out)
}

/// READ A GOAL THROUGH THE MEMORY (see the section head). `left` as `means_lazy`'s. Returns the goal's entry and its means in order, each with its defects.
#[allow(clippy::too_many_arguments)]
pub fn read_goal<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, st: &mut ReadStats, g: &G, board: &Static, s: &G::State, goal: &Goal, left: u32, judge: &J) -> Result<(EntryId, Vec<ReadMeans>), String> {
    st.asked += 1;
    let (eg, fresh) = goal_id(mem, g, board, goal)?;
    // an entry that only asked for the goal (the tree's loop check) has no list of means yet: it is read now
    let unread = term_of(mem.get(eg).ok_or("the goal entry")?)?.get("means").is_none_or(|x| x.is_null());
    let relist = fresh || unread || mem.marked(eg);
    let mut ids: Vec<EntryId> = vec![];
    if relist {
        st.lists += 1;
        if unread || fresh { st.fresh += 1; } else { st.reread += 1; }
        for m in means_lazy(g, s, goal, left, false) {
            let before = mem.len();
            let id = mem.put(means_entry(g, board, goal, &m, &[], &[]))?;
            if mem.len() > before { write_defects(mem, g, board, s, goal, id, &m, judge, st)?; }
            if !ids.contains(&id) { ids.push(id); }
        }
        let e = mem.get(eg).cloned().ok_or("the goal entry")?;
        mem.replace(eg, text_entry(e.statement.id.clone(), e.statement.pattern.clone(), "goal", &json!({"means": ids}), &[]))?;
    } else {
        st.held += 1;
        let term = term_of(mem.get(eg).ok_or("the goal entry")?)?;
        ids = term.get("means").and_then(|x| x.as_array()).ok_or("means")?.iter().map(|x| x.as_u64().ok_or("an id")).collect::<Result<Vec<_>, _>>()?;
    }
    let mut out = vec![];
    for id in ids {
        let (m, dids) = means_from(&term_of(mem.get(id).ok_or("a means entry")?)?)?;
        let marked = mem.marked(id) || dids.iter().any(|d| mem.marked(*d));
        if marked {
            st.reread += (mem.marked(id) as u64) + dids.iter().filter(|d| mem.marked(**d)).count() as u64;
            let ds = write_defects(mem, g, board, s, goal, id, &m, judge, st)?;
            out.push(ReadMeans { id, means: m, defects: ds });
        } else {
            st.means_held += 1;
            let ds = dids.iter().map(|d| defect_from(&term_of(mem.get(*d).ok_or("a defect entry")?)?).map(|x| (*d, x))).collect::<Result<Vec<_>, _>>()?;
            out.push(ReadMeans { id, means: m, defects: ds });
        }
    }
    Ok((eg, out))
}

/// A verdict written as an entry: the goal's cost in own moves (-1 where it is no, -2 where it was cut), depending on the entries the verdict rests on.
pub fn write_verdict(mem: &mut WorkingMemory, goal: &Goal, cost: i64, depends: &[EntryId]) -> Result<EntryId, String> {
    let ctx = ctx_text(goal);
    let pattern = vec![pos_row(&goal.row), Lit::pos("with", &[ctx.as_str()])];
    let st = Statement { id: format!("verdict|{ctx}"), pattern, says: Says::Number(cost as f64), standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    let id = mem.put(Entry::new(st.clone(), OWNER, "verdict"))?;
    mem.replace(id, Entry::new(st, OWNER, "verdict").depending_on(depends))?;
    Ok(id)
}
