//! PLAN 79.75, EVERY NODE AN ENTRY OF THE WORKING MEMORY (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", table row "The memory of an analysis"; blocks "One tree and not a second planner; a working memory", "The working memory is kept true by events"; ledger rows 78, 80, 82).
//! Moved here from 79.74's `analysis.rs` (removed) and written to the plan's reading: an entry of owner "tactics" reads as little as it can; the memory is layer 1's `cs_rep::working`.
//!
//! INTERFACE.
//!   `change_of(game, board, before, after) -> Change`   what a move changed in layer 1's rows (`Change::between`): handed to the memory's `step`.
//!   `goal_id(mem, game, board, goal) -> (EntryId, bool)`   the goal's entry (put once, meetings counted; true when new). It reads the places the lines to its target run over and the units of its own side (to know which units there are); beyond that it DEPENDS ON its means (`settle`), so a move of one unit marks that unit's means and through them the goal.
//!   `read_goal(...) -> (EntryId, Vec<ReadMeans>)`   the goal's means in the memory, each with its defects, each an entry; a marked list or means or defect is read again, an unmarked one is held.
//!   `settle(mem, ...)`   after a reading: the entries' dependencies are written (goal on means, means on defects, defect on the goals that remove it) and the marks of what was read are cleared; the verdict and (PLAN 79.78) what became of the goal are part of its entry.
//!   `outcome_of(mem, id) -> Option<Outcome>`, `outcomes_of(mem, &ids)`   what became of a goal, read back from its entry (the walk gathers them; the driver writes the rows).
//!   `ReadStats`   what was asked of the memory, what it held and what was read again.
use super::reading::{defects, means_lazy, parse, Defect, DefectKind, How, Means, Part};
use super::{Became, Goal, Numbers, Outcome, Stake};
use crate::ledger::Judge;
use cs_base::logic::{lits_of, FactIndex, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::{FactReader, BEAR, MAY_MOVE};
use cs_game::keeper::GraphKeeper;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
use cs_rep::working::{formula_from_json, formula_to_json, Entry, EntryId, WorkingMemory};

/// The owner of every entry this layer writes.
pub const OWNER: &str = "tactics";

/// What a move changed in the rows of the position.
pub fn change_of<G: Game + Placed>(g: &G, board: &Static, before: &G::State, after: &G::State) -> Change {
    let reader = FactReader::new(board.board(), None);
    let (a, b) = (GraphKeeper::new(board, g, before), GraphKeeper::new(board, g, after));
    Change::between(&reader.facts(a.live()), &reader.facts(b.live()))
}

/// Layer 1's rows at a position, as far as the formula's literals read them (the ONE reading of whether a row holds on a board, real or supposed).
pub fn index_of<G: Game + Placed>(game: &G, board: &Static, state: &G::State, f: &Formula) -> FactIndex {
    let keeper = GraphKeeper::new(board, game, state);
    let rows = FactReader::new(board.board(), Some(&lits_of(f))).rows(keeper.live());
    FactIndex::new(&rows)
}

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

pub fn goal_json(g: &Goal) -> Value { json!({"side": g.side, "says": formula_to_json(&g.says), "stake": match g.stake { Stake::Royal => json!("royal"), Stake::Worth(w) => json!(w) }}) }

fn goal_from(v: &Value) -> Result<Goal, String> {
    Ok(Goal { side: v.get("side").and_then(|x| x.as_u64()).ok_or("a goal has a side")? as Role, says: formula_from_json(v.get("says").ok_or("a goal says")?)?,
        stake: match v.get("stake") { Some(Value::String(_)) => Stake::Royal, Some(x) => Stake::Worth(x.as_i64().ok_or("a stake is a number")?), None => Stake::UNIT } })
}

/// Whether the rules let the means' step be made now (the game's own answer: layer 1 has no row for it yet, so it is asked again of a held means; see the head).
fn step_legal<G: Game + Placed>(g: &G, s: &G::State, side: Role, m: &Means) -> bool {
    let Some(b) = (if g.mover(s) == Some(side) { Some(s.clone()) } else { g.pass(s) }) else { return false };
    match m.how { How::Step => g.find_step(&b, m.from, m.stop).is_some(), How::Far { .. } | How::Stay { .. } => true }
}

fn means_json(m: &Means, defects: &[EntryId], legal: bool) -> Value {
    let how = match m.how { How::Step => json!({"k": "step"}), How::Far { via } => json!({"k": "far", "via": via}), How::Stay { shut_by } => json!({"k": "stay", "by": shut_by}) };
    json!({"kind": m.kind, "from": m.from, "stop": m.stop, "how": how, "defects": defects, "legal": legal})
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

/// The places a goal's literal rows are about (their last argument, where it is a place).
fn targets_of<G: Game + Placed>(g: &G, says: &Formula) -> Vec<Place> {
    let places = g.place_names();
    let mut v: Vec<Place> = vec![];
    for l in lits_of(says) { if l.is_differ() { continue; } if let Some(Arg::Const(c)) = l.args.last() { if let Some(p) = places.iter().position(|x| x == c) { if !v.contains(&(p as Place)) { v.push(p as Place); } } } }
    v
}

/// The text a goal is known by: its side, stake and formula.
pub fn goal_text(goal: &Goal) -> String { format!("goal|{}|{}|{:?}", goal.side, goal.stake.words(), goal.says) }

/// The goal's own entry (no reading): its id, and whether it was new. A goal reads the units of its own side (which units there are) and the places a line to its target runs over; it reads no row of its own.
pub fn goal_id<G: Game + Placed>(mem: &mut WorkingMemory, g: &G, board: &Static, goal: &Goal) -> Result<(EntryId, bool), String> {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let ctx = goal_text(goal);
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()]), Lit::pos(UNIT, &[w.roles[goal.side].as_str(), "?k", "?p"])];
    for t in targets_of(g, &goal.says) { for x in block_set(board, w.places.len(), t) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[x as usize].as_str()])); } }
    pattern.sort_by_key(|l| format!("{l:?}"));
    pattern.dedup();
    let before = mem.len();
    let id = mem.put(text_entry(ctx, pattern, "goal", &json!({"means": null}), &[])).map_err(|e| format!("goal: {e}"))?;
    Ok((id, mem.len() > before))
}

fn means_entry<G: Game + Placed>(g: &G, board: &Static, s: &G::State, goal: &Goal, m: &Means, keeps: &[Lit], defects_ids: &[EntryId]) -> Entry {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let kinds = g.kind_names();
    let ctx = format!("{}|{:?}", goal_text(goal), m);
    let (from, stop) = (w.places[m.from as usize].as_str(), w.places[m.stop as usize].as_str());
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()]), Lit::pos(UNIT, &[w.roles[goal.side].as_str(), kinds[m.kind as usize].as_str(), from]), Lit::pos(MAY_MOVE, &[w.roles[goal.side].as_str(), kinds[m.kind as usize].as_str(), from, stop]), Lit::pos(UNIT, &["?o", "?k", stop]), Lit::pos(BEAR, &["?o", "?k", "?p", stop])];
    // the rows that must go on holding are read by the means too: a unit that leaves lets one fall
    pattern.extend(keeps.iter().map(|l| Lit { neg: false, ..l.clone() }));
    // the exchange at the stop reads who stands on the lines to it
    for x in block_set(board, w.places.len(), m.stop) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[x as usize].as_str()])); }
    for l in board.board().common_lines(m.from, m.stop) { for q in board.board().strictly_between(l, m.from, m.stop) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[q as usize].as_str()])); } }
    match m.how { How::Far { via } => pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[via as usize].as_str()])), How::Stay { shut_by } => pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[shut_by as usize].as_str()])), How::Step => {} }
    text_entry(ctx, pattern, "means", &means_json(m, defects_ids, step_legal(g, s, goal.side, m)), &[])
}

fn defect_entry<G: Game + Placed>(g: &G, board: &Static, goal: &Goal, m: &Means, d: &Defect, keeps: &[Lit], depends: &[EntryId]) -> Entry {
    let w = Words { roles: g.roles(), places: g.place_names() };
    let ctx = format!("{}|{:?}|{:?}", goal_text(goal), m, d);
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()])];
    for &p in d.at.iter().chain([m.stop].iter()) { pattern.extend(place_lits(&w, p)); }
    pattern.extend(keeps.iter().map(|l| Lit { neg: false, ..l.clone() }));
    if matches!(d.kind, DefectKind::LetsFall | DefectKind::NotMended) { for t in targets_of(g, &goal.says) { for x in block_set(board, w.places.len(), t) { pattern.push(Lit::pos(UNIT, &["?o", "?k", w.places[x as usize].as_str()])); } } }
    text_entry(ctx, pattern, "defect", &defect_json(d), depends)
}

/// The defects of one means read (the game's `defects`) and written as entries; the means' entry says them.
#[allow(clippy::too_many_arguments)]
fn write_defects<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], mid: EntryId, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex, st: &mut ReadStats) -> Result<Vec<(EntryId, Defect)>, String> {
    st.means_read += 1;
    let ds = defects(g, s, idx, goal.side, part, keeps, goal.stake, m, judge, index_after);
    let mut out = vec![];
    for d in ds { let id = mem.put(defect_entry(g, board, goal, m, &d, keeps, &[]))?; mem.clear(id)?; out.push((id, d)); }
    let ids: Vec<EntryId> = out.iter().map(|x| x.0).collect();
    mem.replace(mid, means_entry(g, board, s, goal, m, keeps, &ids))?;
    for id in &ids { mem.clear(*id)?; }
    Ok(out)
}

/// READ A LITERAL GOAL THROUGH THE MEMORY (see the header): `part` is its one lack, `keeps` the rows that must go on holding. Returns the goal's entry and its means in order, each with its defects.
#[allow(clippy::too_many_arguments)]
pub fn read_goal<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, st: &mut ReadStats, g: &G, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], left: u32, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex) -> Result<(EntryId, Vec<ReadMeans>), String> {
    st.asked += 1;
    let (eg, fresh) = goal_id(mem, g, board, goal)?;
    let unread = term_of(mem.get(eg).ok_or("the goal entry")?)?.get("means").is_none_or(|x| x.is_null());
    let relist = fresh || unread || mem.marked(eg);
    let mut ids: Vec<EntryId> = vec![];
    if relist {
        st.lists += 1;
        if unread || fresh { st.fresh += 1; } else { st.reread += 1; }
        for m in means_lazy(g, s, goal.side, part, left, false) {
            let before = mem.len();
            let id = mem.put(means_entry(g, board, s, goal, &m, keeps, &[]))?;
            if mem.len() > before { write_defects(mem, g, board, s, idx, goal, part, keeps, id, &m, judge, index_after, st)?; }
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
        // a held means whose step the rules no longer (or now) let be made is read again like a marked one
        let legal_then = term_of(mem.get(id).ok_or("a means entry")?)?.get("legal").and_then(|x| x.as_bool()).unwrap_or(true);
        let stale = legal_then != step_legal(g, s, goal.side, &m);
        let marked = stale || mem.marked(id) || dids.iter().any(|d| mem.marked(*d));
        if marked {
            st.reread += (mem.marked(id) as u64) + dids.iter().filter(|d| mem.marked(**d)).count() as u64;
            let ds = write_defects(mem, g, board, s, idx, goal, part, keeps, id, &m, judge, index_after, st)?;
            out.push(ReadMeans { id, means: m, defects: ds });
        } else {
            st.means_held += 1;
            let ds = dids.iter().map(|d| defect_from(&term_of(mem.get(*d).ok_or("a defect entry")?)?).map(|x| (*d, x))).collect::<Result<Vec<_>, _>>()?;
            out.push(ReadMeans { id, means: m, defects: ds });
        }
    }
    Ok((eg, out))
}

/// What `settle` is told of one goal of the arena.
pub struct Settle { pub goal: Option<EntryId>, pub means: Vec<(Option<EntryId>, Vec<(Option<EntryId>, Vec<Option<EntryId>>)>)>, pub parts: Vec<Option<EntryId>>, /** the verdict as a number: the cost in own moves, -1 no, -2 cut */ pub verdict: i64, /** PLAN 79.78: what became of the goal, with its kind and numbers (`Outcome`) */ pub outcome: Outcome }

/// After a reading: the dependencies are written (a goal on its means and on its parts, a means on its defects, a defect on the goals that remove it) and what was read is cleared. The verdict is part of the goal's entry.
pub fn settle<G: Game + Placed>(mem: &mut WorkingMemory, g: &G, board: &Static, goals: &[(Goal, Settle)]) {
    let mut touched: Vec<EntryId> = vec![];
    for (goal, s) in goals.iter().rev() {
        let Some(eg) = s.goal else { continue };
        for (me, ds) in &s.means {
            for (de, alts) in ds {
                let (Some(de), alts) = (de, alts.iter().flatten().copied().collect::<Vec<_>>()) else { continue };
                if let Some(mut e) = mem.get(*de).cloned() { e.depends_on = alts; let _ = mem.replace(*de, e.clone().depending_on(&e.depends_on.clone())); touched.push(*de); }
            }
            let Some(me) = me else { continue };
            if let Some(e) = mem.get(*me).cloned() { let deps: Vec<EntryId> = ds.iter().filter_map(|d| d.0).collect(); let _ = mem.replace(*me, e.depending_on(&deps)); touched.push(*me); }
        }
        if let Some(e) = mem.get(eg).cloned() {
            let mut deps: Vec<EntryId> = s.means.iter().filter_map(|m| m.0).collect();
            deps.extend(s.parts.iter().flatten().copied());
            let term = json!({"means": term_of(&e).ok().and_then(|t| t.get("means").cloned()).unwrap_or(Value::Null), "verdict": s.verdict, "goal": goal_json(goal), "outcome": outcome_json(&s.outcome)});
            let _ = mem.replace(eg, text_entry(e.statement.id.clone(), e.statement.pattern.clone(), "goal", &term, &deps));
            touched.push(eg);
        }
    }
    let _ = (g, board);
    for id in touched { let _ = mem.clear(id); }
}

/// A goal as an entry for a print or a measure that wants one without reading it (an 'and' goal and the makers' goals): its rows the formula reads, owner `OWNER`.
pub fn goal_entry(mem: &mut WorkingMemory, formula: &Formula, kind: &str, depends: &[EntryId]) -> Result<EntryId, String> {
    let mut pattern: Vec<Lit> = lits_of(formula).into_iter().filter(|l| !l.is_differ()).map(|l| Lit { neg: false, ..l }).collect();
    pattern.sort_by_key(|l| format!("{l:?}"));
    pattern.dedup();
    let text: Vec<String> = pattern.iter().map(|l| format!("{l:?}")).collect();
    let st = Statement { id: format!("{kind}:{}", text.join("&")), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    mem.put(Entry::new(st, OWNER, kind).depending_on(depends))
}

/// The parts of a goal (a convenience for the arena: the parse and nothing more).
pub fn parts_of<G: Game + Placed>(g: &G, goal: &Goal) -> Vec<Part> { parse(g, &goal.says).parts }

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.78: what became of a goal

fn stake_json(s: Stake) -> Value { match s { Stake::Royal => json!("royal"), Stake::Worth(w) => json!(w) } }

/// An outcome as JSON (the row the driver writes): its kind, stake, numbers, the own moves made on the way, and what became of it.
pub fn outcome_json(o: &Outcome) -> Value {
    let became = match o.became { Became::Had { own_moves } => json!({"k": "had", "own_moves": own_moves}), Became::NotHad => json!({"k": "not_had"}), Became::Left => json!({"k": "left"}) };
    json!({"kind": o.kind, "stake": stake_json(o.stake), "numbers": {"unmet": o.numbers.unmet, "parts": o.numbers.parts, "own_needed": o.numbers.own_needed, "maker": o.numbers.maker}, "made": o.made, "became": became})
}

fn outcome_from(v: &Value) -> Option<Outcome> {
    let nums = v.get("numbers")?;
    let maker: Vec<(String, i64)> = nums.get("maker")?.as_array()?.iter().filter_map(|x| { let a = x.as_array()?; Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_i64()?)) }).collect();
    let numbers = Numbers { unmet: nums.get("unmet")?.as_u64()? as u32, parts: nums.get("parts")?.as_u64()? as u32, own_needed: nums.get("own_needed").and_then(|x| x.as_u64()).map(|x| x as u32), maker };
    let b = v.get("became")?;
    let became = match b.get("k")?.as_str()? { "had" => Became::Had { own_moves: b.get("own_moves")?.as_u64()? as u32 }, "not_had" => Became::NotHad, _ => Became::Left };
    let stake = match v.get("stake")? { Value::String(_) => Stake::Royal, x => Stake::Worth(x.as_i64()?) };
    Some(Outcome { kind: v.get("kind")?.as_str()?.to_string(), stake, numbers, made: v.get("made")?.as_u64()? as u32, became })
}

/// What became of the goal of this entry (None where the entry was not settled by a reading).
pub fn outcome_of(mem: &WorkingMemory, id: EntryId) -> Option<Outcome> { outcome_from(term_of(mem.get(id)?).ok()?.get("outcome")?) }

/// What became of each of the goals, in the order given (the entries a reading made: `Analysis::goals`); an entry with no outcome is left out.
pub fn outcomes_of(mem: &WorkingMemory, ids: &[EntryId]) -> Vec<Outcome> { ids.iter().filter_map(|&i| outcome_of(mem, i)).collect() }
