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
use super::asked::{Asked, Terms};
use super::reading::{defects_asked, fingerprint, means_asked, parse, Defect, DefectKind, How, Means, Part};
use super::{Became, Goal, Numbers, Outcome, Outlook, Stake};
use crate::ledger::Judge;
use cs_base::logic::{lits_of, FactIndex, Formula};
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::Fact;
use cs_rep::lemma::Lit;
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
use cs_rep::working::{formula_from_json, formula_to_json, Entry, EntryId, Read, WorkingMemory};

/// The owner of every entry this layer writes.
pub const OWNER: &str = "tactics";
/// PLAN 79.89 (SYSTEM_SPEC 11, ledger row 93): the owner of the entries about the OTHER side (its goals, their means and defects, what was read to set their chances): the same entry form, kept in a part of their own. Which side is the other is the memory's (`WorkingMemory::set_us`).
pub const OWNER_THEIRS: &str = "tactics.theirs";

/// The owner an entry about this goal is put under: ours, or the other side's part.
pub fn owner_for(mem: &WorkingMemory, goal: &Goal) -> &'static str { mem.owner_of_side(goal.side, OWNER, OWNER_THEIRS) }

/// What a move changed in the rows of the position.
pub fn change_of<G: Game + Placed>(g: &G, board: &Static, before: &G::State, after: &G::State) -> Change {
    Change::between_sorted(&facts_of(g, board, before), &facts_of(g, board, after))
}

/// PLAN 79.88: the rows of a position, sorted and distinct (what `change_of` reads at each end): a caller that asks the change of many moves from one position reads the position's rows once and gives them to `Change::between_sorted`.
pub fn facts_of<G: Game + Placed>(g: &G, board: &Static, state: &G::State) -> Vec<Fact> {
    let reader = FactReader::new(board.board(), None);
    let k = GraphKeeper::new(board, g, state);
    reader.facts(k.live())
}

/// Layer 1's rows at a position, as far as the formula's literals read them (the ONE reading of whether a row holds on a board, real or supposed).
pub fn index_of<G: Game + Placed>(game: &G, board: &Static, state: &G::State, f: &Formula) -> FactIndex {
    let keeper = GraphKeeper::new(board, game, state);
    let rows = FactReader::new(board.board(), Some(&lits_of(f))).rows(keeper.live());
    FactIndex::from_facts(rows)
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
    /// PLAN 79.79 step 4: goals asked of the memory at a position on a stretch, those whose list was read (again) and those held from the node above
    pub pos_asked: u64,
    pub pos_read: u64,
    pub pos_held: u64,
}

/// What `read_goal` returns for one means: its entry, the means, and the defects each with its entry.
#[derive(Debug, Clone)]
pub struct ReadMeans { pub id: EntryId, pub means: Means, pub defects: Vec<(EntryId, Defect)> }

pub fn goal_json(g: &Goal) -> Value { json!({"side": g.side, "says": formula_to_json(&g.says), "stake": stake_json(g.stake)}) }

fn goal_from(v: &Value) -> Result<Goal, String> {
    Ok(Goal { side: v.get("side").and_then(|x| x.as_u64()).ok_or("a goal has a side")? as Role, says: formula_from_json(v.get("says").ok_or("a goal says")?)?,
        stake: match v.get("stake") { Some(Value::String(_)) => Stake::Royal, Some(x) => Stake::Worth(x.as_i64().ok_or("a stake is a number")?), None => Stake::UNIT } })
}

/// What the rules say of the means' step now, as a code: bit 0 the step may be made, bit 1 the board the unit would stand on (when the step may not be made) is a position the game accepts. These are the game's own answers about a board that is not the one of the rows (layer 2 names no row for them), so they are asked again of a held means; see the head.
fn step_code<G: Game + Placed>(g: &G, s: &G::State, side: Role, m: &Means) -> u8 {
    let Some(b) = (if g.mover(s) == Some(side) { Some(s.clone()) } else { g.pass(s) }) else { return 0 };
    match m.how {
        How::Step => if g.find_step(&b, m.from, m.stop).is_some() { 3 } else if g.relocate(s, m.from, m.stop).and_then(|r| g.pass(&r)).is_some() { 2 } else { 0 },
        How::Far { .. } | How::Stay { .. } => 3,
    }
}

fn means_json(m: &Means, defects: &[EntryId], legal: u8, print: &str, read: bool) -> Value {
    let how = match m.how { How::Step => json!({"k": "step"}), How::Far { via } => json!({"k": "far", "via": via}), How::Stay { shut_by } => json!({"k": "stay", "by": shut_by}) };
    json!({"kind": m.kind, "from": m.from, "stop": m.stop, "how": how, "defects": defects, "legal": legal, "print": print, "read": read})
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

fn text_entry(owner: &str, id: String, pattern: Vec<Lit>, kind: &str, term: &Value, depends: &[EntryId]) -> Entry {
    let st = Statement { id, pattern, says: Says::Lower { term: term.to_string(), within: 0 }, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    Entry::new(st, owner, kind).depending_on(depends)
}

/// The text a goal is known by: its side, stake and formula.
pub fn goal_text(goal: &Goal) -> String { format!("goal|{}|{}|{:?}", goal.side, goal.stake.words(), goal.says) }

/// An entry of this layer: known by its name `ctx` (what it is), saying `term`, and reading what its reading recorded (`read`: the record of the memory's reader; none yet where it has not been read). No read set is written here: the pattern is the name's marker and the record, nothing else.
fn named_entry(owner: &str, ctx: String, kind: &str, term: &Value, read: Option<&Read>, depends: &[EntryId]) -> Entry {
    let mut pattern = vec![Lit::pos("with", &[ctx.as_str()])];
    if let Some(r) = read { pattern.extend(r.pattern.iter().cloned()); }
    text_entry(owner, ctx, pattern, kind, term, depends)
}

/// The goal's own entry (no reading): its id, and whether it was new. A goal reads NO row of its own: what it depends on are its means and parts, written by `settle`; the rows its list of means asked are recorded when the list is read (`read_goal`).
pub fn goal_id(mem: &mut WorkingMemory, goal: &Goal) -> Result<(EntryId, bool), String> {
    mem.put_named(named_entry(owner_for(mem, goal), goal_text(goal), "goal", &json!({"means": null}), None, &[])).map_err(|e| format!("goal: {e}"))
}

/// PLAN 79.89 (SYSTEM_SPEC 11, ledger row 93): A GOAL AS THE DECISION READ IT, kept in the memory under the owner of its side (`WorkingMemory::owner_of_side`: ours, or the part for the other side): its label, stake, what the reading said (`Outlook`), the own moves and the single moves, and the step of ours it was read after; it DEPENDS on the entries of the reading that set its chance, so a move that marks what that reading read marks it. Put once by its name and replaced where it changes; returns its id. The goals the arena reads are entries already (`goal_id`); this is for a goal that is read, kept and asked again by whoever decides and that no arena holds.
pub fn keep_held(mem: &mut WorkingMemory, side: Role, label: &str, stake: Stake, outlook: Outlook, own_moves: u32, moves: u32, step: Option<(Place, Place)>, depends: &[EntryId]) -> Result<EntryId, String> {
    let owner = mem.owner_of_side(side, OWNER, OWNER_THEIRS);
    let ctx = format!("held|{side}|{label}|{step:?}");
    let term = json!({"label": label, "stake": stake_json(stake), "chance": outlook.word(), "own_moves": own_moves, "moves": moves, "step": step.map(|s| json!([s.0, s.1]))});
    let (id, _) = mem.put_named(named_entry(owner, ctx.clone(), "held", &term, None, &[]))?;
    settle_entry(mem, id, named_entry(owner, ctx, "held", &term, None, depends))?;
    Ok(id)
}

/// Put an entry where it stands, or replace it where what it says or what it read changed; where nothing changed it is only cleared (the owner read it again and it stands).
fn settle_entry(mem: &mut WorkingMemory, id: EntryId, e: Entry) -> Result<(), String> {
    if mem.get(id) == Some(&e) { mem.clear(id)?; } else { mem.replace(id, e)?; }
    Ok(())
}

/// What a means is known by: the goal, the lack it serves (the part and the rows that must go on holding: the defects' removals carry them) and the means.
fn means_ctx(goal: &Goal, part: &Part, keeps: &[Lit], m: &Means) -> String { format!("{}|{:?}|{:?}|{:?}", goal_text(goal), part, keeps, m) }

/// What one means reads: the unit's own place, the stop and the places between (and the place a far means goes through, the place that shuts a means that stays): asked through a reader of the position, nothing else.
fn read_means(mem: &WorkingMemory, idx: &FactIndex, t: &Terms, board: &Static, side: Role, m: &Means) -> Read {
    let rd = mem.reader(idx);
    {
        let a = Asked::new(&rd, t, board);
        a.step(side, m.kind, m.from, m.stop);
        match m.how { How::Far { via } => { a.unit_at(via); a.line(m.from, via); a.line(via, m.stop); } How::Stay { shut_by } => { a.unit_at(shut_by); a.line(m.from, shut_by); } How::Step => {} }
    }
    rd.finish()
}

/// The defects of one means read THROUGH THE READER (the game's `defects`, every question recorded) and written as entries; the means' entry says them and carries what it read itself.
#[allow(clippy::too_many_arguments)]
fn write_defects<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, g: &G, t: &Terms, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], mid: EntryId, m: &Means, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex, st: &mut ReadStats) -> Result<Vec<(EntryId, Defect)>, String> {
    st.means_read += 1;
    let (ds, mread) = {
        let rd = mem.reader(idx);
        let ds = { let a = Asked::new(&rd, t, board); defects_asked(g, s, idx, goal.side, part, keeps, goal.stake, m, judge, index_after, &a) };
        // the means reads its own step and everything the reading of its defects asked: a defect that is not there now (nothing bears on the stop) comes into being by a row that only the whole reading names
        let mut all = read_means(mem, idx, t, board, goal.side, m);
        for l in rd.finish().pattern { if !all.pattern.contains(&l) { all.pattern.push(l); } }
        (ds, all)
    };
    let mctx = means_ctx(goal, part, keeps, m);
    let mut out = vec![];
    for (d, reads) in ds {
        let ctx = format!("{mctx}|{d:?}");
        let read = Read { pattern: reads, wides: vec![] };
        let (id, _) = mem.put_named(named_entry(owner_for(mem, goal), ctx.clone(), "defect", &defect_json(&d), None, &[]))?;
        let kept: Vec<EntryId> = mem.get(id).map(|e| e.depends_on.clone()).unwrap_or_default();
        settle_entry(mem, id, named_entry(owner_for(mem, goal), ctx, "defect", &defect_json(&d), Some(&read), &kept))?;
        mem.finish_read(id, &read);
        out.push((id, d));
    }
    let ids: Vec<EntryId> = out.iter().map(|x| x.0).collect();
    let kept: Vec<EntryId> = mem.get(mid).map(|e| e.depends_on.clone()).unwrap_or_default();
    settle_entry(mem, mid, named_entry(owner_for(mem, goal), mctx, "means", &means_json(m, &ids, step_code(g, s, goal.side, m), &fingerprint(g, s, goal.side, m, judge), true), Some(&mread), &kept))?;
    mem.finish_read(mid, &mread);
    for id in &ids { mem.clear(*id)?; }
    Ok(out)
}

/// THE LIST OF MEANS OF A GOAL, through the memory (shared by `read_goal` and the stretch's positions): the goal's entry holds the list read for one lack; it lists again only where a row its LIST read (the units of its side, what shuts a line to its target) changed, and the means that are new are put as entries (their defects not yet read). Returns the goal's entry and its means' ids.
#[allow(clippy::too_many_arguments)]
fn list_of<G: Game + Placed>(mem: &mut WorkingMemory, st: &mut ReadStats, g: &G, t: &Terms, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], left: u32, at_stretch: bool) -> Result<(EntryId, Vec<EntryId>), String> {
    if at_stretch { st.pos_asked += 1; } else { st.asked += 1; }
    let (eg, fresh) = goal_id(mem, goal)?;
    // the list is for the lack it was read for (a goal of several rows lacks a different one as rows come to hold)
    let lack_key = format!("{part:?}|{keeps:?}");
    let term0 = term_of(mem.get(eg).ok_or("the goal entry")?)?;
    let unread = term0.get("means").is_none_or(|x| x.is_null()) || term0.get("lack").and_then(|x| x.as_str()) != Some(lack_key.as_str());
    let relist = fresh || unread || mem.marked_directly(eg);
    let mut ids: Vec<EntryId> = vec![];
    if relist {
        if at_stretch { st.pos_read += 1; } else { st.lists += 1; if unread || fresh { st.fresh += 1; } else { st.reread += 1; } }
        let rd = mem.reader(idx);
        let listed = { let a = Asked::new(&rd, t, board); means_asked(g, s, goal.side, part, left, false, &a) };
        let read = rd.finish();
        for m in listed {
            let ctx = means_ctx(goal, part, keeps, &m);
            let (id, _) = mem.put_named(named_entry(owner_for(mem, goal), ctx, "means", &means_json(&m, &[], step_code(g, s, goal.side, &m), "", false), None, &[]))?;
            if !ids.contains(&id) { ids.push(id); }
        }
        let e = mem.get(eg).cloned().ok_or("the goal entry")?;
        let deps = e.depends_on.clone();
        settle_entry(mem, eg, named_entry(owner_for(mem, goal), e.statement.id.clone(), "goal", &json!({"means": ids, "lack": lack_key}), Some(&read), &deps))?;
        mem.finish_read(eg, &read);
    } else {
        if at_stretch { st.pos_held += 1; } else { st.held += 1; }
        let term = term_of(mem.get(eg).ok_or("the goal entry")?)?;
        ids = term.get("means").and_then(|x| x.as_array()).ok_or("means")?.iter().map(|x| x.as_u64().ok_or("an id")).collect::<Result<Vec<_>, _>>()?;
    }
    Ok((eg, ids))
}

/// PLAN 79.79 STEP 4: THE MEANS OF A GOAL AT A POSITION ON A STRETCH, from the memory at that node (the caller has made the node's `step`s): the goal's entry is held from the node above and is listed again only where the steps and the replies marked what its list read. The stretch asks nothing of the means generator itself.
#[allow(clippy::too_many_arguments)]
pub fn means_at<G: Game + Placed>(mem: &mut WorkingMemory, st: &mut ReadStats, g: &G, t: &Terms, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], left: u32) -> Result<Vec<Means>, String> {
    let (_, ids) = list_of(mem, st, g, t, board, s, idx, goal, part, keeps, left, true)?;
    ids.iter().map(|id| means_from(&term_of(mem.get(*id).ok_or("a means entry")?)?).map(|x| x.0)).collect()
}

/// READ A LITERAL GOAL THROUGH THE MEMORY (see the header): `part` is its one lack, `keeps` the rows that must go on holding. Returns the goal's entry and its means in order, each with its defects.
/// A goal marked by a row its LIST read lists its means again; a goal marked only through its means or defects reads again only the marked ones.
#[allow(clippy::too_many_arguments)]
pub fn read_goal<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, st: &mut ReadStats, g: &G, t: &Terms, board: &Static, s: &G::State, idx: &FactIndex, goal: &Goal, part: &Part, keeps: &[Lit], left: u32, judge: &J, index_after: &dyn Fn(&G::State) -> FactIndex) -> Result<(EntryId, Vec<ReadMeans>), String> {
    let (eg, ids) = list_of(mem, st, g, t, board, s, idx, goal, part, keeps, left, false)?;
    let mut out = vec![];
    for id in ids {
        let (m, dids) = means_from(&term_of(mem.get(id).ok_or("a means entry")?)?)?;
        // a held means whose step the rules no longer (or now) let be made is read again like a marked one
        let legal_then = term_of(mem.get(id).ok_or("a means entry")?)?.get("legal").and_then(|x| x.as_u64()).unwrap_or(3) as u8;
        let print_then = term_of(mem.get(id).ok_or("a means entry")?)?.get("print").and_then(|x| x.as_str().map(|y| y.to_string())).unwrap_or_default();
        let read_then = term_of(mem.get(id).ok_or("a means entry")?)?.get("read").and_then(|x| x.as_bool()).unwrap_or(false);
        let stale = !read_then || legal_then != step_code(g, s, goal.side, &m) || print_then != fingerprint(g, s, goal.side, &m, judge);
        let marked = stale || mem.marked(id) || dids.iter().any(|d| mem.marked(*d));
        if marked {
            if read_then { st.reread += (mem.marked(id) as u64) + dids.iter().filter(|d| mem.marked(**d)).count() as u64; }
            let ds = write_defects(mem, g, t, board, s, idx, goal, part, keeps, id, &m, judge, index_after, st)?;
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
            let held = term_of(&e).ok();
            let term = json!({"means": held.as_ref().and_then(|t| t.get("means").cloned()).unwrap_or(Value::Null), "lack": held.as_ref().and_then(|t| t.get("lack").cloned()).unwrap_or(Value::Null), "verdict": s.verdict, "goal": goal_json(goal), "outcome": outcome_json(&s.outcome)});
            let _ = mem.replace(eg, text_entry(&e.owner, e.statement.id.clone(), e.statement.pattern.clone(), "goal", &term, &deps));
            touched.push(eg);
        }
    }
    let _ = (g, board);
    for id in touched { let _ = mem.clear(id); }
}

/// The parts of a goal (a convenience for the arena: the parse and nothing more).
pub fn parts_of<G: Game + Placed>(g: &G, goal: &Goal) -> Vec<Part> { parse(g, &goal.says).parts }

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.78: what became of a goal

fn stake_json(s: Stake) -> Value { match s { Stake::Royal => json!("royal"), Stake::Worth(w) => json!(w) } }

/// An outcome as JSON (the row the driver writes): its kind, stake, numbers, the own moves made on the way, and what became of it.
pub fn outcome_json(o: &Outcome) -> Value {
    let became = match o.became { Became::Had { own_moves } => json!({"k": "had", "own_moves": own_moves}), Became::NotHad => json!({"k": "not_had"}), Became::Left => json!({"k": "left"}) };
    json!({"kind": o.kind, "stake": stake_json(o.stake), "numbers": {"unmet": o.numbers.unmet, "parts": o.numbers.parts, "own_needed": o.numbers.own_needed, "maker": o.numbers.maker}, "made": o.made, "became": became, "chance": o.outlook.word()})
}

fn outcome_from(v: &Value) -> Option<Outcome> {
    let nums = v.get("numbers")?;
    let maker: Vec<(String, i64)> = nums.get("maker")?.as_array()?.iter().filter_map(|x| { let a = x.as_array()?; Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_i64()?)) }).collect();
    let numbers = Numbers { unmet: nums.get("unmet")?.as_u64()? as u32, parts: nums.get("parts")?.as_u64()? as u32, own_needed: nums.get("own_needed").and_then(|x| x.as_u64()).map(|x| x as u32), maker };
    let b = v.get("became")?;
    let became = match b.get("k")?.as_str()? { "had" => Became::Had { own_moves: b.get("own_moves")?.as_u64()? as u32 }, "not_had" => Became::NotHad, _ => Became::Left };
    let stake = match v.get("stake")? { Value::String(_) => Stake::Royal, x => Stake::Worth(x.as_i64()?) };
    Some(Outcome { kind: v.get("kind")?.as_str()?.to_string(), stake, numbers, made: v.get("made")?.as_u64()? as u32, became, outlook: Outlook::from_word(v.get("chance").and_then(|x| x.as_str()).unwrap_or("unread")) })
}

/// What became of the goal of this entry (None where the entry was not settled by a reading).
pub fn outcome_of(mem: &WorkingMemory, id: EntryId) -> Option<Outcome> { outcome_from(term_of(mem.get(id)?).ok()?.get("outcome")?) }

/// What became of each of the goals, in the order given (the entries a reading made: `Analysis::goals`); an entry with no outcome is left out.
pub fn outcomes_of(mem: &WorkingMemory, ids: &[EntryId]) -> Vec<Outcome> { ids.iter().filter_map(|&i| outcome_of(mem, i)).collect() }
