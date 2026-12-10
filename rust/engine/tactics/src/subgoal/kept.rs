//! PLAN 79.92, WHAT WAS READ AT A POSITION IS AN ENTRY OF THE WORKING MEMORY (SYSTEM_SPEC 11 block "What is known from having read a position is held in the working memory; the other side's goals and everything about the other side are held there in a part of their own; a decision reads both sides", (a); also "THE SHELL, ONE DESIGN" (5), "No depth number"; ledger rows 93, 89, 77, 98; piece: tactical reasoner, layer 4, on layer 1's working memory).
//! Game-free: no game, kind, place or side is named; the relations a reading reads are layer 1's (`unit`, `bear`, `on_edge`, `on_line`).
//! THE ONE PLACE the imagined ends of a leader are asked inside a decision. A reading of a position that is costly and asked again (`endpicture::imagine_end`, `imagine_nearest`, `imagine_at`, `picture_at`) is an ENTRY of the memory: named by what was asked (the asker, the target, the limits that shape the answer, the way of asking) and the position it was asked at, its statement holding the answer in the form the memory keeps (`Says::Lower`, a term of JSON: the form `entries::keep_held` keeps a goal in), its read set what the reading read, kept under the owner of the side it is about (`WorkingMemory::owner_of_side`: ours or the part for the other side). It is FOUND AGAIN where the entry stands unmarked at the memory's present node, MADE ANEW otherwise (the owner reads it again and puts it where it does not stand, or replaces it where a change marked it).
//! INTERFACE (heads before bodies).
//!   `KIND_IMAGINED`                                  the kind of the entry (`by_kind` lists them).
//!   `Imagining { All, Nearest, At(Place, u64) }`     which asking: every candidate end (`imagine_end`), the nearest (`imagine_nearest`: a root asks the first end only), the end at one place with a budget of arrival's positions (`imagine_at`).
//!   `imagined(mem, &EndAsk, Imagining) -> EndList`   the ends asked for (for `At`: the one end in `ends`, or none, and `nodes` the positions arrival used).
//!   `pictures_at(mem, &EndAsk, Place) -> Vec<PictureNeed>`   the pictures of the end at a place, without the price (`picture_at`): through this door and NOT kept (a departure from the plan, said at the function).
//!   `made_of(mem, id) -> u64`, `list_form(&EndList) -> Value`, `list_of_form(&Value) -> Result<EndList, String>`   how many times the entry's reading was made; the form the memory keeps an answer in and its reading back (written here: no type of `endpicture` has a form of its own).
//!   `rank(mem, &EndAsk) -> Option<Rank>`, `Rank { lacks, at }`   PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal ...", (a) and (d); ledger row 103): THE RANK OF AN END WITHOUT ITS PRICE: the least count of lacks over the pictures of the end at the target's place and the free places beside it (the places it bears on), read through `pictures_at`; no arrival is asked and nothing is kept. The ONE place the rank of an end is made; called by `Cx::end_proposal` (roots.rs), which GATHERS it beside the priced nearness for the print; no ordering and no decision reads it (79.98 follow-up). DEBT: a count of lacks is not a count of moves; it is to be replaced by the calibrated chance of row 102.
//!   Called by: `roots.rs` (the nearest end: the proposer's nearness, the roots of the end, their end after a step; the other side's end of our leader), `drive.rs` (the pictures, the set of places an end can be had at, the walk's goals), and through the makers they give to `subgoal/stretch.rs`. A scan (`scripts/check_analysis_one_design.py`) holds that `imagine_end`, `imagine_nearest`, `imagine_at` and `picture_at` are called from this file and from examples and tests only.
//! THE READ SET IS WIDE (step one of the plan's two): every relation the reading reads is recorded with no argument fixed and its cause said (`Reader::wide_note`), so any change marks the entry; an entry marked is read again. Because the memory is not always at the node of the position asked (the stretch reads positions of its tree with the memory at the arena's root; the other side's end after a step is read at that position with the memory where the decision is), the NAME of an entry holds the position (its key and the moves left before the game's count), so that an entry is never found again for a position it was not made for. The asker's game and judge are the memory owner's (one decision); an asking that gives a prior is not kept (a prior is a sleep thing, no decision gives one).
//! SPEC NOTE (choices the spec did not say): (1) the position is in the name, so the wide read finds an entry again at the same position wherever the memory's node is, and the marks only take it from what a step changed. The narrow read set (the places the reading looked at and the units that bear on them, so that a step that touches none of them leaves the entry standing) would need the name without the position and the memory stepped to the node of every position asked: see the 79.92 BUILT note. (2) The answer is kept in the statement's form (JSON), not as a typed value beside it: turning it into the form and back costs a small part of making it (`kept_print cost`).
use super::entries::{named_entry, owner_for_side};
use crate::arrival::Way;
use crate::endpicture::{self, EndAsk, EndList, ImaginedEnd, Left, PictureNeed, Step, Why};
use crate::ledger::Judge;
use crate::meter_points::{KEPT_FOUND, KEPT_MADE, KEPT_PICTURE_MADE};
use crate::need::Need;
use crate::surround::{Mask, Rows, Unread};
use cs_base::logic::{FactIndex, Sym};
use cs_game::graph_facts::BEAR;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::fact::{ON_EDGE, ON_LINE, UNIT};
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::Says;
use cs_rep::working::{EntryId, Read, WorkingMemory};

/// The kind of an entry that holds a reading of an imagined end.
pub const KIND_IMAGINED: &str = "imagined";

/// Which asking of the imagining an entry holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Imagining { All, Nearest, At(Place, u64) }

/// The relations the imagining reads, with their number of arguments (layer 1's): the units, who bears on a place, the places the board ends, the lines the places lie on.
const READS: [(&str, usize); 4] = [(UNIT, 3), (BEAR, 4), (ON_EDGE, 2), (ON_LINE, 2)];

/// What the reading read, said once: the whole position (the wide read: any change marks the entry), with its cause.
fn wide_read() -> Read { wide_read_of(&READS, "the imagined end reads the whole position (the picture round the leader, the units arrival moves and the lines between)") }

/// PLAN 79.116: THE ONE PLACE A WIDE READ IS MADE: every relation of `rows` (with its number of arguments) with no argument fixed, the cause said (`Reader::wide_note`). `wide_read` is this over the imagined end's relations; the instance of a side (`subgoal::instance`) calls it over the relations of all the layer's rows.
pub(super) fn wide_read_of(rows: &[(&str, usize)], cause: &str) -> Read {
    let idx = FactIndex::from_facts(vec![]);
    let rd = cs_rep::working::Reader::new(&idx);
    for (rel, arity) in rows { rd.wide_note(&format!("{cause}: not narrowed yet"), Sym::of(rel), &vec![None; *arity]); }
    rd.finish()
}

/// What an entry of this kind is known by: what was asked and the position it was asked at.
fn name_of<G: Game + Placed, J: Judge>(a: &EndAsk<G, J>, what: &str) -> String {
    format!("imagined|{}|{}|{}|{:?}|k{}|n{}|x{}|{:x}|{:?}|{what}", a.asker, a.target.side, a.target.kind, a.target.ask, a.limits.k, a.limits.nodes, a.xray, a.game.key(a.state), a.game.moves_before_draw(a.state))
}

// ------------------------------------------------------------------------------------------------------------------------------ the form of an answer

fn way_form(w: &Way) -> Value { json!({"kind": w.kind, "from": w.from, "lands": w.lands, "moves": w.moves, "price": w.price, "one_unit": w.one_unit, "read": w.read, "binding": w.binding}) }

fn end_form(e: &ImaginedEnd) -> Value {
    json!({"at": e.at, "at_name": e.at_name, "step": e.step.as_ref().map(|s| json!([s.from, s.to, s.dir])),
           "rows": [e.rows.at, e.rows.absent, e.rows.own, e.rows.borne_by, e.rows.free, e.rows.borne],
           "need": e.need.to_json(), "lack_count": e.lack_count, "price": e.price, "safe": e.safe, "read": e.read, "picture": e.picture,
           "ways": e.ways.iter().map(way_form).collect::<Vec<_>>(), "nodes": e.nodes, "prior": e.prior, "order": e.order})
}

/// An imagined-end list in the form the memory keeps it in.
pub fn list_form(l: &EndList) -> Value {
    json!({"ends": l.ends.iter().map(end_form).collect::<Vec<_>>(),
           "left": l.left.iter().map(|x| json!([x.at, x.at_name, if x.why == Why::OutOfReach { "out_of_reach" } else { "cut_by_budget" }])).collect::<Vec<_>>(),
           "made": l.made, "nodes": l.nodes, "unread": l.unread.map(|u| u.word()), "at": l.at, "steps_to": l.steps_to})
}

fn get<'a>(v: &'a Value, k: &str) -> Result<&'a Value, String> { v.get(k).ok_or_else(|| format!("the form has no `{k}`")) }
fn num(v: &Value, k: &str) -> Result<u64, String> { get(v, k)?.as_u64().ok_or_else(|| format!("`{k}` is a number")) }
fn text(v: &Value, k: &str) -> Result<String, String> { get(v, k)?.as_str().map(|s| s.to_string()).ok_or_else(|| format!("`{k}` is text")) }
fn texts(v: &Value, k: &str) -> Result<Vec<String>, String> { get(v, k)?.as_array().ok_or_else(|| format!("`{k}` is a list"))?.iter().map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("`{k}` holds text"))).collect() }
fn places(v: &Value, k: &str) -> Result<Vec<Place>, String> { get(v, k)?.as_array().ok_or_else(|| format!("`{k}` is a list"))?.iter().map(|x| x.as_u64().map(|p| p as Place).ok_or_else(|| format!("`{k}` holds places"))).collect() }

fn way_of_form(v: &Value) -> Result<Way, String> {
    let binding = get(v, "binding")?.as_array().ok_or("binding is a list")?.iter().map(|x| { let a = x.as_array().ok_or("a binding is a pair")?; Ok((a.first().and_then(|s| s.as_str()).ok_or("a name")?.to_string(), a.get(1).and_then(|s| s.as_str()).ok_or("a text")?.to_string())) }).collect::<Result<Vec<_>, String>>()?;
    Ok(Way { kind: text(v, "kind")?, from: text(v, "from")?, lands: text(v, "lands")?, moves: texts(v, "moves")?, price: get(v, "price")?.as_i64().ok_or("price is a number")?, one_unit: get(v, "one_unit")?.as_bool().ok_or("one_unit is a flag")?, read: texts(v, "read")?, binding })
}

fn end_of_form(v: &Value) -> Result<ImaginedEnd, String> {
    let r = get(v, "rows")?.as_array().ok_or("rows is a list")?;
    let m = |i: usize| r.get(i).and_then(|x| x.as_u64()).ok_or("a row mask is a number");
    let rows = Rows { at: m(0)? as Place, absent: m(1)? as Mask, own: m(2)? as Mask, borne_by: m(3)? as Mask, free: m(4)? as Mask, borne: r.get(5).and_then(|x| x.as_bool()).ok_or("borne is a flag")? };
    let step = match get(v, "step")? { Value::Null => None, s => { let a = s.as_array().ok_or("a step is a list")?; Some(Step { from: a.first().and_then(|x| x.as_str()).ok_or("from")?.to_string(), to: a.get(1).and_then(|x| x.as_str()).ok_or("to")?.to_string(), dir: a.get(2).and_then(|x| x.as_u64()).ok_or("dir")? as usize }) } };
    Ok(ImaginedEnd { at: num(v, "at")? as Place, at_name: text(v, "at_name")?, step, rows, need: Need::from_json(get(v, "need")?)?, lack_count: num(v, "lack_count")? as usize, price: num(v, "price")? as u32, safe: get(v, "safe")?.as_bool().ok_or("safe is a flag")?, read: places(v, "read")?, picture: places(v, "picture")?,
        ways: get(v, "ways")?.as_array().ok_or("ways is a list")?.iter().map(way_of_form).collect::<Result<Vec<_>, _>>()?, nodes: num(v, "nodes")?, prior: num(v, "prior")?, order: num(v, "order")? as usize })
}

/// An imagined-end list read back from its form.
pub fn list_of_form(v: &Value) -> Result<EndList, String> {
    let left = get(v, "left")?.as_array().ok_or("left is a list")?.iter().map(|x| { let a = x.as_array().ok_or("a left end is a list")?; Ok(Left { at: a.first().and_then(|y| y.as_u64()).ok_or("at")? as Place, at_name: a.get(1).and_then(|y| y.as_str()).ok_or("name")?.to_string(), why: if a.get(2).and_then(|y| y.as_str()) == Some("out_of_reach") { Why::OutOfReach } else { Why::CutByBudget } }) }).collect::<Result<Vec<_>, String>>()?;
    let unread = match get(v, "unread")?.as_str() { None => None, Some("no_pass") => Some(Unread::NoPass), Some("no_leader") => Some(Unread::NoLeader), Some(_) => Some(Unread::NotFit) };
    let steps_to = get(v, "steps_to")?.as_array().ok_or("steps_to is a list")?.iter().map(|x| { let a = x.as_array().ok_or("a step is a pair")?; Ok((a.first().and_then(|y| y.as_u64()).ok_or("place")? as Place, a.get(1).and_then(|y| y.as_u64()).ok_or("dir")? as usize)) }).collect::<Result<Vec<_>, String>>()?;
    Ok(EndList { ends: get(v, "ends")?.as_array().ok_or("ends is a list")?.iter().map(end_of_form).collect::<Result<Vec<_>, _>>()?, left, made: num(v, "made")? as usize, nodes: num(v, "nodes")?, unread, at: match get(v, "at")? { Value::Null => None, x => x.as_u64().map(|p| p as Place) }, steps_to })
}

// ------------------------------------------------------------------------------------------------------------------------------ the entry

/// The statement's term of an entry, as a value.
fn term_of(mem: &WorkingMemory, id: EntryId) -> Option<Value> {
    mem.get(id).and_then(|e| match &e.statement.says { Says::Lower { term, .. } => cs_rep::serde_json::from_str::<Value>(term).ok(), _ => None })
}

/// How many times the entry's reading was made (the first time and each time it was made anew after a change marked it), as its statement says.
pub fn made_of(mem: &WorkingMemory, id: EntryId) -> u64 { term_of(mem, id).and_then(|v| v.get("made").and_then(|x| x.as_u64())).unwrap_or(0) }

/// The entry for `name`: its id and, where it stands unmarked and holds its answer, the answer's form. (The entry is put by its name if it is not held; a meeting counts.)
pub(super) fn standing(mem: &mut WorkingMemory, owner: &str, name: &str, kind: &str) -> (Option<EntryId>, Option<Value>) {
    let stub = named_entry(owner, name.to_string(), kind, &json!({"made": 0}), None, &[]);
    match mem.put_named(stub) {
        Ok((id, false)) if !mem.marked(id) => (Some(id), term_of(mem, id).and_then(|mut v| v.get_mut("answer").map(|a| a.take())).filter(|a| !a.is_null())),
        Ok((id, _)) => (Some(id), None),
        Err(_) => (None, None),
    }
}

/// Keep what was made: the entry says what it holds and the answer in the form the memory keeps, and reads the whole position.
fn keep(mem: &mut WorkingMemory, owner: &str, name: &str, kind: &str, id: Option<EntryId>, summary: Value, answer: Value) {
    keep_with(mem, owner, name, kind, id, summary, answer, &wide_read(), &[]);
}

/// PLAN 79.116: `keep` with the read set and the entries it depends on GIVEN by the caller (the instance of a side, `subgoal::instance`, keeps a proposal with the read set of what the proposers read and depends it on the entry of the aim); `keep` is this with the wide read and no dependence. The one mechanism, not a second.
#[allow(clippy::too_many_arguments)]
pub(super) fn keep_with(mem: &mut WorkingMemory, owner: &str, name: &str, kind: &str, id: Option<EntryId>, mut summary: Value, answer: Value, read: &Read, depends: &[EntryId]) {
    let Some(id) = id else { return };
    summary["made"] = json!(made_of(mem, id) + 1);
    summary["answer"] = answer;
    let e = named_entry(owner, name.to_string(), kind, &summary, Some(read), depends);
    if mem.replace(id, e).is_ok() { mem.finish_read(id, read); }
}

/// THE IMAGINED ENDS OF A LEADER AT A POSITION, asked of the memory (see the head): found again where the entry stands unmarked, made anew otherwise.
pub fn imagined<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, a: &EndAsk<G, J>, how: Imagining) -> EndList {
    let make = || -> EndList {
        match how {
            Imagining::All => endpicture::imagine_end(a),
            Imagining::Nearest => endpicture::imagine_nearest(a),
            Imagining::At(q, budget) => { let (e, used) = endpicture::imagine_at(a, q, budget); EndList { ends: e.into_iter().collect(), nodes: used, ..EndList::default() } }
        }
    };
    if a.prior.is_some() { return make(); }
    let owner = owner_for_side(mem, a.asker);
    let name = name_of(a, &format!("{how:?}"));
    let (id, found) = standing(mem, owner, &name, KIND_IMAGINED);
    if let Some(list) = found.as_ref().and_then(|f| list_of_form(f).ok()) { cs_base::meter::count(&KEPT_FOUND); return list; }
    cs_base::meter::count(&KEPT_MADE);
    let list = make();
    let summary = json!({"ends": list.ends.len(), "left": list.left.len(), "nearest_price": list.ends.first().map(|e| e.price), "nodes": list.nodes, "how": format!("{how:?}")});
    keep(mem, owner, &name, KIND_IMAGINED, id, summary, list_form(&list));
    list
}

// ------------------------------------------------------------------------------------------------------------------------------ PLAN 79.103: THE SETTLED FIRST STEPS OF A GAIN AT A POSITION (SYSTEM_SPEC 11 "A searcher answers in bounds ...", plan 79.103 addition (4): ONE READING FOR EVERY WORTH)

/// The kind of an entry that holds the settled first steps of the readings for a gain at a position.
pub const KIND_GAIN_NETS: &str = "gain_nets";

/// One first step that settled in a reading for a gain, as the memory keeps it: the step, the net its worst line keeps (None: the rules end the game with our win), the own moves of its strategy, and the outcomes the worth read of the state its worst line leaves (win, draw, loss; None where the worth was unanswered).
#[derive(Debug, Clone, PartialEq)]
pub struct KeptStep { pub first: (Place, Place), pub net: Option<i64>, pub own_moves: u32, pub least: Option<[f64; 3]>, /** the replies the proof was made against at the first step (a count) */ pub against: u32 }

/// The settled first steps kept under a position, with the own moves the reading that made them was asked to read to.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KeptGains { pub within: u32, pub steps: Vec<KeptStep> }

fn gains_name<G: Game + Placed>(g: &G, state: &G::State, asker: usize) -> String { format!("gain_nets|{asker}|{:x}|{:?}", g.key(state), g.moves_before_draw(state)) }

/// The settled first steps kept under this position for this asker, found again where the entry stands unmarked (a step or reply that marked what it read makes it be read again); None where none is kept.
pub fn gains_recall<G: Game + Placed>(mem: &mut WorkingMemory, g: &G, state: &G::State, asker: usize) -> Option<KeptGains> {
    let owner = owner_for_side(mem, asker);
    let name = gains_name(g, state, asker);
    let (_, found) = standing(mem, owner, &name, KIND_GAIN_NETS);
    let v = found?;
    let within = v.get("within")?.as_u64()? as u32;
    let steps = v.get("steps")?.as_array()?.iter().map(|x| {
        let f = x.get("first")?.as_array()?;
        let least = match x.get("least")? { Value::Null => None, a => { let a = a.as_array()?; Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?]) } };
        Some(KeptStep { first: (f.first()?.as_u64()? as Place, f.get(1)?.as_u64()? as Place), net: x.get("net")?.as_i64(), own_moves: x.get("own_moves")?.as_u64()? as u32, least, against: x.get("against")?.as_u64()? as u32 })
    }).collect::<Option<Vec<_>>>()?;
    Some(KeptGains { within, steps })
}

/// Keep the settled first steps of a reading for a gain under this position (the entry reads the whole position, as the imagined ends do). The steps already kept are joined by the new ones (the greater net of a step kept twice), and `within` is the greater of the two askings.
pub fn gains_keep<G: Game + Placed>(mem: &mut WorkingMemory, g: &G, state: &G::State, asker: usize, new: &KeptGains) {
    let owner = owner_for_side(mem, asker);
    let name = gains_name(g, state, asker);
    let (id, _) = standing(mem, owner, &name, KIND_GAIN_NETS);
    let mut all = gains_recall(mem, g, state, asker).unwrap_or_default();
    all.within = all.within.max(new.within);
    for s in &new.steps {
        match all.steps.iter_mut().find(|k| k.first == s.first) {
            Some(k) => { if s.net.unwrap_or(i64::MAX) > k.net.unwrap_or(i64::MAX) { *k = s.clone(); } }
            None => all.steps.push(s.clone()),
        }
    }
    let steps: Vec<Value> = all.steps.iter().map(|k| json!({"first": [k.first.0, k.first.1], "net": k.net, "own_moves": k.own_moves, "least": k.least, "against": k.against})).collect();
    keep(mem, owner, &name, KIND_GAIN_NETS, id, json!({"steps": all.steps.len(), "within": all.within}), json!({"within": all.within, "steps": steps}));
}

/// PLAN 79.98: THE RANK OF AN END, without its price (see the head): `lacks` the least count of what a picture of the end still lacks, `at` the place of that picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank { pub lacks: u32, pub at: Place }

/// PLAN 79.98: the rank of the end asked (see the head). None where no picture of it is read at the target's place or beside it (no end is imagined to rank).
pub fn rank<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, a: &EndAsk<G, J>) -> Option<Rank> {
    let _m = cs_base::meter::span(&crate::meter_points::END_RANK);
    let (g, side, kind) = (a.game, a.target.side, a.target.kind);
    let mut best: Option<Rank> = None;
    for c in g.cells(a.state).into_iter().filter(|c| c.0 == side && c.1 == kind) {
        let mut at: Vec<Place> = vec![c.2];
        at.extend(g.bearing_from(a.state, side, kind, c.2));
        at.sort_unstable();
        at.dedup();
        for q in at {
            for pn in pictures_at(&mut *mem, a, q) {
                let lacks = pn.lack_count as u32;
                if best.is_none_or(|b| lacks < b.lacks) { best = Some(Rank { lacks, at: q }); }
            }
        }
    }
    best
}

/// THE PICTURES OF THE END AT A PLACE (see the head): `picture_at`, asked through this file and NOT KEPT. A picture is made in about 70 microseconds (`tactics.picture_read`, the units-won fixture, one core) and keeping it as an entry cost more than finding it saved: on that fixture 7433 of 24307 askings were found again (0.6 s of making saved) while `memory.touch` rose by 3.8 s and the 12 held lines took 669 s against 353 s (79.92 BUILT note). The reading the entry is for is a costly one (the ends, 8.7 ms a making); a cheap one goes through the one door and is made, counted as `tactics.kept_picture_made`.
pub fn pictures_at<G: Game + Placed, J: Judge>(_mem: &mut WorkingMemory, a: &EndAsk<G, J>, q: Place) -> Vec<PictureNeed> {
    cs_base::meter::count(&KEPT_PICTURE_MADE);
    endpicture::picture_at(a, q)
}
