//! PLAN 79.92, WHAT WAS READ AT A POSITION IS AN ENTRY OF THE WORKING MEMORY (SYSTEM_SPEC 11 block "What is known from having read a position is held in the working memory; the other side's goals and everything about the other side are held there in a part of their own; a decision reads both sides", (a); also "THE SHELL, ONE DESIGN" (5), "No depth number"; ledger rows 93, 89, 77, 98; piece: tactical reasoner, layer 4, on layer 1's working memory).
//! Game-free: no game, kind, place or side is named; the relations a reading reads are layer 1's (`unit`, `bear`, `on_edge`, `on_line`).
//! THE ONE PLACE the imagined ends of a leader are asked inside a decision. A reading of a position that is costly and asked again (`endpicture::imagine_end`, `imagine_nearest`, `imagine_at`, `picture_at`) is an ENTRY of the memory: named by what was asked (the asker, the target, the limits that shape the answer, the way of asking) and the position it was asked at, its statement holding the answer in the form the memory keeps (`Says::Lower`, a term of JSON: the form `entries::keep_held` keeps a goal in), its read set what the reading read, kept under the owner of the side it is about (`WorkingMemory::owner_of_side`: ours or the part for the other side). It is FOUND AGAIN where the entry stands unmarked at the memory's present node, MADE ANEW otherwise (the owner reads it again and puts it where it does not stand, or replaces it where a change marked it).
//! INTERFACE (heads before bodies).
//!   `KIND_IMAGINED`                                  the kind of the entry (`by_kind` lists them).
//!   `Imagining { All, Nearest, At(Place, u64) }`     which asking: every candidate end (`imagine_end`), the nearest (`imagine_nearest`: a root asks the first end only), the end at one place with a budget of arrival's positions (`imagine_at`).
//!   `imagined(mem, &EndAsk, Imagining) -> EndList`   the ends asked for (for `At`: the one end in `ends`, or none, and `nodes` the positions arrival used).
//!   `pictures_at(mem, &EndAsk, Place) -> Vec<PictureNeed>`   the pictures of the end at a place, without the price (`picture_at`).
//!   `made_of(mem, id) -> u64`, `list_form(&EndList) -> Value`, `list_of_form(&Value) -> Result<EndList, String>`   how many times the entry's reading was made; the form the memory keeps an answer in and its reading back (written here: no type of `endpicture` has a form of its own).
//!   Called by: `roots.rs` (the nearest end: the proposer's nearness, the roots of the end, their end after a step; the other side's end of our leader), `drive.rs` (the pictures, the set of places an end can be had at, the walk's goals), and through the makers they give to `subgoal/stretch.rs`. A scan (`scripts/check_analysis_one_design.py`) holds that `imagine_end`, `imagine_nearest`, `imagine_at` and `picture_at` are called from this file and from examples and tests only.
//! THE READ SET IS WIDE (step one of the plan's two): every relation the reading reads is recorded with no argument fixed and its cause said (`Reader::wide_note`), so any change marks the entry; an entry marked is read again. Because the memory is not always at the node of the position asked (the stretch reads positions of its tree with the memory at the arena's root; the other side's end after a step is read at that position with the memory where the decision is), the NAME of an entry holds the position (its key and the moves left before the game's count), so that an entry is never found again for a position it was not made for. The asker's game and judge are the memory owner's (one decision); an asking that gives a prior is not kept (a prior is a sleep thing, no decision gives one).
//! SPEC NOTE (choices the spec did not say): (1) the position is in the name, so the wide read finds an entry again at the same position wherever the memory's node is, and the marks only take it from what a step changed. The narrow read set (the places the reading looked at and the units that bear on them, so that a step that touches none of them leaves the entry standing) would need the name without the position and the memory stepped to the node of every position asked: see the 79.92 BUILT note. (2) The answer is kept in the statement's form (JSON), not as a typed value beside it: turning it into the form and back costs a small part of making it (`kept_print cost`).
use super::entries::{named_entry, owner_for_side};
use crate::arrival::Way;
use crate::endpicture::{self, EndAsk, EndList, ImaginedEnd, Left, PictureNeed, Step, Why};
use crate::ledger::Judge;
use crate::meter_points::{KEPT_FOUND, KEPT_MADE, KEPT_PICTURE_FOUND, KEPT_PICTURE_MADE};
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
fn wide_read() -> Read {
    let idx = FactIndex::from_facts(vec![]);
    let rd = cs_rep::working::Reader::new(&idx);
    for (rel, arity) in READS { rd.wide_note("the imagined end reads the whole position (the picture round the leader, the units arrival moves and the lines between): not narrowed yet", Sym::of(rel), &vec![None; arity]); }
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

fn pictures_form(v: &[PictureNeed]) -> Value { json!(v.iter().map(|p| json!({"need": p.need.to_json(), "lack_count": p.lack_count, "line": p.line, "low": p.low})).collect::<Vec<_>>()) }

fn pictures_of_form(v: &Value) -> Result<Vec<PictureNeed>, String> {
    v.as_array().ok_or("pictures is a list")?.iter().map(|p| Ok(PictureNeed { need: Need::from_json(get(p, "need")?)?, lack_count: num(p, "lack_count")? as usize, line: match get(p, "line")? { Value::Null => None, x => x.as_u64().map(|l| l as u32) }, low: match get(p, "low")? { Value::Null => None, x => x.as_bool() } })).collect()
}

// ------------------------------------------------------------------------------------------------------------------------------ the entry

/// The statement's term of an entry, as a value.
fn term_of(mem: &WorkingMemory, id: EntryId) -> Option<Value> {
    mem.get(id).and_then(|e| match &e.statement.says { Says::Lower { term, .. } => cs_rep::serde_json::from_str::<Value>(term).ok(), _ => None })
}

/// How many times the entry's reading was made (the first time and each time it was made anew after a change marked it), as its statement says.
pub fn made_of(mem: &WorkingMemory, id: EntryId) -> u64 { term_of(mem, id).and_then(|v| v.get("made").and_then(|x| x.as_u64())).unwrap_or(0) }

/// The entry for `name`: its id and, where it stands unmarked and holds its answer, the answer's form. (The entry is put by its name if it is not held; a meeting counts.)
fn standing(mem: &mut WorkingMemory, owner: &str, name: &str) -> (Option<EntryId>, Option<Value>) {
    let stub = named_entry(owner, name.to_string(), KIND_IMAGINED, &json!({"made": 0}), None, &[]);
    match mem.put_named(stub) {
        Ok((id, false)) if !mem.marked(id) => (Some(id), term_of(mem, id).and_then(|mut v| v.get_mut("answer").map(|a| a.take())).filter(|a| !a.is_null())),
        Ok((id, _)) => (Some(id), None),
        Err(_) => (None, None),
    }
}

/// Keep what was made: the entry says what it holds and the answer in the form the memory keeps, and reads the whole position.
fn keep(mem: &mut WorkingMemory, owner: &str, name: &str, id: Option<EntryId>, mut summary: Value, answer: Value) {
    let Some(id) = id else { return };
    summary["made"] = json!(made_of(mem, id) + 1);
    summary["answer"] = answer;
    let read = wide_read();
    let e = named_entry(owner, name.to_string(), KIND_IMAGINED, &summary, Some(&read), &[]);
    if mem.replace(id, e).is_ok() { mem.finish_read(id, &read); }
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
    let (id, found) = standing(mem, owner, &name);
    if let Some(list) = found.as_ref().and_then(|f| list_of_form(f).ok()) { cs_base::meter::count(&KEPT_FOUND); return list; }
    cs_base::meter::count(&KEPT_MADE);
    let list = make();
    let summary = json!({"ends": list.ends.len(), "left": list.left.len(), "nearest_price": list.ends.first().map(|e| e.price), "nodes": list.nodes, "how": format!("{how:?}")});
    keep(mem, owner, &name, id, summary, list_form(&list));
    list
}

/// THE PICTURES OF THE END AT A PLACE, asked of the memory (see the head): `picture_at` found again or made anew.
pub fn pictures_at<G: Game + Placed, J: Judge>(mem: &mut WorkingMemory, a: &EndAsk<G, J>, q: Place) -> Vec<PictureNeed> {
    if a.prior.is_some() { return endpicture::picture_at(a, q); }
    let owner = owner_for_side(mem, a.asker);
    let name = name_of(a, &format!("picture@{q}"));
    let (id, found) = standing(mem, owner, &name);
    if let Some(v) = found.as_ref().and_then(|f| pictures_of_form(f).ok()) { cs_base::meter::count(&KEPT_PICTURE_FOUND); return v; }
    cs_base::meter::count(&KEPT_PICTURE_MADE);
    let v = endpicture::picture_at(a, q);
    keep(mem, owner, &name, id, json!({"pictures": v.len(), "at": q}), pictures_form(&v));
    v
}
