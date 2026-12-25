//! THE FACTS OF THE ENDS AS QUESTIONS OF THE ONE TABLE, AND THE OPERATIONS ON THEM RUN TO A FIXED POINT (stage AB; SYSTEM_SPEC 9, the bullet
//! "DERIVED FACTS", (38); docs/ANALYST_PLAN.md, the note of 2026-12-24 "THE FACTS IN THE TABLE"). Kaveh: "we wanted to propose things to be
//! considered, and then maybe a second proposer proposes facts that are conjunctions or some sort of operation on the facts that are present now
//! to yield more facts, or bounds or statistics ... a verifier verifies that it's correct and logically sound, and then ... it's recorded as a
//! new fact, and then the proposer will then add that new fact in ... some sort of an auto-regressive thing where we cache along the results",
//! then "make sure it's coherent with everything else we've built ... and then go on and build it". A child of `ask.rs`.
//!
//! THE COHERENCE CHECK IT WAS BUILT ON (the plan note has it whole). The memory of an analysis has ONE owner (SYSTEM_SPEC 11, the table "THE
//! ANALYSIS CORE, ONE DESIGN": `cs_rep::working`, through the table of questions `cs_rep::asking`); the reading of the ends (`ends.rs`, stage X)
//! was written beside it, a debt. Here every fact of that reading is A QUESTION OF THAT TABLE, known by its name, cached, with what it depends on
//! recorded BY THE TABLE as it is asked, never named by hand; a new fact is a question that ASKS other questions, so what it rests on is the
//! table's own `inputs`, and a changed answer marks what rests on it. The order of reading is the table's one key (stake x width / cost); no
//! second order is made here. The ways follow the form of `options.rs` (an input not yet answered makes an answer wait) and, for a way that
//! holds the position and says it read the whole board, of `Takings` (`ask.rs`).
//!
//! THE TWO WAYS.
//!   `ends` (THE BASE: what the rules say, read by `ends.rs`; each answer says it read the whole board, so any change of rows marks it), for the
//!     side s whose king is framed; a landing is known by its id (the move of the other side where it can be played now, else `<from>-<at>`):
//!       `landing[id]@s`   2 mate; 1 a check that covers every free place, answered; 0 it needs a place covered or was set aside (the why-not).
//!       `answer[id,r]@s`  s's answer r to the landing: 2 holds; 1 no move follows (the draw); 0 mate follows.
//!       `tie[id,y]@s`     s's move y against the landing: 3 keeps it answered; 2 leaves with check; 1 comes to no move; 0 lets the mate in.
//!       `need[id,p]@s`    the place p the landing leaves open: the moves the nearest unit that could cover it is away; 0 none within reach.
//!       `beside[p]@s`     the place p beside s's king: 2 free; 1 borne on (the units in the why); 0 its own unit stands there. (stage AF, (42))
//!       `covered[id,p]@s` the free place p once the landing's unit stands there: how many units then bear on it (which, in the why). A `landing`
//!                         ASKS `beside` of every place and `covered` of every free one, so what a mate rests on in the frame is the table's record.
//!       `mover[u]@s`      how many moves the unit of s on u has.     `takable[u]@s`   1 where the other side can take the unit on u now.
//!   `derive` (THE OPERATIONS: each reads NOTHING of the board, it asks questions and so rests on them):
//!       `forced[id]@s`    1 where the landing is mate, or every answer to it is met by mate: MATE WITHIN TWO.              (every answer)
//!       `guard[id,u]@s`   1 where the unit on u gives every answer that holds against the landing: its SOLE GUARD.         (answers by unit)
//!       `duties[u]@s`     how many landings playable now u is the sole guard of; two or more: it has TWO DUTIES.           (a count of guards)
//!       `open[y]@s`       1 where y keeps or leaves with check against EVERY landing playable now.                         (a conjunction of ties)
//!       `opens[]@s`       how many moves of s are open: HOW LIMITING.                                                      (a count)
//!       `exits[id]@s`     how many moves of s leave the landing with check: the guard's ways out.                          (a count)
//!       `only_mover[u]@s` 1 where u has a move and no other unit of s has, the king neither.                               (a conjunction)
//!       `starve[]@s`      1 where the only mover can be taken now: s is then left no move.                                 (a conjunction)
//!       `supply[id]@s`    the most moves any need of the landing waits for its nearest unit; 0 where a need cannot be met. (a bound)
//!       `bound[]@s`       1 where every free place of s's king lies on its rank (`rank_bound` of the rule text).                 (a conjunction of besides)
//!       `rank_check[id]@s` 1 where the landing covers every free place, lies on the king's rank, the king has a free place and is bound to
//!                         the rank: the general form of the mate on the back rank.                                              (a conjunction)
//!   MATERIAL IS NOT WRITTEN AGAIN (stage AG, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (43)): the questions of `ask.rs` (`exchange[p]@s`, what s
//!     to move wins by taking on p; `safe[q,t]@s`, what the other side wins on t were s's unit on q to stand there; `gain[]@s`) are questions of
//!     this same table, answered by the way `joint` that exists, which is handed in beside the two ways above (base `Chess` only). What is
//!     wanted, for the side to move: `gain`; `exchange` of every place it can take on now; `safe` of every move of a unit that takes nothing
//!     (not the king's, not a promotion); and, where it is not in check, `exchange@other` of each of its units the other side could take.
//! WHO NAMES WHAT IS ASKED, A DOOR, `Propose`: `All` asks every derived question the reading allows (exhaustive: the operations are few and each
//!   is cheap, so nothing is chosen yet; a kind that chooses, and one that proposes what-ifs, are the proposers to come and are never written
//!   into this one).
//! THE VERIFIER, apart from the ways: a derived fact is checked A SECOND TIME by the rules alone where the rules can say it without the facts
//!   (`forced`: every legal reply to the move met by a mate, found by trying; `only_mover`: the legal moves of the side) and `Row::verified` is
//!   that; None where no second way is written. A fact the verifier refuses is counted (`rejected`) and kept, marked.
//!
//! WHO READS THE BASE, A DOOR, `Base` (stage AC, 2026-12-24; SYSTEM_SPEC 9, 'DERIVED FACTS', (39); Kaveh: "stay on chess but with a nice
//!   interface"): `Chess` is `ends.rs` (the frame of the king, by geometry; the kind before, kept; why not always: it is chess, and says only
//!   a check that covers every free place); `Game(name)` is `game_ends.rs`: the same structure filled through `cs_game::Game` alone (the allowed
//!   moves, the state after a move, the end, the pass), for the game of that name of the layer stack's fast binding, chess among them. Under
//!   `Game` a `landing` is A THREAT (a move that must be answered, or after which a pass loses at once); `duties` and `only_mover` are not asked
//!   (the interface gives a move no unit), and the verifier's second way is not written (None).
//!
//! INTERFACE (written before the body; who calls: `cs_threats.facts`, `experiments/explain/ends_bench.py`, the tests below).
//!   `facts(fen, follow, propose) -> Result<Facts, String>` (the base `Chess`); `facts_by(fen, base, follow, propose)`
//!   `Facts { fen, rows: Vec<Row>, wanted, rounds, entries, base, derived, rejected, left, microseconds }`
//!   `Row { name, kind, side, args, least, most, how, by, why_not, depends_on: Vec<name>, stands, verified: Option<bool> }`
//! NOT IN IT, said: the facts of the positions ahead (the table holds one position; `ends.py` `ahead` stays as it is); the door `Follow` of
//! `ends.rs` still gates what the base reads, a second gate beside the table's priority, to be folded into the stake and the cost; the base reads
//! the whole board, so every fact is read again after any move (sound, and the cutoff by what was read earns nothing yet); nothing is learned.
use super::ends::{ends_of, to_move, Ends, Follow, Side};
use super::*;
use crate::rules::uci;
use std::sync::Arc;

pub const ENDS_WAY: &str = "ends";
pub const DERIVE_WAY: &str = "derive";
pub const LANDING: &str = "landing";
pub const ANSWER: &str = "answer";
pub const TIE: &str = "tie";
pub const NEED: &str = "need";
pub const MOVER: &str = "mover";
pub const TAKABLE: &str = "takable";
pub const BESIDE: &str = "beside";
pub const COVERED: &str = "covered";
pub const FORCED: &str = "forced";
pub const GUARD: &str = "guard";
pub const DUTIES: &str = "duties";
pub const OPEN: &str = "open";
pub const OPENS: &str = "opens";
pub const EXITS: &str = "exits";
pub const ONLY_MOVER: &str = "only_mover";
pub const STARVE: &str = "starve";
pub const SUPPLY: &str = "supply";
pub const BOUND: &str = "bound";
pub const RANK_CHECK: &str = "rank_check";

/// The kinds of each way with how many arguments each takes and its widest answer.
const BASE: [(&str, usize, i64); 8] = [(BESIDE, 1, 2), (COVERED, 2, 16), (LANDING, 1, 2), (ANSWER, 2, 2), (TIE, 2, 3), (NEED, 2, 8), (MOVER, 1, 64), (TAKABLE, 1, 1)];
const DERIVED: [(&str, usize, i64); 11] = [(BOUND, 0, 1), (RANK_CHECK, 1, 1), (FORCED, 1, 1), (GUARD, 2, 1), (DUTIES, 1, 64), (OPEN, 1, 1), (OPENS, 0, 256), (EXITS, 1, 256), (ONLY_MOVER, 1, 1), (STARVE, 0, 1), (SUPPLY, 1, 8)];

fn of(table: &[(&'static str, usize, i64)], q: &Name) -> Option<i64> {
    table.iter().find(|(k, n, _)| *k == q.kind && *n == q.args.len() && q.side < 2 && q.supposing.is_empty()).map(|x| x.2)
}
fn nm(kind: &str, args: &[&str], side: usize) -> Name { Name::new(kind, args, side, &[]) }
fn said(v: i64, by: &str, why: Vec<String>) -> Answer { Answer { why_not: why, ..Answer::forced(v, v, by, 1) } }

/// The id of a landing (the head).
pub fn id_of(l: &super::ends::Landing) -> String { l.now.clone().unwrap_or_else(|| format!("{}-{}", l.unit, l.at)) }

fn tie_of(s: &Side, id: &str, y: &str) -> Option<i64> {
    let t = s.ties.iter().find(|t| t.landing == id)?;
    let has = |v: &Vec<String>| v.iter().any(|x| x == y);
    if has(&t.keeps) { Some(3) } else if has(&t.leaves_with_check) { Some(2) } else if has(&t.draws) { Some(1) } else if has(&t.lets_in) { Some(0) } else { None }
}

/// THE BASE (the head): the reading of `ends.rs`, each fact a question.
pub struct EndsWay { e: Arc<Ends> }

impl Way for EndsWay {
    fn name(&self) -> &'static str { ENDS_WAY }
    fn asks(&self, q: &Name) -> bool { of(&BASE, q).is_some() }
    fn widest(&self, q: &Name) -> (i64, i64) { (0, of(&BASE, q).unwrap_or(1)) }
    fn cost(&self, _q: &Name) -> u64 { L::COST_ENDS_BASE }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if !self.asks(q) { return Answer::not_asked(0, 1, "not a question of this way"); }
        // what the rules say of a position rests on the whole board (the form of `Takings`)
        let _whole = a.rows(syms().cell, &[None, None, None]);
        let s = &self.e.sides[q.side];
        let (x, y) = (q.args[0].as_str(), q.args.get(1).map(|v| v.as_str()).unwrap_or(""));
        let no = |why: &str| said(0, ENDS_WAY, vec![why.to_string()]);
        match q.kind.as_str() {
            LANDING => match s.landings.iter().find(|l| id_of(l) == x) {
                None => no("no such landing"),
                // WHAT IT RESTS ON IS ASKED, so the table records it (stage AF): every place beside the king, and of each free one who bears on it after
                Some(l) if s.frame.iter().map(|p| nm(BESIDE, &[p.place.as_str()], q.side)).chain(l.covers.iter().map(|(p, _)| nm(COVERED, &[x, p.as_str()], q.side))).filter(|n| a.ask(n).how == How::NotAsked).count() > 0 =>
                    Answer { least: 0, most: 2, how: How::NotAsked, by: ENDS_WAY.to_string(), spent: 0, why_not: vec![PENDING.to_string()] },
                Some(l) if !l.followed => no("set aside, past the depth followed"),
                Some(l) if !l.needs.is_empty() => said(0, ENDS_WAY, l.needs.iter().map(|n| format!("needs {} covered", n.place)).collect()),
                Some(l) => said(if l.mate { 2 } else { 1 }, ENDS_WAY, vec![]),
            },
            ANSWER => match s.landings.iter().find(|l| id_of(l) == x).and_then(|l| l.answers.iter().find(|r| r.uci == y)) {
                None => no("no such answer"),
                Some(r) => said(match r.then.as_str() { "holds" => 2, "no move follows" => 1, _ => 0 }, ENDS_WAY, vec![format!("{}, {}", r.how, r.then)]),
            },
            TIE => match tie_of(s, x, y) { Some(v) => said(v, ENDS_WAY, vec![]), None => no("no such move against that landing") },
            NEED => match s.landings.iter().find(|l| id_of(l) == x).and_then(|l| l.needs.iter().find(|n| n.place == y)) {
                None => no("no such need"),
                Some(n) => match n.by.iter().map(|(_, d)| *d).min() { Some(d) => said(d as i64, ENDS_WAY, n.by.iter().map(|(u, d)| format!("{u} in {d}")).collect()), None => no("no unit comes to bear on it within reach") },
            },
            BESIDE => match s.frame.iter().find(|p| p.place == x) {
                None => no("no such place beside the king"),
                Some(p) => said(if p.free { 2 } else if p.by.is_empty() { 0 } else { 1 }, ENDS_WAY, if p.free { vec![] } else if p.by.is_empty() { vec![p.why.clone()] } else { p.by.clone() }),
            },
            COVERED => match s.landings.iter().find(|l| id_of(l) == x).and_then(|l| l.covers.iter().find(|(p, _)| p == y)) {
                None => no("no such free place covered by that landing"),
                Some((_, by)) => said(by.len() as i64, ENDS_WAY, by.clone()),
            },
            MOVER => said(if x == s.king { s.king_moves as i64 } else { s.movers.iter().find(|(u, _)| u == x).map_or(0, |(_, n)| *n as i64) }, ENDS_WAY, vec![]),
            _ => said(s.takable.iter().any(|u| u == x) as i64, ENDS_WAY, vec![]),
        }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// THE OPERATIONS (the head): each asks, and reads nothing of the board.
pub struct Derive { e: Arc<Ends> }

impl Derive {
    /// The answer of another question as a number; None where it is not yet answered (the answer then waits, as `options.rs`).
    fn get(a: &mut Asker, q: Name) -> Option<i64> { let r = a.ask(&q); (r.how != How::NotAsked).then_some(r.least) }
    fn wait(&self, q: &Name) -> Answer { Answer { least: 0, most: of(&DERIVED, q).unwrap_or(1), how: How::NotAsked, by: DERIVE_WAY.to_string(), spent: 0, why_not: vec![PENDING.to_string()] } }
    /// The landings of the side playable now that the base followed whole (no need open): the ones answers and ties are read of.
    fn now_ids(s: &Side) -> Vec<String> { s.landings.iter().filter(|l| l.now.is_some() && l.followed && l.needs.is_empty()).map(id_of).collect() }
}

impl Way for Derive {
    fn name(&self) -> &'static str { DERIVE_WAY }
    fn asks(&self, q: &Name) -> bool { of(&DERIVED, q).is_some() }
    fn widest(&self, q: &Name) -> (i64, i64) { (0, of(&DERIVED, q).unwrap_or(1)) }
    fn cost(&self, _q: &Name) -> u64 { L::COST_ENDS_DERIVED }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        if !self.asks(q) { return Answer::not_asked(0, 1, "not a question of this way"); }
        let (s, side) = (&self.e.sides[q.side], q.side);
        let x = q.args.first().map(|v| v.as_str()).unwrap_or("");
        let mut waits = false;
        let mut get = |a: &mut Asker, n: Name| -> i64 { match Derive::get(a, n) { Some(v) => v, None => { waits = true; 0 } } };
        let out = match q.kind.as_str() {
            BOUND => {
                let off: Vec<String> = s.frame.iter().filter(|p| get(a, nm(BESIDE, &[p.place.as_str()], side)) == 2 && p.place[1..] != s.king[1..]).map(|p| p.place.clone()).collect();
                said((!s.king.is_empty() && off.is_empty()) as i64, DERIVE_WAY, off.iter().map(|p| format!("{p} is free, off the rank")).collect())
            }
            RANK_CHECK => {
                let (l, b) = (get(a, nm(LANDING, &[x], side)), get(a, nm(BOUND, &[], side)));
                let free = s.frame.iter().filter(|p| get(a, nm(BESIDE, &[p.place.as_str()], side)) == 2).count();
                let along = s.landings.iter().find(|l| id_of(l) == x).is_some_and(|l| l.line.starts_with("rank "));
                said((l >= 1 && b == 1 && free > 0 && along) as i64, DERIVE_WAY, vec![])
            }
            FORCED => {
                let l = get(a, nm(LANDING, &[x], side));
                let rs: Vec<String> = s.landings.iter().find(|l| id_of(l) == x).map(|l| l.answers.iter().map(|r| r.uci.clone()).collect()).unwrap_or_default();
                let held: Vec<String> = rs.iter().filter(|r| get(a, nm(ANSWER, &[x, r.as_str()], side)) > 0).cloned().collect();
                if l == 2 || (l == 1 && held.is_empty()) { said(1, DERIVE_WAY, vec![]) } else { said(0, DERIVE_WAY, if l == 0 { vec!["the landing does not cover every free place".into()] } else { held.iter().map(|r| format!("{r} holds")).collect() }) }
            }
            GUARD => {
                let u = q.args[1].as_str();
                let rs: Vec<String> = s.landings.iter().find(|l| id_of(l) == x).map(|l| l.answers.iter().map(|r| r.uci.clone()).collect()).unwrap_or_default();
                let held: Vec<String> = rs.iter().filter(|r| get(a, nm(ANSWER, &[x, r.as_str()], side)) > 0).cloned().collect();
                said((!held.is_empty() && held.iter().all(|r| r.starts_with(u))) as i64, DERIVE_WAY, held.iter().filter(|r| !r.starts_with(u)).map(|r| format!("{r} holds too")).collect())
            }
            DUTIES => { let n: i64 = Derive::now_ids(s).iter().map(|id| get(a, nm(GUARD, &[id.as_str(), x], side))).sum(); said(n, DERIVE_WAY, vec![]) }
            OPEN => {
                let bad: Vec<String> = Derive::now_ids(s).into_iter().filter(|id| tie_of(s, id, x).is_some() && get(a, nm(TIE, &[id.as_str(), x], side)) < 2).collect();
                said(bad.is_empty() as i64, DERIVE_WAY, bad.iter().map(|id| format!("against {id}")).collect())
            }
            OPENS => { let n: i64 = s.moves.iter().map(|y| get(a, nm(OPEN, &[y.as_str()], side))).sum(); said(n, DERIVE_WAY, vec![format!("of {}", s.moves.len())]) }
            EXITS => { let n = s.moves.iter().filter(|y| tie_of(s, x, y).is_some() && get(a, nm(TIE, &[x, y.as_str()], side)) == 2).count(); said(n as i64, DERIVE_WAY, vec![]) }
            ONLY_MOVER => {
                let own = get(a, nm(MOVER, &[x], side));
                let others: i64 = s.movers.iter().map(|(u, _)| u.clone()).chain([s.king.clone()]).filter(|u| u != x).map(|u| get(a, nm(MOVER, &[u.as_str()], side))).sum();
                said((s.read && own > 0 && others == 0) as i64, DERIVE_WAY, vec![])
            }
            STARVE => {
                let hit: Vec<String> = s.movers.iter().map(|(u, _)| u.clone()).filter(|u| get(a, nm(ONLY_MOVER, &[u.as_str()], side)) == 1 && get(a, nm(TAKABLE, &[u.as_str()], side)) == 1).collect();
                said(!hit.is_empty() as i64, DERIVE_WAY, hit)
            }
            _ => {
                let ps: Vec<String> = s.landings.iter().find(|l| id_of(l) == x).map(|l| l.needs.iter().map(|n| n.place.clone()).collect()).unwrap_or_default();
                let ds: Vec<i64> = ps.iter().map(|p| get(a, nm(NEED, &[x, p.as_str()], side))).collect();
                if ps.is_empty() { said(0, DERIVE_WAY, vec!["it needs nothing".into()]) } else if ds.contains(&0) { said(0, DERIVE_WAY, vec!["a need cannot be met within reach".into()]) } else { said(ds.into_iter().max().unwrap_or(0), DERIVE_WAY, vec![]) }
            }
        };
        if waits { self.wait(q) } else { out }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// WHO READS THE BASE (the head).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Base { #[default] Chess, Game(String) }

/// WHO NAMES WHAT IS ASKED (the head).
#[derive(Clone, Copy, Debug, Default)]
pub enum Propose { #[default] All }

#[derive(Clone, Debug)]
pub struct Row { pub name: String, pub kind: String, pub side: usize, pub args: Vec<String>, pub least: i64, pub most: i64, pub how: String, pub by: String, pub why_not: Vec<String>, pub depends_on: Vec<String>, pub stands: bool, pub verified: Option<bool> }
#[derive(Clone, Debug)]
pub struct Facts { /** the facts of material, the kinds of `ask.rs` (stage AG) */ pub material: usize, pub fen: String, pub rows: Vec<Row>, pub wanted: usize, pub rounds: u64, pub entries: usize, pub base: usize, pub derived: usize, pub rejected: usize, pub left: usize, pub microseconds: f64 }

/// The derived questions the reading allows, for both sides (`Propose::All`).
fn proposals(e: &Ends, units: bool) -> Vec<Name> {
    let mut out = vec![];
    for (side, s) in e.sides.iter().enumerate() {
        out.push(nm(OPENS, &[], side));
        out.push(nm(STARVE, &[], side));
        if units { out.push(nm(BOUND, &[], side)); }
        for l in s.landings.iter().filter(|l| l.followed) {
            let id = id_of(l);
            if l.needs.is_empty() && units { out.push(nm(RANK_CHECK, &[id.as_str()], side)); }
            if l.needs.is_empty() { out.push(nm(FORCED, &[id.as_str()], side)); } else { out.push(nm(SUPPLY, &[id.as_str()], side)); }
            if l.now.is_some() && l.needs.is_empty() { out.push(nm(EXITS, &[id.as_str()], side)); }
        }
        let mut names: Vec<String> = s.landings.iter().flat_map(|l| l.answers.iter().map(|r| r.uci[..2].to_string())).collect();
        names.sort();
        names.dedup();
        if !units { continue; }
        for u in &names { out.push(nm(DUTIES, &[u.as_str()], side)); }
        for (u, _) in &s.movers { out.push(nm(ONLY_MOVER, &[u.as_str()], side)); }
    }
    out
}

/// The questions of material wanted for the side to move (the head, stage AG).
fn material(pos: &Chess) -> Vec<Name> {
    let (s, us) = (side_of(pos.turn()), pos.turn());
    let mut out = vec![nm(GAIN, &[], s)];
    let mut push = |n: Name, out: &mut Vec<Name>| if !out.contains(&n) { out.push(n) };
    for m in pos.legal_moves() {
        let (Some(f), t) = (m.from(), m.to()) else { continue };
        if m.is_en_passant() || m.promotion().is_some() || m.is_castle() { continue; }
        if m.is_capture() { push(nm(EXCHANGE, &[t.to_string().as_str()], s), &mut out); }
        else if pos.board().role_at(f) != Some(Role::King) { push(nm(SAFE, &[f.to_string().as_str(), t.to_string().as_str()], s), &mut out); }
    }
    if let Some(theirs) = to_move(pos, !us) {
        for m in theirs.legal_moves().into_iter().filter(|m| m.is_capture() && !m.is_en_passant()) { push(nm(EXCHANGE, &[m.to().to_string().as_str()], 1 - s), &mut out); }
    }
    out
}

/// THE VERIFIER (the head): the fact said again by the rules alone, where a second way is written.
fn verify(pos: &Chess, kind: &str, side: usize, args: &[String], value: i64) -> Option<bool> {
    let s = if side == 0 { Color::White } else { Color::Black };
    match kind {
        FORCED => {
            let p = to_move(pos, !s)?;
            let m = p.legal_moves().into_iter().find(|m| uci(m) == args[0])?;
            let q = play(&p, &m);
            let replies = q.legal_moves();
            let mates = |z: &Chess| z.is_check() && z.legal_moves().is_empty();
            let forced = q.is_check() && replies.iter().all(|r| { let z = play(&q, r); z.legal_moves().iter().any(|w| mates(&play(&z, w))) });
            Some(forced == (value == 1))
        }
        ONLY_MOVER => {
            let p = to_move(pos, s)?;
            let ms = p.legal_moves();
            Some((!ms.is_empty() && ms.iter().all(|m| m.from().is_some_and(|f| f.to_string() == args[0]))) == (value == 1))
        }
        _ => None,
    }
}

/// THE FACTS OF A POSITION, RUN TO A FIXED POINT (see the head).
pub fn facts(fen: &str, follow: Follow, propose: Propose) -> Result<Facts, String> { facts_by(fen, &Base::Chess, follow, propose) }

/// The same with the base read by the kind named (the door `Base`).
pub fn facts_by(fen: &str, base: &Base, follow: Follow, _propose: Propose) -> Result<Facts, String> {
    let t0 = Instant::now();
    let pos = parse_fen(fen)?;
    let e = Arc::new(match base {
        Base::Chess => ends_of(&pos, fen, follow),
        Base::Game(name) => { let g = cs_game::kernel::KernelGame::from_fen(name, fen)?; let s = cs_game::Game::initial(&g); super::game_ends::ends_by_game(&g, &s, fen) }
    });
    let cells = rows_of(&pos);
    let idx = FactIndex::new(&cells);
    let mut t = Table::new();
    let mut wanted = proposals(&e, *base == Base::Chess);
    if *base == Base::Chess { wanted.extend(material(&pos)); }
    for n in &wanted { t.want(n.clone(), L::ASK_STAKE); }
    let (read, derive) = (EndsWay { e: e.clone() }, Derive { e: e.clone() });
    let joint = Joint::new(pos.clone());
    let ways: Vec<&dyn Way> = if *base == Base::Chess { vec![&read, &derive, &joint] } else { vec![&read, &derive] };
    let ran = t.run(&ways, &idx, L::ASK_BUDGET);
    let mut rows = vec![];
    for n in t.names() {
        let Some(a) = t.answer(&n) else { continue };
        let verified = if a.how == How::Forced && *base == Base::Chess { verify(&pos, &n.kind, n.side, &n.args, a.least) } else { None };
        rows.push(Row { name: n.text(), kind: n.kind.clone(), side: n.side, args: n.args.clone(), least: a.least, most: a.most, how: a.how.word().to_string(), by: a.by.clone(), why_not: a.why_not.clone(), depends_on: t.inputs(&n).iter().map(|x| x.text()).collect(), stands: t.stands(&n), verified });
    }
    let is_base = |k: &str| BASE.iter().any(|b| b.0 == k);
    let is_derived = |k: &str| DERIVED.iter().any(|b| b.0 == k);
    Ok(Facts {
        fen: fen.to_string(), wanted: wanted.len(), rounds: ran.rounds.len() as u64, entries: t.counts().entries, left: ran.left.len(),
        base: rows.iter().filter(|r| is_base(&r.kind)).count(), derived: rows.iter().filter(|r| is_derived(&r.kind)).count(), material: rows.iter().filter(|r| !is_base(&r.kind) && !is_derived(&r.kind)).count(),
        rejected: rows.iter().filter(|r| r.verified == Some(false)).count(), rows, microseconds: t0.elapsed().as_secs_f64() * 1e6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUEEN: &str = "1k5r/pPpP2p1/P1P3P1/8/8/Qp6/1P6/K6N w - - 0 1";

    fn row<'a>(f: &'a Facts, name: &str) -> &'a Row { f.rows.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("{name}: {:?}", f.rows.iter().map(|r| &r.name).collect::<Vec<_>>())) }

    #[test]
    fn the_queen_sacrifice_as_facts_of_the_table_with_what_each_rests_on() {
        let f = facts(QUEEN, Follow::default(), Propose::All).unwrap();
        assert_eq!((f.left, f.rejected), (0, 0), "every question stands and the verifier refuses none");
        let ours = |k: &str| BASE.iter().chain(DERIVED.iter()).any(|b| b.0 == k);
        assert!(f.rows.iter().filter(|r| ours(&r.kind)).all(|r| r.stands && r.how == "forced"));
        // MATERIAL, the questions of `ask.rs` in the same table (stage AG): the queen takes the pawn on b3 and wins it; on f8 she is lost
        assert_eq!((row(&f, "exchange(b3)@0").least, row(&f, "safe(a3,f8)@0").least, row(&f, "safe(h1,g3)@0").least), (1, 9, 0));
        assert!(f.material > 0 && f.rows.iter().all(|r| r.stands));
        // HOW LIMITING, a count of conjunctions: 5 of our 16 moves open; it rests on `open` of each move, which rests on the ties
        let opens = row(&f, "opens()@0");
        assert_eq!((opens.least, opens.depends_on.len()), (5, 16));
        let open = row(&f, "open(a3f8)@0");
        assert!(open.least == 1 && open.depends_on.iter().any(|d| d == "tie(h8h1,a3f8)@0"), "{open:?}");
        assert_eq!(row(&f, "open(h1g3)@0").least, 0);
        // THE SOLE GUARD and its duties: their rook answers all three of our landings alone; and it is their only mover
        assert_eq!(row(&f, "duties(h8)@1").least, 3);
        assert!(row(&f, "guard(a3f8,h8)@1").depends_on.iter().any(|d| d == "answer(a3f8,h8f8)@1"));
        let only = row(&f, "only_mover(h8)@1");
        assert_eq!((only.least, only.verified), (1, Some(true)));
        // their mate on h1 is forced (it is mate), ours are not (the rook's answer holds), and the verifier says the same by trying
        assert_eq!((row(&f, "forced(h8h1)@0").least, row(&f, "forced(h8h1)@0").verified), (1, Some(true)));
        assert_eq!((row(&f, "forced(a3f8)@1").least, row(&f, "forced(a3f8)@1").verified), (0, Some(true)));
        // WHAT THE MATE RESTS ON (stage AF): the frame, each place, and who bears on the one free place once the rook stands on h1
        let mate = row(&f, "landing(h8h1)@0");
        for d in ["beside(b1)@0", "beside(a2)@0", "beside(b2)@0", "covered(h8h1,b1)@0"] { assert!(mate.depends_on.iter().any(|x| x == d), "{d}: {mate:?}"); }
        assert_eq!((row(&f, "beside(b1)@0").least, row(&f, "beside(a2)@0").why_not.clone(), row(&f, "beside(b2)@0").least), (2, vec!["b3".to_string()], 0));
        assert_eq!(row(&f, "covered(h8h1,b1)@0").why_not, vec!["h1".to_string()]);
        // the general form: the king has no room off its rank and the check runs along it; ours on their king is no such check (it has no free place)
        let rc = row(&f, "rank_check(h8h1)@0");
        assert!(rc.least == 1 && rc.depends_on.iter().any(|d| d == "bound()@0") && row(&f, "bound()@0").least == 1, "{rc:?}");
        assert_eq!(row(&f, "rank_check(a3f8)@1").least, 0);
        // the guard's one way out against the promotion
        assert_eq!(row(&f, "exits(d7d8q)@1").least, 1);
        println!("OBS facts, the queen sacrifice: {} wanted, {} rounds, {} entries ({} base, {} derived), {} rejected, {:.0} microseconds", f.wanted, f.rounds, f.entries, f.base, f.derived, f.rejected, f.microseconds);
    }

    #[test]
    fn a_mate_within_two_is_derived_and_verified() {
        // the rook checks on the back rank, their rook must take, and our second rook takes with mate: every answer met by mate
        let f = facts("3r2k1/5ppp/8/8/8/8/4R3/4R1K1 w - - 0 1", Follow::default(), Propose::All).unwrap();
        let r = row(&f, "forced(e2e8)@1");
        assert_eq!((r.least, r.verified), (1, Some(true)), "{r:?}");
        assert!(row(&f, "landing(e2e8)@1").least == 1 && r.depends_on.iter().any(|d| d == "answer(e2e8,d8e8)@1"));
        assert_eq!((f.rejected, f.left), (0, 0));
    }
}
