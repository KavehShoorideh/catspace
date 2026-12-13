//! PLAN 79.112 (1) THE PROOF TREES WRITTEN OUT (SYSTEM_SPEC 11 block "Abstractions mined from proofs: sub-proofs that repeat are candidate frames, kept by how much reading they save"; ledger row 113; the SLEEP side). A printing driver and the source of the files the miner of `cs_learn::proof_frames` reads; nothing in a decision reads it. It names the game (allowed in an example driver): the places and kinds of the game are tagged here (`@place`, `#kind`) so that the miner, which is game-free, can tell a place from a kind from a word of the layers.
//! INTERFACE.
//!   cargo run --offline --release -j 6 -p cs_decision --example proof_tree_print -- <fixtures.json> <out file> [--count n] [--only ID] [--nodes n] [--assembly name]
//!   For each record of the fixtures file it runs the DECISION under the assembly `with_proof_number` (the end of the game is then read by df-pn, plan 79.109) with the clock off and a budget of positions a turn (`--nodes`, default `Limits::win_nodes`), and writes the stretch's tree of each turn of the end (`SearchRecord::stretch`, a read-only door of the record) as lines of tab-separated fields, in the PLAIN LINE FORMAT below (the learn crate has no JSON reader and gets none: no dependency was added).
//!   THE FORMAT (version 2 since plan 79.123; the first line of the file is `PROOFTREES 2`; version 1 had no `R` line). Fields are separated by one tab; a text field has no tab or newline.
//!     `TREE id asked_to own_moves verdict opened budget`   one turn of the end at a record: the record's id, the own moves the turn was asked to, the stretch's depth, the searcher's verdict word, the positions used and the budget.
//!     `C n picture state`                                  a picture of the root (the asker chooses a picture): node number n (numbers are local to the tree), the picture's place in words, its state.
//!     `P n parent via left status why says value picture`  a position of ours (the asker chooses a step): `parent` the node it hangs from (a step, by a reply, or a picture), `via` the reply that led to it (empty at a picture's root), `left` the own moves left to read it with, `status` one of `proven`, `disproven_rules`, `disproven_count`, `undecided`, `why` the layers' words for it, `says` the goal the position is read against (the layers' formula as parseable text, with `@place` and `#kind` tags), `value` the maker's reading of the position, `picture` the picture's place.
//!     `S n parent status why step toward keep`             a step of ours at a position: `status` as above or `disproven_path` (refused because the line comes round: path-dependent, method step 14 of plan 79.109), `why` the stretch's own words (the refusal, or `the rules end it with our win`), `step` the move as `@from @to`, `toward` 1 where the maker named it toward the picture, `keep` 1 where it is a keeping move.
//!     `E n parent status via`                              a reply of the other side that the rules end (`proven` where with our win, else `disproven_rules`) or that a line standing answers (`proven`, via `line`).
//!     `R n whole places`                                   PLAN 79.123: the read set of the PROVEN position `n` (written right after its P line; `cs_tactics::proof_read::proof_reads`, the royal kind GIVEN): `whole` 1 where it says nothing, `places` the places it
//!                                                          holds as `@place` separated by spaces (a proof found at `n` stands at a position of the same side to move and own moves left that holds the same on every one of them: the same owner
//!                                                          and kind, or nothing; since the second step of 79.123 the set is that pattern, written the same way).
//!   A step's children are the P and E lines whose parent is its number; a position's children are its S lines.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::proof_read::{proof_reads, ReadSet};
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::{PosTrace, StretchTrace, Stretching};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};
use rayon::prelude::*;

/// Tags the places and kinds of the game in a text of the layers: a token that is a place name becomes `@name`, one that is a kind name `#name`.
struct Tagger { places: Vec<String>, kinds: Vec<String> }
impl Tagger {
    fn token(&self, t: &str) -> String {
        if t.is_empty() { return String::new(); }
        if self.places.iter().any(|p| p == t) { return format!("@{t}"); }
        if self.kinds.iter().any(|k| k == t) { return format!("#{t}"); }
        t.to_string()
    }
    /// A text with parentheses and spaces: each word tagged, the structure kept.
    fn text(&self, s: &str) -> String {
        let mut out = String::new();
        let mut word = String::new();
        for c in s.chars() {
            if c == '(' || c == ')' || c == ' ' || c == '\t' { out.push_str(&self.token(&word)); word.clear(); out.push(if c == '\t' { ' ' } else { c }); } else { word.push(c); }
        }
        out.push_str(&self.token(&word));
        out
    }
    /// A move's name as `@from @to` and what follows (a name that is not two places is kept as it is).
    fn mv(&self, name: &str) -> String {
        if name.len() >= 4 && name.is_char_boundary(2) && name.is_char_boundary(4) && self.places.iter().any(|p| p == &name[0..2]) && self.places.iter().any(|p| p == &name[2..4]) {
            let rest = &name[4..];
            if rest.is_empty() { format!("@{} @{}", &name[0..2], &name[2..4]) } else { format!("@{} @{} {}", &name[0..2], &name[2..4], self.token(rest)) }
        } else { self.text(name) }
    }
}

fn clean(s: &str) -> String { s.replace(['\t', '\n', '\r'], " ") }

/// PLAN 79.123: the read sets of a tree's positions in the order the writer visits them (the order `proof_reads` gives); `seen` the positions written so far.
struct Reads<'t> { sets: Vec<Option<&'t ReadSet>>, seen: usize }

struct Writer<'t> { tag: &'t Tagger, places: &'t [String], out: Vec<String>, next: usize, depth: u32, reads: Reads<'t> }

impl<'t> Writer<'t> {
    fn new_id(&mut self) -> usize { self.next += 1; self.next }
    fn pos_status(p: &PosTrace) -> &'static str { if !p.proof.is_empty() { return p.proof; } match p.status.as_str() { "Nearer" => "proven", "Dead" => if p.limit { "disproven_count" } else { "disproven_rules" }, _ => "undecided" } }
    /// A position and everything below it. `parent` the node it hangs from, `via` the reply.
    fn pos(&mut self, p: &PosTrace, parent: usize, via: &str, picture: &str) {
        let id = self.new_id();
        let st = Self::pos_status(p);
        let why = format!("{}{}", if p.expanded { "opened" } else { "not opened" }, if st == "disproven_count" { "; dead because the own moves allowed ran out" } else { "" });
        self.out.push(format!("P\t{id}\t{parent}\t{}\t{}\t{st}\t{}\t{}\t{}\t{}", self.tag.mv(via), self.depth.saturating_sub(p.own), why, clean(&self.tag.text(&p.says)), clean(&self.tag.text(&p.value)), picture));
        // PLAN 79.123: the read set of a proven position, right after its line
        if let Some(Some(r)) = self.reads.sets.get(self.reads.seen) {
            self.out.push(format!("R\t{id}\t{}\t{}", u8::from(r.whole), r.places.iter().map(|x| format!("@{}", self.places[*x as usize])).collect::<Vec<_>>().join(" ")));
        }
        self.reads.seen += 1;
        for m in &p.moves {
            let sid = self.new_id();
            let (status, why) = match m.refused {
                Some(r) if r.contains("a loop") => ("disproven_path", r.to_string()),
                Some(r) => (if m.limit { "disproven_count" } else { "disproven_rules" }, r.to_string()),
                None if m.win => ("proven", "the rules end it with our win".to_string()),
                None => match m.status.as_str() { "Nearer" => ("proven", "every reply was settled".to_string()), "Dead" => (if m.limit { "disproven_count" } else { "disproven_rules" }, "a reply leaves it not kept".to_string()), _ => ("undecided", "not settled".to_string()) },
            };
            let status = if m.proof.is_empty() { status } else { m.proof };
            let step = format!("@{} @{}", self.places[m.from as usize], self.places[m.to as usize]);
            self.out.push(format!("S\t{sid}\t{id}\t{status}\t{}\t{}\t{}\t{}", clean(&why), step, u8::from(m.toward), u8::from(m.keep)));
            for r in &m.replies {
                match (&r.child, r.ended, &r.answered) {
                    (Some(c), _, _) => self.pos(c, sid, &r.name, picture),
                    (None, Some(w), _) => { let eid = self.new_id(); self.out.push(format!("E\t{eid}\t{sid}\t{}\t{}", if w { "proven" } else { "disproven_rules" }, self.tag.mv(&r.name))); }
                    (None, None, Some(_)) => { let eid = self.new_id(); self.out.push(format!("E\t{eid}\t{sid}\tproven\tline")); }
                    (None, None, None) => {}
                }
            }
        }
    }
}

fn tree_lines(id: &str, asked_to: u32, verdict: &str, t: &StretchTrace, tag: &Tagger, places: &[String], reads: Vec<Option<&ReadSet>>) -> Vec<String> {
    let mut w = Writer { tag, places, out: vec![format!("TREE\t{id}\t{asked_to}\t{}\t{verdict}\t{}\t{}", t.depth, t.used, t.budget)], next: 0, depth: t.depth, reads: Reads { sets: reads, seen: 0 } };
    for pic in &t.pictures {
        let cid = w.new_id();
        w.out.push(format!("C\t{cid}\t{}\t{}", clean(&tag.text(&pic.name)), pic.state));
        if let Some(r) = &pic.root { w.pos(r, cid, "", &clean(&tag.text(&pic.name))); }
    }
    w.out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(file), Some(outp)) = (args.first(), args.get(1)) else { eprintln!("usage: proof_tree_print <fixtures.json> <out file> [--count n] [--only ID] [--nodes n] [--assembly name]"); return; };
    let mut recs = records_of(&std::fs::read_to_string(file).expect("the file")).expect("records");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let Some(id) = opt("--only") { recs.retain(|r| r.id == id); }
    if let Some(n) = opt("--count").and_then(|x| x.parse::<usize>().ok()) { recs.truncate(n); }
    let aname = opt("--assembly").unwrap_or_else(|| "with_proof_number".into());
    match puzzle::assembly_from_args(&["--assembly".to_string(), aname]) { Ok(a) => puzzle::set_assembly(a), Err(e) => { eprintln!("{e}"); return; } }
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    // the clock is off (no reading is ended by the move's seconds), so that a run is the same run again; the budget of positions of a turn is the named limit
    let lim = Limits { move_seconds: f64::INFINITY, win_nodes: opt("--nodes").and_then(|x| x.parse().ok()).unwrap_or(Limits::default().win_nodes), ..Limits::default() };
    let t0 = std::time::Instant::now();
    let per_record: Vec<(String, Vec<String>)> = recs.par_iter().map(|rec| {
        let g = ruled();
        let (_, st) = world(GAME);
        let j = judge(GAME);
        let w = worth();
        let places = g.place_names();
        let tag = Tagger { places: places.to_vec(), kinds: kinds.to_vec() };
        let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { return (rec.id.clone(), vec![]) };
        let s = game.initial();
        let Some(asker) = g.mover(&s) else { return (rec.id.clone(), vec![]) };
        let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
        let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
        let end_at = end_maker(&g, &st, asker, leader, &p, &j);
        let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        let mut mem = WorkingMemory::new();
        let mut rows = Rows::default();
        let an = decide_through_assembly(&puzzle::assembly(), &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
        let mut lines = vec![];
        if let Some(t) = &an.decision.trace {
            for sr in t.searches.iter().filter(|x| x.goal.starts_with("End")) {
                if let Some(tr) = &sr.stretch {
                    // PLAN 79.123: the read sets of the tree's proven positions (the royal kind GIVEN)
                    let pr = proof_reads(&g, &st, &s, tr, Some(leader));
                    let sets: Vec<Option<&ReadSet>> = pr.nodes.iter().map(|n| n.read.as_ref()).collect();
                    lines.extend(tree_lines(&rec.id, sr.asked_to, sr.verdict.word().split(':').next().unwrap_or(""), tr, &tag, &places, sets));
                }
            }
        }
        (rec.id.clone(), lines)
    }).collect();
    let mut all = vec!["PROOFTREES\t2".to_string()];
    let (mut trees, mut with) = (0usize, 0usize);
    for (_, l) in &per_record { if !l.is_empty() { with += 1; } trees += l.iter().filter(|x| x.starts_with("TREE\t")).count(); all.extend(l.iter().cloned()); }
    std::fs::write(outp, all.join("\n") + "\n").expect("write the trees");
    println!("OBS 79.112 (1) proof trees written: records asked {} | records with a tree {} | trees (turns of the end) {} | lines {} | {:.1} s | file {}", recs.len(), with, trees, all.len(), t0.elapsed().as_secs_f64(), outp);
}
