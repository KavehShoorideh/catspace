//! PLAN 79.123 (3), THE MEASURE OF THE READ SETS OF PROOFS (SYSTEM_SPEC 11 blocks "Abstractions mined from proofs" and "A piece that reproduces a known method is the known method"; ledger rows 113, 112; the SLEEP side: a measure, read by no decision). It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --offline --release -j 6 -p cs_decision --example proof_read_print -- <fixtures.json> [more fixtures] [--count n] [--only ID] [--nodes n] [--no-fresh] [--show]
//!   For each record of the files (the files the 79.112 measure reads: `ends_in_one_79_82.json`, `ends_in_two_79_83.json`; and any other file of records) it runs the DECISION under the assembly `with_proof_number` with the clock off (as `proof_tree_print`), takes
//!   every turn of the end of the game from the record (`SearchRecord::stretch`) and asks `cs_tactics::proof_read::proof_reads` for the read sets of its proofs (the royal kind GIVEN, rules/given/chess/royal.json). Then, for every PROVEN position reached by a
//!   reply of the other side, every other reply of the same step (the other side's other move into a position of ours, with the same own moves left): whether the difference between the two positions (`Touch`) misses the read set (`ReadSet::stands_at`: the
//!   proof stands there with no reading), and for each that misses: the verdict the tree gives it and a FRESH decision at that position asked first at the same own moves left (`Limits::win_first`) whose end must be proven there (`--no-fresh`: not asked);
//!   and the positions the search opened in the tree under it (what the read set saves). The records are read on all cores (rayon). Prints `OBS 79.123 (3)` lines and, for each sibling that misses the read set and that the fresh search does not prove, a
//!   `FAILED` line with the record and the two moves; `--show` prints every sibling with the places of the read set the difference touches.
//!   `ask_reads(record, nodes, fresh) -> Reads` and `fresh_proven(state, left, nodes) -> Option<bool>` are the shared door of this file; the soundness test (`decision/tests/proof_read_79_123.rs`) includes this file and calls them.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_SECONDS, PUZZLE_TREE_NODES};
use cs_tactics::proof_read::{digest_of, occupancy_of, proof_reads, tree_order, ProofReads, ReadStats};
use cs_tactics::sheet::delta::Touch;
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, Record, GAME, R};
use rayon::prelude::*;

pub type State = <R as Game>::State;

/// The given knowledge the decision reads (the leader's kind and the worths, GIVEN).
pub fn given_of() -> Given {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    Given { leader, worths }
}

/// The limits of every decision here: the clock off (a run is the same run again), the turn's budget of positions `nodes`, the first asking of the end at `first` own moves (None: the default).
pub fn limits_of(nodes: u64, first: Option<u32>) -> Limits { let d = Limits::default(); Limits { move_seconds: f64::INFINITY, win_nodes: nodes, win_first: first.unwrap_or(d.win_first), ..d } }

/// The turns of the end of one decision at `s` under `with_proof_number`: (asked to, verdict word, the trace; None where the turn read no stretch, as where the end is had in one own move at the root).
pub fn end_turns(s: &State, lim: Limits) -> Vec<(u32, String, Option<cs_tactics::subgoal::StretchTrace>)> {
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let gv = given_of();
    let Some(asker) = g.mover(s) else { return vec![] };
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &State| picture_asks(m, &g, &st, &j, asker, gv.leader, x).1;
    let end_at = end_maker(&g, &st, asker, gv.leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(gv.leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let an = decide_through_assembly(&cs_tactics::assembly::Assembly::named("with_proof_number").expect("kept"), &g, &st, s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    let mut out = vec![];
    if let Some(t) = &an.decision.trace { for sr in t.searches.iter().filter(|x| x.goal.starts_with("End")) { out.push((sr.asked_to, sr.verdict.word().split(':').next().unwrap_or("").to_string(), sr.stretch.clone())); } }
    out
}

/// THE FRESH SEARCH of a position: a decision at `s` whose end is asked first at `left` own moves; Some(true) where a turn of the end asked to at most `left` own moves proves it, Some(false) where none does, None where no turn of the end was read.
/// The decision runs under the clock of a puzzle (`limits::PUZZLE_SECONDS`): its first turn of the end is asked at `left` own moves and is what is read; the clock only stops the turns and goals after it (a relocated position whose end is far can read long).
pub fn fresh_proven(s: &State, left: u32, nodes: u64) -> Option<bool> {
    let turns = end_turns(s, Limits { move_seconds: PUZZLE_SECONDS, ..limits_of(nodes, Some(left.max(1))) });
    if turns.is_empty() { return None; }
    Some(turns.iter().any(|(k, v, _)| *k <= left && v == "proven"))
}

/// THE REPLAY of a proof at another position: the strategy the tree proved, played at `s` (the asker to move). At a position of ours the proving step (the first step the search proved, as the replay of the kind and the mining take it) must be a step there;
/// after it the rules must end the game with the asker's win where the proof's step did, and else EVERY legal reply there must be a reply of the tree (by its name) whose position replays in turn, or one the rules end with the asker's win. Some(true): the
/// proof stands there; Some(false): it does not; None: it reaches a part the replay does not read (a floor of the end read against a goal, `replies::end_had`, where the rules did not end the game at the proof's own position either; a position the table
/// held, which the tree did not open; a reply a line standing answered). `orig` is the position the proof was found at, walked beside `s` so that a step the rules ended there is asked to end the game here too.
pub fn replay(g: &R, p: &cs_tactics::subgoal::PosTrace, orig: &State, s: &State) -> Option<bool> {
    let asker = g.mover(s)?;
    let won = |x: &State| g.outcome(x).is_some_and(|o| o[asker] > o[g.other(asker)]);
    let m = p.moves.iter().find(|m| m.proof == "proven")?;
    let o1 = g.find_step(orig, m.from, m.to).map(|mv| g.apply(orig, &mv))?;
    let Some(mv) = g.find_step(s, m.from, m.to) else { return Some(false) };
    let s1 = g.apply(s, &mv);
    if g.outcome(&s1).is_some() { return Some(won(&s1)); }
    // the proof's step ended the game by the rules where it was found and does not here
    if g.outcome(&o1).is_some() { return Some(false); }
    if m.win { return None; }
    let mut unknown = false;
    for r in g.moves(&s1) {
        let name = g.move_name(&s1, &r);
        let Some(rt) = m.replies.iter().find(|x| x.name == name) else { return Some(false) };
        let s2 = g.apply(&s1, &r);
        let o2 = g.moves(&o1).into_iter().find(|x| g.move_name(&o1, x) == name).map(|x| g.apply(&o1, &x));
        match (&rt.child, rt.ended, o2) {
            (Some(c), _, Some(o2)) => {
                let Some(sm2) = (if g.mover(&s2) == Some(asker) { Some(s2) } else { g.pass(&s2) }) else { return Some(false) };
                let Some(om2) = (if g.mover(&o2) == Some(asker) { Some(o2) } else { g.pass(&o2) }) else { unknown = true; continue };
                match replay(g, c, &om2, &sm2) { Some(true) => {} Some(false) => return Some(false), None => unknown = true }
            }
            (None, Some(true), _) => if !won(&s2) { return Some(false) },
            _ => unknown = true,
        }
    }
    if unknown { None } else { Some(true) }
}


/// One sibling compared under both rules: the record, the proven position's reply and the sibling's reply, the own moves left, whether the first rule (`Touch`) and the zone (`stands_on`) say the proof stands there, the tree's verdict of the sibling, the
/// fresh search's and the replay's verdicts (asked where either rule says it stands), the positions opened under it in the tree, the places of the first form the difference touches, and the two sizes in places.
#[derive(Debug, Clone)]
pub struct Sib { pub id: String, pub proven_via: String, pub via: String, pub left: u32, pub old: bool, pub new: bool, pub tree: &'static str, pub fresh: Option<bool>, pub replayed: Option<bool>, pub opened: u64, pub hit: Vec<String>, pub size_old: usize, pub size_new: usize }

/// What one record gave: the turns read, the proven positions reached by a reply (the sizes of their read sets in places under each form, None where whole), every sibling compared, the work of the read sets.
#[derive(Debug, Clone, Default)]
pub struct Reads { pub id: String, pub turns: usize, pub proven: usize, pub proven_by_reply: Vec<Option<(usize, usize)>>, pub sibs: Vec<Sib>, pub stats: Vec<ReadStats>, pub board: usize }

/// THE READ SETS OF ONE RECORD and the siblings of its proven positions, under both rules (see the head). `fresh`: ask a fresh decision at a sibling that either rule says the proof stands at.
pub fn ask_reads(rec: &Record, nodes: u64, fresh: bool) -> Reads {
    let g = ruled();
    let (_, st) = world(GAME);
    let places = g.place_names().to_vec();
    let mut out = Reads { id: rec.id.clone(), board: g.place_names().len(), ..Reads::default() };
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { return out };
    let s = game.initial();
    let royal = Some(given_of().leader);
    for tr in end_turns(&s, limits_of(nodes, None)).into_iter().filter_map(|x| x.2) {
        out.turns += 1;
        let pr: ProofReads<State> = proof_reads(&g, &st, &s, &tr, royal);
        let order = tree_order(&tr);
        out.stats.push(pr.stats);
        for (i, n) in pr.nodes.iter().enumerate() {
            let Some(r) = &n.read else { continue };
            out.proven += 1;
            if n.parent.is_none() { continue; }
            out.proven_by_reply.push(if r.whole { None } else { Some((r.places_read(), r.zone.len())) });
            let Some(si) = &n.state else { continue };
            let (di, oi) = (digest_of(&g, &st, si), occupancy_of(&g, si));
            let left = tr.depth.saturating_sub(n.own);
            for j in pr.siblings(i) {
                let m = &pr.nodes[j];
                let Some(sj) = &m.state else { continue };
                // the rule of use: the same side to move and the same own moves left (siblings have both), and the read set as each form reads it
                let same = g.mover(si) == g.mover(sj) && m.own == n.own;
                let dj = digest_of(&g, &st, sj);
                let (old, new) = (same && r.stands_at(&di, &dj), same && r.stands_on(&oi, &occupancy_of(&g, sj)));
                let fresh_v = if (old || new) && fresh { fresh_proven(sj, left, nodes) } else { None };
                let replayed = if old || new { replay(&g, order[i], si, sj) } else { None };
                // the places of the first form the difference touches (for the print: why a sibling is read)
                let t = Touch::between(&di, &dj);
                let mut hit: Vec<String> = r.places.iter().copied().chain(r.cells.iter().map(|c| c.2)).filter(|p| t.places.contains(p)).map(|p| places[p as usize].clone()).collect();
                hit.sort(); hit.dedup();
                out.sibs.push(Sib { id: rec.id.clone(), proven_via: n.via.clone(), via: m.via.clone(), left, old, new, tree: m.proof, fresh: fresh_v, replayed, opened: pr.opened_below(j), hit, size_old: r.places_read(), size_new: r.zone.len() });
            }
        }
    }
    out
}

/// One position made from a proven one by putting one unit on another empty place (`Placed::relocate`), the same side to move: the record, the proven position's reply, the unit's two places, the own moves left, what each rule says, the replay's verdict (asked
/// wherever either rule says the proof stands) and the fresh search's (asked of the first `per_unit` such positions of each unit).
#[derive(Debug, Clone)]
pub struct Moved { pub id: String, pub proven_via: String, pub from: String, pub to: String, pub left: u32, pub old: bool, pub new: bool, pub replayed: Option<bool>, pub fresh: Option<bool> }

/// THE WIDER SOUNDNESS CHECK of one record: for every proven position of its trees, EVERY position made by putting ONE unit (of either side) on another empty place that the rules accept, with the same side to move; each compared under both rules; where
/// either says the proof stands, the proof is replayed there, and for each unit the first `per_unit` of them (all where None) are also searched fresh, the places that share a line with a place of the zone first (the nearest to what the proof read: the
/// hardest), then the others, in the board's order. Returns the count compared and the positions where either rule says the proof stands. A unit put on another place keeps the counters of the position (the table's debt, said in `proof_read`).
pub fn moved_check(rec: &Record, nodes: u64, per_unit: Option<usize>) -> (usize, Vec<Moved>) {
    let g = ruled();
    let (_, st) = world(GAME);
    let places = g.place_names().to_vec();
    let mut out: Vec<Moved> = vec![];
    let mut compared = 0usize;
    let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { return (0, out) };
    let s = game.initial();
    let royal = Some(given_of().leader);
    for tr in end_turns(&s, limits_of(nodes, None)).into_iter().filter_map(|x| x.2) {
        let pr: ProofReads<State> = proof_reads(&g, &st, &s, &tr, royal);
        let traces = tree_order(&tr);
        for (i, n) in pr.nodes.iter().enumerate() {
            let (Some(r), Some(si)) = (&n.read, &n.state) else { continue };
            let (di, oi) = (digest_of(&g, &st, si), occupancy_of(&g, si));
            let left = tr.depth.saturating_sub(n.own);
            let cells = g.cells(si);
            let mut order: Vec<u16> = (0..places.len() as u16).collect();
            order.sort_by_key(|&p| !r.zone.iter().any(|&q| st.board().share_line(p, q)));
            for c in &cells {
                let mut asked = 0usize;
                for &to in &order {
                    if cells.iter().any(|x| x.2 == to) { continue; }
                    let Some(sj) = g.relocate(si, c.2, to) else { continue };
                    if g.mover(&sj) != g.mover(si) || g.outcome(&sj).is_some() { continue; }
                    compared += 1;
                    let (old, new) = (r.stands_at(&di, &digest_of(&g, &st, &sj)), r.stands_on(&oi, &occupancy_of(&g, &sj)));
                    if !old && !new { continue; }
                    let fresh = if per_unit.is_none_or(|k| asked < k) { asked += 1; fresh_proven(&sj, left, nodes) } else { None };
                    out.push(Moved { id: rec.id.clone(), proven_via: n.via.clone(), from: places[c.2 as usize].clone(), to: places[to as usize].clone(), left, old, new, replayed: replay(&g, traces[i], si, &sj), fresh });
                }
            }
        }
    }
    (compared, out)
}

fn median(v: &mut [usize]) -> usize { if v.is_empty() { return 0; } v.sort_unstable(); v[v.len() / 2] }

/// The sizes of a list of read sets in places: mean, median, most.
fn sizes(v: &[usize]) -> (f64, usize, usize) { let mut s = v.to_vec(); let mean = if s.is_empty() { 0.0 } else { s.iter().sum::<usize>() as f64 / s.len() as f64 }; (mean, median(&mut s), s.iter().copied().max().unwrap_or(0)) }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let files: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    if files.is_empty() { eprintln!("usage: proof_read_print <fixtures.json> [more] [--count n] [--only ID] [--nodes n] [--no-fresh] [--show] [--moved [k]]"); return; }
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let nodes = opt("--nodes").and_then(|x| x.parse().ok()).unwrap_or(Limits::default().win_nodes);
    let fresh = !args.iter().any(|a| a == "--no-fresh");
    for f in files {
        let mut recs = records_of(&std::fs::read_to_string(f).expect("the file")).expect("records");
        if let Some(id) = opt("--only") { recs.retain(|r| r.id == id); }
        if let Some(n) = opt("--count").and_then(|x| x.parse::<usize>().ok()) { recs.truncate(n); }
        let name = std::path::Path::new(f).file_stem().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
        let t0 = std::time::Instant::now();
        let all: Vec<Reads> = recs.par_iter().map(|r| ask_reads(r, nodes, fresh)).collect();
        let secs = t0.elapsed().as_secs_f64();
        let turns: usize = all.iter().map(|r| r.turns).sum();
        let proven: usize = all.iter().map(|r| r.proven).sum();
        let by_reply: Vec<Option<(usize, usize)>> = all.iter().flat_map(|r| r.proven_by_reply.iter().copied()).collect();
        let whole = by_reply.iter().filter(|x| x.is_none()).count();
        let (so, sn): (Vec<usize>, Vec<usize>) = by_reply.iter().flatten().copied().unzip();
        let ((mo, edo, xo), (mn, edn, xn)) = (sizes(&so), sizes(&sn));
        let board = all.first().map(|r| r.board).unwrap_or(0);
        let sibs: Vec<&Sib> = all.iter().flat_map(|r| r.sibs.iter()).collect();
        let st: Vec<&ReadStats> = all.iter().flat_map(|r| r.stats.iter()).collect();
        let (dg, pb, un, rs): (u64, u64, u64, f64) = (st.iter().map(|x| x.digests).sum(), st.iter().map(|x| x.explained).sum(), st.iter().map(|x| x.unexplained).sum(), st.iter().map(|x| x.seconds).sum());
        println!("OBS 79.123 (3) {name}: records {} | turns of the end {turns} | proven positions {proven} | proven positions reached by a reply {} | {secs:.1} s on all cores", recs.len(), by_reply.len());
        println!("OBS 79.123 (3) {name}: read set size in places (proven positions reached by a reply, not whole): first rule mean {mo:.1} median {edo} most {xo} | zone mean {mn:.1} median {edn} most {xn} | of a board of {board} places | whole (a refusal not explained) {whole}");
        for (label, pick) in [("first rule (Touch)", 0usize), ("zone (places)", 1usize)] {
            let miss: Vec<&&Sib> = sibs.iter().filter(|s| if pick == 0 { s.old } else { s.new }).collect();
            let by_tree = miss.iter().filter(|s| s.tree == "proven").count();
            let (fy, fno) = (miss.iter().filter(|s| s.fresh == Some(true)).count(), miss.iter().filter(|s| s.fresh == Some(false)).count());
            let (ry, rno, ru) = (miss.iter().filter(|s| s.replayed == Some(true)).count(), miss.iter().filter(|s| s.replayed == Some(false)).count(), miss.iter().filter(|s| s.replayed.is_none()).count());
            let saved: u64 = miss.iter().map(|s| s.opened).sum();
            println!("OBS 79.123 (3) {name}: {label}: siblings {} | missing the read set (proven with no reading) {} | of those proven by the tree {by_tree} | proven by a fresh search {fy} | NOT PROVEN {fno} | the proof replayed stands {ry} | DOES NOT STAND {rno} | not read by the replay {ru} | positions opened in the tree under them (the saving) {saved} of {}", sibs.len(), miss.len(), sibs.iter().map(|s| s.opened).sum::<u64>());
            for s in miss.iter().filter(|s| s.fresh == Some(false) || s.replayed == Some(false)) { println!("FAILED {name} {label} {}: proven after {} with {} own moves left; the sibling {} misses the read set (replayed {:?}, fresh {:?})", s.id, s.proven_via, s.left, s.via, s.replayed, s.fresh); }
        }
        println!("OBS 79.123 (3) {name}: the work of the read sets: digests {dg} | refusals explained {pb} | refusals not explained {un} | {rs:.2} s summed over records");
        if args.iter().any(|a| a == "--show") { for s in &sibs { println!("SIB {name} {} | proven after {} (sizes {} | {}) | sibling {} | tree {} | first rule misses {} | zone misses {} | touched in the first form {:?}", s.id, s.proven_via, s.size_old, s.size_new, s.via, s.tree, s.old, s.new, s.hit); } }
        // the wider check: one unit put on another place, every one compared; replayed wherever either rule says the proof stands; `--moved [k]`: the first k of each unit also searched fresh (all where k is not given)
        if let Some(i) = args.iter().position(|a| a == "--moved") {
            let cap = args.get(i + 1).and_then(|x| x.parse::<usize>().ok());
            let t1 = std::time::Instant::now();
            let got: Vec<(usize, Vec<Moved>)> = recs.par_iter().map(|r| moved_check(r, nodes, cap)).collect();
            let compared: usize = got.iter().map(|x| x.0).sum();
            let mv: Vec<&Moved> = got.iter().flat_map(|x| x.1.iter()).collect();
            let secs = t1.elapsed().as_secs_f64();
            for (label, pick) in [("first rule (Touch)", 0usize), ("zone (places)", 1usize)] {
                let miss: Vec<&&Moved> = mv.iter().filter(|m| if pick == 0 { m.old } else { m.new }).collect();
                let (ry, rno, ru) = (miss.iter().filter(|m| m.replayed == Some(true)).count(), miss.iter().filter(|m| m.replayed == Some(false)).count(), miss.iter().filter(|m| m.replayed.is_none()).count());
                let (fa, fy, fno) = (miss.iter().filter(|m| m.fresh.is_some()).count(), miss.iter().filter(|m| m.fresh == Some(true)).count(), miss.iter().filter(|m| m.fresh == Some(false)).count());
                println!("OBS 79.123 (3) {name}: {label}: one unit put on another place beside a proven position (the same side to move): compared {compared} | missing the read set {} | the proof replayed stands {ry} | DOES NOT STAND {rno} | not read by the replay {ru} | searched fresh {fa} | proven {fy} | NOT PROVEN {fno} | {secs:.1} s for both", miss.len());
                for m in miss.iter().filter(|m| m.fresh == Some(false) || m.replayed == Some(false)) { println!("FAILED {name} {label} {}: proven after {} with {} own moves left; the unit on {} put on {} misses the read set (replayed {:?}, fresh {:?})", m.id, m.proven_via, m.left, m.from, m.to, m.replayed, m.fresh); }
            }
        }
    }
}
