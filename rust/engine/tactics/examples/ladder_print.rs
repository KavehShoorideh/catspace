//! PLAN 79.69 PART C, THE LISTING AND THE PRINT OF THE LADDER (SYSTEM_SPEC 11 block "Three additions to the imagination layer", item (iii); ledger rows 69, 68, 39; piece: tactical reasoner). THE GAME'S OWN DRIVER of cs_tactics::ladder: it lists every placement of a set of units (the holder's leader
//! and the units named, against a lone leader) with each side to move, as a text of the game, lets the rules accept or refuse each, climbs the ladder from the end backward over those states and prints it. This file names the game; the module it drives does not. What is GIVEN is read from rules/given/<game>/royal.json.
//!   cargo run --release -p cs_tactics --example ladder_print -- <depth> rook queen        one set a name: the units named (joined by + for more than one) with the holder's leader and a lone leader
//! Every number is an OBS line. A listing is every placement, so a statement about the ladder is about the whole class the rules accept, to the depth asked. Nothing is stored: the print is the result.
#![allow(dead_code)]
#[path = "endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::StateText;
use cs_game::Game;
use cs_tactics::endpicture::{Ask, Target};
use cs_tactics::ladder::{climb, lacks, Ladder, LadderAsk, Pic, PushKind};
use cs_tactics::sheet::base_graph::Static;
use driver::{leader_kind, world};
use std::collections::BTreeMap;

const GAME: &str = "chess";

pub fn letter(kind: &str) -> char { match kind { "queen" => 'Q', "rook" => 'R', "bishop" => 'B', "knight" => 'N', "king" => 'K', _ => panic!("no letter for {kind}") } }

/// The text of the game for the holder's units and the lone leader on the places given (place = file * 8 + rank, the kernel's numbering), with the mover given ('w' the holder, 'b' the lone leader).
pub fn text(units: &[(char, usize)], lone: usize, mover: char) -> String {
    let mut b = [' '; 64];
    for &(c, p) in units { b[p] = c; }
    b[lone] = 'k';
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut gap = 0;
        for file in 0..8 {
            let c = b[file * 8 + rank];
            if c == ' ' { gap += 1; } else { if gap > 0 { out.push_str(&gap.to_string()); gap = 0; } out.push(c); }
        }
        if gap > 0 { out.push_str(&gap.to_string()); }
        if rank > 0 { out.push('/'); }
    }
    format!("{out} {mover} - - 0 1")
}

fn names(st: &Static, m: u32) -> String {
    let v: Vec<&str> = (0..st.directions.len()).filter(|d| m >> d & 1 == 1).map(|d| st.directions[d].as_str()).collect();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

fn pic_words(st: &Static, p: &Pic) -> String { format!("absent[{}] own[{}] borne_by[{}] free[{}] borne {}", names(st, p.absent), names(st, p.own), names(st, p.borne_by), names(st, p.free), p.borne) }

/// Every placement of the kinds (the holder's leader first) with a lone leader, both movers, that the rules accept.
pub fn listing(kinds: &[char]) -> (Vec<<KernelGame as Game>::State>, u64) {
    let per: u64 = 64u64.pow(kinds.len() as u32);
    let mut states = vec![];
    let mut refused = 0u64;
    for lone in 0..64usize {
        'next: for tag in 0..per {
            let mut t = tag;
            let units: Vec<(char, usize)> = kinds.iter().map(|&c| { let p = (t % 64) as usize; t /= 64; (c, p) }).collect();
            for i in 0..units.len() { if units[i].1 == lone { continue 'next; } for j in 0..i { if units[j].1 == units[i].1 { continue 'next; } } }
            for i in 1..units.len() { for j in 1..i { if units[j].0 == units[i].0 && units[j].1 > units[i].1 { continue 'next; } } }
            for mover in ['w', 'b'] {
                match KernelGame::from_fen(GAME, &text(&units, lone, mover)) { Ok(g) => states.push(g.initial()), Err(_) => refused += 1 }
            }
        }
    }
    (states, refused)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let depth: usize = args[0].parse().unwrap();
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let royal = g.kind_names()[leader as usize].clone();
    println!("OBS given: leader kind {royal} (rules/given/{GAME}/royal.json, origin GIVEN); the board has {} directions {:?}", st.directions.len(), st.directions);
    for set in &args[1..] {
        let units: Vec<String> = set.split('+').map(|s| s.to_string()).collect();
        let mut kinds = vec![letter(&royal)];
        kinds.extend(units.iter().map(|k| letter(k)));
        let name = format!("{royal}+{} against a lone {royal}", units.join("+"));
        let t0 = std::time::Instant::now();
        let (states, refused) = listing(&kinds);
        println!("\nOBS SET {name}: states listed {} (both movers), placements the rules refuse {refused}, {:.1} s", states.len(), t0.elapsed().as_secs_f64());
        let t1 = std::time::Instant::now();
        let lad = climb(&LadderAsk { game: &g, board: &st, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, states: &states, depth, xray: true });
        println!("OBS SET {name}: ladder climbed to depth {depth}: states with a picture unread {}, {:.1} s", lad.unread, t1.elapsed().as_secs_f64());
        let show = |i: usize| -> String { g.state_text(&states[i]) };
        report(&st, &lad, &show, &name);
    }
}

fn report(st: &Static, lad: &Ladder, show: &dyn Fn(usize) -> String, name: &str) {
    for l in &lad.levels {
        let mut absent: BTreeMap<u32, usize> = BTreeMap::new();
        for (p, i) in &l.pictures { *absent.entry(p.absent).or_insert(0) += i.states; }
        println!("OBS {name}: level {} ({} to move): states {}, distinct pictures free of place {}, places the target stands at {}; by absent mask (states): {}", l.index, if l.target_to_move { "the target" } else { "the asker" }, l.states, l.pictures.len(),
                 l.pictures.values().flat_map(|i| i.places.iter().copied()).collect::<std::collections::BTreeSet<_>>().len(), absent.iter().map(|(m, n)| format!("[{}]: {n}", names(st, *m))).collect::<Vec<_>>().join("; "));
    }
    println!("OBS {name}: where the ladder starts (absent masks of the pictures of level 0, states): {}", {
        let mut m: BTreeMap<u32, usize> = BTreeMap::new();
        for (p, i) in &lad.levels[0].pictures { *m.entry(p.absent).or_insert(0) += i.states; }
        m.iter().map(|(a, n)| format!("[{}]: {n}", names(st, *a))).collect::<Vec<_>>().join("; ")
    });
    if lad.pushes.is_empty() { println!("OBS {name}: pushes found: none"); }
    for p in &lad.pushes {
        println!("OBS {name}: PUSH level {} direction {} kind {}: {} links between pictures, {} states; example {} -> {}", p.level, st.directions[p.dir], match p.kind { PushKind::Same => "same arrangement one place on", PushKind::TowardEdge => "same arrangement, the board ends where a place was free" }, p.links, p.states, show(p.example.0), show(p.example.1));
    }
    // what the earlier picture lacks beside its successor: the commonest links of each level
    for l in lad.levels.iter().skip(1) {
        let mut ls: Vec<(&(usize, Pic, Pic, Option<usize>), &cs_tactics::ladder::LinkInfo)> = lad.links.iter().filter(|(k, _)| k.0 == l.index).collect();
        ls.sort_by_key(|(_, v)| std::cmp::Reverse(v.count));
        for (k, v) in ls.iter().take(3) {
            let (by, borne) = lacks(&k.1, &k.2);
            println!("OBS {name}: level {} link ({} pairs): [{}] -> [{}]; the earlier picture lacks borne_by[{}]{}; the target stepped {}; example {} -> {}", l.index, v.count, pic_words(st, &k.1), pic_words(st, &k.2), names(st, by), if borne { " and its own place borne on" } else { "" },
                     k.3.map(|d| st.directions[d].clone()).unwrap_or_else(|| "(the asker moved)".into()), show(v.example.0), show(v.example.1));
        }
    }
}
