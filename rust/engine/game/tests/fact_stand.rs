//! PLAN 79.61 PART A (THE FACT ENGINE, THE EXACT PREDICTOR; SYSTEM_SPEC 11 last block "A second engine beside the first: the fact engine", and "The support filter"; ledger rows 61, 58). A MEASURE, a test file only: no layer crate is changed and nothing here decides a move.
//! WRITTEN BEFORE THE BODY. WHAT IT TAKES: CS_FACTS_GAMES (a file, one game a line, the moves by the outside library's names; no player is read) and CS_FACTS_ANCHORS (a file, one anchor a line: `<game index> <ply>`, the plies at which the exact predictor is asked).
//! WHAT IT DOES: the keeper of layer 2 is walked along each game under the SUPPORT RULE (`GraphKeeper::new_supported`, `make_supported`: plan 79.57). For each tempo the rule says which units are kept: a unit that is in both states and whose support (the places its answer read) meets none of the places the tempo changed (the units taken away or put there).
//! By the lemma of lean/ideas/Ideas/Support.lean such a unit has the same answers (what it bears on, where it may move) after the tempo. The count of units the keeper asked again is checked against that reading (the line `ASKED` says how many tempi differed: must be none).
//! WHAT IT RETURNS: lines for the python side (scripts/facts_engine_print.py `stand`), a unit written `<role>:<kind>:<place>`:
//!   `S <game> <ply> <h> <units kept for h tempi, comma separated> | <units whose rows (what it bears on, where it may move) are the same h tempi later>`     h = 1 and 2; a unit kept for 2 tempi is kept at both.
//!   `ASKED <games> <tempi> <tempi where the keeper's asked count differs from the reading above>`
//! WHO CALLS IT: scripts/facts_engine_print.py only. This file names the first game on purpose (a test file may).
mod described;
mod translated_common;
mod variants_common;
use cs_game::graph::Static;
use cs_game::keeper::{GraphKeeper, Support};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::relations::UnitRelations;
use cs_game::rules::Ruled;
use cs_game::Game;
use described::Described;
use std::collections::{BTreeMap, BTreeSet};
use translated_common::*;
use variants_common::{kernel, rules_root};

include!("generated_placed/chess_reads.rs");
impl_tr!(placed_chess_reads, reads);

type UKey = (usize, u8, u16);
type Rows = BTreeMap<UKey, (Vec<u16>, Vec<u16>)>;

fn static_of(game: &str) -> Static {
    let ruled = Ruled::open_variant(kernel(game), game, &rules_root(), "learned/chess/graph_vocabulary.json", None, None).unwrap();
    ruled.board().unwrap()
}

fn rows_of(k: &GraphKeeper) -> Rows {
    k.live().units().iter().map(|u| (u.key(), (u.bears().to_vec(), u.reach().to_vec()))).collect()
}

#[test]
#[ignore = "a measure, by hand: CS_FACTS_GAMES and CS_FACTS_ANCHORS name the files (plan 79.61 part A); run through scripts/facts_engine_print.py stand"]
fn stand() {
    let games_path = std::env::var("CS_FACTS_GAMES").expect("CS_FACTS_GAMES names the file of games");
    let anchors_path = std::env::var("CS_FACTS_ANCHORS").expect("CS_FACTS_ANCHORS names the file of anchors");
    let lines: Vec<Vec<String>> = std::fs::read_to_string(&games_path).unwrap().lines().map(|l| l.split_whitespace().map(|w| w.to_string()).collect()).collect();
    let mut want: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for l in std::fs::read_to_string(&anchors_path).unwrap().lines() {
        let w: Vec<usize> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if w.len() == 2 { want.entry(w[0]).or_default().insert(w[1]); }
    }
    let st = static_of("chess");
    let k = kernel("chess");
    let ds = Described::new(kernel("chess"), <placed_chess_reads::Game as Tr>::make());
    let role = |o: usize| ds.kernel.roles()[o].clone();
    let kind = |x: u8| ds.kernel.kind_names()[x as usize].clone();
    let place = |p: u16| ds.kernel.place_names()[p as usize].clone();
    let tok = |u: &UKey| format!("{}:{}:{}", role(u.0), kind(u.1), place(u.2));
    let (mut tempi, mut differ, mut ngames) = (0usize, 0usize, 0usize);
    for (&gi, plies) in &want {
        let Some(l) = lines.get(gi) else { continue };
        ngames += 1;
        let mut s = k.initial();
        let mut keeper = GraphKeeper::new_supported(&st, &ds, &s);
        let mut rows: Vec<Rows> = vec![rows_of(&keeper)];
        let mut kept: Vec<BTreeSet<UKey>> = vec![];                // kept[i]: the units of the state i that are kept across the tempo i -> i+1
        let last = plies.iter().max().copied().unwrap_or(0) + 2;
        for (i, nm) in l.iter().enumerate() {
            if i >= last || k.outcome(&s).is_some() { break; }
            let Some(m) = k.find_move(&s, nm) else { break };
            let after = k.apply(&s, &m);
            let before_keys: BTreeSet<UKey> = keeper.live().units().iter().map(|u| u.key()).collect();
            let sups: BTreeMap<UKey, Support> = before_keys.iter().filter_map(|u| keeper.support_of(u).map(|x| (*u, x.clone()))).collect();
            keeper.make_supported(&st, &ds, &after);
            let after_keys: BTreeSet<UKey> = keeper.live().units().iter().map(|u| u.key()).collect();
            let changed: Vec<u16> = before_keys.symmetric_difference(&after_keys).map(|u| u.2).collect();
            let keep: BTreeSet<UKey> = before_keys.iter().filter(|u| after_keys.contains(*u) && sups.get(*u).map_or(false, |x| !x.meets(&changed))).copied().collect();
            let asked_by_reading = after_keys.len() - keep.len();
            tempi += 1;
            if keeper.asked().0 != asked_by_reading { differ += 1; }
            kept.push(keep);
            rows.push(rows_of(&keeper));
            s = after;
        }
        for &t in plies {
            for h in 1..=2usize {
                if t + h >= rows.len() { continue; }
                let pred: Vec<String> = kept[t].iter().filter(|u| h == 1 || kept[t + 1].contains(*u)).map(|u| tok(u)).collect();
                let stood: Vec<String> = rows[t].iter().filter(|(u, r)| rows[t + h].get(*u) == Some(*r)).map(|(u, _)| tok(u)).collect();
                println!("S {gi} {t} {h} {} | {}", pred.join(","), stood.join(","));
            }
        }
    }
    println!("ASKED {ngames} {tempi} {differ}");
}
