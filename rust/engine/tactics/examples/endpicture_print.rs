//! PLAN 79.68, THE GAME'S OWN DRIVER AND PRINT OF THE IMAGINATION LAYER (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end"; ledger rows 68, 67, 66, 65; piece: tactical reasoner). This file names the game: the layer it drives (cs_tactics::endpicture) does not.
//! What is GIVEN is read from rules/given/<game>/royal.json (the leader's kind) and said as given in the print; the worths the price reads are rules/given/<game>/worth.json.
//!   cargo run --release -p cs_tactics --example endpicture_print -- show "<position text>" [k]     the imagined ends for the side to move against the other side's leader, with their lacks, price and first moves
//!   cargo run --release -p cs_tactics --example endpicture_print -- chain <number of starts> [seed]      the smallest set (part F) as a chain of imagined goals; see `chain.rs` of this file
//! Also read as a module by tests/endpicture_79_68.rs and tests/endpicture_harness_79_68.rs: `world`, `judge`, `leader_kind` are the one copy.
#![allow(dead_code)]
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::names::Names;
use cs_rep::serde_json::Value;
use cs_tactics::endpicture::{imagine_end, EndAsk, Limits, Target, Ask};
use cs_tactics::ledger::Worth;
use cs_tactics::sheet::base_graph::Static;
use std::collections::HashMap;

pub const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../rules");

/// Positions that show every kind of long-moving unit bearing along its lines on an open board: the board's profile of what continues along a line is learned from them (and from the positions a caller adds).
pub const PROFILE_TEXTS: [&str; 3] = [
    "8/8/8/3q4/1r6/2B5/5R2/K6k w - - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
];

pub fn world(game: &str) -> (KernelGame, Static) {
    let g = KernelGame::new(game, 518).unwrap();
    let text = std::fs::read_to_string(format!("{ROOT}/{game}.gdl")).unwrap();
    let steps = g.steps(&text, &["diagonal_of".to_string(), "step".to_string()], &[("square".to_string(), vec!["file".to_string(), "rank".to_string()])]).unwrap();
    let mut st = Static::new(&steps, &Names::new(g.place_names().into_owned(), g.kind_names(), g.roles())).unwrap();
    for t in PROFILE_TEXTS {
        let s = KernelGame::from_fen(game, t).unwrap().initial();
        let p = st.position(&g, &s);
        st.learn(&p);
    }
    (g, st)
}

pub fn given(game: &str, f: &str) -> Value { cs_rep::serde_json::from_str(&std::fs::read_to_string(format!("{ROOT}/given/{game}/{f}")).unwrap()).unwrap() }

/// The leader's kind, GIVEN (rules/given/<game>/royal.json).
pub fn leader_kind(g: &KernelGame, game: &str) -> u8 {
    let royal = given(game, "royal.json")["royal"].as_str().unwrap().to_string();
    g.kind_names().iter().position(|k| *k == royal).unwrap() as u8
}

/// The judge arrival's price reads: the GIVEN worths (rules/given/<game>/worth.json), the leader's worth large.
pub fn judge(game: &str) -> Worth {
    let mut table: HashMap<String, i64> = given(game, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect();
    table.insert(given(game, "royal.json")["royal"].as_str().unwrap().to_string(), 1000);
    Worth { name: "given".into(), table, ours_first: false }
}

pub const GAME: &str = "chess";

/// PLAN 79.95: what the walk's one decision is given beside the position, as the puzzles' drivers give it: the worth door (layer 3's fitted table, `ByUnits`), the given leader and the given worths of the other kinds (`rules/given/<game>/worth.json`), and the roots' numbers (`k` the own moves of the walk; the nodes of an imagined end and of the other side's tree from limits.rs).
pub fn deciding_parts<G: Game + Placed>(g: &G, game: &str, leader: u8, k: u32) -> (cs_tactics::subgoal::shell::ByUnits, cs_tactics::roots::Given, cs_tactics::roots::Params) {
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given(game, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (cs_tactics::subgoal::shell::ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture"), cs_tactics::roots::Given { leader, worths }, cs_tactics::roots::Params { k, end_nodes: cs_tactics::limits::END_NODES, tree_nodes: cs_tactics::limits::PUZZLE_TREE_NODES })
}
// ---- PLAN 79.69: the listing of a set of units (shared by ladder_print and the chain's print)
pub fn letter(kind: &str) -> char { match kind { "queen" => 'Q', "rook" => 'R', "bishop" => 'B', "knight" => 'N', "king" => 'K', _ => panic!("no letter for {kind}") } }

/// The text of the game for the holder's units and the lone leader on the places given (place = file * 8 + rank, the kernel's numbering), with the mover given ('w' the holder, 'b' the lone leader).
pub fn text_of(units: &[(char, usize)], lone: usize, mover: char) -> String {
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
                match KernelGame::from_fen(GAME, &text_of(&units, lone, mover)) { Ok(g) => states.push(g.initial()), Err(_) => refused += 1 }
            }
        }
    }
    (states, refused)
}


fn names(st: &Static, m: u32) -> String {
    let v: Vec<&str> = (0..st.directions.len()).filter(|d| m >> d & 1 == 1).map(|d| st.directions[d].as_str()).collect();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let game = "chess";
    match args.first().map(|s| s.as_str()) {
        Some("show") => {
            let (g, st) = world(game);
            let leader = leader_kind(&g, game);
            let j = judge(game);
            let k: u32 = args.get(2).and_then(|x| x.parse().ok()).unwrap_or(2);
            let s = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let asker = g.turn(&s);
            let target = Target { side: 1 - asker, kind: leader, ask: Ask::Ended };
            let list = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker, target, limits: Limits { k, nodes: 2_000_000 }, judge: &j, prior: None, xray: true });
            println!("OBS given: leader kind {} (rules/given/{game}/royal.json, origin GIVEN)", g.kind_names()[leader as usize]);
            println!("position {} asker {} k {k}", args[1], g.roles()[asker]);
            println!("ends made {}, listed {}, left {:?}, nodes {}", list.made, list.ends.len(), list.left.iter().map(|l| (l.at_name.as_str(), format!("{:?}", l.why))).collect::<Vec<_>>(), list.nodes);
            for e in &list.ends {
                println!("  at {} (step {:?}) price {} absent[{}] own[{}] borne_by[{}] free[{}] borne {} prior {} first {:?}", e.at_name, e.step.as_ref().map(|s| (&s.from, &s.to)), e.price, names(&st, e.rows.absent), names(&st, e.rows.own), names(&st, e.rows.borne_by), names(&st, e.rows.free), e.rows.borne, e.prior, e.first_moves());
                println!("    lacks: {:?}; kept closed: {:?}; safe first moves {:?}", e.lacks(), e.kept(), e.first_moves_safe());
            }
        }
        _ => eprintln!("usage: endpicture_print show \"<position text>\" [k]"),
    }
}
