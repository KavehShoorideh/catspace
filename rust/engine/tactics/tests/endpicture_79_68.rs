//! PLAN 79.68 (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end"; ledger rows 68, 67, 66, 65; piece: tactical reasoner): THE TESTS OF PARTS A TO C, loose (development mode). This file may name the game: it is a test source.
//! A: the picture of a side that is not to move (the pass, counted where refused) and the picture by rows against the rules' picture over the positions of the fixtures, the mismatches counted by cause, with and without the one general rule.
//! B and C: constructed positions: the imagined ends and their lacks as needs that arrival and the need asked take unchanged; the nearest first; the prior breaks a tie.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_tactics::carried::ask_need_carried;
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits, Prior, Symmetries, Target};
use cs_tactics::needask::NeedAsk;
use cs_tactics::surround::{borne_by, leader_dirs, mismatches, read_rows, read_side, Cause, Unread};
use driver::{judge, leader_kind, world};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

const GAME: &str = "chess";

fn fixture_positions() -> Vec<String> {
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/puzzle.fixture")).unwrap();
    text.lines().filter(|l| l.starts_with("puzzle\t")).filter_map(|l| l.split('\t').nth(6).map(|s| s.to_string())).collect()
}

#[test]
fn a_the_picture_by_rows_against_the_rules_over_the_fixtures() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let mut by_cause: [BTreeMap<Cause, u64>; 2] = [BTreeMap::new(), BTreeMap::new()];
    let (mut read, mut no_pass, mut other_unread, mut differ) = ([0u64; 2], 0u64, 0u64, [0u64; 2]);
    let mut examples: BTreeMap<Cause, String> = BTreeMap::new();
    let fens = fixture_positions();
    for fen in &fens {
        let Ok(game) = KernelGame::from_fen(GAME, fen) else { continue };
        let s = game.initial();
        let part = st.position(&g, &s);
        for side in 0..2usize {
            let asker = 1 - side;
            match read_side(&g, &st, &s, side, leader) { Err(Unread::NoPass) => { no_pass += 1; continue } Err(_) => { other_unread += 1; continue } Ok(_) => {} }
            let pic = read_side(&g, &st, &s, side, leader).unwrap();
            let Some((at, dirs)) = leader_dirs(&st, &part, side, leader) else { other_unread += 1; continue };
            assert_eq!(at, pic.at);
            for (i, xray) in [false, true].into_iter().enumerate() {
                let borne = borne_by(&st, &part, asker, at, xray);
                let rows = read_rows(&st, &part, side, dirs, at, at, &borne);
                let ms = mismatches(&st, &part, asker, &pic, &rows);
                read[i] += 1;
                if !ms.is_empty() { differ[i] += 1; }
                for c in ms { *by_cause[i].entry(c).or_insert(0) += 1; if i == 1 { examples.entry(c).or_insert_with(|| format!("{fen} (leader side {side})")); } }
            }
        }
    }
    println!("OBS 79.68 A: {} positions of tests/fixtures/puzzle.fixture, both sides' leaders; picture read as if the turn were theirs: {} read, pass refused {no_pass}, other unread {other_unread}", fens.len(), read[0]);
    for (i, name) in ["rows as the graph stands (no general rule)", "rows with the general rule (a line runs on through the leader's place)"].into_iter().enumerate() {
        println!("OBS 79.68 A: {name}: positions that differ from the rules' picture {} of {}; by cause {:?}", differ[i], read[i], by_cause[i].iter().map(|(c, n)| (c.word(), *n)).collect::<Vec<_>>());
    }
    for (c, e) in &examples { println!("OBS 79.68 A: example of {} (with the rule): {e}", c.word()); }
    assert!(read[0] > 100, "the fixtures give positions");
    assert!(by_cause[0].get(&Cause::RunsOnThroughLeader).copied().unwrap_or(0) > 0, "the cause known beforehand appears without the rule");
    assert_eq!(by_cause[1].get(&Cause::RunsOnThroughLeader).copied().unwrap_or(0), 0, "and is closed by it");
}

#[test]
fn a_the_pass_is_refused_where_the_asker_is_in_check_and_the_picture_is_then_unread() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    // black king to move is not the asker's turn: white to move is in check from a black rook, so white cannot pass
    let game = KernelGame::from_fen(GAME, "4k3/8/8/8/8/8/8/r3K3 w - - 0 1").unwrap();
    let s = game.initial();
    assert_eq!(read_side(&g, &st, &s, 1, leader).err(), Some(Unread::NoPass));
    assert!(read_side(&g, &st, &s, 0, leader).is_ok());
}

#[test]
fn board_symmetries_are_found_from_the_board() {
    let (_g, st) = world(GAME);
    let sym = Symmetries::of(&st);
    println!("OBS 79.68 B: the board's symmetries found: {} direction permutations over {} directions", sym.perms.len(), st.directions.len());
    assert_eq!(sym.perms.len(), 8, "the square board has eight");
    // north edge and west edge are the same picture free of place
    let bit = |n: &str| 1u32 << st.directions.iter().position(|d| d == n).unwrap();
    assert_eq!(sym.canon(bit("north") | bit("northeast") | bit("northwest"), 0), sym.canon(bit("west") | bit("northwest") | bit("southwest"), 0));
}

fn ends(fen: &str, k: u32, prior: Option<&Prior>) -> (KernelGame, cs_tactics::endpicture::EndList) {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    let s = KernelGame::from_fen(GAME, fen).unwrap().initial();
    let asker = g.turn(&s);
    let list = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: Limits { k, nodes: 2_000_000 }, judge: &j, prior, xray: true });
    (KernelGame::from_fen(GAME, fen).unwrap(), list)
}

#[test]
fn b_c_the_imagined_ends_are_needs_priced_by_arrival_nearest_first() {
    // the back rank: one move ends it; the end is at the leader's own place
    let (_g, list) = ends("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 2, None);
    let first = &list.ends[0];
    println!("OBS 79.68 B: back rank: first imagined end at {} price {} first moves {:?}; lacks {:?}", first.at_name, first.price, first.first_moves(), first.lacks());
    assert_eq!((first.at_name.as_str(), first.price), ("g8", 1));
    assert_eq!(first.first_moves(), vec!["a1a8".to_string()]);
    // the queen with the king near: two ends listed in the order of price, the leader's own place first, the other at a place it would be driven to
    let (_g, list) = ends("6k1/8/6K1/8/8/8/8/Q7 w - - 0 1", 2, None);
    let prices: Vec<u32> = list.ends.iter().map(|e| e.price).collect();
    println!("OBS 79.68 C: queen and king: ends {:?} prices {prices:?}", list.ends.iter().map(|e| e.at_name.as_str()).collect::<Vec<_>>());
    assert!(prices.windows(2).all(|w| w[0] <= w[1]), "nearest first");
    assert!(list.ends.iter().any(|e| e.step.is_some()), "an end where the leader must be driven is listed with its step");
    assert!(list.ends.iter().filter(|e| e.step.is_some()).all(|e| e.need.read.iter().any(|r| r.contains("must force"))), "the need says the step is a row to force");
    // out of reach is said and not listed
    let (_g, list) = ends("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, None);
    assert!(list.ends.is_empty() && !list.left.is_empty());
}

#[test]
fn b_an_imagined_end_is_taken_unchanged_by_the_need_asked() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    let s = KernelGame::from_fen(GAME, "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap().initial();
    let list = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, limits: Limits { k: 2, nodes: 1_000_000 }, judge: &j, prior: None, xray: true });
    let need = &list.ends[0].need;
    let h = need.holding(&g, &st, &s);
    println!("OBS 79.68 B: the need's met rows hold {}, its unmet rows hold {}", h.met_hold.iter().all(|b| *b), h.unmet_hold.iter().any(|b| *b));
    assert!(h.well_formed());
    let c = ask_need_carried(&NeedAsk { game: &g, board: &st, state: &s, need, side: 0, k: 2, nodes: 20_000, depth: 4, judge: &j, history: Arc::new(Seen::new()), ordered: true }, None);
    println!("OBS 79.68 B: the need asked: {} ({})", c.answer.verdict.word(), c.answer.cause);
    assert_eq!(c.answer.verdict.word(), "by_force");
}

#[test]
fn c_the_prior_breaks_a_tie_and_only_a_tie() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    let s = KernelGame::from_fen(GAME, "6k1/8/6K1/8/8/8/8/Q7 w - - 0 1").unwrap().initial();
    let run = |prior: Option<&Prior>| imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, limits: Limits { k: 2, nodes: 1_000_000 }, judge: &j, prior, xray: true });
    let plain = run(None);
    // a prior that has seen only the picture of the second end
    let mut p = Prior::new(&st);
    let last = plain.ends.last().unwrap();
    p.add(last.rows.absent, last.rows.own, 5);
    let with = run(Some(&p));
    let order = |l: &cs_tactics::endpicture::EndList| l.ends.iter().map(|e| (e.price, e.at_name.clone())).collect::<Vec<_>>();
    println!("OBS 79.68 C: without a prior {:?}; with a prior that saw the last picture {:?}", order(&plain), order(&with));
    let prices = |l: &cs_tactics::endpicture::EndList| l.ends.iter().map(|e| e.price).collect::<Vec<_>>();
    assert_eq!(prices(&plain), prices(&with), "a prior never changes the order of prices");
    let rt = Prior::from_json(&st, &p.to_json()).unwrap();
    assert_eq!(rt.count(last.rows.absent, last.rows.own), 5);
}
