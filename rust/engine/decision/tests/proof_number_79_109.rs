//! PLAN 79.109, THE KIND `proof_number` (parts B and C) AGAINST THE KIND BY BOUNDS (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107, 111; piece: tactical reasoner, layer 4).
//! CHECKS (the piece only, no measure of play): (b) AGREEMENT on the held fixtures that ask the end of the game: at each count of own moves both kinds were asked, the verdict (proven or not), and where both prove, that the first step given is one `main` proves too; every disagreement is PRINTED with the position (a `DISAGREE` line) and nothing is changed to make one agree; (c) THE COST on record 8jpRQ and record 5dLs3: the positions each turn of the end opens, side by side, with the seconds (printed; no verdict on cost); the assembly `with_proof_number` is `main` with the searcher door changed and its card says CANDIDATE.
//! Run: `timeout 3000 cargo test --offline --release -p cs_decision --test proof_number_79_109 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::{all_cards, Assembly};
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::record::{DecisionTrace, Fate, SearchRecord};
use cs_tactics::subgoal::shell::{Gathering, KindStanding, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};
use std::collections::BTreeMap;

/// 8jpRQ of the kept draw (the end of the game is read at two, three and four own moves).
const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";
const RECORD_FILE: &str = include_str!("fixtures/record_79_102.json");
const UNIT_WON_FILE: &str = include_str!("fixtures/unit_won_79_84.json");
/// A position made for check (c) of 79.106: a rook and a king against a king, the mate forced in three own moves and not in two.
const MATE_IN_THREE: &str = "4R3/8/8/8/4K3/7k/8/8 w - - 0 1";

struct Asked { answer: Option<String>, trace: DecisionTrace, seconds: f64 }

fn ask(fen: &str, assembly: &Assembly, lim: Limits) -> Asked {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let game = KernelGame::from_fen(GAME, fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let places = g.place_names();
    let t0 = std::time::Instant::now();
    let an = decide_through_assembly(assembly, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    let seconds = t0.elapsed().as_secs_f64();
    let answer = an.decision.answer.as_ref().map(|c| format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]));
    Asked { answer, trace: an.decision.trace.expect("gathering on makes a trace"), seconds }
}

/// The clock off: no reading is ended by the move's seconds. The budget of positions of one turn of the end is the named limit `win_nodes` at 600 for this comparison (the default is 1500): a turn that spends it is not compared, and a smaller budget keeps the test within the time the held tests are given.
fn lim() -> Limits { Limits { move_seconds: f64::INFINITY, win_nodes: COMPARED_WIN_NODES, ..Limits::default() } }
const COMPARED_WIN_NODES: u64 = 600;
fn pn() -> Assembly { Assembly::named("with_proof_number").expect("kept") }

/// The searches of the end of the game, the first at each count of own moves: (asked to, verdict category, returned, the steps it settled, positions opened, kind).
fn end_turns(t: &DecisionTrace) -> BTreeMap<u32, (String, Option<String>, Vec<String>, u64, String)> {
    let mut out = BTreeMap::new();
    for s in t.searches.iter().filter(|s| s.goal.starts_with("End")) { out.entry(s.asked_to).or_insert_with(|| (category(s), s.returned.clone(), s.tried.iter().filter(|x| x.became == Fate::Settled).map(|x| x.first_step.clone()).collect(), s.opened, s.kind.clone())); }
    out
}
fn category(s: &SearchRecord) -> String { s.verdict.word().split(':').next().unwrap_or("").to_string() }
fn list(m: &BTreeMap<u32, (String, Option<String>, Vec<String>, u64, String)>) -> String { m.iter().map(|(k, v)| format!("{k}->{}", v.3)).collect::<Vec<_>>().join(" ; ") }

#[test]
fn the_assembly_is_main_with_the_searcher_changed_and_the_card_says_candidate() {
    let (main, with) = (Assembly::main(), pn());
    assert_eq!(main.differing_doors(&with), vec!["searcher"]);
    assert_eq!(with.kind_of("searcher").as_deref(), Some("proof_number"));
    assert_eq!(main.kind_of("searcher").as_deref(), Some("by_bounds"), "main is not changed");
    let card = all_cards().into_iter().find(|c| c.name == "proof_number").expect("the card is listed");
    assert_eq!((card.door, card.standing), ("searcher", KindStanding::Candidate));
}

#[test]
fn agreement_with_the_kind_by_bounds_on_the_held_fixtures_that_ask_the_end() {
    let mut cases: Vec<(String, String)> = vec![("8jpRQ".into(), RECORD.into()), ("mate_in_three".into(), MATE_IN_THREE.into())];
    for (name, text) in [("ends_in_two", include_str!("fixtures/ends_in_two_79_83.json")), ("unit_won", UNIT_WON_FILE), ("gain_in_two", include_str!("fixtures/gain_in_two_79_86.json")), ("easy", include_str!("fixtures/easy_79_87.json"))] {
        // the sample of 79.106 (a): every nineteenth of the first fifty-seven, and two records of the unit-won file whose end is asked deeper twice
        for r in records_of(text).unwrap().into_iter().enumerate().filter(|(i, r)| (i % 19 == 0 && *i < 57) || (name == "unit_won" && (r.id == "lujk8" || r.id == "exAuz"))).map(|x| x.1) { cases.push((format!("{name}/{}", r.id), r.fen)); }
    }
    let budget = COMPARED_WIN_NODES;
    let (mut compared_turns, mut agree, mut proven_both, mut skipped) = (0usize, 0usize, 0usize, 0usize);
    let mut disagreements: Vec<String> = vec![];
    for (id, fen) in &cases {
        let (a, b) = (ask(fen, &Assembly::main(), lim()), ask(fen, &pn(), lim()));
        let (ta, tb) = (end_turns(&a.trace), end_turns(&b.trace));
        // neither spent its budget of positions in a turn it is compared on (a spent turn reads a different part of the tree)
        if ta.values().chain(tb.values()).any(|v| v.3 >= budget) { skipped += 1; println!("OBS 79.109 (b) {id}: a turn spent its budget of positions (main {} | proof_number {}); not compared", list(&ta), list(&tb)); continue; }
        if ta.keys().collect::<Vec<_>>() != tb.keys().collect::<Vec<_>>() { disagreements.push(format!("DISAGREE {id} ({fen}): the end was asked to different counts of own moves: main {:?}, proof_number {:?}", ta.keys().collect::<Vec<_>>(), tb.keys().collect::<Vec<_>>())); }
        for (count, (cat_a, ret_a, settled_a, _, _)) in &ta {
            let Some((cat_b, ret_b, _, _, kind_b)) = tb.get(count) else { continue };
            assert_eq!(kind_b, "proof_number", "{id}: the end is read by the kind named");
            compared_turns += 1;
            if cat_a != cat_b { disagreements.push(format!("DISAGREE {id} ({fen}) at {count} own moves: main {cat_a} ({ret_a:?}), proof_number {cat_b} ({ret_b:?})")); continue; }
            if cat_a == "proven" {
                proven_both += 1;
                // a first step is a proving one where main proves it too: it is main's, or one main settled
                let ok = ret_a == ret_b || ret_b.as_ref().is_some_and(|s| settled_a.contains(s));
                if !ok { disagreements.push(format!("DISAGREE {id} ({fen}) at {count} own moves: both prove; main gives {ret_a:?}, proof_number gives {ret_b:?}, which main did not settle")); continue; }
            }
            agree += 1;
        }
        if a.answer != b.answer { println!("OBS 79.109 (b) {id}: the decision's answer differs: main {:?}, proof_number {:?} (end turns main {} | proof_number {})", a.answer, b.answer, list(&ta), list(&tb)); }
    }
    println!("OBS 79.109 (b) {} decisions asked, {} not compared (a turn spent its budget), {} turns of the end compared, {} agree, {} of them proven by both, {} disagreements", cases.len(), skipped, compared_turns, agree, proven_both, disagreements.len());
    for d in &disagreements { println!("{d}"); }
    assert!(compared_turns >= 10, "the comparison covers turns");
    assert!(proven_both >= 1, "some turn is proven by both (the position made for it)");
}

#[test]
fn the_mate_in_three_is_proven_by_both_kinds_at_three_and_not_at_two() {
    let (a, b) = (ask(MATE_IN_THREE, &Assembly::main(), lim()), ask(MATE_IN_THREE, &pn(), lim()));
    let (ta, tb) = (end_turns(&a.trace), end_turns(&b.trace));
    println!("OBS 79.109 (b) mate in three: main {:?}", ta.iter().map(|(k, v)| (*k, v.0.clone(), v.1.clone(), v.3)).collect::<Vec<_>>());
    println!("OBS 79.109 (b) mate in three: proof_number {:?}", tb.iter().map(|(k, v)| (*k, v.0.clone(), v.1.clone(), v.3)).collect::<Vec<_>>());
    println!("OBS 79.109 (b) mate in three: answers main {:?}, proof_number {:?}", a.answer, b.answer);
    assert_eq!(ta.get(&3).map(|v| v.0.as_str()), Some("proven"), "main proves it at three");
    assert_eq!(tb.get(&3).map(|v| v.0.as_str()), Some("proven"), "proof_number proves it at three");
    if let Some(v) = tb.get(&2) { assert_ne!(v.0, "proven", "not proven at two"); }
}

fn side_by_side(label: &str, fen: &str, lim: Limits) {
    let (a, b) = (ask(fen, &Assembly::main(), lim), ask(fen, &pn(), lim));
    let (ta, tb) = (end_turns(&a.trace), end_turns(&b.trace));
    println!("OBS 79.109 (c) {label}: positions opened by each turn of the end (asked to own moves -> positions)");
    println!("OBS 79.109 (c) {label}: main (by_bounds)   : {} | answer {:?} | {:.2} s", list(&ta), a.answer, a.seconds);
    println!("OBS 79.109 (c) {label}: with_proof_number  : {} | answer {:?} | {:.2} s", list(&tb), b.answer, b.seconds);
    let stop = |t: &DecisionTrace| t.decision.stop.clone();
    println!("OBS 79.109 (c) {label}: stop main {} | proof_number {}", stop(&a.trace), stop(&b.trace));
    assert!(tb.values().all(|v| v.4 == "proof_number") && ta.values().all(|v| v.4 == "by_bounds"), "each end is read by the kind its assembly names");
    assert!(!tb.is_empty() && !ta.is_empty(), "the end is asked");
}

#[test]
fn the_cost_on_record_8jp_rq() {
    let r = records_of(RECORD_FILE).unwrap().into_iter().find(|r| r.id == "8jpRQ").expect("the record is in the file");
    assert_eq!(r.fen, RECORD);
    side_by_side("8jpRQ", RECORD, Limits::default());
}

#[test]
fn the_cost_on_record_5d_ls3() {
    let r = records_of(UNIT_WON_FILE).unwrap().into_iter().find(|r| r.id == "5dLs3").expect("the record is in the file");
    side_by_side("5dLs3", &r.fen, Limits::default());
}
