//! PLAN 79.106, THE GOALS TAKE TURNS, STEP (a): A TURN PAYS ONLY FOR WHAT IS NEW (SYSTEM_SPEC 11 block "The goals take turns: each is carried a little further in its turn, a turn pays only for what is new, and a goal is dropped by its bounds"; ledger row 111; piece: tactical reasoner). A test file: it names the game (allowed here).
//! CHECKS: (a) SAMENESS: on records of the held fixtures, with `Limits::continue_reading` on and off (the clock off, so that no reading is ended by the seconds) the answer, and for every search the goal, the count of own moves it was asked to, the verdict, the step returned and every first step it tried with its net and bounds, are the same; the test holds that some decision continued a reading, so that the sameness is about something. (b) THE SAVING: on record 8jpRQ the turns of the end of the game after the first open fewer positions together with the switch on than off, and the first turn opens the same. (c) A position made, a line closed by the count at two own moves and forced at three: the continued reading proves it and opens only below what the count had closed (fewer positions than the reading from the start).
//! Run: `timeout 3000 cargo test --offline --release -p cs_decision --test continue_79_106 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::Assembly;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Given, Params};
use cs_tactics::subgoal::record::{DecisionTrace, SearchRecord};
use cs_tactics::subgoal::shell::{Gathering, Rows};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};

const RECORD_FILE: &str = include_str!("fixtures/record_79_102.json");
/// 8jpRQ of the kept draw (the end of the game is read at two, three and four own moves).
const RECORD: &str = "6k1/pp4pp/8/1qp5/2pPpP1b/7P/PPQKB3/5r2 w - - 0 26";

/// What a decision gave: the answer as a step name and its trace.
struct Asked { answer: Option<String>, trace: DecisionTrace }

fn ask(fen: &str, lim: Limits) -> Asked {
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
    let an = decide_through_assembly(&Assembly::main(), &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), Gathering::On(&mut rows), &|d| d);
    let answer = an.decision.answer.as_ref().map(|c| format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]));
    Asked { answer, trace: an.decision.trace.expect("gathering on makes a trace") }
}

/// The limits of the comparison: the clock off (no reading is ended by the move's seconds), the switch as said.
fn lim(on: bool) -> Limits { Limits { continue_reading: on, move_seconds: f64::INFINITY, ..Limits::default() } }

/// Everything of a search that the sameness is about (not the count of positions it opened, nor whether it continued).
fn same_of(s: &SearchRecord) -> String {
    let tried: Vec<String> = s.tried.iter().map(|t| format!("{}:{}:{:?}:{:?}:{:?}:{}", t.first_step, t.became.word(), t.net, t.bounds.as_ref().map(|b| (b.least_net, b.least.win.to_bits(), b.least.draw.to_bits(), b.most.win.to_bits())), t.own_moves, t.returned)).collect();
    format!("{} | to {} | {} | {:?} | {}", s.goal, s.asked_to, s.verdict.word(), s.returned, tried.join(" ; "))
}

/// The positions each asking of the end of the game opened, in the order asked: (asked to, opened, continued).
fn end_turns(t: &DecisionTrace) -> Vec<(u32, u64, bool)> { t.searches.iter().filter(|s| s.goal.starts_with("End")).map(|s| (s.asked_to, s.opened, s.continued)).collect() }

#[test]
fn a_continued_reading_answers_as_a_reading_from_the_start_does() {
    let mut cases: Vec<(String, String)> = vec![("8jpRQ".into(), RECORD.into())];
    for (name, text) in [("ends_in_two", include_str!("fixtures/ends_in_two_79_83.json")), ("unit_won", include_str!("fixtures/unit_won_79_84.json")), ("gain_in_two", include_str!("fixtures/gain_in_two_79_86.json")), ("easy", include_str!("fixtures/easy_79_87.json"))] {
        // the sample, and two records whose end is asked deeper twice within the budget (found by looking at the first print of this test)
        for r in records_of(text).unwrap().into_iter().enumerate().filter(|(i, r)| (i % 19 == 0 && *i < 57) || (name == "unit_won" && (r.id == "lujk8" || r.id == "exAuz"))).map(|x| x.1) { cases.push((format!("{name}/{}", r.id), r.fen)); }
    }
    let (mut continued, mut budget_spent, mut differ) = (0usize, 0usize, vec![]);
    for (id, fen) in &cases {
        let (on, off) = (ask(fen, lim(true)), ask(fen, lim(false)));
        // a turn that spent its budget of positions reads a different part of the tree whether it was continued or not (the budget is the turn's own): the sameness is asked where no turn did
        let spent = |t: &DecisionTrace| t.searches.iter().any(|s| s.goal.starts_with("End") && s.opened >= Limits::default().win_nodes);
        if spent(&on.trace) || spent(&off.trace) { budget_spent += 1; println!("OBS 79.106 (a) {id}: a turn spent its budget of positions (on {:?} off {:?}); not compared", end_turns(&on.trace), end_turns(&off.trace)); continue; }
        if on.trace.searches.iter().any(|s| s.continued) { continued += 1; }
        let (a, b): (Vec<String>, Vec<String>) = (on.trace.searches.iter().map(same_of).collect(), off.trace.searches.iter().map(same_of).collect());
        if on.answer != off.answer || a != b { differ.push(format!("{id}: on {:?} off {:?}\n   on : {:?}\n   off: {:?}", on.answer, off.answer, a, b)); }
        if on.trace.searches.iter().any(|s| s.continued) { println!("OBS 79.106 (a) {id}: continued; end turns on {:?} off {:?}", end_turns(&on.trace), end_turns(&off.trace)); }
    }
    println!("OBS 79.106 (a) {} decisions asked, {} not compared (a turn spent its budget), {} of the compared continued a reading, {} differ", cases.len(), budget_spent, continued, differ.len());
    for d in &differ { println!("DIFF {d}"); }
    assert!(continued >= 1, "some decision continued a reading");
    assert!(differ.is_empty(), "the answer and every search are the same with the switch on and off");
}

#[test]
fn on_record_8jp_rq_the_turns_after_the_first_open_fewer_positions_together() {
    let (on, off) = (ask(RECORD, lim(true)), ask(RECORD, lim(false)));
    let (a, b) = (end_turns(&on.trace), end_turns(&off.trace));
    println!("OBS 79.106 (b) the end of the game, asked to (own moves) -> positions opened, switch ON : {:?}", a);
    println!("OBS 79.106 (b) the end of the game, asked to (own moves) -> positions opened, switch OFF: {:?}", b);
    assert!(a.len() >= 3 && a.len() == b.len(), "the end is asked three times or more, in the same order");
    assert_eq!(a.iter().map(|x| x.0).collect::<Vec<_>>(), b.iter().map(|x| x.0).collect::<Vec<_>>(), "asked to the same counts");
    assert_eq!(a[0].1, b[0].1, "the first turn opens the same");
    assert!(!a[0].2 && a[1..].iter().all(|x| x.2) && b.iter().all(|x| !x.2), "the later turns continue with the switch on, none with it off");
    let (later_on, later_off): (u64, u64) = (a[1..].iter().map(|x| x.1).sum(), b[1..].iter().map(|x| x.1).sum());
    println!("OBS 79.106 (b) positions opened by the turns after the first: ON {later_on}, OFF {later_off}");
    assert!(later_on < later_off, "the continued turns together open fewer");
    assert_eq!(on.answer, off.answer, "the answer is the same");
}

#[test]
fn the_switch_off_makes_every_asking_a_reading_from_the_start() {
    let off = ask(RECORD, lim(false));
    assert!(off.trace.searches.iter().all(|s| !s.continued), "no search continued a reading with the switch off");
    assert!(Limits::default().continue_reading, "the switch is on by default");
}

/// A position made for check (c): a rook and a king against a king, the mate forced in three own moves and not in two (found by a brute search outside the engine, and read here by the engine as a position of its own).
const MATE_IN_THREE: &str = "4R3/8/8/8/4K3/7k/8/8 w - - 0 1";

#[test]
fn a_line_closed_by_the_count_at_two_is_proven_at_three_by_opening_only_below_what_the_count_closed() {
    let (on, off) = (ask(MATE_IN_THREE, lim(true)), ask(MATE_IN_THREE, lim(false)));
    let (a, b) = (end_turns(&on.trace), end_turns(&off.trace));
    let verdicts = |t: &DecisionTrace| t.searches.iter().filter(|s| s.goal.starts_with("End")).map(|s| s.verdict.word().to_string()).collect::<Vec<_>>();
    println!("OBS 79.106 (c) asked to (own moves) -> positions opened, switch ON : {:?}, verdicts {:?}, answer {:?}", a, verdicts(&on.trace), on.answer);
    println!("OBS 79.106 (c) asked to (own moves) -> positions opened, switch OFF: {:?}, verdicts {:?}, answer {:?}", b, verdicts(&off.trace), off.answer);
    assert_eq!(a.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 3], "asked at two and then at three own moves");
    assert_eq!(verdicts(&on.trace), vec!["unread".to_string(), "proven".to_string()], "closed by the count at two, proven at three");
    assert_eq!(verdicts(&on.trace), verdicts(&off.trace));
    assert!(a[1].2 && !b[1].2, "the third own move continues the reading with the switch on only");
    assert!(a[1].1 < a[0].1, "it opens less than the first turn opened: only below what the count had closed");
    assert!(a[1].1 < b[1].1, "and less than the reading from the start at three");
    assert_eq!(on.answer, off.answer, "the proven first step is the same");
    assert_eq!(on.trace.searches.iter().map(same_of).collect::<Vec<_>>(), off.trace.searches.iter().map(same_of).collect::<Vec<_>>());
}

/// Candidate positions for check (c), looked at by `--ignored`: where does a made position's end turn from unread to proven.
#[test]
#[ignore]
fn scan_candidates_for_the_made_position() {
    for fen in std::env::var("CANDIDATES").unwrap_or_default().split(';').filter(|f| !f.is_empty()) {
        let on = ask(fen, lim(true));
        println!("OBS scan {fen}: answer {:?}; end turns {:?}; verdicts {:?}", on.answer, end_turns(&on.trace), on.trace.searches.iter().filter(|s| s.goal.starts_with("End")).map(|s| s.verdict.word()).collect::<Vec<_>>());
    }
}
