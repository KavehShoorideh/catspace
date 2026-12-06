//! PLAN 79.83 STEP 4, THE TEST OF THE PROPERTY (SYSTEM_SPEC 11 blocks "The end of the game for us, forced within the limit, is answered before every other root", "A technique is a stretch of moves that ends nearer the goal", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 90, 85, 83, 68; piece: tactical reasoner). This file names the game (a test source).
//! THE PROPERTY: for every position of the dev set (`fixtures/ends_in_two_79_83.json`, 100 positions of an end for us in two own moves) the first step of the first stage's answer is a step after which the rules (the referee, here only: `end_in_two_print::referee_two`) have the end in one more own move against every legal reply, `Analysis::won` says so, and no record takes more than `PUZZLE_SECONDS`.
//! Run with a timeout and all cores: `timeout 900 cargo test --offline --release -p cs_decision --test end_in_two_79_83 -- --nocapture`. The count is printed as an OBS line and asserted at what is reached; a record that still fails is printed with its cause.
#[path = "../examples/end_in_two_print.rs"]
mod diag;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_tactics::limits::{Limits, PUZZLE_SECONDS};
use cs_tactics::roots::Given;
use diag::puzzle::driver::{given, judge, leader_kind, world};
use diag::puzzle::{records_of, ruled, GAME};
use rayon::prelude::*;

const DEV: &str = include_str!("fixtures/ends_in_two_79_83.json");

/// What the dev set reaches (the count of records whose first step is a forcing step by the rules with `won` said). Before plan 79.83 it was 0 of 100 (the first stage asked no stretch).
const REACHED: usize = 95;

#[test]
fn the_first_step_of_the_answer_forces_the_end_on_the_dev_set() {
    let recs = records_of(DEV).unwrap();
    assert_eq!(recs.len(), 100, "the dev set has 100 records");
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let lim = Limits::default();
    let out: Vec<diag::Diagnosis> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); diag::diagnose(&g, &st, &judge(GAME), leader, &gv, r, &lim) }).collect();
    let right = out.iter().filter(|d| d.ok).count();
    println!("OBS 79.83 property on the dev set: asked {}, the first step forces the end by the rules and won is said {}", out.len(), right);
    for d in out.iter().filter(|d| !d.ok) { println!("OBS 79.83 property fails: {} {} cause {} ({}); step {:?}, answer {}", d.id, d.fen, d.cause, d.sub, d.step, d.answer); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("OBS 79.83 property seconds a record (parallel): median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count());
    assert!(out.iter().all(|d| d.cause != "no_forcing_exists"), "every record has a forcing step by the rules");
    assert!(out.iter().all(|d| d.seconds <= PUZZLE_SECONDS), "no record takes more than the seconds a puzzle may take");
    assert!(right >= REACHED, "the count reached on the dev set: {right}, the floor {REACHED} (PLAN 79.92 (D): the seconds of a move can decide a count, so a count is asserted as a floor)");
}
