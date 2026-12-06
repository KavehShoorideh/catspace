//! PLAN 79.82 STEP 3, THE TEST OF THE PROPERTY (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN" and the blocks on the end picture and the roots; ledger rows 68, 69, 73; piece: tactical reasoner). This file names the game (a test source).
//! THE PROPERTY: for every position of the dev set (`fixtures/ends_in_one_79_82.json`, 100 positions where the rules declare an end for us in one own move) the first step of the analysis's answer is such a move. The rules are the referee here only (`end_in_one_print::referee`); the analysis never asks them what ends the game.
//! Run with a timeout and all cores: `timeout 900 cargo test --offline --release -p cs_decision --test end_in_one_79_82 -- --nocapture`. The count is printed as an OBS line and asserted at what is reached; a record that still fails is printed with its cause.
#[path = "../examples/end_in_one_print.rs"]
mod diag;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::limits::Limits;
use cs_tactics::roots::Given;
use diag::puzzle::driver::{given, judge, leader_kind, world};
use diag::puzzle::{records_of, ruled, GAME};
use rayon::prelude::*;

const DEV: &str = include_str!("fixtures/ends_in_one_79_82.json");

/// What the dev set reaches (the count of records whose first step is an end by the rules).
const REACHED: usize = 100;

#[test]
fn the_first_step_of_the_answer_is_an_end_by_the_rules_on_the_dev_set() {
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
    println!("OBS 79.82 property on the dev set: asked {}, the first step is an end by the rules {}", out.len(), right);
    for d in out.iter().filter(|d| !d.ok) { println!("OBS 79.82 property fails: {} {} cause {} ({}); step {:?}, answer {}", d.id, d.fen, d.cause, d.sub, d.step, d.answer); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("OBS 79.82 property seconds a record: median {:.2}, most {:.2}", secs[secs.len() / 2], secs[secs.len() - 1]);
    assert!(out.iter().all(|d| d.cause != "no_end_exists"), "every record has an ending step by the rules");
    assert!(right >= REACHED, "the count reached on the dev set: {right}, the floor {REACHED} (PLAN 79.92 (D): the seconds of a move can decide a count, so a count is asserted as a floor)");
}
