//! PLAN 79.87 STEP 4, THE TEST OF THE PROPERTY ON EASY PUZZLES OF ANY KIND (SYSTEM_SPEC 11 blocks "The roots are made and read stage by stage from the stake down", "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 91, 90, 85, 73; piece: tactical reasoner). This file names the game (a test source).
//! THE PROPERTY: for every record of the dev set (`fixtures/easy_79_87.json`, 100 puzzles of any kind with a rating under 1300) the first step of the answer of `roots::analyse_staged` equals the record's first step or passes the REFEREE (`unit_won_print::referee_value`, plan 79.84's, reused, for this test only: the rules and the given worths). No record takes more than `PUZZLE_SECONDS`.
//! Run with a timeout and all cores: `timeout 1500 cargo test --offline --release -p cs_decision --test easy_79_87 -- --nocapture`. The count is printed as an OBS line and asserted at what is reached; a record that still fails is printed with its cause (the table of `gain_in_two_print`, which takes the set as its argument). Before plan 79.87 it was 85 of 100 (equal to the record's 73).
#[path = "../examples/gain_in_two_print.rs"]
mod diag;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_tactics::limits::{Limits, PUZZLE_SECONDS};
use cs_tactics::roots::Given;
use diag::unit::puzzle::driver::{given, judge, leader_kind, world};
use diag::unit::puzzle::{records_of, ruled, GAME};
use rayon::prelude::*;

const DEV: &str = include_str!("fixtures/easy_79_87.json");

/// What the dev set reaches. Before plan 79.87: 85 of 100.
const REACHED: usize = 97; // 96 before plan 79.89 (the answer by the key)

#[test]
fn the_first_step_of_the_answer_wins_or_equals_the_record_on_the_dev_set() {
    let recs = records_of(DEV).unwrap();
    assert_eq!(recs.len(), 100, "the dev set has 100 records");
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let lim = Limits::default();
    let out: Vec<diag::Row> = recs.par_iter().map(|r| { let g = ruled(); let (_, st) = world(GAME); diag::diagnose(&g, &st, &judge(GAME), leader, &gv, r, &diag::unit::solution_of(DEV, &r.id), &lim) }).collect();
    let right = out.iter().filter(|d| d.ok).count();
    println!("OBS 79.87 property on the dev set: asked {}, the first step equals the record or passes the referee {}", out.len(), right);
    for d in out.iter().filter(|d| !d.ok) { println!("OBS 79.87 property fails: {} {} cause {} ({}); step {:?}, answer {}", d.id, d.fen, d.cause, d.sub, d.step, d.answer); }
    let mut secs: Vec<f64> = out.iter().map(|d| d.seconds).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("OBS 79.87 property seconds a record (parallel): median {:.2}, most {:.2}; over {PUZZLE_SECONDS} s: {}", secs[secs.len() / 2], secs[secs.len() - 1], out.iter().filter(|d| d.seconds > PUZZLE_SECONDS).count());
    assert!(out.iter().all(|d| d.seconds <= PUZZLE_SECONDS), "no record takes more than the seconds a puzzle may take");
    assert!(right >= REACHED, "the count reached on the dev set: {right}, the floor {REACHED} (PLAN 79.92 (D): the seconds of a move can decide a count, so a count is asserted as a floor)");
}
