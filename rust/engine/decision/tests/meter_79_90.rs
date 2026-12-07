//! PLAN 79.90 THE METER, THE TEST OF THE PROPERTY (SYSTEM_SPEC 11 block "THE SHELL, ONE DESIGN" (7); ledger rows 96, 94, 87). This file names the game (a test source).
//! THE PROPERTY: with the meter ON, the answers of the four fixtures are those of `fixtures/answers_79_85.json` and the held lines are those of `fixtures/lines_79_100.txt` (79.100) (the same two checks as `answers_79_85` and `lines_79_88`, which run with the meter off); and the meter has seen the calls into the rules (its table is not empty).
//! Run with a timeout and all cores: `timeout 1800 cargo test --offline --release -p cs_decision --test meter_79_90 -- --nocapture`.
#[path = "../examples/answers_print.rs"]
mod answers;
#[path = "../examples/subgoal_drive_print.rs"]
mod print;
use answers::{answers_of_records, diff, rows_of_json, FIXTURES};
use print::{line_of, LINES};
use rayon::prelude::*;

/// (one test, the two parts one after the other: the switch is one flag for the process)
#[test]
fn with_the_meter_on_nothing_changes() { the_answers(); the_lines(); }

fn the_answers() {
    cs_rep::meter::on(true);
    let before = rows_of_json(include_str!("fixtures/answers_79_85.json"));
    let mut bad = vec![];
    for (name, text) in FIXTURES {
        let recs = answers::puzzle::records_of(text).unwrap();
        let rows: Vec<answers::Row> = recs.par_iter().map(|r| answers_of_records(std::slice::from_ref(r)).0.remove(0)).collect();
        let was = &before.iter().find(|(n, _)| n == name).expect("the fixture is in the answers file").1;
        let d = diff(name, was, &rows);
        println!("OBS 79.90 answers with the meter on {name}: records {}, differ {}", rows.len(), d.len());
        bad.extend(d);
    }
    rayon::broadcast(|_| cs_rep::meter::deposit());
    let t = cs_rep::meter::total();
    cs_rep::meter::on(false);
    println!("OBS 79.90 the meter saw {} calls into the game's rules", t.rule_calls());
    assert!(t.rule_calls() > 0, "the meter counted nothing while on");
    for l in &bad { println!("DIFFERS {l}"); }
    assert!(bad.is_empty(), "{} records differ", bad.len());
}

fn the_lines() {
    cs_rep::meter::on(true);
    let was: Vec<&str> = include_str!("fixtures/lines_79_100.txt").lines().collect();
    let held = [2usize, 3, 8, 9];
    let now: Vec<(usize, String)> = held.par_iter().map(|&i| { let (u, s, w) = LINES[i]; (i, line_of(u, s, w).0) }).collect();
    rayon::broadcast(|_| cs_rep::meter::deposit());
    let t = cs_rep::meter::total();
    cs_rep::meter::on(false);
    assert!(t.rule_calls() > 0, "the meter counted nothing while on");
    for (i, rec) in &now {
        println!("OBS 79.90 line {i} with the meter on: {}", if *rec == was[*i] { "the same" } else { "DIFFERS" });
        assert_eq!(*rec, was[*i], "line {i} differs");
    }
}
