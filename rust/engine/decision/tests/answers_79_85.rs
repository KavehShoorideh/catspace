//! PLAN 79.85 STEP 4, THE TEST OF THE PROPERTY (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 79, 87, 88, 89; piece: tactical reasoner). This file names the game (a test source).
//! THE PROPERTY: for every record of the four fixtures (`ends_in_one_79_82`, `ends_in_two_79_83`, `unit_won_79_84`, `puzzle_79_81`) the first step, the kind and word of the verdict and `won` are those of `fixtures/answers_79_85.json`, written BEFORE any change of the engine in plan 79.85 by `examples/answers_print.rs write`.
//! Run with a timeout and all cores: `timeout 1800 cargo test --offline --release -p cs_decision --test answers_79_85 -- --nocapture`.
#[path = "../examples/answers_print.rs"]
mod answers;
use answers::{answers_of_records, diff, rows_of_json, FIXTURES};
use rayon::prelude::*;

/// PLAN 79.103: the answers are those of the file for BOTH kept assemblies (`before_79_103`, then `main`; PLAN 79.104): the first-proof kind reproduces them unchanged (plan 79.103 check (iv)), and the kind by bounds, the one used, gives the same first steps on these 303 records (none changed; the file stays as it was written).
#[test]
fn the_answers_of_the_four_fixtures_are_those_written_before_the_change() {
    let before = rows_of_json(include_str!("fixtures/answers_79_85.json"));
    let mut bad = vec![];
    for kind in [cs_tactics::assembly::Assembly::named("before_79_103").unwrap(), cs_tactics::assembly::Assembly::main()] {
        answers::puzzle::set_assembly(kind.clone());
        for (name, text) in FIXTURES {
            let recs = answers::puzzle::records_of(text).unwrap();
            let rows: Vec<answers::Row> = recs.par_iter().map(|r| answers_of_records(std::slice::from_ref(r)).0.remove(0)).collect();
            let was = &before.iter().find(|(n, _)| n == name).expect("the fixture is in the answers file").1;
            let d = diff(name, was, &rows);
            println!("OBS 79.85 answers {name} ({}): records {}, differ {}", kind.name(), rows.len(), d.len());
            bad.extend(d.into_iter().map(|l| format!("({}) {l}", kind.name())));
        }
    }
    for l in &bad { println!("DIFFERS {l}"); }
    assert!(bad.is_empty(), "{} records differ", bad.len());
}
