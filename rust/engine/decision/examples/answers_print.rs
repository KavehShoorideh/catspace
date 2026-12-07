//! PLAN 79.85 STEP 1, THE DIFFERENTIAL PRINT (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger rows 79, 87, 88, 89; piece: tactical reasoner, layer 4). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --offline --release -p cs_decision --example answers_print -- write <answers.json> [<times.txt>]   writes the answers of the four fixtures and prints the times
//!   cargo run --offline --release -p cs_decision --example answers_print -- check <answers.json> [<times.txt>]   asks the same records and prints every record whose answer differs from the file
//!   `FIXTURES` names the four fixture files; `answers_of(name, text) -> Vec<Row>` asks each record (`puzzle_print::ask_full`, a fresh `ruled()` a record, ONE core, the records one after another, so that times of two builds can be compared); a `Row` is the first step (before any late count), the kind of the verdict, the verdict's word and `won`; `rows_json`/`rows_of_json` write and read the file; `diff` lists the records that differ.
//!   OBS lines: the seconds of each fixture (records, median, most, sum), and the number of records the same and the list of those that differ.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_rep::serde_json::{self, Value};
use cs_tactics::limits::Limits;
use cs_tactics::roots::Given;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ask_full, records_of, ruled, GAME};

/// The four fixtures: the name in the answers file and the text of the file.
pub const FIXTURES: [(&str, &str); 4] = [
    ("ends_in_one_79_82", include_str!("../tests/fixtures/ends_in_one_79_82.json")),
    ("ends_in_two_79_83", include_str!("../tests/fixtures/ends_in_two_79_83.json")),
    ("unit_won_79_84", include_str!("../tests/fixtures/unit_won_79_84.json")),
    ("puzzle_79_81", include_str!("../tests/fixtures/puzzle_79_81.json")),
];

/// What the core said of one record, as the file holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row { pub id: String, pub step: String, pub kind: String, pub verdict: String, pub won: bool }

/// The answers of one fixture and the seconds each record took (one core, in order).
pub fn answers_of(text: &str) -> (Vec<Row>, Vec<f64>) { answers_of_records(&records_of(text).unwrap()) }

/// The same for records already read (the test asks them across the cores: an answer does not depend on the time it took).
pub fn answers_of_records(recs: &[puzzle::Record]) -> (Vec<Row>, Vec<f64>) {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let lim = Limits::default();
    let (mut rows, mut secs) = (vec![], vec![]);
    for r in recs {
        let g = ruled();
        let (_, st) = world(GAME);
        let a = ask_full(&g, &st, &judge(GAME), leader, &gv, r, &lim).0;
        rows.push(Row { id: a.id.clone(), step: a.raw_step.clone().unwrap_or_else(|| "-".into()), kind: a.raw_kind.to_string(), verdict: a.verdict.clone(), won: a.won });
        secs.push(a.seconds);
    }
    (rows, secs)
}

/// The file: an object of fixture name to a list of rows.
pub fn rows_json(all: &[(String, Vec<Row>)]) -> String {
    let mut s = String::from("{\n");
    for (i, (name, rows)) in all.iter().enumerate() {
        s.push_str(&format!(" \"{name}\": [\n"));
        for (j, r) in rows.iter().enumerate() {
            s.push_str(&format!("  {{\"id\": {}, \"step\": {}, \"kind\": {}, \"verdict\": {}, \"won\": {}}}{}\n", Value::from(r.id.clone()), Value::from(r.step.clone()), Value::from(r.kind.clone()), Value::from(r.verdict.clone()), r.won, if j + 1 < rows.len() { "," } else { "" }));
        }
        s.push_str(&format!(" ]{}\n", if i + 1 < all.len() { "," } else { "" }));
    }
    s.push_str("}\n");
    s
}

pub fn rows_of_json(text: &str) -> Vec<(String, Vec<Row>)> {
    let v: Value = serde_json::from_str(text).unwrap();
    v.as_object().unwrap().iter().map(|(name, list)| {
        let rows = list.as_array().unwrap().iter().map(|r| { let t = |k: &str| r[k].as_str().unwrap().to_string(); Row { id: t("id"), step: t("step"), kind: t("kind"), verdict: t("verdict"), won: r["won"].as_bool().unwrap() } }).collect();
        (name.clone(), rows)
    }).collect()
}

/// The records of `now` that differ from `before` (the same fixture, the same order): a line each.
pub fn diff(name: &str, before: &[Row], now: &[Row]) -> Vec<String> {
    let mut out = vec![];
    if before.len() != now.len() { out.push(format!("{name}: {} records before, {} now", before.len(), now.len())); }
    for (b, n) in before.iter().zip(now.iter()) { if b != n { out.push(format!("{name} {}: before {:?}, now {:?}", b.id, b, n)); } }
    out
}

/// The seconds of one fixture: records, median, most, sum.
pub fn times_line(name: &str, secs: &[f64]) -> String {
    let mut s = secs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!("OBS 79.85 seconds {name} (one core, in order): records {}, median {:.2}, most {:.2}, sum {:.1}", s.len(), s[s.len() / 2], s[s.len() - 1], s.iter().sum::<f64>())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(mode), Some(path)) = (args.first(), args.get(1)) else { eprintln!("usage: answers_print write|check <answers.json> [<times.txt>] [--only <fixture>] [--ids a,b] [--repeat N] [--meter]  (--ids and --repeat for a profile; --meter prints the table by layer, plan 79.90)"); return; };
    let metered = cs_rep::meter::args_on(&args);
    // PLAN 79.103: `--searcher first_proof|by_bounds` (the default is the kind the decision uses)
    if let Some(x) = args.iter().position(|a| a == "--searcher").and_then(|i| args.get(i + 1)) { match cs_tactics::subgoal::shell::SearcherKind::parse(x) { Some(k) => puzzle::set_searcher(k), None => { eprintln!("--searcher is first_proof or by_bounds"); return; } } }
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).cloned();
    let ids: Option<Vec<String>> = args.iter().position(|a| a == "--ids").and_then(|i| args.get(i + 1)).map(|x| x.split(',').map(|y| y.to_string()).collect());
    let repeat: usize = args.iter().position(|a| a == "--repeat").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(1);
    let times_path = args.get(2).filter(|a| !a.starts_with("--")).cloned();
    let before = if mode == "check" { Some(rows_of_json(&std::fs::read_to_string(path).expect("the answers file"))) } else { None };
    let (mut all, mut lines, mut per_record, mut differing) = (vec![], vec![], vec![], 0usize);
    let mut same = 0usize;
    for (name, text) in FIXTURES {
        if only.as_ref().is_some_and(|o| o != name) { continue; }
        let mut recs = records_of(text).unwrap();
        if let Some(ids) = &ids { recs.retain(|r| ids.iter().any(|i| *i == r.id)); }
        let (mut rows, mut secs) = (vec![], vec![]);
        for _ in 0..repeat { let (r, t) = answers_of_records(&recs); rows = r; secs.extend(t); }
        lines.push(times_line(name, &secs));
        println!("{}", lines.last().unwrap());
        for (r, t) in rows.iter().zip(secs.iter()) { per_record.push(format!("{name} {} {:.3}", r.id, t)); }
        if let Some(b) = &before {
            let bb = b.iter().find(|(n, _)| n == name).map(|(_, r)| r.clone()).unwrap_or_default();
            let d = diff(name, &bb, &rows);
            same += rows.len().saturating_sub(d.len());
            differing += d.len();
            for l in d { println!("DIFFERS {l}"); }
        }
        all.push((name.to_string(), rows));
    }
    if before.is_some() { println!("OBS 79.85 differential: records the same {same}, records that differ {differing}"); }
    if mode == "write" { std::fs::write(path, rows_json(&all)).unwrap(); println!("OBS 79.85 answers written to {path}"); }
    if metered { cs_rep::meter::print_total(all.iter().map(|(_, r)| r.len() as u64).sum::<u64>() * repeat as u64, None); }
    if let Some(tp) = times_path { let mut t = lines.join("\n"); t.push('\n'); t.push_str(&per_record.join("\n")); t.push('\n'); std::fs::write(tp, t).unwrap(); }
}
