//! PLAN 79.101, THE DRIVER OF THE BENCH (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105, 104, 103, 98; piece: tactical reasoner, layer 4, the measuring side). A printing driver, a MEASURE: nothing in the reasoning reads what it writes. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --release -p cs_decision --example bench_print -- record <set file> <first> <count> <out dir> [--weight on|off] [--k N]
//!   Reads the records `first .. first + count` of a puzzle set file (the same file and the same door as `puzzle_print`: `puzzle_print::ask_full` is called, there is no second door), in parallel over all cores, each position WHOLE (`Limits::whole_reading`: nothing ends the reading early; at most `limits::BENCH_NODES` items opened by one reading (one arena of the decision), at most `limits::BENCH_SECONDS` seconds for the position), and writes one JSON file per position, `<out dir>/<id>.json`, in the form written in the head of `subgoal/bench.rs`. `--weight off` reads it with `Limits::weight_orders` off (for the check that the saved tree does not depend on the order of the reading). Prints one OBS line a position and a summary.
//!   Which marks are the answer's (`bench::settle_answer`) is read here from the verdict of the analysis the decision returned: a stretch settled (`drop`) is a PROOF, a whole plan or a holding step an ESTIMATE, else none. Whether the first step equals the set's answer is compared here, after the reading; the recorder does not know it.
//!   Called by the main agent and the builder; read by `scripts/bench_score.py`.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_game::placed::Placed;
use cs_rep::serde_json::{json, Value};
use cs_tactics::limits::{Limits, BENCH_NODES, BENCH_SECONDS};
use cs_tactics::roots::Given;
use cs_tactics::subgoal::bench::{self, Answer};
use cs_tactics::subgoal::Verdict;
use puzzle::driver::{given, judge, leader_kind, world, GAME};
use puzzle::{records_of, ruled};
use rayon::prelude::*;

/// What one position gave: the line to print and the numbers of the summary.
struct Done { line: String, whole: bool, settled: &'static str, made: usize, opened: u64, left: u64, seconds: f64 }

fn one(rec: &puzzle::Record, leader: u8, gv: &Given, lim: &Limits, out: &std::path::Path) -> Done {
    let g = ruled();
    let (_, st) = world(GAME);
    bench::reset();
    let t0 = std::time::Instant::now();
    let (ans, full) = puzzle::ask_full(&g, &st, &judge(GAME), leader, gv, rec, lim);
    let seconds = t0.elapsed().as_secs_f64();
    let mut items = bench::take();
    let (opened, left) = (bench::opened_total(), bench::left_unread());
    let whole = !items.is_empty() && left == 0 && seconds < BENCH_SECONDS;
    let (how, chosen) = match &full {
        Some(f) => {
            let an = &f.analysis;
            let verdict = an.shown.iter().find(|t| !t.plan.is_empty()).map(|t| &t.verdict);
            let how = match verdict { Some(Verdict::Drop { .. }) => Answer::Proof, Some(Verdict::Hold { .. }) => Answer::Hold, Some(v) if v.said() => Answer::Plan, _ => Answer::None };
            (how, an.bench_reading)
        }
        None => (Answer::None, None),
    };
    bench::settle_answer(&mut items, chosen, how);
    let right = ans.raw_step.as_ref().is_some_and(|x| rec.answer.len() >= 4 && rec.answer[..4] == x[..]);
    let on_answer = items.iter().filter(|i| i.on_answer).count();
    let doc: Value = json!({ "id": rec.id, "whole": whole, "settled": how.settled(), "answer_right": right, "opened": opened, "left": left, "chosen_reading": chosen, "seconds": seconds, "items": items.iter().map(|i| i.json()).collect::<Vec<_>>() });
    std::fs::write(out.join(format!("{}.json", rec.id)), cs_rep::serde_json::to_string(&doc).expect("json")).expect("the position's file");
    let line = format!("OBS 79.101 bench: {} | whole {} | settled {} | first step right {} | items made {} | items opened {} | items left unread {} | items on the answer {} | {:.2} s", rec.id, whole, how.settled(), right, items.len(), opened, left, on_answer, seconds);
    Done { line, whole, settled: how.settled(), made: items.len(), opened, left, seconds }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) != Some("record") || args.len() < 5 { eprintln!("usage: bench_print record <set file> <first> <count> <out dir> [--weight on|off] [--k N]"); return; }
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    // PLAN 79.104: `--assembly <name>` and `--with <door>=<kind>` (the default is `main`)
    match puzzle::assembly_from_args(&args) { Ok(a) => puzzle::set_assembly(a), Err(e) => { eprintln!("{e}"); return; } }
    let (first, count): (usize, usize) = (args[2].parse().expect("first"), args[3].parse().expect("count"));
    let out = std::path::PathBuf::from(&args[4]);
    std::fs::create_dir_all(&out).expect("the out dir");
    let text = std::fs::read_to_string(&args[1]).expect("the puzzle file");
    let recs: Vec<puzzle::Record> = records_of(&text).expect("records").into_iter().skip(first).take(count).collect();
    let k: u32 = flag("--k").and_then(|x| x.parse().ok()).unwrap_or(Limits::default().k);
    let weight = flag("--weight").map(|x| x != "off").unwrap_or(true);
    // the whole reading's limits: the budgets of every kind are the bound of the mode (`BENCH_NODES`), the seconds of the move are `BENCH_SECONDS`
    let lim = Limits { k, whole_reading: true, nodes: BENCH_NODES, stretch_nodes: BENCH_NODES, win_nodes: BENCH_NODES, gain_nodes: BENCH_NODES, move_seconds: BENCH_SECONDS, weight_orders: weight, ..Limits::default() };
    let t0 = std::time::Instant::now();
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    println!("OBS 79.101 bench: weight {}; BENCH_NODES {} items; BENCH_SECONDS {} s; positions {}", if weight { "on" } else { "off" }, BENCH_NODES, BENCH_SECONDS, recs.len());
    let done: Vec<Done> = recs.par_iter().map(|r| one(r, leader, &gv, &lim, &out)).collect();
    for d in &done { println!("{}", d.line); }
    let n = done.len();
    let whole = done.iter().filter(|d| d.whole).count();
    println!("OBS 79.101 bench summary: positions {n}; read whole {whole}; not read whole {}; settled by proof {}; settled by estimate {}; items made {}; items opened {}; items left unread {}; position seconds at most {:.2} s; {:.1} s wall (parallel over the positions)",
        n - whole, done.iter().filter(|d| d.settled == "proof").count(), done.iter().filter(|d| d.settled == "estimate").count(), done.iter().map(|d| d.made).sum::<usize>(), done.iter().map(|d| d.opened).sum::<u64>(), done.iter().map(|d| d.left).sum::<u64>(), done.iter().map(|d| d.seconds).fold(0.0, f64::max), t0.elapsed().as_secs_f64());
}
