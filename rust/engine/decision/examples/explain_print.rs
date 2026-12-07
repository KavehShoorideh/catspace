//! PLAN 79.89 (d), PLAN 79.93 (d), PLAN 79.102: THE EXPLANATION PRINT (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output that can be printed", "The answer comes out of the key"; ledger rows 106, 92, 93, 100; piece: tactical reasoner). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --release -p cs_decision --example explain_print -- <file.json> <id> [<id> ...] [--json] [--all] [--seconds x] [--first n] [--first-gain n] [--lines on] [--aside on] [--weight on] [--whole on]
//!   For each record id of the file: the position and the answer of the file, then the STANDARD RECORD of each piece of the decision (`cs_tactics::subgoal::record::DecisionTrace`, made by the pieces where the gathering switch is on, and printed here from that one value, nothing twice): (1) THE WORTH (what it read of the state now and what it gave), (2) THE PROPOSALS by key (each kind of goal with its nearness, gain, chance, key, the order it was read in), (3) THE SEARCHES (for each proposal read: the verdict, the step returned and EVERY first step tried with what became of it, why, its worst line, own moves and positions opened), (4) THE DECISION (every candidate with the goals it serves, the state it leaves, their answer after it, its mixture; the choice, the next best, why it stopped, the seconds). `--json` writes the `DecisionTrace` as JSON instead. `--all`: a decider for which it is never enough, so that every proposal is read.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::ledger::Judge;
use cs_tactics::roots::{decide_through, end_maker, Candidate, Chosen, Doors, Given, Held, Params, StepRow};
use cs_tactics::subgoal::shell::{At, Decider, Gathering, Outcomes, Rows, Spent, Standing, Unread};
use cs_tactics::subgoal::Stretching;
use cs_tactics::subgoal::record::DecisionTrace;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};

/// `--all`: a decider for which it is never enough, so that every proposal is read and every step stands with its numbers (it chooses as the standard one does): what the print shows beside what the standard decider read.
struct NeverEnough<'d, G: Game + Placed, J: Judge>(Box<dyn Decider<G, J> + 'd>);
impl<'d, G: Game + Placed, J: Judge> Decider<G, J> for NeverEnough<'d, G, J> {
    fn name(&self) -> &'static str { "never_enough" }
    fn standing(&self, cands: &[Candidate], theirs: &[Option<Vec<Held>>]) -> Standing { self.0.standing(cands, theirs) }
    fn choose(&self, at: &At<G, J>, mem: &mut cs_rep::working::WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> Chosen { self.0.choose(at, mem, cands, theirs) }
    fn enough(&self, _standing: &Standing, unread: Unread, _spent: &Spent) -> bool { unread == Unread::None }
}

type JudgeT = cs_tactics::ledger::Worth;
fn d_std<'d, 'p>(d: Doors<'d, 'p, puzzle::R, JudgeT>) -> Doors<'d, 'p, puzzle::R, JudgeT> { d }
fn d_all<'d, 'p>(d: Doors<'d, 'p, puzzle::R, JudgeT>) -> Doors<'d, 'p, puzzle::R, JudgeT> { Doors { decider: Box::new(NeverEnough(d.decider)), ..d } }

fn three(o: &Option<Outcomes>) -> String { match o { Some(o) => format!("win {:.3} draw {:.3} loss {:.3} (score {:.3})", o.win, o.draw, o.loss, o.score()), None => "not had (the worth is unanswered)".into() } }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(file) = args.first() else { eprintln!("usage: explain_print <file.json> <id> ..."); return; };
    let recs = records_of(&std::fs::read_to_string(file).expect("the file")).expect("records");
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let num = |name: &str| -> Option<f64> { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()) };
    // `--seconds x` the seconds of the move (`Limits::move_seconds`); `--first n` the own moves the first asking of the end and of a gain reads to (the proposer then offers it deeper)
    let lim = Limits { move_seconds: num("--seconds").unwrap_or(Limits::default().move_seconds), win_first: num("--first").map(|x| x as u32).unwrap_or(Limits::default().win_first), gain_first: num("--first-gain").or(num("--first")).map(|x| x as u32).unwrap_or(Limits::default().gain_first), lines_first: args.iter().position(|a| a == "--lines").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on"), aside_between: args.iter().position(|a| a == "--aside").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on"), whole_reading: args.iter().position(|a| a == "--whole").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on"), weight_orders: args.iter().position(|a| a == "--weight").and_then(|i| args.get(i + 1)).map_or(Limits::default().weight_orders, |x| x == "on"), ..Limits::default() };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let places = g.place_names();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let (count, source) = w.fitted_on();
    println!("OBS 79.93 the table `Worth` reads (by_units): fitted on {count} positions; {source}");
    for id in args[1..].iter().filter(|a| !a.starts_with("--") && a.parse::<f64>().is_err()) {
        let Some(rec) = recs.iter().find(|r| &r.id == id) else { println!("no record {id}"); continue };
        let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { continue };
        let s = game.initial();
        let Some(asker) = g.mover(&s) else { continue };
        println!("=== {} | {} | the file's answer {}", rec.id, rec.fen, rec.answer);
        let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
        let end_at = end_maker(&g, &st, asker, leader, &p, &j);
        let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        let mut mem = WorkingMemory::new();
        let t0 = std::time::Instant::now();
        let all = args.iter().any(|a| a == "--all");
        let json = args.iter().any(|a| a == "--json");
        let mut rows = Rows::default();
        let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &w, lim, &mut mem, if std::env::var("NOSTRETCH").is_ok() { None } else { Some(&setup) }, Gathering::On(&mut rows), if all { &d_all } else { &d_std });
        let Some(trace) = &an.decision.trace else { println!("no record was made (the pieces gave none)"); continue };
        if json { println!("{}", cs_rep::serde_json::json!({"id": rec.id, "fen": rec.fen, "file_answer": rec.answer, "trace": trace.to_json()})); continue; }
        println!("read in {:.2} s", t0.elapsed().as_secs_f64());
        show(trace, &lim);
    }
}

fn o3(o: &Option<Outcomes>) -> String { match o { Some(o) => format!("{:.3} | {:.3} | {:.3}", o.win, o.draw, o.loss), None => "- | - | -".into() } }
fn f3(x: Option<f64>) -> String { x.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()) }

/// The four blocks of the record, in order. Every number carries its unit in the column head.
fn show(t: &DecisionTrace, lim: &Limits) {
    println!("1. THE WORTH (`{}`): what it read of the state and what it gave", t.worth_now.name);
    println!("   state asked of | what it read (units of each kind, ours v theirs; count) | win (chance 0..1) | draw (chance 0..1) | loss (chance 0..1) | score (0..1)");
    println!("   {} | {} | {} | {}{}", t.worth_now.asked_of, if t.worth_now.counts.is_empty() { "(not said)" } else { &t.worth_now.counts }, o3(&t.worth_now.outcomes), f3(t.worth_now.score), t.worth_now.gap.as_ref().map(|u| format!(" | gap: {u}")).unwrap_or_default());
    println!("2. THE PROPOSALS, by key (key = gain x chance / single moves; read as = the order the loop took it in)");
    println!("   goal | whose | by | near (own moves) | single moves (count) | gain (score 0..1) | chance (0..1) | key (score per single move) | read as (order) | asked to (own moves)");
    let mut ps: Vec<&cs_tactics::subgoal::record::ProposalRecord> = t.proposals.iter().collect();
    ps.sort_by(|a, b| b.key.partial_cmp(&a.key).unwrap_or(std::cmp::Ordering::Equal));
    for p in ps { println!("   {} | {} | {} | {} | {} | {} | {} | {} | {} | {}", p.goal, if p.ours { "ours" } else { "theirs" }, p.by, p.near_own_moves, p.single_moves, f3(p.gain), f3(p.chance), p.key.map(|k| format!("{k:.4}")).unwrap_or_else(|| "-".into()), p.read_as.map(|n| n.to_string()).unwrap_or_else(|| "not read".into()), p.asked_to); }
    println!("3. THE SEARCHES: {} answers, in the order given", t.searches.len());
    for (i, s) in t.searches.iter().enumerate() {
        println!("   search {}: {} | asked to {} own moves | verdict: {} | returned to the decider: {}", i + 1, s.goal, s.asked_to, s.verdict.word(), s.returned.clone().unwrap_or_else(|| "none".into()));
        if s.tried.is_empty() { println!("      no first step was listed"); continue; }
        println!("      first step | toward (place) | became | worst line | net gain (given worth units) | left: win | draw | loss (chance 0..1) | own moves (count) | positions opened (count) | returned | why");
        for x in &s.tried { println!("      {} | {} | {} | {} | {} | {} | {} | {} | {} | {}", x.first_step, if x.toward.is_empty() { "-" } else { &x.toward }, x.became.word(), x.worst, x.net.map(|n| n.to_string()).unwrap_or_else(|| "-".into()), o3(&x.left), x.own_moves.map(|n| n.to_string()).unwrap_or_else(|| "-".into()), x.positions_opened, if x.returned { "YES" } else { "no" }, x.why); }
    }
    println!("4. THE DECISION");
    println!("   candidate step | serves goals of ours (outlook) | state left asked of | left: win | draw | loss (chance 0..1) | p our end (chance 0..1) | q their end (chance 0..1) | their goals after it (outlook, chance 0..1) | mixture: win | draw | loss (chance 0..1) | score (0..1)");
    for c in &t.decision.candidates { println!("   {} | {} | {} | {} | {:.3} | {:.3}{} | {} | {} | {}", c.step, if c.from_goals.is_empty() { "-".to_string() } else { c.from_goals.join("; ") }, c.left_asked_of, o3(&c.left), c.p, c.q, if c.q_read { "" } else { " (not read)" }, if c.their_goals.is_empty() { "-".to_string() } else { c.their_goals.join("; ") }, o3(&c.outcomes), f3(c.score)); }
    println!("   CHOSEN {} | NEXT BEST {} | STOP: {} | {:.2} s of the move's {} s", t.decision.chosen.clone().unwrap_or_else(|| "none".into()), t.decision.next_best.clone().unwrap_or_else(|| "none".into()), t.decision.stop, t.decision.seconds, lim.move_seconds);
}
