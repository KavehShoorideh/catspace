//! PLAN 79.89 (d), PLAN 79.93 (d): THE EXPLANATION PRINT (SYSTEM_SPEC 11 "The answer comes out of the key", "What is at stake is said in the outcomes of the game", "What is known from having read a position ... a decision reads both sides"; ledger rows 92, 93, 100; piece: tactical reasoner). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --release -p cs_decision --example explain_print -- <file.json> <id> [<id> ...]
//!   For each record id of the file: the position, the answer of the file, the table `Worth` reads (what it was fitted on), the outcomes of the state now, then what `roots::decide` read of BOTH sides (each goal with whether it is the end, its reading, own moves, single moves, chance and gain), then EACH CANDIDATE STEP with p (the chance our end is had through it), q (the chance their end is had after it), which lands first, the state it leaves with its three chances and the three chances of the mixture; the choice and the next best.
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
use cs_tactics::subgoal::entries::OWNER_THEIRS;
use cs_tactics::subgoal::shell::{At, Decider, Gathering, Outcomes, Spent, Standing, Unread};
use cs_tactics::subgoal::Stretching;
use cs_rep::statement::Says;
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

fn held_line(h: &Held, places: &[String]) -> String {
    format!("{} | {} | reading: {}{} | own moves {} | single moves {} | chance {:.3} | gain {} | first step {}", h.label, if h.end { "the end of the game" } else { "a unit" }, h.outlook.word(), h.read_to.map(|r| format!(" (read to {r} own moves)")).unwrap_or_default(), h.own_moves, h.moves, h.chance, h.gain.map(|g| format!("{g:+.3}")).unwrap_or_else(|| "not had".into()), h.step.map(|(a, b)| format!("{}{}", places[a as usize], places[b as usize])).unwrap_or_else(|| "-".into()))
}

fn step_line(r: &StepRow) -> String {
    format!("step {} | p {:.3} | q {:.3}{} | {} first | single moves {} | left: {} | mixture: {}", r.name, r.p, r.q, if r.q_read { "" } else { " (their end after it not read: the best the step can have)" }, if r.ours_first { "ours" } else { "theirs" }, r.moves, three(&r.left), three(&r.outcomes)) + &if r.unread.is_empty() { String::new() } else { format!(" | unread goals served, an ESTIMATE NOT USED IN THE CHOICE: {}", r.unread.iter().map(|(l, c)| format!("{l} (chance {c:.3})")).collect::<Vec<_>>().join("; ")) }
}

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
    let lim = Limits { move_seconds: num("--seconds").unwrap_or(Limits::default().move_seconds), win_first: num("--first").map(|x| x as u32).unwrap_or(Limits::default().win_first), gain_first: num("--first-gain").or(num("--first")).map(|x| x as u32).unwrap_or(Limits::default().gain_first), lines_first: args.iter().position(|a| a == "--lines").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on"), aside_between: args.iter().position(|a| a == "--aside").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on"), ..Limits::default() };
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
        let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &w, lim, &mut mem, if std::env::var("NOSTRETCH").is_ok() { None } else { Some(&setup) }, Gathering::Off, if all { &d_all } else { &d_std });
        println!("read in {:.2} s", t0.elapsed().as_secs_f64());
        println!("THE STATE NOW: {}", three(&an.decision.now));
        println!("THE PROPOSALS, each a kind of goal by its nearest instance, in the order of their key (key = chance by nearness times gain over single moves; read as n: the order asked for it):");
        for r in &an.decision.proposals { println!("  {:?} of {} | near {} own moves | asked to {} own moves | gain {} | chance {} | key {} | {}", r.aim, if r.ours { "ours" } else { "theirs" }, r.near, r.within, r.gain.map(|g| format!("{g:+.3}")).unwrap_or_else(|| "not had".into()), r.chance.map(|c| format!("{c:.3}")).unwrap_or_else(|| "-".into()), r.key.map(|k| format!("{k:.4}")).unwrap_or_else(|| "-".into()), r.read.map(|n| format!("read as {n}")).unwrap_or_else(|| "not read".into()));
            // PLAN 79.98: the end is ordered by the RANK of its picture (the count of lacks, no price) and priced only when taken; a reading set aside waits unread behind the proposal read next and is taken up again
            if r.aim == "End" { println!("      rank: {} lacks of the picture (a count, not a price); {}", r.near, if r.read.is_some() { "priced when taken (win_roots)" } else { "not priced: it was not taken" }); }
            for l in &r.aside_log { println!("      {l}"); }
            if r.resumed > 0 { println!("      taken up again {} time(s) from its kept arena (no goal made twice)", r.resumed); }
        }
        println!("THE STOP: {} (seconds used of the move: {:.2} of {})", an.decision.stop.word(), t0.elapsed().as_secs_f64(), lim.move_seconds);
        println!("LEFT UNREAD ({}), by key: {}", an.decision.unread.len(), an.decision.unread.iter().map(|r| format!("{:?} asked to {} (key {})", r.aim, r.within, r.key.map(|k| format!("{k:.4}")).unwrap_or_else(|| "-".into()))).collect::<Vec<_>>().join("; "));
        println!("GOALS OF OURS READ (one line each):");
        for h in &an.decision.ours { println!("  {}", held_line(h, &places)); }
        println!("GOALS OF THE OTHER SIDE, read after the steps looked at:");
        for h in &an.decision.theirs { println!("  {}", held_line(h, &places)); }
        println!("EACH CANDIDATE STEP (p: our end had through it; q: their end had after it; the mixture is p(1,0,0) + (1-p)[q(0,0,1) + (1-q) left] where ours lands first):");
        for r in &an.decision.steps { println!("  {}", step_line(r)); }
        if let Some(c) = &an.decision.answer { println!("THE CHOICE (the greatest score): {}", step_line(&c.row)); }
        if let Some(c) = &an.decision.next { println!("THE NEXT BEST: {}", step_line(&c.row)); }
        // PLAN 79.96 (B): the stretch's tree where one was settled, each reply either opened (its own line follows) or ANSWERED BY A LINE STANDING (not opened)
        for d in an.read.stretches.iter().flatten() { if let cs_tactics::subgoal::Drop::Found(f) = d { println!("THE STRETCH SETTLED ({} replies answered by a line standing, {} defences opened, {} defences that broke a step):\n{}", f.stats.replies_answered, f.stats.defences_opened, f.stats.defences_broke, cs_tactics::subgoal::drop::render_found(f, &places)); } }
        println!("THE OTHER SIDE'S PART OF THE WORKING MEMORY (entries under the owner {OWNER_THEIRS}):");
        let mine = mem.by_owner(OWNER_THEIRS);
        let held: Vec<_> = mine.iter().filter(|id| mem.get(**id).is_some_and(|e| e.kind == "held")).collect();
        println!("  {} entries of the other side in all, {} of them goals as the decision read them", mine.len(), held.len());
        for id in held { if let Some(e) = mem.get(*id) { println!("  #{id}: {} says {}", e.statement.id, match &e.statement.says { Says::Lower { term, .. } => term.clone(), _ => String::new() }); } }
    }
}
