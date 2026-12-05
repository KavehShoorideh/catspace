//! PLAN 79.89 (d), THE EXPLANATION PRINT (SYSTEM_SPEC 11 "The answer comes out of the key", "What is known from having read a position ... a decision reads both sides"; ledger rows 92, 93; piece: tactical reasoner). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   cargo run --release -p cs_decision --example explain_print -- <file.json> <id> [<id> ...]
//!   For each record id of the file: the position, the answer of the file, then what `roots::decide` read of BOTH sides, each goal with its stake, what the reading said of it (proven, refuted, unread), its own moves and its single moves on the one scale, the chance that gives, and its key; the answer as the greatest, the next best step with its keys, the goals of the other side after the next best step (read here by `roots::theirs_after`), and the other side's part of the working memory (the entries kept under the owner for the other side).
//!   `find <file.json>`: the ids of the records whose position has the other side's end of our leader in one own move if we passed (our own leader in danger now) beside the id's answer.
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::statement::Says;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide, end_maker, theirs_after, Choice, Given, Held, Params};
use cs_tactics::subgoal::entries::OWNER_THEIRS;
use cs_tactics::subgoal::{Key, Stake, Stretching};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, GAME};

fn key_words(k: &Key) -> String {
    let value = match k.stake { Stake::Worth(w) => format!("{:.3}", w as f64 * k.chance / k.moves.max(1) as f64), Stake::Royal => format!("royal x {:.3}", k.chance / k.moves.max(1) as f64) };
    format!("{} x {} / {} = {}", k.stake.words(), k.chance, k.moves, value)
}

fn held_line(h: &Held, places: &[String]) -> String {
    format!("{} | stake {} | reading: {} | own moves {} | single moves {} | chance {} | key {} | first step {}", h.label, h.stake.words(), h.outlook.word(), h.own_moves, h.moves, h.key.chance, key_words(&h.key), h.step.map(|(a, b)| format!("{}{}", places[a as usize], places[b as usize])).unwrap_or_else(|| "-".into()))
}

fn choice_line(label: &str, c: &Choice) -> String {
    format!("{label}: step {} | ours {} | theirs {}", c.name, c.ours.as_ref().map(key_words).unwrap_or_else(|| "none (it serves no end and no gain of ours)".into()), c.theirs.as_ref().map(key_words).unwrap_or_else(|| "none standing".into()))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else { eprintln!("usage: explain_print <file.json> <id> ... | find <file.json>"); return; };
    let find = path == "find";
    let file = if find { args.get(1).cloned() } else { Some(path.clone()) };
    let Some(file) = file else { return };
    let recs = records_of(&std::fs::read_to_string(&file).expect("the file")).expect("records");
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let lim = Limits::default();
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let places = g.place_names();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let ids: Vec<String> = if find { recs.iter().map(|r| r.id.clone()).collect() } else { args[1..].to_vec() };
    for id in ids {
        let Some(rec) = recs.iter().find(|r| r.id == id) else { println!("no record {id}"); continue };
        let Ok(game) = KernelGame::from_fen(GAME, &rec.fen) else { continue };
        let s = game.initial();
        let Some(asker) = g.mover(&s) else { continue };
        if find {
            // our own leader in danger now: the other side's end of it in one own move if we passed
            let Some(passed) = g.pass(&s) else { continue };
            let danger = theirs_after(&g, &st, &passed, (0, 0), asker, &gv, &p, &j, lim, &mut WorkingMemory::new(), true);
            let d = danger.iter().find(|h| h.stake == Stake::Royal && h.key.chance > 0.0);
            println!("{} {} | answer {} | the other side's end of our leader if we passed: {}", rec.id, rec.fen, rec.answer, d.map(|h| format!("{} own moves", h.own_moves)).unwrap_or_else(|| "none".into()));
            continue;
        }
        println!("=== {} | {} | the file's answer {}", rec.id, rec.fen, rec.answer);
        let pictures = |x: &<puzzle::R as Game>::State| picture_asks(&g, &st, &j, asker, leader, x).1;
        let end_at = end_maker(&g, &st, asker, leader, &p, &j);
        let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        let mut mem = WorkingMemory::new();
        let t0 = std::time::Instant::now();
        let an = decide(&g, &st, &s, asker, &gv, &p, &j, lim, &mut mem, if std::env::var("NOSTRETCH").is_ok() { None } else { Some(&setup) });
        println!("read in {:.2} s", t0.elapsed().as_secs_f64());
        println!("GOALS OF OURS READ (one line each):");
        for h in &an.decision.ours { println!("  {}", held_line(h, &places)); }
        println!("GOALS OF THE OTHER SIDE, read after the steps looked at:");
        for h in &an.decision.theirs { println!("  {}", held_line(h, &places)); }
        if let Some(c) = &an.decision.answer { println!("{}", choice_line("THE ANSWER (the greatest)", c)); }
        if let Some(c) = &an.decision.next {
            println!("{}", choice_line("THE NEXT BEST", c));
            if c.against.is_empty() {
                if let Some(m) = g.find_step(&s, c.step.0, c.step.1) {
                    let after = g.apply(&s, &m);
                    let th = theirs_after(&g, &st, &after, c.step, asker, &gv, &p, &j, lim, &mut mem, true);
                    println!("  the goals of the other side standing after {}, read now: {}", c.name, if th.is_empty() { "none".into() } else { th.iter().map(|h| held_line(h, &places)).collect::<Vec<_>>().join(" ;; ") });
                }
            }
        }
        // the danger now, as a number: what the other side has against us if we left everything as it is (the move passed), beside the answer's key
        if let Some(passed) = g.pass(&s) {
            let th = theirs_after(&g, &st, &passed, (0, 0), asker, &gv, &p, &j, lim, &mut mem, true);
            let top = th.iter().map(|h| h.key).max().filter(|k| k.chance > 0.0);
            println!("THE DANGER NOW (the other side's goals if we passed): {}", if th.is_empty() { "none".into() } else { th.iter().map(|h| held_line(h, &places)).collect::<Vec<_>>().join(" ;; ") });
            if let (Some(t), Some(a)) = (top, an.decision.answer.as_ref().and_then(|c| c.ours)) { println!("  the key of the answer is {} the key of the danger: {} against {}", if a > t { "ABOVE" } else if a == t { "EQUAL to" } else { "BELOW" }, key_words(&a), key_words(&t)); }
        }
        println!("THE OTHER SIDE'S PART OF THE WORKING MEMORY (entries under the owner {OWNER_THEIRS}):");
        let mine = mem.by_owner(OWNER_THEIRS);
        let held: Vec<_> = mine.iter().filter(|id| mem.get(**id).is_some_and(|e| e.kind == "held")).collect();
        println!("  {} entries of the other side in all, {} of them goals as the decision read them", mine.len(), held.len());
        for id in held { if let Some(e) = mem.get(*id) { println!("  #{id}: {} says {}", e.statement.id, match &e.statement.says { Says::Lower { term, .. } => term.clone(), _ => String::new() }); } }
    }
}
