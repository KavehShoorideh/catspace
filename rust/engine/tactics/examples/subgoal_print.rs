//! PLAN 79.75 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger row 82; piece: tactical reasoner): THE GAME'S OWN PRINT OF THE ONE ANALYSIS. This file names the game (a driver, not a layer crate); the reasoning it drives (cs_tactics::subgoal, plantree, roots, drive) names none.
//!   cargo run --release -p cs_tactics --example subgoal_print -- show "<position text>" <k> [--max N] [--keep "<row>"]... "<row>"    one goal (a row: `bear white ?k ?p e5`, `not unit ?o ?k e5`)
//!   cargo run --release -p cs_tactics --example subgoal_print -- analyse "<position text>" <k> [--max N] [--again "<move name>"]    the whole position: the roots of both sides from the stake down, ALL in one arena and one heap, how far each goal is; with --again the move is made, the memory
//!                                                                                                                           STEPPED by it, and the position read again through the carried memory beside a fresh analysis (the entries read again beside the entries a fresh analysis reads)
//!   cargo run --release -p cs_tactics --example subgoal_print -- walk "<position text>" <k> [--nodes N]    the walk down a line from the end of their leader (or the driving goal): our step, their replies classed, `step` and `back` of the memory
//! Every number is an OBS line or part of a printed analysis.
#![allow(dead_code)]
#[path = "endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::goal_at;
use cs_tactics::plantree::{plan_tree_with, render as render_walk, Deciding, Params as WalkParams};
use cs_tactics::roots::{analyse as analyse_roots, Given, Params, Why};
use cs_tactics::subgoal::{analyse, change_of, render, HOPEFUL_PRIORITY, Goal, Limits};
use driver::{given, judge, leader_kind, world};

pub fn row_of(text: &str) -> Lit {
    let mut w: Vec<&str> = text.split_whitespace().collect();
    let neg = w.first() == Some(&"not");
    if neg { w.remove(0); }
    let l = Lit::pos(w[0], &w[1..]);
    if neg { l.negated() } else { l }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let game = "chess";
    let (g, st) = world(game);
    let j = judge(game);
    let places = g.place_names();
    let kinds = g.kind_names();
    let roles = g.roles();
    let flag = |f: &str| args.iter().position(|a| a == f);
    let max: usize = flag("--max").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(6);
    match args.first().map(|s| s.as_str()) {
        Some("show") => {
            let s0 = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let k: u32 = args[2].parse().unwrap();
            let mut keep: Vec<Lit> = vec![];
            let mut rows: Vec<String> = vec![];
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() { "--keep" => { keep.push(row_of(&args[i + 1])); i += 2 } "--max" | "--again" => i += 2, x => { rows.push(x.to_string()); i += 1 } }
            }
            let goals: Vec<Goal> = rows.iter().map(|r| { let row = row_of(r); let side = roles.iter().position(|x| Some(x.as_str()) == row.args.first().and_then(|a| if let Arg::Const(c) = a { Some(c.as_str()) } else { None })).unwrap_or(g.turn(&s0)); Goal::new(side, row).keeping(keep.clone()) }).collect();
            let side = goals[0].side;
            let lim = Limits { k, ..Limits::default() };
            let mut mem = WorkingMemory::new();
            let a = analyse(&g, &st, &s0, side, &goals, &HOPEFUL_PRIORITY, &j, lim, &mut mem, None);
            for t in &a.shown { print!("{}", render(t, &places, &kinds, &roles, max)); }
            println!("OBS 79.75 show: {} goals in one arena; stats {:?}; read {:?}; left in the heap {}; entries {}", goals.len(), a.stats, a.read, a.left_in_heap, mem.len());
            let r = cs_tactics::subgoal::replay_plan(&g, &st, &s0, &goals[0], &a.shown[0].plan, &j);
            println!("OBS 79.75 show: the plan of the first goal replayed on the counterfactual boards: names {:?}, playable {}, goal holds {:?}, differences {}", r.names, r.playable, r.goal_holds, r.differences());
            // the moves are made (each a step of the memory beside the game's) and the position is read again: through the carried memory, beside a fresh analysis
            if let Some(i) = flag("--again") {
                let mut s = s0.clone();
                for name in args[i + 1].split(',') {
                    let sm = if g.find_move(&s, name).is_some() { s.clone() } else { g.pass(&s).unwrap() };
                    let m = g.find_move(&sm, name).expect("a legal move by that name");
                    let s2 = g.apply(&sm, &m);
                    let st_ = mem.step(change_of(&g, &st, &sm, &s2));
                    println!("AFTER {name}: {} entries marked by the change, of {} held ({} marked in all)", st_.touched.marked.len(), mem.len(), mem.marked_ids().len());
                    s = s2;
                }
                let again = analyse(&g, &st, &s, side, &goals, &HOPEFUL_PRIORITY, &j, lim, &mut mem, None);
                let fresh = analyse(&g, &st, &s, side, &goals, &HOPEFUL_PRIORITY, &j, lim, &mut WorkingMemory::new(), None);
                for (c, f) in again.shown.iter().zip(fresh.shown.iter()) { println!("OBS 79.75 again: {}: carried {} {:?}, fresh {} {:?}, same {}", c.words, c.verdict.word(), c.verdict.cost(), f.verdict.word(), f.verdict.cost(), c.verdict == f.verdict && c.plan == f.plan); }
                println!("OBS 79.75 again: entries read again with the memory {:?}", again.read);
                println!("OBS 79.75 again: entries read by a fresh analysis   {:?}", fresh.read);
                for t in &again.shown { print!("{}", render(t, &places, &kinds, &roles, max)); }
            }
        }
        Some("analyse") => {
            let s = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let k: u32 = args[2].parse().unwrap();
            let asker = g.turn(&s);
            let leader = leader_kind(&g, game);
            let worths: Vec<(u8, i64)> = given(game, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
            let gv = Given { leader, worths };
            let p = Params { k, end_nodes: 200_000, tree_nodes: 4000 };
            let mut mem = WorkingMemory::new();
            let an = analyse_roots(&g, &st, &s, asker, &gv, &p, &j, Limits { k, ..Limits::default() }, &mut mem);
            println!("ANALYSIS of {} for {} (k {k}): {} roots in one arena, {} goals, {} defects read, left in the heap {}, entries in the memory {}", args[1], roles[asker], an.roots.len(), an.read.stats.goals, an.read.stats.read, an.read.left_in_heap, mem.len());
            for (i, r) in an.roots.iter().enumerate() {
                println!("\nROOT {i} [{}] worth {:?}: {}", match &r.why { Why::OwnLeader => "own leader", Why::TheirLeader => "their leader", Why::OwnUnit { .. } => "own unit", Why::TheirUnit { .. } => "their unit" }, r.worth, r.label);
                for n in &r.notes { println!("  note: {n}"); }
                match &r.ticked { Some(t) => println!("  TICKED: {t}"), None => for t in an.shown(i) { print!("{}", render(t, &places, &kinds, &roles, max)); } }
            }
            println!("OBS 79.75 analyse: the first root with a plan {:?}; plan of the analysis {:?}; read {:?}", an.first(), an.read.plan.as_ref().map(|p| p.steps.iter().map(|x| format!("{}->{}", places[x.from as usize], places[x.to as usize])).collect::<Vec<_>>()), an.read.read);
            // the position read again through the carried memory after a move (the entry that fell, and what was read again beside a fresh analysis)
            if let Some(i) = flag("--again") {
                let name = &args[i + 1];
                let sm = if g.mover(&s) == Some(asker) { s.clone() } else { g.pass(&s).unwrap() };
                let m = g.find_move(&sm, name).expect("a legal move by that name");
                let s2 = g.apply(&sm, &m);
                let marked_before = mem.marked_ids().len();
                let stepped = mem.step(change_of(&g, &st, &sm, &s2));
                println!("\nAFTER {name}: the memory stepped; {} entries marked by the change ({} before it) of {} held", stepped.touched.marked.len(), marked_before, mem.len());
                let asker2 = g.mover(&s2).unwrap_or(asker);
                let an2 = analyse_roots(&g, &st, &s2, asker2, &gv, &p, &j, Limits { k, ..Limits::default() }, &mut mem);
                let fresh = analyse_roots(&g, &st, &s2, asker2, &gv, &p, &j, Limits { k, ..Limits::default() }, &mut WorkingMemory::new());
                println!("OBS 79.75 again: roots {} carried against {} fresh; read again with the memory {:?}", an2.roots.len(), fresh.roots.len(), an2.read.read);
                println!("OBS 79.75 again: read by a fresh analysis                {:?}", fresh.read.read);
                let same = an2.read.shown.iter().zip(fresh.read.shown.iter()).filter(|(a, b)| a.verdict == b.verdict && a.plan == b.plan).count();
                println!("OBS 79.75 again: {same} of {} goals have the same verdict and plan carried and fresh", an2.read.shown.len());
                for (i, r) in an2.roots.iter().enumerate().take(3) { if r.ticked.is_none() { for t in an2.shown(i) { print!("{}", render(t, &places, &kinds, &roles, max)); } } }
                mem.back();
            }
        }
        Some("walk") => {
            let s = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let k: u32 = args[2].parse().unwrap();
            let nodes: u64 = flag("--nodes").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(60);
            let asker = g.turn(&s);
            let leader = leader_kind(&g, game);
            let show = |x: &<KernelGame as Game>::State| g.fen(x);
            let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| goal_at(m, &g, &st, &j, asker, leader, x, left, 200_000);
            let mut mem = WorkingMemory::new();
            let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
            let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
            let t = plan_tree_with(&g, &st, &s, asker, Some(leader), WalkParams { k, read_nodes: 4000, nodes }, &j, &show, &mut mem, &make, &deciding);
            print!("{}", render_walk(&t));
            println!("OBS 79.75 walk: totals {:?}; the memory left at depth {}; {} entries", t.totals, mem.depth(), mem.len());
        }
        _ => eprintln!("show | analyse | walk"),
    }
}
