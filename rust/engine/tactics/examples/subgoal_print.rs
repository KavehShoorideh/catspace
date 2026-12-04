//! PLAN 79.70 (SYSTEM_SPEC 11 block "The reading under a need is a means-ends search over defects"; ledger row 70; piece: tactical reasoner): THE GAME'S OWN PRINT OF THE TREE OVER DEFECTS. This file names the game: the layer it drives (cs_tactics::subgoal) does not.
//!   cargo run --release -p cs_tactics --example subgoal_print -- show "<position text>" <k> [--max N] [--vetoes] [--keep "<row>"]... "<row>"      the tree of one goal (a row: `bear white ?k ?p e5`, `not unit ?o ?k e3`, `unit white rook e4`)
//!   cargo run --release -p cs_tactics --example subgoal_print -- end "<position text>" <k> [--max N] [--vetoes]                                      the first imagined end of the side to move against the other side's leader: the tree of each of its lacks
//! Also read as a module by tests/subgoal_79_70.rs and tests/subgoal_harness_79_70.rs.
#![allow(dead_code)]
#[path = "endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::{Arg, Lit};
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EndLimits, Target};
use cs_tactics::subgoal::{expand, render, replay, vetoes, FewestOwnMoves, Goal, Limits, Tree, Vetoes};
use cs_tactics::roots::{analyse, roots, Given, Params, Why};
use cs_tactics::need::Need;
use cs_tactics::needask::{ask_need, NeedAsk};
use cs_tactics::plantree::{plan_tree, render as render_plan, Params as PtParams};
use cs_tactics::subgoal::{Mode, Verdict};
use driver::{given, judge, leader_kind, world};

pub fn row_of(text: &str) -> Lit {
    let mut w: Vec<&str> = text.split_whitespace().collect();
    let neg = w.first() == Some(&"not");
    if neg { w.remove(0); }
    let l = Lit::pos(w[0], &w[1..]);
    if neg { l.negated() } else { l }
}

pub fn say_vetoes(v: &Vetoes) {
    println!("vetoes: {} ({} rows read, {} one-move means read but not confirmed)", v.word(), v.rows_read, v.unconfirmed);
    for x in &v.list { println!("  after own move {}: {} (row {}) leaves the plan lacking {:?}, row lost {}; what stands against the veto itself {:?}; the tree asked afresh after it says {:?}", x.stage, x.mv, x.row, x.made.iter().map(|d| d.word()).collect::<Vec<_>>(), x.row_lost, x.theirs.iter().map(|d| d.word()).collect::<Vec<_>>(), x.answer); }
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
    let show = |t: &Tree| {
        print!("{}", render(t, &places, &kinds, &roles, max));
        println!("stats {:?}", t.stats);
    };
    match args.first().map(|s| s.as_str()) {
        Some("show") => {
            let s = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let k: u32 = args[2].parse().unwrap();
            let mut keep: Vec<Lit> = vec![];
            let mut i = 3;
            let mut rows: Vec<String> = vec![];
            while i < args.len() {
                match args[i].as_str() { "--keep" => { keep.push(row_of(&args[i + 1])); i += 2 } "--max" => i += 2, "--vetoes" => i += 1, x => { rows.push(x.to_string()); i += 1 } }
            }
            let row = row_of(&rows[0]);
            let side = roles.iter().position(|r| Some(r.as_str()) == row.args.first().and_then(|a| if let Arg::Const(c) = a { Some(c.as_str()) } else { None })).unwrap_or(g.turn(&s));
            let goal = Goal::new(side, row).keeping(keep);
            let t = expand(&g, &s, &goal, &FewestOwnMoves, &j, Limits { k, nodes: 4000 });
            println!("position {} goal for {} k {k} priority fewest_own_moves", args[1], roles[side]);
            show(&t);
            let plan = t.plan();
            if !plan.is_empty() {
                let r = replay(&g, &s, &goal, &plan, &j);
                println!("plan {:?} replayed: names {:?} playable {} reread {:?} goal_holds {:?} differences {}", plan.iter().map(|p| (places[p.0 as usize].as_str(), places[p.1 as usize].as_str())).collect::<Vec<_>>(), r.names, r.playable, r.reread, r.goal_holds, r.differences());
            }
            if flag("--vetoes").is_some() { say_vetoes(&vetoes(&g, &st, &s, &t, &j, Limits { k, nodes: 1000 })); }
        }
        Some("end") => {
            let leader = leader_kind(&g, game);
            let s = KernelGame::from_fen(game, &args[1]).unwrap().initial();
            let k: u32 = args[2].parse().unwrap();
            let asker = g.turn(&s);
            let target = Target { side: 1 - asker, kind: leader, ask: Ask::Ended };
            let list = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker, target, limits: EndLimits { k, nodes: 2_000_000 }, judge: &j, prior: None, xray: true });
            println!("position {} asker {} k {k}; ends listed {}", args[1], roles[asker], list.ends.len());
            let Some(e) = list.ends.first() else { return };
            println!("first imagined end: leader at {} price {} lacks {} (of {} unmet rows)", e.at_name, e.price, e.lack_count, e.need.unmet.len());
            let kept: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
            for row in e.need.unmet[..e.lack_count].iter() {
                if row.relation != cs_game::graph_facts::BEAR { println!("lack {} is not a bear row: not read", cs_tactics::need::row_words(row)); continue; }
                let goal = Goal::new(asker, row.clone()).keeping(kept.clone());
                let t = expand(&g, &s, &goal, &FewestOwnMoves, &j, Limits { k, nodes: 4000 });
                show(&t);
                if flag("--vetoes").is_some() { say_vetoes(&vetoes(&g, &st, &s, &t, &j, Limits { k, nodes: 1000 })); }
            }
        }
        Some("analysis") => {
            // THE WHOLE ANALYSIS OF ONE POSITION: subgoal_print analysis <fixture file> <name> [k] [--depth-first]
            let text = std::fs::read_to_string(&args[1]).unwrap();
            let pos = text.lines().filter_map(|l| l.split_once('\t')).find(|(n, _)| *n == args[2]).map(|(_, f)| f.to_string()).expect("a position of that name in the fixture file");
            let k: u32 = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(3);
            let mode = if flag("--depth-first").is_some() { Mode::DepthFirst } else { Mode::BestFirst };
            let s = KernelGame::from_fen(game, &pos).unwrap().initial();
            let asker = g.turn(&s);
            let leader = leader_kind(&g, game);
            let worths: Vec<(u8, i64)> = given(game, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(kn, v)| kinds.iter().position(|x| x == kn).map(|i| (i as u8, v.as_i64().unwrap()))).collect();
            let gv = Given { leader, worths: worths.clone() };
            println!("POSITION {} ({}): {pos}; side to move {}; own moves k {k}; mode {:?}", args[2], g.name(), roles[asker], mode);
            println!("GIVEN (rules/given/{game}/royal.json, worth.json, read as data): leader kind {}; worths {:?}", kinds[leader as usize], worths.iter().map(|(i, w)| (kinds[*i as usize].as_str(), *w)).collect::<Vec<_>>());
            let t0 = std::time::Instant::now();
            let an = analyse(&g, &st, &s, asker, &gv, &Params { k, end_nodes: 200_000, tree_nodes: 3_000 }, mode, &j, Limits { k, nodes: 6_000 });
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            println!("\nROOTS IN THE ORDER OF THE STAKE ({} roots, {} ticked at once; own before the other side at one stake):", an.roots.len(), an.roots.iter().filter(|r| r.ticked.is_some()).count());
            for (i, r) in an.roots.iter().enumerate() {
                println!("  root {i}: {}  stake {}  {}", r.label, r.stake.words(), match &r.ticked { Some(w) => format!("TICKED: {w}"), None => format!("asks {} alternative end(s)", r.ends.len()) });
                for n in &r.notes { println!("      read: {n}"); }
            }
            println!("\nTHE TREES (every goal a verdict; means, the defects with the game's answer, the goal that removes each):");
            for (i, r) in an.roots.iter().enumerate() {
                if r.ticked.is_some() { continue; }
                for (e, goals) in an.trees(i).iter().enumerate() {
                    println!("\n-- root {i} ({}), alternative end {e} --", r.label);
                    for t in goals { print!("{}", render(t, &places, &kinds, &roles, max)); }
                }
            }
            println!("\nTHE ORDER IN WHICH THE HEAP READ THE OPEN DEFECTS (order, root, goal, defect, stake, own moves of the cheapest plan through it):");
            for l in an.forest.log.iter().take(60) {
                let root = an.first_end.iter().rposition(|&a| a <= l.end).unwrap_or(0);
                println!("  read {:>3}: root {root} {} {}  stake {}  own moves {}", l.order, l.goal, l.defect.word(), l.stake.words(), l.moves);
            }
            if an.forest.log.len() > 60 { println!("  ... {} more readings", an.forest.log.len() - 60); }
            let st_ = an.forest.stats;
            println!("\nCOUNTS: goals made {}, means {}, defects {}, defects read {}, left in the heap unread {}, dropped (no better than a plan found) {}, cut by the limit {}, cut by the budget {}, loops {}; first plan after {:?} goals; wall {wall:.1} ms", st_.goals, st_.means, st_.defects, st_.read, st_.heap_left, st_.pruned, st_.cut_limit, st_.cut_budget, st_.loops, st_.first_plan);
            println!("\nTHE OTHER SIDE'S VETOES of the plan of each goal that has one:");
            let start = cs_tactics::subgoal::start_of(&g, &s, asker).unwrap();
            let mut any = false;
            for (i, r) in an.roots.iter().enumerate() {
                for goals in an.trees(i) { for t in goals { if matches!(t.verdict, Verdict::OneMove { .. } | Verdict::Needs { .. }) {
                    any = true;
                    println!("  root {i} ({}) goal {}:", r.label, t.words);
                    say_vetoes(&vetoes(&g, &st, &start, t, &j, Limits { k, nodes: 1000 }));
                } } }
            }
            if !any { println!("  (no root has a plan)"); }
            println!("\nTHE MOVE THE ANALYSIS PUTS FIRST, AND WHY:");
            match an.first() {
                None => println!("  NOT FOUND: no root that is not ticked has a plan within k own moves."),
                Some((i, e, cost)) => {
                    let r = &an.roots[i];
                    let goals = &an.trees(i)[e];
                    println!("  the first root not ticked that has a plan: root {i}: {} (stake {}), alternative end {e}, {cost} own moves in all", r.label, r.stake.words());
                    for t in goals {
                        let names = cs_tactics::roots::plan_names(&g, &start, t, &j);
                        println!("  goal {}: plan {:?} (own moves, the other side passing)", t.words, names);
                        println!("  chain from the root down to its first move:");
                        let mut cur: &Tree = t;
                        let mut depth = 0;
                        loop {
                            let pad = "    ".to_string() + &"  ".repeat(depth);
                            let Some(b) = cur.best else { println!("{pad}{} holds now", cur.words); break };
                            let m = &cur.means[b];
                            let how = match m.means.how { cs_tactics::subgoal::How::Step => format!("{} {} -> {}", kinds[m.means.kind as usize], places[m.means.from as usize], places[m.means.stop as usize]), cs_tactics::subgoal::How::Far { via } => format!("{} {} -> {} -> {}", kinds[m.means.kind as usize], places[m.means.from as usize], places[via as usize], places[m.means.stop as usize]), cs_tactics::subgoal::How::Stay { shut_by } => format!("{} stays on {} (line shut by {})", kinds[m.means.kind as usize], places[m.means.from as usize], places[shut_by as usize]) };
                            println!("{pad}to have [{}] the means {how} ({})", cur.words, cur.verdict.word());
                            match m.defects.iter().find(|d| d.chosen.is_some_and(|c| !d.alts[c].plan().is_empty())) {
                                Some(d) => { println!("{pad}  the game says {} at {:?}; removed by:", d.defect.kind.word(), d.defect.at.iter().map(|p| places[*p as usize].as_str()).collect::<Vec<_>>()); cur = &d.alts[d.chosen.unwrap()]; depth += 2; }
                                None => { println!("{pad}  no defect stands in the way: the first move is {}", names.first().cloned().unwrap_or_default()); break }
                            }
                        }
                    }
                }
            }
            // the lacks of an end must hold TOGETHER: the plans of the goals put one after the other and played, every row read at the end (the tree adds the costs of the goals; it does not know that one unit may be asked twice)
            if let Some((i, e, _)) = an.first() {
                let goals = &an.trees(i)[e];
                let mut s2 = start.clone();
                let mut played: Vec<String> = vec![];
                let mut ok = true;
                for t in goals { for (from, to) in t.plan() {
                    if g.mover(&s2) != Some(asker) { match g.pass(&s2) { Some(x) => s2 = x, None => { ok = false; break } } }
                    match g.find_step(&s2, from, to) { Some(m) => { played.push(g.move_name(&s2, &m)); s2 = g.apply(&s2, &m); } None => { ok = false; played.push(format!("{}{} NOT PLAYABLE there", places[from as usize], places[to as usize])); break } }
                } if !ok { break; } }
                let rows: Vec<bool> = goals.iter().map(|t| cs_tactics::subgoal::row_holds(&g, &s2, &t.goal.row, t.goal.except)).collect();
                println!("\nTHE PLANS OF THE END'S GOALS PLAYED ONE AFTER THE OTHER (the lacks must hold together): moves {played:?}; every step made {ok}; rows holding at the end {rows:?}{}", if ok && rows.iter().all(|b| *b) { "" } else { "  -- NOT A PLAN OF THE END: the goals are read apart and their plans disturb each other; the joint plan is NOT BUILT (the tree reads goals one by one)" });
            }
            println!("\nPer root, the first move of its cheapest end:");
            for (i, r) in an.roots.iter().enumerate() {
                if r.ticked.is_some() { continue; }
                let mut best: Option<(u32, String)> = None;
                for goals in an.trees(i) { let c: Option<u32> = goals.iter().map(|t| t.verdict.cost()).sum(); if let (Some(c), Some(t)) = (c, goals.first()) { if c > 0 && best.as_ref().is_none_or(|b| c < b.0) { best = Some((c, cs_tactics::roots::plan_names(&g, &start, t, &j).first().cloned().unwrap_or_default())); } } }
                println!("  root {i} {}: {}", r.label, match best { Some((c, m)) => format!("{m} ({c} own moves)"), None => "NO PLAN within the limits".to_string() });
            }
        }
        Some("analyse") => {
            // PLAN 79.71 E. THE ONE COMMAND: subgoal_print analyse <fixture file> <name> <own moves> [--nodes N]
            let text = std::fs::read_to_string(&args[1]).unwrap();
            let pos = text.lines().filter_map(|l| l.split_once('\t')).find(|(n, _)| *n == args[2]).map(|(_, f)| f.to_string()).expect("a position of that name in the fixture file");
            let k: u32 = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(3);
            let nodes: u64 = flag("--nodes").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(400);
            let s = KernelGame::from_fen(game, &pos).unwrap().initial();
            let asker = g.turn(&s);
            let leader = leader_kind(&g, game);
            let worths: Vec<(u8, i64)> = given(game, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(kn, v)| kinds.iter().position(|x| x == kn).map(|i| (i as u8, v.as_i64().unwrap()))).collect();
            let gv = Given { leader, worths: worths.clone() };
            let show = |x: &<KernelGame as Game>::State| -> String { let t = g.fen(x); t.split_whitespace().take(2).collect::<Vec<_>>().join(" ") };
            println!("POSITION {} ({}): {pos}; side to move {}; own moves along a line k {k}", args[2], g.name(), roles[asker]);
            println!("GIVEN (rules/given/{game}/royal.json, worth.json, read as data): leader kind {}; worths {:?}", kinds[leader as usize], worths.iter().map(|(i, w)| (kinds[*i as usize].as_str(), *w)).collect::<Vec<_>>());
            let t0 = std::time::Instant::now();
            let rs = roots(&g, &st, &s, asker, &gv, &Params { k, end_nodes: 200_000, tree_nodes: 3_000 }, &j);
            println!("\nROOTS FROM THE STAKE DOWN ({} roots, {} ticked at once):", rs.len(), rs.iter().filter(|r| r.ticked.is_some()).count());
            for (i, r) in rs.iter().enumerate() {
                println!("  root {i}: {}  stake {}  {}", r.label, r.stake.words(), match &r.ticked { Some(w) => format!("TICKED: {w}"), None => format!("asks {} alternative end(s)", r.ends.len()) });
                for n in &r.notes { println!("      read: {n}"); }
            }
            let Some(ri) = rs.iter().position(|r| r.ticked.is_none() && matches!(r.why, Why::TheirLeader)) else {
                println!("\nNO ROOT THAT IS NOT TICKED IS ABOUT THEIR LEADER: NOT BUILT: the plan tree is built for the end of their leader (the end is one Formula); the other roots' ends are not a formula of this plan.");
                return;
            };
            println!("\nTHE ROOT READ: root {ri}: {} (the first root not ticked whose end is a formula; the roots before it were ticked or are not formulas of this plan)", rs[ri].label);
            let tree = plan_tree(&g, &st, &s, asker, leader, PtParams { k, end_nodes: 200_000, joint_nodes: 20_000, want: 8, nodes }, &j, &show);
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            println!("\nTHE PLAN TREE (our step; the other side's replies, each read from its side as the mirror of the end; down to the end the rules declare). Positions are given as the board part of the position text and whose move.");
            print!("{}", render_plan(&tree));
            let t = &tree.totals;
            println!("\nCOUNTS: nodes {}, joint-plan calls {}, assignments read {}, imagined ends made {}; legal replies of the rules {}, named by the reading {}, do not touch the plan {}, not read {}; spirals dropped {}; lines ended by the rules {}, no plan {}, limit {}, budget {}, not built {}; wall {wall:.1} ms", t.nodes, t.joint_calls, t.assignments, t.imagined_again, t.legal, t.named, t.does_not_touch, t.not_read, t.spirals, t.ended, t.no_plan, t.limit, t.budget, t.not_built);
            println!("SLACK: {}", tree.slack_note);
            // the referee: the sound reading of the whole end at the root, called once, here and nowhere else
            let mut need_rows: Vec<Lit> = vec![];
            let list = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes: 200_000 }, judge: &j, prior: None, xray: true });
            if let Some(e) = list.ends.first() { need_rows.extend(e.need.unmet.iter().cloned()); }
            if need_rows.is_empty() { println!("REFEREE: NOT ASKED: no imagined end at the root"); } else {
                let open: Vec<String> = need_rows.iter().flat_map(|r| r.vars()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                let need = Need { id: "end".into(), side: roles[asker].clone(), served: None, outcome: None, met: vec![], unmet: need_rows, read: vec![], open, rises: None, frame: None };
                let t1 = std::time::Instant::now();
                let ans = ask_need(&NeedAsk { game: &g, board: &st, state: &s, need: &need, side: asker, k, nodes: 20_000, depth: 4, judge: &j, history: std::sync::Arc::new(cs_rep::history::Seen::new()), ordered: false });
                println!("REFEREE (needask::ask_need on the whole end at the root, k {k}): verdict {}; {}; its nodes {}; {:.1} ms; the plan tree's own moves at the root: {:?}", ans.verdict.word(), ans.cause, ans.nodes, t1.elapsed().as_secs_f64() * 1000.0, tree.root.own_needed);
            }
        }
        _ => eprintln!("usage: subgoal_print show \"<position text>\" <k> \"<row>\" | end \"<position text>\" <k>"),
    }
}
