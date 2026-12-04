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
use driver::{judge, leader_kind, world};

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
        _ => eprintln!("usage: subgoal_print show \"<position text>\" <k> \"<row>\" | end \"<position text>\" <k>"),
    }
}
