//! PLAN 79.92 STEPS 1 AND 6, THE PRINT OF THE IMAGINED ENDS KEPT IN THE WORKING MEMORY (SYSTEM_SPEC 11 block "What is known from having read a position is held in the working memory; the other side's goals ... a decision reads both sides", (a); ledger rows 93, 89, 77, 98; piece: tactical reasoner, layer 4). A printing driver, a MEASURE: nothing in the reasoning reads it. It names the game (allowed in an example driver).
//! INTERFACE.
//!   kept_print answers <out.txt> [--clock on] [--skip id,id]       the answers of the three short fixtures (ends in one, ends in two, easy), one core, the records in order, the CLOCK OFF by default (`Limits::move_seconds` unbounded, so `read_until` is None): one line a record `fixture<TAB>id<TAB>step<TAB>kind<TAB>verdict<TAB>won`, and the seconds of each fixture as an OBS line.
//!   kept_print compare <before.txt> <after.txt>     the count of records compared and the count that differ, and each that differs.
//!   kept_print cost                                 the cost of turning an `EndList` into the form of the memory's statement (JSON text) and back, against the making of it, on the first 25 records of each short fixture (PLAN 79.92 (C)): the condition for a typed value beside the statement is that this costs more than a tenth of making it.
//!   kept_print entries <fixture> <id> [--clock on]  asks one record and prints the entries of kind imagined that the memory holds at the end of the decision: each with how often it was found again, how often made, and the size of its read set (PLAN 79.92 (e)).
//!   kept_print check <fixture> [records]            PLAN 79.92 (B), THE CHECK OF THE NARROW READ SET: for the first `records` (default 15) records of a short fixture, from the position of the record every own move and every reply of the other side (the positions a stretch of one own move opens on), the list carried over the step by `endpicture::imagine_end_carried` (the 79.69 read set: the places the picture and arrival's walk looked at, and the units that bear on them) against the list made anew; the count compared (a list kept whole, no candidate made again) and the count that differ. The ends are asked as the stretch's leaf asks them (k one).
//!   `--meter` prints the table by layer at the end (plan 79.90).
#![allow(dead_code)]
#[path = "puzzle_print.rs"]
pub mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::limits::Limits;
use cs_tactics::roots::Given;
use cs_rep::working::WorkingMemory;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{ask_full, records_of, ruled, GAME};

/// The three short fixtures: the name and the text of the file.
pub const SHORT: [(&str, &str); 3] = [
    ("ends_in_one_79_82", include_str!("../tests/fixtures/ends_in_one_79_82.json")),
    ("ends_in_two_79_83", include_str!("../tests/fixtures/ends_in_two_79_83.json")),
    ("easy_79_87", include_str!("../tests/fixtures/easy_79_87.json")),
];

fn given_of() -> (u8, Given) {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (leader, Given { leader, worths })
}

/// The limits of a comparison: the clock off (the seconds of a move unbounded) unless `--clock on`.
fn limits_of(args: &[String]) -> Limits {
    let clock_on = args.iter().position(|a| a == "--clock").and_then(|i| args.get(i + 1)).is_some_and(|x| x == "on");
    let mut lim = Limits::default();
    if !clock_on { lim.move_seconds = f64::INFINITY; }
    // PLAN 79.96: `--lines on` reads the lines standing first (`Limits::lines_first`); the default is the limit's
    if let Some(x) = args.iter().position(|a| a == "--lines").and_then(|i| args.get(i + 1)) { lim.lines_first = x == "on"; }
    // PLAN 79.98: `--aside on|off` sets `Limits::aside_between` (a reading is set aside for a proposal of a higher key); the default is the limit's
    if let Some(x) = args.iter().position(|a| a == "--aside").and_then(|i| args.get(i + 1)) { lim.aside_between = x == "on"; }
    // PLAN 79.99: `--weight on|off` sets `Limits::weight_orders` (the weight of a line is the chance of an unread position of a stretch); the default is the limit's
    if let Some(x) = args.iter().position(|a| a == "--weight").and_then(|i| args.get(i + 1)) { lim.weight_orders = x == "on"; }
    lim
}

fn answers(out: &str, lim: &Limits, args: &[String]) {
    // records the clock-off run cannot finish (no instant ends their asking: they are listed, not compared)
    let mut skip: Vec<String> = args.iter().position(|a| a == "--skip").and_then(|i| args.get(i + 1)).map(|x| x.split(',').map(|y| y.to_string()).collect()).unwrap_or_default();
    if args.iter().any(|a| a == "--resume") { if let Ok(t) = std::fs::read_to_string(format!("{out}.progress")) { for l in t.lines().filter(|l| !l.starts_with("start ")) { if let Some(id) = l.split('\t').nth(1) { skip.push(id.to_string()); } } } }
    let (leader, gv) = given_of();
    let mut lines: Vec<String> = vec![];
    for (name, text) in SHORT {
        let recs = records_of(text).unwrap();
        let mut secs: Vec<f64> = vec![];
        for r in recs.iter().filter(|r| !skip.contains(&r.id)) {
            { use std::io::Write; let _ = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out}.progress")).and_then(|mut f| writeln!(f, "start {name} {}", r.id)); }
            let g = ruled();
            let (_, st) = world(GAME);
            let a = ask_full(&g, &st, &judge(GAME), leader, &gv, r, lim).0;
            lines.push(format!("{name}\t{}\t{}\t{}\t{}\t{}", a.id, a.raw_step.clone().unwrap_or_else(|| "-".into()), a.raw_kind, a.verdict, a.won));
            secs.push(a.seconds);
            if a.seconds > 5.0 { eprintln!("slow record {name} {} {:.1} s", a.id, a.seconds); }
            { use std::io::Write; let _ = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out}.progress")).and_then(|mut f| writeln!(f, "{}\t{:.2}", lines.last().unwrap(), a.seconds)); }
        }
        secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if secs.is_empty() { continue; }
        println!("OBS 79.92 answers {name} (one core, in order, clock {}): records {}, median {:.2} s, most {:.2} s, sum {:.1} s", if lim.move_seconds.is_finite() { "on" } else { "off" }, secs.len(), secs[secs.len() / 2], secs[secs.len() - 1], secs.iter().sum::<f64>());
    }
    lines.push(String::new());
    std::fs::write(out, lines.join("\n")).unwrap();
}

fn compare(a: &str, b: &str) {
    // the first six columns of every finished line of a progress file (or of an answers file), by fixture and record
    let rows = |p: &str| -> std::collections::BTreeMap<(String, String), String> {
        std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.is_empty() && !l.starts_with("start ")).filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); if f.len() < 6 { return None; } Some(((f[0].to_string(), f[1].to_string()), f[..6].join("\t"))) }).collect()
    };
    let (ra, rb) = (rows(a), rows(b));
    let (mut compared, mut differ, mut only_a, mut only_b) = (0usize, 0usize, 0usize, 0usize);
    for (k, x) in &ra { match rb.get(k) { Some(y) => { compared += 1; if x != y { differ += 1; println!("DIFFERS before {x} | after {y}"); } } None => { only_a += 1; println!("ONLY BEFORE {} {}", k.0, k.1); } } }
    for k in rb.keys() { if !ra.contains_key(k) { only_b += 1; println!("ONLY AFTER {} {}", k.0, k.1); } }
    println!("OBS 79.92 compared: records compared {compared}, records that differ {differ}, only in the first file {only_a}, only in the second {only_b}");
}

fn entries(fixture: &str, id: &str, lim: &Limits) {
    use cs_tactics::roots::{decide_through_assembly, end_maker, Params};
    use cs_tactics::subgoal::kept::{made_of, KIND_IMAGINED};
    use cs_tactics::subgoal::entries::{OWNER, OWNER_THEIRS};
    use cs_tactics::subgoal::Stretching;
    let (leader, gv) = given_of();
    let Some((_, text)) = SHORT.iter().find(|(n, _)| *n == fixture) else { eprintln!("no fixture {fixture}"); return };
    let recs = records_of(text).unwrap();
    let Some(r) = recs.iter().find(|r| r.id == id) else { eprintln!("no record {id}"); return };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let game = KernelGame::from_fen(GAME, &r.fen).unwrap();
    let s = game.initial();
    let asker = Game::mover(&g, &s).unwrap();
    let p = Params { k: lim.k, end_nodes: cs_tactics::limits::PUZZLE_END_NODES, tree_nodes: cs_tactics::limits::PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| cs_tactics::drive::picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let t = std::time::Instant::now();
    let an = decide_through_assembly(&puzzle::assembly(), &g, &st, &s, asker, &gv, &p, &j, &*puzzle::worth(), *lim, &mut mem, Some(&setup), cs_tactics::subgoal::shell::Gathering::Off, &|d| d);
    println!("OBS 79.92 entries {fixture} {id}: decided in {:.2} s, the answer's first step {:?}", t.elapsed().as_secs_f64(), an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| (x.from, x.to)));
    let ids = mem.by_kind(KIND_IMAGINED);
    let (mut met_all, mut made_all, mut size_all) = (0u64, 0u64, 0usize);
    let mut shown = 0;
    for id in &ids {
        let e = mem.get(*id).unwrap();
        let (met, made, size) = (mem.meetings(*id), made_of(&mem, *id), e.statement.pattern.len().saturating_sub(1));
        if shown < 12 { println!("OBS 79.92 entry {id}: owner {} name {} met again {} times, made {} times, read set {} literals, wide causes {}", e.owner, e.statement.id, met, made, size, mem.wide_causes_of(*id).len()); shown += 1; }
        met_all += met; made_all += made; size_all += size;
    }
    let of = |o: &str| mem.by_owner(o).iter().filter(|i| mem.get(**i).is_some_and(|e| e.kind == KIND_IMAGINED)).count();
    println!("OBS 79.92 entries {fixture} {id}: {} entries of kind imagined (ours {}, theirs {}), met again {} times in all, made {} times in all, {} literals of read set in all", ids.len(), of(OWNER), of(OWNER_THEIRS), met_all, made_all, size_all);
}

fn check(fixture: &str, count: usize) {
    use cs_tactics::endpicture::{imagine_end, imagine_end_carried, lists_equal, Ask, Carry, EndAsk, Limits as EL, Target};
    let (leader, _gv) = given_of();
    let Some((_, text)) = SHORT.iter().find(|(n, _)| *n == fixture) else { eprintln!("no fixture {fixture}"); return };
    let recs = records_of(text).unwrap();
    let (mut asked, mut whole, mut partial, mut differ) = (0usize, 0usize, 0usize, 0usize);
    let mut shown = 0;
    for r in recs.iter().take(count) {
        let (g, st) = world(GAME);
        let j = judge(GAME);
        let s0 = KernelGame::from_fen(GAME, &r.fen).unwrap().initial();
        let Some(asker) = Game::mover(&g, &s0) else { continue };
        fn mk<'a>(g: &'a KernelGame, st: &'a cs_tactics::sheet::base_graph::Static, j: &'a cs_tactics::ledger::Worth, s: &'a <KernelGame as Game>::State, asker: usize, leader: u8) -> cs_tactics::endpicture::EndAsk<'a, KernelGame, cs_tactics::ledger::Worth> { cs_tactics::endpicture::EndAsk { game: g, board: st, state: s, asker, target: cs_tactics::endpicture::Target { side: 1 - asker, kind: leader, ask: cs_tactics::endpicture::Ask::Ended }, limits: cs_tactics::endpicture::Limits { k: cs_tactics::limits::END_LEAF_K, nodes: cs_tactics::limits::PUZZLE_END_NODES }, judge: j, prior: None, xray: true } }
        let mut base = Carry::new();
        let _ = imagine_end_carried(&mk(&g, &st, &j, &s0, asker, leader), &mut base);
        for m in g.moves(&s0) {
            let s1 = g.apply(&s0, &m);
            if g.outcome(&s1).is_some() { continue; }
            for rp in g.moves(&s1) {
                let s2 = g.apply(&s1, &rp);
                if g.outcome(&s2).is_some() { continue; }
                asked += 1;
                let mut c = base.clone();
                let (carried, stats) = imagine_end_carried(&mk(&g, &st, &j, &s2, asker, leader), &mut c);
                if stats.remade == 0 && stats.new == 0 && stats.kept > 0 {
                    whole += 1;
                    let d = lists_equal(&carried, &imagine_end(&mk(&g, &st, &j, &s2, asker, leader)));
                    if !d.is_empty() { differ += 1; if shown < 20 { shown += 1; println!("DIFFERS {fixture} {} after {} {}: {:?}", r.id, g.move_name(&s0, &m), g.move_name(&s1, &rp), d); } }
                } else if stats.kept > 0 { partial += 1; }
            }
        }
    }
    println!("OBS 79.92 check {fixture} (the first {count} records, one own move and one reply): positions asked {asked}, the list kept whole (the count compared) {whole}, some candidates kept and some made again {partial}, the count that differ {differ}");
}

fn cost() {
    use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EL, Target};
    let (leader, gv) = given_of();
    let _ = &gv;
    for (name, text) in SHORT {
        let recs = records_of(text).unwrap();
        let (mut make, mut turn, mut n_ends, mut n_pos) = (0.0f64, 0.0f64, 0usize, 0usize);
        for r in recs.iter().take(25) {
            let g = ruled();
            let (_, st) = world(GAME);
            let j = judge(GAME);
            let game = KernelGame::from_fen(GAME, &r.fen).unwrap();
            let s = game.initial();
            let Some(asker) = cs_game::Game::mover(&g, &s) else { continue };
            let foe = 1 - asker;
            let a = EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: foe, kind: leader, ask: Ask::Ended }, limits: EL { k: 2, nodes: 200_000 }, judge: &j, prior: None, xray: true };
            let t = std::time::Instant::now();
            let list = imagine_end(&a);
            make += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let text = cs_rep::serde_json::to_string(&cs_tactics::subgoal::kept::list_form(&list)).unwrap(); let back = cs_rep::serde_json::from_str::<cs_rep::serde_json::Value>(&text).ok().and_then(|v| cs_tactics::subgoal::kept::list_of_form(&v).ok()); assert!(back.as_ref().is_some_and(|b| cs_tactics::endpicture::lists_equal(&list, b).is_empty()), "the form reads back equal"); std::hint::black_box(&back);
            turn += t.elapsed().as_secs_f64();
            n_ends += list.ends.len();
            n_pos += 1;
        }
        println!("OBS 79.92 cost {name}: {n_pos} positions, {n_ends} ends; making {:.4} s; the whole list to the form's text and back (equal, checked) {:.4} s; ratio {:.3}", make, turn, turn / make.max(1e-9));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let metered = cs_rep::meter::args_on(&args);
    // PLAN 79.104: `--assembly <name>` and `--with <door>=<kind>` (the default is `main`)
    match puzzle::assembly_from_args(&args) { Ok(a) => puzzle::set_assembly(a), Err(e) => { eprintln!("{e}"); return; } }
    let lim = limits_of(&args);
    match (args.first().map(|x| x.as_str()), args.get(1), args.get(2)) {
        (Some("answers"), Some(out), _) => answers(out, &lim, &args),
        (Some("compare"), Some(a), Some(b)) => compare(a, b),
        (Some("entries"), Some(f), Some(id)) => entries(f, id, &lim),
        (Some("check"), Some(f), n) => check(f, n.and_then(|x| x.parse().ok()).unwrap_or(15)),
        (Some("cost"), _, _) => cost(),
        _ => eprintln!("usage: kept_print answers <out.txt> [--clock on] [--skip id,id] | compare <a> <b> | entries <fixture> <id> | check <fixture> [records] | cost  [--meter]"),
    }
    if metered { cs_rep::meter::print_total(1, None); }
}
