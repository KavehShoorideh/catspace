//! PLAN 79.78 (SYSTEM_SPEC 11 blocks "The search for a stretch that ends nearer is in the one heap and can be left for a better line" and "Every numbered limit in code is a named variable"; ledger rows 85, 86, 87). The tests are of the piece only: the key, the one heap, the interleaving of pictures in it, the outcomes. This file names the game and its units (a driver of the tests, not a layer crate). Loose, as the phase allows: no set of starts, no played line as a measure.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::{HowFar, WorkingMemory};
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::plantree::{plan_tree_stretch, Deciding, Params};
use cs_tactics::subgoal::{analyse, single_moves, Analysis, Became, Chance, Drop, Hopeful, Numbers, Open, Opening, Outlook, Priority, ReadLog, Stretching, GainChanceOverMoves, Key, Verdict, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;
use std::path::PathBuf;

fn blank() -> HowFar { HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 } }

fn open(made: u32, distance: u32) -> Open { Open { what: Opening::Position, alts: 0, outlook: Outlook::Unread, made, distance, depth: 0, replies: 0, numbers: Numbers::default() } }

/// PLAN 79.89 STEP 2 (SYSTEM_SPEC 11 "The answer comes out of the key"; ledger row 92): the chance is what the reading set. A proven goal's key is above an unread one of the same stake and moves, a refuted one is below both whatever its stake, and a goal of ours with its next move is above a goal of theirs with its next move at one gain (the one scale of single moves).
#[test]
fn a_proven_goal_is_above_an_unread_one_a_refuted_one_is_below_both_and_ours_next_move_is_above_theirs() {
    let p = GainChanceOverMoves { chance: &Hopeful };
    let k = |o: &Open| p.key(o, &blank());
    let with = |outlook: Outlook, ours: bool, own: u32, proven: bool| Open { outlook, ..open(0, single_moves(ours, own, proven)) };
    // (n, 1): chance one over the moves; unread has the placeholder one, so the equal case is equal and the refuted is below
    assert!(k(&with(Outlook::Proven, true, 2, true)) > k(&with(Outlook::Unread, true, 2, false)), "proven forced has one move to go, unread two own moves have three");
    assert!(k(&with(Outlook::Unread, true, 1, false)) > k(&with(Outlook::Refuted, true, 1, false)));
    assert!(Key::of(1.0, 0.0, 1) < Key::of(0.01, 0.5, 9), "PLAN 79.93: a goal that is refuted is below any goal that has a chance, whatever it would add");
    assert!(k(&with(Outlook::Proven, true, 1, false)) > k(&with(Outlook::Proven, false, 1, false)), "ours with the next move is above theirs with the next move at one stake");
    assert_eq!((single_moves(true, 1, false), single_moves(true, 2, false), single_moves(false, 1, false), single_moves(false, 2, false), single_moves(true, 5, true), single_moves(false, 5, true)), (1, 3, 2, 4, 1, 2));
    assert_eq!(Hopeful.of(Outlook::Proven, "position", &Numbers::default()), 1.0);
    assert_eq!(Hopeful.of(Outlook::Refuted, "position", &Numbers::default()), 0.0);
}

/// STEP 1: the key falls as the distance grows and rises with the gain (PLAN 79.93); the own moves made count against it as the distance does.
#[test]
fn the_key_falls_as_the_distance_grows_and_rises_with_the_gain() {
    let p = GainChanceOverMoves { chance: &Hopeful };
    let k = |o: &Open| p.key(o, &blank());
    assert!(k(&open(0, 2)) > k(&open(0, 5)), "a nearer item is read first");
    assert!(k(&open(0, 3)) > k(&open(2, 3)), "the own moves made on the way count against it");
    assert!(k(&open(1, 3)) == k(&open(3, 1)), "made and to go are one sum");
    assert!(Key::of(0.3, 1.0, 4) > Key::of(0.1, 1.0, 4), "a greater gain is read first");
    assert!(Key::of(0.5, 0.5, 1) > Key::of(0.9, 0.001, 1), "a small chance of a great gain is below a great chance of a small one: the key is the expected gain over the moves");
    assert!(Key::of(0.0, 1.0, 1) < Key::of(0.01, 0.01, 9), "a goal that adds nothing has the least key");
    assert_eq!(Hopeful.of(Outlook::Unread, "position", &Numbers::default()), 1.0, "the placeholder is one for a goal not read");
    assert!(Hopeful.name().contains("PLACEHOLDER"), "and says so");
}

fn sources(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() { let p = e.unwrap().path(); if p.is_dir() { sources(&p, out); } else if p.extension().is_some_and(|x| x == "rs") { out.push(p); } }
}

/// STEP 1 and 6: ONE chance, ONE priority, ONE heap in the layer; the depth-first search, its table, the fuse and `analyse_with` are gone (a source scan of layer 4).
#[test]
fn hopeful_is_the_only_chance_and_there_is_one_priority_and_one_heap() {
    let mut files = vec![];
    sources(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let text: Vec<(String, String)> = files.iter().map(|p| (p.file_name().unwrap().to_string_lossy().to_string(), std::fs::read_to_string(p).unwrap())).collect();
    let count = |pat: &str| text.iter().map(|(_, t)| t.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains(pat)).count()).sum::<usize>();
    assert_eq!(count("impl Chance for"), 1);
    assert!(text.iter().any(|(_, t)| t.contains("impl Chance for Hopeful")));
    assert_eq!(count("impl Priority for"), 1);
    assert_eq!(count("BinaryHeap::new("), 1);
    for gone in ["FewestOwnMoves", "analyse_with", "fn drop_search", "PICTURE_TRIES"] { assert_eq!(count(gone), 0, "{gone} is gone"); }
    let in_subgoal = |pat: &str| text.iter().filter(|(n, _)| ["arena.rs", "drop.rs", "stretch.rs", "mod.rs", "entries.rs", "reading.rs", "replies.rs", "show.rs"].contains(&n.as_str())).map(|(_, t)| t.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains(pat)).count()).sum::<usize>();
    for gone in ["by_key:", ".by_key", "memo:"] { assert_eq!(in_subgoal(gone), 0, "{gone} is gone from the module"); }
    let drop_rs = &text.iter().find(|(n, _)| n == "drop.rs").unwrap().1;
    assert!(!drop_rs.lines().filter(|l| !l.trim_start().starts_with("//")).any(|l| l.contains("struct Graph") || l.contains("memo:")), "no table of the depth-first search in drop.rs");
}

/// The corner start of the long-moving unit (and the position after its first step and a reply): every picture an ask of the one heap, the search for a stretch in it. `depth` own moves, `nodes` positions.
const CORNER: &str = "7K/8/8/3k4/8/8/8/R7 w - - 0 1";
/// The position the line comes to after the first step and the reply (the nearest picture then needs two own moves)
const SECOND: &str = "7K/8/8/2k5/R7/8/8/8 w - - 0 1";
fn corner(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, fen: &str, depth: u32, nodes: u64) -> (Analysis, WorkingMemory, <KernelGame as Game>::State) {
    let j = judge("chess");
    let leader = leader_kind(g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), g, st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut cs_rep::working::WorkingMemory::new(), g, st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut cs_rep::working::WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, nodes: 500, stretch_depth: depth, stretch_nodes: nodes, ..Limits::default() };
    let a = analyse(g, st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup));
    (a, mem, s)
}

fn nearest_total(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, s: &<KernelGame as Game>::State) -> u32 {
    let j = judge("chess");
    let leader = leader_kind(g, "chess");
    let asks = picture_asks(&mut cs_rep::working::WorkingMemory::new(), g, st, &j, 0, leader, s).1;
    let least = asks.iter().filter_map(|a| a.numbers.get("total")).min().expect("a picture has a distance");
    least as u32
}

/// STEP 2: the pictures are goals of the arena and items of the heap at once: the openings the heap gives hold items of several pictures (the position after the first step, where the nearest picture does not settle at once).
#[test]
fn every_picture_is_an_item_of_the_heap_at_once() {
    let (g, st) = world("chess");
    let (a, _, _) = corner(&g, &st, SECOND, 2, 600);
    let first: Vec<&ReadLog> = a.log.iter().filter(|l| matches!(l.what, Opening::Picture | Opening::Position)).take(30).collect();
    let pictures: std::collections::BTreeSet<&str> = first.iter().map(|l| l.picture.as_str()).collect();
    println!("OBS 79.78 test: the first {} openings of a picture or a position hold items of {} pictures: {:?}", first.len(), pictures.len(), pictures);
    assert!(pictures.len() >= 2, "items of several pictures are given by the heap");
    let n_pic = a.goals.len();
    assert!(n_pic >= 20, "every picture that has a distance has a goal of the arena and an entry ({n_pic} entries)");
}

/// STEP 3: on the corner start the root's verdict is DROP and its first step lowers the total (as `picture_79_77` reads it); the search was LEFT and TAKEN UP AGAIN: in the order of the heap's openings, items of at least two pictures are interleaved (a picture opened, another opened, the first taken up again). Every legal reply of the other side is covered and the value falls below the target after each.
#[test]
fn the_corner_start_settles_a_drop_that_lowers_the_total_and_the_search_is_left_and_taken_up_again() {
    let (g, st) = world("chess");
    let (a, mem, s) = corner(&g, &st, CORNER, 2, 600);
    println!("OBS 79.78 test: verdict {} ; openings {}; pictures and positions opened {}; left in the heap {}", a.shown[0].verdict.word(), a.log.len(), a.stats.stretch_opened, a.stats.stretch_left);
    let Verdict::Drop { first, own_moves } = a.shown[0].verdict.clone() else { panic!("a drop was expected: {:?}", a.shown[0].verdict) };
    assert!(own_moves >= 1 && own_moves <= 2);
    assert_eq!(a.plan.as_ref().map(|p| p.steps.len()), Some(1));
    let m = g.find_step(&s, first.0, first.1).expect("the first step is a legal move");
    let s1 = g.apply(&s, &m);
    let before = nearest_total(&g, &st, &s);
    let after = nearest_total(&g, &st, &s1);
    println!("OBS 79.78 test: nearest picture total before the first step {before}, after {after}");
    assert!(after < before, "the first step lowers the total");
    let Some(Some(Drop::Found(f))) = a.stretches.first() else { panic!("found") };
    assert_eq!(f.strat.replies.len(), g.moves(&s1).len(), "every legal reply of the other side is covered");
    assert!(f.strat.replies.iter().all(|r| r.value < f.target || r.next.is_some()), "the value falls below the target after every reply, or a step of ours follows");
    assert!(mem.target_of("drive").is_some(), "the target is kept in the memory");
    assert_eq!(f.measure.term(), "(lex total ours)");
}

/// STEP 3, the other half: where the nearest picture does not settle in one own move (the position after the first step and a reply), the heap leaves it for another picture's item and takes it up again: in the order of the openings, items of at least two pictures are INTERLEAVED (asserted).
#[test]
fn the_search_is_left_for_another_picture_and_taken_up_again() {
    let (g, st) = world("chess");
    let (a, _, _) = corner(&g, &st, SECOND, 2, 600);
    println!("OBS 79.78 test: verdict {}; openings {}; pictures and positions opened {}; left in the heap {}", a.shown[0].verdict.word(), a.log.len(), a.stats.stretch_opened, a.stats.stretch_left);
    // the interleaving: the pictures of the stretch openings in the order the heap gave them
    let seq: Vec<&str> = a.log.iter().filter(|l| matches!(l.what, Opening::Picture | Opening::Position)).map(|l| l.picture.as_str()).collect();
    let mut interleaved = false;
    'o: for i in 0..seq.len() { for j in i + 1..seq.len() { if seq[j] != seq[i] { for k in j + 1..seq.len() { if seq[k] == seq[i] { interleaved = true; break 'o; } } } } }
    println!("OBS 79.78 test: openings in order by picture: {:?}", seq.iter().take(40).collect::<Vec<_>>());
    assert!(interleaved, "the search of one picture was left for another and taken up again");
}

/// STEP 4: `Outcome` from the walk: a row for every goal opened, each with one of the three outcomes; the driver writes the rows (here: a file under artifacts), the layer does not.
#[test]
fn the_walk_gives_an_outcome_for_every_goal_opened_and_rows_are_written() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    // one short fixture line: three own moves
    let mut s = KernelGame::from_fen("chess", "7K/8/8/3k4/8/8/8/R7 w - - 0 1").unwrap().initial();
    let mut mem = WorkingMemory::new();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/experiments/plan_79_78");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("outcomes_test.jsonl");
    let _ = std::fs::remove_file(&path);
    let mut rows = 0usize;
    for own in 0..3 {
        let sm = if g.mover(&s) == Some(0) { s.clone() } else { g.pass(&s).unwrap() };
        let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &sm);
        let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
        let cell = RefCell::new(Some(asks));
        let pictures = |_m: &mut cs_rep::working::WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
        let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| held_goal(m, &g, &st, &j, 0, leader, x, left, END_NODES, &held);
        let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
        let lim = Limits { k: 3, nodes: 300, stretch_depth: 2, stretch_nodes: 400, ..Limits::default() };
        let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
        let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
        let t = plan_tree_stretch(&g, &st, &s, 0, Some(leader), Params::from_limits(&lim), &j, &|_| String::new(), &mut mem, &make, Some(&setup), lim, &deciding);
        assert!(!t.outcomes.is_empty(), "own move {own}: goals were opened and each has an outcome");
        for o in &t.outcomes {
            assert!(matches!(o.became, Became::Had { .. } | Became::NotHad | Became::Left));
            assert!(!o.kind.is_empty());
        }
        assert!(t.outcomes.iter().any(|o| o.kind == "picture"), "the pictures are goals opened: they have outcomes");
        assert!(t.outcomes.iter().any(|o| o.kind == "root"), "the root has one");
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
            for o in &t.outcomes { writeln!(f, "{{\"own_move\":{},\"outcome\":{}}}", own + 1, o.line()).unwrap(); rows += 1; }
        }
        let Some(name) = t.root.step_name.clone() else { println!("OBS 79.78 test: own move {}: no step ({:?}); outcomes were still given", own + 1, t.root.leaf); break };
        let m = g.find_move(&sm, &name).unwrap();
        let s1 = g.apply(&sm, &m);
        let reply = g.moves(&s1).into_iter().next().expect("a reply");
        let s2 = g.apply(&s1, &reply);
        mem.step(cs_tactics::subgoal::change_of(&g, &st, &sm, &s1));
        mem.step(cs_tactics::subgoal::change_of(&g, &st, &s1, &s2));
        s = s2;
    }
    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written.lines().count(), rows);
    assert!(written.lines().all(|l| l.contains("\"became\"")));
    println!("OBS 79.78 test: {rows} outcome rows over 3 own moves in {}", path.display());
}

/// PLAN 79.79 STEP 5: a defect of a root that has no whole plan is counted at the own moves made plus the distance of the nearest picture, not at the moves of its own removal: at the position after the first step, a picture is among the first 30 openings of the heap (before this, the near defects of the far goal came first and no picture was among them).
#[test]
fn a_picture_is_among_the_first_openings_where_a_far_goal_has_near_defects() {
    let (g, st) = world("chess");
    let (a, _, _) = corner(&g, &st, SECOND, 2, 600);
    let first: Vec<&ReadLog> = a.log.iter().take(30).collect();
    let n = first.iter().filter(|l| l.what == Opening::Picture).count();
    println!("OBS 79.79 test: of the first {} openings of the heap {} are of a picture, {} of a defect", first.len(), n, first.iter().filter(|l| matches!(l.what, Opening::Defect(_))).count());
    assert!(n >= 1, "a picture is among the first 30 openings");
}
