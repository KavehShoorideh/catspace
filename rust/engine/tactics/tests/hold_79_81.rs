//! PLAN 79.81 steps 2 and 3 (SYSTEM_SPEC 11 blocks "THE ANALYSIS CORE, ONE DESIGN" (the KEEP), "A technique is a stretch of moves that ends nearer the goal" (silent is never a no); ledger rows 71, 79, 83, 85). Tests of the piece only: the step that ends the game without our win, and the hold. This file names the game and its units (a test source).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Placed, Place};
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{driven, held_goal, hold_picture, picture_asks, picture_far};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::subgoal::reading::ends_without_our_win;
use cs_tactics::subgoal::{analyse, Analysis, Stretching, Verdict, HOPEFUL_PRIORITY};
use driver::{judge, leader_kind, world};
use std::cell::RefCell;

type S = <KernelGame as Game>::State;

fn ask(fen: &str) -> Analysis {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let (goal, _) = held_goal(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s, 3, END_NODES, &held).expect("a goal toward the held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut cs_rep::working::WorkingMemory, _x: &S| cell.borrow_mut().take().unwrap_or_default();
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, nodes: 500, ..Limits::default() };
    analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&setup))
}

/// Our steps at the position after which the game ends without our win.
fn ending_steps(g: &KernelGame, s: &S) -> Vec<(Place, Place)> {
    g.moves(s).iter().filter(|m| ends_without_our_win(g, &g.apply(s, m), 0).is_some()).map(|m| g.move_ends(s, m)).collect()
}

fn first_steps(a: &Analysis) -> Vec<(Place, Place)> {
    let mut v: Vec<(Place, Place)> = vec![];
    if let Some(p) = &a.plan { if let Some(x) = p.steps.first() { v.push((x.from, x.to)); } }
    for p in &a.plans { if let Some(x) = p.first() { v.push(*x); } }
    for d in a.stretches.iter().flatten() { if let cs_tactics::subgoal::Drop::Found(f) = d { v.push(f.first); } }
    if let Some(h) = &a.hold { v.push(h.first); }
    v
}

/// STEP 2, the fixture where the other leader has one place and a step of ours leaves it none: the step is not the first step of any answer, and the one function says so.
#[test]
fn no_step_that_ends_the_game_without_our_win_is_a_first_step() {
    let g = KernelGame::new("chess", 518).unwrap();
    for fen in ["1k6/8/3K4/Q7/8/8/8/8 w - - 0 1", "8/1k6/3K4/Q7/8/8/8/8 w - - 0 1"] {
        let s = KernelGame::from_fen("chess", fen).unwrap().initial();
        let ending = ending_steps(&g, &s);
        let a = ask(fen);
        let firsts = first_steps(&a);
        println!("OBS 79.81 ends {fen}: steps that end the game without our win {:?}; verdict {:?}; first steps of every answer {:?}", ending, a.shown[0].verdict, firsts);
        assert!(!ending.is_empty() || fen.starts_with("8/1k6"), "the fixture has a step that stalemates: {fen}");
        for e in &ending { assert!(!firsts.contains(e), "{e:?} ends the game without our win and is a first step"); assert!(a.steps.iter().all(|x| x != e), "{e:?} is among the first steps of the means"); }
    }
}

/// The function itself, asked of the rules: a stalemating step is refused; a step that leaves the other side a move is not.
#[test]
fn the_one_function_refuses_the_ending_step_and_nothing_else() {
    let g = KernelGame::new("chess", 518).unwrap();
    let s = KernelGame::from_fen("chess", "1k6/8/3K4/Q7/8/8/8/8 w - - 0 1").unwrap().initial();
    let all = g.moves(&s).len();
    let ending = ending_steps(&g, &s);
    println!("OBS 79.81 ends: {} of {all} steps of ours end the game without our win", ending.len());
    assert!(!ending.is_empty() && ending.len() < all);
}

/// STEP 3, the fixture of the rook line: the verdict is not silent-with-nothing; a stretch or a hold is given, legal, losing no unit; after it the total is not above the value before against every reply (asserted through `picture_far`).
#[test]
fn silent_on_the_stuck_position_gives_a_holding_step() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let fen = "8/k7/2R5/2K5/8/8/8/8 w - - 0 1";
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let a = ask(fen);
    println!("OBS 79.81 hold {fen}: verdict {:?}; hold {:?}", a.shown[0].verdict, a.hold.as_ref().map(|h| (h.first, h.name.clone(), h.cause.clone())));
    let first = match (&a.shown[0].verdict, &a.hold) {
        (Verdict::Hold { first, .. }, Some(h)) => { assert_eq!(*first, h.first); *first }
        (Verdict::Drop { first, .. }, _) => *first,
        (v, _) => panic!("the verdict is silent with nothing: {v:?}"),
    };
    let m = g.find_step(&s, first.0, first.1).expect("the step is legal");
    let s1 = g.apply(&s, &m);
    // no unit of ours is lost
    let kinds = g.kind_names();
    assert!(!g.cells(&s1).into_iter().any(|c| c.0 == 0 && cs_tactics::arrival::exchange(&g, &s1, c.2, &j, &kinds) > 0), "a unit of ours is lost");
    // the total is not above the value before against every reply, for the picture held
    let before = {
        let drv = driven(&g, &j, 0, leader, &s).expect("a driven unit");
        let pics = cs_tactics::drive::pictures(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
        pics.iter().filter_map(|p| picture_far(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, p, &s, &drv).map(|f| (p.place, f.total))).collect::<Vec<_>>()
    };
    let h = a.hold.as_ref();
    if let Some(h) = h {
        let place = g.place_names().iter().position(|x| *x == h.picture).expect("a picture place") as Place;
        let value_before = before.iter().find(|x| x.0 == place).expect("a picture with a distance before").1;
        let pics = cs_tactics::drive::pictures(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
        let p = pics.iter().find(|p| p.place == place).unwrap();
        let mut worst = 0;
        for r in g.moves(&s1) {
            let s2 = g.apply(&s1, &r);
            let sm = if g.mover(&s2) == Some(0) { s2.clone() } else { g.pass(&s2).unwrap() };
            let drv = driven(&g, &j, 0, leader, &sm).expect("a driven unit after the reply");
            let t = picture_far(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, p, &sm, &drv).map(|f| f.total).unwrap_or(0);
            worst = worst.max(t);
            assert!(t <= value_before, "after reply the total {t} is above the value before {value_before}");
        }
        println!("OBS 79.81 hold: the total before {value_before}, the worst after any reply {worst}");
    }
}
