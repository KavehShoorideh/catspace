//! PLAN 79.99 (SYSTEM_SPEC 11 "The weight of a line: what a position is worth reading is divided among the replies of the side that defends; a forced reply keeps it whole"; ledger rows 104, 103, 92). Tests of the piece only, on named positions.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::{HowFar, WorkingMemory};
use cs_tactics::drive::picture_asks;
use cs_tactics::ledger::Worth;
use cs_tactics::limits::Limits;
use cs_tactics::roots::{end_maker, win_roots, Given, Params as RootParams};
use cs_tactics::subgoal::{analyse, Analysis, Chance, GainChanceOverMoves, Hopeful, Numbers, Open, Opening, Outlook, Priority, PosTrace, Stretching, HOPEFUL_PRIORITY};
use driver::{given, judge, leader_kind, world};

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// A position where the end is had in two own moves, and one where several kinds of goal wait together.
const END_IN_TWO: &str = "2k5/7p/pBp2N2/6p1/5R1q/1B4bb/PPP3P1/6QK b - - 0 24";
const MANY: &str = "rn2k1r1/1p2bp2/q1p1p1n1/3pPpNQ/p2P1P2/P1PN3P/1P4P1/R1B2RK1 b q - 0 18";

/// The stretch of the end of the game for us, read in one run at `fen` with the weight on or off.
fn read(fen: &str, weight: bool) -> Analysis {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let lim = Limits { move_seconds: f64::INFINITY, stretch_depth: 2, stretch_nodes: Limits::default().win_nodes, weight_orders: weight, ..Limits::default() };
    let mut mem0 = WorkingMemory::new();
    let ends: Vec<_> = win_roots(&mut mem0, &g, &st, &s, asker, &gv, &p, &j).into_iter().flat_map(|r| r.ends).collect();
    assert!(!ends.is_empty());
    analyse(&g, &st, &s, asker, &ends, &HOPEFUL_PRIORITY, &j, lim, &mut WorkingMemory::new(), Some(&stretch))
}

fn open(weight: f64, outlook: Outlook) -> Open { Open { what: Opening::Position, alts: 0, outlook, weight, made: 1, distance: 2, depth: 1, replies: 0, numbers: Numbers::default() } }
fn blank() -> HowFar { HowFar { progress: 0.0, own_needed: None, slack: None, at_start: 0.0, best: 0.0, best_at: 0, since: 0, unmet: 0, parts: 0 } }

/// Every position of the trace: its weight is its parent's over the count of replies of the step it stands behind, the divisors are the line's counts, a single reply keeps the weight whole. Returns (positions, positions behind a single reply, positions behind several).
fn walk(p: &PosTrace, count: &mut (usize, usize, usize)) {
    count.0 += 1;
    let product: f64 = p.divided.iter().map(|n| 1.0 / *n as f64).product();
    assert!((p.weight - product).abs() < 1e-12, "the weight {} is the product of one over the counts {:?}", p.weight, p.divided);
    for m in &p.moves {
        let n = m.replies.len();
        for r in &m.replies {
            let Some(c) = &r.child else { continue };
            let mut d = p.divided.clone();
            d.push(n);
            assert_eq!(c.divided, d, "a position's divisors are its parent's and the count of replies of the step");
            assert!((c.weight - p.weight / n as f64).abs() < 1e-12, "the weight is the parent's over the replies");
            if n == 1 { assert_eq!(c.weight, p.weight, "a single reply keeps the weight whole"); count.1 += 1; } else { assert!(c.weight < p.weight); count.2 += 1; }
            walk(c, count);
        }
    }
}

/// (d, first part) The weight is made as written: root 1; a position after a reply, its parent's over the count of legal replies; a forced reply keeps it whole. It is made with the switch off too (the print and the rows read it).
#[test]
fn the_weight_is_the_parent_over_the_count_of_replies_and_a_forced_reply_keeps_it() {
    for (fen, on) in [(END_IN_TWO, true), (END_IN_TWO, false), (MANY, true)] {
        let an = read(fen, on);
        let tr = an.trace.as_ref().expect("a stretch was asked");
        let mut count = (0, 0, 0);
        for pic in &tr.pictures { if let Some(root) = &pic.root { assert_eq!(root.weight, 1.0, "the root is 1"); assert!(root.divided.is_empty()); walk(root, &mut count); } }
        println!("OBS 79.99 test: {fen} switch {on}: positions {} in the traces, {} behind a single reply (weight kept whole), {} behind several (weight divided)", count.0, count.1, count.2);
        assert!(count.2 > 0, "some reply was one of several");
    }
}

/// (d) Two positions of one stretch with equal own moves and distance, one behind a single reply and one behind a reply out of many: with the weight in the item the first has the greater key; proven and refuted items keep one and nought whatever the weight; an item with no line (weight 1) is as the placeholder gave it.
#[test]
fn the_heavier_line_has_the_greater_key_and_proven_and_refuted_keep_one_and_nought() {
    let p = GainChanceOverMoves { chance: &Hopeful };
    let (forced, wide) = (p.key(&open(1.0, Outlook::Unread), &blank()), p.key(&open(1.0 / 30.0, Outlook::Unread), &blank()));
    assert!(forced > wide, "behind a single reply the item is read first");
    assert_eq!((forced.chance, wide.chance), (1.0, 1.0 / 30.0), "the chance of an unread position is its weight");
    assert_eq!(forced.moves, wide.moves, "the moves are the same: only the chance differs");
    assert_eq!(p.key(&open(0.125, Outlook::Proven), &blank()).chance, 1.0);
    assert_eq!(p.key(&open(0.125, Outlook::Refuted), &blank()).chance, 0.0);
    assert_eq!(Hopeful.of_line(Outlook::Unread, 0.25), 0.25);
    // an item that is no position (a picture, a defect) keeps the placeholder's chance whatever weight it was given
    let picture = Open { what: Opening::Picture, ..open(0.25, Outlook::Unread) };
    assert_eq!(p.key(&picture, &blank()).chance, 1.0);
    // the switch off puts weight 1 into the item: the order is the placeholder's
    assert_eq!(p.key(&open(1.0, Outlook::Unread), &blank()).chance, Hopeful.of(Outlook::Unread, "position", &Numbers::default()));
}

/// (d) In one reading the order of the positions of a picture that were put in the heap together and have the same own moves and distance follows the weight, the heavier first, with the switch on; with it off every position has chance one.
#[test]
fn the_heavier_of_two_equal_positions_is_opened_first() {
    let on = read(MANY, true);
    let off = read(MANY, false);
    let mut pairs = 0usize;
    let mut distinct = 0usize;
    for (i, a) in on.log.iter().enumerate() {
        if a.what != Opening::Position || a.made != 1 { continue; }
        for b in on.log.iter().skip(i + 1) {
            if b.what != Opening::Position || b.made != 1 || b.picture != a.picture || b.distance != a.distance { continue; }
            pairs += 1;
            assert!(a.chance >= b.chance, "of two positions put in together with equal own moves and distance the heavier is opened first ({} before {})", a.chance, b.chance);
            if a.chance > b.chance { distinct += 1; }
        }
    }
    println!("OBS 79.99 test: positions opened {} (switch on), {} (off); pairs of equal own moves and distance in one picture {pairs}, of them with different weights {distinct}; positions with chance below one: on {}, off {}", on.log.iter().filter(|l| l.what == Opening::Position).count(), off.log.iter().filter(|l| l.what == Opening::Position).count(), on.log.iter().filter(|l| l.what == Opening::Position && l.chance < 1.0).count(), off.log.iter().filter(|l| l.what == Opening::Position && l.chance < 1.0).count());
    assert!(pairs > 0);
    assert!(off.log.iter().filter(|l| l.what == Opening::Position).all(|l| l.chance == 1.0), "with the switch off the placeholder rules");
}

/// (3) The rows of calibration are gathered with the switch off too, are the same positions either way where the reading is the same, and count the positions under a proven goal no more than the positions read.
#[test]
fn the_rows_of_calibration_are_gathered_with_the_switch_off_too() {
    for on in [false, true] {
        let an = read(END_IN_TWO, on);
        let s = an.stretch_stats.as_ref().expect("stats");
        let (r, p): (u64, u64) = (s.weight_read.iter().sum(), s.weight_proven.iter().sum());
        println!("OBS 79.99 test: switch {on}: read by halvings of the weight {:?}, under a proven goal {:?}", s.weight_read, s.weight_proven);
        assert!(r > 0 && p <= r);
        assert!(s.weight_read.iter().zip(s.weight_proven.iter()).all(|(a, b)| b <= a));
        assert!(s.weight_read[0] >= 1, "the root has weight 1");
    }
}
