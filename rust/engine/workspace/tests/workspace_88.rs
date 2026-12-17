//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE TESTS OF EACH PART of the working space: each part does what its door says, on small made positions
//! of a tiny game written here (THE ROW), with made kinds of `Estimate` and `Facts`. Nothing here asks whether the whole plays well: no match, no puzzle set, no corpus.
//! PLAN 88 stage S2b (ledger rows 147, 150): the producer `AfterEachMove` posts, under a move that leaves a unit to be taken, an item whose stake by the balance is below 0, and
//! nothing under a move that leaves nothing; stepped small it posts what it posts in one step; an item found under a move takes part only in that move's column, calculated 1
//! there; the assembly with it decides the same twice and never asks a calculator of such an item.
//! PLAN 88, THE REPAIR OF THE UNREAD COLUMN (SYSTEM_SPEC 11, the blocks on the working space): `AfterEachMove` read under one move posts what the undirected reading
//! posts there, and the rest afterwards, nothing twice; with a made slow producer, the kind kept of the door `Unread` stops on a column it never read (the defect),
//! the kind used reads under the held move, then under the contender, and stops on a column read; the same with `AfterEachMove` itself; each decides the same
//! twice; under the kind kept a decision is the build before's (its move, stop, positions, items, trace and askings on twelve decisions as that build printed them).
//! The helper `parts` hands the kind used (`WorstUnread`, a unit of the row worth one); a test that asserts the build before's behaviour names the kind kept.
//! PLAN 88 stage S8 (a stake is proven by a goal that names it): with a made kind of the door `Levels` for the row (`RowLevels`: the won end, then 2 and 1, each
//! unit worth one, the exchange read as one take back), the producers by levels post each first move at its highest level only, with the stake of that level,
//! ours under the first move itself; a stake the producer set survives `fill`; our own producer unread keeps a column's high above its low (the kind used of
//! `Unread`) and is read under the held move and the contenders before the stop, where the kind kept stops at once; the assembly by levels decides the same
//! twice and does not play the move that leaves a unit to be taken.
use cs_game::{Game, Role};
use cs_workspace::aim::ToWin;
use cs_workspace::clock::EvenShare;
use cs_workspace::kinds::after_each::AfterEachMove;
use cs_workspace::kinds::by_order::{ByOrderCalculator, ByOrderProducer, Goal};
use cs_workspace::kinds::ends::{EndsCalculator, EndsProducer};
use cs_workspace::kinds::levels::{AfterEachMoveByLevels, ByOrderByLevels};
use cs_workspace::kinds::{Both, InItsOwnDecision};
use cs_workspace::record;
use cs_workspace::record::record;
use cs_workspace::table;
use cs_workspace::unread::{NothingUnread, WorstUnread};
use cs_workspace::*;
use std::cell::Cell;
use std::sync::Arc;

/// THE ROW: units of two sides on a short row. A unit steps one cell left or right, onto an empty cell or onto a unit of the other side, which it takes. A side with no unit has lost;
/// a side to move with no step, or the count of plies reaching `limit`, ends the game shared. A side may pass (the count of plies does not move).
#[derive(Clone, Copy)]
struct Row { limit: u32 }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct S { cells: Vec<i8>, to_move: usize, ply: u32 }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct M { from: usize, to: usize }

const EMPTY: i8 = -1;
const ROW: Row = Row { limit: 100 };

impl Row {
    fn steps(&self, s: &S) -> Vec<M> {
        let me = s.to_move as i8;
        let mut out = vec![];
        for i in 0..s.cells.len() {
            if s.cells[i] != me { continue; }
            if i > 0 && s.cells[i - 1] != me { out.push(M { from: i, to: i - 1 }); }
            if i + 1 < s.cells.len() && s.cells[i + 1] != me { out.push(M { from: i, to: i + 1 }); }
        }
        out
    }
}

impl Game for Row {
    type State = S;
    type Move = M;
    fn name(&self) -> String { "row".into() }
    fn roles(&self) -> Vec<String> { vec!["first".into(), "second".into()] }
    fn initial(&self) -> S { at("A.BA.B") }
    fn mover(&self, s: &S) -> Option<Role> { if self.outcome(s).is_some() { None } else { Some(s.to_move) } }
    fn turn(&self, s: &S) -> Role { s.to_move }
    fn moves(&self, s: &S) -> Vec<M> { if self.outcome(s).is_some() { vec![] } else { self.steps(s) } }
    fn apply(&self, s: &S, m: &M) -> S {
        let mut c = s.cells.clone();
        c[m.to] = c[m.from];
        c[m.from] = EMPTY;
        S { cells: c, to_move: 1 - s.to_move, ply: s.ply + 1 }
    }
    fn outcome(&self, s: &S) -> Option<Vec<i64>> {
        let count = |r: i8| s.cells.iter().filter(|c| **c == r).count();
        if count(0) == 0 { return Some(vec![0, 100]); }
        if count(1) == 0 { return Some(vec![100, 0]); }
        if s.ply >= self.limit || self.steps(s).is_empty() { return Some(vec![50, 50]); }
        None
    }
    fn move_name(&self, s: &S, m: &M) -> String { format!("{}{}{}", m.from, if s.cells[m.to] == EMPTY { "-" } else { "x" }, m.to) }
    fn key(&self, s: &S) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in s.cells.iter().map(|c| *c as u8 as u64).chain([s.to_move as u64, s.ply as u64]) { h = (h ^ v).wrapping_mul(0x0100_0000_01b3); }
        h
    }
    fn pass(&self, s: &S) -> Option<S> { if self.outcome(s).is_some() { None } else { Some(S { to_move: 1 - s.to_move, ..s.clone() }) } }
    fn units(&self, s: &S) -> Vec<(Role, String)> { s.cells.iter().filter(|c| **c >= 0).map(|c| (*c as Role, "unit".to_string())).collect() }
}

/// A position of the row: 'A' the first side's unit, 'B' the second's, '.' empty; the first side to move.
fn at(row: &str) -> S { at_ply(row, 0) }
fn at_ply(row: &str, ply: u32) -> S { S { cells: row.chars().map(|c| match c { 'A' => 0, 'B' => 1, _ => EMPTY }).collect(), to_move: 0, ply } }
fn mv(from: usize, to: usize) -> M { M { from, to } }

/// The goal "this move takes a unit".
fn takes() -> Goal<Row> { Box::new(|s: &S, m: &M| s.cells[m.to] != EMPTY) }
/// The goal "a unit of the first side steps onto the last cell".
fn far_end() -> Goal<Row> { Box::new(|s: &S, m: &M| s.cells[m.from] == 0 && m.to + 1 == s.cells.len()) }

/// A made estimate: one half, plus a little for each of our items by its chance, less as much for each of theirs; a position by the units of each side.
struct Linear;
const WEIGHT: f64 = 0.05;
fn spread(x: f64) -> Wdl { let w = x.clamp(0.0, 1.0); Wdl { win: w, draw: 0.0, loss: 1.0 - w } }
impl Estimate<Row> for Linear {
    fn name(&self) -> &'static str { "linear" }
    fn of_move(&self, _g: &Row, _s: &S, _d: Role, _m: &M, standing: &[Standing], _senses: &[(&'static str, f64)]) -> Wdl {
        spread(0.5 + standing.iter().map(|x| if x.ours { WEIGHT * x.chance } else { -WEIGHT * x.chance }).sum::<f64>())
    }
    fn of_state(&self, _g: &Row, s: &S, d: Role) -> Wdl {
        let ours = s.cells.iter().filter(|c| **c == d as i8).count() as f64;
        let theirs = s.cells.iter().filter(|c| **c >= 0 && **c != d as i8).count() as f64;
        spread(0.5 + 0.1 * (ours - theirs))
    }
}

/// Made facts: the count of units.
struct Units;
impl Facts<Row> for Units {
    fn of(&self, g: &Row, s: &S, _d: Role) -> Vec<String> { vec![format!("units {}", g.units(s).len())] }
}

/// A made calculator that cannot answer: every cell comes back not yet known, having read nothing.
struct Mute;
impl Calculator<Row> for Mute {
    fn name(&self) -> &'static str { "mute" }
    fn asks(&self, _g: &Row, _s: &S, _i: &Item<Row>, _m: &M) -> bool { true }
    fn cost(&self, _g: &Row, _s: &S, _i: &Item<Row>, _m: &M) -> u64 { 1 }
    fn ask(&mut self, _g: &Row, _s: &S, _i: &Item<Row>, _m: &M, _a: u64) -> Answer { Answer { low: 0.0, high: 1.0, how: How::NotAsked, spent: 0 } }
}

/// A made sense that counts its readings.
struct Counted<'c>(&'c Cell<u32>);
impl Sense<Row> for Counted<'_> {
    fn name(&self) -> &'static str { "counted" }
    fn unit(&self) -> &'static str { "readings" }
    fn read(&self, _g: &Row, _s: &S, _d: Role, _t: &Table<Row>) -> f64 { self.0.set(self.0.get() + 1); 0.0 }
}

fn parts<'a>(l: &Limits, est: &'a Linear, facts: &'a Units) -> Parts<'a, Row> {
    Parts {
        producers: vec![Box::new(ByOrderProducer::new("by_order:first", "takes", takes(), 0, l)), Box::new(ByOrderProducer::new("by_order:second", "takes", takes(), 1, l))],
        calculator: Box::new(ByOrderCalculator::new(takes(), l)),
        facts,
        estimate: est,
        stake: Box::new(cs_workspace::stake::ByEstimate),
        senses: vec![],
        clock: Box::new(EvenShare::new(l)),
        aim: Box::new(ToWin),
        unread: worst_unread(),
    }
}

/// The kind used of the door `Unread` for THE ROW: the greatest worth the other side could take is one unit, each unit worth one.
fn worst_unread<'a>() -> Box<dyn Unread<Row> + 'a> { Box::new(WorstUnread::<Row> { worst: Box::new(|_g: &Row, _s: &S, _side: Role| 1.0), at_the_clock: false }) }

fn plenty() -> Time { Time { left: 1_000_000, spent: 0, played: 0 } }

fn item(side: Role, line: Vec<M>, end: S, from: &'static str) -> Item<Row> {
    Item { id: 0, at: 7, side, line, end, goal: "takes".into(), now: vec![], then: vec![], stake: None, from, under: None, soon: 1 }
}

/// The held move has no lower low than any other move.
fn held_is_greatest_low(d: &Decision<Row>) -> bool {
    let j = d.table.moves.iter().position(|m| *m == d.played).expect("the played move is a column");
    d.ranges.iter().all(|r| d.ranges[j].low >= r.low)
}

/// The position of most tests: first side's moves 0-1, 3x2, 3-4; the second side, after a pass, 2-1, 2x3, 5-4.
fn p1() -> S { at("A.BA.B") }

#[test]
fn table_standing_both_ways() {
    let (g, s, l) = (ROW, p1(), Limits::default());
    let calc = ByOrderCalculator::new(takes(), &l);
    let mut t = table::empty(&g, &s);
    assert_eq!(t.moves, vec![mv(0, 1), mv(3, 2), mv(3, 4)]);
    assert_eq!(table::add(&g, &s, &mut t, item(0, vec![mv(3, 2)], s.clone(), "x"), &calc, &l), Some(0));
    assert_eq!(table::add(&g, &s, &mut t, item(1, vec![mv(2, 3)], s.clone(), "x"), &calc, &l), Some(1));
    // an opportunity takes part only under its own first move; a threat under every move
    assert!(!table::takes_part(&t.cells[0][0]) && table::takes_part(&t.cells[0][1]) && !table::takes_part(&t.cells[0][2]));
    assert!(t.cells[1].iter().all(|a| *a == table::UNASKED));
    t.cells[1][0] = Answer { low: 1.0, high: 1.0, how: How::Calculated, spent: 3 };
    // column 1, both unanswered: against us the opportunity's low and the threat's high; for us the reverse
    let against = table::standing(&t, 0, 1, true);
    assert_eq!(against.iter().map(|x| (x.ours, x.chance)).collect::<Vec<_>>(), vec![(true, 0.0), (false, 1.0)]);
    let for_us = table::standing(&t, 0, 1, false);
    assert_eq!(for_us.iter().map(|x| (x.ours, x.chance)).collect::<Vec<_>>(), vec![(true, 1.0), (false, 0.0)]);
    // column 0: the opportunity takes no part; the threat is answered and gives its value either way
    for a in [true, false] {
        let st = table::standing(&t, 0, 0, a);
        assert_eq!(st.len(), 1);
        assert_eq!((st[0].ours, st[0].chance, st[0].how), (false, 1.0, How::Calculated));
    }
}

#[test]
fn table_add_dedupes_caps_and_orders_by_stake() {
    let (g, s) = (ROW, p1());
    let l = Limits { items: 3, ..Limits::default() };
    let calc = ByOrderCalculator::new(takes(), &l);
    let mut t = table::empty(&g, &s);
    assert_eq!(table::add(&g, &s, &mut t, item(0, vec![mv(3, 2)], s.clone(), "x"), &calc, &l), Some(0));
    assert_eq!(table::add(&g, &s, &mut t, item(0, vec![mv(3, 2)], s.clone(), "y"), &calc, &l), None, "same key, side and line");
    assert_eq!(table::add(&g, &s, &mut t, item(1, vec![mv(2, 3)], s.clone(), "x"), &calc, &l), Some(1));
    assert_eq!(table::add(&g, &s, &mut t, item(1, vec![mv(5, 4)], s.clone(), "x"), &calc, &l), Some(2));
    assert_eq!(table::add(&g, &s, &mut t, item(1, vec![mv(2, 1)], s.clone(), "x"), &calc, &l), None, "the cap");
    t.items[0].stake = Some(0.1);
    t.items[1].stake = Some(-0.3);
    t.cells[1][2] = Answer { low: 0.0, high: 0.0, how: How::Calculated, spent: 9 };
    table::order(&mut t);
    assert_eq!(t.items.iter().map(|x| x.id).collect::<Vec<_>>(), vec![1, 0, 2], "by the size of the stake, no stake last");
    assert_eq!(t.cells[0][2].spent, 9, "the row moved with its item");
}

#[test]
fn clock_even_share() {
    let (g, s) = (ROW, p1());
    let c = EvenShare { moves_to_go: 10 };
    let t0 = Time { left: 1000, spent: 0, played: 0 };
    assert_eq!(c.share(&t0), 100);
    assert_eq!(Clock::<Row>::risk(&c, &g, &s, &t0, 100), 0.0);
    assert_eq!(Clock::<Row>::risk(&c, &g, &s, &t0, 101), 1.0);
    let t1 = Time { spent: 60, ..t0 };
    assert_eq!(Clock::<Row>::risk(&c, &g, &s, &t1, 40), 0.0);
    assert_eq!(Clock::<Row>::risk(&c, &g, &s, &t1, 41), 1.0);
    assert_eq!(EvenShare::new(&Limits::default()).moves_to_go, Limits::default().moves_to_go);
}

#[test]
fn aim_to_win() {
    assert!((ToWin.worth(&Wdl { win: 0.5, draw: 0.4, loss: 0.1 }) - 0.7).abs() < 1e-12);
    assert_eq!(ToWin.worth(&Wdl { win: 0.0, draw: 0.0, loss: 1.0 }), 0.0);
}

#[test]
fn stops_one_move() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = at("AB.B");
    assert_eq!(g.moves(&s).len(), 1);
    let mut p = parts(&l, &est, &facts);
    let d = decide(&g, &s, 0, &mut p, &plenty(), &l);
    assert_eq!(d.stop, Stop::OneMove);
    assert_eq!((d.played.clone(), d.spent, d.ranges.len()), (mv(0, 1), 0, 1));
    assert!(held_is_greatest_low(&d));
}

#[test]
fn stops_separated() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let mut p = parts(&l, &est, &facts);
    let d = decide(&g, &s, 0, &mut p, &plenty(), &l);
    assert_eq!(d.stop, Stop::Separated, "{}", record(&g, &s, &d));
    assert_eq!(d.played, mv(3, 2));
    assert!(held_is_greatest_low(&d));
    let j = d.table.moves.iter().position(|m| *m == d.played).unwrap();
    assert!(d.ranges.iter().enumerate().all(|(k, r)| k == j || d.ranges[j].low >= r.high));
    assert!(d.trace.iter().any(|x| matches!(x, Did::Asked { .. })));
    // every item got its stake and its facts from the doors
    assert!(d.table.items.iter().all(|x| x.stake.is_some() && !x.now.is_empty() && !x.then.is_empty()));
}

#[test]
fn stops_nothing_left() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let mut p = parts(&l, &est, &facts);
    p.calculator = Box::new(Mute);
    let d = decide(&g, &s, 0, &mut p, &plenty(), &l);
    assert_eq!(d.stop, Stop::NothingLeft, "{}", record(&g, &s, &d));
    assert!(held_is_greatest_low(&d));
    assert!(d.trace.iter().any(|x| matches!(x, Did::Asked { .. })));
}

#[test]
fn stops_time_risk() {
    let (g, est, facts) = (ROW, Linear, Units);
    // the share is 120 positions: the producers' slices fit, an asking of 500 does not
    let l = Limits { producer_step: 50, ask_step: 500, moves_to_go: 30, ..Limits::default() };
    let time = Time { left: 30 * 120, spent: 0, played: 0 };
    let s = p1();
    let mut p = parts(&l, &est, &facts);
    let d = decide(&g, &s, 0, &mut p, &time, &l);
    assert_eq!(d.stop, Stop::TimeRisk, "{}", record(&g, &s, &d));
    assert!(d.trace.iter().any(|x| matches!(x, Did::Produced { .. })));
    assert!(!d.trace.iter().any(|x| matches!(x, Did::Asked { .. })));
    assert!(d.spent <= 120);
    // no time at all: nothing is read, a move is still held
    let mut p = parts(&l, &est, &facts);
    let d = decide(&g, &s, 0, &mut p, &Time { left: 0, spent: 0, played: 0 }, &l);
    assert_eq!((d.stop, d.spent), (Stop::TimeRisk, 0));
    assert_eq!(d.ranges.len(), 3);
}

#[test]
fn same_input_same_trace() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let mut a = parts(&l, &est, &facts);
    let mut b = parts(&l, &est, &facts);
    let (da, db) = (decide(&g, &s, 0, &mut a, &plenty(), &l), decide(&g, &s, 0, &mut b, &plenty(), &l));
    assert_eq!(da.trace, db.trace);
    assert_eq!(record(&g, &s, &da), record(&g, &s, &db));
    assert_eq!((da.played, da.stop, da.spent), (db.played, db.stop, db.spent));
}

#[test]
fn senses_read_once() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let n = Cell::new(0);
    let mut p = parts(&l, &est, &facts);
    p.senses.push(Box::new(Counted(&n)));
    let d = decide(&g, &p1(), 0, &mut p, &plenty(), &l);
    assert!(d.trace.len() > 3);
    assert_eq!(n.get(), 1);
}

#[test]
fn by_order_producer_finds_threat_and_opportunity() {
    let (g, l, s) = (ROW, Limits::default(), p1());
    let mut ours = ByOrderProducer::new("by_order:first", "takes", takes(), 0, &l);
    Producer::<Row>::start(&mut ours, &g, &s, 0);
    let st = ours.step(&g, &s, 10_000);
    assert!(st.done);
    assert_eq!(st.items.iter().map(|x| (x.side, x.line.clone())).collect::<Vec<_>>(), vec![(0, vec![mv(3, 2)])]);
    assert_eq!(st.items[0].end, g.apply(&s, &mv(3, 2)));
    let mut theirs = ByOrderProducer::new("by_order:second", "takes", takes(), 1, &l);
    Producer::<Row>::start(&mut theirs, &g, &s, 0);
    let st = theirs.step(&g, &s, 10_000);
    assert!(st.done && st.spent > 0);
    assert_eq!(st.items.iter().map(|x| (x.side, x.line.clone(), x.from, x.goal.as_str())).collect::<Vec<_>>(), vec![(1, vec![mv(2, 3)], "by_order:second", "takes")]);
    assert_eq!(st.items[0].at, g.key(&s));
}

#[test]
fn by_order_producer_names_an_order_one_line_and_is_stepped() {
    let (g, l) = (ROW, Limits::default());
    let s = at("B...A..");
    let mut p = ByOrderProducer::new("by_order:first", "far end", far_end(), 0, &l);
    Producer::<Row>::start(&mut p, &g, &s, 0);
    // small steps: each reads at most its allowance and goes on from where it stopped
    let mut items = vec![];
    let mut steps = 0;
    loop {
        let st = p.step(&g, &s, 2);
        assert!(st.spent <= 2);
        items.extend(st.items);
        steps += 1;
        if st.done { break; }
        assert!(steps < 100, "the stepped producer does not finish");
    }
    assert!(steps > 1);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].line, vec![mv(4, 5), mv(5, 6)], "the first move and the move that has the goal once the other side passes");
    assert_eq!(items[0].end.cells[6], 0);
}

#[test]
fn by_order_calculator_answers_leave_and_remove() {
    let (g, l, s) = (ROW, Limits::default(), p1());
    let mut c = ByOrderCalculator::new(takes(), &l);
    let threat = item(1, vec![mv(2, 3)], s.clone(), "by_order:second");
    let opportunity = item(0, vec![mv(3, 2)], s.clone(), "by_order:first");
    assert!(c.asks(&g, &s, &threat, &mv(0, 1)) && c.asks(&g, &s, &threat, &mv(3, 4)));
    assert!(c.asks(&g, &s, &opportunity, &mv(3, 2)) && !c.asks(&g, &s, &opportunity, &mv(0, 1)));
    let leave = c.ask(&g, &s, &threat, &mv(0, 1), 1000);
    assert_eq!((leave.low, leave.high, leave.how), (1.0, 1.0, How::Calculated));
    let remove = c.ask(&g, &s, &threat, &mv(3, 2), 1000);
    assert_eq!((remove.low, remove.high, remove.how), (0.0, 0.0, How::Calculated));
    let own = c.ask(&g, &s, &opportunity, &mv(3, 2), 1000);
    assert_eq!((own.low, own.high, own.how), (1.0, 1.0, How::Calculated));
}

#[test]
fn by_order_calculator_small_allowance_then_more() {
    let (g, l, s) = (ROW, Limits::default(), p1());
    let mut c = ByOrderCalculator::new(takes(), &l);
    let threat = item(1, vec![mv(2, 3)], s.clone(), "by_order:second");
    assert_eq!(c.cost(&g, &s, &threat, &mv(3, 2)), l.ask_step);
    let first = c.ask(&g, &s, &threat, &mv(3, 2), 1);
    assert_eq!((first.low, first.high, first.how, first.spent), (0.0, 1.0, How::NotAsked, 1), "not yet known");
    assert_eq!(c.cost(&g, &s, &threat, &mv(3, 2)), l.ask_step * l.ask_grow, "the allowance grows");
    let second = c.ask(&g, &s, &threat, &mv(3, 2), c.cost(&g, &s, &threat, &mv(3, 2)));
    assert_eq!((second.low, second.high, second.how), (0.0, 0.0, How::Calculated));
    assert_eq!(c.cost(&g, &s, &threat, &mv(3, 2)), l.ask_step * l.ask_grow, "an answer does not grow it");
}

#[test]
fn ends_producer_won_shared_and_won_in_two() {
    let (g, l) = (ROW, Limits::default());
    let run = |p: &mut EndsProducer<Row>, s: &S| { Producer::<Row>::start(p, &g, s, 0); let st = p.step(&g, s, 10_000); assert!(st.done); st.items.iter().map(|x| (x.line.clone(), x.goal.clone())).collect::<Vec<_>>() };
    let mut ours = EndsProducer::new("ends:first", "won", "shared", 0, &l);
    // won at once: the last unit of the other side is taken
    assert_eq!(run(&mut ours, &at("AB")), vec![(vec![mv(0, 1)], "won".to_string())]);
    // shared: the count of plies ends the game
    assert_eq!(run(&mut ours, &at_ply("A..B", 99)), vec![(vec![mv(0, 1)], "shared".to_string())]);
    // won in two: a quiet move after which the only reply leaves a take of the last unit; the line goes on to the end (plan 88 stage S2): the reply, then the take
    assert_eq!(run(&mut ours, &at("..AA.B")), vec![(vec![mv(2, 1), mv(5, 4), mv(3, 4)], "won".to_string())]);
    // the other side, after a pass: a waiting move that leaves the first side one step into a take; the first side's only reply, then the take
    let mut theirs = EndsProducer::new("ends:second", "won", "shared", 1, &l);
    assert_eq!(run(&mut theirs, &at("A.B.B")), vec![(vec![mv(4, 3), mv(0, 1), mv(2, 1)], "won".to_string())]);
}

/// PLAN 88 stage S2, A REPAIR OF A LABEL (ledger row 149): an item of an end forced in two own moves carries one whole line that reaches the end (the first move, the other side's first
/// reply in the game's order, the own move that ends the game), and its `end` is over by the rules; so the stake kind used, `ByBalanceAndEnd`, gives it `+top` where it is the deciding
/// side's and `-top` where it is the other side's (the build before gave such an item 0). The calculator's answer on it is the one it gave the first move alone; the record names the
/// line in order of play.
#[test]
fn an_item_of_an_end_reaches_its_end() {
    use cs_workspace::stake::ByBalanceAndEnd;
    let (g, l, est) = (ROW, Limits::default(), Linear);
    let top = 1.0 + g.initial().cells.iter().filter(|c| **c >= 0).count() as f64;
    let kind = ByBalanceAndEnd::<Row> { balance: Box::new(row_balance), top };
    let first = |p: &mut EndsProducer<Row>, s: &S| -> Item<Row> { Producer::<Row>::start(p, &g, s, 0); let st = p.step(&g, s, 10_000); assert!(st.done); st.items.into_iter().next().expect("an item") };
    // ours: the deciding side (the first) is to move
    let s = at("..AA.B");
    let it = first(&mut EndsProducer::new("ends:first", "won", "shared", 0, &l), &s);
    assert_eq!(it.line.len(), 3);
    assert_eq!(g.outcome(&it.end), Some(vec![100, 0]), "the end of the line is over by the rules, won by the first side");
    assert_eq!(it.end, it.line.iter().fold(s.clone(), |x, m| g.apply(&x, m)), "the end is where the line goes");
    assert_eq!(kind.of(&g, &s, &it.end, 0, &est, &ToWin), Some(top));
    assert_eq!(record::line_names(&g, &s, &it), "2-1 5-4 3x4");
    let mut c = EndsCalculator::new("shared", &l);
    let one = Item { line: vec![mv(2, 1)], end: g.apply(&s, &mv(2, 1)), ..it.clone() };
    assert_eq!(c.ask(&g, &s, &it, &mv(2, 1), 1000), EndsCalculator::new("shared", &l).ask(&g, &s, &one, &mv(2, 1), 1000), "the calculator reads the first move only");
    // theirs: the second side's end, the first side deciding
    let s = at("A.B.B");
    let it = first(&mut EndsProducer::new("ends:second", "won", "shared", 1, &l), &s);
    assert_eq!(it.line.len(), 3);
    assert_eq!(g.outcome(&it.end), Some(vec![0, 100]), "the end of the line is over by the rules, won by the second side");
    assert_eq!(kind.of(&g, &s, &it.end, 0, &est, &ToWin), Some(-top));
    assert_eq!(record::line_names(&g, &s, &it), "4-3 0-1 2x1");
}

#[test]
fn ends_calculator_and_both_routes() {
    let (g, l) = (ROW, Limits::default());
    let mut c = EndsCalculator::new("shared", &l);
    // a won threat that the only move leaves
    let s = at("A.B.B");
    let threat = Item { goal: "won".into(), ..item(1, vec![mv(4, 3)], s.clone(), "ends:second") };
    let a = c.ask(&g, &s, &threat, &mv(0, 1), 1000);
    assert_eq!((a.low, a.high, a.how), (1.0, 1.0, How::Calculated));
    // a shared threat: a quiet move leaves it, the take of the last unit removes it
    let s = at_ply("AB.A", 99);
    let shared = Item { goal: "shared".into(), ..item(1, vec![mv(1, 2)], s.clone(), "ends:second") };
    assert_eq!(c.ask(&g, &s, &shared, &mv(3, 2), 1000).low, 1.0);
    let removed = c.ask(&g, &s, &shared, &mv(0, 1), 1000);
    assert_eq!((removed.low, removed.high), (0.0, 0.0));
    // an opportunity won in two, under its first move
    let s = at("..AA.B");
    let opp = Item { goal: "won".into(), ..item(0, vec![mv(2, 1)], s.clone(), "ends:first") };
    assert_eq!(c.ask(&g, &s, &opp, &mv(2, 1), 1000).low, 1.0);
    // the router: an item goes to the calculator of its producer; an item of no route is not asked
    let mut both: Both<Row> = Both { routes: vec![
        (vec!["by_order:first", "by_order:second"], Box::new(ByOrderCalculator::new(takes(), &l))),
        (vec!["ends:first", "ends:second"], Box::new(EndsCalculator::new("shared", &l))),
    ] };
    assert!(both.asks(&g, &s, &opp, &mv(2, 1)));
    assert!(!both.asks(&g, &s, &Item { from: "nobody", ..opp.clone() }, &mv(2, 1)));
    assert_eq!(both.ask(&g, &s, &opp, &mv(2, 1), 1000).low, 1.0);
}

#[test]
fn both_kinds_assembled_decide() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let mut p = parts(&l, &est, &facts);
    p.producers.push(Box::new(EndsProducer::new("ends:first", "won", "shared", 0, &l)));
    p.producers.push(Box::new(EndsProducer::new("ends:second", "won", "shared", 1, &l)));
    p.calculator = Box::new(Both { routes: vec![
        (vec!["by_order:first", "by_order:second"], Box::new(ByOrderCalculator::new(takes(), &l))),
        (vec!["ends:first", "ends:second"], Box::new(EndsCalculator::new("shared", &l))),
    ] });
    let d = decide(&g, &s, 0, &mut p, &plenty(), &l);
    assert!(matches!(d.stop, Stop::Separated | Stop::NothingLeft), "{}", record(&g, &s, &d));
    assert!(held_is_greatest_low(&d));
    assert!(d.trace.iter().filter(|x| matches!(x, Did::Produced { .. })).count() >= 4);
}

/// The balance of worth of THE ROW for a side: its units less the other side's, each unit worth one.
fn row_balance(s: &S, side: Role) -> f64 { s.cells.iter().filter(|c| **c >= 0).map(|c| if *c as Role == side { 1.0 } else { -1.0 }).sum() }

/// PLAN 88 stage S1, the kind of stake used (`ByBalanceAndEnd`, ledger row 149): `+top` at an end won for the deciding side, `-top` at an end lost, 0 at a
/// shared end, and the balance at the end less the balance today elsewhere; the kind kept (`ByBalance`) gives a won end only its balance.
#[test]
fn stake_by_balance_and_end() {
    use cs_workspace::stake::{ByBalance, ByBalanceAndEnd};
    let (g, est) = (ROW, Linear);
    // a worth above all the units of the start position together
    let top = 1.0 + g.initial().cells.iter().filter(|c| **c >= 0).count() as f64;
    let kind = ByBalanceAndEnd::<Row> { balance: Box::new(row_balance), top };
    let kept = ByBalance::<Row> { balance: Box::new(row_balance) };
    let of = |k: &dyn Stake<Row>, now: &S, m: M, deciding: Role| k.of(&g, now, &g.apply(now, &m), deciding, &est, &ToWin).unwrap();
    // won: the last unit of the other side is taken
    let won = at("AB");
    assert!(g.outcome(&g.apply(&won, &mv(0, 1))).is_some());
    assert_eq!(of(&kind, &won, mv(0, 1), 0), top);
    assert_eq!(of(&kind, &won, mv(0, 1), 1), -top, "the same end is lost for the other side");
    assert_eq!(of(&kept, &won, mv(0, 1), 0), 1.0, "the kind kept: only the unit taken");
    // shared: the count of plies ends the game
    let shared = at_ply("A..B", 99);
    assert_eq!(g.outcome(&g.apply(&shared, &mv(0, 1))), Some(vec![50, 50]));
    assert_eq!(of(&kind, &shared, mv(0, 1), 0), 0.0);
    // not over: the balance at the end less the balance today, as the kind kept
    let s = p1();
    assert!(g.outcome(&g.apply(&s, &mv(3, 2))).is_none());
    assert_eq!(of(&kind, &s, mv(3, 2), 0), 1.0);
    assert_eq!(of(&kind, &s, mv(3, 2), 0), of(&kept, &s, mv(3, 2), 0));
    assert_eq!(of(&kind, &s, mv(0, 1), 0), 0.0);
    assert_eq!((Stake::<Row>::name(&kind), Stake::<Row>::unit(&kind)), ("by balance and end", "points of worth"));
}

#[test]
fn record_prints_the_decision() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let mut p = parts(&l, &est, &facts);
    let d = decide(&g, &s, 0, &mut p, &plenty(), &l);
    let r = record(&g, &s, &d);
    println!("{r}");
    assert!(r.starts_with("played 3x2 ; stopped: Separated ; positions spent: "), "{r}");
    assert!(r.contains("ours goal takes from by_order:first line 3x2 stake +0.100"), "{r}");
    assert!(r.contains("theirs goal takes from by_order:second line 2x3 stake -0.100"), "{r}");
    assert!(r.contains("  3x2 range ["), "{r}");
    assert!(r.contains("produced by by_order:first") && r.contains("asked #") && r.contains("held 3x2"), "{r}");
}

/// The items `AfterEachMove` posts at `s` (the first side deciding) in one step of plenty, with the step's `done`.
fn after_each_items(side: Role, s: &S, l: &Limits) -> (Vec<Item<Row>>, bool) {
    let mut p = AfterEachMove::new("after:theirs", "takes after", takes(), side, l);
    Producer::<Row>::start(&mut p, &ROW, s, 0);
    let st = p.step(&ROW, s, 1_000_000);
    (st.items, st.done)
}

/// PLAN 88 stage S2b (ledger rows 147, 150): at p1 the first side decides. Its move 0-1 steps next to the second side's unit on 2, which can then take it (2x1) as well as the unit on 3
/// (2x3): the producer posts items under 0-1, each of the second side, each played from the position after 0-1, each with a stake by the balance below 0 (the deciding side loses a
/// unit at the line's end). Its move 3x2 takes that unit and leaves nothing to be taken: no item under it. The producer made for the deciding side posts nothing.
#[test]
fn after_each_move_posts_what_a_move_leaves_to_be_taken() {
    use cs_workspace::stake::ByBalanceAndEnd;
    let (g, l, s, est) = (ROW, Limits::default(), p1(), Linear);
    let (items, done) = after_each_items(1, &s, &l);
    assert!(done);
    let under = |m: M| -> Vec<&Item<Row>> { items.iter().filter(|x| x.under == Some(m.clone())).collect() };
    let lines: Vec<Vec<M>> = under(mv(0, 1)).iter().map(|x| x.line.clone()).collect();
    assert!(lines.contains(&vec![mv(2, 1)]) && lines.contains(&vec![mv(2, 3)]), "{lines:?}");
    assert!(under(mv(3, 2)).is_empty(), "the move that takes the unit on 2 leaves nothing to be taken");
    assert!(under(mv(3, 4)).iter().any(|x| x.line == vec![mv(5, 4)]), "3-4 steps next to the unit on 5");
    let top = 1.0 + g.initial().cells.iter().filter(|c| **c >= 0).count() as f64;
    let stake = ByBalanceAndEnd::<Row> { balance: Box::new(row_balance), top };
    let after = g.apply(&s, &mv(0, 1));
    for it in under(mv(0, 1)) {
        assert_eq!((it.side, it.from, it.goal.as_str(), it.at), (1, "after:theirs", "takes after", g.key(&s)));
        assert_eq!(it.end, g.apply(&after, &it.line[0]), "an order-0 line is one move from the position after the first move");
        assert!(stake.of(&g, &s, &it.end, 0, &est, &ToWin).unwrap() < 0.0, "the stake by the balance says a unit is lost");
    }
    assert_eq!(record::line_names(&g, &s, under(mv(0, 1))[0]), "2x1", "the line is named from the position after the move it is under");
    // made for the deciding side: nothing, done at once
    let (mine, done) = after_each_items(0, &s, &l);
    assert!(mine.is_empty() && done);
    // stepped small (an allowance above what the top of one first move's tree reads here: the move and its replies), it goes on where it stopped and posts what one step of
    // plenty posts
    let small_step = 10;
    let mut p = AfterEachMove::new("after:theirs", "takes after", takes(), 1, &l);
    Producer::<Row>::start(&mut p, &g, &s, 0);
    let (mut small, mut steps) = (vec![], 0);
    loop {
        let st = p.step(&g, &s, small_step);
        assert!(st.spent <= small_step);
        small.extend(st.items.into_iter().map(|x| (x.under, x.line)));
        steps += 1;
        if st.done { break; }
        assert!(steps < 1000, "the stepped producer does not finish");
    }
    assert!(steps > 1);
    assert_eq!(small, items.iter().map(|x| (x.under.clone(), x.line.clone())).collect::<Vec<_>>());
}

/// PLAN 88 stage S2b: an item found under a first move takes part only in that move's column, calculated 1 there from the start, whatever the calculator would ask; the same line
/// under another move, or at the root, is another item; an item under a move that is not a column is dropped.
#[test]
fn an_item_found_under_a_move_takes_part_only_in_its_column() {
    let (g, s, l) = (ROW, p1(), Limits::default());
    let mut t = table::empty(&g, &s);
    let under = |m: M| Item { under: Some(m), ..item(1, vec![mv(2, 1)], s.clone(), "after:theirs") };
    assert_eq!(table::add(&g, &s, &mut t, under(mv(0, 1)), &Mute, &l), Some(0));
    assert_eq!(t.cells[0][0], table::CAME_TRUE);
    assert_eq!((t.cells[0][0].low, t.cells[0][0].high, t.cells[0][0].how), (1.0, 1.0, How::Calculated));
    assert!(!table::takes_part(&t.cells[0][1]) && !table::takes_part(&t.cells[0][2]), "the calculator `Mute` asks every cell, and is not consulted");
    for against in [true, false] {
        assert_eq!(table::standing(&t, 0, 0, against).iter().map(|x| (x.ours, x.chance, x.how)).collect::<Vec<_>>(), vec![(false, 1.0, How::Calculated)]);
        assert!(table::standing(&t, 0, 1, against).is_empty() && table::standing(&t, 0, 2, against).is_empty());
    }
    assert_eq!(table::add(&g, &s, &mut t, under(mv(0, 1)), &Mute, &l), None, "the same item under the same move");
    assert_eq!(table::add(&g, &s, &mut t, under(mv(3, 4)), &Mute, &l), Some(1), "the same line under another move");
    assert_eq!(table::add(&g, &s, &mut t, item(1, vec![mv(2, 1)], s.clone(), "after:theirs"), &Mute, &l), Some(2), "the same line at the root");
    assert!(t.cells[2].iter().all(|a| *a == table::UNASKED));
    assert_eq!(table::add(&g, &s, &mut t, under(mv(4, 5)), &Mute, &l), None, "under a move that is not a column");
}

/// PLAN 88 stage S2b: the assembly with the producer `AfterEachMove` for each side decides the same twice (equal traces and records); its items stand in the table, and no
/// calculator is asked of them.
#[test]
fn after_each_assembled_decides_the_same_twice() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = p1();
    let with_after = || { let mut p = parts(&l, &est, &facts); p.producers.push(Box::new(AfterEachMove::new("after:first", "takes after", takes(), 0, &l))); p.producers.push(Box::new(AfterEachMove::new("after:second", "takes after", takes(), 1, &l))); p };
    let (mut a, mut b) = (with_after(), with_after());
    let (da, db) = (decide(&g, &s, 0, &mut a, &plenty(), &l), decide(&g, &s, 0, &mut b, &plenty(), &l));
    assert_eq!(da.trace, db.trace);
    assert_eq!(record(&g, &s, &da), record(&g, &s, &db));
    assert_eq!((da.played.clone(), da.stop, da.spent), (db.played.clone(), db.stop, db.spent));
    let under: Vec<u32> = da.table.items.iter().filter(|x| x.under.is_some()).map(|x| x.id).collect();
    assert!(!under.is_empty(), "{}", record(&g, &s, &da));
    assert!(da.table.items.iter().all(|x| x.under.is_none() || x.from == "after:second"), "the producer of the deciding side posts nothing");
    assert!(!da.trace.iter().any(|x| matches!(x, Did::Asked { item, .. } if under.contains(item))), "an item found under a move is never asked");
    let r = record(&g, &s, &da);
    assert!(r.contains("from after:second under 0-1 line 2x1"), "{r}");
}

// ------------------------------------------------------------------------------------------------ the repair of the unread column (plan 88)

/// The items `AfterEachMove` of the second side posts at `s` (the first side deciding) read to the end by undirected steps of `step` positions, as (under, line).
fn after_each_undirected(s: &S, l: &Limits, step: u64) -> Vec<(Option<M>, Vec<M>)> {
    let mut p = AfterEachMove::new("after:second", "takes after", takes(), 1, l);
    p.start(&ROW, s, 0);
    let mut out = vec![];
    for _ in 0..10_000 { let st = p.step(&ROW, s, step); out.extend(st.items.into_iter().map(|x| (x.under, x.line))); if st.done { return out; } }
    panic!("the undirected reading does not end");
}

/// PLAN 88, THE REPAIR OF THE UNREAD COLUMN: `AfterEachMove` keeps what it has read under each move. Read under one move (`step_under`), in one step of plenty or in
/// small steps, it posts exactly the items the undirected reading posts under that move, in the same order, and says that move read (`unread` None) while the
/// others are not; an undirected reading to the end afterwards posts the rest, in the undirected order, nothing twice. The producer of the deciding side says
/// nothing is unread; a move that is not one posts nothing.
#[test]
fn after_each_move_read_under_one_move_posts_what_the_undirected_reading_posts_there() {
    let (g, l) = (ROW, Limits::default());
    let s = at("A.B.A..B.A");
    let all = after_each_undirected(&s, &l, 1_000_000);
    assert_eq!(all, after_each_undirected(&s, &l, 10), "small undirected steps post what one step of plenty posts");
    let moves = g.moves(&s);
    // the position is worth the test: items under at least two moves, and a line of order 1 among them
    assert!(moves.iter().filter(|m| all.iter().any(|(u, _)| u.as_ref() == Some(*m))).count() >= 2 && all.iter().any(|(_, line)| line.len() == 2), "{all:?}");
    for m in &moves {
        let want_m: Vec<_> = all.iter().filter(|(u, _)| u.as_ref() == Some(m)).cloned().collect();
        let want_rest: Vec<_> = all.iter().filter(|(u, _)| u.as_ref() != Some(m)).cloned().collect();
        for step in [1_000_000u64, 10] {
            let mut p = AfterEachMove::new("after:second", "takes after", takes(), 1, &l);
            p.start(&g, &s, 0);
            assert_eq!((p.side(), p.unread(m)), (Some(1), Some("takes after")));
            let mut got = vec![];
            for _ in 0..10_000 { if p.unread(m).is_none() { break; } let st = p.step_under(&g, &s, m, step); assert!(st.spent <= step); got.extend(st.items.into_iter().map(|x| (x.under, x.line))); }
            assert_eq!(got, want_m, "under {m:?}, steps of {step}");
            assert!(p.unread(m).is_none() && moves.iter().all(|x| x == m || p.unread(x).is_some()), "only {m:?} is read");
            let mut rest = vec![];
            for _ in 0..10_000 { let st = p.step(&g, &s, step); rest.extend(st.items.into_iter().map(|x| (x.under, x.line))); if st.done { break; } }
            assert_eq!(rest, want_rest, "the rest after {m:?}, steps of {step}");
            assert!(moves.iter().all(|x| p.unread(x).is_none()));
        }
    }
    // the producer of the deciding side: nothing unread, done at once; a move that is not one: nothing read
    let mut mine = AfterEachMove::new("after:first", "takes after", takes(), 0, &l);
    mine.start(&g, &s, 0);
    assert!(moves.iter().all(|m| mine.unread(m).is_none()));
    let st = mine.step_under(&g, &s, &moves[0], 1000);
    assert!(st.items.is_empty() && st.spent == 0 && st.done);
    let mut p = AfterEachMove::new("after:second", "takes after", takes(), 1, &l);
    p.start(&g, &s, 0);
    let st = p.step_under(&g, &s, &mv(5, 6), 1000);
    assert!(st.items.is_empty() && st.spent == 0 && !st.done);
}

/// A made producer of the second side that reads slowly: an undirected step reads one position and has found nothing yet; a step under a move reads that move to
/// the end at once (one position) and posts the lines written for it here (one move each, from the position after that move).
struct Slow { lines: Vec<(M, M)>, moves: Vec<M>, read: Vec<M> }
impl Producer<Row> for Slow {
    fn name(&self) -> &'static str { "slow" }
    fn start(&mut self, g: &Row, s: &S, _deciding: Role) { self.moves = g.moves(s); self.read.clear(); }
    fn step(&mut self, _g: &Row, _s: &S, _allowance: u64) -> Step<Row> { Step { items: vec![], spent: 1, done: false } }
    fn side(&self) -> Option<Role> { Some(1) }
    fn unread(&self, m: &M) -> Option<&str> { (self.moves.contains(m) && !self.read.contains(m)).then_some("takes after") }
    fn step_under(&mut self, g: &Row, s: &S, m: &M, _allowance: u64) -> Step<Row> {
        self.read.push(m.clone());
        let items = self.lines.iter().filter(|(u, _)| u == m).map(|(u, x)| {
            let after = g.apply(s, u);
            Item { id: 0, at: g.key(s), side: 1, line: vec![x.clone()], end: g.apply(&after, x), goal: "takes after".into(), now: vec![], then: vec![], stake: None, from: "slow", under: Some(u.clone()), soon: 1 }
        }).collect();
        Step { items, spent: 1, done: self.moves.iter().all(|x| self.read.contains(x)) }
    }
}

/// The parts with the slow producer alone, a calculator that is never asked (an item found under a move is not), and the kind of `Unread` handed in.
fn slow_parts<'a>(l: &Limits, est: &'a Linear, facts: &'a Units, unread: Box<dyn Unread<Row> + 'a>) -> Parts<'a, Row> {
    // at p1 the move 0-1 steps next to the second side's unit on 2, which takes it: written here as the one line under 0-1
    Parts { producers: vec![Box::new(Slow { lines: vec![(mv(0, 1), mv(2, 1))], moves: vec![], read: vec![] })], unread, ..parts(l, est, facts) }
}

/// PLAN 88, THE REPAIR OF THE UNREAD COLUMN, THE DEFECT AND THE TWO STRATEGIES, with the slow producer at p1 (the estimate reads each threat as minus a twentieth).
/// THE KIND KEPT ("nothing stands"): after one round nothing was read under any move, every column looks clean and level, and the decision stops by separation on
/// the first column, 0-1, the move that leaves a unit to be taken, with that column unread (the trace of the printed game in small). THE KIND USED ("the worst
/// stands"): every unread column has its low taken as holding a threat; the producer is stepped under the held move first (prove the best: 0-1, where the threat
/// is found), then under the contender of the greatest high (disprove the rest: 3x2, clean), and the decision stops by separation on 3x2, read; 3-4 is left
/// unread, for its best is not above 3x2's worst.
#[test]
fn an_unread_column_is_read_before_the_stop() {
    let (g, l, est, facts, s) = (ROW, Limits::default(), Linear, Units, p1());
    let kept = decide(&g, &s, 0, &mut slow_parts(&l, &est, &facts, Box::new(NothingUnread)), &plenty(), &l);
    let rk = record(&g, &s, &kept);
    assert_eq!((kept.played.clone(), kept.stop), (mv(0, 1), Stop::Separated), "{rk}");
    assert_eq!(kept.unread[0], vec!["slow"], "the column played was never read: {rk}");
    assert!(!kept.trace.iter().any(|x| matches!(x, Did::Produced { under: Some(_), .. })), "{rk}");
    assert!(rk.contains("  0-1 range [0.500, 0.500] spread win 0.500 draw 0.000 loss 0.500 cells: - ; unread: slow"), "{rk}");

    let used = decide(&g, &s, 0, &mut slow_parts(&l, &est, &facts, worst_unread()), &plenty(), &l);
    let ru = record(&g, &s, &used);
    println!("{ru}");
    assert_eq!((used.played.clone(), used.stop), (mv(3, 2), Stop::Separated), "{ru}");
    let directed: Vec<usize> = used.trace.iter().filter_map(|x| if let Did::Produced { under: Some(j), .. } = x { Some(*j) } else { None }).collect();
    assert_eq!(directed, vec![0, 1], "first under the held move 0-1, then under the contender 3x2: {ru}");
    assert!(used.unread[0].is_empty() && used.unread[1].is_empty() && used.unread[2] == vec!["slow"], "{ru}");
    assert!(used.table.items.iter().any(|x| x.under == Some(mv(0, 1)) && x.line == vec![mv(2, 1)]), "the threat under 0-1 was found: {ru}");
    assert!(used.ranges[1].low >= used.ranges[2].high && used.ranges[2].low < used.ranges[2].high, "3-4 stays unread: its best is not above 3x2's worst: {ru}");
    assert!(ru.contains("produced by slow under 0-1: 1 items, 1 positions") && ru.contains("produced by slow under 3x2: 0 items, 1 positions"), "{ru}");
    // two runs, one decision
    let again = decide(&g, &s, 0, &mut slow_parts(&l, &est, &facts, worst_unread()), &plenty(), &l);
    assert_eq!((again.played, again.stop, again.spent, again.trace), (used.played, used.stop, used.spent, used.trace));
}

/// PLAN 88, THE REPAIR OF THE UNREAD COLUMN, with the producers after each move of both sides as they are built (`AfterEachMove`) at p1, steps of 3 positions.
/// THE KIND KEPT: after the round the producer has not read under the held move 3x2, and the decision stops by separation there anyway. THE KIND USED: it reads
/// under 3x2 first (prove the best) and stops by separation with 3x2 read. Each kind decides the same twice.
#[test]
fn the_producer_after_each_move_is_read_under_the_held_move() {
    let (g, est, facts, s) = (ROW, Linear, Units, p1());
    let l = Limits { producer_step: 3, ..Limits::default() };
    let with_after = |unread: Box<dyn Unread<Row>>| {
        let mut p = Parts { unread, ..parts(&l, &est, &facts) };
        p.producers.push(Box::new(AfterEachMove::new("after:first", "takes after", takes(), 0, &l)));
        p.producers.push(Box::new(AfterEachMove::new("after:second", "takes after", takes(), 1, &l)));
        decide(&g, &s, 0, &mut p, &plenty(), &l)
    };
    let j = 1; // the column of 3x2
    let kept = with_after(Box::new(NothingUnread));
    let rk = record(&g, &s, &kept);
    assert_eq!((kept.played.clone(), kept.stop, kept.unread[j].clone()), (mv(3, 2), Stop::Separated, vec!["after:second"]), "{rk}");
    let used = with_after(worst_unread());
    let ru = record(&g, &s, &used);
    assert_eq!((used.played.clone(), used.stop), (mv(3, 2), Stop::Separated), "{ru}");
    assert!(used.unread[j].is_empty(), "{ru}");
    assert!(used.trace.iter().any(|x| matches!(x, Did::Produced { who: "after:second", under: Some(1), .. })), "{ru}");
    for (a, b) in [(with_after(Box::new(NothingUnread)), kept), (with_after(worst_unread()), used)] {
        assert_eq!(record(&g, &s, &a), record(&g, &s, &b));
        assert_eq!((a.played, a.stop, a.spent, a.trace), (b.played, b.stop, b.spent, b.trace));
    }
}

/// PLAN 88, THE REPAIR OF THE UNREAD COLUMN: UNDER THE KIND KEPT ("nothing stands") A DECISION IS THE BUILD BEFORE'S. The move played, the stop, the positions spent,
/// the items, the length of the trace and the askings of decisions with the producers by order and after each move of both sides (and those of ends where said),
/// as the build before this repair printed them (commit 423da882, read 2026-12-16; over 240 such decisions the records of the two builds were compared and were the
/// same byte for byte, the note of what was left unread aside). Each row: the row, the deciding side, the producer's step, what is left for the game, with ends,
/// then the move played, the stop, the positions, the items, the trace, the askings.
#[test]
fn under_the_kind_kept_a_decision_is_the_build_befores() {
    let (g, est, facts) = (ROW, Linear, Units);
    #[allow(clippy::type_complexity)]
    let before: [(&str, Role, u64, u64, bool, &str, Stop, u64, usize, usize, usize); 12] = [
        ("A.BA.B", 0, 3, 1000000, false, "3x2", Stop::Separated, 9, 2, 5, 0),
        ("A.BA.B", 0, 10, 1000000, false, "3x2", Stop::Separated, 29, 5, 5, 0),
        ("A.BA.B", 1, 40, 1800, true, "2-1", Stop::TimeRisk, 33, 2, 4, 0),
        ("A.B.A..B.A", 0, 40, 1000000, true, "4-5", Stop::Separated, 123, 4, 7, 0),
        ("A.B.A..B.A", 1, 2000, 1000000, false, "7-6", Stop::Separated, 114, 7, 5, 0),
        ("AA.B..BA.B", 0, 10, 750, true, "1-2", Stop::TimeRisk, 20, 3, 3, 0),
        ("AA.B..BA.B", 1, 40, 1000000, false, "6x7", Stop::Separated, 81, 10, 9, 3),
        ("A..BA.B.B", 0, 2000, 1000000, true, "4x3", Stop::Separated, 127, 5, 7, 0),
        ("A..BA.B.B", 1, 10, 1800, false, "3-2", Stop::TimeRisk, 30, 6, 5, 0),
        ("B.A.AB..A.B", 0, 10, 1000000, false, "4-3", Stop::Separated, 60, 7, 11, 6),
        ("B.A.AB..A.B", 0, 40, 1800, true, "2-1", Stop::TimeRisk, 29, 3, 2, 0),
        ("B.A.AB..A.B", 1, 2000, 750, false, "0-1", Stop::TimeRisk, 0, 0, 1, 0),
    ];
    for (row, deciding, step, left, with_ends, played, stop, spent, items, trace, asked) in before {
        // the build before: a slice too dear stops the decision at once (plan 88 stage S18, the kind kept of `Limits::slice_fits`)
        let l = Limits { producer_step: step, slice_fits: false, ..Limits::default() };
        let s = if deciding == 1 { g.pass(&at(row)).unwrap() } else { at(row) };
        let mut p = Parts { unread: Box::new(NothingUnread), ..parts(&l, &est, &facts) };
        if with_ends {
            p.producers.push(Box::new(EndsProducer::new("ends:first", "won", "shared", 0, &l)));
            p.producers.push(Box::new(EndsProducer::new("ends:second", "won", "shared", 1, &l)));
            p.calculator = Box::new(Both { routes: vec![
                (vec!["by_order:first", "by_order:second"], Box::new(ByOrderCalculator::new(takes(), &l))),
                (vec!["ends:first", "ends:second"], Box::new(EndsCalculator::new("shared", &l))),
            ] });
        }
        p.producers.push(Box::new(AfterEachMove::new("after:first", "takes after", takes(), 0, &l)));
        p.producers.push(Box::new(AfterEachMove::new("after:second", "takes after", takes(), 1, &l)));
        let d = decide(&g, &s, deciding, &mut p, &Time { left, spent: 0, played: 0 }, &l);
        let n_asked = d.trace.iter().filter(|x| matches!(x, Did::Asked { .. })).count();
        assert_eq!((g.move_name(&s, &d.played).as_str(), d.stop, d.spent, d.table.items.len(), d.trace.len(), n_asked), (played, stop, spent, items, trace, asked),
            "{row} deciding {deciding} step {step} left {left} ends {with_ends}:\n{}", record(&g, &s, &d));
        assert!(!d.trace.iter().any(|x| matches!(x, Did::Produced { under: Some(_), .. })), "the kind kept reads under no column");
    }
}

// ------------------------------------------------------------------------------------------------ a stake is proven by a goal that names it (plan 88 stage S8)

/// A MADE KIND OF THE DOOR `Levels` FOR THE ROW: each unit worth one; the levels of a side at a root, highest first: the won end (stake `top`, above all the units
/// of the start together), then 2, then 1. The goal of level w: the move ends the game won for the side (every level); or, the game going on, the side's balance
/// after the move (`row_balance`) less one where the other side has a unit next to the cell the move ends on (it can take back there: the exchange of the row in
/// its plainest form) is at least the balance at the root plus w.
struct RowLevels;
fn row_top() -> f64 { 1.0 + ROW.initial().cells.iter().filter(|c| **c >= 0).count() as f64 }
impl Levels<Row> for RowLevels {
    fn name(&self) -> &'static str { "levels of the row" }
    fn of(&self, _g: &Row, root: &S, side: Role) -> Vec<Level<Row>> {
        let today = row_balance(root, side);
        let won = move |o: &[i64]| o[side] > o[1 - side];
        let mut v = vec![Level { stake: row_top(), goal: Box::new(move |q: &S, x: &M| ROW.outcome(&ROW.apply(q, x)).is_some_and(|o| won(&o))) as Goal<Row> }];
        for w in [2.0, 1.0] {
            v.push(Level { stake: w, goal: Box::new(move |q: &S, x: &M| {
                let after = ROW.apply(q, x);
                if let Some(o) = ROW.outcome(&after) { return won(&o); }
                let back = [x.to.wrapping_sub(1), x.to + 1].iter().any(|c| *c < after.cells.len() && after.cells[*c] == (1 - side) as i8);
                row_balance(&after, side) - if back { 1.0 } else { 0.0 } >= today + w
            }) });
        }
        v
    }
}
fn row_levels() -> Arc<dyn Levels<Row>> { Arc::new(RowLevels) }

/// The items a producer posts at `s` (the first side deciding) in one step of plenty, as (under, line, stake); the step must be done.
fn posted(p: &mut dyn Producer<Row>, s: &S, deciding: Role) -> Vec<(Option<M>, Vec<M>, Option<f64>)> {
    p.start(&ROW, s, deciding);
    let st = p.step(&ROW, s, 1_000_000);
    assert!(st.done);
    st.items.into_iter().map(|x| (x.under, x.line, x.stake)).collect()
}

/// PLAN 88 stage S8: THE PRODUCERS BY LEVELS POST THE HIGHEST LEVEL ONLY, with the stake of that level set by the producer. At "A.B" the first side's only move
/// 0-1 steps next to the second side's unit, which takes the first side's last unit (2x1): one item under 0-1 at the won end, stake minus the top, not again at 2
/// or 1 (where it also holds). At "A.A.B": under 2-3 the take 4x3, kept (no unit of the first side is next to cell 3 after it): one item at level 1, stake -1 (the
/// balance stands one above today's, not two); under 0-1 the second side's step 4-3 threatens 3x2, which the unit on 1 takes back: no level; under 2-1 nothing.
/// The deciding side's own lines at the root ("AB.B": 0x1 takes a unit and keeps it): one item under 0x1 itself at level 1, stake +1, its line empty (the line
/// after its first move). Made for the deciding side, the producer after each move posts nothing; made for the other side, the producer at the root posts
/// nothing; each says nothing unread once done.
/// PLAN 88 stage S12: this is THE KIND KEPT of the order of the levels, the highest first (`highest_first()`). THE KIND USED, the lowest first, reads a first
/// move at a level only where it holds the level below, and posts it once for each level it holds, lowest first: at "A.B" the take 2x1 under 0-1 at 1, at 2 and
/// at the won end, three items, the greatest stake the same as the kind kept posts; at "A.A.B" and "AB.B" the one item at level 1 as before.
#[test]
fn the_producers_by_levels_post_the_highest_level_only() {
    let l = Limits::default();
    let used = |side: Role| AfterEachMoveByLevels::new("levels after", "level after", row_levels(), side, &l);
    let at_all: Vec<Option<f64>> = posted(&mut used(1), &at("A.B"), 0).into_iter().map(|(under, line, stake)| { assert_eq!((under, line), (Some(mv(0, 1)), vec![mv(2, 1)])); stake }).collect();
    assert_eq!(at_all, vec![Some(-1.0), Some(-2.0), Some(-row_top())]);
    assert_eq!(posted(&mut used(1), &at("A.A.B"), 0), vec![(Some(mv(2, 3)), vec![mv(4, 3)], Some(-1.0))]);
    assert_eq!(posted(&mut ByOrderByLevels::new("levels", "level", row_levels(), 0, &l), &at("AB.B"), 0), vec![(Some(mv(0, 1)), vec![], Some(1.0))]);
    let after = |side: Role| AfterEachMoveByLevels::new("levels after", "level after", row_levels(), side, &l).highest_first();
    assert_eq!(posted(&mut after(1), &at("A.B"), 0), vec![(Some(mv(0, 1)), vec![mv(2, 1)], Some(-row_top()))]);
    let s = at("A.A.B");
    assert_eq!(g_moves(&s), vec![mv(0, 1), mv(2, 1), mv(2, 3)]);
    let mut p = after(1);
    assert_eq!(posted(&mut p, &s, 0), vec![(Some(mv(2, 3)), vec![mv(4, 3)], Some(-1.0))]);
    assert!(g_moves(&s).iter().all(|m| p.unread(m).is_none()) && p.side() == Some(1));
    assert!(posted(&mut after(0), &s, 0).is_empty(), "made for the deciding side");
    let root = |side: Role| ByOrderByLevels::new("levels", "level", row_levels(), side, &l).highest_first();
    let s = at("AB.B");
    let mut ours = root(0);
    assert_eq!(posted(&mut ours, &s, 0), vec![(Some(mv(0, 1)), vec![], Some(1.0))]);
    assert!(ours.unread(&mv(0, 1)).is_none() && ours.side() == Some(0));
    assert!(posted(&mut root(1), &s, 0).is_empty(), "made for a side that is not deciding");
}
fn g_moves(s: &S) -> Vec<M> { ROW.moves(s) }

/// PLAN 88 stage S8: A STAKE THE PRODUCER SET SURVIVES `fill`; a stake left None is asked of the door `Stake` (here the kind by the estimate).
#[test]
fn a_stake_set_by_the_producer_survives_fill() {
    let (g, l, est, facts, s) = (ROW, Limits::default(), Linear, Units, p1());
    let p = parts(&l, &est, &facts);
    let mut set = Item { stake: Some(-1.0), ..item(1, vec![mv(2, 1)], g.apply(&s, &mv(2, 1)), "levels after") };
    fill(&g, &s, 0, &p, &mut set, &["now".to_string()]);
    assert_eq!(set.stake, Some(-1.0));
    assert!(!set.then.is_empty() && set.now == vec!["now".to_string()]);
    let mut left = item(1, vec![mv(2, 1)], g.apply(&s, &mv(2, 1)), "by_order:second");
    fill(&g, &s, 0, &p, &mut left, &[]);
    assert_eq!(left.stake, p.stake.of(&g, &s, &left.end, 0, &est, &ToWin));
    assert!(left.stake.is_some() && left.stake != Some(-1.0));
    // the table (plan 88 stage S12): the same line under the same move proven at a higher level raises the stake of the item held, one row; a lower level or the
    // same level again changes nothing; an item whose stake the door fills is the same item as one held of the same line, whatever that one's stake
    let mut t = table::empty(&g, &s);
    let under = |stake: Option<f64>| Item { under: Some(mv(0, 1)), stake, ..item(1, vec![mv(2, 1)], s.clone(), "levels after") };
    assert_eq!(table::add(&g, &s, &mut t, under(Some(-1.0)), &Mute, &l), Some(0));
    assert_eq!(table::add(&g, &s, &mut t, under(Some(-2.0)), &Mute, &l), None, "a higher level of the same line");
    assert_eq!((t.items.len(), t.items[0].stake), (1, Some(-2.0)), "the stake held is raised");
    assert_eq!(table::add(&g, &s, &mut t, under(Some(-1.0)), &Mute, &l), None, "a lower level");
    assert_eq!(table::add(&g, &s, &mut t, under(None), &Mute, &l), None, "a stake left to the door: the same line is the same item");
    assert_eq!((t.items.len(), t.items[0].stake), (1, Some(-2.0)));
}

/// A made producer of the FIRST side (the deciding side at p1) that reads slowly and finds nothing: an undirected step reads one position; a step under a move
/// reads that move at once (one position).
struct SlowOurs { moves: Vec<M>, read: Vec<M> }
impl Producer<Row> for SlowOurs {
    fn name(&self) -> &'static str { "slow ours" }
    fn start(&mut self, g: &Row, s: &S, _deciding: Role) { self.moves = g.moves(s); self.read.clear(); }
    fn step(&mut self, _g: &Row, _s: &S, _allowance: u64) -> Step<Row> { Step { items: vec![], spent: 1, done: false } }
    fn side(&self) -> Option<Role> { Some(0) }
    fn unread(&self, m: &M) -> Option<&str> { (self.moves.contains(m) && !self.read.contains(m)).then_some("level") }
    fn step_under(&mut self, _g: &Row, _s: &S, m: &M, _allowance: u64) -> Step<Row> {
        self.read.push(m.clone());
        Step { items: vec![], spent: 1, done: self.moves.iter().all(|x| self.read.contains(x)) }
    }
}

/// PLAN 88 stage S8, THE UNREAD OF OUR OWN SIDE: with the slow producer of the deciding side at p1, every column is unread for it. THE KIND USED ("the worst
/// stands", its second half): an unread column's high is read with a standing of ours, sure, taken for us, so it stands above its low (the estimate reads each
/// item of ours as plus a twentieth): stopped by the clock after the round, every high is above its low; with time, the producer is read under the held move
/// (0-1) and then under each contender (3x2, 3-4) before the decision stops by separation, every column read. THE KIND KEPT ("nothing stands"): no high is
/// raised, and the decision stops by separation at once with every column unread. Two runs, one decision.
#[test]
fn our_own_unread_keeps_the_high_up() {
    // the clock is made to stop it after the round by the kind kept of `Limits::slice_fits` (plan 88 stage S18): this test is about what stands for the unread
    let (g, l, est, facts, s) = (ROW, Limits { slice_fits: false, ..Limits::default() }, Linear, Units, p1());
    let with = |unread: Box<dyn Unread<Row>>, time: &Time| { let mut p = Parts { producers: vec![Box::new(SlowOurs { moves: vec![], read: vec![] })], unread, ..parts(&l, &est, &facts) }; decide(&g, &s, 0, &mut p, time, &l) };
    // the clock stops it after the round: the ranges as the round left them
    let short = Time { left: l.producer_step + 1, spent: 0, played: 0 };
    let d = with(worst_unread(), &short);
    let r = record(&g, &s, &d);
    assert_eq!(d.stop, Stop::TimeRisk, "{r}");
    assert!(d.ranges.iter().all(|x| x.high > x.low) && d.unread.iter().all(|u| *u == vec!["slow ours"]), "{r}");
    let d = with(Box::new(NothingUnread), &short);
    assert!(d.ranges.iter().all(|x| x.high == x.low), "{}", record(&g, &s, &d));
    // with time
    let used = with(worst_unread(), &plenty());
    let ru = record(&g, &s, &used);
    println!("{ru}");
    assert_eq!(used.stop, Stop::Separated, "{ru}");
    let directed: Vec<usize> = used.trace.iter().filter_map(|x| if let Did::Produced { under: Some(j), .. } = x { Some(*j) } else { None }).collect();
    assert_eq!(directed, vec![0, 1, 2], "the held move first, then the contenders: {ru}");
    assert!(used.unread.iter().all(|u| u.is_empty()), "{ru}");
    let kept = with(Box::new(NothingUnread), &plenty());
    let rk = record(&g, &s, &kept);
    assert_eq!(kept.stop, Stop::Separated, "{rk}");
    assert!(!kept.trace.iter().any(|x| matches!(x, Did::Produced { under: Some(_), .. })) && kept.unread.iter().all(|u| *u == vec!["slow ours"]), "{rk}");
    let again = with(worst_unread(), &plenty());
    assert_eq!((again.played, again.stop, again.spent, again.trace), (used.played, used.stop, used.spent, used.trace));
}

/// PLAN 88 stage S8: THE ASSEMBLY BY LEVELS on the row: the producers at the root by levels for each side (each in its own decision), after each move by levels for
/// each side, the kind used of `Unread`. At "A.A.B" the first side decides: the table holds the second side's take under 2-3 at level 1 (stake -1, calculated 1
/// in that column only, never asked), the decision does not play 2-3, every column is read at the stop, and two runs decide the same (equal traces and records).
#[test]
fn the_assembly_by_levels_decides_the_same_twice() {
    let (g, l, est, facts) = (ROW, Limits::default(), Linear, Units);
    let s = at("A.A.B");
    let by_levels = || {
        let mut p = parts(&l, &est, &facts);
        p.producers = vec![
            Box::new(InItsOwnDecision::new(ByOrderByLevels::new("levels:first", "level", row_levels(), 0, &l), 0)),
            Box::new(InItsOwnDecision::new(ByOrderByLevels::new("levels:second", "level", row_levels(), 1, &l), 1)),
            Box::new(AfterEachMoveByLevels::new("levels after:first", "level after", row_levels(), 0, &l)),
            Box::new(AfterEachMoveByLevels::new("levels after:second", "level after", row_levels(), 1, &l)),
        ];
        decide(&g, &s, 0, &mut p, &plenty(), &l)
    };
    let (da, db) = (by_levels(), by_levels());
    let r = record(&g, &s, &da);
    println!("{r}");
    assert_eq!(da.trace, db.trace);
    assert_eq!(r, record(&g, &s, &db));
    assert_ne!(da.played, mv(2, 3), "{r}");
    let j = da.table.moves.iter().position(|m| *m == mv(2, 3)).unwrap();
    let i = da.table.items.iter().position(|x| x.under == Some(mv(2, 3)) && x.line == vec![mv(4, 3)]).unwrap_or_else(|| panic!("{r}"));
    assert_eq!((da.table.items[i].stake, da.table.items[i].side, da.table.cells[i][j]), (Some(-1.0), 1, table::CAME_TRUE), "{r}");
    assert!(!da.trace.iter().any(|x| matches!(x, Did::Asked { .. })), "an item found under a move is never asked: {r}");
    assert!(da.unread.iter().all(|u| u.is_empty()), "{r}");
    assert!(r.contains("theirs goal level after from levels after:second under 2-3 line 4x3 stake -1.000"), "{r}");
}

/// PLAN 88 stage S18, THE SLICE FITS THE SHARE: with a share of positions below one slice of the producers, the kind used still reads (the slice halved until
/// the clock allows it), where the kind kept reads nothing and stops by the clock at once.
#[test]
fn a_share_below_one_slice_is_still_read() {
    let (g, est, facts, s) = (ROW, Linear, Units, p1());
    let run = |fits: bool| {
        let l = Limits { producer_step: 64, slice_fits: fits, ..Limits::default() };
        let mut p = parts(&l, &est, &facts);
        // the share: what is left over the moves to go; here 10 positions, below the slice of 64
        let time = Time { left: 10 * l.moves_to_go as u64, spent: 0, played: 0 };
        decide(&g, &s, 0, &mut p, &time, &l)
    };
    let (kept, used) = (run(false), run(true));
    assert_eq!((kept.stop, kept.spent), (Stop::TimeRisk, 0), "{}", record(&g, &s, &kept));
    assert!(used.spent > 0 && used.spent <= 10, "{}", record(&g, &s, &used));
}
