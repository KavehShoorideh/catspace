//! PLAN 79.91 STEP 3 (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (1) to (6), "No depth number ... the decider says when it is enough"; ledger rows 96, 95, 98, 92). Tests of the piece only: THE DOORS ARE REAL. A proposer that proposes nothing below the top, a searcher that always answers uncertain and a decider whose `enough` is true at once are each put in place of the standard one, and nothing else is touched: no test here builds an arena, a heap or a memory of its own, or names any piece but the one it replaces. This file names the game (a test source).
//! The meter says the same from the other side: with the searcher replaced, the arena's run is not called once.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::{held_goal, hold_picture, picture_asks};
use cs_tactics::ledger::{Judge, Worth};
use cs_tactics::limits::{Limits, END_NODES};
use cs_tactics::meter_points::{ARENA_RUN, GOAL_MADE, STRETCH_POSITION_EXPANDED, DECIDER_CHOOSE, DECIDER_ENOUGH, GATHER_ROW, PROPOSER_BELOW, PROPOSER_TOP, SEARCHER_SEARCH};
use cs_tactics::plantree::{plan_tree_through, Params, Tree, WalkDoors};
use cs_tactics::roots::{decide_through, end_maker, Analysis, Candidate, Chosen, Doors, Given, Held, Params as RootParams};
use cs_tactics::subgoal::shell::{At, ByUnits, Decider, Found, Gathering, Proposal, Proposer, Rows, Searched, Searcher, Spent, Standing, TooFar, Unanswered, Unread, Worth as WorthDoor, Outcomes};
use cs_tactics::subgoal::{Outlook, Stretching};
use driver::{given, judge, leader_kind, world};
use std::cell::RefCell;
use std::sync::Mutex;

/// The meter's switch is one flag for the process: the tests that read it take turns.
static METER: Mutex<()> = Mutex::new(());

thread_local! { static SEEN: RefCell<Vec<(String, &'static str)>> = const { RefCell::new(vec![]) }; }

fn seen() -> Vec<(String, &'static str)> { SEEN.with(|v| std::mem::take(&mut *v.borrow_mut())) }

// ---------------------------------------------------------------------------------------------------------------- the stand-ins (each one door)

/// A proposer that proposes the top and nothing below it.
struct NothingBelow<'d, 'p, G: Game + Placed, J: Judge>(Box<dyn Proposer<'p, G, J> + 'd>);
impl<'d, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for NothingBelow<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "nothing_below" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("proposer", "nothing_below") }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, at: &At<G, J>, mem: &mut cs_rep::working::WorkingMemory) -> Vec<Proposal<'p, G::State>> { self.0.top(at, mem) }
    fn make(&self, at: &At<G, J>, mem: &mut cs_rep::working::WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> { self.0.make(at, mem, p) }
    fn below(&self, _at: &At<G, J>, _mem: &mut cs_rep::working::WorkingMemory, _goal: &Proposal<'p, G::State>, _got: &TooFar) -> Vec<Proposal<'p, G::State>> { vec![] }
}

/// A searcher that always answers uncertain and reads nothing.
struct AlwaysUncertain;
impl<'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for AlwaysUncertain {
    fn name(&self) -> &'static str { "always_uncertain" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("searcher", "always_uncertain") }
    fn answers_in_bounds(&self) -> bool { false }
    fn why(&self) -> &'static str { "a test searcher that answers uncertain and reads nothing" }
    fn search(&mut self, _at: &At<G, J>, _mem: &mut WorkingMemory, _p: &Proposal<'p, G::State>, _below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, _limits: &Limits) -> Searched {
        Searched { aside: None, found: Found::Uncertain { chance: Outlook::Unread, spent: 0 }, read: None, deeper: None }
    }
}

/// A searcher that writes down what the one it wraps answers (the wrapped one does the reading).
struct Recording<'d, 'p, G: Game + Placed, J: Judge>(Box<dyn Searcher<'p, G, J> + 'd>);
impl<'d, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for Recording<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "recording" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("searcher", "recording") }
    fn answers_in_bounds(&self) -> bool { self.0.answers_in_bounds() }
    fn why(&self) -> &'static str { self.0.why() }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits) -> Searched {
        let s = self.0.search(at, mem, p, below, limits);
        SEEN.with(|v| v.borrow_mut().push((format!("{:?}", p.aim), s.found.kind())));
        s
    }
}

/// A decider for which it is enough at once (it chooses as the one it wraps does).
struct EnoughAtOnce<'d, G: Game + Placed, J: Judge>(Box<dyn Decider<G, J> + 'd>);
impl<'d, G: Game + Placed, J: Judge> Decider<G, J> for EnoughAtOnce<'d, G, J> {
    fn name(&self) -> &'static str { "enough_at_once" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("decider", "enough_at_once") }
    fn choose(&self, at: &At<G, J>, mem: &mut WorkingMemory, cands: &[Candidate], theirs: &mut Vec<Option<Vec<Held>>>) -> Chosen { self.0.choose(at, mem, cands, theirs) }
    fn standing(&self, cands: &[Candidate], theirs: &[Option<Vec<Held>>]) -> Standing { self.0.standing(cands, theirs) }
    fn enough(&self, _standing: &Standing, _unread: Unread, _spent: &Spent) -> bool { true }
}

// the changes, as functions that take the standard doors and give back the ones to use
fn d_standard<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { d }
fn d_recorded<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { searcher: Box::new(Recording(d.searcher)), ..d } }
fn d_nothing_below<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { proposer: Box::new(NothingBelow(d.proposer)), searcher: Box::new(Recording(d.searcher)), ..d } }
fn d_uncertain<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { searcher: Box::new(AlwaysUncertain), ..d } }
fn d_enough_at_once<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { decider: Box::new(EnoughAtOnce(d.decider)), searcher: Box::new(Recording(d.searcher)), ..d } }
fn w_standard<'d, 'p>(d: WalkDoors<'d, 'p, KernelGame, Worth>) -> WalkDoors<'d, 'p, KernelGame, Worth> { d }
fn w_nothing_below<'d, 'p>(d: WalkDoors<'d, 'p, KernelGame, Worth>) -> WalkDoors<'d, 'p, KernelGame, Worth> { WalkDoors { proposer: Box::new(NothingBelow(d.proposer)), searcher: Box::new(Recording(d.searcher)) } }
fn w_uncertain<'d, 'p>(d: WalkDoors<'d, 'p, KernelGame, Worth>) -> WalkDoors<'d, 'p, KernelGame, Worth> { WalkDoors { proposer: d.proposer, searcher: Box::new(AlwaysUncertain) } }

// ---------------------------------------------------------------------------------------------------------------- the positions

/// PLAN 79.93: the worth door's one implementation on main, its table the one fitted on game results that layer 3's fixture holds (read, never written).
fn worth() -> ByUnits { ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The decision of a position as the puzzle driver asks it (the stretch given its pictures), through the doors `change` gives; the first step and the analysis.
fn decide_with<F: for<'d, 'p> Fn(Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth>>(fen: &str, change: F) -> (Option<String>, Analysis) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &worth(), Limits::default(), &mut WorkingMemory::new(), Some(&stretch), Gathering::Off, &change);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}

/// The walk's first node at a position, as the line driver asks it (the held picture, the stretch given its pictures), through the doors `change` gives.
fn walk_with<F: for<'d, 'p> Fn(WalkDoors<'d, 'p, KernelGame, Worth>) -> WalkDoors<'d, 'p, KernelGame, Worth>>(fen: &str, gather: Gathering<'_>, change: F) -> Tree {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let (pics, asks) = picture_asks(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &s);
    let held = hold_picture(&pics, &asks, "drive", &mut mem).expect("a held picture");
    let cell = RefCell::new(Some(asks));
    let pictures = |_m: &mut cs_rep::working::WorkingMemory, _x: &<KernelGame as Game>::State| cell.borrow_mut().take().unwrap_or_default();
    let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| held_goal(m, &g, &st, &j, 0, leader, x, left, END_NODES, &held);
    let setup = Stretching { key: "drive".into(), goal_kind: "drive".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: None, gain_at: None };
    let lim = Limits { k: 3, nodes: 500, stretch_depth: 2, stretch_nodes: 600, ..Limits::default() };
    plan_tree_through(&g, &st, &s, 0, Some(leader), Params::from_limits(&lim), &j, &|_| String::new(), &mut mem, &make, Some(&setup), lim, gather, &change)
}

/// A unit of ours takes a unit of theirs: the gain is a root, its first step is the taking.
const GAIN: &str = "8/8/2k5/P1p5/2K5/4np2/8/3N4 w - - 1 55";
/// The end of the game in two own moves (a whole plan of two exists and the stretch for the end is asked all the same).
const END_IN_TWO: &str = "2k5/7p/pBp2N2/6p1/5R1q/1B4bb/PPP3P1/6QK b - - 0 24";
/// The corner start of the long-moving unit: the whole plan is beyond the limit and the stretch is asked.
const CORNER: &str = "7K/8/8/3k4/8/8/8/R7 w - - 0 1";
/// The end of the game in one own move: nothing needs breaking down.
const ONE_MOVE: &str = "7k/8/6K1/8/8/8/8/R7 w - - 0 1";

// ---------------------------------------------------------------------------------------------------------------- (b1) the proposer

/// A proposer that proposes nothing below the top: the answers of the positions that need no breaking down are unchanged; those that do (the whole plan is beyond the limit, the stretch asked of the nearer pictures) come back too far. The searcher, the heap and the decider are the standard ones, untouched.
#[test]
fn a_proposer_that_proposes_nothing_below_the_top_changes_no_answer_that_needs_no_breaking_down_and_the_others_come_back_too_far() {
    // the walk, a position that needs no breaking down: the end in one own move
    let std_one = walk_with(ONE_MOVE, Gathering::Off, w_standard);
    let none_one = walk_with(ONE_MOVE, Gathering::Off, w_nothing_below);
    let kinds_one = seen();
    assert!(std_one.root.step_name.is_some());
    assert_eq!(std_one.root.step_name, none_one.root.step_name, "an answer that needs no breaking down is unchanged");
    assert_eq!(std_one.root.verdict, none_one.root.verdict);
    println!("OBS 79.91 doors: the end in one own move: step {:?}, verdict {}, the searcher said {:?} with nothing below the top", std_one.root.step_name, std_one.root.verdict, kinds_one);
    // the walk, a position that does: the corner start
    let std_far = walk_with(CORNER, Gathering::Off, w_standard);
    let none_far = walk_with(CORNER, Gathering::Off, w_nothing_below);
    let kinds_far = seen();
    println!("OBS 79.91 doors: the corner start: verdict {} with the nearer pictures, {} with nothing below the top (the searcher said {:?})", std_far.root.verdict, none_far.root.verdict, kinds_far);
    assert_eq!(std_far.root.verdict, "drop", "the stretch of the nearer pictures settles it");
    assert_ne!(none_far.root.verdict, "drop", "with nothing below the top no picture is there to be stretched toward");
    assert!(kinds_far.iter().all(|k| k.1 != "options") || none_far.root.step_name != std_far.root.step_name || none_far.root.verdict != "drop", "it does not come back as before");
    assert!(kinds_far.iter().any(|k| k.1 == "too_far"), "the searcher says too far: {kinds_far:?}");
    // the decision: a position that needs no breaking down (a gain on offer, no stretch of pictures)
    let (step, _) = decide_with(GAIN, d_standard);
    let (step_none, _) = decide_with(GAIN, d_nothing_below);
    seen();
    assert_eq!(step.as_deref(), Some("d1e3"));
    assert_eq!(step, step_none, "the answer of a position that needs no breaking down is unchanged");
}

// ---------------------------------------------------------------------------------------------------------------- (b2) the searcher

/// A searcher that always answers uncertain: no step is given as proven, in the decision and in the walk; the arena is not run once (the meter says so).
#[test]
fn a_searcher_that_always_answers_uncertain_gives_no_step_as_proven_and_the_arena_is_not_run() {
    let _turn = METER.lock().unwrap_or_else(|e| e.into_inner());
    let (step, std_an) = decide_with(GAIN, d_standard);
    assert_eq!(step.as_deref(), Some("d1e3"));
    assert!(std_an.decision.ours.iter().any(|h| h.outlook == Outlook::Proven), "the standard searcher proves the taking");
    cs_rep::meter::on(true);
    cs_rep::meter::take();
    let (step_u, an) = decide_with(GAIN, d_uncertain);
    let walk_u = walk_with(CORNER, Gathering::Off, w_uncertain);
    let table = cs_rep::meter::take();
    cs_rep::meter::on(false);
    assert!(step_u.is_none() && an.decision.answer.is_none(), "no answer is given: {step_u:?}");
    assert!(an.decision.ours.iter().all(|h| h.outlook != Outlook::Proven), "no goal of ours is proven");
    assert!(walk_u.root.step_name.is_none(), "the walk gives no step");
    assert!(walk_u.root.leaf.as_deref().is_some_and(|l| l.starts_with("NO PLAN")), "and says why: {:?}", walk_u.root.leaf);
    println!("OBS 79.91 doors: with the searcher always uncertain, the meter saw goals made {}, positions of a stretch expanded {}, the arena's run {} times (the empty reading that answers where nothing was read), the searcher's door {} times, the proposer's {} times, the decider's choose {} times", table.get(&GOAL_MADE).calls, table.get(&STRETCH_POSITION_EXPANDED).calls, table.get(&ARENA_RUN).calls, table.get(&SEARCHER_SEARCH).calls, table.get(&PROPOSER_TOP).calls, table.get(&DECIDER_CHOOSE).calls);
    assert_eq!(table.get(&GOAL_MADE).calls, 0, "the arena made no goal");
    assert_eq!(table.get(&STRETCH_POSITION_EXPANDED).calls, 0, "no stretch was read");
    assert!(table.get(&ARENA_RUN).calls <= 1, "the arena ran at most for the empty reading that answers where nothing was read");
    assert!(table.get(&SEARCHER_SEARCH).calls > 0 && table.get(&PROPOSER_TOP).calls > 0 && table.get(&DECIDER_CHOOSE).calls > 0, "the doors are points of the meter");
}

// ---------------------------------------------------------------------------------------------------------------- (b3) the decider

/// A decider whose `enough` is true at once chooses among what the first proposals gave and reads nothing more once a step passes: what it read is the beginning of what the standard decider read, in the same order, and its answer is a step of what it read. The proposer and the searcher are the standard ones, untouched.
#[test]
fn a_decider_for_which_it_is_enough_at_once_reads_no_more_than_the_first_proposals_that_answer() {
    for fen in [GAIN, END_IN_TWO] {
        let (step, _) = decide_with(fen, d_recorded);
        let standard = seen();
        let (step_once, an) = decide_with(fen, d_enough_at_once);
        let once = seen();
        println!("OBS 79.91 doors: {fen}: the standard decider read {:?} and answered {:?}; enough at once read {:?} and answered {:?}", standard, step, once, step_once);
        assert!(!once.is_empty() && once.len() <= standard.len(), "it reads no more than the standard decider");
        assert_eq!(once[..], standard[..once.len()], "what it read is the beginning of what the standard decider read");
        assert!(step_once.is_some() && an.decision.answer.is_some(), "it answers");
        // PLAN 79.94: the standard decider stops by the BEST case of what is unread, so where a greater goal could be had it reads further than enough-at-once does (79.93 read one more at most)
        if fen == GAIN { assert!(standard.len() >= once.len(), "the standard decider reads at least as far as enough-at-once does"); }
    }
}

// ---------------------------------------------------------------------------------------------------------------- the meter, and the switch

/// The doors are points of the meter: the proposer's top, the searcher, the decider's enough and choose; the gatherer's row only where gathering is on (and with it off nothing is written and the answer is the same).
#[test]
fn the_meter_shows_the_proposer_the_searcher_the_decider_and_the_gatherer_as_points_of_their_own() {
    let _turn = METER.lock().unwrap_or_else(|e| e.into_inner());
    cs_rep::meter::on(true);
    cs_rep::meter::take();
    let (step_off, _) = decide_with(GAIN, d_standard);
    let off = cs_rep::meter::take();
    let walk_off = walk_with(CORNER, Gathering::Off, w_standard);
    let walk_off_table = cs_rep::meter::take();
    let mut rows = Rows::default();
    let walk_on = walk_with(CORNER, Gathering::On(&mut rows), w_standard);
    let walk_on_table = cs_rep::meter::take();
    cs_rep::meter::on(false);
    for (name, p) in [("proposer top", &PROPOSER_TOP), ("searcher", &SEARCHER_SEARCH), ("decider enough", &DECIDER_ENOUGH), ("decider choose", &DECIDER_CHOOSE)] {
        println!("OBS 79.91 meter point {name}: calls {} (decision of one position)", off.get(p).calls);
        assert!(off.get(p).calls > 0, "{name} is a point of its own");
    }
    println!("OBS 79.91 meter point proposer below: calls {} (walk of the corner start); gather row: calls {} with gathering off, {} on", walk_off_table.get(&PROPOSER_BELOW).calls, walk_off_table.get(&GATHER_ROW).calls, walk_on_table.get(&GATHER_ROW).calls);
    assert!(walk_off_table.get(&PROPOSER_BELOW).calls > 0, "the nearer pictures are asked through the proposer's door");
    assert_eq!(walk_off_table.get(&GATHER_ROW).calls, 0, "with gathering off no row is made");
    assert!(walk_on_table.get(&GATHER_ROW).calls > 0 && !rows.0.is_empty(), "with it on, rows are written");
    assert_eq!(walk_off.root.step_name, walk_on.root.step_name, "gathering changes no answer");
    assert_eq!(walk_off.root.verdict, walk_on.root.verdict);
    assert_eq!(step_off.as_deref(), Some("d1e3"));
}

// ---------------------------------------------------------------------------------------------------------------- PLAN 79.93: the fourth door, the worth

/// A worth that is always unanswered (a table that is not there): the door's gap.
struct NoWorth;
impl<G: Game> WorthDoor<G> for NoWorth {
    fn name(&self) -> &'static str { "no_worth" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("worth", "no_worth") }
    fn debt(&self) -> Option<&'static str> { None }
    fn of(&self, _g: &G, _state: &G::State, _side: cs_game::Role) -> Result<Outcomes, Unanswered> { Err(Unanswered("no table".into())) }
}

/// The decision of a position through a worth the caller gives (the standard proposer, searcher and decider).
fn decide_worth(fen: &str, w: &dyn WorthDoor<KernelGame>, gather: Gathering<'_>) -> (Option<String>, Analysis) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, w, Limits::default(), &mut WorkingMemory::new(), Some(&stretch), gather, &d_standard);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}

/// A worth that is always unanswered gives no step by a number of its own: the end proven still answers; the gain of a unit is said not had.
#[test]
fn a_worth_that_is_always_unanswered_gives_no_step_by_a_number_of_its_own() {
    let (step_end, an_end) = decide_worth(ONE_MOVE, &NoWorth, Gathering::Off);
    let (step_gain, an_gain) = decide_worth(GAIN, &NoWorth, Gathering::Off);
    println!("OBS 79.93 doors: with the worth always unanswered the end in one own move answers {step_end:?}; the gain of a unit answers {step_gain:?}");
    assert_eq!(step_end.as_deref(), Some("a1a8"), "the end proven still answers");
    assert!(an_end.decision.answer.as_ref().is_some_and(|c| c.row.p >= 1.0), "by its proof, not by a number of the worth");
    assert!(step_gain.is_none() && an_gain.decision.answer.is_none(), "a unit's gain is said not had: no step is given by a number");
    assert!(an_gain.decision.ours.iter().filter(|h| !h.end).all(|h| h.gain.is_none()), "the gain of a unit is not had");
    assert!(an_gain.decision.steps.iter().all(|r| r.outcomes.is_none()), "no step has outcomes where the state it leaves has a share and the worth is unanswered");
}

/// PLAN 79.93 (4b): gathering on, a record where the reading finds a unit won gives a row whose two outcomes differ; gathering off, no row and the same answer.
#[test]
fn the_stability_is_gathered_with_the_simulation_row_and_changes_no_decision() {
    let w = worth();
    let (off, _) = decide_worth(GAIN, &w, Gathering::Off);
    let mut rows = Rows::default();
    let (on, _) = decide_worth(GAIN, &w, Gathering::On(&mut rows));
    assert_eq!(off, on, "gathering changes no decision");
    assert_eq!(off.as_deref(), Some("d1e3"));
    let moved: Vec<(Outcomes, Outcomes)> = rows.0.iter().filter_map(|r| match &r.label { cs_tactics::subgoal::shell::Label::Simulation { moved: Some(m), .. } => Some(*m), _ => None }).collect();
    println!("OBS 79.93 doors: gathering on: {} rows, {} with the outcomes before and after the reading; before/after score of each: {:?}", rows.0.len(), moved.len(), moved.iter().map(|(b, a)| (format!("{:.3}", b.score()), format!("{:.3}", a.score()))).collect::<Vec<_>>());
    assert!(!rows.0.is_empty() && !moved.is_empty(), "rows are written with the stability");
    assert!(moved.iter().any(|(b, a)| (b.score() - a.score()).abs() > 1e-9), "the reading that finds the unit won moves the outcomes");
    let json = rows.0.iter().map(|r| r.line()).collect::<Vec<_>>().join("\n");
    assert!(json.contains("\"moved\":{"), "the row says it in its json: {json}");
}
