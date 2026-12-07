//! PLAN 79.94 STEPS 2 TO 4 (SYSTEM_SPEC 11 "No depth number: the reading is ordered by the key over both sides' lines, an answer comes only from a natural end, and the decider says when it is enough", "How \"no depth number\" is to be built on what exists"; ledger rows 98, 100, 99, 96, 95, 86). Tests of the piece only (this file names the game: a test source).
//! (A) a goal not reached within the own moves asked is UNREAD, never refuted, and says how far it was read; a goal refuted by a reply stays refuted; (B) the same kind is offered one own move deeper by the proposer, with a lower key, and waits in the one agenda; a proposer that never offers deeper leaves it unread; (C) the stop is the best case of what is unread, a proven choice, or the clock, and what the clock cut is listed.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::ledger::{Judge, Worth};
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide_through, end_maker, Analysis, Doors, Given, Params as RootParams};
use cs_tactics::subgoal::shell::{At, ByUnits, Found, Gathering, Making, Near, Proposal, Proposer, Searched, Searcher, Stop, TooFar};
use cs_tactics::subgoal::{Outlook, Stretching};
use driver::{given, judge, leader_kind, world};

/// A proposer that proposes the top and nothing deeper (it never offers an unread goal again).
struct NeverDeeper<'d, 'p, G: Game + Placed, J: Judge>(Box<dyn Proposer<'p, G, J> + 'd>);
impl<'d, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for NeverDeeper<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "never_deeper" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("proposer", "never_deeper") }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, at: &At<G, J>, mem: &mut cs_rep::working::WorkingMemory) -> Vec<Proposal<'p, G::State>> { self.0.top(at, mem) }
    fn make(&self, at: &At<G, J>, mem: &mut cs_rep::working::WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> { self.0.make(at, mem, p) }
    fn below(&self, _at: &At<G, J>, _mem: &mut cs_rep::working::WorkingMemory, _goal: &Proposal<'p, G::State>, _got: &TooFar) -> Vec<Proposal<'p, G::State>> { vec![] }
}

/// A searcher that cannot see farther than its asking: an end is said unread (and how far it was read) at every asking below `sees`, and read by the searcher it wraps at `sees` and deeper (a goal `sees` own moves off, said by a fake because no position with an end that far is at hand that the end's reading proves). Everything but the end is passed on.
struct SeesTo<'d, 'p, G: Game + Placed, J: Judge> { inner: Box<dyn Searcher<'p, G, J> + 'd>, sees: u32 }
impl<'d, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for SeesTo<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "sees_to" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("searcher", "sees_to") }
    fn answers_in_bounds(&self) -> bool { self.inner.answers_in_bounds() }
    fn why(&self) -> &'static str { self.inner.why() }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits) -> Searched {
        if p.aim == Making::End && p.within < self.sees {
            let tf = TooFar { near: Near { moves: p.within, read: true }, read_to: Some(p.within), why: "the fake sees no farther".into() };
            return Searched { aside: None, found: Found::TooFar(tf.clone()), read: None, deeper: Some(tf) };
        }
        self.inner.search(at, mem, p, below, limits)
    }
}

fn worth() -> ByUnits { ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// The decision of a position as the puzzle driver asks it, with `limits`, through the doors `change` gives.
fn decide_with<F: for<'d, 'p> Fn(Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth>>(fen: &str, limits: Limits, change: F) -> (Option<String>, Analysis) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &worth(), limits, &mut WorkingMemory::new(), Some(&stretch), Gathering::Off, &change);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}
fn standard<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { d }
fn sees_three<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { searcher: Box::new(SeesTo { inner: d.searcher, sees: 3 }), ..d } }
fn never_and_sees_three<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { proposer: Box::new(NeverDeeper(d.proposer)), searcher: Box::new(SeesTo { inner: d.searcher, sees: 3 }), ..d } }
fn never_deeper<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { proposer: Box::new(NeverDeeper(d.proposer)), ..d } }

/// The end of the game in two own moves.
const END_IN_TWO: &str = "2k5/7p/pBp2N2/6p1/5R1q/1B4bb/PPP3P1/6QK b - - 0 24";
/// The end of the game in one own move.
const ONE_MOVE: &str = "7k/8/6K1/8/8/8/8/R7 w - - 0 1";
/// A unit of ours takes a unit of theirs.
const GAIN: &str = "8/8/2k5/P1p5/2K5/4np2/8/3N4 w - - 1 55";
/// A record whose end the stretch for the end does not settle within one own move or two (an end of one own move is imagined, no reply is read against it that proves it).
const HRZOC: &str = "6rr/p1p2k2/1b1p1p2/5P2/2N2B2/2P2Ppp/P5P1/R4R1K b - - 1 27";

fn end_rows(an: &Analysis) -> Vec<(u32, bool, Option<usize>, Option<f64>)> { an.decision.proposals.iter().filter(|r| r.aim == "End").map(|r| (r.within, r.read.is_some(), r.read, r.key)).collect() }

// ---------------------------------------------------------------------------------------------------------------- (A)

/// A goal not reached within the own moves asked is unread, not refuted, and says how far it was read (the end of the record hRzOC, which the stretch for the end does not settle within the own moves asked).
#[test]
fn an_end_not_reached_within_the_own_moves_asked_is_unread_and_says_how_far() {
    for first in [1u32, 2] {
        let (_, an) = decide_with(HRZOC, Limits { win_first: first, gain_first: 0, ..Limits::default() }, never_deeper);
        let ends: Vec<_> = an.decision.ours.iter().filter(|h| h.end).collect();
        println!("OBS 79.94 test: the end asked to {first}: {:?}", ends.iter().map(|h| (h.outlook.word(), h.own_moves, h.read_to, h.chance)).collect::<Vec<_>>());
        assert!(!ends.is_empty(), "the end has a way (a whole plan, no reply read against it)");
        assert!(!ends.iter().any(|h| h.outlook == Outlook::Refuted), "no end is refuted where the own moves asked ran out");
        assert!(ends.iter().all(|h| h.outlook == Outlook::Unread && h.read_to == Some(first) && h.chance > 0.0 && h.chance < 1.0), "unread, read to {first}, at the chance of its nearness: {ends:?}");
    }
}

/// The mixture of a step with an unread end of theirs uses its chance, never nought: a limit's hit is not a refutation.
#[test]
fn an_unread_end_of_theirs_has_the_chance_of_its_nearness() {
    let (_, an) = decide_with(HRZOC, Limits::default(), standard);
    let theirs: Vec<_> = an.decision.theirs.iter().filter(|h| h.end).collect();
    println!("OBS 79.94 test: the other side's ends after the steps looked at: {:?}", theirs.iter().map(|h| (h.outlook.word(), h.own_moves, h.read_to, h.chance)).collect::<Vec<_>>());
    for h in &theirs {
        if h.outlook == Outlook::Unread { assert!(h.chance > 0.0 && h.read_to.is_some(), "an unread end has a chance, not nought, and says how far: {h:?}"); }
        if h.outlook == Outlook::Refuted { assert!(h.read_to.is_none(), "a refutation says no limit: {h:?}"); }
    }
}

// ---------------------------------------------------------------------------------------------------------------- (B)

/// A goal three own moves off is proven at the third asking with no constant changed: the first asking reads to one own move; the proposer offers the same kind one own move deeper each time the answer is unread, with a lower key each time, and the third asking proves it. A proposer that never offers deeper leaves it unread.
#[test]
fn a_goal_three_own_moves_off_is_proven_at_the_third_asking_and_never_without_it() {
    let lim = Limits { win_first: 1, gain_first: 0, ..Limits::default() };
    let (step, an) = decide_with(ONE_MOVE, lim, sees_three);
    let rows = end_rows(&an);
    println!("OBS 79.94 test: asked to 1 first, a searcher that sees from 3: the rows of the end (within, read?, order, key): {rows:?}; answer {step:?}, stop {:?}", an.decision.stop);
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![1, 2, 3], "the same kind, one own move deeper each time");
    assert!(rows.iter().all(|r| r.1), "each asking was read");
    assert!(rows[0].3.unwrap() > rows[1].3.unwrap() && rows[1].3.unwrap() > rows[2].3.unwrap(), "each deeper proposal has the lower key: {rows:?}");
    assert!(an.decision.ours.iter().any(|h| h.end && h.outlook == Outlook::Proven), "proven at the third asking");
    assert_eq!(step.as_deref(), Some("a1a8"));
    assert_eq!(an.decision.stop, Stop::Certain);
    // the same without the proposer's deeper offer: unread
    let (step_n, an_n) = decide_with(ONE_MOVE, lim, never_and_sees_three);
    assert_eq!(end_rows(&an_n).len(), 1, "asked once");
    assert!(an_n.decision.ours.iter().all(|h| h.outlook != Outlook::Proven) && step_n.is_none(), "never proven without the deeper asking: {step_n:?}");
    // and the deeper proposals are real proposals of the agenda: they are listed among the proposals of both sides, ours and theirs in one order
    assert!(an.decision.proposals.iter().any(|r| !r.ours), "the proposals of the other side wait in the same agenda");
}

/// Asked deeper for real: an end that comes back unread at its first asking is offered again, one own move deeper and lower in the key, while the budget of positions and the clock allow (some of the records of the ends in two are unread at one own move and not proven by another proposal).
#[test]
fn an_unread_end_is_offered_again_one_own_move_deeper_with_a_lower_key() {
    let mut seen = 0;
    for fen in ["3r1k1r/pb2ppbp/5np1/2p1q3/B7/2N1B3/PPP3PP/2KR3R w - - 0 17", "1k4rr/p1p5/Qb6/3P4/8/PR6/1P5p/R6K b - - 0 44", "6rk/pp3ppp/1qb1rB2/3p4/3P2Q1/6R1/PP3PPP/3R2K1 w - - 4 23", "2k5/1pp5/P2b4/3N2pp/P2q4/1Q1p4/3P1PPP/R5K1 b - - 0 28", "6k1/1p3ppp/3p4/8/4r3/8/2PK2PP/R7 w - - 0 29"] {
        let (_, an) = decide_with(fen, Limits { win_first: 1, gain_first: 0, move_seconds: 30.0, ..Limits::default() }, standard);
        let rows = end_rows(&an);
        println!("OBS 79.94 test: {fen} asked to 1 first: rows of the end (within, read?, order, key) {rows:?}; stop {:?}", an.decision.stop);
        if rows.len() < 2 { continue; }
        seen += 1;
        for w in rows.windows(2) { assert_eq!(w[1].0, w[0].0 + 1, "one own move deeper each time"); assert!(w[1].3.unwrap() < w[0].3.unwrap(), "with a lower key"); }
    }
    assert!(seen >= 1, "at least one record's end was offered deeper");
}

// ---------------------------------------------------------------------------------------------------------------- (C)

/// The clock stops the reading and what was left unread is listed with its keys; a proven end stops at once, certain.
#[test]
fn the_clock_stops_it_and_the_unread_are_listed_and_a_proven_end_stops_at_once() {
    let out_of_time = Limits { move_seconds: 0.0, ..Limits::default() };
    let (step, an) = decide_with(GAIN, out_of_time, standard);
    println!("OBS 79.94 test: with no seconds the stop is {:?}, the answer {step:?}, {} proposals left unread: {:?}", an.decision.stop, an.decision.unread.len(), an.decision.unread.iter().map(|r| (r.aim.clone(), r.within, r.key)).collect::<Vec<_>>());
    assert_eq!(an.decision.stop, Stop::Clock);
    assert!(step.is_some(), "an answer is given where one exists");
    assert!(!an.decision.unread.is_empty() && an.decision.unread.iter().all(|r| r.read.is_none() && r.key.is_some()), "what the clock cut is listed with its keys");
    let (step1, an1) = decide_with(ONE_MOVE, Limits::default(), standard);
    println!("OBS 79.94 test: the end in one own move: stop {:?}, answer {step1:?}", an1.decision.stop);
    assert_eq!(an1.decision.stop, Stop::Certain, "a proven end stops it at once");
}

/// A certain small gain does not stop the reading while a greater goal could be had and time is left: with seconds to spare every proposal is read, or what is left is listed; "nothing could change the choice" is said only where nothing is left unread, whose best case could.
#[test]
fn a_certain_small_gain_does_not_stop_the_reading_while_a_greater_goal_could_be_had() {
    let (step, an) = decide_with(GAIN, Limits { move_seconds: 60.0, ..Limits::default() }, standard);
    let read = an.decision.proposals.iter().filter(|r| r.read.is_some()).count();
    println!("OBS 79.94 test: a unit won for certain {step:?}: stop {:?}; read {read} of {}; left {:?}", an.decision.stop, an.decision.proposals.len(), an.decision.unread.iter().map(|r| (r.aim.clone(), r.within)).collect::<Vec<_>>());
    assert_eq!(step.as_deref(), Some("d1e3"));
    assert!(an.decision.stop != Stop::Clock, "sixty seconds were not used");
    assert!(read >= 2, "the first proposal's certain gain did not stop the reading: {read}");
    // what is left unread, if anything, has a best case that cannot pass the choice (the standing said so): its gain is smaller than the room above the choice
    for r in &an.decision.unread { assert!(r.gain.is_some(), "a listed proposal has its gain: {r:?}"); }
}

/// An end that stands unread in the agenda at its best case (the win) keeps a smaller certain gain from being the last word: the stop for a position where the end is a proposal and not proven is never `Certain`.
#[test]
fn the_stop_is_certain_only_where_the_choice_is_proven_at_the_best_score() {
    let (_, an) = decide_with(GAIN, Limits::default(), standard);
    assert!(an.decision.stop != Stop::Certain, "a unit won is not the best score: {:?}", an.decision.stop);
}
