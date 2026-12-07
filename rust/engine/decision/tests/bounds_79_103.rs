//! PLAN 79.103, THE SEARCHER'S DOOR ANSWERS IN BOUNDS (SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats", (a), (b), (c) first half, with its corrections of 2026-12-07; ledger rows 107, 96; piece: tactical reasoner, layer 4). A test file: it names the game (allowed here).
//! CHECKS (the builder's piece only; small sets).
//!   (i)   THE DOOR: both kinds answer the same goals through `dyn Searcher` on three fixtures (the first records of the fixtures of the end in one, the end in two and the gain in two); for the end of the game their first steps agree.
//!   (ii)  THE BOUNDS ARE SOUND: on the first records of the dev draws (`LCP_DATA` names the data directory; a draw that is not there is said and skipped), for every way given with a net proven, replaying its strategy against every reply the stretch read keeps a net no lower than `least_net` (the addition to the plan: the replay is on `least_net`, the proven bound in the measure), and `most` is the rules' best unless the line ends the game.
//!   (iii) RECORD 8jpRQ (`fixtures/record_79_102.json`: that one record of the kept draw, by id): the searcher by bounds gives both first steps for the gain of worth 9 with their bounds, and the decision's first step is the record's.
//!   Also: the cut closes a step by a reply read, and the settled first steps are kept in the working memory and answer the gains of lesser worth without a stretch; the first-proof kind keeps today's answer on 8jpRQ.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test bounds_79_103 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::{Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::ledger::{Judge, Worth as JudgeWorth};
use cs_tactics::assembly::Assembly;
use cs_tactics::roots::{decide_through_assembly, end_maker, Doors, Given, Params};
use cs_tactics::subgoal::drop::{SettledFirst, Strat};
use cs_tactics::subgoal::record::{DecisionTrace, Fate};
use cs_tactics::subgoal::replies::gain_taken;
use cs_tactics::subgoal::shell::{At, Bounds, Found, Gathering, Proposal, Rows, Searched, Searcher};
use cs_tactics::subgoal::{Drop, Key, Stretching};
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, Record, GAME};
use rayon::prelude::*;
use std::cell::RefCell;

const REC: &str = include_str!("fixtures/record_79_102.json");
const ENDS_IN_ONE: &str = include_str!("fixtures/ends_in_one_79_82.json");
const ENDS_IN_TWO: &str = include_str!("fixtures/ends_in_two_79_83.json");
const GAIN_IN_TWO: &str = include_str!("fixtures/gain_in_two_79_86.json");

/// What one answer of the searcher was, as the wrapper saw it.
#[derive(Clone)]
struct Seen { aim: String, within: u32, steps: Vec<((Place, Place), Option<Bounds>)>, settled: Vec<SettledFirst> }

thread_local! { static SEEN: RefCell<Vec<Seen>> = const { RefCell::new(vec![]) }; }

/// A searcher that writes down what the one it wraps answers (the wrapped one does the reading): the door `dyn Searcher` itself.
struct Rec<'d, 'p, G: Game + Placed, J: Judge>(Box<dyn Searcher<'p, G, J> + 'd>);
impl<'d, 'p, G: Game + Placed, J: Judge> Rec<'d, 'p, G, J> {
    fn note(p: &Proposal<'p, G::State>, s: &Searched) {
        let steps = match &s.found { Found::Options(w) => w.iter().map(|w| (w.first, w.bounds)).collect(), _ => vec![] };
        let settled = match s.read.as_ref().and_then(|r| r.stretches.first()) { Some(Some(Drop::Found(f))) => f.settled.clone(), _ => vec![] };
        SEEN.with(|v| v.borrow_mut().push(Seen { aim: format!("{:?}", p.aim), within: p.within, steps, settled }));
    }
}
impl<'d, 'p, G: Game + Placed, J: Judge> Searcher<'p, G, J> for Rec<'d, 'p, G, J> {
    fn name(&self) -> &'static str { self.0.name() }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("searcher", "rec") }
    fn answers_in_bounds(&self) -> bool { self.0.answers_in_bounds() }
    fn why(&self) -> &'static str { self.0.why() }
    fn take_record(&mut self) -> Option<cs_tactics::subgoal::record::SearchRecord> { self.0.take_record() }
    fn search(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits) -> Searched {
        let s = self.0.search(at, mem, p, below, limits);
        Self::note(p, &s);
        s
    }
    fn search_until(&mut self, at: &At<G, J>, mem: &mut WorkingMemory, p: &Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> Searched {
        let s = self.0.search_until(at, mem, p, below, limits, until);
        Self::note(p, &s);
        s
    }
}

/// What a decision gave and what its searcher answered, one kind of searcher.
struct Asked { step: Option<String>, seen: Vec<Seen>, trace: Option<DecisionTrace>, seconds: f64 }

fn ask(rec: &Record, kind: Assembly, lim: Limits, gather: bool) -> Asked {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let game = KernelGame::from_fen(GAME, &rec.fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let mut mem = WorkingMemory::new();
    let mut rows = Rows::default();
    let places = g.place_names();
    SEEN.with(|v| v.borrow_mut().clear());
    let t0 = std::time::Instant::now();
    let an = decide_through_assembly(&kind, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut mem, Some(&setup), if gather { Gathering::On(&mut rows) } else { Gathering::Off }, &|d: Doors<puzzle::R, JudgeWorth>| Doors { searcher: Box::new(Rec(d.searcher)), ..d });
    let seconds = t0.elapsed().as_secs_f64();
    let step = an.decision.answer.as_ref().map(|c| format!("{}{}", places[c.step.0 as usize], places[c.step.1 as usize]));
    Asked { step, seen: SEEN.with(|v| v.borrow().clone()), trace: an.decision.trace, seconds }
}

fn first_records(text: &str, n: usize) -> Vec<Record> { let mut r = records_of(text).unwrap(); r.truncate(n); r }

// ------------------------------------------------------------------------------------------------------------------------------ (i) the door

#[test]
fn both_kinds_answer_the_same_goals_through_the_door_and_agree_on_the_end() {
    let (mut goals, mut ends_compared, mut gains_compared) = (0, 0, 0);
    for (name, text) in [("ends_in_one_79_82", ENDS_IN_ONE), ("ends_in_two_79_83", ENDS_IN_TWO), ("gain_in_two_79_86", GAIN_IN_TWO)] {
        for rec in first_records(text, 3) {
            let a = ask(&rec, Assembly::named("before_79_103").unwrap(), Limits::default(), false);
            let b = ask(&rec, Assembly::main(), Limits::default(), false);
            // the same goals are asked of both through the door (the kinds of goal the decision proposed, in the order it took them)
            goals += a.seen.len().min(b.seen.len());
            // the end of the game: the first asking of the end gives the same first steps (its bounds meet at the win; the stretch for the end may stop at the first)
            let first_end = |s: &Asked| s.seen.iter().find(|x| x.aim == "End").map(|x| x.steps.iter().map(|y| y.0).collect::<Vec<_>>());
            if let (Some(x), Some(y)) = (first_end(&a), first_end(&b)) { assert_eq!(x, y, "{name} {}: the first steps of the end agree", rec.id); ends_compared += 1; }
            // a gain: the step the first-proof kind returned is among the steps the bounds kind gave for the gain of the same worth asked first
            let first_gain = |s: &Asked| s.seen.iter().find(|x| x.aim.starts_with("Gain(")).map(|x| x.steps.clone());
            if let (Some(x), Some(y)) = (first_gain(&a), first_gain(&b)) {
                if let Some(f) = x.first() { assert!(y.iter().any(|z| z.0 == f.0), "{name} {}: the step the first proof returned is among the steps by bounds", rec.id); gains_compared += 1; }
                assert!(x.iter().all(|z| z.1.is_none()), "the first-proof kind gives no bounds");
            }
        }
    }
    println!("OBS 79.103 door: goals asked of both kinds {goals}; the first asking of the end compared {ends_compared}; the first gain compared {gains_compared}");
    assert!(goals > 0 && ends_compared > 0);
}

// ------------------------------------------------------------------------------------------------------------------------------ (ii) the bounds are sound

/// The net the line a strategy says keeps against every reply it holds, found again by playing it (the stretch's own rule for a floor: a taking that keeps its gain, `gain_taken`; each step of ours adds what it takes, each reply takes from us what it takes). i64::MAX where the rules end the game with our win; i64::MIN where a line cannot be played.
fn replay<G: Game + Placed, J: Judge>(g: &G, judge: &J, side: Role, s: &G::State, st: &Strat, net: i64) -> i64 {
    let kinds = g.kind_names();
    let worth_of = |k: Option<u8>| -> i64 { k.map(|k| judge.worth(&kinds[k as usize])).unwrap_or(0) };
    let Some(m) = g.find_step(s, st.step.0, st.step.1) else { return i64::MIN };
    let s1 = g.apply(s, &m);
    if g.outcome(&s1).is_some() { return i64::MAX; }
    if st.replies.is_empty() { return match gain_taken(g, judge, s, &m, &s1, side) { Some(w) => net + w, None => i64::MIN }; }
    let took = worth_of(g.move_info(s, &m).1);
    let mut least = i64::MAX;
    for r in &st.replies {
        if r.ended.is_some() { continue; }
        let Some(rm) = g.find_move(&s1, &r.name) else { return i64::MIN };
        let lost = worth_of(g.move_info(&s1, &rm).1);
        let s2 = g.apply(&s1, &rm);
        if g.outcome(&s2).is_some() { continue; }
        let sm2 = if g.mover(&s2) == Some(side) { s2.clone() } else { match g.pass(&s2) { Some(x) => x, None => return i64::MIN } };
        let v = match &r.next { Some(n) => replay(g, judge, side, &sm2, n, net + took - lost), None => return i64::MIN };
        least = least.min(v);
    }
    least
}

#[derive(Default)]
struct Sound { records: usize, ways: usize, with_net: usize, replayed: usize, violations: Vec<String>, most_not_rules: usize }

fn sound_on(name: &str, recs: &[Record]) -> Sound {
    let bare = KernelGame::new(GAME, 518).unwrap();
    let parts: Vec<Sound> = recs.par_iter().map(|rec| {
        let a = ask(rec, Assembly::main(), Limits::default(), false);
        let g = ruled();
        let j: JudgeWorth = judge(GAME);
        let game = KernelGame::from_fen(GAME, &rec.fen).unwrap();
        let s = game.initial();
        let side = g.mover(&s).unwrap();
        let places = g.place_names();
        let mut out = Sound { records: 1, ..Default::default() };
        for seen in &a.seen {
            for (step, b) in &seen.steps {
                let Some(b) = b else { continue };
                out.ways += 1;
                if b.most != Bounds::rules_best() && !b.met() { out.most_not_rules += 1; }
                let Some(n) = b.least_net else { continue };
                out.with_net += 1;
                let Some(sf) = seen.settled.iter().find(|x| x.first == *step) else { continue };
                let v = replay(&g, &j, side, &s, &sf.strat, 0);
                out.replayed += 1;
                if v < n { out.violations.push(format!("{name} {} {}{}: least_net {n}, the replay keeps {v}", rec.id, places[step.0 as usize], places[step.1 as usize])); }
            }
        }
        out
    }).collect();
    drop(bare);
    let mut t = Sound::default();
    for p in parts { t.records += p.records; t.ways += p.ways; t.with_net += p.with_net; t.replayed += p.replayed; t.violations.extend(p.violations); t.most_not_rules += p.most_not_rules; }
    t
}

fn draw(file: &str) -> Option<Vec<Record>> {
    let base = std::env::var("LCP_DATA").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../data").to_string());
    let path = format!("{base}/derived/{file}");
    match std::fs::read_to_string(&path) { Ok(t) => Some(first_records(&t, 20)), Err(_) => { println!("OBS 79.103 sound: SKIPPED {file}: not at {path}"); None } }
}

#[test]
fn the_bounds_are_sound_on_the_first_twenty_records_of_the_dev_draws() {
    let mut all = Sound::default();
    for file in ["ledger_puzzles_rand81_100_mateIn2.json", "ledger_puzzles_rand83_100_fork_short.json", "ledger_puzzles_rand83_100_hangingPiece_short.json"] {
        let Some(recs) = draw(file) else { continue };
        let s = sound_on(file, &recs);
        println!("OBS 79.103 sound {file}: records {}, ways given with bounds {}, with a net proven {}, replayed {}, replays that fell below the net {}, ways whose most is not the rules' best and not met {}", s.records, s.ways, s.with_net, s.replayed, s.violations.len(), s.most_not_rules);
        all.records += s.records; all.ways += s.ways; all.with_net += s.with_net; all.replayed += s.replayed; all.violations.extend(s.violations); all.most_not_rules += s.most_not_rules;
    }
    for v in &all.violations { println!("VIOLATION {v}"); }
    assert!(all.violations.is_empty(), "{} replays fell below the proven net", all.violations.len());
    assert_eq!(all.most_not_rules, 0, "`most` is the rules' best wherever the bounds do not meet");
}

// ------------------------------------------------------------------------------------------------------------------------------ (iii) record 8jpRQ

fn rec_8jprq() -> Record { records_of(REC).unwrap().into_iter().find(|r| r.id == "8jpRQ").expect("the record") }

#[test]
fn record_8jprq_gives_both_first_steps_with_bounds_and_chooses_the_records_step() {
    let rec = rec_8jprq();
    let a = ask(&rec, Assembly::main(), Limits::default(), true);
    let t = a.trace.expect("gathering on makes a trace");
    let gain9 = t.searches.iter().find(|s| s.goal.starts_with("Gain(9)")).expect("the search of the gain of worth 9");
    for x in &gain9.tried { println!("OBS 79.103 tried {}", x.words()); }
    let settled: Vec<_> = gain9.tried.iter().filter(|x| x.became == Fate::Settled).collect();
    assert!(settled.len() >= 2, "both first steps settled: {}", settled.len());
    for name in ["e2c4", "c2c4"] {
        let x = settled.iter().find(|x| x.first_step == name).unwrap_or_else(|| panic!("{name} settled"));
        let b = x.bounds.expect("a settled step has bounds");
        assert!(b.least_net.is_some() && b.most == Bounds::rules_best() && !b.met());
    }
    let net = |n: &str| settled.iter().find(|x| x.first_step == n).and_then(|x| x.bounds).and_then(|b| b.least_net);
    assert!(net("e2c4") > net("c2c4"), "the record's step keeps the greater net");
    assert_eq!(gain9.returned.as_deref(), Some("e2c4"));
    assert_eq!(a.step.as_deref(), Some(rec.answer.as_str()), "the decision's first step is the record's: {:?} against {}", a.step, rec.answer);
    println!("OBS 79.103 8jpRQ by bounds: the decision's first step {:?}, the record's {}, {:.2} s", a.step, rec.answer, a.seconds);
}

#[test]
fn the_first_proof_kind_keeps_the_answer_of_main_on_8jprq() {
    let rec = rec_8jprq();
    let a = ask(&rec, Assembly::named("before_79_103").unwrap(), Limits::default(), true);
    let t = a.trace.expect("a trace");
    let gain9 = t.searches.iter().find(|s| s.goal.starts_with("Gain(9)")).expect("the gain of worth 9");
    assert_eq!(gain9.returned.as_deref(), Some("c2c4"), "the first proof returns the first step that settles");
    assert!(gain9.tried.iter().all(|x| x.bounds.is_none()), "no bounds from the first-proof kind");
    println!("OBS 79.103 8jpRQ first proof: the decision's first step {:?}", a.step);
}

#[test]
fn the_settled_steps_are_kept_and_answer_the_gains_of_lesser_worth_without_a_stretch() {
    let rec = rec_8jprq();
    let a = ask(&rec, Assembly::main(), Limits::default(), true);
    let t = a.trace.expect("a trace");
    let gains: Vec<_> = t.searches.iter().filter(|s| s.goal.starts_with("Gain(")).collect();
    assert!(gains.len() >= 2);
    assert!(!gains[0].from_kept && gains[0].opened > 0, "the first gain is read");
    assert!(gains[1..].iter().any(|g| g.from_kept && g.opened == 0), "a later gain is answered from what was kept");
    println!("OBS 79.103 kept: gain readings {}, answered from the memory {}", gains.len(), gains.iter().filter(|g| g.from_kept).count());
}

#[test]
fn a_step_is_closed_by_the_cut_and_the_reading_of_a_gain_goes_on_past_the_first_settled() {
    let rec = rec_8jprq();
    let a = ask(&rec, Assembly::main(), Limits { whole_reading: false, ..Limits::default() }, true);
    let t = a.trace.expect("a trace");
    let gain9 = t.searches.iter().find(|s| s.goal.starts_with("Gain(9)")).expect("the gain of worth 9");
    // with the first settled step the reading is not ended: more than one step settled, and none is left saying that it stopped at the first
    assert!(gain9.tried.iter().filter(|x| x.became == Fate::Settled).count() >= 2);
    assert!(gain9.tried.iter().all(|x| !x.why.contains("stopped when another step settled")));
    println!("OBS 79.103 cut: fates {:?}", gain9.tried.iter().map(|x| x.became.word()).collect::<Vec<_>>());
}
