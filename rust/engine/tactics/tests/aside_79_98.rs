//! PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal; the reading goes over every item first and goes deep where progress is seen; a goal on which no progress is made is set aside for the next"; ledger rows 103, 98, 96). Tests of the piece only, on named positions: (1) a reading left and taken up again is the reading made in one run (the stop condition of the plan), and nothing of it is refuted while it waits; (2) a single goal is read as before (nothing to give way to); (3) a goal set aside waits behind a proposal that is read before its reading ends, and is taken up again without a root made twice; (4) the end is ordered by its rank, a count of lacks with no price, and priced only when taken.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::picture_asks;
use cs_tactics::ledger::{Judge, Worth};
use cs_tactics::limits::Limits;
use cs_tactics::roots::{decide_through, end_maker, win_roots, Analysis, Doors, Given, Params as RootParams};
use cs_tactics::subgoal::shell::{At, ByUnits, Gathering, Making, Proposal, Proposer, TooFar};
use cs_tactics::subgoal::{analyse, analyse_until, Key, Keep, Long, Outlook, Stretching, Verdict, HOPEFUL_PRIORITY};
use driver::{given, judge, leader_kind, world};

fn worth() -> ByUnits { ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn setup() -> (KernelGame, cs_tactics::sheet::base_graph::Static, Worth, u8, Given) {
    let (g, st) = world("chess");
    let leader = leader_kind(&g, "chess");
    let kinds = g.kind_names();
    let worths: Vec<(u8, i64)> = given("chess", "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    (g, st, judge("chess"), leader, Given { leader, worths })
}

/// A proposer that gives only the proposals of one kind (a single goal in the agenda).
struct Only<'d, 'p, G: Game + Placed, J: Judge>(Box<dyn Proposer<'p, G, J> + 'd>, fn(&Proposal<'p, G::State>) -> bool);
impl<'d, 'p, G: Game + Placed, J: Judge> Proposer<'p, G, J> for Only<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "only" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("proposer", "only") }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, at: &At<G, J>, mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> { self.0.top(at, mem).into_iter().filter(|p| (self.1)(p)).collect() }
    fn make(&self, at: &At<G, J>, mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> { self.0.make(at, mem, p) }
    fn below(&self, at: &At<G, J>, mem: &mut WorkingMemory, goal: &Proposal<'p, G::State>, got: &TooFar) -> Vec<Proposal<'p, G::State>> { self.0.below(at, mem, goal, got) }
}

fn decide_with<F: for<'d, 'p> Fn(Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth>>(fen: &str, limits: Limits, change: F) -> (Option<String>, Analysis) {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", fen).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let an = decide_through(&g, &st, &s, asker, &gv, &p, &j, &worth(), limits, &mut WorkingMemory::new(), Some(&stretch), Gathering::Off, &change);
    let names = g.place_names();
    let step = an.read.plan.as_ref().and_then(|p| p.steps.first()).map(|x| format!("{}{}", names[x.from as usize], names[x.to as usize]));
    (step, an)
}
fn standard<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { d }
fn only_the_end<'d, 'p>(d: Doors<'d, 'p, KernelGame, Worth>) -> Doors<'d, 'p, KernelGame, Worth> { Doors { proposer: Box::new(Only(d.proposer, |p| p.aim == Making::End)), ..d } }

/// A position of units won where several kinds of goal wait together, and a position where the end is had in two own moves.
const MANY: &str = "rn2k1r1/1p2bp2/q1p1p1n1/3pPpNQ/p2P1P2/P1PN3P/1P4P1/R1B2RK1 b q - 0 18";
const END_IN_TWO: &str = "2k5/7p/pBp2N2/6p1/5R1q/1B4bb/PPP3P1/6QK b - - 0 24";

// ---------------------------------------------------------------------------------------------------------------- (1) the stop condition of the plan

/// A reading left after some reading and taken up again from its kept arena is the reading made in one run: the same verdicts, the same plan, the same goals made (no root made twice); while it waited it was unread and nothing of it was refuted.
#[test]
fn a_reading_left_and_taken_up_again_is_the_reading_made_in_one_run() {
    let (g, st, j, leader, gv) = setup();
    let s = KernelGame::from_fen("chess", END_IN_TWO).unwrap().initial();
    let asker = g.turn(&s);
    let p = RootParams { k: 3, end_nodes: 200_000, tree_nodes: 4000 };
    let pictures = |m: &mut WorkingMemory, x: &<KernelGame as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let stretch = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let lim = Limits { move_seconds: f64::INFINITY, stretch_depth: 2, stretch_nodes: Limits::default().win_nodes, ..Limits::default() };
    let mut mem0 = WorkingMemory::new();
    let ends: Vec<_> = win_roots(&mut mem0, &g, &st, &s, asker, &gv, &p, &j).into_iter().flat_map(|r| r.ends).collect();
    assert!(!ends.is_empty());
    // in one run
    let whole = analyse(&g, &st, &s, asker, &ends, &HOPEFUL_PRIORITY, &j, lim, &mut WorkingMemory::new(), Some(&stretch));
    // left after some reading (the key of an item of more single moves than `moves` is below the key given), then taken up again with nothing to give way to; at several keys, so that it is left after more and more of the reading
    for moves in [3u32, 7, 9, 11, 15] {
        let mut mem = WorkingMemory::new();
        let mut keep = Keep::of(Some(1.0), true);
        let until = Some(Key::of(1.0, 1.0, moves));
        let (first, aside) = analyse_until(&g, &st, &s, asker, &ends, &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&stretch), Long::of(Some(&stretch)), until, &mut keep);
        println!("OBS 79.98 test: left at single moves {moves}: at key {:?}; positions opened so far {} (of {} in one run); verdicts {:?}", aside.map(|k| (k.chance, k.moves)), first.stretch_stats.as_ref().map(|x| x.nodes).unwrap_or(0), whole.stretch_stats.as_ref().map(|x| x.nodes).unwrap_or(0), first.shown.iter().map(|x| x.verdict.word()).collect::<Vec<_>>());
        if aside.is_none() { assert!(!keep.is_set()); continue; }
        assert!(keep.is_set(), "the reading was left and its arena is kept");
        assert!(first.shown.iter().all(|x| !matches!(x.verdict, Verdict::No(_))), "while it waits, nothing of it is refuted: {:?}", first.shown.iter().map(|x| x.verdict.word()).collect::<Vec<_>>());
        let (second, again) = analyse_until(&g, &st, &s, asker, &ends, &HOPEFUL_PRIORITY, &j, lim, &mut mem, Some(&stretch), Long::of(Some(&stretch)), None, &mut keep);
        assert!(again.is_none() && !keep.is_set(), "taken up again with nothing to give way to, it runs to its end");
        let words = |a: &cs_tactics::subgoal::Analysis| a.shown.iter().map(|x| x.verdict.word()).collect::<Vec<_>>();
        assert_eq!(words(&whole), words(&second), "the same verdicts");
        assert_eq!(whole.plan, second.plan, "the same plan");
        assert_eq!(whole.won, second.won);
        assert_eq!(whole.stats.goals, second.stats.goals, "no goal made twice and none missed");
        assert_eq!((whole.stats.means, whole.stats.defects), (second.stats.means, second.stats.defects));
        assert_eq!(whole.stretch_stats.as_ref().map(|x| (x.nodes, x.expanded)), second.stretch_stats.as_ref().map(|x| (x.nodes, x.expanded)), "the stretch opened the same positions");
    }
}

// ---------------------------------------------------------------------------------------------------------------- (2) a single goal is read as before

/// With one proposal in the agenda there is none to give way to: nothing is set aside and the answer is the one with the switch off.
#[test]
fn a_single_goal_is_read_as_before() {
    let on = Limits { aside_between: true, move_seconds: f64::INFINITY, ..Limits::default() };
    let off = Limits { aside_between: false, move_seconds: f64::INFINITY, ..Limits::default() };
    let (step_on, an_on) = decide_with(END_IN_TWO, on, only_the_end);
    let (step_off, an_off) = decide_with(END_IN_TWO, off, only_the_end);
    println!("OBS 79.98 test: one goal in the agenda: answer {step_on:?} with the switch on, {step_off:?} off; set aside {}", an_on.decision.proposals.iter().map(|r| r.asides).sum::<u32>());
    assert_eq!(step_on, step_off);
    assert!(an_on.decision.proposals.iter().all(|r| r.asides == 0 && r.resumed == 0), "nothing is left for nothing");
    assert!(step_on.is_some());
}

// ---------------------------------------------------------------------------------------------------------------- (3) far goal set aside, the near one read first, taken up again

/// Where kinds of goal wait together a reading whose best item falls below the key of the next proposal is set aside behind it, the proposal behind which it waits is read after the first asking of the set-aside one began and before its reading ends, the set-aside one is taken up again, and the decision ends (nothing is refuted by waiting).
#[test]
fn a_goal_far_off_is_set_aside_for_the_next_and_taken_up_again() {
    let (_, an) = decide_with(MANY, Limits { aside_between: true, move_seconds: f64::INFINITY, ..Limits::default() }, standard);
    let rows = &an.decision.proposals;
    let asides: Vec<_> = rows.iter().enumerate().filter(|(_, r)| r.asides > 0).collect();
    println!("OBS 79.98 test: {} proposals of {} were set aside: {:?}", asides.len(), rows.len(), asides.iter().map(|(_, r)| (r.aim.clone(), r.ours, r.asides, r.resumed, r.read)).collect::<Vec<_>>());
    assert!(!asides.is_empty(), "a reading was left for a proposal of a higher key");
    for (_, r) in &asides {
        assert_eq!(r.aside_log.len() as u32, r.asides);
        assert!(r.resumed <= r.asides, "taken up again no more often than left");
        let first_read = r.read.expect("a set-aside proposal was taken first");
        // the proposal it waited behind was read at a later turn than the set-aside one's first, and the set-aside one was taken up again after it
        let behind = r.aside_log[0].rsplit("behind ").next().unwrap().to_string();
        let later = rows.iter().any(|o| format!("{} of {}", o.aim, if o.ours { "ours" } else { "theirs" }) == behind && o.read.is_some_and(|n| n > first_read));
        assert!(later, "{} waits behind {behind}, read after it: {:?}", r.aim, r.aside_log);
    }
    assert!(asides.iter().any(|(_, r)| r.resumed > 0), "one set aside is taken up again");
    // nothing is refuted for having waited: the outlooks the decision holds are of readings that ended
    assert!(an.decision.ours.iter().all(|h| h.outlook != Outlook::Refuted || h.read_to.is_none()));
}

// ---------------------------------------------------------------------------------------------------------------- (4) the end is ranked, priced when taken

/// The end is ordered by its PRICE (the nearness `win_roots` gives, as before 79.98) and the rank of its picture (a count of lacks, no price) is gathered beside it, for the print: the proposal's note says both, and the rank does not change the order.
#[test]
fn the_end_is_ordered_by_its_price_and_its_rank_is_gathered() {
    let (step, an) = decide_with(END_IN_TWO, Limits { move_seconds: f64::INFINITY, ..Limits::default() }, standard);
    let ends: Vec<_> = an.decision.proposals.iter().filter(|r| r.aim == "End").collect();
    println!("OBS 79.98 test: the end proposals (near, note): {:?}; answer {step:?}", ends.iter().map(|r| (r.near, r.note.clone())).collect::<Vec<_>>());
    assert!(!ends.is_empty() && ends.iter().any(|r| r.read.is_some()), "the end was taken");
    assert!(ends.iter().any(|r| r.note.contains("rank") && r.note.contains("priced nearness")), "the rank is gathered beside the priced nearness");
    assert_eq!(step.as_deref(), Some("h3g4"));
}
