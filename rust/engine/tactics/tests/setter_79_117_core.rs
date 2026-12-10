//! PLAN 79.117 STAGE 1, THE DOOR `setter`, THE PIECE ONLY (SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115): the rule of committing on small made sequences (each clause true and false), a segment read on an imagined position is never `Proven`, and `proposers_as_before` gives each proposal as a sequence of one segment.
//! Run: `timeout 900 cargo test --offline --release -p cs_tactics --test setter_79_117_core`.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::{all_cards, Assembly, DOORS};
use cs_tactics::subgoal::aim::AimKind;
use cs_tactics::subgoal::race::FreeDistance;
use cs_tactics::subgoal::setter::{shape_works, works, works_why, GoalSetter, Segment, SegmentState, Sequence, Shown, TheirSoonest};
use cs_tactics::subgoal::setters::proposers_as_before::ProposersAsBefore;
use cs_tactics::subgoal::shell::{At, KindStanding, Making, Near, Proposal, Proposer, TooFar};
use cs_tactics::subgoal::Goal;
use cs_rep::lemma::Lit;
use driver::{judge, world, GAME};

fn seg(state: SegmentState, supposes: &[u16], first: Option<(u16, u16)>, own: u32) -> Segment {
    Segment { words: "a segment".into(), goal: None, supposes: supposes.to_vec(), state, first, own_moves: own, seconds: 0.0 }
}

fn seq(segments: Vec<Segment>, shown: Shown) -> Sequence { Sequence { by: "stand_in", top: None, top_words: "the top".into(), segments, shown, ways_tried: 0, moves_read: 0, way: vec![], end_at: None } }

/// A sequence that works: the first segment proven with a step, a later one planned, the whole shown by a frame.
fn good() -> Sequence { seq(vec![seg(SegmentState::Proven, &[], Some((1, 2)), 1), seg(SegmentState::Planned, &[2], Some((3, 4)), 2)], Shown::ByFrame { frame: "a_frame", hand_made: true }) }

fn nobody() -> TheirSoonest { TheirSoonest::default() }

#[test]
fn a_sequence_with_every_clause_true_works() {
    assert!(works(&good(), &nobody()));
    assert!(works_why(&good(), &nobody()).is_ok());
    // shown by a frame or by a proof is as good
    let mut s = good();
    s.shown = Shown::Proven;
    assert!(works(&s, &nobody()));
    s.shown = Shown::ByFrame { frame: "a_frame", hand_made: true };
    assert!(works(&s, &nobody()));
    // their goals far away (not found within the limit, or found later than the WHOLE sequence less the first step: 79.118 (B), 3 own moves less 1 is 2)
    assert!(works(&good(), &TheirSoonest { open: vec![FreeDistance::NotFound(3)], uncounted: 0, no_gain: 0 }));
    assert!(works(&good(), &TheirSoonest { open: vec![FreeDistance::Found(3)], uncounted: 0, no_gain: 0 }));
}

#[test]
fn the_first_segment_must_be_proven_and_have_a_step() {
    for state in [SegmentState::Planned, SegmentState::Done, SegmentState::Broken("x".into()), SegmentState::Unread("x".into())] {
        let mut s = good();
        s.segments[0].state = state.clone();
        assert!(!works(&s, &nobody()), "a first segment {state:?} does not work");
        assert!(shape_works(&s).unwrap_err().contains("first segment"));
    }
    let mut s = good();
    s.segments[0].first = None;
    assert!(!works(&s, &nobody()));
    assert!(!works(&seq(vec![], Shown::Planned), &nobody()), "no segment, no sequence");
}

#[test]
fn every_later_segment_must_be_planned_or_better() {
    for ok in [SegmentState::Done, SegmentState::Proven, SegmentState::Planned] {
        let mut s = good();
        s.segments[1].state = ok;
        assert!(works(&s, &nobody()));
    }
    for bad in [SegmentState::Broken("x".into()), SegmentState::Unread("x".into())] {
        let mut s = good();
        s.segments[1].state = bad.clone();
        assert!(!works(&s, &nobody()), "a later segment {bad:?} does not work");
        assert!(shape_works(&s).unwrap_err().contains("segment 2"));
    }
}

#[test]
fn the_whole_must_be_shown_and_a_whole_only_planned_does_not_work() {
    let mut s = good();
    s.shown = Shown::NotShown;
    assert!(!works(&s, &nobody()));
    assert!(works_why(&s, &nobody()).unwrap_err().contains("not shown"));
    s.shown = Shown::Planned;
    assert!(!works(&s, &nobody()), "a whole only planned does not work (the stage 1 allowance was dropped 2026-12-10)");
    assert!(works_why(&s, &nobody()).unwrap_err().contains("only planned"));
    assert_eq!(s.shown.word(), "planned, not shown", "the word is kept for the print");
    assert!(cs_tactics::subgoal::setter::segments_serve(&s).is_ok(), "its segments serve all the same: the kind does not look for another way");
}

#[test]
fn no_goal_of_theirs_may_land_no_later_than_the_whole_sequence() {
    // PLAN 79.118 (B), changed from 79.117 where the first segment's own moves were the race: now the WHOLE sequence's own moves less the first step.
    // good(): 1 + 2 = 3 own moves, 2 after the first step; a goal of theirs that holds in nought own moves (found 0) lands first
    let theirs_now = TheirSoonest { open: vec![FreeDistance::Found(0)], uncounted: 0, no_gain: 0 };
    assert!(!works(&good(), &theirs_now));
    assert!(works_why(&good(), &theirs_now).unwrap_err().contains("lands no later"));
    // the first segment is of one own move: a goal of theirs found in ONE own move was not first by the first segment's count (79.117) and is first now (the whole needs two more)
    let one = TheirSoonest { open: vec![FreeDistance::Found(1)], uncounted: 0, no_gain: 0 };
    assert!(!works(&good(), &one), "a goal of theirs one own move away is first of a sequence with two own moves left");
    // theirs in two is first (the same distance as ours), in three is not
    assert!(!works(&good(), &TheirSoonest { open: vec![FreeDistance::Found(2)], uncounted: 0, no_gain: 0 }));
    assert!(works(&good(), &TheirSoonest { open: vec![FreeDistance::Found(3)], uncounted: 0, no_gain: 0 }));
    // a first segment of three own moves and a second of two: five in all, four after the first step
    let mut slow = good();
    slow.segments[0].own_moves = 3;
    assert_eq!(slow.own_moves_whole(), 5);
    assert!(!works(&slow, &TheirSoonest { open: vec![FreeDistance::Found(4)], uncounted: 0, no_gain: 0 }));
    assert!(works(&slow, &TheirSoonest { open: vec![FreeDistance::Found(5)], uncounted: 0, no_gain: 0 }));
    // a goal of theirs that could not be counted may be nearer than any counted: not known, so not committed
    assert!(!works(&good(), &TheirSoonest { open: vec![], uncounted: 1, no_gain: 0 }));
    assert!(works_why(&good(), &TheirSoonest { open: vec![], uncounted: 1, no_gain: 0 }).unwrap_err().contains("not known"));
}

#[test]
fn a_segment_read_on_an_imagined_position_is_never_proven() {
    // the one place that sets the state of a reading: a proven reading on a position with units supposed away is planned
    assert_eq!(Segment::read_on_imagined(&[7], SegmentState::Proven), SegmentState::Planned);
    assert_eq!(Segment::read_on_imagined(&[7, 9], SegmentState::Proven), SegmentState::Planned);
    // on the real position it stays proven; other states are not touched
    assert_eq!(Segment::read_on_imagined(&[], SegmentState::Proven), SegmentState::Proven);
    assert_eq!(Segment::read_on_imagined(&[7], SegmentState::Planned), SegmentState::Planned);
    assert_eq!(Segment::read_on_imagined(&[7], SegmentState::Unread("x".into())), SegmentState::Unread("x".into()));
    // and the rule does not take a sequence whose first segment was read on an imagined position
    let mut s = good();
    s.segments[0].supposes = vec![5];
    s.segments[0].state = Segment::read_on_imagined(&s.segments[0].supposes, SegmentState::Proven);
    assert!(!works(&s, &nobody()));
}

/// A proposer made for the test: three proposals in an order, one of them a goal already made.
struct Three;
impl<'p, G: Game + Placed, J: cs_tactics::ledger::Judge> Proposer<'p, G, J> for Three {
    fn name(&self) -> &'static str { "three" }
    fn card(&self) -> cs_tactics::subgoal::shell::KindCard { cs_tactics::subgoal::shell::KindCard::stand_in("proposer", "three") }
    fn debt(&self) -> Option<&'static str> { None }
    fn top(&self, _at: &At<G, J>, _mem: &mut WorkingMemory) -> Vec<Proposal<'p, G::State>> {
        vec![
            Proposal::target("three", Making::End, Some(0.5), true, None, Near { moves: 2, read: false }),
            Proposal::target("three", Making::TheirUnits(3), Some(0.25), true, None, Near { moves: 1, read: false }),
            Proposal::whole("three", Goal::new(0, Lit::pos("unit", &["?o", "?k", "e4"])), Near { moves: 1, read: true }, "a goal made".into()),
        ]
    }
    fn make(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, p: Proposal<'p, G::State>) -> Proposal<'p, G::State> { p }
    fn below(&self, _at: &At<G, J>, _mem: &mut WorkingMemory, _goal: &Proposal<'p, G::State>, _got: &TooFar) -> Vec<Proposal<'p, G::State>> { vec![] }
}

#[test]
fn proposers_as_before_gives_each_proposal_as_a_sequence_of_one_segment() {
    let (_, st) = world(GAME);
    let g = KernelGame::from_fen(GAME, "6k1/8/1p6/4n3/8/7b/5PP1/1R2Q1K1 w - - 0 1").unwrap();
    let s = g.initial();
    let j = judge(GAME);
    let at = At { g: &g, board: &st, judge: &j, state: &s, side: 0, left: 3 };
    let mut mem = WorkingMemory::new();
    let sets = GoalSetter::<KernelGame, _>::set(&ProposersAsBefore, &at, 0, AimKind::ToWin, &mut mem, &Three);
    assert_eq!(sets.len(), 3, "one set for each proposal, in the proposer's order");
    for set in &sets {
        assert_eq!(set.sequence.segments.len(), 1, "a sequence of one segment");
        assert!(set.proposal.is_some(), "the proposal is kept for the agenda");
        assert!(matches!(set.sequence.segments[0].state, SegmentState::Unread(_)), "nothing is read yet");
        assert!(set.sequence.segments[0].supposes.is_empty());
        assert!(set.reading.is_none());
        assert_eq!(set.sequence.shown, Shown::NotShown);
        assert!(shape_works(&set.sequence).is_err() && !works(&set.sequence, &nobody()), "such a sequence never commits: the decision is what it was");
    }
    let aims: Vec<Making> = sets.iter().map(|x| x.proposal.as_ref().unwrap().aim).collect();
    assert_eq!(aims, vec![Making::End, Making::TheirUnits(3), Making::Whole]);
    assert!(sets[2].sequence.top.is_some(), "a goal already made is the sequence's top");
    assert!(!GoalSetter::<KernelGame, cs_tactics::ledger::Worth>::proposers_follow(&ProposersAsBefore), "the agenda is the sets' proposals");
}

#[test]
fn the_door_is_the_tenth_the_kinds_are_named_and_the_card_says_hand_made() {
    assert_eq!(DOORS.len(), 10);
    assert_eq!(DOORS[9], "setter");
    assert_eq!(Assembly::main().kind_of("setter").as_deref(), Some("proposers_as_before"));
    let seqa = Assembly::named("sequence").expect("the candidate is kept");
    assert_eq!(seqa.kind_of("setter").as_deref(), Some("end_first_hand_made"));
    assert_eq!(seqa.differing_doors(&Assembly::main()), vec!["setter"], "the candidate differs from main at the one door");
    let cards: Vec<_> = all_cards().into_iter().filter(|c| c.door == "setter").collect();
    assert_eq!(cards.len(), 2);
    let hand = cards.iter().find(|c| c.name == "end_first_hand_made").unwrap();
    assert!(hand.why.to_lowercase().contains("hand-made") && hand.why.contains("not proven"));
    assert_eq!(hand.standing, KindStanding::Candidate);
    assert_eq!(cards.iter().find(|c| c.name == "proposers_as_before").unwrap().standing, KindStanding::Used);
    assert!(Assembly::main().with("setter", "end_first_hand_made").is_ok());
    assert!(Assembly::main().with("setter", "no_such").unwrap_err().contains("end_first_hand_made"));
}
