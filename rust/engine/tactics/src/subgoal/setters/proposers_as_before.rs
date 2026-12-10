//! PLAN 79.117, THE KIND `proposers_as_before` OF THE DOOR `setter` (USED; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115). INTERFACE: see `setter.rs`. It asks the door `proposer` for the proposals of the position (`Proposer::top`, inside the same meter point and the same words the loop used before the door existed) and gives each as a `Set`: a sequence of ONE segment whose state is `Unread` (nothing is read yet: the loop's searcher reads it when its turn comes), the proposal in the set. `proposers_follow` is false: the agenda is the sets' proposals, in the order the proposers gave. No sequence of it ever works (its first segment is not `Proven`), so the loop plays no step of its own and the decision is what it was.
use crate::ledger::Judge;
use crate::subgoal::aim::AimKind;
use crate::subgoal::setter::{GoalSetter, Segment, SegmentState, Sequence, Set, Shown, PROPOSERS_AS_BEFORE_CARD};
use crate::subgoal::shell::{At, KindCard, Proposal, Proposer};
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;

/// THE KIND (see the head).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProposersAsBefore;

fn words<S>(p: &Proposal<'_, S>) -> String { format!("{} {:?} of {}", p.by, p.aim, if p.ours { "ours" } else { "theirs" }) }

impl<'p, G: Game + Placed, J: Judge> GoalSetter<'p, G, J> for ProposersAsBefore {
    fn name(&self) -> &'static str { "proposers_as_before" }
    fn card(&self) -> KindCard { PROPOSERS_AS_BEFORE_CARD }
    fn set(&self, at: &At<G, J>, _side: Role, aim: AimKind, mem: &mut WorkingMemory, proposers: &dyn Proposer<'p, G, J>) -> Vec<Set<'p, G::State>> {
        match aim { AimKind::ToWin => {} }
        let _m = cs_base::meter::span(&crate::meter_points::PROPOSER_TOP);
        let _t = cs_base::meter::told(&crate::meter_points::PROPOSER_TOP, || "which goals are there".into());
        proposers.top(at, mem).into_iter().map(|p| {
            let w = words(&p);
            let segment = Segment { words: w.clone(), goal: p.goal.clone(), supposes: vec![], state: SegmentState::Unread("not read: the proposer's goal waits in the agenda".into()), first: None, own_moves: p.near.moves, seconds: 0.0 };
            Set { sequence: Sequence { by: "proposers_as_before", top: p.goal.clone(), top_words: w, segments: vec![segment], shown: Shown::NotShown, ways_tried: 0, moves_read: 0, way: vec![], end_at: None }, proposal: Some(p), reading: None }
        }).collect()
    }
    fn proposers_follow(&self) -> bool { false }
}
