//! PLAN 79.105, THE KIND OF THE DOOR `against` THAT IS USED: `same_decision` (SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round; what stands against a step is a door", (a) to (g); ledger rows 110, 108). Its reference sibling is `end_and_exchange`.
//! WHAT IT DOES. After a step of the asker it asks THE DECISION ITSELF (`roots::decide_through_assembly`) of the other side at the position after the step: the same proposers, searcher and decider the assembly names, the same worth, judge and given, within the seconds the move has left (`Limits::read_until` of the asker's decision), gathering as the caller gathers (a record where the record is on). Nothing in the decision says "us" or "them": it takes the position and the side asking.
//!   (i) The goals of the other side standing (`StandsAgainst::held`) keep the meaning the decider's `q` has read since plan 79.89: its end of our leader, proven or not, taken from the inner decision's answer (the end it held, best first: proven, then unread, then refuted), and the exchange it wins at once (said for the print).
//!   (ii) The outcomes for the asker after the step are the LESSER, for the asker, of the state the step leaves (`Cx::left`, read by the decider as before) and of the outcomes the other side's chosen step leaves, turned to the asker's seat by `shell::turned_round`, the ONE place a win of one side is read as the loss of the other. The other side is not held to its goals: it may make a step that serves none, so what it has is never less than the state the step leaves as the worth reads it (the standing value of a quiescence search).
//!   (iii) THE DEPTH: `Limits::against_depth`. The inner decision is given one less; at 0 `Assembly::build` makes the reference kind, so the question does not call itself without end.
//!   (iv) THE BOUND: `to_beat`, the score for the other side at which the step asked about is already below the asker's next best; it is handed to the inner decision in `Limits::to_beat`, which stops (`Stop::Beaten`) when a step of its own is proven to reach it (alpha-beta's cut, one level).
//!   (v) THE WORKING MEMORY: the decision sets the side the memory is kept for (`WorkingMemory::set_us`); this kind saves it and RESTORES it after the inner decision. The inner decision reads the other side's position under its own seat: entries it keeps are about the position after the step and are labelled by its owner for that seat; after the restore, the outer decision labels and reads as before. See the BUILT note of plan 79.105 for why this is safe.
//! LITERATURE. Negamax; quiescence search and its standing value; alpha-beta's cut; for several sides max-n (Luckhardt and Irani 1986), paranoid search (Sturtevant and Korf 2000), best-reply search (Schadd and Winands 2011): the standard method is NEGAMAX WITH A BOUND ONE LEVEL DEEP; this kind deviates only in that its leaf is the reference kind and its value is the layer's own outcomes of the game.
//! INTERFACE. `SameDecision { assembly }` implements `shell::Against`; `assembly` is the one the asker's decision was made with (the inner decision is made by it). Made by `assembly::Assembly::build`. Called by `roots::ByOutcomes` only.
use crate::assembly::Assembly;
use crate::drive::picture_asks;
use crate::ledger::Judge;
use crate::limits::Limits;
use crate::roots::{decide_through_assembly, end_maker, Cx, Held};
use crate::subgoal::record::DecisionTrace;
use crate::subgoal::replies::exchange_loss;
use crate::subgoal::shell::{turned_round, Against, Gathering, KindCard, KindStanding, Outcomes, Rows, StandsAgainst, Stop};
use crate::subgoal::{Outlook, Stretching};
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::working::WorkingMemory;

/// The card of the kind used (door `against`): USED.
pub const SAME_DECISION_CARD: KindCard = KindCard { door: "against", name: "same_decision", why: "asks the decision itself of the other side at the position after a step and reads its best step's outcomes from the asker's seat, the lesser of that and the state the step leaves", standing: KindStanding::Used, reason: "", evidence: "" };

/// THE KIND USED (see the head).
pub struct SameDecision { pub assembly: Assembly }

/// How a goal of the other side stands, for the choice of the one the decider reads: proven before unread before refuted, then the fewer own moves.
fn rank(h: &Held) -> (u8, std::cmp::Reverse<u32>) { (match h.outlook { Outlook::Proven => 2, Outlook::Unread => 1, Outlook::Refuted => 0 }, std::cmp::Reverse(h.own_moves)) }

impl<G: Game + Placed, J: Judge> Against<G, J> for SameDecision {
    fn name(&self) -> &'static str { "same_decision" }
    fn card(&self) -> KindCard { SAME_DECISION_CARD }
    fn against(&self, cx: &Cx<G, J>, after: &G::State, step: (Place, Place), to_beat: Option<f64>, mem: &mut WorkingMemory) -> StandsAgainst {
        let _m = cs_base::meter::span(&crate::meter_points::THEIRS_AFTER);
        let _t = cs_base::meter::told(&crate::meter_points::THEIRS_AFTER, || "after a step of ours: the other side decides".into());
        let (g, board, asker, given, p, judge) = (cx.g, cx.board, cx.asker, cx.given, cx.p, cx.judge);
        let foe = g.other(asker);
        let mut out = StandsAgainst::of_held("same_decision", vec![]);
        out.bound = to_beat;
        if g.outcome(after).is_some() { return out; }
        // THE CLOCK (added by the main agent at the merge, SYSTEM_SPEC 11 the same block, (f)): where the seconds of the asker's move are used up nothing is left for a decision of the other side; the reference kind answers, as before this plan, and the answer says which kind read it. Without this the question read 15 s of a move of 8 s (the 79.105 BUILT note).
        if let Some(t) = cx.limits.read_until {
            if std::time::Instant::now() >= t {
                let mut r = <super::end_and_exchange::EndAndExchange as Against<G, J>>::against(&super::end_and_exchange::EndAndExchange, cx, after, step, to_beat, mem);
                r.kind = "end_and_exchange (the seconds of the move were used)";
                return r;
            }
        }
        if exchange_loss(g, judge, after, asker) > 0 { out.held.push(cx.held(foe, false, "their gain of a unit of ours by the exchange".into(), false, Outlook::Proven, 1, Some(step), false, None)); }
        // the other side's stretch for ITS end of our leader, as the reference kind makes it
        let leader = given.leader;
        let pictures = |m: &mut WorkingMemory, x: &G::State| picture_asks(m, g, board, judge, foe, leader, x).1;
        let end_at = end_maker(g, board, foe, leader, p, judge);
        let st = Stretching { key: "theirs".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        // the seconds the move has left (the asker's own clock, given down); one level less of depth; the bound to beat
        let left_s = match cx.limits.read_until { Some(t) => t.saturating_duration_since(std::time::Instant::now()).as_secs_f64(), None => cx.limits.move_seconds };
        let limits = Limits { move_seconds: left_s, against_depth: cx.limits.against_depth.saturating_sub(1), to_beat, against_all: false, ..cx.limits };
        let was = mem.us();
        let mut rows = Rows::default();
        let gather = Gathering::inner(cx.limits.record, &mut rows);
        let an = decide_through_assembly(&self.assembly, g, board, after, foe, given, p, judge, cx.worth, limits, mem, if cx.asked { Some(&st) } else { None }, gather, &|d| d);
        if let Some(w) = was { mem.set_us(w); }
        let d = &an.decision;
        // (i) the other side's end of our leader as the inner decision held it
        if let Some(h) = d.ours.iter().filter(|h| h.end).max_by_key(|h| rank(h)) {
            let e = cx.held(foe, false, "their end of our leader, read from their side".into(), true, h.outlook, h.own_moves, Some(step), false, None);
            out.held.push(if h.outlook == Outlook::Unread { e.read_to(h.read_to.unwrap_or(cx.limits.win_first)) } else { e });
        }
        // (ii) the outcomes the other side's chosen step leaves, for it and turned to the asker
        if let Some(a) = &d.answer {
            out.their_step = Some(a.name.clone());
            out.theirs = a.row.outcomes;
            out.reached = a.row.outcomes.map(|o: Outcomes| turned_round(o));
        }
        out.stopped_by_bound = d.stop == Stop::Beaten;
        out.trace = d.trace.clone().map(|t: DecisionTrace| Box::new(t));
        out
    }
}
