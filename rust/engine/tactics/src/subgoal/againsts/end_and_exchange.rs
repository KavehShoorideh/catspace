//! PLAN 79.105, THE REFERENCE KIND OF THE DOOR `against`: `end_and_exchange` (SYSTEM_SPEC 11 block "The other side is read by the same decision, the asker turned round; what stands against a step is a door", (c); ledger rows 110, 108). It is `roots::theirs_after` of plans 79.89 to 79.104, MOVED here behind the door and not rewritten.
//! WHAT IT DOES. After a step of ours it asks the other side two fixed things: its end of our leader (the stretch for the end asked from its side at the position after the step) and, said for the print, the exchange it wins at once. It gives the goals of the other side standing (`Held`), and no outcomes of its own: the decider reads the state the step leaves (`Cx::left`, the exchange on its landing played out) as before.
//! WHY IT IS NOT THE ONE USED. It asks two fixed things and no improvement of the doors reaches it: it never asks what gain the other side can FORCE in two or three of its own moves (record 8jpRQ: the step is refuted by such a line and was scored only for one unit left unguarded). The kind used, `same_decision`, asks the decision itself of the other side. THIS IS NOT "OFF": it is the reference, and the question at the depth's end (`Limits::against_depth` 0) is asked by it, so that the question does not call itself without end.
//! INTERFACE. `EndAndExchange` implements `shell::Against` (the contract is in `shell.rs`); `theirs_after` is the function it was, kept as the body. Called by `shell::Against::against` of the decider (`roots::ByOutcomes`) only.
use crate::roots::{end_maker, keep_held, read_end, read_roots, unproven, win_roots, Cx, Held};
use crate::ledger::Judge;
use crate::subgoal::replies::exchange_loss;
use crate::subgoal::shell::{Against, KindCard, KindStanding, StandsAgainst};
use crate::subgoal::{Outlook, Stretching, Verdict};
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::working::WorkingMemory;

/// The card of the reference kind (door `against`): REFERENCE, with the reason it is not the one used.
pub const END_AND_EXCHANGE_CARD: KindCard = KindCard { door: "against", name: "end_and_exchange", why: "after a step, asks the other side for its end of our leader and for the exchange it wins at once", standing: KindStanding::Reference, reason: "asks two fixed things and no improvement of the doors reaches it: a gain the other side can force in two or three of its own moves is never asked (record 8jpRQ); the question at the depth's end is still asked by it", evidence: "" };

/// THE REFERENCE KIND (see the head).
pub struct EndAndExchange;

impl<G: Game + Placed, J: Judge> Against<G, J> for EndAndExchange {
    fn name(&self) -> &'static str { "end_and_exchange" }
    fn card(&self) -> KindCard { END_AND_EXCHANGE_CARD }
    fn against(&self, cx: &Cx<G, J>, after: &G::State, step: (Place, Place), to_beat: Option<f64>, mem: &mut WorkingMemory) -> StandsAgainst {
        let _ = to_beat; // this kind reads nothing that a bound could stop
        StandsAgainst::of_held("end_and_exchange", theirs_after(cx, after, step, mem))
    }
}

/// THE GOALS OF THE OTHER SIDE STANDING AFTER OUR STEP, read at that position (SYSTEM_SPEC 11 "The answer comes out of the key", (e)): its end of our leader (the stretch for the end asked FROM ITS SIDE at `after`: proven where forced within `win_depth` of its own moves against every reply of ours, refuted where the reading found none) and, said for the print, its gain of a unit of ours by the exchange (the exchange it wins at once, `replies::exchange_loss`; the choice reads it in the state the step leaves, `Cx::left`, not here). Each is kept in the memory's part for the other side (`entries::keep_held`). The functions it uses are the ones the roots use. `cx.asked`: whether stretches are asked at all (else its end is read by the tree only, unread beyond one own move).
pub fn theirs_after<G: Game + Placed, J: Judge>(cx: &Cx<G, J>, after: &G::State, step: (Place, Place), mem: &mut WorkingMemory) -> Vec<Held> {
    let _m = cs_base::meter::span(&crate::meter_points::THEIRS_AFTER);
    let _t = cs_base::meter::told(&crate::meter_points::THEIRS_AFTER, || "after a step: the other side's end and exchange read".into());
    let (g, board, asker, given, p, judge, limits) = (cx.g, cx.board, cx.asker, cx.given, cx.p, cx.judge, cx.limits);
    let foe = g.other(asker);
    let mut out: Vec<Held> = vec![];
    if g.outcome(after).is_some() { return out; }
    let loss = exchange_loss(g, judge, after, asker);
    if loss > 0 { out.push(cx.held(foe, false, "their gain of a unit of ours by the exchange".into(), false, Outlook::Proven, 1, Some(step), false, None)); }
    if cx.asked {
        let leader = given.leader;
        let pictures = |m: &mut WorkingMemory, x: &G::State| crate::drive::picture_asks(m, g, board, judge, foe, leader, x).1;
        let end_at = end_maker(g, board, foe, leader, p, judge);
        let st = Stretching { key: "theirs".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        let (rs, first) = read_end(g, board, after, foe, given, p, judge, limits, mem, Some(&st));
        if rs.iter().any(|r| r.ticked.is_none()) {
            let (outlook, own, ids) = match &first { Some(read) if read.won.is_some() => (Outlook::Proven, match read.shown.first().map(|s| &s.verdict) { Some(Verdict::Drop { own_moves, .. }) => *own_moves, _ => 1 }, read.root_ids.clone()), Some(read) => { let (o, c) = unproven(read, limits.win_first); (o, c, read.root_ids.clone()) } None => (Outlook::Refuted /* NATURAL: no end of theirs is imagined to read */, 1, vec![]) };
            let h = cx.held(foe, false, "their end of our leader, read from their side".into(), true, outlook, own, Some(step), false, None);
            let h = if outlook == Outlook::Unread { h.read_to(limits.win_first) } else { h };
            keep_held(mem, &h, &ids);
            out.push(h);
        }
    } else {
        let rs = win_roots(&mut *mem, g, board, after, foe, given, p, judge);
        if rs.iter().any(|r| r.ticked.is_none()) {
            let an = read_roots(g, board, after, foe, rs, judge, limits, mem, None);
            let c = an.read.shown.iter().filter_map(|s| s.verdict.cost()).filter(|c| *c > 0).min();
            if let Some(c) = c {
                // no stretch was asked: the only reply read is none at all, so the moves allowed are their next own move: an end of theirs in one own move is proven (they play it), a longer one is beyond the moves read and UNREAD (PLAN 79.94: never refuted by a limit)
                let h = cx.held(foe, false, "their end of our leader, the tree only".into(), true, if c == 1 { Outlook::Proven } else { Outlook::Unread }, c, Some(step), false, None);
                let h = if c == 1 { h } else { h.read_to(1) };
                keep_held(mem, &h, &an.read.root_ids);
                out.push(h);
            }
        }
    }
    out
}

