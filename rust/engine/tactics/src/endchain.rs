//! PLAN 79.68 PART F, LAYER 4: A CHAIN OF IMAGINED GOALS (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", item (d) and "the smallest set"; the block of 2026-12-03 "NOT ANSWERED": how an arrangement is set up again after the leader steps;
//! ledger rows 68, 67, 66, 65; piece: tactical reasoner). Game-free: it names no game, kind or place; the target, the limits and the other side's way of answering are the caller's. TO BE TRIED: it may fail, and where it fails is a result.
//!
//! THE LOOP. At each move of the asker: imagine (`endpicture::imagine_end`); take the nearest end (the list is in the order of price; an end that cannot stand where the leader is, is listed at the places it can be driven to); ask its need of the sound reading
//! (`carried::ask_need_carried`); play the move the answer says BY FORCE, else the first move of the nearest way that the reading does not refute (see `refuted`), else say STUCK and stop. The other side answers by the caller's closure (the plain search of the wake at a small fixed
//! budget, given by the driver of cs_decision). Nothing in it knows the ending that is tried: no table, no outside engine, no rule written for one set of units. A failure is printed with its pictures and is not patched here.
//!
//! INTERFACE (written before the body).
//!   `ChainParams { limits, ask_nodes, ask_depth, max_moves, target, xray }`   `limits`: `endpicture::Limits` (the asker's own moves an end may cost and the budget of arrival's positions a call); `ask_nodes`, `ask_depth`: the sound reading's budget and depth for one need;
//!                                   `max_moves`: the asker's moves at most (the game's own limit ends it sooner: the rules declare a draw); `target`: the unit imagined; `xray`: as in `EndAsk`.
//!   `run_chain(game, board, start, asker, params, judge, reply) -> Chain`   `reply(game, state) -> Option<move>`: the other side's move. Returns the steps and why it stopped.
//!   `Chain { steps, stop, last }`; `Step { state, ends, left, chosen, answer, tried, how, played, reply, nodes }`; `Stop { Ended (the rules declare the game over and the asker has won), OtherEnd (over, not won by the asker), Stuck, Limit (max_moves), NoReply }`.
//!   `refuted(game, state_after_the_move, asker, judge) -> Option<String>`   the reply that refutes a move within one reply: one that takes a unit of the asker (the judge's worth above nought) or ends the game without a win for the asker. A reading of one reply deep only: the
//!                                   named limit of "not refuted within its nodes".
//!   Called by: tactics' print drivers (cs_decision's examples/endpicture_chain_print.rs). Nothing in the wake calls it.
//!
//! PLAN 79.69 PART D (SYSTEM_SPEC 11 block "Three additions to the imagination layer"; ledger rows 69, 68, 39): THE CHAIN WITH A MIDDLE GOAL. `run_chain_with` takes the ladder (`ladder::Ladder`, the pictures stepped backward from the end for the asker's set of units): where no end is within reach (no end listed, or none of the
//! listed ends has a move that is not refuted), the nearest ladder picture that can stand where the target is or one step from it is the imagined GOAL (`endgoal::imagine_goals`, a need like an end), asked of the CUT reading (`cutread::ask_cut`, part B) with the sound reading (`needask::ask_need`) as the check where the cut one says by force. The ends are carried across the moves
//! (`endpicture::Carry`, part A) and so is the goal (the picture of the goal played is tried first at the next move). The chain says STUCK as before when nothing is within reach. `run_chain` is `run_chain_with` with no ladder: as it was.
//!   `ChainExtras { ladder, cut_nodes }`   the ladder (None: no middle goal) and the budget of positions of the cut reading for the goals of one move.
//!   `run_chain_with(game, board, start, asker, params, extras, judge, reply) -> Chain`   `Step` now also says the carry's counts, the goals listed (level, picture, price), the goal asked, the cut reading's word and counts and the sound reading's word on it, and whether the goal was the carried one.
use crate::carried::ask_need_carried;
use crate::cutread::{ask_cut, CutAsk, CutCounts, CutVerdict};
use crate::endgoal::{imagine_goals, Goal, GoalAsk};
use crate::endpicture::{imagine_end_carried, Ask, Carry, CarryStats, EndAsk, ImaginedEnd, Left, Limits, Target};
use crate::ladder::{Ladder, Pic};
use crate::ledger::Judge;
use crate::needask::{ask_need, NeedAsk, Verdict};
use cs_game::graph::Static;
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::history::Seen;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct ChainParams { pub limits: Limits, pub ask_nodes: u64, pub ask_depth: i32, pub max_moves: usize, pub target: Target, pub xray: bool }

/// How the move of a step was chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum How { ByForce, NearestWay { end: usize, skipped: usize }, GoalByForce { level: usize }, GoalWay { level: usize, skipped: usize }, Stuck }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop { Ended, OtherEnd, Stuck, Limit, NoReply }

/// One move of the asker.
#[derive(Debug, Clone)]
pub struct Step<S: Clone> {
    pub state: S,
    pub ends: Vec<ImaginedEnd>,
    pub left: Vec<Left>,
    /// the end asked (an index into `ends`), None when none was listed
    pub chosen: Option<usize>,
    /// the answer to its need: the word and the cause
    pub answer: Option<(String, String)>,
    /// first moves tried and the reply that refutes each (None: not refuted)
    pub tried: Vec<(String, Option<String>)>,
    pub how: How,
    pub played: Option<String>,
    pub reply: Option<String>,
    /// arrival's and the reading's positions spent
    pub nodes: u64,
    /// PLAN 79.69: what carrying the ends did at this move, the goals listed (nearest level, with the picture), the goal chosen, whether it was the carried one, the cut reading's word and counts on it and the sound reading's word where the cut one said by force
    pub carry: CarryStats,
    pub goals: Vec<Goal>,
    pub goal_chosen: Option<usize>,
    pub goal_carried: bool,
    pub cut: Option<(String, CutCounts)>,
    pub sound_on_cut: Option<String>,
}

/// What the chain is given besides its params (plan 79.69 part D).
#[derive(Clone, Copy)]
pub struct ChainExtras<'a> { pub ladder: Option<&'a Ladder>, pub cut_nodes: u64 }

#[derive(Debug, Clone)]
pub struct Chain<S: Clone> { pub steps: Vec<Step<S>>, pub stop: Stop, pub last: S }

/// The reply that refutes a move within one reply (see the header).
pub fn refuted<G: Game + Placed, J: Judge>(g: &G, after: &G::State, asker: Role, judge: &J) -> Option<String> {
    let kinds = g.kind_names();
    if let Some(v) = g.outcome(after) { return if crate::won(&v, asker) { None } else { Some("the game ends without a win".into()) }; }
    for r in g.moves(after) {
        let q = g.apply(after, &r);
        if let Some(v) = g.outcome(&q) { if !crate::won(&v, asker) { return Some(format!("{} ends the game without a win", g.move_name(after, &r))); } continue; }
        if let (_, Some(took)) = g.move_info(after, &r) { if judge.worth(&kinds[took as usize]) > 0 { return Some(format!("{} takes a unit", g.move_name(after, &r))); } }
    }
    None
}

/// THE CHAIN (see the header): with no ladder.
pub fn run_chain<G: Game + Placed, J: Judge>(g: &G, st: &Static, start: &G::State, asker: Role, p: &ChainParams, judge: &J, reply: &mut dyn FnMut(&G, &G::State) -> Option<G::Move>) -> Chain<G::State> {
    run_chain_with(g, st, start, asker, p, &ChainExtras { ladder: None, cut_nodes: 0 }, judge, reply)
}

/// THE CHAIN WITH A MIDDLE GOAL (see the header).
#[allow(clippy::too_many_arguments)]
pub fn run_chain_with<G: Game + Placed, J: Judge>(g: &G, st: &Static, start: &G::State, asker: Role, p: &ChainParams, x: &ChainExtras, judge: &J, reply: &mut dyn FnMut(&G, &G::State) -> Option<G::Move>) -> Chain<G::State> {
    let mut s = start.clone();
    let mut steps: Vec<Step<G::State>> = vec![];
    let mut carry = Carry::new();
    let mut last_goal: Option<Pic> = None;
    let places = g.place_names();
    for _ in 0..p.max_moves {
        if g.outcome(&s).is_some() { return Chain { steps, stop: Stop::OtherEnd, last: s }; }
        let ask = EndAsk { game: g, board: st, state: &s, asker, target: p.target, limits: p.limits, judge, prior: None, xray: p.xray };
        let (list, cstats) = imagine_end_carried(&ask, &mut carry);
        let mut step = Step { state: s.clone(), ends: list.ends.clone(), left: list.left.clone(), chosen: None, answer: None, tried: vec![], how: How::Stuck, played: None, reply: None, nodes: list.nodes,
                              carry: cstats, goals: vec![], goal_chosen: None, goal_carried: false, cut: None, sound_on_cut: None };
        let mut played: Option<G::Move> = None;
        for (i, e) in list.ends.iter().enumerate() {
            if i > 0 && played.is_some() { break; }
            let c = ask_need_carried(&NeedAsk { game: g, board: st, state: &s, need: &e.need, side: asker, k: p.limits.k, nodes: p.ask_nodes, depth: p.ask_depth, judge, history: Arc::new(Seen::new()), ordered: true }, None);
            step.nodes += c.answer.nodes;
            if step.chosen.is_none() { step.chosen = Some(i); step.answer = Some((c.answer.verdict.word().to_string(), c.answer.cause.clone())); }
            if let Verdict::ByForce { line, .. } = &c.answer.verdict {
                if let Some(m) = line.first().and_then(|n| g.find_move(&s, n)) { step.how = How::ByForce; step.chosen = Some(i); step.answer = Some((c.answer.verdict.word().to_string(), c.answer.cause.clone())); played = Some(m); break; }
            }
            // else the first move of the nearest way that is not refuted
            let mut skipped = 0usize;
            for n in e.first_moves() {
                let Some(m) = g.find_move(&s, &n) else { continue };
                let after = g.apply(&s, &m);
                let r = refuted(g, &after, asker, judge);
                step.tried.push((n.clone(), r.clone()));
                if r.is_none() { step.how = How::NearestWay { end: i, skipped }; played = Some(m); break; }
                skipped += 1;
            }
        }
        // where no end gave a move: the nearest ladder picture that can stand where the target is, as a goal
        if played.is_none() {
            if let Some(ladder) = x.ladder {
                let gl = imagine_goals(&GoalAsk { game: g, board: st, state: &s, asker, target: p.target, limits: p.limits, judge, ladder, xray: p.xray, prefer: last_goal });
                step.nodes += gl.nodes;
                step.goal_carried = gl.carried;
                step.goals = gl.goals.clone();
                let mut budget = x.cut_nodes;
                'goals: for (i, goal) in gl.goals.iter().enumerate() {
                    let e = &goal.end;
                    if budget == 0 { break; }
                    let np = e.need_places(&places);
                    let cr = ask_cut(&CutAsk { game: g, board: st, state: &s, need: &e.need, side: asker, k: p.limits.k, depth: p.ask_depth, nodes: budget, judge, places: &np });
                    budget = budget.saturating_sub(cr.nodes);
                    step.nodes += cr.nodes;
                    let word = match &cr.verdict { CutVerdict::ByForce { .. } => "by_force", CutVerdict::NotReached { .. } => "not_reached", CutVerdict::Gap => "gap" };
                    if step.goal_chosen.is_none() { step.goal_chosen = Some(i); step.cut = Some((word.to_string(), cr.counts)); }
                    if let CutVerdict::ByForce { line, .. } = &cr.verdict {
                        // the sound reading is the check where the cut one says by force
                        let a = ask_need(&NeedAsk { game: g, board: st, state: &s, need: &e.need, side: asker, k: p.limits.k, nodes: p.ask_nodes, depth: p.ask_depth, judge, history: Arc::new(Seen::new()), ordered: true });
                        step.nodes += a.nodes;
                        step.sound_on_cut = Some(a.verdict.word().to_string());
                        step.goal_chosen = Some(i);
                        step.cut = Some((word.to_string(), cr.counts));
                        if let Verdict::ByForce { line: sound_line, .. } = &a.verdict {
                            if let Some(m) = sound_line.first().and_then(|n| g.find_move(&s, n)) { step.how = How::GoalByForce { level: goal.level }; played = Some(m); last_goal = Some(goal.pic); break 'goals; }
                        }
                        let _ = line;
                    }
                    let mut skipped = 0usize;
                    for n in e.first_moves() {
                        let Some(m) = g.find_move(&s, &n) else { continue };
                        let after = g.apply(&s, &m);
                        let r = refuted(g, &after, asker, judge);
                        step.tried.push((n.clone(), r.clone()));
                        if r.is_none() { step.how = How::GoalWay { level: goal.level, skipped }; step.goal_chosen = Some(i); played = Some(m); last_goal = Some(goal.pic); break 'goals; }
                        skipped += 1;
                    }
                }
            }
        }
        let Some(m) = played else { return Chain { steps: { steps.push(step); steps }, stop: Stop::Stuck, last: s } };
        step.played = Some(g.move_name(&s, &m));
        s = g.apply(&s, &m);
        if let Some(v) = g.outcome(&s) {
            let won = crate::won(&v, asker);
            steps.push(step);
            return Chain { steps, stop: if won { Stop::Ended } else { Stop::OtherEnd }, last: s };
        }
        let Some(r) = reply(g, &s) else { steps.push(step); return Chain { steps, stop: Stop::NoReply, last: s } };
        step.reply = Some(g.move_name(&s, &r));
        s = g.apply(&s, &r);
        steps.push(step);
    }
    Chain { steps, stop: Stop::Limit, last: s }
}
