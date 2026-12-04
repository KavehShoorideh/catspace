//! PLAN 79.71 PART B, LAYER 4: THE LACKS OF ONE END PLANNED TOGETHER (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The defects of every subgoal wait in one heap", "The heap's key is weighted by the stake"; ledger rows 70 to 72; piece: tactical reasoner). Game-free.
//!
//! THE WORK. An end is a set of lacks (rows that must hold) and kept rows (rows that must go on holding). The 79.70 tree gave each lack its own plan and added the costs; one unit was given two lacks from two different stops. Here the lacks are planned TOGETHER: a JOINT PLAN is an assignment
//! of units to stops (a unit to at most one stop; a unit that closes several lacks from one stop counts once) such that, on the board with every assigned unit on its stop, the end's formula holds (every lack, every kept row, read from layer 1's rows through `FactIndex`), and an ORDER of the steps in which every
//! step can be made on the board the steps before it leave. Where no order can be made, the step that cannot be made has a defect read by the game (`subgoal::defects`) and the row that removes it is the goal of the tree (`subgoal::expand`) on the board where the step is to be made; its plan is put before the step
//! (a removal, tagged with what it removes). The assignments are made best first from one heap whose key is the stake over the own moves of the whole assignment (the `Key` of the tree); a lower bound only ever grows, so the first complete assignments out are the cheapest. The candidates of a lack are its one-move means
//! (`subgoal::means_lazy`); the two-step means are made only when no assignment of one-move means gives a plan (lazily, as in the tree).
//!
//! INTERFACE (written before the body).
//!   `joint_plans(game, board, state, side, lacks, kept, extra, judge, k, want, nodes) -> JointOut`   `lacks`: the goals (a bear row each; the kept rows ride on them); `kept`: rows that must go on holding; `extra`: further rows of the end (the leader stands where the end puts it); `k`: own moves allowed; `want`: how many plans at most;
//!                                                          `nodes`: the heap's pops allowed. Returns `plans` (ordered by own moves), `rejected` (an assignment and why it is no plan), counts. Every plan's steps are playable one after the other (the other side passing) by construction.
//!   `Joint { moves, steps, cost, serves }`            the units moved (kind, from, stop, via), the steps in order each with the name the game gives it, the lacks it serves, the defects the game reads for it on the board it is made on, and what it removes; the own moves in all.
//!   Not built (said where printed): a lack read by a unit that STAYS with another unit of ours leaving its line (the `Stay` means): it is not a candidate; a removal found for a blocked step is the cheapest the tree finds, the removals of two blocked steps are not planned together.
//!   Called by: plantree.rs, the print driver (`analyse`), tests/joint_79_71.rs. Nothing in the wake calls it.
use crate::ledger::Judge;
use crate::progress::{end_formula, formula_true, index_of, lits_of, row_true};
use crate::subgoal::{defects, expand, means_lazy, play_plan, start_of, DefectKind, FewestOwnMoves, Goal, How, Key, Limits, Stake, Verdict};
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::fact::UNIT;
use cs_rep::lemma::{Arg, Lit};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

/// A unit moved: its kind, where it stands, where it must stop and the place it stops on first when the stop is two steps away.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnitMove { pub kind: Kind, pub from: Place, pub stop: Place, pub via: Option<Place> }

impl UnitMove {
    pub fn stays(&self) -> bool { self.from == self.stop }
    fn steps(&self) -> Vec<(Place, Place)> { match self.via { Some(v) => vec![(self.from, v), (v, self.stop)], None if self.stays() => vec![], None => vec![(self.from, self.stop)] } }
}

/// One step of a joint plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepInfo {
    pub kind: Kind,
    pub from: Place,
    pub to: Place,
    /// the move's name as the game gives it
    pub name: String,
    /// the lacks (indices into the lacks given) this step's unit closes
    pub serves: Vec<usize>,
    /// the defects the game reads for this step on the board it is made on (what stood against it before its removals were made), with the places
    pub met: Vec<(DefectKind, Vec<Place>)>,
    /// a removal: the step it makes room for (index in the order) and the defect it removes
    pub removes: Option<(usize, DefectKind, Vec<Place>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Joint { pub moves: Vec<UnitMove>, pub steps: Vec<StepInfo>, pub cost: u32, /** per lack: the index into `moves` of the unit that closes it, None where it holds already with no move */ pub serves: Vec<Option<usize>> }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection { pub moves: Vec<UnitMove>, pub why: String }

#[derive(Debug, Clone, Default)]
pub struct JointOut { pub plans: Vec<Joint>, pub rejected: Vec<Rejection>, /** complete assignments read */ pub assignments: usize, /** lacks that hold already */ pub held: Vec<usize>, /** the two-step means were made */ pub far_made: bool, /** heap pops */ pub pops: u64, /** lacks with no candidate */ pub no_candidate: Vec<usize> }

fn target_of<G: Game + Placed>(g: &G, l: &Lit) -> Option<Place> { match l.args.last() { Some(Arg::Const(c)) => g.place_names().iter().position(|p| p == c).map(|p| p as Place), _ => None } }

fn unit_row<G: Game + Placed>(g: &G, side: Role, kind: Kind, at: Place) -> Lit { Lit::pos(UNIT, &[g.roles()[side].as_str(), g.kind_names()[kind as usize].as_str(), g.place_names()[at as usize].as_str()]) }

struct Item(Key, u64, Vec<usize>, u32);
impl PartialEq for Item { fn eq(&self, o: &Item) -> bool { self.cmp(o) == Ordering::Equal } }
impl Eq for Item {}
impl PartialOrd for Item { fn partial_cmp(&self, o: &Item) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Item { fn cmp(&self, o: &Item) -> Ordering { self.0.cmp(&o.0).then(o.1.cmp(&self.1)) } }

/// The distinct moves of the chosen candidates, and their own moves (a unit that stays costs none; a two-step stop costs two).
fn moves_of(cands: &[Vec<UnitMove>], chosen: &[usize]) -> Option<Vec<UnitMove>> {
    let mut out: Vec<UnitMove> = vec![];
    for (j, &c) in chosen.iter().enumerate() {
        let m = cands[j][c];
        if out.contains(&m) { continue; }
        // a unit at most once; one place at most one unit
        if out.iter().any(|o| o.from == m.from || o.stop == m.stop) { return None; }
        out.push(m);
    }
    Some(out)
}

fn cost_of(ms: &[UnitMove]) -> u32 { ms.iter().map(|m| m.steps().len() as u32).sum() }

/// THE JOINT PLANS (see the header).
#[allow(clippy::too_many_arguments)]
pub fn joint_plans<G: Game + Placed, J: Judge>(g: &G, board: &Static, state: &G::State, side: Role, lacks: &[Goal], kept: &[Lit], extra: &[Lit], judge: &J, k: u32, want: usize, nodes: u64) -> JointOut {
    let mut out = JointOut::default();
    let Some(s0) = start_of(g, state, side) else { return out };
    let rows: Vec<Lit> = lacks.iter().map(|l| l.row.clone()).chain(kept.iter().cloned()).chain(extra.iter().cloned()).collect();
    let end: Formula = end_formula(&rows);
    let idx0 = index_of(g, board, &s0, &end);
    let stake = lacks.first().map(|l| l.stake).unwrap_or(Stake::UNIT);
    let cells = g.cells(&s0);
    let mut seen: HashSet<Vec<UnitMove>> = HashSet::new();
    for far in [false, true] {
        if far && !out.plans.is_empty() { break; }
        if far { out.far_made = true; }
        // the candidates of each lack
        let mut cands: Vec<Vec<UnitMove>> = vec![];
        out.held.clear();
        out.no_candidate.clear();
        for (j, l) in lacks.iter().enumerate() {
            let mut cs: Vec<UnitMove> = vec![];
            if row_true(&l.row, &idx0) {
                out.held.push(j);
                // the units that bear on the target now stay (each is a candidate that costs nothing)
                if let Some(t) = target_of(g, &l.row) { for &(o, kd, p) in &cells { if o == side && g.bearing_from(&s0, o, kd, p).contains(&t) { cs.push(UnitMove { kind: kd, from: p, stop: p, via: None }); } } }
                // and the moves that would close it again from another stop
            }
            let goal = Goal::new(side, l.row.clone());
            for m in means_lazy(g, &s0, &goal, k, far) {
                match m.how { How::Step => cs.push(UnitMove { kind: m.kind, from: m.from, stop: m.stop, via: None }), How::Far { via } => cs.push(UnitMove { kind: m.kind, from: m.from, stop: m.stop, via: Some(via) }), How::Stay { .. } => {} }
            }
            cs.sort();
            cs.dedup();
            if cs.is_empty() { out.no_candidate.push(j); }
            cands.push(cs);
        }
        if !out.no_candidate.is_empty() { continue; }
        let mut heap: BinaryHeap<Item> = BinaryHeap::new();
        let mut seq = 0u64;
        let key = |cost: u32| Key { stake, moves: cost.max(1), within: 0 };
        heap.push(Item(key(0), 0, vec![], 0));
        while let Some(Item(_, _, chosen, _)) = heap.pop() {
            out.pops += 1;
            if out.pops > nodes { break; }
            if chosen.len() == lacks.len() {
                let Some(ms) = moves_of(&cands, &chosen) else { continue };
                let mut sorted = ms.clone();
                sorted.sort();
                if !seen.insert(sorted) { continue; }
                out.assignments += 1;
                if cost_of(&ms) > k { out.rejected.push(Rejection { moves: ms.clone(), why: format!("{} own moves, over the {k} allowed", cost_of(&ms)) }); continue; }
                match schedule(g, board, &s0, side, &ms, lacks, &cands, &chosen, &end, judge, k) {
                    Ok(j) => { out.plans.push(j); if out.plans.len() >= want { break; } }
                    Err(why) => out.rejected.push(Rejection { moves: ms, why }),
                }
                continue;
            }
            let j = chosen.len();
            for c in 0..cands[j].len() {
                let mut next = chosen.clone();
                next.push(c);
                let Some(ms) = moves_of(&cands, &next) else { continue };
                let cost = cost_of(&ms);
                if cost > k { continue; }
                seq += 1;
                heap.push(Item(key(cost), seq, next, cost));
            }
        }
    }
    out.plans.sort_by_key(|p| p.cost);
    out
}

/// The order of the steps, each made on the board the ones before it leave; a step that cannot be made is read by the game and the row that removes its defect is the tree's goal on that board.
#[allow(clippy::too_many_arguments)]
fn schedule<G: Game + Placed, J: Judge>(g: &G, board: &Static, s0: &G::State, side: Role, ms: &[UnitMove], lacks: &[Goal], cands: &[Vec<UnitMove>], chosen: &[usize], end: &Formula, judge: &J, k: u32) -> Result<Joint, String> {
    let blocks: Vec<UnitMove> = ms.iter().copied().filter(|m| !m.stays()).collect();
    let mut prefix: Vec<(Place, Place, Option<(usize, DefectKind, Vec<Place>)>)> = vec![];
    let mut cur = s0.clone();
    let mut order: Option<Vec<UnitMove>> = None;
    for _round in 0..3 {
        // the removals so far, played
        let plain: Vec<(Place, Place)> = prefix.iter().map(|p| (p.0, p.1)).collect();
        let Some(base) = play_plan(g, s0, side, &plain) else { return Err("a removal found cannot be played".into()) };
        cur = base.clone();
        if let Some(o) = find_order(g, &base, side, &blocks, &mut vec![]) { order = Some(o); break; }
        // no order: read the first block's first step on the board and take its defect's removal from the tree
        let Some(b) = blocks.first() else { break };
        let (f, t) = b.steps()[0];
        let u = unit_row(g, side, b.kind, t);
        let goal = Goal::new(side, u);
        let ds = defects(g, &base, &goal, &crate::subgoal::Means { kind: b.kind, from: f, stop: t, how: How::Step }, judge);
        let mut fixed = false;
        let used: u32 = prefix.len() as u32 + cost_of(ms);
        for d in ds {
            if !matches!(d.kind, DefectKind::LineShut | DefectKind::PlaceTaken | DefectKind::StopLost) { continue; }
            for a in &d.alts {
                let tr = expand(g, &base, a, &FewestOwnMoves, judge, Limits { k: k.saturating_sub(used).max(1), nodes: 2000 });
                if let (Verdict::OneMove { .. } | Verdict::Needs { .. }, plan) = (&tr.verdict, tr.plan()) {
                    if plan.is_empty() || plan.iter().any(|p| blocks.iter().any(|b| b.from == p.0 || b.via == Some(p.0))) { continue; }
                    let at = d.at.clone();
                    for (i, p) in plan.iter().enumerate() { prefix.push((p.0, p.1, if i == plan.len() - 1 { Some((0, d.kind, at.clone())) } else { Some((0, d.kind, at.clone())) })); }
                    fixed = true;
                    break;
                }
            }
            if fixed { break; }
        }
        if !fixed {
            let first = g.find_step(&base, f, t);
            return Err(format!("no order of the steps can be made on the board: the first step {} -> {} {}", g.place_names()[f as usize], g.place_names()[t as usize], if first.is_none() { format!("is refused ({}) and no removal of what stands against it is found by the tree within the own moves", g.why_not(&base, f, t).0.word()) } else { "is playable alone but not in any order".to_string() }));
        }
    }
    let Some(order) = order else { return Err("no order of the steps can be made after the removals".into()) };
    // the steps in order: the removals, then the unit moves in the order found
    let mut all: Vec<(Place, Place, Option<(usize, DefectKind, Vec<Place>)>)> = prefix.clone();
    for m in &order { for (f, t) in m.steps() { all.push((f, t, None)); } }
    let mut steps: Vec<StepInfo> = vec![];
    let mut s = s0.clone();
    // PLAN 79.72 C: a step whose stop the exchange loses is HANDED ON to the tree's removal (the other side's bearer gone, or a second bearer of ours): the removal's steps are put before the step and the steps are read again.
    for _attempt in 0..4 {
        steps.clear();
        s = s0.clone();
        let mut spliced = false;
        let mut i = 0;
        while i < all.len() {
            let (f, t, rm) = all[i].clone();
            let before = if g.mover(&s) == Some(side) { Some(s.clone()) } else { g.pass(&s) };
            let ds: Vec<crate::subgoal::Defect> = match &before {
                Some(b) => match g.kind_at(b, f) { Some(kd) => defects(g, b, &Goal::new(side, unit_row(g, side, kd, t)), &crate::subgoal::Means { kind: kd, from: f, stop: t, how: How::Step }, judge), None => vec![] },
                None => vec![],
            };
            let met: Vec<(DefectKind, Vec<Place>)> = ds.iter().map(|d| (d.kind, d.at.clone())).collect();
            if let (Some(d), None, Some(b)) = (ds.iter().find(|d| d.kind == DefectKind::StopLost), &rm, &before) {
                let used = all.len() as u32;
                let mut best: Option<Vec<(Place, Place)>> = None;
                for a in &d.alts {
                    let tr = expand(g, b, a, &FewestOwnMoves, judge, Limits { k: k.saturating_sub(used).max(1), nodes: 2000 });
                    if let Verdict::OneMove { .. } | Verdict::Needs { .. } = tr.verdict {
                        let plan = tr.plan();
                        if plan.is_empty() || plan.iter().any(|p| p.0 == f || ms.iter().any(|m| m.stop == p.1 && !m.stays())) { continue; }
                        if best.as_ref().is_none_or(|x| plan.len() < x.len()) { best = Some(plan); }
                    }
                }
                if let Some(plan) = best {
                    for (j, p) in plan.iter().enumerate() { all.insert(i + j, (p.0, p.1, Some((0, d.kind, d.at.clone())))); }
                    spliced = true;
                    break;
                }
                return Err(format!("step {} ({} -> {}) has the defect stop_lost (the other side's bearers on {:?} win the exchange at the stop) and the tree finds no removal (a bearer gone or a second bearer of ours) within the own moves", i + 1, g.place_names()[f as usize], g.place_names()[t as usize], d.at.iter().map(|p| g.place_names()[*p as usize].clone()).collect::<Vec<_>>()));
            }
            if g.mover(&s) != Some(side) { match g.pass(&s) { Some(x) => s = x, None => return Err(format!("step {i} cannot be made")) } }
            let Some(kd) = g.kind_at(&s, f) else { return Err(format!("step {i} cannot be made")) };
            let Some(m) = g.find_step(&s, f, t) else { return Err(format!("step {i} cannot be made")) };
            let name = g.move_name(&s, &m);
            s = g.apply(&s, &m);
            let serves: Vec<usize> = if rm.is_some() { vec![] } else { chosen.iter().enumerate().filter(|(j, &c)| { let m = cands[*j][c]; !m.stays() && m.stop == t && m.via.unwrap_or(m.from) == f }).map(|(j, _)| j).collect() };
            steps.push(StepInfo { kind: kd, from: f, to: t, name, serves, met, removes: rm.map(|(_, d, at)| (usize::MAX, d, at)) });
            i += 1;
        }
        if !spliced { break; }
    }
    // a removal makes room for the first step that is not a removal
    let first_real = steps.iter().position(|s| s.removes.is_none()).unwrap_or(0);
    for st in steps.iter_mut() { if let Some(r) = st.removes.as_mut() { r.0 = first_real; } }
    // the end, read from layer 1's rows on the board the steps leave
    let idx = index_of(g, board, &s, end);
    if !formula_true(end, &idx) {
        let bad: Vec<String> = lits_of(end).iter().filter(|l| !row_true(l, &idx)).map(crate::need::row_words).collect();
        return Err(format!("with these steps made the end does not hold: {}", bad.join(", ")));
    }
    let cost = steps.len() as u32;
    if cost > k { return Err(format!("{cost} own moves with the removals, over the {k} allowed")); }
    let _ = cur;
    let serves: Vec<Option<usize>> = (0..lacks.len()).map(|j| { let m = cands[j][chosen[j]]; ms.iter().position(|x| *x == m).filter(|_| !m.stays()) }).collect();
    Ok(Joint { moves: ms.to_vec(), steps, cost, serves })
}

/// An order of the unit moves in which each can be made on the board the ones before it leave (the other side passing): depth first over the units left.
fn find_order<G: Game + Placed>(g: &G, s: &G::State, side: Role, left: &[UnitMove], done: &mut Vec<UnitMove>) -> Option<Vec<UnitMove>> {
    if left.is_empty() { return Some(done.clone()); }
    for (i, m) in left.iter().enumerate() {
        let Some(nb) = play_plan(g, s, side, &m.steps()) else { continue };
        // a unit that must stop where it is told: the unit stands on its stop afterwards
        if g.kind_at(&nb, m.stop) != Some(m.kind) { continue; }
        let mut rest = left.to_vec();
        rest.remove(i);
        done.push(*m);
        if let Some(o) = find_order(g, &nb, side, &rest, done) { return Some(o); }
        done.pop();
    }
    None
}

/// The row of a bear lack's target, said for the print: the place's own name.
pub fn lack_target<G: Game + Placed>(g: &G, l: &Lit) -> Option<String> { target_of(g, l).map(|p| g.place_names()[p as usize].clone()) }
