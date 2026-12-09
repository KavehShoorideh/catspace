//! PLAN 79.111 PART (C), THE KIND OF THE DOOR `against` THAT READS THE OTHER SIDE AS ALPHA-BETA IN THE NEGAMAX FORM: `negamax` (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method", part "THE OTHER SIDE'S READING, THE FORM DECIDED"; ledger row 112; piece: tactical reasoner, layer 4; audit piece 1). A CANDIDATE: the assembly `with_negamax` (`main` with this door). `main` is not changed. Its siblings: `same_decision` (used) and `end_and_exchange` (the reference).
//! WHAT IT IS. The algorithm is `subgoal::negamax` (alpha-beta, fail-soft, with a table under the position and iterative deepening, ending every line in quiescence with the standing value), written once and knowing no goal and no game; this file is the thin adapter that gives it a problem. A NODE is a position (a state; the side to move is the state's). ITS STANDING VALUE is the door `worth` read for the mover there (`Worth::of`), turned to the integer of `limits::VALUE_RESOLUTION`. ITS MOVES are every legal move of the game (`Game::moves`). ITS FORCING MOVES (what quiescence reads) are THE FIRST STEPS THE GOALS PROPOSE FOR THE MOVER there: THE ONE DEPARTURE from the published method (a game's quiescence reads the takings; here what is forcing is what the goals say), got through the interface that exists, a decision of the mover at that position (`roots::decide_through_assembly`, the steps it gave: `Decision::steps`), never a second proposer.
//! HOW IT IS USED. After a step of the asker, the position `after` is the root; the other side moves there. The window is (minus infinity, `to_beat`): the bound the decider gives down is the ceiling (a value of the other side at or above it already beats the asker's next best candidate, so the reading is cut: a lower bound). The deepening goes depth 1, 2, ... while the resource that exists allows (positions: `Limits::stretch_nodes`; the clock: `Limits::read_until`), and the LAST DEPTH FINISHED IS THE ANSWER. The answer is the goals of the other side standing as the reference kind reads them (`held`, REUSED: `end_and_exchange::EndAndExchange` is asked and not copied), the value of the other side's reading turned to outcomes (`theirs`) and to the asker's seat (`reached`, by `shell::turned_round`), its best step, and one line of the reading (`StandsAgainst::reading`: the value, exact or which bound, the depth finished, the table's counts, how many decisions the forcing moves cost).
//! WHAT IT COSTS, said first: the forcing moves of one position are one decision of the mover (`decide_through_assembly`, its own depth of the question against a step at 0), asked at each node quiescence reads that has none held; so a reading of the other side costs as many decisions as it has quiescence nodes (kept by the position, asked once). The decision is the only interface that gives the first steps of the goals at an arbitrary position; a lighter one (the proposals of a position with their first steps, with no decider) does not exist and is the missing interface (said in the BUILT note of plan 79.111).
//! CHOICES NOT IN THE SPEC OR THE PLAN, said: (i) the outcomes of the answer are rebuilt from the value (win the score, loss its complement, no draw share: the value is one number, so only the score is exact); (ii) `held` is the reference kind's (the standing goals of the other side as plan 79.89 reads them), not the inner decision's; (iii) the window's floor is minus infinity; (iv) a position where the worth gives no answer stands at nought (level) and is counted (`gaps`); (v) every state met is keyed by `progress::whole_key` (the units and whose move it is).
//! INTERFACE. `NegamaxAgainst { assembly }` implements `shell::Against`; `assembly` is the one the asker's decision was made with (the decisions that give the forcing moves are made by it). Made by `assembly::Assembly::build`. Called by `roots::ByOutcomes` only.
use crate::assembly::Assembly;
use crate::drive::picture_asks;
use crate::ledger::Judge;
use crate::limits::{Limits, VALUE_RESOLUTION};
use crate::progress::whole_key;
use crate::roots::{decide_through_assembly, end_maker, Cx};
use crate::subgoal::againsts::end_and_exchange::EndAndExchange;
use crate::subgoal::negamax::{Negamax, Problem, INF};
use crate::subgoal::shell::{turned_round, Against, Gathering, KindCard, KindStanding, Outcomes, StandsAgainst};
use crate::subgoal::value_table::{Bound, Table};
use crate::subgoal::Stretching;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use std::collections::HashMap;

/// The card of the kind (door `against`): a CANDIDATE.
pub const NEGAMAX_CARD: KindCard = KindCard { door: "against", name: "negamax", why: "reads the other side as alpha-beta in the negamax form with a table, iterative deepening and quiescence on the standing value, the forcing moves being the first steps the goals propose for the mover", standing: KindStanding::Candidate, reason: "built to the published method (plan 79.111); not yet compared with the kind used", evidence: "" };

/// THE KIND (see the head).
pub struct NegamaxAgainst { pub assembly: Assembly }

/// The integer value of a set of outcomes for the side they are read for (see `VALUE_RESOLUTION`).
pub fn value_of(o: Outcomes) -> i64 { ((o.score() - 0.5) * VALUE_RESOLUTION).round() as i64 }
/// The score (0 to 1) an integer value stands for.
pub fn score_of(v: i64) -> f64 { (v as f64 / VALUE_RESOLUTION + 0.5).clamp(0.0, 1.0) }

/// THE PROBLEM the algorithm is given (see the head): the cx the asker's decision was made with, the assembly, the working memory, the clock, and what was made so far (the forcing moves held by the position, the counts).
struct Reading<'c, 'a, 'm, G: Game + Placed, J: Judge> {
    cx: &'c Cx<'a, G, J>,
    assembly: &'c Assembly,
    mem: &'m mut WorkingMemory,
    deadline: Option<std::time::Instant>,
    entered: u64,
    forcing_held: HashMap<u64, Vec<G::State>>,
    /** decisions asked for the forcing moves */
    asked: u64,
    /** positions where the worth gave no answer */
    gaps: u64,
}

impl<'c, 'a, 'm, G: Game + Placed, J: Judge> Reading<'c, 'a, 'm, G, J> {
    fn seconds_left(&self) -> f64 { match self.deadline { Some(t) => t.saturating_duration_since(std::time::Instant::now()).as_secs_f64(), None => self.cx.limits.move_seconds } }
    fn after_step(&self, s: &G::State) -> Vec<G::State> { if self.cx.g.outcome(s).is_some() { return vec![]; } self.cx.g.moves(s).iter().map(|m| self.cx.g.apply(s, m)).collect() }
}

impl<'c, 'a, 'm, G: Game + Placed, J: Judge> Problem for Reading<'c, 'a, 'm, G, J> {
    type Node = G::State;
    type Key = u64;
    fn key(&self, n: &G::State) -> u64 { whole_key(self.cx.g, n) }
    fn standing(&mut self, n: &G::State) -> i64 {
        let side = self.cx.g.turn(n);
        match self.cx.worth.of(self.cx.g, n, side) { Ok(o) => value_of(o), Err(_) => { self.gaps += 1; 0 } }
    }
    fn moves(&mut self, n: &G::State) -> Vec<G::State> { self.after_step(n) }
    /// THE ONE DEPARTURE: the first steps the goals propose for the mover at `n`, from a decision of the mover there (see the head).
    fn forcing(&mut self, n: &G::State) -> Vec<G::State> {
        let cx = self.cx;
        let (g, board, judge, p, given) = (cx.g, cx.board, cx.judge, cx.p, cx.given);
        let key = whole_key(g, n);
        if let Some(v) = self.forcing_held.get(&key) { return v.clone(); }
        if g.outcome(n).is_some() { return vec![]; }
        let left_s = self.seconds_left();
        if left_s <= 0.0 { return vec![]; }
        let side = g.turn(n);
        let leader = given.leader;
        let pictures = |m: &mut WorkingMemory, x: &G::State| picture_asks(m, g, board, judge, side, leader, x).1;
        let end_at = end_maker(g, board, side, leader, p, judge);
        let st = Stretching { key: "negamax".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
        // the seconds the move has left, given down; the question against a step at its depth's end (the reference kind), so that this does not call itself without end
        let limits = Limits { move_seconds: left_s, against_depth: 0, to_beat: None, against_all: false, ..cx.limits };
        let was = self.mem.us();
        self.asked += 1;
        let an = decide_through_assembly(self.assembly, g, board, n, side, given, p, judge, cx.worth, limits, &mut *self.mem, if cx.asked { Some(&st) } else { None }, Gathering::Off, &|d| d);
        if let Some(w) = was { self.mem.set_us(w); }
        let mut out: Vec<G::State> = vec![];
        let mut seen: Vec<u64> = vec![];
        for row in &an.decision.steps {
            let Some(m) = g.find_step(n, row.step.0, row.step.1) else { continue };
            let child = g.apply(n, &m);
            let k = whole_key(g, &child);
            if !seen.contains(&k) { seen.push(k); out.push(child); }
        }
        self.forcing_held.insert(key, out.clone());
        out
    }
    /// The positions the reading may enter (`Limits::stretch_nodes`) and the seconds of the move (`Limits::read_until`).
    fn spent(&mut self) -> bool {
        self.entered += 1;
        if self.entered > self.cx.limits.stretch_nodes { return true; }
        self.deadline.is_some_and(|t| std::time::Instant::now() >= t)
    }
}

impl<G: Game + Placed, J: Judge> Against<G, J> for NegamaxAgainst {
    fn name(&self) -> &'static str { "negamax" }
    fn card(&self) -> KindCard { NEGAMAX_CARD }
    fn against(&self, cx: &Cx<G, J>, after: &G::State, step: (Place, Place), to_beat: Option<f64>, mem: &mut WorkingMemory) -> StandsAgainst {
        let _m = cs_base::meter::span(&crate::meter_points::THEIRS_AFTER);
        let g = cx.g;
        // the goals of the other side standing, as the reference kind reads them (REUSED)
        let mut out = <EndAndExchange as Against<G, J>>::against(&EndAndExchange, cx, after, step, to_beat, mem);
        out.kind = "negamax";
        out.bound = to_beat;
        if g.outcome(after).is_some() { return out; }
        // THE CLOCK: where the seconds of the asker's move are used up nothing is left to read; the reference's answer stands, and the answer says so
        if cx.limits.read_until.is_some_and(|t| std::time::Instant::now() >= t) { out.kind = "negamax (the seconds of the move were used: the reference answered)"; return out; }
        let deadline = match cx.limits.read_until { Some(t) => Some(t), None if cx.limits.move_seconds.is_finite() => Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(cx.limits.move_seconds.max(0.0))), None => None };
        let foe = g.other(cx.asker);
        let mut problem = Reading { cx, assembly: &self.assembly, mem, deadline, entered: 0, forcing_held: HashMap::new(), asked: 0, gaps: 0 };
        let mut table: Table<u64> = Table::new();
        // the window: nothing is known below; the bound to beat is the ceiling
        let ceiling = to_beat.map(|t| ((t - 0.5) * VALUE_RESOLUTION).round() as i64).unwrap_or(INF);
        let (answers, spent_at, counts) = {
            let mut nm = Negamax::new(&mut problem, &mut table);
            let d = nm.deepen(after, u32::MAX, -INF, ceiling);
            (d.answers, d.spent_at, nm.counts())
        };
        let (asked, gaps) = (problem.asked, problem.gaps);
        // the other side's best step, in words: the move of `after` that leads to the key the last depth named
        let best_name = answers.last().and_then(|a| a.best).and_then(|k| g.moves(after).iter().find(|m| whole_key(g, &g.apply(after, m)) == k).map(|m| g.move_name(after, m)));
        drop(problem);
        let ts = table.stats();
        let line = |tail: String| format!("{tail}; nodes {} (quiet {}), cuts {}, answered by the table {} of {} probes, table moves first {} (cut {}), entries {}, decisions for the forcing moves {}, worth gaps {}{}", counts.nodes, counts.quiet_nodes, counts.cuts, ts.answered, ts.probes, ts.best_given, counts.table_move_cuts, ts.entries, asked, gaps, spent_at.map(|d| format!(", the resource ended depth {d}")).unwrap_or_default());
        match answers.last() {
            Some(last) => {
                let s = score_of(last.value);
                let theirs = Outcomes { win: s, draw: 0.0, loss: 1.0 - s };
                out.theirs = Some(theirs);
                out.reached = Some(turned_round(theirs));
                out.their_step = best_name;
                out.stopped_by_bound = to_beat.is_some() && last.bound == Bound::Lower;
                let bound = match last.bound { Bound::Exact => "exact", Bound::Lower => "a lower bound", Bound::Upper => "an upper bound" };
                out.reading = Some(line(format!("value {:.4} for side {foe} ({bound}), depth {} finished", s, last.depth)));
            }
            None => { out.reading = Some(line("no depth finished: nothing is said of the other side's value".into())); }
        }
        out
    }
}
