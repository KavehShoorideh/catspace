//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE CONTROLLER: one decision over a table of items, by the plan's rule (a) to (f), nothing else.
//! Published methods it follows: the worth of a computation is whether its answer can change the move held (Russell and Wefald 1991, "Do the Right Thing", the value of a computation);
//! the cells asked are those of the two strategies of B* (Berliner 1979): PROVE THE BEST (the held move's column, which could lower it) and DISPROVE THE REST (a column whose high is above
//! the held move's low, which could raise it over); the stop by separation is B*'s; a cell that comes back not yet known is asked again with a greater allowance (df-pn's thresholds in their
//! plainest form, the allowance growing, what was learned kept by the calculator by the position).
//!
//! THE RULE AS BUILT. (a) The held move is the move of the greatest low score; a tie goes to the earlier column. (f) First a round of the producers, each stepped once with
//! `limits.producer_step`; again whenever a producer is not done and no cell is worth asking. (b) The cells worth asking are the unanswered ones in the held column and in every column whose
//! high is above the held low. (c) Among them the one of the greatest width it could take from its column's range per position its next asking is expected to cost (`Calculator::cost`):
//! the width now less the width with the cell fixed at its low or at its high, whichever leaves less; a cell whose width is 0 is not worth asking; ties go to the earlier column, then the
//! earlier item in table order. (d) The allowance of an asking is `Calculator::cost`, which the calculator grows each time a cell comes back not yet known. (e) STOP: one legal move
//! (`OneMove`); the held low not below any other high (`Separated`); no cell worth asking and every producer done (`NothingLeft`); the clock's risk of the next slice not below the
//! greatest high of another move less the held low (`TimeRisk`).
//!
//! CHOICES THE RULE LEAVES OPEN, MADE HERE. Before the first round nothing is known, so the gap a slice of the first round is weighed against is the whole scale of the score (1). The
//! senses are read once, after the first round (or at a stop that comes first), and handed to every `of_move`. A move's spread in the decision is the one behind its low. A step of a
//! producer that reads nothing and adds nothing is taken as done, and a cell that comes back not yet known having read nothing is closed (not asked again in this decision): so every turn
//! of the loop spends positions, adds an item, ends a producer, answers or closes a cell, or stops, and each of these is bounded. Beside the clock, no slice may take the decision past
//! `time.left` (what the side has left for the game), whatever the clock kind says: that is the bound on positions spent.
//! DETERMINISTIC: no clock of the wall, no random number; every choice runs over the columns and the rows in order; maps are only looked up, never iterated.
//! It does NOT run a relevance zone, read far goals, or write facts over the table; it calls the estimate and the aim only through their doors.
use crate::doors::{Answer, Decision, Did, Item, Parts, Range, Score, Standing, Stop, Table, Time, Wdl};
use crate::limits::Limits;
use crate::table;
use cs_game::{Game, Role};
use std::collections::BTreeSet;

/// The whole scale of the score (the door `Score` runs from 0 to 1): the most a decision can gain before anything is known.
const WHOLE_SCALE: Score = 1.0;

/// The range and the spread (the one behind the low) of column `j`, the cell at row `fix.0` taken at chance `fix.1` where given.
fn range_of<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &Table<G>, j: usize, senses: &[(&'static str, f64)], fix: Option<(usize, f64)>) -> (Range, Wdl) {
    let list = |against: bool| -> Vec<Standing> {
        table::standing_rows(t, deciding, j, against).into_iter().map(|(i, mut st)| { if let Some((r, c)) = fix { if r == i { st.chance = c; } } st }).collect()
    };
    let wl = parts.estimate.of_move(g, s, deciding, &t.moves[j], &list(true), senses);
    let wh = parts.estimate.of_move(g, s, deciding, &t.moves[j], &list(false), senses);
    let (low, high) = (parts.aim.worth(&wl), parts.aim.worth(&wh));
    // a fitted estimate need not be monotone in the chances: where the reading against us scores above the reading for us, the two are swapped and the decision goes on
    if low > high { (Range { low: high, high: low }, wh) } else { (Range { low, high }, wl) }
}

/// The held column: the greatest low, a tie to the earlier column.
fn held_of(ranges: &[Range]) -> usize {
    let mut best = 0;
    for (j, r) in ranges.iter().enumerate() { if r.low > ranges[best].low { best = j; } }
    best
}

/// The greatest high of a move other than the held one, less the held low (what a computation could still gain).
fn gap(ranges: &[Range], held: usize) -> Score {
    let top = ranges.iter().enumerate().filter(|(j, _)| *j != held).map(|(_, r)| r.high).fold(f64::NEG_INFINITY, f64::max);
    top - ranges[held].low
}

/// What the decision holds between turns of its loop: each column's range and spread, the held column, the senses once read, the trace.
struct Run<'s> { ranges: Vec<Range>, spreads: Vec<Wdl>, held: Option<usize>, senses: Option<Vec<(&'static str, f64)>>, trace: &'s mut Vec<Did> }

/// Read the ranges of every column again, move the held move where (a) says, and note a change of it in the trace.
fn refresh<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &Table<G>, st: &mut Run, spent: u64) {
    if st.senses.is_none() { st.senses = Some(parts.senses.iter().map(|x| (x.name(), x.read(g, s, deciding, t))).collect()); }
    let senses = st.senses.as_deref().unwrap_or(&[]);
    let (mut ranges, mut spreads) = (Vec::with_capacity(t.moves.len()), Vec::with_capacity(t.moves.len()));
    for j in 0..t.moves.len() { let (r, w) = range_of(g, s, deciding, parts, t, j, senses, None); ranges.push(r); spreads.push(w); }
    let h = held_of(&ranges);
    if st.held != Some(h) { st.held = Some(h); st.trace.push(Did::Held { column: h, at: spent }); }
    st.ranges = ranges;
    st.spreads = spreads;
}

/// Is the next slice too dear: the clock's risk of it is not below what a computation could still gain, or it would take the decision past what is left for the game.
fn too_dear<G: Game>(g: &G, s: &G::State, parts: &Parts<G>, time: &Time, spent: u64, slice: u64, could_gain: Score) -> bool {
    let now = Time { spent: time.spent.saturating_add(spent), ..*time };
    if now.spent.saturating_add(slice) > time.left { return true; }
    parts.clock.risk(g, s, &now, slice) >= could_gain
}

/// The stake of an item and its facts, filled where the producer left them. WHO CALLS IT: the controller, for each item that enters the table; and (plan 88 stage
/// S2c) the learning's finishing of the producers after a decision (`cs_learn::cycle::space::finish`), so an item it adds is filled by this one function.
pub fn fill<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, item: &mut Item<G>, now: &[String]) {
    item.stake = parts.stake.of(g, s, &item.end, deciding, parts.estimate, &*parts.aim);
    if item.now.is_empty() { item.now = now.to_vec(); }
    if item.then.is_empty() { item.then = parts.facts.of(g, &item.end, deciding); }
}

/// THE DECISION (see the head comment). `deciding` must be the side to move at `s`, and it must have a legal move (the door's `Decision` holds a move, so a position with none
/// cannot be decided: it panics there).
pub fn decide<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &mut Parts<G>, time: &Time, l: &Limits) -> Decision<G> {
    debug_assert_eq!(g.mover(s), Some(deciding), "decide: the deciding side is not the side to move");
    let mut t = table::empty(g, s);
    assert!(!t.moves.is_empty(), "decide: the deciding side has no legal move");
    let mut trace: Vec<Did> = vec![];
    let mut spent: u64 = 0;
    let mut st = Run { ranges: vec![], spreads: vec![], held: None, senses: None, trace: &mut trace };

    // (e) one legal move: nothing is read
    if t.moves.len() == 1 {
        refresh(g, s, deciding, parts, &t, &mut st, spent);
        let (ranges, spreads) = (std::mem::take(&mut st.ranges), std::mem::take(&mut st.spreads));
        return Decision { played: t.moves[0].clone(), table: t, ranges, spreads, stop: Stop::OneMove, trace, spent };
    }

    let now = parts.facts.of(g, s, deciding);
    for p in parts.producers.iter_mut() { p.start(g, s, deciding); }
    let mut done = vec![false; parts.producers.len()];
    let mut closed: BTreeSet<(u32, usize)> = BTreeSet::new();
    let mut round = true;
    let mut first = true;

    let stop = 'decide: loop {
        // (f) a round of the producers
        if round {
            for i in 0..parts.producers.len() {
                if done[i] { continue; }
                let could_gain = if first { WHOLE_SCALE } else { gap(&st.ranges, st.held.unwrap_or(0)) };
                if too_dear(g, s, parts, time, spent, l.producer_step, could_gain) {
                    table::order(&mut t);
                    refresh(g, s, deciding, parts, &t, &mut st, spent);
                    break 'decide Stop::TimeRisk;
                }
                let step = parts.producers[i].step(g, s, l.producer_step);
                spent = spent.saturating_add(step.spent);
                let (posted, mut added) = (step.items.len(), 0usize);
                for item in step.items {
                    if let Some(r) = table::add(g, s, &mut t, item, &*parts.calculator, l) { added += 1; fill(g, s, deciding, parts, &mut t.items[r], &now); }
                }
                st.trace.push(Did::Produced { who: parts.producers[i].name(), items: posted, spent: step.spent });
                done[i] = step.done || (step.spent == 0 && added == 0);
            }
            table::order(&mut t);
            round = false;
            first = false;
            refresh(g, s, deciding, parts, &t, &mut st, spent);
        }
        let held = st.held.unwrap_or(0);
        // (e) separation
        if st.ranges.iter().enumerate().all(|(j, r)| j == held || st.ranges[held].low >= r.high) { break 'decide Stop::Separated; }
        // (b), (c): the cell worth asking
        let senses = st.senses.clone().unwrap_or_default();
        let mut best: Option<(usize, usize, f64, u64)> = None;
        for j in 0..t.moves.len() {
            if j != held && st.ranges[j].high <= st.ranges[held].low { continue; }
            let width = st.ranges[j].high - st.ranges[j].low;
            for i in 0..t.items.len() {
                let a = t.cells[i][j];
                if !table::takes_part(&a) || table::answered(&a) || closed.contains(&(t.items[i].id, j)) { continue; }
                let (at_low, _) = range_of(g, s, deciding, parts, &t, j, &senses, Some((i, a.low)));
                let (at_high, _) = range_of(g, s, deciding, parts, &t, j, &senses, Some((i, a.high)));
                let left = (at_low.high - at_low.low).min(at_high.high - at_high.low);
                let takes = width - left;
                if takes <= 0.0 { continue; }
                let cost = parts.calculator.cost(g, s, &t.items[i], &t.moves[j]);
                let per = takes / (cost.max(1) as f64);
                if best.is_none_or(|b| per > b.2) { best = Some((i, j, per, cost)); }
            }
        }
        let Some((i, j, _, cost)) = best else {
            if done.iter().any(|d| !d) { round = true; continue 'decide; }
            break 'decide Stop::NothingLeft;
        };
        // (e) the two risks cross
        if too_dear(g, s, parts, time, spent, cost, gap(&st.ranges, held)) { break 'decide Stop::TimeRisk; }
        // (d) the asking, with the allowance the calculator gives the cell
        let a: Answer = parts.calculator.ask(g, s, &t.items[i], &t.moves[j], cost);
        spent = spent.saturating_add(a.spent);
        st.trace.push(Did::Asked { item: t.items[i].id, column: j, answer: a });
        let before = t.cells[i][j].spent;
        if table::answered(&a) {
            t.cells[i][j] = Answer { spent: before.saturating_add(a.spent), ..a };
        } else {
            t.cells[i][j] = Answer { low: table::UNASKED.low, high: table::UNASKED.high, how: a.how, spent: before.saturating_add(a.spent) };
            if a.spent == 0 { closed.insert((t.items[i].id, j)); }
        }
        refresh(g, s, deciding, parts, &t, &mut st, spent);
    };

    let held = st.held.unwrap_or(0);
    let (ranges, spreads) = (std::mem::take(&mut st.ranges), std::mem::take(&mut st.spreads));
    Decision { played: t.moves[held].clone(), table: t, ranges, spreads, stop, trace, spent }
}
