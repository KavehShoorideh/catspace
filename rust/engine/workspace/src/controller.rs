//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE CONTROLLER: one decision over a table of items, by the plan's rule (a) to (g), nothing else.
//! Published methods it follows: the worth of a computation is whether its answer can change the move held (Russell and Wefald 1991, "Do the Right Thing", the value of a computation);
//! the cells asked are those of the two strategies of B* (Berliner 1979): PROVE THE BEST (the held move's column, which could lower it) and DISPROVE THE REST (a column whose high is above
//! the held move's low, which could raise it over); the stop by separation is B*'s; a cell that comes back not yet known is asked again with a greater allowance (df-pn's thresholds in their
//! plainest form, the allowance growing, what was learned kept by the calculator by the position). THE SAME TWO STRATEGIES CHOOSE WHERE A PRODUCER READS (plan 88, the repair of the unread
//! column): B* gives a node not yet expanded a pessimistic bound and never stops on a bound that was not earned; here a column a producer has not finished reading under (`Producer::unread`)
//! has its low read with what the door `Unread` says stands there, and the producer is stepped under the held move first, then under the contender of the greatest high.
//!
//! THE RULE AS BUILT. (a) The held move is the move of the greatest low score; a tie goes to the earlier column. (f) First a round of the producers, each stepped once with
//! `limits.producer_step`; again whenever a producer is not done, no cell is worth asking and no column is worth reading under (g). (b) The cells worth asking are the unanswered ones in the
//! held column and in every column whose high is above the held low. (c) Among them the one of the greatest width it could take from its column's range per position its next asking is
//! expected to cost (`Calculator::cost`): the width now less the width with the cell fixed at its low or at its high, whichever leaves less; a cell whose width is 0 is not worth asking; ties go
//! to the earlier column, then the earlier item in table order. (d) The allowance of an asking is `Calculator::cost`, which the calculator grows each time a cell comes back not yet known.
//! (g) THE UNREAD COLUMN. A move's range: the low and the high as the cells give them, as before; then, for every producer `p` of a side it names (`Producer::side`) with
//! `p.unread(m)` = Some(goal) and the door's `stands(.., side, goal)` = Some(st), `st` is added to the column's list taken AGAINST us, and the estimate read with that list lowers the low where
//! it is below it; the high is not touched (so where a fitted estimate reads the list against us above the list for us, the swap of before stands and the standing does not reach the high).
//! PLAN 88 stage S8, THE UNREAD OF OUR OWN SIDE: a standing the door gives for a producer of the DECIDING side (`st.ours`) is added instead to the column's list
//! taken FOR us, and the estimate read with that list raises the high where it is above it; the low is not touched. So a column where our own producer has not
//! finished reading keeps a high above its low (B*'s optimistic bound of a node not yet expanded), and the stop by separation is not reached through what our own
//! side was not read to have. The reading under a column below treats every standing alike, ours and another side's.
//! Where no cell is worth asking, a COLUMN WORTH READING UNDER is looked for first: the held column where a producer's standing stands in it (prove the best); else, among the other columns
//! whose high is above the held low, one where a producer's standing stands, of the greatest high, a tie to the earlier column (disprove the rest). The first such producer in the parts'
//! order is stepped under that column's move (`Producer::step_under`) with `limits.producer_step`, its items added and filled as a round adds them (its trace entry, `Did::Produced`,
//! names the column in `under`), the producer marked done where its step says so; a step under a move that reads nothing and adds nothing while the move is still unread closes that
//! producer and column for the decision (not read under again; its standing still stands). Only where there is no such column does (f) step the round. (e) STOP: one legal move
//! (`OneMove`); the held low not below any other high (`Separated`; the check is as before, and the held low is the one read with what stands in its column, so a held move still unread
//! stops it only where its worst, so read, is not below any other move's best, B*'s stop on the pessimistic bound); no cell worth asking, no column worth reading under and every
//! producer done (`NothingLeft`); the clock's risk of the next slice not below the greatest high of another move less the held low (`TimeRisk`).
//!
//! CHOICES THE RULE LEAVES OPEN, MADE HERE. Before the first round nothing is known, so the gap a slice of the first round is weighed against is the whole scale of the score (1). The
//! senses are read once, after the first round (or at a stop that comes first), and handed to every `of_move`. A move's spread in the decision is the one behind its low. A step of a
//! producer in a round that reads nothing and adds nothing is taken as done, and a cell that comes back not yet known having read nothing is closed (not asked again in this decision): so every turn
//! of the loop spends positions, adds an item, ends a producer, answers or closes a cell, closes a reading under a column, or stops, and each of these is bounded. Beside the clock, no slice may take the decision past
//! `time.left` (what the side has left for the game), whatever the clock kind says: that is the bound on positions spent. A column is worth reading under only where the door gives a
//! standing for it: under the kind kept (`unread::NothingUnread`) nothing stands, no column is read under, and the decision is the build before's, move for move. The cells are asked
//! before any column is read under (a cell's asking is priced per position; a step under a move is not). At the stop, `Decision::unread` names for each column the producers not finished
//! under its move, whatever the door made of them.
//! DETERMINISTIC: no clock of the wall, no random number; every choice runs over the columns and the rows in order; maps are only looked up, never iterated.
//! It does NOT run a relevance zone, read far goals, or write facts over the table; it calls the estimate and the aim only through their doors.
use crate::doors::{Answer, Decision, Did, Item, Parts, Range, Score, Standing, Stop, Table, Time, Wdl};
use crate::limits::Limits;
use crate::table;
use cs_game::{Game, Role};
use std::collections::BTreeSet;

/// The whole scale of the score (the door `Score` runs from 0 to 1): the most a decision can gain before anything is known.
const WHOLE_SCALE: Score = 1.0;

/// What stands in a column for the producers not finished reading under its move: (the producer's index, the standing the door `Unread` gives).
type Unreads = Vec<(usize, Standing)>;

/// The range and the spread (the one behind the low) of column `j`, the cell at row `fix.0` taken at chance `fix.1` where given; `unread`: what stands in the column for
/// the producers not finished under its move (rule (g)): a standing of another side's added to the list taken against us, which lowers the low where it reads below
/// it; (plan 88 stage S8) a standing of the deciding side's added to the list taken for us, which raises the high where it reads above it.
#[allow(clippy::too_many_arguments)]
fn range_of<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &Table<G>, j: usize, senses: &[(&'static str, f64)], fix: Option<(usize, f64)>, unread: &[(usize, Standing)]) -> (Range, Wdl) {
    let list = |against: bool| -> Vec<Standing> {
        table::standing_rows(t, deciding, j, against).into_iter().map(|(i, mut st)| { if let Some((r, c)) = fix { if r == i { st.chance = c; } } st }).collect()
    };
    let wl = parts.estimate.of_move(g, s, deciding, &t.moves[j], &list(true), senses);
    let wh = parts.estimate.of_move(g, s, deciding, &t.moves[j], &list(false), senses);
    let (low, high) = (parts.aim.worth(&wl), parts.aim.worth(&wh));
    // a fitted estimate need not be monotone in the chances: where the reading against us scores above the reading for us, the two are swapped and the decision goes on
    let (mut range, mut spread) = if low > high { (Range { low: high, high: low }, wh) } else { (Range { low, high }, wl) };
    // (g) what stands for the producers not finished under this move: another side's taken against us, it may lower the low, never the high
    let theirs: Vec<Standing> = unread.iter().filter(|(_, st)| !st.ours).map(|(_, st)| st.clone()).collect();
    if !theirs.is_empty() {
        let mut against = list(true);
        against.extend(theirs);
        let wu = parts.estimate.of_move(g, s, deciding, &t.moves[j], &against, senses);
        let u = parts.aim.worth(&wu);
        if u < range.low { range.low = u; spread = wu; }
    }
    // (g, plan 88 stage S8) the deciding side's taken for us: it may raise the high, never the low
    let ours: Vec<Standing> = unread.iter().filter(|(_, st)| st.ours).map(|(_, st)| st.clone()).collect();
    if !ours.is_empty() {
        let mut for_us = list(false);
        for_us.extend(ours);
        let u = parts.aim.worth(&parts.estimate.of_move(g, s, deciding, &t.moves[j], &for_us, senses));
        if u > range.high { range.high = u; }
    }
    (range, spread)
}

/// For each column, what stands there for the producers not finished reading under its move (rule (g)): each producer of a side it names whose `unread` is Some(goal),
/// with what the door `Unread` gives for it, where it gives something; in the parts' order.
fn unreads_of<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &Table<G>) -> Vec<Unreads> {
    t.moves.iter().map(|m| parts.producers.iter().enumerate().filter_map(|(i, p)| {
        let goal = p.unread(m)?;
        let side = p.side()?;
        parts.unread.stands(g, s, deciding, side, goal).map(|st| (i, st))
    }).collect()).collect()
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

/// What the decision holds between turns of its loop: each column's range and spread, what stands in each column for the producers not finished under its move, the held
/// column, the senses once read, the trace; `started`: the producers were started for this decision (before that, nothing is asked of them).
struct Run<'s> { ranges: Vec<Range>, spreads: Vec<Wdl>, unread: Vec<Unreads>, held: Option<usize>, senses: Option<Vec<(&'static str, f64)>>, trace: &'s mut Vec<Did>, started: bool }

/// Read the ranges of every column again, move the held move where (a) says, and note a change of it in the trace.
fn refresh<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &Table<G>, st: &mut Run, spent: u64) {
    if st.senses.is_none() { st.senses = Some(parts.senses.iter().map(|x| (x.name(), x.read(g, s, deciding, t))).collect()); }
    let senses = st.senses.as_deref().unwrap_or(&[]);
    let unread = if st.started { unreads_of(g, s, deciding, parts, t) } else { vec![vec![]; t.moves.len()] };
    let (mut ranges, mut spreads) = (Vec::with_capacity(t.moves.len()), Vec::with_capacity(t.moves.len()));
    for j in 0..t.moves.len() { let (r, w) = range_of(g, s, deciding, parts, t, j, senses, None, &unread[j]); ranges.push(r); spreads.push(w); }
    let h = held_of(&ranges);
    if st.held != Some(h) { st.held = Some(h); st.trace.push(Did::Held { column: h, at: spent }); }
    st.ranges = ranges;
    st.spreads = spreads;
    st.unread = unread;
}

/// Is the next slice too dear: the clock's risk of it is not below what a computation could still gain, or it would take the decision past what is left for the game.
fn too_dear<G: Game>(g: &G, s: &G::State, parts: &Parts<G>, time: &Time, spent: u64, slice: u64, could_gain: Score) -> bool {
    let now = Time { spent: time.spent.saturating_add(spent), ..*time };
    if now.spent.saturating_add(slice) > time.left { return true; }
    parts.clock.risk(g, s, &now, slice) >= could_gain
}

/// The slice the controller may ask of a producer now (plan 88 stage S18; `Limits::slice_fits`): `l.producer_step` where that is not too dear; else, where the
/// slice fits the share, the largest of its halvings (down to one position) that is not too dear; None where none is (the decision stops by the clock).
fn slice_for<G: Game>(g: &G, s: &G::State, parts: &Parts<G>, time: &Time, spent: u64, could_gain: Score, l: &Limits) -> Option<u64> {
    let mut slice = l.producer_step;
    loop {
        if !too_dear(g, s, parts, time, spent, slice, could_gain) { return Some(slice); }
        if !l.slice_fits || slice <= 1 { return None; }
        slice /= 2;
    }
}

/// The stake of an item and its facts, filled where the producer left them. WHO CALLS IT: the controller, for each item that enters the table; and (plan 88 stage
/// S2c) the learning's finishing of the producers after a decision (`cs_learn::cycle::space::finish`), so an item it adds is filled by this one function. PLAN 88
/// stage S8: a stake the producer set (a level of worth proven, `kinds::levels`) is kept; only a stake left None is asked of the door `Stake`.
pub fn fill<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, item: &mut Item<G>, now: &[String]) {
    if item.stake.is_none() { item.stake = parts.stake.of(g, s, &item.end, deciding, parts.estimate, &*parts.aim); }
    if item.now.is_empty() { item.now = now.to_vec(); }
    if item.then.is_empty() { item.then = parts.facts.of(g, &item.end, deciding); }
}

/// The items of one step of a producer added to the table (`table::add`) and each one added filled (`fill`): the one way a round (f) and a reading under a column (g) post.
/// Returns how many were added.
fn post<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &Parts<G>, t: &mut Table<G>, items: Vec<Item<G>>, now: &[String], l: &Limits) -> usize {
    let mut added = 0usize;
    for item in items {
        if let Some(r) = table::add(g, s, t, item, &*parts.calculator, l) { added += 1; fill(g, s, deciding, parts, &mut t.items[r], now); }
    }
    added
}

/// (g) The column worth reading under, with the producer to step there: the held column where something stands in it for a producer not finished under its move (prove the
/// best); else, among the other columns whose high is above the held low, one where something stands, of the greatest high, a tie to the earlier column (disprove the rest).
/// The producer is the first in the parts' order whose standing stands there and whose reading under that column is not closed.
fn to_read(st: &Run, held: usize, closed: &BTreeSet<(usize, usize)>) -> Option<(usize, usize)> {
    let first = |j: usize| st.unread[j].iter().map(|(p, _)| *p).find(|p| !closed.contains(&(*p, j)));
    if let Some(p) = first(held) { return Some((p, held)); }
    let mut best: Option<(usize, usize)> = None;
    for j in 0..st.ranges.len() {
        if j == held || st.ranges[j].high <= st.ranges[held].low { continue; }
        let Some(p) = first(j) else { continue };
        if best.is_none_or(|(_, b)| st.ranges[j].high > st.ranges[b].high) { best = Some((p, j)); }
    }
    best
}

/// THE DECISION (see the head comment). `deciding` must be the side to move at `s`, and it must have a legal move (the door's `Decision` holds a move, so a position with none
/// cannot be decided: it panics there).
pub fn decide<G: Game>(g: &G, s: &G::State, deciding: Role, parts: &mut Parts<G>, time: &Time, l: &Limits) -> Decision<G> {
    debug_assert_eq!(g.mover(s), Some(deciding), "decide: the deciding side is not the side to move");
    let mut t = table::empty(g, s);
    assert!(!t.moves.is_empty(), "decide: the deciding side has no legal move");
    let mut trace: Vec<Did> = vec![];
    let mut spent: u64 = 0;
    let mut st = Run { ranges: vec![], spreads: vec![], unread: vec![], held: None, senses: None, trace: &mut trace, started: false };

    // (e) one legal move: nothing is read
    if t.moves.len() == 1 {
        refresh(g, s, deciding, parts, &t, &mut st, spent);
        let (ranges, spreads) = (std::mem::take(&mut st.ranges), std::mem::take(&mut st.spreads));
        return Decision { played: t.moves[0].clone(), table: t, ranges, spreads, stop: Stop::OneMove, trace, spent, unread: vec![vec![]] };
    }

    let now = parts.facts.of(g, s, deciding);
    for p in parts.producers.iter_mut() { p.start(g, s, deciding); }
    st.started = true;
    let mut done = vec![false; parts.producers.len()];
    let mut closed: BTreeSet<(u32, usize)> = BTreeSet::new();
    // (g) the readings under a column closed for this decision: (the producer's index, the column)
    let mut closed_reads: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut round = true;
    let mut first = true;

    let stop = 'decide: loop {
        // (f) a round of the producers
        if round {
            for i in 0..parts.producers.len() {
                if done[i] { continue; }
                let could_gain = if first { WHOLE_SCALE } else { gap(&st.ranges, st.held.unwrap_or(0)) };
                let Some(slice) = slice_for(g, s, parts, time, spent, could_gain, l) else {
                    table::order(&mut t);
                    refresh(g, s, deciding, parts, &t, &mut st, spent);
                    break 'decide Stop::TimeRisk;
                };
                let step = parts.producers[i].step(g, s, slice);
                spent = spent.saturating_add(step.spent);
                let posted = step.items.len();
                let added = post(g, s, deciding, parts, &mut t, step.items, &now, l);
                st.trace.push(Did::Produced { who: parts.producers[i].name(), items: posted, spent: step.spent, under: None });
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
                let (at_low, _) = range_of(g, s, deciding, parts, &t, j, &senses, Some((i, a.low)), &st.unread[j]);
                let (at_high, _) = range_of(g, s, deciding, parts, &t, j, &senses, Some((i, a.high)), &st.unread[j]);
                let left = (at_low.high - at_low.low).min(at_high.high - at_high.low);
                let takes = width - left;
                if takes <= 0.0 { continue; }
                let cost = parts.calculator.cost(g, s, &t.items[i], &t.moves[j]);
                let per = takes / (cost.max(1) as f64);
                if best.is_none_or(|b| per > b.2) { best = Some((i, j, per, cost)); }
            }
        }
        let Some((i, j, _, cost)) = best else {
            // (g) a column worth reading under: the held one (prove the best), else the contender of the greatest high (disprove the rest)
            if let Some((p, j)) = to_read(&st, held, &closed_reads) {
                let Some(slice) = slice_for(g, s, parts, time, spent, gap(&st.ranges, held), l) else { break 'decide Stop::TimeRisk };
                let step = parts.producers[p].step_under(g, s, &t.moves[j], slice);
                spent = spent.saturating_add(step.spent);
                let (posted, read) = (step.items.len(), step.spent);
                let added = post(g, s, deciding, parts, &mut t, step.items, &now, l);
                st.trace.push(Did::Produced { who: parts.producers[p].name(), items: posted, spent: read, under: Some(j) });
                if step.done { done[p] = true; }
                // a reading under the column that read nothing and added nothing, the move still unread: closed for this decision, so the loop cannot turn on it
                if read == 0 && added == 0 && parts.producers[p].unread(&t.moves[j]).is_some() { closed_reads.insert((p, j)); }
                table::order(&mut t);
                refresh(g, s, deciding, parts, &t, &mut st, spent);
                continue 'decide;
            }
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

    let mut held = st.held.unwrap_or(0);
    // (h, plan 88 stage S10) stopped by the clock: where the door says so, the move is chosen by what is KNOWN, the greatest low read with nothing standing for
    // the unread (a tie to the earlier column); the ranges handed back stay as they were read, the unread counted
    if stop == Stop::TimeRisk && !parts.unread.at_the_clock() {
        let senses = st.senses.clone().unwrap_or_default();
        let known: Vec<Range> = (0..t.moves.len()).map(|j| range_of(g, s, deciding, parts, &t, j, &senses, None, &[]).0).collect();
        let h = held_of(&known);
        if h != held { held = h; st.trace.push(Did::Held { column: h, at: spent }); }
    }
    let (ranges, spreads) = (std::mem::take(&mut st.ranges), std::mem::take(&mut st.spreads));
    // what was left unread under each move at the stop, whatever the door made of it
    let unread: Vec<Vec<&'static str>> = t.moves.iter().map(|m| parts.producers.iter().filter(|p| p.unread(m).is_some()).map(|p| p.name()).collect()).collect();
    Decision { played: t.moves[held].clone(), table: t, ranges, spreads, stop, trace, spent, unread }
}
