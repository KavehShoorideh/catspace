//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). FUNCTIONS OVER THE DATA TYPE `Table` OF THE DOORS: the table of one decision, its items down the
//! side and the deciding side's legal moves across. No published method: it is the bookkeeping of the controller (`controller::decide`), and only the controller calls it.
//!
//! A CELL THAT TAKES NO PART (the calculator does not ask it: an opportunity under a first move that is not its own) is held IN the table, without changing `Answer`, as
//! `NO_PART = Answer { low: 0, high: 0, how: NotAsked, spent: 0 }`: "the item does not come true under this move, and nothing was asked". No asked cell can look like it (an answer not yet
//! known is 0 and 1; a calculated one says `Calculated`), so `takes_part` reads it off the cell alone. A cell not yet asked is `UNASKED = { 0, 1, NotAsked, 0 }`.
//! AN ITEM FOUND UNDER ONE FIRST MOVE (`Item::under`, plan 88 stage S2b; ledger rows 147 and 150): it was found at the position after that move, so it takes part only in that move's
//! column, where its cell is `CAME_TRUE = { 1, 1, Calculated, 0 }` from the start (its producer read it there; nothing is spent in the table), and `NO_PART` elsewhere; the calculator's
//! `asks` is not consulted for it, and an item under a move that is not a column is dropped.
//! It does NOT decide anything, read any position beyond the legal moves, or call the estimate.
use crate::doors::{Answer, Calculator, How, Item, Standing, Table};
use crate::limits::Limits;
use cs_game::{Game, Role};
use std::cmp::Ordering;

/// A cell not yet asked: the chance lies anywhere between 0 and 1.
pub const UNASKED: Answer = Answer { low: 0.0, high: 1.0, how: How::NotAsked, spent: 0 };
/// A cell that takes no part in its column (see the head comment).
pub const NO_PART: Answer = Answer { low: 0.0, high: 0.0, how: How::NotAsked, spent: 0 };
/// The cell of an item found under one first move, in that move's column (see the head comment): it comes true, as its producer calculated.
pub const CAME_TRUE: Answer = Answer { low: 1.0, high: 1.0, how: How::Calculated, spent: 0 };

/// Does the cell take part in its column (it is not `NO_PART`).
pub fn takes_part(a: &Answer) -> bool { !(a.how == How::NotAsked && a.high == 0.0) }
/// Is the cell answered for good (its chance is one number).
pub fn answered(a: &Answer) -> bool { a.low == a.high }

/// An empty table for the legal moves of the side to move at `s` (the deciding side).
pub fn empty<G: Game>(g: &G, s: &G::State) -> Table<G> { Table { items: vec![], moves: g.moves(s), cells: vec![] } }

/// Add an item: dropped (None) where an item of the same position key, side, line and first move it was found under (`under`) is held already. PLAN 88 stage S12:
/// where the producer set the new item's stake and it is greater in size than the held item's, THE HELD ITEM'S STAKE IS RAISED TO IT and the new one dropped
/// (None): the same line proven at a higher level stands for the lower one too (the goals of the levels are nested), so one row holds it. (Stage S8 kept it as
/// another item; WHY NOT: read lowest level first, a line was posted once for each level it holds and the table filled to its cap, read 2026-12-17 in one
/// position: 64 items, the line under the move asked about not among them.) Also dropped where
/// the table holds `limits.items`, or where it was found under a move that is not a column; else it gets the next id and a row of cells: for an item found under a first
/// move, `CAME_TRUE` in that move's column and `NO_PART` elsewhere; for any other, `UNASKED` where the calculator `asks` the question of it under that move and `NO_PART`
/// elsewhere. An item found under a first move is treated alike whatever its side: of the deciding side (an opportunity proven under that move) or of another.
/// Returns the row it was given.
pub fn add<G: Game>(g: &G, s: &G::State, t: &mut Table<G>, mut item: Item<G>, calc: &dyn Calculator<G>, l: &Limits) -> Option<usize> {
    if t.items.len() >= l.items { return None; }
    if let Some(x) = t.items.iter_mut().find(|x| x.at == item.at && x.side == item.side && x.line == item.line && x.under == item.under) {
        if let (Some(new), Some(held)) = (item.stake, x.stake) { if new.abs() > held.abs() { x.stake = Some(new); x.soon = item.soon; x.end = item.end; } }
        return None;
    }
    let row: Vec<Answer> = match &item.under {
        Some(u) => {
            if !t.moves.contains(u) { return None; }
            t.moves.iter().map(|m| if m == u { CAME_TRUE } else { NO_PART }).collect()
        }
        None => t.moves.iter().map(|m| if calc.asks(g, s, &item, m) { UNASKED } else { NO_PART }).collect(),
    };
    item.id = t.items.len() as u32;
    t.items.push(item);
    t.cells.push(row);
    Some(t.items.len() - 1)
}

/// Order the items by the size of their stake, the greatest first; items with no stake yet last; equal sizes keep the order they came in. The rows of cells move with their items.
pub fn order<G: Game>(t: &mut Table<G>) {
    let mut idx: Vec<usize> = (0..t.items.len()).collect();
    idx.sort_by(|&a, &b| match (t.items[a].stake, t.items[b].stake) {
        (Some(x), Some(y)) => y.abs().partial_cmp(&x.abs()).unwrap_or(Ordering::Equal),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    });
    let mut items: Vec<Option<Item<G>>> = std::mem::take(&mut t.items).into_iter().map(Some).collect();
    let mut cells: Vec<Option<Vec<Answer>>> = std::mem::take(&mut t.cells).into_iter().map(Some).collect();
    for &i in &idx {
        if let (Some(it), Some(row)) = (items[i].take(), cells[i].take()) { t.items.push(it); t.cells.push(row); }
    }
}

/// The chance a cell gives in a column's list. Answered: its value. Not yet known: taken AGAINST the deciding side when `against` (a threat its `high`, an opportunity its `low`), FOR it
/// otherwise (the reverse).
pub fn chance(a: &Answer, ours: bool, against: bool) -> f64 {
    if answered(a) { a.low } else if ours == against { a.low } else { a.high }
}

/// One column's list for the estimate, with the row of each entry: every item that takes part in column `column`, in table order.
pub fn standing_rows<G: Game>(t: &Table<G>, deciding: Role, column: usize, against: bool) -> Vec<(usize, Standing)> {
    let mut out = vec![];
    for (i, it) in t.items.iter().enumerate() {
        let a = &t.cells[i][column];
        if !takes_part(a) { continue; }
        let ours = it.side == deciding;
        out.push((i, Standing { goal: it.goal.clone(), ours, stake: it.stake, chance: chance(a, ours, against), how: a.how, soon: it.soon }));
    }
    out
}

/// One column's list for the estimate (see `standing_rows`). `deciding` is the deciding side, which says whether an item is ours (the table does not hold it).
pub fn standing<G: Game>(t: &Table<G>, deciding: Role, column: usize, against: bool) -> Vec<Standing> {
    standing_rows(t, deciding, column, against).into_iter().map(|(_, s)| s).collect()
}
