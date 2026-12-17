//! PLAN 88 stage W (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145). THE STANDARD PRINTED RECORD OF A DECISION, plain lines: the move played and why it stopped, the
//! positions spent, each item (its side as "ours" or "theirs", its goal, its producer, its line by `Game::move_name`, its stake), each move with its range, its spread and the cells of its
//! column that take part, and the trace in order. No published method: a record.
//! The deciding side is the side to move at `s` (as `decide` requires). A line is named as the doors word it, in order of play from `s`: the other side passes before the first move
//! where the item is theirs; between moves, where the next move of the line is a legal move of the side to move, it is played there (a line that holds the other side's replies, as the
//! kind `ends` posts since plan 88 stage S2), else the side to move passes before it (a line of the item's side's own moves only, as a search by order posts it); where the game gives
//! no pass, the moves are named where they stand. An item found under one first move (`Item::under`, plan 88 stage S2b) is named from the position after that move, and its record
//! line says "under" that move. A move under which a producer had not finished reading when the decision stopped (`Decision::unread`; plan 88, the repair of the unread
//! column) ends its line with " ; unread: " and those producers' names; a step of a producer under one move says "under" that move in the trace. It reads no position
//! beyond those of the lines and decides nothing.
use crate::doors::{Decision, Did, Item};
use crate::table;
use cs_game::Game;
use std::fmt::Write;

/// The names of an item's line (see the head comment), joined by a space. Public for the learning's log of decisions (plan 88 stage L).
pub fn line_names<G: Game>(g: &G, s: &G::State, it: &Item<G>) -> String {
    let to_side = |x: G::State| -> G::State { if g.outcome(&x).is_none() && g.turn(&x) != it.side { g.pass(&x).unwrap_or(x) } else { x } };
    // an item found under one first move is played from the position after it (plan 88 stage S2b)
    let mut cur = to_side(match &it.under { Some(u) => g.apply(s, u), None => s.clone() });
    let mut names = vec![];
    for (k, m) in it.line.iter().enumerate() {
        names.push(g.move_name(&cur, m));
        if let Some(next) = it.line.get(k + 1) {
            let x = g.apply(&cur, m);
            // the next move played where it stands where it is legal there (a reply of the other side), else after a pass (plan 88 stage S2)
            cur = if g.moves(&x).contains(next) { x } else { to_side(x) };
        }
    }
    names.join(" ")
}

/// The record (see the head comment).
pub fn record<G: Game>(g: &G, s: &G::State, d: &Decision<G>) -> String {
    let deciding = g.turn(s);
    let t = &d.table;
    let name_of = |j: usize| -> String { t.moves.get(j).map(|m| g.move_name(s, m)).unwrap_or_else(|| format!("column {j}")) };
    let mut out = String::new();
    let _ = writeln!(out, "played {} ; stopped: {:?} ; positions spent: {}", g.move_name(s, &d.played), d.stop, d.spent);
    let _ = writeln!(out, "items: {}", t.items.len());
    for it in &t.items {
        let side = if it.side == deciding { "ours" } else { "theirs" };
        let stake = it.stake.map_or("-".to_string(), |x| format!("{x:+.3}"));
        let under = it.under.as_ref().map_or(String::new(), |u| format!(" under {}", g.move_name(s, u)));
        let _ = writeln!(out, "  #{} {} goal {} from {}{} line {} stake {}", it.id, side, it.goal, it.from, under, line_names(g, s, it), stake);
    }
    let _ = writeln!(out, "moves: {}", t.moves.len());
    for j in 0..t.moves.len() {
        let (r, w) = (d.ranges.get(j), d.spreads.get(j));
        let range = r.map_or("-".to_string(), |r| format!("[{:.3}, {:.3}]", r.low, r.high));
        let spread = w.map_or("-".to_string(), |w| format!("win {:.3} draw {:.3} loss {:.3}", w.win, w.draw, w.loss));
        let cells: Vec<String> = t.items.iter().enumerate().filter(|(i, _)| table::takes_part(&t.cells[*i][j]))
            .map(|(i, it)| { let a = &t.cells[i][j]; format!("#{} [{:.0}, {:.0}] {:?} {}", it.id, a.low, a.high, a.how, a.spent) }).collect();
        // the producers not finished reading under this move when the decision stopped (plan 88, the repair of the unread column), where there are any
        let unread = d.unread.get(j).filter(|u| !u.is_empty()).map_or(String::new(), |u| format!(" ; unread: {}", u.join(", ")));
        let _ = writeln!(out, "  {} range {} spread {} cells: {}{}", name_of(j), range, spread, if cells.is_empty() { "-".to_string() } else { cells.join("; ") }, unread);
    }
    let _ = writeln!(out, "trace: {}", d.trace.len());
    for did in &d.trace {
        let line = match did {
            Did::Produced { who, items, spent, under } => format!("produced by {who}{}: {items} items, {spent} positions", under.map_or(String::new(), |j| format!(" under {}", name_of(j)))),
            Did::Asked { item, column, answer } => format!("asked #{item} under {}: [{:.0}, {:.0}] {:?}, {} positions", name_of(*column), answer.low, answer.high, answer.how, answer.spent),
            Did::Held { column, at } => format!("held {} at {} positions", name_of(*column), at),
        };
        let _ = writeln!(out, "  {line}");
    }
    out
}
