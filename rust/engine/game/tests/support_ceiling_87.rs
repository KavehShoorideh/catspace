//! PLAN 87 STAGE 0, A MEASURE BEFORE A BUILD (SYSTEM_SPEC 11 "The support filter", "A divergence found and named"; 9 "WHAT A FACT BOUND TO IS HANDED TO THE READER" (iii); ledger rows 57, 58, 140; piece: rules).
//! THE QUESTION. Kaveh 2026-12-15 ("Do it"): bring "the rules say what they read" onto the engine's path, so that an answer of the search held with what it read is asked again only when a move touches that.
//! Before the build, the best it could give, read on the test path where the rules already tell what they read (`Described`, plan 79.58): any answer of a search at a position reads at least the list of the allowed moves of the side
//! to act there. So the share of moves that leave that whole list's support untouched is a CEILING on how often a held answer could be kept. Read here, with the cost of one question beside the kernel's.
//! AT EACH POSITION P of real games (the side `me` to act): the base is P with the turn passed (the other side to act; none where the rules give no pass). The support of each unit of the other side is asked there. For each
//! move of `me`: by the ROW RULE (`AllowedSupport::reads_differ`, with the stamps of the fluents read whole) is the unit's answer touched; is the whole list touched; and the answer asked again, so that an untouched unit whose
//! rows differ is counted (the rule is sound where that count is 0).
//! Env: CY_LABELS (the labelled games, one a line: name, tab, the moves), CY_GAMES (default 40). This file names a game on purpose (a test file may).
mod described;
mod translated_common;
mod variants_common;
use cs_game::keeper::Allowing;
use cs_game::placed::Placed;
use cs_game::Game;
use described::Described;
use translated_common::*;
use variants_common::kernel;

include!("generated_placed/chess_reads.rs");
impl_tr!(placed_chess_reads, reads);

#[test]
#[ignore]
fn the_ceiling_of_an_answer_held_with_what_it_read() {
    let text = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap();
    let games: usize = std::env::var("CY_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let k = kernel("chess");
    let d = Described::new(kernel("chess"), <placed_chess_reads::Game as Tr>::make());
    let t_all = std::time::Instant::now();
    let (mut positions, mut no_pass, mut moves_n, mut list_kept, mut units, mut unit_kept, mut unsound, mut all_n) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut list_kept_rows, mut unit_kept_rows, mut wholes_n) = (0u64, 0u64, 0u64);
    let (mut s_ask, mut asks, mut s_kernel, mut kernel_n, mut reads_n, mut places_n) = (0.0f64, 0u64, 0.0f64, 0u64, 0u64, 0u64);
    for line in text.lines().take(games) {
        let mut s = k.initial();
        for name in line.split('\t').nth(1).unwrap_or("").split(' ').filter(|x| !x.is_empty()) {
            if k.outcome(&s).is_some() { break; }
            let legal = k.moves(&s);
            // the measure at this position
            positions += 1;
            match k.pass(&s).filter(|b| k.mover(b).is_some() && k.outcome(b).is_none()) {
                None => no_pass += 1,
                Some(base) => {
                    let them = k.mover(&base).unwrap();
                    let mut cells = d.cells(&base); cells.sort();
                    let t = std::time::Instant::now();
                    let held: Vec<_> = cells.iter().filter(|c| c.0 == them).map(|c| (*c, d.allowed_with_support(&base, c.0, c.1, c.2))).collect();
                    s_ask += t.elapsed().as_secs_f64(); asks += held.len() as u64;
                    let t = std::time::Instant::now(); std::hint::black_box(k.moves(&base)); s_kernel += t.elapsed().as_secs_f64(); kernel_n += 1;
                    for (_, (_, sup)) in &held { reads_n += sup.reads.len() as u64; places_n += sup.places.len() as u64; if sup.all { all_n += 1; } wholes_n += sup.wholes.len() as u64; }
                    for m in &legal {
                        let after = k.apply(&s, m);
                        if k.outcome(&after).is_some() { continue; }
                        let mut now = d.cells(&after); now.sort();
                        moves_n += 1;
                        let (mut whole, mut whole_rows) = (true, true);
                        for (key, (rows, sup)) in &held {
                            if !now.contains(key) { whole = false; whole_rows = false; continue; }      // the unit was taken: its rows are gone
                            units += 1;
                            let by_rows = sup.all || sup.reads_differ(&cells, &now);
                            if by_rows { whole_rows = false; } else { unit_kept_rows += 1; }
                            let touched = by_rows || sup.wholes.iter().any(|&(f, h)| d.whole_stamp(&after, f) != h);
                            if touched { whole = false; continue; }
                            unit_kept += 1;
                            if &d.allowed_with_support(&after, key.0, key.1, key.2).0 != rows { unsound += 1; }
                        }
                        if whole { list_kept += 1; }
                        if whole_rows { list_kept_rows += 1; }
                    }
                }
            }
            let Some(m) = legal.iter().find(|m| k.move_name(&s, m) == name) else { break };
            s = k.apply(&s, m);
        }
    }
    println!("OBS 87 ceiling: {positions} positions of {games} games, {no_pass} with no pass (left out); {moves_n} moves read");
    println!("OBS 87 ceiling: the whole list of the other side's allowed moves is untouched by {list_kept} of {moves_n} moves ({:.4}): the most an answer of a search held with what it read could be kept", list_kept as f64 / moves_n.max(1) as f64);
    println!("OBS 87 ceiling: unit by unit, the allowed rows of a unit are untouched at {unit_kept} of {units} pairs of a unit and a move ({:.4}); untouched and yet other rows {unsound} (the row rule is sound where this is 0); a support holds {:.1} reads over {:.1} places; supports with no bound {all_n}",
        unit_kept as f64 / units.max(1) as f64, reads_n as f64 / asks.max(1) as f64, places_n as f64 / asks.max(1) as f64);
    println!("OBS 87 ceiling: by the reads of the units alone (the fluents read whole left out: {:.1} a support): the whole list untouched by {list_kept_rows} of {moves_n} moves ({:.4}); a unit's rows at {unit_kept_rows} of {units} pairs ({:.4})", wholes_n as f64 / asks.max(1) as f64, list_kept_rows as f64 / moves_n.max(1) as f64, unit_kept_rows as f64 / units.max(1) as f64);
    println!("OBS 87 ceiling: one question of the rules for one unit with what it read: {:.1} microseconds ({asks} questions); the kernel's whole list of moves at the same position: {:.2} microseconds; whole run {:.1} s on one thread",
        1e6 * s_ask / asks.max(1) as f64, 1e6 * s_kernel / kernel_n.max(1) as f64, t_all.elapsed().as_secs_f64());
}
