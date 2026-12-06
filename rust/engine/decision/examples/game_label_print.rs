//! PLAN 79.91 STEP 4, THE IN-GAME LABEL ON ONE GAME (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (6) and "A proposer of sub-goals and a searcher that verifies them", the two labels; ledger rows 96, 95, 86; piece: tactical reasoner). A printing driver: it reads ONE game from a fixture (never a data directory) and writes the rows of `shell::label_in_game`. It names the game (allowed in an example driver). It needs no searcher: the proposer proposes at each position of the game and the formula of a proposal is asked of the positions actually reached after it.
//! INTERFACE.
//!   cargo run --release -p cs_decision --example game_label_print -- <fixture> [--rows <file>] [--k N]
//!   The fixture is two lines: the start position as text (our side to move), then the moves played, each the from-place then the to-place, ours and the other side's in turn (a short list: a game of a few own moves).
//!   `label_game(game, board, judge, leader, start, moves, k) -> Vec<(usize, Row)>`   for each own move (counted from 1) the rows of the proposals made at its position, each labelled `InGame { had, after_single_moves }` by the positions reached after it (`reached[0]` is one single move later).
//! Every number is an OBS line: the rows written.
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
pub mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::drive::{goal_at, EndInstances};
use cs_tactics::limits::END_NODES;
use cs_tactics::subgoal::shell::{label_in_game, At, Proposer, Row};
use driver::{judge, leader_kind, world, GAME};

/// The rows of one game: the proposals at each of our positions (the end of their leader, `EndInstances`), labelled by what the moves played reached.
pub fn label_game(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, j: &cs_tactics::ledger::Worth, leader: u8, start: &str, moves: &[&str], k: u32) -> Result<Vec<(usize, Row)>, String> {
    let names = g.place_names();
    let place = |t: &str| names.iter().position(|x| x == t).map(|p| p as u16).ok_or(format!("no place {t}"));
    let mut s = KernelGame::from_fen(GAME, start)?.initial();
    let mut positions = vec![s.clone()];
    for m in moves {
        if m.len() < 4 { return Err(format!("a move is two places: {m}")); }
        let (f, t) = (place(&m[..2])?, place(&m[2..4])?);
        let mv = g.find_step(&s, f, t).ok_or(format!("{m} is not a legal move"))?;
        s = g.apply(&s, &mv);
        positions.push(s.clone());
    }
    let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| goal_at(m, g, st, j, 0, leader, x, left, END_NODES);
    let proposer = EndInstances::<KernelGame, cs_tactics::ledger::Worth>::made(&make);
    let mut out = vec![];
    for i in (0..positions.len()).step_by(2) {
        if g.outcome(&positions[i]).is_some() { break; }
        let at = At { g, board: st, judge: j, state: &positions[i], side: 0, left: k };
        let tops = Proposer::<'_, KernelGame, cs_tactics::ledger::Worth>::top(&proposer, &at, &mut cs_rep::working::WorkingMemory::new());
        let proposed: Vec<_> = tops.iter().flat_map(|p| p.proposed()).collect();
        for row in label_in_game(g, st, &proposed, &positions[i + 1..]) { out.push((i / 2 + 1, row)); }
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(file) = args.first() else { eprintln!("usage: game_label_print <fixture> [--rows <file>] [--k N]"); return };
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let k: u32 = flag("--k").and_then(|x| x.parse().ok()).unwrap_or(3);
    let text = std::fs::read_to_string(file).expect("the fixture");
    let mut lines = text.lines();
    let start = lines.next().expect("the start position");
    let moves: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let rows = label_game(&g, &st, &judge(GAME), leader, start, &moves, k).expect("the game is read");
    let mut sink = flag("--rows").map(|p| std::fs::File::create(p).expect("the rows file"));
    for (own, row) in &rows {
        println!("OBS 79.91 own move {own}: {}", row.line());
        if let Some(f) = sink.as_mut() { use std::io::Write; writeln!(f, "{{\"own_move\":{own},\"row\":{}}}", row.line()).unwrap(); }
    }
    println!("OBS 79.91 {} rows over {} moves of one game; had: {}", rows.len(), moves.len(), rows.iter().filter(|(_, r)| matches!(r.label, cs_tactics::subgoal::shell::Label::InGame { had: true, .. })).count());
}
