//! PLAN 79.75 STEP 5 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", "The working memory is kept true by events"; ledger rows 78, 80, 82): THE TEST THAT THE MEMORY IS RIGHT. Down lines of generated games of two games, at every ply, the analysis with the memory CARRIED (the move a `step` of the memory, only the marked entries read again) equals
//! a FRESH analysis (an empty memory): the verdict and the plan of every root. The differences are counted and must be none; the entries read again are printed beside the entries a fresh analysis reads, as OBS lines. This file may name the game: it is a test source. The two games are the first and
//! its antichess variant (the same units, captures forced, another end). Untested (debt): the two-step means are not kept in the memory (they are made again each time); a line longer than the plies below.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_base::logic::Formula;
use cs_game::graph::Static;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::{Game, Role};
use cs_rep::lemma::Lit;
use cs_rep::working::WorkingMemory;
use cs_tactics::subgoal::{analyse, change_of, HOPEFUL_PRIORITY, Goal, Limits, Stake};
use cs_tactics::ledger::Worth;
use driver::{judge, ROOT};

/// The world of a game of the family: its description, its static graph (the profile texts are chess's).
fn world_of(name: &str) -> (KernelGame, Static) {
    let g = KernelGame::new(name, 518).unwrap();
    // the board's geometry is the first game's (the variant changes the rules of moving and ending, not the board)
    let text = std::fs::read_to_string(format!("{ROOT}/chess.gdl")).unwrap();
    let steps = g.steps(&text, &["diagonal_of".to_string(), "step".to_string()], &[("square".to_string(), vec!["file".to_string(), "rank".to_string()])]).unwrap();
    let mut st = Static::new(&steps, &cs_rep::names::Names::new(g.place_names().into_owned(), g.kind_names(), g.roles())).unwrap();
    // the static profile is learned from the first game's positions (the board's geometry does not change)
    let gc = KernelGame::new("chess", 518).unwrap();
    for t in driver::PROFILE_TEXTS {
        let s = KernelGame::from_fen("chess", t).unwrap().initial();
        let p = st.position(&gc, &s);
        st.learn(&p);
    }
    (g, st)
}

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

/// The roots at a position for the side to move: the places of up to three units of the other side borne on (one root each), and the first two together (an 'and').
fn roots_of(g: &KernelGame, s: &<KernelGame as Game>::State, side: Role) -> Vec<Goal> {
    let (roles, places) = (g.roles(), g.place_names());
    let mut theirs: Vec<u16> = g.cells(s).into_iter().filter(|c| c.0 != side).map(|c| c.2).collect();
    theirs.sort();
    theirs.truncate(3);
    let row = |p: u16, i: usize| Lit::pos("bear", &[roles[side].as_str(), format!("?k{i}").as_str(), format!("?p{i}").as_str(), places[p as usize].as_str()]);
    let mut out: Vec<Goal> = theirs.iter().enumerate().map(|(i, &p)| Goal::new(side, row(p, 0)).staking(Stake::Worth(1 + i as i64))).collect();
    if theirs.len() >= 2 { out.push(Goal::says(side, Formula::And(vec![Formula::Lit(row(theirs[0], 0)), Formula::Lit(row(theirs[1], 1))]))); }
    out
}

fn run_game(game: &str, lines: usize, plies: usize, seed: u64) {
    let (g, st) = world_of(game);
    let j: Worth = judge("chess");
    let mut rng = Rng(seed);
    let lim = Limits::new(2, 400);
    let (mut analyses, mut diffs) = (0u64, 0u64);
    let (mut c_lists, mut c_means, mut c_re, mut f_lists, mut f_means) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut c_held, mut c_marked) = (0u64, 0u64);
    for line in 0..lines {
        let mut s = KernelGame::from_fen(game, if game == "chess" { "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" } else { "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1" }).unwrap().initial();
        let mut mem = WorkingMemory::new();
        let mut depth = 0;
        for ply in 0..plies {
            let Some(side) = g.mover(&s) else { break };
            if g.outcome(&s).is_some() { break; }
            let roots = roots_of(&g, &s, side);
            let carried = analyse(&g, &st, &s, side, &roots, &HOPEFUL_PRIORITY, &j, lim, &mut mem, None);
            let fresh = analyse(&g, &st, &s, side, &roots, &HOPEFUL_PRIORITY, &j, lim, &mut WorkingMemory::new(), None);
            analyses += 1;
            for (r, (a, b)) in carried.shown.iter().zip(fresh.shown.iter()).enumerate() {
                if a.verdict != b.verdict || a.plan != b.plan {
                    diffs += 1;
                    if diffs <= 2 { let (p, k, rl) = (g.place_names(), g.kind_names(), g.roles()); println!("OBS 79.75 5 position {}; carried:\n{}fresh:\n{}", g.fen(&s), cs_tactics::subgoal::render(a, &p, &k, &rl, 40), cs_tactics::subgoal::render(b, &p, &k, &rl, 40)); }
                    if diffs <= 5 { println!("OBS 79.75 5 DIFFERENCE {game} line {line} ply {ply} root {r}: carried {:?} {:?}; fresh {:?} {:?}", a.verdict, a.plan, b.verdict, b.plan); }
                }
            }
            c_lists += carried.read.lists; c_means += carried.read.means_read; c_re += carried.read.reread; c_held += carried.read.held + carried.read.means_held;
            f_lists += fresh.read.lists; f_means += fresh.read.means_read;
            c_marked += mem.marked_ids().len() as u64;
            // the move: a random legal move, a step of the memory beside the game's
            let moves = g.moves(&s);
            if moves.is_empty() { break; }
            let m = &moves[(rng.next() % moves.len() as u64) as usize];
            let s2 = g.apply(&s, m);
            mem.step(change_of(&g, &st, &s, &s2));
            depth += 1;
            s = s2;
        }
        for _ in 0..depth { mem.back(); }
    }
    println!("OBS 79.75 5 {game}: {lines} lines, {analyses} analyses, {diffs} differences (verdict or plan of a root, carried against fresh)");
    println!("OBS 79.75 5 {game}: lists read: carried {c_lists}, fresh {f_lists}; means read: carried {c_means}, fresh {f_means}; marked entries read again by the carried: {c_re}; held without reading: {c_held}; entries marked after a move, summed: {c_marked}");
    assert_eq!(diffs, 0, "the memory carried equals a fresh analysis");
}

#[test]
fn the_memory_carried_down_lines_equals_a_fresh_analysis_first_game() { run_game("chess", 100, 14, 0x9E3779B97F4A7C15); }

#[test]
fn the_memory_carried_down_lines_equals_a_fresh_analysis_second_game_antichess() { run_game("antichess", 100, 14, 0xD1B54A32D192ED03); }
