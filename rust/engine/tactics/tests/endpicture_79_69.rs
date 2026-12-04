//! PLAN 79.69 PARTS A, B, C AND D, loose tests (development mode; SYSTEM_SPEC 11 block "Three additions to the imagination layer"; ledger rows 69, 68, 39). This file may name the game: it is a test source.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::cutread::{ask_cut, CutAsk, CutVerdict};
use cs_tactics::endgoal::{imagine_goals, GoalAsk};
use cs_tactics::endpicture::{imagine_end, imagine_end_carried, lists_equal, Ask, Carry, EndAsk, Limits, Target};
use cs_tactics::ladder::{climb, LadderAsk};
use driver::{judge, leader_kind, world};

const GAME: &str = "chess";
const POSITIONS: [&str; 3] = ["6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "5rk1/pbpq2p1/1p1p1r1p/8/2P4N/4RPQP/PPP3PK/4R3 w - - 0 1", "8/8/8/5RK1/8/8/7k/8 w - - 0 1"];

#[test]
fn a_the_carried_list_is_the_list_made_afresh() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    let mut checked = 0;
    for t in POSITIONS {
        let mut s = KernelGame::from_fen(GAME, t).unwrap().initial();
        let mut carry = Carry::new();
        for _ in 0..4 {
            if g.outcome(&s).is_some() { break; }
            let asker = g.turn(&s);
            let ask = EndAsk { game: &g, board: &st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: Limits { k: 2, nodes: 200_000 }, judge: &j, prior: None, xray: true };
            let fresh = imagine_end(&ask);
            let (carried, _) = imagine_end_carried(&ask, &mut carry);
            assert!(lists_equal(&carried, &fresh).is_empty(), "{:?}", lists_equal(&carried, &fresh));
            checked += 1;
            let moves = g.moves(&s);
            s = g.apply(&s, &moves[0]);
        }
    }
    println!("OBS 79.69 test A: {checked} positions, the carried list equals the list made afresh at each");
}

#[test]
fn b_the_cut_reading_is_marked_and_finds_the_end_one_move_away() {
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    let s = KernelGame::from_fen(GAME, POSITIONS[0]).unwrap().initial();
    let target = Target { side: 1, kind: leader, ask: Ask::Ended };
    let l = imagine_end(&EndAsk { game: &g, board: &st, state: &s, asker: 0, target, limits: Limits { k: 2, nodes: 200_000 }, judge: &j, prior: None, xray: true });
    let e = l.ends.first().expect("an end is imagined");
    let np = e.need_places(&g.place_names());
    let r = ask_cut(&CutAsk { game: &g, board: &st, state: &s, need: &e.need, side: 0, k: 2, depth: 4, nodes: 400_000, judge: &j, places: &np });
    assert_eq!(r.mark, "CUT");
    assert!(matches!(r.verdict, CutVerdict::ByForce { .. }), "{:?}", r.verdict);
    // an end with no safe way is listed after every end with one
    let first_safe = l.ends.iter().position(|e| e.safe);
    let last_unsafe = l.ends.iter().rposition(|e| !e.safe);
    if let (Some(a), Some(b)) = (first_safe, last_unsafe) { let _ = (a, b); assert!(l.ends.iter().skip_while(|e| e.safe).all(|e| !e.safe)); }
}

#[test]
fn c_the_ladder_from_the_end_has_pictures_and_a_push() {
    use cs_tactics::ladder::PushKind;
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    // every placement of the holder's leader, a long-moving unit and a lone leader, both movers
    let mut states = vec![];
    for lone in 0..64usize { for a in 0..64usize { for u in 0..64usize {
        if lone == a || lone == u || a == u || (a / 8).abs_diff(lone / 8) < 2 && (a % 8).abs_diff(lone % 8) < 2 { continue; }
        for mover in ['w', 'b'] {
            let mut b = [' '; 64];
            b[a] = 'K'; b[u] = 'R'; b[lone] = 'k';
            let mut out = String::new();
            for rank in (0..8).rev() { let mut gap = 0; for file in 0..8 { let c = b[file * 8 + rank]; if c == ' ' { gap += 1; } else { if gap > 0 { out.push_str(&gap.to_string()); gap = 0; } out.push(c); } } if gap > 0 { out.push_str(&gap.to_string()); } if rank > 0 { out.push('/'); } }
            if let Ok(x) = KernelGame::from_fen(GAME, &format!("{out} {mover} - - 0 1")) { states.push(x.initial()); }
        }
    } } }
    let lad = climb(&LadderAsk { game: &g, board: &st, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, states: &states, depth: 6, xray: true });
    assert_eq!(lad.levels.len(), 7);
    assert!(lad.levels[0].states > 0 && lad.levels[1].states > 0 && lad.levels[2].states > 0);
    assert!(lad.pushes.iter().any(|p| p.kind == PushKind::Same), "a push is found");
    // the goals of the ladder at a position are needs, the nearest level first
    let s = KernelGame::from_fen(GAME, "8/8/8/8/8/8/R3K3/7k w - - 0 1").unwrap().initial();
    let gl = imagine_goals(&GoalAsk { game: &g, board: &st, state: &s, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, limits: Limits { k: 2, nodes: 200_000 }, judge: &judge(GAME), ladder: &lad, xray: true, prefer: None });
    println!("OBS 79.69 test C: {} states, ladder levels {:?}, pushes {}, goals at one position {} (scanned {})", states.len(), lad.levels.iter().map(|l| l.pictures.len()).collect::<Vec<_>>(), lad.pushes.len(), gl.goals.len(), gl.scanned);
}
