//! PLAN 79.67 PART C, THE TESTS OF THE LEADER'S SURROUNDINGS (SYSTEM_SPEC 11 "The reasoning about the end is local and free of place"; ledger row 67; piece: tactical reasoner). Constructed positions for the reading; whole listings of three-unit sets for what is
//! concluded. MIRRORS OF LEAN (AGENTS rule 11): `no_queen_mate_in_open` (Ideas/QueenMate.lean) and `kq_mate_on_edge` (Ideas/QueenMateBoard.lean): with the strongest kind the end stands under no open mask and under every mask with an absent place;
//! `no_mate_king_minor` (Ideas/InsufficientMaterial.lean): with one diagonal or one short-moving unit the end stands nowhere. The listing is the game's driver, tactics/examples/surround_print.rs, read here as a module (one copy).
#[path = "../examples/surround_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::surround::{closing, inside, read, toward, Mask, Tally};
use driver::{listing, world};

fn kind(g: &KernelGame, name: &str) -> u8 { g.kind_names().iter().position(|k| k == name).unwrap() as u8 }
fn pic(fen: &str) -> cs_tactics::surround::Picture {
    let (g, st) = world();
    let game = KernelGame::from_fen("chess", fen).unwrap();
    read(&game, &st, &game.initial(), kind(&g, "king")).unwrap()
}
fn dir(name: &str) -> Mask { let (_, st) = world(); 1 << st.directions.iter().position(|d| d == name).unwrap() }

#[test]
fn the_picture_of_constructed_positions() {
    // the end at the edge: three places absent, none free, borne on
    let p = pic("1k1R4/8/1K6/8/8/8/8/8 b - - 0 1");
    assert!(p.ended() && !p.stuck());
    assert_eq!(p.absent, dir("north") | dir("northeast") | dir("northwest"));
    // the same arrangement in the open: borne on, exactly the three places behind are free
    let p = pic("8/8/8/8/8/1k1R4/8/1K6 b - - 0 1");
    assert!(p.borne && !p.ended());
    assert_eq!((p.absent, p.free), (0, dir("north") | dir("northeast") | dir("northwest")));
    // no step and not borne on
    let p = pic("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    assert!(p.stuck() && !p.ended());
    // a unit next to the leader that nothing holds may be taken: the place counts as free
    let p = pic("8/8/8/8/8/1kR5/8/K7 b - - 0 1");
    assert!(p.free & dir("east") != 0);
    // a unit of the leader's own side with a step: the picture alone does not decide
    let p = pic("7k/5Q2/6Kp/8/8/8/8/8 b - - 0 1");
    assert!(p.others && p.free == 0 && !p.ended() && !p.stuck());
    // borne on, another unit stands but has no step that the rules allow: the end
    let p = pic("1k1R4/7p/1K6/8/8/8/8/8 b - - 0 1");
    assert!(!p.others && p.ended());
    // a place its own side holds is closed and said as its own
    let p = pic("1k1R4/1p6/1K6/8/8/8/8/8 b - - 0 1");
    assert!(p.own & dir("south") != 0 && p.free & dir("south") == 0);
}

#[test]
fn the_steps_are_asked_of_the_board_and_not_of_the_games_end() {
    // the rules end this game at once for want of material; the leader's steps are still read
    let (g, st) = world();
    let game = KernelGame::from_fen("chess", "8/8/8/4k3/8/8/8/KN6 b - - 0 1").unwrap();
    assert!(game.outcome(&game.initial()).is_some() && game.moves(&game.initial()).is_empty());
    let p = read(&game, &st, &game.initial(), kind(&g, "king")).unwrap();
    assert_eq!(p.free.count_ones(), 8);
}

#[test]
fn where_the_picture_says_the_end_the_rules_say_the_end_over_a_whole_listing() {
    let (g, st) = world();
    let leader = kind(&g, "king");
    let (mut said, mut rules) = (0u64, 0u64);
    for lone in 0..64usize { for a in 0..64usize { for b in 0..64usize {
        if a == b || a == lone || b == lone { continue; }
        let Ok(game) = KernelGame::from_fen("chess", &driver::text(&[('K', a), ('R', b)], lone)) else { continue };
        let s = game.initial();
        let ended = read(&game, &st, &s, leader).unwrap().ended();
        let lost = game.outcome(&s) == Some(vec![100, 0]);
        assert_eq!(ended, lost, "{}", driver::text(&[('K', a), ('R', b)], lone));
        said += ended as u64; rules += lost as u64;
    } } }
    assert!(said > 0 && said == rules);
}

#[test]
fn the_strongest_kind_alone_ends_only_where_a_place_is_absent_and_the_long_moving_kind_follows_by_inclusion() {
    let (g, st) = world();
    let leader = kind(&g, "king");
    let (q, _, _) = listing(&g, &st, leader, &['K', 'Q']);
    let (r, _, _) = listing(&g, &st, leader, &['K', 'R']);
    for t in [&q, &r] {
        assert!(t.end(0).is_none());                                             // Lean no_queen_mate_in_open
        for (c, _) in t.contexts() { if c != 0 { assert!(t.end(c).is_some()); } }  // Lean kq_mate_on_edge, the other direction read on the listing
    }
    // the join: a long-moving unit's bearing lies inside the strongest kind's, so the open case of the one is the open case of the other
    let bare = KernelGame::from_fen("chess", "8/8/8/8/8/8/8/K6k b - - 0 1").unwrap();
    assert!(inside(&bare, &bare.initial(), 0, kind(&g, "rook"), kind(&g, "queen")));
    assert!(inside(&bare, &bare.initial(), 0, kind(&g, "bishop"), kind(&g, "queen")));
    assert!(!inside(&bare, &bare.initial(), 0, kind(&g, "knight"), kind(&g, "queen")));     // control: not every kind is inside it
    assert!(!inside(&bare, &bare.initial(), 0, kind(&g, "queen"), kind(&g, "rook")));
}

#[test]
fn one_minor_unit_ends_nowhere() {
    let (g, st) = world();
    let leader = kind(&g, "king");
    for c in ['B', 'N'] {
        let (t, _, _) = listing(&g, &st, leader, &['K', c]);
        assert!(t.states > 0);
        for (ctx, _) in t.contexts() { assert!(t.end(ctx).is_none(), "{c} {ctx}"); }   // Lean no_mate_king_minor
    }
}

#[test]
fn the_push_is_among_the_best_failures_and_is_the_end_where_its_places_are_absent() {
    let (g, st) = world();
    let (t, _, _) = listing(&g, &st, kind(&g, "king"), &['K', 'R']);
    let fails = t.least_free(0, true);
    let back = dir("north") | dir("northeast") | dir("northwest");
    assert!(fails.iter().any(|f| f.0 == back));                                    // found, not listed by hand
    let n = st.directions.iter().position(|d| d == "north").unwrap();
    assert_eq!(toward(&st, back), vec![n]);                                         // every step of it goes toward one end
    assert!(toward(&st, dir("north") | dir("south")).is_empty());                  // control: a two-sided set goes nowhere
    assert!(toward(&st, 0).is_empty());
    let ctx = t.contexts();
    let under = closing(&ctx, back);
    assert_eq!(under.len(), 3);                                                    // one edge and its two corners
    for c in under { assert!(t.end(c).is_some()); }
    assert!(closing(&ctx, dir("north") | dir("south")).is_empty());                // control: no mask of this board has both absent
    // one-sided best failures are four, one a side; the others are not one-sided
    assert_eq!(fails.iter().filter(|f| !toward(&st, f.0).is_empty()).count(), 4);
}

#[test]
fn a_tally_merges_and_keeps_states_with_another_units_step_apart() {
    let mut a = Tally::new();
    let mut b = Tally::new();
    a.add(&pic("1k1R4/8/1K6/8/8/8/8/8 b - - 0 1"), 1);
    b.add(&pic("7k/5Q2/6Kp/8/8/8/8/8 b - - 0 1"), 2);
    b.add(&pic("8/8/8/8/8/1k1R4/8/1K6 b - - 0 1"), 3);
    a.merge(b);
    assert_eq!((a.states, a.others), (3, 1));
    assert_eq!(a.end(dir("north") | dir("northeast") | dir("northwest")), Some(1));
    assert_eq!(a.end(0), None);
    assert_eq!(a.least_free(0, true).len(), 1);
}
