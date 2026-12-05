//! PLAN 79.66 PART E (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in", (v); ledger rows 66, 65; piece: the wake): THE DOOR ON. Tests: with no frames given the decision is what it was (the door absent against an empty list of frames: the same move, value, depth, nodes, names and set held equal, a log that says nothing of
//! imagining); with frames given the wake makes needs at the position it decides, the first moves of their ways are named first and the log says what was made and asked, a frame that holds now names its first move, and the search's value at its finished depth is the value it has with the names left out (an order, never a value);
//! the share of the clock is kept (a share of nought asks no need and says so). This file may name the game: it is a test source.
use cs_decision::memory::{Parts, WakeMemory};
use cs_decision::need_door::ImagineDoor;
use cs_decision::threat_verdict::Record;
use cs_decision::wake::{decide, Pieces, WakeInputs, WakeParams};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::names::Names;
use cs_tactics::form;
use cs_tactics::imagine::{FrameFile, Kit};
use cs_tactics::ledger::Worth;
use cs_tactics::sheet::base_graph::Static;
use std::collections::HashMap;
use std::sync::Arc;

fn world() -> (KernelGame, Static) {
    let g = KernelGame::new("chess", 518).unwrap();
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../rules/chess.gdl")).unwrap();
    let steps = g.steps(&text, &["diagonal_of".to_string(), "step".to_string()], &[("square".to_string(), vec!["file".to_string(), "rank".to_string()])]).unwrap();
    let mut st = Static::new(&steps, &Names::new(g.place_names().into_owned(), g.kind_names(), g.roles())).unwrap();
    for fen in ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 2 3", "6k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"] {
        let s = KernelGame::from_fen("chess", fen).unwrap().initial();
        let p = st.position(&g, &s);
        st.learn(&p);
    }
    (g, st)
}
fn table() -> HashMap<String, i64> { [("p", 475), ("n", 1216), ("b", 1301), ("r", 1945), ("q", 3583)].iter().map(|(k, v)| (k.to_string(), *v)).collect() }
fn judge() -> Worth { Worth { name: "human".into(), table: table(), ours_first: false } }
fn state(fen: &str) -> <KernelGame as Game>::State { KernelGame::from_fen("chess", fen).unwrap().initial() }

fn door(g: &KernelGame, st: &Static, share: f64, empty: bool) -> ImagineDoor {
    let file = FrameFile::from_text(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../tactics/tests/fixtures/frames_79_66.json")).unwrap()).unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let sym = form::symmetries(g, st.board(), &state(file.bare.as_ref().unwrap()));
    let kit = Kit::new(st.board(), &names, sym);
    ImagineDoor { frames: Arc::new(if empty { vec![] } else { file.frames }), kit: Arc::new(kit), names: Arc::new(names), steps: 200_000, share, k: 2, nodes: 5_000, depth: 4, strict: true }
}

fn params(g: &KernelGame, imagine: Option<ImagineDoor>) -> WakeParams {
    let goal = g.kind_names().iter().position(|x| x == "king").map(|i| i as u8);
    let wm = WakeMemory::given(Parts { record: Some(Record { worth: table(), half: HashMap::new() }), ..Default::default() }, None);
    WakeParams { seconds: 600.0, depth: 3, pieces: Pieces { threats: true, goals: true, direct_names: true, ..Pieces::old_player() }, places: vec![], inputs: WakeInputs { memory: wm, goal, budget: 4, imagine, ..WakeInputs::default() } }
}

const KNIGHT_FAR: &str = "4k3/8/8/3p4/8/8/8/1N2K3 w - - 0 1";
const KNIGHT_NOW: &str = "4k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1";

#[test]
fn with_no_frames_given_the_decision_is_what_it_was() {
    let (g, st) = world();
    let j = judge();
    let (mut n, mut same) = (0, 0);
    for fen in [KNIGHT_FAR, KNIGHT_NOW, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 2 3", "6k1/8/8/8/8/8/5PPP/6K1 w - - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"] {
        let s = state(fen);
        let a = decide(&st, &g, &s, &[], &j, &params(&g, None));
        let b = decide(&st, &g, &s, &[], &j, &params(&g, Some(door(&g, &st, 0.3, true))));
        n += 1;
        if (&a.mv, a.value, a.depth, a.nodes, &a.named_mine, &a.equal) == (&b.mv, b.value, b.depth, b.nodes, &b.named_mine, &b.equal) { same += 1; }
        assert_eq!((&a.mv, a.value, a.depth, a.nodes, &a.named_mine, &a.equal), (&b.mv, b.value, b.depth, b.nodes, &b.named_mine, &b.equal), "an empty list of frames changes the decision at {fen}");
        assert!(a.log.needs.is_empty() && a.log.imagined.is_none() && a.log.to_json().get("imagined").is_none(), "the log says nothing of imagining when none is given");
    }
    println!("OBS 79.66 E with no frames given (the door absent against the door with an empty list): {same} of {n} decisions the same (move, value, depth, nodes, names, set held equal)");
}

#[test]
fn frames_given_make_needs_at_the_position_name_first_moves_first_and_leave_the_value_alone() {
    let (g, st) = world();
    let j = judge();
    let s = state(KNIGHT_FAR);
    let plain = decide(&st, &g, &s, &[], &j, &params(&g, None));
    let given = decide(&st, &g, &s, &[], &j, &params(&g, Some(door(&g, &st, 0.3, false))));
    let il = given.log.imagined.as_ref().expect("the imagining is in the log");
    println!("OBS 79.66 E knight far: made {}, holds now {}, asked {}, unasked by the clock {}, steps {}, nodes {}; names first {:?}; value {} (without the door {}), depth {} ({}), move {:?} ({:?})", il.made, il.holds_now, il.asked, il.unasked_clock, il.steps, il.nodes, given.named_mine.iter().take(4).collect::<Vec<_>>(), given.value, plain.value, given.depth, plain.depth, given.mv, plain.mv);
    assert!(il.made >= 1 && il.asked >= 1 && il.frames == 6);
    assert_eq!(given.named_mine.first().map(|x| x.as_str()), Some("b1c3"), "the knight move that brings the unit to bear is first: {:?}", given.named_mine);
    assert!(given.log.needs.iter().any(|n| n.frame.ends_with("299488dc2472d830") && n.verdict != "skipped" && !n.named.is_empty()));
    assert_eq!((given.value, given.depth), (plain.value, plain.depth), "the door changed the value or the depth: an order, never a value");
}

#[test]
fn a_frame_that_holds_now_names_its_first_move_first() {
    let (g, st) = world();
    let j = judge();
    let s = state(KNIGHT_NOW);
    let given = decide(&st, &g, &s, &[], &j, &params(&g, Some(door(&g, &st, 0.3, false))));
    let il = given.log.imagined.as_ref().unwrap();
    println!("OBS 79.66 E knight bears: holds now {}, names first {:?}, move {:?}", il.holds_now, given.named_mine.iter().take(3).collect::<Vec<_>>(), given.mv);
    assert!(il.holds_now >= 1);
    assert_eq!(given.named_mine.first().map(|x| x.as_str()), Some("c3d5"));
    assert!(given.log.needs.iter().any(|n| n.verdict == "holds_now" && n.named == vec!["c3d5".to_string()]));
}

#[test]
fn the_strict_door_names_nothing_for_a_guarded_target_and_the_move_for_an_unguarded_one() {
    let (g, st) = world();
    let j = judge();
    // the pawn on d5 is guarded by the pawn on e6: the form's absent part is false, the knight move would name a frame that cannot stand
    let guarded = "4k3/8/4p3/3p4/8/8/8/1N2K3 w - - 0 1";
    let mut counts = vec![];
    for (fen, want) in [(KNIGHT_FAR, true), (guarded, false)] {
        let s = state(fen);
        let d = decide(&st, &g, &s, &[], &j, &params(&g, Some(door(&g, &st, 0.3, false))));
        let knight_frame_names: Vec<String> = d.log.needs.iter().filter(|n| n.frame.ends_with("299488dc2472d830")).flat_map(|n| n.named.clone()).collect();
        let il = d.log.imagined.as_ref().unwrap();
        println!("OBS 79.66 E addendum strict at {fen}: the knight frame names {knight_frame_names:?}; made {}, passing {}, skipped {} (no way {}, left out {}, absent {}, price {}), cannot arrive unnamed {}", il.made, il.passing, il.skipped, il.no_way, il.fail_left_out, il.fail_absent, il.fail_price, il.cannot_unnamed);
        assert_eq!(knight_frame_names.contains(&"b1c3".to_string()), want, "{fen}: {knight_frame_names:?}");
        counts.push(il.skipped);
        // the first version, one field away, names it in both
        let mut loose = door(&g, &st, 0.3, false);
        loose.strict = false;
        let d2 = decide(&st, &g, &s, &[], &j, &params(&g, Some(loose)));
        let names2: Vec<String> = d2.log.needs.iter().filter(|n| n.frame.ends_with("299488dc2472d830")).flat_map(|n| n.named.clone()).collect();
        assert!(names2.contains(&"b1c3".to_string()), "the loose door names the move at {fen}: {names2:?}");
        assert_eq!((d2.log.imagined.as_ref().unwrap().skipped, d2.log.imagined.as_ref().unwrap().passing), (0, 0));
    }
    assert!(counts[1] > counts[0], "more needs are skipped at the guarded target: {counts:?}");
}

#[test]
fn a_share_of_nought_asks_no_need_and_says_so() {
    let (g, st) = world();
    let j = judge();
    let s = state(KNIGHT_FAR);
    let plain = decide(&st, &g, &s, &[], &j, &params(&g, None));
    let given = decide(&st, &g, &s, &[], &j, &params(&g, Some(door(&g, &st, 0.0, false))));
    let il = given.log.imagined.as_ref().unwrap();
    // the imagining is on the same clock: with no share it stops before the first frame and says so
    assert!(il.made == 0 && il.asked == 0 && il.cut && il.unread == il.frames, "{il:?}");
    assert!(given.log.needs.iter().all(|n| n.verdict == "unasked" || n.verdict == "holds_now"));
    assert_eq!((&given.mv, given.value, given.depth), (&plain.mv, plain.value, plain.depth));
}
