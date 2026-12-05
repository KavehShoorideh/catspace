//! PLAN 79.65 PART F (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (v); SYSTEM_SPEC 8 rules of entry; AGENTS rule 7; ledger rows 65, 50; piece: the wake): THE WAKE'S DOOR FOR NEEDS. Tests: with no need given the decision is what it was (the same move, value, depth, nodes, names and set held equal, and a log that
//! says nothing of needs), whether the door is absent or given an empty list; with a need given the first moves of its ways are named FIRST to the search and the need is in the log with its answer and cause, and the search's value at the finished depth is the value it has with the names left out (an order, never a
//! value); a need of the other side, or one not well formed at the position, names nothing and is logged skipped. This file may name the game: it is a test source.
use cs_decision::memory::{Parts, WakeMemory};
use cs_decision::need_door::NeedDoor;
use cs_decision::threat_verdict::Record;
use cs_decision::wake::{decide, Pieces, WakeInputs, WakeParams};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::Lit;
use cs_tactics::ledger::Worth;
use cs_tactics::need::Need;
use cs_tactics::sheet::base_graph::Static;
use cs_tactics::sheet::Names;
use std::collections::HashMap;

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

fn params(g: &KernelGame, needs: Option<NeedDoor>) -> WakeParams {
    let goal = g.kind_names().iter().position(|x| x == "king").map(|i| i as u8);
    let wm = WakeMemory::given(Parts { record: Some(Record { worth: table(), half: HashMap::new() }), ..Default::default() }, None);
    WakeParams { seconds: 600.0, depth: 3, pieces: Pieces { threats: true, goals: true, direct_names: true, ..Pieces::old_player() }, places: vec![], inputs: WakeInputs { memory: wm, goal, budget: 4, needs, ..WakeInputs::default() } }
}

/// The need of the first hand case of the plan: a rook of white on the place that skewers.
fn skewer_need() -> Need {
    Need { id: "skewer".into(), side: "white".into(), open: vec![], rises: None, frame: None, served: None, outcome: Some("the king on the file must leave it and the rook behind it is taken".into()),
           met: vec![Lit::pos("unit", &["black", "king", "g4"]), Lit::pos("unit", &["black", "rook", "g1"])], unmet: vec![Lit::pos("unit", &["white", "rook", "g8"])], read: vec!["unit".into()] }
}
const SKEWER: &str = "R7/8/8/8/6k1/8/1K6/6r1 w - - 0 1";
const SKEWER_TWO: &str = "8/1R6/8/8/6k1/8/1K6/6r1 w - - 0 1";

#[test]
fn with_no_need_given_the_decision_is_what_it_was() {
    let (g, st) = world();
    let j = judge();
    let (mut n, mut same) = (0, 0);
    for fen in [SKEWER, SKEWER_TWO, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 2 3", "6k1/8/8/8/8/8/5PPP/6K1 w - - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"] {
        let s = state(fen);
        let a = decide(&st, &g, &s, &[], &j, &params(&g, None));
        let b = decide(&st, &g, &s, &[], &j, &params(&g, Some(NeedDoor { needs: vec![], k: 2, nodes: 5_000, depth: 4 })));
        n += 1;
        if (&a.mv, a.value, a.depth, a.nodes, &a.named_mine, &a.equal) == (&b.mv, b.value, b.depth, b.nodes, &b.named_mine, &b.equal) { same += 1; }
        assert_eq!((&a.mv, a.value, a.depth, a.nodes, &a.named_mine, &a.equal), (&b.mv, b.value, b.depth, b.nodes, &b.named_mine, &b.equal), "an empty door changes the decision at {fen}");
        assert!(a.log.needs.is_empty() && b.log.needs.is_empty());
        assert!(a.log.to_json().get("needs").is_none(), "the log says nothing of needs when none is given");
    }
    println!("OBS 79.65 F with no need given (the door absent against the door with an empty list): {same} of {n} decisions the same (move, value, depth, nodes, names, set held equal), the log with no needs");
}

#[test]
fn a_need_given_names_the_first_moves_of_its_ways_first_and_leaves_the_value_alone() {
    let (g, st) = world();
    let j = judge();
    let (mut with_names, mut checked) = (0, 0);
    for (fen, k, depth) in [(SKEWER, 1u32, 2i32), (SKEWER_TWO, 2, 4)] {
        let s = state(fen);
        let plain = decide(&st, &g, &s, &[], &j, &params(&g, None));
        let door = NeedDoor { needs: vec![skewer_need()], k, nodes: 50_000, depth };
        let given = decide(&st, &g, &s, &[], &j, &params(&g, Some(door)));
        let nl = &given.log.needs;
        assert_eq!(nl.len(), 1, "{fen}: the need is in the log");
        println!("OBS 79.65 F need at {fen}: answer {} ({}); named first {:?}; decision value {} (without the door {}), depth {} ({}), nodes {} ({}), move {:?} ({:?})", nl[0].verdict, nl[0].cause, nl[0].named, given.value, plain.value, given.depth, plain.depth, given.nodes, plain.nodes, given.mv, plain.mv);
        assert!(!nl[0].named.is_empty() && given.named_mine.iter().take(nl[0].named.len()).cloned().collect::<Vec<_>>() == nl[0].named, "{fen}: the moves on the ways are first among the names, in order: {:?} against {:?}", given.named_mine, nl[0].named);
        with_names += 1;
        // an order, never a value: the finished depth reads the same value
        assert_eq!((given.value, given.depth), (plain.value, plain.depth), "{fen}: the door changed the value or the depth");
        checked += 1;
        assert!(["by_force", "if_left_alone"].contains(&nl[0].verdict.as_str()), "{fen}: {}", nl[0].verdict);
    }
    assert_eq!((with_names, checked), (2, 2));
}

#[test]
fn a_need_of_the_other_side_or_not_well_formed_names_nothing_and_is_logged_skipped() {
    let (g, st) = world();
    let j = judge();
    let s = state(SKEWER);
    let plain = decide(&st, &g, &s, &[], &j, &params(&g, None));
    let mut other = skewer_need();
    other.id = "other".into();
    other.side = "black".into();
    let mut bad = skewer_need();
    bad.id = "bad".into();
    bad.met.push(Lit::pos("unit", &["black", "queen", "d4"]));
    let d = decide(&st, &g, &s, &[], &j, &params(&g, Some(NeedDoor { needs: vec![other, bad], k: 1, nodes: 5_000, depth: 2 })));
    assert_eq!(d.log.needs.len(), 2);
    assert!(d.log.needs.iter().all(|n| n.verdict == "skipped" && n.named.is_empty()), "{:?}", d.log.needs);
    assert_eq!((&d.mv, d.value, d.depth, d.nodes, &d.named_mine, &d.equal), (&plain.mv, plain.value, plain.depth, plain.nodes, &plain.named_mine, &plain.equal), "a skipped need changes the decision");
    println!("OBS 79.65 F skipped needs: {:?}", d.log.needs.iter().map(|n| (&n.id, &n.cause)).collect::<Vec<_>>());
}
