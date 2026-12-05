//! PLAN 79.66 (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in"; ledger rows 66, 65, 39; piece: the means-ends reading over frames): THE GATE OF PARTS A, B AND C. This file may name the game: it is a test source.
//! A: a place left open (the two-move rook case of the 79.65 READ written again with the place open; the old hand cases answer as before in need_79_65.rs).
//! B: the need carries its frame: the rows and the outcome are said apart on the hand cases.
//! C: the plain imagining (a stand-in): needs made from the frames of tests/fixtures/frames_79_66.json (the six candidates of the 79.64 run, with a bare position text for the symmetries), holds-now, frames that do not bind, the budget, the order of the frames.
use cs_game::graph::Static;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::lemma::Lit;
use cs_rep::names::Names;
use cs_rep::serde_json::Value;
use cs_tactics::arrival::{arrive, arrive_rows, Roll};
use cs_tactics::carried::{ask_need_carried, OutcomeKit, OutcomeSaid};
use cs_tactics::form;
use cs_tactics::imagine::{imagine, FrameFile, Imagining, Kit};
use cs_tactics::ledger::Worth;
use cs_tactics::need::{Need, Rises};
use cs_tactics::needask::{NeedAsk, Verdict};
use cs_value::readings::Readings;
use cs_value::simple::Material;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

type R = Ruled<KernelGame>;

fn root_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn rules_root() -> PathBuf { root_dir().join("rules") }
fn open() -> R { Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", &rules_root(), "learned/chess/graph_vocabulary.json").unwrap() }
fn fixture(name: &str) -> String { std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap() }

fn judge() -> Worth {
    let table: HashMap<String, i64> = [("pawn", 1), ("knight", 3), ("bishop", 3), ("rook", 5), ("queen", 9), ("king", 1000)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
    Worth { name: "given".into(), table, ours_first: false }
}

fn readings() -> Readings<R> {
    let text = std::fs::read_to_string(rules_root().join("given/chess/worth.json")).unwrap();
    let mut v: Value = cs_rep::serde_json::from_str(&text).unwrap();
    let kv = v["heads"]["odds_effect"]["kind_values"].as_object_mut().unwrap();
    for (word, letter) in [("queen", "q"), ("rook", "r"), ("bishop", "b"), ("knight", "n"), ("pawn", "p"), ("king", "k")] { if let Some(x) = kv.remove(word) { kv.insert(letter.to_string(), x); } }
    let mut r = Readings::new();
    r.add("material", Material::from_record_text("given", &v.to_string()).unwrap()).unwrap();
    r
}

/// The id of the line the two places share, as the graph's own text (the first line in layer 1's order).
fn line_between(g: &R, st: &Static, a: &str, b: &str) -> String {
    let places = g.place_names();
    let pa = places.iter().position(|p| p == a).unwrap() as u16;
    let pb = places.iter().position(|p| p == b).unwrap() as u16;
    let board = st.board();
    let l = board.common_lines(pa, pb)[0] as usize;
    board.nodes[board.line_node[l] as usize].id.clone()
}

const SKEWER_TWO: &str = "8/1R6/8/8/6k1/8/1K6/6r1 w - - 0 1";
const SKEWER_ONE: &str = "R7/8/8/8/6k1/8/1K6/6r1 w - - 0 1";

/// The need of the 79.65 READ written with the place open: a rook of white on any place of the line of the black king and the black rook behind it.
fn open_need(g: &R, st: &Static, with_bear: bool) -> Need {
    let line = line_between(g, st, "g1", "g4");
    let mut unmet = vec![Lit::pos("unit", &["white", "rook", "?P"]), Lit::pos("on_line", &["?P", &line])];
    if with_bear { unmet.push(Lit::pos("bear", &["white", "rook", "?P", "g4"])); }
    Need { id: if with_bear { "open_bear".into() } else { "open_line".into() }, side: "white".into(), served: None, outcome: Some("a rook of white on the line of the king, the rook behind it".into()),
           met: vec![Lit::pos("unit", &["black", "king", "g4"]), Lit::pos("unit", &["black", "rook", "g1"])], unmet, read: vec!["unit".into(), "on_line".into()], open: vec!["P".into()], rises: None, frame: None }
}

fn ask<'a>(g: &'a R, st: &'a Static, s: &'a <R as Game>::State, need: &'a Need, j: &'a Worth, k: u32, depth: i32) -> NeedAsk<'a, R, Worth> {
    NeedAsk { game: g, board: st, state: s, need, side: need.role(g).unwrap(), k, nodes: 60_000, depth, judge: j, history: Arc::new(Seen::new()), ordered: true }
}

// ------------------------------------------------------------------------------------------------------------------------------ part A

#[test]
fn a_place_left_open_answers_the_two_move_rook_case_with_the_one_move_that_wins() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let s = g.read_state_text(SKEWER_TWO).unwrap();
    for with_bear in [false, true] {
        let need = open_need(&g, &st, with_bear);
        // a place left open is a need that is well formed: the met rows hold, the unmet rows do not bind together
        assert!(need.holding(&g, &st, &s).well_formed(), "{}: not well formed", need.id);
        assert_eq!(cs_tactics::need::Need::from_json(&need.to_json()).unwrap(), need, "written and read back");
        let a = arrive(&g, &st, &s, 0, &need.unmet[0], 2, &j, Roll::any());
        let joint = arrive_rows(&g, &st, &s, 0, &need.unmet, 2, &j, Roll::any());
        let ways = joint.ways();
        println!("OBS 79.66 A {}: arrival with the place open, k 2: {} ways; first {:?}; bindings {:?}", need.id, ways.len(), ways.first().map(|w| (&w.moves, w.price)), ways.iter().take(4).map(|w| (&w.moves, &w.binding)).collect::<Vec<_>>());
        let _ = a;
        let w = &ways[0];
        assert_eq!(w.moves, vec!["b7g7".to_string()], "the one move that wins is the cheapest way: the rook to any place of the line on which it bears");
        assert!(w.binding.contains(&("P".to_string(), "g7".to_string())), "the way says the binding it reached: {:?}", w.binding);
        let ans = cs_tactics::needask::ask_need(&ask(&g, &st, &s, &need, &j, 2, 4));
        println!("OBS 79.66 A {}: the answer {} ({}); order {:?}", need.id, ans.verdict.word(), ans.cause, ans.order);
        assert!(ans.order.contains(&"b7g7".to_string()));
        assert_eq!(ans.order[0], "b7g7", "the move that wins is first in the order");
        if !with_bear { assert_eq!(ans.verdict.word(), "by_force"); }
    }
}

#[test]
fn an_open_place_gives_every_binding_the_pattern_has_and_a_closed_need_is_as_before() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let s = g.read_state_text(SKEWER_TWO).unwrap();
    let need = open_need(&g, &st, false);
    let joint = arrive_rows(&g, &st, &s, 0, &need.unmet, 2, &j, Roll::any());
    let places: Vec<String> = joint.ways().iter().filter_map(|w| w.binding.iter().find(|(k, _)| k == "P").map(|(_, v)| v.clone())).collect();
    println!("OBS 79.66 A places the open place reached at k 2: {places:?}");
    assert!(places.contains(&"g7".to_string()) && places.contains(&"g8".to_string()), "any place of the line serves, not one named place");
    // a pattern with no placeholder: ways as before and an empty binding
    let closed = [Lit::pos("unit", &["white", "rook", "g8"])];
    let a = arrive_rows(&g, &st, &s, 0, &closed, 2, &j, Roll::any());
    assert!(a.ways().iter().all(|w| w.binding.is_empty()));
}

// ------------------------------------------------------------------------------------------------------------------------------ part B

#[test]
fn the_need_carries_its_frame_and_says_the_rows_and_the_outcome_apart() {
    let g = open();
    let st = g.board().unwrap();
    let j = judge();
    let rd = readings();
    let kit = OutcomeKit { readings: &rd, name: "material", nodes: 200_000 };
    let s = g.read_state_text(SKEWER_ONE).unwrap();
    // the first hand case of 79.65 (a rook one move from the place), now carrying an outcome: the reading risen by five (a rook) within three plies
    for (amount, plies, want) in [(5.0, 3, "follows"), (50.0, 3, "does_not")] {
        let need = Need { id: "skewer1".into(), side: "white".into(), served: None, outcome: Some("the rook behind the king is taken".into()), met: vec![Lit::pos("unit", &["black", "king", "g4"]), Lit::pos("unit", &["black", "rook", "g1"])],
                          unmet: vec![Lit::pos("unit", &["white", "rook", "g8"])], read: vec!["unit".into()], open: vec![], rises: Some(Rises { amount, plies }), frame: Some("skewer".into()) };
        let c = ask_need_carried(&ask(&g, &st, &s, &need, &j, 1, 2), Some(&kit));
        println!("OBS 79.66 B rows: {} ({}); outcome at the position reached after {:?}: {:?} (asked amount {amount} within {plies} plies)", c.answer.verdict.word(), c.answer.cause, c.reached, c.outcome);
        assert_eq!(c.answer.verdict.word(), "by_force");
        assert_eq!(c.outcome.word(), want, "the rows arrive by force; the outcome of the frame is another question");
    }
    // the rows can arrive by force and the outcome not follow: the two are said apart. No outcome carried, or no reading given: not asked.
    let need = open_need(&g, &st, false);
    let s2 = g.read_state_text(SKEWER_TWO).unwrap();
    let c = ask_need_carried(&ask(&g, &st, &s2, &need, &j, 2, 4), Some(&kit));
    assert!(matches!(c.outcome, OutcomeSaid::NotAsked(_)));
    let mut with_rises = need.clone();
    with_rises.rises = Some(Rises { amount: 5.0, plies: 3 });
    let c = ask_need_carried(&ask(&g, &st, &s2, &with_rises, &j, 2, 4), None);
    assert!(matches!(c.outcome, OutcomeSaid::NotAsked(_)));
    let c = ask_need_carried(&ask(&g, &st, &s2, &with_rises, &j, 2, 4), Some(&kit));
    println!("OBS 79.66 B open place, rows {} and outcome {:?} after {:?}", c.answer.verdict.word(), c.outcome, c.reached);
    // a need that cannot arrive asks no outcome
    let nothing = Need { id: "noway".into(), side: "white".into(), served: None, outcome: None, met: vec![], unmet: vec![Lit::pos("unit", &["white", "bishop", "d3"])], read: vec![], open: vec![], rises: Some(Rises { amount: 1.0, plies: 2 }), frame: None };
    let s3 = g.read_state_text("4k3/8/8/8/8/8/P7/2B1K3 w - - 0 1").unwrap();
    let c = ask_need_carried(&ask(&g, &st, &s3, &nothing, &j, 3, 6), Some(&kit));
    assert!(matches!(c.answer.verdict, Verdict::CannotArrive { .. }) && matches!(c.outcome, OutcomeSaid::NotAsked(_)));
}

// ------------------------------------------------------------------------------------------------------------------------------ part C

struct World { g: R, st: Static, names: Names, kit: Kit, file: FrameFile }

fn world() -> World {
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let file = FrameFile::from_text(&fixture("frames_79_66.json")).unwrap();
    let sym = form::symmetries(&g, st.board(), &g.read_state_text(file.bare.as_ref().unwrap()).unwrap());
    let kit = Kit::new(st.board(), &names, sym);
    World { g, st, names, kit, file }
}

fn imagined(w: &World, fen: &str, budget: u64) -> (cs_tactics::imagine::Imagined, <R as Game>::State) {
    let s = w.g.read_state_text(fen).unwrap();
    let side = w.g.mover(&s).unwrap();
    let i = imagine(&Imagining { game: &w.g, board: &w.st, names: &w.names, state: &s, side, frames: &w.file.frames, kit: &w.kit, budget, deadline: None });
    (i, s)
}

#[test]
fn the_frames_file_is_read_and_each_frame_carries_its_standing_and_outcome() {
    let w = world();
    assert_eq!(w.file.frames.len(), 6);
    assert!(w.file.frames.iter().all(|f| f.rises.is_some() && f.first.is_some()));
    assert_eq!(w.file.frames.iter().filter(|f| f.standing.word() == "conjecture").count(), 2);
}

#[test]
fn a_frame_that_binds_whole_holds_now_with_its_first_move_and_is_not_a_need() {
    let w = world();
    // the knight of white on c3 bears on the pawn of black on d5: the first frame holds now, the first move is the capture
    let (i, _) = imagined(&w, "4k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1", 200_000);
    println!("OBS 79.66 C holds now: {:?}; made {}", i.holds.iter().map(|h| (&h.frame, &h.first, h.absent_ok)).collect::<Vec<_>>(), i.made.len());
    let h = i.holds.iter().find(|h| h.frame.ends_with("299488dc2472d830")).expect("the knight frame holds now");
    assert_eq!(h.first.as_deref(), Some("c3d5"));
    assert!(i.made.iter().all(|m| m.frame != h.frame || m.need.unmet.iter().all(|l| l.relation != "bear" || !l.args.iter().any(|a| a.text() == "d5"))), "no need for a frame that holds");
}

#[test]
fn a_frame_whose_unit_rows_bind_with_its_relation_rows_unmet_makes_a_need_with_a_place_open() {
    let w = world();
    // the knight of white on b1 does not bear on the pawn of black on d5; from c3 it would
    let (i, s) = imagined(&w, "4k3/8/8/3p4/8/8/8/1N2K3 w - - 0 1", 200_000);
    let m = i.made.iter().find(|m| m.frame.ends_with("299488dc2472d830")).expect("a need for the knight frame");
    println!("OBS 79.66 C need {}: met {:?}, unmet {:?}, open {:?}, standing {}, rises {:?}", m.need.id, m.need.met.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>(), m.need.unmet.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>(), m.need.open, m.need.served.as_ref().unwrap().standing.word(), m.need.rises);
    assert_eq!(m.need.open, vec!["p0".to_string()]);
    assert_eq!(m.moving.as_ref().map(|x| x.1.as_str()), Some("knight"));
    assert!(m.need.unmet.iter().any(|l| l.relation == "unit" && l.args[2].text() == "?p0"), "the unit row of the moving unit is an unmet row");
    assert!(m.need.rises.is_some() && m.need.frame.is_some() && m.need.served.is_some());
    // it is well formed at the position and arrival finds the move
    assert!(m.need.holding(&w.g, &w.st, &s).well_formed());
    let j = judge();
    let a = arrive_rows(&w.g, &w.st, &s, 0, &m.need.unmet, 1, &j, Roll::any());
    let first: Vec<String> = a.ways().iter().map(|x| x.moves[0].clone()).collect();
    println!("OBS 79.66 C ways of that need at k 1: {:?}", a.ways().iter().map(|x| (&x.moves, &x.binding, x.price)).collect::<Vec<_>>());
    assert!(first.contains(&"b1c3".to_string()), "{first:?}");
    // the absent part is read where a way ends
    let way = a.ways().iter().find(|x| x.moves[0] == "b1c3").unwrap();
    assert!(m.absent_after(&w.g, &w.st, &s, 0, way).is_some());
    assert!(m.absent_now);
}

#[test]
fn frames_that_do_not_bind_are_not_supposed_and_the_order_of_the_frames_is_kept() {
    let w = world();
    // kings and a rook: no frame's unit rows bind
    let (i, _) = imagined(&w, "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", 200_000);
    assert!(i.made.is_empty() && i.holds.is_empty(), "nothing is supposed with no unit to suppose");
    assert_eq!(i.unbound, 6);
    // needs come in the order of the frames given
    let (i, _) = imagined(&w, "4k3/8/8/3p4/8/8/3P4/1N2K3 w - - 0 1", 400_000);
    let order: Vec<usize> = i.made.iter().map(|m| w.file.frames.iter().position(|f| f.id == m.frame).unwrap()).collect();
    println!("OBS 79.66 C order of frames among {} needs: {:?}", i.made.len(), order);
    assert!(order.windows(2).all(|p| p[0] <= p[1]));
    // the side not to move supposes nothing
    let s = w.g.read_state_text("4k3/8/8/3p4/8/8/8/1N2K3 w - - 0 1").unwrap();
    let none = imagine(&Imagining { game: &w.g, board: &w.st, names: &w.names, state: &s, side: 1, frames: &w.file.frames, kit: &w.kit, budget: 100_000, deadline: None });
    assert!(none.made.is_empty());
}

#[test]
fn a_geometric_row_that_names_the_moving_unit_is_left_out_of_the_need_and_read_against_each_way() {
    let w = world();
    // the king of white near the pawn of black; the frame 'a king bears on the pawn north of it' fits only from the place south of the pawn
    let (i, s) = imagined(&w, "7k/8/1p6/8/2K5/8/8/8 w - - 0 1", 400_000);
    let m = i.made.iter().find(|m| m.frame.ends_with("7a42902189739afe")).expect("a need for the king frame with its place open");
    println!("OBS 79.66 C king frame: unmet {:?}, dropped {:?}", m.need.unmet.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>(), m.dropped.iter().map(cs_tactics::need::row_words).collect::<Vec<_>>());
    assert!(!m.dropped.is_empty() && m.need.open == vec!["p0".to_string()]);
    let a = arrive_rows(&w.g, &w.st, &s, 0, &m.need.unmet, 2, &judge(), Roll::any());
    let (mut fit, mut miss) = (0, 0);
    for way in a.ways() { if m.dropped_hold(&w.kit, true, way) { fit += 1; } else { miss += 1; } }
    println!("OBS 79.66 C king frame: {} ways at k 2, of which the left-out row holds at the place reached in {fit} and does not in {miss}", a.ways().len());
    assert!(fit >= 1 && miss >= 1, "some ways land where the pawn is not north of the king, and the left-out row says so");
    let e4 = a.ways().iter().find(|x| x.binding.contains(&("p0".to_string(), "b5".to_string()))).expect("a way to the place south of the pawn");
    assert!(m.dropped_hold(&w.kit, true, e4));
}

#[test]
fn a_budget_cuts_the_imagining_and_says_which_frames_were_not_reached() {
    let w = world();
    let (i, _) = imagined(&w, "4k3/8/8/3p4/8/8/3P4/1N2K3 w - - 0 1", 1);
    assert!(i.cut, "a budget of one step is cut");
    println!("OBS 79.66 C a budget of one step: cut {}, unread {}, made {}", i.cut, i.unread.len(), i.made.len());
}

// ------------------------------------------------------------------------------------------------------------------------------ part D: the hand cases in words (read by scripts/imagine_79_66_print.py)

use cs_rep::serde_json::json;
use cs_tactics::need::row_words;

fn carried_json<'a>(g: &'a R, st: &'a Static, s: &'a <R as Game>::State, need: &'a Need, k: u32, depth: i32, j: &'a Worth, kit: &OutcomeKit<R>) -> Value {
    let c = ask_need_carried(&ask(g, st, s, need, j, k, depth), Some(kit));
    json!({"rows": c.answer.verdict.word(), "cause": c.answer.cause, "outcome": c.outcome.word(), "outcome_detail": format!("{:?}", c.outcome), "reached": c.reached, "standing": c.standing, "order": c.answer.order.iter().take(6).collect::<Vec<_>>(), "nodes": c.answer.nodes})
}

fn ways_json(g: &R, st: &Static, s: &<R as Game>::State, need: &Need, k: u32, j: &Worth, made: Option<(&cs_tactics::imagine::Made, &Kit)>) -> Vec<Value> {
    let a = arrive_rows(g, st, s, 0, &need.unmet, k, j, Roll::any());
    let owner_first = g.mover(s) == Some(0);
    a.ways().iter().take(6).map(|w| json!({"kind": w.kind, "from": w.from, "lands": w.lands, "moves": w.moves, "price": w.price, "binding": w.binding,
        "dropped_hold": made.map(|(m, kit)| m.dropped_hold(kit, owner_first, w)), "absent_after": made.and_then(|(m, _)| m.absent_after(g, st, s, 0, w))})).collect()
}

#[test]
#[ignore]
fn hand_cases_to_file() {
    let w = world();
    let (g, st) = (&w.g, &w.st);
    let j = judge();
    let rd = readings();
    let kit = OutcomeKit { readings: &rd, name: "material", nodes: 200_000 };
    let mut out: Vec<String> = vec![];
    // the two-move rook case of the 79.65 READ with the place open, with and without the row that says the rook bears on the king
    for (with_bear, text) in [(true, "the rook two moves from the line; the place is open (any place of the line on which a rook of white bears on the king); the old need named g8 and answered 'if left alone'"), (false, "the same with the place open and only that the rook stands on the line")] {
        let need = open_need(g, st, with_bear);
        let s = g.read_state_text(SKEWER_TWO).unwrap();
        let mut need_r = need.clone();
        need_r.rises = Some(Rises { amount: 5.0, plies: 3 });
        out.push(json!({"name": format!("rook_open_{}", if with_bear { "bear" } else { "line" }), "text": text, "fen": SKEWER_TWO, "k": 2, "depth": 4, "needs": [{"id": need.id, "met": need.met.iter().map(row_words).collect::<Vec<_>>(), "unmet": need.unmet.iter().map(row_words).collect::<Vec<_>>(), "open": need.open, "dropped": [],
            "ways": ways_json(g, st, &s, &need, 2, &j, None), "answer": carried_json(g, st, &s, &need_r, 2, 4, &j, &kit)}], "holds": []}).to_string());
    }
    // the plain imagining on positions: a knight far from a pawn, a knight that bears, a pawn that would meet a pawn, a position of the opening
    for (name, text, fen) in [("knight_far", "a knight of white that does not bear on the black pawn; the frame 'a knight bears on a pawn' lacks its relation rows", "4k3/8/8/3p4/8/8/8/1N2K3 w - - 0 1"),
                              ("knight_bears", "the knight of white bears on the pawn already: the frame holds now", "4k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1"),
                              ("king_pawn", "a king of white two steps from a pawn of black: the frame 'a king bears on the pawn that stands north of it' with the place of the king open; the geometric row (the pawn is north of the king) is left out of the need and read against each way's binding", "7k/8/1p6/8/2K5/8/8/8 w - - 0 1"),
                              ("pawn_blocked", "a pawn of white on the seventh rank with its way blocked by a rook of black: the frame 'a pawn steps to the edge' lacks that the place be empty and that the pawn may move there; the other side must act, so no way of ours", "4r1k1/4P3/8/8/8/8/8/4K3 w - - 0 1"),
                              ("opening", "a position of the opening: the frames bind where units stand and lack where the relation rows do not hold", "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 2 3")] {
        let s = g.read_state_text(fen).unwrap();
        let im = imagine(&Imagining { game: g, board: st, names: &w.names, state: &s, side: 0, frames: &w.file.frames, kit: &w.kit, budget: 200_000, deadline: None });
        let needs: Vec<Value> = im.made.iter().take(8).map(|m| json!({"id": m.need.id, "frame": m.frame, "met": m.need.met.iter().map(row_words).collect::<Vec<_>>(), "unmet": m.need.unmet.iter().map(row_words).collect::<Vec<_>>(), "open": m.need.open,
            "dropped": m.dropped.iter().map(row_words).collect::<Vec<_>>(), "absent_now": m.absent_now, "standing": m.need.served.as_ref().map(|x| x.standing.to_json()), "rises": m.need.rises.as_ref().map(|r| json!({"amount": r.amount, "plies": r.plies})),
            "ways": ways_json(g, st, &s, &m.need, 2, &j, Some((m, &w.kit))), "answer": carried_json(g, st, &s, &m.need, 2, 4, &j, &kit)})).collect();
        let holds: Vec<Value> = im.holds.iter().map(|h| json!({"frame": h.frame, "first": h.first, "absent_ok": h.absent_ok})).collect();
        out.push(json!({"name": name, "text": text, "fen": fen, "k": 2, "depth": 4, "made_total": im.made.len(), "holds_total": im.holds.len(), "elsewhere": im.elsewhere, "unbound": im.unbound, "needs": needs, "holds": holds}).to_string());
    }
    std::fs::write(std::env::var("IMG_OUT").expect("IMG_OUT"), out.join("\n") + "\n").unwrap();
}
