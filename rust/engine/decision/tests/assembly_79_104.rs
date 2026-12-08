//! PLAN 79.104, THE ASSEMBLY (SYSTEM_SPEC 11 block "The pieces of a decision are building blocks: kinds behind doors, an assembly that names one kind for each door, and one comparison of two assemblies"; ledger rows 108, 107, 96). This file names the game (a test source).
//! CHECKS (the builder's piece only, no measure of play):
//!   (a) the two kept assemblies name only kinds that have a card, and differ in one door (the searcher);
//!   (b) a wrong door or kind is an error that lists the names known; a kind kept but not wired is refused with the reason;
//!   (c) every card is well formed (a used kind has no reason; every other standing has one), and `docs/KINDS.md` equals the print of the cards;
//!   (d) the doors a decision is built with are the kinds the assembly names: the searcher and the decider that `Assembly::build` made say the names the assembly gave, and their cards are cards of the table.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test assembly_79_104 -- --nocapture`.
#[path = "../examples/puzzle_print.rs"]
mod puzzle;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::assembly::{all_cards, cards_doc, Assembly, DOORS};
use cs_tactics::drive::picture_asks;
use cs_tactics::ledger::Worth as JudgeWorth;
use cs_tactics::limits::{Limits, PUZZLE_END_NODES, PUZZLE_TREE_NODES};
use cs_tactics::roots::{decide_through_assembly, end_maker, Doors, Given, Params};
use cs_tactics::subgoal::shell::{Gathering, KindStanding};
use cs_tactics::subgoal::Stretching;
use puzzle::driver::{given, judge, leader_kind, world};
use puzzle::{records_of, ruled, worth, GAME};
use std::cell::RefCell;

const ENDS_IN_ONE: &str = include_str!("fixtures/ends_in_one_79_82.json");

#[test]
fn the_kept_assemblies_name_kinds_that_have_cards_and_differ_in_one_door() {
    let cards = all_cards();
    for name in Assembly::names() {
        let a = Assembly::named(name).expect("a kept name");
        assert_eq!(a.name(), name);
        for door in DOORS {
            let kind = a.kind_of(door).expect("every door is named");
            for k in kind.split(',') { assert!(cards.iter().any(|c| c.door == door && c.name == k), "{name}: the kind `{k}` of the door `{door}` has no card"); }
        }
    }
    let (main, before) = (Assembly::main(), Assembly::named("before_79_103").unwrap());
    // PLAN 79.105: `before_79_103` is the state before the door `against` too (the reference kind), so it differs from main in the searcher and in `against`
    assert_eq!(main.differing_doors(&before), vec!["searcher", "against"]);
    assert_eq!(main.kind_of("searcher").unwrap(), "by_bounds");
    assert_eq!(before.kind_of("searcher").unwrap(), "first_proof");
    // the same assembly through `with` is the one named: one door changed, the rest as it was
    let again = main.with("searcher", "first_proof").unwrap();
    assert_eq!(again.differing_doors(&before), vec!["against"]);
    assert_eq!(again.with("against", "end_and_exchange").unwrap().differing_doors(&before), Vec::<&str>::new());
    assert_eq!(main.differing_doors(&main), Vec::<&str>::new());
}

#[test]
fn a_wrong_name_is_an_error_that_lists_the_names_known() {
    let e = Assembly::named_or_err("nope").unwrap_err();
    assert!(e.contains("main") && e.contains("before_79_103"), "{e}");
    let e = Assembly::main().with("nodoor", "x").unwrap_err();
    assert!(e.contains("searcher") && e.contains("decider"), "{e}");
    let e = Assembly::main().with("searcher", "nokind").unwrap_err();
    assert!(e.contains("by_bounds") && e.contains("first_proof"), "{e}");
    let e = Assembly::main().with("certainty", "by_mean_shift").unwrap_err();
    assert!(e.contains("not wired"), "{e}");
    assert!(Assembly::main().with("proposer", "targets_by_gain,end_instances").is_ok());
    assert!(Assembly::main().with("proposer", "targets_by_gain,nokind").is_err());
}

#[test]
fn every_card_is_well_formed_and_the_doc_equals_the_print() {
    let cards = all_cards();
    for c in &cards {
        assert!(DOORS.contains(&c.door) && !c.name.is_empty() && !c.why.is_empty(), "{c:?}");
        assert_eq!(c.reason.is_empty(), c.standing == KindStanding::Used, "a used kind has no reason and every other standing has one: {c:?}");
        assert_eq!(cards.iter().filter(|x| x.door == c.door && x.name == c.name).count(), 1, "a kind is listed once: {c:?}");
    }
    for door in DOORS { assert!(cards.iter().any(|c| c.door == door), "the door `{door}` has a kind"); }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/KINDS.md");
    let doc = std::fs::read_to_string(&path).expect("docs/KINDS.md");
    assert_eq!(doc, cards_doc(), "docs/KINDS.md is made by `compare_print cards`; it differs from the print");
}

thread_local! { static BUILT: RefCell<Vec<(String, String, String)>> = const { RefCell::new(vec![]) }; }

#[test]
fn the_doors_built_are_the_kinds_the_assembly_names() {
    let rec = records_of(ENDS_IN_ONE).unwrap().remove(0);
    let bare = KernelGame::new(GAME, 518).unwrap();
    let leader = leader_kind(&bare, GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = given(GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let gv = Given { leader, worths };
    let g = ruled();
    let (_, st) = world(GAME);
    let j = judge(GAME);
    let w = worth();
    let lim = Limits::default();
    let game = KernelGame::from_fen(GAME, &rec.fen).unwrap();
    let s = game.initial();
    let asker = g.mover(&s).unwrap();
    let p = Params { k: lim.k, end_nodes: PUZZLE_END_NODES, tree_nodes: PUZZLE_TREE_NODES };
    let pictures = |m: &mut WorkingMemory, x: &<puzzle::R as Game>::State| picture_asks(m, &g, &st, &j, asker, leader, x).1;
    let end_at = end_maker(&g, &st, asker, leader, &p, &j);
    let setup = Stretching { key: "puzzle".into(), goal_kind: "puzzle".into(), target: Some(leader), technique: None, measure: None, pictures: &pictures, show: None, end_at: Some(&end_at), gain_at: None };
    let cards = all_cards();
    for a in [Assembly::main(), Assembly::named("before_79_103").unwrap()] {
        BUILT.with(|b| b.borrow_mut().clear());
        let _ = decide_through_assembly(&a, &g, &st, &s, asker, &gv, &p, &j, &*w, lim, &mut WorkingMemory::new(), Some(&setup), Gathering::Off, &|d: Doors<puzzle::R, JudgeWorth>| {
            BUILT.with(|b| b.borrow_mut().push((d.searcher.name().to_string(), d.decider.name().to_string(), d.searcher.card().name.to_string())));
            assert!(cards.contains(&d.searcher.card()) && cards.contains(&d.decider.card()), "the cards of the kinds built are in the table");
            d
        });
        let built = BUILT.with(|b| b.borrow().clone());
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].0, a.kind_of("searcher").unwrap(), "{}: the searcher built", a.name());
        assert_eq!(built[0].2, built[0].0, "the card of a kind carries the name the kind says");
        assert_eq!(built[0].1, a.kind_of("decider").unwrap(), "{}: the decider built", a.name());
    }
}
