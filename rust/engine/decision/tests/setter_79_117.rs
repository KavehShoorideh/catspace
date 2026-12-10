//! PLAN 79.117 STAGE 1 (the door `setter`; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115): THE PIECE ONLY, on the positions in hand. (a) `main` (setter `proposers_as_before`) answers what it answered before the door existed; (b) the candidate `sequence` falls through to exactly that answer where no sequence works (A, B) and, where one works (A2), plays its first step and asks nothing else (no proposal made or read, no answer of theirs asked); (c) the lines of `sequence_print` exist; a segment read on an imagined position is never `Proven`; (d) the card says hand-made and the door is the tenth.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test setter_79_117 -- --nocapture`.
#[path = "../examples/sequence_print.rs"]
mod sequence_print;
use cs_tactics::assembly::{all_cards, Assembly, DOORS};
use cs_tactics::subgoal::setter::SegmentState;
use sequence_print::{run, A, A2, B};

#[test]
fn main_answers_what_it_answered_before_the_door_existed() {
    assert_eq!(Assembly::main().kind_of("setter").as_deref(), Some("proposers_as_before"));
    for (tag, fen, want) in [("A", A, "e1e5"), ("B", B, "e2c4")] {
        let out = run(tag, fen, None);
        assert_eq!(out.main_step.as_deref(), Some(want), "{tag}: main's answer is unchanged");
        // the setter of `main` gives no note of sequences: no sequence of its own
    }
}

#[test]
fn where_no_sequence_works_the_candidate_does_what_main_does() {
    for (tag, fen) in [("A", A), ("B", B)] {
        let out = run(tag, fen, None);
        assert!(!out.worked, "{tag}: no sequence works here");
        assert_eq!(out.candidate_step, out.main_step, "{tag}: the candidate falls through to main's answer");
        assert!(out.lines.iter().any(|l| l.starts_with(&format!("OBS 79.117 {tag} does NOT work"))), "{tag}: the print says why not");
        assert!(out.lines.iter().any(|l| l.contains("does what main does")), "{tag}: the print says the candidate falls through");
    }
}

#[test]
fn where_a_sequence_works_its_first_step_is_played_and_nothing_else_is_asked() {
    let out = run("A2", A2, None);
    assert!(out.worked, "the sequence works on A2");
    assert_eq!(out.candidate_step.as_deref(), Some("g2h3"));
    assert_eq!(out.candidate_step, out.main_step, "the step the candidate plays is main's answer here");
    for must in ["OBS 79.117 A2 sequence 1:", "OBS 79.117 A2 sequence 1 segment 1:", "OBS 79.117 A2 WORKS", "planned, not shown", "OBS 79.117 A2 candidate `sequence` plays g2h3", "OBS 79.117 A2 `main` plays g2h3"] {
        assert!(out.lines.iter().any(|l| l.contains(must)), "a line has `{must}`");
    }
    assert!(out.lines.iter().all(|l| l.starts_with("OBS 79.117 ")), "every line starts with the tag");
    // the decision: asked nothing else
    use cs_tactics::assembly::Assembly as A_;
    let (_, full) = {
        let (g, st, gv, _p) = sequence_print_setup();
        let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
        let bare = cs_game::kernel::KernelGame::new(sequence_print::puzzle::GAME, 518).unwrap();
        let leader = sequence_print::puzzle::driver::leader_kind(&bare, sequence_print::puzzle::GAME);
        let rec = sequence_print::puzzle::Record { id: "A2".into(), fen: A2.into(), answer: String::new(), themes: vec![] };
        sequence_print::puzzle::ask_full_with(&A_::named("sequence").unwrap(), &g, &st, &j, leader, &gv, &rec, &cs_tactics::limits::Limits::default())
    };
    let full = full.expect("a reading");
    assert!(full.decision.proposals.is_empty() && full.decision.unread.is_empty(), "no other goal was made, searched or ranked");
    assert!(full.decision.theirs.is_empty(), "the door `against` was not asked (nothing stands against any step read)");
    let note = full.decision.sequence.as_ref().expect("the note");
    let seq = &note.sequences[note.worked.unwrap()];
    assert_eq!(seq.segments[0].state, SegmentState::Proven, "the first segment is read on the real position");
    for s in seq.segments.iter().skip(1) { assert_ne!(s.state, SegmentState::Proven, "a segment read on an imagined position is never proven"); assert!(!s.supposes.is_empty()); }
    for s in &seq.segments { if !s.supposes.is_empty() { assert_ne!(s.state, SegmentState::Proven); } }
}

fn sequence_print_setup() -> (sequence_print::puzzle::R, cs_game::graph::Static, cs_tactics::roots::Given, cs_tactics::roots::Params) {
    use cs_game::kernel::KernelGame;
    use cs_game::placed::Placed;
    let bare = KernelGame::new(sequence_print::puzzle::GAME, 518).unwrap();
    let leader = sequence_print::puzzle::driver::leader_kind(&bare, sequence_print::puzzle::GAME);
    let kinds = bare.kind_names();
    let worths: Vec<(u8, i64)> = sequence_print::puzzle::driver::given(sequence_print::puzzle::GAME, "worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().filter_map(|(n, v)| kinds.iter().position(|x| x == n).map(|i| (i as u8, v.as_i64().unwrap()))).filter(|(i, _)| *i != leader).collect();
    let lim = cs_tactics::limits::Limits::default();
    (sequence_print::puzzle::ruled(), sequence_print::puzzle::driver::world(sequence_print::puzzle::GAME).1, cs_tactics::roots::Given { leader, worths }, cs_tactics::roots::Params { k: lim.k, end_nodes: cs_tactics::limits::PUZZLE_END_NODES, tree_nodes: cs_tactics::limits::PUZZLE_TREE_NODES })
}

#[test]
fn the_card_says_hand_made_and_the_door_is_the_tenth() {
    assert_eq!(DOORS.len(), 10);
    assert_eq!(DOORS[9], "setter");
    let hand = all_cards().into_iter().find(|c| c.door == "setter" && c.name == "end_first_hand_made").expect("the card");
    assert!(hand.why.to_lowercase().contains("hand-made"));
    assert_eq!(Assembly::named("sequence").unwrap().differing_doors(&Assembly::main()), vec!["setter"]);
}
