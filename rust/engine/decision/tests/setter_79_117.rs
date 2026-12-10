//! PLAN 79.117 STAGE 1 (the door `setter`; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115): THE PIECE ONLY, on the positions in hand. (a) `main` (setter `proposers_as_before`) answers what it answered before the door existed; (b) the candidate `sequence` falls through to exactly that answer where no sequence works (A, B) and, where one works (A2), plays its first step and asks nothing else (no proposal made or read, no answer of theirs asked); (c) the lines of `sequence_print` exist; a segment read on an imagined position is never `Proven`; (d) the card says hand-made and the door is the tenth.
//! Run: `timeout 1800 cargo test --offline --release -p cs_decision --test setter_79_117 -- --nocapture`.
#[path = "../examples/sequence_print.rs"]
mod sequence_print;
use cs_tactics::assembly::{all_cards, Assembly, DOORS};
use cs_tactics::subgoal::setter::SegmentState;
use sequence_print::{run, A, A2, B, M2};

#[test]
fn main_answers_what_it_answered_before_the_door_existed() {
    assert_eq!(Assembly::main().kind_of("setter").as_deref(), Some("proposers_as_before"));
    for (tag, fen, want) in [("A", A, "e1e5"), ("A2", A2, "g2h3"), ("B", B, "e2c4")] {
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

/// The note of the candidate's setter on a position (the sequences, which worked, their soonest), and the game, for the tests of 79.118.
fn note_of(tag: &str, fen: &str) -> (cs_tactics::subgoal::setter::SequenceNote, sequence_print::puzzle::R, cs_game::graph::Static, cs_game::kernel::KernelGame) {
    let (g, st, gv, _p) = sequence_print_setup();
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let bare = cs_game::kernel::KernelGame::new(sequence_print::puzzle::GAME, 518).unwrap();
    let leader = sequence_print::puzzle::driver::leader_kind(&bare, sequence_print::puzzle::GAME);
    let rec = sequence_print::puzzle::Record { id: tag.into(), fen: fen.into(), answer: String::new(), themes: vec![] };
    let (_, full) = sequence_print::puzzle::ask_full_with(&Assembly::named("sequence").unwrap(), &g, &st, &j, leader, &gv, &rec, &cs_tactics::limits::Limits::default());
    let note = full.expect("a reading").decision.sequence.expect("the note");
    (note, g, st, cs_game::kernel::KernelGame::from_fen(sequence_print::puzzle::GAME, fen).unwrap())
}

#[test]
fn the_means_read_are_at_most_the_parts_that_do_not_hold() {
    // PLAN 79.118 (A): defects are read for ONE means of each part that does not hold, never over the list of means
    use cs_game::Game;
    use cs_tactics::subgoal::{index_of, parse, start_of};
    for (tag, fen) in [("A2", A2), ("B", B)] {
        let (note, g, st, bare) = note_of(tag, fen);
        let s = bare.initial();
        let base = start_of(&g, &s, g.mover(&s).unwrap()).unwrap();
        let seq = &note.sequences[0];
        let top = seq.top.as_ref().expect("a top goal");
        let idx = index_of(&g, &st, &base, &top.says);
        let open = parse(&g, &top.says).parts.iter().filter(|p| !p.holds_in(&g, &idx)).count();
        assert!(seq.means_read <= open, "{tag}: {} means read, {} parts not holding", seq.means_read, open);
        assert!(seq.ways_tried >= 1 && seq.ways_tried <= cs_tactics::limits::SETTER_WAYS_MOST, "{tag}: ways tried {}", seq.ways_tried);
    }
}

#[test]
fn on_a_the_top_goal_is_found_beyond_the_decisions_own_moves_and_a_sequence_is_set() {
    // PLAN 79.118 (C): the end of A is one own move beyond the decision's limit of 3 own moves
    let (note, _, _, _) = note_of("A", A);
    assert_eq!(note.sequences.len(), 1, "a sequence is set");
    let seq = &note.sequences[0];
    assert!(seq.top.is_some(), "a top goal is found");
    assert!(seq.end_at.unwrap() > cs_tactics::limits::Limits::default().k, "found asking with more own moves than the decision's {:?}", seq.end_at);
    assert!(seq.end_at.unwrap() <= cs_tactics::limits::SETTER_END_OWN_MOVES_MOST);
}

#[test]
fn on_the_second_made_position_the_sequence_does_not_work_while_a_goal_of_theirs_is_no_farther_than_the_whole_sequence() {
    // PLAN 79.118 (B)
    let (note, _, _, _) = note_of("M2", M2);
    assert!(note.worked.is_none(), "the sequence does not work");
    let seq = &note.sequences[0];
    let theirs = note.theirs.as_ref().expect("their soonest was read (the shape passed)");
    let least = theirs.open.iter().filter_map(|d| d.upper()).min().expect("a goal of theirs is found");
    assert!(least <= seq.own_moves_whole().max(1) - 1, "their {least} own moves against the whole sequence's {} less the first step", seq.own_moves_whole());
}

#[test]
fn where_a_sequence_works_its_first_step_is_played_and_nothing_else_is_asked() {
    // NOT ASSERTED (79.118): whether A2 still commits. Where it does, the clauses of 79.117 hold; where it does not, the candidate is main.
    let out = run("A2", A2, None);
    assert!(out.lines.iter().all(|l| l.starts_with("OBS 79.117 ")), "every line starts with the tag");
    for must in ["OBS 79.117 A2 sequence 1:", "OBS 79.117 A2 sequence 1 segment 1:", "OBS 79.117 A2 sequence 1 (79.118): ways tried", "OBS 79.117 A2 candidate `sequence` plays"] {
        assert!(out.lines.iter().any(|l| l.contains(must)), "a line has `{must}`");
    }
    let (note, _, _, _) = note_of("A2", A2);
    if note.worked.is_none() { assert_eq!(out.candidate_step, out.main_step, "where none works the candidate is main"); return; }
    assert!(out.worked);
    let seq = &note.sequences[note.worked.unwrap()];
    assert_eq!(seq.segments[0].state, SegmentState::Proven, "the first segment is read on the real position");
    for s in seq.segments.iter().skip(1) { assert_ne!(s.state, SegmentState::Proven, "a segment read on an imagined position is never proven"); assert!(!s.supposes.is_empty()); }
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
