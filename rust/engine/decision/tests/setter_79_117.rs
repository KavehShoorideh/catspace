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

/// The ways arrival gives for the end of a sequence (the same ask the setter makes: the sequence's own moves of the end, the position with the asker to move).
fn ways_of(fen: &str, seq: &cs_tactics::subgoal::setter::Sequence) -> (Vec<cs_tactics::arrival::Way>, sequence_print::puzzle::R, cs_game::kernel::KernelGame) {
    use cs_game::Game;
    use cs_tactics::subgoal::start_of;
    let (g, st, gv, p) = sequence_print_setup();
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let bare = cs_game::kernel::KernelGame::from_fen(sequence_print::puzzle::GAME, fen).unwrap();
    let s = bare.initial();
    let base = start_of(&g, &s, g.mover(&s).unwrap()).unwrap();
    let mut mem = cs_rep::working::WorkingMemory::new();
    let asker = g.mover(&s).unwrap();
    let mut ways = cs_tactics::roots::nearest_end_ways(&mut mem, &g, &st, &base, asker, gv.leader, cs_tactics::endpicture::Limits { k: seq.end_at.unwrap(), nodes: p.end_nodes }, &j).expect("an end").3;
    ways.sort_by_key(|w| w.price != 0);
    (ways, g, bare)
}

#[test]
fn the_way_played_is_arrivals_joint_way_and_its_moves_are_read() {
    // PLAN 79.119 (A): the one way is a way of arrival to the whole goal; (B) its moves are played, and `moves_read` says how many
    for (tag, fen) in [("A2", A2), ("B", B)] {
        let (note, _, _, _) = note_of(tag, fen);
        let seq = &note.sequences[0];
        assert!(!seq.way.is_empty(), "{tag}: the sequence is built on a way");
        assert_eq!(seq.moves_read, seq.way.len(), "{tag}: every move of the way was played");
        assert!(seq.ways_tried >= 1 && seq.ways_tried <= cs_tactics::limits::SETTER_WAYS_MOST, "{tag}: ways tried {}", seq.ways_tried);
        let (ways, _, _) = ways_of(fen, seq);
        assert!(ways.iter().any(|w| w.moves == seq.way), "{tag}: the way taken is one of arrival's ways to the end");
    }
}

#[test]
fn on_a2_the_first_way_names_no_unit_and_a_sequence_built_on_it_is_one_segment() {
    // PLAN 79.119 test (1)
    use cs_tactics::subgoal::setters::end_first_hand_made::in_the_way_of;
    let (note, _, _, _) = note_of("A2", A2);
    // the sequence given may be built on a later way where the clock of the move let one be tried (79.119 READ): a sequence built on the FIRST way (ways tried 1) is one segment, the end; the first way itself is asked below either way
    let seq = &note.sequences[0];
    if seq.ways_tried == 1 { assert_eq!(seq.segments.len(), 1, "one segment: the end"); }
    let (ways, g, bare) = ways_of(A2, seq);
    use cs_game::Game;
    let s = bare.initial();
    let leader = sequence_print_setup().2.leader;
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let way = in_the_way_of(&g, &s, g.mover(&s).unwrap(), leader, &ways[0], &j);
    assert!(way.units.is_empty(), "the first way names no unit: {:?}", way.units);
    assert_eq!(way.moves_read, ways[0].moves.len());
}

#[test]
fn on_a_the_first_way_takes_their_unit_on_its_third_move_that_unit_is_segment_one_and_the_end_is_planned() {
    // PLAN 79.119 test (2)
    use cs_game::placed::Placed;
    use cs_game::Game;
    use cs_tactics::arrival::play_way;
    use cs_tactics::subgoal::setters::end_first_hand_made::in_the_way_of;
    let (note, _, _, _) = note_of("A", A);
    let seq = &note.sequences[0];
    let (ways, g, bare) = ways_of(A, seq);
    let s = bare.initial();
    let me = g.mover(&s).unwrap();
    let leader = sequence_print_setup().2.leader;
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let played = play_way(&g, &s, me, &ways[0].moves).expect("the way can be played");
    let (_, took) = g.move_info(&played[2].before, &played[2].mv);
    assert!(took.is_some(), "the first way takes a unit of theirs on its third move: {:?}", ways[0].moves);
    let way = in_the_way_of(&g, &s, me, leader, &ways[0], &j);
    assert_eq!(way.units.len(), 1, "one unit in the way: {:?}", way.units);
    assert_eq!(way.units[0].1, took.unwrap());
    assert_eq!(seq.way, ways[0].moves, "the sequence is built on the first way");
    assert_eq!(seq.segments.len(), 2, "that unit, then the end");
    assert_eq!(seq.segments[0].state, SegmentState::Proven);
    assert!(seq.segments[0].first.is_some());
    assert_eq!(seq.segments[1].state, SegmentState::Planned);
}

#[test]
fn where_the_last_landing_of_the_way_loses_the_mover_the_unit_that_takes_on_the_landing_is_named() {
    // PLAN 79.119 test (3): a position of the builder's making: the rook lands where a bishop of theirs takes it for nothing
    use cs_game::placed::Placed;
    use cs_game::Game;
    use cs_tactics::subgoal::setters::end_first_hand_made::in_the_way_of;
    let fen = "6k1/8/8/8/8/5b2/8/R5K1 w - - 0 1";
    let bare = cs_game::kernel::KernelGame::from_fen(sequence_print::puzzle::GAME, fen).unwrap();
    let s = bare.initial();
    let g = sequence_print::puzzle::ruled();
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let leader = sequence_print_setup().2.leader;
    let way = cs_tactics::arrival::Way { kind: "rook".into(), from: "a1".into(), lands: "d1".into(), moves: vec!["a1d1".into()], price: 5, one_unit: true, read: vec![], binding: vec![] };
    let named = in_the_way_of(&g, &s, g.mover(&s).unwrap(), leader, &way, &j);
    let places = g.place_names();
    let kinds = g.kind_names();
    let words: Vec<String> = named.units.iter().map(|(p, k)| format!("{} on {}", kinds[*k as usize], places[*p as usize])).collect();
    assert_eq!(words, vec!["bishop on f3".to_string()], "the bishop that takes on the landing, not their king");
    // a way whose landing is safe names nobody
    let safe = cs_tactics::arrival::Way { moves: vec!["a1a2".into()], lands: "a2".into(), ..way };
    assert!(in_the_way_of(&g, &s, g.mover(&s).unwrap(), leader, &safe, &j).units.is_empty());
}

/// Their soonest after a step of ours (the decision of `main`'s assembly), for the tests of 79.119.
fn theirs_after(fen: &str, step: Option<(&str, &str)>) -> cs_tactics::subgoal::setter::TheirSoonest {
    use cs_game::placed::Placed;
    use cs_game::Game;
    let (g, st, gv, p) = sequence_print_setup();
    let j = sequence_print::puzzle::driver::judge(sequence_print::puzzle::GAME);
    let s = cs_game::kernel::KernelGame::from_fen(sequence_print::puzzle::GAME, fen).unwrap().initial();
    let me = g.mover(&s).unwrap();
    let places = g.place_names();
    let at = |n: &str| places.iter().position(|x| x == n).unwrap() as u16;
    let (after, foe) = match step { Some((a, b)) => { let m = g.find_step(&s, at(a), at(b)).expect("a legal step"); (g.apply(&s, &m), g.other(me)) } None => (s.clone(), me) };
    let assembly = Assembly::main();
    let w = sequence_print::puzzle::worth_for(&assembly);
    cs_tactics::subgoal::setter::their_soonest::<sequence_print::puzzle::R, _>(&assembly, &g, &st, &after, foe, &gv, &p, &j, &*w, cs_tactics::limits::Limits::default())
}

#[test]
fn their_soonest_counts_the_goal_for_a_unit_where_it_wins_by_the_exchange() {
    // PLAN 79.119 test (4): on A2 after the step from b1 to b5 the goal for the unit on b5 is counted at 2 own moves (found 1, plus the move it is taken with)
    let t = theirs_after(A2, Some(("b1", "b5")));
    println!("OBS 79.119 A2 after b1b5: {}; open {:?}", t.words(), t.open);
    assert!(t.open.contains(&cs_tactics::subgoal::race::FreeDistance::Found(2)), "the goal for the unit on b5 counts at 2 own moves: {:?}", t.open);
    // after the step from g2 to h3 no goal for a unit is counted as found
    let t = theirs_after(A2, Some(("g2", "h3")));
    println!("OBS 79.119 A2 after g2h3: {}; open {:?}", t.words(), t.open);
    assert!(t.open.iter().all(|d| d.upper().is_none()), "none is counted as found: {:?}", t.open);
}

#[test]
fn a_goal_of_theirs_that_holds_and_wins_by_the_exchange_counts_at_one_own_move() {
    // PLAN 79.119 test (5): a position of the builder's making: their bishop bears on our guarded pawn (a goal that holds) while their rook wins our rook by the exchange; it is their move
    let t = theirs_after("r5k1/8/8/8/8/7b/5PP1/R5K1 b - - 0 1", None);
    println!("OBS 79.119 made position: {}; open {:?}", t.words(), t.open);
    assert!(t.open.contains(&cs_tactics::subgoal::race::FreeDistance::Found(1)), "a goal that holds and wins counts at 1 own move: {:?}", t.open);
    // where the pawn is guarded the goal holds and wins nothing: left out, counted in `no_gain`
    let t = theirs_after("6k1/8/8/8/8/7b/5PP1/R5K1 b - - 0 1", None);
    println!("OBS 79.119 made position, guarded: {}; open {:?}", t.words(), t.open);
    assert!(t.no_gain >= 1, "a goal that wins nothing is counted in no_gain: {}", t.words());
}

#[test]
fn a_segment_whose_way_was_read_against_no_reply_is_planned_and_never_proven() {
    // PLAN 79.119 test (6); PLAN 79.122: the way of such a segment now comes from the goal reader itself (it takes arrival's way together), so the segments are known by their state and not by the words of part C
    let mut seen = 0;
    for (tag, fen) in [("A", A), ("A2", A2), ("M2", M2)] {
        let (note, _, _, _) = note_of(tag, fen);
        for seq in &note.sequences {
            for seg in seq.segments.iter().filter(|s| s.state == SegmentState::Planned) {
                seen += 1;
                assert!(seg.first.is_some() && seg.own_moves >= 1, "{tag}: a planned segment has a first step and its own moves");
            }
        }
    }
    assert!(seen >= 1, "at least one segment is planned");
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
fn on_the_second_made_position_the_rule_holds_whether_it_works_or_not() {
    // PLAN 79.119 READ: on M2 the way taken depends on the clock of the move (a slow first reading spends it and no second way is tried), so whether the sequence works is NOT asserted; what is held is the rule either way
    let (note, _, _, _) = note_of("M2", M2);
    match note.worked {
        Some(i) => {
            let seq = &note.sequences[i];
            assert_eq!(seq.segments[0].state, SegmentState::Proven, "a sequence that works has its first segment proven");
            assert!(seq.segments[0].first.is_some(), "and a first step");
            let theirs = note.theirs.as_ref().expect("their soonest was read before committing");
            let rest = seq.own_moves_whole().max(1) - 1;
            assert!(theirs.open.iter().all(|d| d.lower() > rest), "no goal of theirs counted lands within the own moves left ({rest})");
            assert_eq!(theirs.uncounted, 0, "none could not be counted");
        }
        None => assert!(!note.why_not.is_empty(), "a reason is given"),
    }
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
