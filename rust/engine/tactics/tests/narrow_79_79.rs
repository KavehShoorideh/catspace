//! PLAN 79.79 STEPS 2 AND 3, THE TESTS FROM BOTH SIDES THAT THE READ SET IS WHAT THE ENTRY ASKED (SYSTEM_SPEC 11 block "A fact is held as numbers, not as text ... an entry's read set is what it asked, recorded by the memory, not what it declares"; ledger rows 77, 78, 86, 89). This file may name the game: it is a test source.
//! TOO WIDE: a named far move marks none of a named means' entries, a move onto a place between the unit and its stop marks it, and an entry of kind means or defect has made no `wide` call (the one wide call that remains is the list of means of a goal: the units of its side).
//! TOO NARROW is held by `memory_79_75` (the memory carried equals a fresh analysis, no difference). The reader's own tests are at the end (unit tests of the piece).
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_base::logic::{FactIndex, Sym};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::fact::Fact;
use cs_rep::lemma::Lit;
use cs_rep::working::{EntryId, WorkingMemory};
use cs_tactics::subgoal::asked::CAUSE_OWN_UNITS;
use cs_tactics::subgoal::{analyse, change_of, Goal, Limits, HOPEFUL_PRIORITY};
use driver::{judge, world};

/// A rook on a1 and the white king on g1 against the black king on g8: the rook may stop on a5 (the line a2, a3, a4 between) or on e1 (b1, c1, d1 between).
const OPEN: &str = "6k1/8/8/8/8/8/8/R5K1 w - - 0 1";
/// The same with the black king far from the rook's lines (h8): a move that touches no place the means reads.
const FAR: &str = "7k/8/8/8/8/8/8/R5K1 w - - 0 1";
/// The same with a black pawn on a3, a place between the rook and its stop a5 (the other side's units may stand anywhere).
const BETWEEN: &str = "6k1/8/8/8/8/p7/8/R5K1 w - - 0 1";

fn row(text: &str) -> Lit {
    let w: Vec<&str> = text.split_whitespace().collect();
    Lit::pos(w[0], &w[1..])
}

/// The entries of kind `kind` whose name holds `needle`.
fn named(mem: &WorkingMemory, kind: &str, needle: &str) -> Vec<EntryId> { mem.by_kind(kind).into_iter().filter(|id| mem.get(*id).is_some_and(|e| e.statement.id.contains(needle))).collect() }

#[test]
fn a_far_move_marks_none_of_a_named_means_and_a_move_between_marks_it() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let places = g.place_names();
    let p = |n: &str| places.iter().position(|x| x == n).unwrap();
    let s = KernelGame::from_fen("chess", OPEN).unwrap().initial();
    let mut mem = WorkingMemory::new();
    let goal = Goal::new(0, row("bear white ?k ?p e5"));
    let a = analyse(&g, &st, &s, 0, &[goal], &HOPEFUL_PRIORITY, &j, Limits::new(2, 400), &mut mem, None);
    println!("OBS 79.79 narrow: {} entries; goals opened {}", mem.len(), a.stats.goals);
    // the named means: the rook from a1 to a5
    let needle = format!("Means {{ kind: {}, from: {}, stop: {}, how: Step }}", 3, p("a1"), p("a5"));
    let kind_of_rook = g.kind_names().iter().position(|k| k == "rook").unwrap();
    let needle = needle.replace("kind: 3", &format!("kind: {kind_of_rook}"));
    let means = named(&mem, "means", &needle);
    assert!(!means.is_empty(), "the means a1 to a5 is an entry of the analysis");
    let mut watched: Vec<EntryId> = means.clone();
    // its defects are entries too (the line a2 to a4 is open: none), so the means itself is what is watched
    let far = KernelGame::from_fen("chess", FAR).unwrap().initial();
    let c_far = change_of(&g, &st, &s, &far);
    let marked_far = mem.would_mark(&c_far);
    println!("OBS 79.79 narrow: the far move (the other leader g8 to h8) would mark {} of {} entries", marked_far.len(), mem.len());
    assert!(watched.iter().all(|m| !marked_far.contains(m)), "a far move marks none of the means' entries");
    let between = KernelGame::from_fen("chess", BETWEEN).unwrap().initial();
    let c_between = change_of(&g, &st, &s, &between);
    let marked_between = mem.would_mark(&c_between);
    println!("OBS 79.79 narrow: the unit standing on a3 (between a1 and a5) would mark {} of {} entries", marked_between.len(), mem.len());
    watched.sort();
    assert!(watched.iter().all(|m| marked_between.contains(m)), "a move onto a place between the unit and its stop marks the means");
}

#[test]
fn no_means_and_no_defect_has_made_a_wide_call_and_the_goal_list_names_its_cause() {
    let (g, st) = world("chess");
    let j = judge("chess");
    for fen in [OPEN, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "6k1/8/8/8/8/P7/8/R5K1 w - - 0 1"] {
        let s = KernelGame::from_fen("chess", fen).unwrap().initial();
        let mut mem = WorkingMemory::new();
        let goals = [Goal::new(0, row("bear white ?k ?p a7")), Goal::new(0, row("bear white ?k ?p f7")), Goal::new(0, row("bear white ?k ?p e5"))];
        let _ = analyse(&g, &st, &s, 0, &goals, &HOPEFUL_PRIORITY, &j, Limits::new(2, 400), &mut mem, None);
        let wides = mem.wide_entries();
        let (mut goal_wides, mut other) = (0, 0);
        for (id, kind, causes) in &wides {
            if kind == "goal" { goal_wides += 1; assert!(causes.iter().all(|c| c == CAUSE_OWN_UNITS), "the one cause that remains: {causes:?}"); } else { other += 1; println!("OBS 79.79 wide: entry {id} kind {kind} made a wide call {causes:?}"); }
        }
        println!("OBS 79.79 wide: {fen}: {} entries, {goal_wides} goal entries with the one wide call ({CAUSE_OWN_UNITS}), {other} entries of kind means or defect with a wide call", mem.len());
        assert_eq!(other, 0, "no entry of kind means or defect makes a wide call");
        for kind in ["means", "defect"] { for id in mem.by_kind(kind) { assert!(mem.wide_causes_of(id).is_empty()); } }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------ the reader (unit tests of the piece)

#[test]
fn the_reader_records_what_is_asked_and_a_wide_call_is_counted() {
    let facts = vec![Fact::new("unit", &["white", "rook", "a1"]), Fact::new("unit", &["black", "king", "g8"]), Fact::new("bear", &["white", "rook", "a1", "a2"])];
    let idx = FactIndex::new(&facts);
    let mem = WorkingMemory::new();
    let rd = mem.reader(&idx);
    let (unit, bear) = (Sym::of("unit"), Sym::of("bear"));
    assert_eq!(rd.rows(unit, &[None, None, Some(Sym::of("a1"))]).len(), 1);
    assert!(rd.holds(&Fact::new("bear", &["white", "rook", "a1", "a2"])));
    assert!(!rd.holds(&Fact::new("bear", &["white", "rook", "a1", "a3"])));
    assert_eq!(rd.rows(unit, &[None, None, Some(Sym::of("a1"))]).len(), 1);
    let w = rd.wide("the whole unit relation", unit, 3);
    assert_eq!(w.len(), 2);
    let _ = bear;
    let read = rd.finish();
    // three pointed literals (the repeated question is recorded once) and the wide one
    assert_eq!(read.pattern.len(), 4);
    assert_eq!(read.wides, vec!["the whole unit relation".to_string()]);
    // a section holds what was asked since it began, even what was asked before
    let rd = mem.reader(&idx);
    rd.rows(unit, &[None, None, Some(Sym::of("a1"))]);
    rd.section_begin();
    rd.rows(unit, &[None, None, Some(Sym::of("a1"))]);
    assert_eq!(rd.section().len(), 1);
    assert_eq!(rd.finish().pattern.len(), 1);
}

#[test]
fn an_entry_marked_by_its_own_row_is_marked_directly_and_one_marked_through_its_means_is_not() {
    use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
    use cs_rep::working::Entry;
    let mut mem = WorkingMemory::new();
    let st = |id: &str, pattern: Vec<Lit>| Statement { id: id.into(), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    let (means, _) = mem.put_named(Entry::new(st("means", vec![Lit::pos("with", &["m"]), Lit::pos("unit", &["?o", "?k", "a1"])]), "t", "means")).unwrap();
    let (goal, _) = mem.put_named(Entry::new(st("goal", vec![Lit::pos("with", &["g"])]), "t", "goal").depending_on(&[means])).unwrap();
    let (again, fresh) = mem.put_named(Entry::new(st("goal", vec![Lit::pos("with", &["g"]), Lit::pos("unit", &["?o", "?k", "b1"])]), "t", "goal")).unwrap();
    assert!(!fresh && again == goal, "an entry is known by its name, not by what it read");
    let t = mem.touch(&Change { added: vec![Fact::new("unit", &["white", "rook", "a1"])], removed: vec![], keys: vec![] });
    assert!(t.marked.contains(&means) && t.marked.contains(&goal));
    assert!(mem.marked_directly(means) && !mem.marked_directly(goal), "the goal is marked through its means only");
}
