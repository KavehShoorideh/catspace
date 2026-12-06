//! PLAN 79.92 STEP 3, THE TESTS OF THE PIECE (SYSTEM_SPEC 11 block "What is known from having read a position is held in the working memory ...", (a); ledger rows 93, 89, 77): the imagined ends kept as an entry of the working memory (`subgoal::kept`). This file may name the game: it is a test source. The piece only: no set of positions.
//! THE PROPERTY (the plan's): asked twice at one node, a reading is made once, found once, and equal; after a step and back it is found again; after a step (the same position asked, the step having marked the entry) it is made anew, and the entry the step's `back` restores is the one before.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::endpicture::{imagine_end, imagine_nearest, lists_equal, picture_at, Ask, EndAsk, Limits, Target};
use cs_tactics::subgoal::entries::{change_of, OWNER, OWNER_THEIRS};
use cs_tactics::subgoal::kept::{imagined, made_of, pictures_at, Imagining, KIND_IMAGINED};
use driver::{judge, leader_kind, world};

const GAME: &str = "chess";
const POSITION: &str = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";

fn ask<'a>(g: &'a KernelGame, st: &'a cs_tactics::sheet::base_graph::Static, s: &'a <KernelGame as Game>::State, j: &'a cs_tactics::ledger::Worth, leader: u8, asker: usize) -> EndAsk<'a, KernelGame, cs_tactics::ledger::Worth> {
    EndAsk { game: g, board: st, state: s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: Limits { k: 2, nodes: 200_000 }, judge: j, prior: None, xray: true }
}

#[test]
fn a_asked_twice_at_one_node_made_once_found_once_and_equal() {
    let (g, st) = world(GAME);
    let (leader, j) = (leader_kind(&g, GAME), judge(GAME));
    let s = KernelGame::from_fen(GAME, POSITION).unwrap().initial();
    let a = ask(&g, &st, &s, &j, leader, 0);
    let mut mem = WorkingMemory::new();
    mem.set_us(0);
    let first = imagined(&mut mem, &a, Imagining::All);
    let ids = mem.by_kind(KIND_IMAGINED);
    assert_eq!(ids.len(), 1, "one entry");
    assert_eq!((made_of(&mem, ids[0]), mem.meetings(ids[0])), (1, 0), "made once, not yet met again");
    let second = imagined(&mut mem, &a, Imagining::All);
    assert_eq!(mem.by_kind(KIND_IMAGINED).len(), 1, "still one entry");
    assert_eq!((made_of(&mem, ids[0]), mem.meetings(ids[0])), (1, 1), "made once, found once");
    assert!(lists_equal(&first, &second).is_empty(), "the list found again is the list made: {:?}", lists_equal(&first, &second));
    assert!(lists_equal(&second, &imagine_end(&a)).is_empty(), "and the list made by endpicture itself");
    assert_eq!(first.nodes, second.nodes);
    // the answer's own entry is under the owner of the side it is about: the asker 0 is the memory's side
    assert_eq!(mem.get(ids[0]).unwrap().owner, OWNER);
    println!("OBS 79.92 test a: the first end of the list at a node: made {}, met again {}", made_of(&mem, ids[0]), mem.meetings(ids[0]));
}

#[test]
fn b_after_a_step_and_back_it_is_found_again_and_after_a_step_it_is_made_anew() {
    let (g, st) = world(GAME);
    let (leader, j) = (leader_kind(&g, GAME), judge(GAME));
    let s = KernelGame::from_fen(GAME, POSITION).unwrap().initial();
    let a = ask(&g, &st, &s, &j, leader, 0);
    let mut mem = WorkingMemory::new();
    mem.set_us(0);
    let first = imagined(&mut mem, &a, Imagining::All);
    let id = mem.by_kind(KIND_IMAGINED)[0];
    // a step that changes the units: the entry reads the whole position, so it is marked
    let m0 = g.moves(&s)[0].clone();
    let s2 = g.apply(&s, &m0);
    mem.step(change_of(&g, &st, &s, &s2));
    assert!(mem.marked(id), "a step marks an entry that reads the whole position");
    // the position asked is the same: the entry is marked, so the reading is made anew (and equal)
    let again = imagined(&mut mem, &a, Imagining::All);
    assert_eq!(made_of(&mem, id), 2, "made anew after the step");
    assert!(lists_equal(&first, &again).is_empty());
    assert!(!mem.marked(id), "the owner read it again");
    // back: the node's journal restores the entry as it was before the step: made once, unmarked, found again
    assert!(mem.back());
    assert_eq!(made_of(&mem, id), 1, "back restores the entry the step found");
    assert!(!mem.marked(id), "and unmarked");
    let found = imagined(&mut mem, &a, Imagining::All);
    assert_eq!(made_of(&mem, id), 1, "found again after a step and back");
    assert!(lists_equal(&first, &found).is_empty());
    // the position after the step is another entry (the name holds the position)
    let a2 = ask(&g, &st, &s2, &j, leader, 1);
    let _ = imagined(&mut mem, &a2, Imagining::Nearest);
    assert_eq!(mem.by_kind(KIND_IMAGINED).len(), 2);
    // the other side's reading is kept in the part of the memory for them
    let other = mem.by_kind(KIND_IMAGINED).into_iter().find(|i| *i != id).unwrap();
    assert_eq!(mem.get(other).unwrap().owner, OWNER_THEIRS);
    println!("OBS 79.92 test b: after a step made {}, after back {}; entries {}", 2, made_of(&mem, id), mem.by_kind(KIND_IMAGINED).len());
}

#[test]
fn c_the_nearest_and_the_end_at_a_place_and_the_pictures_are_entries_equal_to_the_readings() {
    let (g, st) = world(GAME);
    let (leader, j) = (leader_kind(&g, GAME), judge(GAME));
    let s = KernelGame::from_fen(GAME, POSITION).unwrap().initial();
    let a = ask(&g, &st, &s, &j, leader, 0);
    let mut mem = WorkingMemory::new();
    mem.set_us(0);
    let all = imagined(&mut mem, &a, Imagining::All);
    let near = imagined(&mut mem, &a, Imagining::Nearest);
    assert_eq!(mem.by_kind(KIND_IMAGINED).len(), 2, "the two askings are two entries");
    assert!(lists_equal(&near, &imagine_nearest(&a)).is_empty());
    assert_eq!(near.ends.first().map(|e| &e.at_name), all.ends.first().map(|e| &e.at_name), "the nearest is the first of the list");
    let q = all.ends.first().expect("an end").at;
    let at = imagined(&mut mem, &a, Imagining::At(q, 200_000));
    let at2 = imagined(&mut mem, &a, Imagining::At(q, 200_000));
    assert_eq!(at.ends.len(), at2.ends.len());
    assert_eq!(at.nodes, at2.nodes);
    let direct = cs_tactics::endpicture::imagine_at(&a, q, 200_000);
    assert_eq!((at.ends.len(), at.nodes), (direct.0.iter().count(), direct.1));
    let p1 = pictures_at(&mut mem, &a, q);
    let p2 = pictures_at(&mut mem, &a, q);
    let p0 = picture_at(&a, q);
    assert_eq!((p1.len(), p2.len()), (p0.len(), p0.len()));
    for (x, y) in p1.iter().zip(p0.iter()) { assert_eq!(x.need.unmet.len(), y.need.unmet.len()); assert_eq!(x.line, y.line); assert_eq!(x.lack_count, y.lack_count); }
    let kept: Vec<u64> = mem.by_kind(KIND_IMAGINED).iter().map(|i| mem.meetings(*i)).collect();
    println!("OBS 79.92 test c: {} entries, met again {:?}", kept.len(), kept);
    assert_eq!(mem.by_kind(KIND_IMAGINED).len(), 3, "the pictures are not kept: the all, the nearest and the end at a place are the entries");
    assert_eq!(mem.by_kind(KIND_IMAGINED).iter().filter(|i| mem.meetings(**i) == 1).count(), 1, "the end at a place was found again");
}

#[test]
fn d_a_reading_with_a_prior_is_not_kept_and_every_entry_reads_the_whole_position_with_its_cause_said() {
    let (g, st) = world(GAME);
    let (leader, j) = (leader_kind(&g, GAME), judge(GAME));
    let s = KernelGame::from_fen(GAME, POSITION).unwrap().initial();
    let a = ask(&g, &st, &s, &j, leader, 0);
    let mut mem = WorkingMemory::new();
    let _ = imagined(&mut mem, &a, Imagining::All);
    let id = mem.by_kind(KIND_IMAGINED)[0];
    let causes = mem.wide_causes_of(id);
    assert!(!causes.is_empty() && causes.iter().all(|c| c.contains("whole position")), "the wide read says its cause: {causes:?}");
    let prior = cs_tactics::endpicture::Prior::new(&st);
    let b = EndAsk { prior: Some(&prior), ..ask(&g, &st, &s, &j, leader, 0) };
    let before = mem.len();
    let _ = imagined(&mut mem, &b, Imagining::All);
    assert_eq!(mem.len(), before, "an asking that gives a prior is not kept");
}
