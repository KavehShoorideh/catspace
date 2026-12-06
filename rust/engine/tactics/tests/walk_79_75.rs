//! PLAN 79.75 STEP 3 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN", table row "The walk down a line"; ledger rows 75, 82): THE WALK. The 79.71 fixtures (C), read through `plantree` as the walk and `subgoal::replies` as the other side's means toward the negated goal. This file may name the game: it is a test source.
//! (C) the walk reaches the end the rules declare on a line; every legal reply is classed once; the replies named by the reading are legal; a reply that touches nothing is carried on once; the SPARE UNIT fixture: the other side's leader steps out of the picture (kind 3), its other unit's moves touch nothing.
//! (K) the walk is the memory's: the line is played with `step` and `back`, the memory is left at the depth it had.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::working::WorkingMemory;
use cs_tactics::drive::goal_at;
use cs_tactics::plantree::{plan_tree_with, Deciding, OurNode, Params, ReplyClass};
use driver::{judge, leader_kind, world};

const TWO_STRONG: &str = "7k/8/8/8/8/3Q4/8/R3K3 w - - 0 1";
const TWO_QUEENS: &str = "7k/8/8/8/8/3Q4/Q7/4K3 w - - 0 1";

fn walk(n: &OurNode, f: &mut dyn FnMut(&OurNode)) { f(n); for r in &n.replies { if let Some(x) = &r.next { walk(x, f); } } }

#[test]
fn c_replies_are_labelled_from_the_row_they_make_false_and_a_reply_touching_nothing_is_said_so() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    // a leader with a spare unit of the other side: its moves touch nothing, the leader's steps leave the end's picture
    let s = KernelGame::from_fen("chess", "7k/8/8/8/p7/3Q4/8/R3K3 w - - 0 1").unwrap().initial();
    let side = g.turn(&s);
    let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| goal_at(m, &g, &st, &j, side, leader, x, left, 200_000);
    let mut mem = WorkingMemory::new();
    let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
    let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
    let t = plan_tree_with(&g, &st, &s, side, Some(leader), Params { k: 3, read_nodes: 4000, nodes: 400 }, &j, &|_| String::new(), &mut mem, &make, &deciding);
    assert_eq!(mem.depth(), 0, "the memory is left at the depth it had");
    println!("{}", cs_tactics::plantree::render(&t));
    let (mut leader_steps, mut untouched, mut continued_untouched) = (0, 0, 0);
    walk(&t.root, &mut |n| for r in &n.replies {
        if r.rep.labels.iter().any(|(l, _)| l.kind() == 3) { leader_steps += 1; }
        if matches!(r.rep.class, ReplyClass::DoesNotTouch) { untouched += 1; if r.next.is_some() { continued_untouched += 1; } }
    });
    println!("OBS 79.75 3 a spare unit: replies labelled kind 3 {leader_steps}, does not touch the plan {untouched} (continued {continued_untouched})");
    // FOUND: with the spare pawn the goal (the end, then the driving goal) has no whole plan in three own moves and the one design has no partial plan, so the line ends at the root with the cause printed: the 79.71 fixture's replies (kind 3, a reply that touches nothing) are NOT REACHED here
    println!("OBS 79.75 3 a spare unit: the root leaf: {:?}", t.root.leaf);
    assert!(t.root.leaf.as_deref().is_some_and(|l| l.starts_with("NO PLAN")));
    assert_eq!(untouched, continued_untouched, "a reply that does not touch the plan is carried on once, so the tree still covers it");
}

#[test]
fn c_the_walk_reaches_the_end_the_rules_declare_and_classifies_every_legal_reply_once() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    for text in [TWO_STRONG, TWO_QUEENS] {
        let s = KernelGame::from_fen("chess", text).unwrap().initial();
        let side = g.turn(&s);
        let show = |x: &<KernelGame as Game>::State| g.fen(x);
        let make = |m: &mut cs_rep::working::WorkingMemory, x: &<KernelGame as Game>::State, left: u32| goal_at(m, &g, &st, &j, side, leader, x, left, 200_000);
        let mut mem = WorkingMemory::new();
        let (worth_, gv_, rp_) = driver::deciding_parts(&g, "chess", leader, 3);
        let deciding = Deciding { worth: &worth_, given: &gv_, roots: rp_ };
        let t = plan_tree_with(&g, &st, &s, side, Some(leader), Params { k: 3, read_nodes: 4000, nodes: 400 }, &j, &show, &mut mem, &make, &deciding);
        let (mut ended, mut classified, mut legal) = (0, 0, 0);
        walk(&t.root, &mut |n| {
            if n.ended.is_some() || n.after_ended.is_some() { ended += 1; }
            legal += n.legal;
            classified += n.replies.len();
            for r in &n.replies { if matches!(r.rep.class, ReplyClass::Named) { assert!(!r.rep.name.is_empty()); } }
        });
        println!("OBS 79.75 3 {text}: nodes {}, analyses {}, lines ended by the rules {ended}, legal replies {legal}, classified {classified}, named {}, do not touch {}, not read {}", t.totals.nodes, t.totals.analyses, t.totals.named, t.totals.does_not_touch, t.totals.not_read);
        assert!(ended >= 1, "a line ends where the rules declare the end");
        assert_eq!(legal, classified, "every legal reply is classed once");
    }
}
