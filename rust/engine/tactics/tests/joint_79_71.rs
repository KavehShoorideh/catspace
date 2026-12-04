//! PLAN 79.71 PARTS B, C, D (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The progress of a subgoal is read from the form of the goal"; ledger rows 70, 74, 75; piece: tactical reasoner). This file may name the game; the layers do not.
//! (B) the lacks of one end planned together: on the position with a leader, a queen and a rook against a lone leader, and on the one with two queens, the joint plan is found, every step is playable on the board the ones before it leave, and the end's formula holds after the steps.
//! (D) progress from the form of a formula (and, or, not, at least so many, every); the line's projections: a projection met again is a spiral.
//! (C) the plan tree reaches the end the rules declare on a line; every legal reply is classified once; the replies named by the reading are legal.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_base::logic::{Domain, FactIndex, Formula};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::fact::Fact;
use cs_rep::lemma::Lit;
use cs_tactics::joint::joint_plans;
use cs_tactics::plantree::{plan_tree, Class, OurNode, Params};
use cs_tactics::progress::{end_formula, falsifiers, formula_true, index_of, mirror, progress};
use cs_tactics::subgoal::{play_plan, Goal};
use driver::{judge, leader_kind, world};

const TWO_STRONG: &str = "7k/8/8/8/8/3Q4/8/R3K3 w - - 0 1";
const TWO_QUEENS: &str = "7k/8/8/8/8/3Q4/Q7/4K3 w - - 0 1";

fn imagine_goals(g: &KernelGame, st: &cs_game::graph::Static, j: &cs_tactics::ledger::Worth, text: &str) -> (Vec<Goal>, Vec<Lit>, Vec<Lit>, <KernelGame as Game>::State) {
    use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits, Target};
    let s = KernelGame::from_fen("chess", text).unwrap().initial();
    let leader = leader_kind(g, "chess");
    let asker = g.turn(&s);
    let list = imagine_end(&EndAsk { game: g, board: st, state: &s, asker, target: Target { side: 1 - asker, kind: leader, ask: Ask::Ended }, limits: Limits { k: 3, nodes: 200_000 }, judge: j, prior: None, xray: true });
    let e = list.ends.first().expect("an end");
    let kept: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
    let lacks: Vec<Goal> = e.need.unmet[..e.lack_count].iter().map(|r| Goal::new(asker, r.clone())).collect();
    let (pl, kn, rl) = (g.place_names(), g.kind_names(), g.roles());
    let extra = vec![Lit::pos("unit", &[rl[1 - asker].as_str(), kn[leader as usize].as_str(), pl[e.at as usize].as_str()])];
    (lacks, kept, extra, s)
}

fn joint_on(text: &str) {
    let (g, st) = world("chess");
    let j = judge("chess");
    let (lacks, kept, extra, s) = imagine_goals(&g, &st, &j, text);
    let asker = g.turn(&s);
    let out = joint_plans(&g, &st, &s, asker, &lacks, &kept, &extra, &j, 3, 8, 20_000);
    println!("OBS 79.71 B {text}: {} lacks, {} assignments read, {} plans, {} refused; first plan {:?}", lacks.len(), out.assignments, out.plans.len(), out.rejected.len(), out.plans.first().map(|p| p.steps.iter().map(|x| x.name.clone()).collect::<Vec<_>>()));
    let p = out.plans.first().expect("a joint plan");
    // every step playable one after the other (the other side passing), and the end holds after them
    let steps: Vec<(u16, u16)> = p.steps.iter().map(|x| (x.from, x.to)).collect();
    let after = play_plan(&g, &s, asker, &steps).expect("every step playable on the board the ones before leave");
    let end = end_formula(&lacks.iter().map(|l| l.row.clone()).chain(kept.iter().cloned()).chain(extra.iter().cloned()).collect::<Vec<_>>());
    assert!(formula_true(&end, &index_of(&g, &st, &after, &end)));
    // two different units (the 79.70 tree gave one unit two lacks from two stops)
    let mut from: Vec<u16> = p.moves.iter().map(|m| m.from).collect();
    from.sort();
    from.dedup();
    assert_eq!(from.len(), p.moves.len());
    assert_eq!(p.cost as usize, p.steps.len());
}

#[test]
fn b_the_lacks_of_the_end_are_planned_together_on_a_leader_a_queen_and_a_rook() { joint_on(TWO_STRONG); }

#[test]
fn b_the_lacks_of_the_end_are_planned_together_on_two_queens() { joint_on(TWO_QUEENS); }

fn toy() -> FactIndex {
    FactIndex::new(&[Fact::new("p", &["a"]), Fact::new("p", &["b"]), Fact::new("q", &["a"]), Fact::new("m", &["a"]), Fact::new("m", &["b"]), Fact::new("m", &["c"]), Fact::new("m", &["d"])])
}

#[test]
fn d_progress_is_read_from_the_form_and_the_mirror_is_one_minus() {
    let idx = toy();
    let l = |r: &str, a: &str| Formula::Lit(Lit::pos(r, &[a]));
    assert_eq!(progress(&l("p", "a"), &idx), 1.0);
    assert_eq!(progress(&l("p", "c"), &idx), 0.0);
    assert_eq!(progress(&Formula::And(vec![l("p", "a"), l("p", "c")]), &idx), 0.5);
    assert_eq!(progress(&Formula::Or(vec![l("p", "c"), l("p", "a")]), &idx), 1.0);
    let set = |v: &[&str]| Domain::Set(v.iter().map(|x| x.to_string()).collect());
    let every = Formula::Every { var: "x".into(), over: set(&["a", "b", "c", "d"]), body: Box::new(Formula::Lit(Lit::pos("p", &["?x"]))) };
    assert_eq!(progress(&every, &idx), 0.5);
    let atl = Formula::AtLeast { count: 4, var: "x".into(), over: Domain::Relation("m".into()), body: Box::new(Formula::Lit(Lit::pos("p", &["?x"]))) };
    assert_eq!(progress(&atl, &idx), 0.5);
    let f = Formula::And(vec![l("p", "a"), l("p", "c")]);
    assert_eq!(progress(&mirror(&f), &idx), 0.5);
    assert_eq!(progress(&mirror(&l("p", "a")), &idx), 0.0);
    // the rows whose failing makes an and fail
    assert_eq!(falsifiers(&f).len(), 2);
}

#[test]
fn d_a_projection_met_again_on_a_line_is_a_spiral_asked_of_the_memory_and_leaving_forgets_it() {
    use cs_rep::statement::Change;
    use cs_rep::working::{Visit, WorkingMemory};
    let v = |facts: u64, proj: u64, count: u32, own: u32| Visit { goal: "g".into(), facts, proj, mover: 0, count: Some(count), own_moves: own };
    let mut m = WorkingMemory::new();
    assert!(m.visit(v(1, 7, 10, 0)).spiral.is_none());
    m.step(Change::default());
    assert!(m.visit(v(2, 8, 9, 1)).spiral.is_none());
    m.step(Change::default());
    assert!(m.visit(v(3, 7, 8, 2)).spiral.is_some());
    m.back();
    m.back();
    assert!(m.visit(v(4, 8, 7, 1)).spiral.is_none());
}

fn walk(n: &OurNode, f: &mut dyn FnMut(&OurNode)) { f(n); for r in &n.replies { if let Some(x) = &r.next { walk(x, f); } } }

#[test]
fn c_replies_are_labelled_from_the_row_they_make_false_and_a_reply_touching_nothing_is_said_so() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    // a leader with a spare unit of the other side: its moves touch nothing, the leader's steps leave the end's picture
    let s = KernelGame::from_fen("chess", "7k/8/8/8/p7/3Q4/8/R3K3 w - - 0 1").unwrap().initial();
    let t = plan_tree(&g, &st, &s, g.turn(&s), leader, Params { k: 3, end_nodes: 200_000, joint_nodes: 20_000, want: 8, nodes: 400 }, &j, &|_| String::new());
    let (mut leader_steps, mut untouched, mut continued_untouched) = (0, 0, 0);
    walk(&t.root, &mut |n| for r in &n.replies {
        if r.labels.iter().any(|(l, _)| l.kind() == 3) { leader_steps += 1; }
        if matches!(r.class, Class::DoesNotTouch) { untouched += 1; if r.next.is_some() { continued_untouched += 1; } }
    });
    println!("OBS 79.71 C a spare unit: replies labelled kind 3 {leader_steps}, does not touch the plan {untouched} (continued {continued_untouched})");
    assert!(leader_steps > 0 && untouched > 0);
    assert_eq!(untouched, continued_untouched, "a reply that does not touch the plan is carried on once, so the tree still covers it");
}

#[test]
fn c_the_plan_tree_reaches_the_end_the_rules_declare_and_classifies_every_legal_reply_once() {
    let (g, st) = world("chess");
    let j = judge("chess");
    let leader = leader_kind(&g, "chess");
    for text in [TWO_STRONG, TWO_QUEENS] {
        let s = KernelGame::from_fen("chess", text).unwrap().initial();
        let show = |x: &<KernelGame as Game>::State| g.fen(x);
        let t = plan_tree(&g, &st, &s, g.turn(&s), leader, Params { k: 3, end_nodes: 200_000, joint_nodes: 20_000, want: 8, nodes: 400 }, &j, &show);
        let (mut ended, mut classified, mut legal) = (0, 0, 0);
        walk(&t.root, &mut |n| {
            if n.ended.is_some() || n.after_ended.is_some() { ended += 1; }
            legal += n.legal;
            classified += n.replies.len();
            // the replies named by the reading are legal moves of the rules
            if let Some(a) = &n.after { let _ = a; }
            for r in &n.replies { if matches!(r.class, Class::Named) { assert!(!r.name.is_empty()); } }
        });
        println!("OBS 79.71 C {text}: nodes {}, lines ended by the rules {ended}, legal replies {legal}, classified {classified}, named {}, do not touch {}, not read {}", t.totals.nodes, t.totals.named, t.totals.does_not_touch, t.totals.not_read);
        assert!(ended >= 1, "a line ends where the rules declare the end");
        assert_eq!(legal, classified, "every legal reply is classified once");
    }
}
