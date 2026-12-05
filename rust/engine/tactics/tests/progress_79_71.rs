//! PLAN 79.71 PART D (kept through the one face of plan 79.75; the walk's tests are in walk_79_75.rs, the lacks had together in and_79_75.rs) (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The progress of a subgoal is read from the form of the goal"; ledger rows 70, 74, 75; piece: tactical reasoner). This file may name the game; the layers do not.
//! (B) the lacks of one end planned together: on the position with a leader, a queen and a rook against a lone leader, and on the one with two queens, the joint plan is found, every step is playable on the board the ones before it leave, and the end's formula holds after the steps.
//! (D) progress from the form of a formula (and, or, not, at least so many, every); the line's projections: a projection met again is a spiral.
//! (C) the plan tree reaches the end the rules declare on a line; every legal reply is classified once; the replies named by the reading are legal.
use cs_base::logic::{Domain, FactIndex, Formula};
use cs_rep::fact::Fact;
use cs_rep::lemma::Lit;
use cs_tactics::progress::{falsifiers, mirror, progress};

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
    let set = |v: &[&str]| Domain::Set(v.iter().map(|x| cs_base::logic::Sym::of(x)).collect());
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

