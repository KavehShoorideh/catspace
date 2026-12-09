//! PLAN 79.115 STAGE 1, THE GAME-FREE CORE of `subgoal::race` on small made graphs (distances by hand). The graph here is the test's own: a list of own-move edges for a side, a set of goal nodes, and a flag per node for whether the other side may pass there; `Reach::within(k)` is answered by a few lines of the test (arrival's question on a made graph: at most k own moves, the other side passing between them, so a node where the other side may not pass ends the walk; the goal holding at the start is nought moves).
//! Run: `timeout 600 cargo test --offline --release -p cs_tactics --test race_79_115_core`.
use cs_tactics::subgoal::race::{free_distance, race, AnyOf, First, FreeDistance, FreeDistance::{Found, NotFound}, Reach};
use std::collections::BTreeSet;

struct Graph { edges: Vec<(u32, u32)>, goal: BTreeSet<u32>, no_pass: BTreeSet<u32>, start: u32 }

impl Reach for Graph {
    fn within(&mut self, k: u32) -> Result<bool, String> {
        if self.goal.contains(&self.start) { return Ok(true); }
        let mut now: BTreeSet<u32> = [self.start].into();
        for _ in 0..k {
            let mut next = BTreeSet::new();
            for n in &now {
                // the other side passes at a node after our move: a node where it may not pass cannot be walked on (said as an error where the walk meets it)
                if self.no_pass.contains(n) { return Err(format!("the other side cannot be passed at node {n}")); }
                for (a, b) in &self.edges { if a == n { next.insert(*b); } }
            }
            if next.iter().any(|n| self.goal.contains(n)) { return Ok(true); }
            now = next;
        }
        Ok(false)
    }
}

fn graph(edges: &[(u32, u32)], goal: &[u32], start: u32) -> Graph { Graph { edges: edges.to_vec(), goal: goal.iter().copied().collect(), no_pass: BTreeSet::new(), start } }

#[test]
fn a_line_of_three_moves() {
    let e = [(0, 1), (1, 2), (2, 3)];
    assert_eq!(free_distance(&mut graph(&e, &[3], 0), 3), Ok(Found(3)));
    assert_eq!(free_distance(&mut graph(&e, &[3], 0), 5), Ok(Found(3)), "a larger limit changes nothing found");
    assert_eq!(free_distance(&mut graph(&e, &[3], 0), 2), Ok(NotFound(2)), "not found inside two own moves is said with the limit");
    assert_eq!(free_distance(&mut graph(&e, &[3], 0), 0), Ok(NotFound(0)));
    assert_eq!(free_distance(&mut graph(&e, &[3], 1), 3), Ok(Found(2)));
}

#[test]
fn the_goal_that_holds_is_nought_moves() {
    assert_eq!(free_distance(&mut graph(&[(0, 1)], &[0], 0), 3), Ok(Found(0)));
}

#[test]
fn the_least_of_two_ways_is_taken() {
    // 0 -> 1 -> 4 (goal) in two; 0 -> 2 -> 3 -> 4 in three
    let e = [(0, 1), (1, 4), (0, 2), (2, 3), (3, 4)];
    assert_eq!(free_distance(&mut graph(&e, &[4], 0), 4), Ok(Found(2)));
}

#[test]
fn no_way_at_all_is_not_found_with_the_limit() {
    let e = [(0, 1), (1, 0)];
    assert_eq!(free_distance(&mut graph(&e, &[9], 0), 6), Ok(NotFound(6)));
}

#[test]
fn a_choice_of_goals_is_the_least_over_them() {
    let e = [(0, 1), (1, 2), (2, 3)];
    let mut any = AnyOf(vec![graph(&e, &[3], 0), graph(&e, &[2], 0)]);
    assert_eq!(free_distance(&mut any, 3), Ok(Found(2)));
}

#[test]
fn a_position_where_the_other_side_cannot_be_passed_is_said() {
    let mut gr = graph(&[(0, 1), (1, 2)], &[2], 0);
    gr.no_pass.insert(1);
    assert!(free_distance(&mut gr, 3).is_err(), "a count that needs the pass where there is none says so, it does not invent a distance");
}

#[test]
fn the_race_by_hand() {
    let r = |a, bs: &[FreeDistance]| race(a, bs).first;
    // found against found: they move first, so a tie is theirs
    assert_eq!(r(Found(2), &[Found(3)]), First::Ours);
    assert_eq!(r(Found(2), &[Found(2)]), First::Theirs);
    assert_eq!(r(Found(3), &[Found(2)]), First::Theirs);
    assert_eq!(r(Found(0), &[Found(1)]), First::Ours);
    // they have no goal: ours, if ours is found
    assert_eq!(r(Found(1), &[]), First::Ours);
    assert_eq!(race(Found(1), &[]).theirs, None);
    // ours not found inside 3 (so more than 3): theirs at 2 is first whatever ours is; theirs at 5 says nothing
    assert_eq!(r(NotFound(3), &[Found(2)]), First::Theirs);
    assert_eq!(r(NotFound(3), &[Found(4)]), First::Theirs, "4 <= 4 = the least ours can be");
    assert_eq!(r(NotFound(3), &[Found(5)]), First::Unknown);
    assert_eq!(r(NotFound(3), &[]), First::Unknown, "ours is not found: ours first cannot be said");
    // theirs not found inside 3 (more than 3): ours at 2 is first; ours at 3 is first (3 < 4); at 4 it is not said
    assert_eq!(r(Found(2), &[NotFound(3)]), First::Ours);
    assert_eq!(r(Found(3), &[NotFound(3)]), First::Ours);
    assert_eq!(r(Found(4), &[NotFound(3)]), First::Unknown, "theirs may be exactly 4: a tie is theirs");
    assert_eq!(r(NotFound(3), &[NotFound(3)]), First::Unknown);
    // several goals of theirs: one found and one not found below it can still be nearer than the found one
    assert_eq!(r(Found(2), &[NotFound(1), Found(5)]), First::Unknown, "the goal not found within 1 may be at 2: a tie is theirs");
    assert_eq!(r(Found(2), &[NotFound(2), Found(5)]), First::Ours);
    assert_eq!(r(Found(4), &[NotFound(1), Found(3)]), First::Theirs, "a found 3 is at most 3, which is not above 4");
    let x = race(Found(4), &[Found(7), Found(3), NotFound(2)]);
    assert_eq!(x.theirs, Some(Found(3)), "the least found");
    let y = race(Found(4), &[NotFound(2), NotFound(5)]);
    assert_eq!(y.theirs, Some(NotFound(2)), "no goal found: the smallest limit");
}

#[test]
fn a_race_on_two_made_graphs() {
    // ours: 0 -> 1 -> 2 (goal): a = 2; theirs: 10 -> 11 -> 12 -> 13 (goal): b = 3, and a second goal of theirs: 10 -> 14 (goal): b = 1
    let a = free_distance(&mut graph(&[(0, 1), (1, 2)], &[2], 0), 3).unwrap();
    let b1 = free_distance(&mut graph(&[(10, 11), (11, 12), (12, 13)], &[13], 10), 3).unwrap();
    let b2 = free_distance(&mut graph(&[(10, 14)], &[14], 10), 3).unwrap();
    assert_eq!((a, b1, b2), (Found(2), Found(3), Found(1)));
    assert_eq!(race(a, &[b1]).first, First::Ours);
    assert_eq!(race(a, &[b1, b2]).first, First::Theirs);
    assert_eq!(race(a, &[b1, b2]).theirs, Some(Found(1)));
}

#[test]
fn the_text_says_what_the_count_is() {
    let w = race(Found(2), &[Found(3)]).words();
    assert!(w.contains("LEAST") && w.contains("not a proof") && w.contains("own moves"), "{w}");
    let w = race(NotFound(3), &[]).words();
    assert!(w.contains("not found within 3 own moves") && w.contains("no goal of theirs"), "{w}");
}
