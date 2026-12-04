//! PLAN 79.73: THE TESTS OF THE WORKING MEMORY'S CONTAINER (rep/src/working.rs; SYSTEM_SPEC 11 "Layer 1 holds the observables and the one container", "The working memory is kept true by events"). Loose: facts that name no game, and the generated games of the fixtures
//! (positions as sets of facts, changes between them, nothing of the rules asked). Counts are printed as OBS lines.
//! Untested (debt): a very long path (depth in the thousands), a remove under a node with marked dependents, a replace that raises the cost of a cycle in a deep chain, the memory read back from a file written by an older format.
mod common;
use common::fixtures;
use cs_base::logic::{Domain, Formula};
use cs_base::sets::Set;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
use cs_rep::working::{Visit, formula_from_json, formula_to_json, Edge, Entry, EntryId, Gap, WorkingMemory};
use cs_rep::Fact;
use std::collections::BTreeSet;

fn stmt(id: &str, pattern: Vec<Lit>, also: &[&str]) -> Statement {
    Statement { id: id.to_string(), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: also.iter().map(|s| s.to_string()).collect() }
}
fn lit_of(f: &Fact, vars: bool) -> Lit {
    if vars { Lit { neg: false, relation: f.relation.clone(), args: (0..f.args.len()).map(|i| Arg::Var(format!("v{i}"))).collect() } }
    else { Lit { neg: false, relation: f.relation.clone(), args: f.args.iter().map(|a| Arg::Const(a.clone())).collect() } }
}
fn fact(r: &str, a: &[&str]) -> Fact { Fact::new(r, a) }
fn entry(id: &str, f: &Fact, kind: &str) -> Entry { Entry::new(stmt(id, vec![lit_of(f, false)], &[]), "layer_x", kind) }

#[test]
fn an_entry_put_twice_is_held_once_and_the_meeting_is_counted_and_everything_is_written_and_read_back() {
    let mut m = WorkingMemory::new();
    let f = fact("r", &["p", "q"]);
    let a = m.put(entry("one", &f, "goal")).unwrap();
    let b = m.put(entry("two", &f, "goal")).unwrap();
    assert_eq!(a, b);
    assert_eq!((m.len(), m.meetings(a), m.meetings_total()), (1, 1, 1));
    let other_kind = m.put(entry("three", &f, "defect")).unwrap();
    let other_owner = m.put(Entry::new(stmt("four", vec![lit_of(&f, false)], &[]), "layer_y", "goal")).unwrap();
    assert!(other_kind != a && other_owner != a && other_kind != other_owner);
    assert_eq!((m.by_kind("goal"), m.by_kind("defect"), m.by_owner("layer_y"), m.len()), (vec![a, other_owner], vec![other_kind], vec![other_owner], 3));
    let dep = m.put(Entry::new(stmt("five", vec![], &["key:1"]), "layer_x", "verdict").depending_on(&[a, a, other_kind])).unwrap();
    assert_eq!(m.get(dep).unwrap().depends_on, vec![a, other_kind]);
    assert_eq!(m.dependents_of(a), vec![dep]);
    assert!(m.put(Entry::new(stmt("six", vec![], &[]), "o", "k").depending_on(&[999])).is_err(), "a dependence on nothing held is refused");
    assert!(m.remove(a).is_err(), "what another depends on is not removed");
    for id in m.by_kind("goal").into_iter().chain(m.by_kind("verdict")) { let e = m.get(id).unwrap().clone(); assert_eq!(Entry::from_json(&e.to_json()).unwrap(), e); }
    let text = m.to_json();
    let back = WorkingMemory::from_json(&serde_json::from_str(&text.to_string()).unwrap()).unwrap();
    assert_eq!(back.to_json(), text);
    assert_eq!(back.readers_of(&f).len(), 3, "the index is rebuilt by reading back");
    println!("OBS 79.73 T1: put the same entry twice -> {} held, meetings counted {}; 5 entries written and read back identical", m.len(), m.meetings_total());
}

#[test]
fn a_chain_of_three_entries_falls_from_one_fact_and_the_owner_reads_them_again_one_by_one() {
    let mut m = WorkingMemory::new();
    let (f, g) = (fact("r", &["p", "q"]), fact("s", &["t"]));
    let a = m.put(entry("a", &f, "base")).unwrap();
    let b = m.put(Entry::new(stmt("b", vec![lit_of(&g, false)], &[]), "layer_x", "mid").depending_on(&[a])).unwrap();
    let c = m.put(Entry::new(stmt("c", vec![], &[]), "layer_x", "top").depending_on(&[b])).unwrap();
    let lone = m.put(entry("lone", &fact("r", &["z", "z"]), "base")).unwrap();
    let t = m.touch(&Change { added: vec![f.clone()], ..Default::default() });
    let mut got = t.marked.clone();
    got.sort();
    assert_eq!(got, vec![a, b, c]);
    assert!(!m.marked(lone) && m.len() == 4);
    assert_eq!(m.get(a).unwrap().statement.id, "a", "marked, not removed");
    assert!(m.touch(&Change { added: vec![f.clone()], ..Default::default() }).marked.is_empty(), "already marked: nothing new");
    assert!(m.clear(a).unwrap() && !m.clear(a).unwrap());
    assert!(m.marked(b) && m.marked(c));
    // b read again and it changed: c is marked (it already is); a read again and it stands
    m.clear(c).unwrap();
    let t2 = m.replace(b, Entry::new(stmt("bb2", vec![lit_of(&g, true)], &[]), "layer_x", "mid").depending_on(&[a])).unwrap();
    assert_eq!(t2.marked, vec![c]);
    assert!(!m.marked(b));
    assert!(m.replace(a, Entry::new(stmt("a", vec![], &[]), "layer_x", "base").depending_on(&[c])).is_err(), "a cycle is refused");
    // a key a change names fells the entries that read it, and what depends on them
    let k = m.put(Entry::new(stmt("k", vec![], &["key:9"]), "layer_x", "keyed")).unwrap();
    let kd = m.put(Entry::new(stmt("kd", vec![], &[]), "layer_x", "keyed_over").depending_on(&[k])).unwrap();
    let t3 = m.touch(&Change { keys: vec!["key:9".into()], ..Default::default() });
    let mut got = t3.marked.clone();
    got.sort();
    assert_eq!(got, vec![k, kd]);
    println!("OBS 79.73 T2: chain of three from one fact: marked {} of {} held (the lone reader of another row left alone); things looked at {}", t.marked.len(), m.len(), t.looked_at);
}

#[test]
fn a_change_touches_exactly_the_readers_and_their_dependents_and_looks_at_far_fewer_than_the_store_holds() {
    for fx in fixtures() {
        let game = &fx.games[0];
        let first = &game[0].facts;
        let mut m = WorkingMemory::new();
        let mut ids: Vec<EntryId> = vec![];
        for (i, f) in first.iter().enumerate() {
            ids.push(m.put(entry(&format!("r{i}"), f, &format!("row{i}"))).unwrap());
            if i % 5 == 0 { ids.push(m.put(Entry::new(stmt(&format!("w{i}"), vec![lit_of(f, true)], &[]), "layer_x", &format!("wide{i}"))).unwrap()); }
        }
        let base = ids.len();
        for (n, base_id) in ids.clone().iter().enumerate().filter(|(n, _)| n % 7 == 0) {
            let d1 = m.put(Entry::new(stmt(&format!("d{n}"), vec![], &[]), "layer_y", &format!("d1_{n}")).depending_on(&[*base_id])).unwrap();
            m.put(Entry::new(stmt(&format!("e{n}"), vec![], &[]), "layer_y", &format!("d2_{n}")).depending_on(&[d1])).unwrap();
        }
        let held = m.len();
        assert!(held > 30 && base < held, "{held}");
        let (mut touches, mut looked, mut hits_total) = (0usize, 0usize, 0usize);
        for (_, after) in game.iter().zip(game.iter().skip(1)).map(|(a, b)| (a, b)) {
            let (added, removed) = after.since.clone().unwrap();
            let c = Change { added, removed, keys: vec![] };
            for id in m.marked_ids() { m.clear(id).unwrap(); }
            // the plain pass over the store, the reference
            let mut want: BTreeSet<EntryId> = (0..m.len() as u64 + 1000).filter(|id| m.get(*id).is_some_and(|e| e.statement.falls_by(&c))).collect();
            loop {
                let more: BTreeSet<EntryId> = want.iter().flat_map(|id| m.dependents_of(*id)).filter(|d| !want.contains(d)).collect();
                if more.is_empty() { break; }
                want.extend(more);
            }
            let t = m.touch(&c);
            let got: BTreeSet<EntryId> = t.marked.iter().copied().collect();
            assert_eq!(got, want, "{}: the marked are the readers and their dependents", fx.file);
            touches += 1;
            looked += t.looked_at;
            hits_total += got.len();
        }
        println!("OBS 79.73 T3 {}: store holds {held} entries; {touches} changes of one generated game; entries marked in all {hits_total}; things looked at in all {looked} (mean {:.1} a change, the store {held}); every touch equal to the plain pass over the store", fx.file, looked as f64 / touches as f64);
        assert!((looked as f64 / touches as f64) < held as f64 / 2.0, "a touch is not a pass over the store");
    }
}

#[test]
fn step_then_back_restores_the_store_and_a_path_of_steps_is_undone_one_by_one() {
    for fx in fixtures() {
        let game = &fx.games[0];
        let mut m = WorkingMemory::new();
        let mut ids = vec![];
        for (i, f) in game[0].facts.iter().enumerate().filter(|(i, _)| i % 4 == 0) { ids.push(m.put(entry(&format!("r{i}"), f, &format!("row{i}"))).unwrap()); }
        let d = m.put(Entry::new(stmt("d", vec![], &[]), "layer_y", "over").depending_on(&ids[..3])).unwrap();
        let mut written = vec![m.to_json().to_string()];
        let mut steps = 0;
        for after in game.iter().skip(1).take(6) {
            let (added, removed) = after.since.clone().unwrap();
            let s = m.step(Change { added, removed, keys: vec![] });
            assert_eq!(s.node, m.depth());
            // the owner works at this node: a new entry, the same one met again, a read that stands, a read that changed, a removal
            let n = m.put(entry(&format!("n{steps}"), &fact("novel", &[&format!("x{steps}")]), "found")).unwrap();
            m.put(entry("again", &fact("novel", &[&format!("x{steps}")]), "found")).unwrap();
            for id in m.marked_ids().into_iter().take(1) { m.clear(id).unwrap(); }
            if let Some(id) = m.marked_ids().into_iter().find(|id| *id != d) { let e = m.get(id).unwrap().clone(); m.replace(id, e).unwrap(); }
            m.remove(n).unwrap();
            m.put(entry(&format!("kept{steps}"), &fact("novel", &[&format!("y{steps}")]), "found")).unwrap();
            steps += 1;
            written.push(m.to_json().to_string());
        }
        assert_eq!(m.depth(), 6);
        for i in (0..6).rev() {
            assert!(m.back());
            assert_eq!(m.to_json().to_string(), written[i], "{}: back to depth {i} gives exactly the store written there", fx.file);
        }
        assert!(!m.back(), "no step below the root");
        println!("OBS 79.73 T4 {}: {steps} steps down a generated game, each with puts, a meeting, a clear, a replace and a removal; back {steps} times, the written form equal to the one written at each depth ({} entries at the root)", fx.file, m.len());
    }
}

#[test]
fn a_gap_and_what_stands_beyond_it_are_written_and_read_back_and_closing_it_leaves_the_mark_to_the_owner() {
    let mut m = WorkingMemory::new();
    let f = fact("r", &["p", "q"]);
    let real = m.put(entry("real", &f, "goal")).unwrap();
    let formula = Formula::And(vec![
        Formula::Lit(Lit::pos("r", &["?a", "q"])),
        Formula::Not(Box::new(Formula::Lit(Lit::pos("s", &["?a"])))),
        Formula::Some { var: "b".into(), over: Domain::Set(Set::from_items(["u".to_string(), "w".to_string()])), body: Box::new(Formula::Lit(Lit::pos("t", &["?b"]))) },
        Formula::AtLeast { count: 2, var: "c".into(), over: Domain::Relation("cand".into()), body: Box::new(Formula::Or(vec![Formula::Lit(Lit::pos("t", &["?c"])), Formula::Lit(Lit::pos("t2", &["?c"]))])) },
        Formula::Every { var: "d".into(), over: Domain::Relation("cand".into()), body: Box::new(Formula::Lit(Lit::pos("t", &["?d"]))) },
    ]);
    assert_eq!(formula_from_json(&formula_to_json(&formula)).unwrap(), formula);
    let gap = Gap { formula: formula.clone(), own_moves: 2, replies: 1 };
    let before = m.to_json().to_string();
    let d1 = m.step_gap(gap.clone());
    assert!(m.is_supposed(d1) && !m.is_supposed(0));
    // an entry put beyond the gap says it is supposed; the one equal outside it is another entry
    let beyond = m.put(entry("beyond", &f, "goal")).unwrap();
    assert_ne!(beyond, real);
    assert!(m.get(beyond).unwrap().supposed && !m.get(real).unwrap().supposed);
    // a known step below the gap is supposed too
    let d2 = m.step(Change { added: vec![fact("t", &["u"])], ..Default::default() }).node;
    assert!(m.is_supposed(d2));
    let below = m.put(entry("below", &fact("t", &["u"]), "follows")).unwrap();
    assert!(m.get(below).unwrap().supposed);
    let text = m.to_json();
    let mut back = WorkingMemory::from_json(&serde_json::from_str(&text.to_string()).unwrap()).unwrap();
    assert_eq!(back.to_json(), text, "the gap, the supposed entries and the journals are written and read back");
    assert_eq!(back.edge(d1), Some(&Edge::Gap(gap.clone())));
    // closing the gap: known steps in its place; the entries beyond keep their mark until the owner reads them again
    back.close_gap(d1, vec![Change { added: vec![fact("r", &["x", "q"])], ..Default::default() }]).unwrap();
    assert!(matches!(back.edge(d1), Some(Edge::Closed { .. })) && !back.is_supposed(d2));
    assert!(back.close_gap(d1, vec![]).is_err() && back.close_gap(d2, vec![]).is_err());
    assert!(back.get(beyond).unwrap().supposed && back.get(below).unwrap().supposed, "closing does not take the mark off");
    back.clear(beyond).unwrap();
    assert!(!back.get(beyond).unwrap().supposed, "the owner read it again");
    let again = WorkingMemory::from_json(&back.to_json()).unwrap();
    assert_eq!(again.to_json(), back.to_json());
    // back on the read-back store undoes the node by node journals
    assert!(back.back() && back.back());
    assert_eq!(back.to_json().to_string(), before, "the read-back memory goes back to the root as it was");
    // and on the original
    assert!(m.back() && m.back());
    assert_eq!(m.to_json().to_string(), before);
    println!("OBS 79.73 T5: a gap of 2 own moves and 1 reply taken for granted, a formula of 7 kinds of part, 2 supposed entries beyond it, a known step below it; written and read back identical; closed: marks kept until read again; both memories back to the root equal to the start");
}

#[test]
fn a_touch_in_a_large_store_looks_at_the_readers_only() {
    let mut m = WorkingMemory::new();
    let mut ids = vec![];
    for i in 0..5000 {
        let f = fact("row", &[&format!("aa{}", i % 50), &format!("bb{i}")]);
        ids.push(m.put(entry(&format!("r{i}"), &f, &format!("row{i}"))).unwrap());
    }
    let mut top = ids[7];
    for n in 0..10 { top = m.put(Entry::new(stmt(&format!("c{n}"), vec![], &[]), "layer_y", &format!("chain{n}")).depending_on(&[top])).unwrap(); }
    let held = m.len();
    let t = m.touch(&Change { removed: vec![fact("row", &["aa7", "bb7"])], added: vec![fact("other", &["aa7"])], ..Default::default() });
    assert_eq!(t.marked.len(), 11, "the reader and its ten dependents");
    assert!(m.marked(top) && !m.marked(ids[8]));
    assert!(t.looked_at < 30, "{}", t.looked_at);
    println!("OBS 79.73 T6: store of {held} entries; one change (a row removed, a row of another relation added); marked {}; things looked at {}", t.marked.len(), t.looked_at);
}

// ---- PLAN 79.74 J and I: the walk comes round, and how far (each shown and printed)

fn visit(goal: &str, facts: u64, proj: u64, count: Option<u32>, own: u32) -> Visit { Visit { goal: goal.into(), facts, proj, mover: 0, count, own_moves: own } }

#[test]
fn j_a_goal_that_needs_itself_is_told_and_not_asked_again() {
    let mut m = WorkingMemory::new();
    let a = m.put(entry("a", &fact("r", &["a"]), "goal")).unwrap();
    let b = m.put(entry("b", &fact("r", &["b"]), "goal")).unwrap();
    assert!(!m.ask(a, None));
    assert!(!m.ask(b, Some(a)));
    // a goal met again through another entry is read once, no cycle; the goal that a removal of b's defect asks for, a, is a cycle
    let c = m.put(entry("c", &fact("r", &["c"]), "goal")).unwrap();
    assert!(!m.ask(b, Some(c)));
    let circ = m.ask(a, Some(b));
    if circ { m.mark_circular(a); }
    println!("OBS 79.74 J needs itself: a asked for by b, which a asked for: cycle {circ}; entry circular {}", m.is_circular(a));
    assert!(circ);
}

#[test]
fn j_a_loop_and_a_spiral_are_told_apart_and_forgotten_by_back() {
    let mut m = WorkingMemory::new();
    assert_eq!(m.visit(visit("g", 1, 10, Some(50), 0)), Default::default());
    m.step(Change::default());
    assert_eq!(m.visit(visit("g", 2, 11, Some(49), 1)), Default::default());
    m.step(Change::default());
    // the same facts again: a loop (the rules' own repeat); the count moved on and the same projection: a spiral
    let r = m.visit(visit("g", 1, 10, Some(48), 2));
    println!("OBS 79.74 J loop at node {:?}; spiral at node {:?} own moves between {:?} count {:?} -> {:?}", r.looped, r.spiral.as_ref().map(|s| s.at), r.spiral.as_ref().map(|s| s.own_between), r.spiral.as_ref().map(|s| s.count_then), r.spiral.as_ref().map(|s| s.count_now));
    assert_eq!(r.looped, Some(0));
    assert_eq!(r.spiral.as_ref().map(|s| (s.at, s.own_between)), Some((0, 2)));
    // another goal with the same projection is no spiral
    assert!(m.visit(visit("h", 3, 10, Some(48), 2)).spiral.is_none());
    m.back();
    m.back();
    assert!(m.visit(visit("g", 5, 11, Some(40), 2)).spiral.is_none(), "the visit at node 1 is forgotten by back");
}

#[test]
fn i_how_far_keeps_the_start_the_best_and_the_time_since_the_best_and_back_undoes_it() {
    use cs_base::logic::FactIndex;
    let mut m = WorkingMemory::new();
    let id = m.put(entry("g", &fact("p", &["a"]), "goal")).unwrap();
    let l = |a: &str| Formula::Lit(Lit::pos("p", &[a]));
    let f = Formula::And(vec![l("a"), l("b"), l("c"), l("d")]);
    let idx = |v: &[&str]| FactIndex::new(&v.iter().map(|a| fact("p", &[a])).collect::<Vec<_>>());
    let h0 = m.how_far(id, &f, &idx(&["a"]), Some(3), None, 0).unwrap();
    m.step(Change::default());
    let h1 = m.how_far(id, &f, &idx(&["a", "b"]), Some(2), Some(5), 1).unwrap();
    m.step(Change::default());
    let h2 = m.how_far(id, &f, &idx(&["a"]), Some(3), Some(4), 2).unwrap();
    println!("OBS 79.74 I progress {:.2} -> {:.2} -> {:.2}; at start {:.2}, best {:.2} at node {}, since {}", h0.progress, h1.progress, h2.progress, h2.at_start, h2.best, h2.best_at, h2.since);
    assert_eq!((h0.since, h1.since, h2.since), (0, 0, 1));
    assert_eq!((h2.at_start, h2.best, h2.best_at), (0.25, 0.5, 1));
    m.back();
    m.back();
    assert_eq!(m.far_of(id).unwrap().best, 0.25, "back to the root: the best met on the line is gone with the line");
}
