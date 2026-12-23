//! THE TESTS OF THE TABLE OF QUESTIONS (rep/src/asking.rs; stage A of the bones of reasoning that iterates and its four repairs, SYSTEM_SPEC 9
//! "DERIVED FACTS"). A made-up domain of rows and whole numbers, naming nothing of any game: a place holds a number (`val(place, n)`), a place links
//! to a place (`link(from, to)`). The kinds of question: `leaf(p)` the number at p; `best(p)` the greatest number reachable from p along links, p
//! counted (links may close loops); `total(p)` the number at p and at each place it links to, added; `probe(k)` and `span(p)` for the order and for
//! two ways of one kind; and, for the bench, `sum(s)` over rows `has(s, place)` and `part(s, sub)`. Counts are printed as OBS lines; the bench is
//! ignored by default (`cargo test -p cs_rep --offline --release --test asking -- --ignored --nocapture`).
use cs_base::logic::FactIndex;
use cs_rep::asking::{Answer, Asker, Cutoff, How, Name, Ran, Table, Way, UNIT_KIND, Units};
use cs_rep::statement::Change;
use cs_rep::{Fact, Sym};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// The greatest number a place holds in these tests: the widest a `leaf` or a `best` may be.
const TOP: i64 = 100;
/// The widest a `total` may be.
const TOTAL_TOP: i64 = 1000;
/// The widest a `sum` of the bench may be.
const SUM_TOP: i64 = 1 << 20;
/// A budget no test reaches.
const PLENTY: u64 = 1_000_000;
/// How many times the bare step and back are timed in the bench.
const STEP_BACK_TIMES: u32 = 100;

fn val(p: &str, n: i64) -> Fact { Fact::new("val", &[p, &n.to_string()]) }
fn link(p: &str, q: &str) -> Fact { Fact::new("link", &[p, q]) }
fn leaf(p: &str) -> Name { Name::new("leaf", &[p], 0, &[]) }
fn best(p: &str) -> Name { Name::new("best", &[p], 0, &[]) }
fn total(p: &str) -> Name { Name::new("total", &[p], 0, &[]) }
fn probe(p: &str) -> Name { Name::new("probe", &[p], 0, &[]) }
fn span(p: &str) -> Name { Name::new("span", &[p], 0, &[]) }
fn sum(s: &str) -> Name { Name::new("sum", &[s], 0, &[]) }
fn rows(f: &[Fact]) -> FactIndex { FactIndex::new(f) }
fn texts(v: &[Name]) -> Vec<String> { v.iter().map(|n| n.text()).collect() }
fn order(ran: &Ran) -> Vec<String> { ran.rounds.iter().map(|r| r.read.text()).collect() }
fn number(s: Sym) -> i64 { s.text().parse().unwrap() }
fn bounds(t: &Table, q: &Name) -> (i64, i64, How) { let a = t.answer(q).unwrap(); (a.least, a.most, a.how) }
fn sorted(mut v: Vec<String>) -> Vec<String> { v.sort(); v }
fn swap(f: &mut Vec<Fact>, out: &Fact, inn: Fact) { f.retain(|x| x != out); f.push(inn); }

/// `run`, with the views beside the store rebuilt from the store alone and compared after every round.
fn watch(t: &mut Table, ways: &[&dyn Way], rows: &FactIndex, budget: u64) -> Ran {
    let (mut rounds, mut spent) = (vec![], 0u64);
    t.views_agree(ways).unwrap();
    while spent < budget {
        let Some(r) = t.round(ways, rows, budget - spent) else { break };
        t.views_agree(ways).unwrap_or_else(|e| panic!("after the round of {}: {e}", r.read));
        spent += r.spent;
        rounds.push(r);
    }
    Ran { rounds, spent, left: t.left() }
}

/// The way of `leaf`: reads the row of the place.
#[derive(Default)]
struct Lookup { asked: RefCell<BTreeMap<String, u32>> }
impl Lookup { fn count(&self, q: &Name) -> u32 { self.asked.borrow().get(&q.text()).copied().unwrap_or(0) } }
impl Way for Lookup {
    fn name(&self) -> &'static str { "lookup" }
    fn asks(&self, q: &Name) -> bool { q.kind == "leaf" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, TOP) }
    fn cost(&self, _q: &Name) -> u64 { 1 }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        *self.asked.borrow_mut().entry(q.text()).or_default() += 1;
        let n = a.rows(Sym::of("val"), &[Some(Sym::of(&q.args[0])), None]).first().map(|r| number(r[1])).unwrap_or(0);
        Answer::forced(n, n, "lookup", 1)
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// The greatest of the answers (sound where every input is: a NotAsked input stands at its widest).
fn greatest(parts: &[Answer], spent: u64) -> Answer {
    let why_not: Vec<String> = parts.iter().filter(|x| x.how == How::NotAsked).map(|x| format!("an input not yet answered ({}..{})", x.least, x.most)).collect();
    let how = if parts.iter().any(|x| x.how == How::Estimate) { How::Estimate } else { How::Forced };
    Answer { least: parts.iter().map(|x| x.least).max().unwrap(), most: parts.iter().map(|x| x.most).max().unwrap(), how, by: "climb".into(), spent, why_not }
}

/// The way of `best`: the place's own number and the best of each place it links to; a loop of places is answered whole.
#[derive(Default)]
struct Climb { asked: RefCell<BTreeMap<String, u32>>, wholes: RefCell<Vec<Vec<String>>> }
impl Climb { fn count(&self, q: &Name) -> u32 { self.asked.borrow().get(&q.text()).copied().unwrap_or(0) } }
impl Way for Climb {
    fn name(&self) -> &'static str { "climb" }
    fn asks(&self, q: &Name) -> bool { q.kind == "best" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, TOP) }
    fn cost(&self, _q: &Name) -> u64 { 2 }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        *self.asked.borrow_mut().entry(q.text()).or_default() += 1;
        let p = q.args[0].clone();
        let mut parts = vec![a.ask(&leaf(&p))];
        for r in a.rows(Sym::of("link"), &[Some(Sym::of(&p)), None]) { parts.push(a.ask(&best(r[1].text()))); }
        greatest(&parts, 2)
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, _allowance: u64) -> Vec<Answer> {
        self.wholes.borrow_mut().push(texts(qs));
        let inside: BTreeSet<String> = qs.iter().map(|q| q.args[0].clone()).collect();
        let mut parts = vec![];
        for p in &inside {
            parts.push(a.ask(&leaf(p)));
            for r in a.rows(Sym::of("link"), &[Some(Sym::of(p)), None]) { if !inside.contains(r[1].text()) { parts.push(a.ask(&best(r[1].text()))); } }
        }
        let whole = greatest(&parts, 2 * qs.len() as u64);
        qs.iter().map(|_| whole.clone()).collect()
    }
}

/// The way of `total`: the place's number and those of the places it links to, added.
struct Adder;
impl Way for Adder {
    fn name(&self) -> &'static str { "adder" }
    fn asks(&self, q: &Name) -> bool { q.kind == "total" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, TOTAL_TOP) }
    fn cost(&self, _q: &Name) -> u64 { 3 }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        let p = q.args[0].clone();
        let mut parts = vec![a.ask(&leaf(&p))];
        for r in a.rows(Sym::of("link"), &[Some(Sym::of(&p)), None]) { parts.push(a.ask(&leaf(r[1].text()))); }
        Answer { least: parts.iter().map(|x| x.least).sum(), most: parts.iter().map(|x| x.most).sum(), how: How::Forced, by: "adder".into(), spent: 3, why_not: vec![] }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// The way of `probe`: for each probe its widest, its cost and its answer, given; it spends its cost.
struct Fixed { plan: BTreeMap<String, (i64, i64, u64, i64)> }
impl Way for Fixed {
    fn name(&self) -> &'static str { "fixed" }
    fn asks(&self, q: &Name) -> bool { q.kind == "probe" && self.plan.contains_key(&q.args[0]) }
    fn widest(&self, q: &Name) -> (i64, i64) { let p = self.plan[&q.args[0]]; (p.0, p.1) }
    fn cost(&self, q: &Name) -> u64 { self.plan[&q.args[0]].2 }
    fn ask(&self, q: &Name, _a: &mut Asker, _allowance: u64) -> Answer { let p = self.plan[&q.args[0]]; Answer::forced(p.3, p.3, "fixed", p.2) }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}
fn probes() -> Fixed {
    // place -> (widest least, widest most, cost, answer)
    Fixed { plan: [("k1", (0, 10, 2, 1)), ("k2", (0, 100, 4, 2)), ("k3", (0, 4, 1, 3)), ("k4", (0, 30, 3, 4))].into_iter().map(|(k, v)| (k.to_string(), v)).collect() }
}
fn want_probes(t: &mut Table) { for (k, s) in [("k1", 4), ("k2", 1), ("k3", 5), ("k4", 3)] { t.want(probe(k), s); } }

/// A way of `span`: from the number v at the place, the bounds v - below .. v + above, said with the given basis.
struct Spread { name: &'static str, cost: u64, below: i64, above: i64, how: How }
impl Way for Spread {
    fn name(&self) -> &'static str { self.name }
    fn asks(&self, q: &Name) -> bool { q.kind == "span" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, 2 * TOP) }
    fn cost(&self, _q: &Name) -> u64 { self.cost }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        let v = a.rows(Sym::of("val"), &[Some(Sym::of(&q.args[0])), None]).first().map(|r| number(r[1])).unwrap_or(0);
        Answer { least: v - self.below, most: v + self.above, how: self.how, by: self.name.into(), spent: self.cost, why_not: vec![] }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// The places in a line p1 -> p2 -> p3, and a place q1 apart, with the best of p1 and of q1 wanted and answered.
fn line(lk: &Lookup, cl: &Climb) -> (Table, Vec<Fact>) {
    let f = vec![val("p1", 9), val("p2", 4), val("p3", 5), link("p1", "p2"), link("p2", "p3"), val("q1", 7)];
    let mut t = Table::new();
    t.want(best("p1"), 10);
    t.want(best("q1"), 5);
    let ran = watch(&mut t, &[lk, cl], &rows(&f), PLENTY);
    assert!(ran.left.is_empty(), "{:?}", ran.left);
    assert_eq!((bounds(&t, &best("p1")), bounds(&t, &best("p2")), bounds(&t, &best("q1"))), ((9, 9, How::Forced), (5, 5, How::Forced), (7, 7, How::Forced)));
    (t, f)
}

#[test]
fn a_name_is_written_one_way_and_what_it_supposes_is_a_set() {
    let a = Name::new("k", &["x,y", "u(v)"], 1, &["w", "z"]);
    let b = Name { kind: "k".into(), args: vec!["x,y".into(), "u(v)".into()], side: 1, supposing: vec!["z".into(), "w".into(), "z".into()] };
    assert_eq!(a.text(), "k(x\\,y,u\\(v\\))@1|if(w,z)");
    assert_eq!(a.text(), b.text(), "the same suppositions in another order are the same question");
    assert_eq!(Name::from_json(&a.to_json()).unwrap(), a);
    assert_ne!(Name::new("k", &["x"], 0, &[]).text(), Name::new("k", &["x"], 1, &[]).text(), "the side is part of the name");
}

#[test]
fn one_answer_serves_two_askers_the_meeting_is_counted_and_the_way_reads_it_once() {
    let f = vec![val("p", 3), val("q", 4), val("w", 5), link("p", "w"), link("q", "w")];
    let (mut t, lk, ad) = (Table::new(), Lookup::default(), Adder);
    t.want(total("p"), 5);
    t.want(total("q"), 4);
    let ran = t.run(&[&lk, &ad], &rows(&f), PLENTY);
    assert_eq!((bounds(&t, &total("p")), bounds(&t, &total("q"))), ((8, 8, How::Forced), (9, 9, How::Forced)));
    assert_eq!(lk.count(&leaf("w")), 1, "the shared question was read once");
    assert!(t.meetings(&leaf("w")) >= 1, "the second asker met the entry the first put");
    assert!(ran.left.is_empty());
    println!("OBS asking: (a) two askers of one question: its way read it {} time(s), the entry met again {} time(s); {} rounds, {} entries", lk.count(&leaf("w")), t.meetings(&leaf("w")), ran.rounds.len(), t.counts().entries);
}

#[test]
fn a_question_read_before_what_it_needs_gets_the_widest_bounds_and_is_read_again_when_that_answer_arrives_and_not_for_an_unrelated_one() {
    let f = vec![val("x", 7), val("z", 2)];
    let (mut t, lk, cl) = (Table::new(), Lookup::default(), Climb::default());
    t.want(best("x"), 10);
    t.want(leaf("z"), 1);
    let first = t.round(&[&lk, &cl], &rows(&f), PLENTY).unwrap();
    assert_eq!(first.read, best("x"));
    assert_eq!(bounds(&t, &leaf("x")), (0, TOP, How::NotAsked), "what it needs is put at its widest, not asked: the mark that someone waits");
    assert_eq!(bounds(&t, &best("x")), (0, TOP, How::Forced), "the reading got the widest bounds of what it needs");
    assert!(!t.stands(&best("x")), "an answer read on a question not yet asked does not stand");
    assert_eq!(t.waiting(), vec![(best("x"), vec![leaf("x")])]);
    let ran = t.run(&[&lk, &cl], &rows(&f), PLENTY);
    println!("OBS asking: (b) rounds after the first: {:?}", order(&ran));
    assert_eq!(order(&ran), vec![leaf("x").text(), best("x").text(), leaf("z").text()], "read again once its input arrived, and not after the unrelated answer");
    assert_eq!(bounds(&t, &best("x")), (7, 7, How::Forced));
    assert_eq!(cl.count(&best("x")), 2);
    assert!(t.waiting().is_empty() && t.stands(&best("x")));
}

#[test]
fn a_change_marks_exactly_the_readers_of_the_changed_row_and_their_dependents_and_only_those_are_read_again() {
    let (lk, cl) = (Lookup::default(), Climb::default());
    let (mut t, mut f) = line(&lk, &cl);
    let before = t.counts();
    swap(&mut f, &val("p3", 5), val("p3", 6));
    let moved = t.step(Change { removed: vec![val("p3", 5)], added: vec![val("p3", 6)], keys: vec![] });
    let want = sorted(texts(&[leaf("p3"), best("p3"), best("p2"), best("p1")]));
    assert_eq!(texts(&moved.marked), want, "the reader of the row and what depends on it, to the end of the chain");
    for q in [leaf("p1"), leaf("p2"), leaf("q1"), best("q1")] { assert!(!t.marked().contains(&q), "{q} read other rows and is not marked"); }
    t.want(best("p2"), 3);
    assert!(t.marked().contains(&best("p2")), "wanting a marked question does not take its mark off");
    let ran = watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
    assert_eq!(order(&ran), texts(&[leaf("p3"), best("p3"), best("p2"), best("p1")]), "only the marked are read again, each when what it depends on stands");
    assert_eq!((bounds(&t, &best("p3")), bounds(&t, &best("p2")), bounds(&t, &best("p1"))), ((6, 6, How::Forced), (6, 6, How::Forced), (9, 9, How::Forced)));
    let after = t.counts();
    let (rounds, rereadings, changed, cut) = (after.rounds - before.rounds, after.rereadings - before.rereadings, after.changed - before.changed, after.cut - before.cut);
    println!("OBS asking: (c) one row changed: marked {} of {} entries, looked at {}", moved.marked.len(), before.entries, moved.looked_at);
    println!("OBS asking: (c) rounds {rounds}, re-readings {rereadings}, re-readings whose answer in fact changed {changed}, cut {cut}");
    println!("OBS asking: (c) the whole table since it was empty: rounds {}, re-readings {}, of which changed {}, cut {}, meetings {}", after.rounds, after.rereadings, after.changed, after.cut, after.meetings);
    assert_eq!((rounds, rereadings, changed, cut), (4, 4, 3, 0));
}

#[test]
fn an_entry_whose_inputs_were_all_read_again_unchanged_is_cut_without_being_read() {
    // p0 -> p2 and p1 -> p2 -> p3, u -> p1: the best of p2 is its own 8 whatever p3 holds below 8
    let mut f = vec![val("p0", 1), val("p1", 1), val("p2", 8), val("p3", 5), val("u", 0), link("p0", "p2"), link("p1", "p2"), link("p2", "p3"), link("u", "p1")];
    let (mut t, lk, cl) = (Table::new(), Lookup::default(), Climb::default());
    t.want(best("p0"), 10);
    t.want(best("u"), 10);
    let ran = watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
    assert!(ran.left.is_empty());
    for p in ["p0", "p1", "p2", "u"] { assert_eq!(bounds(&t, &best(p)), (8, 8, How::Forced)); }
    let read_before: Vec<u32> = ["p0", "p1", "p2", "p3", "u"].iter().map(|p| cl.count(&best(p))).collect();
    let before = t.counts();
    swap(&mut f, &val("p3", 5), val("p3", 6));
    let moved = t.step(Change { removed: vec![val("p3", 5)], added: vec![val("p3", 6)], keys: vec![] });
    assert_eq!(texts(&moved.marked), sorted(texts(&[leaf("p3"), best("p3"), best("p2"), best("p1"), best("p0"), best("u")])));
    let ran = watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
    let read_after: Vec<u32> = ["p0", "p1", "p2", "p3", "u"].iter().map(|p| cl.count(&best(p))).collect();
    let after = t.counts();
    let (rounds, rereadings, changed, cut) = (after.rounds - before.rounds, after.rereadings - before.rereadings, after.changed - before.changed, after.cut - before.cut);
    let cut_names: Vec<String> = ran.rounds.iter().flat_map(|r| texts(&r.cut)).collect();
    println!("OBS asking: (cut) one row changed below an answer that stays the same: marked {}, rounds {rounds} {:?}, re-readings {rereadings}, of which changed {changed}, cut {cut} {:?}", moved.marked.len(), order(&ran), cut_names);
    println!("OBS asking: (cut) readings of best by the way, before and after, for p0 p1 p2 p3 u: {read_before:?} -> {read_after:?}");
    assert_eq!(order(&ran), texts(&[leaf("p3"), best("p3"), best("p2")]), "only what changed below, and the middle entry that stays, are read");
    assert_eq!((rounds, rereadings, changed, cut), (3, 3, 2, 3));
    assert_eq!(sorted(cut_names), sorted(texts(&[best("p0"), best("p1"), best("u")])), "the dependents of the entry that stayed are cut, and the cut goes on up");
    for (k, p) in ["p0", "p1", "u"].iter().enumerate() { let i = if k < 2 { k } else { 4 }; assert_eq!(read_after[i], read_before[i], "best({p}) was not read"); }
    assert!(ran.left.is_empty() && t.marked().is_empty());
    for p in ["p0", "p1", "p2", "u"] { assert!(t.stands(&best(p))); assert_eq!(bounds(&t, &best(p)), (8, 8, How::Forced)); }
    assert_eq!(bounds(&t, &best("p3")), (6, 6, How::Forced));
}

/// STAGE F (the door `Cutoff`): a row changes and comes back. Under the kind `Read` nothing is read again (the reader of the row would read what it
/// read, and what depends on it is cut by rule 5 as it was); under the kind `Asked`, the first, the reader of the row is read again for the answer
/// it had. A row that comes back OTHER than it was is read again under both.
#[test]
fn an_entry_whose_rows_changed_and_came_back_is_not_read_again_under_the_kind_read_and_is_under_the_kind_asked() {
    for kind in [Cutoff::Read, Cutoff::Asked] {
        let (lk, cl) = (Lookup::default(), Climb::default());
        let (mut t, mut f) = line(&lk, &cl);
        t.cutoff(kind);
        let before = t.counts();
        let asked_before = lk.count(&leaf("p3"));
        t.step(Change { removed: vec![val("p3", 5)], added: vec![val("p3", 6)], keys: vec![] });
        let moved = t.step(Change { removed: vec![val("p3", 6)], added: vec![val("p3", 5)], keys: vec![] });
        assert!(t.marked().contains(&leaf("p3")), "the change and its undoing by a second change leave the reader marked: {:?}", texts(&moved.marked));
        let ran = watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
        let after = t.counts();
        assert!(ran.left.is_empty(), "{:?}", ran.left);
        assert_eq!((bounds(&t, &best("p3")), bounds(&t, &best("p1"))), ((5, 5, How::Forced), (9, 9, How::Forced)));
        println!("OBS asking: (cutoff) a row changed and came back, kind {kind:?}: rounds {}, cut {}, of which by what was read {}", after.rounds - before.rounds, after.cut - before.cut, after.cut_read - before.cut_read);
        match kind {
            Cutoff::Read => {
                assert_eq!(lk.count(&leaf("p3")), asked_before, "no way is called");
                assert_eq!((after.rounds - before.rounds, after.cut_read - before.cut_read), (0, 1));
                assert!(after.cut - before.cut >= 4, "the reader by what it read, the three above it by rule 5");
            }
            Cutoff::Asked => {
                assert_eq!(lk.count(&leaf("p3")), asked_before + 1, "the reader of the row is read again");
                assert_eq!((after.rounds - before.rounds, after.cut_read - before.cut_read), (1, 0));
            }
        }
        // a row that comes back other than it was is read again, whatever the kind
        swap(&mut f, &val("p3", 5), val("p3", 8));
        t.step(Change { removed: vec![val("p3", 5)], added: vec![val("p3", 8)], keys: vec![] });
        watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
        assert_eq!(bounds(&t, &best("p3")), (8, 8, How::Forced));
        // and a step back after a cutoff leaves the table as a fresh reading would have it
        assert!(t.back());
        swap(&mut f, &val("p3", 8), val("p3", 5));
        watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
        assert_eq!(bounds(&t, &best("p3")), (5, 5, How::Forced));
        assert!(t.views_agree(&[&lk, &cl]).is_ok());
    }
}

#[test]
fn a_reader_read_on_a_marked_input_does_not_stand_until_that_input_is_read_again() {
    let mut f = vec![val("x", 1), val("y", 5), link("x", "y")];
    let (mut t, lk, ad) = (Table::new(), Lookup::default(), Adder);
    t.want(leaf("y"), 1);
    t.run(&[&lk, &ad], &rows(&f), PLENTY);
    assert!(t.stands(&leaf("y")));
    swap(&mut f, &val("y", 5), val("y", 6));
    t.step(Change { removed: vec![val("y", 5)], added: vec![val("y", 6)], keys: vec![] });
    assert!(!t.stands(&leaf("y")), "a marked answer does not stand");
    t.want(total("x"), 100);
    let first = t.run(&[&lk, &ad], &rows(&f), 3);
    println!("OBS asking: (stands) a budget of 3: rounds {:?}, left {:?}", order(&first), texts(&first.left));
    assert_eq!(order(&first), vec![total("x").text()], "the reader comes first by its stake, its input still marked");
    assert_eq!(bounds(&t, &total("x")), (5, 105, How::Forced), "it was read on the marked 5 of y and the widest of x");
    assert!(!t.marked().contains(&total("x")), "the reader itself is not marked");
    assert!(!t.stands(&total("x")), "but it does not stand: it read a marked answer");
    assert!(first.left.contains(&total("x")) && first.left.contains(&leaf("y")) && first.left.contains(&leaf("x")));
    let second = t.run(&[&lk, &ad], &rows(&f), PLENTY);
    println!("OBS asking: (stands) the second run: rounds {:?}, left {:?}", order(&second), texts(&second.left));
    assert!(t.stands(&total("x")) && second.left.is_empty());
    assert_eq!(bounds(&t, &total("x")), (7, 7, How::Forced));
}

#[test]
fn a_step_and_a_step_back_leave_every_answer_the_marks_and_the_written_form_as_they_were() {
    let (lk, cl) = (Lookup::default(), Climb::default());
    let (mut t, f) = line(&lk, &cl);
    let ways: [&dyn Way; 2] = [&lk, &cl];
    let snap = |t: &Table| (t.names().iter().map(|n| (n.text(), t.answer(n), t.stands(n))).collect::<Vec<_>>(), texts(&t.marked()), t.memory().to_json().to_string());
    let s0 = snap(&t);
    // a step that only marks, then back
    t.step(Change { removed: vec![val("p2", 4)], added: vec![val("p2", 3)], keys: vec![] });
    assert!(!t.marked().is_empty());
    t.views_agree(&ways).unwrap();
    assert!(t.back());
    t.views_agree(&ways).unwrap();
    assert_eq!(snap(&t), s0, "marks undone");
    // a step that closes a loop, read under the step (a unit made there), and a second step below it, read too
    let mut f1 = f.clone();
    f1.push(link("p3", "p1"));
    t.step(Change { added: vec![link("p3", "p1")], ..Default::default() });
    let r1 = watch(&mut t, &ways, &rows(&f1), PLENTY);
    assert!(r1.rounds.iter().any(|r| r.looped), "the loop was met under the step");
    assert_eq!(t.unit_of(&best("p2")).map(|v| texts(&v)), Some(texts(&[best("p1"), best("p2"), best("p3")])));
    let mut f2 = f1.clone();
    swap(&mut f2, &val("p2", 4), val("p2", 11));
    t.step(Change { removed: vec![val("p2", 4)], added: vec![val("p2", 11)], keys: vec![] });
    watch(&mut t, &ways, &rows(&f2), PLENTY);
    assert_eq!(bounds(&t, &best("p3")), (11, 11, How::Forced));
    assert!(t.back());
    t.views_agree(&ways).unwrap();
    assert!(t.back());
    t.views_agree(&ways).unwrap();
    assert!(!t.back(), "no step below the root");
    assert_eq!(snap(&t), s0, "every answer, what stands, the marks and the written form as they were");
    assert_eq!(t.unit_of(&best("p1")), None, "the unit made under the step is gone");
    // and the table goes on from there: the first change again, read
    t.step(Change { removed: vec![val("p2", 4)], added: vec![val("p2", 3)], keys: vec![] });
    let mut f3 = f.clone();
    swap(&mut f3, &val("p2", 4), val("p2", 3));
    let r3 = watch(&mut t, &ways, &rows(&f3), PLENTY);
    println!("OBS asking: (d) two steps down (a loop made one unit in {} round(s) under the first), back twice: answers, what stands, marks and written form equal ({} entries); a step again: rounds {:?}", r1.rounds.len(), t.counts().entries, order(&r3));
}

#[test]
fn a_loop_of_two_and_a_loop_of_three_are_answered_whole_and_a_change_to_a_row_one_of_them_read_marks_the_whole_unit() {
    let mut f = vec![val("r1", 3), val("r2", 8), link("r1", "r2"), link("r2", "r1"), val("s1", 1), val("s2", 2), val("s3", 4), link("s1", "s2"), link("s2", "s3"), link("s3", "s1"), link("s2", "t"), val("t", 6)];
    let (mut t, lk, cl) = (Table::new(), Lookup::default(), Climb::default());
    t.units(Units::Kept); // this test is of the first kind of the door `Units`: a marked unit read whole again
    let ways: [&dyn Way; 2] = [&lk, &cl];
    t.want(best("r1"), 10);
    t.want(best("s1"), 10);
    let ran = watch(&mut t, &ways, &rows(&f), PLENTY);
    assert!(ran.left.is_empty(), "{:?}", ran.left);
    for p in ["r1", "r2"] { assert_eq!(bounds(&t, &best(p)), (8, 8, How::Forced)); }
    for p in ["s1", "s2", "s3"] { assert_eq!(bounds(&t, &best(p)), (6, 6, How::Forced), "the loop's best reaches out along s2 -> t"); }
    let two = texts(&[best("r1"), best("r2")]);
    let three = texts(&[best("s1"), best("s2"), best("s3")]);
    assert_eq!(t.unit_of(&best("r2")).map(|v| texts(&v)), Some(two.clone()));
    assert_eq!(t.unit_of(&best("s3")).map(|v| texts(&v)), Some(three.clone()));
    assert!(cl.wholes.borrow().contains(&two) && cl.wholes.borrow().contains(&three), "answered whole by ask_group: {:?}", cl.wholes.borrow());
    assert_eq!(t.unit_of(&best("t")), None);
    let c = t.counts();
    println!("OBS asking: (e) loops of two and three: units made {}, readings abandoned at a loop {}, whole readings {:?}; {} rounds", c.units, c.abandoned, cl.wholes.borrow().len(), ran.rounds.len());
    // a row the unit's whole reading read: the link out of the loop
    let moved = t.step(Change { removed: vec![link("s2", "t")], ..Default::default() });
    f.retain(|x| *x != link("s2", "t"));
    let marked = texts(&moved.marked);
    for q in &three { assert!(marked.contains(q), "{q} is marked with its unit: {marked:?}"); }
    assert!(marked.iter().any(|m| m.starts_with(UNIT_KIND)), "the unit's own entry is marked");
    for q in [best("t"), best("r1"), best("r2"), leaf("s2")] { assert!(!marked.contains(&q.text()), "{q} is not marked"); }
    let again = watch(&mut t, &ways, &rows(&f), PLENTY);
    assert_eq!(again.rounds.len(), 1, "the unit is one reading");
    assert_eq!(again.rounds[0].read.kind, UNIT_KIND);
    assert_eq!(texts(&again.rounds[0].unit), three);
    for p in ["s1", "s2", "s3"] { assert_eq!(bounds(&t, &best(p)), (4, 4, How::Forced)); }
    // a row read by an entry the unit depends on marks the unit too
    let moved = t.step(Change { removed: vec![val("s3", 4)], added: vec![val("s3", 5)], keys: vec![] });
    let marked = texts(&moved.marked);
    for q in &three { assert!(marked.contains(q), "{q} is marked through leaf(s3): {marked:?}"); }
    swap(&mut f, &val("s3", 4), val("s3", 5));
    watch(&mut t, &ways, &rows(&f), PLENTY);
    for p in ["s1", "s2", "s3"] { assert_eq!(bounds(&t, &best(p)), (5, 5, How::Forced)); }
}

#[test]
fn a_question_that_asks_itself_is_a_unit_of_one() {
    let f = vec![val("u", 5), link("u", "u"), link("u", "w"), val("w", 2)];
    let (mut t, lk, cl) = (Table::new(), Lookup::default(), Climb::default());
    t.want(best("u"), 10);
    let ran = watch(&mut t, &[&lk, &cl], &rows(&f), PLENTY);
    assert!(ran.left.is_empty(), "{:?}", ran.left);
    assert_eq!(t.unit_of(&best("u")).map(|v| texts(&v)), Some(texts(&[best("u")])));
    assert_eq!(bounds(&t, &best("u")), (5, 5, How::Forced));
    assert_eq!(bounds(&t, &best("w")), (2, 2, How::Forced));
}

#[test]
fn the_order_of_rounds_follows_stake_times_width_over_cost_with_ties_by_the_text() {
    let (mut t, fx) = (Table::new(), probes());
    want_probes(&mut t);
    let ran = t.run(&[&fx], &rows(&[]), PLENTY);
    let seen: Vec<String> = ran.rounds.iter().map(|r| format!("{} at {:.1}", r.read, r.priority)).collect();
    println!("OBS asking: (f) order of rounds: {seen:?}");
    assert_eq!(order(&ran), texts(&[probe("k4"), probe("k2"), probe("k1"), probe("k3")]), "3x30/3, 1x100/4, 4x10/2, 5x4/1 (a tie of 20, the smaller text first)");
    assert_eq!(ran.rounds.iter().map(|r| r.priority).collect::<Vec<_>>(), vec![30.0, 25.0, 20.0, 20.0]);
    // the stake of what waits on a question is its stake: the leaves a total needs come before a leaf wanted for less
    let f = vec![val("m", 1), val("n", 2), val("o", 3), link("m", "n")];
    let (mut t, lk, ad) = (Table::new(), Lookup::default(), Adder);
    t.want(total("m"), 8);
    t.want(leaf("o"), 2);
    let ran = t.run(&[&lk, &ad], &rows(&f), PLENTY);
    let seen: Vec<String> = ran.rounds.iter().map(|r| format!("{} at {:.1}", r.read, r.priority)).collect();
    println!("OBS asking: (f) order with a stake inherited: {seen:?}");
    assert_eq!(order(&ran), texts(&[total("m"), leaf("m"), leaf("n"), total("m"), leaf("o")]));
    assert_eq!(bounds(&t, &total("m")), (3, 3, How::Forced));
}

#[test]
fn a_budget_that_ends_leaves_the_right_names_and_a_second_run_finishes_them() {
    let (mut t, fx) = (Table::new(), probes());
    want_probes(&mut t);
    let first = t.run(&[&fx], &rows(&[]), 5);
    println!("OBS asking: (g) a budget of 5: rounds {:?}, spent {}, left {:?}", order(&first), first.spent, texts(&first.left));
    assert_eq!((order(&first), first.spent), (texts(&[probe("k4"), probe("k2")]), 7));
    assert_eq!(texts(&first.left), texts(&[probe("k1"), probe("k3")]));
    let second = t.run(&[&fx], &rows(&[]), PLENTY);
    assert_eq!(order(&second), texts(&[probe("k1"), probe("k3")]));
    assert!(second.left.is_empty());
    assert!(t.run(&[&fx], &rows(&[]), PLENTY).rounds.is_empty(), "nothing is left to read");
}

#[test]
fn two_ways_for_one_kind_the_cheaper_is_asked_first_two_forced_answers_meet_and_an_estimate_does_not_narrow_a_forced_one() {
    let f = vec![val("p", 50)];
    let spread = |name, cost, below, above, how| Spread { name, cost, below, above, how };
    let (low, guess, high, wrong) = (spread("low", 1, 2, 4, How::Forced), spread("guess", 2, -1, 1, How::Estimate), spread("high", 3, 4, 2, How::Forced), spread("wrong", 4, -40, 45, How::Forced));
    let mut t = Table::new();
    t.want(span("p"), 10);
    let mut seen = vec![];
    while let Some(r) = t.round(&[&high, &wrong, &guess, &low], &rows(&f), PLENTY) {
        let a = t.answer(&span("p")).unwrap();
        seen.push((r.way.clone(), a.least, a.most, a.how, a.by.clone()));
    }
    println!("OBS asking: (h) one kind, four ways, by cost: {seen:?}");
    assert_eq!(seen, vec![
        ("low".to_string(), 48, 54, How::Forced, "low".to_string()),
        ("guess".to_string(), 48, 54, How::Forced, "low".to_string()),
        ("high".to_string(), 48, 52, How::Forced, "high+low".to_string()),
        ("wrong".to_string(), 48, 52, How::Forced, "high+low".to_string()),
    ]);
    assert_eq!(t.counts().disagreed, 1, "a forced answer that does not meet the held one is kept out and counted");
    assert!(t.answer(&span("p")).unwrap().why_not.iter().any(|w| w.contains("wrong")));
    // the estimate first (the cheapest now): a forced answer replaces it, and a second forced answer meets that one
    let (low, guess, high) = (spread("low", 2, 2, 4, How::Forced), spread("guess", 1, -1, 1, How::Estimate), spread("high", 3, 4, 2, How::Forced));
    let mut t = Table::new();
    t.want(span("p"), 10);
    let mut seen = vec![];
    while let Some(r) = t.round(&[&low, &guess, &high], &rows(&f), PLENTY) {
        let a = t.answer(&span("p")).unwrap();
        seen.push((r.way.clone(), a.least, a.most, a.how));
    }
    assert_eq!(seen, vec![("guess".to_string(), 51, 51, How::Estimate), ("low".to_string(), 48, 54, How::Forced), ("high".to_string(), 48, 52, How::Forced)]);
}

#[test]
fn the_same_script_run_twice_gives_the_same_rounds_and_the_same_written_form() {
    fn script() -> (Vec<String>, String) {
        let f = vec![val("r1", 3), val("r2", 8), link("r1", "r2"), link("r2", "r1"), val("s1", 1), val("s2", 2), val("s3", 4), link("s1", "s2"), link("s2", "s3"), link("s3", "s1"), link("s2", "t"), val("t", 6), val("x", 7)];
        let (mut t, lk, cl, ad) = (Table::new(), Lookup::default(), Climb::default(), Adder);
        let ways: [&dyn Way; 3] = [&lk, &cl, &ad];
        t.want(best("r1"), 10);
        t.want(best("s1"), 7);
        t.want(total("s2"), 3);
        let mut out: Vec<String> = watch(&mut t, &ways, &rows(&f), PLENTY).rounds.iter().map(|r| format!("{r:?}")).collect();
        let mut g = f.clone();
        swap(&mut g, &val("t", 6), val("t", 9));
        t.step(Change { removed: vec![val("t", 6)], added: vec![val("t", 9)], keys: vec![] });
        out.extend(watch(&mut t, &ways, &rows(&g), PLENTY).rounds.iter().map(|r| format!("{r:?}")));
        (out, t.memory().to_json().to_string())
    }
    let (a, b) = (script(), script());
    println!("OBS asking: (i) the same script twice: {} rounds each, written forms of {} characters, equal {}", a.0.len(), a.1.len(), a == b);
    assert_eq!(a, b);
}

// ---------------------------------------------------------------------------------------------------- the bench

/// The way of `leaf` for the bench: no count of its own; the time spent in the rows it reads is added up.
#[derive(Default)]
struct Plain { rows_ns: Cell<u128> }
impl Way for Plain {
    fn name(&self) -> &'static str { "plain" }
    fn asks(&self, q: &Name) -> bool { q.kind == "leaf" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, TOP) }
    fn cost(&self, _q: &Name) -> u64 { 1 }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        let t0 = Instant::now();
        let r = a.rows(Sym::of("val"), &[Some(Sym::of(&q.args[0])), None]);
        self.rows_ns.set(self.rows_ns.get() + t0.elapsed().as_nanos());
        let n = r.first().map(|r| number(r[1])).unwrap_or(0);
        Answer::forced(n, n, "plain", 1)
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

/// The way of `sum` for the bench: the leaves it has and the sums it is made of, added; the time spent in the rows it reads is added up.
#[derive(Default)]
struct Summer { rows_ns: Cell<u128> }
impl Way for Summer {
    fn name(&self) -> &'static str { "summer" }
    fn asks(&self, q: &Name) -> bool { q.kind == "sum" }
    fn widest(&self, _q: &Name) -> (i64, i64) { (0, SUM_TOP) }
    fn cost(&self, _q: &Name) -> u64 { 2 }
    fn ask(&self, q: &Name, a: &mut Asker, _allowance: u64) -> Answer {
        let s = Sym::of(&q.args[0]);
        let t0 = Instant::now();
        let (has, part) = (a.rows(Sym::of("has"), &[Some(s), None]), a.rows(Sym::of("part"), &[Some(s), None]));
        self.rows_ns.set(self.rows_ns.get() + t0.elapsed().as_nanos());
        let mut parts: Vec<Answer> = has.iter().map(|r| a.ask(&leaf(r[1].text()))).collect();
        parts.extend(part.iter().map(|r| a.ask(&sum(r[1].text()))));
        Answer { least: parts.iter().map(|x| x.least).sum(), most: parts.iter().map(|x| x.most).sum(), how: How::Forced, by: "summer".into(), spent: 2, why_not: vec![] }
    }
    fn ask_group(&self, qs: &[Name], a: &mut Asker, allowance: u64) -> Vec<Answer> { qs.iter().map(|q| self.ask(q, a, allowance)).collect() }
}

fn place(t: usize, j: usize) -> String { format!("p{t}x{j}") }
fn value(t: usize, j: usize) -> i64 { ((t * 7 + j * 3) % 50) as i64 }

/// A forest of `trees` trees of nine entries each: six places; `lo` has the first three, `hi` the last three and is made of the next tree's `lo` (a
/// shared sub-sum, so that meetings occur); `top` is made of `lo` and `hi` and is wanted.
fn forest(trees: usize) -> (Vec<Fact>, Vec<String>) {
    let (mut f, mut tops) = (vec![], vec![]);
    for t in 0..trees {
        for j in 0..6 { f.push(Fact::new("val", &[&place(t, j), &value(t, j).to_string()])); }
        for j in 0..3 { f.push(Fact::new("has", &[&format!("lo{t}"), &place(t, j)])); }
        for j in 3..6 { f.push(Fact::new("has", &[&format!("hi{t}"), &place(t, j)])); }
        if t + 1 < trees { f.push(Fact::new("part", &[&format!("hi{t}"), &format!("lo{}", t + 1)])); }
        f.push(Fact::new("part", &[&format!("top{t}"), &format!("lo{t}")]));
        f.push(Fact::new("part", &[&format!("top{t}"), &format!("hi{t}")]));
        tops.push(format!("top{t}"));
    }
    (f, tops)
}

fn us(t0: Instant) -> f64 { t0.elapsed().as_secs_f64() * 1e6 }

#[test]
#[ignore]
fn bench_rounds_steps_and_backs_on_tables_of_about_two_hundred_two_thousand_and_twenty_thousand_entries() {
    for trees in [22usize, 222, 2222] {
        let (facts, tops) = forest(trees);
        let (plain, summer) = (Plain::default(), Summer::default());
        let ways: [&dyn Way; 2] = [&plain, &summer];
        let rows_us = || (plain.rows_ns.get() + summer.rows_ns.get()) as f64 / 1e3;
        let zero = || { plain.rows_ns.set(0); summer.rows_ns.set(0); };
        let mut t = Table::new();
        for (k, top) in tops.iter().enumerate() { t.want(sum(top), (k % 5) as i64 + 1); }
        let idx = rows(&facts);
        let t0 = Instant::now();
        let first = t.run(&ways, &idx, PLENTY);
        let total = us(t0);
        let c = t.counts();
        let n = first.rounds.len() as f64;
        assert!(first.left.is_empty());
        println!("OBS asking bench: {} entries ({} rows): (i) first run: {} rounds, {:.2} us a round ({:.2} in the rows the ways read, {:.2} the rest), meetings {}", c.entries, facts.len(), first.rounds.len(), total / n, rows_us() / n, (total - rows_us()) / n, c.meetings);
        let mid = trees / 2;
        // (ii) a value changed below a lo: every answer above it changes
        let (out, inn) = (Fact::new("val", &[&place(mid, 0), &value(mid, 0).to_string()]), Fact::new("val", &[&place(mid, 0), &(value(mid, 0) + 1).to_string()]));
        let mut f2 = facts.clone();
        swap(&mut f2, &out, inn.clone());
        let idx2 = rows(&f2);
        zero();
        let before = t.counts();
        let t0 = Instant::now();
        let moved = t.step(Change { removed: vec![out.clone()], added: vec![inn.clone()], keys: vec![] });
        let step_us = us(t0);
        let t0 = Instant::now();
        let ran = t.run(&ways, &idx2, PLENTY);
        let total = us(t0);
        let after = t.counts();
        let n = ran.rounds.len().max(1) as f64;
        let t0 = Instant::now();
        assert!(t.back());
        let back_us = us(t0);
        println!("OBS asking bench: {} entries: (ii) a value changed: step {:.1} us, marked {}, rounds {}, re-readings {}, of which changed {}, cut {}, {:.2} us a round ({:.2} in the rows), back after the run {:.1} us", c.entries, step_us, moved.marked.len(), ran.rounds.len(), after.rereadings - before.rereadings, after.changed - before.changed, after.cut - before.cut, total / n, rows_us() / n, back_us);
        // (ii) a leaf swapped for another of the same number: the lo is read again and stays, what stands on it is cut
        let lo = format!("lo{mid}");
        let (out_has, in_has, in_val) = (Fact::new("has", &[&lo, &place(mid, 0)]), Fact::new("has", &[&lo, "zz"]), Fact::new("val", &["zz", &value(mid, 0).to_string()]));
        let mut f3 = facts.clone();
        swap(&mut f3, &out_has, in_has.clone());
        f3.push(in_val.clone());
        let idx3 = rows(&f3);
        zero();
        let before = t.counts();
        let t0 = Instant::now();
        let moved = t.step(Change { removed: vec![out_has.clone()], added: vec![in_has.clone(), in_val.clone()], keys: vec![] });
        let step_us = us(t0);
        let t0 = Instant::now();
        let ran = t.run(&ways, &idx3, PLENTY);
        let total = us(t0);
        let after = t.counts();
        let n = ran.rounds.len().max(1) as f64;
        let t0 = Instant::now();
        assert!(t.back());
        let back_us = us(t0);
        println!("OBS asking bench: {} entries: (ii) a leaf swapped for one of the same number: step {:.1} us, marked {}, rounds {}, re-readings {}, of which changed {}, cut {}, {:.2} us a round ({:.2} in the rows), back after the run {:.1} us", c.entries, step_us, moved.marked.len(), ran.rounds.len(), after.rereadings - before.rereadings, after.changed - before.changed, after.cut - before.cut, total / n, rows_us() / n, back_us);
        // (iii) a step and a step back with nothing read between
        let t0 = Instant::now();
        for _ in 0..STEP_BACK_TIMES {
            t.step(Change { removed: vec![out.clone()], added: vec![inn.clone()], keys: vec![] });
            assert!(t.back());
        }
        println!("OBS asking bench: {} entries: (iii) step + back, nothing read between: {:.2} us (mean of {})", c.entries, us(t0) / STEP_BACK_TIMES as f64, STEP_BACK_TIMES);
    }
}


/// THE DOOR `Units`, KIND `Dissolved` (stage C, 2026-12-22): a loop that no longer holds leaves no unit behind, and the table kept along the
/// change answers as a fresh one does.
#[test]
fn a_marked_unit_is_taken_apart_and_only_the_loops_that_still_hold_are_made_again() {
    let mut f = vec![link("s1", "s2"), link("s2", "s3"), link("s3", "s1"), link("s2", "t"), val("s1", 1), val("s2", 2), val("s3", 3), val("t", 6)];
    let (mut t, lk, cl) = (Table::new(), Lookup::default(), Climb::default());
    let ways: Vec<&dyn Way> = vec![&lk, &cl];
    t.want(best("s1"), 10);
    watch(&mut t, &ways, &rows(&f), PLENTY);
    assert!(t.unit_of(&best("s1")).is_some(), "the loop of three is one unit");
    // the loop is cut: s3 no longer leads to s1
    t.step(Change { removed: vec![link("s3", "s1")], ..Default::default() });
    f.retain(|x| *x != link("s3", "s1"));
    let ran = watch(&mut t, &ways, &rows(&f), PLENTY);
    assert!(ran.left.is_empty(), "{:?}", ran.left);
    for p in ["s1", "s2", "s3"] { assert_eq!(t.unit_of(&best(p)), None, "no unit is left where no loop holds"); }
    let mut fresh = Table::new();
    fresh.want(best("s1"), 10);
    watch(&mut fresh, &ways, &rows(&f), PLENTY);
    for p in ["s1", "s2", "s3"] { assert_eq!(bounds(&t, &best(p)), bounds(&fresh, &best(p)), "the kept table answers as a fresh one"); }
    t.views_agree(&ways).unwrap();
    assert!(t.back());
    t.views_agree(&ways).unwrap();
    assert!(t.unit_of(&best("s1")).is_some(), "the unit is back with the step undone");
}
