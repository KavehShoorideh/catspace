//! PLAN 79.90 THE METER (SYSTEM_SPEC 11, blocks "THE SHELL, ONE DESIGN" (7) and "Imagining sub-goals" (e); ledger rows 96, 94, 87; piece: layer 0, the one timing code of the system).
//!
//! Kaveh 2026-12-05: "we definitely want to time everything ... how many times we call [the rules library] ... Basically, we want a timing per layer."
//! This module names no thing of any world: a point is a name and a layer number, nothing else. The layers above and below declare their points and put a guard at the top of the function the point is about; no other crate holds timing code.
//!
//! INTERFACE (what it takes, what it returns, who calls it).
//!   `Point`      a named point of a layer. Declared as `pub static NAME: Point = Point::new("layer.what", 2);` in the crate that owns the function (`Point::rule` for a call into the game's rules, which the print counts in the one line "calls into the game's rules").
//!   `span(&'static Point) -> Guard`   adds one call to the point and, when the guard is dropped, the time it lived: WHOLE (with what it called) and OWN (the whole less the whole of the guards opened and closed inside it, on this thread). A point called inside itself (a recursion) adds its whole time once, at the outermost call.
//!   `count(&'static Point)`           adds one call and no time: for the cheapest calls, where two clock reads would cost more than the call.
//!   `on(bool)`, `is_on()`             the switch, off unless asked, one flag for all threads. Off, a point costs one relaxed read of the flag.
//!   `take() -> Table`                 the table of THIS thread, emptied. A table is one row (calls, whole, own) a point; tables ADD (`+`, `+=`), so a driver that runs on many threads sums the tables its workers took.
//!   `deposit()`, `total() -> Table`   a worker thread hands its table over at its end (`deposit`), and the driver takes the sum of all deposits and its own thread (`total`), emptying them.
//!   `args_on(&args) -> bool`, `print_total(analysed, played)`   what every driver calls: `--meter` among the arguments switches on; at the end the sum of the tables is printed.
//!   `Table::by_layer`, `Table::by_point`, `Table::rule_calls`, `Table::report(analysed, played) -> Vec<String>`   the one print every driver uses: a table by layer (own seconds, share of the own seconds of all points), then by point (layer, calls, whole seconds, own seconds, own microseconds a call), then one line with the calls into the game's rules in all, the positions analysed and the moves played where there are some. Every number with its unit; each line starts `OBS meter`.
//!   Who calls: the layers' functions (`span`, `count`) and every driver (`on`, `take`, `report`).
//!   THE TIMELINE (Kaveh 2026-12-09: "the order of the questions is important and the rough time taken"). `told(&'static Point, || words) -> Told`   where the timeline is on, one EVENT when the guard is dropped: the point, the words of the question (made only where the timeline is on), how deep it lay inside other told guards of this thread, when it began (seconds since the thread's first event) and how long it lived. `timeline_on(bool)` the switch (off unless asked: a point then costs one relaxed read); `timeline_take() -> Vec<Event>` the events of THIS thread in the order they BEGAN, emptied. It adds nothing to the tables and decides nothing. Who calls: the layers' functions beside their `span`, and a driver given `--timeline`.
use std::cell::RefCell;
use std::ops::{Add, AddAssign};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// A point of a layer: a name and a layer number. Registered once, on its first use.
pub struct Point { pub name: &'static str, pub layer: u8, pub rules: bool, id: AtomicU32 }

impl Point {
    pub const fn new(name: &'static str, layer: u8) -> Point { Point { name, layer, rules: false, id: AtomicU32::new(0) } }
    /// A point that is a call into the game's rules (counted in the print's line of calls into the rules).
    pub const fn rule(name: &'static str, layer: u8) -> Point { Point { name, layer, rules: true, id: AtomicU32::new(0) } }
    /// The index of the point in every table (registered at the first call).
    fn index(&'static self) -> usize {
        let v = self.id.load(Relaxed);
        if v != 0 { return v as usize - 1; }
        let mut reg = REGISTRY.lock().unwrap();
        let v = self.id.load(Relaxed);
        if v != 0 { return v as usize - 1; }
        reg.push(self);
        self.id.store(reg.len() as u32, Relaxed);
        reg.len() - 1
    }
}

static ON: AtomicBool = AtomicBool::new(false);
static REGISTRY: Mutex<Vec<&'static Point>> = Mutex::new(Vec::new());
static DEPOSITS: Mutex<Option<Table>> = Mutex::new(None);

/// Switch the meter on or off for every thread.
pub fn on(yes: bool) { ON.store(yes, Relaxed); }
pub fn is_on() -> bool { ON.load(Relaxed) }

/// What one point holds: calls, whole nanoseconds, own nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Row { pub calls: u64, pub whole_ns: u64, pub own_ns: u64 }

#[derive(Default)]
struct Local { table: Table, child: Vec<u64>, active: Vec<u32> }

thread_local! { static LOCAL: RefCell<Local> = RefCell::new(Local::default()); }

/// Opened by `span`; adds the time on drop.
#[must_use = "a guard times what lives while it does"]
pub struct Guard { live: Option<(usize, Instant)> }

/// One call of `p`, timed until the guard is dropped (nothing at all while the meter is off).
#[inline]
pub fn span(p: &'static Point) -> Guard {
    if !ON.load(Relaxed) { return Guard { live: None }; }
    let i = p.index();
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.active.len() <= i { l.active.resize(i + 1, 0); }
        l.active[i] += 1;
        l.table.row_mut(i).calls += 1;
        l.child.push(0);
    });
    Guard { live: Some((i, Instant::now())) }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let Some((i, t0)) = self.live else { return };
        let whole = t0.elapsed().as_nanos() as u64;
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            let child = l.child.pop().unwrap_or(0);
            l.active[i] -= 1;
            let outermost = l.active[i] == 0;
            let r = l.table.row_mut(i);
            if outermost { r.whole_ns += whole; }
            r.own_ns += whole.saturating_sub(child);
            if let Some(parent) = l.child.last_mut() { *parent += whole; }
        });
    }
}

/// One call of `p`, no time (the cheapest calls).
#[inline]
pub fn count(p: &'static Point) {
    if !ON.load(Relaxed) { return; }
    let i = p.index();
    LOCAL.with(|l| l.borrow_mut().table.row_mut(i).calls += 1);
}

/// The table of this thread, emptied.
pub fn take() -> Table { LOCAL.with(|l| std::mem::take(&mut l.borrow_mut().table)) }

/// A worker's table handed over at its end.
pub fn deposit() {
    let t = take();
    let mut d = DEPOSITS.lock().unwrap();
    *d = Some(match d.take() { Some(x) => x + t, None => t });
}

/// The sum of every deposit and of this thread's table; both emptied.
pub fn total() -> Table {
    let mine = take();
    match DEPOSITS.lock().unwrap().take() { Some(x) => x + mine, None => mine }
}

/// THE SWITCH OF EVERY DRIVER: `--meter` among the arguments turns the meter on and says so (the flag is never read by the work).
pub fn args_on(args: &[String]) -> bool {
    let yes = args.iter().any(|a| a == "--meter");
    if yes { on(true); }
    yes
}

/// THE END OF EVERY DRIVER that was given `--meter`: the sum of every thread's table printed by the one print. A driver that ran on a pool of threads has its workers `deposit` first.
pub fn print_total(analysed: u64, played: Option<u64>) {
    on(false);
    for l in total().report(analysed, played) { println!("{l}"); }
}

/// A row for every point, by the index of the point: tables of two threads add.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Table { rows: Vec<Row> }

impl Table {
    fn row_mut(&mut self, i: usize) -> &mut Row { if self.rows.len() <= i { self.rows.resize(i + 1, Row::default()); } &mut self.rows[i] }
    pub fn get(&self, p: &'static Point) -> Row { self.rows.get(p.index()).copied().unwrap_or_default() }
    pub fn is_empty(&self) -> bool { self.rows.iter().all(|r| r.calls == 0) }
    /// The points with a call, in the order they were first used, with their row.
    pub fn by_point(&self) -> Vec<(&'static Point, Row)> {
        let reg = REGISTRY.lock().unwrap();
        self.rows.iter().enumerate().filter(|(_, r)| r.calls > 0).map(|(i, r)| (reg[i], *r)).collect()
    }
    /// (layer, calls, own nanoseconds) for each layer that has a call, ascending.
    pub fn by_layer(&self) -> Vec<(u8, u64, u64)> {
        let mut out: Vec<(u8, u64, u64)> = vec![];
        for (p, r) in self.by_point() {
            match out.iter_mut().find(|x| x.0 == p.layer) { Some(x) => { x.1 += r.calls; x.2 += r.own_ns; } None => out.push((p.layer, r.calls, r.own_ns)) }
        }
        out.sort();
        out
    }
    /// The calls into the game's rules, all points of `Point::rule` together.
    pub fn rule_calls(&self) -> u64 { self.by_point().iter().filter(|(p, _)| p.rules).map(|(_, r)| r.calls).sum() }
    /// The own nanoseconds of all points: what the guards cover, each nanosecond once.
    pub fn own_ns(&self) -> u64 { self.rows.iter().map(|r| r.own_ns).sum() }

    /// THE PRINT, one for every driver: by layer, by point, then one line of the calls into the rules, the positions analysed and the moves played (where there are some).
    pub fn report(&self, analysed: u64, played: Option<u64>) -> Vec<String> {
        let mut out = vec![];
        let sum = self.own_ns().max(1) as f64;
        for (layer, calls, own) in self.by_layer() {
            out.push(format!("OBS meter layer {layer}: calls {calls}, own {:.6} s, share {:.1} % of the own seconds of all points", own as f64 / 1e9, 100.0 * own as f64 / sum));
        }
        let mut pts = self.by_point();
        pts.sort_by_key(|(p, r)| (p.layer, std::cmp::Reverse(r.own_ns), p.name));
        for (p, r) in pts {
            if r.whole_ns == 0 && r.own_ns == 0 { out.push(format!("OBS meter point {}: layer {}, calls {}, counted only (not timed)", p.name, p.layer, r.calls)); continue; }
            out.push(format!("OBS meter point {}: layer {}, calls {}, whole {:.6} s, own {:.6} s, own {:.3} us a call", p.name, p.layer, r.calls, r.whole_ns as f64 / 1e9, r.own_ns as f64 / 1e9, r.own_ns as f64 / 1e3 / r.calls as f64));
        }
        out.push(format!("OBS meter calls into the game's rules {}, positions analysed {}, moves played {}", self.rule_calls(), analysed, played.map_or("none".to_string(), |n| n.to_string())));
        out
    }
}

impl AddAssign for Table {
    fn add_assign(&mut self, o: Table) {
        if self.rows.len() < o.rows.len() { self.rows.resize(o.rows.len(), Row::default()); }
        for (a, b) in self.rows.iter_mut().zip(o.rows) { a.calls += b.calls; a.whole_ns += b.whole_ns; a.own_ns += b.own_ns; }
    }
}
impl Add for Table { type Output = Table; fn add(mut self, o: Table) -> Table { self += o; self } }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as M;
    /// the switch is one flag for the process: the tests that set it run one at a time
    static ONE: M<()> = M::new(());
    static OUTER: Point = Point::new("test.outer", 1);
    static INNER: Point = Point::new("test.inner", 0);
    static RULE: Point = Point::rule("test.rule", 2);
    static CHEAP: Point = Point::new("test.cheap", 2);
    static LOOP: Point = Point::new("test.loop", 1);

    fn spin(ms: u64) { let t = Instant::now(); while t.elapsed().as_millis() < ms as u128 {} }

    #[test]
    fn nesting_gives_own_time_below_whole_time_and_the_parts_add_up() {
        let _g = ONE.lock().unwrap();
        on(true); take();
        { let _o = span(&OUTER); spin(3); { let _i = span(&INNER); spin(5); } spin(2); }
        on(false);
        let t = take();
        let (o, i) = (t.get(&OUTER), t.get(&INNER));
        assert_eq!((o.calls, i.calls), (1, 1));
        assert!(o.whole_ns >= o.own_ns + i.whole_ns - 1, "whole of the outer holds the whole of the inner");
        assert!(o.own_ns < o.whole_ns);
        assert_eq!(i.own_ns, i.whole_ns);
        assert!(o.own_ns >= 5_000_000 && o.own_ns < o.whole_ns - 4_000_000, "own is about 5 ms: {}", o.own_ns);
        assert_eq!(t.own_ns(), o.whole_ns, "the own times of all points are the whole of the outermost");
    }

    #[test]
    fn a_point_inside_itself_adds_its_whole_time_once() {
        let _g = ONE.lock().unwrap();
        on(true); take();
        { let _a = span(&LOOP); { let _b = span(&LOOP); spin(2); } }
        on(false);
        let r = take().get(&LOOP);
        assert_eq!(r.calls, 2);
        assert_eq!(r.own_ns, r.whole_ns, "one point: own is whole, not double");
    }

    #[test]
    fn off_counts_nothing_and_costs_next_to_nothing() {
        let _g = ONE.lock().unwrap();
        on(false); take();
        let t0 = Instant::now();
        const N: u64 = 1_000_000;
        for _ in 0..N { let _s = span(&OUTER); count(&CHEAP); }
        let per = t0.elapsed().as_nanos() as f64 / N as f64;
        assert!(take().is_empty(), "nothing is written while off");
        println!("OBS meter off: {per:.2} ns a span and a count together");
        assert!(per < 200.0, "off costs one read of a flag a point: {per} ns");
    }

    #[test]
    fn count_adds_a_call_and_no_time_and_rules_are_summed() {
        let _g = ONE.lock().unwrap();
        on(true); take();
        count(&CHEAP); count(&CHEAP);
        { let _r = span(&RULE); }
        on(false);
        let t = take();
        assert_eq!(t.get(&CHEAP), Row { calls: 2, whole_ns: 0, own_ns: 0 });
        assert_eq!(t.rule_calls(), 1);
        assert!(t.report(3, Some(1)).last().unwrap().contains("calls into the game's rules 1, positions analysed 3, moves played 1"));
    }

    #[test]
    fn tables_of_threads_add() {
        let _g = ONE.lock().unwrap();
        on(true); take(); total();
        let workers: Vec<_> = (0..4).map(|_| std::thread::spawn(|| { for _ in 0..10 { let _s = span(&OUTER); spin(1); } deposit(); })).collect();
        for w in workers { w.join().unwrap(); }
        { let _s = span(&OUTER); }
        on(false);
        let t = total();
        let r = t.get(&OUTER);
        assert_eq!(r.calls, 41);
        assert!(r.whole_ns >= 40_000_000);
        let a = Table { rows: vec![Row { calls: 1, whole_ns: 5, own_ns: 3 }] };
        let b = Table { rows: vec![Row { calls: 2, whole_ns: 7, own_ns: 7 }, Row { calls: 1, whole_ns: 1, own_ns: 1 }] };
        assert_eq!((a + b).rows, vec![Row { calls: 3, whole_ns: 12, own_ns: 10 }, Row { calls: 1, whole_ns: 1, own_ns: 1 }]);
    }

    #[test]
    fn what_the_meter_costs_on() {
        let _g = ONE.lock().unwrap();
        on(true); take();
        const N: u64 = 200_000;
        let t0 = Instant::now();
        for _ in 0..N { let _s = span(&INNER); }
        let per = t0.elapsed().as_nanos() as f64 / N as f64;
        on(false); take();
        println!("OBS meter on: {per:.1} ns a span");
    }
}

// ---------------------------------------------------------------------------------------------------- the timeline

static TIMELINE_ON: AtomicBool = AtomicBool::new(false);

/// One question of the timeline: the point, the words, the depth inside other questions, the second it began (since the thread's first), the seconds it lived.
#[derive(Debug, Clone)]
pub struct Event { pub point: &'static str, pub layer: u8, pub words: String, pub depth: u32, pub began_s: f64, pub seconds: f64 }

#[derive(Default)]
struct Line { first: Option<Instant>, depth: u32, order: u64, events: Vec<(u64, Event)> }

thread_local! { static LINE: RefCell<Line> = RefCell::new(Line::default()); }

/// The guard of one question of the timeline (see the head).
pub struct Told { live: Option<(&'static Point, String, u32, u64, Instant)> }

pub fn timeline_on(yes: bool) { TIMELINE_ON.store(yes, Relaxed); }
pub fn timeline_is_on() -> bool { TIMELINE_ON.load(Relaxed) }

pub fn told(p: &'static Point, words: impl FnOnce() -> String) -> Told {
    if !TIMELINE_ON.load(Relaxed) { return Told { live: None }; }
    let now = Instant::now();
    LINE.with(|l| {
        let mut l = l.borrow_mut();
        if l.first.is_none() { l.first = Some(now); }
        let (depth, order) = (l.depth, l.order);
        l.depth += 1;
        l.order += 1;
        Told { live: Some((p, words(), depth, order, now)) }
    })
}

impl Drop for Told {
    fn drop(&mut self) {
        let Some((p, words, depth, order, began)) = self.live.take() else { return };
        let seconds = began.elapsed().as_secs_f64();
        LINE.with(|l| {
            let mut l = l.borrow_mut();
            l.depth = l.depth.saturating_sub(1);
            let began_s = l.first.map(|f| began.duration_since(f).as_secs_f64()).unwrap_or(0.0);
            l.events.push((order, Event { point: p.name, layer: p.layer, words, depth, began_s, seconds }));
        });
    }
}

/// The events of this thread in the order they began, emptied.
pub fn timeline_take() -> Vec<Event> {
    LINE.with(|l| {
        let mut l = l.borrow_mut();
        let mut v = std::mem::take(&mut l.events);
        *l = Line::default();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    })
}

#[cfg(test)]
mod timeline_tests {
    use super::*;
    static OUTER: Point = Point::new("test.timeline_outer", 0);
    static INNER: Point = Point::new("test.timeline_inner", 0);
    #[test]
    fn events_come_in_the_order_they_began_with_their_depth() {
        timeline_on(true);
        { let _a = told(&OUTER, || "first".into()); { let _b = told(&INNER, || "inside".into()); } }
        { let _c = told(&OUTER, || "second".into()); }
        let v = timeline_take();
        timeline_on(false);
        let got: Vec<(&str, u32)> = v.iter().map(|e| (e.words.as_str(), e.depth)).collect();
        assert_eq!(got, vec![("first", 0), ("inside", 1), ("second", 0)]);
        assert!(v[0].seconds >= v[1].seconds && v[2].began_s >= v[0].began_s);
        assert!(timeline_take().is_empty());
        { let _d = told(&OUTER, || panic!("the words are not made where the timeline is off")); }
    }
}
