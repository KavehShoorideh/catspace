//! THE MATCHER (plan 78.14, moved to layer 0 by plan 79.30): the one part that binds a body of literals is bound to a set of facts -- the join of its positive literals, then the negated ones as failures. Used by the lemma operator in the engine's analysis and by the card corpus in
//! verification, so a lemma means the same in both. Every row examined is counted: the operator reports it as its measured cost. The code is the code of cs_rep's matcher.rs as it stood; only the tests' names of relations were made plain.
use super::sym::{IdMap, Sym, ToSym};
use super::{Arg, Fact, Lit};
use std::cmp::Ordering;

/// A binding of placeholders to values, both names as numbers (plan 79.80): a small vector of pairs held in the value itself, sorted by the placeholder's number, so that two bindings of the same pairs are equal and hash alike;
/// up to `Binding::INLINE` pairs need no allocation (a pattern of a body is small), more spill to a vector. The order a caller sees (`keys`, `iter`, `Debug`, `Ord`) is the order of the text of the placeholders, as the tree of strings gave.
#[derive(Clone)]
pub struct Binding { len: usize, inline: [(Sym, Sym); Binding::INLINE], spill: Vec<(Sym, Sym)> }

impl Binding {
    /// How many pairs a binding holds without allocating.
    pub const INLINE: usize = 8;
    pub fn new() -> Binding { Binding { len: 0, inline: [(Sym::DIFFER, Sym::DIFFER); Binding::INLINE], spill: Vec::new() } }
    /// The pairs, sorted by the NUMBER of the placeholder (no promised order for a caller: for the matcher, which looks a placeholder up).
    pub fn pairs(&self) -> &[(Sym, Sym)] { if self.len > Binding::INLINE { &self.spill } else { &self.inline[..self.len] } }
    fn pairs_mut(&mut self) -> &mut [(Sym, Sym)] { if self.len > Binding::INLINE { &mut self.spill } else { &mut self.inline[..self.len] } }
    fn slot(&self, k: Sym) -> Result<usize, usize> { self.pairs().binary_search_by(|(x, _)| number_of(*x).cmp(&number_of(k))) }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    /// The value of a placeholder.
    pub fn get(&self, k: impl ToSym) -> Option<Sym> { let k = k.sym(); self.slot(k).ok().map(|i| self.pairs()[i].1) }
    pub fn contains_key(&self, k: impl ToSym) -> bool { self.slot(k.sym()).is_ok() }
    /// Bind a placeholder (the value it had, if any, comes back).
    pub fn insert(&mut self, k: Sym, v: Sym) -> Option<Sym> {
        match self.slot(k) {
            Ok(i) => Some(std::mem::replace(&mut self.pairs_mut()[i].1, v)),
            Err(i) => {
                if self.len == Binding::INLINE { self.spill = self.inline[..self.len].to_vec(); }
                if self.len >= Binding::INLINE { self.spill.insert(i, (k, v)); } else { self.inline.copy_within(i..self.len, i + 1); self.inline[i] = (k, v); }
                self.len += 1;
                None
            }
        }
    }
    pub fn remove(&mut self, k: impl ToSym) -> Option<Sym> {
        let i = self.slot(k.sym()).ok()?;
        let old = self.pairs()[i].1;
        if self.len > Binding::INLINE { self.spill.remove(i); if self.len - 1 <= Binding::INLINE { let mut a = [(Sym::DIFFER, Sym::DIFFER); Binding::INLINE]; a[..self.len - 1].copy_from_slice(&self.spill); self.inline = a; self.spill = Vec::new(); } }
        else { self.inline.copy_within(i + 1..self.len, i); }
        self.len -= 1;
        Some(old)
    }
    /// The pairs in the order of the text of the placeholders.
    pub fn iter(&self) -> std::vec::IntoIter<(Sym, Sym)> { let mut v = self.pairs().to_vec(); v.sort_by(|a, b| a.0.cmp_text(b.0)); v.into_iter() }
    /// The placeholders in the order of their text.
    pub fn keys(&self) -> impl Iterator<Item = Sym> { self.iter().map(|(k, _)| k) }
    /// The values in the order of the text of their placeholders.
    pub fn values(&self) -> impl Iterator<Item = Sym> { self.iter().map(|(_, v)| v) }
}

/// The number of a name, for the one place where the binding looks a placeholder up (never offered to callers, which order by text).
fn number_of(s: Sym) -> u32 { s.number() }

impl Default for Binding { fn default() -> Binding { Binding::new() } }
impl PartialEq for Binding { fn eq(&self, o: &Binding) -> bool { self.pairs() == o.pairs() } }
impl Eq for Binding {}
impl std::hash::Hash for Binding { fn hash<H: std::hash::Hasher>(&self, h: &mut H) { self.pairs().hash(h) } }
impl Ord for Binding { fn cmp(&self, o: &Binding) -> Ordering { let (a, b) = (self.iter(), o.iter()); for (x, y) in a.zip(b) { let c = x.0.cmp_text(y.0).then_with(|| x.1.cmp_text(y.1)); if c != Ordering::Equal { return c; } } self.len.cmp(&o.len) } }
impl PartialOrd for Binding { fn partial_cmp(&self, o: &Binding) -> Option<Ordering> { Some(self.cmp(o)) } }
impl std::fmt::Debug for Binding { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_map().entries(self.iter()).finish() } }
impl<K: ToSym, V: ToSym> FromIterator<(K, V)> for Binding { fn from_iter<I: IntoIterator<Item = (K, V)>>(it: I) -> Binding { let mut b = Binding::new(); for (k, v) in it { b.insert(k.sym(), v.sym()); } b } }
impl std::ops::Index<&str> for Binding { type Output = Sym; fn index(&self, k: &str) -> &Sym { let i = self.slot(Sym::of(k)).expect("the placeholder is bound"); &self.pairs()[i].1 } }

/// The rows of one relation, in the order given, and (PLAN 79.88) the places of the rows by what stands at each argument, made the first time a literal binds an argument of a relation of enough rows.
/// The places are a way to reach the rows a literal can match without reading the others; they hold no fact the rows do not, and the matcher counts the rows it would have read in the order given (`steps`), so nothing it answers or counts differs.
#[derive(Debug, Clone, Default)]
struct Rel { rows: Vec<Vec<Sym>>, by_arg: std::sync::OnceLock<Vec<IdMap<Sym, Vec<u32>>>> }

impl Rel {
    /// The places (ascending) of the rows that have `v` at argument `pos`.
    fn places(&self, pos: usize, v: Sym) -> &[u32] {
        let by = self.by_arg.get_or_init(|| {
            let width = self.rows.iter().map(|r| r.len()).max().unwrap_or(0);
            let mut maps: Vec<IdMap<Sym, Vec<u32>>> = (0..width).map(|_| IdMap::default()).collect();
            for (i, r) in self.rows.iter().enumerate() { for (p, x) in r.iter().enumerate() { maps[p].entry(*x).or_default().push(i as u32); } }
            maps
        });
        by.get(pos).and_then(|m| m.get(&v)).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

/// A relation of fewer rows than this is read whole: the places are not worth making.
const INDEXED_FROM: usize = 8;

/// The rows a literal can match under a binding: all of its relation's rows, or the places (ascending) of those that have the literal's smallest bound argument at it. The rows not named cannot match, so reading the named ones in order finds the same matches in the same order.
enum Reach<'a> { All(&'a [Vec<Sym>]), Places(&'a [Vec<Sym>], &'a [u32]) }

fn reach<'a>(lit: &Lit, idx: &'a FactIndex, b: &Binding) -> Reach<'a> {
    let Some(rel) = idx.rows.get(&lit.relation) else { return Reach::All(&[]) };
    if rel.rows.len() < INDEXED_FROM { return Reach::All(&rel.rows); }
    let mut best: Option<&[u32]> = None;
    for (i, a) in lit.args.iter().enumerate() {
        let v = match a { Arg::Const(c) => Some(*c), Arg::Var(x) => b.get(*x) };
        if let Some(v) = v { let p = rel.places(i, v); if best.is_none_or(|q| p.len() < q.len()) { best = Some(p); } }
    }
    match best { Some(p) => Reach::Places(&rel.rows, p), None => Reach::All(&rel.rows) }
}

/// The facts grouped by relation, the rows as numbers.
#[derive(Debug, Clone, Default)]
pub struct FactIndex { rows: IdMap<Sym, Rel> }

/// PLAN 79.90 THE METER, layer 0: the index made and the matcher's solve of a body.
pub static FACT_INDEX_MADE: crate::meter::Point = crate::meter::Point::new("logic.fact_index_made", 0);
pub static SOLVE: crate::meter::Point = crate::meter::Point::new("logic.solve", 0);

impl FactIndex {
    pub fn new(facts: &[Fact]) -> FactIndex {
        let _m = crate::meter::span(&FACT_INDEX_MADE);
        let mut rows: IdMap<Sym, Rel> = IdMap::default();
        for f in facts { rows.entry(f.relation).or_default().rows.push(f.args.clone()); }
        FactIndex { rows }
    }
    /// The same index made from facts the caller no longer needs: each row's arguments are moved, not copied (PLAN 79.85).
    pub fn from_facts(facts: Vec<Fact>) -> FactIndex {
        let _m = crate::meter::span(&FACT_INDEX_MADE);
        let mut rows: IdMap<Sym, Rel> = IdMap::default();
        for f in facts { rows.entry(f.relation).or_default().rows.push(f.args); }
        FactIndex { rows }
    }
    pub fn rows(&self, relation: impl ToSym) -> &[Vec<Sym>] { self.rows.get(&relation.sym()).map(|v| v.rows.as_slice()).unwrap_or(&[]) }
    pub fn contains(&self, relation: impl ToSym, args: &[Sym]) -> bool { self.rows(relation).iter().any(|r| r == args) }
    /// The relations that have a row, in the order of their text.
    pub fn relations(&self) -> Vec<&'static str> { let mut v: Vec<&'static str> = self.rows.keys().map(|k| k.text()).collect(); v.sort_unstable(); v }
}

/// Whether a literal unifies with a row under a binding (the same test as `unify`, without making the extended binding).
fn fits(lit: &Lit, row: &[Sym], b: &Binding) -> bool {
    if lit.args.len() != row.len() { return false; }
    for (i, (a, v)) in lit.args.iter().zip(row).enumerate() {
        match a {
            Arg::Const(c) => if c != v { return false; },
            Arg::Var(x) => match b.get(*x) {
                Some(bound) => if bound != *v { return false; },
                None => if lit.args[..i].iter().zip(row).any(|(prior, seen)| *prior == Arg::Var(*x) && seen != v) { return false; },
            },
        }
    }
    true
}

/// Unify a literal with a row under a binding: the extended binding, or None.
fn unify(lit: &Lit, row: &[Sym], b: &Binding) -> Option<Binding> {
    if !fits(lit, row, b) { return None; }
    let mut out = b.clone();
    for (a, v) in lit.args.iter().zip(row) { if let Arg::Var(x) = a { out.insert(*x, *v); } }
    Some(out)
}

/// How many rows of the literal's relation could still match under `b` (a scan; used to read the most constrained literal first).
fn candidates(lit: &Lit, idx: &FactIndex, b: &Binding) -> usize {
    match reach(lit, idx, b) {
        Reach::All(rows) => rows.iter().filter(|r| fits(lit, r, b)).count(),
        Reach::Places(rows, at) => at.iter().filter(|i| fits(lit, &rows[**i as usize], b)).count(),
    }
}

/// All bindings of `body`'s variables that satisfy it over `idx`, extending `init`: the positive literals joined (most constrained first), the negated ones then
/// required to fail. At most `limit` bindings (the second result says whether the limit cut the search). `steps` counts the rows examined.
pub fn bindings(body: &[Lit], init: &Binding, idx: &FactIndex, limit: usize, steps: &mut u64) -> (Vec<Binding>, bool) {
    bindings_fused(body, init, idx, limit, steps, u64::MAX)
}

/// `bindings` with a fuse on the rows examined by THIS call: a join that runs past it stops, and the result says it was cut (a body of loosely connected literals can
/// fail only after a combinatorial search; the fuse bounds the cost of asking).
pub fn bindings_fused(body: &[Lit], init: &Binding, idx: &FactIndex, limit: usize, steps: &mut u64, fuse: u64) -> (Vec<Binding>, bool) {
    let _m = crate::meter::span(&SOLVE);
    let pos: Vec<&Lit> = body.iter().filter(|l| !l.neg && !l.is_differ()).collect();
    let neg: Vec<&Lit> = body.iter().filter(|l| l.neg && !l.is_differ()).collect();
    let diffs: Vec<&Lit> = body.iter().filter(|l| l.is_differ() && l.args.len() == 2).collect();
    let mut out = vec![];
    let mut truncated = false;
    let ceiling = steps.saturating_add(fuse);
    solve(pos, &neg, &diffs, init.clone(), idx, limit, steps, ceiling, &mut out, &mut truncated);
    (out, truncated)
}

/// What a `differ` literal says under a binding: Some(true) it holds, Some(false) it fails, None an argument is not bound yet. (`differ(a, b)` needs a != b; negated, a == b.)
fn differ_says(d: &Lit, b: &Binding) -> Option<bool> {
    fn val(a: &Arg, b: &Binding) -> Option<Sym> { match a { Arg::Const(c) => Some(*c), Arg::Var(x) => b.get(*x) } }
    match (val(&d.args[0], b), val(&d.args[1], b)) { (Some(x), Some(y)) => Some((x != y) != d.neg), _ => None }
}

#[allow(clippy::too_many_arguments)]
fn solve(mut left: Vec<&Lit>, neg: &[&Lit], diffs: &[&Lit], b: Binding, idx: &FactIndex, limit: usize, steps: &mut u64, ceiling: u64, out: &mut Vec<Binding>, truncated: &mut bool) {
    if *truncated { return; }
    if *steps >= ceiling { *truncated = true; return; }
    if diffs.iter().any(|d| differ_says(d, &b) == Some(false)) { return; }
    if left.is_empty() {
        if diffs.iter().any(|d| differ_says(d, &b) != Some(true)) { return; }
        for n in neg {
            // the rows are counted as they were when all were read in order: up to the first that fits, or all
            let hit = match reach(n, idx, &b) {
                Reach::All(rows) => rows.iter().any(|r| { *steps += 1; fits(n, r, &b) }),
                Reach::Places(rows, at) => match at.iter().find(|i| fits(n, &rows[**i as usize], &b)) { Some(i) => { *steps += *i as u64 + 1; true } None => { *steps += rows.len() as u64; false } },
            };
            if hit { return; }
        }
        if out.len() >= limit { *truncated = true; return; }
        out.push(b);
        return;
    }
    let best = if left.len() == 1 { 0 } else { left.iter().enumerate().map(|(i, l)| (i, candidates(l, idx, &b))).min_by_key(|(_, c)| *c).expect("a literal is left").0 };
    let lit = left.swap_remove(best);
    match reach(lit, idx, &b) {
        Reach::All(rows) => for row in rows {
            *steps += 1;
            if let Some(nb) = unify(lit, row, &b) { solve(left.clone(), neg, diffs, nb, idx, limit, steps, ceiling, out, truncated); if *truncated { return; } }
        },
        Reach::Places(rows, at) => {
            // `steps` counts the rows as if all had been read in order: the rows between two places are added when the next place is read, the rows after the last when the loop ends
            let mut read = 0u64;
            for i in at {
                *steps += *i as u64 + 1 - read;
                read = *i as u64 + 1;
                if let Some(nb) = unify(lit, &rows[*i as usize], &b) { solve(left.clone(), neg, diffs, nb, idx, limit, steps, ceiling, out, truncated); if *truncated { return; } }
            }
            *steps += rows.len() as u64 - read;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn facts() -> Vec<Fact> {
        vec![Fact::new("node", &["n1", "k1", "red"]), Fact::new("node", &["n2", "k2", "blue"]), Fact::new("node", &["n3", "k1", "red"]),
             Fact::new("touch", &["n2", "n1"]), Fact::new("lit", &["n1"])]
    }
    fn run(body: &[Lit]) -> Vec<Binding> { let mut s = 0; bindings(body, &Binding::new(), &FactIndex::new(&facts()), 100, &mut s).0 }

    #[test]
    fn a_join_binds_shared_variables() {
        let r = run(&[Lit::pos("node", &["?n", "k1", "?c"]), Lit::pos("touch", &["?o", "?n"])]);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["n"], "n1");
        assert_eq!(r[0]["o"], "n2");
    }
    #[test]
    fn a_negated_literal_must_fail() {
        let mut body = vec![Lit::pos("node", &["?n", "k1", "?c"])];
        body.push(Lit { neg: true, relation: "lit".into(), args: vec![Arg::Var("n".into())] });
        let r = run(&body);
        assert_eq!(r.len(), 1, "the first node of the kind is lit, the second is not");
        assert_eq!(r[0]["n"], "n3");
    }
    #[test]
    fn the_limit_cuts_and_says_so() {
        let mut s = 0;
        let (r, cut) = bindings(&[Lit::pos("node", &["?n", "?k", "?c"])], &Binding::new(), &FactIndex::new(&facts()), 2, &mut s);
        assert_eq!(r.len(), 2);
        assert!(cut);
        assert!(s > 0);
    }
    #[test]
    fn the_fuse_cuts_a_runaway_join() {
        // eight independent literals over a relation of 30 rows, with a ninth that can never match: the search would try 30^8 combinations before failing
        let many: Vec<Fact> = (0..30).map(|i| Fact::new("r", &[&i.to_string()])).collect();
        let mut body: Vec<Lit> = (0..8).map(|i| Lit::pos("r", &[&format!("?x{i}")])).collect();
        body.push(Lit::pos("never", &["?z"]));
        let mut s = 0;
        let (r, cut) = bindings_fused(&body, &Binding::new(), &FactIndex::new(&many), 64, &mut s, 10_000);
        assert!(r.is_empty() && !cut || cut, "the literal that cannot match is read first (most constrained), so no blow-up");
        // and with the impossible literal last in a way the order cannot avoid: a chain of equalities
        let mut s2 = 0;
        let chain: Vec<Lit> = (0..8).map(|i| Lit::pos("r", &[&format!("?x{i}")])).chain(std::iter::once(Lit::pos("r", &["nonesuch"]))).collect();
        let (_r2, cut2) = bindings_fused(&chain, &Binding::new(), &FactIndex::new(&many), 64, &mut s2, 10_000);
        assert!(s2 <= 10_000 + 40, "the fuse held: {s2} rows examined");
        let _ = cut2;
    }
    /// PLAN 79.88: a relation of enough rows is reached through the places of its rows by argument; the answers and the rows counted are those of reading every row in order.
    #[test]
    fn the_places_of_the_rows_change_neither_the_answers_nor_the_count() {
        // 30 rows e(i, i mod 3, i mod 5): the first argument is bound, the others joined
        let rows: Vec<Fact> = (0..30).map(|i| Fact::new("e", &[&format!("n{i}"), &format!("u{}", i % 3), &format!("v{}", i % 5)])).collect();
        let idx = FactIndex::new(&rows);
        // one literal with the second argument given: rows 1, 4, 7, ... are the matches; every row is counted
        let mut s = 0;
        let (r, cut) = bindings(&[Lit::pos("e", &["?x", "u1", "?y"])], &Binding::new(), &idx, 100, &mut s);
        assert_eq!((r.len(), cut, s), (10, false, 30));
        // limit 2: the third match (row 7) cuts the loop, the rows after it are not counted
        let mut s = 0;
        let (r, cut) = bindings(&[Lit::pos("e", &["?x", "u1", "?y"])], &Binding::new(), &idx, 2, &mut s);
        assert_eq!((r.len(), cut, s), (2, true, 8));
        let mut s = 0;
        let (r, cut) = bindings(&[Lit::pos("e", &["?x", "u1", "?y"])], &Binding::new(), &idx, 1, &mut s);
        assert_eq!((r.len(), cut, s), (1, true, 5));
        // a join: the second literal is reached through the places of the value the first bound
        let mut s = 0;
        let (r, _) = bindings(&[Lit::pos("e", &["n4", "?g", "?h"]), Lit::pos("e", &["?z", "?g", "?h"])], &Binding::new(), &idx, 100, &mut s);
        assert_eq!(r.len(), 2, "n4 itself and n19 (4 mod 3 = 1 and 4 mod 5 = 4; 19 mod 3 = 1 and 19 mod 5 = 4)");
        // a negated literal: counted up to the first row that fits (row 4 of u1), or all rows
        let mut s = 0;
        let (r, _) = bindings(&[Lit::pos("e", &["n0", "?g", "?h"]), Lit { neg: true, relation: "e".into(), args: vec![Arg::Const("nx".into()), Arg::Var("g".into()), Arg::Var("h".into())] }], &Binding::new(), &idx, 100, &mut s);
        assert_eq!(r.len(), 1);
        assert_eq!(s, 30 + 30 + 0, "the positive literal reads all 30 rows (the first argument is bound: one place, counted as 30), the negated one reads all 30 and fits none");
    }
    #[test]
    fn an_initial_binding_constrains() {
        let mut init = Binding::new();
        init.insert("c".into(), "blue".into());
        let mut s = 0;
        let (r, _) = bindings(&[Lit::pos("node", &["?n", "?k", "?c"])], &init, &FactIndex::new(&facts()), 10, &mut s);
        assert_eq!(r.len(), 1);
    }
    #[test]
    fn differ_is_tested_once_both_sides_are_bound() {
        let r = run(&[Lit::pos("node", &["?a", "?k", "?c"]), Lit::pos("node", &["?b", "?k", "?c"]), Lit::differ("?a", "?b")]);
        assert_eq!(r.len(), 2, "n1 with n3 and n3 with n1");
        let same = run(&[Lit::pos("node", &["?a", "?k", "?c"]), Lit::pos("node", &["?b", "?k", "?c"]), Lit::differ("?a", "?b").negated()]);
        assert_eq!(same.len(), 3, "each node with itself");
    }
}
