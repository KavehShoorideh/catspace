//! PLAN 81 piece 4 (b), THE PROPOSER AT THE PLACE OF THE ERROR (SYSTEM_SPEC 9, THE WHOLE CYCLE). Game-free.
//! METHOD, the standard one for adding a feature to a fitted log-linear model: FEATURE INDUCTION BY THE SCORE TEST (Rao 1948; Della Pietra, Della Pietra and
//! Lafferty 1997, "Inducing features of random fields", where a candidate feature is ranked by the gain it would give the fitted model). It is also what LeaPR's
//! better variant does in its own way (arXiv 2510.14825: new features are asked for where the predictor's error is largest): the score weighs every case by how
//! wrong the student is there. (1) The proposer fits the student of `student` on ITS OWN games with what is kept. (2) On a sample of its decisions it reads the rows
//! of EVERY option and lists every SMALL PATTERN of each: the row `played` alone, with one row that names a place of the move, or with two rows joined to it
//! through places (each next row names a place already named). A pattern is made general: a place becomes a variable (the same place the same variable), the owner
//! becomes `?me` or `?them`, a kind is kept as a word or made a variable (four forms). (3) For each pattern, as a feature x that is 1 on the options it marks: the
//! SCORE g = sum over decisions of (x at the teacher's move, less the student's expected x), which is the slope of the likelihood in the weight of that feature at
//! weight nothing, and the INFORMATION i = sum over decisions of the variance of x under the student. The rank is g squared over i (the score statistic; twice the
//! gain of likelihood to first order). A pattern that says what a kept fact says has a score near nothing, for the fit has already used it up. (4) The best are
//! written out, those already judged are left out (the ledger's keys), of patterns with the same score and information (the same marking on the sample) one is
//! taken, and the first few are handed to the gate.
//! WHAT IT MAY READ: its own games and the keys already judged. It reads no choosing set, no sealed set and no measure, and it is told of a verdict only its word.
//! LAYER 0'S NOT: of the best patterns the forms with one row negated are scored too (read on the sample by layer 0's matcher) and ranked with the rest.
//! FACTS ON FACTS: the rows of a definition (a human's, or a kept fact made one) are mined like any other row, so a proposal may stand on them.
//! NOT DONE YET, said so: it does not read what a refusal rules out (`RulesOut`); the static rows (lines, edges) are not mined.
//! INTERFACE. THE BONE `Proposer` (PLAN 85): `Proposer::propose(readings, own decisions, kept, judged keys, limits, seed) -> Result<(Vec<Proposed<G>>,
//! ProposeReport), String>`. Kinds: `ByScoreTest { reader }` (the method above, `by_score_test`), `FromAList { texts }` (a person's list). Called by the harness.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cs_game::placed::Placed;
use cs_game::{Fact, Game, Sym};
use cs_rep::lemma::{Arg, Lit};

use super::fnv;
use super::limits::Limits;
pub use super::pattern::Sort;
use super::pattern::{key_of, Definition, PatternFact, Readings, RowMaker, PLAYED};
use super::student::{chances as chances_of, right, Design, Reader, SumOfWeights};
use super::Spot;
use crate::gate::Candidate;

/// A proposal, with the score and the information it was ranked by (on the proposer's sample).
pub struct Proposed<G: Game> { pub fact: PatternFact<G>, pub score: f64, pub information: f64 }

#[derive(Debug, Default, Clone)]
pub struct ProposeReport { pub decisions: usize, pub misses: usize, pub decisions_read: usize, pub options_read: usize, pub patterns_counted: usize, pub shortlist_found: usize, pub negated_scored: usize, pub left_out_judged: usize, pub left_out_same_marking: usize, pub seconds_fit: f64, pub seconds_count: f64, pub seconds_write: f64 }

/// The rows that are mined, each with the sorts of its arguments. A row with no place (a rule of the game, a kept fact) joins the move directly.
struct Mined { sorts: HashMap<Sym, Vec<Sort>>, played: Sym }
fn mined(rows: Vec<(Sym, Vec<Sort>)>, defs: &[Definition]) -> Mined {
    // the rows of the kinds in force, as each kind says them (`pattern::Rows::mined`)
    let mut sorts: HashMap<Sym, Vec<Sort>> = rows.into_iter().collect();
    // a defined relation: each argument of its head has the sort that variable has where the body first names it (a definition whose head cannot be sorted is not mined)
    for d in defs {
        let of: Option<Vec<Sort>> = d.head.args.iter().map(|a| d.body.iter().find_map(|l| { let so = sorts.get(&l.relation)?; l.args.iter().position(|x| x == a).and_then(|i| so.get(i).copied()) })).collect();
        if let Some(of) = of { sorts.insert(d.head.relation, of); }
    }
    Mined { sorts, played: Sym::of(PLAYED) }
}

/// One pattern as text, written into `out` (emptied first): `played` first, then the rows in the order given. `kinds`: bit 0 the kind of `played` is a variable,
/// bit 1 the kinds of the others are. No memory is taken: this is the proposer's inner loop.
fn render_into(out: &mut String, m: &Mined, played: &Fact, rows: &[&Fact], kinds: u8) {
    use std::fmt::Write;
    out.clear();
    let me = played.args[0];
    let mut places = [played.args[2]; 8];
    places[1] = played.args[3];
    let mut n_places = 2;
    let mut others = [me; 4];
    let mut n_others = 0;
    let mut fresh = 0;
    for (r, f) in std::iter::once(played).chain(rows.iter().copied()).enumerate() {
        let var_kind = if r == 0 { kinds & 1 == 1 } else { kinds & 2 == 2 };
        let sorts = &m.sorts[&f.relation];
        if r > 0 { out.push_str(" & "); }
        out.push_str(f.relation.text());
        out.push('(');
        for (i, a) in f.args.iter().enumerate() {
            if i > 0 { out.push(' '); }
            match sorts[i] {
                Sort::Owner => if *a == me { out.push_str("?me") } else {
                    let n = others[..n_others].iter().position(|o| o == a).unwrap_or_else(|| { others[n_others.min(3)] = *a; n_others = (n_others + 1).min(4); n_others - 1 });
                    if n == 0 { out.push_str("?them") } else { let _ = write!(out, "?them{}", n + 1); }
                },
                Sort::Kind => if var_kind { let _ = write!(out, "?k{fresh}"); fresh += 1; } else { out.push_str(a.text()) },
                Sort::Place => {
                    let n = places[..n_places].iter().position(|p| p == a).unwrap_or_else(|| { places[n_places.min(7)] = *a; n_places = (n_places + 1).min(8); n_places - 1 });
                    match n { 0 => out.push_str("?f"), 1 => out.push_str("?t"), n => { let _ = write!(out, "?p{}", n - 1); } }
                }
            }
        }
        out.push(')');
    }
    for n in 0..n_others { if n == 0 { out.push_str(" & differ(?me ?them)"); } else { let _ = write!(out, " & differ(?me ?them{})", n + 1); } }
}
fn render(m: &Mined, played: &Fact, rows: &[&Fact], kinds: u8) -> String { let mut s = String::new(); render_into(&mut s, m, played, rows, kinds); s }

/// Every small pattern of an option's rows, as (hash of its text, the rows it is made of, the form of its kinds). `visit` is called once a pattern.
fn patterns(rows: &[Fact], m: &Mined, mut visit: impl FnMut(u64, &Fact, &[&Fact], u8, bool)) {
    let Some(played) = rows.iter().find(|f| f.relation == m.played) else { return };
    let mut seen = HashSet::new();
    let minable: Vec<&Fact> = rows.iter().filter(|f| f.relation != m.played && m.sorts.contains_key(&f.relation) && seen.insert(*f)).collect();
    // the places a row names
    let places: Vec<Vec<Sym>> = minable.iter().map(|f| f.args.iter().zip(&m.sorts[&f.relation]).filter(|(_, s)| **s == Sort::Place).map(|(a, _)| *a).collect()).collect();
    let touches = |j: usize, ps: &[Sym]| places[j].is_empty() || places[j].iter().any(|p| ps.contains(p));
    let ends = [played.args[2], played.args[3]];
    let near: Vec<usize> = (0..minable.len()).filter(|i| touches(*i, &ends)).collect();
    let has_kind = |f: &Fact| m.sorts[&f.relation].contains(&Sort::Kind);
    let (mut a, mut b) = (String::new(), String::new());
    let mut emit = |rs: &[&Fact]| {
        for kinds in 0..4u8 {
            // a form that differs from another only in rows that name no kind is that other form: made once
            if kinds >= 2 && !rs.iter().any(|r| has_kind(r)) { continue; }
            render_into(&mut a, m, played, rs, kinds);
            let swapped = rs.len() == 2 && { render_into(&mut b, m, played, &[rs[1], rs[0]], kinds); b < a };
            visit(fnv(if swapped { b.as_bytes() } else { a.as_bytes() }), played, rs, kinds, swapped);
        }
    };
    emit(&[]);
    for &i in &near {
        emit(&[minable[i]]);
        let mut reach: Vec<Sym> = ends.to_vec();
        reach.extend(places[i].iter().copied());
        for j in 0..minable.len() {
            if j == i || !touches(j, &reach) { continue; }
            // a pair of two near rows is made once, from the earlier one
            if j < i && near.contains(&j) { continue; }
            emit(&[minable[i], minable[j]]);
        }
    }
}

/// The body a pattern's text says. The text is of `render`: literals joined by ` & `, a literal `word(arg arg ...)`.
pub fn parse_body(text: &str) -> Result<Vec<Lit>, String> {
    text.split(" & ").map(|l| {
        let (neg, l) = match l.strip_prefix("not ") { Some(rest) => (true, rest), None => (false, l) };
        let (rel, rest) = l.split_once('(').ok_or_else(|| format!("`{l}` is not a literal"))?;
        let args = rest.strip_suffix(')').ok_or_else(|| format!("`{l}` is not closed"))?;
        Ok(Lit { neg, relation: Sym::of(rel), args: args.split(' ').filter(|a| !a.is_empty()).map(Arg::parse).collect() })
    }).collect()
}

/// THE BONE `PROPOSER` (PLAN 85; the table is at the head of `cycle/mod.rs`). The question: where the reader is wrong, what new fact might help?
/// A kind reads ITS OWN decisions (`own`, of the corpus of `readings`), what is kept and the keys already judged; it reads no choosing set, no sealed set and no
/// measure. It gives candidates in the order they are to be judged; the gate judges each.
/// TO ADD A KIND (the findings of a network of the learning written as facts, the regression of a goal): write a struct and `impl Proposer`.
pub trait Proposer<G: Game>: Send + Sync {
    fn name(&self) -> String;
    fn propose(&self, readings: &Arc<Readings<G>>, own: &[u32], kept: &[&dyn Candidate<Spot>], judged: &HashSet<String>, limits: &Limits, seed: u64) -> Result<(Vec<Proposed<G>>, ProposeReport), String>;
}

/// KIND OF PROPOSER: feature induction by the score test at the place of the error (the method at the head of this file). `reader`: the kind of reader whose
/// errors it reads (it fits its own on its own games).
pub struct ByScoreTest { pub reader: Arc<dyn Reader> }
impl Default for ByScoreTest { fn default() -> Self { ByScoreTest { reader: Arc::new(SumOfWeights) } } }
impl<G: Game + Placed + 'static> Proposer<G> for ByScoreTest where G::State: Send + Sync, G::Move: Send + Sync {
    fn name(&self) -> String { "the score test at the place of the error".into() }
    fn propose(&self, readings: &Arc<Readings<G>>, own: &[u32], kept: &[&dyn Candidate<Spot>], judged: &HashSet<String>, limits: &Limits, seed: u64) -> Result<(Vec<Proposed<G>>, ProposeReport), String> { by_score_test(self.reader.as_ref(), readings, own, kept, judged, limits, seed) }
}

/// KIND OF PROPOSER: A LIST SOMEONE WROTE (a person's base set): each text of the list as a fact, in the order written, those already judged left out. It
/// reads no decision. The score and the information of a proposal are nothing (it ranks nothing).
pub struct FromAList { pub texts: Vec<String> }
impl<G: Game + Placed + 'static> Proposer<G> for FromAList where G::State: Send + Sync, G::Move: Send + Sync {
    fn name(&self) -> String { "a list someone wrote".into() }
    fn propose(&self, readings: &Arc<Readings<G>>, _own: &[u32], _kept: &[&dyn Candidate<Spot>], judged: &HashSet<String>, _limits: &Limits, _seed: u64) -> Result<(Vec<Proposed<G>>, ProposeReport), String> {
        let mut rep = ProposeReport::default();
        let mut out = vec![];
        for t in &self.texts { let body = parse_body(t)?; if judged.contains(&key_of(&body)) { rep.left_out_judged += 1; continue; } out.push(Proposed { fact: PatternFact::new(body, readings), score: 0.0, information: 0.0 }); }
        Ok((out, rep))
    }
}

pub fn by_score_test<G: Game + Placed + 'static>(reader: &dyn Reader, readings: &Arc<Readings<G>>, own: &[u32], kept: &[&dyn Candidate<Spot>], judged: &HashSet<String>, limits: &Limits, seed: u64) -> Result<(Vec<Proposed<G>>, ProposeReport), String>
where G::State: Send + Sync, G::Move: Send + Sync {
    let corpus = &readings.corpus;
    let mut rep = ProposeReport { decisions: own.len(), ..Default::default() };
    // (1) the proposer's own student, and the chance it gives each option of a sample of its decisions
    let t0 = std::time::Instant::now();
    let design = Design::of(corpus, own, kept)?;
    let student = reader.fit(&design, limits);
    let (ok, _) = right(&design, student.as_ref(), seed);
    rep.misses = ok.iter().filter(|x| !**x).count();
    // the sample: the first decisions by a hash of the seed and the decision (no order of the games decides it)
    let mut sample: Vec<usize> = (0..own.len()).collect();
    sample.sort_by_key(|k| { let mut b = seed.to_le_bytes().to_vec(); b.extend(own[*k].to_le_bytes()); fnv(&b) });
    sample.truncate(limits.propose_decisions);
    let chances: Vec<(u32, Vec<f64>)> = sample.iter().map(|k| (own[*k], chances_of(student.as_ref(), &design, *k))).collect();
    rep.decisions_read = chances.len();
    rep.options_read = chances.iter().map(|c| c.1.len()).sum();
    rep.seconds_fit = t0.elapsed().as_secs_f64();
    // (2), (3) the patterns of every option, and for each the score and the information, summed in a fixed order (thread by thread, each over its own decisions)
    let t1 = std::time::Instant::now();
    let defs = readings.definitions();
    let m = { let kit = readings.kit(); mined(RowMaker::new(&kit, None, &defs, limits.match_fuse).mined(), &defs) };
    let threads = readings.threads;
    let parts: Vec<HashMap<u64, (f64, f64)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|t| { let (chances, m, defs) = (&chances, &m, &defs); sc.spawn(move || {
            let kit = readings.kit();
            let maker = RowMaker::new(&kit, None, defs, limits.match_fuse);
            let mut sums: HashMap<u64, (f64, f64)> = HashMap::new();
            for (d, p) in chances.iter().skip(t).step_by(threads) {
                let dec = &corpus.decisions[*d as usize];
                let mut at = maker.at(dec);
                // for each pattern met at this decision: the student's expected x, and x at the teacher's move
                let mut here: HashMap<u64, (f64, f64)> = HashMap::new();
                let mut one = HashSet::new();
                for (i, pi) in p.iter().enumerate() {
                    one.clear();
                    patterns(&maker.option(&mut at, dec, i), m, |h, _, _, _, _| { one.insert(h); });
                    for h in &one { let e = here.entry(*h).or_default(); e.0 += pi; if i == dec.best() { e.1 = 1.0; } }
                }
                for (h, (mean, best)) in here { let e = sums.entry(h).or_default(); e.0 += best - mean; e.1 += mean * (1.0 - mean); }
            }
            sums
        }) }).collect();
        hs.into_iter().map(|h| h.join().expect("a counting thread")).collect()
    });
    let mut sums: HashMap<u64, (f64, f64)> = HashMap::new();
    for p in parts { for (h, (g, i)) in p { let e = sums.entry(h).or_default(); e.0 += g; e.1 += i; } }
    rep.patterns_counted = sums.len();
    let stat = |g: f64, i: f64| g * g / (i + limits.student_ridge);
    let mut ranked: Vec<(u64, (f64, f64))> = sums.into_iter().collect();
    ranked.sort_by(|a, b| stat(b.1 .0, b.1 .1).total_cmp(&stat(a.1 .0, a.1 .1)).then(a.0.cmp(&b.0)));
    ranked.truncate(limits.propose_shortlist);
    rep.seconds_count = t1.elapsed().as_secs_f64();
    // (4) the shortlist written out in full (its texts are found again at the sample's decisions), then the choice
    let t2 = std::time::Instant::now();
    let want: HashMap<u64, (f64, f64)> = ranked.iter().cloned().collect();
    let text_parts: Vec<HashMap<u64, String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|t| { let (chances, m, want, defs) = (&chances, &m, &want, &defs); sc.spawn(move || {
            let kit = readings.kit();
            let maker = RowMaker::new(&kit, None, defs, limits.match_fuse);
            let mut texts: HashMap<u64, String> = HashMap::new();
            for (d, p) in chances.iter().skip(t).step_by(threads).take(limits.propose_write_decisions.div_ceil(threads)) {
                let dec = &corpus.decisions[*d as usize];
                let mut at = maker.at(dec);
                for o in 0..p.len() {
                    patterns(&maker.option(&mut at, dec, o), m, |h, played, rs, kinds, swapped| {
                        if want.contains_key(&h) && !texts.contains_key(&h) { let rs: Vec<&Fact> = if swapped { vec![rs[1], rs[0]] } else { rs.to_vec() }; texts.insert(h, render(m, played, &rs, kinds)); }
                    });
                }
            }
            texts
        }) }).collect();
        hs.into_iter().map(|h| h.join().expect("a writing thread")).collect()
    });
    let mut texts: HashMap<u64, String> = HashMap::new();
    for p in text_parts { texts.extend(p); }
    rep.shortlist_found = texts.len();
    let mut short: Vec<(String, (f64, f64))> = ranked.iter().filter_map(|(h, c)| texts.get(h).map(|t| (t.clone(), *c))).collect();
    // LAYER 0'S NOT: of the best patterns, the forms with one row negated ("the move, this row, and NOT that row"). Their score cannot be had from the counts, so
    // each is read on the sample by the matcher. Where the negated row alone names the other side, the row `sides` names it.
    let mut negated: Vec<(String, Vec<Lit>)> = vec![];
    for (text, _) in short.iter().take(limits.propose_negated) {
        let lits = parse_body(text)?;
        let (rows, _differs): (Vec<Lit>, Vec<Lit>) = lits.into_iter().partition(|l| !l.is_differ());
        for k in 1..rows.len() {
            let mut body: Vec<Lit> = rows.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, l)| l.clone()).collect();
            let others: std::collections::BTreeSet<Sym> = rows.iter().flat_map(|l| l.vars()).filter(|v| v.text().starts_with("them")).collect();
            for v in others { body.push(Lit { neg: false, relation: Sym::of(super::pattern::SIDES), args: vec![Arg::Var(Sym::of("me")), Arg::Var(v)] }); }
            body.push(rows[k].negated());
            let t = super::pattern::text_of(&body);
            if !negated.iter().any(|n| n.0 == t) { negated.push((t, body)); }
        }
    }
    rep.negated_scored = negated.len();
    if !negated.is_empty() {
        let union: Vec<Lit> = negated.iter().flat_map(|n| n.1.iter().cloned()).collect();
        let parts: Vec<Vec<(f64, f64)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads).map(|t| { let (chances, negated, union, defs) = (&chances, &negated, &union, &defs); sc.spawn(move || {
                let kit = readings.kit();
                let maker = RowMaker::new(&kit, Some(union), defs, limits.match_fuse);
                let mut sums = vec![(0.0, 0.0); negated.len()];
                let mut cut = 0;
                for (d, p) in chances.iter().skip(t).step_by(threads) {
                    let dec = &corpus.decisions[*d as usize];
                    let mut at = maker.at(dec);
                    let mut here = vec![(0.0f64, 0.0f64); negated.len()];
                    for (i, pi) in p.iter().enumerate() {
                        let idx = cs_rep::matcher::FactIndex::from_facts(maker.option(&mut at, dec, i));
                        for (k, n) in negated.iter().enumerate() { if super::pattern::holds(&n.1, &idx, limits.match_fuse, &mut cut) { here[k].0 += pi; if i == dec.best() { here[k].1 = 1.0; } } }
                    }
                    for (k, (mean, best)) in here.into_iter().enumerate() { sums[k].0 += best - mean; sums[k].1 += mean * (1.0 - mean); }
                }
                sums
            }) }).collect();
            hs.into_iter().map(|h| h.join().expect("a thread scoring the negated forms")).collect()
        });
        for (k, (text, _)) in negated.iter().enumerate() { let (g, i) = parts.iter().fold((0.0, 0.0), |a, p| (a.0 + p[k].0, a.1 + p[k].1)); short.push((text.clone(), (g, i))); }
    }
    // the greater statistic first; of equal ones the shorter text
    short.sort_by(|a, b| stat(b.1 .0, b.1 .1).total_cmp(&stat(a.1 .0, a.1 .1)).then(a.0.len().cmp(&b.0.len())).then(a.0.cmp(&b.0)));
    let mut out = vec![];
    let mut groups = HashSet::new();
    for (text, (g, i)) in short {
        if out.len() >= limits.propose_per_cycle { break; }
        let body = parse_body(&text)?;
        if judged.contains(&key_of(&body)) { rep.left_out_judged += 1; continue; }
        if !groups.insert((g.to_bits(), i.to_bits())) { rep.left_out_same_marking += 1; continue; }
        out.push(Proposed { fact: PatternFact::new(body, readings), score: g, information: i });
    }
    rep.seconds_write = t2.elapsed().as_secs_f64();
    Ok((out, rep))
}
