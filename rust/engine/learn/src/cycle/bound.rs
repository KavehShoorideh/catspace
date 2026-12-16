//! PLAN 87, A KIND OF READER THAT READS WHAT THE FACTS BOUND TO (SYSTEM_SPEC 9, "THE BONES OF THE LEARNING LOOP", the bone READER; ledger row 137; Kaveh
//! 2026-12-15: facts, pieces and patterns as nodes of one graph; "keep going until you get to a point where facts help somewhat").
//! WHY. Many moves of a decision carry the very same kept facts, and a reader of the marks alone cannot part them (plan 84's trace of the misses). An instance
//! of a fact says more than its mark: WHICH kind of unit moved, which kind was taken, which kind stands unguarded.
//! METHOD, the standard one and the student's own: the conditional logit (McFadden 1974) with MORE COLUMNS. Beside one weight a fact, one weight for each
//! INSTANCE SHAPE met often enough on the fitting games: a fact together with the values its placeholders were bound to (as the source of the design kept them:
//! the kinds of unit). The score of a move is the sum of the weights of its facts and of the shapes of its instances. In the words of the literature this is
//! the same model with interaction terms between a fact and the categories of its arguments; nothing else is new. The fit is `student::fit`, unchanged.
//! It may play: every weight is named by a fact and the kinds it bound (`told`).
//! INTERFACE. `SumByWhatWasBound`: `impl Reader`. `fit_bound(&design, limits) -> BoundStudent` (`impl Fitted`); `BoundStudent::told()` the shapes with their
//! weights; `shapes()` how many. A design that was not bound gives the sum of one weight a fact.
//! NUMBER, INVENTED (an experiment's): `Limits::bound_least`, the least options of the fitting games a shape must stand on to get a weight.
use std::collections::HashMap;
use std::sync::Arc;

use cs_game::Sym;

use super::limits::Limits;
use super::student::{fit, Design, Fitted, Instance, Reader, Seen};

#[derive(Clone, Copy, Debug, Default)]
pub struct SumByWhatWasBound;
impl Reader for SumByWhatWasBound {
    fn card(&self, l: &Limits) -> String { format!("sum by what was bound v1: conditional logit on the teacher's first move, one weight a fact and one a shape of an instance met on at least {} options, ridge {}, steps {}, still {}; right = the pick is accepted", l.bound_least, l.student_ridge, l.student_steps, l.student_still) }
    fn may_play(&self) -> bool { true }
    fn fit(&self, d: &Design, l: &Limits) -> Arc<dyn Fitted> { Arc::new(fit_bound(d, l)) }
}

pub struct BoundStudent { pub facts: usize, pub w: Vec<f64>, pub steps: usize, column: HashMap<Instance, u16>, shapes: Vec<(Instance, u64)> }
impl BoundStudent {
    pub fn shapes(&self) -> usize { self.shapes.len() }
    /// Each shape: its fact, what it bound, the options of the fitting games it stood on, its weight.
    pub fn told(&self) -> Vec<(u16, &[(Sym, Sym)], u64, f64)> { self.shapes.iter().enumerate().map(|(i, (s, n))| (s.fact, s.bound.as_slice(), *n, self.w[self.facts + i])).collect() }
    fn columns(&self, o: &Seen) -> Vec<u16> { let mut c: Vec<u16> = o.bound.iter().filter_map(|i| self.column.get(i).copied()).collect(); c.sort_unstable(); c.dedup(); c }
}
impl Fitted for BoundStudent {
    fn scores(&self, options: &[Seen]) -> Vec<f64> { options.iter().map(|o| o.facts.iter().map(|f| self.w[*f as usize]).sum::<f64>() + self.columns(o).iter().map(|c| self.w[*c as usize]).sum::<f64>()).collect() }
    fn may_play(&self) -> bool { true }
}

pub fn fit_bound(d: &Design, l: &Limits) -> BoundStudent {
    // the shapes met, with the options they stand on (an instance that bound nothing the source kept says no more than its fact)
    let mut met: HashMap<&Instance, u64> = HashMap::new();
    for o in 0..d.options() { let here = d.bound_of(o); for (i, x) in here.iter().enumerate() { if !x.bound.is_empty() && !here[..i].contains(x) { *met.entry(x).or_default() += 1; } } }
    let text = |x: &Instance| format!("{:05} {}", x.fact, x.bound.iter().map(|(k, v)| format!("{}={}", k.text(), v.text())).collect::<Vec<_>>().join(" "));
    let mut shapes: Vec<(Instance, u64)> = met.into_iter().filter(|(_, n)| *n >= l.bound_least).map(|(x, n)| (x.clone(), n)).collect();
    shapes.sort_by_key(|(x, _)| text(x));
    shapes.truncate(u16::MAX as usize - d.facts);
    let column: HashMap<Instance, u16> = shapes.iter().enumerate().map(|(i, (x, _))| (x.clone(), (d.facts + i) as u16)).collect();
    let mut s = BoundStudent { facts: d.facts, w: vec![], steps: 0, column, shapes };
    let more: Vec<Vec<u16>> = (0..d.options()).map(|o| s.columns(&Seen { facts: &[], bound: d.bound_of(o) })).collect();
    let fitted = fit(&d.with_more(&more, d.facts + s.shapes.len()), l);
    s.w = fitted.w;
    s.steps = fitted.steps;
    s
}
