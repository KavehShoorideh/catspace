//! LAYER 0, MODULE 1 (LOGIC), PLAN 79.72 PART A: THE PROGRESS OF A FORMULA, THE ROWS WHOSE FAILING FAILS IT, SUBSTITUTION OF A PLACEHOLDER (SYSTEM_SPEC 11 blocks "The progress of a subgoal is read from the form of the goal", "Layers 0 and 2 opened for two small additions"; ledger rows 74, 76).
//! Moved here from cs_tactics (progress.rs, plan 79.71), which wrote them for lack of a place in layer 0. Names no game, no world.
//!
//! INTERFACE (written before the bodies; callers: cs_tactics progress.rs, joint.rs, plantree.rs).
//!   `subst(&Formula, var, val) -> Formula`          the formula with a placeholder replaced by a constant everywhere it is free (a quantifier of the same name shadows it).
//!   `lits_of(&Formula) -> Vec<Lit>`                 every literal the formula reads, in order.
//!   `progress(&Formula, &FactIndex) -> f64`         between 0 and 1, FROM THE FORM ONLY: a row is 0 or 1; `And` the share of its parts' progress; `Or` and `Some` the best branch; `Every` the share of the members' progress; `AtLeast` the count of members holding over the number (at most 1);
//!                                                   `Not` is one minus the progress of what it negates. Nothing written for a goal. Progress is 1 where the formula holds, for the forms without a `Not` (tested); for a `Not` of a partial formula it is one minus a share, so 1 only where the share is 0 (owed to Lean, listed in the BUILT note).
//!   `falsifiers(&Formula) -> Vec<Lit>`              the positive rows whose failing makes the formula fail (every row of an `And`, recursively; an `Or` only where one branch is left; anything else none).
use super::formula::holds;
use super::matcher::Binding;
use super::{Arg, Domain, FactIndex, Formula, Lit, Sym, ToSym};

/// The members a quantifier ranges over, sorted.
fn members(d: &Domain, idx: &FactIndex) -> Vec<Sym> {
    match d {
        Domain::Set(s) => s.iter().copied().collect(),
        Domain::Relation(r) => { let mut v: Vec<Sym> = idx.rows(*r).iter().filter(|row| row.len() == 1).map(|row| row[0]).collect(); v.sort(); v.dedup(); v }
    }
}

/// The formula with `var` replaced by the constant `val` wherever it is free.
pub fn subst(f: &Formula, var: impl ToSym, val: impl ToSym) -> Formula {
    let (var, val) = (var.sym(), val.sym());
    subst_sym(f, var, val)
}

fn subst_sym(f: &Formula, var: Sym, val: Sym) -> Formula {
    let lit = |l: &Lit| Lit { neg: l.neg, relation: l.relation, args: l.args.iter().map(|a| match a { Arg::Var(v) if *v == var => Arg::Const(val), x => *x }).collect() };
    match f {
        Formula::Lit(l) => Formula::Lit(lit(l)),
        Formula::And(v) => Formula::And(v.iter().map(|x| subst_sym(x, var, val)).collect()),
        Formula::Or(v) => Formula::Or(v.iter().map(|x| subst_sym(x, var, val)).collect()),
        Formula::Not(b) => Formula::Not(Box::new(subst_sym(b, var, val))),
        Formula::Some { var: v, over, body } => Formula::Some { var: *v, over: over.clone(), body: if *v == var { body.clone() } else { Box::new(subst_sym(body, var, val)) } },
        Formula::Every { var: v, over, body } => Formula::Every { var: *v, over: over.clone(), body: if *v == var { body.clone() } else { Box::new(subst_sym(body, var, val)) } },
        Formula::AtLeast { count, var: v, over, body } => Formula::AtLeast { count: *count, var: *v, over: over.clone(), body: if *v == var { body.clone() } else { Box::new(subst_sym(body, var, val)) } },
    }
}

/// Every literal the formula reads.
pub fn lits_of(f: &Formula) -> Vec<Lit> {
    match f {
        Formula::Lit(l) => vec![l.clone()],
        Formula::And(v) | Formula::Or(v) => v.iter().flat_map(lits_of).collect(),
        Formula::Not(b) => lits_of(b),
        Formula::Some { body, .. } | Formula::Every { body, .. } | Formula::AtLeast { body, .. } => lits_of(body),
    }
}

fn formula_true(f: &Formula, idx: &FactIndex) -> bool { holds(f, &Binding::new(), idx).unwrap_or(false) }

/// THE PROGRESS OF A FORMULA, read from its form (see the header).
pub fn progress(f: &Formula, idx: &FactIndex) -> f64 {
    match f {
        Formula::Lit(_) => if formula_true(f, idx) { 1.0 } else { 0.0 },
        Formula::And(v) => if v.is_empty() { 1.0 } else { v.iter().map(|x| progress(x, idx)).sum::<f64>() / v.len() as f64 },
        Formula::Or(v) => v.iter().map(|x| progress(x, idx)).fold(0.0, f64::max),
        Formula::Not(b) => 1.0 - progress(b, idx),
        Formula::Some { var, over, body } => members(over, idx).iter().map(|m| progress(&subst_sym(body, *var, *m), idx)).fold(0.0, f64::max),
        Formula::Every { var, over, body } => { let m = members(over, idx); if m.is_empty() { 1.0 } else { m.iter().map(|x| progress(&subst_sym(body, *var, *x), idx)).sum::<f64>() / m.len() as f64 } }
        Formula::AtLeast { count, var, over, body } => { let n = members(over, idx).iter().filter(|m| formula_true(&subst_sym(body, *var, **m), idx)).count(); if *count == 0 { 1.0 } else { (n as f64 / *count as f64).min(1.0) } }
    }
}

/// The positive rows whose failing makes the formula fail (see the header).
pub fn falsifiers(f: &Formula) -> Vec<Lit> {
    match f {
        Formula::Lit(l) if !l.neg => vec![l.clone()],
        Formula::And(v) => v.iter().flat_map(falsifiers).collect(),
        Formula::Or(v) if v.len() == 1 => falsifiers(&v[0]),
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logic::Fact;

    fn l(r: &str, a: &[&str]) -> Formula { Formula::Lit(Lit::pos(r, a)) }
    fn idx() -> FactIndex { FactIndex::new(&[Fact::new("thing", &["a"]), Fact::new("thing", &["b"]), Fact::new("thing", &["c"]), Fact::new("red", &["a"]), Fact::new("red", &["b"])]) }
    fn over(r: &str) -> Domain { Domain::Relation(r.into()) }

    #[test]
    fn progress_is_read_from_the_form() {
        let i = idx();
        assert_eq!(progress(&l("red", &["a"]), &i), 1.0);
        assert_eq!(progress(&l("red", &["c"]), &i), 0.0);
        assert_eq!(progress(&Formula::And(vec![l("red", &["a"]), l("red", &["c"])]), &i), 0.5);
        assert_eq!(progress(&Formula::Or(vec![l("red", &["c"]), l("red", &["a"])]), &i), 1.0);
        let every = Formula::Every { var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) };
        assert!((progress(&every, &i) - 2.0 / 3.0).abs() < 1e-9);
        let at = Formula::AtLeast { count: 4, var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) };
        assert_eq!(progress(&at, &i), 0.5);
        assert!((progress(&Formula::Not(Box::new(every)), &i) - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(progress(&Formula::And(vec![]), &i), 1.0);
    }

    #[test]
    fn progress_is_one_exactly_when_a_formula_without_negation_holds() {
        let i = idx();
        let forms = vec![
            l("red", &["a"]),
            Formula::And(vec![l("red", &["a"]), l("red", &["b"])]),
            Formula::And(vec![l("red", &["a"]), l("red", &["c"])]),
            Formula::Or(vec![l("red", &["c"]), l("red", &["b"])]),
            Formula::Every { var: "y".into(), over: over("red"), body: Box::new(l("thing", &["?y"])) },
            Formula::Every { var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) },
            Formula::Some { var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) },
            Formula::AtLeast { count: 2, var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) },
            Formula::AtLeast { count: 3, var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) },
        ];
        for f in forms { assert_eq!(progress(&f, &i) == 1.0, holds(&f, &Binding::new(), &i).unwrap(), "{f:?}"); }
    }

    #[test]
    fn the_negation_progress_is_one_minus() {
        let i = idx();
        for f in [l("red", &["a"]), l("red", &["c"]), Formula::And(vec![l("red", &["a"]), l("red", &["c"])])] {
            assert!((progress(&Formula::Not(Box::new(f.clone())), &i) - (1.0 - progress(&f, &i))).abs() < 1e-12);
        }
    }

    #[test]
    fn falsifiers_and_substitution() {
        let f = Formula::And(vec![l("red", &["a"]), Formula::And(vec![l("thing", &["b"])]), Formula::Or(vec![l("red", &["c"]), l("red", &["b"])])]);
        assert_eq!(falsifiers(&f).len(), 2, "the rows of the and, none from an or of two branches");
        assert_eq!(falsifiers(&Formula::Or(vec![l("red", &["c"])])).len(), 1);
        assert!(falsifiers(&Formula::Not(Box::new(l("red", &["a"])))).is_empty());
        assert_eq!(subst(&l("red", &["?y"]), "y", "a"), l("red", &["a"]));
        let shadow = Formula::Every { var: "y".into(), over: over("thing"), body: Box::new(l("red", &["?y"])) };
        assert_eq!(subst(&shadow, "y", "a"), shadow, "a quantifier of the same name shadows");
        assert_eq!(lits_of(&f).len(), 4);
    }
}
