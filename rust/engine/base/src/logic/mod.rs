//! LAYER 0, MODULE 1: LOGIC (plan 79.30; SYSTEM_SPEC 11 "Layer 0 holds six things" item 1). The statements layers 1 and up write and read: the fact (a relation and its arguments, as numbers from one table of names, `Sym`: plan 79.80), the argument (a placeholder or a constant), the literal, the one literal that is not
//! a row (`differ`), the well-formedness of a body, the index of facts, the matcher, and a FORMULA over literals. Moved here from cs_rep (fact.rs, lemma.rs, matcher.rs), which hands them on under their old paths; nothing above changes.
//!
//! INTERFACE (written before the bodies; callers: cs_rep re-exports the first block; cs_memory, cs_game, cs_tactics use them through cs_rep; the second block is new and has no caller yet outside the tests).
//!   PLAN 79.80 (ledger row 88): A NAME IS A NUMBER. `Sym` (sym.rs) is a name as a small number from ONE table of names of the process, filled as names are met; text only at the edges (parsing, `Display`/`Debug`, files, the Python edge). `Sym::of(&str)`, `Sym::text()`, order by text only (`Sym::cmp_text`, and `Ord` is that), `ToSym`.
//!   `Fact { relation: Sym, args: Vec<Sym> }`, `Fact::new(&str, &[&str]) -> Fact` (interns; the signature is as before), `Display` (as before: the text), `Ord` by text (as the strings were).
//!   `Arg::{Var(Sym), Const(Sym)}`, `Arg::parse(&str) -> Arg`, `Arg::text(&self) -> String`          a placeholder (a text that starts with `?`) or a constant.
//!   `Lit { neg: bool, relation: Sym, args: Vec<Arg> }`, `Lit::pos(&str, &[&str])` (text in), `Lit::differ`, `Lit::is_differ`, `Lit::vars(&self) -> BTreeSet<Sym>`   a literal.
//!   (the JSON form of a literal is NOT here: plan 79.31 part E moved it to cs_rep, which is where statements are written and read; cs_base depends on no crate at all.)
//!   `DIFFER: &str`                                                                                        the one literal that is not a row: "these two stand for different things".
//!   `validate_body(at: &str, body: &[Lit]) -> Result<(), String>`                                         a name, at least one positive row literal, every placeholder of a negated or differ literal bound by one.
//!   `Binding` (matcher.rs): placeholders to values, both `Sym`, in a small vector of pairs held in the value itself (no allocation for a pattern of up to `Binding::INLINE` placeholders); `get`, `insert`, `remove`, `contains_key`, `keys`/`iter` in the order of the text, `pairs` (no promised order, for the matcher), `Index<&str>`.
//!   `FactIndex::{new(&[Fact]), rows(impl ToSym) -> &[Vec<Sym>], contains(impl ToSym, &[Sym]) -> bool, relations() -> Vec<&str>}`.
//!   `bindings(body, &init, &idx, limit, &mut steps) -> (Vec<Binding>, bool)`, `bindings_fused(.., fuse) -> (Vec<Binding>, bool)`   all bindings of a body of literals; the bool says the limit or the fuse cut the search.
//!   NEW, THE FORMULA (formula.rs):
//!   `Domain::{Set(Set<Sym>), Relation(Sym)}`             the finite set a quantifier ranges over: a given set of constants, or the first arguments of the rows of a relation of one argument in the index.
//!   `Formula::{Lit, And, Or, Not, Some, Every, AtLeast}`        and, or, not, some (a placeholder over a finite set), every (likewise), at least so many (`AtLeast { count, var, over, body }`).
//!   `Formula::free_vars(&self) -> BTreeSet<Sym>`            the placeholders the formula leaves free.
//!   `Formula::needs(&self) -> BTreeSet<Sym>`                the placeholders the caller's initial binding must hold: what the formula's filters (`Not`, `Every`, `AtLeast`, a negated literal, a `differ`) read that nothing in the formula binds.
//!   `Formula::validate(&self)` / `Formula::validate_with(&self, bound)` -> `Result<(), FormulaError>`   the well-formedness: every branch of an `Or` binds the same placeholders besides those already bound outside it. A filter that reads a placeholder nothing binds is
//!                                                              `FormulaError::Unbound` when the formula is read.
//!   `answers(&Formula, &Binding, &FactIndex, limit, &mut steps) -> Result<(Vec<Binding>, bool), FormulaError>`   every binding of the free placeholders that makes the formula true over the index, extending the initial binding, as a SET (a binding once; the matcher gives
//!                                                              one for each row that matches). On a body of literals alone it gives the bindings the matcher gives, as a set (the literals of an `And` are handed to the matcher, the one part that binds a body to facts).
//!   `holds(&Formula, &Binding, &FactIndex) -> Result<bool, FormulaError>`   whether at least one answer exists.
//!   PLAN 79.72 PART A (progress.rs): `progress(&Formula, &FactIndex) -> f64` read from the form, `falsifiers(&Formula) -> Vec<Lit>` the rows whose failing fails it, `subst(&Formula, var, val) -> Formula`, `lits_of(&Formula) -> Vec<Lit>`; caller cs_tactics.
//!   LAWS: lean/ideas/Ideas/Layer0/Logic.lean (the quantifier laws used, De Morgan over a finite set, "at least so many" is monotone in the count).
use std::cmp::Ordering;
use std::collections::BTreeSet;

pub mod formula;
pub mod matcher;
pub mod progress;
pub mod sym;

pub use formula::{answers, holds, Domain, Formula, FormulaError};
pub use progress::{falsifiers, lits_of, progress, subst};
pub use matcher::{bindings, bindings_fused, Binding, FactIndex};
pub use sym::{IdMap, IdSet, Sym, ToSym};
pub use sym::DIFFER;

/// A ground fact: a relation name and its arguments, as numbers (the store's language; the layers know no game). Printed as text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Fact { pub relation: Sym, pub args: Vec<Sym> }

impl Fact {
    pub fn new(relation: &str, args: &[&str]) -> Fact { Fact { relation: Sym::of(relation), args: args.iter().map(|a| Sym::of(a)).collect() } }
    /// A fact from texts the caller holds as `String`s (or any text type): the edge where a row of text becomes a fact.
    pub fn of_texts<S: AsRef<str>>(relation: &str, args: impl IntoIterator<Item = S>) -> Fact { Fact { relation: Sym::of(relation), args: args.into_iter().map(|a| Sym::of(a.as_ref())).collect() } }
}

/// The order of facts is by text (relation, then the arguments one by one), as it was when they were strings.
impl Ord for Fact {
    fn cmp(&self, o: &Fact) -> Ordering {
        self.relation.cmp_text(o.relation).then_with(|| {
            for (a, b) in self.args.iter().zip(&o.args) { let c = a.cmp_text(*b); if c != Ordering::Equal { return c; } }
            self.args.len().cmp(&o.args.len())
        })
    }
}
impl PartialOrd for Fact { fn partial_cmp(&self, o: &Fact) -> Option<Ordering> { Some(self.cmp(o)) } }

impl std::fmt::Display for Fact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.args.is_empty() { write!(f, "{}", self.relation) } else {
            write!(f, "({}", self.relation)?;
            for a in &self.args { write!(f, " {a}")?; }
            f.write_str(")")
        }
    }
}

/// An argument of a literal: a placeholder or a constant (a placeholder's name is held without the `?`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arg { Var(Sym), Const(Sym) }

impl Arg {
    /// An argument starting with `?` is a placeholder, any other text a constant.
    pub fn parse(s: &str) -> Arg { match s.strip_prefix('?') { Some(v) => Arg::Var(Sym::of(v)), None => Arg::Const(Sym::of(s)) } }
    pub fn text(&self) -> String { match self { Arg::Var(v) => format!("?{v}"), Arg::Const(c) => c.text().to_string() } }
}

/// The order of arguments is by text, placeholders before constants, as it was when they were strings.
impl Ord for Arg {
    fn cmp(&self, o: &Arg) -> Ordering {
        match (self, o) { (Arg::Var(a), Arg::Var(b)) | (Arg::Const(a), Arg::Const(b)) => a.cmp_text(*b), (Arg::Var(_), Arg::Const(_)) => Ordering::Less, (Arg::Const(_), Arg::Var(_)) => Ordering::Greater }
    }
}
impl PartialOrd for Arg { fn partial_cmp(&self, o: &Arg) -> Option<Ordering> { Some(self.cmp(o)) } }

/// PLAN 79.28 PART C (ledger row 14), moved to layer 0 by plan 79.30. THE ONE LITERAL OF THE LANGUAGE THAT IS NOT A ROW: `differ(a, b)`, two arguments (placeholders or constants), says that the two stand for
/// DIFFERENT things. It is written and read back as every literal is ({"relation": "differ", "args": ["?x", "?y"], "neg": false}), so a statement stored before it existed reads unchanged (no stored statement used the word as a relation). It is not matched over rows: the matcher
/// tests it once both arguments are bound (a placeholder it names must be bound by a positive literal that is a row, as for a negated literal). Negated, `differ(a, b)` says they are the SAME. No fact of any game has this relation.

/// A literal: a relation over arguments, positive or negated.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Lit { pub neg: bool, pub relation: Sym, pub args: Vec<Arg> }

impl Lit {
    /// The literal that says two placeholders (or a placeholder and a constant) stand for different things.
    pub fn differ(a: &str, b: &str) -> Lit { Lit::pos(DIFFER, &[a, b]) }
    /// Whether this is the language's one literal that is not a row.
    pub fn is_differ(&self) -> bool { self.relation.is_differ() }
    pub fn pos(relation: &str, args: &[&str]) -> Lit { Lit { neg: false, relation: Sym::of(relation), args: args.iter().map(|a| Arg::parse(a)).collect() } }
    /// The negated literal over the same relation and arguments (a literal negated twice is the literal).
    pub fn negated(&self) -> Lit { Lit { neg: !self.neg, relation: self.relation, args: self.args.clone() } }
    pub fn vars(&self) -> BTreeSet<Sym> { self.args.iter().filter_map(|a| if let Arg::Var(v) = a { Some(*v) } else { None }).collect() }
}

/// The well-formedness of a body (a lemma's or a claim's): a name, at least one positive literal, negated literals safe (every variable bound by a positive one).
pub fn validate_body(at: &str, body: &[Lit]) -> Result<(), String> {
    if at.is_empty() { return Err("a lemma needs a name".into()); }
    if !body.iter().any(|l| !l.neg && !l.is_differ()) { return Err(format!("{at}: the body needs a positive literal")); }
    let bound: BTreeSet<Sym> = body.iter().filter(|l| !l.neg && !l.is_differ()).flat_map(|l| l.vars()).collect();
    for l in body.iter().filter(|l| l.neg || l.is_differ()) {
        if l.is_differ() && l.args.len() != 2 { return Err(format!("{at}: differ takes two arguments")); }
        if let Some(v) = l.vars().into_iter().find(|v| !bound.contains(v)) { return Err(format!("{at}: the {} literal {} uses ?{v}, which no positive literal binds", if l.neg { "negated" } else { "differ" }, l.relation)); }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_argument_is_a_placeholder_when_it_starts_with_a_question_mark() {
        assert_eq!(Arg::parse("?x"), Arg::Var("x".into()));
        assert_eq!(Arg::parse("x"), Arg::Const("x".into()));
        assert_eq!(Arg::parse("?x").text(), "?x");
        assert_eq!(Fact::new("r", &["a", "b"]).to_string(), "(r a b)");
        assert_eq!(Fact::new("p", &[]).to_string(), "p");
    }

    #[test]
    fn a_body_needs_a_positive_row_and_safe_negations() {
        let pos = Lit::pos("r", &["?x", "?y"]);
        assert!(validate_body("b", &[pos.clone()]).is_ok());
        assert!(validate_body("", &[pos.clone()]).is_err());
        assert!(validate_body("b", &[]).is_err());
        assert!(validate_body("b", &[Lit::differ("?x", "?y")]).unwrap_err().contains("positive"));
        assert!(validate_body("b", &[pos.clone(), Lit::differ("?x", "?y")]).is_ok());
        assert!(validate_body("b", &[pos.clone(), Lit::differ("?x", "?z")]).unwrap_err().contains("binds"));
        assert!(validate_body("b", &[pos.clone(), pos.negated().negated()]).is_ok());
        let mut loose = Lit::pos("s", &["?z"]);
        loose.neg = true;
        assert!(validate_body("b", &[pos.clone(), loose]).unwrap_err().contains("negated"));
        let mut bad = Lit::differ("?x", "?y");
        bad.args.push(Arg::Const("w".into()));
        assert!(validate_body("b", &[pos, bad]).unwrap_err().contains("two arguments"));
    }

    #[test]
    fn the_differ_literal_is_the_one_that_is_not_a_row() {
        assert!(Lit::differ("?x", "y").is_differ());
        assert!(!Lit::pos("r", &["?x"]).is_differ());
        assert_eq!(Lit::differ("?x", "?y").vars().len(), 2);
        assert_eq!(DIFFER, "differ");
    }
}
