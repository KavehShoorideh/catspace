//! PLAN 79.112 (2), THE MINING: sub-proofs, made general, equal after that are one CANDIDATE (SYSTEM_SPEC 11 block "Abstractions mined from proofs"). Game-free: it reads tags (`@` place, `#` kind, `?` placeholder) and the layers' words, nothing of a game.
//! METHOD (the numbered steps are in docs/ANALYST_PLAN.md `## 79.112 BUILT`, (1); the marks below are theirs):
//!   EBG 1 (explain): the proof tree written out IS the explanation; its leaves are the layers' own words (the operationality criterion: what the layers can say).
//!   EBG 3 (generalize): `generalize` makes the tags variables, in the order they first appear, ONLY where a tag is repeated (the proof needs the two places to be the same thing); a tag that appears once is `_` (the proof did not use it). Parts of the tree not on the proving lines (the steps that were not the proof, the positions not opened) are not in the shape.
//!   DREAMCODER 2 (shared structure after refactoring): shapes equal after the renaming are one candidate (`Candidate`), counted over records.
//! INTERFACE. `premise_key(tree, i) -> (String, Env)`: the position's premise (own moves left and the goal it is read against) with EVERY tag named in order of first appearance (the key a held-out node is matched by, body not needed) and the names. `shape_of(tree, i) -> Option<Shape>`: the proof below a proven position along its proving lines (None where it is not a proof the tree shows). `body_key(shape, env) -> String`: the body with the premise's names. `instances(tree) -> Vec<Instance>`. `candidates(instances) -> Vec<Candidate>`. Called by `rank` and the print.
use super::tree::{Kind, Status, Tree};
use std::collections::{BTreeSet, HashMap};

/// The names given to tags: tag -> variable; the next number of each of the three sorts of variable (place, kind, placeholder).
#[derive(Debug, Clone, Default)]
pub struct Env { map: HashMap<String, String>, next: [usize; 3] }

fn sort_of(tok: &str) -> Option<usize> { match tok.chars().next() { Some('@') => Some(0), Some('#') => Some(1), Some('?') => Some(2), _ => None } }
const LETTER: [char; 3] = ['p', 'k', 'f'];

impl Env {
    /// A new variable for a tag.
    fn bind(&mut self, tok: &str) -> String { let s = sort_of(tok).expect("a tag"); self.next[s] += 1; let v = format!("${}{}", LETTER[s], self.next[s]); self.map.insert(tok.to_string(), v.clone()); v }
    /// The name of a tag: the variable it has, or a new one where `needed`, or `_`.
    fn name(&mut self, tok: &str, needed: bool) -> String { if let Some(v) = self.map.get(tok) { return v.clone(); } if needed { self.bind(tok) } else { "_".into() } }
}

/// The pieces of a text: the delimiters (`(`, `)`, space) and the words between them.
fn pieces(s: &str) -> Vec<String> {
    let mut out = vec![]; let mut w = String::new();
    for c in s.chars() { if c == '(' || c == ')' || c == ' ' { if !w.is_empty() { out.push(std::mem::take(&mut w)); } out.push(c.to_string()); } else { w.push(c); } }
    if !w.is_empty() { out.push(w); }
    out
}

/// A position's premise: the own moves left and the goal it is read against, every tag named in order of first appearance.
pub fn premise_key(t: &Tree, i: usize) -> (String, Env) {
    let n = &t.nodes[i];
    let mut env = Env::default();
    let mut out = format!("left {} ", n.left);
    for p in pieces(&n.says) { if sort_of(&p).is_some() { let v = match env.map.get(&p) { Some(v) => v.clone(), None => env.bind(&p) }; out.push_str(&v); } else { out.push_str(&p); } }
    (out, env)
}

/// A proof's shape below a position: `head` says what the node is, `toks` the tags it names in order, `kids` what it stands on.
#[derive(Debug, Clone)]
pub struct Shape { pub head: String, pub toks: Vec<String>, pub kids: Vec<Shape> }

impl Shape {
    pub fn size(&self) -> usize { 1 + self.kids.iter().map(Shape::size).sum::<usize>() }
    fn counts(&self, into: &mut HashMap<String, usize>) { for t in &self.toks { *into.entry(t.clone()).or_default() += 1; } for k in &self.kids { k.counts(into); } }
}

fn tags(s: &str) -> Vec<String> { pieces(s).into_iter().filter(|p| sort_of(p).is_some()).collect() }

/// The shape of the proof below proven position `i`: the first step proven, and for a step every reply, each proven (a reply the rules end with our win, one a line standing answers, or a position with its own proof). None where a part of it is not a proof the tree shows.
pub fn shape_of(t: &Tree, i: usize) -> Option<Shape> {
    let n = &t.nodes[i];
    if n.kind != Kind::Position || n.status != Status::Proven { return None; }
    let s = n.children.iter().copied().find(|&c| t.nodes[c].kind == Kind::Step && t.nodes[c].status == Status::Proven)?;
    let sn = &t.nodes[s];
    let mut kids = vec![];
    for &r in &sn.children {
        let rn = &t.nodes[r];
        if rn.status != Status::Proven { return None; }
        match rn.kind {
            Kind::Reply => kids.push(Shape { head: format!("R {}", if rn.via == "line" { "line" } else { "rules" }), toks: tags(&rn.via), kids: vec![] }),
            Kind::Position => kids.push(Shape { head: "R".into(), toks: tags(&rn.via), kids: vec![shape_of(t, r)?] }),
            _ => return None,
        }
    }
    let flags = format!("{}{}{}", if sn.toward { " toward" } else { "" }, if sn.keep { " keep" } else { "" }, if sn.why.starts_with("the rules end it with our win") { " win" } else { "" });
    Some(Shape { head: "P".into(), toks: vec![], kids: vec![Shape { head: format!("S{flags}"), toks: tags(&sn.step), kids }] })
}

fn skeleton(s: &Shape) -> String { format!("{}({}){}", s.head, s.toks.iter().map(|_| "_").collect::<Vec<_>>().join(" "), if s.kids.is_empty() { String::new() } else { format!("{{{}}}", s.kids.iter().map(skeleton).collect::<Vec<_>>().join(";")) }) }

/// Renders a shape with the names of `env`: a tag already named keeps its variable; a tag new here is named if it is repeated in this node or below it (the proof needs it to be the same), else `_`. Siblings are put in the order of their skeletons and equal ones are written once (a set of replies).
fn render(s: &Shape, env: &Env) -> String {
    let mut env = env.clone();
    let mut below: HashMap<String, usize> = HashMap::new();
    s.counts(&mut below);
    let names: Vec<String> = s.toks.iter().map(|t| { let needed = below.get(t).copied().unwrap_or(0) >= 2; env.name(t, needed) }).collect();
    let mut kids: Vec<&Shape> = s.kids.iter().collect();
    kids.sort_by_key(|k| skeleton(k));
    let rendered: BTreeSet<String> = kids.iter().map(|k| render(k, &env)).collect();
    format!("{}({}){}", s.head, names.join(" "), if rendered.is_empty() { String::new() } else { format!("{{{}}}", rendered.into_iter().collect::<Vec<_>>().join("; ")) })
}

/// The body of a proof as text, named from the premise's names.
pub fn body_key(s: &Shape, env: &Env) -> String { render(s, env) }

/// One sub-proof met in a tree: the premise and the body (made general), where it was met, and what it cost to read.
#[derive(Debug, Clone)]
pub struct Instance { pub record: String, pub node: usize, pub premise: String, pub body: String, pub size: usize, pub below: usize }

/// The sub-proofs of a tree: every proven, opened position that is not the root of a picture (the choice of the picture is not a sub-proof) and has a proof shown.
pub fn instances(t: &Tree) -> Vec<Instance> {
    let mut out = vec![];
    for (i, n) in t.nodes.iter().enumerate() {
        if n.kind != Kind::Position || !n.opened || n.says.is_empty() || n.status != Status::Proven { continue; }
        if n.parent.is_some_and(|p| t.nodes[p].kind == Kind::Picture) { continue; }
        let Some(shape) = shape_of(t, i) else { continue };
        let (premise, env) = premise_key(t, i);
        out.push(Instance { record: t.record.clone(), node: i, premise, body: body_key(&shape, &env), size: shape.size(), below: t.below(i) });
    }
    out
}

/// Sub-proofs equal after the renaming: one candidate, with where it was met.
#[derive(Debug, Clone)]
pub struct Candidate { pub premise: String, pub body: String, pub size: usize, pub met: Vec<(String, usize)> }

impl Candidate {
    /// How many different records it was met in.
    pub fn records(&self) -> usize { self.met.iter().map(|m| m.0.as_str()).collect::<BTreeSet<_>>().len() }
}

pub fn candidates(all: &[Instance]) -> Vec<Candidate> {
    let mut by: HashMap<(String, String), Candidate> = HashMap::new();
    for x in all { by.entry((x.premise.clone(), x.body.clone())).or_insert_with(|| Candidate { premise: x.premise.clone(), body: x.body.clone(), size: x.size, met: vec![] }).met.push((x.record.clone(), x.node)); }
    let mut v: Vec<Candidate> = by.into_values().collect();
    v.sort_by(|a, b| (b.records(), b.met.len(), &a.premise, &a.body).cmp(&(a.records(), a.met.len(), &b.premise, &b.body)));
    v
}
