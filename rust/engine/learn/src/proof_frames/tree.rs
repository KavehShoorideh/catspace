//! PLAN 79.112 (2), THE READING OF THE TREES WRITTEN OUT (the plain line format of `decision/examples/proof_tree_print.rs`, version 1; version 2 of plan 79.123 adds the read set of a proven position, `Node::read`, which the mining does not read yet). Game-free: a token that starts with `@` is a place, `#` a kind of unit, `?` a placeholder of a formula; every other word is the layers' own word. No JSON: the crate has no reader and gets none.
//! INTERFACE. `parse(text) -> Result<Vec<Tree>, String>`: the trees of a file; `Tree::children(i)`, `Tree::below(i)`. Called by `mine` and `rank`; nothing else.
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind { Picture, Position, Step, Reply }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status { Proven, DisprovenRules, DisprovenCount, DisprovenPath, Undecided }

impl Status {
    pub fn word(&self) -> &'static str { match self { Status::Proven => "proven", Status::DisprovenRules => "disproven by the rules", Status::DisprovenCount => "disproven by the count", Status::DisprovenPath => "disproven on the path", Status::Undecided => "undecided" } }
    fn of(s: &str) -> Result<Status, String> { Ok(match s { "proven" => Status::Proven, "disproven_rules" => Status::DisprovenRules, "disproven_count" => Status::DisprovenCount, "disproven_path" => Status::DisprovenPath, "undecided" => Status::Undecided, other => return Err(format!("a status `{other}` is not known")) }) }
}

/// One node of a tree as written. Fields a kind does not have are empty.
#[derive(Debug, Clone)]
pub struct Node {
    pub kind: Kind, pub status: Status, /** the node's number in the file (local to the tree) */ pub id: usize, /** the index of the parent in `Tree::nodes` (None at a picture) */ pub parent: Option<usize>,
    /** a position: the reply that led to it; a reply: its name */ pub via: String, /** a position: the own moves left */ pub left: u32, pub why: String,
    /** a position: the goal it is read against */ pub says: String, /** a step: `@from @to` */ pub step: String, pub toward: bool, pub keep: bool,
    /** a position: the search opened it (its steps are listed) */ pub opened: bool, pub children: Vec<usize>,
    /** PLAN 79.123 (format version 2, an `R` line): a proven position's read set as its places (`@place`), and whether it is whole (says nothing); None where the file has none for the node */ pub read: Option<(bool, Vec<String>)>,
}

#[derive(Debug, Clone)]
pub struct Tree { pub record: String, pub asked_to: u32, pub own_moves: u32, pub verdict: String, pub nodes: Vec<Node> }

impl Tree {
    /// The nodes the search READ below node `i` (not counting `i`): the positions it opened, the steps it listed and the replies the rules ended. A position that was made and never opened is not a node read.
    pub fn below(&self, i: usize) -> usize {
        let mut n = 0;
        for &c in &self.nodes[i].children { let k = &self.nodes[c]; if k.kind == Kind::Position && !k.opened { continue; } n += 1 + self.below(c); }
        n
    }
}

fn field<'a>(f: &[&'a str], i: usize, line: usize) -> Result<&'a str, String> { f.get(i).copied().ok_or_else(|| format!("line {line}: a field {i} is missing")) }
fn num(s: &str, line: usize) -> Result<usize, String> { s.parse().map_err(|_| format!("line {line}: `{s}` is not a number")) }

/// The trees of a file in the format of `proof_tree_print` (the first line is `PROOFTREES 1`, or `PROOFTREES 2`: version 2 adds the line kind `R node whole places`, the read set of a proven position, plan 79.123).
pub fn parse(text: &str) -> Result<Vec<Tree>, String> {
    let mut lines = text.lines().enumerate();
    match lines.next() { Some((_, l)) if matches!(l.split('\t').collect::<Vec<_>>()[..], ["PROOFTREES", "1"] | ["PROOFTREES", "2"]) => {} _ => return Err("the file does not start with `PROOFTREES 1` or `PROOFTREES 2`".into()) }
    let mut out: Vec<Tree> = vec![];
    let mut at: HashMap<usize, usize> = HashMap::new();
    for (ln, l) in lines {
        let ln = ln + 1;
        if l.is_empty() { continue; }
        let f: Vec<&str> = l.split('\t').collect();
        if f[0] == "TREE" {
            out.push(Tree { record: field(&f, 1, ln)?.to_string(), asked_to: num(field(&f, 2, ln)?, ln)? as u32, own_moves: num(field(&f, 3, ln)?, ln)? as u32, verdict: field(&f, 4, ln)?.to_string(), nodes: vec![] });
            at.clear();
            continue;
        }
        let t = out.last_mut().ok_or_else(|| format!("line {ln}: a node before any TREE"))?;
        let id = num(field(&f, 1, ln)?, ln)?;
        // PLAN 79.123: the read set of a position read before it (format version 2)
        if f[0] == "R" {
            let i = *at.get(&id).ok_or_else(|| format!("line {ln}: the node {id} of a read set is not read yet"))?;
            let places: Vec<String> = f.get(3).map(|x| x.split(' ').filter(|w| !w.is_empty()).map(|w| w.to_string()).collect()).unwrap_or_default();
            t.nodes[i].read = Some((field(&f, 2, ln)? == "1", places));
            continue;
        }
        let idx = t.nodes.len();
        let mut n = Node { kind: Kind::Picture, status: Status::Undecided, id, parent: None, via: String::new(), left: 0, why: String::new(), says: String::new(), step: String::new(), toward: false, keep: false, opened: false, children: vec![], read: None };
        match f[0] {
            "C" => { n.why = field(&f, 3, ln)?.to_string(); n.step = field(&f, 2, ln)?.to_string(); }
            "P" => {
                n.kind = Kind::Position; n.via = field(&f, 3, ln)?.to_string(); n.left = num(field(&f, 4, ln)?, ln)? as u32; n.status = Status::of(field(&f, 5, ln)?)?;
                n.why = field(&f, 6, ln)?.to_string(); n.opened = n.why.starts_with("opened"); n.says = field(&f, 7, ln)?.to_string();
            }
            "S" => { n.kind = Kind::Step; n.status = Status::of(field(&f, 3, ln)?)?; n.why = field(&f, 4, ln)?.to_string(); n.step = field(&f, 5, ln)?.to_string(); n.toward = field(&f, 6, ln)? == "1"; n.keep = field(&f, 7, ln)? == "1"; }
            "E" => { n.kind = Kind::Reply; n.status = Status::of(field(&f, 3, ln)?)?; n.via = field(&f, 4, ln)?.to_string(); }
            other => return Err(format!("line {ln}: a line of kind `{other}` is not known")),
        }
        if f[0] != "C" {
            let p = num(field(&f, 2, ln)?, ln)?;
            let pi = *at.get(&p).ok_or_else(|| format!("line {ln}: the parent {p} is not read yet"))?;
            n.parent = Some(pi);
            t.nodes[pi].children.push(idx);
        }
        at.insert(id, idx);
        t.nodes.push(n);
    }
    Ok(out)
}
