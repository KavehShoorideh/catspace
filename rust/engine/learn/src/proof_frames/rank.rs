//! PLAN 79.112 (3), THE RANK ON RECORDS HELD OUT (SYSTEM_SPEC 11 block "Abstractions mined from proofs"). Game-free.
//! METHOD (numbered steps in docs/ANALYST_PLAN.md `## 79.112 BUILT`, (1)):
//!   MINTON 1 (the three estimates): for each candidate the frequency of application (the matches), the savings of an application (the nodes the search read below a proven match) and the cost of matching (one node each match tried). MINTON 2: the utility is savings times frequency less the cost of matching; here `saved = sum over proven matches of the nodes read below them - matches`, the unit is nodes of the search. MINTON 3: a candidate whose utility is not above nothing is not kept (it is printed; it is not dropped from the print).
//!   DREAMCODER 3 (the objective is measured on what the candidate is asked to compress): here on records the mining never saw (a split by the hash of the record's name), not on the programs it came from.
//! A MATCH: a held-out position, opened and with a goal said, whose premise key (`mine::premise_key`) equals the candidate's premise: the premise alone, never the body. Its OUTCOME is what the search found of it: proven, disproven by the rules, disproven by the count, disproven on the path, or undecided.
//! THE READING of a candidate: `OneProof` every match is proven and has the candidate's body; `ProvenRange` every match is proven, with bodies that are not all the candidate's; `Mixed` otherwise; `Unmatched` no match.
//! INTERFACE. `rank(cands, held_trees) -> Vec<Ranked>` sorted by `saved`, greatest first.
use super::mine::{body_key, instances, premise_key, shape_of, Candidate};
use super::tree::{Kind, Status, Tree};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reading { OneProof, ProvenRange, Mixed, Unmatched }
impl Reading { pub fn word(&self) -> &'static str { match self { Reading::OneProof => "one proven outcome", Reading::ProvenRange => "a proven range", Reading::Mixed => "mixed", Reading::Unmatched => "no match" } } }

#[derive(Debug, Clone)]
pub struct Ranked {
    pub cand: Candidate, pub matches: usize, /** outcomes of the matches: proven, disproven by the rules, by the count, on the path, undecided */ pub outcomes: [usize; 5],
    /** proven matches whose body is the candidate's */ pub same_body: usize, /** nodes read below the proven matches */ pub below_proven: usize, /** below_proven less one node for each match */ pub saved: i64, pub reading: Reading,
}

fn slot(s: Status) -> usize { match s { Status::Proven => 0, Status::DisprovenRules => 1, Status::DisprovenCount => 2, Status::DisprovenPath => 3, Status::Undecided => 4 } }
pub const OUTCOME_WORDS: [&str; 5] = ["proven", "disproven by the rules", "disproven by the count", "disproven on the path", "undecided"];

/// The matches of every candidate among the held-out trees, and what they say (see the head).
pub fn rank(cands: &[Candidate], held: &[Tree]) -> Vec<Ranked> {
    let mut by_premise: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, c) in cands.iter().enumerate() { by_premise.entry(c.premise.as_str()).or_default().push(i); }
    let mut out: Vec<Ranked> = cands.iter().map(|c| Ranked { cand: c.clone(), matches: 0, outcomes: [0; 5], same_body: 0, below_proven: 0, saved: 0, reading: Reading::Unmatched }).collect();
    for t in held {
        for (i, n) in t.nodes.iter().enumerate() {
            if n.kind != Kind::Position || !n.opened || n.says.is_empty() { continue; }
            if n.parent.is_some_and(|p| t.nodes[p].kind == Kind::Picture) { continue; }
            let (key, env) = premise_key(t, i);
            let Some(hits) = by_premise.get(key.as_str()) else { continue };
            let body = if n.status == Status::Proven { shape_of(t, i).map(|s| body_key(&s, &env)) } else { None };
            let below = t.below(i);
            for &h in hits {
                let r = &mut out[h];
                r.matches += 1;
                r.outcomes[slot(n.status)] += 1;
                if n.status == Status::Proven { r.below_proven += below; if body.as_deref() == Some(r.cand.body.as_str()) { r.same_body += 1; } }
            }
        }
    }
    for r in out.iter_mut() {
        r.saved = r.below_proven as i64 - r.matches as i64;
        r.reading = if r.matches == 0 { Reading::Unmatched } else if r.outcomes[0] == r.matches { if r.same_body == r.matches { Reading::OneProof } else { Reading::ProvenRange } } else { Reading::Mixed };
    }
    out.sort_by(|a, b| (b.saved, b.matches, &a.cand.premise, &a.cand.body).cmp(&(a.saved, a.matches, &b.cand.premise, &b.cand.body)));
    out
}

/// Every sub-proof of the held-out trees (used by the print to say how many proofs there were to match).
pub fn held_proofs(held: &[Tree]) -> usize { held.iter().map(|t| instances(t).len()).sum() }
