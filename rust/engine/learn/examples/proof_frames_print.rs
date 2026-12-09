//! PLAN 79.112 (4), THE PRINT OF THE CANDIDATE FRAMES MINED FROM PROOFS (SYSTEM_SPEC 11 block "Abstractions mined from proofs"; ledger row 113; the sleep side). A MEASURE: nothing in a decision reads it. Game-free: it names no object of a game; the trees it reads carry tags.
//!   cargo run --offline --release -p cs_learn --example proof_frames_print -- <trees file> [<trees file> ...] [--top n] [--handful n]
//!   Reads the files of `proof_tree_print`, splits the records by the hash of their names (7 in 10 mined, 3 in 10 held out: `proof_frames::held_out`), mines the candidates from the mined trees, ranks them on the held-out trees, and prints the counts as `OBS 79.112` lines and the top candidates (those met in at least two records of the mined set) in the layers' words with their outcomes and the nodes saved. STOP RULE of the plan: where fewer than a handful of candidates repeat, it says so and prints no ranking.
use cs_learn::proof_frames::mine::{candidates, instances};
use cs_learn::proof_frames::rank::{rank, Reading, OUTCOME_WORDS};
use cs_learn::proof_frames::tree::parse;
use cs_learn::proof_frames::held_out;
use std::collections::BTreeSet;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<usize>().ok());
    let (top, handful) = (opt("--top").unwrap_or(10), opt("--handful").unwrap_or(5));
    let files: Vec<&String> = { let mut skip = false; args.iter().filter(|a| { if skip { skip = false; return false; } if a.as_str() == "--top" || a.as_str() == "--handful" { skip = true; return false; } !a.starts_with("--") }).collect() };
    let mut trees = vec![];
    for f in &files { match parse(&std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}"))) { Ok(t) => trees.extend(t), Err(e) => { eprintln!("{f}: {e}"); return; } } }
    let (held, mined): (Vec<_>, Vec<_>) = trees.into_iter().partition(|t| held_out(&t.record));
    let recs = |v: &[cs_learn::proof_frames::tree::Tree]| v.iter().map(|t| t.record.as_str()).collect::<BTreeSet<_>>().len();
    let nodes = |v: &[cs_learn::proof_frames::tree::Tree]| v.iter().map(|t| t.nodes.len()).sum::<usize>();
    println!("OBS 79.112 (4) trees read: {} (records mined {}, records held out {}) | nodes in the mined trees {} | nodes in the held-out trees {}", mined.len() + held.len(), recs(&mined), recs(&held), nodes(&mined), nodes(&held));
    let inst: Vec<_> = mined.iter().flat_map(instances).collect();
    let cands = candidates(&inst);
    let repeat: Vec<_> = cands.iter().filter(|c| c.records() >= 2).cloned().collect();
    println!("OBS 79.112 (4) sub-proofs mined (proven opened positions with a proof shown, not picture roots): {} | candidates (equal after the renaming): {} | candidates met in at least two records: {} | sub-proofs held out: {}", inst.len(), cands.len(), repeat.len(), cs_learn::proof_frames::rank::held_proofs(&held));
    if repeat.len() < handful { println!("OBS 79.112 (4) STOP: fewer than {handful} candidates repeat across records ({}); that is the finding, no ranking is printed", repeat.len()); return; }
    let ranked = rank(&repeat, &held);
    let count = |r: Reading| ranked.iter().filter(|x| x.reading == r).count();
    println!("OBS 79.112 (4) of {} repeating candidates on the held-out records: no match {} | one proven outcome {} | a proven range {} | mixed {} | with nodes saved above nothing {}", ranked.len(), count(Reading::Unmatched), count(Reading::OneProof), count(Reading::ProvenRange), count(Reading::Mixed), ranked.iter().filter(|x| x.saved > 0).count());
    println!("OBS 79.112 (4) nodes saved on the held-out records by the repeating candidates, each alone, summed (a node counted again for each candidate that matches it; a guide): {}", ranked.iter().map(|x| x.saved.max(0)).sum::<i64>());
    println!("THE TOP {top} (by nodes saved on the held-out records; premise: own moves left and the goal said at the position, `$p` a place, `$k` a kind of unit, `$f` a placeholder of the goal; body: P a position, S a step of ours with where it was named toward and whether it ends the game by the rules, R a reply of the other side, `_` a place the proof did not use)");
    for (n, r) in ranked.iter().take(top).enumerate() {
        println!("{}. PREMISE {}", n + 1, r.cand.premise);
        println!("   BODY {}", r.cand.body);
        println!("   met in records: {}", r.cand.met.iter().map(|m| m.0.as_str()).collect::<BTreeSet<_>>().into_iter().take(4).collect::<Vec<_>>().join(", "));
        println!("   mined: {} sub-proofs in {} records, body {} nodes | held out: {} matches: {} | the same body {} | nodes read below the proven matches {} | NODES SAVED {} | reading: {}", r.cand.met.len(), r.cand.records(), r.cand.size, r.matches, OUTCOME_WORDS.iter().zip(r.outcomes.iter()).filter(|(_, n)| **n > 0).map(|(w, n)| format!("{n} {w}")).collect::<Vec<_>>().join(", "), r.same_body, r.below_proven, r.saved, r.reading.word());
    }
}
