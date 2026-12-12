//! PLAN 79.112: CANDIDATE FRAMES MINED FROM PROOFS (SYSTEM_SPEC 11 block "Abstractions mined from proofs: sub-proofs that repeat are candidate frames, kept by how much reading they save"; ledger row 113; the SLEEP side; piece: the learning layer). A first test, not a piece of a decision: NO decision reads it and no decision-path crate depends on this crate. LEMMAS only (a candidate becomes a lemma only when proven as a schema; there is no trigger here). It invents no fact: its vocabulary is the layers' words in the trees. Game-free: tags only.
//! LITERATURE (read before the body; the numbered steps are in docs/ANALYST_PLAN.md `## 79.112 BUILT`, (1)): explanation-based generalization (Mitchell, Keller and Kedar-Cabelli 1986; DeJong and Mooney 1986), library learning by compression (DreamCoder, Ellis and others 2021), the utility problem (Minton 1988).
//! PIECES, each with its interface in its own head: `tree` (the reading of the files the decision crate's example `proof_tree_print` writes: PLAN 79.112 (1)), `mine` (sub-proofs, made general, equal after that are one candidate: (2)), `rank` (the held-out outcomes and the reading saved: (3)). The split of the records is `held_out` here: a hash of the record's name, 7 in 10 mined and 3 in 10 held out.
pub mod mine;
pub mod rank;
pub mod tree;

/// Whether a record is held out: the FNV-1a hash of its name, modulo 10, is 7 or more (a stable split that no run of the program can change).
pub fn held_out(record: &str) -> bool {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in record.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h % 10 >= 7
}

#[cfg(test)]
mod tests {
    use super::mine::{candidates, instances};
    use super::rank::{rank, Reading};
    use super::tree::parse;

    /// One made tree: a picture root (not a sub-proof), a step of ours, and a position (own moves left 1) whose goal names the place `x` twice and `y`, `k` once each, with one step that ends the game by the rules and names `x` and `z`. `status` is what the search found of that position.
    fn tree(rec: &str, x: &str, y: &str, z: &str, status: &str) -> String {
        format!("TREE\t{rec}\t2\t2\tproven\t3\t10\nC\t1\tpic\topen\nP\t2\t1\t\t2\tundecided\topened\t(every q (r ?q))\t(1, 1)\tpic\nS\t3\t2\tproven\tx\t{x} {y}\t1\t0\nP\t4\t3\t{z} {x}\t1\t{status}\topened\t(and (bear ?k0 {x}) (unit {y} {x}))\t(0, 1)\tpic\nS\t5\t4\tproven\tthe rules end it with our win\t{x} {z}\t0\t0\n")
    }
    fn file(parts: &[String]) -> String { format!("PROOFTREES\t1\n{}", parts.concat()) }

    #[test]
    fn a_proof_is_made_general_where_a_tag_is_repeated_and_equal_proofs_are_one_candidate() {
        let trees = parse(&file(&[tree("a", "@a1", "@b2", "@c3", "proven"), tree("b", "@d4", "@e5", "@f6", "proven")])).unwrap();
        let all: Vec<_> = trees.iter().flat_map(instances).collect();
        assert_eq!(all.len(), 2, "each tree holds one proven position that is not a picture's root");
        // worked by hand: the tags of the goal in order are ?k0 -> $f1, x -> $p1, y -> $p2, x -> $p1
        assert_eq!(all[0].premise, "left 1 (and (bear $f1 $p1) (unit $p2 $p1))");
        // the step names x (the premise's $p1) and z (named nowhere else: anonymous)
        assert_eq!(all[0].body, "P(){S win($p1 _)}");
        assert_eq!(all[0].body, all[1].body);
        let c = candidates(&all);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].records(), 2);
        assert_eq!(c[0].size, 2);
    }

    #[test]
    fn the_rank_counts_the_matches_of_held_out_trees_with_their_outcomes() {
        let mined = parse(&file(&[tree("a", "@a1", "@b2", "@c3", "proven"), tree("b", "@d4", "@e5", "@f6", "proven")])).unwrap();
        let cands = candidates(&mined.iter().flat_map(instances).collect::<Vec<_>>());
        // one held-out record, the same premise proven by the same shape: one match, one node read below it (its step), less one for the match
        let held = parse(&file(&[tree("c", "@g7", "@h8", "@a2", "proven")])).unwrap();
        let r = rank(&cands, &held);
        assert_eq!((r[0].matches, r[0].outcomes[0], r[0].same_body, r[0].below_proven, r[0].saved), (1, 1, 1, 1, 0));
        assert_eq!(r[0].reading, Reading::OneProof);
        // a second held-out record with the same premise left undecided: two matches, one proven, the saving 1 - 2
        let held2 = parse(&file(&[tree("c", "@g7", "@h8", "@a2", "proven"), tree("d", "@a1", "@a3", "@a5", "undecided")])).unwrap();
        let r2 = rank(&cands, &held2);
        assert_eq!((r2[0].matches, r2[0].outcomes[0], r2[0].outcomes[4], r2[0].saved), (2, 1, 1, -1));
        assert_eq!(r2[0].reading, Reading::Mixed);
    }

    /// PLAN 79.123: format version 2 adds the read set of a proven position (`R node whole places`, after the node's line); version 1 is still read, with no read set.
    #[test]
    fn version_two_reads_the_read_set_of_a_proven_position() {
        let t = tree("a", "@a1", "@b2", "@c3", "proven");
        let v2 = format!("PROOFTREES\t2\n{t}R\t4\t0\t@a1 @c3 @h8\n");
        let trees = parse(&v2).unwrap();
        let n = trees[0].nodes.iter().find(|n| n.id == 4).unwrap();
        assert_eq!(n.read, Some((false, vec!["@a1".to_string(), "@c3".to_string(), "@h8".to_string()])));
        assert!(parse(&file(&[t])).unwrap()[0].nodes.iter().all(|n| n.read.is_none()));
        assert!(parse("PROOFTREES\t3\n").is_err());
    }

    #[test]
    fn the_split_is_stable() {
        let a = super::held_out("8jpRQ");
        assert_eq!(a, super::held_out("8jpRQ"));
        let n = (0..1000).filter(|i| super::held_out(&format!("rec{i}"))).count();
        assert!(n > 200 && n < 400, "about 3 in 10 are held out, got {n}");
    }
}
