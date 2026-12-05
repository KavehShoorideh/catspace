//! PLAN 79.88: `Change::between_sorted` names the same facts in the same order as `Change::between` for two sorted lists of distinct facts (SYSTEM_SPEC 11; ledger rows 88, 79).
use cs_rep::fact::Fact;
use cs_rep::statement::Change;
use std::collections::BTreeSet;

fn sorted(texts: &[(&str, &[&str])]) -> Vec<Fact> {
    let set: BTreeSet<Fact> = texts.iter().map(|(r, a)| Fact::new(r, a)).collect();
    set.into_iter().collect()
}

#[test]
fn the_two_ways_to_read_a_change_agree() {
    let before = sorted(&[("on", &["a", "b"]), ("on", &["b", "c"]), ("bear", &["a", "c"]), ("free", &["z"]), ("on", &["c", "d"])]);
    let after = sorted(&[("on", &["a", "b"]), ("on", &["b", "d"]), ("bear", &["a", "c"]), ("free", &["y"]), ("free", &["z"]), ("zed", &["q"])]);
    assert_eq!(Change::between(&before, &after), Change::between_sorted(&before, &after));
    assert_eq!(Change::between(&before, &before), Change::between_sorted(&before, &before));
    assert_eq!(Change::between(&[], &after), Change::between_sorted(&[], &after));
    assert_eq!(Change::between(&before, &[]), Change::between_sorted(&before, &[]));
    assert!(!Change::between_sorted(&before, &after).is_empty());
}
