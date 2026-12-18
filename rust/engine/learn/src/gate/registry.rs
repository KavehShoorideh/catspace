//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS and THE FRAMEWORK REVISED AFTER THE SURVEY; ledger row 118; piece:
//! the sleep). THE REGISTRY: the profiles (named assemblies of checks, as data) and the text of `docs/GATES.md`, made from the cards the checks carry in code. It is
//! the pattern of the kinds of a decision (`cs_tactics::assembly`: `all_cards`, `cards_table`, `cards_doc`, and `docs/KINDS.md`) applied to the checks; nothing in
//! it is new. It asks no check and reads no ledger.
//!
//! INTERFACE (written before the body).
//!   `ProfileCard`                                   a named assembly as data: the checks it asks, by the names on their cards, in the order asked (cheapest first);
//!                                                   each check it leaves out, with the reason; whether it is the full profile; why it exists.
//!   `PROFILES: &[ProfileCard]`                      the profiles there are. Now one, `core`, the first build of the spec (THE BUILD).
//!   `profile_hash(profile, cards) -> String`        sha256 of the profile's name and, in order, each check's name and `CheckCard::hash()` (the text `missing` where
//!                                                   no card has that name). Mending, adding or reordering a check it asks changes it; nothing else does.
//!   `profile_hash_of(name, asked, cards) -> String` the same hash from a name and a list of names that need not be `'static` (for a caller that holds a
//!                                                   typed `Profile<P>`, whose checks give their cards: `profile_hash` is this on a `ProfileCard`).
//!   `validate(cards, profiles) -> Result<(), Vec<String>>`   every fault of the registry, not only the first; each fault begins with its fixed name (the list is
//!                                                   at the function).
//!   `state_word(CheckState)`, `cost_word(Cost)`     the words of the doc.
//!   `gates_table(cards)`, `profiles_table(cards, profiles)`, `gates_doc(cards, profiles)`   `docs/GATES.md`: its two tables, and the whole with its head.
//! WHO CALLS. `examples/gates_print.rs` prints `gates_doc(&checks::cards(), PROFILES)`, and `scripts/check_analysis_one_design.py` fails when `docs/GATES.md`
//! differs from that print. The typed `Profile<P>` is made from a `ProfileCard` at the assembly of PLAN 80 (not here: the checks are not built yet), after
//! `validate`; the hash of the profile goes into each verdict row.
use crate::gate::{CheckCard, CheckState, Cost};

// ------------------------------------------------------------------------------------------------------------------------------ the profiles

/// A NAMED ASSEMBLY OF CHECKS, AS DATA (SYSTEM_SPEC 9, THE FRAMEWORK OF THE CHECKS: "A PROFILE is a named assembly of checks in a file: which checks, in what order
/// (cheapest first) ... A check left out of a profile is left out THERE, with the reason written beside it; there is no flag that turns a check off for one run").
#[derive(Clone, Copy, Debug)]
pub struct ProfileCard {
    pub name: &'static str,
    /// whether a keep under it gives the standing that play may read; exactly one profile is full
    pub full: bool,
    /// the checks asked, by the names on their cards, in the order asked
    pub checks: &'static [&'static str],
    /// each check this profile does not ask, by name, with the reason
    pub left_out: &'static [(&'static str, &'static str)],
    /// why the profile exists, in one line
    pub why: &'static str,
}

/// The reason a check named by the spec is left out while it does not exist.
const NOT_BUILT: &str = "not built";

/// THE PROFILES THERE ARE. `core` is THE BUILD of the spec: the four gating checks of the first build, asked cheapest first; the advisory checks the spec lists
/// after the core are left out here, each with its reason, until they are built.
pub const PROFILES: &[ProfileCard] = &[ProfileCard {
    name: "core",
    full: true,
    checks: &["runs", "two_instances", "not_a_repeat", "gain"],
    left_out: &[("gain_by_sign", "a kind of `gain`, which this profile asks: two askings of one stream would each need their own place; and its null is how often a unit is helped, not how much"), ("hard_claim", NOT_BUILT), ("cost_at_equal_seconds", NOT_BUILT), ("survives_another_split", NOT_BUILT), ("name_reading", NOT_BUILT)],
    why: "the first build (SYSTEM_SPEC 9, THE BUILD): the four gating checks of the core, cheapest first; the full one",
}, ProfileCard {
    name: "core_by_sign",
    full: false,
    checks: &["runs", "two_instances", "not_a_repeat", "gain_by_sign"],
    left_out: &[("gain", "its kind `gain_by_sign` is asked in its place: on a measure that grades by degrees the mean difference of a unit is too small beside the range of the bet for `gain` to decide (plan 88 stage S19, one run)"), ("hard_claim", NOT_BUILT), ("cost_at_equal_seconds", NOT_BUILT), ("survives_another_split", NOT_BUILT), ("name_reading", NOT_BUILT)],
    why: "the core with the gain read by the sign of a unit (plan 88 stage S20; SYSTEM_SPEC 9, the block \"The gain by the sign\"): for a measure that grades by degrees; not full, since a pass says how often a unit is helped, not how much",
}];

/// THE HASH OF A PROFILE: sha256 over its name and, in the order asked, each check's name and the hash of its card. Each part is written with its length first,
/// so that no two lists of parts give the same text.
pub fn profile_hash(profile: &ProfileCard, cards: &[CheckCard]) -> String { profile_hash_of(profile.name, profile.checks, cards) }

/// The hash of `profile_hash`, from a name and the names asked in order. A name with no card in `cards` hashes as the text `missing`.
pub fn profile_hash_of(name: &str, asked: &[&str], cards: &[CheckCard]) -> String {
    let mut text = String::new();
    let mut part = |t: &str| text.push_str(&format!("{}:{};", t.len(), t));
    part(name);
    for check in asked {
        part(check);
        part(&cards.iter().find(|c| c.name == *check).map(|c| c.hash()).unwrap_or_else(|| "missing".to_string()));
    }
    cs_rep::sha::sha256_hex(text.as_bytes())
}

// ------------------------------------------------------------------------------------------------------------------------------ the faults of a registry

/// EVERY FAULT OF THE CARDS AND THE PROFILES, each a line that begins with its fixed name:
///   `card name not unique`             two cards carry one name
///   `profile name not unique`          two profiles carry one name
///   `card field empty`                 a card's `name`, `guards`, `source`, `why_state` or `src` is empty
///   `card has no reason`               a card names no reason to fail with, or one of its reasons is empty
///   `profile field empty`              a profile's `name` or `why` is empty
///   `asks a check with no card`        a profile asks a name no card carries
///   `asks a retired check`             a profile asks a check whose state is `Retired`
///   `costs go down`                    a profile asks a check after one that costs more (`Cost` is ordered; cheapest first)
///   `named twice in a profile`         a profile asks one check twice, or leaves one out twice
///   `asked and left out`               a profile both asks a check and leaves it out
///   `left out with no reason`          a profile leaves a check out with an empty reason
///   `in no list of a profile`          a card that is not retired is neither asked by a profile nor left out by it (so no check is silently in no profile)
///   `not exactly one full profile`     no profile is full, or more than one is
pub fn validate(cards: &[CheckCard], profiles: &[ProfileCard]) -> Result<(), Vec<String>> {
    fn empty(t: &str) -> bool { t.trim().is_empty() }
    /// whether the `i`-th name is the first with that name in the list
    fn first_of(names: &[&str], i: usize) -> bool { names[..i].iter().all(|n| *n != names[i]) }
    let mut faults: Vec<String> = vec![];
    let card_names: Vec<&str> = cards.iter().map(|c| c.name).collect();
    let card = |name: &str| cards.iter().find(|c| c.name == name);

    // the cards
    for (i, c) in cards.iter().enumerate() {
        let n = card_names.iter().filter(|m| **m == c.name).count();
        if n > 1 && first_of(&card_names, i) { faults.push(format!("card name not unique: `{}` is the name of {n} cards", c.name)); }
        for (field, text) in [("name", c.name), ("guards", c.guards), ("source", c.source), ("why_state", c.why_state), ("src", c.src)] {
            if empty(text) { faults.push(format!("card field empty: card `{}` has an empty `{field}`", c.name)); }
        }
        if c.reasons.is_empty() { faults.push(format!("card has no reason: card `{}` names no reason to fail with", c.name)); }
        if c.reasons.iter().any(|r| empty(r)) { faults.push(format!("card has no reason: card `{}` has an empty reason", c.name)); }
    }

    // the profiles
    let profile_names: Vec<&str> = profiles.iter().map(|p| p.name).collect();
    for (i, p) in profiles.iter().enumerate() {
        let n = profile_names.iter().filter(|m| **m == p.name).count();
        if n > 1 && first_of(&profile_names, i) { faults.push(format!("profile name not unique: `{}` is the name of {n} profiles", p.name)); }
        for (field, text) in [("name", p.name), ("why", p.why)] {
            if empty(text) { faults.push(format!("profile field empty: profile `{}` has an empty `{field}`", p.name)); }
        }
        let mut dearest: Option<(&str, Cost)> = None;
        for (j, &name) in p.checks.iter().enumerate() {
            if !first_of(p.checks, j) {
                if p.checks[..j].iter().filter(|m| **m == name).count() == 1 { faults.push(format!("named twice in a profile: profile `{}` asks `{name}` more than once", p.name)); }
                continue;
            }
            match card(name) {
                None => faults.push(format!("asks a check with no card: profile `{}` asks `{name}`, which no card carries", p.name)),
                Some(c) => {
                    if c.state == CheckState::Retired { faults.push(format!("asks a retired check: profile `{}` asks `{name}`, which is retired", p.name)); }
                    if let Some((before, cost)) = dearest {
                        if c.cost < cost { faults.push(format!("costs go down: profile `{}` asks `{name}` ({}) after `{before}` ({})", p.name, cost_word(c.cost), cost_word(cost))); }
                    }
                    if dearest.map_or(true, |(_, cost)| c.cost > cost) { dearest = Some((name, c.cost)); }
                }
            }
        }
        let out_names: Vec<&str> = p.left_out.iter().map(|(n, _)| *n).collect();
        for (j, &(name, reason)) in p.left_out.iter().enumerate() {
            if !first_of(&out_names, j) {
                if out_names[..j].iter().filter(|m| **m == name).count() == 1 { faults.push(format!("named twice in a profile: profile `{}` leaves `{name}` out more than once", p.name)); }
                continue;
            }
            if p.checks.contains(&name) { faults.push(format!("asked and left out: profile `{}` both asks `{name}` and leaves it out", p.name)); }
            if empty(reason) { faults.push(format!("left out with no reason: profile `{}` leaves `{name}` out with an empty reason", p.name)); }
        }
        for (i, c) in cards.iter().enumerate() {
            if c.state == CheckState::Retired || !first_of(&card_names, i) { continue; }
            if !p.checks.contains(&c.name) && !out_names.contains(&c.name) {
                faults.push(format!("in no list of a profile: card `{}` is neither asked by profile `{}` nor left out by it", c.name, p.name));
            }
        }
    }
    let full: Vec<String> = profiles.iter().filter(|p| p.full).map(|p| format!("`{}`", p.name)).collect();
    if full.len() != 1 { faults.push(format!("not exactly one full profile: {} of {} profiles are full ({})", full.len(), profiles.len(), if full.is_empty() { "none".to_string() } else { full.join(", ") })); }

    if faults.is_empty() { Ok(()) } else { Err(faults) }
}

// ------------------------------------------------------------------------------------------------------------------------------ the doc

/// The word of a state in the doc.
pub fn state_word(state: CheckState) -> &'static str {
    match state { CheckState::Advisory => "advisory", CheckState::Gating => "gating", CheckState::Retired => "retired" }
}

/// The word of a cost in the doc.
pub fn cost_word(cost: Cost) -> &'static str {
    match cost { Cost::Cheap => "cheap", Cost::Fit => "a fit", Cost::Outside => "an outside engine" }
}

/// How `docs/GATES.md` begins: what it is and how it is made.
const HEAD: &str = "# GATES.md -- the table of the checks of the gate\n\nThis file is made by a command from the cards the checks carry in code and from the profiles of the registry (`cs_learn::gate::registry`), never written by hand: from `rust/engine`, `cargo run --offline --release -p cs_learn --example gates_print > ../../docs/GATES.md`. `scripts/check_analysis_one_design.py` fails when the file differs from that print.\nThe checks: one row for each check, with its state (advisory: it runs, its answer is recorded, it decides nothing; gating: a failure refuses; retired: it is not asked), what asking it costs, the failure it guards against, where it comes from, the reasons it may fail with, why it stands in its state, and the first 12 hex of its hash (the hash of its own source file: mending a check expires only the answers it gave). The profiles: one row for each named assembly of checks, with whether it is the full one (only a keep under the full profile gives the standing that play may read), the first 12 hex of its hash, the checks it asks in the order asked (cheapest first), and each check it leaves out with the reason. SYSTEM_SPEC 9, block \"The gate and the ledger of the sleep\", THE FRAMEWORK OF THE CHECKS; ledger row 118.\n\n";

/// A cell of a table: `-` where the text is empty; a `|` becomes `/` and a line break a space, so the row stays one row.
fn cell(t: &str) -> String { if t.trim().is_empty() { "-".to_string() } else { t.replace('|', "/").replace('\n', " ") } }

/// The table of the checks, in markdown, one row a card in the order given.
pub fn gates_table(cards: &[CheckCard]) -> String {
    let mut s = String::from("| check | state | cost | guards against | source | fails with | why in that state | hash |\n|---|---|---|---|---|---|---|---|\n");
    if cards.is_empty() { s.push_str("| none is registered yet | - | - | - | - | - | - | - |\n"); }
    for c in cards {
        s.push_str(&format!("| {} | {} | {} | {} | {} | {} | {} | {} |\n", cell(c.name), state_word(c.state), cost_word(c.cost), cell(c.guards), cell(c.source), cell(&c.reasons.join(", ")), cell(c.why_state), &c.hash()[..12]));
    }
    s
}

/// The table of the profiles, in markdown, one row a profile in the order given. A check asked that no card carries is marked `(no card)`.
pub fn profiles_table(cards: &[CheckCard], profiles: &[ProfileCard]) -> String {
    let mut s = String::from("| profile | full | hash | checks, in the order asked | left out, with the reason | why |\n|---|---|---|---|---|---|\n");
    if profiles.is_empty() { s.push_str("| none is registered yet | - | - | - | - | - |\n"); }
    for p in profiles {
        let asked: Vec<String> = p.checks.iter().map(|n| if cards.iter().any(|c| c.name == *n) { n.to_string() } else { format!("{n} (no card)") }).collect();
        let out: Vec<String> = p.left_out.iter().map(|(n, r)| format!("{n}: {r}")).collect();
        s.push_str(&format!("| {} | {} | {} | {} | {} | {} |\n", cell(p.name), if p.full { "yes" } else { "no" }, &profile_hash(p, cards)[..12], cell(&asked.join(", ")), cell(&out.join("; ")), cell(p.why)));
    }
    s
}

/// `docs/GATES.md` as a whole: the head, the table of the checks, the table of the profiles.
pub fn gates_doc(cards: &[CheckCard], profiles: &[ProfileCard]) -> String {
    format!("{HEAD}## The checks\n\n{}\n## The profiles\n\n{}", gates_table(cards), profiles_table(cards, profiles))
}

// ------------------------------------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::checks;

    /// A made-up card: every field said, the source the text `text`.
    fn card(name: &'static str, cost: Cost, state: CheckState) -> CheckCard {
        CheckCard { name, guards: "a made-up failure", source: "a made-up source", reasons: &["a_reason", "another_reason"], cost, state, why_state: "made up for a test", src: "text" }
    }

    /// A sound made-up registry: four cards (two cheap, one a fit, one retired) and two profiles, the full one asking every live check and a quick one that
    /// leaves the fit out with a reason and leaves out a check that has no card.
    fn sound() -> (Vec<CheckCard>, Vec<ProfileCard>) {
        let cards = vec![card("a", Cost::Cheap, CheckState::Gating), card("b", Cost::Cheap, CheckState::Advisory), card("c", Cost::Fit, CheckState::Gating), card("r", Cost::Outside, CheckState::Retired)];
        let profiles = vec![
            ProfileCard { name: "all", full: true, checks: &["a", "b", "c"], left_out: &[], why: "every live check" },
            ProfileCard { name: "quick", full: false, checks: &["a", "b"], left_out: &[("c", "a fit is dear for a first pass"), ("unbuilt", "not built")], why: "the cheap ones" },
        ];
        (cards, profiles)
    }

    fn faults(cards: &[CheckCard], profiles: &[ProfileCard]) -> Vec<String> { validate(cards, profiles).err().unwrap_or_default() }

    /// The faults that begin with `name` and mention every one of `words`.
    fn found(faults: &[String], name: &str, words: &[&str]) -> usize { faults.iter().filter(|f| f.starts_with(name) && words.iter().all(|w| f.contains(w))).count() }

    #[test]
    fn a_sound_made_up_set_passes() {
        let (cards, profiles) = sound();
        assert_eq!(validate(&cards, &profiles), Ok(()));
    }

    #[test]
    fn each_fault_is_caught_and_named() {
        let (cards, profiles) = sound();
        let with = |c: &[CheckCard], p: &[ProfileCard], name: &str, words: &[&str]| {
            let f = faults(c, p);
            assert_eq!(found(&f, name, words), 1, "fault `{name}` with {words:?} expected once, got {f:?}");
        };
        let (all, quick) = (profiles[0], profiles[1]);

        let mut twice = cards.clone();
        twice.push(card("a", Cost::Cheap, CheckState::Gating));
        with(&twice, &profiles, "card name not unique", &["`a`", "2 cards"]);
        with(&cards, &[profiles[0], profiles[1], ProfileCard { full: false, ..profiles[1] }], "profile name not unique", &["`quick`", "2 profiles"]);
        let mut bare = cards.clone();
        bare[1] = CheckCard { guards: "", src: "", reasons: &[], ..bare[1] };
        let f = faults(&bare, &profiles);
        assert_eq!(found(&f, "card field empty", &["`b`", "`guards`"]), 1, "{f:?}");
        assert_eq!(found(&f, "card field empty", &["`b`", "`src`"]), 1, "{f:?}");
        assert_eq!(found(&f, "card has no reason", &["`b`"]), 1, "{f:?}");
        with(&cards, &[ProfileCard { why: " ", ..profiles[0] }, profiles[1]], "profile field empty", &["`all`", "`why`"]);
        with(&cards, &[ProfileCard { checks: &["a", "b", "c", "ghost"], ..all }, quick], "asks a check with no card", &["`all`", "`ghost`"]);
        with(&cards, &[ProfileCard { checks: &["a", "b", "c", "r"], ..all }, quick], "asks a retired check", &["`all`", "`r`"]);
        with(&cards, &[ProfileCard { checks: &["a", "c", "b"], ..all }, quick], "costs go down", &["`all`", "`b`", "`c`"]);
        with(&cards, &[ProfileCard { checks: &["a", "a", "b", "c"], ..all }, quick], "named twice in a profile", &["`all`", "`a`"]);
        with(&cards, &[all, ProfileCard { left_out: &[("c", "dear"), ("c", "dear")], ..quick }], "named twice in a profile", &["`quick`", "`c`"]);
        with(&cards, &[all, ProfileCard { left_out: &[("c", "dear"), ("b", "dear")], ..quick }], "asked and left out", &["`quick`", "`b`"]);
        with(&cards, &[all, ProfileCard { left_out: &[("c", "")], ..quick }], "left out with no reason", &["`quick`", "`c`"]);
        with(&cards, &[all, ProfileCard { checks: &["a"], left_out: &[("c", "dear")], ..quick }], "in no list of a profile", &["`b`", "`quick`"]);
        with(&cards, &[all, ProfileCard { full: true, ..quick }], "not exactly one full profile", &["2 of 2", "`all`", "`quick`"]);
        with(&cards, &[ProfileCard { full: false, ..all }, quick], "not exactly one full profile", &["0 of 2", "none"]);
    }

    #[test]
    fn several_faults_are_listed_at_once() {
        let (mut cards, profiles) = sound();
        cards.push(card("a", Cost::Cheap, CheckState::Gating));
        cards.push(CheckCard { why_state: "", ..card("d", Cost::Fit, CheckState::Advisory) });
        let profiles = [
            ProfileCard { checks: &["c", "a", "ghost", "r"], ..profiles[0] },
            ProfileCard { full: true, left_out: &[("c", ""), ("a", "dear")], ..profiles[1] },
        ];
        let f = faults(&cards, &profiles);
        let expected: [(&str, &[&str]); 11] = [
            ("card name not unique", &["`a`"]),
            ("card field empty", &["`d`", "`why_state`"]),
            ("costs go down", &["`all`", "`a`"]),
            ("asks a check with no card", &["`ghost`"]),
            ("asks a retired check", &["`r`"]),
            ("asked and left out", &["`quick`", "`a`"]),
            ("left out with no reason", &["`quick`", "`c`"]),
            ("in no list of a profile", &["`b`", "`all`"]),
            ("in no list of a profile", &["`d`", "`all`"]),
            ("in no list of a profile", &["`d`", "`quick`"]),
            ("not exactly one full profile", &["2 of 2"]),
        ];
        for (name, words) in expected {
            assert_eq!(found(&f, name, words), 1, "fault `{name}` with {words:?} expected once, got {f:?}");
        }
        assert_eq!(f.len(), 11, "{f:#?}");
    }

    #[test]
    fn the_hash_of_a_profile_moves_with_its_checks_and_with_nothing_else() {
        let (cards, profiles) = sound();
        let all = profiles[0];
        let base = profile_hash(&all, &cards);
        assert_eq!(base, profile_hash(&all, &cards), "the same profile and cards give the same hash");
        assert_eq!(base.len(), 64);

        // it moves: a check's source mended, the order changed, a check added
        let mended: Vec<CheckCard> = cards.iter().map(|c| if c.name == "b" { CheckCard { src: "text, mended", ..*c } } else { *c }).collect();
        assert_ne!(base, profile_hash(&all, &mended), "mending a check it asks");
        assert_ne!(base, profile_hash(&ProfileCard { checks: &["b", "a", "c"], ..all }, &cards), "the order");
        let mut more = cards.clone();
        more.push(card("d", Cost::Fit, CheckState::Advisory));
        assert_ne!(base, profile_hash(&ProfileCard { checks: &["a", "b", "c", "d"], ..all }, &more), "a check added");
        let ghost = ProfileCard { checks: &["a", "b", "c", "ghost"], ..all };
        let mut with_ghost = cards.clone();
        with_ghost.push(card("ghost", Cost::Fit, CheckState::Advisory));
        assert_ne!(profile_hash(&ghost, &cards), profile_hash(&ghost, &with_ghost), "a card given to a name that had none (`missing` before)");

        // it stays: a card it does not ask mended or added, the text of a card beside its source, what it leaves out, its why
        let other: Vec<CheckCard> = cards.iter().map(|c| if c.name == "r" { CheckCard { src: "text, mended", ..*c } } else { *c }).collect();
        assert_eq!(base, profile_hash(&all, &other), "a card it does not ask");
        assert_eq!(base, profile_hash(&all, &more), "a card added that it does not ask");
        let reworded: Vec<CheckCard> = cards.iter().map(|c| CheckCard { guards: "said otherwise", why_state: "said otherwise", ..*c }).collect();
        assert_eq!(base, profile_hash(&all, &reworded), "the words of a card, its source unchanged");
        assert_eq!(base, profile_hash(&ProfileCard { left_out: &[("x", "not built")], why: "said otherwise", ..all }, &cards), "what it leaves out and its why");
        assert_eq!(base, profile_hash_of(all.name, &["a", "b", "c"], &cards), "the same hash from names that are not 'static");
    }

    #[test]
    fn the_doc_of_made_up_cards_holds_every_card_and_every_reason_for_leaving_out() {
        let (mut cards, profiles) = sound();
        cards[0] = CheckCard { guards: "one | two", ..cards[0] };
        let doc = gates_doc(&cards, &profiles);
        for c in &cards {
            assert!(doc.contains(&format!("| {} |", c.name)), "card `{}` missing from\n{doc}", c.name);
            assert!(doc.contains(&c.hash()[..12]));
            for r in c.reasons { assert!(doc.contains(r)); }
        }
        for p in &profiles {
            assert!(doc.contains(&format!("| {} |", p.name)));
            assert!(doc.contains(&profile_hash(p, &cards)[..12]));
            for (n, r) in p.left_out { assert!(doc.contains(&format!("{n}: {r}")), "left out `{n}` missing from\n{doc}"); }
        }
        assert!(doc.contains("one / two") && !doc.contains("one | two"), "a `|` inside a cell is replaced");
        for w in ["gating", "advisory", "retired", "cheap", "a fit", "an outside engine", "unbuilt: not built"] { assert!(doc.contains(w), "`{w}` missing"); }
        assert!(!doc.contains("none is registered yet"));
        assert!(doc.starts_with("# GATES.md") && doc.contains("never written by hand") && doc.contains("--example gates_print"));
        let rows = doc.lines().filter(|l| l.starts_with("| ") && !l.starts_with("| check ") && !l.starts_with("| profile ")).count();
        assert_eq!(rows, cards.len() + profiles.len(), "one row a card and one a profile");
    }

    #[test]
    fn the_doc_with_no_cards_says_none_is_registered() {
        let doc = gates_doc(&[], PROFILES);
        assert!(doc.contains("| check | state |") && doc.contains("| none is registered yet |"), "{doc}");
        assert!(doc.contains("runs (no card)"), "a check asked with no card is marked: {doc}");
        assert!(gates_doc(&[], &[]).matches("| none is registered yet |").count() == 2);
    }

    #[test]
    fn the_real_registry_is_valid() {
        if let Err(f) = validate(&checks::cards(), PROFILES) { panic!("the registry has faults:\n{}", f.join("\n")); }
    }
}
