//! LAYER 0, MODULE 1 (LOGIC), PLAN 79.80 STEP 2: A NAME AS A SMALL NUMBER, FROM ONE TABLE OF NAMES (SYSTEM_SPEC 11 block "A fact is held as numbers, not as text"; ledger row 88).
//! Layer 0 names no thing of a world and no game: the numbers are not an enumeration written in code; the table of the process is filled AS NAMES ARE MET (when a description, a formula, a file or a caller's text is read in) and a number behaves as a member of an enumeration and prints as its text.
//!
//! INTERFACE (written before the body; callers: every crate above, through `Fact`, `Arg`, `Lit`, `Binding`, `FactIndex`; the edges: parsing, printing, files, the Python edge).
//!   `Sym`: `Copy`, `Eq`, `Hash` (by the number: a hash map of syms is fast and its order is nobody's business). `Sym::of(&str) -> Sym` (the ONE table of the process; the same text is the same number; safe from several threads),
//!   `Sym::text(self) -> &'static str`, `Display` (the text), `Debug` (the text in quotes, as a `String` prints), `From<&str>`, `From<&String>`, `From<String>` (interning: the edges and the kept text-taking makers use them).
//!   THE ORDER OF NAMES IS BY TEXT: `Sym::cmp_text(self, other) -> Ordering`; `Ord`/`PartialOrd` are that order and no other (so a `BTreeSet<Sym>` iterates as a `BTreeSet<String>` did, and nothing depends on the order in which names were met). No order by number is offered.
//!   `ToSym`: what a function that takes "a name" accepts: a `Sym`, text (`&str`, `String`), or a reference to either.
//!   `IdMap<V>` / `IdSet`: hash maps and sets keyed by numbers with a plain multiplying hasher (the same on every run).
//! The table only grows (a name is never forgotten, its text is kept for the life of the process); a thread keeps a copy of the part of the table it has met, so that `text` and `cmp_text` take no lock once the name is known to the thread.
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{OnceLock, RwLock};

/// A name as a small number. See the head of this file.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sym(u32);

/// The one word the language itself holds: the literal that is not a row (`Lit::differ`). It is the first name of every table, so it is a constant number.
pub const DIFFER: &str = "differ";
const DIFFER_NUMBER: u32 = 0;

struct Table { names: Vec<&'static str>, ix: HashMap<&'static str, u32> }

fn table() -> &'static RwLock<Table> {
    static TABLE: OnceLock<RwLock<Table>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Table { names: vec![], ix: HashMap::new() };
        t.names.push(DIFFER);
        t.ix.insert(DIFFER, DIFFER_NUMBER);
        RwLock::new(t)
    })
}

/// What one thread has met of the table (the table only grows, so a copy is never wrong).
#[derive(Default)]
struct Local { names: Vec<&'static str>, ix: HashMap<&'static str, u32> }

impl Local {
    fn sync(&mut self) {
        let t = table().read().unwrap_or_else(|e| e.into_inner());
        for i in self.names.len()..t.names.len() { self.names.push(t.names[i]); self.ix.insert(t.names[i], i as u32); }
    }
}

thread_local! { static LOCAL: RefCell<Local> = RefCell::new(Local::default()); }

impl Sym {
    /// The one word of the language that is a constant number: `differ`.
    pub const DIFFER: Sym = Sym(DIFFER_NUMBER);

    /// The number of this text in the table of the process: the same text gives the same number; a name not met before is added.
    pub fn of(text: &str) -> Sym {
        if let Some(n) = LOCAL.with(|l| l.borrow().ix.get(text).copied()) { return Sym(n); }
        let n = {
            let known = table().read().unwrap_or_else(|e| e.into_inner()).ix.get(text).copied();
            match known {
                Some(n) => n,
                None => {
                    let mut t = table().write().unwrap_or_else(|e| e.into_inner());
                    match t.ix.get(text).copied() {
                        Some(n) => n,
                        None => {
                            let kept: &'static str = Box::leak(text.to_string().into_boxed_str());
                            let n = t.names.len() as u32;
                            t.names.push(kept);
                            t.ix.insert(kept, n);
                            n
                        }
                    }
                }
            }
        };
        LOCAL.with(|l| l.borrow_mut().sync());
        Sym(n)
    }

    /// The text of the name. (An edge: printing, a file, the Python edge.)
    pub fn text(self) -> &'static str {
        let i = self.0 as usize;
        if let Some(s) = LOCAL.with(|l| l.borrow().names.get(i).copied()) { return s; }
        LOCAL.with(|l| l.borrow_mut().sync());
        LOCAL.with(|l| l.borrow().names[i])
    }

    /// The number, for the one place in layer 0 that looks a placeholder up in a binding; never offered outside the crate (an order by number decides nothing).
    pub(crate) fn number(self) -> u32 { self.0 }

    /// Read the text of the name as a number or other value (an edge: a fact that holds a count).
    pub fn parse<F: std::str::FromStr>(self) -> Result<F, F::Err> { self.text().parse() }

    /// The text of the name (the same as `text`, for a caller that reads a name as it read a `String`).
    pub fn as_str(self) -> &'static str { self.text() }

    /// The order of names: by text. The only order offered.
    pub fn cmp_text(self, other: Sym) -> Ordering { if self.0 == other.0 { Ordering::Equal } else { self.text().cmp(other.text()) } }

    /// Whether this is the name `differ` (the language's one literal that is not a row).
    pub fn is_differ(self) -> bool { self.0 == DIFFER_NUMBER }

    /// How many names the table holds (printed by the scripts of the plan).
    pub fn table_len() -> usize { table().read().unwrap_or_else(|e| e.into_inner()).names.len() }
}

impl PartialOrd for Sym { fn partial_cmp(&self, other: &Sym) -> Option<Ordering> { Some(self.cmp_text(*other)) } }
impl Ord for Sym { fn cmp(&self, other: &Sym) -> Ordering { self.cmp_text(*other) } }
impl std::fmt::Display for Sym { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.text()) } }
impl std::fmt::Debug for Sym { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { std::fmt::Debug::fmt(self.text(), f) } }
impl From<&str> for Sym { fn from(s: &str) -> Sym { Sym::of(s) } }
impl From<&String> for Sym { fn from(s: &String) -> Sym { Sym::of(s) } }
impl From<String> for Sym { fn from(s: String) -> Sym { Sym::of(&s) } }
impl PartialEq<str> for Sym { fn eq(&self, o: &str) -> bool { self.text() == o } }
impl PartialEq<&str> for Sym { fn eq(&self, o: &&str) -> bool { self.text() == *o } }
impl PartialEq<String> for Sym { fn eq(&self, o: &String) -> bool { self.text() == o.as_str() } }
impl PartialEq<Sym> for &str { fn eq(&self, o: &Sym) -> bool { *self == o.text() } }
impl PartialEq<Sym> for String { fn eq(&self, o: &Sym) -> bool { self.as_str() == o.text() } }

/// What a function that takes "a name" accepts: a `Sym`, or text.
pub trait ToSym { fn sym(&self) -> Sym; }
impl ToSym for Sym { fn sym(&self) -> Sym { *self } }
impl ToSym for str { fn sym(&self) -> Sym { Sym::of(self) } }
impl ToSym for String { fn sym(&self) -> Sym { Sym::of(self) } }
impl<T: ToSym + ?Sized> ToSym for &T { fn sym(&self) -> Sym { (**self).sym() } }

/// A plain multiplying hasher for keys that are numbers (the same on every run; a hash map of syms is never iterated for a decision).
#[derive(Default, Clone, Copy)]
pub struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) { for b in bytes { self.0 = (self.0.rotate_left(5) ^ (*b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95); } }
    fn write_u32(&mut self, n: u32) { self.0 = (self.0.rotate_left(5) ^ (n as u64)).wrapping_mul(0x517c_c1b7_2722_0a95); }
    fn write_u64(&mut self, n: u64) { self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95); }
    fn write_usize(&mut self, n: usize) { self.write_u64(n as u64); }
}
pub type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;
pub type IdSet<K> = HashSet<K, BuildHasherDefault<IdHasher>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_text_is_the_same_number_and_the_text_comes_back() {
        let a = Sym::of("alpha_a");
        assert_eq!(a, Sym::of("alpha_a"));
        assert_ne!(a, Sym::of("alpha_b"));
        assert_eq!(a.text(), "alpha_a");
        assert_eq!(a.to_string(), "alpha_a");
        assert_eq!(format!("{a:?}"), "\"alpha_a\"");
        assert_eq!(Sym::from("alpha_a"), a);
        assert!(a == "alpha_a" && "alpha_a" == a);
        assert_eq!(Sym::of(DIFFER), Sym::DIFFER);
        assert!(Sym::DIFFER.is_differ() && !a.is_differ());
        assert_eq!(Sym::of("").text(), "");
    }

    #[test]
    fn the_order_is_by_text_whatever_the_order_the_names_were_met() {
        // met in the reverse of their text order
        let z = Sym::of("order_z");
        let m = Sym::of("order_m");
        let a = Sym::of("order_a");
        let mut v = vec![m, z, a];
        v.sort();
        assert_eq!(v, vec![a, m, z]);
        assert_eq!(z.cmp_text(a), Ordering::Greater);
        assert_eq!(a.cmp_text(a), Ordering::Equal);
        let set: std::collections::BTreeSet<Sym> = [z, a, m].into_iter().collect();
        assert_eq!(set.iter().map(|s| s.text()).collect::<Vec<_>>(), vec!["order_a", "order_m", "order_z"]);
    }

    #[test]
    fn the_table_is_safe_from_several_threads_and_agrees_between_them() {
        let names: Vec<String> = (0..200).map(|i| format!("thread_name_{i}")).collect();
        let handles: Vec<_> = (0..8).map(|t| {
            let names = names.clone();
            std::thread::spawn(move || {
                let order: Vec<usize> = (0..names.len()).map(|i| (i * (t + 1) + t) % names.len()).collect();
                let mut got = vec![Sym::DIFFER; names.len()];
                for &i in &order { got[i] = Sym::of(&names[i]); }
                got
            })
        }).collect();
        let results: Vec<Vec<Sym>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // threads with a stride that covers every index see every name; the ones whose stride misses some leave them at the placeholder
        let full: Vec<&Vec<Sym>> = results.iter().filter(|r| r.iter().all(|s| !s.is_differ())).collect();
        assert!(!full.is_empty());
        for r in &full { assert_eq!(*r, full[0]); }
        for (i, n) in names.iter().enumerate() { assert_eq!(Sym::of(n), full[0][i]); assert_eq!(full[0][i].text(), n); }
    }
}
