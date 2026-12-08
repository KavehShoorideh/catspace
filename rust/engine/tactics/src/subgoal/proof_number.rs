//! PLAN 79.109 PART (A), PROOF-NUMBER SEARCH, THE ALGORITHM ONCE (SYSTEM_SPEC 11 block "A piece that reproduces a known method is the known method"; ledger rows 112, 107, 111; piece: tactical reasoner, layer 4; audit piece 3, "the forced reading inside a goal").
//! Game-free and goal-free: it names no goal, no end, no gain, no side and no object of a game. A problem is given through the trait `Problem`; the numbers are kept in a `proof_table::Table`.
//!
//! METHOD AND SOURCES (looked up; the numbered steps are in docs/ANALYST_PLAN.md, `## 79.109 BUILT`, (1); the step numbers below are theirs): depth-first proof-number search (df-pn), Nagai 2002, as set out in Herik and Winands, "Proof-Number Search and its Variants" (dke.maastrichtuniversity.nl/m.winands/documents/pnchapter.pdf), sections 2.1 and 2.5; Song, Iida and Herik, "Deep df-pn and Its Application to Connect6", 2016, section 2.2 and algorithms 1 and 2 (dspace02.jaist.ac.jp/dspace/bitstream/10119/14076/1/22982.pdf); Kishimoto and Mueller, AAAI 2004, "Previous Work" for the repetition (cdn.aaai.org/AAAI/2004/AAAI04-102.pdf). Each step of the method is marked `// STEP n` where the body does it.
//!
//! INTERFACE (written before the body).
//!   `trait Problem`   what a problem gives: `key(&Node) -> Key` (the node's identity: equal keys are the same node, for the table and for a repetition on the path), `mover(&Node) -> Mover` (`Asker`: the asker moves there, an OR node; `Defender`: an AND node), `reach(&Node) -> u32` (the own moves the node may still be read with: the count the table's rule of use compares), `status(&mut Node) -> Status` (what the node is BY ITSELF with no search: `Proven`, `Disproven(Disproof)` or `Open`), `children(&mut Node) -> Vec<Node>` (the nodes after the moves of the mover there; asked only of an `Open` node, and may be asked again of the same node: the problem is free to remember), `spent(&mut self) -> bool` (the resource is gone: the problem's budget of positions or the asker's clock; asked before every expansion).
//!   `solve(problem, table, root) -> Answer`   the search from `root` (step 12): `Answer { numbers, proving, opened, spent }`: the root's numbers (proven: pn 0; disproven: dn 0; else undecided), the first child of the root with pn 0 where the root is proven and the root is an asker's node (step 13), the count of nodes expanded (`children` asked), and whether the resource ended the search.
//!   `Disproof::{Rules, Limit, Path}`   why a node is disproven: by the rules (holds always), by the count of own moves (holds at that count or less), by a position met again on the path (holds only on this path: never stored; method step 14).
//! WHO CALLS. The kind `searchers::proof_number` (part C) through its problem. The tests of part (a) call it with small made problems.
use super::proof_table::{Numbers, Table};
use std::hash::Hash;

/// Who moves at a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mover { Asker, Defender }

/// Why a node is disproven (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disproof { Rules, Limit, Path }

/// What a node is by itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status { Proven, Disproven(Disproof), Open }

/// The problem the algorithm is given (see the head).
pub trait Problem {
    type Node: Clone;
    type Key: Copy + Eq + Hash;
    fn key(&self, n: &Self::Node) -> Self::Key;
    fn mover(&self, n: &Self::Node) -> Mover;
    fn reach(&self, n: &Self::Node) -> u32;
    fn status(&mut self, n: &mut Self::Node) -> Status;
    fn children(&mut self, n: &mut Self::Node) -> Vec<Self::Node>;
    fn spent(&mut self) -> bool;
}

/// What `solve` gives (see the head).
pub struct Answer<N> { pub numbers: Numbers, pub proving: Option<N>, pub opened: u64, pub spent: bool }

/// THE SEARCH (see the head).
pub fn solve<P: Problem>(problem: &mut P, table: &mut Table<P::Key>, root: P::Node) -> Answer<P::Node> { let _ = (problem, table, root); todo!() }
