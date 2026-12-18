//! PLAN 81 THE LEARNING CYCLE, FIRST FORM (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE WHOLE CYCLE; ledger rows 122, 123; piece: the sleep). The
//! pieces around the gate that a cycle needs: the labelled games, a candidate fact in the fact language, the student behind the gate's `Measure`, and a proposer.
//! AN EXPERIMENT ON A BRANCH: no decision reads anything here, and no decision-path crate depends on this crate. Game-free: it reads a game through `Game` and
//! `Placed` and the rows of layer 2's `FactReader`; it names no object of any game (the harness that names one is a test source, `tests/cycle_81.rs`).
//!
//! THE CYCLE: the proposer fits the student on ITS OWN games, finds the decisions the student gets wrong, and proposes facts that tell the teacher's move from the
//! student's pick there; the gate judges each on the choosing set (`gate::runner::judge`); what is kept joins the student; the next cycle starts from its misses.
//!
//! THE BONES (PLAN 85; Kaveh 2026-12-15: "we should be able to sketch the major bones in terms of interface and build them generically and fill in later";
//! SYSTEM_SPEC 9, "THE BONES OF THE LEARNING LOOP"; ledger row 137). The loop is eight questions (nine with the claim, plan 86). Each is ONE DOOR; the body built today is ONE KIND behind
//! it; a new kind is written without touching the door or any other kind; where kinds compete a printed table chooses.
//!   bone      | the question it answers                                   | the door                                   | the kinds built
//!   ROWS      | what is true of this position, and of this move?          | `pattern::Rows`, named in `pattern::kinds` | the board after, the board before, the move, the rules, the answers of the search
//!   FACT      | does this pattern mark this move?                         | `gate::Candidate<Spot>`                    | `pattern::PatternFact`
//!   READER    | given the facts on each move, how good is each move?      | `student::Reader`, fitted: `Fitted`        | `student::SumOfWeights` (the conditional logit), `trees::SmallTrees`, `claim::ByClaims`, `bound::SumByWhatWasBound` (plan 87)
//!   PROPOSER  | where the reader is wrong, what new fact might help?      | `propose::Proposer`                        | `ByScoreTest`, `FromAList`
//!   GATE      | does the new fact earn its place?                         | `gate::{Check, Measure}`, `runner::judge`  | the profile `core`
//!   REACH     | can this side get this goal within this budget?           | `cs_tactics::reacher::Reacher`             | `ByOrder`, `ForwardWithPasses`
//!   TEACHER   | which move is right here?                                 | `line::Teacher`; a label: `teach::label_of` | `teach::OutsideEngine` (an outside engine with a memory; a label is a function of the position); `teach::Remembered` (the memory alone, plan 88)
//!   MOVER     | which move do we play?                                    | `player::Mover`, its `Seat`                | `player::Player` (the kept facts read alone); `space::SpaceMover` (the working space's decision, plan 88)
//!   CLAIM     | what follows this move, how likely, at what stake?        | `claim::Outcomes`; `claim::Tally`          | `claim::UnitsBy`; a second kind of READER by them: `claim::ByClaims` (plan 86)
//! TWO RULES OF THE READER'S DOOR. (i) What a reader is handed of a move (`student::Seen`) is the kept facts that mark it AND each instance with what its
//! placeholders were bound to (`Instance`); the second is in the door and NOT FILLED YET. A reader of the bare marks cannot tell apart two moves with the same
//! marks, so the door does not fix the marks as all a reader may see. (ii) Every kind says whether a decision may read it (`may_play`); the decision is
//! interpretable and reads no network, so a kind of the learning only says no and `Player::new` refuses it.
//!
//! THE INTERFACE, written before the bodies. One file a piece; who calls whom:
//!   `Spot`                  THE POSITION OF THE GATE (`P`): a decision of the corpus, or ONE OPTION of it (one legal move). A candidate read on a decision says
//!                           which of its options it marks; read on an option it says whether it marks that one. The gate never looks into it.
//!   `corpus::Corpus<G>`     the labelled decisions: the state, the legal moves, which of them the teacher accepts. `Corpus::read(game, text)`; `games_of(part)`.
//!                           Read by `pattern`, `student`, `propose`.
//!   `pattern::RowMaker`     the rows of one option: the facts of the position after the move, the facts before it (`was_*`), the move itself (`played`, `took`).
//!   `pattern::Readings<G>`  the one memory of what every fact marks: a bit an option, filled by one pass over the corpus on all cores for a batch of facts.
//!   `pattern::PatternFact`  A CANDIDATE: a body of literals over those rows (the lemma language's literals, bound by layer 0's matcher). `impl gate::Candidate<Spot>`.
//!   `student::Student`      THE SMALL FITTED SCORER (Kaveh 2026-12-14): one weight a kept fact, a move's score is the sum of the weights of the facts that mark it,
//!                           fitted as a choice among the legal moves (a conditional logit, McFadden 1974). `student::StudentMeasure`: `impl gate::Measure<Spot>`.
//!   `propose::propose`      THE PROPOSER AT THE PLACE OF THE ERROR (after LeaPR, arXiv 2510.14825, its better variant: new features are asked for where the error
//!                           is largest). It reads its own games and the keys already judged, never the choosing set, the sealed set or the measure.
//!   `player::Player`        THE STUDENT AS A PLAYER, ALONE (no search): the kept facts and their weights; at a state it plays the move of the greatest score.
//!                           `player::play` one game of two players. The wake of the first whole cycle: its positions are what the proposer reads.
//!   `line`                  PLAN 83, THE READER OF A FORCING LINE: five doors (spread, threat, stop, certainty, event), each with kinds after a published
//!                           method; `line::follow` reads a record's own continuation. Its interface is at the head of its file.
//!   `space`                 PLAN 88 stage L: the kinds of `cs_workspace::Estimate` and `Facts` over the kept facts, a mover by `cs_workspace::decide`, and the loop
//!                           around them (seed, play, compare, fit). Its interface is at the head of its file.
//!   `keep`                  PLAN 88 stage S19: the finder's stop as a door (`Keep`, kinds `TheHeldOutFalls` and `TheGateSays`), a far goal as a candidate of the
//!                           gate (`FarGoal`), the measure of the engine's own order on a log (`OwnOrderOnTheLog`). Its interface is at the head of its file.
//!   `paired`                PLAN 88 stage S21: the measure `PairedGames` (the engine's own games from openings, each from both seats, played with and without a
//!                           subject goal behind the door `PlaysOpenings`), its position `Opening` and a far goal read at openings (`FarGoalAtOpenings`). Its
//!                           interface is at the head of its file.
//!   `limits`                every number of these pieces, named.
pub mod bound;
pub mod claim;
pub mod corpus;
pub mod keep;
pub mod limits;
pub mod line;
pub mod paired;
pub mod pattern;
pub mod player;
pub mod propose;
pub mod space;
pub mod student;
pub mod teach;
pub mod trees;

/// The position the gate is generic over: decision `decision` of the corpus, whole (`option` None) or one of its options (the index of a legal move).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spot { pub decision: u32, pub option: Option<u16> }

/// FNV-1a, the hash of every stable split and tie-break here (no run of the program can change it).
pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}
