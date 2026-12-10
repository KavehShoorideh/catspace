//! PLAN 79.104, THE ASSEMBLY (SYSTEM_SPEC 11 block "The pieces of a decision are building blocks: kinds behind doors, an assembly that names one kind for each door, and one comparison of two assemblies", (a) to (e); ledger rows 108, 107, 96; piece: tactical reasoner, layer 4). Folds in the seed plan 79.103 left (`SearcherKind`, `STANDARD_SEARCHER`, `decide_through_kind`, the drivers' `--searcher`).
//!
//! PLAN 79.117: a TENTH door, `setter`, is named too (`proposers_as_before` on `main`; the assembly `sequence` is `main` with `end_first_hand_made`); `Assembly::build` makes it with the others.
//! WHAT IT IS. An `Assembly` names ONE kind for each of the eight doors of a decision, by the kinds' names: the worth, our own uncertainty (`certainty`), the proposers (a list, in order), the chance, the priority, the searcher, the decider, and (PLAN 79.105) what stands `against` a step. The kinds are the ones that say their standing in code (`shell::KindCard`, one card each; `all_cards`). `build` is THE ONE PLACE that makes the kinds an assembly names and hands them to the loop (`roots::decide_through_assembly`); nothing else wires kinds together. An earlier state of the engine is asked again by name.
//!
//! INTERFACE (written before the body).
//!   `Assembly::named(name) -> Option<Assembly>`   a kept assembly: `main` (what a decision runs: the searcher by bounds, the door `against` by `same_decision`, the door `priority` by `gain_chance_over_moves`), `with_stake_times_weight` (`main` with `priority` by `stake_times_weight`, PLAN 79.108, a candidate), `with_proof_number` (`main` with the searcher `proof_number`, PLAN 79.109, a candidate), `with_negamax` (`main` with the door `against` by `negamax`, PLAN 79.111, a candidate), `before_79_105` (`main` with `against` by `end_and_exchange`) and `before_79_103` (that with the searcher `first_proof`). `Assembly::main()` is `named("main")`.
//!   `Assembly::names() -> [&str; 6]`              the names kept.
//!   `Assembly::with(door, kind) -> Result<Assembly, String>`   a copy with ONE door changed (the door `proposer` takes a comma list of kinds). An unknown door, an unknown kind (the error lists the names known) or a kind that is kept but not wired into a decision (the error says so) is an error.
//!   `Assembly::aim() -> Box<dyn Aim>`   PLAN 79.116: the kind behind the ninth door, `aim` (one kind, `always_to_win`: every side is after the win), made; the callers that make the decision's context give it to `Cx::new` and the proposers read it there.
//!   `Assembly::priority(worth) -> Box<dyn Priority>`   PLAN 79.108: the kind behind the door `priority`, made (called by `roots::decide_through_assembly` before the context that holds it).
//!   `Assembly::differing_doors(&other) -> Vec<&str>`   the doors on which two assemblies name different kinds (the comparison's rule is one door at a time).
//!   `Assembly::build(cx, stretch, gather) -> Doors`   the kinds, made. Called by `roots::decide_through_assembly` only (it owns the `Cx` the kinds borrow).
//!   `all_cards() -> Vec<KindCard>`, `cards_doc() -> String`   the cards of every kept kind, and `docs/KINDS.md` as the command `compare_print cards` prints it. The doc is made by that command from the cards, so the doc and the code cannot drift.
//! WHO CALLS. `roots::decide_through_assembly` (and `decide`, `decide_through` for the assembly `main`); the drivers take `--assembly <name>` and `--with <door>=<kind>` and hand the assembly down; `compare_print` asks two assemblies of the same positions.
//!
//! WHAT AN ASSEMBLY CANNOT NAME (said, not hidden). (1) The doors `certainty` and `chance` are named and validated, but one kind runs for each (`not_counted` is read by the kind of the priority, `Hopeful` by the arena), so naming another changes nothing; PLAN 79.108 made the door `priority` real (`Assembly::priority` makes the kind named, for the items of every arena and the goals of the decision alike); the walk (`plantree.rs`, `first_proof`'s own walk and the stretch's nested reading) keep the reference order; the kind `by_mean_shift` is kept and refused by `with` with that reason. (2) The worth's table is data a driver supplies (`decide_through_assembly` takes the worth object): the assembly names its kind; `worth_of` makes it, and a test may hand `decide_through_assembly` a stand-in worth of its own. (3) The walk down a line (`plantree.rs`) wires its own proposers (the end's instances over a maker the caller gives, and the nearer pictures) and the first-proof searcher with no roots; an assembly has no door for the walk, so it is not named here (naming it would change what the walk does).

use crate::drive::{EndInstances, SameButNearer, END_INSTANCES_CARD, SAME_BUT_NEARER_CARD};
use crate::order::{NotCounted, StakeTimesWeight, BY_MEAN_SHIFT_CARD, NOT_COUNTED_CARD, STAKE_TIMES_WEIGHT_CARD};
use crate::roots::{ByOutcomes, Cx, Doors, RootsReading, TargetsByGain, BY_OUTCOMES_CARD, TARGETS_BY_GAIN_CARD};
use crate::subgoal::aim::{Aim, AlwaysToWin, ALWAYS_TO_WIN_CARD};
use crate::subgoal::setter::{GoalSetter, END_FIRST_HAND_MADE_CARD, PROPOSERS_AS_BEFORE_CARD};
use crate::subgoal::setters::end_first_hand_made::EndFirstHandMade;
use crate::subgoal::setters::proposers_as_before::ProposersAsBefore;
use crate::subgoal::againsts::end_and_exchange::{EndAndExchange, END_AND_EXCHANGE_CARD};
use crate::subgoal::againsts::negamax::{NegamaxAgainst, NEGAMAX_CARD};
use crate::subgoal::againsts::same_decision::{SameDecision, SAME_DECISION_CARD};
use crate::subgoal::searchers::by_bounds::{BoundsSearcher, BY_BOUNDS_CARD};
use crate::subgoal::searchers::first_proof::{FirstProofSearcher, FIRST_PROOF_CARD};
use crate::subgoal::searchers::proof_number::{ProofNumberSearcher, PROOF_NUMBER_CARD};
use crate::subgoal::shell::{ByUnits, Gathering, KindCard, Proposers, Worth, BY_UNITS_CARD};
use crate::subgoal::{GainChanceOverMoves, Hopeful, Priority, Stretching, GAIN_CHANCE_OVER_MOVES_CARD, HOPEFUL_CARD};
use crate::ledger::Judge;
use cs_game::placed::Placed;
use cs_game::Game;

/// The ten doors of a decision, in the order the table lists them (PLAN 79.105: `against` is the eighth; PLAN 79.116: `aim` is the ninth, read by the proposers; PLAN 79.117: `setter` is the tenth, asked where the loop asked the proposers).
pub const DOORS: [&str; 10] = ["worth", "certainty", "proposer", "chance", "priority", "searcher", "decider", "against", "aim", "setter"];

/// The names of the kept assemblies.
pub const KEPT: [&str; 7] = ["main", "with_stake_times_weight", "with_proof_number", "with_negamax", "before_79_105", "before_79_103", "sequence"];

/// The card of every kept kind, door by door (the one list the table and `Assembly::with` read).
pub fn all_cards() -> Vec<KindCard> {
    let list = vec![BY_UNITS_CARD, NOT_COUNTED_CARD, BY_MEAN_SHIFT_CARD, TARGETS_BY_GAIN_CARD, END_INSTANCES_CARD, SAME_BUT_NEARER_CARD, HOPEFUL_CARD, GAIN_CHANCE_OVER_MOVES_CARD, STAKE_TIMES_WEIGHT_CARD, BY_BOUNDS_CARD, FIRST_PROOF_CARD, PROOF_NUMBER_CARD, BY_OUTCOMES_CARD, END_AND_EXCHANGE_CARD, SAME_DECISION_CARD, NEGAMAX_CARD, ALWAYS_TO_WIN_CARD, PROPOSERS_AS_BEFORE_CARD, END_FIRST_HAND_MADE_CARD];
    let mut out: Vec<KindCard> = vec![];
    for door in DOORS { out.extend(list.iter().filter(|c| c.door == door).copied()); }
    out
}

/// The cards of one door.
fn cards_of(door: &str) -> Vec<KindCard> { all_cards().into_iter().filter(|c| c.door == door).collect() }

/// How the doc `docs/KINDS.md` begins: how it is made.
const HEAD: &str = "# KINDS.md -- the table of kinds\n\nThis file is made by a command from the cards the kinds carry in code, never written by hand: `cargo run --offline --release -p cs_decision --example compare_print -- cards > docs/KINDS.md`. `scripts/check_analysis_one_design.py` fails when the file differs from that print.\nOne row for each kind: its door, its standing (used, reference, rejected, candidate), what it is for, why it stands as it does, and where its evidence is printed (`none yet` where no program has printed any). SYSTEM_SPEC 11, block \"The pieces of a decision are building blocks\"; ledger row 108.\n\n";

/// The table of the cards, in markdown.
pub fn cards_table() -> String {
    let cell = |t: &str, none: &str| if t.is_empty() { none.to_string() } else { t.replace('|', "/") };
    let mut s = String::from("| door | kind | standing | why | reason | evidence |\n|---|---|---|---|---|---|\n");
    for c in all_cards() { s.push_str(&format!("| {} | {} | {} | {} | {} | {} |\n", c.door, c.name, c.standing.word(), cell(c.why, "-"), cell(c.reason, "-"), cell(c.evidence, "none yet"))); }
    s
}

/// `docs/KINDS.md` as a whole: the head and the table.
pub fn cards_doc() -> String { format!("{HEAD}{}", cards_table()) }

/// ONE KIND FOR EACH DOOR, by name (see the head).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assembly { name: String, worth: &'static str, certainty: &'static str, proposers: Vec<&'static str>, chance: &'static str, priority: &'static str, searcher: &'static str, decider: &'static str, against: &'static str, aim: &'static str, setter: &'static str }

impl Assembly {
    /// A kept assembly by name: `main` or `before_79_103`.
    pub fn named(name: &str) -> Option<Assembly> {
        let main = Assembly { name: "main".into(), worth: "by_units", certainty: "not_counted", proposers: vec!["targets_by_gain", "end_instances", "same_but_nearer"], chance: "hopeful", priority: "gain_chance_over_moves", searcher: "by_bounds", decider: "by_outcomes", against: "same_decision", aim: "always_to_win", setter: "proposers_as_before" };
        match name {
            "main" => Some(main),
            // PLAN 79.108 (amended at the merge): the order of row 105 as an assembly of its own, a CANDIDATE
            "with_stake_times_weight" => Some(Assembly { name: "with_stake_times_weight".into(), priority: "stake_times_weight", ..main }),
            // PLAN 79.109: the end of the game read by proof-number search over a table of positions, as an assembly of its own, a CANDIDATE
            "with_proof_number" => Some(Assembly { name: "with_proof_number".into(), searcher: "proof_number", ..main }),
            // PLAN 79.111: the other side read as alpha-beta in the negamax form with a table, deepening and quiescence, as an assembly of its own, a CANDIDATE
            "with_negamax" => Some(Assembly { name: "with_negamax".into(), against: "negamax", ..main }),
            "before_79_105" => Some(Assembly { name: "before_79_105".into(), against: "end_and_exchange", ..main }),
            "before_79_103" => Some(Assembly { name: "before_79_103".into(), searcher: "first_proof", against: "end_and_exchange", ..main }),
            // PLAN 79.117: `main` with the door `setter` by the hand-made kind that sets the end first; the rule of committing is the loop's and runs where a setter gives a sequence that works; a CANDIDATE
            "sequence" => Some(Assembly { name: "sequence".into(), setter: "end_first_hand_made", ..main }),
            _ => None,
        }
    }
    /// The names kept.
    pub fn names() -> [&'static str; 7] { KEPT }
    /// What a decision runs.
    pub fn main() -> Assembly { Assembly::named("main").expect("main is kept") }
    /// The kept assembly of a name, or the error that lists the names kept.
    pub fn named_or_err(name: &str) -> Result<Assembly, String> { Assembly::named(name).ok_or_else(|| format!("unknown assembly `{name}`; the assemblies kept are: {}", KEPT.join(", "))) }
    pub fn name(&self) -> &str { &self.name }
    /// The kind named for a door (the proposers as a comma list), None for a door that does not exist.
    pub fn kind_of(&self, door: &str) -> Option<String> {
        Some(match door { "worth" => self.worth.into(), "certainty" => self.certainty.into(), "proposer" => self.proposers.join(","), "chance" => self.chance.into(), "priority" => self.priority.into(), "searcher" => self.searcher.into(), "decider" => self.decider.into(), "against" => self.against.into(), "aim" => self.aim.into(), "setter" => self.setter.into(), _ => return None })
    }
    /// The assembly in one line: the kind of each door.
    pub fn describe(&self) -> String { format!("{} [{}]", self.name, DOORS.iter().map(|d| format!("{d}={}", self.kind_of(d).unwrap_or_default())).collect::<Vec<_>>().join(" ")) }
    /// The doors on which this assembly and another name different kinds.
    pub fn differing_doors(&self, other: &Assembly) -> Vec<&'static str> { DOORS.iter().copied().filter(|d| self.kind_of(d) != other.kind_of(d)).collect() }
    /// A copy with ONE door changed. The door `proposer` takes a comma list. An error says what is wrong and lists the names known.
    pub fn with(&self, door: &str, kind: &str) -> Result<Assembly, String> {
        if !DOORS.contains(&door) { return Err(format!("unknown door `{door}`; the doors are: {}", DOORS.join(", "))); }
        let known = cards_of(door);
        let names = known.iter().map(|c| c.name).collect::<Vec<_>>().join(", ");
        let find = |k: &str| known.iter().find(|c| c.name == k).map(|c| c.name).ok_or_else(|| format!("unknown kind `{k}` for the door `{door}`; the kinds known are: {names}"));
        let mut a = self.clone();
        match door {
            "proposer" => {
                let list: Result<Vec<&'static str>, String> = kind.split(',').map(|k| find(k.trim())).collect();
                a.proposers = list?;
            }
            _ => {
                let name = find(kind)?;
                // a kind that is kept but that no decision reads is refused, with the reason
                if name == BY_MEAN_SHIFT_CARD.name { return Err(format!("the kind `{name}` is kept for the door `{door}` but not wired: no decision reads the door of our own uncertainty yet (its card says why)")); }
                match door { "worth" => a.worth = name, "certainty" => a.certainty = name, "chance" => a.chance = name, "priority" => a.priority = name, "searcher" => a.searcher = name, "decider" => a.decider = name, "against" => a.against = name, "aim" => a.aim = name, "setter" => a.setter = name, _ => unreachable!("the door was validated") }
            }
        }
        a.name = format!("{}+{door}={kind}", self.name);
        Ok(a)
    }
    /// The worth this assembly names, made from the table the caller holds (the fitted table is data a driver supplies: a record text, see `ByUnits::from_record`). An error says why a table is not read.
    pub fn worth_of<G: Game>(&self, table: &str) -> Result<Box<dyn Worth<G>>, String> {
        match self.worth {
            "by_units" => Ok(Box::new(ByUnits::from_record(table).map_err(|e| e.0)?)),
            other => unreachable!("the worth `{other}` was validated by `with`"),
        }
    }
    /// PLAN 79.108: THE KIND BEHIND THE DOOR `priority`, made (the one place it is made; `roots::decide_through_assembly` calls it before the context that holds it). `worth`: the name of the worth the decision runs with (a certainty is counted for one worth). The certainty it reads is the one the door `certainty` names.
    pub fn priority(&self, worth: &'static str) -> Box<dyn Priority> {
        match self.priority {
            "gain_chance_over_moves" => Box::new(GainChanceOverMoves { chance: &Hopeful }),
            "stake_times_weight" => match self.certainty {
                "not_counted" => Box::new(StakeTimesWeight { chance: &Hopeful, certainty: &NotCounted, worth }),
                other => unreachable!("the certainty `{other}` was validated by `with`"),
            },
            other => unreachable!("the priority `{other}` was validated by `with`"),
        }
    }
    /// PLAN 79.116: THE KIND BEHIND THE DOOR `aim`, made (the one place it is made; the callers that make the decision's context give it to `Cx::new`, and the proposers read it through `Cx::aim`). One kind, to win.
    pub fn aim(&self) -> Box<dyn Aim> {
        match self.aim {
            "always_to_win" => Box::new(AlwaysToWin),
            other => unreachable!("the aim `{other}` was validated by `with`"),
        }
    }
    /// The name of the worth this assembly names (the worth object a driver supplies must carry it).
    pub fn worth_name(&self) -> &'static str { self.worth }

    /// THE ONE PLACE THAT MAKES THE KINDS an assembly names (see the head): the proposers in the order named, the searcher, the decider. The worth, the certainty, the chance and the priority are named and validated; see the head for what reads them. `cx` is the decision's context the kinds read; `stretch` the driver's stretch (its pictures serve `same_but_nearer`); `gather` the switch of the gatherer.
    pub fn build<'d, 'g: 'd, 'p: 'd, G: Game + Placed, J: Judge>(&self, cx: &'d Cx<'d, G, J>, stretch: Option<&'d Stretching<'p, G::State>>, gather: Gathering<'g>) -> Doors<'d, 'p, G, J> {
        let pictures = stretch.map(|s| s.pictures);
        let list: Vec<Box<dyn crate::subgoal::shell::Proposer<'p, G, J> + 'd>> = self.proposers.iter().map(|n| -> Box<dyn crate::subgoal::shell::Proposer<'p, G, J> + 'd> {
            match *n {
                "targets_by_gain" => Box::new(TargetsByGain { cx }),
                "end_instances" => Box::new(EndInstances::roots(cx)),
                "same_but_nearer" => Box::new(SameButNearer::new(pictures)),
                other => unreachable!("the proposer `{other}` was validated by `with`"),
            }
        }).collect();
        let searcher: Box<dyn crate::subgoal::shell::Searcher<'p, G, J> + 'd> = match self.searcher {
            "by_bounds" => Box::new(BoundsSearcher::new(stretch, RootsReading::new(cx, true), gather)),
            "first_proof" => Box::new(FirstProofSearcher { record: None, stretch, roots: Some(RootsReading::new(cx, false)), gather }),
            "proof_number" => Box::new(ProofNumberSearcher::new(stretch, RootsReading::new(cx, true), gather)),
            other => unreachable!("the searcher `{other}` was validated by `with`"),
        };
        let decider: Box<dyn crate::subgoal::shell::Decider<G, J> + 'd> = match self.decider {
            "by_outcomes" => {
                // PLAN 79.105 (4): at the depth's end (`Limits::against_depth` 0) the question against a step is asked by the reference kind, whatever the assembly names, so that it does not call itself without end
                let against: Box<dyn crate::subgoal::shell::Against<G, J> + 'd> = match (self.against, cx.limits.against_depth) {
                    (_, 0) | ("end_and_exchange", _) => Box::new(EndAndExchange),
                    ("same_decision", _) => Box::new(SameDecision { assembly: self.clone() }),
                    ("negamax", _) => Box::new(NegamaxAgainst { assembly: self.clone() }),
                    (other, _) => unreachable!("the kind `{other}` of the door `against` was validated by `with`"),
                };
                Box::new(ByOutcomes::new(cx, against))
            }
            other => unreachable!("the decider `{other}` was validated by `with`"),
        };
        // PLAN 79.117: the kind behind the door `setter`, made here, the one place (the hand-made kind reads the decision's context and makes contexts of its own from the assembly)
        let setter: Box<dyn GoalSetter<'p, G, J> + 'd> = match self.setter {
            "proposers_as_before" => Box::new(ProposersAsBefore),
            "end_first_hand_made" => Box::new(EndFirstHandMade { cx, assembly: self.clone(), stretch }),
            other => unreachable!("the setter `{other}` was validated by `with`"),
        };
        Doors { proposer: Box::new(Proposers::new(list)), searcher, decider, setter }
    }
}
