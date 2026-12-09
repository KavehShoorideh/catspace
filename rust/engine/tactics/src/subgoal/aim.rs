//! PLAN 79.116, THE DOOR `aim` (SYSTEM_SPEC 11 block "Each side has its own goals, kept and rolled forward ...", point (4): "the aim of a side is a door ... ONE KIND NOW: to win ... other aims are not built and are not to be faked"; ledger row 114; piece: tactical reasoner, layer 4). Game-free.
//! INTERFACE (written before the body).
//!   TAKES    a side (`Role`).
//!   GIVES    `AimKind`: what the side is after. ONE kind is built, `ToWin`, and the enum holds no other: a second aim is a change of the enum and of every `match` on it, which is how the door is kept honest (a `match` with one arm today; the compiler lists the arms to write the day a kind is added).
//!   `trait Aim { fn of(&self, side: Role) -> AimKind; fn name(&self) -> &'static str; }`   the door. `AlwaysToWin` (`always_to_win`) is the one kind: the same aim for every side.
//!   `ALWAYS_TO_WIN_CARD`   its card (door `aim`), listed in `assembly::all_cards`; `Assembly::aim()` makes it from the name the assembly holds.
//!   WHO READS IT. The proposers of a side, where they make that side's goals: `roots::TargetsByGain::top` (the goals of both sides at a position) and `roots::Cx::end_proposal` (the end of the other side's leader, ours), through `Cx::aim` (the door the context holds); the instance of a side (`subgoal::instance`) holds the kind its side is after. With one kind a decision's answers are those it gave before the door existed.
//!   WHO SETS IT. Nothing yet: the planner of the overall strategy that would is not built (SYSTEM_SPEC 11, point (4)). The assembly names the one kind; `Instance::set_aim` is the door's other end.
//! NOT HERE: any second aim (a side that only wants the draw), any choice between aims, any reading of an aim by the search.
use crate::subgoal::shell::{KindCard, KindStanding};
use cs_game::Role;

/// What a side is after. One kind, to win (see the head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AimKind { ToWin }

impl AimKind {
    /// The kind in a word, for a print and a name.
    pub fn word(self) -> &'static str { match self { AimKind::ToWin => "to_win" } }
}

/// THE DOOR (see the head): the aim of a side.
pub trait Aim {
    /// What `side` is after.
    fn of(&self, side: Role) -> AimKind;
    /// The name an assembly gives the kind.
    fn name(&self) -> &'static str;
}

/// THE ONE KIND: every side is after the win.
#[derive(Debug, Clone, Copy, Default)]
pub struct AlwaysToWin;

/// The one value of the kind, for a context that holds a reference.
pub static ALWAYS_TO_WIN: AlwaysToWin = AlwaysToWin;

impl Aim for AlwaysToWin {
    fn of(&self, _side: Role) -> AimKind { AimKind::ToWin }
    fn name(&self) -> &'static str { "always_to_win" }
}

/// The card of the one kind (door `aim`): USED. The planner that would set another aim is not built.
pub const ALWAYS_TO_WIN_CARD: KindCard = KindCard { door: "aim", name: "always_to_win", why: "every side is after the win; the door exists so that a planner of the overall strategy may set another aim later (SYSTEM_SPEC 11, ledger row 114); no other kind is built and none is faked", standing: KindStanding::Used, reason: "", evidence: "" };
