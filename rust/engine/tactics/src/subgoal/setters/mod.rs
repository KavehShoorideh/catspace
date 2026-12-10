//! PLAN 79.117: THE KINDS OF THE DOOR `setter` (`setter::GoalSetter`; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115). One file for each kind, each with a head comment that says why it is or is not the one used.
//!   `proposers_as_before::ProposersAsBefore`   the one used: the proposers that exist, each proposal a sequence of one segment; the decision's answers are what they were.
//!   `end_first_hand_made::EndFirstHandMade`    a CANDIDATE, HAND-MADE: the end against the other side's leader, the units of theirs in its way taken away first.
//! The kind is made in ONE place, `assembly::Assembly::build`.
pub mod end_first_hand_made;
pub mod proposers_as_before;
