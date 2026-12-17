//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 141 to 145; piece: the working space, a decision by a controller over a table of items).
//! Game-free: this crate reads only the `Game` trait and names no object of any game. It does not depend on the learning; the learning fits an estimate and hands it in through the door.
//! Stage W (ledger row 145): the bodies behind the doors: `table`, `controller::decide`, `clock::EvenShare`, `aim::ToWin`, `kinds::{by_order, ends, Both}`, `record::record`.
//! Stage S2b (ledger rows 147, 150): an item may be found under one first move (`Item::under`); the producer `kinds::after_each::AfterEachMove`.
pub mod aim;
pub mod clock;
pub mod controller;
pub mod doors;
pub mod stake;
pub mod kinds;
pub mod limits;
pub mod record;
pub mod table;
pub use controller::decide;
pub use doors::*;
pub use limits::Limits;
