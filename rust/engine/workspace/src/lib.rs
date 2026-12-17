//! PLAN 88 (SYSTEM_SPEC 11, the blocks on the working space; ledger rows 141 to 145; piece: the working space, a decision by a controller over a table of items).
//! Game-free: this crate reads only the `Game` trait and names no object of any game. It does not depend on the learning; the learning fits an estimate and hands it in through the door.
//! Stage W (ledger row 145): the bodies behind the doors: `table`, `controller::decide`, `clock::EvenShare`, `aim::ToWin`, `kinds::{by_order, ends, Both}`, `record::record`.
//! Stage S2b (ledger rows 147, 150): an item may be found under one first move (`Item::under`); the producer `kinds::after_each::AfterEachMove`.
//! Stage S2c (ledger row 147): `controller::fill` is public, so that the learning, which steps the producers on after a decision (`decide` takes `&mut Parts`
//! and leaves them usable), fills an item it adds by the controller's own function; `Item` and `Table` are copied by impls written out (the derive asked the game
//! itself to be `Clone`), so the learning can finish a copy of a decision's table.
//! The repair of the unread column (plan 88; SYSTEM_SPEC 11): the door `Unread` and its kinds (`unread::{WorstUnread, NothingUnread}`); a producer says under which
//! moves it has not finished reading (`Producer::unread`) and is stepped under one move (`Producer::step_under`); the controller reads under the held move and the
//! contenders (B*'s two strategies) before it may stop by separation; `Decision::unread` and the record say what was left unread.
//! Stage S8 (a stake is proven by a goal that names it): the door `Levels` (`Level`, and the goal door `Goal` moved to `doors`); the producers by levels
//! `kinds::levels::{AfterEachMoveByLevels, ByOrderByLevels}`, whose items carry the stake of the level proven; `fill` keeps a stake the producer set; the kind
//! `WorstUnread` also gives, for our own producer unread, a standing for us behind the high; `InItsOwnDecision` says what the producer it wraps says of its side,
//! its unread moves and its reading under one move.
pub mod aim;
pub mod clock;
pub mod controller;
pub mod doors;
pub mod stake;
pub mod kinds;
pub mod limits;
pub mod record;
pub mod table;
pub mod unread;
pub use controller::{decide, fill};
pub use doors::*;
pub use limits::Limits;
