//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS; ledger row 118; the sleep side). THE PRINT OF `docs/GATES.md`: the
//! table of the checks and of the profiles, made from the cards the checks carry in code (`gate::checks::cards`) and the profiles of the registry, never by hand.
//!   cd rust/engine && cargo run --offline --release -p cs_learn --example gates_print > ../../docs/GATES.md
//! It prints the doc and nothing else. `scripts/check_analysis_one_design.py` fails when `docs/GATES.md` differs from this print.
use cs_learn::gate::{checks, registry};

fn main() { print!("{}", registry::gates_doc(&checks::cards(), registry::PROFILES)); }
