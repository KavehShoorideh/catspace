# GATES.md -- the table of the checks of the gate

This file is made by a command from the cards the checks carry in code and from the profiles of the registry (`cs_learn::gate::registry`), never written by hand: from `rust/engine`, `cargo run --offline --release -p cs_learn --example gates_print > ../../docs/GATES.md`. `scripts/check_analysis_one_design.py` fails when the file differs from that print.
The checks: one row for each check, with its state (advisory: it runs, its answer is recorded, it decides nothing; gating: a failure refuses; retired: it is not asked), what asking it costs, the failure it guards against, where it comes from, the reasons it may fail with, why it stands in its state, and the first 12 hex of its hash (the hash of its own source file: mending a check expires only the answers it gave). The profiles: one row for each named assembly of checks, with whether it is the full one (only a keep under the full profile gives the standing that play may read), the first 12 hex of its hash, the checks it asks in the order asked (cheapest first), and each check it leaves out with the reason. SYSTEM_SPEC 9, block "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS; ledger row 118.

## The checks

| check | state | cost | guards against | source | fails with | why in that state | hash |
|---|---|---|---|---|---|---|---|
| none is registered yet | - | - | - | - | - | - | - |

## The profiles

| profile | full | hash | checks, in the order asked | left out, with the reason | why |
|---|---|---|---|---|---|
| core | yes | 4ea509c11b97 | runs (no card), two_instances (no card), not_a_repeat (no card), gain (no card) | hard_claim: not built; cost_at_equal_seconds: not built; survives_another_split: not built; name_reading: not built | the first build (SYSTEM_SPEC 9, THE BUILD): the four gating checks of the core, cheapest first; the only profile, so the full one |
