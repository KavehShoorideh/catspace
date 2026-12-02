#!/bin/sh
# PLAN 79.66 part F: build the binding of THIS worktree into a private directory, never `maturin develop` (that would re-point the shared editable install).
# Usage: scripts/imagine_79_66_binding.sh [<private dir>]    default: artifacts/experiments/imagine_79_66/binding
# Result: <private dir>/cs_engine/ (the package of the installed binding with its compiled module replaced by this worktree's build).
# Use it by putting <private dir> first on PYTHONPATH, so `import cs_engine` finds it and not the shared install. The worktree's Cargo.lock is not changed (--offline --locked).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$ROOT/artifacts/experiments/imagine_79_66/binding}
TARGET="$DEST/target"
mkdir -p "$DEST/cs_engine"
cd "$ROOT/rust/engine"
PYO3_PYTHON="$ROOT/.venv/bin/python" RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" CARGO_TARGET_DIR="$TARGET" cargo build --release --offline --locked -p cs_engine
SO=$(ls "$TARGET"/release/libcs_engine.dylib "$TARGET"/release/libcs_engine.so 2>/dev/null | head -1)
cp "$SO" "$DEST/cs_engine/cs_engine.cpython-314-darwin.so"
printf 'from .cs_engine import *\n' > "$DEST/cs_engine/__init__.py"
echo "built: $DEST/cs_engine"
