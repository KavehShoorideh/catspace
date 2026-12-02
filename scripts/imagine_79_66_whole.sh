#!/bin/sh
# PLAN 79.66 part F: the measure of the whole (catspace.incubator.analyst.discovery.whole_79_16, the fixed program of ledger row 39) with the config abcd_need: the config abcd with the wake's door on for the plain imagining (a stand-in), the six candidates given.
# Needs, before it runs (all untracked, read only): the binding built into a private directory by scripts/imagine_79_66_binding.sh (it is put FIRST on PYTHONPATH so `import cs_engine` finds it and not the shared install), the frames file written by `scripts/imagine_79_66_print.py frames`,
# the setup links of the brief (.venv, lean/ideas/.lake, assets/tablebases), LCP_DATA pointing at the main checkout's data, and the record of worths and the table the program reads from the main checkout (artifacts/experiments/ladder_78_76/human_78_59/record.json).
# Usage:
#   scripts/imagine_79_66_whole.sh smoke                      a few games (2 pairs, 2 workers, tag smoke_79_66): shows that it runs and that the log holds needs; no clock to be quoted
#   scripts/imagine_79_66_whole.sh sanity [<tag>] [<pairs>]   the one scale of equal wall for abcd_need at 0.2 s (the old player is given that scale of the clock)
#   scripts/imagine_79_66_whole.sh judge  <A|B> [<tag>] [<pairs>]   the match of abcd_need against the old player at equal wall, set A or B (the program's own early stop)
# THE TIMED RUN (the main agent's, on a quiet machine, at the merge): sanity then judge on both sets, and the same two judges for the config abcd as the control, each in its own process, one at a time:
#   scripts/imagine_79_66_whole.sh sanity timed 100 ; scripts/imagine_79_66_whole.sh judge A timed 100 ; scripts/imagine_79_66_whole.sh judge B timed 100
# IMAGINE_79_66_SHARE (default 0.15) is the share of a decision's clock the door may take.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAIN=${MAIN_CHECKOUT:-/Users/kav/code/remote/github/catspace}
export PYTHONPATH="$ROOT/artifacts/experiments/imagine_79_66/binding:$ROOT"
export LCP_DATA="${LCP_DATA:-$MAIN/data}"
export PYTHONHASHSEED=0
export IMAGINE_79_66_STRICT="${IMAGINE_79_66_STRICT:-1}"   # 1: the strict rule of the door (default); 0: the first version, for the comparison
export IMAGINE_79_66_FRAMES="${IMAGINE_79_66_FRAMES:-$ROOT/artifacts/experiments/imagine_79_66/frames.json}"
cd "$ROOT"
mode=$1
case "$mode" in
  smoke)  exec .venv/bin/python -m catspace.incubator.analyst.discovery.whole_79_16 sanity --config abcd_need --seconds 0.2 --pairs 2 --workers 2 --tag "${2:-smoke_79_66}" ;;
  sanity) exec .venv/bin/python -m catspace.incubator.analyst.discovery.whole_79_16 sanity --config abcd_need --seconds 0.2 --pairs "${3:-100}" --tag "${2:-timed}" ;;
  judge)  exec .venv/bin/python -m catspace.incubator.analyst.discovery.whole_79_16 judge --config abcd_need --set "$2" --seconds 0.2 --pairs "${4:-100}" --tag "${3:-timed}" ;;
  *) echo "usage: $0 smoke | sanity [tag] [pairs] | judge A|B [tag] [pairs]"; exit 2 ;;
esac
