"""PLAN 79.78 STEP 6 adds the checks of the one heap (the search for a stretch is in the arena's heap; no depth-first search, table or fuse; one Priority, one Chance, no analyse_with; the limits in one file). PLAN 79.77 STEP 7 adds the checks of the distance to a picture. PLAN 79.76 STEP 7 adds the checks of the drop (below, "the drop"). PLAN 79.75 STEP 6 (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"; ledger row 82): the second copies gone, shown by a script that prints.
Run from the repo root: python scripts/check_analysis_one_design.py   (prints every check; exit 1 if one fails). Reads source text only.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAC = ROOT / "rust/engine/tactics/src"
# the analysis: the one module, the walk, the makers, their helpers
FILES = sorted((TAC / "subgoal").glob("*.rs")) + [TAC / n for n in ("plantree.rs", "drive.rs", "roots.rs", "endpicture.rs", "region.rs", "progress.rs")]
failed = []


def code_lines(p):
    """The lines of a file that are not comments."""
    return [(i + 1, l) for i, l in enumerate(p.read_text().splitlines()) if not l.lstrip().startswith("//")]


def check(name, ok, detail):
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        failed.append(name)


# one heap
heaps = [(p.name, n) for p in FILES for n, l in code_lines(p) if "BinaryHeap::new(" in l]
check("one BinaryHeap in the whole analysis", len(heaps) == 1, f"{len(heaps)} constructed: {heaps}")

# one goal form
goal_types = [(p.name, n, l.strip()[:80]) for p in FILES for n, l in code_lines(p) if re.search(r"\b(struct|enum)\s+\w*Goal\w*\b", l) and not re.search(r"\b(struct|enum)\s+(Driving|Ahead)\b", l)]
check("one goal form beside nothing", len(goal_types) == 1 and "struct Goal" in goal_types[0][2], f"{goal_types}")
fields = [l for p in [TAC / "subgoal/mod.rs"] for n, l in code_lines(p) if re.search(r"pub struct Goal \{", l)]
check("Goal has side and says and no other field (PLAN 79.93: no stake: what a goal gives is the outcomes of the state it is had in)", bool(fields) and fields[0].count(":") == 2, fields[0].strip() if fields else "none")

# no second copies by name (words in code and comments alike: a name left in a comment is a trace)
for word in ["joint", "plan_drive", "Record", "records", "Line", "depth_first", "DepthFirst", "depth-first"]:
    hits = [(p.name, n) for p in FILES for n, l in enumerate(p.read_text().splitlines(), 1) if re.search(r"\b" + re.escape(word) + r"\b", l)]
    check(f"no `{word}` in the analysis", not hits, f"{len(hits)} hits {hits[:4]}")
for gone in ["joint.rs", "analysis.rs", "subgoal.rs"]:
    check(f"{gone} is removed", not (TAC / gone).exists(), "absent" if not (TAC / gone).exists() else "PRESENT")

# the makers return goals; drive uses region
drive = (TAC / "drive.rs").read_text()
check("drive calls region", "use crate::region::{region" in drive and "region(g, &sf, here, 1, judge)" in drive, "use and call found" if "region(g, &sf, here, 1, judge)" in drive else "no call")
mk = {p: [l for n, l in code_lines(TAC / p) if re.search(r"BinaryHeap|fn plan_|fn expand|fn analyse_goal", l)] for p in ("endpicture.rs", "drive.rs", "roots.rs")}
check("the makers plan nothing (no heap, no planner function)", all(not v for v in mk.values()), str(mk))
pt = [l.strip()[:90] for n, l in code_lines(TAC / "plantree.rs") if re.search(r"BinaryHeap|fn means_lazy|fn defects", l)]
check("plantree only walks", not pt, str(pt))

# no caller of the superseded files from the module
sup = ["ladder", "endgoal", "cutread", "endchain", "carried", "imagine"]
calls = [(p.name, n, l.strip()[:80]) for p in FILES for n, l in code_lines(p) if re.search(r"crate::(" + "|".join(sup) + r")\b|cs_tactics::(" + "|".join(sup) + r")\b", l)]
check("no caller of ladder, endgoal, cutread, endchain, carried, imagine", not calls, str(calls))

# one reading of a row: the entry point of layer 1's rows is `index_of`, defined once
idx = [(p.name, n) for p in FILES for n, l in code_lines(p) if re.search(r"\bfn index_of\b", l)]
check("index_of is defined once", len(idx) == 1, str(idx))
bf = {p.name: sum(1 for n, l in code_lines(p) if "bearing_from(" in l) for p in FILES}
print("INFO uses of Placed::bearing_from by file (asked only for what WOULD be from another place, and by the exchange):", {k: v for k, v in bf.items() if v})
shapes = [(p.name, n) for p in FILES for n, l in code_lines(p) if re.search(r"\bfn (row_holds|holds_now|would_hold|row_true)\b", l)]
print("INFO functions that read whether a row holds:", shapes)

# a goal reads no row of its own, depends on its children: the goal entry's pattern in entries.rs
ent = (TAC / "subgoal/entries.rs").read_text()
check("a goal entry is settled with dependencies on its means and parts", "deps.extend(s.parts" in ent and "mem.replace(eg" in ent, "settle writes them")

sl = [l for n, l in code_lines(TAC / "subgoal/stretch.rs")]
# PLAN 79.79 (7): an entry's read set is what it asked, recorded by the memory's reader; none written by hand; no whole relation read by an entry; the stretch asks the memory, not the generator
asked_src = (TAC / "subgoal/asked.rs").read_text()
ent_code = [l for n, l in code_lines(TAC / "subgoal/entries.rs")]
hand = [l.strip()[:90] for l in ent_code if re.search(r"block_set|place_lits|targets_of|fn means_entry|fn defect_entry|goal_entry|Lit::pos\(", l) and '"with"' not in l]
check("no read set is written by hand in entries.rs (the pattern of an entry is its name and the reader's record)", not hand and any("named_entry(" in l for l in ent_code), f"{hand}")
whole = [(p.name, n, l.strip()[:80]) for p in FILES for n, l in code_lines(p) if p.name not in ("asked.rs", "kept.rs") and re.search(r"\.wide\(|\.wide_note\(|idx\.rows\(|index\.rows\(", l)]
check("no entry of the module reads a whole relation or a whole side outside asked.rs (the wide read is the reader's, counted); PLAN 79.92: the one exception is the kept imagined end's wide read in kept.rs (step one of its two, checked below)", not whole, str(whole))
wides = [n for n, l in code_lines(TAC / "subgoal/asked.rs") if "wide_note(" in l or ".wide(" in l]
check("the wide call that remains is ONE, in asked.rs (`side_units`: the units of the side, asked by the list of means of a goal), with its cause named", len(wides) == 1 and "CAUSE_OWN_UNITS" in asked_src, f"lines {wides}")
sidecalls = [(p.name, n) for p in FILES for n, l in code_lines(p) if "side_units(" in l and p.name != "asked.rs"]
check("`side_units` is asked only inside the generator of the list of means (reading.rs `means_gen`)", all(f == "reading.rs" for f, n in sidecalls) and sidecalls, str(sidecalls))
stretch_gen = [(n, l.strip()[:80]) for n, l in code_lines(TAC / "subgoal/stretch.rs") if re.search(r"means_lazy|means_asked|stops_lazy|means_gen", l)]
check("the stretch calls the means generator only through the memory's entries (`means_at`)", not stretch_gen and any("means_at(" in l for l in sl), str(stretch_gen))
gen_calls = [(p.name, n) for p in FILES for n, l in code_lines(p) if re.search(r"\bmeans_lazy\(|\bmeans_asked\(", l) and "fn " not in l]
print("INFO calls of the means generator by file (the arena's far means, which the memory does not keep, and the other side's replies stand; the entries' list reads through the reader):", gen_calls)
cache = [(p.name, n, l.strip()[:90]) for p in FILES for n, l in code_lines(p) if re.search(r"cache\s*:\s*RefCell<HashMap", l)]
print("INFO a private cache of a goal's answer STILL STANDS (the candidates of a goal, memoised until the arena changes, one analysis long, not across positions; the memory carries the entries across positions):", cache)
# PLAN 79.76 (7), as PLAN 79.78 stands: the stretch is INSIDE the one module and plans no second way
drop = TAC / "subgoal/drop.rs"
stretch = TAC / "subgoal/stretch.rs"
dl = [l for n, l in code_lines(drop)]
sl = [l for n, l in code_lines(stretch)]
check("the drop lives in the one module (its types in drop.rs, its search in stretch.rs)", drop.exists() and stretch.exists() and drop.parent.name == "subgoal" and stretch.parent.name == "subgoal", f"{drop.relative_to(ROOT)}, {stretch.relative_to(ROOT)}")
check("the stretch has no heap or queue of its own (its items are pushed into the arena's by `push_item`)", not any(re.search(r"BinaryHeap|BTreeMap<.*Key|VecDeque|PriorityQueue", l) for l in sl + dl) and any("push_item(" in l for l in sl), "none found; push_item called")
check("the stretch asks the memory: step, back, round_of, would_mark, target_of, set_target", all(any(w in l for l in sl) for w in ("mem.step(", "mem.back(", "round_of(", "would_mark(", "target_of(", "set_target(")), "all six called")
check("no second history: the stretch keeps no list of visited positions of its own (the loop is the memory's)", not any(re.search(r"\bvisited\b|\bseen\b|\bhistory\b", l) for l in sl), "none found")
check("the walk only asks the stretch (plantree has no search of its own)", not any("drop_search" in l or "Graph" in l for n, l in code_lines(TAC / "plantree.rs")) and any("plan_tree_stretch" in l for n, l in code_lines(TAC / "plantree.rs")), "plantree calls analyse only")
check("the makers return numbers and plan nothing in the stretch's sense", not any(re.search(r"drop_search|Probe|solve\(", l) for f in ("drive.rs", "endpicture.rs", "roots.rs") for n, l in code_lines(TAC / f)), "no call")
# PLAN 79.78 (6): the search is in the one heap
check("no `Graph`, `memo`, `by_key` in drop.rs", not any(re.search(r"\bGraph\b|\bmemo\b|\bby_key\b", l) for l in dl), "none found")
alltac = [(p.name, n, l) for p in sorted(TAC.rglob("*.rs")) for n, l in code_lines(p)]
check("no fuse on pictures in the driver (the pictures are items of the one heap, not tried in turn)", not any("PICTURE_TRIES" in l or "PICTURE_FUSE" in l for f in [ROOT / "rust/engine/decision/examples/subgoal_drive_print.rs", TAC / "drive.rs"] for n, l in code_lines(f)), "no PICTURE_TRIES, no PICTURE_FUSE")
imp = [(f, n) for f, n, l in alltac if re.search(r"\bimpl\b.*\bPriority for\b", l)]
check("PLAN 79.108: two kinds of `Priority` in the layer, one in mod.rs (`GainChanceOverMoves`, the reference) and one in order.rs (`StakeTimesWeight`, the candidate)", sorted(f for f, n in imp) == ["mod.rs", "order.rs"], str(imp))
prod = [(f, n) for f, n, l in alltac if f != "order.rs" and re.search(r"certainty\b.*\*|\*.*\bcertainty\b", l) and not l.lstrip().startswith("//") and "pub struct" not in l]
exp_def = [(f, n) for f, n, l in alltac if re.search(r"\bfn expected\(stake", l)]
check("PLAN 79.108: the product of the order (stake times weight times certainty) is written in order.rs only: `fn expected(stake, weight, certainty)` is defined once there and no other line multiplies by a certainty", [f for f, n in exp_def] == ["order.rs"] and not prod, str((exp_def, prod)))
imc = [(f, n) for f, n, l in alltac if re.search(r"\bimpl\b.*\bChance for\b", l)]
check("one implementation of `Chance` in the layer (Hopeful, the placeholder)", len(imc) == 1 and "Hopeful" in "".join(l for f, n, l in alltac if re.search(r"\bimpl\b.*\bChance for\b", l)), str(imc))
gone = [(f, n) for f, n, l in alltac if re.search(r"\banalyse_with\b|\bFewestOwnMoves\b|\bdrop_search\b", l)]
check("`analyse_with`, `FewestOwnMoves` and `drop_search` are gone", not gone, str(gone))
mem_words = [(p.name, n) for p in sorted((TAC / "subgoal").glob("*.rs")) for n, l in enumerate(p.read_text().splitlines(), 1) if re.search(r"\bmemo:|\bby_key:|\.by_key\b", l)]
check("no table of the stretch's nodes in the module (no `memo:`, no `by_key`)", not mem_words, str(mem_words))
# PLAN 79.78 (ledger row 87): the numbered limits are in one file
lim = TAC / "limits.rs"
check("the layer's numbers that bound work are in one file, limits.rs", lim.exists() and all(re.search(r"\b" + w + r"\b", lim.read_text()) for w in ("ASSIGN_FUSE", "CAND_KEEP", "AND_KEEP", "STRETCH_DEPTH", "STRETCH_NODES", "PICTURE_ASSIGN_FUSE", "DEFAULT_NODES")), "named there")
elsewhere = [(f, n) for f, n, l in alltac if f != "limits.rs" and re.search(r"\bconst\s+(ASSIGN_FUSE|CAND_KEEP|AND_KEEP|PICTURE_FUSE|STRETCH_DEPTH|STRETCH_NODES|DEFAULT_NODES)\b", l)]
check("no limit is defined a second time outside limits.rs", not elsewhere, str(elsewhere))
envs = [(f, n) for f, n, l in alltac if "env::var" in l]
check("no limit is read from the environment in the layer", not envs, str(envs))
# PLAN 79.77 (7): the distance to a picture is read through the owners
dr = [l for n, l in code_lines(TAC / "drive.rs")]
asg = [(p.name, n) for p in FILES for n, l in code_lines(p) if re.search(r"\bfn (assign|assign_stops|clash)\b", l)]
check("one assignment of units to stops in the layer (the arena's `assign`, `assign_stops`, `clash`; none in drive.rs)", sorted({x[0] for x in asg}) == ["arena.rs"] and len(asg) == 3, str(asg))
check("picture_far gives the units to stops by the arena's assign_stops and reads the means by stops_lazy", any("assign_stops(" in l for l in dr) and any("stops_lazy(" in l for l in dr), "both called in drive.rs")
check("picture_far calls region and step_distance (no second region or distance function)", any("region_with(" in l for l in dr) and sum("step_distance(" in l for l in dr) >= 2 and not any(re.search(r"\bfn (region|step_distance|bfs|distance)\b", l) for l in dr), "called, none defined in drive.rs")
check("the held picture is asked of the memory (target_of, set_target under the root's key)", any("mem.target_of(&held_key" in l for l in dr) and any("mem.set_target(&held_key" in l for l in dr), "held_key read and set")
check("no history beside the working memory for the held picture (no static, no thread_local, no RefCell in drive.rs)", not any(re.search(r"\bstatic mut\b|thread_local|RefCell|lazy_static", l) for l in dr), "none found")
# PLAN 79.81 (6): the test of a game that ends without our win is in ONE function, called by the plan, the stretch and the hold; no numbered patience in the walk
defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn ends_without_our_win\b", l)]
check("`ends_without_our_win` is defined once, in reading.rs", len(defs) == 1 and defs[0][0] == "reading.rs", str(defs))
calls81 = {f: sum(1 for f2, n, l in alltac if f2 == f and "ends_without_our_win(" in l and "fn ends_without_our_win" not in l) for f in ("reading.rs", "stretch.rs", "arena.rs")}
check("it is called for a step of a whole plan (reading.rs, the defects of a step; arena.rs, the first steps), of a stretch and of a hold (stretch.rs, the steps the hold chooses among)", all(v >= 1 for v in calls81.values()) and any("fn find_hold" in l for n, l in code_lines(TAC / "subgoal/stretch.rs")), str(calls81))
inline = [(f, n) for f, n, l in alltac if f in ("stretch.rs", "plantree.rs", "arena.rs") and re.search(r"moves\(&s1\)\.is_empty\(\)|reps\.is_empty\(\)", l)]
check("no second test of 'the other side has no move' in the stretch, the walk or the arena", not inline, str(inline))
holds = [(f, n) for f, n, l in alltac if re.search(r"\bfn find_hold\b", l)]
check("one function gives the holding step (stretch.rs), and the walk plays it as it plays a plan's first step (no hold logic in plantree.rs)", len(holds) == 1 and holds[0][0] == "stretch.rs" and not any(re.search(r"find_hold|fn hold", l) for n, l in code_lines(TAC / "plantree.rs")), str(holds))
pat = [(p.name, n, l.strip()[:80]) for p in FILES for n, l in enumerate(p.read_text().splitlines(), 1) if re.search(r"patience|PATIENCE", l)]
nums = [(n, l.strip()[:80]) for n, l in code_lines(TAC / "plantree.rs") if re.search(r"\bconst\s+\w+\s*:\s*(u32|u64|usize|i64|f64)\s*=", l)]
check("no numbered patience in the walk or the analysis (the line ends by the memory's spiral and the game's slack)", not pat and not nums, f"{pat} {nums}")
# PLAN 79.83: the floor of the end of the game for us is ONE function, asked by the arena (the end in one own move at the root) and by the stretch (the floor of a position on the stretch for the roots of the end); the search over our step and every reply is the stretch's and the mirror's alone
floor_defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn end_had\b", l)]
check("the floor of the end is one function (`end_had`, replies.rs)", len(floor_defs) == 1 and floor_defs[0][0] == "replies.rs", str(floor_defs))
floor_calls = sorted({f for f, n, l in alltac if "end_had(" in l and "fn end_had" not in l})
check("`end_had` is called by the decision (roots.rs: the chance of an end in one own move) and by the stretch (the floor of a position), and by no one else; the arena has no rule that answers an end first", floor_calls == ["roots.rs", "stretch.rs"], str(floor_calls))
unans = [(f, n) for f, n, l in alltac if re.search(r"\.all\(\|\w+\| \w+\.labels\.is_empty\(\)\)", l) and f not in ("replies.rs",)]
check("no second reading of 'no reply makes a row false' outside replies.rs (the floor's body)", not unans, str(unans))
reply_search = sorted({p.name for p in FILES for n, l in code_lines(p) if re.search(r"\b(?:self\.g|g|game)\.moves\(", l)})
check("no search over the other side's replies outside stretch.rs and replies.rs (reading.rs asks only whether the other side has a move at all)", set(reply_search) <= {"stretch.rs", "replies.rs", "reading.rs"} and all(("reading.rs" != f) or ("g.moves(after).is_empty()" in (TAC / "subgoal/reading.rs").read_text()) for f in reply_search), str(reply_search))
# PLAN 79.84: the floor of a gain is ONE function beside the floor of the end; the roots of every stake are made by ONE maker (the `Seat` of roots.rs); the memo of ways is the arena's alone
gain_defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn gain_kept\b", l)]
check("the floor of a gain is one function (`gain_kept`, replies.rs)", len(gain_defs) == 1 and gain_defs[0][0] == "replies.rs", str(gain_defs))
gain_calls = sorted({f for f, n, l in alltac if "gain_kept(" in l and "fn gain_kept" not in l and not l.strip().startswith("use ")})
check("`gain_kept` is called by the roots' stage (roots.rs) and by the floor of a taking (`gain_taken`, replies.rs, beside it) and by no one else", gain_calls == ["replies.rs", "roots.rs"], str(gain_calls))
# PLAN 79.86: the floor of a TAKING is one function beside the floor of a gain, asked by the stretch for a root of gain alone; the stretch for a root of gain is the one stretch search (the mode of `StretchRun`), no second search
taken_defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn gain_taken\b", l)]
check("the floor of a taking is one function (`gain_taken`, replies.rs)", len(taken_defs) == 1 and taken_defs[0][0] == "replies.rs", str(taken_defs))
taken_calls = sorted({f for f, n, l in alltac if "gain_taken(" in l and "fn gain_taken" not in l})
check("`gain_taken` is called by the stretch (the floor at the last own move of a stretch for a root of gain) and by no one else", taken_calls == ["stretch.rs"], str(taken_calls))
lost_defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn exchange_loss\b", l)]
lost_inline = [(f, n) for f, n, l in alltac if re.search(r"exchange\(.*\) > 0", l) and f in ("stretch.rs",)]
check("what our units lose by the exchange is read in ONE function (`exchange_loss`, replies.rs); `unit_lost` and the stretch's `lost_unit` only ask it", sum(1 for f, n in lost_defs if f == "replies.rs") == 1 and not lost_inline, f"{lost_defs} {lost_inline}")
gain_searches = [(f, n) for f, n, l in alltac if re.search(r"\bfn (gain_stretch|gain_search|gain_walk)\b|BinaryHeap", l) and f != "arena.rs"]
check("no second search, heap or walk for a gain: the stretch for a root of gain is the stretch's own mode (`StretchRun::gain`), asked through `Stretching::gain_at`", not gain_searches and any("pub gain: bool" in l for l in sl) and any("gain_at" in l for l in sl), str(gain_searches))
stage_made = sorted({f for f, n, l in alltac if re.search(r"\bfn gain_read\b", l)})
check("the stretch for a root of gain is asked from one place (`Seat::gain_read`, roots.rs), whose roots and whose gains on offer are the Seat's own (`their_roots`, `gains_on_offer`)", stage_made == ["roots.rs"] and any("fn their_units" in l for n, l in code_lines(TAC / "roots.rs")), str(stage_made))
makers = [(f, n) for f, n, l in alltac if re.search(r"\bfn (own_leader|leader_root|worths_down)\b|\bfn worth\(&self, w: i64\)", l)]
check("the roots of the stakes below the end are made by one maker, the Seat of roots.rs (own_leader, leader_root, worth, worths_down defined once, there)", sorted(f for f, _ in makers) == ["roots.rs"] * 4, str(makers))
rootmade = sorted({f for f, n, l in alltac if re.search(r"\bRoot \{ why:", l)})
check("a `Root` is made only in roots.rs", rootmade == ["roots.rs"], str(rootmade))
memo = sorted({f for f, n, l in alltac if re.search(r"RefCell<HashMap<usize, Vec<Cand>>>", l)})
forget = [(f, n) for f, n, l in alltac if re.search(r"\bfn forget_above\b", l)]
check("the memo of ways is held and dropped by the arena alone (one memo, one place that drops it)", memo == ["arena.rs"] and len(forget) == 1 and forget[0][0] == "arena.rs", f"{memo} {forget}")
# PLAN 79.87: the exchange at a stop of a step is read in ONE place that takes what the step took (`lost_at`, reading.rs); the stage's floors are ranked by one net gain made of `exchange_loss` (roots.rs asks it, no second function of it)
lost_at_defs = [(f, n, l) for f, n, l in alltac if re.search(r"\bfn lost_at\b", l) and f == "reading.rs"]
check("the exchange at the stop of a step is read in ONE function that is given what the step took (`lost_at(..., took, ...)`, reading.rs)", len(lost_at_defs) == 1 and lost_at_defs[0][0] == "reading.rs" and "took: i64" in lost_at_defs[0][2], str([(f, n) for f, n, _ in lost_at_defs]))
exch_calls = sorted({f for f, n, l in alltac if re.search(r"(?<![\w:.])exchange\(", l) and "fn exchange" not in l})
check("no second function of the exchange in the analysis: `exchange` is `arrival::exchange` (arrival.rs) and every other file only calls it", not any(re.search(r"\bfn exchange\b", l) for f, n, l in alltac if f != "arrival.rs"), str(exch_calls))
# PLAN 79.89 (SYSTEM_SPEC 11 "The answer comes out of the key"; ledger row 92): the three hand-written things are GONE and the answer is a comparison of keys
roots_src = (TAC / "roots.rs").read_text()
mod_src = (TAC / "subgoal/mod.rs").read_text()
check("no variant `Win` of the stake and no `Stake::Win` anywhere in the analysis", not any("Stake::Win" in l for f, n, l in alltac) and not any(re.search(r"pub enum Stake \{[^}]*\bWin\b", l) for f, n, l in alltac), "none found")
gone = [(f, n, w) for f, n, l in alltac for w in ("analyse_staged", "answer_of", "won_at_once", "win_stage", "read_stage", "threatened_after", "unanswered") if re.search(r"\b" + w + r"\b", l)]
check("no staged order, no stop rules per stage, no early break for the end in one own move (analyse_staged, answer_of, won_at_once, win_stage, read_stage, threatened_after, unanswered are gone)", not gone, str(gone[:4]))
stage_words = [(f, n) for f, n, l in alltac if f in ("roots.rs", "arena.rs", "mod.rs") and re.search(r"\bfn \w*stage\w*\b|\bstage\b", l)]
check("no function or word of a stage in the code of roots.rs, arena.rs or mod.rs (no function that orders roots by stage)", not stage_words, str(stage_words[:4]))
in_order = [(f, n) for f, n, l in alltac if f == "mod.rs" and re.search(r"for &?\w+ in &?order\b", l)]
check("`analyse` takes its plan from the root of greatest key (`root_key`), not from a list in its order", "root_key(" in mod_src and not in_order, str(in_order))
check("(PLAN 79.93: replaces the rule of the key) the answer of `decide` is the step of the greatest `score()` of its mixture, among equals the lesser loss, then the fewer single moves (`better`, `step_outcomes`); their end after a step is read (PLAN 79.105: asked of the door `against`, `against.against(cx, &after`; `theirs_after` is the reference kind's body) for the step that leads only", "fn better(" in roots_src and "x.score().total_cmp(&y.score()).then(y.loss.total_cmp(&x.loss)).then(b.row.moves.cmp(&a.row.moves))" in roots_src and "step_outcomes(" in roots_src and "against.against(cx, &after" in roots_src, "present")
check("the chance is `Chance::of(outlook, ..)`: one for proven, nought for refuted, the placeholder only for unread", "fn unread(&self" in mod_src and "Outlook::Refuted => 0.0" in mod_src, "present")
theirs_owner = [(f, n) for f, n, l in alltac if "OWNER_THEIRS" in l and f not in ("entries.rs", "roots.rs")]
check("the other side's goals are entries of the working memory marked by owner (`entries::OWNER_THEIRS`, `WorkingMemory::owner_of_side`), not a second store", not theirs_owner and "owner_of_side" in (TAC / "subgoal/entries.rs").read_text(), str(theirs_owner))
# PLAN 79.90 (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (7); ledger row 96): ONE meter (cs_base::meter), no second timing code in the layer crates; every point carries the layer number of the crate that declares it; the hashed kernel files hold no point
ENG = ROOT / "rust/engine"
layer_of = {"base": 0, "rep": 1, "game": 2, "tactics": 4}
meter_defs = sorted(str(p.relative_to(ENG)) for c in ENG.iterdir() if (c / "src").is_dir() for p in (c / "src").rglob("*.rs") if re.search(r"\bpub fn span\(|\bpub struct Guard\b|\bpub struct Point \{ pub name", p.read_text()))
check("one meter: the span, the guard and the point are defined once, in cs_base (base/src/meter.rs)", meter_defs == ["base/src/meter.rs"], str(meter_defs))
wrong = []
for crate, layer in layer_of.items():
    for p in (ENG / crate / "src").rglob("*.rs"):
        for n, l in code_lines(p):
            m = re.search(r"Point::(?:new|rule)\(\"[^\"]+\", (\d+)\)", l)
            if m and p.name != "meter.rs" and int(m.group(1)) != layer:
                wrong.append((crate, p.name, n, m.group(1)))
check("every point has the layer number of its crate (base 0, rep 1, game 2, tactics 4)", not wrong, str(wrong))
hashed_meter = [f for f in ("game/src/kernel.rs", "game/src/gdl_game.rs", "gdl/src/lib.rs", "tactics/src/ledger.rs") if "meter" in (ENG / f).read_text()]
check("no point inside a file the certificates hash (kernel.rs, gdl_game.rs, gdl lib.rs, ledger.rs): the game's functions are metered at the `Ruled` door (rules.rs)", not hashed_meter, str(hashed_meter))
own_clock = [(str(p.relative_to(ENG)), n) for crate in ("rep", "game", "tactics") for p in (ENG / crate / "src").rglob("*.rs") for n, l in code_lines(p) if re.search(r"thread_local!\s*\{[^}]*(calls|nanos|own_ns|whole_ns)", l)]
check("no second table of calls or seconds in the layer crates (thread_local of calls or nanoseconds)", not own_clock, str(own_clock))
# PLAN 79.91 (SYSTEM_SPEC 11 "THE SHELL, ONE DESIGN" (1) to (6); ledger rows 96, 95, 94, 92, 98): the doors of the shell are one trait each, each implementation stands in the file that owned its body, there is one writer of rows, the two debts are present as text, and gathering is off unless asked
traits = {t: [(f, n) for f, n, l in alltac if re.search(r"\bpub trait " + t + r"\b", l)] for t in ("Proposer", "Searcher", "Decider")}
check("one `Proposer` trait, one `Searcher` trait and one `Decider` trait in the layer, all in subgoal/shell.rs", all(len(v) == 1 and v[0][0] == "shell.rs" for v in traits.values()), str(traits))
impls = {t: sorted({(f, re.search(r"\bfor\s+(\w+)", l).group(1)) for f, n, l in alltac if re.search(r"\bimpl\b.*\b" + t + r"\b.*\bfor\b", l) and re.search(r"\bfor\s+(\w+)", l)}) for t in ("Proposer", "Searcher", "Decider")}
check("the proposers on main are three behind one list, each in the file that owned its body: TargetsByGain in roots.rs, EndInstances and SameButNearer in drive.rs (the list `Proposers` is shell.rs's)", impls["Proposer"] == [("drive.rs", "EndInstances"), ("drive.rs", "SameButNearer"), ("roots.rs", "TargetsByGain"), ("shell.rs", "Proposers")], str(impls["Proposer"]))
check("THREE kinds of searcher behind the one door (PLAN 79.103: `FirstProofSearcher`, searchers/first_proof.rs, today's searcher moved and renamed; `BoundsSearcher`, searchers/by_bounds.rs, the one used; PLAN 79.109: `ProofNumberSearcher`, searchers/proof_number.rs, a CANDIDATE kept by the assembly `with_proof_number` only), each over `analyse` and the reading of roots in roots.rs", impls["Searcher"] == [("by_bounds.rs", "BoundsSearcher"), ("first_proof.rs", "FirstProofSearcher"), ("proof_number.rs", "ProofNumberSearcher")], str(impls["Searcher"]))
check("ONE decider on main (`ByOutcomes`, roots.rs: `choose` and the stop of the loop)", impls["Decider"] == [("roots.rs", "ByOutcomes")], str(impls["Decider"]))
rows_made = sorted({f for f, n, l in alltac if re.search(r"\bRow \{ goal:", l)})
writers = [(str(f.relative_to(ROOT)), n) for f in sorted((ROOT / "rust/engine/decision/examples").glob("*.rs")) for n, l in code_lines(f) if re.search(r"\bo\.line\(\)|outcome_json\(", l)]
check("ONE writer of rows: a `Row` is made only in shell.rs (the simulation row where the searcher answers, `label_in_game`), and no driver writes the old outcome lines beside it", rows_made == ["shell.rs"] and not writers, f"{rows_made} {writers}")
shell_src = (TAC / "subgoal/shell.rs").read_text()
drive_src = (TAC / "drive.rs").read_text()
check("the debts are present as text, each said by its `debt`: EndInstances (one hand-written statement about the leader), SameButNearer (stands where mined sub-goals are proposed), TargetsByGain (the kinds proposed are given by hand: the end and the gain of a unit after the exchanges, ledger rows 99 and 94, Kaveh 2026-12-05), ByUnits (reads the count of each kind of unit only, ledger row 94)", "one hand-written statement about the leader; to be replaced by instances of any statement, ledger row 94" in shell_src and "stands where mined sub-goals are proposed, ledger row 94" in shell_src and "Some(END_INSTANCES_DEBT)" in drive_src and "Some(SAME_BUT_NEARER_DEBT)" in drive_src and "the kinds proposed are the end and the gain of a unit after the exchanges, given by hand; to be replaced by learned sub-goals, ledger rows 99 and 94" in shell_src and "Some(crate::subgoal::shell::TARGETS_BY_GAIN_DEBT)" in roots_src and "reads the count of each kind of unit only; to be replaced by the worth learned from sets of facts, ledger row 94" in shell_src and "Some(BY_UNITS_DEBT)" in shell_src, "present")
on = [(f, n) for f, n, l in alltac if "Gathering::On(" in l and f not in ("shell.rs",) and not l.strip().startswith("//")]
check("gathering is off unless a caller asks: the layer constructs `Gathering::Off` for `decide` and the walk and never `Gathering::On` (the driver gives the sink)", "Gathering::Off, &|d| d)" in roots_src and "Gathering::Off, &|d| d)" in (TAC / "plantree.rs").read_text() and not on, str(on))
mp = (TAC / "meter_points.rs").read_text()
points = ["tactics.proposer_top", "tactics.proposer_below", "tactics.searcher_search", "tactics.decider_choose", "tactics.decider_enough", "tactics.gather_row"]
used = {w: any(w.split(".")[1].upper() in l for f, n, l in alltac if f in ("roots.rs", "plantree.rs", "shell.rs") and "meter::span" in l) for w in points}
check("the meter has the proposer, the searcher, the decider and the gatherer as points of their own (declared in meter_points.rs, a guard at each call of a door)", all(w in mp for w in points) and all(used.values()), str(used))
not_in_arena = [(f, n) for f, n, l in alltac if f in ("arena.rs", "stretch.rs", "replies.rs", "reading.rs") and re.search(r"\bProposal\b|\bProposer\b|\bSearcher\b|\bDecider\b|\bGathering\b", l)]
check("the arena, the heap, the stretch and the mirror know none of the doors (a door is put around them, not into them)", not not_in_arena, str(not_in_arena))
# PLAN 79.93 (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game" with its confirmation, "Attention goes where the search can produce results", "How it is known whether the worth read from facts is good"; ledger rows 100, 99, 101, 30, 60): what is at stake is the outcomes of the game, a step's outcomes are a mixture, the key is the order of reading
stake_words = sorted({(f, n) for f, n, l in alltac if re.search(r"\bStake\b|\bStakeChanceOverMoves\b|\.staking\(|Stake::", l)})
check("no `Stake` anywhere in the code of the layer: not in the key, not in the goal, not in the choice (what is compared is the three chances of layer 3)", not stake_words, str(stake_words[:5]))
own_chance = [(f, n) for f, n, l in alltac if re.search(r"\bstruct\s+\w+\s*\{[^}]*\bwin\b[^}]*\bdraw\b[^}]*\bloss\b", l)]
check("no second type of outcomes in the layer: `Outcomes` is layer 3's `Chance` (`pub use cs_value::Chance as Outcomes`)", not own_chance and "pub use cs_value::{Chance as Outcomes, Unanswered};" in shell_src, str(own_chance))
worth_traits = [(f, n) for f, n, l in alltac if re.search(r"\bpub trait Worth\b", l)]
worth_impls = sorted({(f, re.search(r"\bfor\s+(\w+)", l).group(1)) for f, n, l in alltac if re.search(r"\bimpl\b.*\bWorth<.*\bfor\b", l) and re.search(r"\bfor\s+(\w+)", l)})
check("ONE `Worth` door (trait in shell.rs) and ONE implementation on main, `ByUnits` (shell.rs), over layer 3's `Value` through `Assess`", worth_traits == [("shell.rs", worth_traits[0][1])] and worth_impls == [("shell.rs", "ByUnits")] and "Assess::<G>::assess(&self.value" in shell_src, f"{worth_traits} {worth_impls}")
mix_defs = [(f, n) for f, n, l in alltac if re.search(r"\bfn mixture\b", l)]
check("a step's outcomes are ONE mixture function (`mixture` in shell.rs: p, q, which lands first, the state left), never a sum of stakes", len(mix_defs) == 1 and mix_defs[0][0] == "shell.rs" and "step_outcomes(" in roots_src and "ours_first" in roots_src, str(mix_defs))
lim_src = (TAC / "limits.rs").read_text()
check("the chance of a goal unread is a NAMED limit with its debt in its doc line (`UNREAD_PER_MOVE`, `Limits::unread_per_move`), asked by nearness through `Chance::unread_by_near`", "pub unread_per_move: f64" in lim_src and "pub const UNREAD_PER_MOVE: f64" in lim_src and lim_src.count("stands for the counted chance that a goal of this kind at this nearness is had, from the gathered in-game rows, ledger rows 86 and 95") == 2 and "fn unread_by_near" in mod_src, "present")
end_reads = sorted({(f, n) for f, n, l in alltac if re.search(r"\bread_end_made\(", l) and "fn read_end_made" not in l})
check("the end is not read whole before the order asks for it: the arena's reading of the end (`read_end_made`) is called from the searcher's reading of a proposal (`RootsReading::read`) and from `read_end` (their end after a step, asked only for the step that leads)", len(end_reads) == 2 and all(f == "roots.rs" for f, n in end_reads), str(end_reads))
check("the proposer gives the nearest instance of each kind first with its nearness (`Cx::end_proposal`, `TargetsByGain::top`: key = chance by nearness times gain over single moves), and the decider's `enough` is told what the proposals left could add (`Unread`)", "fn end_proposal" in roots_src and "Unread::Lift {" in roots_src and "fn stop(&self, st: &Standing, unread: Unread" in roots_src, "present")
gath = "moved: Option<(Outcomes, Outcomes)>" in shell_src and "r.moved(found)" in (mod_src + (TAC / "subgoal/searchers/first_proof.rs").read_text()) and "fn moved" in roots_src
check("the stability is gathered with each simulation row (`Label::Simulation { moved }`: the outcomes before the reading and after it), written only through the one gatherer and computed only where gathering is on", gath and "Gathering::On(" not in roots_src, "present")
by_hand = [(f, n) for f, n, l in alltac if f in ("roots.rs", "shell.rs") and re.search(r"\b(threshold|THRESHOLD|royal|Royal)\b", l)]
check("no threshold, no royal stake and no rule for the end of the game in the choice or the proposals (precedence comes out of p, q and the state left)", not by_hand, str(by_hand[:4]))
# PLAN 79.94 (SYSTEM_SPEC 11 "No depth number: the reading is ordered by the key over both sides' lines, an answer comes only from a natural end, and the decider says when it is enough", "How \"no depth number\" is to be built on what exists"; ledger rows 98, 95, 86): no limit of own moves decides an answer; a limit that runs out says unread; the stop reads the clock from `Spent`; one agenda
depth_words = sorted({(f, n) for f, n, l in alltac if re.search(r"\b(win_depth|gain_depth|WIN_DEPTH|GAIN_DEPTH)\b", l)})
check("`win_depth` and `gain_depth` are gone from the code of the layer: the own moves a stretch reads to are the argument of an asking (`Proposal::within`), `win_first` and `gain_first` only the depth a FIRST asking starts from", not depth_words, str(depth_words[:4]))
sd_uses = sorted({f for f, n, l in alltac if re.search(r"\bstretch_depth\b", l)})
check("`stretch_depth` is read only where an asking is made and the stretch begins (limits.rs, mod.rs: whether a stretch is asked; stretch.rs: the asking's argument; roots.rs sets it from the proposal's `within`; plantree.rs, PLAN 79.100 (2): the walk asks the same stretch one own move wider), nowhere as a bound on an answer in the decision's files", set(sd_uses) <= {"limits.rs", "mod.rs", "stretch.rs", "roots.rs", "plantree.rs"}, str(sd_uses))
refuted_lines = [(f, n, l.strip()[:90]) for f, n, l in alltac if f in ("roots.rs", "arena.rs", "stretch.rs", "mod.rs") and re.search(r"Outlook::Refuted\b", l) and not re.search(r"Outlook::Refuted\s*=>|matches!|==\s*Outlook::Refuted|Outlook::Refuted\s*\||fn from_word", l)]
unmarked = [x for x in refuted_lines if "NATURAL" not in (TAC / ("subgoal/" + x[0] if x[0] in ("arena.rs", "stretch.rs", "mod.rs") else x[0])).read_text().splitlines()[x[1] - 1]]
check("no `Refuted` is written on a path that tested a limit: every place that writes `Outlook::Refuted` says NATURAL (a refutation by a reply or by the rules) on its line", not unmarked, f"{len(refuted_lines)} places, unmarked {unmarked[:4]}")
lim_src2 = (TAC / "limits.rs").read_text()
check("the clock is a named limit with its debt (`Limits::move_seconds`, `MOVE_SECONDS`), read once per proposal in `decide_through` and handed to the decider in `Spent::seconds`; `enough` and `stop` read the clock from `Spent` only", "pub move_seconds: f64" in lim_src2 and "pub const MOVE_SECONDS: f64" in lim_src2 and "DEBT" in lim_src2.split("pub move_seconds")[0].rstrip().splitlines()[-1] and roots_src.count("Instant::now()") == 1 and "spent.seconds >= self.cx.limits.move_seconds" in roots_src and not any("Instant::now" in l for f, n, l in alltac if f in ("shell.rs", "mod.rs", "arena.rs", "plantree.rs", "drive.rs")), "present")
agendas = [(f, n) for f, n, l in alltac if re.search(r"let mut agenda: .*VecDeque<\(usize, Proposal", l)]
heaps2 = [(f, n) for f, n, l in alltac if re.search(r"BinaryHeap|\bagenda\b\s*:\s*", l) and f not in ("arena.rs", "roots.rs")]
check("one agenda for both sides' proposals (`decide_through`'s, a VecDeque of proposals ordered by key); a goal that came back unread is offered again by `Proposer::below` into it, and no second frontier is made beside it", len(agendas) == 1 and agendas[0][0] == "roots.rs" and not heaps2 and "proposer.below(&at, &mut *mem, &proposal, tf)" in roots_src, f"{agendas} {heaps2}")
check("the unread is best-case, not expected: `Unread::Lift { ours, theirs }` carries the greatest GAIN of the proposals left (chance one), the stop is `Certain`, `NothingCouldChange` or `Clock`, and the decision lists what was left unread", "Lift { ours: f64, theirs: f64 }" in shell_src and "pub enum Stop" in shell_src and "pub unread: Vec<ProposalRow>" in roots_src and "pub stop: Stop" in roots_src and "k.expected()).fold" not in roots_src, "present")
check("PLAN 79.96 (E): the filter by the goal's read set is gone: no `defences_only` and no `STRETCH_REPLY_SKIPPED` in the layer", not any(re.search(r"defences_only|STRETCH_REPLY_SKIPPED|stretch_reply_skipped", l) for f, n, l in alltac), "absent")
# PLAN 79.96 (SYSTEM_SPEC 11 "The chance of a goal not yet proven is the cohesion of its line"; "Several goals pursued at once: the other side has one reply ..."; ledger rows 102, 98, 100)
stretch_src = (TAC / "subgoal/stretch.rs").read_text()
drop_src = (TAC / "subgoal/drop.rs").read_text()
mp_src = (TAC / "meter_points.rs").read_text()
check("PLAN 79.96 (D): `step_outcomes` is fed p and q from PROVEN readings only (`end_chance` and the q of `reading` filter on `Outlook::Proven`); a goal unread is listed in `StepRow::unread` as an estimate not used", roots_src.count("h.end && h.outlook == Outlook::Proven") >= 2 and "pub unread: Vec<(String, f64)>" in roots_src, "present")
check("PLAN 79.96 (C): the three counts exist, gathered and not used: `DropStats::{replies_answered, defences_opened, defences_broke}`, the meter points `tactics.reply_answered`, `tactics.defence_opened`, `tactics.defence_broke`, and no decision file reads them", all(x in drop_src for x in ("pub replies_answered: u64", "pub defences_opened: u64", "pub defences_broke: u64")) and all(x in mp_src for x in ("tactics.reply_answered", "tactics.defence_opened", "tactics.defence_broke")) and not any(re.search(r"replies_answered|defences_opened|defences_broke", l) for f, n, l in alltac if f in ("roots.rs", "shell.rs", "plantree.rs", "drive.rs", "mod.rs")), "present")
check("PLAN 79.96 (A): the lines standing are named once (`StandingLine`, `lines_standing`, `line_holds`, `floor_of` in stretch.rs), behind the named limit `Limits::lines_first` with its doc line and debt, read in one place", all(x in stretch_src for x in ("struct StandingLine", "fn lines_standing", "fn line_holds", "fn floor_of")) and "pub lines_first: bool" in lim_src2 and sum(1 for f, n, l in alltac if f == "stretch.rs" and "lim.lines_first" in l) == 1, "present")
# PLAN 79.92 (SYSTEM_SPEC 11 "What is known from having read a position is held in the working memory; the other side's goals and everything about the other side are held there in a part of their own; a decision reads both sides", (a); "THE SHELL, ONE DESIGN" (5); ledger rows 93, 89, 77): what was read at a position is an entry of the memory; no cache beside it
imag_calls = sorted({(f, n) for f, n, l in alltac if re.search(r"\b(imagine_end|imagine_nearest|imagine_at|picture_at)\(", l) and not re.search(r"\bfn (imagine_end|imagine_nearest|imagine_at|picture_at)\b", l) and f not in ("kept.rs", "endpicture.rs")})
check("the imagined ends are asked through ONE function: `imagine_end`, `imagine_nearest`, `imagine_at` and `picture_at` are called from subgoal/kept.rs (and endpicture.rs, which owns them) and from examples and tests only", not imag_calls and any(f == "kept.rs" for f, n, l in alltac if re.search(r"endpicture::(imagine_end|imagine_nearest|imagine_at|picture_at)\(", l)), str(imag_calls[:6]))
kept_uses = sorted({f for f, n, l in alltac if re.search(r"\b(imagined|pictures_at)\(", l) and f != "kept.rs"})
check("the callers of the kept reading are the roots' maker and the walk's makers (roots.rs, drive.rs), none in the arena, the stretch or the mirror", set(kept_uses) <= {"roots.rs", "drive.rs"} and bool(kept_uses), str(kept_uses))
side_tables = sorted({(f, n, l.strip()[:90]) for f, n, l in alltac if re.search(r"(HashMap|BTreeMap|FxHashMap|IdMap|Mutex|RefCell|OnceLock|thread_local!|static\s+\w+\s*:)[^;]*\b(EndList|ImaginedEnd|PictureNeed|Made)\b", l)})
check("no map, table or static holds a reading of the imagined end outside the memory (a HashMap, BTreeMap, IdMap, Mutex, RefCell, OnceLock, thread_local or static of EndList, ImaginedEnd, PictureNeed or Made): the answer is the entry's typed value in the working memory", not side_tables, str(side_tables[:4]))
carry_uses = sorted({f for f, n, l in alltac if re.search(r"\bCarry\b|imagine_end_carried", l) and f not in ("endpicture.rs", "endchain.rs")})
check("`endpicture::Carry` (the carried list of 79.69, a harness's) is used nowhere in the decision: only endchain.rs and endpicture.rs name it", not carry_uses, str(carry_uses))
kept_src = (TAC / "subgoal/kept.rs").read_text()
kw = [l for n, l in code_lines(TAC / "subgoal/kept.rs") if re.search(r"\.wide\(|\.wide_note\(|idx\.rows\(|index\.rows\(", l)]
check("the one wide read outside asked.rs is the kept imagined end's, through the reader's `wide_note` with its cause said ('not narrowed yet'): no row is read there", len(kw) == 1 and "wide_note(" in kw[0] and "not narrowed yet" in kw[0] and "rows(" not in kw[0].replace("wide_note", ""), str(kw))
check("the kept reading says its read set and its cause (`Reader::wide_note` with a cause), is named by what was asked and the position, and is kept under the owner of the side (`owner_for_side`)", "wide_note(" in kept_src and "owner_for_side(" in kept_src and "KIND_IMAGINED" in kept_src and "KEPT_FOUND" in kept_src and "KEPT_MADE" in kept_src, "present")
# PLAN 79.98 (SYSTEM_SPEC 11 "Progress is a rank on the goal ..."; ledger rows 103, 98, 96): a reading is set aside for the next proposal and taken up again; the end is ranked cheaply first; the rows of progress are gathered only
until_calls = sorted({(f, n) for f, n, l in alltac if re.search(r"searcher\.search_until\(", l)})
check("PLAN 79.98 (a): `until` is given to the searcher only by `decide_through` (roots.rs): `search_until` is called from nowhere else", bool(until_calls) and all(f == "roots.rs" for f, n in until_calls), str(until_calls))
aside_refuted = [(f, n) for f, n, l in alltac if re.search(r"[Aa]side", l) and re.search(r"Refuted", l)]
check("PLAN 79.98 (a): no `Refuted` on the path of a set-aside: no line that sets a reading aside (the yield, `Ran::Aside`, the agenda's `aside`) writes `Outlook::Refuted`", not aside_refuted, str(aside_refuted))
yield_tests = sorted({(f, n) for f, n, l in alltac if re.search(r"\.yields\(", l)})
check("PLAN 79.98 (a): the one test of a yield (`Arena::yields`) is asked where an item would be opened (arena.rs `run`, stretch.rs `stretch_item`) and nowhere else", all(f in ("arena.rs", "stretch.rs") for f, n in yield_tests) and len(yield_tests) == 2, str(yield_tests))
prog_users = sorted({f for f, n, l in alltac if re.search(r"progress_fell|progress_not_fell|progress_rows|progress_counted|PROGRESS_KEPT|PROGRESS_LOST", l)})
check("PLAN 79.98 (a): the rows of progress are read by no decision: only drop.rs (the fields), stretch.rs (gathered), mod.rs (counted into the meter) and meter_points.rs name them; roots.rs, drive.rs, shell.rs and plantree.rs do not", set(prog_users) <= {"drop.rs", "stretch.rs", "mod.rs", "meter_points.rs"} and bool(prog_users), str(prog_users))
rank_defs = sorted({(f, n) for f, n, l in alltac if re.search(r"\bfn rank<G|\bstruct Rank \{ pub lacks|\bRank \{ lacks", l)})
rank_calls = sorted({f for f, n, l in alltac if re.search(r"kept::rank\(", l)})
check("PLAN 79.98 (a): `kept::rank` is the one place the rank of an end is made (`fn rank`, `struct Rank`, the `Rank { lacks, at }` value only in kept.rs) and is called from `Cx::end_proposal` (roots.rs) only", all(f == "kept.rs" for f, n in rank_defs) and len(rank_defs) >= 3 and rank_calls == ["roots.rs"], f"{rank_defs} called from {rank_calls}")
rank_reads = [(f, n) for f, n, l in alltac if re.search(r"\bend_made\b|rank\.lacks|\.lacks\.max", l)]
check("PLAN 79.98 (follow-up): the rank of an end is read by no decision: it is gathered into the proposal's note for the print only (no `end_made`, no `rank.lacks` in an order or a near)", not rank_reads, str(rank_reads))
lim_text = (TAC / "limits.rs").read_text()
check("PLAN 79.98: `Limits::aside_between` is a named limit with its doc line (limits.rs) and a default", "pub aside_between: bool" in lim_text and "aside_between:" in lim_text.split("impl Default for Limits")[1][:1200], "present")
# PLAN 79.99 (SYSTEM_SPEC 11 "The weight of a line ..."; ledger rows 104, 103, 92): the weight of a line orders the reading of a stretch; it is made in one place, read by the key only; its calibration rows are gathered only
wb_defs = sorted({(f, n) for f, n, l in alltac if re.search(r"\bfn weight_below\b", l)})
wb_calls = sorted({f for f, n, l in alltac if re.search(r"\bweight_below\(", l) and "fn weight_below" not in l})
check("PLAN 79.99 (a): the weight of a line is made in ONE place (`fn weight_below`, stretch.rs), called from stretch.rs only", len(wb_defs) == 1 and wb_defs[0][0] == "stretch.rs" and wb_calls == ["stretch.rs"], f"{wb_defs} called from {wb_calls}")
line_doors = sorted({(f, n) for f, n, l in alltac if re.search(r"\bof_line\(", l)})
check("PLAN 79.99 (a), as of PLAN 79.108: the weight is read by the keys of the kinds of the door `priority` only: `Chance::of_line` is defined in mod.rs and called by `GainChanceOverMoves::key` (mod.rs) and `StakeTimesWeight::key` (order.rs) and nowhere else", len(line_doors) == 3 and all(f in ("mod.rs", "order.rs") for f, n in line_doors), str(line_doors))
w_users = sorted({(f, n) for f, n, l in alltac if f in ("roots.rs", "drive.rs", "shell.rs", "plantree.rs", "kept.rs", "show.rs", "replies.rs", "entries.rs", "asked.rs", "arena.rs") and re.search(r"\bweight\b", l) and not (f == "arena.rs" and "weight: 1.0" in l)})
check("PLAN 79.99 (a): no decider reads the weight: roots.rs, drive.rs, shell.rs, plantree.rs, kept.rs, show.rs, replies.rs, entries.rs, asked.rs and arena.rs (but for the literal `weight: 1.0` of an item with no line) do not name it; only mod.rs (the key), stretch.rs (made, put into the item) and limits.rs (the switch) do", not w_users, str(w_users))
wr_users = sorted({f for f, n, l in alltac if re.search(r"weight_read|weight_proven|weight_rows|WEIGHT_READ|WEIGHT_PROVEN|weight_row\b", l)})
check("PLAN 79.99 (a): the rows of calibration of the weight are read by no decision: only drop.rs (the fields), stretch.rs (gathered), mod.rs (counted into the meter) and meter_points.rs name them", set(wr_users) <= {"drop.rs", "stretch.rs", "mod.rs", "meter_points.rs"} and bool(wr_users), str(wr_users))
check("PLAN 79.99: `Limits::weight_orders` is a named limit with its doc line (limits.rs) and a default", "pub weight_orders: bool" in lim_text and "weight_orders:" in lim_text.split("impl Default for Limits")[1][:1400], "present")
# PLAN 79.100 (SYSTEM_SPEC 11 "The weight of a line ...", "Progress is a rank on the goal"; ledger rows 104, 103, 98): the walk compares the stretches it settles and widens until one settles
ok_defs = sorted({(f, n) for f, n, l in alltac if re.search(r"\bfn order_key\b", l)})
ok_calls = sorted({f for f, n, l in alltac if re.search(r"\border_key\(", l) and "fn order_key" not in l})
check("PLAN 79.100 (e): the order of two settled stretches is written in ONE place (`fn order_key`, stretch.rs) and read from stretch.rs only (`best_step`, `choose_stretch`)", len(ok_defs) == 1 and ok_defs[0][0] == "stretch.rs" and ok_calls == ["stretch.rs"], f"{ok_defs} called from {ok_calls}")
ends_first = sorted({(f, n) for f, n, l in alltac if f in ("stretch.rs", "arena.rs") and re.search(r"is_some_and\(\|s\|.*found\.is_some\(\)", l) and "forced()" not in l})
check("PLAN 79.100 (e): no reading of a stretch that is not forced ends at its first settled one: every line of stretch.rs and arena.rs that ends a reading on `found.is_some()` asks `forced()` as well", not ends_first, str(ends_first))
widen_defs = sorted({f for f, n, l in alltac if re.search(r"\bfn deeper_could\b", l)})
widen_users = sorted({f for f, n, l in alltac if re.search(r"\bdeeper_could\(\)", l)})
check("PLAN 79.100 (e): the question 'could a deeper asking pass the limit' is asked in ONE place (`Analysis::deeper_could`, mod.rs) by the decision's agenda (roots.rs) and the walk's widening (plantree.rs)", widen_defs == ["mod.rs"] and widen_users == ["plantree.rs", "roots.rs"], f"{widen_defs} used by {widen_users}")
# PLAN 79.103 (SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door ..."; ledger rows 107, 96): the kinds of searcher, the one place that chooses, the cut and the memory of the settled steps
fp_src = (TAC / "subgoal/searchers/first_proof.rs").read_text()
bb_src = (TAC / "subgoal/searchers/by_bounds.rs").read_text()
check("PLAN 79.103: each kind of searcher has a head comment that says why it is or is not the one used (searchers/first_proof.rs: WHY IT IS NOT THE ONE USED; searchers/by_bounds.rs: WHY IT IS THE ONE USED) and says `why()` in one sentence", "WHY IT IS NOT THE ONE USED" in fp_src and "WHY IT IS THE ONE USED" in bb_src and "fn why(&self)" in fp_src and "fn why(&self)" in bb_src, "present")
choosers = sorted({(f, n) for f, n, l in alltac if re.search(r"Box::new\((BoundsSearcher::new|FirstProofSearcher)", l)})
check("PLAN 79.103 (as folded by PLAN 79.104): the searchers are made in the assembly's `build` (assembly.rs) and the walk's searcher (plantree.rs) is the first-proof kind: only assembly.rs and plantree.rs make one; the searcher of the assembly `main` is by_bounds", sorted({f for f, n in choosers}) == ["assembly.rs", "plantree.rs"] and 'searcher: "by_bounds"' in (TAC / "assembly.rs").read_text(), str(choosers))
check("PLAN 79.103: `Limits::settled_kept` is a named limit with its doc line (limits.rs) and a default, and the searcher by bounds is the only caller that sets it (through `Seat::gain_read`)", "pub settled_kept: bool" in lim_text and "settled_kept: false" in lim_text and len([1 for f, n, l in alltac if re.search(r"settled_kept,\s*\.\.limits|settled_kept: settled_kept", l)]) == 1, "present")
cut_defs = sorted({(f, n) for f, n, l in alltac if re.search(r"\bfn after_opening\b|\bfn net_ub_move\b|\bfn forced_done\b", l)})
check("PLAN 79.103: the cut and the end of the reading of a stretch for a gain are in the stretch alone (`after_opening`, `net_ub_move`, `forced_done`, stretch.rs): one reading, one owner", sorted({f for f, n in cut_defs}) == ["stretch.rs"] and len(cut_defs) == 3, str(cut_defs))
gn_users = sorted({f for f, n, l in alltac if re.search(r"\bgains_(recall|keep)\(", l) and "pub fn gains_" not in l})
check("PLAN 79.103: the settled first steps of a gain are kept in the working memory through kept.rs (`gains_keep`, `gains_recall`), called from the roots' reading (and kept.rs itself) only", gn_users == ["kept.rs", "roots.rs"], str(gn_users))


# PLAN 79.104 (SYSTEM_SPEC 11 block "The pieces of a decision are building blocks: kinds behind doors, an assembly ..."; ledger row 108): the card of each kind, the assembly, the one place that builds, the drivers, the table
import subprocess
ENGINE = ROOT / "rust/engine"
door_traits = {"Worth": "shell.rs", "Certainty": "order.rs", "Proposer": "shell.rs", "Chance": "mod.rs", "Priority": "mod.rs", "Searcher": "shell.rs", "Decider": "shell.rs"}
missing_card = []
for t, fname in door_traits.items():
    src = next(p for p in TAC.rglob(fname) if re.search(r"\bpub trait " + t + r"\b", p.read_text())).read_text()
    body = src.split("pub trait " + t, 1)[1].split("\n}\n", 1)[0]
    if "fn card(&self)" not in body:
        missing_card.append(t)
check("PLAN 79.104: every door's trait (Worth, Certainty, Proposer, Chance, Priority, Searcher, Decider) has `fn card(&self) -> KindCard`", not missing_card, f"missing: {missing_card}")
shell_text = (TAC / "subgoal/shell.rs").read_text()
check("PLAN 79.104: the standing of a kind is one of four (`KindStanding`: Used, Reference, Rejected, Candidate) and the card has door, name, why, standing, reason, evidence", "pub enum KindStanding { Used, Reference, Rejected, Candidate }" in shell_text and "pub struct KindCard { pub door: &'static str, pub name: &'static str, pub why: &'static str, pub standing: KindStanding, pub reason: &'static str, pub evidence: &'static str }" in shell_text, "present")
makers = sorted({f for f, n, l in alltac if re.search(r"Box::new\((TargetsByGain|ByOutcomes|BoundsSearcher::new)\b", l)})
check("PLAN 79.104: the kinds an assembly names are made in ONE place, `Assembly::build` (assembly.rs): TargetsByGain, ByOutcomes and BoundsSearcher are made nowhere else", makers == ["assembly.rs"], str(makers))
gone = [str(p.relative_to(ROOT)) for p in ENGINE.rglob("*.rs") if "/target/" not in str(p) and re.search(r"\b(decide_through_kind|STANDARD_SEARCHER|SearcherKind)\b", "\n".join(l for _, l in code_lines(p)))]
check("PLAN 79.104: the seed of plan 79.103 is folded into the assembly (`decide_through_kind`, `STANDARD_SEARCHER`, `SearcherKind` are in no code)", not gone, str(gone))
kind_types = r"\b(ByUnits|NotCounted|ByMeanShift|TargetsByGain|EndInstances|SameButNearer|Hopeful|GainChanceOverMoves|FirstProofSearcher|BoundsSearcher|ByOutcomes)\b"
named_by_drivers = sorted({(f.name, n) for f in (ENGINE / "decision/examples").glob("*.rs") for n, l in code_lines(f) if re.search(kind_types, l)})
check("PLAN 79.104 (iv): no driver names a kind's type outside assembly.rs; the one exception is `game_label_print.rs`, which makes `EndInstances` over a maker of its own for the in-game labeller (not a decision: an assembly has no door for it)", all(f == "game_label_print.rs" for f, n in named_by_drivers), str(named_by_drivers))
drivers_without_flag = [f for f in ("puzzle_print", "explain_print", "answers_print", "bench_print", "kept_print") if "assembly_from_args" not in (ENGINE / f"decision/examples/{f}.rs").read_text()]
check("PLAN 79.104: the drivers that read a decision take `--assembly <name>` and `--with <door>=<kind>` (puzzle_print defines the parse; explain_print, answers_print, bench_print and kept_print call it); `subgoal_drive_print` drives the walk, which an assembly does not name", not drivers_without_flag and "pub fn assembly_from_args" in (ENGINE / "decision/examples/puzzle_print.rs").read_text(), f"without: {drivers_without_flag}")
kinds_doc = (ROOT / "docs/KINDS.md").read_text()
try:
    printed = subprocess.run(["cargo", "run", "--offline", "--release", "-q", "-p", "cs_decision", "--example", "compare_print", "--", "cards"], cwd=ENGINE, capture_output=True, text=True, timeout=1500).stdout
except Exception as e:  # cargo missing or a timeout: the doc cannot be compared, and that fails
    printed = f"<the print could not be made: {e}>"
check("PLAN 79.104: `docs/KINDS.md` equals the print of `compare_print cards` (the table is made from the cards by the command, never by hand)", kinds_doc == printed, f"{len(kinds_doc)} bytes in the doc, {len(printed)} in the print")
# PLAN 80 (SYSTEM_SPEC 9 "The gate and the ledger of the sleep", THE FRAMEWORK OF THE CHECKS; ledger row 118): the table of the checks and the profiles, the same form
gates_doc = (ROOT / "docs/GATES.md").read_text()
try:
    gates_printed = subprocess.run(["cargo", "run", "--offline", "--release", "-q", "-p", "cs_learn", "--example", "gates_print"], cwd=ENGINE, capture_output=True, text=True, timeout=1500).stdout
except Exception as e:  # cargo missing or a timeout: the doc cannot be compared, and that fails
    gates_printed = f"<the print could not be made: {e}>"
check("PLAN 80: `docs/GATES.md` equals the print of `gates_print` (the table of the checks and the profiles is made from the cards and the registry by the command, never by hand)", gates_doc == gates_printed, f"{len(gates_doc)} bytes in the doc, {len(gates_printed)} in the print")

print("RESULT:", "ALL CHECKS PASS" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
