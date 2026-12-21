"""THE TREES OF THE MOVER WHOSE FIRST MOVE LOSES A CLASS (tactic_first.py): each with the outside program's line after it and after the best move. A trace in sleep of 2026-12-21 (branch explain; Kaveh: "Trace everything"); OBS lines; it keeps nothing and decides no move.
Run: python -m catspace.incubator.analyst.experiments.explain.trace_trees. Who calls: nobody."""
import json, chess
from catspace.incubator.analyst.experiments.explain import quiet as Q, missed as M
from catspace.incubator.analyst.experiments.threats.stores import Knowledge
from catspace.io import paths
asked={(r["game"],r["ply"]):r for r in map(json.loads,open(paths.experiment("explain","quiet_part.jsonl"))) if r["set"]=="games"}
kn=Knowledge(); Q._start()
for r in map(json.loads,open(paths.experiment("explain","tactic_first_part.jsonl"))):
    if not (r["line"] and r["stake"]-(r["theirs"] or 0)>r["best_safe"]): continue
    q=asked[(r["game"],r["ply"])]; ex={m["move"]:m["expected"] for m in q["moves"]}
    if kn.class_of(ex[r["line"][0]])>=kn.class_of(q["expected"]): continue
    b=chess.Board(r["fen"]); mv=chess.Move.from_uci(r["line"][0])
    try: san=b.variation_san([chess.Move.from_uci(u) for u in r["line"]])
    except Exception: san=str(r["line"])
    o=M.outside_line(Q._ENGINE,b,mv); ob=M.outside_line(Q._ENGINE,b,chess.Move.from_uci(q["best"]))
    print(f"OBS trace_trees: {r['fen']}: the tree {san}, stake {r['stake']}, order {r['order']}, why {r['why']}, the other side then {r['theirs']}, best of the safe moves {r['best_safe']}; expected after its first move {ex[r['line'][0]]:.2f} against the best {q['expected']:.2f} by {b.san(chess.Move.from_uci(q['best']))}; the outside line after the first move: {b.variation_san([chess.Move.from_uci(u) for u in o['line'][:8]])} (material {o['material']:+d}, mate {o['mate']}); after the best: {b.variation_san([chess.Move.from_uci(u) for u in ob['line'][:6]])} (material {ob['material']:+d})")
Q._ENGINE.quit()
