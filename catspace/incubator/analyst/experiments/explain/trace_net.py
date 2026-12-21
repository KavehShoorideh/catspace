"""THE SHUT-OUT POSITIONS READ AGAIN WITH THE OTHER SIDE'S STAKE COUNTED LESS WHAT THE MOVER THEN OBTAINS after the first move of its line. A trace in sleep of 2026-12-21 (branch explain; Kaveh: "Trace everything"); OBS lines; it keeps nothing and decides no move.
Run: python -m catspace.incubator.analyst.experiments.explain.trace_net. Who calls: nobody."""
import json, os, time, chess
from collections import Counter
from multiprocessing import Pool
from catspace.incubator.analyst.experiments.explain import missed as M
from catspace.incubator.analyst.experiments.threats import threat_reader as R
from catspace.io import paths
def one(r):
    t=time.time(); b=chess.Board(r["fen"]); rows=R.safe_moves(b.copy(stack=False)); out={}
    for san,own,theirs,n,line,_ in rows:
        net=theirs
        if 0<theirs<R.MATE and line and not line.startswith("the game"):
            x=b.copy(stack=False); x.push(b.parse_san(san))
            try:
                x.push(x.parse_san(line.split()[0]))
                back=0 if x.is_game_over() else R.most_at_stake(x.copy(stack=False), x.turn)[0]
                net=max(0,theirs-back) if back<R.MATE else -R.MATE
            except ValueError: pass
        out[b.parse_san(san).uci()]=(own,theirs,net)
    return {"key":(r["game"],r["ply"]),"part":M.group(r)[1],"best":r["best"]["move"],"chosen":r["chosen"]["move"],"moves":out,"s":time.time()-t}
if __name__=="__main__":
    rows=[r for r in map(json.loads,open(paths.experiment("explain","missed_part.jsonl"))) if M.group(r)[0]=="shut out"]
    t=time.time(); by=Counter()
    with Pool(os.cpu_count()) as p:
        it=p.imap_unordered(one,rows,chunksize=1); got=[it.next(timeout=600) for _ in rows]
    for g in got:
        mv=g["moves"]; top=max(o-n for o,_,n in mv.values()); eq=[u for u,(o,_,n) in mv.items() if o-n==top]
        by[(g["part"], "the best move now held equal" if g["best"] in eq else "still shut out", "the move chosen still equal" if g["chosen"] in eq else "the move chosen now out")]+=1
    print(f"OBS trace_net: {len(got)} shut-out positions read again, the other side's stake counted less what the mover then obtains after its first move, in {time.time()-t:.0f} s; the slowest {max(g['s'] for g in got):.0f} s")
    for k,v in sorted(by.items(), key=lambda x:-x[1]): print("OBS trace_net:",v,k)
