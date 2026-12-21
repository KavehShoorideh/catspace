"""THE POSITIONS WHERE THE READER SHUT THE BEST MOVE OUT (missed.py): is the material the reader said in the outside line too. A trace in sleep of 2026-12-21 (branch explain; Kaveh: "Trace everything"); OBS lines; it keeps nothing and decides no move.
Run: python -m catspace.incubator.analyst.experiments.explain.trace_shut. Who calls: nobody."""
import json, chess
from collections import Counter
from catspace.incubator.analyst.experiments.explain import missed as M
from catspace.io import paths
rows=[r for r in map(json.loads,open(paths.experiment("explain","missed_part.jsonl"))) if M.group(r)[0]=="shut out"]
print("OBS trace_shut:",len(rows),"positions shut out;",Counter(M.group(r)[1] for r in rows).most_common())
kinds=Counter(); told=[]
for r in rows:
    c,g=r["chosen"],r["best"]; part=M.group(r)[1]
    said_b=g["reader"]["own"]-g["reader"]["theirs"]; said_c=c["reader"]["own"]-c["reader"]["theirs"]
    ob,oc=g["outside"]["material"],c["outside"]["material"]
    if "loss said of the best" in part:
        k="the loss of the best move is in the outside line too (material given for something else)" if ob<=said_b+0 and ob<0 else "the loss said of the best move is NOT in the outside line (the reader erred)"
    elif "gain said" in part:
        k="the gain of the move chosen is in the outside line too (material won, worth less)" if oc>=said_c and oc>0 else "the gain said of the move chosen is NOT in the outside line (the reader erred)"
    else:
        k="a smaller loss said of the move chosen: "+("the best move does lose more material outside" if ob<oc else "the best move loses no more outside (the reader erred)")
    kinds[k]+=1; told.append((k,r))
for k,v in kinds.most_common(): print(f"OBS trace_shut: {v}: {k}")
seen=Counter()
for k,r in told:
    if "erred" in k and seen[k]<7:
        seen[k]+=1; print("OBS trace_shut, a case,",k,":",M._told(r)[:1100])
