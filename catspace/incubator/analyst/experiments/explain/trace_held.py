"""WHY THE PLAN HELD STANDS BELOW THE PLAN READ FRESH: the readings of plan_wide_choose.py set position by position, the marks that differ, cases as told. A trace in sleep of 2026-12-21 (branch explain; Kaveh: "Trace everything"); OBS lines; it keeps nothing and decides no move.
Run: python -m catspace.incubator.analyst.experiments.explain.trace_held. Who calls: nobody."""
import json, numpy as np, chess
from collections import Counter
from catspace.incubator.analyst.experiments.explain import claims_choose as K, plan_wide as W, plan_wide_choose as PW, limits as L
from catspace.io import paths
rows=[json.loads(l) for l in open(paths.experiment("explain","plan_wide_part.jsonl"))]
halves=[[r for r in rows if r["game"]%2==h] for h in (0,1)]
def picks(name):
    f=K.marks if name=="claims" else PW.feat(name); out={}; tr=[]
    for h in (0,1):
        w=K.fit(halves[h],"logit",f)
        tr.append(K.asked(halves[h],lambda r: K.top(K.scores(r,w,f)))["near"])
        for r in halves[1-h]:
            if not r['moves']: continue
            p=K.top(K.scores(r,w,f)); near=K._near(r)
            if near.sum()==0: continue
            out[(r["game"],r["ply"])]=(float(p@near), p, w)
    return out,tr
P={n:picks(n) for n in ["claims"]+list(PW.READINGS)}
for n,(o,tr) in P.items():
    print(f"OBS trace_held, `{n}`: asked on the other half {100*np.mean([v[0] for v in o.values()]):.1f} percent near the best of {len(o)}; on the half it learned on {100*tr[0]:.1f} and {100*tr[1]:.1f}")
base=P["unit, nearest"][0]
for n in ("wide","held","shown","wide, held, shown"):
    o=P[n][0]; up=sum(1 for k in o if o[k][0]>base[k][0]+1e-9); dn=sum(1 for k in o if o[k][0]<base[k][0]-1e-9)
    print(f"OBS trace_held, `{n}` against `unit, nearest`, position by position: better in {up}, worse in {dn}, the same in {len(o)-up-dn}")
# held: how the marks differ
byk={(r["game"],r["ply"]):r for r in rows}
diff=Counter(); 
for r in rows:
    for m in r["moves"]:
        a,b=set(m["wide"]["unit, nearest"]),set(m["wide"]["held"])
        diff["same" if a==b else "held marks nothing, nearest marks" if not b else "nearest marks nothing, held marks" if not a else "both mark, differently"]+=1
print("OBS trace_held, the marks of a move in `held` against `unit, nearest`: "+"; ".join(f"{k} {v}" for k,v in diff.most_common()))
kind=PW.READINGS["held"]
gone=Counter()
for r in rows:
    for m in r["moves"]:
        for i in set(m["wide"]["unit, nearest"])-set(m["wide"]["held"]): gone[W.said(i,kind)]+=1
        for i in set(m["wide"]["held"])-set(m["wide"]["unit, nearest"]): gone["NEW "+W.said(i,kind)]+=1
print("OBS trace_held, marks lost and gained (NEW) by `held`: "+"; ".join(f"{k} {v}" for k,v in gone.most_common(14)))
o=P["held"][0]; worse=[k for k in o if o[k][0]<base[k][0]-1e-9][:8]
for k in worse:
    r=byk[k]; b=W.board(r["start"],r["back"]); near=K._near(r)
    for n in ("unit, nearest","held"):
        p=P[n][0][k][1]; j=int(np.argmax(p)); mv=chess.Move.from_uci(r["moves"][j]["move"]); kd=PW.READINGS[n]
        bf=W.read(b,kd); d=W.does(b,mv,kd,bf)
        print(f"OBS trace_held, a case: {r['fen']} after {r['back']}; `{n}` picks {b.san(mv)} ({'near' if near[j] else 'NOT near'}); its plan {W.told(bf['mine']['unit']) if bf['mine']['unit'] else None}; their plan {W.told(bf['theirs']['unit']) if bf['theirs']['unit'] else None}; the move: {d['words']}"[:900])
