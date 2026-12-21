"""A trace in sleep of 2026-12-21 (branch explain); OBS lines; keeps nothing; who calls: nobody. The shut-out positions where the outside line does not show the reader's material: is the reader's own line wrong inside its depth, or is the
material real and given back (or better left) beyond it"""
import json, chess, chess.engine
from collections import Counter
from catspace.incubator.analyst.experiments.explain import missed as M, quiet as Q, limits as L
from catspace.incubator.analyst.experiments.threats import threat_reader as R, limits as TL
from catspace.io import paths
W=R.WORTH
def bal(x, side): return sum(W[p.piece_type]*(1 if p.color==side else -1) for p in x.piece_map().values())
def along(x, pv, side):
    """the balance of `side` against the start: after 7 plies (the reader's depth), and at the end of the line read on while it takes"""
    y=x.copy(stack=False); b0=bal(y,side); at7=None
    for i,m in enumerate(pv):
        if i>=L.LEADS_HORIZON and not y.is_capture(m): break
        y.push(m)
        if i+1==7: at7=bal(y,side)-b0
    return (at7 if at7 is not None else bal(y,side)-b0), bal(y,side)-b0
rows=[r for r in map(json.loads,open(paths.experiment("explain","missed_part.jsonl"))) if M.group(r)[0]=="shut out"]
Q._start(); e=Q._ENGINE; kinds=Counter()
for r in rows:
    c,g=r["chosen"],r["best"]; part=M.group(r)[1]; b=chess.Board(r["fen"])
    if "loss said of the best" in part:
        if g["outside"]["material"]<0 and g["outside"]["material"]<=g["reader"]["own"]-g["reader"]["theirs"]: continue
        k,claim="best",g["reader"]["theirs"]-g["reader"]["own"]
    elif "gain said" in part:
        if c["outside"]["material"]>0 and c["outside"]["material"]>=c["reader"]["own"]-c["reader"]["theirs"]: continue
        k,claim="chosen",c["reader"]["own"]-c["reader"]["theirs"]
    else: continue
    mv=chess.Move.from_uci(r[k]["move"]); x=b.copy(stack=False); x.push(mv)
    them=x.turn
    if k=="best":
        line=r[k]["reader"]["line"]
        try: reply=x.parse_san(line.split()[0]) if isinstance(line,str) else chess.Move.from_uci(line[0])
        except Exception as ex: print("OBS trace_erred: unparsed",line); continue
        info=e.analyse(x, chess.engine.Limit(depth=L.QUIET_DEPTH,time=L.QUIET_SECONDS_MOST), root_moves=[reply])
        at7,end=along(x,info["pv"],them)
        own=r[k]["reader"]["own"]   # what the best move itself took
        kind=("the reader's reply does not win it within 7 plies of the outside line: THE TREE IS WRONG" if at7-own<1 else
              "the reader's reply wins it within 7 plies and it is given back later: beyond the reader's depth" if end-own<1 else
              "the reader's reply does win it: the material is real, the other side does better otherwise or the best move is worth it")
        print(f"OBS trace_erred, best move shut out, {kind}: {r['fen']}: best {r[k]['san']} (obtains {own}), the reader's reply {x.san(reply)} said to win {r[k]['reader']['theirs']} by {line}; the outside line on that reply {x.variation_san(info['pv'][:10])}; the other side ahead by {at7} after 7 plies, {end} at the end; outside's own line after the best move {b.variation_san([chess.Move.from_uci(u) for u in g['outside']['line'][:8]])}")
    else:
        pv=[chess.Move.from_uci(u) for u in c["outside"]["line"]]
        at7,end=along(b,pv,b.turn)   # the mover's balance along the outside line from the position (the move chosen first)
        kind=("the gain is gone within 7 plies of the outside line: THE READER MISSED THE REPLY INSIDE ITS DEPTH" if at7<claim else
              "the gain stands at 7 plies and is gone later: beyond the reader's depth")
        st,n,ln,why=R.most_at_stake(x.copy(stack=False), them)
        print(f"OBS trace_erred, a gain said of the move chosen, {kind}: {r['fen']}: chosen {c['san']} said to gain {claim} (obtains {c['reader']['own']}, the other side then {c['reader']['theirs']}); the outside line {b.variation_san(pv[:10])}; the mover ahead by {at7} after 7 plies, {end} at the end; the reader asked now of the other side: {st}, order {n}, {why[:90]}")
    kinds[kind]+=1
for k,v in kinds.most_common(): print(f"OBS trace_erred: {v}: {k}")
e.quit()
