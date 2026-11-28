"""PLAN 79.63 (SYSTEM_SPEC 11 block "Frames and facts are one object", item (v); ledger rows 62, 61; piece: the fact engine's predictor, the BELIEVED part only): THE GRAPH NETWORK of the fact engine. Sleep only, nothing here is wired into any player.
A graph network over the typed fact graph (fact_graph.py's node types term, fact, claim and its edge types; the body of graph_prior.GraphNet: token embeddings, HeteroConv over SAGEConv, a residual) with a new head: a readout of the graph and one output
for each target of plan 79.61 at each horizon, and the result. Game-free: relation words, kinds and places are TOKENS handed in by the caller (the layer-1 graph's own ids); nothing here names an object of any game.

THE GRAPH OF A POSITION (what the network reads). From layer 1's items of a position (graph_layer2_match.graph_items: units with their side relative to the mover, kind and place; the relations bear, may_move, shut, through with their line and the unit or place
between): a TERM node for each unit, place and line (its token: for a unit "mine:<kind>" / "theirs:<kind>", for a place or a line its own id), and a FACT node for each row: ("unit", u) one for each unit, ("on", u, place) one for each unit, and one row for each item
(relation, actor, target, line, between). A fact node reads its arguments by (fact, arg<i>, term) edges. No move node (the moves are not given: the legal moves' effects are what depth 1 of 79.61 counted). A CLAIM node (input 3 only) is one instance of a frame of
79.62 (frames_79_62_measure / the harness rust/engine/tactics/tests/frames_79_62.rs): its (claim, binds, fact) edges go to the unit rows of the units its support names and of the units it wins; a feature `standing` (layer 1's word) and a probability.

INTERFACE (written before the bodies).
  vocabs_of(static_nodes, kinds) -> {"term": Vocab, "rel": Vocab}      the fixed vocabularies from the game's static graph (places and lines) and the kinds; an unknown token is UNK.
  graph_arrays(items, units, vocabs, claims=()) -> dict               one position's graph as small integer arrays (tok, rel, one edge array per argument place, cstand, cbind). `claims` = [(standing index, [unit ids])].
  build_graphs(game, variant, goal, jobs, workers) -> list[dict]      the graphs of many positions through a Pool of real processes (jobs = [(moves, claims)]); the worker is `_graph_job`.
  pack(graphs) -> Packed;  Packed.batch(idx, pat, claims) -> Batch    the ragged store of many graphs and the collation of a batch (a Batch holds the node features, the batch vectors, the edge indices of every type and the pattern vector of input 2).
  FactNet(n_term, n_rel, n_out, n_pat, ...)  (GraphNet's body + a new head);  forward(Batch) -> logits [B, n_out]
  Targets(...), loss_of(logits, Targets batch) -> scalar, train(...) -> the best state by the HELD-OUT part of FIND, predict(net, packed, idx, ...) -> probabilities.
Called by: fact_net_measure.py (the stages) and tests/test_plan79_63.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv

from catspace.incubator.analyst.discovery import fact_graph as FG
from catspace.incubator.analyst.discovery import graph_prior as GP

RELS = ("unit", "on", "bear", "may_move", "shut", "through")
DERIVED = ("bear", "may_move", "shut", "through")
ARITY = 4
MOVER = ("mine", "theirs")
STANDING_N = len(FG.STANDINGS)


def vocabs_of(static_nodes: list, kinds: list) -> dict:
    """The fixed vocabularies: the places and lines of the game's static graph and a token for each side-relative kind (terms); the relation words and the two reserved node words (rel)."""
    ids = sorted(nid for ty, nid in static_nodes if ty in ("place", "line"))
    units = [f"{s}:{k}" for s in MOVER for k in kinds]
    return {"term": FG.Vocab(ids + units), "rel": FG.Vocab(list(RELS) + [FG.MOVE, FG.CLAIM])}


def graph_arrays(items: list, units: dict, vocabs: dict, claims=()) -> dict:
    """One position's graph (see the module doc). `items` and `units` are graph_layer2_match.graph_items' result; claims = [(standing index, [unit ids])]."""
    term_ix: dict = {}
    tok: list = []

    def term(name: str, token: str) -> int:
        if name not in term_ix:
            term_ix[name] = len(tok)
            tok.append(vocabs["term"].id(token))
        return term_ix[name]

    uids = sorted(units)
    for u in uids:
        term(u, f"{MOVER[0 if units[u]['mine'] else 1]}:{units[u]['kind']}")
    rows: list = [("unit", [term(u, "")]) for u in uids]
    rows += [("on", [term(u, ""), term(units[u]["place"], units[u]["place"])]) for u in uids]
    for ty, actor, target, line, between in items:
        args = [term(actor, ""), term(target[1], "" if target[0] == "u" else target[1])]
        if line is not None:
            args.append(term(line, line))
        if between is not None:
            args.append(term(between, "" if between in units else between))
        rows.append(("may_move" if ty == "move" else ty, args))
    rel = np.array([vocabs["rel"].id(r) for r, _ in rows], np.int16)
    edges = [[] for _ in range(ARITY)]
    for fi, (_r, args) in enumerate(rows):
        for pos, ti in enumerate(args[:ARITY]):
            edges[pos].append((fi, ti))
    at = {u: i for i, u in enumerate(uids)}
    cstand, cbind = [], []
    for ci, (standing, us) in enumerate(claims):
        cstand.append(standing)
        cbind += [(ci, at[u]) for u in us if u in at]
    out = {"tok": np.array(tok, np.int32), "rel": rel, "cstand": np.array(cstand, np.int8), "cbind": np.array(cbind, np.int32).reshape(-1, 2)}
    for i in range(ARITY):
        out[f"e{i}"] = np.array(edges[i], np.int32).reshape(-1, 2)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ building the graphs (a Pool of real processes)

_W: dict = {}


def _graph_init(game: str, variant: str, goal, kinds: list, vocab_json: dict) -> None:
    from catspace.incubator.analyst.discovery import graph_layer1 as GL
    from catspace.incubator.analyst.discovery import symbols as SY
    model = GL.model(game, variant)
    _W["env"] = SY.Reach(model, variant, goal, kinds)
    _W["vocabs"] = {"term": FG.Vocab.from_json(vocab_json["term"]), "rel": FG.Vocab.from_json(vocab_json["rel"])}


def _graph_job(job: tuple) -> dict:
    moves, claims = job
    env = _W["env"]
    items, units = env.items(env.text(moves))
    return graph_arrays(items, units, _W["vocabs"], claims)


def build_graphs(game: str, variant: str, goal, kinds: list, vocabs: dict, jobs: list, workers: int, chunk: int = 64) -> list:
    """The graphs of the positions `jobs` = [(moves so far, claims)] in order. A Pool of spawned processes; called from a script file (never from stdin)."""
    import multiprocessing
    voc_json = {k: v.to_json() for k, v in vocabs.items()}
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_graph_init, initargs=(game, variant, goal, kinds, voc_json)) as pool:
        return pool.map(_graph_job, jobs, chunksize=chunk)


# ------------------------------------------------------------------------------------------------------------------------------ the ragged store and the batch

FIELDS = ("tok", "rel", "cstand", "cbind") + tuple(f"e{i}" for i in range(ARITY))


class Packed:
    """Many graphs as flat arrays with pointers (a field's rows of graph i are flat[ptr[i]:ptr[i + 1]])."""

    def __init__(self, flat: dict, ptr: dict):
        self.flat, self.ptr = flat, ptr
        self.n = len(ptr["tok"]) - 1

    def save(self, path: str) -> None:
        np.savez_compressed(path, **{f"f_{k}": v for k, v in self.flat.items()}, **{f"p_{k}": v for k, v in self.ptr.items()})

    @classmethod
    def load(cls, path: str) -> "Packed":
        z = np.load(path)
        return cls({k: z[f"f_{k}"] for k in FIELDS}, {k: z[f"p_{k}"] for k in FIELDS})

    def sizes(self, i: int) -> dict:
        return {k: int(self.ptr[k][i + 1] - self.ptr[k][i]) for k in ("tok", "rel", "cstand")}

    def batch(self, idx, pat: "np.ndarray | None" = None, claims: bool = False) -> "Batch":
        """The collation of the graphs `idx`: node features, batch vectors and the edge indices of each type offset into the batch. `claims` False leaves the claim nodes out (inputs 1 and 2)."""
        tok, rel, cst, batch_t, batch_f, batch_c = [], [], [], [], [], []
        edges = [[] for _ in range(ARITY)]
        binds = []
        to, fo, co = 0, 0, 0
        for b, i in enumerate(idx):
            sl = {k: slice(int(self.ptr[k][i]), int(self.ptr[k][i + 1])) for k in FIELDS}
            t, r = self.flat["tok"][sl["tok"]], self.flat["rel"][sl["rel"]]
            tok.append(t)
            rel.append(r)
            batch_t.append(np.full(len(t), b, np.int64))
            batch_f.append(np.full(len(r), b, np.int64))
            for k in range(ARITY):
                edges[k].append(self.flat[f"e{k}"][sl[f"e{k}"]] + np.array([fo, to], np.int32))
            if claims:
                c = self.flat["cstand"][sl["cstand"]]
                cst.append(c)
                batch_c.append(np.full(len(c), b, np.int64))
                binds.append(self.flat["cbind"][sl["cbind"]] + np.array([co, fo], np.int32))
                co += len(c)
            to += len(t)
            fo += len(r)
        return Batch(len(idx), np.concatenate(tok), np.concatenate(rel), np.concatenate(batch_t), np.concatenate(batch_f),
                     [np.concatenate(e).T for e in edges], np.concatenate(cst) if claims else np.zeros(0, np.int8), np.concatenate(batch_c) if claims else np.zeros(0, np.int64),
                     np.concatenate(binds).T if claims else np.zeros((2, 0), np.int32), pat[idx] if pat is not None else None)


def pack(graphs: list) -> Packed:
    flat, ptr = {}, {}
    for k in FIELDS:
        arrs = [g[k] for g in graphs]
        flat[k] = np.concatenate(arrs) if arrs else np.zeros(0)
        ptr[k] = np.concatenate([[0], np.cumsum([len(a) for a in arrs])]).astype(np.int64)
    return Packed(flat, ptr)


@dataclass
class Batch:
    n: int
    tok: np.ndarray
    rel: np.ndarray
    batch_t: np.ndarray
    batch_f: np.ndarray
    edges: list
    cstand: np.ndarray
    batch_c: np.ndarray
    binds: np.ndarray
    pat: "np.ndarray | None"
    dev: "dict | None" = None

    def to(self, device) -> "Batch":
        T = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dt)
        n_f = len(self.rel)
        d = {"tok": T(self.tok, torch.long), "rel": T(self.rel, torch.long), "bt": T(self.batch_t), "bf": T(self.batch_f), "cst": T(self.cstand, torch.long), "bc": T(self.batch_c),
             "kind": T(np.isin(self.rel, [RELS.index(x) + 1 for x in DERIVED]).astype(np.int64)), "present": torch.ones(n_f, dtype=torch.long, device=device),
             "pat": None if self.pat is None else T(self.pat, torch.float32), "n": self.n}
        eid = {}
        for i in range(ARITY):
            ei = T(self.edges[i], torch.long)
            eid[("fact", f"arg{i}", "term")] = ei
            eid[("term", f"rev_arg{i}", "fact")] = ei.flip(0)
        bi = T(self.binds, torch.long)
        eid[("claim", "binds", "fact")] = bi
        eid[("fact", "rev_binds", "claim")] = bi.flip(0)
        d["eid"] = eid
        return Batch(self.n, self.tok, self.rel, self.batch_t, self.batch_f, self.edges, self.cstand, self.batch_c, self.binds, self.pat, d)


# ------------------------------------------------------------------------------------------------------------------------------ the network

class FactNet(GP.GraphNet):
    """GraphNet's body (embeddings, HeteroConv over SAGEConv, residual, layer norms) over the edge types this graph has, and a NEW head: the mean of the fact nodes' vectors and of the term nodes' vectors (and, input 2, the counted pattern facts of 79.61 as a
    0/1 vector) into one hidden layer and one output for each target."""

    def __init__(self, n_term: int, n_rel: int, n_out: int, n_pat: int = 0, dim: int = GP.DIM, layers: int = GP.LAYERS, hidden: int = 512):
        super().__init__(n_term, n_rel, dim, layers, ARITY, 0)
        used = [et for et in FG.edge_types(ARITY, 0) if "removes" not in et[1] and "adds" not in et[1]]
        self.convs = nn.ModuleList([HeteroConv({et: SAGEConv(dim, dim) for et in used}, aggr="sum") for _ in range(layers)])
        del self.head
        self.standing = nn.Embedding(STANDING_N, dim)
        self.n_pat = n_pat
        self.out = nn.Sequential(nn.Linear(2 * dim + n_pat, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, B: Batch) -> torch.Tensor:
        d = B.dev
        x = {"term": self.term(d["tok"]), "fact": self.rel(d["rel"]) + self.kind(d["kind"]) + self.present(d["present"])}
        if len(d["cst"]):
            x["claim"] = self.rel(torch.full_like(d["cst"], FG_CLAIM_ID)) + self.standing(d["cst"]) + self.prob(torch.ones(len(d["cst"]), 1, device=d["cst"].device))
        eid = {et: e for et, e in d["eid"].items() if (et[0] != "claim" and et[2] != "claim") or "claim" in x}
        for conv, norm in zip(self.convs, self.norms):
            out = conv(x, eid)
            x = {t: x[t] + torch.relu(norm[t](out[t])) if t in out else x[t] for t in x}
        pools = []
        for node, b in (("fact", d["bf"]), ("term", d["bt"])):
            s = torch.zeros(d["n"], x[node].shape[1], device=b.device).index_add_(0, b, x[node])
            c = torch.zeros(d["n"], device=b.device).index_add_(0, b, torch.ones(len(b), device=b.device)).clamp_min(1.0)
            pools.append(s / c[:, None])
        h = torch.cat(pools + ([d["pat"]] if self.n_pat else []), 1)
        return self.out(h)

    def count(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        return {"parameters": tot, "body": sum(p.numel() for n, p in self.named_parameters() if not n.startswith("out.")), "head": sum(p.numel() for n, p in self.named_parameters() if n.startswith("out."))}


FG_CLAIM_ID = len(RELS) + 1 + 1          # the relation vocabulary's order: UNK, the RELS, MOVE, CLAIM


# ------------------------------------------------------------------------------------------------------------------------------ targets, the loss, training

HORIZONS = 4


@dataclass
class Targets:
    """The targets of anchors (all arrays over the same n anchors): Y [n, H, T] 0/1 (the later pattern facts and the three of another kind at each horizon, then END as the last column), V [n, H] whether the later position is in the record (END is always valid), R [n] the result (0, 1, 2)."""
    Y: np.ndarray
    V: np.ndarray
    R: np.ndarray

    def take(self, idx) -> "Targets":
        return Targets(self.Y[idx], self.V[idx], self.R[idx])


def n_out(T: int) -> int:
    return HORIZONS * T + 3


def loss_of(logits: torch.Tensor, Y: torch.Tensor, V: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """The mean log loss of the binary targets, each horizon's targets valid where the later position exists (END everywhere), averaged over horizons, plus the cross entropy of the result. Targets are the log losses 79.61 measures (the clip aside)."""
    B, H, T = Y.shape
    z = logits[:, :H * T].reshape(B, H, T)
    bce = nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="none")
    m = V[:, :, None].expand(B, H, T).clone()
    m[:, :, -1] = 1.0
    per_h = (bce * m).sum((0, 2)) / m.sum((0, 2)).clamp_min(1.0)
    ce = nn.functional.cross_entropy(logits[:, H * T:], R)
    return per_h.mean() + ce


def prefetched(make, jobs: list, ahead: int = 8):
    """Yield make(job) for each job in order, the next `ahead` of them being built by threads meanwhile (the collation of a batch is the slow part of a step; the device is not left waiting)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(make, j) for j in jobs[:ahead]]
        for i in range(len(jobs)):
            yield jobs[i], futs[i].result()
            futs[i] = None
            if i + ahead < len(jobs):
                futs.append(ex.submit(make, jobs[i + ahead]))


def device_of(name: str = "auto") -> torch.device:
    """The device: `name`, or the environment's FACT_NET_DEVICE, or the accelerator when there is one (a graph of a new size is a new program on it: see the 79.63 notes on why a run here uses the processor)."""
    import os
    name = os.environ.get("FACT_NET_DEVICE", name)
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def predict(net: FactNet, P: Packed, idx: np.ndarray, pat, claims: bool, T: int, device, batch_size: int = 256) -> tuple:
    """(probabilities [n, H, T], result probabilities [n, 3]) in the order of idx."""
    net.eval()
    ps, rs = [], []
    for _j, bt in prefetched(lambda jj: P.batch(jj, pat, claims), [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]):
        z = net(bt.to(device)).float()
        ps.append(torch.sigmoid(z[:, :HORIZONS * T]).reshape(len(z), HORIZONS, T).cpu().numpy())
        rs.append(torch.softmax(z[:, HORIZONS * T:], 1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(rs)


def held_loss(net: FactNet, P: Packed, idx: np.ndarray, tg: Targets, pat, claims: bool, device, batch_size: int = 256) -> float:
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for j, bt in prefetched(lambda jj: P.batch(jj, pat, claims), [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]):
            t = tg.take(j)
            z = net(bt.to(device))
            tot += float(loss_of(z, torch.from_numpy(t.Y).float().to(device), torch.from_numpy(t.V).float().to(device), torch.from_numpy(t.R).long().to(device))) * len(j)
            n += len(j)
    return tot / max(n, 1)


def train(P: Packed, tg: Targets, fit_idx: np.ndarray, held_idx: np.ndarray, vocabs: dict, *, pat=None, claims: bool = False, epochs: int = 10, lr: float = 1e-3, batch_size: int = 64, seed: int = 0, device=None,
          ckpt_dir=None, say=print, dim: int = GP.DIM, layers: int = GP.LAYERS, time_limit: "float | None" = None) -> tuple:
    """Train on the anchors `fit_idx` (the FIND anchors less the held-out games), read the HELD-OUT FIND anchors `held_idx` after each epoch (never CONFIRM), keep every epoch's state when `ckpt_dir` is given. -> (net with the best held-out epoch's weights, history, best epoch)."""
    from pathlib import Path
    torch.manual_seed(seed)
    device = device or device_of()
    T = tg.Y.shape[2]
    net = FactNet(len(vocabs["term"]), len(vocabs["rel"]), n_out(T), 0 if pat is None else pat.shape[1], dim, layers).to(device)
    with torch.no_grad():
        base = np.clip(tg.Y[fit_idx].mean(0), 1e-4, 1 - 1e-4)                         # the bias of each output starts at the log odds of its base rate on the anchors fitted
        bias = np.concatenate([np.log(base / (1 - base)).reshape(-1), np.log(np.clip(np.bincount(tg.R[fit_idx], minlength=3) / len(fit_idx), 1e-4, 1))])
        net.out[2].bias.copy_(torch.from_numpy(bias.astype(np.float32)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    hist, best, best_state, t0 = [], (1e9, 0), None, time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(fit_idx)
        tot, n = 0.0, 0
        jobs = [np.sort(order[i:i + batch_size]) for i in range(0, len(order), batch_size)]
        for j, bt in prefetched(lambda jj: P.batch(jj, pat, claims), jobs):
            t = tg.take(j)
            opt.zero_grad()
            z = net(bt.to(device))
            loss = loss_of(z, torch.from_numpy(t.Y).float().to(device), torch.from_numpy(t.V).float().to(device), torch.from_numpy(t.R).long().to(device))
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
            n += len(j)
            if time_limit and time.perf_counter() - t0 > time_limit:
                break
        hl = held_loss(net, P, held_idx, tg, pat, claims, device)
        hist.append({"epoch": ep, "train": tot / max(n, 1), "held": hl, "seconds": time.perf_counter() - t0})
        say(f"epoch {ep}: training loss {tot / max(n, 1):.4f}, held-out FIND loss {hl:.4f}, elapsed {time.perf_counter() - t0:.0f} s")
        if ckpt_dir is not None:
            torch.save(net.state_dict(), Path(ckpt_dir) / f"epoch_{ep:02d}.pt")
        if hl < best[0]:
            best = (hl, ep)
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
    net.load_state_dict(best_state)
    return net, hist, best[1]
