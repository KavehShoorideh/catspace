"""PLAN 79.62 PART F, THE GRAPH INPUT MADE READY (SYSTEM_SPEC 11 "Frames and facts are one object", item (v): the predictor takes the fact store as a graph with typed nodes, units, places, facts, matched frames; ledger row 62; piece: the fact engine's input).
The claim node type of fact_graph.py (kept empty since plan 78.20) is filled with the instances of a state: a claim node whose edges (claim, binds, fact) go to the rows of the units of the instance's support and of its outcome, with the claim's standing as a feature. No network is trained here.
  python frames_79_62_graph.py <tag>      reads the rows the find run <tag> wrote with the rows of their positions, builds the graph of each position with its claims, hashes it, verifies the claim nodes are there, and prints OBS lines.
Names no object of the game.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from catspace.incubator.analyst.discovery import fact_graph as FG
from catspace.io import paths

VOCAB = {"derived": ["bear", "may_move"]}


def claim_of(r: dict, facts: list) -> dict | None:
    """The claim of one instance: the rows of the units its support names (the units that move or are taken, at the root) and the rows of the units it wins that stand in the position; standing from the instance's record (a fact)."""
    index = {tuple(f): i for i, f in enumerate(facts)}
    bound = []
    for row in r["claim_units"]:
        i = index.get(tuple(row))
        if i is not None and i not in bound:
            bound.append(i)
    for side, kind, place in r["won_units"]:
        i = index.get(("unit", side, kind, place))
        if i is not None and i not in bound:
            bound.append(i)
    if not bound:
        return None
    return {"lemma": f"frame:{r['key']}", "prob": 1.0, "facts": bound, "standing": FG.STANDINGS.index(r["standing"])}


def build(rows: list) -> list:
    """(position facts, bindings) of every position the run wrote the rows of."""
    pos = {(r["g"], r["ply"]): r for r in rows if r["t"] == "pos" and "facts" in r}
    claims: dict = {}
    for r in rows:
        if r["t"] == "inst" and "facts" in r:
            c = claim_of(r, r["facts"])
            if c:
                claims.setdefault((r["g"], r["ply"]), []).append(c)
    out = []
    for k, p in sorted(pos.items()):
        out.append((k, p["facts"], claims.get(k, [])))
    for r in rows:
        if r["t"] == "inst" and "facts" in r and (r["g"], r["ply"]) not in pos:
            out.append(((r["g"], r["ply"]), r["facts"], claims.get((r["g"], r["ply"]), [])))
    return out


def main() -> int:
    tag = sys.argv[1]
    d = Path(paths.experiment("frames_79_62", tag, "x")).parent
    rows = []
    for f in sorted(d.glob("find_*.jsonl")):
        rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    graphs = build(rows)
    with_claims = [g for g in graphs if g[2]]
    hashes, hashes_plain, n_claims, n_facts, bad = set(), set(), 0, [], 0
    for _k, facts, claims in graphs:
        data = FG.graph_of(facts, [], VOCAB, claims)
        n = len(claims)
        n_claims += n
        n_facts.append(len(facts))
        ok = len(data.tokens["claim"]) == n and data["claim"].prob.shape[0] == n and data["claim"].standing.shape[0] == n
        if n:
            ok = ok and data[("claim", "binds", "fact")].edge_index.shape[1] == sum(len(c["facts"]) for c in claims) and data[("fact", "rev_binds", "claim")].edge_index.shape[1] == sum(len(c["facts"]) for c in claims)
        bad += 0 if ok else 1
        h = FG.graph_hash_with_claims(facts, claims, VOCAB)
        assert h == FG.graph_hash_with_claims(facts, claims, VOCAB), "the hash is deterministic"
        hashes.add(h)
        hashes_plain.add(FG.graph_hash(facts, VOCAB))
    print(f"OBS 79.62 F: {len(graphs)} position graphs built from the run {tag} ({len(with_claims)} with at least one claim node, {n_claims} claim nodes in all), fact nodes per graph {sum(n_facts) / max(1, len(n_facts)):.0f} on average")
    print(f"OBS 79.62 F: claim nodes present with their binds edges, their reverse edges, their probability and standing features in {len(graphs) - bad} of {len(graphs)} graphs")
    print(f"OBS 79.62 F: distinct graph hashes with claims {len(hashes)}, without claims {len(hashes_plain)}; hashed twice with the same result in every graph")
    both = sum(1 for _k, facts, claims in with_claims if FG.graph_hash_with_claims(facts, claims, VOCAB) != FG.graph_hash(facts, VOCAB))
    print(f"OBS 79.62 F: of the {len(with_claims)} graphs with claims the hash with the claims differs from the hash without in {both}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
