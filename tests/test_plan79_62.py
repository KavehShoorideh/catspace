"""PLAN 79.62 (SYSTEM_SPEC 11 blocks "A second engine beside the first: the fact engine" and "Frames and facts are one object"; ledger rows 62, 61, 34; piece: the fact engine's record over layers 0 to 3). THE GATE, fast.
The Rust half is rust/engine/tactics/tests/frames_79_62.rs (the record's shape; `ask` answers the same at a fixed budget on the recording copy of a game; an instance falls when a row of its support changes and stands when none does; narrow inside reach inside wide;
the pattern's ground rows hold in the position): this file runs it and reads its OBS lines. The Python half: part D's canonical form is the same for two instances that differ only by their places, differs when the structure differs; the claim nodes of part F appear in the
graph; no layer source of this plan names an object of the game (a comment included)."""
import re
import subprocess
from pathlib import Path

from catspace.incubator.analyst.discovery import frames_79_62_measure as M
from catspace.incubator.analyst.discovery import fact_graph as FG

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "engine"
WORDS = r"\b(king\w*|queen\w*|rook\w*|bishop\w*|knight\w*|pawn\w*|castl\w*|promot\w*|en passant|checks?|mates?|stalemate|uci|fen|san|chess\w*|shakmaty|[a-h][1-8])\b"


def lit(rel, *args):
    return {"relation": rel, "args": list(args), "neg": False}


def instance(side_a, place_a, place_b, place_c, kind_x="K1", kind_y="K2"):
    """An instance's pattern as the harness writes it: the mover's unit, a unit of the other side, the mover's unit bearing on and able to move to the other's place."""
    return [lit("tempo", "?us"), lit("unit", "?us", kind_x, place_a), lit("unit", "?them", kind_y, place_b), lit("differ", "?us", "?them"),
            lit("bear", "?us", kind_x, place_a, place_b), lit("may_move", "?us", kind_x, place_a, place_b), lit("may_move", "?us", kind_x, place_a, place_c)]


def test_79_62_the_rust_gate_passes_and_prints_its_observations():
    res = subprocess.run(["cargo", "test", "--release", "--offline", "-p", "cs_tactics", "--test", "frames_79_62", "--", "--nocapture"], cwd=ENGINE, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    obs = [x for x in res.stdout.splitlines() if x.startswith("OBS 79.62")]
    assert len(obs) == 3, obs
    assert "test result: ok. 3 passed" in res.stdout
    for x in obs:
        print(x)


def test_79_62_the_canonical_form_is_the_same_for_two_instances_that_differ_only_by_places():
    a = instance("us", "?p0", "?p1", "?p2")
    b = instance("us", "?p7", "?p3", "?p9")                       # the same structure, the holes named otherwise
    c = instance("us", "?p0", "?p1", "?p1")                       # the free end is the target's place: another structure
    d = instance("us", "?p0", "?p1", "?p2", kind_x="K9")           # another kind
    ka = M.form_key(a, ["?p0", "?p2"], ["them:K2"], [])
    kb = M.form_key(b, ["?p7", "?p9"], ["them:K2"], [])
    kc = M.form_key(c, ["?p0", "?p1"], ["them:K2"], [])
    kd = M.form_key(d, ["?p0", "?p2"], ["them:K2"], [])
    assert ka == kb
    assert len({ka, kc, kd}) == 3
    # the order of the literals does not matter either
    assert M.form_key(list(reversed(a)), ["?p0", "?p2"], ["them:K2"], []) == ka
    # and the hash without anonymous places is sensitive to the names: the default of graph_hash is unchanged
    rows = [["unit", "us", "K1", "x"]]
    assert FG.graph_hash(rows) == FG.graph_hash(rows, None) and FG.graph_hash(rows) != FG.graph_hash([["unit", "us", "K1", "y"]])
    print(f"OBS 79.62 D canonical form: two instances that differ only by the names of their places hash alike ({ka}); another structure ({kc}) and another kind ({kd}) hash apart")


def test_79_62_the_claim_nodes_appear_in_the_graph_with_their_edges_and_their_standing():
    facts = [["unit", "us", "K1", "x"], ["unit", "them", "K2", "y"], ["bear", "us", "K1", "x", "y"]]
    claims = [{"lemma": "frame:1", "prob": 1.0, "facts": [0, 1], "standing": FG.STANDINGS.index("fact")}, {"lemma": "frame:2", "prob": 0.5, "facts": [1], "standing": FG.STANDINGS.index("belief")}]
    d = FG.graph_of(facts, [], {"derived": ["bear"]}, claims)
    assert d.tokens["claim"] == ["claim", "claim"]
    assert d[("claim", "binds", "fact")].edge_index.shape[1] == 3 and d[("fact", "rev_binds", "claim")].edge_index.shape[1] == 3
    assert d["claim"].prob.flatten().tolist() == [1.0, 0.5] and d["claim"].standing.tolist() == [0, 3]
    none = FG.graph_of(facts, [], {"derived": ["bear"]})
    assert none.tokens["claim"] == [] and none[("claim", "binds", "fact")].edge_index.shape[1] == 0
    assert FG.graph_hash_with_claims(facts, claims) != FG.graph_hash(facts) and FG.graph_hash_with_claims(facts, []) == FG.graph_hash(facts)
    print("OBS 79.62 F claim nodes: 2 claim nodes with 3 binds edges, their reverse edges, probability and standing features; the hash with the claims differs from the hash without")


def test_79_62_the_statement_json_the_candidates_are_written_in_has_the_keys_the_store_reads():
    s = M.statement_json("k", instance("us", "?p0", "?p1", "?p2"), {"kind": "belief", "probability": 0.5, "count": 12})
    assert set(s) == {"id", "pattern", "says", "standing", "holder", "also"} and s["says"] == {"kind": "holds"} and s["holder"] == "ours"
    assert all(set(l) == {"relation", "args", "neg"} for l in s["pattern"])


def test_79_62_no_layer_source_of_the_plan_names_an_object_of_the_first_game():
    seen = []
    for p in [ENGINE / "tactics" / "src" / "frames.rs", ROOT / "catspace" / "incubator" / "analyst" / "discovery" / "frames_79_62_measure.py", ROOT / "catspace" / "incubator" / "analyst" / "discovery" / "frames_79_62_graph.py"]:
        hit = re.search(WORDS, p.read_text(), flags=re.I)
        assert hit is None, (p.name, hit.group(0) if hit else None)
        seen.append(p.name)
    print(f"OBS 79.62 scan: {len(seen)} sources (comments and strings included) name no object of the first game: {seen}")
