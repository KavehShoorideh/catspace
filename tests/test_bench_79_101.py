"""PLAN 79.101 (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"): the tests of the bench's scorer and its orders. Test (i) of the plan: THE REPLAY IS TRUE, on three small saved files kept as fixtures (`tests/fixtures/bench_79_101/*.json`: the first sixty openings of three positions of the smoke run of the recorder, the items they made kept, the rest of the unopened ones thinned; written by the recorder, cut by a one-off script, nothing in them edited but the cut). The recorder itself (Rust) is tested in `rust/engine/tactics/tests/bench_79_101.rs`; the second test of the plan (the saved tree does not depend on the order) is `scripts/bench_same_tree.py`, printed.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "bench_79_101"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SCORE = _load("bench_score")
ORDERS = SCORE.bench_orders
SAME = _load("bench_same_tree")


def _fixture(name):
    return json.loads((FIX / (name + ".json")).read_text())


def _item(i, parent=None, **kw):
    base = dict(id=i, reading=1, parent=parent, what="position", goal=1, goal_side="ours", to_move="ours", made=0, distance=0, alts=0, replies=None, weight=1.0, lacks=None,
                key=dict(gain=1.0, chance=1.0, moves=1), estimate=None, stake=None, opened=False, order=None, outlook="unread", same_as=None, on_answer=False)
    base.update(kw)
    return base


def test_replay_in_the_recorded_order_opens_exactly_the_recorded_order():
    """(i) THE REPLAY IS TRUE: with the answer put at the last item the reading opened, the replay in order (b) opens the items in exactly the saved order, on each of three positions."""
    for name in ("353hn", "dML7p", "htmoH"):
        d = _fixture(name)
        opened = sorted((i for i in d["items"] if i["order"] is not None), key=lambda i: i["order"])
        assert len(opened) == 60 and [i["order"] for i in opened] == list(range(1, 61)), name
        for i in d["items"]:
            i["on_answer"] = i["id"] == opened[-1]["id"]
        got = SCORE.replay(d, ORDERS.opened, same_as=False)
        print("OBS 79.101 replay: %s: saved order of %d openings, replay opened %d, equal %s" % (name, len(opened), len(got), got == [i["id"] for i in opened]))
        assert got == [i["id"] for i in opened], name


def test_replay_of_the_fixture_answer_is_a_prefix_of_the_recorded_order():
    """The answer as it was saved (two items): the replay in order (b) stops at the last of them, having opened the recorded order up to it and nothing else."""
    for name in ("353hn", "dML7p", "htmoH"):
        d = _fixture(name)
        by_order = sorted((i for i in d["items"] if i["order"] is not None), key=lambda i: i["order"])
        last = max(i["order"] for i in d["items"] if i["on_answer"])
        got = SCORE.replay(d, ORDERS.opened, same_as=False)
        assert got == [i["id"] for i in by_order[:last]], name


def test_every_order_reaches_the_answer_and_opens_no_more_than_the_tree():
    for name in ("353hn", "dML7p", "htmoH"):
        d = _fixture(name)
        for n, f in ORDERS.ORDERS.items():
            got = SCORE.replay(d, f, same_as=True)
            assert got is not None and 1 <= len(got) <= len(d["items"]), (name, n)
            # only items whose parents were opened before them are opened
            seen = set()
            by_id = {i["id"]: i for i in d["items"]}
            for j in got:
                p = by_id[j]["parent"]
                assert p is None or p in seen or p not in by_id or by_id[j]["same_as"] is not None, (name, n, j)
                seen.add(j)


def test_a_hand_made_tree_scores_as_the_orders_say():
    # two roots; the answer is the child of root 1; breadth opens both roots first, a weight order opens the heavy one
    items = [_item(0, None, made=0, weight=0.1), _item(1, None, made=0, weight=0.9), _item(2, 0, made=1, weight=0.1, on_answer=True), _item(3, 1, made=1, weight=0.9)]
    d = dict(id="t", whole=True, settled="proof", items=items)
    assert SCORE.replay(d, ORDERS.weight, same_as=True) == [1, 3, 0, 2]
    # the heavy line is the answer's: the weight order reaches it in two openings
    items2 = [_item(0, None, weight=0.1), _item(1, None, weight=0.9), _item(2, 1, weight=0.9, on_answer=True), _item(3, 0, weight=0.1)]
    d2 = dict(id="t2", whole=True, settled="proof", items=items2)
    assert SCORE.replay(d2, ORDERS.weight, True) == [1, 2]
    # fewer own moves first ties between the two roots and goes by the item made first: root 0 is opened before root 1
    assert SCORE.replay(d2, ORDERS.breadth, True)[:1] == [0]


def test_same_as_answers_an_item_at_no_cost_and_off_pays_for_it():
    # item 2 (child of 0) stands for the same entry as item 1: opening 1 answers 2 without a count; the answer is item 3, the child of 2
    items = [_item(0, None), _item(1, None, same_as=None), _item(2, 0, same_as=1), _item(3, 2, on_answer=True)]
    d = dict(id="s", whole=True, settled="proof", items=items)
    order = lambda item, line: -item["id"]  # opens the item made first
    on = SCORE.replay(d, order, True)
    off = SCORE.replay(d, order, False)
    assert on == [0, 1, 3] and off == [0, 1, 2, 3], (on, off)


def test_main_key_is_the_ratio_dead_items_least_then_fewer_alternatives():
    a = _item(0, key=dict(gain=1.0, chance=1.0, moves=2), alts=3)
    b = _item(1, key=dict(gain=1.0, chance=1.0, moves=4), alts=0)
    dead = _item(2, key=dict(gain=1.0, chance=0.0, moves=1))
    tie = _item(3, key=dict(gain=1.0, chance=1.0, moves=2), alts=1)
    f = ORDERS.main_key
    assert f(a, [a]) > f(b, [b]) > f(dead, [dead])
    assert f(tie, [tie]) > f(a, [a])


def test_the_same_tree_comparison_sees_a_different_shape_and_an_equal_one(tmp_path):
    d = _fixture("htmoH")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "p.json").write_text(json.dumps(d))
    (b / "p.json").write_text(json.dumps(d))
    assert SAME.main(str(a), str(b)) == 0
    d2 = json.loads(json.dumps(d))
    d2["items"][-1]["what"] = "something else"
    (b / "p.json").write_text(json.dumps(d2))
    assert SAME.main(str(a), str(b)) == 1
