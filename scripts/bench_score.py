"""PLAN 79.101, THE SCORER OF THE BENCH (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105, 104, 103, 98).

A measure script of the sleep side: it names no object of any game and runs no engine. Takes one or more directories of saved positions (`bench_print record`, one JSON file per position, the form written in the head of `rust/engine/tactics/src/subgoal/bench.rs`; a directory is a set) and, for each ORDER of `scripts/bench_orders.py`, REPLAYS a best-first reading over each saved tree: the frontier starts as the roots (the items with no parent); the item of the greatest priority is opened; opening an item puts the items made by it (its children) on the frontier; an item with `same_as` is answered, at no cost, when the item it stands for is opened (`--same-as off` pays for it); the replay ends when every `on_answer` item is opened. THE COUNT OF ITEMS OPENED (the answered ones not counted) is the score of the order on that position: the fewer the better; it does not depend on the machine.

A position is scored only where it was read WHOLE (`whole`) and has something to open (`on_answer` items); the others are counted and said. Positions that settled by a proof and by an estimate (`settled`) are scored apart. Prints OBS lines and a table per set and per kind of answer and over all: for each order, positions scored, the median and the mean of items opened, the share of the tree opened (the mean over positions of opened over items made), and how many positions it opens fewer, the same, more than main's key.

    python scripts/bench_score.py <dir> [<dir> ...] [--same-as on|off] [--right-only] [--json out.json]

`--right-only` leaves out the positions whose first step was not the set's answer (`answer_right` false), counted apart: an order is then judged only where the engine's answer was the right one.

Ties between items of equal priority are broken by the item made first (the lower id), as the heap breaks them by its sequence number.
"""
import heapq
import importlib.util
import json
import os
import statistics
import sys

# the orders, loaded by path (the scripts folder is no package)
_SPEC = importlib.util.spec_from_file_location("bench_orders", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_orders.py"))
bench_orders = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench_orders)


def load(path):
    """One saved position."""
    with open(path) as f:
        return json.load(f)


def lines_of(items):
    """For each item id, the items from the root to it (itself last)."""
    by_id = {i["id"]: i for i in items}
    memo = {}

    def line(i):
        if i["id"] in memo:
            return memo[i["id"]]
        p = by_id.get(i["parent"]) if i["parent"] is not None else None
        r = (line(p) if p else []) + [i]
        memo[i["id"]] = r
        return r

    sys.setrecursionlimit(100000)
    for i in items:
        line(i)
    return memo


def replay(position, order, same_as=True):
    """Replay a best-first reading of the saved tree in `order` (a function of an item and its line, the greater first). Returns the ids of the items opened and paid for, in the order they were opened, or None where the answer's items are never all reached (a tree that cannot be replayed)."""
    items = position["items"]
    by_id = {i["id"]: i for i in items}
    lines = lines_of(items)
    # the rank of an item in the order: the greater priority first, then the item made first
    ranked = sorted(items, key=lambda i: (order(i, lines[i["id"]]), -i["id"]), reverse=True)
    rank = {i["id"]: r for r, i in enumerate(ranked)}
    children = {}
    for i in items:
        if i["parent"] is not None and i["parent"] in by_id:
            children.setdefault(i["parent"], []).append(i["id"])
    answered_by = {}
    if same_as:
        for i in items:
            if i["same_as"] is not None and i["same_as"] in by_id:
                answered_by.setdefault(i["same_as"], []).append(i["id"])
    need = {i["id"] for i in items if i["on_answer"]}
    is_open = set()
    paid = []
    heap = []
    queued = set()

    def push(i):
        if i in queued:
            return
        queued.add(i)
        heapq.heappush(heap, (rank[i], i))

    def open_item(i, cost):
        # open `i`; the items the memory answers by it are opened at no cost, and the children of each go on the frontier
        stack = [(i, cost)]
        while stack:
            j, c = stack.pop()
            if j in is_open:
                continue
            is_open.add(j)
            need.discard(j)
            if c:
                paid.append(j)
            for k in children.get(j, ()):
                s = by_id[k]["same_as"]
                if same_as and s is not None and s in is_open:
                    stack.append((k, False))
                else:
                    push(k)
            for k in answered_by.get(j, ()):
                if k in queued and k not in is_open:
                    stack.append((k, False))

    for i in items:
        if i["parent"] is None or i["parent"] not in by_id:
            if same_as and i["same_as"] is not None and i["same_as"] in is_open:
                continue
            push(i["id"])
    while need and heap:
        _, j = heapq.heappop(heap)
        if j in is_open:
            continue
        open_item(j, True)
    return None if need else paid


def score_dir(path, names, same_as, right_only=False):
    """The positions of one directory, scored under every order: returns (rows, unscored) where a row is (id, settled, items made, {order: items opened})."""
    rows, unscored = [], {"not whole": 0, "nothing to open": 0, "no answer": 0, "wrong first step": 0, "cannot be replayed": 0}
    for f in sorted(os.listdir(path)):
        if not f.endswith(".json"):
            continue
        d = load(os.path.join(path, f))
        if not d["whole"]:
            unscored["not whole"] += 1
            continue
        if right_only and not d["answer_right"]:
            unscored["wrong first step"] += 1
            continue
        if d["settled"] == "none":
            unscored["no answer"] += 1
            continue
        if not any(i["on_answer"] for i in d["items"]):
            unscored["nothing to open"] += 1
            continue
        got = {}
        for n in names:
            r = replay(d, bench_orders.ORDERS[n], same_as)
            if r is None:
                got = None
                break
            got[n] = len(r)
        if got is None:
            unscored["cannot be replayed"] += 1
            continue
        rows.append((d["id"], d["settled"], len(d["items"]), got))
    return rows, unscored


def table(label, rows, names):
    """The OBS lines of one table: for each order, positions scored, median and mean items opened, the share of the tree, and positions with fewer / the same / more than main's key."""
    out = []
    for n in names:
        opened = [r[3][n] for r in rows]
        if not opened:
            out.append("OBS 79.101 bench score: %s | %s | positions scored 0" % (label, n))
            continue
        share = statistics.mean(r[3][n] / r[2] for r in rows)
        fewer = sum(1 for r in rows if r[3][n] < r[3]["main_key"])
        same = sum(1 for r in rows if r[3][n] == r[3]["main_key"])
        more = sum(1 for r in rows if r[3][n] > r[3]["main_key"])
        out.append("OBS 79.101 bench score: %s | %s | positions scored %d | items opened: median %.1f, mean %.1f | share of the tree opened %.4f | against main's key: fewer %d, same %d, more %d" % (
            label, n, len(rows), statistics.median(opened), statistics.mean(opened), share, fewer, same, more))
    return out


def main(argv):
    same_as = True
    right_only = False
    out_json = None
    dirs = []
    i = 0
    while i < len(argv):
        if argv[i] == "--same-as":
            same_as = argv[i + 1] != "off"
            i += 2
        elif argv[i] == "--right-only":
            right_only = True
            i += 1
        elif argv[i] == "--json":
            out_json = argv[i + 1]
            i += 2
        else:
            dirs.append(argv[i])
            i += 1
    if not dirs:
        print(__doc__)
        return 2
    names = list(bench_orders.ORDERS)
    everything = []
    result = {}
    print("OBS 79.101 bench score: orders %s; same_as answered at no cost: %s" % (", ".join(names), "on" if same_as else "off"))
    for d in dirs:
        rows, unscored = score_dir(d, names, same_as, right_only)
        label = os.path.basename(os.path.normpath(d))
        print("OBS 79.101 bench score: %s: positions scored %d; not scored %s" % (label, len(rows), unscored))
        for kind in ("proof", "estimate"):
            sub = [r for r in rows if r[1] == kind]
            if sub:
                for l in table("%s, settled by %s" % (label, kind), sub, names):
                    print(l)
        everything.extend(rows)
        result[label] = rows
    if len(dirs) > 1:
        for kind in ("proof", "estimate"):
            sub = [r for r in everything if r[1] == kind]
            if sub:
                for l in table("all sets, settled by %s" % kind, sub, names):
                    print(l)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(result, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
