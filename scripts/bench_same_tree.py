"""PLAN 79.101, the second of its four tests: THE SAVED TREE DOES NOT DEPEND ON THE ORDER OF THE READING (SYSTEM_SPEC 11 block "How ideas are handled, and the bench").

A measure script of the sleep side: it names no object of any game. Takes two directories of saved positions (`bench_print record`), the same positions read whole in two orders (the weight of a line on and off: `--weight on|off` changes only the key, hence only the order of the reading), and compares, per position, the SET of items by what each says and where it hangs, never by id: the signature of an item is its kind (`what`), whose goal and move, and the signature of its parent (so it is a signature of the whole line from the root): the SHAPE of the tree. The counts each item carries as it was made (own moves made, distance, alternatives, replies, lacks) are compared beside it and counted apart. Order, weight, key, ids and whether it was opened are left out (they are the order's). Prints one OBS line a position: items in each, items in both, items only in one, and the kinds of the ones that differ, then a summary. Exit code 0 where every position has the same shape.

    python scripts/bench_same_tree.py <dir A> <dir B>
"""
import collections
import json
import os
import sys

FULL = ("made", "distance", "alts", "replies", "lacks")


def signatures(items, fields):
    """The signature of each item: its kind, whose goal and move, the fields asked for, and its parent's signature (the lines are not deep)."""
    by_id = {i["id"]: i for i in items}
    memo = {}

    def sig(i):
        if i["id"] in memo:
            return memo[i["id"]]
        p = by_id.get(i["parent"]) if i["parent"] is not None else None
        s = (i["what"], i["goal_side"], i["to_move"]) + tuple(i[f] for f in fields) + (sig(p) if p else None,)
        memo[i["id"]] = s
        return s

    sys.setrecursionlimit(100000)
    return [sig(i) for i in items]


def main(a, b):
    names = sorted(f for f in os.listdir(a) if f.endswith(".json"))
    same_all = True
    total = collections.Counter()
    for f in names:
        if not os.path.exists(os.path.join(b, f)):
            print("OBS 79.101 same tree: %s: missing in the second directory" % f)
            same_all = False
            continue
        da, db = json.load(open(os.path.join(a, f))), json.load(open(os.path.join(b, f)))
        ca, cb = collections.Counter(signatures(da["items"], ())), collections.Counter(signatures(db["items"], ()))
        fa, fb = collections.Counter(signatures(da["items"], FULL)), collections.Counter(signatures(db["items"], FULL))
        full_diff = sum((fa - fb).values()) + sum((fb - fa).values())
        only_a, only_b = ca - cb, cb - ca
        both = sum((ca & cb).values())
        kinds = collections.Counter(k[0] for k in list(only_a.elements()) + list(only_b.elements()))
        same = not only_a and not only_b
        same_all &= same
        total["positions"] += 1
        total["same"] += same
        total["items_a"] += len(da["items"])
        total["items_b"] += len(db["items"])
        total["both"] += both
        total["only_a"] += sum(only_a.values())
        total["only_b"] += sum(only_b.values())
        total["full_diff"] += full_diff
        print("OBS 79.101 same tree: %s: items %d and %d; shape in both %d; only in the first %d; only in the second %d; opened %d and %d; kinds of the ones that differ %s; items whose counts as made differ (either side) %d; %s" % (
            da["id"], len(da["items"]), len(db["items"]), both, sum(only_a.values()), sum(only_b.values()),
            da["opened"], db["opened"], dict(kinds) if kinds else "none", full_diff, "SAME SHAPE" if same else "DIFFERENT SHAPE"))
    print("OBS 79.101 same tree summary: positions %d; with the same shape %d; items %d and %d; shape in both %d; only in the first %d; only in the second %d; items whose counts as made differ %d" % (
        total["positions"], total["same"], total["items_a"], total["items_b"], total["both"], total["only_a"], total["only_b"], total["full_diff"]))
    return 0 if same_all else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
