"""PLAN 79.101, THE ORDERS OF THE BENCH (SYSTEM_SPEC 11 block "How ideas are handled, and the bench"; ledger rows 105, 104, 103, 98).

EXPERIMENTS ONLY. An invented number may be tried here and NEVER goes to main (SYSTEM_SPEC 11 (c)): an order that wins on the bench is wired into the engine by its own plan, with its numbers counted from the engine's own rows, not copied from here. A measure script of the sleep side: it names no object of any game.

One small function per order. An order takes an ITEM of a saved position (the dict of the form written in the head of `rust/engine/tactics/src/subgoal/bench.rs`) and its LINE (the items from the root to it, itself last) and gives a sortable value: the GREATER is opened first. Ties are broken by the scorer (the item made first), never here. `ORDERS` is the table the scorer reads: name -> function; `RANDOM_SEEDS` the seeds of the floor.

    (a) main_key     the key as main made it when the item was put in the heap: gain times chance over the moves (an item of chance nought or gain not above nought the least), then the fewer alternatives first (`Key::cmp`, subgoal/mod.rs)
    (b) opened       the order the whole reading opened them in (an item never opened last): what the recorded reading itself did
    (c) fewest_lacks the fewer things the picture lacks first (an item with no picture read last)
    (d) weight       the weight of the line, the greater first (`Open::weight`)
    (e) stake_weight stake times weight (`order.rs` `expected`, certainty one), then the fewer own moves first; an item that carries no stake has the stake one
    (f) breadth      the fewer own moves made first
    (g) random_<s>   a fixed random number for each item, five seeds: the floor
"""
import random

RANDOM_SEEDS = (1, 2, 3, 4, 5)
LEAST = float("-inf")


def main_key(item, line):
    k = item["key"]
    if k["chance"] <= 0.0 or k["gain"] <= 0.0:
        return (0, 0.0, 0)
    return (1, k["gain"] * k["chance"] / max(k["moves"], 1e-9), -item["alts"])


def opened(item, line):
    return (1, -item["order"]) if item["order"] is not None else (0, 0)


def fewest_lacks(item, line):
    return (1, -item["lacks"]) if item["lacks"] is not None else (0, 0)


def weight(item, line):
    return item["weight"]


def stake_weight(item, line):
    stake = item["stake"] if item["stake"] is not None else 1.0
    return (stake * item["weight"], -item["made"])


def breadth(item, line):
    return -item["made"]


def random_order(seed):
    def f(item, line):
        return random.Random(seed * 1000003 + item["id"]).random()
    return f


ORDERS = {"main_key": main_key, "opened": opened, "fewest_lacks": fewest_lacks, "weight": weight, "stake_weight": stake_weight, "breadth": breadth}
for _s in RANDOM_SEEDS:
    ORDERS["random_%d" % _s] = random_order(_s)
