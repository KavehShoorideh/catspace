"""Step 2: the ceiling by hand. A few hand-written facts, each scored alone as a cut on the logged moves.

EXPERIMENT ONLY. Each fact is asked only where the outside engine's exchange count calls the move fine,
because that is where the count has nothing to say.

Usage: python -m catspace.incubator.analyst.experiments.sf_prune.hand_facts --units units_d20.pkl
"""
from __future__ import annotations

import argparse

from catspace.incubator.analyst.experiments.sf_prune.score import ENEMY, OWN, Units, bits, print_score


def hand_facts(u: Units) -> dict:
    we_threaten = u.enemy_any(bits(ENEMY, ["count_win"]))
    new_win = u.own_any(bits(OWN, ["count_win", "count_win_new"]))
    return {
        "leaves_a_count_win": u.own_any(bits(OWN, ["count_win"])),
        "makes_a_new_count_win": new_win,
        "new_count_win_and_no_answer": new_win & ~we_threaten & u.literal("not_attacks_king"),
        "unguards_a_unit": u.own_any(bits(OWN, ["lost_defender", "attacked", "more_attackers"])),
        "guard_is_pinned": u.own_any(bits(OWN, ["attacked", "no_free_defender"]), forbid=bits(OWN, ["undefended"])),
        "opens_a_line_onto_a_unit": u.own_any(bits(OWN, ["newly_attacked", "attacked_by_lower"]), forbid=bits(OWN, ["is_moved"])),
        "other_side_ends_in_one": u.literal("ends_in_one"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="units_d20.pkl")
    args = ap.parse_args()
    u = Units(args.units)
    opened = u.opened()
    target_total = u.union(u.target)
    print(f"OBS hand opened {opened} positions; logged moves {u.n}; lost {int(u.lost.sum())}, mattered {int(u.mattered.sum())}")
    print(f"OBS hand target (under logged lost moves the exchange count calls fine) {target_total} positions = "
          f"{100.0 * target_total / opened:.2f} percent of opened")
    fine = u.count_ok
    for name, flag in hand_facts(u).items():
        print_score(f"hand {name}", u.score(flag, fine), opened, target_total)
    any_flag = None
    for flag in hand_facts(u).values():
        any_flag = flag if any_flag is None else any_flag | flag
    print_score("hand ANY_OF_THE_SEVEN", u.score(any_flag, fine), opened, target_total)


if __name__ == "__main__":
    main()
