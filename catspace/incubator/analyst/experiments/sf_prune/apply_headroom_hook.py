"""Write the headroom counting hook into a copy of the outside engine's search source.

EXPERIMENT ONLY (docs/IDEAS.md, "When to stop reading replies"). Nothing in the engine reads this.

The hook counts; it changes no decision of the search. For one thread it reports, per `go`:

  nodes        positions the search opened
  before_cut   positions under the moves a place tried before the move that cut there
  lost1/lost2  positions under moves that failed low and whose bound is at least LOSS[0] / LOSS[1]
               internal units under the standing evaluation of the place (the mover is not attacked)
  either       before_cut or lost1, no position counted twice
  k0..k3       lost1 by kind: capture / quiet, each split by what the exchange count says (>= 0, < 0)
  n0..n3       how many such moves, same kinds
  own0/own1    as lost1, but only at places where some move holds (the place's best bound is within
               LOSS[0] of standing), so the loss is the move's own; split by the exchange count (>= 0, < 0)

Every total is a union down the tree: a position under two such moves is counted once, for the outer one.

With the environment variable HR_LOG set to a file path, every searched move of the main search whose
subtree holds at least HR_FLOOR positions (default 200) is also written there, one line per move:
  M <place id> <position, 6 fields> <move> <start> <end> <value> <alpha> <beta> <standing> <attacked>
    <capture> <count ok> <depth> <ply>
and one line per place that wrote a move, when its moves end:  E <place id> <holds>
`start` and `end` are the search's own position counter before and after the move, so the subtrees of two
logged moves are either nested or apart, and a union over any set of them is exact.

Usage: apply_headroom_hook.py <search.cpp.orig> <search.cpp>
"""
import sys

HELPERS = r'''
// ---- HEADROOM HOOK (experiment; one thread only). It counts, the search is unchanged. ----
constexpr Value HrLoss[2] = {208, 781};

struct HrAcc {
    u64 a    = 0;
    u64 b[2] = {0, 0};
    u64 u    = 0;
    u64 k[4] = {0, 0, 0, 0};
    u64 s[2] = {0, 0};
};

struct HrNode {
    u64   seq = 0;  // place id in the log, given when the place first writes a move
    HrAcc sum;
    u64   spent     = 0;
    u64   sBad[2]   = {0, 0};  // own-loss totals if the place turns out to hold
    u64   sChild[2] = {0, 0};  // the same if it does not: only what the subtrees reported
};

HrAcc hrSlot[MAX_PLY + 16];
u64   hrCount[4];

std::ofstream hrLog;
u64           hrFloor = 200;
u64           hrSeq   = 0;

inline void hr_add(HrAcc& d, const HrAcc& s) {
    d.a += s.a;
    d.b[0] += s.b[0];
    d.b[1] += s.b[1];
    d.u += s.u;
    for (int i = 0; i < 4; ++i)
        d.k[i] += s.k[i];
    d.s[0] += s.s[0];
    d.s[1] += s.s[1];
}

inline void hr_reset() {
    for (auto& s : hrSlot)
        s = HrAcc{};
    for (auto& c : hrCount)
        c = 0;
    hrSeq = 0;
    if (!hrLog.is_open())
    {
        if (const char* f = std::getenv("HR_FLOOR"))
            hrFloor = std::strtoull(f, nullptr, 10);
        if (const char* path = std::getenv("HR_LOG"))
            hrLog.open(path);
    }
}

// One searched move of a place: `child` is what its subtree reported, `cost` the positions under it.
inline void hr_move(HrNode&      node,
                    const HrAcc& child,
                    u64          cost,
                    Value        value,
                    Value        alpha,
                    Value        beta,
                    Value        standing,
                    bool         attacked,
                    bool         capture,
                    bool         countOk) {
    const bool low   = value <= alpha;
    const bool known = !attacked && is_valid(standing);
    const bool bad0  = low && known && value <= standing - HrLoss[0];
    const bool bad1  = low && known && value <= standing - HrLoss[1];
    const int  kind  = (capture ? 0 : 2) + (countOk ? 0 : 1);
    HrAcc&     sum   = node.sum;
    u64&       spent = node.spent;

    for (int i = 0; i < 2; ++i)
    {
        node.sChild[i] += child.s[i];
        node.sBad[i] += bad0 ? (i == (countOk ? 0 : 1) ? cost : 0) : child.s[i];
    }

    HrAcc m;
    m.a    = child.a;
    m.b[0] = bad0 ? cost : child.b[0];
    m.b[1] = bad1 ? cost : child.b[1];
    m.u    = bad0 ? cost : child.u;
    for (int i = 0; i < 4; ++i)
        m.k[i] = bad0 ? (i == kind ? cost : 0) : child.k[i];
    if (bad0)
        ++hrCount[kind];

    if (value >= beta)
    {
        // the move cut: everything this place spent on earlier moves came before the cut
        sum.a = spent + m.a;
        sum.u = spent + m.u;
    }
    else
    {
        sum.a += m.a;
        sum.u += m.u;
    }
    sum.b[0] += m.b[0];
    sum.b[1] += m.b[1];
    for (int i = 0; i < 4; ++i)
        sum.k[i] += m.k[i];
    spent += cost;
}

// The end of a place's moves: the loss is a move's own only where some move holds.
inline void hr_end(HrNode& node, HrAcc& slot, Value best, Value standing, bool attacked) {
    const bool holds = !attacked && is_valid(standing) && best > standing - HrLoss[0];
    node.sum.s[0] += holds ? node.sBad[0] : node.sChild[0];
    node.sum.s[1] += holds ? node.sBad[1] : node.sChild[1];
    hr_add(slot, node.sum);
    if (node.seq)
        hrLog << "E " << node.seq << ' ' << int(holds) << '\n';
}
// ---- end of the hook's helpers ----
'''

EDITS = [
    # helpers, in the file's first unnamed namespace
    ('#include "search.h"\n', '#include "search.h"\n\n#include <cstdlib>  // HR\n#include <fstream>  // HR\n'),
    ("constexpr u64 NODES_LIMIT_OUTPUT = 10'000'000;\n",
     "constexpr u64 NODES_LIMIT_OUTPUT = 10'000'000;\n" + HELPERS),
    # reset at the start of a search (main thread path)
    ("    // Non-main threads go directly to iterative_deepening()\n",
     "    hr_reset();  // HR\n\n    // Non-main threads go directly to iterative_deepening()\n"),
    # print before the answer
    ("    auto bestmove = UCIEngine::move(bestThread->rootMoves[0].pv[0], rootPos.is_chess960());\n",
     "    {  // HR\n"
     "        const HrAcc& t = hrSlot[0];\n"
     "        sync_cout << \"info string HR nodes \" << u64(nodes) << \" before_cut \" << t.a\n"
     "                  << \" lost1 \" << t.b[0] << \" lost2 \" << t.b[1] << \" either \" << t.u\n"
     "                  << \" k0 \" << t.k[0] << \" k1 \" << t.k[1] << \" k2 \" << t.k[2] << \" k3 \" << t.k[3]\n"
     "                  << \" n0 \" << hrCount[0] << \" n1 \" << hrCount[1] << \" n2 \" << hrCount[2]\n"
     "                  << \" n3 \" << hrCount[3] << \" own0 \" << t.s[0] << \" own1 \" << t.s[1] << sync_endl;\n"
     "    }\n"
     "    auto bestmove = UCIEngine::move(bestThread->rootMoves[0].pv[0], rootPos.is_chess960());\n"),
    # the passing move of the search: its subtree's counts belong to this place
    ("        do_null_move(pos, st, ss);\n",
     "        hrSlot[ss->ply + 1] = HrAcc{};  // HR\n        do_null_move(pos, st, ss);\n"),
    ("        undo_null_move(pos);\n",
     "        undo_null_move(pos);\n        hr_add(hrSlot[ss->ply], hrSlot[ss->ply + 1]);  // HR\n"),
    # the small early cut loop
    ("            do_move(pos, move, st, ss);\n\n            // Perform a preliminary qsearch to verify that the move holds\n",
     "            hrSlot[ss->ply + 1] = HrAcc{};  // HR\n            do_move(pos, move, st, ss);\n\n"
     "            // Perform a preliminary qsearch to verify that the move holds\n"),
    ("            undo_move(pos, move);\n\n            if (value >= probCutBeta)\n",
     "            undo_move(pos, move);\n            hr_add(hrSlot[ss->ply], hrSlot[ss->ply + 1]);  // HR\n\n"
     "            if (value >= probCutBeta)\n"),
    # main loop: locals
    ("    // Step 14. Loop through all pseudo-legal moves until no moves remain\n    // or a beta cutoff occurs.\n"
     "    while ((move = mp.next_move()) != Move::none())\n    {\n        assert(move.is_ok());\n\n"
     "        if (move == excludedMove)\n",
     "    HrNode hrN;  // HR\n\n"
     "    // Step 14. Loop through all pseudo-legal moves until no moves remain\n    // or a beta cutoff occurs.\n"
     "    while ((move = mp.next_move()) != Move::none())\n    {\n        assert(move.is_ok());\n\n"
     "        if (move == excludedMove)\n"),
    # main loop: before the move
    ("        u64 nodeCount = rootNode ? u64(nodes) : 0;\n",
     "        u64 nodeCount = rootNode ? u64(nodes) : 0;\n\n"
     "        const u64  hrStart   = nodes;                // HR\n"
     "        const bool hrCountOk = pos.see_ge(move, 0);  // HR\n"
     "        hrSlot[ss->ply + 1]  = HrAcc{};              // HR\n"),
    # main loop: after the move (after the stop test)
    ("        if (threads.stop.load(std::memory_order_relaxed))\n            return VALUE_ZERO;\n\n        if (rootNode)\n",
     "        if (threads.stop.load(std::memory_order_relaxed))\n            return VALUE_ZERO;\n\n"
     "        hr_move(hrN, hrSlot[ss->ply + 1], nodes - hrStart, value, alpha, beta,  // HR\n"
     "                ss->staticEval, ss->inCheck, capture, hrCountOk);\n"
     "        if (hrLog.is_open() && nodes - hrStart >= hrFloor)  // HR\n"
     "        {\n"
     "            if (!hrN.seq)\n"
     "                hrN.seq = ++hrSeq;\n"
     "            hrLog << \"M \" << hrN.seq << ' ' << pos.fen() << ' ' << UCIEngine::move(move, false) << ' '\n"
     "                  << hrStart << ' ' << u64(nodes) << ' ' << value << ' ' << alpha << ' ' << beta << ' '\n"
     "                  << ss->staticEval << ' ' << int(ss->inCheck) << ' ' << int(capture) << ' '\n"
     "                  << int(hrCountOk) << ' ' << depth << ' ' << ss->ply << '\\n';\n"
     "        }\n\n"
     "        if (rootNode)\n"),
    # main loop: end
    ("    // Step 23. Check for mate and stalemate, otherwise update bestmove/countermove stats\n",
     "    hr_end(hrN, hrSlot[ss->ply], bestValue, ss->staticEval, ss->inCheck);  // HR\n\n"
     "    // Step 23. Check for mate and stalemate, otherwise update bestmove/countermove stats\n"),
    # quiet-position search: locals
    ("    // Step 5. Loop through all pseudo-legal moves until no moves remain\n    // or a beta cutoff occurs.\n",
     "    HrNode hrN;  // HR\n\n"
     "    // Step 5. Loop through all pseudo-legal moves until no moves remain\n    // or a beta cutoff occurs.\n"),
    # quiet-position search: the move
    ("        do_move(pos, move, st, givesCheck, ss);\n\n        value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha);\n"
     "        undo_move(pos, move);\n",
     "        const u64  hrStart   = nodes;                // HR\n"
     "        const bool hrCountOk = pos.see_ge(move, 0);  // HR\n"
     "        hrSlot[ss->ply + 1]  = HrAcc{};              // HR\n"
     "        do_move(pos, move, st, givesCheck, ss);\n\n        value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha);\n"
     "        undo_move(pos, move);\n"
     "        hr_move(hrN, hrSlot[ss->ply + 1], nodes - hrStart, value, alpha, beta,  // HR\n"
     "                ss->staticEval, ss->inCheck, capture, hrCountOk);\n"),
    # quiet-position search: end
    ("    // Step 9. Check for mate and stalemate\n",
     "    hr_end(hrN, hrSlot[ss->ply], bestValue, ss->staticEval, ss->inCheck);  // HR\n\n    // Step 9. Check for mate and stalemate\n"),
]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8").read()
    for old, new in EDITS:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times, wanted 1:\n{old}")
        text = text.replace(old, new)
    open(dst, "w", encoding="utf-8").write(text)
    print(f"OBS hook_edits_applied {len(EDITS)} edits")


if __name__ == "__main__":
    main()
