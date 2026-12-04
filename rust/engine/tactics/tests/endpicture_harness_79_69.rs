//! PLAN 79.69 PARTS A, B AND E (SYSTEM_SPEC 11 block "Three additions to the imagination layer"; ledger rows 69, 68, 39; sleep only, no player, no outside engine, no outside model). THE HARNESS of the carried imagining, the cut reading and the count of ends imagined that never came.
//! Ignored; driven by catspace/incubator/analyst/discovery/endpicture_79_69_measure.py in a pool of real processes. This file may name the game: it is a test source.
//! Environment: EP_GAME, EP_MODE (`carry`, `cut` or `rate`), EP_GAMES (a file, a game a line: `<number><TAB><moves by the outside library's names>`), EP_OUT, EP_PLIES (comma list, plies before the last position), EP_K, EP_NODES, EP_ASK_NODES, EP_ASK_DEPTH, EP_CUT_NODES, EP_ONLY (`even` or `odd`).
//! `carry`: for each game that ended by the leader, the positions with the winner to move at the plies given (earliest first) are imagined afresh and with a `Carry`; the lists are compared and the steps and wall of both are written.
//! `cut`: at those positions the first imagined end is asked of the sound reading (`ask_need`) and of the cut reading (`ask_cut`); the answers, the first moves, the counts and what the rules say of the end of each line are written.
//! `rate`: for every replayed game, ended by the leader or not, the position that many plies before its last: whether an end is imagined, its price, and the answer of the sound reading to the first end.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::serde_json::json;
use cs_tactics::cutread::{ask_cut, CutAsk, CutVerdict, PASS};
use cs_tactics::endpicture::{imagine_end, imagine_end_carried, lists_equal, Ask, Carry, EndAsk, Limits, Target};
use cs_tactics::needask::{ask_need, NeedAsk, Verdict};
use cs_tactics::surround::read;
use driver::{judge, leader_kind, world};
use std::sync::Arc;
use std::time::Instant;

fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

/// The end the rules declare by the leader at `q`: over, the side to move has its leader borne on and no place free.
fn ended_by_leader(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, q: &<KernelGame as Game>::State, leader: u8) -> bool {
    g.outcome(q).is_some() && read(g, st, q, leader).is_some_and(|p| p.borne && p.free == 0)
}

/// Whether the rules say the end at the end of a line (a line of names, the other side's pass marked).
fn ruled(g: &KernelGame, st: &cs_tactics::sheet::base_graph::Static, s: &<KernelGame as Game>::State, line: &[String], leader: u8) -> Option<bool> {
    let mut q = s.clone();
    for nm in line {
        if nm == PASS { q = g.pass(&q)?; continue; }
        let m = g.find_move(&q, nm)?;
        q = g.apply(&q, &m);
    }
    Some(ended_by_leader(g, st, &q, leader))
}

#[test]
#[ignore]
fn harness() {
    let game = std::env::var("EP_GAME").expect("EP_GAME");
    let mode = std::env::var("EP_MODE").expect("EP_MODE");
    let games = games_of(&std::env::var("EP_GAMES").expect("EP_GAMES"));
    let out_path = std::env::var("EP_OUT").expect("EP_OUT");
    let only = std::env::var("EP_ONLY").ok();
    let plies: Vec<usize> = std::env::var("EP_PLIES").unwrap_or("9,7,5,3,1".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let (k, nodes, ask_nodes, ask_depth, cut_nodes) = (env_u("EP_K", 2) as u32, env_u("EP_NODES", 200_000), env_u("EP_ASK_NODES", 5_000), env_u("EP_ASK_DEPTH", 4) as i32, env_u("EP_CUT_NODES", 400_000));
    let (g, st) = world(&game);
    let leader = leader_kind(&g, &game);
    let j = judge(&game);
    let places = g.place_names();
    let mut out: Vec<String> = vec![];
    let (mut read_games, mut replayed, mut ended_games) = (0u64, 0u64, 0u64);
    for (gid, moves) in &games {
        if let Some(o) = &only { if (gid % 2 == 0) != (o == "even") { continue; } }
        read_games += 1;
        let mut s = g.initial();
        let mut states = vec![s.clone()];
        for nm in moves { if g.outcome(&s).is_some() { break; } let Some(m) = g.find_move(&s, nm) else { break }; s = g.apply(&s, &m); states.push(s.clone()); }
        if states.len() != moves.len() + 1 { continue; }
        replayed += 1;
        let last = states.last().unwrap();
        let ended = ended_by_leader(&g, &st, last, leader);
        if ended { ended_games += 1; }
        let t_end = states.len() - 1;
        let limits = Limits { k, nodes };
        let mut carry = Carry::new();
        let mut carry_narrow = Carry::narrow();
        let mut order = plies.clone();
        order.sort_by(|a, b| b.cmp(a));
        for &n in &order {
            if n > t_end { continue; }
            let t = t_end - n;
            let s = &states[t];
            if g.outcome(s).is_some() { continue; }
            let asker = g.turn(s);
            let target = Target { side: 1 - asker, kind: leader, ask: Ask::Ended };
            let ask = EndAsk { game: &g, board: &st, state: s, asker, target, limits, judge: &j, prior: None, xray: true };
            match mode.as_str() {
                "carry" => {
                    if !ended || asker != 1 - g.turn(last) { continue; }
                    let t0 = Instant::now();
                    let fresh = imagine_end(&ask);
                    let ms_fresh = t0.elapsed().as_secs_f64() * 1000.0;
                    let first = carry.is_empty();
                    let t1 = Instant::now();
                    let (carried, stats) = imagine_end_carried(&ask, &mut carry);
                    let ms_carried = t1.elapsed().as_secs_f64() * 1000.0;
                    let diffs = lists_equal(&carried, &fresh);
                    let t2 = Instant::now();
                    let (narrow, nstats) = imagine_end_carried(&ask, &mut carry_narrow);
                    let ms_narrow = t2.elapsed().as_secs_f64() * 1000.0;
                    let ndiffs = lists_equal(&narrow, &fresh);
                    out.push(json!({"t": "carry", "g": gid, "n": n, "first": first, "diffs": diffs, "kept": stats.kept, "remade": stats.remade, "new": stats.new, "changed": stats.changed_places, "nends": fresh.ends.len(),
                                    "ndiffs": ndiffs, "nkept": nstats.kept, "nremade": nstats.remade, "nnew": nstats.new, "nodes_narrow": narrow.nodes, "ms_narrow": ms_narrow, "nodes_fresh": fresh.nodes, "nodes_carried": carried.nodes, "ms_fresh": ms_fresh, "ms_carried": ms_carried, "unread": fresh.unread.map(|u| u.word())}).to_string());
                }
                "cut" => {
                    if !ended || asker != 1 - g.turn(last) || !(n == 1 || n == 3) { continue; }
                    let list = imagine_end(&ask);
                    let Some(e) = list.ends.first() else { out.push(json!({"t": "cut", "g": gid, "n": n, "listed": 0}).to_string()); continue };
                    let nd = NeedAsk { game: &g, board: &st, state: s, need: &e.need, side: asker, k, nodes: ask_nodes, depth: ask_depth, judge: &j, history: Arc::new(Seen::new()), ordered: true };
                    let t0 = Instant::now();
                    let unc = ask_need(&nd);
                    let ms_unc = t0.elapsed().as_secs_f64() * 1000.0;
                    let unc_line: Option<Vec<String>> = if let Verdict::ByForce { line, .. } = &unc.verdict { Some(line.clone()) } else { None };
                    let np = e.need_places(&places);
                    let t1 = Instant::now();
                    let cutr = ask_cut(&CutAsk { game: &g, board: &st, state: s, need: &e.need, side: asker, k, depth: ask_depth, nodes: cut_nodes, judge: &j, places: &np });
                    let ms_cut = t1.elapsed().as_secs_f64() * 1000.0;
                    let (cut_word, cut_line) = match &cutr.verdict { CutVerdict::ByForce { line, .. } => ("by_force", Some(line.clone())), CutVerdict::NotReached { .. } => ("not_reached", None), CutVerdict::Gap => ("gap", None) };
                    out.push(json!({"t": "cut", "g": gid, "n": n, "listed": list.ends.len(), "unc": unc.verdict.word(), "unc_first": unc_line.as_ref().and_then(|l| l.first()), "unc_nodes": unc.nodes, "unc_ms": ms_unc,
                                    "unc_ruled": unc_line.as_ref().and_then(|l| ruled(&g, &st, s, l, leader)),
                                    "cut": cut_word, "cut_first": cut_line.as_ref().and_then(|l| l.first()), "cut_nodes": cutr.nodes, "cut_ms": ms_cut, "cut_ruled": cut_line.as_ref().and_then(|l| ruled(&g, &st, s, l, leader)),
                                    "own_read": cutr.counts.own_read, "own_cut": cutr.counts.own_cut, "replies_read": cutr.counts.replies_read, "replies_cut": cutr.counts.replies_cut, "passed": cutr.counts.passed, "positions": cutr.counts.positions,
                                    "price": e.price}).to_string());
                }
                "rate" => {
                    if !(n == 1 || n == 3 || n == 5) { continue; }
                    let t0 = Instant::now();
                    let list = imagine_end(&ask);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut row = json!({"t": "rate", "ms": ms, "g": gid, "n": n, "ended": ended, "listed": list.ends.len(), "made": list.made, "unread": list.unread.map(|u| u.word()), "price": list.ends.first().map(|e| e.price), "safe": list.ends.first().map(|e| e.safe),
                                         "left": list.left.len(), "nodes": list.nodes});
                    if let Some(e) = list.ends.first() {
                        let a = ask_need(&NeedAsk { game: &g, board: &st, state: s, need: &e.need, side: asker, k, nodes: ask_nodes, depth: ask_depth, judge: &j, history: Arc::new(Seen::new()), ordered: true });
                        row["answer"] = json!(a.verdict.word());
                    }
                    out.push(row.to_string());
                }
                other => panic!("no mode {other}"),
            }
        }
    }
    out.push(json!({"t": "done", "games_read": read_games, "replayed": replayed, "ended_by_leader": ended_games}).to_string());
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}
