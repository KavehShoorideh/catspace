//! PLAN 79.70 PART F (SYSTEM_SPEC 11 block "The reading under a need is a means-ends search over defects"; ledger rows 70, 68, 65; sleep only, no player, no outside engine, no outside model). THE HARNESS of the measure: the tree over defects of each lack of the first imagined end, beside the sound reading
//! that exists as the REFEREE (needask::ask_need, never called inside the tree), beside arrival, on the positions 1, 3 and 5 plies before the end of people's games. Ignored; driven by catspace/incubator/analyst/discovery/subgoal_79_70_measure.py in a pool of real processes. This file may name the game: it is a test source.
//! Environment: SG_GAME, SG_GAMES (a file, a game a line: `<number><TAB><moves by the outside library's names>`), SG_OUT, SG_PLIES (comma list), SG_K (own moves of the tree and of arrival), SG_NODES (arrival's budget across the ends of one position), SG_TREE_NODES (the tree's budget of goals for one root), SG_ASK_NODES and SG_ASK_DEPTH (the referee's),
//! SG_OTHER_CAP (the games not ended by the leader that one process takes up).
//! A game "ended by the leader" is one the rules say is over where the leader of the side to move is borne on with no place free (as in 79.68); every other game that replays whole is "other", read at the same distances from its last position (the side that did not move last is the asker).
//! Rows (json lines): `pos` (one per position: what the imagination layer listed, the move played, the first moves of the tree), `goal` (one per lack of the first imagined end: the tree's verdict and records, the referee's word, arrival's least count, the replay, what the game showed, the vetoes), `done`.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::serde_json::json;
use cs_tactics::arrival::{arrive, Roll, Said};
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EndLimits, Target};
use cs_tactics::need::Need;
use cs_tactics::needask::{ask_need, NeedAsk};
use cs_tactics::subgoal::{expand, replay, row_holds, vetoes, FewestOwnMoves, Goal, Limits, Verdict};
use cs_tactics::surround::read;
use driver::{judge, leader_kind, world};
use std::sync::Arc;
use std::time::Instant;

fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

#[test]
#[ignore]
fn harness() {
    let game = std::env::var("SG_GAME").expect("SG_GAME");
    let games = games_of(&std::env::var("SG_GAMES").expect("SG_GAMES"));
    let out_path = std::env::var("SG_OUT").expect("SG_OUT");
    let plies: Vec<usize> = std::env::var("SG_PLIES").unwrap_or("1,3,5".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let (k, nodes, tree_nodes, ask_nodes, ask_depth, other_cap) = (env_u("SG_K", 2) as u32, env_u("SG_NODES", 200_000), env_u("SG_TREE_NODES", 2_000), env_u("SG_ASK_NODES", 5_000), env_u("SG_ASK_DEPTH", 4) as i32, env_u("SG_OTHER_CAP", 1_000_000));
    let (g, st) = world(&game);
    let leader = leader_kind(&g, &game);
    let j = judge(&game);
    let places = g.place_names();
    let mut out: Vec<String> = vec![];
    let (mut replayed, mut read_games, mut ended_games, mut other_taken) = (0u64, 0u64, 0u64, 0u64);
    for (gid, moves) in &games {
        read_games += 1;
        let mut s = g.initial();
        let mut states = vec![s.clone()];
        for nm in moves { if g.outcome(&s).is_some() { break; } let Some(m) = g.find_move(&s, nm) else { break }; s = g.apply(&s, &m); states.push(s.clone()); }
        if states.len() != moves.len() + 1 { continue; }
        replayed += 1;
        let end = states.last().unwrap();
        let by_leader = g.outcome(end).is_some() && read(&g, &st, end, leader).is_some_and(|p| p.borne && p.free == 0);
        let kind = if by_leader { "ended" } else { "other" };
        if by_leader { ended_games += 1; } else { if other_taken >= other_cap { continue; } other_taken += 1; }
        let t_end = states.len() - 1;
        let loser = g.turn(end);
        let winner = 1 - loser;
        for &n in &plies {
            if n > t_end { continue; }
            let t = t_end - n;
            let s = &states[t];
            if g.turn(s) != winner || g.outcome(s).is_some() { continue; }
            let played = &moves[t];
            let nmoves = g.moves(s).len();
            let target = Target { side: loser, kind: leader, ask: Ask::Ended };
            let t0 = Instant::now();
            let list = imagine_end(&EndAsk { game: &g, board: &st, state: s, asker: winner, target, limits: EndLimits { k, nodes }, judge: &j, prior: None, xray: true });
            let ms_imagine = t0.elapsed().as_secs_f64() * 1000.0;
            let mut tree_firsts: Vec<String> = vec![];
            let mut first_goal_first: Option<String> = None;
            let (mut goals_read, mut skipped_variant, mut tree_ms_total, mut tree_goals_total) = (0u64, 0u64, 0.0f64, 0u64);
            if let Some(e) = list.ends.first() {
                let kept: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
                for (i, row) in e.need.unmet[..e.lack_count].iter().enumerate() {
                    // a lack that is a bear row of the picture; the rows of a run-on variant (`on_line` and a bearer with its own placeholders) are not read here
                    let plain = row.relation == cs_game::graph_facts::BEAR && !row.neg && matches!(row.args.get(1), Some(Arg::Var(v)) if v.starts_with('k'));
                    if !plain { skipped_variant += 1; continue; }
                    goals_read += 1;
                    let goal = Goal::new(winner, row.clone()).keeping(kept.clone());
                    let t1 = Instant::now();
                    let tree = expand(&g, s, &goal, &FewestOwnMoves, &j, Limits { k, nodes: tree_nodes });
                    let tree_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    tree_ms_total += tree_ms;
                    tree_goals_total += tree.stats.goals;
                    // the plan, replayed on the counterfactual boards
                    let plan = tree.plan();
                    let rp = if plan.is_empty() { None } else { Some(replay(&g, s, &goal, &plan, &j)) };
                    let first = rp.as_ref().and_then(|r| r.names.first().cloned());
                    if let Some(f) = &first { if !tree_firsts.contains(f) { tree_firsts.push(f.clone()); } if first_goal_first.is_none() { first_goal_first = Some(f.clone()); } }
                    // the referee: the sound reading of the lack alone (with the closed places kept closed), never called by the tree
                    let mut rows: Vec<Lit> = vec![row.clone()];
                    rows.extend(kept.iter().cloned());
                    let open: Vec<String> = rows.iter().flat_map(|r| r.vars()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                    let need = Need { id: format!("lack{i}"), side: g.roles()[winner].clone(), served: None, outcome: None, met: vec![], unmet: rows, read: vec![], open, rises: None, frame: None };
                    let t2 = Instant::now();
                    let ans = ask_need(&NeedAsk { game: &g, board: &st, state: s, need: &need, side: winner, k, nodes: ask_nodes, depth: ask_depth, judge: &j, history: Arc::new(Seen::new()), ordered: false });
                    let ref_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    // arrival: the least own moves with the other side passing (the row alone)
                    let t3 = Instant::now();
                    let (mut arr_least, mut arr_nodes) = (None, 0u64);
                    for kk in 0..=k {
                        let a = arrive(&g, &st, s, winner, row, kk, &j, Roll::any());
                        arr_nodes += a.nodes;
                        if let Said::Ways(w) = &a.said { if !w.is_empty() { arr_least = Some(kk); break; } }
                    }
                    let arr_ms = t3.elapsed().as_secs_f64() * 1000.0;
                    // what the game itself then showed: did the row hold at a position within the plies read
                    let showed = states[t + 1..].iter().any(|q| row_holds(&g, q, row, None));
                    // the other side's vetoes
                    let t4 = Instant::now();
                    let (mut vn, mut vans, mut vrows, mut vunc) = (0usize, 0usize, 0usize, 0usize);
                    if matches!(tree.verdict, Verdict::OneMove { .. } | Verdict::Needs { .. }) {
                        let v = vetoes(&g, &st, s, &tree, &j, Limits { k, nodes: 1_000 });
                        vn = v.list.len(); vans = v.list.iter().filter(|x| x.answered).count(); vrows = v.rows_read; vunc = v.unconfirmed;
                    }
                    let veto_ms = t4.elapsed().as_secs_f64() * 1000.0;
                    let mut recs: Vec<serde_json_value::Value> = tree.records().iter().map(|r| r.to_json()).collect();
                    if let Some(root) = recs.first_mut() { root["referee"] = json!(ans.verdict.word()); root["showed"] = json!(showed); root["vetoes"] = json!(vn); }
                    let cause = match &tree.verdict { Verdict::No(c) => Some(c.deepest()), Verdict::Cut(w) => Some(w.word().to_string()), _ => None };
                    out.push(json!({"t": "goal", "g": gid, "n": n, "kind": kind, "idx": i, "tree": tree.verdict.word(), "tree_cost": tree.verdict.cost(), "cause": cause, "means": tree.means.len(), "tree_goals": tree.stats.goals, "tree_stats": [tree.stats.goals, tree.stats.means, tree.stats.defects, tree.stats.cut_limit, tree.stats.cut_budget, tree.stats.loops],
                                    "tree_ms": tree_ms, "referee": ans.verdict.word(), "referee_nodes": ans.nodes, "referee_ms": ref_ms, "first": first, "plan": rp.as_ref().map(|r| r.names.clone()), "replay_playable": rp.as_ref().map(|r| r.playable), "replay_diff": rp.as_ref().map(|r| r.differences()),
                                    "replay_goal_holds": rp.as_ref().and_then(|r| r.goal_holds), "arr_least": arr_least, "arr_nodes": arr_nodes, "arr_ms": arr_ms, "showed": showed, "vetoes": vn, "vetoes_answered": vans, "veto_rows": vrows, "veto_unconfirmed": vunc, "veto_ms": veto_ms, "records": recs}).to_string());
                }
            }
            let hit_arrival = list.ends.first().map(|e| e.first_moves().contains(played));
            let hit_tree_any = tree_firsts.iter().any(|f| f == played);
            let hit_tree_first = first_goal_first.as_ref().map(|f| f == played);
            out.push(json!({"t": "pos", "g": gid, "n": n, "kind": kind, "played": played, "nmoves": nmoves, "listed": list.ends.len(), "lacks": list.ends.first().map(|e| e.lack_count), "goals_read": goals_read, "skipped_variant": skipped_variant, "price": list.ends.first().map(|e| e.price), "ms_imagine": ms_imagine, "imagine_nodes": list.nodes,
                            "hit_arrival_first_end": hit_arrival, "tree_firsts": tree_firsts, "hit_tree_any": hit_tree_any, "hit_tree_first_goal": hit_tree_first, "tree_ms": tree_ms_total, "tree_goals": tree_goals_total, "at": list.ends.first().map(|e| places[e.at as usize].clone())}).to_string());
        }
    }
    out.push(json!({"t": "done", "games_read": read_games, "replayed": replayed, "ended_by_leader": ended_games, "other_taken": other_taken}).to_string());
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}

mod serde_json_value { pub use cs_rep::serde_json::Value; }
