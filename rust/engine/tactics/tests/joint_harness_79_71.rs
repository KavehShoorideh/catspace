//! PLAN 79.71 PART F (SYSTEM_SPEC 11 blocks "The reading under a need is a means-ends search over defects", "The progress of a subgoal is read from the form of the goal"; ledger rows 70, 74; sleep only, no player, no outside engine, no outside model). THE HARNESS of the short measure: on the positions 1, 3 and 5 plies
//! before the end of people's games (the same positions as plan 79.70's harness: games the rules say ended by the leader, and other games), (a) the 79.70 tree of each lack of the first imagined end as built after part A (its plan replayed on the counterfactual boards: the differences counted), (b) the joint plan of the end
//! (part B) and whether its first move is the move played, (c) the plan tree (parts C and D) and whether it reaches an end the rules declare. Ignored; driven by catspace/incubator/analyst/discovery/joint_79_71_measure.py in a pool of real processes. This file may name the game: it is a test source.
//! Environment: SG_GAME, SG_GAMES (a file, a game a line), SG_OUT, SG_PLIES, SG_K (own moves of the tree, the joint plan and arrival), SG_NODES (the end's budget), SG_TREE_NODES, SG_PT_K (own moves along a line of the plan tree), SG_PT_NODES (the plan tree's nodes), SG_PT_END_NODES (the end's budget inside the plan tree), SG_OTHER_CAP.
//! Rows (json lines): `pos` (one per position), `done`.
#![recursion_limit = "512"]
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::{Arg, Lit};
use cs_rep::serde_json::json;
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, Limits as EndLimits, Target};
use cs_tactics::joint::joint_plans;
use cs_tactics::plantree::{plan_tree, OurNode, Params as PtParams};
use cs_tactics::subgoal::{expand, replay, FewestOwnMoves, Goal, Limits, Verdict};
use cs_tactics::surround::read;
use driver::{judge, leader_kind, world};
use std::time::Instant;

fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

fn walk(n: &OurNode, f: &mut dyn FnMut(&OurNode)) { f(n); for r in &n.replies { if let Some(x) = &r.next { walk(x, f); } } }

#[test]
#[ignore]
fn harness() {
    let game = std::env::var("SG_GAME").expect("SG_GAME");
    let games = games_of(&std::env::var("SG_GAMES").expect("SG_GAMES"));
    let out_path = std::env::var("SG_OUT").expect("SG_OUT");
    let plies: Vec<usize> = std::env::var("SG_PLIES").unwrap_or("1,3,5".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let (k, nodes, tree_nodes, other_cap) = (env_u("SG_K", 2) as u32, env_u("SG_NODES", 200_000), env_u("SG_TREE_NODES", 2_000), env_u("SG_OTHER_CAP", 1_000_000));
    let (pt_k, pt_nodes, pt_end_nodes) = (env_u("SG_PT_K", 3) as u32, env_u("SG_PT_NODES", 60), env_u("SG_PT_END_NODES", 50_000));
    let (g, st) = world(&game);
    let leader = leader_kind(&g, &game);
    let j = judge(&game);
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
            let list = imagine_end(&EndAsk { game: &g, board: &st, state: s, asker: winner, target: Target { side: loser, kind: leader, ask: Ask::Ended }, limits: EndLimits { k, nodes }, judge: &j, prior: None, xray: true });
            let hit_arrival = list.ends.first().map(|e| e.first_moves().contains(played));
            // (a) the tree of each lack, its plan replayed
            let (mut df_plans, mut df_diff, mut df_unplayable, mut df_reread_no, mut df_far, mut df_goals, mut df_ms) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0.0f64);
            let mut df_firsts: Vec<String> = vec![];
            // (b) the joint plan
            let (mut j_plans, mut j_assign, mut j_refused, mut j_cost, mut j_ms) = (0usize, 0usize, 0usize, None, 0.0f64);
            let mut j_first: Option<String> = None;
            let mut j_far = false;
            let (mut lacks_n, mut plain_n) = (0usize, 0usize);
            if let Some(e) = list.ends.first() {
                let kept: Vec<Lit> = e.need.unmet[e.lack_count..].to_vec();
                let plain: Vec<Goal> = e.need.unmet[..e.lack_count].iter().filter(|r| r.relation == cs_game::graph_facts::BEAR && !r.neg).map(|r| Goal::new(winner, r.clone()).keeping(kept.clone())).collect();
                lacks_n = e.lack_count;
                plain_n = plain.len();
                for goal in &plain {
                    let t1 = Instant::now();
                    let tree = expand(&g, s, goal, &FewestOwnMoves, &j, Limits { k, nodes: tree_nodes });
                    df_ms += t1.elapsed().as_secs_f64() * 1000.0;
                    df_goals += tree.stats.goals;
                    df_reread_no += tree.stats.reread_no;
                    df_far += tree.stats.far_made;
                    let plan = tree.plan();
                    if tree.verdict.said() && !plan.is_empty() {
                        let r = replay(&g, s, goal, &plan, &j);
                        df_plans += 1;
                        if r.differences() > 0 { df_diff += 1; }
                        if !r.playable { df_unplayable += 1; }
                        if let Some(f) = r.names.first() { df_firsts.push(f.clone()); }
                    }
                }
                if !plain.is_empty() && plain.len() == e.lack_count {
                    let (pl, kn, rl) = (g.place_names(), g.kind_names(), g.roles());
                    let extra = vec![Lit::pos(cs_rep::fact::UNIT, &[rl[loser].as_str(), kn[leader as usize].as_str(), pl[e.at as usize].as_str()])];
                    let t2 = Instant::now();
                    let jo = joint_plans(&g, &st, s, winner, &plain, &kept, &extra, &j, k, 8, 20_000);
                    j_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    j_plans = jo.plans.len();
                    j_assign = jo.assignments;
                    j_refused = jo.rejected.len();
                    j_far = jo.far_made;
                    if let Some(p) = jo.plans.first() { j_cost = Some(p.cost); j_first = p.steps.first().map(|x| x.name.clone()); }
                }
            }
            let hit_df = df_firsts.iter().any(|f| f == played);
            let hit_joint = j_first.as_ref().map(|f| f == played);
            // (c) the plan tree
            let t3 = Instant::now();
            let pt = plan_tree(&g, &st, s, winner, leader, PtParams { k: pt_k, end_nodes: pt_end_nodes, joint_nodes: 20_000, want: 8, nodes: pt_nodes }, &j, &|_| String::new());
            let pt_ms = t3.elapsed().as_secs_f64() * 1000.0;
            let (mut ended_lines, mut leaf_lines) = (0u64, 0u64);
            let mut on_played_line = false;
            walk(&pt.root, &mut |nd| { if nd.ended.is_some() || nd.after_ended.is_some() { ended_lines += 1; } if nd.leaf.is_some() || nd.ended.is_some() || nd.after_ended.is_some() { leaf_lines += 1; } });
            let pt_first = pt.root.step_name.clone();
            if let Some(f) = &pt_first { on_played_line = f == played; }
            out.push(json!({"t": "pos", "g": gid, "n": n, "kind": kind, "played": played, "nmoves": nmoves, "listed": list.ends.len(), "lacks": lacks_n, "plain": plain_n,
                "hit_arrival": hit_arrival, "df_plans": df_plans, "df_diff": df_diff, "df_unplayable": df_unplayable, "df_reread_no": df_reread_no, "df_far": df_far, "df_goals": df_goals, "df_ms": df_ms, "hit_df": hit_df, "df_named": !df_firsts.is_empty(),
                "j_plans": j_plans, "j_assign": j_assign, "j_refused": j_refused, "j_cost": j_cost, "j_ms": j_ms, "j_far": j_far, "j_first": j_first, "hit_joint": hit_joint,
                "pt_nodes": pt.totals.nodes, "pt_ms": pt_ms, "pt_ended_lines": ended_lines, "pt_leaf_lines": leaf_lines, "pt_reached": ended_lines > 0, "pt_first": pt_first, "pt_hit_first": on_played_line,
                "pt_legal": pt.totals.legal, "pt_named": pt.totals.named, "pt_not_touch": pt.totals.does_not_touch, "pt_not_read": pt.totals.not_read, "pt_spirals": pt.totals.spirals, "pt_no_plan": pt.totals.no_plan, "pt_limit": pt.totals.limit, "pt_budget": pt.totals.budget, "pt_not_built": pt.totals.not_built,
                "pt_root_leaf": pt.root.leaf, "pt_root_progress": pt.root.progress}).to_string());
        }
    }
    out.push(json!({"t": "done", "games_read": read_games, "replayed": replayed, "ended_by_leader": ended_games, "other_taken": other_taken}).to_string());
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
    let _ = Arg::Const(String::new());
    let _ = Verdict::Holds;
}
