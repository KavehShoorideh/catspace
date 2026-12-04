//! PLAN 79.68 PARTS D AND E (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", the tests named to him; ledger rows 68, 67, 66, 65; sleep only, no player, no outside engine, no outside model). THE HARNESS of the prior's count and of the test in
//! hindsight. Ignored; driven by catspace/incubator/analyst/discovery/endpicture_79_68_measure.py in a pool of real processes. This file may name the game: it is a test source.
//! Environment: EP_GAME (the game's name), EP_MODE (`count` or `ask`), EP_GAMES (a file, a game a line: `<number><TAB><moves by the outside library's names>`), EP_OUT, EP_PRIOR (the prior's json, `ask` only), EP_PLIES (comma list, plies before the end), EP_K, EP_NODES (the budget of
//! arrival's positions across the ends of one position), EP_ASK_NODES and EP_ASK_DEPTH (the sound reading's), EP_ONLY (`even` or `odd`: only the games whose number has that parity).
//! `count`: for each game the rules say ended by the leader (the game is over and the leader of the side to move is borne on with no place free), one row: the last picture free of place (the masks under the board's symmetries), the kinds that bear on the leader, the units left.
//! `ask`: at the positions EP_PLIES before the end (the winning side to move) the layer is asked twice, with and without the prior, and one row each says where the real last place and the real last picture stand in its list, the cause where not listed, whether the move played is a first
//! move of a way of the first imagined end, the numbers listed, the positions spent and the wall; at 1 and 3 plies before the end the first imagined end is asked of the sound reading by `ask_need_carried` and the rules are asked whether the line ended the game.
#[path = "../examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::StateText;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::serde_json::{json, Value};
use cs_tactics::carried::ask_need_carried;
use cs_tactics::endpicture::{imagine_end, Ask, EndAsk, EndList, Limits, Prior, Target, Why};
use cs_tactics::needask::{NeedAsk, Verdict};
use cs_tactics::surround::{borne_by, leader_dirs, mismatches, read, read_rows, read_side};
use driver::{judge, leader_kind, world};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

#[test]
#[ignore]
fn harness() {
    let game = std::env::var("EP_GAME").expect("EP_GAME");
    let mode = std::env::var("EP_MODE").expect("EP_MODE");
    let games = games_of(&std::env::var("EP_GAMES").expect("EP_GAMES"));
    let out_path = std::env::var("EP_OUT").expect("EP_OUT");
    let only = std::env::var("EP_ONLY").ok();
    let plies: Vec<usize> = std::env::var("EP_PLIES").unwrap_or("1,3,5".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let (k, nodes, ask_nodes, ask_depth) = (env_u("EP_K", 2) as u32, env_u("EP_NODES", 200_000), env_u("EP_ASK_NODES", 5_000), env_u("EP_ASK_DEPTH", 4) as i32);
    let (g, st) = world(&game);
    let leader = leader_kind(&g, &game);
    let j = judge(&game);
    let kinds = g.kind_names();
    let places = g.place_names();
    let prior_file: Option<Prior> = std::env::var("EP_PRIOR").ok().map(|p| Prior::from_json(&st, &cs_rep::serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap());
    let sym = prior_file.as_ref().map(|p| p.sym.clone()).unwrap_or_else(|| Prior::new(&st).sym);
    let mut out: Vec<String> = vec![];
    let (mut replayed, mut read_games, mut ended_games) = (0u64, 0u64, 0u64);
    for (gid, moves) in &games {
        if let Some(o) = &only { if (gid % 2 == 0) != (o == "even") { continue; } }
        read_games += 1;
        let mut s = g.initial();
        let mut states = vec![s.clone()];
        for nm in moves { if g.outcome(&s).is_some() { break; } let Some(m) = g.find_move(&s, nm) else { break }; s = g.apply(&s, &m); states.push(s.clone()); }
        if states.len() != moves.len() + 1 { continue; }
        replayed += 1;
        let end = states.last().unwrap();
        if g.outcome(end).is_none() { continue; }
        let Some(pic) = read(&g, &st, end, leader) else { continue };
        if !(pic.borne && pic.free == 0) { continue; }
        ended_games += 1;
        let t_end = states.len() - 1;
        let loser = g.turn(end);
        let winner = 1 - loser;
        let part = st.position(&g, end);
        let bearing: BTreeSet<String> = cs_game::relations::PartRelations::bears(&part).iter().filter(|r| r.place == pic.at && part.units[r.unit].owner == winner).map(|r| kinds[part.units[r.unit].kind as usize].clone()).collect();
        let left: Vec<String> = part.units.iter().map(|u| kinds[u.kind as usize].clone()).collect();
        let (ca, co) = sym.canon(pic.absent, pic.own);
        if mode == "count" {
            out.push(json!({"t": "end", "g": gid, "plies": t_end, "absent": ca, "own": co, "kinds": bearing, "left": left, "at": places[pic.at as usize]}).to_string());
            continue;
        }
        // ask: the positions `n` plies before the end, the winner to move
        for &n in &plies {
            if n > t_end { continue; }
            let t = t_end - n;
            let s = &states[t];
            if g.turn(s) != winner { continue; }
            let played = &moves[t];
            let nmoves = g.moves(s).len();
            let target = Target { side: loser, kind: leader, ask: Ask::Ended };
            // PART A over the positions of the run: the loser's picture as if the turn were theirs, against the picture by rows, with and without the one general rule
            {
                let part = st.position(&g, s);
                let row = match read_side(&g, &st, s, loser, leader) {
                    Err(e) => json!({"t": "a", "g": gid, "n": n, "unread": e.word()}),
                    Ok(pic) => match leader_dirs(&st, &part, loser, leader) {
                        None => json!({"t": "a", "g": gid, "n": n, "unread": "no_rows"}),
                        Some((at, dirs)) => {
                            let causes = |xray: bool| -> Vec<&'static str> { let b = borne_by(&st, &part, winner, at, xray); mismatches(&st, &part, winner, &pic, &read_rows(&st, &part, loser, dirs, at, at, &b)).iter().map(|c| c.word()).collect() };
                            json!({"t": "a", "g": gid, "n": n, "plain": causes(false), "xray": causes(true)})
                        }
                    },
                };
                out.push(row.to_string());
            }
            let mut firsts: Vec<(bool, EndList, f64)> = vec![];
            let runs: Vec<(bool, Option<&Prior>)> = if prior_file.is_some() { vec![(false, None), (true, prior_file.as_ref())] } else { vec![(false, None)] };
            for (use_prior, p) in runs {
                let t0 = Instant::now();
                let l = imagine_end(&EndAsk { game: &g, board: &st, state: s, asker: winner, target, limits: Limits { k, nodes }, judge: &j, prior: p, xray: true });
                firsts.push((use_prior, l, t0.elapsed().as_secs_f64() * 1000.0));
            }
            for (use_prior, list, ms) in &firsts {
                let real = places[pic.at as usize].clone();
                let place_rank = list.ends.iter().position(|e| e.at_name == real);
                let pic_rank = list.ends.iter().position(|e| e.at_name == real && e.rows.absent == pic.absent && e.rows.own == pic.own);
                let free_rank = list.ends.iter().position(|e| sym.canon(e.rows.absent, e.rows.own) == (ca, co));
                let at = list.at;
                let adjacent = at.map(|a| (0..st.directions.len()).any(|d| st.next[d][a as usize] == Some(pic.at))).unwrap_or(false);
                let cause = if place_rank.is_some() { Value::Null } else {
                    match list.left.iter().find(|l| l.at_name == real) {
                        Some(l) => json!(match l.why { Why::OutOfReach => "out_of_reach", Why::CutByBudget => "cut_by_budget" }),
                        None if Some(pic.at) == at => json!("unread"),
                        None if adjacent => json!("step_not_free_now"),
                        None => json!("more_than_one_step_away"),
                    }
                };
                let hit = list.ends.first().map(|e| e.first_moves().contains(played));
                let hit_any = list.ends.iter().any(|e| e.first_moves().contains(played));
                let hit_safe = list.ends.first().map(|e| e.first_moves_safe().contains(played));
                let hit_any_safe = list.ends.iter().any(|e| e.first_moves_safe().contains(played));
                let mut row = json!({"t": "pos", "g": gid, "n": n, "prior": use_prior, "listed": list.ends.len(), "made": list.made, "left": list.left.len(), "nodes": list.nodes, "ms": ms, "nmoves": nmoves, "place_rank": place_rank,
                                     "pic_rank": pic_rank, "free_rank": free_rank, "cause": cause, "hit_first": hit, "hit_any": hit_any, "hit_first_safe": hit_safe, "hit_any_safe": hit_any_safe, "unread": list.unread.map(|u| u.word()), "first_price": list.ends.first().map(|e| e.price),
                                     "first_at": list.ends.first().map(|e| e.at_name.clone()), "left_units": left.len(), "state": g.state_text(s), "played": played, "real": real});
                if *use_prior && (n == 1 || n == 3) && !list.ends.is_empty() {
                    let e = &list.ends[0];
                    let c = ask_need_carried(&NeedAsk { game: &g, board: &st, state: s, need: &e.need, side: winner, k, nodes: ask_nodes, depth: ask_depth, judge: &j, history: Arc::new(Seen::new()), ordered: true }, None);
                    // do the rules say the end at the end of the line the answer names?
                    let pass = matches!(c.answer.verdict, Verdict::IfLeftAlone { way: Some(_), .. });
                    let mut ruled: Option<bool> = None;
                    if matches!(c.answer.verdict, Verdict::ByForce { .. } | Verdict::IfLeftAlone { .. }) {
                        let mut q = s.clone();
                        let mut ok = true;
                        for nm in &c.reached {
                            if pass && g.mover(&q) != Some(winner) { match g.pass(&q) { Some(x) => q = x, None => { ok = false; break } } }
                            match g.find_move(&q, nm) { Some(m) => q = g.apply(&q, &m), None => { ok = false; break } }
                        }
                        if ok { ruled = Some(g.outcome(&q).is_some() && read(&g, &st, &q, leader).is_some_and(|p| p.borne && p.free == 0)); }
                    }
                    row["answer"] = json!(c.answer.verdict.word());
                    row["answer_nodes"] = json!(c.answer.nodes);
                    row["ruled_end"] = json!(ruled);
                    row["at_end"] = json!(e.at_name);
                }
                out.push(row.to_string());
            }
        }
    }
    out.push(json!({"t": "done", "games_read": read_games, "replayed": replayed, "ended_by_leader": ended_games}).to_string());
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}
