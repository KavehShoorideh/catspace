//! PLAN 79.66 PART D (SYSTEM_SPEC 11 block "A first plain imagining, as a stand-in"; ledger rows 66, 65): THE HARNESS OF THE RUN CASES AND THE COUNTS. Ignored; driven by catspace/incubator/analyst/discovery/imagine_79_66_measure.py over human games in a process pool, and read in words by scripts/imagine_79_66_print.py.
//! For sampled positions of games, the plain imagining (a STAND-IN) is read through the wake's own door (`need_door::read_imagined`, no clock cut): needs made, frames that hold now, the answer of each need, the names the door gives the search, and the nodes. With IMG_DETAIL_EVERY = n, every nth sampled position also
//! writes each need in full (its rows, the ways of arrival with the binding they reached, whether the rows the need left out still hold there and whether the form's absent part is true where the way ends). Counts of nodes and steps only, never a clock.
//! Environment: IMG_GAMES (a file, a game a line: `<number><TAB><moves by the outside library's names>`), IMG_OUT, IMG_FRAMES (the frames file), IMG_FROM (first sampled ply), IMG_STEP, IMG_STEPS (the imagining's budget in matcher steps), IMG_K, IMG_NODES, IMG_DEPTH, IMG_DETAIL_EVERY.
//! This file may name the game: it is a test source.
use cs_decision::need_door::{read_imagined, ImagineDoor};
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::StateText;
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::names::Names;
use cs_rep::serde_json::{json, Value};
use cs_tactics::arrival::{arrive_rows, Roll};
use cs_tactics::form;
use cs_tactics::imagine::{imagine, FrameFile, Imagining, Kit};
use cs_tactics::ledger::Worth;
use cs_tactics::need::row_words;
use cs_tactics::needask::{ask_need, NeedAsk};
use cs_tactics::sheet::base_graph::Static;
use std::collections::HashMap;
use std::sync::Arc;

fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn world() -> (KernelGame, Static) {
    let g = KernelGame::new("chess", 518).unwrap();
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../rules/chess.gdl")).unwrap();
    let steps = g.steps(&text, &["diagonal_of".to_string(), "step".to_string()], &[("square".to_string(), vec!["file".to_string(), "rank".to_string()])]).unwrap();
    let mut st = Static::new(&steps, &Names::new(g.place_names().into_owned(), g.kind_names(), g.roles())).unwrap();
    for fen in ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1", "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 2 3", "6k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"] {
        let s = KernelGame::from_fen("chess", fen).unwrap().initial();
        let p = st.position(&g, &s);
        st.learn(&p);
    }
    (g, st)
}

fn judge() -> Worth {
    let table: HashMap<String, i64> = [("pawn", 1), ("knight", 3), ("bishop", 3), ("rook", 5), ("queen", 9), ("king", 1000)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
    Worth { name: "given".into(), table, ours_first: false }
}

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

#[test]
#[ignore]
fn harness() {
    let games = games_of(&std::env::var("IMG_GAMES").expect("IMG_GAMES"));
    let out_path = std::env::var("IMG_OUT").expect("IMG_OUT");
    let (from, step, every) = (env_u("IMG_FROM", 8) as usize, env_u("IMG_STEP", 8) as usize, env_u("IMG_DETAIL_EVERY", 0) as usize);
    let (k, nodes, depth, steps) = (env_u("IMG_K", 2) as u32, env_u("IMG_NODES", 2_000), env_u("IMG_DEPTH", 4) as i32, env_u("IMG_STEPS", 200_000));
    let (g, st) = world();
    let j = judge();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let file = FrameFile::from_text(&std::fs::read_to_string(std::env::var("IMG_FRAMES").expect("IMG_FRAMES")).unwrap()).unwrap();
    let sym = form::symmetries(&g, st.board(), &KernelGame::from_fen("chess", file.bare.as_ref().unwrap()).unwrap().initial());
    let kit = Kit::new(st.board(), &names, sym);
    let door = ImagineDoor { frames: Arc::new(file.frames.clone()), kit: Arc::new(kit.clone()), names: Arc::new(names.clone()), steps, share: 1.0, k, nodes, depth, strict: std::env::var("IMG_STRICT").map(|v| v != "0").unwrap_or(true) };
    let mut out: Vec<String> = vec![];
    let mut sampled = 0usize;
    for (gid, moves) in &games {
        let mut s = g.initial();
        let mut ply = 0usize;
        let mut states = vec![s.clone()];
        for nm in moves { if g.outcome(&s).is_some() { break; } let Some(m) = g.find_move(&s, nm) else { break }; s = g.apply(&s, &m); states.push(s.clone()); ply += 1; }
        let _ = ply;
        for t in (from..states.len().saturating_sub(1)).step_by(step.max(1)) {
            let s = &states[t];
            let Some(me) = g.mover(s) else { continue };
            sampled += 1;
            let history = Arc::new(Seen::new());
            let (names_first, logs, il) = read_imagined(&st, &g, s, &history, &j, &door, 1.0e9);
            let verdicts: Vec<Value> = logs.iter().map(|n| json!({"frame": n.frame, "verdict": n.verdict, "nodes": n.nodes, "named": n.named.iter().take(3).collect::<Vec<_>>(), "binding": n.binding})).collect();
            let mut row = json!({"t": "pos", "g": gid, "ply": t, "side": me, "state": g.state_text(s), "made": il.made, "holds_now": il.holds_now, "unbound": il.unbound, "elsewhere": il.elsewhere, "absent_false": il.absent_false, "steps": il.steps, "cut": il.cut, "unread": il.unread,
                                 "asked": il.asked, "passing": il.passing, "skipped": il.skipped, "no_way": il.no_way, "fail_left_out": il.fail_left_out, "fail_absent": il.fail_absent, "fail_price": il.fail_price, "cannot_unnamed": il.cannot_unnamed, "nodes": il.nodes, "first": names_first.first(), "n_names": names_first.len(), "needs": verdicts, "moves_played_next": moves.get(t)});
            if every > 0 && sampled % every == 0 {
                // the needs in full: rows, ways of arrival with the binding they reached, the rows left out, the form's absent part where the way ends
                let im = imagine(&Imagining { game: &g, board: &st, names: &names, state: s, side: me, frames: &file.frames, kit: &kit, budget: steps, deadline: None });
                let owner_first = me == 0;
                let detail: Vec<Value> = im.made.iter().map(|m| {
                    let a = arrive_rows(&g, &st, s, me, &m.need.unmet, k, &j, Roll::any());
                    let ways: Vec<Value> = a.ways().iter().take(6).map(|w| json!({"kind": w.kind, "from": w.from, "lands": w.lands, "moves": w.moves, "price": w.price, "binding": w.binding, "dropped_hold": m.dropped_hold(&kit, owner_first, w), "absent_after": m.absent_after(&g, &st, s, me, w)})).collect();
                    let ans = ask_need(&NeedAsk { game: &g, board: &st, state: s, need: &m.need, side: me, k, nodes, depth, judge: &j, history: history.clone(), ordered: true });
                    json!({"id": m.need.id, "frame": m.frame, "met": m.need.met.iter().map(row_words).collect::<Vec<_>>(), "unmet": m.need.unmet.iter().map(row_words).collect::<Vec<_>>(), "open": m.need.open, "dropped": m.dropped.iter().map(row_words).collect::<Vec<_>>(),
                           "absent_now": m.absent_now, "standing": m.need.served.as_ref().map(|x| x.standing.to_json()), "rises": m.need.rises.as_ref().map(|r| json!({"amount": r.amount, "plies": r.plies})), "n_ways": a.ways().len(), "ways": ways, "verdict": ans.verdict.word(), "cause": ans.cause, "order": cs_decision::need_door::names_of(&ans).iter().take(6).collect::<Vec<_>>()})
                }).collect();
                let holds: Vec<Value> = im.holds.iter().map(|h| json!({"frame": h.frame, "first": h.first, "absent_ok": h.absent_ok})).collect();
                row["detail"] = json!({"needs": detail, "holds": holds, "moves": moves.iter().take(t).collect::<Vec<_>>()});
            }
            out.push(row.to_string());
        }
    }
    out.push(json!({"t": "end", "positions": sampled}).to_string());
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}
