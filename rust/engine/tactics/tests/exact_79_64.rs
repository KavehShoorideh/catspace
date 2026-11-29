//! PLAN 79.64 (SYSTEM_SPEC 11 block "An exact frame is read off a proof"; ledger rows 64, 63, 62; piece: the fact engine's exact frames over layer 4): THE GATE OF PARTS A, B, C AND THE HARNESS OF PARTS C AND F.
//! THE GATE (fast, not ignored): `ask` and the reading of the old goals answer as before at a fixed node count (the golden hash below was printed by the same test on main's sources before this plan); the new goal on fixtures (an amount reached, one out of reach,
//! a line that wins a unit and gives one back counted at its worth); the proof tree holds every reply at each reply position; generic and special told apart on a fixture.
//! THE HARNESS (ignored; driven by catspace/incubator/analyst/discovery/exact_79_64_measure.py over human games, a process pool of real processes): for sampled positions, the outcome as a goal (part A), the proof tree (B), the support (C), and the judge (F): (1) inside the tree, (2) beside the tree, (3) along the game.
//! Environment: EX_GAMES (a file, a game a line: `<game number><TAB><moves by the outside library's names>`), EX_OUT (the file written), EX_FROM (first sampled ply, 8), EX_STEP (8), EX_CARRY (plies carried, 6), EX_NODES (the reading's budget in nodes), EX_TREE (the tree's own budget),
//! EX_FRESH (the budget of each fresh ask), EX_DEPTH (plies), EX_BESIDE_MOVES and EX_BESIDE_REPLIES (how many other first moves, and replies to each, part F(2) asks). Counts of nodes and plies only, never a clock.
//! This file may name the game: it is a test source.
use cs_game::graph::Static;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_rep::history::Seen;
use cs_rep::names::Names;
use cs_rep::serde_json::{json, Value};
use cs_tactics::exact::{row_text, Ctx, Exact};
use cs_tactics::frames::change_between;
use cs_tactics::ledger::Count;
use cs_tactics::meansends::{ask, Goal, Question};
use cs_tactics::proof::{self, Amounts, Body, Fresh, Node, Proved};
use cs_value::readings::Readings;
use cs_value::simple::Material;
use std::path::PathBuf;
use std::sync::Arc;

type R = Ruled<KernelGame>;

fn root_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn rules_root() -> PathBuf { root_dir().join("rules") }
fn open() -> R { Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", &rules_root(), "learned/chess/graph_vocabulary.json").unwrap() }
fn record() -> Value {
    let text = std::fs::read_to_string(rules_root().join("given/chess/worth.json")).unwrap();
    let mut v: Value = cs_rep::serde_json::from_str(&text).unwrap();
    let own = [("queen", "q"), ("rook", "r"), ("bishop", "b"), ("knight", "n"), ("pawn", "p"), ("king", "k")];
    let kv = v["heads"]["odds_effect"]["kind_values"].as_object_mut().unwrap();
    for (word, letter) in own { if let Some(x) = kv.remove(word) { kv.insert(letter.to_string(), x); } }
    v
}
fn readings() -> Readings<R> {
    let mut r = Readings::new();
    r.add("material", Material::from_record_text("given", &record().to_string()).unwrap()).unwrap();
    r
}
/// The amounts asked, from the smallest worth in the record upward (each distinct worth once).
fn amounts() -> Vec<f64> {
    let mut w: Vec<i64> = record()["heads"]["odds_effect"]["kind_values"].as_object().unwrap().values().map(|x| x.as_i64().unwrap()).filter(|x| *x > 0).collect();
    w.sort();
    w.dedup();
    w.into_iter().map(|x| x as f64).collect()
}
fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn positions_fixture() -> Vec<String> {
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/goals.fixture")).unwrap();
    let mut out = vec![];
    let mut game = String::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] { "game" => game = f[1].to_string(), "pos" if game == "chess" => out.push(f[2].to_string()), _ => {} }
    }
    out
}

struct Cfg { nodes: u64, tree: u64, fresh: u64, depth: i32 }

fn settings<'a>(g: &'a R, st: &'a Static, s: &'a <R as Game>::State, rd: &'a Readings<R>, side: usize, amounts: Vec<f64>, root: f64, nodes: u64, tree: u64, depth: i32) -> proof::Settings<'a, R, Count> {
    proof::Settings { game: g, board: st, state: s, judge: &Count, side, amounts, root_value: root, read: rd, name: "material", nodes, tree_nodes: tree, max_depth: depth, history: Arc::new(Seen::new()) }
}

fn value_at(g: &R, rd: &Readings<R>, s: &<R as Game>::State, side: usize) -> f64 { Amounts { readings: rd, name: "material", side }.value(g, s).unwrap() }

// ------------------------------------------------------------------------------------------------------------------------------ the gate

/// A stable text of what `ask` answers for the old goals and for patterns, over the fixture's positions at a fixed count of nodes: the answers, the nodes, the makes, the matches.
fn ask_digest(g: &R, st: &Static, take: usize) -> String {
    use cs_rep::lemma::Lit;
    use cs_rep::statement::{Holder, Says, Standing, Statement};
    let mut out = String::new();
    let pat = Statement { id: "g".into(), pattern: vec![Lit::pos("unit", &["?a", "?k", "?p"])], says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    for fen in positions_fixture().iter().take(take) {
        let s = g.read_state_text(fen).unwrap();
        let me = g.mover(&s).unwrap();
        let goals = [Goal::Gain, Goal::End, Goal::Holds(pat.clone())];
        let r = ask(&Question { game: g, board: st, state: &s, judge: &Count, side: me, goals: &goals, nodes: 3_000, seconds: None, max_depth: 4, history: Arc::new(Seen::new()) });
        out.push_str(&format!("{:?}|{}|{}|{}\n", r.answers, r.nodes, r.makes, r.matches));
    }
    out
}

fn fnv(s: &str) -> u64 { let mut h = 0xcbf29ce484222325u64; for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } h }

/// The digest of main's `ask` over the first 60 positions of the fixture (printed by this test on main's sources, before plan 79.64 changed `reach.rs`).
const GOLDEN_ASK: u64 = 2053918273404780371;

#[test]
fn ask_and_the_old_goals_answer_as_before_at_a_fixed_node_count() {
    let g = open();
    let st = g.board().unwrap();
    let d = ask_digest(&g, &st, 60);
    let h = fnv(&d);
    println!("OBS 79.64 ask digest over 60 positions at 3000 nodes: {h}");
    assert_eq!(h, GOLDEN_ASK, "ask answers differently from main's");
}

/// The new goal on fixtures: an amount reached (a free unit), an amount out of reach (a quiet position), a line that wins a unit and gives one back counted at its worth.
#[test]
fn the_new_goal_on_fixtures() {
    let g = open();
    let st = g.board().unwrap();
    let rd = readings();
    let am = amounts();
    // a free queen for a pawn's worth: white to move takes an undefended queen
    let free = g.read_state_text("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1").unwrap();
    let me = g.mover(&free).unwrap();
    let root = value_at(&g, &rd, &free, me);
    let set = settings(&g, &st, &free, &rd, me, am.clone(), root, 20_000, 20_000, 4);
    match proof::prove(&set) {
        Proved::Reached { amount, plies, .. } => { println!("OBS 79.64 fixture free unit: reached amount {amount} in {plies} plies"); assert_eq!(amount, 9.0); }
        _ => panic!("the free unit is reached"),
    }
    // nothing to win: the bare kings and a rook that wins nothing by force within three plies
    let quiet = g.read_state_text("4k3/8/8/8/8/8/3R4/4K3 w - - 0 1").unwrap();
    let me = g.mover(&quiet).unwrap();
    let root = value_at(&g, &rd, &quiet, me);
    let set = settings(&g, &st, &quiet, &rd, me, am.clone(), root, 20_000, 20_000, 3);
    match proof::prove(&set) { Proved::Out { depth } => println!("OBS 79.64 fixture quiet: out of reach within {depth} plies"), _ => panic!("nothing is won in the quiet position") }
    // a unit taken and a unit given back: the rook takes the queen and the pawn takes the rook: +9 -5 = +4, so the largest amount reached is 3 (the line's worth is the reading's, not the plain count of units)
    let back = g.read_state_text("4k3/8/4p3/3q4/8/8/3R4/4K3 w - - 0 1").unwrap();
    let me = g.mover(&back).unwrap();
    let root = value_at(&g, &rd, &back, me);
    let set = settings(&g, &st, &back, &rd, me, am.clone(), root, 20_000, 20_000, 4);
    match proof::prove(&set) {
        Proved::Reached { amount, plies, .. } => { println!("OBS 79.64 fixture won and given back: reached amount {amount} in {plies} plies (a queen won and a rook given back, +9 -5)"); assert_eq!(amount, 3.0); }
        _ => panic!("the queen for the rook is reached"),
    }
    // a unit given for a smaller one is below the smallest amount: out of reach
    let guarded = g.read_state_text("4k3/8/2b5/3p4/8/8/3R4/4K3 w - - 0 1").unwrap();
    let me = g.mover(&guarded).unwrap();
    let root = value_at(&g, &rd, &guarded, me);
    let set = settings(&g, &st, &guarded, &rd, me, am.clone(), root, 20_000, 20_000, 3);
    match proof::prove(&set) { Proved::Out { depth } => println!("OBS 79.64 fixture given for less: out of reach within {depth} plies (a rook given for a pawn is a loss at its worth)"), Proved::Reached { amount, .. } => panic!("a rook given for a pawn reached {amount}"), _ => panic!("settled") }
}

fn count_replies(n: &Node<<R as Game>::State>, g: &R, bad: &mut usize, held_or_own: &mut usize) {
    match &n.body {
        Body::Held => *held_or_own += 1,
        Body::Own { below, .. } => { *held_or_own += 1; count_replies(below, g, bad, held_or_own) }
        Body::Replies(rs) => {
            if rs.len() != g.moves(&n.state).len() { *bad += 1; }
            for r in rs { count_replies(&r.below, g, bad, held_or_own); }
        }
    }
}

/// The proof tree holds every reply at each reply position, and each reply's node is the position the reply makes; generic and special are told apart (a reply that takes a unit meets the counts; one that moves a far unit does not).
#[test]
fn the_proof_tree_holds_every_reply_and_generic_and_special_are_told_apart() {
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names(), g.kind_names(), g.roles());
    let rd = readings();
    let am = amounts();
    let (mut proved, mut positions, mut bad, mut gen, mut spec, mut fixtures) = (0, 0, 0, 0, 0, 0);
    let mut sample = vec!["4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1".to_string(), "r3k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1".to_string()];
    sample.extend(positions_fixture().into_iter().take(120));
    for fen in sample.iter() {
        let s = g.read_state_text(fen).unwrap();
        let Some(me) = g.mover(&s) else { continue };
        let root = value_at(&g, &rd, &s, me);
        let set = settings(&g, &st, &s, &rd, me, am.clone(), root, 6_000, 20_000, 3);
        let Proved::Reached { tree, .. } = proof::prove(&set) else { continue };
        proved += 1;
        let (mut held_or_own, mut b) = (0, 0);
        count_replies(&tree, &g, &mut b, &mut held_or_own);
        bad += b;
        positions += tree.reply_positions().0;
        let ctx = Ctx::new(&g, &st, &names);
        let ex: Exact<_> = ctx.read(&tree);
        for p in &ex.positions { gen += p.generic; spec += p.special; assert_eq!(p.generic + p.special, p.replies); assert_eq!(p.present.len() + p.absent.len() >= p.special.min(1), true); }
        if ex.positions.iter().any(|p| p.generic > 0 && p.special > 0) { fixtures += 1; }
        assert!(ex.support.counts && !ex.support.rows.is_empty());
        assert_eq!(ex.cases.len(), ex.positions.iter().map(|p| p.generic).sum::<usize>());
    }
    println!("OBS 79.64 tree: {proved} proved positions, {positions} reply positions, {bad} reply positions that miss a legal reply; {gen} generic and {spec} special replies; {fixtures} positions with both kinds");
    assert!(proved >= 2 && bad == 0 && gen > 0 && spec > 0 && fixtures >= 1);
    // the first fixture: a free queen; the reply that takes the rook or the free queen's capture meets the counts and so is special
    let s = g.read_state_text("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1").unwrap();
    let me = g.mover(&s).unwrap();
    let root = value_at(&g, &rd, &s, me);
    let Proved::Reached { tree, .. } = proof::prove(&settings(&g, &st, &s, &rd, me, am, root, 6_000, 20_000, 3)) else { panic!() };
    let ex = Ctx::new(&g, &st, &names).read(&tree);
    let top = ex.positions.iter().find(|p| p.depth == 0).unwrap();
    println!("OBS 79.64 fixture free queen: first reply position has {} replies, {} generic and {} special, shared answer {:?}", top.replies, top.generic, top.special, top.shared);
    assert!(top.generic > 0 && top.shared.is_some());
    let _ = row_text;
}

// ------------------------------------------------------------------------------------------------------------------------------ the harness

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

fn walk(g: &R, moves: &[String]) -> Vec<<R as Game>::State> {
    let mut s = g.initial();
    let mut out = vec![s.clone()];
    for nm in moves {
        if g.outcome(&s).is_some() { break; }
        let Some(m) = g.find_move(&s, nm) else { break };
        s = g.apply(&s, &m);
        out.push(s.clone());
    }
    out
}

fn sampled(len: usize, from: usize, step: usize, carry: usize) -> Vec<usize> { (from..len.saturating_sub(carry)).step_by(step.max(1)).collect() }

#[derive(Default, Clone, Copy)]
struct Tally { stood: usize, wrong: usize, gap: usize }
impl Tally {
    fn add(&mut self, f: Fresh) { match f { Fresh::Stood(_) => self.stood += 1, Fresh::Wrong(_) => self.wrong += 1, Fresh::Gap => self.gap += 1 } }
    fn json(&self) -> Value { json!({"stood": self.stood, "wrong": self.wrong, "gap": self.gap}) }
}

fn unit_text(names: &Names, g: &R, c: &(usize, cs_rep::names::Kind, cs_rep::names::Place)) -> String { format!("{} {} {}", g.roles()[c.0], names.kind_text(c.1), names.place_text(c.2)) }

#[test]
#[ignore]
fn harness() {
    let games = games_of(&std::env::var("EX_GAMES").expect("EX_GAMES"));
    let out_path = std::env::var("EX_OUT").expect("EX_OUT");
    let (from, step, carry) = (env_u("EX_FROM", 8) as usize, env_u("EX_STEP", 8) as usize, env_u("EX_CARRY", 6) as usize);
    let cfg = Cfg { nodes: env_u("EX_NODES", 20_000), tree: env_u("EX_TREE", 20_000), fresh: env_u("EX_FRESH", 20_000), depth: env_u("EX_DEPTH", 5) as i32 };
    let (f2_moves, f2_replies) = (env_u("EX_BESIDE_MOVES", 4) as usize, env_u("EX_BESIDE_REPLIES", 4) as usize);
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names(), g.kind_names(), g.roles());
    let rd = readings();
    let am = amounts();
    let ctx = Ctx::new(&g, &st, &names);
    let mut out: Vec<String> = vec![];
    for (gid, moves) in &games {
        let states = walk(&g, moves);
        for t in sampled(states.len(), from, step, carry) {
            let s = &states[t];
            let Some(me) = g.mover(s) else { continue };
            let root = value_at(&g, &rd, s, me);
            let set = settings(&g, &st, s, &rd, me, am.clone(), root, cfg.nodes, cfg.tree, cfg.depth);
            let mut row = json!({"t": "pos", "g": gid, "ply": t, "side": me});
            match proof::prove(&set) {
                Proved::Out { depth } => { row["answer"] = json!("out"); row["depth"] = json!(depth); }
                Proved::Unsettled { depth } => { row["answer"] = json!("unsettled"); row["depth"] = json!(depth); }
                Proved::Gap { amount, plies, .. } => { row["answer"] = json!("gap"); row["amount"] = json!(amount); row["plies"] = json!(plies); }
                Proved::Reached { index, amount, plies, tree, nodes } => {
                    let ex = ctx.read(&tree);
                    let (rp, rn) = tree.reply_positions();
                    let first = match &tree.body { Body::Own { name, .. } => name.clone(), _ => String::new() };
                    row["answer"] = json!("reached");
                    row["amount"] = json!(amount);
                    row["index"] = json!(index);
                    row["plies"] = json!(plies);
                    row["nodes"] = json!(nodes);
                    row["state"] = json!(g.state_text(s));
                    row["first"] = json!(first);
                    row["root_value"] = json!(root);
                    row["tree"] = json!({"reply_positions": rp, "replies": rn});
                    row["support"] = json!({"rows": ex.support.rows.len(), "counts": ex.support.counts});
                    row["support_rows"] = Value::Array(ex.support.rows.iter().map(|r| json!(row_text(r))).collect());
                    let (mut gen, mut spec) = (0, 0);
                    for p in &ex.positions { gen += p.generic; spec += p.special; }
                    let top = ex.positions.iter().find(|p| p.depth == 0);
                    row["replies"] = json!({"positions": ex.positions.len(), "generic": gen, "special": spec,
                        "unshared": ex.positions.iter().filter(|p| p.unshared).count(),
                        "present": ex.positions.iter().map(|p| p.present.len()).sum::<usize>(), "absent": ex.positions.iter().map(|p| p.absent.len()).sum::<usize>()});
                    if let Some(p) = top {
                        row["top"] = json!({"replies": p.replies, "generic": p.generic, "special": p.special, "shared": p.shared, "unshared": p.unshared,
                            "present": p.present.iter().map(|c| unit_text(&names, &g, c)).collect::<Vec<_>>(),
                            "absent": p.absent.iter().map(|c| unit_text(&names, &g, c)).collect::<Vec<_>>(),
                            "special_names": p.special_names, "s_rows": p.s_rows});
                    }
                    // F(1): inside the tree, every generic reply asked fresh
                    let mut f1 = Tally::default();
                    let mut f1_deep = Tally::default();
                    let mut wrong_cases = vec![];
                    for c in &ex.cases {
                        let fs = settings(&g, &st, &c.after, &rd, me, vec![amount], root, cfg.fresh, 0, c.plies.max(0));
                        let r = proof::fresh(&fs);
                        f1.add(r);
                        if c.plies > 0 { f1_deep.add(r); }
                        if let Fresh::Wrong(d) = r { if wrong_cases.len() < 5 { wrong_cases.push(json!({"before": g.state_text(&c.before), "reply": c.reply, "after": g.state_text(&c.after), "plies": c.plies, "depth": c.depth, "read_depth": d})); } }
                    }
                    row["j_in"] = f1.json();
                    row["j_in_deep"] = f1_deep.json();
                    row["wrong_cases"] = Value::Array(wrong_cases);
                    // F(2): beside the tree, another first move of the asker that meets nothing in the support, then a reply
                    let (mut f2c, mut f2a) = (Tally::default(), Tally::default());
                    let facts0 = ctx.facts(s);
                    let mut used = 0;
                    let mut f2_cases = vec![];
                    for m in g.moves(s) {
                        if used >= f2_moves { break; }
                        if g.move_name(s, &m) == first { continue; }
                        let s1 = g.apply(s, &m);
                        if g.outcome(&s1).is_some() { continue; }
                        if ex.support.meets(&facts0, &ctx.facts(&s1)) { continue; }
                        used += 1;
                        let facts1 = ctx.facts(&s1);
                        let replies = g.moves(&s1);
                        let stride = (replies.len() / f2_replies.max(1)).max(1);
                        for r in replies.iter().step_by(stride).take(f2_replies) {
                            let s2 = g.apply(&s1, r);
                            if g.outcome(&s2).is_some() { continue; }
                            let claim = !ex.support.meets(&facts1, &ctx.facts(&s2));
                            let r2 = proof::fresh(&settings(&g, &st, &s2, &rd, me, vec![amount], root, cfg.fresh, 0, plies));
                            f2a.add(r2);
                            if claim { f2c.add(r2); }
                            if claim && matches!(r2, Fresh::Wrong(_)) && f2_cases.len() < 4 {
                                let first_legal = g.find_move(&s2, &first).is_some();
                                let c1 = change_between(&facts0, &facts1);
                                let c2 = change_between(&facts1, &ctx.facts(&s2));
                                let show = |c: &cs_rep::statement::Change| -> Vec<String> { c.added.iter().map(|f| format!("+{f}")).chain(c.removed.iter().map(|f| format!("-{f}"))).take(10).collect() };
                                f2_cases.push(json!({"mprime": g.move_name(s, &m), "rprime": g.move_name(&s1, r), "s2": g.state_text(&s2), "first_legal": first_legal, "m_change": show(&c1), "r_change": show(&c2)}));
                            }
                        }
                    }
                    row["j_beside"] = json!({"claim": f2c.json(), "all": f2a.json(), "other_moves": used});
                    row["j_beside_cases"] = Value::Array(f2_cases);
                    // F(3): along the game, the support carried move by move, the proof asked fresh while it stands
                    let mut f3 = Tally::default();
                    let mut fell_at = None;
                    let mut prev = s.clone();
                    let mut prev_facts = facts0.clone();
                    for j in 1..=carry {
                        let Some(m) = g.find_move(&prev, &moves[t + j - 1]) else { break };
                        let now = g.apply(&prev, &m);
                        if g.outcome(&now).is_some() { break; }
                        let nf = ctx.facts(&now);
                        if ex.support.meets(&prev_facts, &nf) { fell_at = Some(j); break; }
                        if g.mover(&now) == Some(me) { f3.add(proof::fresh(&settings(&g, &st, &now, &rd, me, vec![amount], root, cfg.fresh, 0, plies))); }
                        prev = now;
                        prev_facts = nf;
                    }
                    row["j_along"] = json!({"tally": f3.json(), "fell_at": fell_at});
                }
            }
            out.push(row.to_string());
        }
    }
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}

/// A debugging print for one position: the root's proof and then another position asked for the same goal (EX_ROOT, EX_S2, EX_DEPTH).
#[test]
#[ignore]
fn debug_pair() {
    let g = open();
    let st = g.board().unwrap();
    let rd = readings();
    let names = Names::new(g.place_names(), g.kind_names(), g.roles());
    let s = g.read_state_text(&std::env::var("EX_ROOT").unwrap()).unwrap();
    let me = g.mover(&s).unwrap();
    let root = value_at(&g, &rd, &s, me);
    let d = env_u("EX_DEPTH", 4) as i32;
    let Proved::Reached { amount, plies, tree, .. } = proof::prove(&settings(&g, &st, &s, &rd, me, amounts(), root, 20_000, 20_000, d)) else { println!("root not reached"); return };
    println!("root: amount {amount} plies {plies}");
    let ex = Ctx::new(&g, &st, &names).read(&tree);
    for r in &ex.support.rows { println!("  S {}", row_text(r)); }
    let s2 = g.read_state_text(&std::env::var("EX_S2").unwrap()).unwrap();
    for dd in 0..=d + 1 {
        let r = proof::fresh(&settings(&g, &st, &s2, &rd, me, vec![amount], root, 20_000, 0, dd));
        println!("s2 depth {dd}: {r:?}");
    }
    let base2 = value_at(&g, &rd, &s2, me);
    println!("value at root {root} at s2 {base2}");
    if let Body::Own { name, .. } = &tree.body { println!("first {name}; legal at s2: {}", g.find_move(&s2, name).is_some()); }
    if let Body::Own { below, .. } = &tree.body { if let Body::Replies(rs) = &below.body { println!("top replies {} ; plies below {:?}", rs.len(), rs.iter().map(|r| r.below.plies).collect::<Vec<_>>()); } }
    if let Body::Own { name, .. } = &tree.body {
        if let Some(m) = g.find_move(&s2, name) {
            let s3 = g.apply(&s2, &m);
            println!("after the first move in s2: {} value {}", g.state_text(&s3), value_at(&g, &rd, &s3, me));
            for r in g.moves(&s3) { let s4 = g.apply(&s3, &r); let d4 = value_at(&g, &rd, &s4, me) - root; if d4 < amount { println!("  reply {} leaves delta {d4}: {}", g.move_name(&s3, &r), g.state_text(&s4)); } }
        }
    }
}
