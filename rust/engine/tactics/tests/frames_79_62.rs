//! PLAN 79.62 (SYSTEM_SPEC 11 blocks "A second engine beside the first" and "Frames and facts are one object"; ledger rows 62, 61, 34; piece: the fact engine's record, over layers 0 to 3): THE GATE OF PARTS A, B, C, E AND THE HARNESS OF PARTS C, D, F.
//! THE GATE (fast, not ignored): the record's shape; `ask` answers the same at a fixed budget on the recording copy of a game as on the game; an instance falls when a row of its support changes and stands when none does; the narrow support is inside the wide one; the pattern's
//! ground rows hold in the position the instance was made at.
//! THE HARNESS (ignored; driven by catspace/incubator/analyst/discovery/frames_79_62_measure.py, a process pool over shards of games): `FR_MODE=find` samples positions along human games, makes the instances there (parts B and E), files each as two statements in a game memory and
//! carries it move by move (part C), and writes one JSON line per position and per instance; `FR_MODE=match` reads general forms (part D) and, for each position, matches each form's pattern over the position's rows and asks fresh whether the outcome holds.
//! Environment: FR_MODE, FR_GAMES (a file, a game a line: `<game number><TAB><moves by the outside library's names, space separated>`), FR_OUT (the file written), FR_FORMS (match mode), FR_FROM (first sampled ply, 8), FR_STEP (every how many plies, 8), FR_CARRY (plies carried, 6),
//! FR_NODES, FR_MENU, FR_REPLY, FR_DEPTH (the settings: counts of nodes and plies, never a clock), FR_FACTS (how many instances also write the rows of their position, for the graph input of part F).
//! This file may name the game: it is a test source.
use cs_game::graph::Static;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::{Fact, Game};
use cs_rep::history::Seen;
use cs_rep::lemma::{Lit, LitJson};
use cs_rep::matcher::FactIndex;
use cs_rep::names::Names;
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::{Change, Statement};
use cs_rep::store::{GameKey, GameMemory};
use cs_tactics::frames::{self, Recording, Settings};
use cs_tactics::ledger::Count;
use cs_tactics::meansends::{ask, Answer, Goal, Question};
use cs_value::readings::Readings;
use cs_value::simple::Material;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

type R = Ruled<KernelGame>;

fn root_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn rules_root() -> PathBuf { root_dir().join("rules") }
fn open() -> R { Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", &rules_root(), "learned/chess/graph_vocabulary.json").unwrap() }
/// The given record is in the graph's words for the kinds; the kernel reports its units in its own letters (`Game::units`), which layer 3's material reads by name. The record is put into the game's own words here, as layer 3's fixture does (the resolved record).
fn readings() -> Readings<R> {
    let text = std::fs::read_to_string(rules_root().join("given/chess/worth.json")).unwrap();
    let mut v: Value = cs_rep::serde_json::from_str(&text).unwrap();
    let own = [("queen", "q"), ("rook", "r"), ("bishop", "b"), ("knight", "n"), ("pawn", "p"), ("king", "k")];
    let kv = v["heads"]["odds_effect"]["kind_values"].as_object_mut().unwrap();
    for (word, letter) in own { if let Some(x) = kv.remove(word) { kv.insert(letter.to_string(), x); } }
    let mut r = Readings::new();
    r.add("material", Material::from_record_text("given", &v.to_string()).unwrap()).unwrap();
    r
}
fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// The settings of the runs (counts of nodes and plies: the bounds that decide; none is a clock).
fn settings<'a>(names: &'a Names) -> Settings<'a> {
    Settings { names, nodes: env_u("FR_NODES", 20_000), menu_nodes: env_u("FR_MENU", 6_000), reply_nodes: env_u("FR_REPLY", 1_500), max_depth: env_u("FR_DEPTH", 5) as i32, history: Arc::new(Seen::new()), reading: "material" }
}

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

fn unit_json(names: &Names, game: &R, u: &frames::UnitAt) -> Value { json!([game.roles()[u.side], names.kind_text(u.kind), names.place_text(u.place)]) }

fn outcome_json(names: &Names, game: &R, o: &frames::Outcome, mover: usize) -> Value {
    let (w, l) = o.kinds(names, mover);
    json!({"first": o.first_name, "plies": o.plies, "won": o.won.iter().map(|u| unit_json(names, game, u)).collect::<Vec<_>>(), "lost": o.lost.iter().map(|u| unit_json(names, game, u)).collect::<Vec<_>>(), "won_kinds": w, "lost_kinds": l, "floor": o.floor.value})
}

// ------------------------------------------------------------------------------------------------------------------------------ the gate

#[test]
fn ask_answers_the_same_at_a_fixed_budget_on_the_recording_copy_of_the_game() {
    let g = open();
    let st = g.board().unwrap();
    let mut n = 0;
    let mut reached = 0;
    for fen in positions_fixture().iter().take(40) {
        let s = g.read_state_text(fen).unwrap();
        let me = g.mover(&s).unwrap();
        let goals = [Goal::Gain];
        let direct = ask(&Question { game: &g, board: &st, state: &s, judge: &Count, side: me, goals: &goals, nodes: 5_000, seconds: None, max_depth: 4, history: Arc::new(Seen::new()) });
        let rec = Recording::new(&g);
        let copy = ask(&Question { game: &rec, board: &st, state: &s, judge: &Count, side: me, goals: &goals, nodes: 5_000, seconds: None, max_depth: 4, history: Arc::new(Seen::new()) });
        assert_eq!(direct.answers, copy.answers, "{fen}");
        assert_eq!(direct.nodes, copy.nodes, "{fen}");
        let (states, units) = rec.read();
        assert!(states >= 1 && !units.is_empty());
        if matches!(direct.answers[0], Answer::Reached(_)) { reached += 1; }
        n += 1;
    }
    println!("OBS 79.62 ask on the recording copy: {n} positions, the answers and the nodes equal to the plain game's at 5000 nodes, {reached} reached");
    assert!(n >= 30);
}

/// Every instance of the fixture's positions: the shape of the record, narrow inside wide, the pattern's ground rows in the position, both statements well formed.
#[test]
fn an_instance_has_its_record_shape_and_its_ground_rows_hold_in_its_position() {
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let rd = readings();
    let (mut made, mut menus, mut replies) = (0, 0, 0);
    for fen in positions_fixture().iter().take(250) {
        let s = g.read_state_text(fen).unwrap();
        let set = Settings { names: &names, nodes: 8_000, menu_nodes: 2_000, reply_nodes: 500, max_depth: 4, history: Arc::new(Seen::new()), reading: "material" };
        let Some(inst) = frames::instance(&g, &st, &s, &rd, &set) else { continue };
        made += 1;
        let f = &inst.frame;
        assert!(!f.menu.is_empty() && f.menu[0].first_name.is_some());
        assert!(!f.menu[0].won.is_empty(), "{fen}: {:?}", f.menu[0]);
        assert!(f.menu.iter().all(|o| o.floor.reading == "material"));
        assert!(f.support.narrow.iter().all(|l| f.support.reach.contains(l)) && f.support.reach.iter().all(|l| f.support.wide.contains(l)), "narrow is inside reach and reach inside wide");
        assert!(f.support.narrow.len() <= f.support.reach.len() && f.support.reach.len() < f.support.wide.len());
        let facts: BTreeSet<Fact> = frames::facts_of(&g, &st, &s).into_iter().collect();
        for l in inst.ground_pattern().iter().filter(|l| l.relation != "tempo" && !l.is_differ()) {
            let row = Fact::of_texts(l.relation.text(), l.args.iter().map(|a| a.text()));
            assert!(facts.contains(&row), "{fen}: {row} is not a row of the position");
        }
        let (n, _r, w) = inst.statements();
        assert!(n.validate().is_ok() && w.validate().is_ok());
        assert_eq!(Statement::from_json(&n.to_json()).unwrap(), n);
        assert!(inst.replies.read > 0 && inst.replies.floor.is_some() && inst.replies.expected.is_some());
        assert!(inst.replies.floor.unwrap() <= inst.replies.expected.unwrap() + 1e-9);
        assert_eq!(inst.replies.values.len(), inst.replies.read);
        assert_eq!(f.menu[0].floor.value, inst.replies.floor);
        if f.menu.len() > 1 { menus += 1; }
        if inst.replies.gaining < inst.replies.read { replies += 1; }
    }
    println!("OBS 79.62 shape: {made} instances over 250 positions, {menus} with a menu of more than one, {replies} where some reply leaves no gain by the reading");
    assert!(made >= 3);
}

/// A statement falls when a change meets a row of its support, and stands when none does.
#[test]
fn an_instance_falls_when_a_row_of_its_support_changes_and_stands_when_none_does() {
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let rd = readings();
    let key = GameKey::of("chess", g.description());
    let (mut falls, mut stands, mut moved_falls, mut moved_stands) = (0, 0, 0, 0);
    let mut checked = 0;
    for fen in positions_fixture().iter().take(250) {
        let s = g.read_state_text(fen).unwrap();
        let set = Settings { names: &names, nodes: 8_000, menu_nodes: 2_000, reply_nodes: 500, max_depth: 4, history: Arc::new(Seen::new()), reading: "material" };
        let Some(inst) = frames::instance(&g, &st, &s, &rd, &set) else { continue };
        checked += 1;
        let (narrow, _reach, wide) = inst.statements();
        let mut mem = GameMemory::new(key.clone());
        mem.add(narrow.clone(), "test").unwrap();
        mem.add(wide.clone(), "test").unwrap();
        // a row of the support removed: the first ground unit row of the narrow support
        let row = &narrow.pattern[0];
        let fact = Fact::of_texts(row.relation.text(), row.args.iter().map(|a| a.text()));
        let fell = mem.fall_by_change(&Change { removed: vec![fact.clone()], ..Default::default() }, "a row of the support went");
        assert!(fell.len() == 2, "both fall when a unit row of the narrow support goes: {fell:?}");
        falls += 1;
        // a row no literal reads: a unit row on a place no literal of the narrow support names, and a relation the supports never read
        let mut mem = GameMemory::new(key.clone());
        mem.add(narrow.clone(), "test").unwrap();
        let named: BTreeSet<String> = narrow.pattern.iter().flat_map(|l| l.args.iter().map(|a| a.text())).collect();
        let free = names.places.iter().find(|p| !named.contains(*p)).cloned().expect("a place no literal names");
        let none = mem.fall_by_change(&Change { added: vec![Fact::of_texts("unit", vec!["white".to_string(), "knight".to_string(), free]), Fact::of_texts("tempo", vec!["white".to_string()])], ..Default::default() }, "an unrelated row");
        assert!(none.is_empty(), "{none:?}");
        stands += 1;
        // the real moves of the position: the narrow support falls by a move iff the move's change meets a literal (the statement's own reading); count both
        let before = frames::facts_of(&g, &st, &s);
        for m in g.moves(&s).iter().take(12) {
            let after = g.apply(&s, m);
            let c = frames::change_between(&before, &frames::facts_of(&g, &st, &after));
            if narrow.falls_by(&c) { moved_falls += 1; } else { moved_stands += 1; }
            assert!(!narrow.falls_by(&c) || wide.falls_by(&c), "what falls the narrow support falls the wide one");
        }
        if checked >= 20 { break; }
    }
    println!("OBS 79.62 falling: {checked} instances; removing a support row made {falls}/{checked} fall, an unrelated row left {stands}/{checked} standing; over real moves of the positions {moved_falls} changes met the narrow support and {moved_stands} did not");
    assert!(checked >= 3 && moved_falls > 0 && moved_stands > 0);
}

// ------------------------------------------------------------------------------------------------------------------------------ the harness

fn games_of(path: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| { let (a, b) = l.split_once('\t').unwrap(); (a.parse().unwrap(), b.split_whitespace().map(|s| s.to_string()).collect()) }).collect()
}

/// The states along a game: state[k] is the position after k moves; stops at the first name the game does not hold or at the game's end.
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

fn fact_rows(facts: &[Fact]) -> Value { Value::Array(facts.iter().map(|f| { let mut r = vec![json!(f.relation.text())]; r.extend(f.args.iter().map(|a| json!(a.text()))); Value::Array(r) }).collect()) }

#[test]
#[ignore]
fn harness() {
    let mode = std::env::var("FR_MODE").expect("FR_MODE");
    let games = games_of(&std::env::var("FR_GAMES").expect("FR_GAMES"));
    let out_path = std::env::var("FR_OUT").expect("FR_OUT");
    let (from, step, carry) = (env_u("FR_FROM", 8) as usize, env_u("FR_STEP", 8) as usize, env_u("FR_CARRY", 6) as usize);
    let facts_budget = env_u("FR_FACTS", 0);
    let g = open();
    let st = g.board().unwrap();
    let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
    let rd = readings();
    let key = GameKey::of("chess", g.description());
    let set = settings(&names);
    let mut out: Vec<String> = vec![];
    if mode == "find" {
        let (mut with_facts, mut pos_facts) = (0, 0);
        for (gid, moves) in &games {
            let states = walk(&g, moves);
            for t in sampled(states.len(), from, step, carry) {
                let s = &states[t];
                let Some(me) = g.mover(s) else { continue };
                let inst = frames::instance(&g, &st, s, &rd, &set);
                let mut prow = json!({"t": "pos", "g": gid, "ply": t, "has": inst.is_some(), "side": me});
                if (pos_facts as u64) < facts_budget { pos_facts += 1; prow["facts"] = fact_rows(&frames::facts_of(&g, &st, s)); }
                out.push(prow.to_string());
                let Some(inst) = inst else { continue };
                let (narrow, reach, wide) = inst.statements();
                let mut mem = GameMemory::new(key.clone());
                mem.add(narrow.clone(), "found").unwrap();
                mem.add(reach.clone(), "found").unwrap();
                mem.add(wide.clone(), "found").unwrap();
                let found = &inst.frame.menu[0];
                let menu_keys = |m: &[frames::Outcome]| -> BTreeSet<String> { m.iter().map(|o| { let (w, l) = o.kinds(&names, me); format!("{w:?}{l:?}{:?}", o.first_name) }).collect() };
                let menu_units = |m: &[frames::Outcome]| -> BTreeSet<String> { m.iter().map(|o| { let (mut w, mut l) = (o.won.clone(), o.lost.clone()); w.sort(); l.sort(); format!("{w:?}{l:?}") }).collect() };
                let _ = menu_keys;
                let mut carried = vec![];
                let (mut narrow_up, mut reach_up, mut wide_up) = (true, true, true);
                let mut prev_facts = frames::facts_of(&g, &st, s);
                let mut prev = s.clone();
                for j in 1..=carry {
                    let Some(m) = g.find_move(&prev, &moves[t + j - 1]) else { break };
                    let now = g.apply(&prev, &m);
                    if g.outcome(&now).is_some() { break; }
                    let now_facts = frames::facts_of(&g, &st, &now);
                    let fell = mem.fall_by_change(&frames::change_between(&prev_facts, &now_facts), "a move");
                    if fell.iter().any(|x| x.ends_with("#narrow")) { narrow_up = false; }
                    if fell.iter().any(|x| x.ends_with("#reach")) { reach_up = false; }
                    if fell.iter().any(|x| x.ends_with("#wide")) { wide_up = false; }
                    if j % 2 == 0 && g.mover(&now) == Some(me) {
                        let fresh = frames::instance(&g, &st, &now, &rd, &set);
                        let (same_found, same_menu, first_same) = match &fresh {
                            Some(f) => (f.frame.menu[0].same_units(found), menu_units(&f.frame.menu) == menu_units(&inst.frame.menu), f.frame.menu[0].first_name == found.first_name),
                            None => (false, false, false),
                        };
                        // the old first move asked again by itself (with the budget the question had): does it still win what it won, and is it still a gain
                        let again = Settings { names: &names, nodes: set.nodes, menu_nodes: set.nodes, reply_nodes: set.reply_nodes, max_depth: set.max_depth, history: set.history.clone(), reading: set.reading };
                        let forced = found.first_name.as_ref().and_then(|nm| g.find_move(&now, nm)).and_then(|m| frames::forced(&g, &now, &m, &again));
                        let (legal, forced_same, forced_gain) = match &forced { Some((o, v)) => (true, o.same_units(found), *v > 0), None => (false, false, false) };
                        let mut e = json!({"j": j, "narrow_up": narrow_up, "reach_up": reach_up, "wide_up": wide_up, "fresh": fresh.is_some(), "same_found": same_found, "same_menu": same_menu, "first_same": first_same, "legal": legal, "forced_same": forced_same, "forced_gain": forced_gain});
                        if narrow_up && !same_found {
                            e["case"] = json!({"forced_same": forced_same, "state_j": g.state_text(&now), "played": &moves[t..t + j], "fresh": fresh.as_ref().map(|f| outcome_json(&names, &g, &f.frame.menu[0], me))});
                        }
                        carried.push(e);
                    }
                    prev = now;
                    prev_facts = now_facts;
                }
                let mut rec = json!({
                    "t": "inst", "g": gid, "ply": t, "state": g.state_text(s), "side": me, "key": format!("{:016x}", inst.key),
                    "found": outcome_json(&names, &g, found, me), "menu": inst.frame.menu.iter().map(|o| outcome_json(&names, &g, o, me)).collect::<Vec<_>>(),
                    "replies": {"read": inst.replies.read, "floor": inst.replies.floor, "expected": inst.replies.expected, "gaining": inst.replies.gaining},
                    "reads": {"states": inst.reads.states, "units": inst.reads.units}, "n_narrow": inst.frame.support.narrow.len(), "n_reach": inst.frame.support.reach.len(), "n_wide": inst.frame.support.wide.len(),
                    "pattern": inst.frame.pattern.iter().map(Lit::to_json).collect::<Vec<_>>(), "first": [inst.first.0, inst.first.1], "carried": carried,
                    "standing": inst.frame.standing.word(),
                });
                if (with_facts as u64) < facts_budget {
                    with_facts += 1;
                    let ground = inst.ground_pattern();
                    let unit_rows: Vec<Value> = ground.iter().filter(|l| l.relation == "unit").map(|l| json!(["unit", l.args[0].text(), l.args[1].text(), l.args[2].text()])).collect();
                    let mut won_rows = vec![];
                    for u in &found.won { won_rows.push(unit_json(&names, &g, u)); }
                    rec["facts"] = fact_rows(&frames::facts_of(&g, &st, s));        // the rows of the position, for the graph input (part F)
                    rec["claim_units"] = Value::Array(unit_rows);
                    rec["won_units"] = Value::Array(won_rows);
                    rec["narrow"] = Value::Array(inst.frame.support.narrow.iter().map(Lit::to_json).collect());
                }
                out.push(rec.to_string());
            }
        }
    } else {
        // match mode: forms in, matches and fresh answers out
        let forms: Vec<(String, Statement, (String, String), Vec<String>, Vec<String>)> = std::fs::read_to_string(std::env::var("FR_FORMS").expect("FR_FORMS")).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let v: Value = serde_json_from(l);
            let s = Statement::from_json(&v["statement"]).unwrap();
            let strs = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>();
            (v["id"].as_str().unwrap().to_string(), s, (v["first"][0].as_str().unwrap().to_string(), v["first"][1].as_str().unwrap().to_string()), strs("won"), strs("lost"))
        }).collect();
        let per_form = env_u("FR_PER", 4) as usize;
        let limit = env_u("FR_LIMIT", 200) as usize;
        let pat: Vec<Lit> = forms.iter().flat_map(|f| f.1.pattern.iter().filter(|l| !l.is_differ()).cloned()).collect();
        for (gid, moves) in &games {
            let states = walk(&g, moves);
            for t in sampled(states.len(), from, step, carry) {
                let s = &states[t];
                let Some(me) = g.mover(s) else { continue };
                let keeper = cs_game::keeper::GraphKeeper::new(&st, &g, s);
                let rows = cs_game::graph_facts::FactReader::new(st.board(), Some(&pat)).facts(keeper.live());
                let idx = FactIndex::new(&rows);
                let legal = g.moves(s);
                for (id, stmt, (fv, tv), won, lost) in &forms {
                    let mut steps = 0u64;
                    let mut bs = stmt.bindings(&idx, limit, &mut steps);
                    bs.sort();
                    let (mut asked, mut holds, mut gain, mut no_move) = (0, 0, 0, 0);
                    for b in bs.iter().take(per_form) {
                        let (Some(f), Some(to)) = (b.get(fv), b.get(tv)) else { continue };
                        let (fp, tp) = (names.place(&f.to_string()).unwrap(), names.place(&to.to_string()).unwrap());
                        let Some(m) = legal.iter().find(|m| g.move_ends(s, m) == (fp, tp)) else { no_move += 1; continue };
                        let Some((o, value)) = frames::forced(&g, s, m, &set) else { continue };
                        asked += 1;
                        let (w, l) = o.kinds(&names, me);
                        if &w == won && &l == lost { holds += 1; }
                        if value > 0 { gain += 1; }
                    }
                    if !bs.is_empty() { out.push(json!({"t": "match", "g": gid, "ply": t, "form": id, "bindings": bs.len(), "asked": asked, "holds": holds, "gain": gain, "no_move": no_move}).to_string()); }
                }
            }
        }
        // the number of positions seen, for the rates
        let mut n = 0;
        for (_, moves) in &games { n += sampled(walk(&g, moves).len(), from, step, carry).len(); }
        out.push(json!({"t": "end", "positions": n}).to_string());
    }
    std::fs::write(&out_path, out.join("\n") + "\n").unwrap();
}

fn serde_json_from(l: &str) -> Value { cs_rep::serde_json::from_str(l).unwrap() }
