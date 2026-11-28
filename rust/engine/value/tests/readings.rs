//! PLAN 79.60 PARTS A TO E: THE TEST OF LAYER 3'S LIST OF READINGS (SYSTEM_SPEC 11 last block, "layer 3 offers several readings of the same thing, by name"; ledger rows 60, 30, 35; piece: the value and the measure of progress).
//! It uses layers 1 to 3 only and no search, no outside program. The references are DATA, read as opaque text: tests/fixtures/readings.fixture (made by catspace/incubator/analyst/discovery/layer3_readings_print.py: the games of the walks,
//! the given record's path and the resolved worth records with their origins) and layer 3's own tests/fixtures/value.fixture (the human positions and the value's tables, made once by layer3_fixtures_print.py). This file names no object of any game.
//! THE FIVE THINGS, each printing its OBS lines: (1) THE LIST: names, one, some, all, a reading that cannot answer does not stop the others, a second name refused; (2) THE LOADER refuses a record with no origin and the given record's origin
//! is read from its file; (3) THE NUMBER OF UNITS never rises from one state to the next, on walks of the seven games' rules (a game where it does is PRINTED) and a control game; (4) EVERY READING SIDE BY SIDE on the fixture positions and
//! on a few hundred positions of human games; (5) THE RANK AGREEMENT of the given table, each fitted record and the plain count (the crate's `kendall_tau`), and twenty pairs of positions the given and a fitted record order differently.
use cs_game::kernel::KernelGame;
use cs_game::rng::Rng;
use cs_game::rules::{Ruled, Rules, StateText};
use cs_game::Game;
use cs_rep::serde_json::Value as Json;
use cs_rep::store::{Partition, Reader};
use cs_value::readings::{Given, Readings};
use cs_value::simple::{Material, Units};
use cs_value::worth::{Count, CountModel, KindModel, Value, COUNT_MODEL, KIND_MODEL};
use cs_value::{kendall_tau, Answer, Assess, Question, Unanswered};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

type R = Ruled<KernelGame>;

// ------------------------------------------------------------------------------------------------------------------------------ the fixtures, read as opaque text

struct Pos { sample: String, text: String }
struct ValueFx { name: String, decl: String, kind: KindModel, count: CountModel, pos: Vec<Pos> }
struct ReadingsFx { games: Vec<String>, controls: Vec<String>, given_path: String, records: Vec<(String, String)> }

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn nums(v: &Json, k: &str) -> Vec<f64> { v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() }

fn value_fixture() -> ValueFx {
    let mut fx = ValueFx { name: String::new(), decl: String::new(), kind: KindModel { kinds: vec![], intercept: [0.0; 3], coef: [vec![], vec![], vec![]], count: 0, source: String::new() },
                           count: CountModel { intercept: [0.0; 3], coef: [0.0; 3], count: 0, source: String::new() }, pos: vec![] };
    for line in fixture("value.fixture").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "game" => { fx.name = f[1].into(); fx.decl = f[2].into(); }
            "model" => {
                let v: Json = cs_rep::serde_json::from_str(f[2]).unwrap();
                let three = |k: &str| -> [f64; 3] { <[f64; 3]>::try_from(nums(&v, k)).unwrap() };
                match f[1] {
                    "kind" => fx.kind = KindModel { kinds: v["kinds"].as_array().unwrap().iter().map(|k| k.as_str().unwrap().to_string()).collect(), intercept: three("intercept"),
                                                    coef: [0, 1, 2].map(|c| v["coef"][c].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()), count: v["count"].as_u64().unwrap(), source: v["source"].as_str().unwrap().into() },
                    "count" => fx.count = CountModel { intercept: three("intercept"), coef: three("coef"), count: v["count"].as_u64().unwrap(), source: v["source"].as_str().unwrap().into() },
                    other => panic!("unknown model {other}"),
                }
            }
            "sample" => {}
            "pos" => fx.pos.push(Pos { sample: f[1].into(), text: f[6].into() }),
            other => panic!("unknown tag {other}"),
        }
    }
    fx
}

fn readings_fixture() -> ReadingsFx {
    let mut fx = ReadingsFx { games: vec![], controls: vec![], given_path: String::new(), records: vec![] };
    for line in fixture("readings.fixture").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "game" => fx.games.push(f[1].into()),
            "control" => fx.controls.push(f[1].into()),
            "given" => fx.given_path = f[1].into(),
            "record" => fx.records.push((f[1].into(), f[2].into())),
            other => panic!("unknown tag {other}"),
        }
    }
    fx
}

fn repo_root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }

fn rules_root() -> PathBuf { repo_root().join("rules") }

fn open(name: &str, decl: &str) -> R { Ruled::open(KernelGame::new(name, 518).unwrap(), name, &rules_root(), decl).unwrap() }

fn material_of(name: &str, text: &str) -> Material { Material::from_record_text(name, text).unwrap_or_else(|e| panic!("{e}")) }

/// The whole list of the first game: every worth record of the fixture as a reading of its own name, the value and the plain count of layer 3's fixture, and the number of units.
fn the_list(g: &R, vfx: &ValueFx, rfx: &ReadingsFx) -> Readings<R> {
    let mem = Reader::new(Partition::new(g.rules_key()).with_entry(KIND_MODEL, Arc::new(vfx.kind.clone())).with_entry(COUNT_MODEL, Arc::new(vfx.count.clone())));
    let mut list = Readings::<R>::new();
    for (name, text) in &rfx.records { list.add(name, material_of(name, text)).unwrap(); }
    list.add("value", Value::from_memory(&mem, KIND_MODEL).unwrap()).unwrap();
    list.add("plain_count", Count::from_memory(&mem, COUNT_MODEL).unwrap()).unwrap();
    list.add("units", Units).unwrap();
    list
}

fn first_rank(g: &Given) -> Option<f64> { g.answer.as_ref().ok().map(|a| a.rank[0]) }

// ------------------------------------------------------------------------------------------------------------------------------ (1) the list

/// a reading that never answers, to show that it does not stop the others
struct Silent;
impl<G: Game> Assess<G> for Silent {
    fn name(&self) -> String { "a reading with no table".into() }
    fn assess(&self, _q: &Question<G>) -> Result<Answer, Unanswered> { Err(Unanswered("it holds no table".into())) }
}

#[test]
fn readings_the_list_holds_readings_by_name_and_answers_one_some_or_all_each_with_its_name() {
    let (vfx, rfx) = (value_fixture(), readings_fixture());
    let g = open(&vfx.name, &vfx.decl);
    let mut list = the_list(&g, &vfx, &rfx);
    list.add("silent", Silent).unwrap();
    let names = list.names();
    assert_eq!(names.len(), rfx.records.len() + 4);
    assert!(list.add("units", Units).is_err(), "a name that is taken is refused");
    assert!(list.add("", Units).is_err(), "a reading is listed under a name");
    let s = g.read_state_text(&vfx.pos[0].text).unwrap();
    let me = g.mover(&s).unwrap();
    let q = Question { game: &g, state: &s, side: me };
    let all = list.ask_all(&q);
    assert_eq!(all.iter().map(|x| x.name.clone()).collect::<Vec<_>>(), names, "every reading, in the order added, each with the name that gave it");
    let silent = all.iter().find(|x| x.name == "silent").unwrap();
    assert!(silent.answer.is_err(), "a reading that cannot answer returns its Unanswered in its place");
    assert_eq!(all.iter().filter(|x| x.answer.is_ok()).count(), names.len() - 1, "and does not stop the others");
    let some = list.ask_some(&["units", "silent", &rfx.records[0].0], &q);
    assert_eq!(some.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), vec!["units", "silent", rfx.records[0].0.as_str()], "some, in the order asked");
    let one = list.ask("units", &q);
    assert_eq!(one, all.iter().find(|x| x.name == "units").unwrap().clone(), "one asked alone says what it said in the list");
    let missing = list.ask("no such reading", &q);
    assert!(missing.answer.is_err() && missing.reading.is_empty(), "a name the list does not hold is a gap, never a number");
    // the readings already in layer 3 go in unchanged: the list's answer is the reading's own answer
    let mem = Reader::new(Partition::new(g.rules_key()).with_entry(KIND_MODEL, Arc::new(vfx.kind.clone())));
    let own = Value::from_memory(&mem, KIND_MODEL).unwrap().assess(&q).unwrap();
    assert_eq!(list.ask("value", &q).answer.unwrap(), own);
    println!("OBS 79.60 list: {} readings by name {:?}; asked all, some and one on a fixture position; the one that cannot answer ({}) did not stop the others; a second add of a name is refused", names.len(), names, silent.reading);
}

// ------------------------------------------------------------------------------------------------------------------------------ (2) the loader and the given record

#[test]
fn readings_the_loader_refuses_a_record_with_no_origin_and_reads_the_given_records_origin_from_its_file() {
    let rfx = readings_fixture();
    let file = std::fs::read_to_string(repo_root().join(&rfx.given_path)).unwrap_or_else(|e| panic!("{}: {e}", rfx.given_path));
    let given = Material::from_record_text("given", &file).unwrap();
    assert_eq!(given.origin, "GIVEN", "the given record says so");
    assert_eq!(given.table.len(), 5, "the record names five kinds");
    let mut worths: Vec<i64> = given.table.values().copied().collect();
    worths.sort();
    assert_eq!(worths, vec![1, 3, 3, 5, 9]);
    // the resolved record of the fixture is the same record in the game's own words
    let fixed = material_of("given", &rfx.records.iter().find(|r| r.0 == "given").unwrap().1);
    let mut w2: Vec<i64> = fixed.table.values().copied().collect();
    w2.sort();
    assert_eq!(w2, worths);
    assert_eq!(fixed.origin, given.origin);
    // no origin: refused; an empty origin: refused; a record with no kinds: refused
    let mut v: Json = cs_rep::serde_json::from_str(&file).unwrap();
    v.as_object_mut().unwrap().remove("origin");
    assert!(Material::from_record("no origin", &v).is_err());
    v["origin"] = Json::String("  ".into());
    assert!(Material::from_record("empty origin", &v).is_err());
    assert!(Material::new("direct", "", Default::default()).is_err());
    assert!(Material::from_record_text("bare", "{\"origin\": \"GIVEN\"}").is_err());
    for (name, text) in &rfx.records {
        let m = material_of(name, text);
        println!("OBS 79.60 record {name}: origin {:?}; {} kinds; worths {:?}", m.origin, m.table.len(), m.table.iter().collect::<BTreeMap<_, _>>());
    }
    println!("OBS 79.60 loader: a record with no origin is refused, an empty origin is refused; the given record's origin read from {} is {:?}", rfx.given_path, given.origin);
}

// ------------------------------------------------------------------------------------------------------------------------------ (3) the number of units never rises

const WALKS: usize = 20;
const PLIES: usize = 120;

/// Walks of one game: at every state of a random walk, the number of units of every successor is read against the state's. Returns (states, successors compared, rises, lowest total seen, highest total seen).
fn walk(name: &str, seed: u64) -> (usize, usize, usize, usize, usize) {
    let (mut states, mut compared, mut rises, mut lo, mut hi) = (0, 0, 0, usize::MAX, 0);
    let mut rng = Rng::new(seed);
    for w in 0..WALKS {
        let g = KernelGame::new(name, ((w * 97 + 518) % 960) as u32).unwrap();
        let mut s = g.initial();
        for _ in 0..PLIES {
            let moves = g.moves(&s);
            if g.mover(&s).is_none() || moves.is_empty() { break; }
            let now = g.units(&s).len();
            states += 1;
            lo = lo.min(now);
            hi = hi.max(now);
            for m in &moves {
                compared += 1;
                if g.units(&g.apply(&s, m)).len() > now { rises += 1; }
            }
            s = g.apply(&s, &moves[rng.below(moves.len())]);
        }
    }
    (states, compared, rises, lo, hi)
}

#[test]
fn readings_the_number_of_units_never_rises_from_one_state_to_the_next_on_walks_of_the_seven_games_and_any_game_where_it_does_is_printed() {
    let rfx = readings_fixture();
    assert_eq!(rfx.games.len(), 7, "the seven games the rules say");
    let mut broken = vec![];
    for (i, name) in rfx.games.iter().enumerate() {
        let (states, compared, rises, lo, hi) = walk(name, 7 + i as u64);
        println!("OBS 79.60 units walk {name}: {WALKS} walks of at most {PLIES} plies, {states} states, {compared} successors compared with their state, the number of units ROSE {rises} times; total seen from {lo} to {hi}");
        if rises > 0 { broken.push(name.clone()); println!("OBS 79.60 units WALK BREAKS the count in {name}: units come back there"); }
    }
    for name in &rfx.controls {
        let (states, compared, rises, lo, hi) = walk(name, 99);
        println!("OBS 79.60 units walk control {name} (not one of the seven): {states} states, {compared} successors compared, the number of units ROSE {rises} times; total seen from {lo} to {hi}");
    }
    println!("OBS 79.60 units: games of the seven where the number of units rose from one state to the next: {broken:?}");
    // the reading itself: the same for either side asked, names no kind
    let vfx = value_fixture();
    let g = open(&vfx.name, &vfx.decl);
    let s = g.read_state_text(&vfx.pos[0].text).unwrap();
    let (a, b) = (Assess::<R>::assess(&Units, &Question { game: &g, state: &s, side: 0 }).unwrap(), Assess::<R>::assess(&Units, &Question { game: &g, state: &s, side: 1 }).unwrap());
    assert_eq!(a, b, "the same for either side asked");
    let raw = a.raw.clone().unwrap();
    assert_eq!(raw.len(), 3);
    assert_eq!(raw[0], raw[1] + raw[2], "the total is the two sides' own together");
    assert_eq!(a.rank, vec![-(raw[0] as f64)]);
    assert!(a.chance.is_none() && a.sure.is_none());
    assert!(broken.is_empty(), "units come back in: {broken:?}");
}

// ------------------------------------------------------------------------------------------------------------------------------ (4) and (5) side by side, rank agreement, the pairs ordered differently

fn kind_counts(g: &R, s: &<R as Game>::State, role: usize) -> String {
    let mut c = BTreeMap::<String, usize>::new();
    for (o, k) in g.units(s) { if o == role { *c.entry(k).or_default() += 1; } }
    c.iter().map(|(k, n)| format!("{k}{n}")).collect::<Vec<_>>().join(" ")
}

fn fmt_rank(x: Option<f64>) -> String { x.map_or("-".to_string(), |v| if v.fract() == 0.0 { format!("{v:+.0}") } else { format!("{v:+.3}") }) }

fn sd(v: &[f64]) -> f64 { let m = v.iter().sum::<f64>() / v.len() as f64; (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() }

#[test]
fn readings_every_reading_side_by_side_the_rank_agreement_and_the_pairs_the_given_and_a_fitted_record_order_differently() {
    let (vfx, rfx) = (value_fixture(), readings_fixture());
    let g = open(&vfx.name, &vfx.decl);
    let list = the_list(&g, &vfx, &rfx);
    let names = list.names();
    let states: Vec<_> = vfx.pos.iter().map(|p| g.read_state_text(&p.text).unwrap()).collect();
    let movers: Vec<usize> = states.iter().map(|s| g.mover(s).unwrap()).collect();
    // every position asked of every reading, for the side to move
    let rows: Vec<Vec<Given>> = states.iter().zip(&movers).map(|(s, &me)| list.ask_all(&Question { game: &g, state: s, side: me })).collect();
    assert!(rows.iter().all(|r| r.iter().all(|x| x.answer.is_ok())), "every reading answers every position of the fixture");
    // the human positions of the fixture: every fourth, a few hundred (the fixture's human samples are the test split of human games)
    let human: Vec<usize> = (0..vfx.pos.len()).filter(|&i| vfx.pos[i].sample.starts_with("human")).collect();
    let subset: Vec<usize> = human.iter().copied().step_by(4).collect();
    let generated_first: Vec<usize> = (0..vfx.pos.len()).filter(|&i| vfx.pos[i].sample == "generated").take(10).collect();
    println!("OBS 79.60 side by side: readings {names:?}; each number is the reading's first rank number for the side to move (a worth table: the difference of material; the value and the plain count: the expected score; units: minus the number of units on the board)");
    for &i in subset.iter().chain(&generated_first) {
        let cells: Vec<String> = rows[i].iter().map(|x| format!("{} {}", x.name, fmt_rank(first_rank(x)))).collect();
        println!("OBS 79.60 row {} #{i} mover {} | {} | {}", vfx.pos[i].sample, movers[i], cells.join(" | "), vfx.pos[i].text);
    }
    println!("OBS 79.60 side by side: {} fixture positions asked of {} readings; {} rows printed above ({} human positions, every fourth of {}; and the first {} generated ones)", vfx.pos.len(), names.len(), subset.len() + generated_first.len(), subset.len(), human.len(), generated_first.len());
    // rank agreement over (a) every fixture position and (b) the few hundred human ones
    let column = |idx: &[usize], k: usize| -> Vec<f64> { idx.iter().map(|&i| rows[i][k].answer.as_ref().unwrap().rank[0]).collect() };
    let all: Vec<usize> = (0..vfx.pos.len()).collect();
    for (label, idx) in [("all fixture positions", &all), ("the human subset", &subset)] {
        for a in 0..names.len() {
            for b in a + 1..names.len() {
                let t = kendall_tau(&column(idx, a), &column(idx, b)).map_or("undefined".to_string(), |x| format!("{x:+.4}"));
                println!("OBS 79.60 tau {label} ({} positions): {} with {}: {t}", idx.len(), names[a], names[b]);
            }
        }
    }
    // the given table against each fitted record and the plain count, one line each
    let ix = |n: &str| names.iter().position(|x| x == n).unwrap();
    let given = ix("given");
    for n in names.iter().filter(|n| rfx.records.iter().any(|r| &r.0 == *n) && *n != "given").chain(std::iter::once(&"plain_count".to_string())).chain(std::iter::once(&"value".to_string())) {
        let (t_all, t_sub) = (kendall_tau(&column(&all, given), &column(&all, ix(n))), kendall_tau(&column(&subset, given), &column(&subset, ix(n))));
        println!("OBS 79.60 agreement of the given table with {n}: tau {} on all {} positions, {} on the {} human ones", t_all.map_or("undefined".into(), |x| format!("{x:+.4}")), all.len(), t_sub.map_or("undefined".into(), |x| format!("{x:+.4}")), subset.len());
    }
    // the share of pairs ordered oppositely by the given table and each other reading (the human positions of the fixture, all of them)
    let cg_all = column(&human, given);
    for n in names.iter().filter(|n| *n != "given" && *n != "units") {
        let ck = column(&human, ix(n));
        let (mut sep, mut opp) = (0u64, 0u64);
        for a in 0..human.len() { for b in a + 1..human.len() { let (dg, dk) = (cg_all[a] - cg_all[b], ck[a] - ck[b]); if dg != 0.0 && dk != 0.0 { sep += 1; if dg * dk < 0.0 { opp += 1; } } } }
        println!("OBS 79.60 opposite pairs, the given table against {n}: {opp} of {sep} pairs the two both separate ({:.4}), over the {} human positions of the fixture", opp as f64 / sep.max(1) as f64, human.len());
    }
    // the pairs the given table and the first fitted record order oppositely, over all the human positions of the fixture: the strongest twenty, each position once
    let fitted = rfx.records.iter().map(|r| r.0.clone()).find(|n| n != "given").unwrap();
    let (cg, cf) = (column(&human, given), column(&human, ix(&fitted)));
    let (sg, sf) = (sd(&cg), sd(&cf));
    let (mut opposite, mut separated) = (0u64, 0u64);
    let mut pairs: Vec<(f64, usize, usize)> = vec![];
    for a in 0..human.len() {
        for b in a + 1..human.len() {
            let (dg, df) = (cg[a] - cg[b], cf[a] - cf[b]);
            if dg == 0.0 || df == 0.0 { continue; }
            separated += 1;
            if dg * df < 0.0 {
                opposite += 1;
                let (hi, lo) = if dg > 0.0 { (a, b) } else { (b, a) };          // the given table puts `hi` above `lo`; the fitted record puts `lo` above `hi`
                pairs.push(((dg.abs() / sg).min(df.abs() / sf), hi, lo));
            }
        }
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    println!("OBS 79.60 pairs: of {} pairs of the {} human positions of the fixture (all of them, not the subset) that both the given table and the fitted record {fitted} separate, {opposite} are ordered oppositely ({:.4} of them); strength of a pair = the smaller of the two gaps in units of each reading's own spread; the twenty strongest, each position once, follow (the numbers are for the side to move of each position)", separated, human.len(), opposite as f64 / separated.max(1) as f64);
    let (mut used, mut shown) = (std::collections::BTreeSet::new(), 0);
    for (strength, hi, lo) in &pairs {
        if used.contains(hi) || used.contains(lo) { continue; }
        used.insert(*hi);
        used.insert(*lo);
        shown += 1;
        let (ih, il) = (human[*hi], human[*lo]);
        let side = |i: usize| format!("side 0: {} | side 1: {}", kind_counts(&g, &states[i], 0), kind_counts(&g, &states[i], 1));
        println!("OBS 79.60 disagree {shown} (strength {strength:.3}): the given table puts A above B, {fitted} puts B above A");
        println!("OBS 79.60 disagree {shown} A: {} | mover {} | given {} {fitted} {} | {}", vfx.pos[ih].text, movers[ih], fmt_rank(Some(cg[*hi])), fmt_rank(Some(cf[*hi])), side(ih));
        println!("OBS 79.60 disagree {shown} B: {} | mover {} | given {} {fitted} {} | {}", vfx.pos[il].text, movers[il], fmt_rank(Some(cg[*lo])), fmt_rank(Some(cf[*lo])), side(il));
        if shown == 20 { break; }
    }
    assert_eq!(shown, 20, "twenty pairs are printed");
}
