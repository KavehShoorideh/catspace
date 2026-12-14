//! PLAN 80 THE CONTROLS ON THE WHOLE LOOP (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", TESTS OF THE GATE ITSELF and REVISED (vi); ledger rows 118, 119;
//! piece: the sleep). The gate as assembled (the profile `core` through `runner::judge`, a ledger on disk, what is kept joining `kept`) is run on the planted world,
//! whose candidates' truths are known. Written by the main agent at assembly, not by a builder of any check. Every number is printed on a line starting
//! `OBS 80 controls`. The worlds are made up: these numbers say what the GATE does on planted cases at these sizes, nothing about any engine.
use std::collections::BTreeMap;
use std::path::PathBuf;

use cs_learn::gate::checks::profile_of;
use cs_learn::gate::ledger::Ledger;
use cs_learn::gate::limits::Limits;
use cs_learn::gate::planted::{cases, nulls, Spot, World};
use cs_learn::gate::registry::PROFILES;
use cs_learn::gate::runner::{audit, judge};
use cs_learn::gate::{Candidate, Profile, Verdict};

/// the null candidates added to every stream
const NULLS: usize = 20;
/// the first seed of the worlds of these controls (apart from the seeds the builders' tests use)
const FIRST_SEED: u64 = 2000;
/// worlds of the standard size
const WORLDS: u64 = 100;
/// worlds of the greater size, and its games
const BIG_WORLDS: u64 = 10;
const BIG_GAMES: usize = 2400;
const BIG_SPOTS: usize = 50;

fn tmp(tag: &str) -> PathBuf { std::env::temp_dir().join(format!("gate_controls_80_{}_{tag}.jsonl", std::process::id())) }

fn share(sealed_right: u64, of: u64) -> f64 { if of == 0 { 0.0 } else { sealed_right as f64 / of as f64 } }

/// What one run of the loop gave: for each candidate's name its verdict in words, and the share right on the sealed set before and after.
struct Run { verdicts: Vec<(String, String)>, sealed_before: f64, sealed_after: f64 }

/// THE LOOP: the baseline is kept from the start; the candidates are judged one after another in the order given; a kept one joins `kept`, last. Then the sealed
/// set is opened twice, for the baseline and for all that is kept.
fn run(world: &World, good_first: bool, tag: &str) -> Run {
    let path = tmp(tag);
    let _ = std::fs::remove_file(&path);
    let mut ledger = Ledger::open(&path).unwrap();
    let profile: Profile<Spot> = profile_of(PROFILES.iter().find(|p| p.name == "core").unwrap()).unwrap();
    let (limits, choosing, measure) = (Limits::default(), world.choosing(), world.measure());
    let baseline = world.baseline();
    let planted = cases(world);
    let noise = nulls(world, NULLS, 7);
    let (goods, rest): (Vec<_>, Vec<_>) = planted.iter().map(|c| &c.candidate).partition(|c| c.name().contains("good") && !c.name().contains("shuffled"));
    let mut order: Vec<&Box<dyn Candidate<Spot>>> = vec![];
    if good_first {
        order.extend(goods.iter().copied());
        order.extend(rest.iter().copied());
        order.extend(noise.iter());
    } else {
        order.extend(noise.iter().take(5));
        order.extend(goods.iter().copied());
        order.extend(rest.iter().copied());
        order.extend(noise.iter().skip(5));
    }
    let mut kept: Vec<&dyn Candidate<Spot>> = baseline.iter().map(|b| b.as_ref()).collect();
    let base_n = kept.len();
    let mut verdicts = vec![];
    for (i, c) in order.iter().enumerate() {
        let cand: &dyn Candidate<Spot> = c.as_ref();
        let v = judge(cand, &kept, &choosing, &measure, &profile, &limits, &mut ledger, &format!("t{i}")).unwrap();
        let words = match &v {
            Verdict::Kept => { kept.push(cand); "kept".to_string() }
            Verdict::Refused { check, reason, .. } => format!("refused by {check}: {reason}"),
            Verdict::NotDecided { check, .. } => format!("not decided by {check}"),
        };
        verdicts.push((c.name(), words));
    }
    let sealed = world.sealed();
    let score = |s: &cs_learn::gate::Score| { let (r, n) = s.by_game.iter().fold((0u64, 0u64), |(r, n), g| (r + g.right.iter().filter(|x| **x).count() as u64, n + g.right.len() as u64)); share(r, n) };
    let before = score(&audit(&kept[..base_n], &sealed, &measure, &limits, &mut ledger, "audit baseline").unwrap());
    let after = score(&audit(&kept, &sealed, &measure, &limits, &mut ledger, "audit kept").unwrap());
    assert_eq!(ledger.rows().len(), order.len() + 2, "one row a judging and one an audit");
    drop(ledger);
    let _ = std::fs::remove_file(&path);
    Run { verdicts, sealed_before: before, sealed_after: after }
}

/// A null candidate's name is folded to one name, so that the twenty are counted together.
fn fold(name: &str) -> String { if name.contains("null coin") { "planted: null coin (each of 20)".to_string() } else { name.to_string() } }

/// Many worlds through the loop; prints, for each candidate name, the share of its judgings that ended each way. Returns (kept share by name, mean sealed gain).
fn many(label: &str, worlds: u64, make: &dyn Fn(u64) -> World, good_first: bool) -> (BTreeMap<String, f64>, f64) {
    let mut by: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut gain = 0.0;
    for w in 0..worlds {
        let world = make(FIRST_SEED + w);
        let r = run(&world, good_first, &format!("{}_{w}", label.replace(' ', "_")));
        gain += r.sealed_after - r.sealed_before;
        for (name, words) in r.verdicts { *by.entry(fold(&name)).or_default().entry(words).or_default() += 1; }
    }
    let order = if good_first { "the good ones first" } else { "the good ones after five nulls" };
    let mut kept_share = BTreeMap::new();
    for (name, ways) in &by {
        let n: u64 = ways.values().sum();
        let said: Vec<String> = ways.iter().map(|(w, c)| format!("{w} {:.3}", *c as f64 / n as f64)).collect();
        println!("OBS 80 controls {label}, {order}, {worlds} worlds: {name}: {} (of {n} judgings)", said.join("; "));
        kept_share.insert(name.clone(), *ways.get("kept").unwrap_or(&0) as f64 / n as f64);
    }
    let mean = gain / worlds as f64;
    println!("OBS 80 controls {label}, {order}, {worlds} worlds: share right on the SEALED set, all kept less the baseline alone, mean over worlds {mean:.4}");
    (kept_share, mean)
}

fn is_empty_case(name: &str) -> bool { !(name.contains("good") && !name.contains("shuffled")) }

#[test]
fn the_loop_on_the_planted_world_keeps_the_good_and_nothing_empty() {
    let standard = |seed: u64| World::standard(seed);
    for good_first in [true, false] {
        let (kept, sealed_gain) = many("standard size (240 games)", WORLDS, &standard, good_first);
        for (name, s) in &kept {
            if is_empty_case(name) { assert!(*s <= 0.05, "{name} is kept on {s:.3} of its judgings"); }
        }
        if good_first {
            assert!(kept["planted: good large"] >= 0.8, "the large good one is kept on {:.3} of worlds when judged first", kept["planted: good large"]);
            assert!(sealed_gain > 0.0, "what is kept gains nothing on the sealed set");
        }
    }
}

#[test]
fn the_loop_on_shuffled_labels_keeps_nothing() {
    let shuffled = |seed: u64| World::standard(seed).with_shuffled_labels(seed ^ 0x5EED);
    let (kept, _) = many("standard size, labels shuffled", WORLDS, &shuffled, true);
    let most = kept.values().cloned().fold(0.0, f64::max);
    println!("OBS 80 controls labels shuffled: the greatest share kept of any candidate name {most:.3}");
    assert!(most <= 0.05, "something is kept on shuffled labels: {most:.3}");
}

#[test]
fn the_loop_on_a_greater_world_says_what_more_games_buy() {
    let big = |seed: u64| World::new(seed, BIG_GAMES, BIG_SPOTS);
    for good_first in [true, false] {
        let (kept, _) = many(&format!("greater size ({BIG_GAMES} games)"), BIG_WORLDS, &big, good_first);
        for (name, s) in &kept {
            if is_empty_case(name) { assert!(*s <= 0.05, "{name} is kept on {s:.3} of its judgings"); }
        }
    }
}
