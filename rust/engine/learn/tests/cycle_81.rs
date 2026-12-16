//! PLAN 81 THE CYCLES, RUN AND TIMED (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", THE WHOLE CYCLE; ledger rows 122, 123; piece: the sleep). Kaveh
//! 2026-12-14: "let's go ahead until we have ... 5 or 10 cycles ... and then time the cycles. Be sure to time everything so we see how efficient we are."
//! THE FAST TESTS (not ignored): the corpus is read from labelled games, a fact marks some options and not others, the student fitted on one fact that marks the
//! teacher's moves picks them, and the proposer finds such a fact by its score.
//! THE HARNESS (ignored): `CY_LABELS` the file `cycle_81_labels.py` wrote, `CY_OUT` a folder for the ledger, `CY_CYCLES` (10), `CY_PER` candidates a cycle (8),
//! `CY_THREADS` (all cores). One cycle: the proposer reads its own games and proposes; the candidates are read on the corpus in one pass; the gate judges each on the
//! choosing set under the profile `core`; what is kept joins the student. At the end the sealed set is opened twice, for the student of nothing and for all kept.
//! Every number is printed on a line starting `OBS 81`, every stage with its wall seconds. This file may name the game: it is a test source.
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cs_game::kernel::KernelGame;
use cs_game::rules::Ruled;
use cs_learn::cycle::corpus::{decisions_of, Corpus, Kit, MakeKit, Part};
use cs_learn::cycle::limits::Limits as CycleLimits;
use cs_learn::cycle::pattern::{Definition, PatternFact, Readings};
use cs_learn::cycle::propose::{parse_body, ByScoreTest, FromAList, Proposer};
use cs_learn::cycle::student::StudentMeasure;
use cs_learn::cycle::Spot;
use cs_learn::gate::checks::profile_of;
use cs_learn::gate::ledger::Ledger;
use cs_learn::gate::limits::Limits as GateLimits;
use cs_learn::gate::registry::PROFILES;
use cs_learn::gate::runner::{audit, judge};
use cs_learn::gate::{Candidate, Choosing, Profile, Reading, Row, Sealed, Verdict};

type R = Ruled<KernelGame>;

fn rules_root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../rules") }
fn kit() -> Kit<R> {
    let game = Ruled::open(KernelGame::new("chess", 518).unwrap(), "chess", &rules_root(), "learned/chess/graph_vocabulary.json").unwrap();
    let st = game.board().unwrap();
    // the kind of the unit the goal is about, read from the game's own description
    let leader = cs_game::goal_target::goal_target(game.description()).ok().map(|t| cs_game::Sym::of(&t.kind));
    // PLAN 84: the worth of a kind of unit from layer 3's fitted table (the stored fixture: human games, never assumed), as thousandths of the log odds of a win
    // against a loss one unit moves; `CY_WORTH=count` counts every unit as one
    let worth = if std::env::var("CY_WORTH").is_ok_and(|v| v == "count") { None } else {
        let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../value/tests/fixtures/value.fixture")).unwrap();
        let line = text.lines().find_map(|l| l.strip_prefix("model\tkind\t")).expect("the fixture holds the table of the kinds");
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let num = |x: &serde_json::Value| x.as_f64().unwrap();
        let by_unit_name: std::collections::HashMap<String, i64> = v["kinds"].as_array().unwrap().iter().enumerate().map(|(i, k)| (k.as_str().unwrap().to_string(), (1000.0 * (num(&v["coef"][0][i]) - num(&v["coef"][2][i]))).round() as i64)).collect();
        // the table names a kind as the game's list of units does; the exchange names it as the board does. The game itself says which is which: a unit taken
        // off the start position is missing from the list of units under one name, and stood on the board under the other
        use cs_game::placed::Placed;
        let (start, names) = (game.initial(), game.kind_names());
        let mut table = std::collections::HashMap::new();
        for (_, kind, place) in game.cells(&start) {
            let Some(less) = game.without(&start, place) else { continue };
            let mut left = game.units(&less);
            let gone = game.units(&start).into_iter().find(|u| match left.iter().position(|x| x == u) { Some(i) => { left.swap_remove(i); false } None => true });
            if let Some((_, unit_name)) = gone { if let Some(w) = by_unit_name.get(&unit_name) { table.insert(names[kind as usize].clone(), *w); } }
        }
        Some(Arc::new(table))
    };
    Kit { game, st, leader, worth }
}
fn make() -> MakeKit<R> { Arc::new(kit) }
fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// Three short games with labels made by hand (the labelled move is the move played next: a stand-in for a teacher, enough to test the plumbing).
const SMALL: &str = "a\te2e4 e7e5 g1f3 b8c6 f1c4 g8f6 f3g5 d7d5 e4d5\t2:g1f3;4:f1c4;6:f3g5;8:e4d5\nb\td2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5\t2:c2c4;4:b1c3;6:c4d5;7:e6d5\nc\te2e4 d7d5 e4d5 d8d5 b1c3 d5a5\t2:e4d5;3:d8d5;4:b1c3\n";

fn small() -> (Arc<Readings<R>>, Vec<u32>) {
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, SMALL);
    assert_eq!((n.games, n.decisions, n.moves_not_found, n.label_not_legal), (3, 11, 0, 0), "{n:?}");
    let all: Vec<u32> = (0..corpus.decisions.len() as u32).collect();
    (Readings::new(Arc::new(corpus), make(), 2, CycleLimits::default()), all)
}

/// The base set a person proposes: the definitions and the candidate facts of the fixture file.
fn base() -> (Vec<Definition>, Vec<String>) {
    let text = std::fs::read_to_string(std::env::var("CY_BASE").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/base_facts_81.txt"))).unwrap();
    let (mut defs, mut facts) = (vec![], vec![]);
    for l in text.lines() {
        if let Some(d) = l.strip_prefix("def ") {
            let (h, b) = d.split_once(" :- ").expect("a definition is `head :- body`");
            // `atleast N ?v : body`
            let (count, b) = match b.strip_prefix("atleast ") { Some(rest) => { let (c, body) = rest.split_once(" : ").expect("`atleast N ?v : body`"); let (n, v) = c.split_once(" ?").expect("`atleast N ?v`"); (Some((n.parse().unwrap(), cs_game::Sym::of(v))), body) } None => (None, b) };
            defs.push(Definition::counted(parse_body(h).unwrap().remove(0), parse_body(b).unwrap(), count));
        }
        if let Some(f) = l.strip_prefix("fact ") { facts.push(f.to_string()); }
    }
    (defs, facts)
}

#[test]
fn the_rules_of_the_game_are_rows_and_a_fact_stands_on_a_definition() {
    // a short game ended by the rules at its last move, the labelled move
    let k = kit();
    assert!(k.leader.is_some(), "the description names the unit its goal is about");
    let (corpus, n) = Corpus::read(&k.game, "m\te2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7\t4:f1c4;5:g8f6;6:h5f7\n");
    assert_eq!(n.decisions, 3, "{n:?}");
    let readings = Readings::new(Arc::new(corpus), make(), 2, CycleLimits::default());
    let (defs, facts) = base();
    for d in defs { readings.define(d); }
    let fact = |t: &str| PatternFact::new(parse_body(t).unwrap(), &readings);
    let on = |f: &PatternFact<R>, d: usize| { let dec = &readings.corpus.decisions[d]; (0..dec.moves.len()).filter(|i| f.read(&Spot { decision: d as u32, option: Some(*i as u16) }).unwrap() != Reading::Absent).collect::<Vec<_>>() };
    let (won, threat, lets) = (fact(&facts[0]), fact(&facts[2]), fact(&facts[1]));
    let last = readings.corpus.decisions[2].best();
    assert_eq!(on(&won, 2), vec![last], "one move ends the game with the mover's win, the labelled one");
    assert!(on(&threat, 2).contains(&last) && on(&threat, 2).len() < readings.corpus.decisions[2].moves.len(), "the move that ends the game also bears on the leader");
    // at ply 4 no move ends the game; some moves bear on the leader, the labelled quiet move does not
    let d0 = &readings.corpus.decisions[0];
    assert!(on(&won, 0).is_empty() && !on(&threat, 0).is_empty() && !on(&threat, 0).contains(&d0.best()));
    // at the decision before (ply 5) every move but the ones that stop it lets the other side end the game at once; the move played (g8f6) is one that lets it
    let before = &readings.corpus.decisions[1];
    assert!(on(&lets, 1).contains(&before.best()) && on(&lets, 1).len() < before.moves.len());
    // a fact that stands on a definition names it among what it rests on
    assert_eq!(threat.rests_on().len(), 2);
    assert_eq!(won.rests_on().len(), 1);
}

#[test]
fn the_fast_readers_of_not_and_at_least_agree_with_layer_zeros_formula() {
    use cs_base::logic::formula::{holds as formula_holds, Domain, Formula};
    use cs_learn::cycle::pattern::{holds, RowMaker};
    use cs_rep::matcher::{Binding, FactIndex};
    let k = kit();
    let (corpus, _) = Corpus::read(&k.game, SMALL);
    let names = &k.st.board().names;
    let one = |rel: &str, of: &[cs_game::Sym]| -> Vec<cs_game::Fact> { of.iter().map(|x| cs_game::Fact { relation: cs_game::Sym::of(rel), args: vec![*x] }).collect() };
    let lit = |t: &str| Formula::Lit(parse_body(t).unwrap().remove(0));
    let some = |v: &str, over: &str, body: Formula| Formula::Some { var: cs_game::Sym::of(v), over: Domain::Relation(cs_game::Sym::of(over)), body: Box::new(body) };
    // NOT: the move takes a unit on a place none of the other side's units then bears on
    let fast = parse_body("played(?me ?k0 ?f ?t) & took(?them ?k1 ?t) & not bear(?them ?k2 ?p ?t)").unwrap();
    let meaning = Formula::And(vec![lit("played(?me ?k0 ?f ?t)"), lit("took(?them ?k1 ?t)"), Formula::Not(Box::new(some("k2", "a_kind", some("p", "a_place", lit("bear(?them ?k2 ?p ?t)")))))]);
    // AT LEAST: a place a side bears on from at least two places
    let twice = Definition::counted(parse_body("twice_borne(?o ?q)").unwrap().remove(0), parse_body("bear(?o ?k ?p ?q)").unwrap(), Some((2, cs_game::Sym::of("p"))));
    let twice_meaning = Formula::AtLeast { count: 2, var: cs_game::Sym::of("p"), over: Domain::Relation(cs_game::Sym::of("a_place")), body: Box::new(some("k", "a_kind", lit("bear(?o ?k ?p ?q)"))) };
    let maker = RowMaker::new(&k, None, &[], 200_000);
    let (mut options, mut nots, mut rows_twice) = (0, 0, 0);
    for d in &corpus.decisions {
        let mut at = maker.at(d);
        for i in 0..d.moves.len() {
            let mut rows = maker.option(&mut at, d, i);
            rows.extend(one("a_kind", names.kind_syms()));
            rows.extend(one("a_place", names.place_syms()));
            let idx = FactIndex::new(&rows);
            options += 1;
            let f = holds(&fast, &idx, 200_000, &mut 0);
            assert_eq!(f, formula_holds(&meaning, &Binding::new(), &idx).unwrap(), "NOT differs at decision ply {} option {i}", d.ply);
            nots += f as usize;
            if i % 7 == 0 {
                let got: std::collections::BTreeSet<Vec<cs_game::Sym>> = twice.rows(&idx, 200_000, 1000).into_iter().map(|r| r.args).collect();
                for o in names.role_syms() { for q in names.place_syms() {
                    let mut b = Binding::new(); b.insert(cs_game::Sym::of("o"), *o); b.insert(cs_game::Sym::of("q"), *q);
                    assert_eq!(got.contains(&vec![*o, *q]), formula_holds(&twice_meaning, &b, &idx).unwrap(), "AT LEAST differs at {o} {q}");
                } }
                rows_twice += got.len();
            }
        }
    }
    assert!(options > 200 && nots > 0 && rows_twice > 0, "{options} options, the negated fact held on {nots}, {rows_twice} rows of the counted definition");
}

#[test]
fn a_fact_marks_some_options_and_reads_as_one_with_its_complement() {
    let (readings, _) = small();
    // the move takes a unit: marked on a few options of the decisions where something can be taken, on none elsewhere
    let takes = PatternFact::new(parse_body("played(?me ?k0 ?f ?t) & took(?them ?k1 ?t) & differ(?me ?them)").unwrap(), &readings);
    let any = PatternFact::new(parse_body("played(?me ?k0 ?f ?t)").unwrap(), &readings);
    let corpus = &readings.corpus;
    let (mut some, mut none) = (0, 0);
    for (d, dec) in corpus.decisions.iter().enumerate() {
        let marked = (0..dec.moves.len()).filter(|i| takes.read(&Spot { decision: d as u32, option: Some(*i as u16) }).unwrap() != Reading::Absent).count();
        let whole = takes.read(&Spot { decision: d as u32, option: None }).unwrap();
        if marked == 0 { none += 1; assert_eq!(whole, Reading::Absent); } else { some += 1; assert_ne!(whole, Reading::Absent); assert!(marked < dec.moves.len()); }
        assert_eq!(any.read(&Spot { decision: d as u32, option: None }).unwrap(), Reading::Absent, "a fact that marks every option tells none apart");
    }
    assert!(some >= 3 && none >= 3, "takes: marked somewhere at {some} decisions, nowhere at {none}");
    // decision 3 of game a (ply 8): the labelled move e4d5 takes
    let d = corpus.decisions.iter().position(|d| d.game == 0 && d.ply == 8).unwrap();
    assert_eq!(takes.read(&Spot { decision: d as u32, option: Some(corpus.decisions[d].best() as u16) }).unwrap(), Reading::Value(1));
}

#[test]
fn the_student_of_one_fact_picks_what_it_marks_and_the_proposer_finds_a_fact_at_the_misses() {
    let (readings, all) = small();
    let limits = CycleLimits { propose_per_cycle: 5, ..Default::default() };
    let measure = StudentMeasure::new(&readings, all.clone(), limits);
    let (r0, n) = measure.share(&[], &all, 1).unwrap();
    let (proposed, rep) = ByScoreTest::default().propose(&readings, &all, &[], &HashSet::new(), &limits, 1).unwrap();
    assert!(rep.misses > 0 && !proposed.is_empty(), "{rep:?}");
    let first: &dyn Candidate<Spot> = &proposed[0].fact;
    let (r1, _) = measure.share(&[first], &all, 1).unwrap();
    println!("OBS 81 small: the student of nothing right on {r0} of {n}; with the proposer's first fact `{}` (score {:.2}, information {:.2}) right on {r1} of {n}", proposed[0].fact.text, proposed[0].score, proposed[0].information);
    assert!(r1 > r0, "the first proposed fact, fitted on the games it was proposed from, does not help: {r0} then {r1} of {n}");
    // a proposal already judged is not proposed again
    let judged: HashSet<String> = proposed.iter().map(|p| p.fact.key.clone()).collect();
    let (again, _) = ByScoreTest::default().propose(&readings, &all, &[], &judged, &limits, 1).unwrap();
    assert!(again.iter().all(|p| !judged.contains(&p.fact.key)));
}

#[test]
#[ignore]
fn the_cycles() {
    let t_all = Instant::now();
    let labels = std::env::var("CY_LABELS").expect("CY_LABELS");
    let out = PathBuf::from(std::env::var("CY_OUT").expect("CY_OUT"));
    let cycles = env_u("CY_CYCLES", 10) as usize;
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let climits = CycleLimits { propose_per_cycle: env_u("CY_PER", 8) as usize, ..Default::default() };
    let glimits = GateLimits::default();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "run".into());

    // ---- the corpus
    let t = Instant::now();
    let text = std::fs::read_to_string(&labels).unwrap();
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, &text);
    let corpus = Arc::new(corpus);
    let s_corpus = t.elapsed().as_secs_f64();
    println!("OBS 81 {tag} corpus: {} games, {} decisions, {} options ({:.1} a decision); left out: {} with one legal move, {} whose label is no legal move; {} games cut at a move not found; read in {s_corpus:.1} s", n.games, n.decisions, n.options, n.options as f64 / n.decisions.max(1) as f64, n.one_move, n.label_not_legal, n.moves_not_found);
    let readings = Readings::new(corpus.clone(), make(), threads, climits);
    let parts: Vec<_> = [Part::Propose, Part::Fit, Part::Choosing, Part::Sealed].iter().map(|p| corpus.games_of(*p, &climits)).collect();
    for (name, g) in ["the proposer's", "fitting", "choosing", "sealed"].iter().zip(&parts) { println!("OBS 81 {tag} split: {name} games {}, decisions {}", g.len(), decisions_of(g).len()); }
    let own = decisions_of(&parts[0]);
    let measure = StudentMeasure::new(&readings, decisions_of(&parts[1]), climits);
    let key_of_games = |g: &[cs_learn::gate::GameOf<Spot>]| cs_rep::sha::sha256_hex(format!("{}\n{}", corpus.key, g.iter().map(|x| x.id.as_str()).collect::<Vec<_>>().join(" ")).as_bytes());
    let choosing = Choosing { name: format!("cycle 81 {tag} choosing"), key: key_of_games(&parts[2]), games: parts[2].clone() };
    let choosing_decisions = decisions_of(&parts[2]);
    let sealed = Sealed::seal(format!("cycle 81 {tag} sealed"), key_of_games(&parts[3]), parts[3].clone());

    // ---- the gate
    std::fs::create_dir_all(&out).unwrap();
    let path = out.join(format!("ledger_{tag}.jsonl"));
    assert!(!path.exists(), "the ledger {} exists: a run does not write over a ledger; give another CY_TAG", path.display());
    let mut ledger = Ledger::open(&path).unwrap();
    let profile: Profile<Spot> = profile_of(PROFILES.iter().find(|p| p.name == "core").unwrap()).unwrap();
    println!("OBS 81 {tag} gate: profile `{}`, checks {}; the rate of false keeps {}; candidates a cycle {}; threads {threads}", profile.name, profile.checks.iter().map(|c| c.card().name).collect::<Vec<_>>().join(", "), glimits.gain_false_keep_rate, climits.propose_per_cycle);

    let mut kept: Vec<Arc<PatternFact<R>>> = vec![];
    let mut judged: HashSet<String> = HashSet::new();
    let mut place = 0usize;
    let (mut sum_propose, mut sum_read, mut sum_judge) = (0.0, 0.0, 0.0);
    let share = |kept: &[Arc<PatternFact<R>>], ds: &[u32]| { let k: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect(); let (r, n) = measure.share(&k, ds, glimits.seed).unwrap(); r as f64 / n.max(1) as f64 };
    println!("OBS 81 {tag} before any cycle: the student of nothing is right on {:.4} of the choosing decisions (a pick at random among the legal moves)", share(&kept, &choosing_decisions));
    for cycle in 1..=cycles {
        let t_cycle = Instant::now();
        // the proposer
        let t = Instant::now();
        let k: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
        let (proposed, rep) = ByScoreTest::default().propose(&readings, &own, &k, &judged, &climits, glimits.seed + cycle as u64).unwrap();
        let s_propose = t.elapsed().as_secs_f64();
        println!("OBS 81 {tag} cycle {cycle} propose: the proposer's student misses {} of its {} decisions; {} decisions read ({} options); {} patterns counted; {} of the shortlist written; {} negated forms scored; left out {} judged before, {} with the same marking as one taken; {} proposed; {s_propose:.1} s (fit {:.1}, count {:.1}, write {:.1})", rep.misses, rep.decisions, rep.decisions_read, rep.options_read, rep.patterns_counted, rep.shortlist_found, rep.negated_scored, rep.left_out_judged, rep.left_out_same_marking, proposed.len(), rep.seconds_fit, rep.seconds_count, rep.seconds_write);
        if proposed.is_empty() { println!("OBS 81 {tag} cycle {cycle}: nothing left to propose; the cycles end"); break; }
        // one pass of reading for all of the cycle's candidates
        let t = Instant::now();
        readings.ensure(&proposed.iter().map(|p| (p.fact.key.clone(), p.fact.body.clone())).collect::<Vec<_>>());
        let s_read = t.elapsed().as_secs_f64();
        println!("OBS 81 {tag} cycle {cycle} read: {} candidates on {} options in {s_read:.1} s ({:.2} microseconds an option a candidate, wall)", proposed.len(), corpus.options, 1e6 * s_read / (corpus.options as f64 * proposed.len() as f64));
        // the gate
        let mut s_judge = 0.0;
        let mut kept_now = 0;
        for p in proposed {
            place += 1;
            let fact = Arc::new(p.fact);
            judged.insert(fact.key.clone());
            let t = Instant::now();
            let k: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
            let v = judge(fact.as_ref(), &k, &choosing, &measure, &profile, &glimits, &mut ledger, &format!("cycle {cycle} place {place}")).unwrap();
            let s = t.elapsed().as_secs_f64();
            s_judge += s;
            let words = match &v { Verdict::Kept => { kept.push(fact.clone()); kept_now += 1; "KEPT".to_string() } Verdict::Refused { check, reason, .. } => format!("refused by {check}: {reason}"), Verdict::NotDecided { check, why } => format!("not decided by {check}: {why}") };
            println!("OBS 81 {tag} cycle {cycle} place {place}: {words}; the proposer's score {:+.1}, information {:.1}; {s:.2} s; `{}`", p.score, p.information, fact.text);
        }
        let s_cycle = t_cycle.elapsed().as_secs_f64();
        sum_propose += s_propose; sum_read += s_read; sum_judge += s_judge;
        println!("OBS 81 {tag} cycle {cycle} done: kept {kept_now} this cycle, {} in all; the student is right on {:.4} of the choosing decisions; {s_cycle:.1} s (propose {s_propose:.1}, read {s_read:.1}, judge {s_judge:.1})", kept.len(), share(&kept, &choosing_decisions));
    }

    // ---- the sealed set, opened twice
    let t = Instant::now();
    let said = |s: &cs_learn::gate::Score| { let (r, n) = s.by_game.iter().fold((0u64, 0u64), |(r, n), g| (r + g.right.iter().filter(|x| **x).count() as u64, n + g.right.len() as u64)); (r, n) };
    let k: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
    let (r0, n0) = said(&audit(&[], &sealed, &measure, &glimits, &mut ledger, "audit: the student of nothing").unwrap());
    let (r1, n1) = said(&audit(&k, &sealed, &measure, &glimits, &mut ledger, "audit: all kept").unwrap());
    let s_audit = t.elapsed().as_secs_f64();
    println!("OBS 81 {tag} SEALED: the student of nothing right on {r0} of {n0} decisions ({:.4}); with the {} kept facts right on {r1} of {n1} ({:.4}); {s_audit:.1} s", r0 as f64 / n0.max(1) as f64, kept.len(), r1 as f64 / n1.max(1) as f64);
    let student = measure.student(&k).unwrap();
    for (c, w) in kept.iter().zip(student.weights().unwrap()) { println!("OBS 81 {tag} kept: weight {w:+.3} `{}`", c.text); }
    let (mut verdicts, mut n_kept, mut refused, mut undecided) = (0, 0, 0, 0);
    let mut by_reason: std::collections::BTreeMap<String, u64> = Default::default();
    for row in ledger.rows() { if let Row::Verdict { verdict, .. } = row { verdicts += 1; match verdict { Verdict::Kept => n_kept += 1, Verdict::Refused { check, reason, .. } => { refused += 1; *by_reason.entry(format!("refused by {check}: {reason}")).or_default() += 1; } Verdict::NotDecided { check, .. } => { undecided += 1; *by_reason.entry(format!("not decided by {check}")).or_default() += 1; } } } }
    println!("OBS 81 {tag} ledger: {verdicts} verdicts: {n_kept} kept, {refused} refused, {undecided} not decided; {}", by_reason.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join("; "));
    let (rc, sc) = (readings.clock(), measure.clock());
    println!("OBS 81 {tag} time: whole run {:.1} s; corpus {s_corpus:.1}; proposing {sum_propose:.1}; reading the candidates {sum_read:.1} (all reading passes {:.1} s for {} facts, {} matchings cut by the fuse); judging {sum_judge:.1}; the measure's scores {:.1} s over {} scores, {} from memory; audits {s_audit:.1}", t_all.elapsed().as_secs_f64(), rc.seconds, rc.facts, rc.cut, sc.seconds, sc.scores, sc.from_memory);
    { let (n, secs) = cs_learn::cycle::pattern::search_clock(); println!("OBS 84 {tag} the answers of the search as rows: {n} questions, {secs:.1} s summed over the threads, {:.0} microseconds a question", 1e6 * secs / n.max(1) as f64); }
    println!("OBS 81 {tag} ledger written {}", path.display());
}

// =================================================================================================================== the wake and the sleep, round by round

use cs_game::rules::StateText;
use cs_game::Game;
use cs_learn::cycle::player::{play, Mover, Player};
use cs_learn::cycle::teach::{label_of, OutsideEngine};
use cs_learn::outside::Uci;

/// `f(i, kit)` for i in 0..n on `threads` threads, each with its own kit; the results in the order of i.
fn par<T: Send, F: Fn(usize, &Kit<R>) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(|| { let k = kit(); let mut v = vec![]; loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } v.push((i, f(i, &k))); } v })).collect();
        hs.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

type Met = (<R as Game>::State, Vec<<R as Game>::Move>, Vec<bool>, u16);

/// The teacher of the labels: the outside engine with its memory in the folder of the run (`teach::OutsideEngine`), three lines.
fn label_teacher(out: &std::path::Path, depth: u32) -> Arc<OutsideEngine> { OutsideEngine::open("stockfish", &out.join(format!("teacher_memory_depth{depth}_lines3.tsv")), depth, 3, CycleLimits::default().line_end_score) }

/// The labels of some states, on all threads, each through the teacher's door (`teach::label_of`); a state with fewer than two legal moves has none.
fn label(teacher: &Arc<OutsideEngine>, states: &[<R as Game>::State], threads: usize) -> Vec<Option<Met>> {
    par(states.len(), threads, |i, k| { let s = &states[i]; let moves = k.game.moves(s); if moves.len() < 2 { return None; } let (accepted, best) = label_of(teacher.as_ref(), k, s, &moves)?; Some((s.clone(), moves, accepted, best)) })
}

/// PLAN 82 PART A: the maker of labels a measure calls with the decisions it is about to read: the teacher is asked for a decision the first time a reader
/// needs its label. `clock`: decisions asked for, of them labelled already.
fn label_maker(corpus: Arc<Corpus<R>>, teacher: Arc<OutsideEngine>, threads: usize, clock: Arc<std::sync::Mutex<(u64, u64)>>) -> Box<dyn Fn(&[u32]) + Send + Sync> {
    Box::new(move |decisions: &[u32]| {
        let todo: Vec<u32> = decisions.iter().copied().filter(|d| !corpus.decisions[*d as usize].labelled()).collect();
        { let mut c = clock.lock().unwrap(); c.0 += decisions.len() as u64; c.1 += (decisions.len() - todo.len()) as u64; }
        if todo.is_empty() { return; }
        let got = par(todo.len(), threads, |i, k| { let dec = &corpus.decisions[todo[i] as usize]; label_of(teacher.as_ref(), k, &dec.state, &dec.moves) });
        // a decision the teacher could not label is given no accepted move
        for (d, l) in todo.iter().zip(got) { let dec = &corpus.decisions[*d as usize]; match l { Some((accepted, best)) => dec.set_label(accepted, best), None => dec.set_label(vec![false; dec.moves.len()], 0) } }
    })
}

/// A match of `a` against `b`: each opening (a seed) is played twice, the sides exchanged. (the score of a, games, games the rules ended, the mean of a's units
/// less b's at the end of a game). A game stopped at the most plies counts a half.
fn match_of(a: &Player, b: &Player, openings: usize, seed: u64, random_plies: usize, most_plies: usize, threads: usize) -> (f64, usize, usize, f64) {
    let res = par(openings * 2, threads, |i, k| {
        let a_role = i % 2;
        let players: [&dyn Mover<R>; 2] = if a_role == 0 { [a, b] } else { [b, a] };
        let p = play(k, players, seed + (i / 2) as u64, random_plies, most_plies);
        let score = p.outcome.as_ref().map(|o| o[a_role] as f64 / 100.0);
        let units = k.game.units(&p.last);
        let mine = units.iter().filter(|u| u.0 == a_role).count() as f64 - units.iter().filter(|u| u.0 != a_role).count() as f64;
        (score, mine)
    });
    let ended = res.iter().filter(|r| r.0.is_some()).count();
    (res.iter().map(|r| r.0.unwrap_or(0.5)).sum(), res.len(), ended, res.iter().map(|r| r.1).sum::<f64>() / res.len().max(1) as f64)
}

/// A match of `a` against the outside engine at its weakest (its skill option at the least, one ply deep): each opening is played twice, the sides exchanged.
/// (the score of a, games, games the rules ended, the mean plies of a game, the mean of a's units less the engine's at the end). The engine draws its weak moves
/// by its own chance, so two runs differ.
fn match_engine(a: &Player, skill: u32, depth: u32, openings: usize, seed: u64, random_plies: usize, most_plies: usize, threads: usize) -> (f64, usize, usize, f64, f64) {
    let res = par(openings * 2, threads, |i, k| {
        let g = &k.game;
        let mut eng = Uci::start("stockfish", &[("Threads".into(), "1".into()), ("Hash".into(), "16".into()), ("Skill Level".into(), skill.to_string())]).expect("the engine starts");
        let a_role = i % 2;
        let seat = a.seat(k);
        let mut s = g.initial();
        let mut plies = 0;
        let outcome = loop {
            if let Some(o) = g.outcome(&s) { break Some(o); }
            if plies >= most_plies { break None; }
            let moves = g.moves(&s);
            let salt = cs_learn::cycle::fnv(&[(seed + (i / 2) as u64).to_le_bytes(), (plies as u64).to_le_bytes()].concat());
            let c = if plies < random_plies { (0..moves.len()).min_by_key(|c| cs_learn::cycle::fnv(&[salt.to_le_bytes(), (*c as u64).to_le_bytes()].concat())).unwrap() } else if g.turn(&s) == a_role { seat.choose(&s, &moves, salt) } else {
                let name = eng.best_at_depth(&g.state_text(&s), depth).expect("the engine answers");
                moves.iter().position(|m| g.move_name(&s, m) == name).unwrap_or_else(|| panic!("the engine's move {name} is not a legal move here"))
            };
            s = g.apply(&s, &moves[c]);
            plies += 1;
        };
        let units = g.units(&s);
        let mine = units.iter().filter(|u| u.0 == a_role).count() as f64 - units.iter().filter(|u| u.0 != a_role).count() as f64;
        (outcome.map(|o| o[a_role] as f64 / 100.0), plies as f64, mine)
    });
    let n = res.len().max(1) as f64;
    (res.iter().map(|r| r.0.unwrap_or(0.5)).sum(), res.len(), res.iter().filter(|r| r.0.is_some()).count(), res.iter().map(|r| r.1).sum::<f64>() / n, res.iter().map(|r| r.2).sum::<f64>() / n)
}

/// The puzzles a player answers with the puzzle's own first answer: (right, asked).
fn puzzles_of(p: &Player, puzzles: &[(String, Vec<String>)], threads: usize) -> (usize, usize) {
    let res = par(puzzles.len(), threads, |i, k| {
        let (text, moves) = &puzzles[i];
        let s = k.game.read_state_text(text).ok()?;
        let s = k.game.apply(&s, &k.game.find_move(&s, &moves[0])?);
        let legal = k.game.moves(&s);
        if legal.is_empty() { return None; }
        let c = p.seat(k).choose(&s, &legal, i as u64);
        Some(k.game.move_name(&s, &legal[c]) == moves[1])
    });
    (res.iter().filter(|r| **r == Some(true)).count(), res.iter().filter(|r| r.is_some()).count())
}

#[test]
#[ignore]
fn the_wake_and_sleep() {
    let t_all = Instant::now();
    let labels = std::env::var("CY_LABELS").expect("CY_LABELS");
    let out = PathBuf::from(std::env::var("CY_OUT").expect("CY_OUT"));
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "wake".into());
    let rounds = env_u("CY_ROUNDS", 10) as usize;
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let (wake_games, wake_positions, depth, openings) = (env_u("CY_WAKE_GAMES", 60) as usize, env_u("CY_WAKE_POSITIONS", 400) as usize, env_u("CY_DEPTH", 12) as u32, env_u("CY_MATCH", 100) as usize);
    let (random_plies, most_plies) = (env_u("CY_RANDOM_PLIES", 4) as usize, env_u("CY_MOST_PLIES", 200) as usize);
    let climits = CycleLimits { propose_per_cycle: env_u("CY_PER", 4) as usize, propose_decisions: wake_positions, ..Default::default() };
    let glimits = GateLimits { gain_first_units: env_u("CY_FIRST", 0), gain_budget_units: env_u("CY_BUDGET", 0), ..Default::default() };

    // ---- the frozen side: the measure's fitting games, the choosing set and the sealed set are games people played. PLAN 82 part A: `CY_STREAM` names more
    // games whose labels are NOT made ahead; they all join the choosing set, and the teacher is asked for one of their positions when the check first reads it
    let k = kit();
    let stream_text = std::env::var("CY_STREAM").ok().map(|f| std::fs::read_to_string(f).unwrap()).unwrap_or_default();
    let stream_ids: HashSet<String> = stream_text.lines().filter_map(|l| l.split('\t').next()).map(String::from).collect();
    let (corpus, n) = Corpus::read(&k.game, &format!("{}{stream_text}", std::fs::read_to_string(&labels).unwrap()));
    let corpus = Arc::new(corpus);
    let readings = Readings::new(corpus.clone(), make(), threads, climits);
    let mut parts: Vec<_> = [Part::Fit, Part::Choosing, Part::Sealed].iter().map(|p| corpus.games_where(|id| !stream_ids.contains(id) && cs_learn::cycle::corpus::part_of(id, &climits) == *p)).collect();
    // the share right is printed on the choosing games labelled ahead only (printing it must not make the teacher label the stream)
    let choosing_decisions = decisions_of(&parts[1]);
    parts[1].extend(corpus.games_where(|id| stream_ids.contains(id)));
    println!("OBS 81 {tag} frozen: {} games people played, {} decisions ({} of them with no label made ahead); fitting games {}, choosing {} ({} of them the stream), sealed {}; the proposer reads none of them: it reads the wake's own positions", n.games, n.decisions, n.unlabelled, parts[0].len(), parts[1].len(), stream_ids.len(), parts[2].len());
    std::fs::create_dir_all(&out).unwrap();
    let teacher = label_teacher(&out, depth);
    let asked_clock = Arc::new(std::sync::Mutex::new((0u64, 0u64)));
    let measure = StudentMeasure::new(&readings, decisions_of(&parts[0]), climits).with_labels(label_maker(corpus.clone(), teacher.clone(), threads, asked_clock.clone()));
    let key_of_games = |g: &[cs_learn::gate::GameOf<Spot>]| cs_rep::sha::sha256_hex(format!("{}\n{}", corpus.key, g.iter().map(|x| x.id.as_str()).collect::<Vec<_>>().join(" ")).as_bytes());
    let choosing = Choosing { name: format!("cycle 81 {tag} choosing"), key: key_of_games(&parts[1]), games: parts[1].clone() };
    let sealed = Sealed::seal(format!("cycle 81 {tag} sealed"), key_of_games(&parts[2]), parts[2].clone());
    std::fs::create_dir_all(&out).unwrap();
    let path = out.join(format!("ledger_{tag}.jsonl"));
    assert!(!path.exists(), "the ledger {} exists: give another CY_TAG", path.display());
    let mut ledger = Ledger::open(&path).unwrap();
    let profile: Profile<Spot> = profile_of(PROFILES.iter().find(|p| p.name == "core").unwrap()).unwrap();
    let puzzles: Vec<(String, Vec<String>)> = std::env::var("CY_PUZZLES").ok().map(|f| std::fs::read_to_string(f).unwrap().lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); let m: Vec<String> = f.get(2)?.split(' ').map(String::from).collect(); if m.len() < 2 { return None; } Some((f[1].to_string(), m)) }).collect()).unwrap_or_default();
    println!("OBS 81 {tag} settings: rounds {rounds}; the wake plays {wake_games} games against itself a round ({random_plies} random plies first, at most {most_plies} plies), {wake_positions} of its positions labelled by the teacher at depth {depth}; {} candidates a round; a match of {openings} openings, each played twice; {} puzzles; threads {threads}", climits.propose_per_cycle, puzzles.len());

    // THE BONES IN FORCE (plan 85): the kinds this run stands on, by their own names
    let proposer: Box<dyn Proposer<R>> = Box::new(ByScoreTest { reader: measure.reader() });
    println!("OBS 85 {tag} the bones in force: rows [{}]; reader `{}` (may play: {}); proposer `{}`; mover: the kept facts read alone; teacher: {} ({} positions in its memory at the start)", cs_learn::cycle::pattern::RowMaker::new(&k, None, &[], climits.match_fuse).kinds_named().join("; "), measure.reader().card(&climits), measure.reader().may_play(), proposer.name(), teacher.card(), teacher.remembered());
    let mut kept: Vec<Arc<PatternFact<R>>> = vec![];
    let mut judged: HashSet<String> = HashSet::new();
    let player_of = |kept: &[Arc<PatternFact<R>>]| { let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect(); Player::new(kept.iter().map(|c| c.body.clone()).collect(), measure.student(&c).unwrap(), climits.match_fuse, readings.definitions()).unwrap() };
    let share = |kept: &[Arc<PatternFact<R>>]| { let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect(); let (r, n) = measure.share(&c, &choosing_decisions, glimits.seed).unwrap(); r as f64 / n.max(1) as f64 };
    // THE BASE SET A PERSON PROPOSES: its definitions join the fact language; its facts go through the gate first, like any candidate
    let mut place = 0;
    let (defs, human) = base();
    for d in defs { println!("OBS 81 {tag} base definition: {}", d.text()); readings.define(d); }
    let first = player_of(&kept);
    if env_u("CY_HUMAN", 1) == 1 {
        let t = Instant::now();
        let facts: Vec<Arc<PatternFact<R>>> = Proposer::<R>::propose(&FromAList { texts: human.clone() }, &readings, &[], &[], &judged, &climits, glimits.seed).unwrap().0.into_iter().map(|p| Arc::new(p.fact)).collect();
        readings.ensure(&facts.iter().map(|p| (p.key.clone(), p.body.clone())).collect::<Vec<_>>());
        for fact in facts {
            place += 1;
            judged.insert(fact.key.clone());
            let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
            let v = judge(fact.as_ref(), &c, &choosing, &measure, &profile, &glimits, &mut ledger, &format!("a person's proposal, place {place}")).unwrap();
            let words = match &v { Verdict::Kept => { readings.define(Definition::new(parse_body(&format!("kept_{}()", kept.len() + 1)).unwrap().remove(0), fact.body.clone())); kept.push(fact.clone()); "KEPT".to_string() } Verdict::Refused { check, reason, .. } => format!("refused by {check}: {reason}"), Verdict::NotDecided { check, .. } => format!("not decided by {check}") };
            println!("OBS 81 {tag} a person's proposal, place {place}: {words}; `{}`", fact.text);
        }
        println!("OBS 81 {tag} a person's proposals: {} kept of {}; right on {:.4} of the choosing decisions; {:.1} s", kept.len(), human.len(), share(&kept), t.elapsed().as_secs_f64());
    }
    let mut player = player_of(&kept);
    let t = Instant::now();
    let (pr, pn) = puzzles_of(&player, &puzzles, threads);
    println!("OBS 81 {tag} round 0: the player before any round ({} facts): right on {:.4} of the choosing decisions; puzzles {pr} of {pn} ({:.4}); {:.1} s", kept.len(), share(&kept), pr as f64 / pn.max(1) as f64, t.elapsed().as_secs_f64());
    let mut sums = [0.0f64; 8];
    let (sf_openings, sf_skill, sf_depth) = (env_u("CY_ENGINE_OPENINGS", 25) as usize, env_u("CY_ENGINE_SKILL", 0) as u32, env_u("CY_ENGINE_DEPTH", 1) as u32);
    for round in 1..=rounds {
        let t_round = Instant::now();
        // THE WAKE: the player as it is plays itself; the positions where it chose are what the sleep reads
        let t = Instant::now();
        let games = par(wake_games, threads, |i, k| play(k, [&player as &dyn Mover<R>, &player], (round * 100_000 + i) as u64, random_plies, most_plies));
        let ended = games.iter().filter(|g| g.outcome.is_some()).count();
        let plies: usize = games.iter().map(|g| g.plies).sum();
        let mut met: Vec<(u64, <R as Game>::State)> = games.into_iter().enumerate().flat_map(|(gi, g)| g.met.into_iter().enumerate().map(move |(pi, s)| (cs_learn::cycle::fnv(&[(round as u64).to_le_bytes(), (gi as u64).to_le_bytes(), (pi as u64).to_le_bytes()].concat()), s))).collect();
        met.sort_by_key(|m| m.0);
        met.truncate(wake_positions);
        let s_wake = t.elapsed().as_secs_f64();
        // THE TEACHER on the wake's positions
        let t = Instant::now();
        let states: Vec<_> = met.into_iter().map(|m| m.1).collect();
        let labelled: Vec<Met> = label(&teacher, &states, threads).into_iter().flatten().collect();
        let s_label = t.elapsed().as_secs_f64();
        // THE SLEEP: the proposer reads the wake's positions; the gate judges on the frozen choosing set
        let t = Instant::now();
        let wake_corpus = Arc::new(Corpus::of_decisions(&format!("wake {round}"), format!("cycle 81 {tag} wake {round}"), labelled));
        let wake_readings = Readings::new(wake_corpus.clone(), make(), threads, climits);
        for d in readings.definitions() { wake_readings.define(d); }
        let wake_kept: Vec<PatternFact<R>> = kept.iter().map(|c| PatternFact::new(c.body.clone(), &wake_readings)).collect();
        let wk: Vec<&dyn Candidate<Spot>> = wake_kept.iter().map(|c| c as &dyn Candidate<Spot>).collect();
        let own: Vec<u32> = (0..wake_corpus.decisions.len() as u32).collect();
        let (proposed, rep) = proposer.propose(&wake_readings, &own, &wk, &judged, &climits, glimits.seed + round as u64).unwrap();
        let s_propose = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let proposed: Vec<(Arc<PatternFact<R>>, f64, f64)> = proposed.into_iter().map(|p| (Arc::new(PatternFact::new(p.fact.body.clone(), &readings)), p.score, p.information)).collect();
        readings.ensure(&proposed.iter().map(|p| (p.0.key.clone(), p.0.body.clone())).collect::<Vec<_>>());
        let s_read = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut kept_now = 0;
        for (fact, score, information) in &proposed {
            place += 1;
            judged.insert(fact.key.clone());
            let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
            let v = judge(fact.as_ref(), &c, &choosing, &measure, &profile, &glimits, &mut ledger, &format!("round {round} place {place}")).unwrap();
            let words = match &v { Verdict::Kept => { readings.define(Definition::new(parse_body(&format!("kept_{}()", kept.len() + 1)).unwrap().remove(0), fact.body.clone())); kept.push(fact.clone()); kept_now += 1; "KEPT".to_string() } Verdict::Refused { check, reason, .. } => format!("refused by {check}: {reason}"), Verdict::NotDecided { check, .. } => format!("not decided by {check}") };
            println!("OBS 81 {tag} round {round} place {place}: {words}; the proposer's score {score:+.1}, information {information:.1}; `{}`", fact.text);
        }
        let s_judge = t.elapsed().as_secs_f64();
        // THE NEXT WAKE'S PLAYER, and how it plays
        let t = Instant::now();
        if kept_now > 0 { player = player_of(&kept); }
        let (score, games_n, ended_m, units) = match_of(&player, &first, openings, 7_000_000 + round as u64 * 1000, random_plies, most_plies, threads);
        let s_match = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (pr, pn) = puzzles_of(&player, &puzzles, threads);
        let s_puzzles = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (e_score, e_games, e_ended, e_plies, e_units) = match_engine(&player, sf_skill, sf_depth, sf_openings, 9_000_000 + round as u64 * 1000, random_plies, most_plies, threads);
        let s_engine = t.elapsed().as_secs_f64();
        println!("OBS 81 {tag} round {round} against the outside engine (skill {sf_skill}, depth {sf_depth}): {e_score:.1} of {e_games} games ({:.3}), {e_ended} ended by the rules, {e_plies:.0} plies a game, units ours less theirs at the end {e_units:+.2}; {s_engine:.1} s", e_score / e_games.max(1) as f64);
        let s_round = t_round.elapsed().as_secs_f64();
        for (a, b) in sums.iter_mut().zip([s_wake, s_label, s_propose, s_read, s_judge, s_match, s_puzzles, s_engine]) { *a += b; }
        println!("OBS 81 {tag} round {round} wake: {wake_games} games, {plies} plies, {ended} ended by the rules; {} positions labelled; the player missed {} of them", rep.decisions, rep.misses);
        println!("OBS 81 {tag} round {round} done: kept {kept_now} this round, {} in all; right on {:.4} of the choosing decisions; against the random mover {score:.1} of {games_n} games ({:.3}), {ended_m} ended by the rules, units ours less theirs at the end {units:+.2}; puzzles {pr} of {pn} ({:.4})", kept.len(), share(&kept), score / games_n.max(1) as f64, pr as f64 / pn.max(1) as f64);
        { let (c, t) = (*asked_clock.lock().unwrap(), teacher.clock()); println!("OBS 82 {tag} round {round} the teacher so far: a measure asked for the labels of {} decisions, {} of them labelled already; positions asked of the teacher {} (the wake's and a measure's), {} of them answered from its memory; {:.1} s of the engine summed over the threads", c.0, c.1, t.asked, t.from_memory, t.seconds); }
        println!("OBS 81 {tag} round {round} time: {s_round:.1} s: wake {s_wake:.1}, teacher {s_label:.1}, propose {s_propose:.1}, read {s_read:.1}, judge {s_judge:.1}, match {s_match:.1}, puzzles {s_puzzles:.1}");
    }
    let said = |s: &cs_learn::gate::Score| s.by_game.iter().fold((0u64, 0u64), |(r, n), g| (r + g.right.iter().filter(|x| **x).count() as u64, n + g.right.len() as u64));
    let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
    let (r0, n0) = said(&audit(&[], &sealed, &measure, &glimits, &mut ledger, "audit: the student of nothing").unwrap());
    let (r1, n1) = said(&audit(&c, &sealed, &measure, &glimits, &mut ledger, "audit: all kept").unwrap());
    println!("OBS 81 {tag} SEALED: nothing {r0} of {n0} ({:.4}); the {} kept facts {r1} of {n1} ({:.4})", r0 as f64 / n0.max(1) as f64, kept.len(), r1 as f64 / n1.max(1) as f64);
    for (c, w) in kept.iter().zip(player.read.weights().unwrap()) { println!("OBS 81 {tag} kept: weight {w:+.3} `{}`", c.text); }
    println!("OBS 81 {tag} time: whole run {:.1} s; wake {:.1}, teacher {:.1}, propose {:.1}, read {:.1}, judge {:.1}, match {:.1}, puzzles {:.1}, the outside engine as opponent {:.1}", t_all.elapsed().as_secs_f64(), sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7]);
    { let (n, secs) = cs_learn::cycle::pattern::search_clock(); println!("OBS 84 {tag} the answers of the search as rows: {n} questions, {secs:.1} s summed over the threads, {:.0} microseconds a question", 1e6 * secs / n.max(1) as f64); }
}

/// PLAN 85, THE BONES: a kind of reader written here, outside the crate, goes through the same doors as the built one (the measure, the proposer), and a
/// kind that says it may not play is refused by the player.
#[test]
fn a_kind_of_reader_written_elsewhere_goes_through_the_doors_and_one_that_may_not_play_is_refused() {
    use cs_learn::cycle::student::{Design, Fitted, Reader, Seen, SumOfWeights};
    use cs_learn::gate::Measure;
    // a kind for the test: the score of a move is the count of the facts on it; it says it may not play
    struct Count;
    struct Counted;
    impl Reader for Count { fn card(&self, _: &CycleLimits) -> String { "a test's reader: the count of the facts".into() } fn may_play(&self) -> bool { false } fn fit(&self, _: &Design, _: &CycleLimits) -> Arc<dyn Fitted> { Arc::new(Counted) } }
    impl Fitted for Counted { fn scores(&self, o: &[Seen]) -> Vec<f64> { o.iter().map(|x| x.facts.len() as f64).collect() } fn may_play(&self) -> bool { false } }
    let (readings, all) = small();
    let limits = CycleLimits::default();
    let fact = PatternFact::new(parse_body("played(?me ?k0 ?f ?t) & took(?them ?k1 ?t) & differ(?me ?them)").unwrap(), &readings);
    let kept: Vec<&dyn Candidate<Spot>> = vec![&fact];
    let (sum, count) = (StudentMeasure::new(&readings, all.clone(), limits), StudentMeasure::of_reader(Arc::new(Count), &readings, all.clone(), limits));
    assert_ne!(Measure::<Spot>::key(&sum), Measure::<Spot>::key(&count), "the key of a measure says its kind of reader");
    assert_eq!(Measure::<Spot>::key(&sum), Measure::<Spot>::key(&StudentMeasure::of_reader(Arc::new(SumOfWeights), &readings, all.clone(), limits)));
    let (r, n) = count.share(&kept, &all, 1).unwrap();
    assert!(n as usize == all.len() && r <= n);
    // the proposer reads the errors of whatever kind it is handed
    let (proposed, _) = ByScoreTest { reader: Arc::new(Count) }.propose(&readings, &all, &kept, &HashSet::new(), &limits, 1).unwrap();
    assert!(!proposed.is_empty());
    // the player: the built kind may play, the test's kind may not
    assert!(Player::new(vec![fact.body.clone()], sum.student(&kept).unwrap(), limits.match_fuse, vec![]).is_ok());
    assert!(Player::new(vec![fact.body.clone()], count.student(&kept).unwrap(), limits.match_fuse, vec![]).is_err());
    // the rows: every kind in force names itself, and the proposer mines what the kinds say
    let k = kit();
    let maker = cs_learn::cycle::pattern::RowMaker::new(&k, None, &[], limits.match_fuse);
    assert_eq!(maker.kinds_named().len(), 6);
    assert!(maker.mined().iter().any(|m| m.0.text() == "played") && maker.mined().iter().any(|m| m.0.text() == "can_keep"));
}

// =================================================================================================================== PLAN 82 part B: the chance table

/// PLAN 82 PART B (SYSTEM_SPEC 9, "A kept fact is not yet a claim"; ledger row 127): for every kept fact of a ledger, on the moves PLAYED in the records where it
/// fires, how often an event follows: after k own moves the mover's count of units less the other side's is greater than before by at least one. Beside it the same
/// rate over all played moves. A measurement: no decision reads it. `CY_LABELS` the games (only the moves are read), `CY_LEDGER` the ledger whose kept facts are read.
#[test]
#[ignore]
fn the_chances() {
    let t_all = Instant::now();
    let text = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "chances".into());
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    // the definitions as the run made them: a person's, then one for each kept fact in the order kept
    let (mut defs, _) = base();
    let mut facts: Vec<(String, Vec<cs_rep::lemma::Lit>)> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row { let body = parse_body(name).unwrap(); defs.push(Definition::new(parse_body(&format!("kept_{}()", facts.len() + 1)).unwrap().remove(0), body.clone())); facts.push((name.clone(), body)); } }
    let games: Vec<Vec<&str>> = text.lines().filter_map(|l| l.split('\t').nth(1)).map(|m| m.split_whitespace().collect()).collect();
    let union: Vec<cs_rep::lemma::Lit> = facts.iter().flat_map(|f| f.1.iter().cloned()).collect();
    const KS: usize = 3;
    // for each game: for each fact (and last, for every played move): fired, and the events after 1, 2, 3 own moves; and whether it fired in the game at all
    let per_game = par(games.len(), threads, |gi, k| {
        let g = &k.game;
        let maker = cs_learn::cycle::pattern::RowMaker::new(k, Some(&union), &defs, 200_000);
        let mut states = vec![g.initial()];
        let mut picks = vec![];
        for name in &games[gi] { let s = states.last().unwrap(); if g.outcome(s).is_some() { break; } let moves = g.moves(s); let Some(i) = moves.iter().position(|m| g.move_name(s, m) == *name) else { break }; let next = g.apply(s, &moves[i]); picks.push((moves, i)); states.push(next); }
        let lead = |s: &<R as Game>::State, me: usize| { let u = g.units(s); u.iter().filter(|x| x.0 == me).count() as i64 - u.iter().filter(|x| x.0 != me).count() as i64 };
        let mut sums = vec![[0u64; 1 + KS]; facts.len() + 1];
        let mut cut = 0;
        for (ply, (moves, i)) in picks.into_iter().enumerate() {
            if ply + 2 * KS >= states.len() { break; }
            let s = &states[ply];
            let me = g.turn(s);
            let before = lead(s, me);
            let events: Vec<bool> = (1..=KS).map(|j| lead(&states[ply + 2 * j], me) > before).collect();
            let d = cs_learn::cycle::corpus::Decision::new(s.clone(), moves, None, 0, 0, ply as u32);
            let mut at = maker.at(&d);
            let idx = cs_rep::matcher::FactIndex::from_facts(maker.option(&mut at, &d, i));
            for f in 0..=facts.len() {
                if f < facts.len() && !cs_learn::cycle::pattern::holds(&facts[f].1, &idx, 200_000, &mut cut) { continue; }
                sums[f][0] += 1;
                for (j, e) in events.iter().enumerate() { sums[f][1 + j] += *e as u64; }
            }
        }
        sums
    });
    let mut total = vec![[0u64; 1 + KS]; facts.len() + 1];
    let mut in_games = vec![0u64; facts.len() + 1];
    for g in &per_game { for f in 0..=facts.len() { if g[f][0] > 0 { in_games[f] += 1; } for j in 0..=KS { total[f][j] += g[f][j]; } } }
    let rate = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let base = total[facts.len()];
    println!("OBS 82 {tag} chances: {} games, {} moves played and read; THE BASE RATE over all of them: a unit ahead after 1 own move {:.4}, after 2 {:.4}, after 3 {:.4}", games.len(), base[0], rate(base[1], base[0]), rate(base[2], base[0]), rate(base[3], base[0]));
    for (f, (name, _)) in facts.iter().enumerate() {
        let t = total[f];
        println!("OBS 82 {tag} chances: fired on {} played moves in {} games ({:.4} of moves); a unit ahead after 1 own move {:.4}, after 2 {:.4}, after 3 {:.4}; against the base after 2: {:+.4}; `{name}`", t[0], in_games[f], rate(t[0], base[0]), rate(t[1], t[0]), rate(t[2], t[0]), rate(t[3], t[0]), rate(t[2], t[0]) - rate(base[2], base[0]));
    }
    println!("OBS 82 {tag} chances time: {:.1} s on {threads} threads; {:.1} microseconds a played move, wall", t_all.elapsed().as_secs_f64(), 1e6 * t_all.elapsed().as_secs_f64() / base[0].max(1) as f64);
}

// ================================================================================================================================ PLAN 83: the reader of a line
use cs_learn::cycle::line::{self, AUnitAhead, AsPlayed, ByBits, ByCategory, ByCount, ByPlies, ByTheTeacher, Doors, EveryLegalMove, FallUnderPass, OfOrder, Plies, Remembered, Stretch, TakesAUnit, TakesAUnitAndKeepsIt, Teacher, TheTeacherRose, TeacherAccepts, Told, WhileAThreatStands, WhileNotQuiet, Why, WHYS};

/// The states and the picks of a record: `states[i]` before the move `picks[i]`, and one more state after the last move.
fn record(k: &Kit<R>, names: &[&str]) -> (Vec<<R as Game>::State>, Vec<(Vec<<R as Game>::Move>, usize)>) {
    let g = &k.game;
    let mut states = vec![g.initial()];
    let mut picks = vec![];
    for name in names { let s = states.last().unwrap(); if g.outcome(s).is_some() { break; } let moves = g.moves(s); let Some(i) = moves.iter().position(|m| g.move_name(s, m) == *name) else { break }; let next = g.apply(s, &moves[i]); picks.push((moves, i)); states.push(next); }
    (states, picks)
}

#[test]
fn the_reader_follows_a_record_and_each_stop_ends_it_where_it_says() {
    let k = kit();
    let (states, picks) = record(&k, &["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"]);
    let doors = |stop: Box<dyn line::Stop>| Doors::<R> { spread: Box::new(EveryLegalMove), threat: None, stop, certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) };
    // the taking at move 2: a unit ahead where the line ends at once, not after the taking back
    let a = line::follow(&k, &states, &picks, 2, &doors(Box::new(ByPlies { plies: 0 })), 40);
    assert!(a.plies == 0 && a.event && a.why == Why::TheStop, "{a:?}");
    let b = line::follow(&k, &states, &picks, 2, &doors(Box::new(ByPlies { plies: 1 })), 40);
    assert!(b.plies == 1 && !b.event, "{b:?}");
    // the bits of the one ply taken are those of an equal choice among the other side's legal moves; the owner took none
    assert!((b.bits_other - (picks[3].0.len() as f64).log2()).abs() < 1e-9 && b.bits_owner == 0.0, "{b:?}");
    // no bits to spend and many replies: the line ends at once
    let c = line::follow(&k, &states, &picks, 2, &doors(Box::new(ByBits { budget: 0.0, plies: Plies::Both })), 40);
    assert!(c.plies == 0 && c.why == Why::TheStop, "{c:?}");
    // a count no position exceeds: the line runs to the end of the record
    let d = line::follow(&k, &states, &picks, 2, &doors(Box::new(ByCount { most: 1e9 })), 40);
    assert!(d.plies == 3 && d.why == Why::TheRecordEnded, "{d:?}");
    // a teacher that names the played move as its only line makes every move certain and of chance 1: no bits
    struct Says(Vec<(u64, String)>);
    impl Teacher<R> for Says { fn lines(&self, k: &Kit<R>, s: &<R as Game>::State) -> Option<Vec<Told>> { let key = k.game.key(s); self.0.iter().find(|x| x.0 == key).map(|x| vec![Told { mv: x.1.clone(), score: 0.0, expected: 0.5 }]) } }
    let says: Arc<dyn Teacher<R>> = Arc::new(Says((0..picks.len()).map(|i| (k.game.key(&states[i]), k.game.move_name(&states[i], &picks[i].0[picks[i].1]))).collect()));
    let e = line::follow(&k, &states, &picks, 2, &Doors::<R> { spread: Box::new(ByTheTeacher { teacher: says.clone(), scale: 50.0 }), threat: None, stop: Box::new(ByBits { budget: 0.5, plies: Plies::Both }), certain: Box::new(TeacherAccepts { teacher: says }), event: Box::new(AUnitAhead) }, 40);
    assert!(e.plies == 3 && e.bits_owner + e.bits_other == 0.0 && e.why == Why::TheRecordEnded, "{e:?}");
}

/// PLAN 83, THE THREAT BY ORDER (lambda search as published): on positions small enough to read by hand.
#[test]
fn a_threat_of_an_order_stands_where_the_trees_of_lambda_search_say() {
    use cs_learn::cycle::line::Threat;
    let k = kit();
    let at = |text: &str| k.game.read_state_text(text).unwrap();
    let takes = |n: u32| OfOrder::<R>::new(Box::new(TakesAUnit), n, 2 * n - 1, 20_000);
    let keeps = |n: u32| OfOrder::<R>::new(Box::new(TakesAUnitAndKeepsIt::default()), n, 2 * n - 1, 20_000);
    // one unit of the side to move far from every unit of the other side: nothing can be taken at once (no order 1); one move brings a unit to bear on it and no
    // reply takes it out of reach (order 2), and it is then kept
    let far = at("1r5k/8/8/8/8/8/P7/7K w - - 0 1");
    assert_eq!((takes(1).size(&k, &far), takes(2).size(&k, &far), keeps(1).size(&k, &far), keeps(2).size(&k, &far)), (Some(0.0), Some(1.0), Some(0.0), Some(1.0)));
    // the same with the unit guarded: it can still be taken in two (the plain goal), and not kept (the goal with the exchange)
    let guarded = at("1r5k/8/8/8/8/8/P7/K7 w - - 0 1");
    assert_eq!((takes(2).size(&k, &guarded), keeps(1).size(&k, &guarded), keeps(2).size(&k, &guarded)), (Some(1.0), Some(0.0), Some(0.0)));
    // a fuse of nothing: nothing is said; a depth too short for the order (one ply for a threat that needs three): no threat is seen
    assert_eq!(OfOrder::<R>::new(Box::new(TakesAUnit), 2, 3, 0).size(&k, &far), None);
    assert_eq!(OfOrder::<R>::new(Box::new(TakesAUnit), 2, 1, 20_000).size(&k, &far), Some(0.0));
    // on a record: after the first move nothing of the mover's stands (the line ends at once); the second move leaves a unit to take, the line is read through
    // the taking and the taking back and ends where the other side, passing, would lose nothing it does not win back
    let (states, picks) = record(&k, &["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"]);
    let doors = || Doors::<R> { spread: Box::new(EveryLegalMove), threat: Some(Box::new(keeps(1))), stop: Box::new(WhileAThreatStands { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) };
    let a = line::follow(&k, &states, &picks, 0, &doors(), 40);
    assert!(a.plies == 0 && a.why == Why::TheStop, "{a:?}");
    let b = line::follow(&k, &states, &picks, 1, &doors(), 40);
    assert!(b.plies == 2 && b.why == Why::TheStop && !b.event, "{b:?}");
    // the line of the taking itself (the third move): the one-sided stop ends it before the taking back (a unit ahead, wrongly); the stop quiet for both sides reads the taking back
    let c = line::follow(&k, &states, &picks, 2, &doors(), 40);
    assert!(c.plies == 0 && c.event, "{c:?}");
    let both = Doors::<R> { spread: Box::new(EveryLegalMove), threat: Some(Box::new(keeps(1))), stop: Box::new(WhileNotQuiet { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) };
    let d = line::follow(&k, &states, &picks, 2, &both, 40);
    assert!(d.plies >= 1 && !d.event, "{d:?}");
}

/// PLAN 84: THE ANSWERS OF THE SEARCH AS ROWS, on a position small enough to read by hand (the second move of the record of the tests of the reader).
#[test]
fn the_answers_of_the_search_are_rows_of_a_move() {
    use cs_learn::cycle::corpus::Decision;
    use cs_learn::cycle::pattern::{RowMaker, CAN_KEEP, THREATENS, WAS_CAN_KEEP, WAS_THREATENED};
    let k = kit();
    // the fitted table names the game's own kinds, and a unit of the kind the rules never let be taken is not in it
    { use cs_game::placed::Placed; let names = k.game.kind_names(); let t = k.worth.as_ref().expect("the fitted table"); assert!(t.keys().all(|x| names.contains(x)) && t.len() + 1 == names.len(), "{t:?} {names:?}"); println!("OBS 84 the worth of the kinds, thousandths of log odds: {:?}", { let mut v: Vec<_> = t.iter().collect(); v.sort(); v }); }
    let (states, picks) = record(&k, &["e2e4", "d7d5", "e4d5"]);
    let d = Decision::new(states[2].clone(), picks[2].0.clone(), None, 0, 0, 0);
    let maker = RowMaker::new(&k, None, &[], 200_000);
    let mut at = maker.at(&d);
    let rows_of = |at: &mut _, name: &str| { let i = d.moves.iter().position(|m| k.game.move_name(&d.state, m) == name).unwrap(); maker.option(at, &d, i).into_iter().map(|f| f.relation.to_string()).collect::<Vec<_>>() };
    let has = |rows: &[String], w: &str| rows.iter().any(|r| r == w);
    // before any move: the mover's unit can be taken and kept if it passes; its own taking would be taken back
    let quiet = rows_of(&mut at, "e4e5");
    assert!(has(&quiet, WAS_THREATENED) && !has(&quiet, WAS_CAN_KEEP), "{quiet:?}");
    // stepping past: nothing can be taken by either side
    assert!(!has(&quiet, CAN_KEEP) && !has(&quiet, THREATENS), "{quiet:?}");
    // the taking: the other side takes back and keeps
    let takes = rows_of(&mut at, "e4d5");
    assert!(has(&takes, CAN_KEEP), "{takes:?}");
    // a guard brought up: the other side's taking is then taken back (not kept), and the mover's own taking would now be kept
    let guards = rows_of(&mut at, "b1c3");
    assert!(!has(&guards, CAN_KEEP) && has(&guards, THREATENS), "{guards:?}");
}

/// PLAN 84, THE MISSES TRACED (Kaveh 2026-12-15: "let's look at the positions the player misses and what the proposer is offering there, and what are the facts we
/// already have"). The player of the kept facts with the weights a run fitted (`CY_LEDGER` its ledger, `CY_LOG` its log, for the lines `kept: weight`), on the
/// labelled decisions of the first `CY_GAMES` games of `CY_LABELS`. At each decision the options are scored; THE TOP is the options of the greatest sum. A decision
/// is ALONE AND RIGHT (one top option, the teacher accepts it), ALONE AND WRONG, A TIE WITH A RIGHT ONE IN IT (the pick is by a hash: right by luck), A TIE WITH NONE.
/// For the wrong ones: which kept facts put the top above the best-scored move the teacher accepts. Timed.
#[test]
#[ignore]
fn the_misses() {
    use cs_learn::cycle::pattern::{holds, RowMaker};
    use cs_rep::matcher::FactIndex;
    let t_all = Instant::now();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "misses".into());
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let most_games = env_u("CY_GAMES", 300) as u32;
    let text = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap();
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let log = std::fs::read_to_string(std::env::var("CY_LOG").expect("CY_LOG")).unwrap();
    let (mut defs, _) = base();
    let mut facts: Vec<(String, Vec<cs_rep::lemma::Lit>, f64)> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row {
        let body = parse_body(name).unwrap();
        let w = log.lines().find_map(|l| { let (a, b) = l.split_once("kept: weight ")?; let _ = a; let (w, rest) = b.split_once(" `")?; if rest.trim_end_matches('`') == name { w.parse::<f64>().ok() } else { None } }).unwrap_or_else(|| panic!("no weight in the log for `{name}`"));
        defs.push(Definition::new(parse_body(&format!("kept_{}()", facts.len() + 1)).unwrap().remove(0), body.clone()));
        facts.push((name.clone(), body, w));
    } }
    let nf = facts.len();
    for (i, f) in facts.iter().enumerate() { println!("OBS 84 {tag} fact {}: weight {:+.3} `{}`", i + 1, f.2, f.0); }
    let k0 = kit();
    let (corpus, _) = Corpus::read(&k0.game, &text);
    let ds: Vec<usize> = (0..corpus.decisions.len()).filter(|i| corpus.decisions[*i].game < most_games && corpus.decisions[*i].labelled()).collect();
    let union: Vec<cs_rep::lemma::Lit> = facts.iter().flat_map(|f| f.1.iter().cloned()).collect();
    // one decision: (class 0..4, size of the top, right ones in the top, options, the facts blamed, a text for an example)
    let per = par(ds.len(), threads, |j, k| {
        let d = &corpus.decisions[ds[j]];
        let maker = RowMaker::new(k, Some(&union), &defs, 200_000);
        let mut at = maker.at(d);
        let mut cut = 0;
        let marks: Vec<Vec<bool>> = (0..d.moves.len()).map(|i| { let idx = FactIndex::from_facts(maker.option(&mut at, d, i)); facts.iter().map(|f| holds(&f.1, &idx, 200_000, &mut cut)).collect() }).collect();
        let score = |i: usize| -> f64 { (0..nf).filter(|f| marks[i][*f]).map(|f| facts[f].2).sum() };
        let scores: Vec<f64> = (0..d.moves.len()).map(score).collect();
        let top = scores.iter().cloned().fold(f64::MIN, f64::max);
        let tops: Vec<usize> = (0..scores.len()).filter(|i| scores[*i] == top).collect();
        let acc = d.accepted();
        let right_in = tops.iter().filter(|i| acc[**i]).count();
        let class = match (tops.len() == 1, right_in > 0) { (true, true) => 0, (true, false) => 1, (false, true) => 2, (false, false) => 3 };
        // the best-scored move the teacher accepts, and what separates the top from it
        let best_acc = (0..scores.len()).filter(|i| acc[*i]).max_by(|a, b| scores[*a].total_cmp(&scores[*b]));
        let mut blame = vec![0u32; nf];
        let mut words = String::new();
        if let (true, Some(b)) = (right_in == 0, best_acc) {
            let t = tops[0];
            for f in 0..nf { if (marks[t][f] && !marks[b][f] && facts[f].2 > 0.0) || (!marks[t][f] && marks[b][f] && facts[f].2 < 0.0) { blame[f] += 1; } }
            let fs = |i: usize| (0..nf).filter(|f| marks[i][*f]).map(|f| (f + 1).to_string()).collect::<Vec<_>>().join(",");
            words = format!("{} | the top {} of {} options: {} (sum {:+.2}, facts {}) | the teacher's: {} (sum {:+.2}, facts {})", k.game.state_text(&d.state), tops.len(), d.moves.len(), k.game.move_name(&d.state, &d.moves[t]), top, fs(t), k.game.move_name(&d.state, &d.moves[b]), scores[b], fs(b));
        }
        // of the same marks as the teacher's move: how many options share its exact set of facts
        let same = best_acc.map(|b| (0..scores.len()).filter(|i| marks[*i] == marks[b]).count()).unwrap_or(0);
        // THE CEILING OF THESE FACTS at this decision, whatever their weights: options with the same facts cannot be told apart, so the best any weights can do is
        // to put on top the set of facts with the greatest share of accepted moves
        let ceiling = (0..scores.len()).filter(|i| acc[*i]).map(|b| { let group: Vec<usize> = (0..scores.len()).filter(|i| marks[*i] == marks[b]).collect(); group.iter().filter(|i| acc[**i]).count() as f64 / group.len() as f64 }).fold(0.0, f64::max);
        // is the teacher's best-scored move PLAIN: every fact that marks it marks more than half of the options here
        let common: Vec<bool> = (0..nf).map(|f| 2 * marks.iter().filter(|m| m[f]).count() > marks.len()).collect();
        let plain = best_acc.is_some_and(|b| (0..nf).all(|f| !marks[b][f] || common[f]));
        let marked: Vec<u32> = (0..nf).map(|f| marks.iter().filter(|m| m[f]).count() as u32).collect();
        (class, tops.len(), right_in, d.moves.len(), blame, words, same, best_acc.map(|b| top - scores[b]).unwrap_or(0.0), ceiling, plain, marked)
    });
    let names = ["alone and right", "alone and wrong", "a tie with a right one in it", "a tie with no right one"];
    let n = per.len() as f64;
    let mut expected = 0.0;
    for c in 0..4 {
        let of: Vec<&_> = per.iter().filter(|x| x.0 == c).collect();
        let m = of.len().max(1) as f64;
        println!("OBS 84 {tag} {}: {} of {} decisions ({:.4}); the top holds {:.1} options of {:.1} on average, {:.2} of them right; options with the very same facts as the teacher's best-scored move {:.1}; the top's sum above that move's {:.2}", names[c], of.len(), per.len(), of.len() as f64 / n, of.iter().map(|x| x.1 as f64).sum::<f64>() / m, of.iter().map(|x| x.3 as f64).sum::<f64>() / m, of.iter().map(|x| x.2 as f64).sum::<f64>() / m, of.iter().map(|x| x.6 as f64).sum::<f64>() / m, of.iter().map(|x| x.7).sum::<f64>() / m);
    }
    for x in &per { expected += x.2 as f64 / x.1 as f64; }
    println!("OBS 84 {tag} the pick drawn evenly from the top is right at {:.4} of the decisions ({} decisions of the first {} games)", expected / n, per.len(), most_games);
    println!("OBS 84 {tag} THE CEILING of these {nf} facts under any weights (the set of facts with the greatest share of accepted moves put on top at every decision; not reachable by one set of weights): {:.4}", per.iter().map(|x| x.8).sum::<f64>() / n);
    let wrong = per.iter().filter(|x| x.2 == 0).count();
    println!("OBS 84 {tag} the teacher's best-scored move is PLAIN (every fact on it marks more than half of the options there) at {} of the {wrong} decisions with no right one in the top, and at {} of the {} with one", per.iter().filter(|x| x.2 == 0 && x.9).count(), per.iter().filter(|x| x.2 > 0 && x.9).count(), per.len() - wrong);
    let options: f64 = per.iter().map(|x| x.3 as f64).sum();
    for f in 0..nf { println!("OBS 84 {tag} fact {} marks {:.4} of the options; weight {:+.3}", f + 1, per.iter().map(|x| x.10[f] as f64).sum::<f64>() / options, facts[f].2); }
    for f in 0..nf { let b: u32 = per.iter().map(|x| x.4[f]).sum(); println!("OBS 84 {tag} fact {} separates the top from the teacher's move at {} of the {} decisions with no right one in the top ({:.3})", f + 1, b, wrong, b as f64 / wrong.max(1) as f64); }
    let none = per.iter().filter(|x| x.2 == 0 && x.4.iter().all(|b| *b == 0)).count();
    println!("OBS 84 {tag} no single fact of that kind at {none} of the {wrong}");
    for c in [1usize, 3] { for x in per.iter().filter(|x| x.0 == c).take(6) { println!("OBS 84 {tag} example, {}: {}", names[c], x.5); } }
    println!("OBS 84 {tag} time: {:.1} s in all on {threads} threads", t_all.elapsed().as_secs_f64());
}

/// PLAN 83, THE LINES READ: the chance table of plan 82 part B counted at the end of a line, the line ended by each kind of stop over each kind of spread, one
/// door changed at a time. `CY_LABELS` a file of games (their moves are read), `CY_LEDGER` a run's ledger (its kept facts are the rows of the table and the
/// categories of realization probability), `CY_GAMES` how many games (200), `CY_MEMORY` the teacher's memory file. Every stage timed.
#[test]
#[ignore]
fn the_lines() {
    let t_all = Instant::now();
    let l = CycleLimits::default();
    let text = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "lines".into());
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let (mut defs, _) = base();
    let mut facts: Vec<(String, Vec<cs_rep::lemma::Lit>)> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row { let body = parse_body(name).unwrap(); defs.push(Definition::new(parse_body(&format!("kept_{}()", facts.len() + 1)).unwrap().remove(0), body.clone())); facts.push((name.clone(), body)); } }
    let games: Vec<Vec<&str>> = text.lines().filter_map(|l| l.split('\t').nth(1)).map(|m| m.split_whitespace().collect()).take(env_u("CY_GAMES", 200) as usize).collect();
    let nf = facts.len();
    let teacher = OutsideEngine::open("stockfish", &PathBuf::from(std::env::var("CY_MEMORY").expect("CY_MEMORY")), l.line_teacher_depth, l.line_teacher_lines, l.line_end_score);
    let teach: Arc<dyn Teacher<R>> = teacher.clone();

    // ---- stage 1: the records, and which facts mark each legal move of each position (the rows of the table; the categories)
    let t = Instant::now();
    let cat0 = ByCategory::new(facts.iter().map(|f| f.1.clone()).collect(), vec![0.0; nf], 0.0, defs.clone(), l.match_fuse);
    let read = par(games.len(), threads, |gi, k| { let (states, picks) = record(k, &games[gi]); let marks: Vec<Vec<Vec<bool>>> = (0..picks.len()).map(|i| cat0.marks(k, &states[i], &picks[i].0)).collect(); (states, picks, marks) });
    let positions: usize = read.iter().map(|r| r.1.len()).sum();
    let t_marks = t.elapsed().as_secs_f64();
    // the rate of a category: the times a move of it was played over the times one was there to play; the same for a move of no category
    let mut played = vec![0u64; nf + 1];
    let mut there = vec![0u64; nf + 1];
    for (_, picks, marks) in &read { for (i, p) in picks.iter().enumerate() {
        for f in 0..nf { if marks[i].iter().any(|m| m[f]) { there[f] += 1; if marks[i][p.1][f] { played[f] += 1; } } }
        if marks[i].iter().any(|m| !m.iter().any(|x| *x)) { there[nf] += 1; if !marks[i][p.1].iter().any(|x| *x) { played[nf] += 1; } }
    } }
    let rate = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let rates: Vec<f64> = (0..nf).map(|f| rate(played[f], there[f])).collect();
    println!("OBS 83 {tag} records: {} games, {positions} positions, {nf} kept facts; the rows of every legal move read in {t_marks:.1} s on {threads} threads ({:.0} microseconds a position, wall)", games.len(), 1e6 * t_marks / positions.max(1) as f64);
    for f in 0..nf { println!("OBS 83 {tag} category {}: played {} of the {} positions it was there to play, rate {:.4}; `{}`", f + 1, played[f], there[f], rates[f], facts[f].0); }
    println!("OBS 83 {tag} category none: played {} of {}, rate {:.4}", played[nf], there[nf], rate(played[nf], there[nf]));

    // ---- stage 2: the teacher at every position and at its pass (the memory is filled once; every kind then reads it)
    let t = Instant::now();
    let fall = FallUnderPass { teacher: teach.clone() };
    let asked = par(read.len(), threads, |gi, k| { use cs_learn::cycle::line::Threat; let mut n = 0; for (i, s) in read[gi].0.iter().enumerate() { if i < read[gi].1.len() && fall.size(k, s).is_some() { n += 1; } } n });
    let c = { let c = teacher.clock(); (c.asked, c.from_memory, c.seconds) };
    println!("OBS 83 {tag} teacher: stockfish depth {} with {} lines; {} positions given a threat size; {} asks, {} from the memory; {:.1} s wall, {:.1} s of engine summed over threads, {:.1} ms an ask made", l.line_teacher_depth, l.line_teacher_lines, asked.iter().sum::<usize>(), c.0, c.1, t.elapsed().as_secs_f64(), c.2, 1000.0 * c.2 / (c.0 - c.1).max(1) as f64);

    // ---- stage 3: the scale of the variation entropy fitted on the records: the one weight of a choice among the teacher's lines of the move played
    let t = Instant::now();
    let k0 = kit();
    let mut seen: Vec<(Vec<f64>, usize)> = vec![];
    let mut outside = 0u64;
    for (states, picks, _) in &read { for (i, p) in picks.iter().enumerate() { let Some(ls) = teach.lines(&k0, &states[i]) else { continue }; let name = k0.game.move_name(&states[i], &p.0[p.1]); match ls.iter().position(|x| x.mv == name) { Some(j) if ls.len() >= 2 && !ls.iter().any(|x| x.score.abs() >= l.line_end_score) => seen.push((ls.iter().map(|x| x.score).collect(), j)), Some(_) => {}, None => outside += 1 } } }
    let like = |scale: f64| seen.iter().map(|(sc, j)| { let b = sc.iter().cloned().fold(f64::MIN, f64::max); (sc[*j] - b) / scale - sc.iter().map(|x| ((x - b) / scale).exp()).sum::<f64>().ln() }).sum::<f64>();
    let grid: Vec<f64> = (0..60).map(|i| 5.0 * (5000f64 / 5.0).powf(i as f64 / 59.0)).collect();
    let fitted = grid.iter().cloned().max_by(|a, b| like(*a).total_cmp(&like(*b))).unwrap();
    println!("OBS 83 {tag} scale: the move played was among the teacher's {} lines at {} positions and outside them at {outside}; the scale of greatest likelihood on a grid of 60 from 5 to 5000, positions with a forced end among the lines left out: {fitted:.1} (the teacher's unit: hundredths of a unit of worth); mean log likelihood a position at 10: {:.4}, at 50: {:.4}, at 100: {:.4}, at the fitted: {:.4}; {:.1} s", l.line_teacher_lines, seen.len(), like(10.0) / seen.len().max(1) as f64, like(50.0) / seen.len().max(1) as f64, like(100.0) / seen.len().max(1) as f64, like(fitted) / seen.len().max(1) as f64, t.elapsed().as_secs_f64());

    // ---- stage 4: the table, one configuration of the doors a block
    type Make = Box<dyn Fn() -> Doors<R> + Sync>;
    let mut configs: Vec<(String, Make)> = vec![];
    configs.push(("REFERENCE 3 plies (plan 82's two own moves later)".into(), Box::new(|| Doors { spread: Box::new(EveryLegalMove), threat: None, stop: Box::new(ByPlies { plies: 3 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) })));
    for b in [2.0, 4.0, 8.0] { configs.push((format!("every legal move, by bits {b}, the other side's plies (row 104)"), Box::new(move || Doors { spread: Box::new(EveryLegalMove), threat: None, stop: Box::new(ByBits { budget: b, plies: Plies::TheOtherSide }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) }))); }
    for scale in [10.0, 50.0, 100.0, fitted] { for b in [1.0, 2.0, 4.0] { for plies in [Plies::Both, Plies::TheOtherSide] { let t = teach.clone(); configs.push((format!("by the teacher at scale {scale:.1}, by bits {b}, plies {plies:?} (variation entropy)"), Box::new(move || Doors { spread: Box::new(ByTheTeacher { teacher: t.clone(), scale }), threat: None, stop: Box::new(ByBits { budget: b, plies }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) }))); } } }
    { let t = teach.clone(); configs.push((format!("by the teacher at scale {fitted:.1}, by bits 2, plies Both, the teacher accepts each move"), Box::new(move || Doors { spread: Box::new(ByTheTeacher { teacher: t.clone(), scale: fitted }), threat: None, stop: Box::new(ByBits { budget: 2.0, plies: Plies::Both }), certain: Box::new(TeacherAccepts { teacher: t.clone() }), event: Box::new(AUnitAhead) }))); }
    for floor in [0.05, 0.15, 0.3] { let t = teach.clone(); configs.push((format!("while a threat of at least {floor} stands (lambda search)"), Box::new(move || Doors { spread: Box::new(EveryLegalMove), threat: Some(Box::new(FallUnderPass { teacher: t.clone() })), stop: Box::new(WhileAThreatStands { floor }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) }))); }
    // the threat by order (lambda search as published): each goal, each order; one kind is held by every thread, so its memory and its cost are one
    let mut orders: Vec<(String, Arc<OfOrder<R>>)> = vec![];
    let order_fuse = env_u("CY_ORDER_FUSE", l.line_order_fuse);
    // (order, depth in plies): the least depth an order can be seen at is 2n - 1; deeper trees of the same order beside it
    for (n, d) in [(1u32, 1u32), (2, 3), (2, 5), (3, 5)] { for keeps in [false, true] {
        let o: Arc<OfOrder<R>> = Arc::new(OfOrder::new(if keeps { Box::new(TakesAUnitAndKeepsIt::default()) } else { Box::new(TakesAUnit) }, n, d, order_fuse));
        let name = format!("while a threat of order {n} stands, trees to {d} plies, goal {} (lambda search as published)", if keeps { "a unit taken and kept" } else { "a unit taken" });
        orders.push((name.clone(), o.clone()));
        if keeps && d <= 3 { let o2 = o.clone(); configs.push((format!("while not quiet for either side, order {n}, trees to {d} plies, goal a unit taken and kept (plan 84)"), Box::new(move || Doors { spread: Box::new(EveryLegalMove), threat: Some(Box::new(o2.clone())), stop: Box::new(WhileNotQuiet { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) }))); }
        configs.push((name, Box::new(move || Doors { spread: Box::new(EveryLegalMove), threat: Some(Box::new(o.clone())), stop: Box::new(WhileAThreatStands { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) })));
    } }
    let (cb, cr, cn, cd) = (facts.iter().map(|f| f.1.clone()).collect::<Vec<_>>(), rates.clone(), rate(played[nf], there[nf]), defs.clone());
    for (b, shared) in [(2.0, false), (8.0, false), (2.0, true), (4.0, true), (8.0, true)] { let (cb, cr, cd) = (cb.clone(), cr.clone(), cd.clone()); configs.push((format!("by category{}, by bits {b}, plies Both (realization probability)", if shared { ", the rate shared among its moves" } else { " as published" }), Box::new(move || Doors { spread: Box::new(Remembered::new(Box::new({ let c = ByCategory::new(cb.clone(), cr.clone(), cn, cd.clone(), l.match_fuse); if shared { c.shared() } else { c } }))), threat: None, stop: Box::new(ByBits { budget: b, plies: Plies::Both }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) }))); }
    for (name, make) in &configs {
        let t = Instant::now();
        // for each fact and, last, for every played move: lines, events, plies, bits of the owner, bits of the other side, and the count of each reason of the end
        let per = par(read.len(), threads, |gi, k| {
            let doors = make();
            let (states, picks, marks) = &read[gi];
            let mut sums = vec![[0f64; 5 + 6]; nf + 1];
            for at in 0..picks.len() {
                let s: Stretch = line::follow(k, states, picks, at, &doors, l.line_most_plies);
                for f in 0..=nf { if f < nf && !marks[at][picks[at].1][f] { continue; } let x = &mut sums[f]; x[0] += 1.0; x[1] += s.event as u64 as f64; x[2] += s.plies as f64; x[3] += s.bits_owner; x[4] += s.bits_other; x[5 + WHYS.iter().position(|w| *w == s.why).unwrap()] += 1.0; }
            }
            sums
        });
        let mut tot = vec![[0f64; 11]; nf + 1];
        for g in &per { for f in 0..=nf { for j in 0..11 { tot[f][j] += g[f][j]; } } }
        let b = tot[nf];
        let card = make();
        println!("OBS 83 {tag} [{name}] doors: spread {}; stop {} ({}); certainty {}; event {}", card.spread.card().name, card.stop.card().name, card.stop.card().numbers, card.certain.card().name, card.event.card().name);
        println!("OBS 83 {tag} [{name}] every played move: {} lines, mean {:.2} plies, a unit ahead at the end {:.4}; ended by the stop {:.3}, the game's end {:.3}, the record's end {:.3}, a move not certain {:.3}, a number not said {:.3}, the most plies {:.3}; {:.1} s", b[0], b[2] / b[0].max(1.0), b[1] / b[0].max(1.0), b[5] / b[0].max(1.0), b[6] / b[0].max(1.0), b[7] / b[0].max(1.0), b[8] / b[0].max(1.0), b[9] / b[0].max(1.0), b[10] / b[0].max(1.0), t.elapsed().as_secs_f64());
        for f in 0..nf { let x = tot[f]; println!("OBS 83 {tag} [{name}] fact {}: {} lines, mean {:.2} plies, a unit ahead at the end {:.4}, against all moves {:+.4}", f + 1, x[0], x[2] / x[0].max(1.0), x[1] / x[0].max(1.0), x[1] / x[0].max(1.0) - b[1] / b[0].max(1.0)); }
    }
    // the cost of each threat by order, and where it agrees with the threat read from the teacher (floor 0.15) over every position of the records
    for (name, o) in &orders {
        let t = Instant::now();
        let per = par(read.len(), threads, |gi, k| { use cs_learn::cycle::line::Threat; let mut x = [0u64; 5]; for (i, s) in read[gi].0.iter().enumerate() { if i >= read[gi].1.len() { continue; } match (o.size(k, s), fall.size(k, s)) { (Some(a), Some(b)) => x[2 * (a < 0.5) as usize + (b < 0.15) as usize] += 1, _ => x[4] += 1 } } x });
        let mut x = [0u64; 5];
        for g in &per { for j in 0..5 { x[j] += g[j]; } }
        let c = o.cost();
        println!("OBS 83 {tag} [{name}] cost: {} questions, {} from its memory, {} stopped by the fuse of {} positions; {} positions made, {:.0} a question read", c.asked, c.remembered, c.fused, order_fuse, c.positions, c.positions as f64 / (c.asked - c.remembered).max(1) as f64);
        println!("OBS 83 {tag} [{name}] against the teacher's fall under a pass of at least 0.15, positions: both stand {}, only the order {}, only the teacher's {}, neither {}, not said {}; {:.1} s", x[0], x[1], x[2], x[3], x[4], t.elapsed().as_secs_f64());
    }
    // ---- stage 5 (PLAN 84 S2): THE CHANCE COUNTED FROM THE LEAF. A leaf is a position quiet for BOTH sides by one kind of the threat: no threat stands against
    // the side to move, and it has no tree of those orders itself (nothing it can take and keep by force); from it the record's next forced stretch is followed, and the event is counted for the side to move at the leaf:
    // for every leaf (the base), for the leaves where a move of a fact is THERE TO PLAY, and for those where the move played is one.
    for (name, o) in orders.iter().filter(|x| x.0.contains("kept") && (x.0.contains("order 1 ") || x.0.contains("to 3 plies"))) {
        for rose in [false, true] {
            let t = Instant::now();
            let per = par(read.len(), threads, |gi, k| {
                use cs_learn::cycle::line::Threat;
                let (states, picks, marks) = &read[gi];
                let doors = Doors::<R> { spread: Box::new(EveryLegalMove), threat: Some(Box::new(o.clone())), stop: Box::new(WhileNotQuiet { floor: 0.5 }), certain: Box::new(AsPlayed), event: if rose { Box::new(TheTeacherRose { teacher: teach.clone(), by: 0.1 }) } else { Box::new(AUnitAhead) } };
                let mut sums = vec![[0f64; 4]; nf + 1];
                let mut seen = 0u64;
                for at in 0..picks.len() {
                    seen += 1;
                    if o.size(k, &states[at]) != Some(0.0) || o.gain(k, &states[at]) != Some(0.0) { continue; }
                    let e = line::follow(k, states, picks, at, &doors, l.line_most_plies).event as u64 as f64;
                    sums[nf][0] += 1.0; sums[nf][1] += e;
                    for f in 0..nf { if marks[at].iter().any(|m| m[f]) { sums[f][0] += 1.0; sums[f][1] += e; } if marks[at][picks[at].1][f] { sums[f][2] += 1.0; sums[f][3] += e; } }
                }
                (sums, seen)
            });
            let mut tot = vec![[0f64; 4]; nf + 1];
            let mut seen = 0u64;
            for (g, n) in &per { seen += n; for f in 0..=nf { for j in 0..4 { tot[f][j] += g[f][j]; } } }
            let base = tot[nf][1] / tot[nf][0].max(1.0);
            let ev = if rose { "the teacher's judgement rose by 0.1" } else { "a unit ahead" };
            println!("OBS 84 {tag} leaf [{name}; event: {ev}] {} leaves of {seen} positions; the event by the end of the next forced stretch, for the side to move at the leaf: {base:.4}; {:.1} s", tot[nf][0], t.elapsed().as_secs_f64());
            for f in 0..nf { let x = tot[f]; println!("OBS 84 {tag} leaf [{name}; event: {ev}] fact {}: there to play at {} leaves, the event {:.4}, against the base {:+.4}; played at {}, the event {:.4}, against the base {:+.4}", f + 1, x[0], x[1] / x[0].max(1.0), x[1] / x[0].max(1.0) - base, x[2], x[3] / x[2].max(1.0), x[3] / x[2].max(1.0) - base); }
        }
    }
    println!("OBS 83 {tag} time: {:.1} s in all on {threads} threads", t_all.elapsed().as_secs_f64());
}

// =================================================================================================================== PLAN 86: the claims

/// PLAN 86, the pieces of a claim on the three small games: every decision's played move is followed, a claim counted on nothing says the base rate, the
/// chances of a claim sum to one, the reader by claims goes through the reader's door, and the Brier score of a sure and right saying is nothing.
#[test]
fn a_claim_is_a_count_drawn_toward_the_base_rate_and_the_reader_by_claims_goes_through_the_door() {
    use cs_learn::cycle::claim::{brier, follow_all, ByClaims, Outcomes, Tally, UnitsBy};
    use cs_learn::cycle::student::Design;
    let (readings, all) = small();
    let (k, l) = (kit(), CycleLimits::default());
    let doors = Doors::<R> { spread: Box::new(EveryLegalMove), threat: Some(Box::new(OfOrder::new(Box::new(TakesAUnitAndKeepsIt::by_worth(k.worth.clone())), 1, 1, l.line_order_fuse))), stop: Box::new(WhileNotQuiet { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) };
    let (followed, clock) = follow_all(&readings.corpus, SMALL, &make(), &doors, &UnitsBy, l.line_most_plies, 2);
    assert_eq!((clock.followed, followed.len()), (all.len(), all.len()));
    for (d, a) in &followed { assert!((a.played as usize) < readings.corpus.decisions[*d as usize].moves.len() && a.class < 3); }
    let takes = PatternFact::new(parse_body("played(?me ?k0 ?f ?t) & took(?them ?k1 ?t) & differ(?me ?them)").unwrap(), &readings);
    let never = PatternFact::new(parse_body("played(?me ?k0 ?f ?f)").unwrap(), &readings);
    let kept: Vec<&dyn Candidate<Spot>> = vec![&takes, &never];
    let design = Design::of(&readings.corpus, &all, &kept).unwrap();
    let tally = Tally::of(&design, &followed, 3);
    assert_eq!(tally.base.iter().sum::<u64>() as usize, all.len());
    assert_eq!(tally.by_fact[1], vec![0, 0, 0], "no move goes from a place to the same place");
    let m = tally.strength();
    assert!(m.is_finite() && m > 0.0);
    for (x, y) in tally.spread(1, m).iter().zip(tally.base_rate()) { assert!((x - y).abs() < 1e-12, "a claim counted on nothing says the base rate"); }
    assert!((tally.spread(0, m).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    // a taking the record played leaves the taker's units against the others' greater or the same or less: whatever it is, the counts of the fact are of its moves
    assert!(tally.by_fact[0].iter().sum::<u64>() <= tally.base.iter().sum::<u64>());
    let reader = Arc::new(ByClaims { followed: Arc::new(followed), stakes: Outcomes::<R>::stakes(&UnitsBy), outcome: "units_by".into() });
    let (r, n) = StudentMeasure::of_reader(reader, &readings, all.clone(), l).share(&kept, &all, 1).unwrap();
    assert!(n as usize == all.len() && r <= n);
    assert_eq!(brier(&[1.0, 0.0], &[true, false]), 0.0);
    assert!((brier(&[0.5, 0.5], &[true, false]) - 0.25).abs() < 1e-12);
}

/// PLAN 86, THE CLAIMS READ (SYSTEM_SPEC 9, "A CLAIM IS A FACT JOINED TO WHAT FOLLOWS"; ledger row 138). For the kept facts of a ledger (`CY_LEDGER`), on the
/// labelled games (`CY_LABELS`; `CY_GAMES` to read fewer): what followed every move a record played (the forced line read to a stop quiet for both sides, the
/// outcome in units), each fact's claim counted on the fitting games and checked on the choosing games, the claims combined and their calibration, and the
/// reader by claims beside the reader by weights. `CY_PUZZLES` for the puzzles. Every stage timed. The sealed games are not read.
#[test]
#[ignore]
fn the_claims() {
    use cs_learn::cycle::claim::{brier, fit_outcomes, follow_all, ByClaims, Outcomes, Tally, UnitsBy};
    use cs_learn::cycle::student::{Design, Reader, SumOfWeights};
    let t_all = Instant::now();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "claims".into());
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let l = CycleLimits::default();
    let text: String = { let all = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap(); let n = env_u("CY_GAMES", u64::MAX) as usize; all.lines().take(n).map(|x| format!("{x}\n")).collect() };
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let k0 = kit();
    let (corpus, n) = Corpus::read(&k0.game, &text);
    let corpus = Arc::new(corpus);
    let readings = Readings::new(corpus.clone(), make(), threads, l);
    let (defs, _) = base();
    for d in defs { readings.define(d); }
    let mut facts: Vec<Arc<PatternFact<R>>> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row {
        let body = parse_body(name).unwrap();
        facts.push(Arc::new(PatternFact::new(body.clone(), &readings)));
        readings.define(Definition::new(parse_body(&format!("kept_{}()", facts.len())).unwrap().remove(0), body));
    } }
    let nf = facts.len();
    for (i, f) in facts.iter().enumerate() { println!("OBS 86 {tag} fact {}: `{}`", i + 1, f.text); }
    let t = Instant::now();
    readings.ensure(&facts.iter().map(|p| (p.key.clone(), p.body.clone())).collect::<Vec<_>>());
    let s_read = t.elapsed().as_secs_f64();
    let kept: Vec<&dyn Candidate<Spot>> = facts.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
    let (fit_d, choose_d) = (decisions_of(&corpus.games_of(Part::Fit, &l)), decisions_of(&corpus.games_of(Part::Choosing, &l)));
    println!("OBS 86 {tag} corpus: {} games, {} decisions; the claims are counted on the {} decisions of the fitting games and checked on the {} of the choosing games; the {nf} facts read in {s_read:.1} s", n.games, n.decisions, fit_d.len(), choose_d.len());

    // ---- what followed every move played
    let outcomes = UnitsBy;
    let (classes, stakes) = (Outcomes::<R>::classes(&outcomes), Outcomes::<R>::stakes(&outcomes));
    let doors = Doors::<R> { spread: Box::new(EveryLegalMove), threat: Some(Box::new(OfOrder::new(Box::new(TakesAUnitAndKeepsIt::by_worth(k0.worth.clone())), 1, 1, l.line_order_fuse))), stop: Box::new(WhileNotQuiet { floor: 0.5 }), certain: Box::new(AsPlayed), event: Box::new(AUnitAhead) };
    let (followed, fc) = follow_all(&corpus, &text, &make(), &doors, &outcomes, l.line_most_plies, threads);
    let followed = Arc::new(followed);
    println!("OBS 86 {tag} followed: the move the record played at {} of {} decisions, its forced line read to a stop quiet for both sides (the threat: lambda search of order 1 to 1 ply, the goal a unit taken and kept by the fitted worth); {:.2} plies a line; outcome `{}` ({}); {:.1} s", fc.followed, fc.decisions, fc.plies as f64 / fc.followed.max(1) as f64, Outcomes::<R>::card(&outcomes).name, Outcomes::<R>::card(&outcomes).numbers, fc.seconds);

    // ---- each fact's claim: counted on the fitting games, checked on the choosing games
    let t = Instant::now();
    let (fit_design, choose_design) = (Design::of(&corpus, &fit_d, &kept).unwrap(), Design::of(&corpus, &choose_d, &kept).unwrap());
    let (tally, held) = (Tally::of(&fit_design, &followed, classes.len()), Tally::of(&choose_design, &followed, classes.len()));
    let m = tally.strength();
    let (b, hb) = (tally.base_rate(), held.base_rate());
    println!("OBS 86 {tag} base: after every move played, on the fitting games ({} moves): {}; on the choosing games ({} moves): {}", tally.base.iter().sum::<u64>(), classes.iter().zip(&b).map(|(c, p)| format!("{c} {p:.4}")).collect::<Vec<_>>().join(", "), held.base.iter().sum::<u64>(), classes.iter().zip(&hb).map(|(c, p)| format!("{c} {p:.4}")).collect::<Vec<_>>().join(", "));
    println!("OBS 86 {tag} prior: the strength by empirical Bayes is {m:.1} moves (a claim's chance is its count drawn toward the base rate by so many moves); {:.2} s", t.elapsed().as_secs_f64());
    for f in 0..nf {
        let (s, c, h) = (tally.spread(f, m), &tally.by_fact[f], &held.by_fact[f]);
        let (cn, hn) = (c.iter().sum::<u64>(), h.iter().sum::<u64>());
        let expected: f64 = s.iter().zip(&stakes).map(|(p, x)| p * x).sum();
        println!("OBS 86 {tag} claim of fact {}: counted on {cn} moves; chance {}; rose against the base {:+.4}, sure to {:.4} (one standard deviation); expected stake {expected:+.4} units; CHECKED on {hn} moves of the choosing games: {}", f + 1, classes.iter().zip(&s).map(|(c, p)| format!("{c} {p:.4}")).collect::<Vec<_>>().join(", "), s[2] - b[2], tally.sd(f, 2, m), classes.iter().zip(h.iter()).map(|(c, x)| format!("{c} {:.4}", *x as f64 / hn.max(1) as f64)).collect::<Vec<_>>().join(", "));
    }

    // ---- the claims combined, and whether the combination is to be believed
    let t = Instant::now();
    let model = fit_outcomes(&fit_design, &followed, &stakes, &l);
    let s_fit = t.elapsed().as_secs_f64();
    println!("OBS 86 {tag} combined: multinomial logistic regression on {} moves, {} steps, {s_fit:.2} s; a move no fact marks: {}", model.samples, model.steps, classes.iter().zip(model.spread(&[])).map(|(c, p)| format!("{c} {p:.4}")).collect::<Vec<_>>().join(", "));
    for f in 0..nf { let s = model.spread(&[f as u16]); println!("OBS 86 {tag} combined, a move only fact {} marks: {}; expected stake {:+.4} units", f + 1, classes.iter().zip(&s).map(|(c, p)| format!("{c} {p:.4}")).collect::<Vec<_>>().join(", "), s.iter().zip(&stakes).map(|(p, x)| p * x).sum::<f64>()); }
    let test: Vec<(Vec<f64>, usize)> = (0..choose_design.at.len()).filter_map(|k| { let a = followed.get(&choose_design.at[k].3)?; Some((model.spread(choose_design.seen(k)[a.played as usize].facts), a.class as usize)) }).collect();
    for (ci, c) in classes.iter().enumerate() {
        let (said, came): (Vec<f64>, Vec<bool>) = test.iter().map(|(p, y)| (p[ci], *y == ci)).unzip();
        let (bs, bb) = (brier(&said, &came), brier(&vec![b[ci]; came.len()], &came));
        println!("OBS 86 {tag} calibration on the {} moves played in the choosing games, outcome `{c}`: Brier score {bs:.5}, the base rate's {bb:.5}, skill {:+.4} (1 less their ratio; above nothing is better than the base rate)", came.len(), 1.0 - bs / bb.max(1e-12));
        // the reliability table: the moves in five equal groups by the chance said
        let mut order: Vec<usize> = (0..said.len()).collect();
        order.sort_by(|x, y| said[*x].total_cmp(&said[*y]));
        let row: Vec<String> = (0..5).map(|g| { let part = &order[g * order.len() / 5..(g + 1) * order.len() / 5]; let n = part.len().max(1) as f64; format!("said {:.4} came {:.4}", part.iter().map(|i| said[*i]).sum::<f64>() / n, part.iter().filter(|i| came[**i]).count() as f64 / n) }).collect();
        println!("OBS 86 {tag} reliability, outcome `{c}`, five equal groups from the least chance said to the greatest: {}", row.join(" | "));
    }

    // ---- the reader by claims beside the reader by weights: the same facts, the same fitting games, the same choosing decisions
    let puzzles: Vec<(String, Vec<String>)> = std::env::var("CY_PUZZLES").ok().map(|f| std::fs::read_to_string(f).unwrap().lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); let m: Vec<String> = f.get(2)?.split(' ').map(String::from).collect(); if m.len() < 2 { return None; } Some((f[1].to_string(), m)) }).collect()).unwrap_or_default();
    let readers: Vec<(&str, Arc<dyn Reader>)> = vec![("the sum of one weight a fact (fitted to the teacher's move)", Arc::new(SumOfWeights)), ("by claims (fitted to what followed the moves people played; the teacher is not read)", Arc::new(ByClaims { followed: followed.clone(), stakes: stakes.clone(), outcome: Outcomes::<R>::card(&outcomes).name.into() })), ("small trees over the facts (fitted to the teacher's move)", Arc::new(cs_learn::cycle::trees::SmallTrees))];
    { let t = Instant::now(); let forest = cs_learn::cycle::trees::fit_trees(&fit_design, &l); let leaves = forest.leaves(); println!("OBS 86 {tag} small trees: {} trees fitted in {:.2} s; {} different conjunctions; the ten of the greatest weight: {}", forest.trees.len(), t.elapsed().as_secs_f64(), leaves.len(), leaves.iter().take(10).map(|(k, v)| format!("[{k}] {v:+.2}")).collect::<Vec<_>>().join("; ")); }
    for (name, reader) in readers {
        let t = Instant::now();
        let measure = StudentMeasure::of_reader(reader, &readings, fit_d.clone(), l);
        let (r, of) = measure.share(&kept, &choose_d, 1).unwrap();
        let s_share = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let player = Player::new(facts.iter().map(|c| c.body.clone()).collect(), measure.student(&kept).unwrap(), l.match_fuse, readings.definitions()).unwrap();
        let (pr, pn) = puzzles_of(&player, &puzzles, threads);
        println!("OBS 86 {tag} reader `{name}`: picks a move the teacher accepts at {r} of {of} choosing decisions ({:.4}), {s_share:.2} s; puzzles {pr} of {pn} ({:.4}), {:.1} s", r as f64 / of.max(1) as f64, pr as f64 / pn.max(1) as f64, t.elapsed().as_secs_f64());
    }
    { let (r, of) = StudentMeasure::new(&readings, fit_d.clone(), l).share(&[], &choose_d, 1).unwrap(); println!("OBS 86 {tag} reader of no fact (a pick by a hash): {r} of {of} ({:.4})", r as f64 / of.max(1) as f64); }
    println!("OBS 86 {tag} time: whole run {:.1} s on {threads} threads; reading the facts {s_read:.1}, following the records {:.1}", t_all.elapsed().as_secs_f64(), fc.seconds);
}

// ---- PLAN 87, A MEASURE (nothing of the loop is changed): WHAT ONE TOUCH OF LAYER 1'S WORKING MEMORY COSTS AGAINST READING THE FACTS AGAIN FROM NOTHING
// (SYSTEM_SPEC 11 "The working memory is kept true by events"; the memory is `cs_rep::working::WorkingMemory`, used as it is).
// THE LOOP'S WAY: at every option the rows are made from nothing and every kept fact is matched from nothing (`Readings::ensure`); each stage is timed here.
// THE MEMORY'S WAY: at a decision the memory holds one entry for each INSTANCE of a definition over the board (one binding of its body; for a counted
// definition one row of its head), its pattern the rows that instance read, a negated literal written as the question it asked (as `working::Reader` records).
// For every option the change of the board's rows is stepped into the memory and stepped back. Against the truth read from nothing after the move:
//   FELL AND MARKED, MARKED AND STILL TRUE (read again for nothing), NOT MARKED AND STILL TRUE (the work saved), NOT MARKED AND FALSE (a defect: must be 0),
//   NEW (true after the move, not held before: a mark cannot find these).
// `CY_ROWS_TOO=1`: one entry more for every row of the board (a larger store). Env: CY_LABELS, CY_LEDGER, CY_GAMES (default 100), CY_TAG.
#[test]
#[ignore]
fn the_cost_of_a_touch() {
    use cs_game::graph_facts::FactReader;
    use cs_game::keeper::GraphKeeper;
    use cs_game::Fact;
    use cs_learn::cycle::pattern::{holds, lit_text, search_clock, text_of, RowMaker};
    use cs_rep::lemma::{Arg, Lit};
    use cs_rep::matcher::{bindings_fused, Binding, FactIndex};
    use cs_rep::statement::{Change, Holder, Says, Standing, Statement};
    use cs_rep::working::{Entry, WorkingMemory};
    let t_all = Instant::now();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "touch".into());
    let rows_too = std::env::var("CY_ROWS_TOO").is_ok_and(|v| v == "1");
    let l = CycleLimits::default();
    let text: String = { let all = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap(); let n = env_u("CY_GAMES", 100) as usize; all.lines().take(n).map(|x| format!("{x}\n")).collect() };
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, &text);
    let (defs, _) = base();
    let mut kept: Vec<Vec<Lit>> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row { kept.push(parse_body(name).unwrap()); } }
    if let Ok(skip) = std::env::var("CY_SKIP") { let skip: Vec<cs_game::Sym> = skip.split(',').map(cs_game::Sym::of).collect(); kept.retain(|f| !f.iter().any(|x| skip.contains(&x.relation))); }
    let union: Vec<Lit> = kept.iter().flatten().cloned().collect();
    // the definitions that read the board alone (every relation of the body a row of the board after a move)
    let on_board = ["unit", "bear", "may_move", "leader"].map(cs_game::Sym::of);
    let board_defs: Vec<&Definition> = defs.iter().filter(|d| d.body.iter().all(|x| x.is_differ() || on_board.contains(&x.relation))).collect();
    println!("OBS 87 {tag} corpus: {} games, {} decisions, {} options; {} kept facts; the definitions over the board: {}", n.games, n.decisions, corpus.options, kept.len(), board_defs.iter().map(|d| format!("`{}`", d.text())).collect::<Vec<_>>().join(", "));

    // ---- the loop's way, stage by stage
    let maker = RowMaker::new(&k, Some(&union), &defs, l.match_fuse);
    let (mut s_at, mut s_rows, mut s_index, mut s_match) = (0.0, 0.0, 0.0, 0.0);
    let (mut options, mut rows_made, mut cut) = (0u64, 0u64, 0u64);
    let search0 = search_clock();
    for d in &corpus.decisions {
        let t = Instant::now(); let mut at = maker.at(d); s_at += t.elapsed().as_secs_f64();
        for i in 0..d.moves.len() {
            let t = Instant::now(); let rows = maker.option(&mut at, d, i); s_rows += t.elapsed().as_secs_f64();
            rows_made += rows.len() as u64;
            let t = Instant::now(); let idx = FactIndex::from_facts(rows); s_index += t.elapsed().as_secs_f64();
            let t = Instant::now(); for f in &kept { std::hint::black_box(holds(f, &idx, l.match_fuse, &mut cut)); } s_match += t.elapsed().as_secs_f64();
            options += 1;
        }
    }
    let search = { let s = search_clock(); (s.0 - search0.0, s.1 - search0.1) };
    let us = |s: f64, per: u64| 1e6 * s / per.max(1) as f64;
    println!("OBS 87 {tag} the loop's way, one thread, {options} options, {:.1} rows an option (only the rows the kept facts name): the rows of the position {:.1} s; the rows of an option {:.1} s ({:.0} microseconds an option, of which the answers of the search {:.1} s over {} questions); the index of the rows {:.1} s ({:.0} microseconds an option); matching the {} kept facts {:.1} s ({:.1} microseconds an option, {:.2} a fact)",
        rows_made as f64 / options as f64, s_at, s_rows, us(s_rows, options), search.1, search.0, s_index, us(s_index, options), kept.len(), s_match, us(s_match, options), us(s_match, options * kept.len() as u64));

    // ---- the memory's way
    let reader = FactReader::new(k.st.board(), None);
    let (unit, leader) = (cs_game::Sym::of("unit"), cs_game::Sym::of("leader"));
    let board_rows = |keeper: &GraphKeeper| -> Vec<Fact> {
        let mut rows = reader.facts(keeper.live());
        if let Some(kind) = k.leader { let more: Vec<Fact> = rows.iter().filter(|f| f.relation == unit && f.args[1] == kind).map(|f| Fact { relation: leader, args: f.args.clone() }).collect(); rows.extend(more); rows.sort(); }
        rows
    };
    // the question a literal asked: its bound placeholders as constants, the rest left open, never negated
    let asked = |x: &Lit, b: &Binding| Lit { neg: false, relation: x.relation, args: x.args.iter().map(|a| match a { Arg::Var(v) => b.get(*v).map(Arg::Const).unwrap_or(Arg::Var(*v)), c => c.clone() }).collect() };
    // the instances of the definitions over an index of rows: a name, and the rows each read
    let instances = |idx: &FactIndex| -> Vec<(String, Vec<Lit>)> {
        let mut out = vec![];
        for d in &board_defs {
            let body: Vec<&Lit> = d.body.iter().filter(|x| !x.is_differ()).collect();
            if d.at_least.is_some() {
                for row in d.rows(idx, u64::MAX, usize::MAX / 32) {
                    let mut b = Binding::new();
                    for (a, v) in d.head.args.iter().zip(&row.args) { if let Arg::Var(x) = a { b.insert(*x, *v); } }
                    out.push((format!("{}({})", row.relation, row.args.iter().map(|a| a.text()).collect::<Vec<_>>().join(" ")), body.iter().map(|x| asked(x, &b)).collect()));
                }
            } else {
                let mut steps = 0u64;
                for b in bindings_fused(&d.body, &Binding::new(), idx, usize::MAX, &mut steps, u64::MAX).0 {
                    let pattern: Vec<Lit> = body.iter().map(|x| asked(x, &b)).collect();
                    out.push((format!("{} by {}", lit_text(&asked(&d.head, &b)), text_of(&pattern)), pattern));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0)); out.dedup_by(|a, b| a.0 == b.0);
        out
    };
    let stmt = |id: &str, pattern: Vec<Lit>| Statement { id: id.to_string(), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] };
    let (mut s_put, mut s_board, mut s_diff, mut s_step, mut s_back, mut s_derive) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut held_all, mut held_inst, mut rows_board, mut changed, mut looked) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut fell_marked, mut marked_true, mut saved, mut missed, mut new_truths, mut true_after, mut row_marked) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut worst: Option<String> = None;
    let mut transitions = 0u64;
    for d in &corpus.decisions {
        let mut keeper = GraphKeeper::new(&k.st, &k.game, &d.state);
        let before = board_rows(&keeper);
        let idx = FactIndex::new(&before);
        let inst = instances(&idx);
        let t = Instant::now();
        let mut mem = WorkingMemory::new();
        let ids: Vec<u64> = inst.iter().map(|(name, pattern)| mem.put_named(Entry::new(stmt(name, pattern.clone()), "learn", "instance")).unwrap().0).collect();
        if rows_too { for f in &before { mem.put_named(Entry::new(stmt(&format!("row {}({})", f.relation, f.args.iter().map(|a| a.text()).collect::<Vec<_>>().join(" ")), vec![Lit { neg: false, relation: f.relation, args: f.args.iter().map(|a| Arg::Const(*a)).collect() }]), "learn", "row")).unwrap(); } }
        s_put += t.elapsed().as_secs_f64();
        for m in &d.moves {
            let after = k.game.apply(&d.state, m);
            let t = Instant::now(); keeper.make(&k.st, &k.game, &after); let rows = board_rows(&keeper); keeper.undo(); s_board += t.elapsed().as_secs_f64();
            let t = Instant::now(); let change = Change::between_sorted(&before, &rows); s_diff += t.elapsed().as_secs_f64();
            changed += (change.added.len() + change.removed.len()) as u64;
            let t = Instant::now(); let stepped = mem.step(change); s_step += t.elapsed().as_secs_f64();
            looked += stepped.touched.looked_at as u64;
            let t = Instant::now(); let now = instances(&FactIndex::new(&rows)); s_derive += t.elapsed().as_secs_f64();
            let truth: HashSet<&str> = now.iter().map(|x| x.0.as_str()).collect();
            let was: HashSet<&str> = inst.iter().map(|x| x.0.as_str()).collect();
            for (id, (name, _)) in ids.iter().zip(&inst) {
                match (mem.marked(*id), truth.contains(name.as_str())) {
                    (true, false) => fell_marked += 1,
                    (true, true) => marked_true += 1,
                    (false, true) => saved += 1,
                    (false, false) => { missed += 1; if worst.is_none() { worst = Some(format!("{name} | at {} after {}", k.game.state_text(&d.state), k.game.move_name(&d.state, m))); } }
                }
            }
            row_marked += stepped.touched.marked.len() as u64;
            new_truths += now.iter().filter(|x| !was.contains(x.0.as_str())).count() as u64;
            true_after += now.len() as u64;
            let t = Instant::now(); mem.back(); s_back += t.elapsed().as_secs_f64();
            transitions += 1;
        }
        held_all += mem.len() as u64; held_inst += inst.len() as u64; rows_board += before.len() as u64;
    }
    let nd = corpus.decisions.len() as u64;
    let held_moves = fell_marked + marked_true + saved + missed;
    println!("OBS 87 {tag} the memory's way, one thread, {transitions} moves from {nd} positions: a position has {:.1} rows of the board and {:.1} instances of the definitions; the memory holds {:.1} entries (one for each row too: {rows_too}); a move changes {:.1} rows of the board",
        rows_board as f64 / nd as f64, held_inst as f64 / nd as f64, held_all as f64 / nd as f64, changed as f64 / transitions as f64);
    println!("OBS 87 {tag} the marks against the truth read from nothing, over {held_moves} pairs of a held instance and a move: fell and marked {fell_marked} ({:.4}); marked and still true {marked_true} ({:.4}); not marked and still true {saved} ({:.4}); NOT MARKED AND FALSE {missed}; entries marked a move {:.1} of {:.1} held; things looked at a move {:.1}; instances true after a move {:.1}, of which new {:.1} (a mark cannot find these)",
        fell_marked as f64 / held_moves as f64, marked_true as f64 / held_moves as f64, saved as f64 / held_moves as f64, row_marked as f64 / transitions as f64, held_all as f64 / nd as f64, looked as f64 / transitions as f64, true_after as f64 / transitions as f64, new_truths as f64 / transitions as f64);
    if let Some(w) = &worst { println!("OBS 87 {tag} the first instance not marked and false: {w}"); }
    println!("OBS 87 {tag} time a move, microseconds: the board's rows after the move (the kept graph stepped and read, sorted) {:.1}; the change by reading the two lists side by side {:.1}; the memory's step (touch and marks) {:.1}; its step back {:.1}; the instances read again from nothing (the index and the definitions) {:.1}. Filling the memory at a position: {:.1} microseconds, {:.2} an entry",
        us(s_board, transitions), us(s_diff, transitions), us(s_step, transitions), us(s_back, transitions), us(s_derive, transitions), us(s_put, nd), us(s_put, held_all));
    println!("OBS 87 {tag} time: whole run {:.1} s on one thread", t_all.elapsed().as_secs_f64());
}

// ---- PLAN 87, THE ANSWERS OF THE SEARCH HELD FOR A DECISION, against asking each afresh: the rows of every option made both ways, compared row by row, each timed.
// Env: CY_LABELS, CY_LEDGER, CY_GAMES (default 100), CY_TAG.
#[test]
#[ignore]
fn the_answers_held() {
    use cs_learn::cycle::pattern::{held_clock, RowMaker};
    use cs_rep::lemma::Lit;
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "held".into());
    let l = CycleLimits::default();
    let text: String = { let all = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap(); let n = env_u("CY_GAMES", 100) as usize; all.lines().take(n).map(|x| format!("{x}\n")).collect() };
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, &text);
    let (defs, _) = base();
    let mut kept: Vec<Vec<Lit>> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row { kept.push(parse_body(name).unwrap()); } }
    let union: Vec<Lit> = kept.iter().flatten().cloned().collect();
    let (fresh, held) = (RowMaker::holding(&k, Some(&union), &defs, l.match_fuse, false), RowMaker::holding(&k, Some(&union), &defs, l.match_fuse, true));
    let (mut s_fresh, mut s_held, mut options, mut differ) = (0.0, 0.0, 0u64, 0u64);
    let mut first: Option<String> = None;
    for d in &corpus.decisions {
        let t = Instant::now(); let mut at = fresh.at(d); let a: Vec<_> = (0..d.moves.len()).map(|i| fresh.option(&mut at, d, i)).collect(); s_fresh += t.elapsed().as_secs_f64();
        let t = Instant::now(); let mut at = held.at(d); let b: Vec<_> = (0..d.moves.len()).map(|i| held.option(&mut at, d, i)).collect(); s_held += t.elapsed().as_secs_f64();
        for (i, (x, y)) in a.iter().zip(&b).enumerate() { options += 1; if x != y { differ += 1; if first.is_none() { first = Some(format!("{} after {}", k.game.state_text(&d.state), k.game.move_name(&d.state, &d.moves[i]))); } } }
    }
    let (read, found) = held_clock();
    println!("OBS 87 {tag} the answers of the search held for a decision, one thread, {} games, {} decisions, {options} options, the {} kept facts: the rows of the options asked afresh {s_fresh:.1} s ({:.0} microseconds an option); with the answers held {s_held:.1} s ({:.0} microseconds an option); the answers of order 0 read {read}, found held {found} ({:.4}); options whose rows differ {differ}{}",
        n.games, n.decisions, kept.len(), 1e6 * s_fresh / options as f64, 1e6 * s_held / options as f64, found as f64 / (read + found).max(1) as f64, first.map(|f| format!(" (the first: {f})")).unwrap_or_default());
}

// ---- PLAN 87, where the time of the board's rows of an option goes (a measure): the kept graph stepped and stepped back; the rows read off it; the index.
#[test]
#[ignore]
fn the_cost_of_the_board_rows() {
    use cs_game::graph_facts::FactReader;
    use cs_game::keeper::GraphKeeper;
    use cs_rep::lemma::Lit;
    use cs_rep::matcher::FactIndex;
    let text: String = { let all = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap(); let n = env_u("CY_GAMES", 100) as usize; all.lines().take(n).map(|x| format!("{x}\n")).collect() };
    let k = kit();
    let (corpus, _) = Corpus::read(&k.game, &text);
    let need: Vec<Lit> = parse_body("unit(?o ?k ?p) & bear(?o ?k ?p ?q) & may_move(?o ?k ?p ?q)").unwrap();
    let reader = FactReader::new(k.st.board(), Some(&need));
    let (mut s_apply, mut s_make, mut s_rows, mut s_clone, mut s_index, mut n, mut rows_n, mut asked, mut units) = (0.0, 0.0, 0.0, 0.0, 0.0, 0u64, 0u64, 0u64, 0u64);
    for d in &corpus.decisions {
        let mut keeper = GraphKeeper::new(&k.st, &k.game, &d.state);
        for m in &d.moves {
            let t = Instant::now(); let after = k.game.apply(&d.state, m); s_apply += t.elapsed().as_secs_f64();
            let t = Instant::now(); keeper.make(&k.st, &k.game, &after); s_make += t.elapsed().as_secs_f64();
            let (a, u) = keeper.asked(); asked += a as u64; units += u as u64;
            let t = Instant::now(); let rows = reader.rows(keeper.live()); s_rows += t.elapsed().as_secs_f64();
            let t = Instant::now(); keeper.undo(); s_make += t.elapsed().as_secs_f64();
            let t = Instant::now(); let copy = rows.clone(); s_clone += t.elapsed().as_secs_f64();
            rows_n += rows.len() as u64;
            let t = Instant::now(); std::hint::black_box(FactIndex::from_facts(copy)); s_index += t.elapsed().as_secs_f64();
            n += 1;
        }
    }
    let us = |s: f64| 1e6 * s / n as f64;
    println!("OBS 87 board rows, one thread, {n} options, {:.1} rows an option; microseconds an option: the move applied {:.1}; the kept graph stepped and stepped back {:.1} ({:.1} units of {:.1} asked again of the rules); the rows read off the graph {:.1}; the rows copied once {:.1}; the index of them {:.1}",
        rows_n as f64 / n as f64, us(s_apply), us(s_make), asked as f64 / n as f64, units as f64 / n as f64, us(s_rows), us(s_clone), us(s_index));
}

// ---- PLAN 87, WHAT THE FACTS BOUND TO, READ: the sum of one weight a fact against the sum that also weighs the shapes of the instances (the kinds of unit
// a fact bound), fitted on the fitting games and read on the choosing games. Env: CY_LABELS, CY_LEDGER, CY_GAMES, CY_TAG.
#[test]
#[ignore]
fn the_bound() {
    use cs_learn::cycle::bound::fit_bound;
    use cs_learn::cycle::student::{fit, right, Design};
    let t_all = Instant::now();
    let tag = std::env::var("CY_TAG").unwrap_or_else(|_| "bound".into());
    let threads = env_u("CY_THREADS", std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(4)) as usize;
    let l = CycleLimits::default();
    let text: String = { let all = std::fs::read_to_string(std::env::var("CY_LABELS").expect("CY_LABELS")).unwrap(); let n = env_u("CY_GAMES", u64::MAX) as usize; all.lines().take(n).map(|x| format!("{x}\n")).collect() };
    let ledger = Ledger::open(&PathBuf::from(std::env::var("CY_LEDGER").expect("CY_LEDGER"))).unwrap();
    let k0 = kit();
    let (corpus, n) = Corpus::read(&k0.game, &text);
    let corpus = Arc::new(corpus);
    let readings = Readings::new(corpus.clone(), make(), threads, l);
    let (defs, _) = base();
    for d in defs { readings.define(d); }
    let mut facts: Vec<Arc<PatternFact<R>>> = vec![];
    for row in ledger.rows() { if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row {
        let body = parse_body(name).unwrap();
        facts.push(Arc::new(PatternFact::new(body.clone(), &readings)));
        readings.define(Definition::new(parse_body(&format!("kept_{}()", facts.len())).unwrap().remove(0), body));
    } }
    for (i, f) in facts.iter().enumerate() { println!("OBS 87 {tag} fact {}: `{}`", i + 1, f.text); }
    let t = Instant::now();
    readings.ensure(&facts.iter().map(|p| (p.key.clone(), p.body.clone())).collect::<Vec<_>>());
    let s_read = t.elapsed().as_secs_f64();
    let kept: Vec<&dyn Candidate<Spot>> = facts.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
    let bodies: Vec<_> = facts.iter().map(|f| f.body.clone()).collect();
    let (fit_d, choose_d) = (decisions_of(&corpus.games_of(Part::Fit, &l)), decisions_of(&corpus.games_of(Part::Choosing, &l)));
    let (mut fit_design, mut choose_design) = (Design::of(&corpus, &fit_d, &kept).unwrap(), Design::of(&corpus, &choose_d, &kept).unwrap());
    // what is kept of a binding: the kinds of unit, as the board names them
    let kinds = |k: &Kit<R>| k.st.board().names.kind_syms().to_vec();
    let t = Instant::now();
    fit_design.bind(readings.instances(&fit_d, &bodies, &kinds, l.bound_most)).unwrap();
    choose_design.bind(readings.instances(&choose_d, &bodies, &kinds, l.bound_most)).unwrap();
    let s_bind = t.elapsed().as_secs_f64();
    let per = |d: &Design| (0..d.options()).map(|o| d.bound_of(o).len()).sum::<usize>() as f64 / d.options().max(1) as f64;
    println!("OBS 87 {tag} corpus: {} games, {} decisions; fitted on {} decisions, read on {} others; the {} facts read in {s_read:.1} s; what they bound to (the kinds of unit) read in {s_bind:.1} s on {threads} threads, {:.2} instances an option", n.games, n.decisions, fit_d.len(), choose_d.len(), facts.len(), per(&choose_design));
    let t = Instant::now(); let plain = fit(&fit_design, &l); let s_plain = t.elapsed().as_secs_f64();
    let t = Instant::now(); let bound = fit_bound(&fit_design, &l); let s_bound = t.elapsed().as_secs_f64();
    let share = |f: &dyn cs_learn::cycle::student::Fitted, d: &Design| { let r = right(d, f, 1).0; (r.iter().filter(|x| **x).count(), r.len()) };
    let ((pr, of), (br, _)) = (share(&plain, &choose_design), share(&bound, &choose_design));
    let ((pf, off), (bf, _)) = (share(&plain, &fit_design), share(&bound, &fit_design));
    println!("OBS 87 {tag} reader `the sum of one weight a fact`: picks a move the teacher accepts at {pr} of {of} choosing decisions ({:.4}); on its own fitting decisions {pf} of {off} ({:.4}); fitted in {s_plain:.2} s", pr as f64 / of as f64, pf as f64 / off as f64);
    println!("OBS 87 {tag} reader `the sum by what was bound`: {br} of {of} choosing decisions ({:.4}); on its own fitting decisions {bf} of {off} ({:.4}); {} shapes met on at least {} options have a weight; fitted in {s_bound:.2} s, {} steps", br as f64 / of as f64, bf as f64 / off as f64, bound.shapes(), l.bound_least, bound.steps);
    // both right, one right: the decisions the second reader wins and loses
    let (a, b) = (right(&choose_design, &plain, 1).0, right(&choose_design, &bound, 1).0);
    println!("OBS 87 {tag} decision by decision on the choosing games: both right {}, only the sum by what was bound {}, only the plain sum {}, neither {}", a.iter().zip(&b).filter(|(x, y)| **x && **y).count(), a.iter().zip(&b).filter(|(x, y)| !**x && **y).count(), a.iter().zip(&b).filter(|(x, y)| **x && !**y).count(), a.iter().zip(&b).filter(|(x, y)| !**x && !**y).count());
    let mut told = bound.told();
    told.sort_by(|x, y| y.3.abs().total_cmp(&x.3.abs()));
    for (f, pairs, on, w) in told.iter().take(24) { println!("OBS 87 {tag} shape: fact {} with {}: weight {w:+.3} beside the fact's {:+.3}; on {on} options", f + 1, pairs.iter().map(|(k, v)| format!("?{}={}", k.text(), v.text())).collect::<Vec<_>>().join(" "), bound.w[*f as usize]); }
    println!("OBS 87 {tag} time: whole run {:.1} s; the facts {s_read:.1}, what they bound to {s_bind:.1}, the two fits {:.2}", t_all.elapsed().as_secs_f64(), s_plain + s_bound);
}

#[test]
fn what_a_fact_bound_to_is_handed_to_the_reader_and_the_answers_held_give_the_same_rows() {
    use cs_learn::cycle::bound::fit_bound;
    use cs_learn::cycle::pattern::RowMaker;
    use cs_learn::cycle::student::{Design, Fitted};
    let (readings, all) = small();
    let (defs, _) = base();
    for d in &defs { readings.define(d.clone()); }
    let fact = PatternFact::new(parse_body("played(?me ?k0 ?f ?t) & took(?them ?k1 ?t)").unwrap(), &readings);
    let kept: Vec<&dyn Candidate<Spot>> = vec![&fact];
    let mut design = Design::of(&readings.corpus, &all, &kept).unwrap();
    assert!(design.seen(0).iter().all(|o| o.bound.is_empty()), "a design no source bound hands no instance");
    let kinds = |k: &Kit<R>| k.st.board().names.kind_syms().to_vec();
    design.bind(readings.instances(&all, &[fact.body.clone()], &kinds, 16)).unwrap();
    // every option the fact marks has one instance, and it names the kind that moved and the kind taken, nothing else
    let mut marked = 0;
    for k in 0..design.at.len() { for o in design.seen(k) {
        assert_eq!(o.facts.len(), o.bound.len());
        for i in o.bound { marked += 1; assert_eq!(i.bound.iter().map(|(v, _)| v.text()).collect::<Vec<_>>(), vec!["k0", "k1"]); }
    } }
    assert!(marked > 0);
    assert!(design.bind(vec![]).is_err(), "a binding of another count of options is refused");
    // the reader of what was bound: with a shape on every option it stands on, it scores two takings of different kinds apart; it says it may play
    let l = CycleLimits { bound_least: 1, ..CycleLimits::default() };
    let s = fit_bound(&design, &l);
    assert!(s.shapes() > 1 && s.may_play());
    assert_eq!(s.told().len(), s.shapes());
    // the answers of the search held for a decision give the rows that asking each afresh gives
    let k = kit();
    let body = parse_body("played(?me ?k0 ?f ?t) & can_keep(?them) & threatens(?me) & can_force(?them) & was_can_keep(?me)").unwrap();
    let (fresh, held) = (RowMaker::holding(&k, Some(&body), &defs, l.match_fuse, false), RowMaker::holding(&k, Some(&body), &defs, l.match_fuse, true));
    for d in &readings.corpus.decisions { let (mut a, mut b) = (fresh.at(d), held.at(d)); for i in 0..d.moves.len() { assert_eq!(fresh.option(&mut a, d, i), held.option(&mut b, d, i)); } }
}
