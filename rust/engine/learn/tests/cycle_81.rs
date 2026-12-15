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
use cs_learn::cycle::propose::{parse_body, propose};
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
    Kit { game, st, leader }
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
    let (proposed, rep) = propose(&readings, &all, &[], &HashSet::new(), &limits, 1).unwrap();
    assert!(rep.misses > 0 && !proposed.is_empty(), "{rep:?}");
    let first: &dyn Candidate<Spot> = &proposed[0].fact;
    let (r1, _) = measure.share(&[first], &all, 1).unwrap();
    println!("OBS 81 small: the student of nothing right on {r0} of {n}; with the proposer's first fact `{}` (score {:.2}, information {:.2}) right on {r1} of {n}", proposed[0].fact.text, proposed[0].score, proposed[0].information);
    assert!(r1 > r0, "the first proposed fact, fitted on the games it was proposed from, does not help: {r0} then {r1} of {n}");
    // a proposal already judged is not proposed again
    let judged: HashSet<String> = proposed.iter().map(|p| p.fact.key.clone()).collect();
    let (again, _) = propose(&readings, &all, &[], &judged, &limits, 1).unwrap();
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
        let (proposed, rep) = propose(&readings, &own, &k, &judged, &climits, glimits.seed + cycle as u64).unwrap();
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
    for (c, w) in kept.iter().zip(&student.w) { println!("OBS 81 {tag} kept: weight {w:+.3} `{}`", c.text); }
    let (mut verdicts, mut n_kept, mut refused, mut undecided) = (0, 0, 0, 0);
    let mut by_reason: std::collections::BTreeMap<String, u64> = Default::default();
    for row in ledger.rows() { if let Row::Verdict { verdict, .. } = row { verdicts += 1; match verdict { Verdict::Kept => n_kept += 1, Verdict::Refused { check, reason, .. } => { refused += 1; *by_reason.entry(format!("refused by {check}: {reason}")).or_default() += 1; } Verdict::NotDecided { check, .. } => { undecided += 1; *by_reason.entry(format!("not decided by {check}")).or_default() += 1; } } } }
    println!("OBS 81 {tag} ledger: {verdicts} verdicts: {n_kept} kept, {refused} refused, {undecided} not decided; {}", by_reason.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join("; "));
    let (rc, sc) = (readings.clock(), measure.clock());
    println!("OBS 81 {tag} time: whole run {:.1} s; corpus {s_corpus:.1}; proposing {sum_propose:.1}; reading the candidates {sum_read:.1} (all reading passes {:.1} s for {} facts, {} matchings cut by the fuse); judging {sum_judge:.1}; the measure's scores {:.1} s over {} scores, {} from memory; audits {s_audit:.1}", t_all.elapsed().as_secs_f64(), rc.seconds, rc.facts, rc.cut, sc.seconds, sc.scores, sc.from_memory);
    println!("OBS 81 {tag} ledger written {}", path.display());
}

// =================================================================================================================== the wake and the sleep, round by round

use cs_game::rules::StateText;
use cs_game::Game;
use cs_learn::cycle::player::{play, Player};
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

/// The teacher's labels of some states (one engine a thread): the accepted moves are the first moves of the lines whose score equals the best line's.
fn label(states: &[<R as Game>::State], depth: u32, lines: u32, threads: usize) -> Vec<Option<Met>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, Option<Met>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.max(1)).map(|_| sc.spawn(|| {
            let k = kit();
            let mut eng = Uci::start("stockfish", &[("Threads".into(), "1".into()), ("Hash".into(), "16".into()), ("MultiPV".into(), lines.to_string())]).expect("the teacher starts");
            let mut v = vec![];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= states.len() { break; }
                let s = &states[i];
                let moves = k.game.moves(s);
                let names: Vec<String> = moves.iter().map(|m| k.game.move_name(s, m)).collect();
                let met = eng.lines(&k.game.state_text(s), depth).ok().and_then(|ls| {
                    let best_score = ls.first()?.1.clone();
                    let acc: Vec<&str> = ls.iter().filter(|l| l.1 == best_score).map(|l| l.0.as_str()).collect();
                    let best = names.iter().position(|n| n == acc[0])?;
                    Some((s.clone(), moves.clone(), names.iter().map(|n| acc.contains(&n.as_str())).collect(), best as u16))
                });
                v.push((i, if moves.len() >= 2 { met } else { None }));
            }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().expect("a labeller")).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// PLAN 82 PART A, THE LABEL MEMORY: the teacher is asked for a position the first time a reader needs its label, never before and never twice. A file, one
/// position a line (`<the game's text of the state><TAB><the accepted moves, the first line first, or - where the teacher gave none>`), read at the start and
/// added to. `clock`: decisions asked for, of them found labelled already, found in the memory, asked of the teacher; the teacher's wall seconds.
struct LabelMemory { map: std::sync::Mutex<std::collections::HashMap<String, String>>, file: std::sync::Mutex<std::fs::File>, clock: std::sync::Mutex<(u64, u64, u64, u64, f64)> }

fn label_memory(path: &std::path::Path) -> Arc<LabelMemory> {
    let map = std::fs::read_to_string(path).unwrap_or_default().lines().filter_map(|l| l.split_once('\t').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
    Arc::new(LabelMemory { map: std::sync::Mutex::new(map), file: std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap()), clock: Default::default() })
}

/// The maker of labels a measure calls with the decisions it is about to read.
fn label_maker(corpus: Arc<Corpus<R>>, memory: Arc<LabelMemory>, depth: u32, threads: usize) -> Box<dyn Fn(&[u32]) + Send + Sync> {
    Box::new(move |decisions: &[u32]| {
        use std::io::Write;
        let todo: Vec<u32> = decisions.iter().copied().filter(|d| !corpus.decisions[*d as usize].labelled()).collect();
        { let mut c = memory.clock.lock().unwrap(); c.0 += decisions.len() as u64; c.1 += (decisions.len() - todo.len()) as u64; }
        if todo.is_empty() { return; }
        let k = kit();
        let texts: Vec<String> = todo.iter().map(|d| k.game.state_text(&corpus.decisions[*d as usize].state)).collect();
        let known: Vec<Option<String>> = { let m = memory.map.lock().unwrap(); texts.iter().map(|t| m.get(t).cloned()).collect() };
        let ask: Vec<usize> = (0..todo.len()).filter(|i| known[*i].is_none()).collect();
        let t = Instant::now();
        let states: Vec<_> = ask.iter().map(|i| corpus.decisions[todo[*i] as usize].state.clone()).collect();
        let fresh = label(&states, depth, 3, threads);
        let mut answer: Vec<Option<String>> = known;
        {
            let (mut m, mut f) = (memory.map.lock().unwrap(), memory.file.lock().unwrap());
            for (i, met) in ask.iter().zip(fresh) {
                let dec = &corpus.decisions[todo[*i] as usize];
                // the accepted moves by name, the teacher's first move first
                let names = met.map(|(_, moves, flags, best)| { let mut v = vec![k.game.move_name(&dec.state, &moves[best as usize])]; v.extend(moves.iter().zip(&flags).enumerate().filter(|(j, (_, a))| **a && *j != best as usize).map(|(_, (mv, _))| k.game.move_name(&dec.state, mv))); v.join(",") }).unwrap_or_else(|| "-".into());
                writeln!(f, "{}\t{names}", texts[*i]).unwrap();
                m.insert(texts[*i].clone(), names.clone());
                answer[*i] = Some(names);
            }
        }
        for (i, d) in todo.iter().enumerate() {
            let dec = &corpus.decisions[*d as usize];
            let names: Vec<String> = dec.moves.iter().map(|m| k.game.move_name(&dec.state, m)).collect();
            let acc: Vec<&str> = answer[i].as_deref().unwrap_or("-").split(',').collect();
            match names.iter().position(|n| n == acc[0]) { Some(best) => dec.set_label(names.iter().map(|n| acc.contains(&n.as_str())).collect(), best as u16), None => dec.set_label(vec![false; names.len()], 0) }
        }
        let mut c = memory.clock.lock().unwrap(); c.2 += (todo.len() - ask.len()) as u64; c.3 += ask.len() as u64; c.4 += t.elapsed().as_secs_f64();
    })
}

/// A match of `a` against `b`: each opening (a seed) is played twice, the sides exchanged. (the score of a, games, games the rules ended, the mean of a's units
/// less b's at the end of a game). A game stopped at the most plies counts a half.
fn match_of(a: &Player, b: &Player, openings: usize, seed: u64, random_plies: usize, most_plies: usize, threads: usize) -> (f64, usize, usize, f64) {
    let res = par(openings * 2, threads, |i, k| {
        let a_role = i % 2;
        let players = if a_role == 0 { [a, b] } else { [b, a] };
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
        let maker = a.maker(k);
        let mut s = g.initial();
        let mut plies = 0;
        let outcome = loop {
            if let Some(o) = g.outcome(&s) { break Some(o); }
            if plies >= most_plies { break None; }
            let moves = g.moves(&s);
            let salt = cs_learn::cycle::fnv(&[(seed + (i / 2) as u64).to_le_bytes(), (plies as u64).to_le_bytes()].concat());
            let c = if plies < random_plies { (0..moves.len()).min_by_key(|c| cs_learn::cycle::fnv(&[salt.to_le_bytes(), (*c as u64).to_le_bytes()].concat())).unwrap() } else if g.turn(&s) == a_role { a.choose(&maker, &s, &moves, salt) } else {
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
        let c = p.choose(&p.maker(k), &s, &legal, i as u64);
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
    let memory = label_memory(&out.join(format!("label_memory_depth{depth}.tsv")));
    let measure = StudentMeasure::new(&readings, decisions_of(&parts[0]), climits).with_labels(label_maker(corpus.clone(), memory.clone(), depth, threads));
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

    let mut kept: Vec<Arc<PatternFact<R>>> = vec![];
    let mut judged: HashSet<String> = HashSet::new();
    let player_of = |kept: &[Arc<PatternFact<R>>]| { let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect(); Player::new(kept.iter().map(|c| c.body.clone()).collect(), measure.student(&c).unwrap().w, climits.match_fuse, readings.definitions()) };
    let share = |kept: &[Arc<PatternFact<R>>]| { let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect(); let (r, n) = measure.share(&c, &choosing_decisions, glimits.seed).unwrap(); r as f64 / n.max(1) as f64 };
    // THE BASE SET A PERSON PROPOSES: its definitions join the fact language; its facts go through the gate first, like any candidate
    let mut place = 0;
    let (defs, human) = base();
    for d in defs { println!("OBS 81 {tag} base definition: {}", d.text()); readings.define(d); }
    let first = player_of(&kept);
    if env_u("CY_HUMAN", 1) == 1 {
        let t = Instant::now();
        let facts: Vec<Arc<PatternFact<R>>> = human.iter().map(|f| Arc::new(PatternFact::new(parse_body(f).unwrap(), &readings))).collect();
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
        let games = par(wake_games, threads, |i, k| play(k, [&player, &player], (round * 100_000 + i) as u64, random_plies, most_plies));
        let ended = games.iter().filter(|g| g.outcome.is_some()).count();
        let plies: usize = games.iter().map(|g| g.plies).sum();
        let mut met: Vec<(u64, <R as Game>::State)> = games.into_iter().enumerate().flat_map(|(gi, g)| g.met.into_iter().enumerate().map(move |(pi, s)| (cs_learn::cycle::fnv(&[(round as u64).to_le_bytes(), (gi as u64).to_le_bytes(), (pi as u64).to_le_bytes()].concat()), s))).collect();
        met.sort_by_key(|m| m.0);
        met.truncate(wake_positions);
        let s_wake = t.elapsed().as_secs_f64();
        // THE TEACHER on the wake's positions
        let t = Instant::now();
        let states: Vec<_> = met.into_iter().map(|m| m.1).collect();
        let labelled: Vec<Met> = label(&states, depth, 3, threads).into_iter().flatten().collect();
        let s_label = t.elapsed().as_secs_f64();
        // THE SLEEP: the proposer reads the wake's positions; the gate judges on the frozen choosing set
        let t = Instant::now();
        let wake_corpus = Arc::new(Corpus::of_decisions(&format!("wake {round}"), format!("cycle 81 {tag} wake {round}"), labelled));
        let wake_readings = Readings::new(wake_corpus.clone(), make(), threads, climits);
        for d in readings.definitions() { wake_readings.define(d); }
        let wake_kept: Vec<PatternFact<R>> = kept.iter().map(|c| PatternFact::new(c.body.clone(), &wake_readings)).collect();
        let wk: Vec<&dyn Candidate<Spot>> = wake_kept.iter().map(|c| c as &dyn Candidate<Spot>).collect();
        let own: Vec<u32> = (0..wake_corpus.decisions.len() as u32).collect();
        let (proposed, rep) = propose(&wake_readings, &own, &wk, &judged, &climits, glimits.seed + round as u64).unwrap();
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
        { let c = *memory.clock.lock().unwrap(); println!("OBS 82 {tag} round {round} labels so far: decisions asked for {}, labelled already {}, from the memory {}, asked of the teacher {} ({:.1} s of the teacher, inside the judging)", c.0, c.1, c.2, c.3, c.4); }
        println!("OBS 81 {tag} round {round} time: {s_round:.1} s: wake {s_wake:.1}, teacher {s_label:.1}, propose {s_propose:.1}, read {s_read:.1}, judge {s_judge:.1}, match {s_match:.1}, puzzles {s_puzzles:.1}");
    }
    let said = |s: &cs_learn::gate::Score| s.by_game.iter().fold((0u64, 0u64), |(r, n), g| (r + g.right.iter().filter(|x| **x).count() as u64, n + g.right.len() as u64));
    let c: Vec<&dyn Candidate<Spot>> = kept.iter().map(|c| c.as_ref() as &dyn Candidate<Spot>).collect();
    let (r0, n0) = said(&audit(&[], &sealed, &measure, &glimits, &mut ledger, "audit: the student of nothing").unwrap());
    let (r1, n1) = said(&audit(&c, &sealed, &measure, &glimits, &mut ledger, "audit: all kept").unwrap());
    println!("OBS 81 {tag} SEALED: nothing {r0} of {n0} ({:.4}); the {} kept facts {r1} of {n1} ({:.4})", r0 as f64 / n0.max(1) as f64, kept.len(), r1 as f64 / n1.max(1) as f64);
    for (c, w) in kept.iter().zip(&player.w) { println!("OBS 81 {tag} kept: weight {w:+.3} `{}`", c.text); }
    println!("OBS 81 {tag} time: whole run {:.1} s; wake {:.1}, teacher {:.1}, propose {:.1}, read {:.1}, judge {:.1}, match {:.1}, puzzles {:.1}, the outside engine as opponent {:.1}", t_all.elapsed().as_secs_f64(), sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7]);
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
