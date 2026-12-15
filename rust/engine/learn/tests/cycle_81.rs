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
use cs_learn::cycle::pattern::{PatternFact, Readings};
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
    Kit { game, st }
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
    assert_eq!(takes.read(&Spot { decision: d as u32, option: Some(corpus.decisions[d].best) }).unwrap(), Reading::Value(1));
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
        println!("OBS 81 {tag} cycle {cycle} propose: the proposer's student misses {} of its {} decisions; {} decisions read ({} options); {} patterns counted; {} of the shortlist written; left out {} judged before, {} with the same marking as one taken; {} proposed; {s_propose:.1} s (fit {:.1}, count {:.1}, write {:.1})", rep.misses, rep.decisions, rep.decisions_read, rep.options_read, rep.patterns_counted, rep.shortlist_found, rep.left_out_judged, rep.left_out_same_marking, proposed.len(), rep.seconds_fit, rep.seconds_count, rep.seconds_write);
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
