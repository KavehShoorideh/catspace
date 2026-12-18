//! PLAN 88 stage L (SYSTEM_SPEC 11, the blocks on the working space; SYSTEM_SPEC 9, THE WHOLE CYCLE; ledger row 145). THE TESTS OF THE LEARNING SIDE OF THE
//! WORKING SPACE AND OF ITS LOOP (`cs_learn::cycle::space`): each stage runs and hands the next what it needs. Nothing here asks how well anything plays.
//! THE FAST TESTS (not ignored), on two short records written here and a teacher's memory made here for their labelled positions and for some of the
//! positions after their moves: the estimate's spread sums to one and survives a write and a read; an ended position gives the rules' class; the mover
//! returns a legal move; `seed`, then `play` on two positions writes two lines that `compare` and `fit` read, and the fitted file is read by `play` again; two
//! runs of `play` write the same bytes, the settled lists among them. PLAN 88 stage S1 (ledger rows 146, 147): the class of a move from the teacher by a
//! memory made here and from the rules at an ended position; the fit reads the list `settled` (an item of ours the calculator answered true counts) where
//! the kind kept reads the list taken against us (it counts nothing), on a log written here, which `compare` also reads, the fitted games apart from the rest.
//! PLAN 88 stage S2 (ledger rows 150, 147): each count kind of the hand list of far goals gives the count a person makes by hand on the start and a position a
//! few moves in; an unknown name in a goals file is an error; a model with far columns survives a write and a read; `of_move` reads the far columns; the far
//! goals go through the stages; the source kept (`NoGoals`) gives the columns of before. The worths of the kinds of unit are read from the game's given data.
//! PLAN 88 stage S2b (ledger rows 147, 150): the count `worth_of_units` gives the hand sum by the given table at the start; the level after a move and the
//! change it makes are read apart from one log, each fitted file read back by its own kind, a file of before as the kind kept; the estimate reads a far column
//! by its model's kind; `play` with the kind used of where the threats are looked for logs items under a move, standing in that column only, calculated 1;
//! with the kind kept, none.
//! PLAN 88 stage S2c (ledger row 147): the kind used of the door `Fitting` (within the position) finds a known effect on rows made here where the kind kept (the
//! class across positions) is thrown off, and gives the level and the change of a far goal the same weights; a model it fits is read back as its kind and its
//! spread is a half with no column; the finishing of the producers adds lines under moves the decision did not reach; `compare`'s reference points (at random,
//! the first move, the human's own move, an estimate handed in) on a record labelled at two plies in a row; two runs of `play` finish the same.
//! PLAN 88, THE REPAIR OF THE UNREAD COLUMN (SYSTEM_SPEC 11): at the position of the printed game where the move `f4h4` was played, the producer after each move read under
//! `f4h4` finds the push and the take on h4 (a line of order 2, read at three own moves a line), and the decision with the kind used of `UNREAD` does not take an
//! unread column for clean.
//! PLAN 88 stage S8 (a stake is proven by a goal that names it): with the default kinds (by levels of worth, the calculated balance first) and an estimate of every
//! weight 0: (i) a mate in one after our move stands under it at the top level and the move is not played; (ii) the other side's fork after our move stands under it
//! at the level it nets (1: a piece for the pawn), and the move is not played; (iii) our own fork at the root stands under its first move at level 5 and is
//! played; (iv) a taking answered by a taking of equal worth is no level, a unit left to be taken is level 3; an estimate of the six goals before is still read.
//! The tests that assert the behaviour of a kind before name it (`THREATS[2]`, "after each move"; `THREATS[4]`, "at the root").
//! PLAN 88 stage S17 (the finder of far goals): the candidates on the game (each count kind that reads no places, alone and with each kind of unit, the balance
//! of worth first; none reads places), read as a goals file, the hand list's goals among them; the selection on a log made here keeps the cause of the target
//! and not the noise, and the fit on a subset with every far goal gives the weights of the stage `fit`.
//! THE HARNESS (ignored), `the_crank`, driven by the environment: `SP_LABELS` the labelled games, `SP_LEDGER` the ledger whose kept facts are read (from a copy
//! in `SP_OUT`), `SP_MEMORY` the teacher's memory (default `line_memory_depth<the cycle's teacher depth>.tsv` beside `SP_LABELS`, as `the_lines` of
//! `tests/cycle_81.rs` is handed it), `SP_GAMES` (5), `SP_FIT_GAMES` (the first so many games are read by `seed` and `fit`; the rest of `SP_GAMES` are HELD
//! OUT; default all of `SP_GAMES`), `SP_STAGES` (a comma list of `seed,play,compare,fit`, all four by default), `SP_OUT` (default the repository's
//! `artifacts/experiments/space_88/`, found from this crate's own folder), `SP_ROUNDS` (1); the kinds by name: `SP_STAKE`, `SP_GOAL` (the assembly's),
//! `SP_READING`, `SP_TARGET`, `SP_LIST` (the fit's); `SP_TEACHER=memory` never asks the outside program; `SP_GOALS` (plan 88 stage S2) a goals file (default
//! the hand list of the game's given data, `goals_hand.json`) or `none` for the source kept; plan 88 stage S2b: `SP_FAR` (the seed's and the fit's reading of a
//! far goal, `level after` or `change made`), `SP_THREATS` (the assembly's: where the other side's threats are looked for); plan 88, the repair of the unread
//! column: `SP_UNREAD` (the assembly's: what a column holds while a producer has not finished reading under its move, a name of `UNREAD`; the assembly's kinds
//! `SP_STAKE`, `SP_GOAL`, `SP_THREATS`, `SP_UNREAD` are read by one helper, `kinds_of_env`, for both harnesses); plan 88 stage S2c: `SP_FITTING` (the
//! seed's and the fit's way of fitting, `score within the position` or `class across positions`), `SP_FACTS` (`all`, the default, or `board`: the kept facts of the
//! board alone, those whose text holds none of `ANSWERS_OF_SEARCH_OR_RULES`). Every stage prints its lines `OBS 88`.
//! THE GAMES (ignored), `the_games` (plan 88 stage S3): whole games of our mover against another, driven by the environment: `SP_ESTIMATE` the estimate's file,
//! `SP_LEDGER`, `SP_OUT` (no default there), `SP_MATCH` (20 games), `SP_PLIES` (200, the most plies of a game), `SP_FACTS` as the crank reads it, `SP_ITEMS` and
//! `SP_LINE_MOVES` (the working space's limits `items` and `line_moves`, read alike by both harnesses), the kinds `SP_STAKE`, `SP_GOAL`, `SP_THREATS`, `SP_UNREAD`
//! as the crank reads them (the match's mover and the printed game alike); `SP_OPPONENT` the other side: `random` (the default, a
//! move at random) or `stockfish:<elo>:<movetime ms>` (the outside program `stockfish`, found on PATH, limited in strength to that Elo and given that many ms a
//! move; MEASUREMENT ONLY: nothing of our decision asks it).
//! THE FINDER (ignored), `the_finder` (plan 88 stage S17): the candidates written, the seed and the play once with them as the source, the selection, the goals
//! found written as `goals_found.json` in `SP_OUT`; driven by the environment as the crank is (see its own head; `SP_FIT_GAMES` must be below `SP_GAMES`).
//! PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"): the finder's stop is a door; `SP_KEEP=gate`
//! hands it to the gate (its ledger `gate_ledger.jsonl` in `SP_OUT`). Fast: on a log made here as `play` now writes it, the gate keeps the cause and refuses the
//! noise for no gain, and a log written before the stage is refused by the measure only; `play` logs the calculated balance of each column, the kind of what
//! comes first and the least worth, and the engine's own order is read from the log.
//! PLAN 88 stage S21 (SYSTEM_SPEC 11, the same block, piece 3 (b) `PairedGames`): THE PAIRED GAMES (ignored), `the_paired_games`: an existing finder log read once,
//! the estimate of each assembly fitted on it, the engine played with and without a subject goal from the same openings and seats against a fixed other side,
//! judged by the gate (see its own head). Fast, with a made-up player behind the door of a match: twins are one counting unit; a subject that wins more is kept
//! under `core` and one that changes nothing is refused by `gain`; both assemblies are played on the same openings; each assembly is played once.
//! The game is named once, in `GAME`, to open it and to find its given data; its records of moves and, in the comments of the counts made by hand, its
//! places are written where a test plays or counts them.
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cs_game::kernel::KernelGame;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_learn::cycle::corpus::{Corpus, Kit, MakeKit};
use cs_learn::cycle::limits::Limits as CycleLimits;
use cs_learn::cycle::pattern::Definition;
use cs_learn::cycle::player::{Mover, Seat};
use cs_learn::cycle::propose::parse_body;
use cs_learn::cycle::space::{Kinds, GOAL_KEEPS, STAKES, reading_of, readings, ColumnReading, MostAndCount, MostSumAndNumber, StakeByChance, compare, fit, of_outcome, play, seed, KeptFacts, Marks, SpaceEstimate, SpaceModel, SpaceMover, WsLimits, GOALS, GOAL_TAKES, GOAL_WON};
use cs_learn::cycle::space::{afters, asks_of_corpus, asks_of_log, fitted_list_of, fitted_lists, move_label, target_of, targets, to_ask, After, EveryMove, FitKinds, Label, ReadAgainst, Target, TeachersLines, CLASS_DRAW, CLASS_LOSS, CLASS_WIN};
use cs_learn::cycle::space::{far_levels, goal_lines, CountKind, GoalSource, HandGoals, NoGoals, COUNT_KINDS};
use cs_learn::cycle::space::{far_reading_of, far_readings, far_values, ChangeMade, FarReading, LevelAfter, GOAL_KEEPS_AFTER, THREATS, FIRSTS};
use cs_learn::cycle::space::{finish, fitting_of, fittings, parts, ClassAcrossPositions, Fitting, Row as FitRow, ScoreWithinPosition, SpaceFacts, SCORE_TO_LOGIT};
use cs_learn::cycle::space::{top_unit_worth, UNREAD};
use cs_learn::cycle::space::{estimate_of, LevelsOfWorth, GOAL_LEVEL, GOAL_LEVEL_AFTER, LEVELS_AFTER_SECOND};
use cs_learn::cycle::space::{candidate_goals, candidate_name, find_goals, found_goals_file, LogRows, FINDER_START};
use cs_learn::cycle::keep::{FarGoal, OwnOrderOnTheLog, TheGateSays, TheHeldOutFalls};
use cs_learn::cycle::limits::PairedLimits;
use cs_learn::cycle::paired::{score_of, FarGoalAtOpenings, MatchAsked, MatchPlayed, Opening, OpeningPlayed, PairedGames, PlaysOpenings, SEATS};
use cs_learn::cycle::teach::{ask_all, ByText, OutsideEngine, Remembered};
use cs_learn::cycle::Spot;
use cs_learn::gate::checks::profile_of;
use cs_learn::gate::ledger::Ledger;
use cs_learn::gate::limits::Limits as GateLimits;
use cs_learn::gate::registry::PROFILES;
use cs_learn::gate::runner::judge;
use cs_learn::gate::{units_of, Candidate, Measure, Profile, Reading, Row, Verdict};
use cs_workspace::{Estimate, How, Standing, Wdl};

type R = Ruled<KernelGame>;

fn rules_root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../rules") }
/// The one place the game is named: to open it, and to find its given data.
const GAME: &str = "chess";
/// A file of the game's given data (`rules/given/<game>/`).
fn given(file: &str) -> PathBuf { rules_root().join("given").join(GAME).join(file) }
/// The game and its board as the cycle's harnesses make them (`tests/cycle_81.rs`, `kit`): the kind of the unit its goal is about read from its description;
/// the worths of the kinds of unit read from the game's given data.
fn kit() -> Kit<R> {
    let game = Ruled::open(KernelGame::new(GAME, 518).unwrap(), GAME, &rules_root(), &format!("learned/{GAME}/graph_vocabulary.json")).unwrap();
    let st = game.board().unwrap();
    let leader = cs_game::goal_target::goal_target(game.description()).ok().map(|t| cs_game::Sym::of(&t.kind));
    // THE STANDARD WORTHS OF THE KINDS OF UNIT (Kaveh 2026-12-16: "use the standard piece values"), READ FROM THE GAME'S GIVEN DATA (plan 88 stage S2): the field
    // `heads.odds_effect.kind_values` of the given worth file (given by Kaveh, November), which names a kind by the game's own word for it, the word the kit's
    // table is keyed by (`Placed::kind_names`); a name the game does not have is an error. The leader has none there. (The first build of plan 88 read a fitted
    // table from layer 3's fixture here; stage S1 held its own copy of the standard worths here.)
    use cs_game::placed::Placed;
    let text = std::fs::read_to_string(given("worth.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let names = game.kind_names();
    let table: std::collections::HashMap<String, i64> = v["heads"]["odds_effect"]["kind_values"].as_object().expect("the given worths have `heads.odds_effect.kind_values`").iter().map(|(n, w)| {
        assert!(names.contains(n), "the given worths name a kind `{n}` the game does not have");
        (n.clone(), w.as_i64().expect("a given worth is a whole number"))
    }).collect();
    Kit { game, st, leader, worth: Some(Arc::new(table)) }
}
/// The far goals set by hand, from the game's given data (plan 88 stage S2).
fn hand_goals(k: &Kit<R>) -> HandGoals { HandGoals::read(&given("goals_hand.json"), &k.game).unwrap() }
fn make() -> MakeKit<R> { Arc::new(kit) }
fn env_u(k: &str, d: u64) -> u64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// The definitions of the base set (`tests/fixtures/base_facts_81.txt`, its `def` lines), as `tests/cycle_81.rs` reads them.
fn base_definitions() -> Vec<Definition> {
    let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/base_facts_81.txt")).unwrap();
    let mut defs = vec![];
    for l in text.lines() {
        let Some(d) = l.strip_prefix("def ") else { continue };
        let (h, b) = d.split_once(" :- ").expect("a definition is `head :- body`");
        let (count, b) = match b.strip_prefix("atleast ") {
            Some(rest) => { let (c, body) = rest.split_once(" : ").expect("`atleast N ?v : body`"); let (n, v) = c.split_once(" ?").expect("`atleast N ?v`"); (Some((n.parse().unwrap(), cs_game::Sym::of(v))), body) }
            None => (None, b),
        };
        defs.push(Definition::counted(parse_body(h).unwrap().remove(0), parse_body(b).unwrap(), count));
    }
    defs
}

/// The kept facts of a ledger (its verdicts `kept`, in order), each also a definition `kept_<n>()` after the base set, as the cycle's harnesses make them.
fn kept_of(ledger: &Path, l: &CycleLimits) -> KeptFacts {
    let ledger = Ledger::open(ledger).unwrap();
    let mut defs = base_definitions();
    let mut bodies = vec![];
    for row in ledger.rows() {
        if let Row::Verdict { name, verdict: Verdict::Kept, .. } = row {
            let body = parse_body(name).unwrap();
            defs.push(Definition::new(parse_body(&format!("kept_{}()", bodies.len() + 1)).unwrap().remove(0), body.clone()));
            bodies.push(body);
        }
    }
    KeptFacts::new(bodies, defs, l.match_fuse)
}

// ---------------------------------------------------------------------------------------------------------------------------------------- the fast tests

/// Two records, each labelled at two plies (the labelled move is the one played next).
const TWO: &str = "a\te2e4 e7e5 g1f3 b8c6 f1c4 g8f6 f3g5 d7d5 e4d5\t4:f1c4;6:f3g5\nb\td2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5\t4:b1c3;6:c4d5\n";
/// The teacher's lines made here for the four labelled positions, in their order: a win, a draw and a loss at each by the default thresholds.
const LINES: [&str; 4] = ["f1c4 40 0.8;f1b5 30 0.5;d2d4 10 0.2", "f3g5 60 0.9;d2d3 20 0.5;b1c3 -50 0.1", "b1c3 30 0.8;g1f3 25 0.5;e2e3 -20 0.2", "c4d5 40 0.9;g1f3 10 0.5;a2a3 -60 0.1"];

/// A folder for the files of one test, under the folder cargo gives the integration tests.
fn scratch(name: &str) -> PathBuf { let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("space_88").join(name); std::fs::create_dir_all(&d).unwrap(); d }

fn small() -> (Kit<R>, Corpus<R>, Remembered) {
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, TWO);
    assert_eq!((n.games, n.decisions, n.moves_not_found, n.label_not_legal), (2, 4, 0, 0), "{n:?}");
    let memory: String = corpus.decisions.iter().zip(LINES).map(|(d, l)| format!("{}\t{l}\n", k.game.state_text(&d.state))).collect();
    (k, corpus, Remembered::of_text(&memory))
}
/// The memory of `small` and, for the first three legal moves of each of its positions (in the game's order), the position after the move with one line whose
/// expected score for the side to move there is 0.2, 0.5, 0.8: for the mover 0.8, 0.5, 0.2, a win, a draw and a loss by the default thresholds. The other moves'
/// positions are not held. Also the count of moves not held in the first `games` games.
fn small_with_afters(k: &Kit<R>, corpus: &Corpus<R>, games: usize) -> (Remembered, usize) {
    let mut memory: String = corpus.decisions.iter().zip(LINES).map(|(d, l)| format!("{}\t{l}\n", k.game.state_text(&d.state))).collect();
    let mut not_held = 0;
    for (i, d) in corpus.decisions.iter().enumerate() {
        let a = afters(&k.game, &d.state);
        assert!(a.iter().all(|x| x.over.is_none()) && a.len() > 3);
        for (x, e) in a.iter().zip([0.2, 0.5, 0.8]) { memory.push_str(&format!("{}\tz0z0 0 {e}\n", x.text)); }
        if corpus.games[..games].iter().any(|g| (g.from..g.to).contains(&i)) { not_held += a.len() - 3; }
    }
    (Remembered::of_text(&memory), not_held)
}
/// Two kept facts that ask no search: the move takes a unit; after it the other side has one legal move.
fn small_kept() -> KeptFacts {
    let bodies = ["played(?me ?k0 ?f ?t) & took(?them ?k1 ?t)", "played(?me ?k0 ?f ?t) & one_reply(?them) & differ(?me ?them)"].map(|b| parse_body(b).unwrap()).to_vec();
    KeptFacts::new(bodies, vec![], CycleLimits::default().match_fuse)
}
/// Small limits, so that a decision is quick: a smaller share of positions and smaller slices.
fn quick() -> (CycleLimits, WsLimits) { (CycleLimits { space_left: 60_000, ..CycleLimits::default() }, WsLimits { producer_step: 400, ask_step: 100, ..WsLimits::default() }) }
fn goals() -> Vec<String> { GOALS.iter().map(|g| g.to_string()).collect() }
fn sums_to_one(w: &Wdl) -> bool { (w.win + w.draw + w.loss - 1.0).abs() < 1e-12 && w.win >= 0.0 && w.draw >= 0.0 && w.loss >= 0.0 }
fn send_sync<T: Send + Sync>(_: &T) {}

/// The door of how a column is read: under the kind used the answer to one question moves the number by that item's stake; under the kind kept it moves nothing
/// while another item stands (the reason it is not used); a model's file names its kind and is read back by it.
#[test]
fn one_answer_moves_the_reading_by_the_stake_and_the_file_names_its_kind() {
    use cs_workspace::{How, Standing};
    let item = |stake: f64, chance: f64| Standing { goal: "g".into(), ours: false, stake: Some(stake), chance, how: How::NotAsked, soon: 1 };
    let (a, b, b0) = (item(-0.3, 1.0), item(-0.1, 1.0), item(-0.1, 0.0));
    let by = |r: &dyn ColumnReading, v: &[&Standing]| r.read(&[], v);
    let (open, answered) = (by(&StakeByChance, &[&a, &b]), by(&StakeByChance, &[&a, &b0]));
    assert!((open[1] - -0.4).abs() < 1e-12 && (answered[1] - -0.3).abs() < 1e-12, "the item answered false takes its own stake out");
    assert_eq!(by(&MostAndCount, &[&a, &b]), by(&MostAndCount, &[&a, &b0]), "the kind kept and not used: one answer moves nothing while another item stands");
    // the kind used (plan 88 stage S4): the most, the sum, the number for theirs; one answer takes the item's stake from the sum and 1 from the number
    let (open, answered) = (by(&MostSumAndNumber, &[&a, &b]), by(&MostSumAndNumber, &[&a, &b0]));
    assert!((open[3] - -0.3).abs() < 1e-12 && (open[4] - -0.4).abs() < 1e-12 && (open[5] - 2.0).abs() < 1e-12, "the most, the sum and the number of two standing items");
    assert!((answered[3] - -0.3).abs() < 1e-12 && (answered[4] - -0.3).abs() < 1e-12 && (answered[5] - 1.0).abs() < 1e-12, "the item answered false leaves the sum and the number");
    assert_eq!(&open[..3], &[0.0, 0.0, 0.0], "no item of ours, nothing for ours");
    for r in readings() {
        let m = SpaceModel::nothing_read(vec!["f".into()], vec!["g".into()], r);
        let back = SpaceModel::of_text(&m.text()).unwrap();
        assert_eq!(back, m); assert_eq!(back.reading, r.name()); assert_eq!(m.width(), 2 + r.columns().len());
        assert!(reading_of(r.name()).is_some());
    }
}

#[test]
fn the_estimate_spread_sums_to_one_and_survives_a_write_and_a_read() {
    // the kind kept and not used, whose numbers this test words; the kind used is tested above
    let mut m = SpaceModel::nothing_read(vec!["played(?me ?k0 ?f ?t)".into(), "took(?a ?b ?c)".into()], goals(), &MostAndCount);
    assert_eq!(m.width(), 1 + 2 + 4 * GOALS.len());
    for (j, w) in m.w.iter_mut().enumerate() { *w = [0.1 * j as f64 - 0.7, (j as f64).sqrt() / 3.0, -1.0 / (1.0 + j as f64)]; }
    let standing = [
        Standing { goal: GOAL_TAKES.into(), ours: false, stake: None, chance: 1.0, how: How::NotAsked, soon: 1 },
        Standing { goal: GOAL_TAKES.into(), ours: false, stake: None, chance: 0.0, how: How::Calculated, soon: 1 },
        Standing { goal: GOAL_WON.into(), ours: true, stake: Some(0.4), chance: 1.0, how: How::Calculated, soon: 1 },
        Standing { goal: "a goal of no column".into(), ours: true, stake: None, chance: 1.0, how: How::Calculated, soon: 1 },
    ];
    let mut x = vec![(1, 1.0)];
    x.extend(m.standing_x(&standing));
    // theirs of the first goal: the greatest chance 1 and the count 2; ours of the second: 1 and 1; the goal of no column is not read
    // the columns of `GOAL_TAKES`, the second goal of `GOALS`: after always, the two facts and the four columns of the first goal
    let base = 3 + 4 * GOALS.iter().position(|g| *g == GOAL_TAKES).unwrap();
    assert_eq!(m.standing_x(&standing), vec![(base + 2, 1.0), (base + 3, 2.0), (base + 4, 1.0), (base + 5, 1.0)]);
    for xs in [vec![], x.clone()] { assert!(sums_to_one(&m.spread(&xs)), "{:?}", m.spread(&xs)); }
    let path = scratch("write_read").join("estimate.txt");
    m.write(&path).unwrap();
    let back = SpaceModel::read(&path).unwrap();
    assert_eq!(back, m, "the weights read back equal the weights written");
    assert_eq!(back.spread(&x), m.spread(&x));
    let lines = m.lines();
    assert_eq!(lines.len(), m.width());
    assert!(lines[0].starts_with("always, ") && lines[1].starts_with("fact `played(?me ?k0 ?f ?t)`, "), "{lines:?}");
    assert!(SpaceModel::of_text("a line of one field").is_err());
    assert!(SpaceModel::of_text(&m.text().replace("count ours", "count theirs")).is_err(), "columns out of their order are refused");
}

#[test]
fn of_state_at_an_ended_position_gives_the_rules_class_and_a_spread_elsewhere() {
    let k = kit();
    let g = &k.game;
    let mut s = g.initial();
    let mut before = vec![];
    for name in "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7".split(' ') { before.push(s.clone()); s = g.apply(&s, &g.find_move(&s, name).unwrap()); }
    let o = g.outcome(&s).expect("the record ends by the rules");
    let kept = small_kept();
    let marks = Marks::new(&k, &kept);
    let est = SpaceEstimate::new(Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), &marks, &NoGoals).unwrap();
    send_sync(&est);
    let (win, loss) = (Wdl { win: 1.0, draw: 0.0, loss: 0.0 }, Wdl { win: 0.0, draw: 0.0, loss: 1.0 });
    assert_eq!((est.of_state(g, &s, 0), est.of_state(g, &s, 1)), (win, loss));
    assert_eq!(of_outcome(&o, 0), win);
    assert_eq!(of_outcome(&[5, 5], 1), Wdl { win: 0.0, draw: 1.0, loss: 0.0 });
    // before the end: a spread, from the best move of the side to move, said for either side
    let p = before.last().unwrap();
    for side in [0, 1] { assert!(sums_to_one(&est.of_state(g, p, side))); }
    // a model with a fact column that is not kept is refused
    assert!(SpaceEstimate::new(Arc::new(SpaceModel::nothing(vec!["not kept".into()], vec![])), &marks, &NoGoals).is_err());
}

#[test]
fn the_mover_returns_a_legal_move() {
    let (k, corpus, _) = small();
    let (l, ws) = quick();
    let kept = Arc::new(small_kept());
    let mover = SpaceMover::new(Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), kept.clone(), Arc::new(NoGoals), &make(), ws, &l).unwrap();
    let seat = Mover::<R>::seat(&mover, &k);
    for d in &corpus.decisions {
        let moves = k.game.moves(&d.state);
        let i = seat.choose(&d.state, &moves, 0);
        assert!(i < moves.len() && k.game.moves(&d.state).contains(&moves[i]));
    }
    assert!(SpaceMover::new(Arc::new(SpaceModel::nothing(vec!["not kept".into()], vec![])), kept, Arc::new(NoGoals), &make(), ws, &l).is_err());
}

#[test]
fn the_four_stages_hand_each_other_what_they_need() {
    let (k, corpus, teacher) = small();
    let (l, ws) = quick();
    let kept = small_kept();
    let dir = scratch("stages");
    let (e0, log, e1) = (dir.join("estimate_0.txt"), dir.join("log_1.jsonl"), dir.join("estimate_1.txt"));
    // the kind of target kept: the moves the teacher scored at the first game's two positions, no columns of what stands; the source of far goals kept
    // (`NoGoals`, plan 88 stage S2) gives the columns of before: no far column in the seed, the log or the fit
    let lines_kinds = FitKinds { target: &TeachersLines, ..FitKinds::default() };
    let (m0, c0) = seed(&corpus, &make(), &kept, &NoGoals, &teacher, &lines_kinds, 1, &e0, &l, 2, "test").unwrap();
    assert_eq!((c0.positions, c0.not_held, c0.rows, c0.by_class, c0.columns, c0.moves_not_held), (2, 0, 6, [2, 2, 2], 1 + kept.texts.len(), 0));
    assert!(m0.goals.is_empty() && m0.far.is_empty() && SpaceModel::read(&e0).unwrap() == m0);
    assert_eq!(m0.fitting, ScoreWithinPosition.name(), "the seed is fitted by the kind used of the door `Fitting`");
    // on both games the fact "takes a unit" marks one scored move, of the class win (the second game's last position): the fit moves its weight toward win, by
    // the kind kept of the fitting (Newton's method, several steps) and by the kind used (one solve)
    let across = FitKinds { fitting: &ClassAcrossPositions, ..lines_kinds };
    let (m2, c2) = seed(&corpus, &make(), &kept, &NoGoals, &teacher, &across, 2, &dir.join("estimate_both.txt"), &l, 2, "test").unwrap();
    assert_eq!((c2.rows, c2.by_class, c2.used), (12, [4, 4, 4], 12));
    assert!(c2.steps > 1 && c2.loss < (3f64).ln(), "{c2:?}");
    assert!(m2.w[1][0] > m2.w[1][2], "{:?}", m2.lines());
    let (m2w, c2w) = seed(&corpus, &make(), &kept, &NoGoals, &teacher, &lines_kinds, 2, &dir.join("estimate_both_within.txt"), &l, 2, "test").unwrap();
    assert_eq!((c2w.rows, c2w.used, c2w.steps), (12, 12, 1));
    assert!(m2w.w[1][0] > 0.0 && m2w.w[1][0] > m2w.w[1][2] && m2w.w[0] == [0.0; 3], "{:?}", m2w.lines());
    // the kind of target used: every legal move by the position after it; the memory holds three of them a position, the others are counted
    let (by_moves, not_held) = small_with_afters(&k, &corpus, 1);
    let asked = asks_of_corpus(&corpus, &make(), 1, 2);
    let first: usize = corpus.decisions[..2].iter().map(|d| 1 + afters(&k.game, &d.state).len()).sum();
    assert_eq!(asked.len(), first, "each position and the position after each of its moves, once each");
    let (_, cm) = seed(&corpus, &make(), &kept, &NoGoals, &by_moves, &FitKinds::default(), 1, &dir.join("estimate_moves.txt"), &l, 2, "test").unwrap();
    assert_eq!((cm.positions, cm.not_held, cm.rows, cm.by_class, cm.moves_not_held, cm.not_scored), (2, 0, 6, [2, 2, 2], not_held, 0));
    // play on two positions: two lines
    let pc = play(&corpus, &make(), &kept, &NoGoals, &Arc::new(m0.clone()), 1, &log, &l, &ws, &Kinds::default(), 2, "test").unwrap();
    assert_eq!((pc.games, pc.decisions), (1, 2));
    assert_eq!(pc.settle.asked, pc.settle.settled() + pc.settle.unknown);
    let text = std::fs::read_to_string(&log).unwrap();
    assert_eq!(text.lines().count(), 2);
    for line in text.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let moves = v["moves"].as_array().unwrap();
        assert!(moves.iter().any(|m| *m == v["chosen"]), "the move chosen is a legal move");
        assert_eq!(v["columns"].as_array().unwrap().len(), moves.len());
        assert_eq!(v["facts"].as_array().unwrap().len(), kept.texts.len());
        assert!(v["far"].as_array().unwrap().is_empty() && v["far_before"].as_array().unwrap().is_empty() && v["columns"].as_array().unwrap().iter().all(|c| c["far_after"].as_array().unwrap().is_empty()));
    }
    assert_eq!(asks_of_log(&log).unwrap().len(), first, "the log asks what the corpus asked");
    // compare reads the log beside the labels and the teacher; the game read is the one fitted, none is held out
    let [cc, held] = compare(&corpus, &k, &log, &by_moves, &m0, &[], 1, &l, "test").unwrap();
    assert_eq!((cc.decisions, cc.labelled, cc.not_held, cc.best_wins), (2, 2, 0, 2));
    assert!(cc.accepted <= 2 && cc.opportunity_missed <= 2 && cc.threat_missed <= cc.loses_by_line + cc.loses_by_bound);
    assert_eq!((cc.measured, cc.labels_missing, cc.stops.iter().sum::<usize>()), (0, 2, 2), "the memory holds three moves' positions a position");
    assert_eq!(held.decisions, 0);
    // fit reads the log: a row for each move labelled, the columns of what stands now in
    let (m1, c1) = fit(&log, &by_moves, &FitKinds::default(), 1, &e1, &l, "test").unwrap();
    assert_eq!((c1.positions, c1.not_held, c1.rows, c1.by_class, c1.moves_not_held, c1.held_out), (2, 0, 6, [2, 2, 2], not_held, 0));
    assert_eq!(m1.goals, goals());
    assert!(m1.far.is_empty() && c1.columns == 1 + kept.texts.len() + readings()[0].columns().len() * GOALS.len(), "the columns of before: always, the facts, the columns of each goal of what stands by the reading used");
    assert!(c1.steps >= 1 && c1.loss.is_finite());
    assert_eq!(SpaceModel::read(&e1).unwrap(), m1);
    // the kinds kept: the teacher's lines at the position, the list taken against us
    let kept_kinds = FitKinds { target: &TeachersLines, list: &ReadAgainst, ..FitKinds::default() };
    let (_, ck) = fit(&log, &teacher, &kept_kinds, 1, &dir.join("estimate_kept.txt"), &l, "test").unwrap();
    assert_eq!((ck.positions, ck.not_held, ck.rows, ck.by_class), (2, 0, 6, [2, 2, 2]));
    // and play reads the fitted file again: the crank turns
    let pc2 = play(&corpus, &make(), &kept, &NoGoals, &Arc::new(SpaceModel::read(&e1).unwrap()), 1, &dir.join("log_2.jsonl"), &l, &ws, &Kinds::default(), 2, "test").unwrap();
    assert_eq!(pc2.decisions, 2);
    // a log of positions the teacher does not hold: skipped and counted; a game held out is not read
    let (_, c3) = fit(&log, &Remembered::of_text(""), &FitKinds::default(), 1, &dir.join("estimate_none.txt"), &l, "test").unwrap();
    assert_eq!((c3.not_held, c3.rows), (2, 0));
    let (_, c4) = fit(&log, &by_moves, &FitKinds::default(), 0, &dir.join("estimate_held.txt"), &l, "test").unwrap();
    assert_eq!((c4.positions, c4.held_out, c4.rows), (0, 2, 0));
}

/// PLAN 88 stage S1 (ledger row 146): the class and the expected score of a move for its mover, from the teacher at the position after it (1 less the
/// expected score of the teacher's first line there) by a memory made here, and from the rules where the game is over after the move.
#[test]
fn the_class_of_a_move_from_the_teacher_and_from_the_rules() {
    let l = CycleLimits::default();
    let teacher = Remembered::of_text("after one\ta1 10 0.2;b1 5 0.1\nafter two\ta1 0 0.5\nafter three\ta1 -40 0.9\n");
    let at = |text: &str| After { name: "m".into(), text: text.into(), over: None };
    for (text, class, e) in [("after one", CLASS_WIN, 0.8), ("after two", CLASS_DRAW, 0.5), ("after three", CLASS_LOSS, 0.1)] {
        let (k, got) = move_label(&at(text), &teacher, &l).unwrap();
        assert!(k == class && (got - e).abs() < 1e-12, "{text}: {k} {got}");
    }
    assert_eq!(move_label(&at("not held"), &teacher, &l), None);
    // the kinds of target on the same: every move, or only the moves among the teacher's lines at the position
    let moves = [After { name: "x".into(), ..at("after one") }, After { name: "y".into(), ..at("not held") }];
    // a class carries the move's expected score for its mover (plan 88 stage S2c)
    assert_eq!(EveryMove.labels("here", &moves, &teacher, &l), vec![Label::Class(CLASS_WIN, 1.0 - 0.2), Label::NotHeld]);
    let lines = Remembered::of_text("here\tx 10 0.9\n");
    assert_eq!(TeachersLines.labels("here", &moves, &lines, &l), vec![Label::Class(CLASS_WIN, 0.9), Label::NotScored]);
    assert_eq!(TeachersLines.labels("elsewhere", &moves, &lines, &l), vec![Label::NotHeld, Label::NotHeld]);
    for t in targets() { assert!(target_of(t.name()).is_some()); }
    for f in fitted_lists() { assert!(fitted_list_of(f.name()).is_some()); }
    // from the rules: the move after which the game is over, won by its mover; no teacher is asked, and it is not among what is asked
    let k = kit();
    let g = &k.game;
    let mut s = g.initial();
    for name in "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6".split(' ') { s = g.apply(&s, &g.find_move(&s, name).unwrap()); }
    let a = afters(g, &s);
    let ends: Vec<&After> = a.iter().filter(|x| x.over.is_some()).collect();
    assert_eq!(ends.len(), 1);
    assert_eq!((ends[0].name.as_str(), ends[0].over), ("h5f7", Some(CLASS_WIN)));
    assert_eq!(move_label(ends[0], &Remembered::of_text(""), &l), Some((CLASS_WIN, 1.0)));
    let asked = to_ask(&g.state_text(&s), &a);
    assert_eq!(asked.len(), a.len(), "the position itself and every move's position after it but the one where the game is over");
    assert!(!asked.contains(&ends[0].text));
}

/// A log written here: one decision of game 0 and the same of game 1, two columns; under the first move an item of ours of the goal `GOAL_KEEPS`, stake 3,
/// unanswered in the decision (chance 0 taken against us) and answered true by the settling.
fn hand_log() -> String {
    let st = |chance: f64, how: &str| serde_json::json!([{ "item": 0, "goal": GOAL_KEEPS, "ours": true, "chance": chance, "how": how }]);
    (0..2).map(|game| serde_json::json!({
        "game": game, "ply": 0, "position": "the position", "moves": ["a", "b"], "chosen": "b", "stop": "separated", "spent": 0, "facts": [],
        "items": [{ "id": 0, "side": "ours", "goal": GOAL_KEEPS, "from": "made here", "line": ["a"], "stake": 3.0 }],
        "columns": [
            { "move": "a", "after": "after a", "over": null, "range": [0.5, 0.5], "spread": [0.3, 0.4, 0.3], "against": st(0.0, "not asked"), "for": st(1.0, "not asked"), "settled": st(1.0, "calculated"), "holds": [] },
            { "move": "b", "after": "after b", "over": null, "range": [0.5, 0.5], "spread": [0.3, 0.4, 0.3], "against": [], "for": [], "settled": [], "holds": [] },
        ],
    }).to_string() + "\n").collect()
}

/// PLAN 88 stage S1 (ledger row 147): the kind of list used reads `settled`, so the column of an item of ours the calculator answered 1 is not 0 and its weight
/// is fitted; the kind kept reads the list taken against us, where that column is 0 in every row and its weight stays 0. `compare` reads the same log: the
/// expected score given up, and the game fitted apart from the game held out.
#[test]
fn the_fit_reads_settled_and_the_kind_kept_reads_against() {
    let (k, l) = (kit(), CycleLimits::default());
    let dir = scratch("settled");
    let log = dir.join("log.jsonl");
    std::fs::write(&log, hand_log()).unwrap();
    // the mover's expected score: 0.9 after a (a win), 0.1 after b (a loss)
    let teacher = Remembered::of_text("after a\tz0z0 0 0.1\nafter b\tz0z0 0 0.9\n");
    let (used, c_used) = fit(&log, &teacher, &FitKinds::default(), 1, &dir.join("used.txt"), &l, "test").unwrap();
    let (kept, c_kept) = fit(&log, &teacher, &FitKinds { list: &ReadAgainst, ..FitKinds::default() }, 1, &dir.join("kept.txt"), &l, "test").unwrap();
    assert_eq!((c_used.rows, c_used.by_class, c_used.held_out), (2, [1, 0, 1], 1));
    assert_eq!((c_kept.rows, c_kept.by_class), (2, [1, 0, 1]));
    let col = used.columns().iter().position(|(kind, name)| *kind == readings()[0].columns()[0] && name == GOAL_KEEPS).unwrap();
    assert!(used.w[col][CLASS_WIN] > 0.0 && used.w[col][CLASS_WIN] > used.w[col][CLASS_LOSS], "{:?}", used.lines());
    assert_eq!(kept.w[col], [0.0; 3], "{:?}", kept.lines());
    // compare: the controller's move b gives up 0.8 and is in the class loss; the facts alone (every weight 0) tie, so the earlier move a, which gives up nothing
    let corpus = Corpus::read(&k.game, "").0;
    let nothing = SpaceModel::nothing(vec![], vec![]);
    let [fitted, held] = compare(&corpus, &k, &log, &teacher, &nothing, &[("nothing", &nothing)], 1, &l, "test").unwrap();
    for c in [fitted, held] {
        assert_eq!((c.decisions, c.measured, c.chosen_loss, c.facts_loss, c.same_move, c.stops[1]), (1, 1, 1, 0, 0, 1));
        assert!((c.given_up_chosen - 0.8).abs() < 1e-12 && c.given_up_facts.abs() < 1e-12, "{c:?}");
        // plan 88 stage S2c, the reference points: at random the mean of 0 and 0.8; the first move a gives up nothing, as does the estimate handed in (a tie to a);
        // the corpus is empty, so the human's move is not held
        assert!((c.given_up_random - 0.4).abs() < 1e-12 && c.given_up_first.abs() < 1e-12 && c.given_up_others == vec![0.0], "{c:?}");
        assert_eq!((c.human_measured, c.human_missing), (0, 1));
    }
    assert!(compare(&corpus, &k, &log, &teacher, &used, &[], 1, &l, "test").is_err(), "an estimate with columns of what stands is not the facts alone");
    assert!(compare(&corpus, &k, &log, &teacher, &nothing, &[("used", &used)], 1, &l, "test").is_err(), "nor is one handed in");
}

#[test]
fn two_runs_of_play_write_the_same_bytes() {
    let (k, corpus, _) = small();
    let (l, ws) = quick();
    let kept = small_kept();
    let dir = scratch("same_bytes");
    // PLAN 88 stage S2: the far goals set by hand, read by the estimate's far columns with weights not 0
    let hand = hand_goals(&k);
    let names = GoalSource::<R>::goals(&hand);
    let mut m = SpaceModel::nothing_with(kept.texts.clone(), names.clone(), goals(), readings()[0]);
    for (i, _) in names.iter().enumerate() { let c = m.far_column(i); m.w[c] = [0.01 * (i as f64 + 1.0), 0.0, -0.01]; }
    let model = Arc::new(m);
    let (a, b) = (dir.join("a.jsonl"), dir.join("b.jsonl"));
    // the kind kept of where the threats are looked for (lines of two moves under each move), so that the finishing has items to add (plan 88 stage S7)
    let deep = Kinds { threats: THREATS[2].into(), ..Kinds::default() };
    let pa = play(&corpus, &make(), &kept, &hand, &model, 2, &a, &l, &ws, &deep, 2, "test a").unwrap();
    let pb = play(&corpus, &make(), &kept, &hand, &model, 2, &b, &l, &ws, &deep, 3, "test b").unwrap();
    let (x, y) = (std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_eq!(String::from_utf8_lossy(&x).lines().count(), 4);
    assert!(x == y, "two runs of play on the same input wrote different bytes");
    assert_eq!(pa.settle, pb.settle);
    // plan 88 stage S2c: the finishing is the same in both runs, and on these four positions it adds items the decisions did not reach
    assert_eq!(pa.finish, pb.finish);
    assert!(pa.finish.added > 0 && pa.finish.positions > 0, "{:?}", pa.finish);
    // PLAN 88 stage S1: every column carries the position after its move, whether the game is over there, and the list `settled`; a cell the settling answered
    // gives 0 or 1, one it did not keeps its value taken against us. Stage S2c: the items logged are the FINISHED table's, an item the finishing added marked
    // `finished`; the lists taken against us and for us are the decision's own (no finished item in them), the list `settled` holds every item of the list taken
    // against us and the finished items that take part in the column. Stage S2: the far goals' names once a decision; stage S2b: their values at the position
    // once a decision and after the move for every column. Stage S2b, the kind used of where the threats are looked for: an item found under a move is theirs,
    // stands in that move's column only, calculated 1 there in every list it is in
    let (mut answered, mut under, mut under_finished, mut finished) = (0, 0, 0, 0);
    for line in String::from_utf8_lossy(&x).lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["far"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect::<Vec<_>>(), names);
        assert_eq!(v["far_before"].as_array().unwrap().len(), names.len());
        let items = v["items"].as_array().unwrap();
        let is_finished = |id: &serde_json::Value| items.iter().find(|it| it["id"] == *id).unwrap()["finished"].as_bool().unwrap();
        finished += items.iter().filter(|it| it["finished"] == true).count();
        for it in items.iter().filter(|it| !it["under"].is_null()) {
            if it["finished"] == true { under_finished += 1; } else { under += 1; }
            assert_eq!((it["side"].as_str(), it["goal"].as_str()), (Some("theirs"), Some(GOAL_KEEPS_AFTER)), "{it}");
            for c in v["columns"].as_array().unwrap() {
                let here = c["move"] == it["under"];
                for key in ["against", "for", "settled"] {
                    let entry: Vec<&serde_json::Value> = c[key].as_array().unwrap().iter().filter(|e| e["item"] == it["id"]).collect();
                    let want = if key != "settled" && it["finished"] == true { 0 } else { usize::from(here) };
                    assert_eq!(entry.len(), want, "{it} {key} {c}");
                    if want == 1 { assert!(entry[0]["chance"] == 1.0 && entry[0]["how"] == "calculated", "{}", entry[0]); }
                }
            }
        }
        for c in v["columns"].as_array().unwrap() {
            assert_eq!(c["far_after"].as_array().unwrap().len(), names.len(), "{c}");
            assert!(c["after"].is_string() && c.get("over").is_some(), "{c}");
            let (against, settled) = (c["against"].as_array().unwrap(), c["settled"].as_array().unwrap());
            for key in ["against", "for"] { assert!(c[key].as_array().unwrap().iter().all(|e| !is_finished(&e["item"])), "{key} {c}"); }
            for x in against {
                let s = settled.iter().find(|s| s["item"] == x["item"]).unwrap_or_else(|| panic!("{x} is not in the list settled: {c}"));
                if s["how"] != "calculated" { assert_eq!(x["chance"], s["chance"]); }
            }
            for s in settled {
                assert!(against.iter().any(|x| x["item"] == s["item"]) || is_finished(&s["item"]), "{s} {c}");
                if s["how"] == "calculated" { answered += 1; assert!(s["chance"] == 0.0 || s["chance"] == 1.0, "{s}"); }
            }
        }
    }
    assert!(answered >= pa.settle.settled() && pa.settle.asked == pa.settle.settled() + pa.settle.unknown, "{answered} {:?}", pa.settle);
    assert!(under > 0 && under == pa.under, "the four positions have moves of ours that leave a unit to be taken and kept: {under} {}", pa.under);
    assert_eq!((finished, under_finished), (pa.finish.added, pa.finish.under), "the items marked finished are those the finishing added");
    // the kind kept of where the threats are looked for: at the root only, no item found under a move
    let root_only = Kinds { threats: THREATS[4].into(), ..Kinds::default() };
    let pk = play(&corpus, &make(), &kept, &hand, &model, 2, &dir.join("root_only.jsonl"), &l, &ws, &root_only, 2, "test root").unwrap();
    assert_eq!(pk.under, 0);
    assert!(!std::fs::read_to_string(dir.join("root_only.jsonl")).unwrap().lines().any(|line| serde_json::from_str::<serde_json::Value>(line).unwrap()["items"].as_array().unwrap().iter().any(|it| !it["under"].is_null())));
}

// ---------------------------------------------------------------------------------------------------------------------------------------- the far goals (plan 88 stage S2)

/// The state after the moves of a record, by their names.
fn after_record(k: &Kit<R>, record: &str) -> <R as Game>::State {
    let g = &k.game;
    record.split(' ').fold(g.initial(), |s, name| { let m = g.find_move(&s, name).unwrap(); g.apply(&s, &m) })
}

/// PLAN 88 stage S2 (ledger row 150): each count kind of the hand list gives, on the start position and on a position a few moves in, the number a person counts
/// by hand from the rules. The goals are read in the order of the hand list held with the game's given data; each goal is named here only by its count kind.
#[test]
fn each_count_kind_gives_the_count_a_person_makes() {
    let k = kit();
    let hand = hand_goals(&k);
    let names = GoalSource::<R>::goals(&hand);
    assert_eq!(names.len(), 9, "{names:?}");
    // the count kind of each goal of the hand list, in its order (read from the file itself, so that a change of the file is seen here)
    let text = std::fs::read_to_string(given("goals_hand.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let kinds: Vec<CountKind> = v["goals"].as_array().unwrap().iter().map(|x| CountKind::of_name(x["count"].as_str().unwrap()).unwrap()).collect();
    use CountKind::*;
    assert_eq!(kinds, vec![WorthOfUnits, UnitsOffTheirStart, BearsOn, MayMove, BearsNearTheOtherLeader, MayMove, FewerUnitsWhenAhead, UnitsOffTheirStart, UnitsOffTheirStart]);
    // the seven goals this test was written for, checked by hand below; the two of plan 88 stage S14 (the leader and the rooks off their start) after them
    let all = |s: &<R as Game>::State, side: usize| GoalSource::<R>::counts(&hand, &k, s, side);
    let count = |s: &<R as Game>::State, side: usize| all(s, side)[..7].to_vec();
    {
        let g = &k.game;
        let start = g.initial();
        assert_eq!(all(&start, 0)[7..], [0.0, 0.0]);
        // the first side's leader steps (e2e4 e7e5 e1e2): it is off its start, its rooks are not; then with a rook (e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1): both
        let stepped = after_record(&k, "e2e4 e7e5 e1e2");
        assert_eq!((all(&stepped, 0)[7..].to_vec(), all(&stepped, 1)[7..].to_vec()), (vec![1.0, 0.0], vec![0.0, 0.0]));
        let with_rook = after_record(&k, "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1");
        assert_eq!(all(&with_rook, 0)[7..], [1.0, 1.0]);
    }
    // THE START. For each side: THE WORTH OF ITS UNITS (plan 88 stage S2b, `worth_of_units`) by the given table (the game's worth file, as the kit holds it:
    // five kinds of unit of worth 1, 3, 3, 5 and 9; the leader has none there). The start has, for each side, 8 units of the kind of worth 1 (the front row),
    // 2 of each kind of worth 3, 2 of the kind of worth 5, 1 of the kind of worth 9, and its leader: BY HAND 8 x 1 + 2 x 3 + 2 x 3 + 2 x 5 + 1 x 9 = 39 (both
    // the table and the units of each worth are checked below); no unit of the two listed kinds off its start; no unit bears on the four listed places (every
    // unit bears on its own two front rows at most); 20 places reached (the 8 units of the front row two each, the 2 units that jump two each); no unit bears
    // on a place the other leader bears on; the units of the one listed kind reach nothing; the balance is 0, so the last count is 0.
    let table = k.worth.as_ref().unwrap();
    let mut worths: Vec<i64> = table.values().copied().collect();
    worths.sort();
    assert_eq!(worths, vec![1, 3, 3, 5, 9], "the given table");
    let names_of_kinds = cs_game::placed::Placed::kind_names(&k.game);
    let start = k.game.initial();
    for side in [0, 1] {
        let mut units: Vec<Option<i64>> = cs_game::placed::Placed::cells(&k.game, &start).into_iter().filter(|(o, _, _)| *o == side).map(|(_, kd, _)| table.get(&names_of_kinds[kd as usize]).copied()).collect();
        units.sort();
        let of = |w: Option<i64>| units.iter().filter(|x| **x == w).count();
        assert_eq!((of(Some(1)), of(Some(3)), of(Some(5)), of(Some(9)), of(None), units.len()), (8, 4, 2, 1, 1, 16), "the units of each worth at the start, side {side}");
    }
    for side in [0, 1] { assert_eq!(count(&start, side), vec![39.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0], "the start, side {side}: by hand 39, 0, 0, 20, 0, 0, 0"); }
    // SIX PLIES IN (the record below; the first side to move). THE FIRST SIDE: nothing taken, worth 39; one unit of the listed kinds off its start (the one on
    // c4); the four places borne on 3 times (e4 on d5, h5 on e5, c4 on d5); places reached 43 (the front row 13: a2 2, b2 2, c2 1, d2 2, e4 0, f2 2, g2 2, h2
    // 2; b1 2; g1 3; c1 0; c4 9; h5 13; e1 3; the two of the corners 0); the places the other leader bears on (d7, d8, e7, f7, f8) borne on twice (h5 and c4,
    // both on f7); the one listed kind reaches nothing; balance 0.
    let s = after_record(&k, "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6");
    assert_eq!(count(&s, 0), vec![39.0, 1.0, 3.0, 43.0, 2.0, 0.0, 0.0], "six plies in, the first side: by hand 39, 1, 3, 43, 2, 0, 0");
    // THE SECOND SIDE: worth 39; two units of the listed kinds off their start (c6, f6); the four places borne on 5 times (e5 on d4, c6 on d4 and e5, f6 on d5
    // and e4); places reached 28 (the front row 9: a7 2, b7 2, c7 0, d7 2, e5 0, f7 0, g7 2, h7 1; c6 5; f6 5; f8 5; c8 0; d8 1; e8 1; a8 1; h8 1); no unit
    // bears on a place the first side's leader bears on (d1, d2, e2, f1, f2); the one listed kind reaches 2 (a8 to b8, h8 to g8); balance 0.
    assert_eq!(count(&s, 1), vec![39.0, 2.0, 5.0, 28.0, 0.0, 2.0, 0.0], "six plies in, the second side: by hand 39, 2, 5, 28, 0, 2, 0");
    // AHEAD: three plies in, the first side has taken one unit of worth 1: its worth is 39 and the second side's 38; its balance is +1, so the last count is
    // minus the 31 units on the board; the second side is behind, so 0.
    let s = after_record(&k, "e2e4 d7d5 e4d5");
    assert_eq!((count(&s, 0)[0], count(&s, 1)[0]), (39.0, 38.0), "three plies in, after a take: by hand 39 and 38");
    assert_eq!((count(&s, 0)[6], count(&s, 1)[6]), (-31.0, 0.0), "three plies in, after a take: by hand -31 and 0");
    // the print for a person: a line a goal, its name and count
    let lines = goal_lines(&hand, &k, &start, 0);
    assert_eq!(lines.len(), 9);
    assert_eq!(lines[3], format!("{}: 20", names[3]));
    // the source kept has no goal and no count
    assert!(GoalSource::<R>::goals(&NoGoals).is_empty() && GoalSource::<R>::counts(&NoGoals, &k, &start, 0).is_empty());
    for c in COUNT_KINDS { assert_eq!(CountKind::of_name(c.name()), Some(c)); }
}

/// PLAN 88 stage S2: an unknown count kind, an unknown place name, an unknown kind name, a count of places with none listed and a field a count does not read
/// are errors at reading the goals file, never a silent 0.
#[test]
fn an_unknown_name_in_a_goals_file_is_an_error() {
    let k = kit();
    let goal = |body: &str| format!("{{\"goals\": [{{\"name\": \"a goal\", {body}}}]}}");
    let err = |body: &str| HandGoals::of_text(&goal(body), &k.game).expect_err(body);
    assert!(err("\"count\": \"no_such_count\"").contains("no count kind `no_such_count`"));
    assert!(err("\"count\": \"bears_on\", \"places\": [\"nowhere\"]").contains("no place `nowhere`"));
    assert!(err("\"count\": \"may_move\", \"kinds\": [\"nothing\"]").contains("no kind of unit `nothing`"));
    assert!(err("\"count\": \"bears_on\"").contains("needs `places`"));
    assert!(err("\"count\": \"may_move\", \"places\": []").contains("reads no places"));
    assert!(HandGoals::of_text("{\"goals\": [{\"name\": \"x\", \"count\": \"may_move\"}, {\"name\": \"x\", \"count\": \"may_move\"}]}", &k.game).is_err(), "two goals of one name");
    assert!(HandGoals::of_text("not a goals file", &k.game).is_err());
    assert!(HandGoals::of_text(&goal("\"count\": \"may_move\""), &k.game).is_ok());
}

/// PLAN 88 stage S2: a model with far columns survives a write and a read (the far columns after the facts, before the columns of what stands); a file with no
/// far line reads as having none; a far column of a goal the source does not name is refused.
#[test]
fn a_model_with_far_columns_survives_a_write_and_a_read() {
    let mut m = SpaceModel::nothing_with(vec!["f".into()], vec!["far one".into(), "far two".into()], goals(), readings()[0]);
    for (j, w) in m.w.iter_mut().enumerate() { *w = [0.25 * j as f64 - 1.0, 0.0, 0.5 - 0.125 * j as f64]; }
    assert_eq!(m.width(), 1 + 1 + 2 + readings()[0].columns().len() * GOALS.len());
    assert_eq!((m.far_column(0), m.far_column(1)), (2, 3));
    let cols = m.columns();
    assert_eq!((cols[2].0, cols[2].1.as_str(), cols[4].0), ("far goal", "far one", readings()[0].columns()[0]));
    let path = scratch("far_write_read").join("estimate.txt");
    m.write(&path).unwrap();
    assert_eq!(SpaceModel::read(&path).unwrap(), m);
    assert!(m.lines()[2].starts_with("far goal `far one`, "), "{:?}", m.lines());
    let before = SpaceModel::nothing(vec!["f".into()], goals());
    let back = SpaceModel::of_text(&before.text()).unwrap();
    assert!(back.far.is_empty() && back == before, "a file with no far line reads as having none");
    // the far lines out of their place are refused
    let text = m.text();
    let mut lines: Vec<&str> = text.lines().collect();
    lines.swap(3, 5);
    assert!(SpaceModel::of_text(&lines.join("\n")).is_err());
    // the estimate and the mover refuse a far goal the source does not name
    let k = kit();
    let kept = KeptFacts::new(vec![], vec![], CycleLimits::default().match_fuse);
    let marks = Marks::new(&k, &kept);
    let far_only = SpaceModel::nothing_with(vec![], vec!["far one".into()], vec![], readings()[0]);
    assert!(SpaceEstimate::new(Arc::new(far_only.clone()), &marks, &NoGoals).is_err());
    assert!(SpaceEstimate::new(Arc::new(far_only), &marks, &hand_goals(&k)).is_err());
}

/// A log written here with one far goal `g` (plan 88 stage S2b): two decisions of game 0, two columns each; the value of `g` before is 2 at the first and -4 at
/// the second; after the move a it is 3 and -3, after b 1 and -5. So the level after is 3, 1 and -3, -5; the change made is +1, -1 at both.
fn far_log() -> String {
    [(0, 2.0, 3.0, 1.0), (1, -4.0, -3.0, -5.0)].iter().map(|(ply, before, a, b)| serde_json::json!({
        "game": 0, "ply": ply, "position": format!("the position {ply}"), "moves": ["a", "b"], "chosen": "a", "stop": "separated", "spent": 0, "facts": [],
        "far": ["g"], "far_before": [before], "items": [],
        "columns": [
            { "move": "a", "after": "after a", "over": null, "range": [0.5, 0.5], "spread": [0.3, 0.4, 0.3], "against": [], "for": [], "settled": [], "holds": [], "far_after": [a] },
            { "move": "b", "after": "after b", "over": null, "range": [0.5, 0.5], "spread": [0.3, 0.4, 0.3], "against": [], "for": [], "settled": [], "holds": [], "far_after": [b] },
        ],
    }).to_string() + "\n").collect()
}

/// PLAN 88 stage S2b (ledger rows 147, 150): THE DOOR OF HOW A FAR GOAL IS READ. From one log, the kind used (the level after the move) and the kind kept (the
/// change the move makes) give different columns, so different fitted weights; each fitted file names its kind and is read back by it; a file with no line of
/// the far reading reads as the kind kept; a log with far goals and no levels (written before) is refused.
#[test]
fn the_level_and_the_change_read_one_log_apart() {
    let l = CycleLimits::default();
    let dir = scratch("far_reading");
    let log = dir.join("log.jsonl");
    std::fs::write(&log, far_log()).unwrap();
    // the values of a column by each kind: the level after, the change made
    assert_eq!((far_values(&LevelAfter, &[2.0], &[3.0]), far_values(&ChangeMade, &[2.0], &[3.0])), (vec![3.0], vec![1.0]));
    for r in far_readings() { assert_eq!(far_reading_of(r.name()).map(|x| x.name()), Some(r.name())); }
    // after a the mover's expected score 0.9 (a win), after b 0.1 (a loss)
    let teacher = Remembered::of_text("after a\tz0z0 0 0.1\nafter b\tz0z0 0 0.9\n");
    // by the kind kept of the fitting (the class across positions), where the level of a position counts; under the kind used (within the position) the value
    // before the move is taken out with the position's mean, so the two readings give the same weights (plan 88 stage S2c)
    let within: Vec<SpaceModel> = far_readings().iter().map(|r| fit(&log, &teacher, &FitKinds { far: *r, ..FitKinds::default() }, 1, &dir.join("within.txt"), &l, "test").unwrap().0).collect();
    assert_eq!(within[0].w, within[1].w, "within the position the level and the change read alike");
    let mut fitted = vec![];
    for r in far_readings() {
        let out = dir.join(format!("{}.txt", r.name().replace(' ', "_")));
        let (m, c) = fit(&log, &teacher, &FitKinds { far: r, fitting: &ClassAcrossPositions, ..FitKinds::default() }, 1, &out, &l, "test").unwrap();
        assert_eq!((c.rows, c.by_class, m.far.clone(), m.far_reading), (4, [2, 0, 2], vec!["g".to_string()], r.name()));
        let back = SpaceModel::read(&out).unwrap();
        assert_eq!(back, m, "the file is read back as it was written");
        assert_eq!(back.how_far().name(), r.name(), "by its own kind");
        assert!(std::fs::read_to_string(&out).unwrap().contains(&format!("# far reading: {}", r.name())));
        fitted.push(m);
    }
    let col = fitted[0].far_column(0);
    assert_ne!(fitted[0].w[col], fitted[1].w[col], "the two kinds read different columns from one log: {:?} {:?}", fitted[0].lines(), fitted[1].lines());
    // the change made is +1 at every move a (a win) and -1 at every move b (a loss): its weight leans to win
    assert!(fitted[1].w[col][CLASS_WIN] > fitted[1].w[col][CLASS_LOSS], "{:?}", fitted[1].lines());
    // a file with no line of the far reading (written before plan 88 stage S2b) reads as the kind kept
    let text = fitted[0].text();
    let old: String = text.lines().filter(|x| !x.starts_with("# far reading: ")).map(|x| format!("{x}\n")).collect();
    assert_eq!(SpaceModel::of_text(&old).unwrap().far_reading, ChangeMade.name());
    assert!(SpaceModel::of_text(&text.replace("# far reading: level after", "# far reading: no such kind")).is_err());
    // a log with far goals and no levels (written before plan 88 stage S2b) is refused
    let older = dir.join("older.jsonl");
    std::fs::write(&older, far_log().replace("\"far_before\"", "\"no_before\"")).unwrap();
    assert!(fit(&older, &teacher, &FitKinds::default(), 1, &dir.join("older.txt"), &l, "test").is_err());
}

/// PLAN 88 stage S2: `of_move` reads the far columns: two moves of one position that differ only in a far column (no kept fact, nothing standing) get different
/// spreads when that column's weight is not 0, and the same spread when it is 0. Stage S2b: the far levels of a position are the mover's count less the other
/// side's there and after each move; the kind used reads the level after, the kind kept the change the move makes.
#[test]
fn of_move_reads_the_far_columns() {
    let k = kit();
    let g = &k.game;
    let hand = hand_goals(&k);
    let names = GoalSource::<R>::goals(&hand);
    let kept = KeptFacts::new(vec![], vec![], CycleLimits::default().match_fuse);
    let marks = Marks::new(&k, &kept);
    // a position a few moves in, so that a level differs from the change a move makes
    let s = after_record(&k, "e2e4 e7e5 g1f3");
    let levels = far_levels(&k, &hand, &s);
    let moves = g.moves(&s);
    assert_eq!(levels.after.len(), moves.len());
    // by their definitions: the value the mover's count less the other side's (the second side moves here); the level after the move is the value after it, the
    // change the value after less the value before
    let value = |x: &<R as Game>::State| -> Vec<f64> { GoalSource::<R>::counts(&hand, &k, x, 1).iter().zip(GoalSource::<R>::counts(&hand, &k, x, 0)).map(|(a, b)| a - b).collect() };
    let v0 = value(&s);
    assert_eq!(levels.before, v0);
    assert!(v0.iter().any(|x| *x != 0.0), "{v0:?}");
    for (i, m) in moves.iter().enumerate() {
        let v1 = value(&g.apply(&s, m));
        assert_eq!(levels.after[i], v1);
        assert_eq!(levels.of_move(i, &LevelAfter), v1);
        assert_eq!(levels.of_move(i, &ChangeMade), v1.iter().zip(&v0).map(|(a, b)| a - b).collect::<Vec<_>>());
    }
    let far: Vec<Vec<f64>> = (0..moves.len()).map(|i| levels.of_move(i, &LevelAfter)).collect();
    // a goal and two moves that differ in it
    let (gk, j) = (0..names.len()).find_map(|gk| (1..moves.len()).find(|j| far[*j][gk] != far[0][gk]).map(|j| (gk, j))).expect("two moves of the position differ in a far goal");
    let me = g.turn(&s);
    for (weight, differ) in [([0.3, 0.0, -0.2], true), ([0.0, 0.0, 0.0], false)] {
        let mut m = SpaceModel::nothing_with(vec![], vec![names[gk].clone()], vec![], readings()[0]);
        let c = m.far_column(0); m.w[c] = weight;
        let est = SpaceEstimate::new(Arc::new(m), &marks, &hand).unwrap();
        let (a, b) = (est.of_move(g, &s, me, &moves[0], &[], &[]), est.of_move(g, &s, me, &moves[j], &[], &[]));
        assert!(sums_to_one(&a) && sums_to_one(&b));
        assert_eq!(a != b, differ, "weight {weight:?}: {a:?} {b:?}");
    }
    // stage S2b: the estimate reads a far column by the kind its model names: a goal whose value before the move is not 0, the same weights, two kinds, two spreads
    let gb = (0..names.len()).find(|x| v0[*x] != 0.0).unwrap();
    let spread_by = |far: &dyn FarReading| {
        let mut m = SpaceModel::nothing_with(vec![], vec![names[gb].clone()], vec![], readings()[0]).far_read_by(far);
        let c = m.far_column(0); m.w[c] = [0.3, 0.0, -0.2];
        SpaceEstimate::new(Arc::new(m), &marks, &hand).unwrap().of_move(g, &s, me, &moves[0], &[], &[])
    };
    assert_ne!(spread_by(&LevelAfter), spread_by(&ChangeMade));
}

/// PLAN 88 stage S2: the far goals go through the stages: the seed reads them as columns (always, the facts, a far column a goal); `play` logs them; `fit` reads
/// them back as columns; `compare` reads the seed as the move of the facts and the far goals alone, and refuses a far goal the log does not hold.
#[test]
fn the_far_goals_go_through_the_stages() {
    let (k, corpus, _) = small();
    let (l, ws) = quick();
    let kept = small_kept();
    let hand = hand_goals(&k);
    let names = GoalSource::<R>::goals(&hand);
    let dir = scratch("far_stages");
    let (e0, log, e1) = (dir.join("estimate_0.txt"), dir.join("log_1.jsonl"), dir.join("estimate_1.txt"));
    let (by_moves, _) = small_with_afters(&k, &corpus, 1);
    let (m0, c0) = seed(&corpus, &make(), &kept, &hand, &by_moves, &FitKinds::default(), 1, &e0, &l, 2, "test").unwrap();
    assert_eq!((m0.far.clone(), c0.columns), (names.clone(), 1 + kept.texts.len() + names.len()));
    assert!(m0.goals.is_empty() && SpaceModel::read(&e0).unwrap() == m0);
    play(&corpus, &make(), &kept, &hand, &Arc::new(m0.clone()), 1, &log, &l, &ws, &Kinds::default(), 2, "test").unwrap();
    let (m1, c1) = fit(&log, &by_moves, &FitKinds::default(), 1, &e1, &l, "test").unwrap();
    assert_eq!((m1.far.clone(), m1.goals.clone()), (names.clone(), goals()));
    assert_eq!(c1.columns, 1 + kept.texts.len() + names.len() + readings()[0].columns().len() * GOALS.len());
    assert_eq!(SpaceModel::read(&e1).unwrap(), m1);
    let [cc, _] = compare(&corpus, &k, &log, &by_moves, &m0, &[], 1, &l, "test").unwrap();
    assert_eq!(cc.decisions, 2);
    let stranger = SpaceModel::nothing_with(vec![], vec!["a goal the log does not hold".into()], vec![], readings()[0]);
    assert!(compare(&corpus, &k, &log, &by_moves, &stranger, &[], 1, &l, "test").is_err());
    // and play reads the fitted file again with the same source
    assert_eq!(play(&corpus, &make(), &kept, &hand, &Arc::new(m1), 1, &dir.join("log_2.jsonl"), &l, &ws, &Kinds::default(), 2, "test").unwrap().decisions, 2);
}

// ---------------------------------------------------------------------------------------------------------------------------------------- plan 88 stage S2c

/// PLAN 88 stage S2c (ledger row 147): THE DOOR OF THE WAY THE WEIGHTS ARE FITTED, on rows made here. Two positions whose moves stand at different levels of the
/// expected score (0.7 to 0.9 in one, 0.1 to 0.3 in the other) with the same effect of one column, +0.1 of expected score a unit; the column is higher in the
/// position of the lower level. The kind used (within the position) finds the effect, written as the row [3 x 0.1, 0, -3 x 0.1]; the kind kept (the class across
/// positions) is thrown off by the levels: it leans the column to loss. A position of one row adds nothing.
#[test]
fn the_fit_within_the_position_finds_the_effect_where_the_class_across_is_thrown_off() {
    let l = CycleLimits { student_ridge: 1e-9, ..CycleLimits::default() };
    let row = |x: f64, e: f64, position: usize| FitRow { x: vec![(1, x)], class: cs_learn::cycle::space::class_of(e, &l), expected: e, position };
    let rows = vec![row(0.0, 0.7, 0), row(1.0, 0.8, 0), row(2.0, 0.9, 0), row(2.0, 0.1, 1), row(3.0, 0.2, 1), row(4.0, 0.3, 1)];
    let w = ScoreWithinPosition.fit(&rows, 2, &l);
    assert_eq!((w.used, w.steps), (6, 1));
    assert!((w.w[1][0] - SCORE_TO_LOGIT * 0.1).abs() < 1e-6 && (w.w[1][2] + SCORE_TO_LOGIT * 0.1).abs() < 1e-6 && w.w[1][1] == 0.0 && w.w[0] == [0.0; 3], "{:?}", w.w);
    assert!(w.loss < 1e-12, "the effect is the whole of the differences within: {}", w.loss);
    let a = ClassAcrossPositions.fit(&rows, 2, &CycleLimits::default());
    assert!(a.w[1][CLASS_WIN] < a.w[1][CLASS_LOSS], "the class across positions reads the column as a sign of loss: {:?}", a.w);
    let w1 = ScoreWithinPosition.fit(&[row(5.0, 0.9, 7)], 2, &l);
    assert_eq!((w1.used, w1.w[1]), (0, [0.0; 3]));
    for f in fittings() { assert_eq!(fitting_of(f.name()).map(|x| x.name()), Some(f.name())); }
}

/// PLAN 88 stage S2c: a model fitted by the kind used survives a write and a read and is read back as that kind; a file with no line of the fitting reads as the
/// kind kept; its spread's expected score is a half with no column, rises with a column of positive weight, and near a half moves by the fitted difference (the
/// slope 1 that the factor 3 gives).
#[test]
fn a_model_fitted_within_is_read_back_as_that_kind_and_its_spread_is_even_at_no_column() {
    let dir = scratch("within_model");
    let l = CycleLimits::default();
    let rows = vec![FitRow { x: vec![(1, 1.0)], class: CLASS_WIN, expected: 0.9, position: 0 }, FitRow { x: vec![], class: CLASS_LOSS, expected: 0.1, position: 0 }];
    let mut m = SpaceModel::nothing_with(vec!["f".into()], vec![], vec![], readings()[0]).fitted_by(&ScoreWithinPosition);
    m.w = ScoreWithinPosition.fit(&rows, m.width(), &l).w;
    let path = dir.join("estimate.txt");
    m.write(&path).unwrap();
    let back = SpaceModel::read(&path).unwrap();
    assert_eq!(back, m);
    assert_eq!(back.how_fitted().name(), ScoreWithinPosition.name());
    assert!(std::fs::read_to_string(&path).unwrap().contains("# fitting: score within the position"));
    let old: String = m.text().lines().filter(|x| !x.starts_with("# fitting: ")).map(|x| format!("{x}\n")).collect();
    assert_eq!(SpaceModel::of_text(&old).unwrap().fitting, ClassAcrossPositions.name());
    assert!(SpaceModel::of_text(&m.text().replace("# fitting: score within the position", "# fitting: no such kind")).is_err());
    let e = |w: &Wdl| w.win + w.draw / 2.0;
    assert!((e(&back.spread(&[])) - 0.5).abs() < 1e-12 && sums_to_one(&back.spread(&[])));
    let beta = back.w[1][CLASS_WIN] / SCORE_TO_LOGIT;
    assert!(beta > 0.0, "{:?}", back.lines());
    let (lo, hi) = (e(&back.spread(&[(1, 0.5)])), e(&back.spread(&[(1, 1.0)])));
    assert!(0.5 < lo && lo < hi && hi < 1.0, "{lo} {hi}");
    let small = 1e-4;
    assert!(((e(&back.spread(&[(1, small)])) - 0.5) / (beta * small) - 1.0).abs() < 1e-3, "the slope at a half is 1");
}

/// PLAN 88 stage S2c: THE FINISHING OF THE PRODUCERS. At the four positions of the small corpus, a decision by an estimate of every weight 0 (every range the same,
/// so it stops after the first round of the producers, each stepped once with a small slice) leaves the producers short; the finishing steps them on until done:
/// the finished table holds every item of the decision's with its id and line, and items the decision did not reach, among them lines of two moves found under a
/// move later in the game's order than any such line of the decision's. A second finishing adds nothing.
#[test]
fn the_finishing_adds_the_lines_under_late_moves_the_decision_did_not_reach() {
    let (k, corpus, _) = small();
    let (l, ws) = quick();
    let kept = small_kept();
    let goals_kit = Arc::new(kit());
    let marks = Marks::new(&k, &kept);
    let est = SpaceEstimate::new(Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), &marks, &NoGoals).unwrap();
    let facts = SpaceFacts { marks: &marks };
    let g = &k.game;
    let (mut later, mut added) = (0, 0);
    for d in &corpus.decisions {
        // the kind kept of where the threats are looked for: lines of two moves under each move (plan 88 stage S7)
        let mut p = parts(&goals_kit, &facts, &est, &ws, &Kinds { threats: THREATS[2].into(), ..Kinds::default() });
        let dd = cs_workspace::decide(g, &d.state, g.turn(&d.state), &mut p, &cs_workspace::Time { left: l.space_left, spent: 0, played: 0 }, &ws);
        let (ft, fc) = finish(g, &d.state, &dd.table, &mut p, l.space_finish, &ws);
        assert_eq!(fc.cut, 0, "the limit is not reached here: {fc:?}");
        assert_eq!(ft.items.len(), dd.table.items.len() + fc.added);
        for it in &dd.table.items { assert!(ft.items.iter().any(|x| x.id == it.id && x.line == it.line && x.under == it.under), "an item of the decision is in the finished table"); }
        let last = |t: &cs_workspace::Table<R>| t.moves.iter().rposition(|m| t.items.iter().any(|it| it.under.as_ref() == Some(m) && it.line.len() >= 2));
        println!("finishing at ply {}: {} items in the decision's table, {} added ({fc:?}); the last column with a line of two moves under it: {:?} in the decision's, {:?} finished, of {} columns", d.ply, dd.table.items.len(), fc.added, last(&dd.table), last(&ft), ft.moves.len());
        if last(&ft) > last(&dd.table) { later += 1; }
        added += fc.added;
        let (_, again) = finish(g, &d.state, &ft, &mut p, l.space_finish, &ws);
        assert_eq!(again.added, 0, "every producer is done");
    }
    assert!(added > 0 && later > 0, "added {added}, positions with a later line of two moves {later}");
}

/// PLAN 88, THE REPAIR OF THE UNREAD COLUMN, on the position of the printed game where the deciding side's most valuable unit moved where a step of the other side
/// cut it off (the move `f4h4`, then the other side's `g6g5` and the take on h4). The lines are read to three own moves of a line (`line_moves` 3, orders 0 to 2, as
/// the harnesses' `SP_LINE_MOVES=3`): at the default of two, the producer read to the end under `f4h4` posts nothing there (read 2026-12-16, one run), so the line
/// is of order 2 (found at three own moves a line and not at two). First the producer alone: read under `f4h4` to the end (`step_under`), it posts the line
/// `g6g5 g5h4`, so the column of `f4h4` is not clean once it is read. Then the decision: an estimate made here that reads the stakes of what stands (the sum of
/// stake by chance, ours and theirs, of every goal, one weight; nothing else), the default kinds (the kind used of `UNREAD`, "the worst stands"), and a share of
/// `SHARE` positions for the decision. Asserted: the table holds the other side's line under `f4h4` that takes on h4, or `f4h4` is not the move played; where the
/// decision stops by separation with a producer unread under the move played, that move's low is no higher than the estimate read with its column's list taken
/// against us AND the standing of the kind used (an item of the other side, sure, of the stake minus the worth of the deciding side's most valuable unit), and it
/// is not below any other move's high: the unread column was taken as the worst it could hold, and that worst still beats every other move's best (B*'s stop);
/// two runs decide the same. The kind kept ("nothing stands") is decided beside it and printed, not asserted. The worth handed to the kind used is that of the
/// deciding side's most valuable unit (9 by the given table). PLAN 88 stage S8: the decision is assembled with the kind of `THREATS` this test was written
/// against, "after each move" (now a kind kept; the other kinds the default), for it asserts what that producer posts; the kind by levels has its own tests below.
#[test]
fn an_unread_column_is_not_taken_as_clean() {
    use cs_learn::cycle::space::{near_goal, AFTER_SECOND};
    use cs_workspace::kinds::after_each::AfterEachMove;
    use cs_workspace::{Aim, Producer};
    /// The positions the decision may read. INVENTED for this test: ten times the share the default limits of the cycle give a decision (`space_left` over
    /// `moves_to_go`), so that the decision at three own moves a line ends before the clock stops it (read 2026-12-16, one run: by separation, at 38615 positions).
    const SHARE: u64 = 100_000;
    let k = kit();
    let g = &k.game;
    let s = g.read_state_text("rnbqk2r/pp4b1/2pp1npp/5p2/2BPpQ2/2N1P2N/PPP2PPP/R1B2RK1 w kq - 0 10").unwrap();
    let deciding = g.turn(&s);
    assert_eq!(top_unit_worth(&k, &s, deciding), 9.0, "the most valuable unit of the side to move, by the given worths");
    let goals_kit = Arc::new(kit());
    let qh4 = g.find_move(&s, "f4h4").unwrap();
    let ws = WsLimits { line_moves: 3, ..WsLimits::default() };
    // the producer alone, read under f4h4 to the end: the push g6g5 and the take on h4 stand under it
    let mut after = AfterEachMove::new(AFTER_SECOND, GOAL_KEEPS_AFTER, near_goal(&goals_kit, GOAL_KEEPS), 1 - deciding, &ws);
    after.start(g, &s, deciding);
    assert_eq!(after.unread(&qh4), Some(GOAL_KEEPS_AFTER));
    let mut under = vec![];
    for _ in 0..1000 { if after.unread(&qh4).is_none() { break; } under.extend(after.step_under(g, &s, &qh4, ws.producer_step).items); }
    assert!(after.unread(&qh4).is_none(), "the reading under f4h4 ends");
    let names: Vec<String> = under.iter().map(|it| cs_workspace::record::line_names(g, &s, it)).collect();
    println!("OBS 88 unread: the other side's lines under f4h4, read to the end: {names:?}");
    assert!(under.iter().all(|it| it.under.as_ref() == Some(&qh4)) && names.iter().any(|n| n == "g6g5 g5h4"), "{names:?}");
    let kept = small_kept();
    let marks = Marks::new(&k, &kept);
    // the estimate: one weight on the sum of stake by chance, ours and theirs, of every goal (a point of worth for us moves the logit of a win up and of a loss down)
    let mut m = SpaceModel::nothing(kept.texts.clone(), goals());
    let cols = m.columns();
    for (j, (kind, _)) in cols.iter().enumerate() { if *kind == "stake by chance ours" || *kind == "stake by chance theirs" { m.w[j] = [0.2, 0.0, -0.2]; } }
    let est = SpaceEstimate::new(Arc::new(m), &marks, &NoGoals).unwrap();
    let facts = SpaceFacts { marks: &marks };
    let time = cs_workspace::Time { left: SHARE * ws.moves_to_go as u64, spent: 0, played: 9 };
    let written_for = Kinds { threats: THREATS[2].into(), ..Kinds::default() };
    let decide_by = |kinds: &Kinds| { let mut p = parts(&goals_kit, &facts, &est, &ws, kinds); cs_workspace::decide(g, &s, deciding, &mut p, &time, &ws) };
    let d = decide_by(&written_for);
    let r = cs_workspace::record::record(g, &s, &d);
    println!("THE KIND USED:\n{r}");
    let j = d.table.moves.iter().position(|x| *x == d.played).unwrap();
    if d.stop == cs_workspace::Stop::Separated && !d.unread[j].is_empty() {
        let mut against = cs_workspace::table::standing(&d.table, deciding, j, true);
        against.push(Standing { goal: GOAL_KEEPS_AFTER.into(), ours: false, stake: Some(-top_unit_worth(&k, &s, deciding)), chance: 1.0, how: How::NotAsked, soon: 1 });
        let worst = cs_workspace::aim::ToWin.worth(&est.of_move(g, &s, deciding, &d.played, &against, &[]));
        println!("OBS 88 unread: stopped by separation with {:?} unread under the move played; its low {:.4}, the reading with the worst standing {worst:.4}, the greatest other high {:.4}",
            d.unread[j], d.ranges[j].low, d.ranges.iter().enumerate().filter(|(i, _)| *i != j).map(|(_, x)| x.high).fold(f64::MIN, f64::max));
        assert!(d.ranges[j].low <= worst + 1e-12, "the unread column of the move played was not taken as the worst it could hold: {r}");
        assert!(d.ranges.iter().enumerate().all(|(i, x)| i == j || d.ranges[j].low >= x.high), "{r}");
    }
    let jq = d.table.moves.iter().position(|x| *x == qh4).unwrap();
    let takes_on_h4 = d.table.items.iter().any(|it| it.under.as_ref() == Some(&qh4) && it.side != deciding && it.line.len() == 2
        && cs_workspace::record::line_names(g, &s, it).ends_with("h4"));
    println!("OBS 88 unread: the kind used plays {} (stop {:?}, {} positions); under f4h4: the other side's take on h4 {}, unread {:?}", g.move_name(&s, &d.played), d.stop, d.spent, if takes_on_h4 { "found" } else { "not found" }, d.unread[jq]);
    assert!(takes_on_h4 || d.played != qh4, "f4h4 is played with no take on h4 found under it: {r}");
    // two runs, one decision
    let again = decide_by(&written_for);
    assert_eq!((again.played.clone(), again.stop, again.spent, &again.trace), (d.played.clone(), d.stop, d.spent, &d.trace));
    // the kind kept, printed beside it
    let kept_kind = decide_by(&Kinds { unread: UNREAD[1].into(), ..written_for.clone() });
    let jk = kept_kind.table.moves.iter().position(|x| *x == kept_kind.played).unwrap();
    println!("OBS 88 unread: the kind kept plays {} (stop {:?}, {} positions; producers unread under it: {:?})", g.move_name(&s, &kept_kind.played), kept_kind.stop, kept_kind.spent, kept_kind.unread[jk]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------- a stake proven by a level (plan 88 stage S8)

/// One decision at a position, with the default kinds (by levels of worth; the calculated balance first) over an estimate of every weight 0 (so only what was
/// calculated orders the moves), `left` positions for the game, the default limits of the working space; then the finishing of its producers. What a test reads.
struct ByLevelsAt { s: <R as Game>::State, d: cs_workspace::Decision<R>, finished: cs_workspace::Table<R>, record: String, top: f64 }

fn decide_by_levels(fen: &str, left: u64) -> ByLevelsAt { decide_by_levels_with(fen, left, WsLimits::default()) }
fn decide_by_levels_with(fen: &str, left: u64, ws: WsLimits) -> ByLevelsAt { decide_by_levels_of(fen, left, ws, Kinds::default()) }
fn decide_by_levels_of(fen: &str, left: u64, ws: WsLimits, kinds: Kinds) -> ByLevelsAt {
    let k = kit();
    let g = &k.game;
    let s = g.read_state_text(fen).unwrap();
    let goals_kit = Arc::new(kit());
    let kept = small_kept();
    let marks = Marks::new(&k, &kept);
    let est = SpaceEstimate::new(Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), &marks, &NoGoals).unwrap();
    let facts = SpaceFacts { marks: &marks };
    let first = estimate_of(&est, &goals_kit, &kinds);
    let mut p = parts(&goals_kit, &facts, &*first, &ws, &kinds);
    let t = Instant::now();
    let d = cs_workspace::decide(g, &s, g.turn(&s), &mut p, &cs_workspace::Time { left, spent: 0, played: 0 }, &ws);
    let seconds = t.elapsed().as_secs_f64();
    let (finished, fc) = finish(g, &s, &d.table, &mut p, CycleLimits::default().space_finish, &ws);
    let record = cs_workspace::record::record(g, &s, &d);
    // the positions each producer read in the decision (its steps of a round and under a column)
    let mut by: Vec<(&str, u64, usize)> = vec![];
    for x in &d.trace {
        if let cs_workspace::Did::Produced { who, spent, .. } = x {
            match by.iter_mut().find(|(w, _, _)| w == who) { Some(e) => { e.1 += spent; e.2 += 1; } None => by.push((who, *spent, 1)) }
        }
    }
    println!("OBS 88 levels at `{fen}`: played {} (stop {:?}), {} positions in the decision ({seconds:.2} s), {} items; by producer: {}; the finishing after it: {} positions, {} items added, cut {}",
        g.move_name(&s, &d.played), d.stop, d.spent, d.table.items.len(), by.iter().map(|(w, n, k)| format!("`{w}` {n} positions in {k} steps")).collect::<Vec<_>>().join(", "), fc.positions, fc.added, fc.cut);
    ByLevelsAt { s, d, finished, record, top: cs_learn::cycle::space::top_worth(&k) }
}

/// PLAN 88 stage S8, (i) A MATE IN ONE AFTER OUR MOVE: at `8/1R2p3/6pk/P1P2p2/2B2K1q/Q7/2P4P/3R4 w - - 8 42` (the side to move in check by the other side's most
/// valuable unit on h4), after the king's step f4e5 the other side mates in one (h4e4: the king has no place left, e7 and f5 guard what the unit on e4 does not).
/// The producer of the other side's lines after each move reads the won end first under every move, so it finds the mate as the top level: the finished table
/// holds an item of the other side under f4e5, its stake minus the top worth, its line h4e4; and the decision does not play f4e5.
#[test]
fn a_mate_in_one_after_our_move_is_the_top_level_under_it() {
    let r = decide_by_levels("8/1R2p3/6pk/P1P2p2/2B2K1q/Q7/2P4P/3R4 w - - 8 42", 3_000_000);
    let k = kit();
    let g = &k.game;
    let e5 = g.find_move(&r.s, "f4e5").unwrap();
    let deciding = g.turn(&r.s);
    println!("{}", r.record);
    let mate = r.finished.items.iter().find(|it| it.under.as_ref() == Some(&e5) && it.side != deciding && it.stake == Some(-r.top));
    let mate = mate.unwrap_or_else(|| panic!("no item at the top level under f4e5: {}", r.record));
    assert_eq!((mate.goal.as_str(), cs_workspace::record::line_names(g, &r.s, mate).as_str()), (GOAL_LEVEL_AFTER, "h4e4"), "{}", r.record);
    assert!(r.d.table.items.iter().any(|it| it.under.as_ref() == Some(&e5) && it.stake == Some(-r.top)), "the decision's own table holds it: {}", r.record);
    assert_ne!(r.d.played, e5, "{}", r.record);
}

/// PLAN 88 stage S8, (ii) A LINE OF TWO MOVES OF THE OTHER SIDE AFTER OUR MOVE: at `r1bqkbnr/ppp3pp/2n5/3ppp2/8/2NBPN2/PPPP1PPP/R1BQK2R w KQkq - 0 5`, after
/// e1g1 the push e5e4 attacks the units on d3 and f3, worth 3 each, and after every reply one of them is taken. WHAT IS PROVEN, BY HAND: the pawn that takes is
/// taken back on its place (c2xd3, or a unit or a pawn on f3), so the balance of the other side then stands 3 - 1 = 2 above today's: the level 1 holds after every
/// reply, the level 3 does not (2 is not 3). So the item is at level 1, STAKE -1, not -3 (-3 is what the line played against a pass is priced at by the kind before,
/// the pawn's own loss not counted). Asserted: an item of the other side under e1g1, line beginning e5e4, stake -1; no item under e1g1 at -3 or below; and the
/// decision does not play e1g1.
#[test]
fn a_fork_after_our_move_is_proven_at_the_level_it_nets() {
    let r = decide_by_levels("r1bqkbnr/ppp3pp/2n5/3ppp2/8/2NBPN2/PPPP1PPP/R1BQK2R w KQkq - 0 5", 3_000_000);
    let k = kit();
    let g = &k.game;
    let castle = g.find_move(&r.s, "e1g1").unwrap();
    let deciding = g.turn(&r.s);
    println!("{}", r.record);
    let under: Vec<(String, Option<f64>)> = r.finished.items.iter().filter(|it| it.under.as_ref() == Some(&castle) && it.side != deciding).map(|it| (cs_workspace::record::line_names(g, &r.s, it), it.stake)).collect();
    println!("OBS 88 levels: the other side's items under e1g1 in the finished table: {under:?}");
    assert!(under.iter().any(|(line, stake)| line.starts_with("e5e4") && *stake == Some(-1.0)), "{under:?}\n{}", r.record);
    // plan 88 stage S13: the kind kept of `LEVEL_SETS`, a level at every whole point, proves the line at what it nets, 2
    let fine = decide_by_levels_of("r1bqkbnr/ppp3pp/2n5/3ppp2/8/2NBPN2/PPPP1PPP/R1BQK2R w KQkq - 0 5", 3_000_000, WsLimits::default(), Kinds { level_set: cs_learn::cycle::space::LEVEL_SETS[1].into(), ..Kinds::default() });
    assert!(fine.finished.items.iter().any(|it| it.under.as_ref() == Some(&castle) && it.side != deciding && it.stake == Some(-2.0)), "{}", fine.record);
    assert!(under.iter().all(|(_, stake)| stake.is_some_and(|x| x > -3.0)), "nothing is proven at 3 or more under e1g1: {under:?}");
    assert_ne!(r.d.played, castle, "{}", r.record);
    // two runs, one decision (the trace and the record), and one finished table
    let again = decide_by_levels("r1bqkbnr/ppp3pp/2n5/3ppp2/8/2NBPN2/PPPP1PPP/R1BQK2R w KQkq - 0 5", 3_000_000);
    assert_eq!((&again.d.played, again.d.stop, again.d.spent, &again.d.trace, &again.record), (&r.d.played, r.d.stop, r.d.spent, &r.d.trace, &r.record));
    let lines = |t: &cs_workspace::Table<R>| t.items.iter().map(|it| (it.under.clone(), it.line.clone(), it.stake)).collect::<Vec<_>>();
    assert_eq!(lines(&again.finished), lines(&r.finished));
}

/// PLAN 88 stage S8, (iii) OUR OWN LINE OF TWO MOVES AT THE ROOT: at `r3k3/5ppp/8/1N6/8/8/5PPP/6K1 w - - 0 1` the knight's step b5c7 gives check and attacks the
/// rook on a8. CHECKED BY HAND: the other side must step its king (d7, d8, e7, f8; no unit of it reaches c7, nothing can be put between), and after every such step
/// the knight takes on a8 and nothing of the other side reaches a8 (the king on d7 or d8 is three files away): the balance stands 5 above today's, net of the
/// exchange on a8 (0). So b5c7 is a first move of order 1 at level 5 (not 9: no unit of 9 to take). Asserted: an item of ours under b5c7, stake +5, goal
/// `GOAL_LEVEL`; and the decision plays b5c7.
#[test]
fn our_fork_at_the_root_is_proven_at_its_level_and_played() {
    let r = decide_by_levels("r3k3/5ppp/8/1N6/8/8/5PPP/6K1 w - - 0 1", 3_000_000);
    let k = kit();
    let g = &k.game;
    let fork = g.find_move(&r.s, "b5c7").unwrap();
    let deciding = g.turn(&r.s);
    println!("{}", r.record);
    let ours: Vec<(Option<f64>, String)> = r.d.table.items.iter().filter(|it| it.under.as_ref() == Some(&fork) && it.side == deciding).map(|it| (it.stake, it.goal.clone())).collect();
    assert!(ours.contains(&(Some(5.0), GOAL_LEVEL.to_string())), "{ours:?}\n{}", r.record);
    assert!(ours.iter().all(|(st, _)| *st <= Some(5.0)), "{ours:?}");
    assert_eq!(r.d.played, fork, "{}", r.record);
}

/// PLAN 88 stage S11, A WON END SOONER STANDS ABOVE ONE LATER (ledger row 158): at `7k/1BQ5/4P3/2P5/8/1PK2R1P/PP3P1P/3R4 w - - 47 119` (the position traced in
/// the printed game) two moves end the game at once (d1d8 and f3f8: the leader on h8 has no place, the unit on c7 holds the seventh line) and many more keep the
/// end two moves off. The kind used plays one of the two; in its own table an item of ours of one move stands at one move and one of two at two.
#[test]
fn a_won_end_in_one_move_is_played_before_one_in_two() {
    let r = decide_by_levels("7k/1BQ5/4P3/2P5/8/1PK2R1P/PP3P1P/3R4 w - - 47 119", 3_000_000);
    let k = kit();
    let g = &k.game;
    let played = g.move_name(&r.s, &r.d.played);
    println!("{}", r.record);
    assert!(played == "d1d8" || played == "f3f8", "played {played}\n{}", r.record);
    assert!(g.outcome(&g.apply(&r.s, &r.d.played)).is_some(), "the move played ends the game");
    // the rule itself, on what stands in two columns: a won end of ours one move off scores above one two moves off, and both above a taking of the greatest unit;
    // the other side's won end two moves off scores above (is the lesser loss than) one a move off
    let kept = small_kept();
    let marks = Marks::new(&k, &kept);
    let est = SpaceEstimate::new(Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), &marks, &NoGoals).unwrap();
    let goals_kit = Arc::new(kit());
    let first = estimate_of(&est, &goals_kit, &Kinds::default());
    let quiet = g.find_move(&r.s, "a2a3").unwrap();
    let expected = |w: &Wdl| w.win + w.draw / 2.0;
    let stands = |ours: bool, stake: f64, soon: u32| Standing { goal: GOAL_WON.into(), ours, stake: Some(stake), chance: 1.0, how: How::Calculated, soon };
    let score = |x: Standing| expected(&first.of_move(g, &r.s, g.turn(&r.s), &quiet, &[x], &[]));
    let (one, two, nine) = (score(stands(true, r.top, 1)), score(stands(true, r.top, 2)), score(Standing { goal: GOAL_LEVEL.into(), ..stands(true, 9.0, 1) }));
    assert!(one > two && two > nine, "{one} {two} {nine}");
    assert!(score(stands(false, -r.top, 2)) > score(stands(false, -r.top, 1)));
    let before = estimate_of(&est, &goals_kit, &Kinds { first: FIRSTS[1].into(), ..Kinds::default() });
    let b = |x: Standing| expected(&before.of_move(g, &r.s, g.turn(&r.s), &quiet, &[x], &[]));
    assert_eq!(b(stands(true, r.top, 1)), b(stands(true, r.top, 2)), "the kind kept: every won end the same");
}

/// PLAN 88 stage S15, HOW SOON IS THE ORDER OF THE TREE PLUS ONE: at `8/8/1PB5/4K3/2P5/3Q4/8/6k1 w - - 17 121` (traced in a game of 200 with lines of three
/// moves, where the same two positions came back to the limit of plies) d3f3 wins in two moves (then f3g2) and d3f5 in three at the soonest. With lines of three
/// moves the decision plays a move that wins in two, and no item of ours under d3f5 says one move.
#[test]
fn a_won_end_in_two_is_played_before_one_in_three() {
    let ws = WsLimits { line_moves: 3, items: 100_000, ..WsLimits::default() };
    let r = decide_by_levels_with("8/8/1PB5/4K3/2P5/3Q4/8/6k1 w - - 17 121", 15_000_000, ws);
    let k = kit();
    let g = &k.game;
    let played = g.move_name(&r.s, &r.d.played);
    let f5 = g.find_move(&r.s, "d3f5").unwrap();
    assert!(r.d.table.items.iter().filter(|it| it.under.as_ref() == Some(&f5) && it.stake == Some(r.top)).all(|it| it.soon >= 3), "{}", r.record);
    let after = g.apply(&r.s, &r.d.played);
    let mates_next = g.moves(&after).iter().all(|reply| { let q = g.apply(&after, reply); g.moves(&q).iter().any(|x| g.outcome(&g.apply(&q, x)).is_some_and(|o| o[0] > o[1])) });
    assert!(mates_next, "after {played} every reply leaves a move that ends the game\n{}", r.record);
}

/// A TOOL FOR TRACING (plan 88 stage S11): one decision at each position of `SP_FEN` (several parted by `;`), the default kinds over an estimate of every weight
/// 0, so only what was calculated orders the moves; `SP_LEFT` positions (3000000), `SP_ITEMS` and `SP_LINE_MOVES` as the harnesses read them. It prints the record.
#[test]
#[ignore]
fn the_position() {
    let fens = std::env::var("SP_FEN").expect("SP_FEN");
    let d = WsLimits::default();
    for fen in fens.split(';') {
        let ws = WsLimits { items: env_u("SP_ITEMS", d.items as u64) as usize, line_moves: env_u("SP_LINE_MOVES", d.line_moves as u64) as u32, producer_step: env_u("SP_STEP", d.producer_step), ..WsLimits::default() };
        // `fen@move`: only what stands under that move is printed, beside the move played
        let (fen, asked) = match fen.split_once('@') { Some((f, m)) => (f.trim(), Some(m.trim())), None => (fen.trim(), None) };
        let r = decide_by_levels_of(fen, env_u("SP_LEFT", 3_000_000), ws, kinds_of_env());
        let Some(asked) = asked else { println!("{}", r.record); continue };
        let k = kit();
        let g = &k.game;
        let row = |m: &str| r.record.lines().find(|l| l.trim_start().starts_with(&format!("{m} range"))).map(|l| l.split(" cells:").next().unwrap_or("").trim().to_string() + if l.contains("unread:") { " UNREAD" } else { "" }).unwrap_or_default();
        let under: Vec<String> = r.finished.items.iter().filter(|it| it.under.as_ref().is_some_and(|u| g.move_name(&r.s, u) == asked)).map(|it| format!("{}:{}:{:?}", if it.side == g.turn(&r.s) { "ours" } else { "theirs" }, cs_workspace::record::line_names(g, &r.s, it), it.stake.unwrap_or(0.0))).collect();
        println!("OBS 88 position `{fen}`: asked {} | played {} | stop {:?} spent {} | finished under the asked: {}", row(asked), row(&g.move_name(&r.s, &r.d.played)), r.d.stop, r.d.spent, under.join(" "));
    }
}

/// PLAN 88 stage S8, (iv) THE NETTING, A DESPERADO: at `6k1/1p5p/2np4/4N3/8/8/P6P/6K1 w - - 0 1` our knight on e5 is attacked by the pawn on d6 and the knight on
/// c6. Our knight takes on c6 (e5c6) and is taken back (b7c6): the other side's balance then stands where it stood today (3 taken, 3 lost): NO level under e5c6,
/// for the level is measured against today. Beside it, a move that leaves the knight (a2a3): the other side takes it and keeps it, its balance 3 above today's:
/// an item at level 3 (stake -3) under a2a3. Read by the producer of the other side's lines after each move alone, under these two moves to the end.
#[test]
fn a_taking_answered_by_a_taking_of_equal_worth_is_no_level() {
    use cs_workspace::Producer;
    let k = kit();
    let g = &k.game;
    let s = g.read_state_text("6k1/1p5p/2np4/4N3/8/8/P6P/6K1 w - - 0 1").unwrap();
    let deciding = g.turn(&s);
    let goals_kit = Arc::new(kit());
    let levels: Arc<dyn cs_workspace::Levels<R>> = Arc::new(LevelsOfWorth::new(&goals_kit));
    let ws = WsLimits::default();
    let mut p = cs_workspace::kinds::levels::AfterEachMoveByLevels::new(LEVELS_AFTER_SECOND, GOAL_LEVEL_AFTER, levels, 1 - deciding, &ws);
    p.start(g, &s, deciding);
    let mut read_under = |name: &str| -> (Vec<(String, Option<f64>)>, u64) {
        let m = g.find_move(&s, name).unwrap();
        let (mut items, mut spent) = (vec![], 0);
        for _ in 0..1000 { if p.unread(&m).is_none() { break; } let st = p.step_under(g, &s, &m, ws.producer_step); spent += st.spent; items.extend(st.items); }
        assert!(p.unread(&m).is_none(), "the reading under {name} ends");
        (items.iter().map(|it| (cs_workspace::record::line_names(g, &s, it), it.stake)).collect(), spent)
    };
    let (desperado, n1) = read_under("e5c6");
    let (left, n2) = read_under("a2a3");
    println!("OBS 88 levels: under e5c6 {desperado:?} ({n1} positions); under a2a3 {left:?} ({n2} positions)");
    assert!(desperado.is_empty(), "the taking answered by a taking of equal worth is no level: {desperado:?}");
    // plan 88 stage S12: the lowest level first posts a first move once for each level it holds (here 1, then 3); the greatest is 3
    assert!(left.iter().any(|(_, st)| *st == Some(-3.0)) && left.iter().all(|(_, st)| st.is_some_and(|x| x >= -3.0 && x < 0.0)), "{left:?}");
}

/// PLAN 88 stage S8: AN ESTIMATE WRITTEN BEFORE THE TWO GOALS OF THE LEVELS (six goals) IS STILL READ: it loads, its estimate is made, and an item of a level goal,
/// which it has no column for, is not read (it weighs 0).
#[test]
fn an_estimate_of_six_goals_is_still_read() {
    let kept = small_kept();
    let six: Vec<String> = GOALS[..6].iter().map(|x| x.to_string()).collect();
    assert!(!six.contains(&GOAL_LEVEL.to_string()) && !six.contains(&GOAL_LEVEL_AFTER.to_string()));
    let mut m = SpaceModel::nothing(kept.texts.clone(), six);
    for w in m.w.iter_mut() { *w = [0.1, 0.0, -0.1]; }
    let back = SpaceModel::of_text(&m.text()).unwrap();
    assert_eq!(back.goals.len(), 6);
    let level = Standing { goal: GOAL_LEVEL_AFTER.into(), ours: false, stake: Some(-3.0), chance: 1.0, how: How::Calculated, soon: 1 };
    assert!(back.standing_x(&[level]).is_empty());
    let k = kit();
    let marks = Marks::new(&k, &kept);
    assert!(SpaceEstimate::new(Arc::new(back), &marks, &NoGoals).is_ok());
}

/// PLAN 88 stage S2c: THE REFERENCE POINTS of `compare`, on a record labelled at two plies in a row, every legal move's position after it held by a memory made here
/// with an expected score of its own: a move at random gives up the mean, the first move in the game's order its own, an estimate handed in with every weight 0
/// the first move's (a tie); the human's own move is found at the first ply (the corpus holds the position after it, the next ply's) and not at the second.
#[test]
fn compare_gives_the_reference_points_and_finds_the_human_move() {
    let k = kit();
    let g = &k.game;
    let (corpus, n) = Corpus::read(g, "h\te2e4 e7e5 g1f3 b8c6 f1c4 g8f6\t3:b8c6;4:f1c4\n");
    assert_eq!((n.games, n.decisions), (1, 2));
    // the expected score for the side to move after the move numbered j, spread over (0, 1); the mover's is 1 less it
    let there = |j: usize| 0.05 + 0.9 * ((j * 7) % 11) as f64 / 10.0;
    let mut memory = String::new();
    let mut want = vec![];
    for d in &corpus.decisions {
        let a = afters(g, &d.state);
        for (j, x) in a.iter().enumerate() { memory.push_str(&format!("{}\tz0z0 0 {}\n", x.text, there(j))); }
        let e: Vec<f64> = (0..a.len()).map(|j| 1.0 - there(j)).collect();
        let best = e.iter().cloned().fold(f64::MIN, f64::max);
        want.push((a, e, best));
    }
    let teacher = Remembered::of_text(&memory);
    let (l, ws) = quick();
    let kept = small_kept();
    let log = scratch("reference_points").join("log.jsonl");
    play(&corpus, &make(), &kept, &NoGoals, &Arc::new(SpaceModel::nothing(kept.texts.clone(), goals())), 1, &log, &l, &ws, &Kinds::default(), 2, "test").unwrap();
    let alone = SpaceModel::nothing(kept.texts.clone(), vec![]);
    let [c, held] = compare(&corpus, &k, &log, &teacher, &alone, &[("nothing", &alone)], 1, &l, "test").unwrap();
    assert_eq!((c.decisions, c.measured, held.decisions), (2, 2, 0));
    let random: f64 = want.iter().map(|(_, e, b)| e.iter().map(|x| b - x).sum::<f64>() / e.len() as f64).sum();
    let first: f64 = want.iter().map(|(_, e, b)| b - e[0]).sum();
    assert!((c.given_up_random - random).abs() < 1e-9 && (c.given_up_first - first).abs() < 1e-9, "{c:?}");
    assert!((c.given_up_others[0] - first).abs() < 1e-9, "{c:?}");
    assert_eq!((c.human_measured, c.human_missing), (1, 1));
    let (a, e, b) = &want[0];
    let jh = a.iter().position(|x| x.name == "b8c6").unwrap();
    assert!((c.given_up_human - (b - e[jh])).abs() < 1e-9, "{c:?}");
}

// ---------------------------------------------------------------------------------------------------------------------------------------- plan 88 stage S17, the finder of far goals

/// PLAN 88 stage S17 (SYSTEM_SPEC 11, the block "The finder of far goals"): THE CANDIDATES on the game. Its kinds of unit are read from the game (six). The count
/// kinds that read no list of places are five: three read kinds of unit (`units_off_their_start`, `may_move`, `bears_near_the_other_leader`), each written
/// once alone and once with each of the six kinds, 3 x 7 = 21; two read none (`fewer_units_when_ahead`, `worth_of_units`), 1 each: 23 in all, the balance of
/// worth first. No candidate reads places (`bears_on` is none). The file is read by `HandGoals` with the same names. Of the nine goals of the hand list, the seven
/// that read no places and at most one kind of unit are among the candidates by their count and kinds (the two left out: one reads places, one two kinds). The
/// goals found are written in the order named, and a name that is no candidate is an error.
#[test]
fn the_candidates_are_each_count_kind_alone_and_with_each_kind_of_unit() {
    use cs_game::placed::Placed;
    let k = kit();
    let kinds = k.game.kind_names();
    assert_eq!(kinds.len(), 6, "{kinds:?}");
    let v = candidate_goals(&kinds);
    let goals = v["goals"].as_array().unwrap();
    let names: Vec<String> = goals.iter().map(|g| g["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(names.len(), 23, "{names:?}");
    assert_eq!((names[0].as_str(), goals[0]["count"].as_str()), (FINDER_START.name(), Some(FINDER_START.name())), "the balance of worth first");
    assert!(goals.iter().all(|g| g["count"].as_str() != Some(CountKind::BearsOn.name()) && g["places"].is_null()), "no candidate reads places");
    for kind in &kinds {
        assert!(names.contains(&format!("may_move {kind}")) && names.contains(&format!("units_off_their_start {kind}")) && names.contains(&format!("bears_near_the_other_leader {kind}")), "{kind}: {names:?}");
        assert!(!names.contains(&format!("worth_of_units {kind}")) && !names.contains(&format!("fewer_units_when_ahead {kind}")), "{kind}: a count of no kinds is written alone only");
    }
    for alone in ["may_move", "units_off_their_start", "bears_near_the_other_leader", "fewer_units_when_ahead"] { assert!(names.contains(&alone.to_string()), "{alone}"); }
    assert_eq!(names[2], candidate_name(CountKind::UnitsOffTheirStart, Some(kinds[0].as_str())));
    assert_eq!(goals.iter().filter(|g| g["kinds"].is_array()).count(), 18);
    // read as a goals file, the same names in the same order
    let source = HandGoals::of_text(&v.to_string(), &k.game).unwrap();
    assert_eq!(GoalSource::<R>::goals(&source), names);
    // the goals of the hand list that are among the candidates, by their count and kinds
    let hand: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(given("goals_hand.json")).unwrap()).unwrap();
    let among = hand["goals"].as_array().unwrap().iter().filter(|h| goals.iter().any(|g| g["count"] == h["count"] && g["kinds"] == h["kinds"] && h["places"].is_null())).count();
    assert_eq!(among, 7, "of the nine goals of the hand list");
    // the goals found as a goals file, in the order named
    let found = vec![names[0].clone(), names[9].clone(), names[2].clone()];
    let file = found_goals_file(&v, &found).unwrap();
    assert_eq!(GoalSource::<R>::goals(&HandGoals::of_text(&file.to_string(), &k.game).unwrap()), found);
    assert!(found_goals_file(&v, &["no such goal".to_string()]).is_err());
    // with one kind of unit only, a count with that kind is the count alone: not written twice
    assert_eq!(candidate_goals(&kinds[..1])["goals"].as_array().unwrap().len(), 5);
}

/// THE FAR GOALS OF THE LOG MADE FOR THE FINDER (plan 88 stage S17), in their order: the goal held at the start, the cause, the noise.
const FINDER_FAR: [&str; 3] = ["the goal held at the start", "the cause", "the noise"];

/// A log and a teacher's memory made here for the finder (plan 88 stage S17): `games` games of `per` decisions each, four columns a decision, no kept fact,
/// nothing standing, the three far goals of `FINDER_FAR`. At the decision `p` of the game `g`, the level after the move numbered `j` is: of the goal held at the
/// start (g + 2p + 3j) mod 5; of THE CAUSE (j + g + p) mod 4, four different levels in the four columns; of THE NOISE (131 g + 31 p + 17 j + 7 j^2) mod 11.
/// The teacher's expected score of a move for its mover is 0.5 + 0.1 x the level of the cause after it, and nothing else: the cause is the whole of the target.
fn finder_log(games: usize, per: usize) -> (String, String) { finder_log_with(games, per, false) }

/// `finder_log`, and with `engine` (plan 88 stage S19) a log as `play` writes it since that stage, from which the engine's own order is read: every column logs
/// `calculated` 0 (no calculated balance tells its moves apart, so the estimate orders them), every decision `first` (the kind used of `FIRSTS`) and `least` 1;
/// and the levels at the position (`far_before`) are not 0 everywhere but, at the decision `p` of the game `g`, of the goal held at the start (g + 2p) mod 5, of
/// the cause (g + p) mod 4, of the noise (131 g + 31 p) mod 11, so that each far goal read as a candidate of the gate holds two values in more than one game.
/// Without `engine` the text is `finder_log`'s, byte for byte.
fn finder_log_with(games: usize, per: usize, engine: bool) -> (String, String) {
    let (mut log, mut memory) = (String::new(), String::new());
    for g in 0..games {
        for p in 0..per {
            let columns: Vec<serde_json::Value> = (0..4).map(|j| {
                let after = format!("game {g} decision {p} after the move {j}");
                let cause = ((j + g + p) % 4) as f64;
                memory.push_str(&format!("{after}\tz0z0 0 {}\n", 1.0 - (0.5 + 0.1 * cause)));
                let mut c = serde_json::json!({ "move": format!("m{j}"), "after": after, "over": null, "against": [], "for": [], "settled": [], "holds": [],
                    "far_after": [((g + 2 * p + 3 * j) % 5) as f64, cause, ((131 * g + 31 * p + 17 * j + 7 * j * j) % 11) as f64] });
                if engine { c["calculated"] = serde_json::json!(0.0); }
                c
            }).collect();
            let mut d = serde_json::json!({ "game": g, "ply": p, "position": format!("game {g} decision {p}"), "moves": ["m0", "m1", "m2", "m3"], "chosen": "m0",
                "stop": "separated", "spent": 0, "facts": [], "far": FINDER_FAR, "far_before": [0.0, 0.0, 0.0], "items": [], "columns": columns });
            if engine {
                d["far_before"] = serde_json::json!([((g + 2 * p) % 5) as f64, ((g + p) % 4) as f64, ((131 * g + 31 * p) % 11) as f64]);
                d["first"] = serde_json::json!(FIRSTS[0]);
                d["least"] = serde_json::json!(1.0);
            }
            log.push_str(&(d.to_string() + "\n"));
        }
    }
    (log, memory)
}

/// The goals file of the far goals of the log made for the finder (plan 88 stage S19): a definition for each name of `FINDER_FAR` (made up: only its text is
/// read, for the key of a far goal as a candidate of the gate).
fn finder_goals() -> serde_json::Value {
    serde_json::json!({ "goals": FINDER_FAR.iter().enumerate().map(|(i, n)| serde_json::json!({ "name": n, "count": "may_move", "says": format!("made up for the fast test, {i}") })).collect::<Vec<_>>() })
}

/// the games of the log made for the gate's keep (plan 88 stage S19): the fitted ones, those held out, and the decisions of a game
const GATE_FIT_GAMES: usize = 8;
const GATE_HELD_GAMES: usize = 60;
const GATE_PER: usize = 6;

/// PLAN 88 stage S19 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"): THE FINDER'S STOP AS THE GATE'S KEEP, on a log
/// made here as `play` now writes it (`finder_log_with`, `GATE_FIT_GAMES` fitted games and `GATE_HELD_GAMES` held out, `GATE_PER` decisions a game). With
/// `TheGateSays` under the profile `core`, the measure `OwnOrderOnTheLog`: the cause is the candidate of the first step and the gate keeps it (the engine's own
/// order gives up about 0.15 a decision without it and nothing with it, over 60 games: an e-value above the level of the first place); the noise is the
/// candidate of the second and the gate refuses it by the check `gain` for no gain; one verdict row each in the ledger of the test; the fits made are three
/// (the memory reads the list fitted in the first step's second grade for the second step's first). The measure's choosing set is the held-out games, a game a
/// unit; a far goal reads its level at a decision. A log written before the stage has no `calculated`: the fit and the finder read it as before, and only the
/// measure (and the engine's own order) refuses it, saying why.
#[test]
fn the_gate_keeps_the_cause_and_not_the_noise() {
    let l = CycleLimits::default();
    let dir = scratch("finder_gate");
    let log = dir.join("log.jsonl");
    let (text, memory) = finder_log_with(GATE_FIT_GAMES + GATE_HELD_GAMES, GATE_PER, true);
    std::fs::write(&log, text).unwrap();
    let teacher = Remembered::of_text(&memory);
    let rows = LogRows::read(&log, &teacher, &FitKinds::default(), GATE_FIT_GAMES, &l).unwrap();
    assert!(rows.engine_order_readable().is_ok());
    assert_eq!(rows.firsts(), vec![FIRSTS[0].to_string()]);
    let start = vec![FINDER_FAR[0].to_string()];
    let goals = finder_goals();
    // a far goal as a candidate: its level at a decision, a whole decision only
    let cause = FarGoal::of(&rows, &goals, FINDER_FAR[1]).unwrap();
    let d = rows.decision_games().iter().position(|g| *g == 9).unwrap() + 2;
    assert_eq!(cause.read(&Spot { decision: d as u32, option: None }), Ok(Reading::Value(((9 + 2) % 4) as i64)));
    assert!(cause.read(&Spot { decision: d as u32, option: Some(0) }).is_err() && cause.read(&Spot { decision: 1_000_000, option: None }).is_err());
    assert!(FarGoal::of(&rows, &goals, "a goal the log does not hold").is_err());
    assert_ne!(cause.key(), FarGoal::of(&rows, &goals, FINDER_FAR[2]).unwrap().key());
    // the gate's keep, its ledger a fresh file of the test
    let path = dir.join("gate_ledger.jsonl");
    let _ = std::fs::remove_file(&path);
    let profile: Profile<Spot> = profile_of(PROFILES.iter().find(|p| p.name == "core").unwrap()).unwrap();
    let mut keep = TheGateSays::new(&rows, &start, &goals, profile, GateLimits::default(), Ledger::open(&path).unwrap(), &l, "the fast test").unwrap();
    let choosing = keep.choosing().clone();
    assert_eq!((choosing.games.len(), choosing.games.iter().map(|g| g.positions.len()).sum::<usize>()), (GATE_HELD_GAMES, GATE_HELD_GAMES * GATE_PER));
    assert!(choosing.games.iter().all(|g| g.twin.is_none() && g.id.starts_with("game ")));
    assert_eq!(keep.measure().missing_labels(), 0);
    let found = find_goals(&rows, &start, &mut keep, &l, 2).unwrap();
    assert_eq!(found.goals, vec![FINDER_FAR[0].to_string(), FINDER_FAR[1].to_string()], "{:?}", found.steps);
    assert_eq!(found.steps.len(), 2, "{:?}", found.steps);
    let (s1, s2) = (&found.steps[0], &found.steps[1]);
    assert!(s1.goal == FINDER_FAR[1] && s1.kept && s1.said == "KEPT", "{s1:?}");
    assert!(s2.goal == FINDER_FAR[2] && !s2.kept && s2.said.contains("refused by the check `gain`") && s2.said.contains("no_gain"), "{s2:?}");
    assert_eq!(keep.measure().fitted(), 3, "the fit of the goals held with the cause is made once and read again in the second step");
    let verdicts: Vec<(&String, &Verdict, &Vec<cs_learn::gate::CheckAnswer>)> = keep.ledger().rows().iter().filter_map(|r| if let Row::Verdict { name, verdict, answers, .. } = r { Some((name, verdict, answers)) } else { None }).collect();
    assert_eq!(verdicts.len(), 2);
    assert_eq!((verdicts[0].0.as_str(), verdicts[0].1), (FINDER_FAR[1], &Verdict::Kept));
    assert!(matches!(verdicts[1].1, Verdict::Refused { check, reason, .. } if check == "gain" && reason == "no_gain"), "{:?}", verdicts[1].1);
    let gain = verdicts[0].2.iter().find(|a| a.check == "gain").unwrap();
    println!("OBS 88 S19 the gate's keep on the log made here: the cause, gain {}", gain.evidence);
    let e = &gain.evidence;
    assert!(e["e_value"].as_f64().unwrap() >= e["stream"]["threshold"].as_f64().unwrap() && e["newly_wrong"].as_u64() == Some(0) && e["worsened_by"].as_f64() == Some(0.0), "{e}");
    assert_eq!(e["units"].as_u64(), Some(GATE_HELD_GAMES as u64));
    // a log written before the stage: read for the fit as before; the measure refuses it and says why
    let old = dir.join("old_log.jsonl");
    let (text, memory) = finder_log(12, 6);
    std::fs::write(&old, text).unwrap();
    let old_rows = LogRows::read(&old, &Remembered::of_text(&memory), &FitKinds::default(), 8, &l).unwrap();
    assert!(old_rows.fit_on(&[0, 1], &l).is_ok() && find_goals(&old_rows, &start, &mut TheHeldOutFalls, &l, 2).is_ok());
    let refused = OwnOrderOnTheLog::new(&old_rows, &start, &l).err().expect("a log with no calculated balance is refused");
    println!("OBS 88 S19 a log written before the stage, asked of the measure: {refused}");
    assert!(refused.contains("`calculated`") && refused.contains("before plan 88 stage S19"), "{refused}");
    assert!(old_rows.given_up_by_engine(&found.model).is_err());
    assert!(OwnOrderOnTheLog::new(&rows, &["a goal the log does not hold".to_string()], &l).is_err());
}

/// PLAN 88 stage S19: `play` logs for every column the calculated balance of its move as the decision read it and once a decision the kind of `FIRSTS` in force
/// and the least worth; with the kind used the balance is the calculated one (here at least one column of the four positions is not 0: a move that takes or
/// gives up a unit), with the estimate alone it is 0 everywhere; the log is read back and the engine's own order read from it under the estimate the decisions
/// were made by puts first the move each decision chose.
#[test]
fn play_logs_the_calculated_balance_and_the_engine_order_reads_it() {
    let (k, corpus, _) = small();
    let (l, ws) = quick();
    let kept = small_kept();
    let dir = scratch("calculated");
    let hand = hand_goals(&k);
    let names = GoalSource::<R>::goals(&hand);
    let model = Arc::new(SpaceModel::nothing_with(kept.texts.clone(), names.clone(), goals(), readings()[0]));
    let (memory, _) = small_with_afters(&k, &corpus, 2);
    for (kind, name) in [(FIRSTS[0], "used.jsonl"), (FIRSTS[2], "alone.jsonl")] {
        let log = dir.join(name);
        play(&corpus, &make(), &kept, &hand, &model, 2, &log, &l, &ws, &Kinds { first: kind.into(), ..Kinds::default() }, 2, "test").unwrap();
        let mut calculated = vec![];
        for line in std::fs::read_to_string(&log).unwrap().lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!((v["first"].as_str(), v["least"].as_f64()), (Some(kind), Some(cs_learn::cycle::space::least_of(&k))), "{}", v["first"]);
            for c in v["columns"].as_array().unwrap() { calculated.push(c["calculated"].as_f64().unwrap_or_else(|| panic!("no calculated balance: {c}"))); }
        }
        println!("OBS 88 S19 play with `{kind}`: {} columns, the calculated balances not 0: {:?}", calculated.len(), calculated.iter().filter(|x| **x != 0.0).collect::<Vec<_>>());
        if kind == FIRSTS[2] { assert!(calculated.iter().all(|x| *x == 0.0)); } else { assert!(calculated.iter().any(|x| *x != 0.0)); }
        let rows = LogRows::read(&log, &memory, &FitKinds::default(), 1, &l).unwrap();
        assert_eq!(rows.firsts(), vec![kind.to_string()]);
        // under the estimate the decisions were made by, the engine's own order read from the log puts first the move each decision chose (on these four
        // positions every decision stopped by separation)
        let chosen: Vec<String> = std::fs::read_to_string(&log).unwrap().lines().map(|x| serde_json::from_str::<serde_json::Value>(x).unwrap()["chosen"].as_str().unwrap().to_string()).collect();
        let names_of: Vec<Vec<String>> = std::fs::read_to_string(&log).unwrap().lines().map(|x| serde_json::from_str::<serde_json::Value>(x).unwrap()["moves"].as_array().unwrap().iter().map(|m| m.as_str().unwrap().to_string()).collect()).collect();
        let first: Vec<String> = rows.first_by_engine(&model).unwrap().iter().zip(&names_of).map(|(j, names)| names[j.unwrap()].clone()).collect();
        assert_eq!(first, chosen, "with `{kind}`");
        let given = rows.given_up_by_engine(&rows.fit_on(&[0], &l).unwrap().0).unwrap();
        assert_eq!(given.len(), 4);
        // the positions after the moves past the first three are not held, so no decision has every move labelled
        assert!(given.iter().all(|x| x.is_none()) && rows.labelled().iter().all(|x| !x));
    }
}

/// PLAN 88 stage S17: THE SELECTION on the log made here (`finder_log`, 12 games of 6 decisions, the first 8 fitted, the last 4 held out). Started from the goal
/// held at the start, the cause lowers the fitted loss most and the held-out expected score given up falls with it: kept; then the noise is the only candidate
/// left, and with the cause held the estimate already puts the best move first in every held-out decision, so the given up does not fall: not kept, and the
/// selection ends. The fit on a subset with every far goal in the log's order gives the weights of the stage `fit`; an estimate that reads a far goal the log does
/// not hold is refused; with no game held out the finder cannot decide its stop and says so.
#[test]
fn the_finder_keeps_the_cause_and_not_the_noise() {
    let l = CycleLimits::default();
    let dir = scratch("finder");
    let log = dir.join("log.jsonl");
    let (text, memory) = finder_log(12, 6);
    std::fs::write(&log, text).unwrap();
    let teacher = Remembered::of_text(&memory);
    let rows = LogRows::read(&log, &teacher, &FitKinds::default(), 8, &l).unwrap();
    assert_eq!((rows.far.clone(), rows.held_out), (FINDER_FAR.map(String::from).to_vec(), 24));
    // with every far goal in the log's order, the weights of the stage fit
    let (all, c) = rows.fit_on(&[0, 1, 2], &l).unwrap();
    let (by_fit, by_fit_c) = fit(&log, &teacher, &FitKinds::default(), 8, &dir.join("fit.txt"), &l, "test").unwrap();
    assert_eq!((all.w.clone(), all.far.clone(), c.rows, c.positions), (by_fit.w, by_fit.far, by_fit_c.rows, by_fit_c.positions));
    assert_eq!((c.rows, c.positions, c.held_out), (8 * 6 * 4, 8 * 6, 24));
    // the selection
    let found = find_goals(&rows, &[FINDER_FAR[0].to_string()], &mut TheHeldOutFalls, &l, 2).unwrap();
    assert_eq!(found.goals, vec![FINDER_FAR[0].to_string(), FINDER_FAR[1].to_string()], "{:?}", found.steps);
    assert_eq!(found.steps.len(), 2, "{:?}", found.steps);
    let (s1, s2) = (&found.steps[0], &found.steps[1]);
    assert!(s1.goal == FINDER_FAR[1] && s1.kept && s1.candidates == 2 && s1.loss_after < s1.loss_before && s1.held_after < s1.held_before, "{s1:?}");
    assert!(s1.held_after.abs() < 1e-12, "with the cause the best move is put first in every held-out decision: {s1:?}");
    assert!(s2.goal == FINDER_FAR[2] && !s2.kept && s2.candidates == 1 && s2.held_after >= s2.held_before, "{s2:?}");
    assert_eq!(found.model.far, found.goals);
    // the given up is measured at every decision, the fitted games and the held-out apart
    let [fitted, held] = rows.given_up(&found.model).unwrap();
    assert_eq!((fitted.measured, fitted.missing, held.measured, held.missing), (48, 0, 24, 0));
    let stranger = SpaceModel::nothing_with(vec![], vec!["a goal the log does not hold".into()], goals(), readings()[0]);
    assert!(rows.given_up(&stranger).is_err());
    assert!(find_goals(&rows, &["a goal the log does not hold".to_string()], &mut TheHeldOutFalls, &l, 2).is_err());
    // with no game held out, no stop can be decided
    let none_held = LogRows::read(&log, &teacher, &FitKinds::default(), 12, &l).unwrap();
    assert!(find_goals(&none_held, &[FINDER_FAR[0].to_string()], &mut TheHeldOutFalls, &l, 2).is_err());
}

/// PLAN 88 stage S21: A MADE-UP PLAYER BEHIND THE DOOR OF A MATCH (no outside program, no game played). Our seat wins every opening where the estimate reads the
/// far goal `wins_with`; otherwise it loses where the seed is even and the game is stopped unended where it is odd. Every asking is recorded: the estimate's far
/// goals, the goals named in the goals file handed, the openings.
struct MadeUpMatch { wins_with: &'static str, calls: Mutex<Vec<(Vec<String>, Vec<String>, Vec<Opening>)>> }
impl PlaysOpenings for MadeUpMatch {
    fn card(&self) -> String { format!("a made-up player of the fast test: our seat wins where the estimate reads `{}`; else it loses at an even seed and the game is not ended at an odd one", self.wins_with) }
    fn play(&self, asked: &MatchAsked) -> Result<MatchPlayed, String> {
        let names: Vec<String> = asked.goals["goals"].as_array().ok_or("the goals file has no array `goals`")?.iter().map(|g| g["name"].as_str().unwrap_or("?").to_string()).collect();
        self.calls.lock().unwrap().push((asked.model.far.clone(), names, asked.openings.to_vec()));
        let wins = asked.model.far.iter().any(|f| f == self.wins_with);
        let games = asked.openings.iter().map(|o| {
            let ours = |a: i64, b: i64| { let mut v = vec![b; SEATS]; v[o.seat] = a; Some(v) };
            OpeningPlayed { outcome: if wins { ours(100, 0) } else if o.seed % 2 == 0 { ours(0, 100) } else { None }, plies: 40 }
        }).collect();
        Ok(MatchPlayed { games, decisions: 20 * asked.openings.len() as u64, positions: 1000 * asked.openings.len() as u64 })
    }
}

/// the openings of the fast test of the paired games (each played from both seats)
const PAIRED_OPENINGS: u64 = 30;

/// PLAN 88 stage S21 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (b) `PairedGames`): THE MEASURE OF
/// PAIRED GAMES with a made-up player behind its door (`MadeUpMatch`), on the log made for the finder (its fitting games fitted; nothing replayed). (i) The
/// choosing set is each seed from both seats, a gate game a position, and a game and its twin are ONE counting unit; a seed named twice or none is refused. (ii)
/// The score of a game for a seat: won 1, lost 0, drawn or not ended 1/2. (iii) A far goal read at openings keeps the log's goal's name, key and what it rests
/// on, reads our count less theirs (the twin reads the negation), errs at an opening it was not made for, and with no random ply every opening is the start,
/// where the count is the same for both sides. (iv) Under `core`, THE SUBJECT THAT WINS MORE (`the cause`, with which our seat wins every game) is kept, and THE
/// SUBJECT THAT CHANGES NOTHING (`the noise`) is refused by `gain` for no gain. (v) BOTH ASSEMBLIES ARE PLAYED ON THE SAME OPENINGS, every opening of the set from
/// both seats, each with a goals file of exactly its estimate's far goals; EACH ASSEMBLY IS PLAYED ONCE: three askings of the door for the two judgings (the
/// assembly of the goals held alone is read from the memory the second time), none for grading again.
#[test]
fn paired_games_pair_the_twins_play_each_assembly_once_on_the_same_openings_and_keep_only_the_subject_that_wins_more() {
    let (l, pl) = (CycleLimits::default(), PairedLimits::default());
    let dir = scratch("paired");
    let log = dir.join("log.jsonl");
    let (text, memory) = finder_log_with(GATE_FIT_GAMES + 2, GATE_PER, true);
    std::fs::write(&log, text).unwrap();
    let rows = LogRows::read(&log, &Remembered::of_text(&memory), &FitKinds::default(), GATE_FIT_GAMES, &l).unwrap();
    let start = vec![FINDER_FAR[0].to_string()];
    let goals = finder_goals();
    let door = MadeUpMatch { wins_with: FINDER_FAR[1], calls: Mutex::new(vec![]) };
    let measure = PairedGames::new(&rows, &start, &goals, &door, &l, &pl).unwrap();
    assert!(PairedGames::new(&rows, &["a goal the log does not hold".to_string()], &goals, &door, &l, &pl).is_err());
    // (i) the choosing set: twins are one unit
    let seeds: Vec<u64> = (0..PAIRED_OPENINGS).map(|j| 88_000 + j).collect();
    let choosing = measure.choosing(&seeds).unwrap();
    let n = PAIRED_OPENINGS as usize;
    assert_eq!(choosing.games.len(), 2 * n);
    assert!(choosing.games.iter().all(|g| g.positions.len() == 1 && g.id == g.positions[0].id()));
    assert!(choosing.games.iter().all(|g| { let o = g.positions[0]; g.twin.as_deref() == Some(Opening { seed: o.seed, seat: 1 - o.seat }.id().as_str()) }));
    assert_eq!(units_of(&choosing.games), (0..n).flat_map(|u| [u, u]).collect::<Vec<_>>(), "a game and its twin are one counting unit");
    assert!(measure.choosing(&[1, 2, 1]).is_err() && measure.choosing(&[]).is_err());
    // (ii) the score of a game for a seat
    assert_eq!([score_of(&Some(vec![100, 0]), 0), score_of(&Some(vec![100, 0]), 1), score_of(&Some(vec![50, 50]), 1), score_of(&None, 0)].map(Result::unwrap), [1.0, 0.0, 0.5, 0.5]);
    assert!(score_of(&Some(vec![100]), 0).is_err() && score_of(&Some(vec![100, 0]), 2).is_err());
    // (iii) a far goal read at openings
    let k = kit();
    let openings: Vec<Opening> = choosing.games.iter().map(|g| g.positions[0]).collect();
    let at = |name: &str, pl: &PairedLimits| FarGoalAtOpenings::of(&FarGoal::of(&rows, &goals, name).unwrap(), &goals, &k, &openings, pl).unwrap();
    let (cause, noise) = (at(FINDER_FAR[1], &pl), at(FINDER_FAR[2], &pl));
    let in_log = FarGoal::of(&rows, &goals, FINDER_FAR[1]).unwrap();
    assert_eq!((cause.name(), cause.key(), cause.rests_on()), (Candidate::<Spot>::name(&in_log), Candidate::<Spot>::key(&in_log), Candidate::<Spot>::rests_on(&in_log)));
    let level = |o: Opening| match cause.read(&o).unwrap() { Reading::Absent => 0, Reading::Value(v) => v };
    assert!(seeds.iter().all(|s| level(Opening { seed: *s, seat: 0 }) == -level(Opening { seed: *s, seat: 1 })), "ours less theirs: the twin reads the negation");
    println!("OBS 88 S21 the cause (the count `may_move`) read at the openings for the first seat: {:?}", seeds.iter().map(|s| level(Opening { seed: *s, seat: 0 })).collect::<Vec<_>>());
    assert!(seeds.iter().filter(|s| level(Opening { seed: **s, seat: 0 }) != 0).count() > 1);
    assert!(cause.read(&Opening { seed: 1, seat: 0 }).is_err());
    let at_start = at(FINDER_FAR[1], &PairedLimits { random_plies: 0 });
    assert!(openings.iter().all(|o| at_start.read(o) == Ok(Reading::Absent)), "with no random ply every opening is the start");
    // (iv) and (v): the gate under `core`
    let profile: Profile<Opening> = profile_of(PROFILES.iter().find(|p| p.name == "core").unwrap()).unwrap();
    let path = dir.join("gate_ledger.jsonl");
    let _ = std::fs::remove_file(&path);
    let mut ledger = Ledger::open(&path).unwrap();
    let kept = judge(&cause, &[], &choosing, &measure, &profile, &GateLimits::default(), &mut ledger, "the fast test, the cause").unwrap();
    assert_eq!(kept, Verdict::Kept);
    let calls = door.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2, "the gain grades the goals held and then the goals held with the subject, each played once");
    assert_eq!((calls[0].0.clone(), calls[1].0.clone()), (start.clone(), vec![FINDER_FAR[0].to_string(), FINDER_FAR[1].to_string()]));
    // the check feeds the units in its own order (by the hash of their ids), the same for both gradings
    assert_eq!(calls[0].2, calls[1].2, "both assemblies are played on the same openings and seats, in the same order");
    for (far, named, played) in &calls {
        assert_eq!(far, named, "the goals file handed holds exactly the estimate's far goals");
        let mut sorted = played.clone();
        sorted.sort();
        assert_eq!(sorted, openings, "every opening of the set, from both seats, once");
    }
    let refused = judge(&noise, &[], &choosing, &measure, &profile, &GateLimits::default(), &mut ledger, "the fast test, the noise").unwrap();
    assert!(matches!(&refused, Verdict::Refused { check, reason, .. } if check == "gain" && reason == "no_gain"), "{refused:?}");
    assert_eq!(door.calls.lock().unwrap().len(), 3, "the assembly of the goals held alone is read from the memory");
    measure.grade(&[], &choosing.games, 0).unwrap();
    measure.grade(&[&cause], &choosing.games[..4], 7).unwrap();
    assert_eq!(door.calls.lock().unwrap().len(), 3, "grading again plays nothing");
    let gain = ledger.rows().iter().find_map(|r| if let Row::Verdict { verdict: Verdict::Kept, answers, .. } = r { answers.iter().find(|a| a.check == "gain").cloned() } else { None }).unwrap();
    println!("OBS 88 S21 the paired games with a made-up player: the cause, gain {}", gain.evidence);
    assert!(gain.evidence["units"].as_u64() == Some(PAIRED_OPENINGS) && gain.evidence["newly_wrong"].as_u64() == Some(0), "{}", gain.evidence);
    // what the measure records of each assembly: the goals held alone lose the even seeds and leave the odd ones unended; with the cause every game is won
    let a = measure.assemblies();
    assert_eq!(a.len(), 3);
    assert_eq!((a[0].games, a[0].won, a[0].drawn, a[0].not_ended, a[0].lost, a[0].score, a[0].calls), (2 * n, 0, 0, n, n, 0.25, 1));
    assert_eq!((a[1].games, a[1].won, a[1].score, a[1].goals.len(), a[1].decisions), (2 * n, 2 * n, 1.0, 2, 40 * PAIRED_OPENINGS));
    assert_eq!((a[2].goals.clone(), a[2].score), (vec![FINDER_FAR[0].to_string(), FINDER_FAR[2].to_string()], 0.25));
}

// ---------------------------------------------------------------------------------------------------------------------------------------- the harness

/// PLAN 88 stage S2c: THE RELATIONS OF THE FACT LANGUAGE THAT ARE ANSWERS OF A SEARCH OR OF THE RULES (plan 84: whether a side can keep, can force, threatens, can
/// win, has one reply, has won). A kept fact whose text holds one of them is such an answer; the others are THE KEPT FACTS OF THE BOARD (`SP_FACTS=board`). Words
/// of the fact language, held here in the harness, not in the learning.
const ANSWERS_OF_SEARCH_OR_RULES: [&str; 6] = ["can_keep", "can_force", "threatens", "can_win", "one_reply", "won("];
/// Is a kept fact's text one of the facts of the board (it holds none of `ANSWERS_OF_SEARCH_OR_RULES`).
fn of_the_board(text: &str) -> bool { !ANSWERS_OF_SEARCH_OR_RULES.iter().any(|r| text.contains(r)) }
/// The kept facts of the board alone, with the same definitions in force.
fn board_facts(kept: &KeptFacts) -> KeptFacts {
    let bodies = kept.bodies.iter().zip(&kept.texts).filter(|(_, t)| of_the_board(t)).map(|(b, _)| b.clone()).collect();
    KeptFacts::new(bodies, kept.defs.clone(), kept.fuse)
}

/// THE KINDS OF THE ASSEMBLY BY NAME FROM THE ENVIRONMENT, read alike by `the_crank` and `the_games`: `SP_STAKE` (a name of `STAKES`), `SP_GOAL` (the near goal,
/// `GOAL_KEEPS` or `GOAL_TAKES`), `SP_THREATS` (a name of `THREATS`), `SP_UNREAD` (a name of `UNREAD`, plan 88, the repair of the unread column); the kind used
/// of each where not given. A name that is no kind is refused here, before anything runs.
fn kinds_of_env() -> Kinds {
    let used = Kinds::default();
    let by_name = |var: &str, used: &str, names: &[&str]| -> String {
        let x = std::env::var(var).unwrap_or_else(|_| used.to_string());
        assert!(names.contains(&x.as_str()), "{var}: no kind `{x}` (the kinds: {names:?})");
        x
    };
    Kinds {
        stake: by_name("SP_STAKE", &used.stake, &STAKES),
        goal: by_name("SP_GOAL", &used.goal, &[GOAL_KEEPS, GOAL_TAKES]),
        threats: by_name("SP_THREATS", &used.threats, &THREATS),
        unread: by_name("SP_UNREAD", &used.unread, &UNREAD),
        first: by_name("SP_FIRST", &used.first, &FIRSTS),
        level_order: by_name("SP_LEVEL_ORDER", &used.level_order, &cs_learn::cycle::space::LEVEL_ORDERS),
        level_set: by_name("SP_LEVEL_SET", &used.level_set, &cs_learn::cycle::space::LEVEL_SETS),
    }
}

/// THE CRANK (see the head of this file): seed (in the first round), then play, compare, fit, round after round, each round reading the estimate the one
/// before wrote. Files in `SP_OUT`: `estimate_<r>.txt` (0 the seed's), `log_<r>.jsonl`; plan 88 stage S2c: `estimate_0_board.txt`, the seed on the kept facts of
/// the board alone with the far goals, which `compare` sets beside the others as a reference point.
#[test]
#[ignore]
fn the_crank() {
    let t_all = Instant::now();
    // `SP_LEFT`: the positions a side has for a game (the cycle's limit `space_left`, INVENTED; its default where not given)
    let l = CycleLimits { space_left: env_u("SP_LEFT", CycleLimits::default().space_left), ..CycleLimits::default() };
    // `SP_ITEMS`: the items a table may hold; `SP_LINE_MOVES`: the own moves of a line (the working space's limits `items` and `line_moves`, INVENTED; their defaults where not given)
    let ws = WsLimits { items: env_u("SP_ITEMS", WsLimits::default().items as u64) as usize, line_moves: env_u("SP_LINE_MOVES", WsLimits::default().line_moves as u64) as u32, ..WsLimits::default() };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let labels = PathBuf::from(std::env::var("SP_LABELS").expect("SP_LABELS"));
    let games = env_u("SP_GAMES", 5) as usize;
    // the first `fit_games` games are read by `seed` and `fit`; the rest of `games` are held out of the fit, and `compare` prints them apart
    let fit_games = env_u("SP_FIT_GAMES", games as u64) as usize;
    let rounds = env_u("SP_ROUNDS", 1) as usize;
    let stages: Vec<String> = std::env::var("SP_STAGES").unwrap_or_else(|_| "seed,play,compare,fit".into()).split(',').map(|x| x.trim().to_string()).collect();
    for s in &stages { assert!(["seed", "play", "compare", "fit"].contains(&s.as_str()), "SP_STAGES: no stage `{s}`"); }
    let has = |s: &str| stages.iter().any(|x| x == s);
    let out = std::env::var("SP_OUT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/experiments/space_88"));
    let memory = std::env::var("SP_MEMORY").map(PathBuf::from).unwrap_or_else(|_| labels.with_file_name(format!("line_memory_depth{}.tsv", l.line_teacher_depth)));
    std::fs::create_dir_all(&out).unwrap();
    // the ledger is opened from a copy: `Ledger::open` opens its file to append
    let ledger = out.join("ledger_read.jsonl");
    std::fs::copy(std::env::var("SP_LEDGER").expect("SP_LEDGER"), &ledger).unwrap();

    let t = Instant::now();
    let text: String = std::fs::read_to_string(&labels).unwrap().lines().take(games).map(|x| format!("{x}\n")).collect();
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, &text);
    let kept_all = kept_of(&ledger, &l);
    // PLAN 88 stage S2c: `SP_FACTS=all|board`, which fact columns the estimates of the run have; with `board` the seed, the play and so the fit read only the kept
    // facts of the board
    let which_facts = std::env::var("SP_FACTS").unwrap_or_else(|_| "all".into());
    assert!(["all", "board"].contains(&which_facts.as_str()), "SP_FACTS: `all` or `board`, not `{which_facts}`");
    let board = board_facts(&kept_all);
    let kept = if which_facts == "board" { board_facts(&kept_all) } else { KeptFacts::new(kept_all.bodies.clone(), kept_all.defs.clone(), kept_all.fuse) };
    // LABELS ON DEMAND (Kaveh 2026-12-16): the teacher answers from its memory and asks the outside program where the memory does not hold a position, then remembers.
    // The memory of the run is a file in `SP_OUT`, begun as a copy of `SP_MEMORY`, so the file of an earlier plan is never written. `SP_TEACHER=memory` never asks.
    let own = out.join(format!("teacher_memory_depth{}.tsv", l.line_teacher_depth));
    if !own.exists() { if memory.exists() { std::fs::copy(&memory, &own).unwrap(); } }
    let engine; let read_only;
    let teacher: &dyn ByText = if std::env::var("SP_TEACHER").map(|x| x == "memory").unwrap_or(false) { read_only = Remembered::open(&own).unwrap(); &read_only }
        else { engine = OutsideEngine::open("stockfish", &own, l.line_teacher_depth, l.line_teacher_lines, l.line_end_score); &*engine };
    println!("OBS 88 crank: {} games read, {} positions of them in the corpus; {} kept facts; the teacher's memory holds {} positions; stages {}; rounds {rounds}; {threads} threads; read in {:.1} s",
        n.games, n.decisions, kept.texts.len(), teacher.held(), stages.join(","), t.elapsed().as_secs_f64());
    println!("OBS 88 crank: the games numbered below {fit_games} are read by the seed and the fit; the games numbered {fit_games} to {} are held out of the fit", n.games.saturating_sub(1));
    for (i, f) in kept_all.texts.iter().enumerate() {
        println!("OBS 88 crank: kept fact {}: `{f}` -- {}", i + 1, if of_the_board(f) { "OF THE BOARD" } else { "an answer of a search or of the rules" });
    }
    println!("OBS 88 crank: the kept facts, by the relations {:?} in their text: {} of the board, {} answers of a search or of the rules; SP_FACTS={which_facts}: the estimates of the run have {} fact columns",
        ANSWERS_OF_SEARCH_OR_RULES, board.texts.len(), kept_all.texts.len() - board.texts.len(), kept.texts.len());
    // the kinds of the fit, by name (the ones used by default)
    let by_name = |var: &str, used: &str| std::env::var(var).unwrap_or_else(|_| used.to_string());
    let fit_kinds = FitKinds {
        reading: { let x = by_name("SP_READING", readings()[0].name()); reading_of(&x).unwrap_or_else(|| panic!("SP_READING: no kind `{x}`")) },
        target: { let x = by_name("SP_TARGET", targets()[0].name()); target_of(&x).unwrap_or_else(|| panic!("SP_TARGET: no kind `{x}`")) },
        list: { let x = by_name("SP_LIST", fitted_lists()[0].name()); fitted_list_of(&x).unwrap_or_else(|| panic!("SP_LIST: no kind `{x}`")) },
        // plan 88 stage S2b: how a far goal is read for a move, read by the seed and the fit
        far: { let x = by_name("SP_FAR", far_readings()[0].name()); far_reading_of(&x).unwrap_or_else(|| panic!("SP_FAR: no kind `{x}`")) },
        // plan 88 stage S2c: the way the weights are fitted, read by the seed and the fit
        fitting: { let x = by_name("SP_FITTING", fittings()[0].name()); fitting_of(&x).unwrap_or_else(|| panic!("SP_FITTING: no kind `{x}`")) },
    };
    println!("OBS 88 crank: the fit's kinds: the target `{}`, the list `{}`, the reading of a column `{}`, the reading of a far goal `{}`, the fitting `{}` (SP_FITTING)", fit_kinds.target.name(), fit_kinds.list.name(), fit_kinds.reading.name(), fit_kinds.far.name(), fit_kinds.fitting.name());
    // THE FAR GOALS (plan 88 stage S2): `SP_GOALS` a goals file (by default the hand list of the game's given data), or `none` for the kind kept
    let goals_file = std::env::var("SP_GOALS").unwrap_or_else(|_| given("goals_hand.json").display().to_string());
    let source: Arc<dyn GoalSource<R>> = if goals_file == "none" { Arc::new(NoGoals) } else { Arc::new(HandGoals::read(Path::new(&goals_file), &k.game).unwrap()) };
    let far_names = source.goals();
    println!("OBS 88 crank: the far goals by the kind `{}` (SP_GOALS {goals_file}): {} goals: {}", source.name(), far_names.len(), far_names.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", "));
    if let Some(first) = corpus.games.first().map(|sp| &corpus.decisions[sp.from].state) {
        let roles = k.game.roles();
        for side in 0..roles.len() {
            for x in goal_lines(&*source, &k, first, side) { println!("OBS 88 crank: the far goals at the first position of the first game (ply {}), for the side {side} ({}): {x}", corpus.decisions[corpus.games[0].from].ply, roles[side]); }
        }
    }
    // the estimate of the facts alone, which `compare` sets beside the controller's move: the seed's (with the far columns where the source has goals)
    let facts_alone_file = out.join("estimate_0.txt");
    // plan 88 stage S2c: the estimate of the kept facts of the board alone with the far goals, a reference point of `compare`: with `SP_FACTS=board` the seed's
    // own, else a seed of its own
    let board_file = if which_facts == "board" { facts_alone_file.clone() } else { out.join("estimate_0_board.txt") };

    for r in 1..=rounds {
        let tag = format!("crank round {r}");
        let (before, log, after) = (out.join(format!("estimate_{}.txt", r - 1)), out.join(format!("log_{r}.jsonl")), out.join(format!("estimate_{r}.txt")));
        if has("seed") && r == 1 {
            // every position of the games the seed reads, and the position after each of their moves, asked on all cores before the seed reads the answers
            let t = Instant::now();
            let texts = asks_of_corpus(&corpus, &make(), fit_games, threads);
            let made = t.elapsed().as_secs_f64();
            let (n, sec) = ask_all(teacher, &texts, threads);
            println!("OBS 88 {tag} the teacher on demand before the seed: {n} positions asked (each position of the games read and the position after each of its moves, once each; made in {made:.1} s), its memory now holds {}; {sec:.1} s wall on {threads} threads", teacher.held());
            let (m, _) = seed(&corpus, &make(), &kept, &*source, teacher, &fit_kinds, fit_games, &before, &l, threads, &tag).unwrap();
            for x in m.lines() { println!("OBS 88 {tag} the seed's estimate: {x}"); }
            if board_file != facts_alone_file {
                let (m, _) = seed(&corpus, &make(), &board, &*source, teacher, &fit_kinds, fit_games, &board_file, &l, threads, &format!("{tag} (the kept facts of the board alone)")).unwrap();
                for x in m.lines() { println!("OBS 88 {tag} the seed's estimate of the kept facts of the board alone with the far goals: {x}"); }
            }
        }
        if has("play") {
            let model = Arc::new(SpaceModel::read(&before).unwrap());
            let kinds = kinds_of_env();
            println!("OBS 88 {tag} the stake of an item is got by the kind `{}`; an end of the game is worth {} there (`top`: 1 and every unit of the start position); the worths of the kinds of unit: {:?}", kinds.stake, cs_learn::cycle::space::top_worth(&k), { let mut w: Vec<_> = k.worth.as_ref().map(|t| t.iter().map(|(a, b)| format!("{a} {b}")).collect()).unwrap_or_default(); w.sort(); w });
            println!("OBS 88 {tag} the near goal of the producers by order is the kind `{}`; the other side's threats are looked for by the kind `{}` (SP_THREATS); an unread column holds by the kind `{}` (SP_UNREAD); the estimate read by play reads its far goals as `{}`", kinds.goal, kinds.threats, kinds.unread, model.far_reading);
            play(&corpus, &make(), &kept, &*source, &model, games, &log, &l, &ws, &kinds, threads, &tag).unwrap();
        }
        if has("compare") || has("fit") {
            // every logged position and the position after each of its moves (LABELS FOR EVERY MOVE, ON DEMAND), asked on all cores before `compare` and `fit`
            let texts = asks_of_log(&log).unwrap();
            let (n, sec) = ask_all(teacher, &texts, threads);
            println!("OBS 88 {tag} the teacher on demand for the log: {n} positions asked (each logged position and the position after each of its moves, once each), its memory now holds {}; {sec:.1} s wall on {threads} threads", teacher.held());
        }
        if has("compare") {
            let facts_alone = SpaceModel::read(&facts_alone_file).unwrap();
            println!("OBS 88 {tag} compare: {} is read by the estimate {}", if facts_alone.far.is_empty() { "the move of the facts alone" } else { "the move of the facts and the far goals alone" }, facts_alone_file.display());
            let board_model = board_file.exists().then(|| SpaceModel::read(&board_file).unwrap());
            let others: Vec<(&str, &SpaceModel)> = board_model.iter().map(|m| ("the kept facts of the board alone with the far goals", m)).collect();
            if board_model.is_none() { println!("OBS 88 {tag} compare: no estimate of the kept facts of the board alone at {} (it is made by the stage seed)", board_file.display()); }
            compare(&corpus, &k, &log, teacher, &facts_alone, &others, fit_games, &l, &tag).unwrap();
        }
        if has("fit") {
            println!("OBS 88 {tag} the columns of what stands are read by the kind `{}` from the list `{}`; the target `{}`", fit_kinds.reading.name(), fit_kinds.list.name(), fit_kinds.target.name());
            let (m, _) = fit(&log, teacher, &fit_kinds, fit_games, &after, &l, &tag).unwrap();
            for x in m.lines() { println!("OBS 88 {tag} the fitted estimate: {x}"); }
        }
    }
    println!("OBS 88 crank: {:.1} s in all", t_all.elapsed().as_secs_f64());
}

/// THE FINDER OF FAR GOALS (plan 88 stage S17; SYSTEM_SPEC 11, the block "The finder of far goals"; ignored), driven by the environment as `the_crank` is:
/// `SP_LABELS`, `SP_MEMORY`, `SP_LEDGER`, `SP_GAMES` (5), `SP_FIT_GAMES` (the first so many games are fitted, the rest held out; it must be below `SP_GAMES`, for
/// the stop is decided on the games held out), `SP_FACTS`, `SP_LEFT`, `SP_ITEMS`, `SP_LINE_MOVES`, `SP_OUT` (as the crank), `SP_TEACHER=memory`, and the
/// assembly's kinds as the crank reads them (`kinds_of_env`); the fit's kinds are the ones used. In order, each stage timed: THE CANDIDATES written
/// (`candidate_goals` over the game's kinds of unit, `goals_candidates.json`) and read as the source of goals; the teacher asked on all cores for the positions
/// the seed reads; THE SEED with every candidate as a far column (`estimate_candidates.txt`); THE PLAY of the games once with that estimate and that source
/// (`log_candidates.jsonl`), as the crank's first round; the teacher asked for the log; THE LOG READ ONCE (`LogRows`); THE SELECTION (`find_goals`, from the
/// balance of worth, its fits on all cores); THE GOALS FOUND written as `goals_found.json` and read back as a goals file. Last, THE TEST OF IT (SYSTEM_SPEC 11):
/// for each goal of the hand list, whether a candidate has its count and kinds, and whether that candidate was found and at which step.
/// PLAN 88 stage S19, THE FINDER'S STOP (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games"): `SP_KEEP` names the kind of
/// the door `Keep`: `held-out` (the default, the kind kept, `TheHeldOutFalls`) or `gate` (`TheGateSays` under the profile `core` with the gate's default limits and
/// the measure `OwnOrderOnTheLog` over the log, its ledger `gate_ledger.jsonl` in `SP_OUT`, which must not hold an earlier run's verdicts); with `gate` every
/// verdict row and each check's answer with its evidence are printed as lines `OBS 88 finder the gate`. The log must be one `play` wrote since stage S19.
#[test]
#[ignore]
fn the_finder() {
    use cs_game::placed::Placed;
    let t_all = Instant::now();
    let l = CycleLimits { space_left: env_u("SP_LEFT", CycleLimits::default().space_left), ..CycleLimits::default() };
    let ws = WsLimits { items: env_u("SP_ITEMS", WsLimits::default().items as u64) as usize, line_moves: env_u("SP_LINE_MOVES", WsLimits::default().line_moves as u64) as u32, ..WsLimits::default() };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let labels = PathBuf::from(std::env::var("SP_LABELS").expect("SP_LABELS"));
    let games = env_u("SP_GAMES", 5) as usize;
    let fit_games = env_u("SP_FIT_GAMES", games as u64) as usize;
    assert!(fit_games < games, "SP_FIT_GAMES ({fit_games}) must be below SP_GAMES ({games}): the finder decides its stop on the games held out");
    let out = std::env::var("SP_OUT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/experiments/space_88"));
    let memory = std::env::var("SP_MEMORY").map(PathBuf::from).unwrap_or_else(|_| labels.with_file_name(format!("line_memory_depth{}.tsv", l.line_teacher_depth)));
    std::fs::create_dir_all(&out).unwrap();
    // PLAN 88 stage S19: THE FINDER'S STOP, `SP_KEEP` (`held-out`, the kind kept and the default; `gate`, the gate's keep, its ledger `gate_ledger.jsonl` in
    // `SP_OUT` and nowhere else). The gate does not judge a key again on the same terms (the decision is final), so a ledger left by an earlier run is refused
    // here, before anything runs.
    let which_keep = std::env::var("SP_KEEP").unwrap_or_else(|_| "held-out".into());
    assert!(["held-out", "gate"].contains(&which_keep.as_str()), "SP_KEEP: `held-out` or `gate`, not `{which_keep}`");
    let gate_ledger = out.join("gate_ledger.jsonl");
    if which_keep == "gate" {
        assert!(std::fs::metadata(&gate_ledger).map_or(true, |m| m.len() == 0), "SP_KEEP=gate: {} holds the verdicts of an earlier run, and the gate does not judge a far goal again on the same terms (the decision is final); move it away or name another SP_OUT", gate_ledger.display());
    }
    let ledger = out.join("ledger_read.jsonl");
    std::fs::copy(std::env::var("SP_LEDGER").expect("SP_LEDGER"), &ledger).unwrap();

    // THE INPUTS, as the crank reads them
    let t = Instant::now();
    let text: String = std::fs::read_to_string(&labels).unwrap().lines().take(games).map(|x| format!("{x}\n")).collect();
    let k = kit();
    let (corpus, n) = Corpus::read(&k.game, &text);
    let kept_all = kept_of(&ledger, &l);
    let which_facts = std::env::var("SP_FACTS").unwrap_or_else(|_| "all".into());
    assert!(["all", "board"].contains(&which_facts.as_str()), "SP_FACTS: `all` or `board`, not `{which_facts}`");
    let kept = if which_facts == "board" { board_facts(&kept_all) } else { KeptFacts::new(kept_all.bodies.clone(), kept_all.defs.clone(), kept_all.fuse) };
    let own = out.join(format!("teacher_memory_depth{}.tsv", l.line_teacher_depth));
    if !own.exists() && memory.exists() { std::fs::copy(&memory, &own).unwrap(); }
    let engine; let read_only;
    let teacher: &dyn ByText = if std::env::var("SP_TEACHER").map(|x| x == "memory").unwrap_or(false) { read_only = Remembered::open(&own).unwrap(); &read_only }
        else { engine = OutsideEngine::open("stockfish", &own, l.line_teacher_depth, l.line_teacher_lines, l.line_end_score); &*engine };
    println!("OBS 88 finder: {} games read, {} positions of them in the corpus; the games numbered below {fit_games} are fitted, the games numbered {fit_games} to {} held out; SP_FACTS={which_facts}: {} kept facts; the teacher's memory holds {} positions; {threads} threads; read in {:.2} s",
        n.games, n.decisions, n.games.saturating_sub(1), kept.texts.len(), teacher.held(), t.elapsed().as_secs_f64());

    // THE CANDIDATES
    let t = Instant::now();
    let kinds_of_unit = k.game.kind_names();
    let candidates = candidate_goals(&kinds_of_unit);
    let candidates_file = out.join("goals_candidates.json");
    std::fs::write(&candidates_file, serde_json::to_string_pretty(&candidates).unwrap()).unwrap();
    let source = HandGoals::read(&candidates_file, &k.game).unwrap();
    let names = GoalSource::<R>::goals(&source);
    println!("OBS 88 finder candidates: {} goals from the count kinds that read no list of places and the game's {} kinds of unit ({}): {}; written {}; {:.2} s",
        names.len(), kinds_of_unit.len(), kinds_of_unit.join(", "), names.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", "), candidates_file.display(), t.elapsed().as_secs_f64());

    // THE SEED with every candidate as a far column, as the crank's first round
    let t = Instant::now();
    let texts = asks_of_corpus(&corpus, &make(), fit_games, threads);
    let (asked, sec) = ask_all(teacher, &texts, threads);
    println!("OBS 88 finder the teacher on demand before the seed: {asked} positions asked, its memory now holds {}; {sec:.1} s wall on {threads} threads; {:.2} s for the stage", teacher.held(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let estimate = out.join("estimate_candidates.txt");
    let (m0, _) = seed(&corpus, &make(), &kept, &source, teacher, &FitKinds::default(), fit_games, &estimate, &l, threads, "finder").unwrap();
    println!("OBS 88 finder the seed: {} far columns; {:.2} s for the stage", m0.far.len(), t.elapsed().as_secs_f64());

    // THE PLAY of the games once, with that estimate and the candidates as the source
    let t = Instant::now();
    let kinds = kinds_of_env();
    let log = out.join("log_candidates.jsonl");
    let pc = play(&corpus, &make(), &kept, &source, &Arc::new(m0), games, &log, &l, &ws, &kinds, threads, "finder").unwrap();
    println!("OBS 88 finder the play: {} decisions of {} games logged with every candidate as a far column; the threats looked for by `{}`; {:.2} s for the stage", pc.decisions, pc.games, kinds.threats, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let texts = asks_of_log(&log).unwrap();
    let (asked, sec) = ask_all(teacher, &texts, threads);
    println!("OBS 88 finder the teacher on demand for the log: {asked} positions asked, its memory now holds {}; {sec:.1} s wall on {threads} threads; {:.2} s for the stage", teacher.held(), t.elapsed().as_secs_f64());

    // THE LOG READ ONCE, THE SELECTION
    let t = Instant::now();
    let rows = LogRows::read(&log, teacher, &FitKinds::default(), fit_games, &l).unwrap();
    println!("OBS 88 finder the log read once: {} far goals, {} kept facts, {} logged decisions held out; {:.2} s for the stage", rows.far.len(), rows.facts.len(), rows.held_out, t.elapsed().as_secs_f64());
    let start = vec![candidate_name(FINDER_START, None)];
    // PLAN 88 stage S19: by what a step takes its candidate, `SP_TAKE` (a name of `kinds_of_take()`; the fitted loss, the kind kept, by default)
    let take = match std::env::var("SP_TAKE") { Ok(n) => cs_learn::cycle::space::take_of(&n).unwrap_or_else(|| panic!("SP_TAKE: no kind `{n}`")), Err(_) => cs_learn::cycle::space::kinds_of_take()[0] };
    println!("OBS 88 finder the take: `{}`", take.name());
    // PLAN 88 stage S19: the table of every candidate, by the fitted loss the selection takes by and by the score the engine's own order gives up
    let t = Instant::now();
    cs_learn::cycle::space::rank_candidates(&rows, &start, &l, threads).unwrap();
    println!("OBS 88 finder table: {:.2} s", t.elapsed().as_secs_f64());
    let found = if which_keep == "gate" {
        // THE GATE'S KEEP (plan 88 stage S19): the profile `core`, the gate's default limits, the measure of the engine's own order on this log
        let t = Instant::now();
        // PLAN 88 stage S20: the gate's profile, `SP_PROFILE` (`core`, the full one and the default; `core_by_sign`, the gain read by the sign of a unit)
        let profile_name = std::env::var("SP_PROFILE").unwrap_or_else(|_| "core".into());
        let profile: Profile<Spot> = profile_of(PROFILES.iter().find(|p| p.name == profile_name).unwrap_or_else(|| panic!("SP_PROFILE: no profile `{profile_name}`"))).unwrap();
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let run = format!("the finder, {since} s after 1970-01-01");
        let mut keep = TheGateSays::new(&rows, &start, &candidates, profile, GateLimits::default(), Ledger::open(&gate_ledger).unwrap(), &l, &run).unwrap();
        let choosing = keep.choosing();
        println!("OBS 88 finder the keep: the gate's, under the profile `{profile_name}`, by the measure of the engine's own order on the log (the kinds of what comes first in the log: {:?}); its choosing set: {} held-out games, {} decisions, of them {} with a move with no label (graded 1 in both arms); the ledger {}; {:.2} s to make",
            rows.firsts(), choosing.games.len(), choosing.games.iter().map(|g| g.positions.len()).sum::<usize>(), keep.measure().missing_labels(), gate_ledger.display(), t.elapsed().as_secs_f64());
        let found = cs_learn::cycle::space::find_goals_taking(&rows, &start, take, &mut keep, &l, threads).unwrap();
        for row in keep.ledger().rows() {
            if let Row::Verdict { at, name, verdict, answers, profile, .. } = row {
                println!("OBS 88 finder the gate: `{name}` ({at}): {verdict:?} under the profile `{profile}`");
                for a in answers { println!("OBS 88 finder the gate: `{name}`, the check `{}` ({:?}): {:?}; evidence {}", a.check, a.state, a.answer, a.evidence); }
            }
        }
        println!("OBS 88 finder the gate: {} fits made by the measure", keep.measure().fitted());
        found
    } else {
        println!("OBS 88 finder the keep: the held-out falls (the kind kept; SP_KEEP=gate for the gate's)");
        cs_learn::cycle::space::find_goals_taking(&rows, &start, take, &mut TheHeldOutFalls, &l, threads).unwrap()
    };
    for x in found.model.lines() { println!("OBS 88 finder the estimate fitted with the goals found: {x}"); }

    // THE GOALS FOUND as a goals file, read back as one
    let t = Instant::now();
    let found_file = out.join("goals_found.json");
    std::fs::write(&found_file, serde_json::to_string_pretty(&found_goals_file(&candidates, &found.goals).unwrap()).unwrap()).unwrap();
    let back = HandGoals::read(&found_file, &k.game).unwrap();
    assert_eq!(GoalSource::<R>::goals(&back), found.goals);
    println!("OBS 88 finder written: {} goals in {}, read back by the hand goals' reader; {:.2} s", found.goals.len(), found_file.display(), t.elapsed().as_secs_f64());

    // THE TEST OF IT: the goals of the hand list among the candidates, and which were found
    let hand: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(given("goals_hand.json")).unwrap()).unwrap();
    let cands = candidates["goals"].as_array().unwrap();
    for h in hand["goals"].as_array().unwrap() {
        let name = h["name"].as_str().unwrap_or("?");
        let same = cands.iter().find(|g| g["count"] == h["count"] && g["kinds"] == h["kinds"] && h["places"].is_null()).and_then(|g| g["name"].as_str());
        let said = match same {
            None => format!("not among the candidates (it reads {})", if h["places"].is_null() { "more than one kind of unit" } else { "a list of places" }),
            Some(c) if c == start[0] => format!("the candidate `{c}`, held at the start"),
            Some(c) => match found.steps.iter().position(|s| s.goal == c && s.kept) {
                Some(i) => format!("the candidate `{c}`, FOUND at step {}: the fitted loss {:.8} -> {:.8}, the held-out given up {:.4} -> {:.4}", i + 1, found.steps[i].loss_before, found.steps[i].loss_after, found.steps[i].held_before, found.steps[i].held_after),
                None => format!("the candidate `{c}`, not found"),
            },
        };
        println!("OBS 88 finder the hand list: `{name}` (count `{}`): {said}", h["count"].as_str().unwrap_or("?"));
    }
    println!("OBS 88 finder: {:.1} s in all", t_all.elapsed().as_secs_f64());
}

// ------------------------------------------------------------------------------------------------------------------------------------------ whole games (stage S3)

/// The mover that plays at random (the choice settled by the salt, so a game repeats).
struct AtRandom;
struct AtRandomSeat;
impl Mover<R> for AtRandom {
    fn name(&self) -> String { "a move at random".into() }
    fn seat<'k>(&'k self, _kit: &'k Kit<R>) -> Box<dyn cs_learn::cycle::player::Seat<R> + 'k> { Box::new(AtRandomSeat) }
}
fn at_random(n: usize, salt: u64) -> usize { (0..n).min_by_key(|i| cs_learn::cycle::fnv(&[salt.to_le_bytes(), (*i as u64).to_le_bytes()].concat())).unwrap_or(0) }
impl cs_learn::cycle::player::Seat<R> for AtRandomSeat {
    fn choose(&self, _s: &<R as Game>::State, moves: &[<R as Game>::Move], salt: u64) -> usize { at_random(moves.len(), salt) }
}

/// The outside program of `OutsideMover`, found on PATH.
const OUTSIDE_PROGRAM: &str = "stockfish";
/// How long the outside program may take over one answer (its start, a new game, a move) before the harness gives up with a panic, in milliseconds. INVENTED:
/// far above the move times a measurement asks for (tens of ms), so that it fires only where the program hangs.
const OUTSIDE_DEADLINE_MS: u64 = 10_000;

/// THE OUTSIDE PROGRAM LIMITED IN STRENGTH, AS AN OPPONENT. MEASUREMENT ONLY: it plays the other seat of `the_games`; nothing of our engine's decision asks it.
/// One child process of `OUTSIDE_PROGRAM`, spoken to by the chess engines' protocol (UCI) over its pipes, behind a Mutex: started with one thread and its
/// strength limited to `elo` (an Elo the program does not allow is refused here, for the program ignores it without a word); told a new game when a seat is made
/// (`play` makes the seats at the start of each game), never before a move; at each move given the position as the corpus words it (`position fen`) and
/// `movetime_ms` to think. Its answer is mapped back to the legal move of the same name (`move_name`, the protocol's own words, a promotion with its kind). Every
/// read waits at most `OUTSIDE_DEADLINE_MS`; the child is killed when the mover is dropped. Not `cs_learn::outside::Uci`: its reads wait with no deadline and
/// its child cannot be reached to kill it.
struct OutsideMover { elo: u32, movetime_ms: u64, pipe: Mutex<OutsidePipe> }
/// The child's pipes. Its output is read line by line by a thread of its own into a channel, so that a read can wait with a deadline; that thread ends when the
/// child's output closes, which killing the child does.
struct OutsidePipe { child: Child, input: ChildStdin, lines: Receiver<String> }

impl OutsidePipe {
    fn send(&mut self, s: &str) { writeln!(self.input, "{s}").and_then(|_| self.input.flush()).unwrap_or_else(|e| panic!("the outside program `{OUTSIDE_PROGRAM}`: writing `{s}`: {e}")); }
    /// The lines the program says until one that begins with `word`, that one last. Panics where none comes within `OUTSIDE_DEADLINE_MS` of the call or the
    /// program closes its output; `asked` names what was asked, for the message.
    fn until(&mut self, word: &str, asked: &str) -> Vec<String> {
        let end = Instant::now() + Duration::from_millis(OUTSIDE_DEADLINE_MS);
        let mut said = vec![];
        loop {
            match self.lines.recv_timeout(end.saturating_duration_since(Instant::now())) {
                Ok(l) => { let done = l.starts_with(word); said.push(l); if done { return said; } }
                Err(RecvTimeoutError::Timeout) => panic!("the outside program `{OUTSIDE_PROGRAM}` said no `{word}` within {OUTSIDE_DEADLINE_MS} ms after `{asked}` (it said: {said:?})"),
                Err(RecvTimeoutError::Disconnected) => panic!("the outside program `{OUTSIDE_PROGRAM}` closed its output before `{word}`, after `{asked}` (it said: {said:?})"),
            }
        }
    }
}
impl Drop for OutsidePipe {
    fn drop(&mut self) { let _ = writeln!(self.input, "quit"); let _ = self.input.flush(); let _ = self.child.kill(); let _ = self.child.wait(); }
}

impl OutsideMover {
    fn card(elo: u32, movetime_ms: u64) -> String { format!("the outside program `{OUTSIDE_PROGRAM}` limited in strength (UCI_LimitStrength, UCI_Elo {elo}), {movetime_ms} ms a move, one thread, told the position alone") }
    fn start(elo: u32, movetime_ms: u64) -> OutsideMover {
        let mut child = Command::new(OUTSIDE_PROGRAM).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()
            .unwrap_or_else(|e| panic!("the outside program `{OUTSIDE_PROGRAM}` does not start (is it on PATH?): {e}"));
        let (input, output) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let (tx, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || { for l in output.lines() { let Ok(l) = l else { break }; if tx.send(l).is_err() { break; } } });
        // from here the pipe owns the child: a panic below drops it, which kills the child
        let mut pipe = OutsidePipe { child, input, lines };
        pipe.send("uci");
        let said = pipe.until("uciok", "uci");
        let option = said.iter().find(|l| l.starts_with("option name UCI_Elo ")).unwrap_or_else(|| panic!("the outside program `{OUTSIDE_PROGRAM}` has no option UCI_Elo"));
        let w: Vec<&str> = option.split_whitespace().collect();
        let of = |k: &str| w.iter().position(|x| *x == k).and_then(|i| w.get(i + 1)).and_then(|x| x.parse::<u32>().ok());
        let (Some(lo), Some(hi)) = (of("min"), of("max")) else { panic!("the outside program's option UCI_Elo has no range: `{option}`") };
        assert!((lo..=hi).contains(&elo), "SP_OPPONENT: the outside program `{OUTSIDE_PROGRAM}` allows UCI_Elo {lo} to {hi}, not {elo}");
        for o in ["setoption name Threads value 1".to_string(), "setoption name UCI_LimitStrength value true".into(), format!("setoption name UCI_Elo value {elo}")] { pipe.send(&o); }
        pipe.send("isready");
        pipe.until("readyok", "isready after the options");
        OutsideMover { elo, movetime_ms, pipe: Mutex::new(pipe) }
    }
    /// The pipe, also where a panic of another seat left the Mutex poisoned.
    fn pipe(&self) -> std::sync::MutexGuard<'_, OutsidePipe> { self.pipe.lock().unwrap_or_else(|e| e.into_inner()) }
}
impl Mover<R> for OutsideMover {
    fn name(&self) -> String { OutsideMover::card(self.elo, self.movetime_ms) }
    fn seat<'k>(&'k self, kit: &'k Kit<R>) -> Box<dyn Seat<R> + 'k> {
        let mut p = self.pipe();
        p.send("ucinewgame"); p.send("isready");
        p.until("readyok", "ucinewgame");
        Box::new(OutsideSeat { mover: self, kit })
    }
}
struct OutsideSeat<'k> { mover: &'k OutsideMover, kit: &'k Kit<R> }
impl Seat<R> for OutsideSeat<'_> {
    fn choose(&self, s: &<R as Game>::State, moves: &[<R as Game>::Move], _salt: u64) -> usize {
        let g = &self.kit.game;
        let fen = g.state_text(s);
        let go = format!("go movetime {}", self.mover.movetime_ms);
        let said = { let mut p = self.mover.pipe(); p.send(&format!("position fen {fen}")); p.send(&go); p.until("bestmove", &go) };
        let best = said.last().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("").to_string();
        moves.iter().position(|m| g.move_name(s, m) == best).unwrap_or_else(|| panic!("the outside program's move `{best}` at `{fen}` is none of the {} legal moves: {}",
            moves.len(), moves.iter().map(|m| g.move_name(s, m)).collect::<Vec<_>>().join(" ")))
    }
}

/// The other side of `the_games`, by `SP_OPPONENT`: `random` (the mover at random) or `stockfish:<elo>:<movetime ms>` (`OutsideMover`).
#[derive(Clone, Copy)]
enum Opponent { Random, Outside { elo: u32, movetime_ms: u64 } }
impl Opponent {
    fn of_env() -> Opponent {
        let x = std::env::var("SP_OPPONENT").unwrap_or_else(|_| "random".into());
        if x == "random" { return Opponent::Random; }
        let w: Vec<&str> = x.split(':').collect();
        match w[..] {
            [p, elo, ms] if p == OUTSIDE_PROGRAM => match (elo.parse(), ms.parse()) {
                (Ok(elo), Ok(movetime_ms)) => Opponent::Outside { elo, movetime_ms },
                _ => panic!("SP_OPPONENT: `{x}`: the Elo and the move time are whole numbers"),
            },
            _ => panic!("SP_OPPONENT: `random` or `{OUTSIDE_PROGRAM}:<elo>:<movetime ms>`, not `{x}`"),
        }
    }
    fn card(&self) -> String { match *self { Opponent::Random => Mover::<R>::name(&AtRandom), Opponent::Outside { elo, movetime_ms } => OutsideMover::card(elo, movetime_ms) } }
    /// A mover of this kind; each thread makes its own (the outside program is one child process a mover).
    fn make(&self) -> Box<dyn Mover<R>> { match *self { Opponent::Random => Box::new(AtRandom), Opponent::Outside { elo, movetime_ms } => Box::new(OutsideMover::start(elo, movetime_ms)) } }
}

/// PLAN 88 STAGE S3 (SYSTEM_SPEC 11, the blocks on the working space; ledger row 145): WHOLE GAMES by the mover of the working space against another mover, and
/// ONE GAME PRINTED with the record of every decision. A look that the whole plays; one run is a guide. The environment: `SP_ESTIMATE` (the estimate's file),
/// `SP_LEDGER` (the kept facts), `SP_FACTS` (`all` or `board`, as the crank reads it: the kept facts must agree with the estimate's fact columns), `SP_OUT`
/// (where the printed game goes), `SP_MATCH` (games, 20), `SP_PLIES` (the most plies of a game, 200), `SP_ITEMS` and `SP_LINE_MOVES` (as the crank reads them),
/// the kinds of the assembly `SP_STAKE`, `SP_GOAL`, `SP_THREATS`, `SP_UNREAD` (`kinds_of_env`, as the crank reads them), `SP_OPPONENT` (the other side, `random` by default, or `stockfish:<elo>:<movetime ms>`, see `Opponent`). Our mover has the first seat in the games of even
/// number, the second in the others; the first two plies of a game are at random whatever the opponent, so that the games differ.
#[test]
#[ignore]
fn the_games() {
    let t_all = Instant::now();
    // `SP_LEFT`: the positions a side has for a game (the cycle's limit `space_left`, INVENTED; its default where not given)
    let l = CycleLimits { space_left: env_u("SP_LEFT", CycleLimits::default().space_left), ..CycleLimits::default() };
    // `SP_ITEMS`: the items a table may hold; `SP_LINE_MOVES`: the own moves of a line (the working space's limits `items` and `line_moves`, INVENTED; their defaults where not given)
    let ws = WsLimits { items: env_u("SP_ITEMS", WsLimits::default().items as u64) as usize, line_moves: env_u("SP_LINE_MOVES", WsLimits::default().line_moves as u64) as u32, ..WsLimits::default() };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let out = PathBuf::from(std::env::var("SP_OUT").expect("SP_OUT")); std::fs::create_dir_all(&out).unwrap();
    let ledger = out.join("ledger_read.jsonl"); std::fs::copy(std::env::var("SP_LEDGER").expect("SP_LEDGER"), &ledger).unwrap();
    let k = kit();
    // `SP_FACTS=all|board`, as the crank reads it: with `board` our mover reads only the kept facts of the board, so that they agree with an estimate fitted on them
    let which_facts = std::env::var("SP_FACTS").unwrap_or_else(|_| "all".into());
    assert!(["all", "board"].contains(&which_facts.as_str()), "SP_FACTS: `all` or `board`, not `{which_facts}`");
    let kept_all = kept_of(&ledger, &l);
    let kept = Arc::new(if which_facts == "board" { board_facts(&kept_all) } else { kept_all });
    let model = Arc::new(SpaceModel::read(&PathBuf::from(std::env::var("SP_ESTIMATE").expect("SP_ESTIMATE"))).unwrap());
    let source: Arc<dyn GoalSource<R>> = Arc::new(hand_goals(&k));
    // the kinds of the assembly, as the crank reads them (`SP_STAKE`, `SP_GOAL`, `SP_THREATS`, `SP_UNREAD`): the match and the printed game alike
    let kinds = kinds_of_env();
    let space = SpaceMover::new(model.clone(), kept.clone(), source.clone(), &make(), ws, &l).unwrap().with_kinds(kinds.clone());
    let opponent = Opponent::of_env();
    let (games, most) = (env_u("SP_MATCH", 20) as usize, env_u("SP_PLIES", 200) as usize);
    // PLAN 88 stage S20: `SP_FIRST_GAME` (0 by default) is added to every game's seed, so a second match plays other openings than the first
    let first_game = env_u("SP_FIRST_GAME", 0) as u64;
    println!("OBS 88 games: the seeds of the games start at {}", 88_000 + first_game);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let t = Instant::now();
    // (the game's number, score of the working space, ended by the rules, plies); our seat is the number's parity
    let mut played: Vec<(usize, f64, bool, usize, usize, String)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads.min(games.max(1))).map(|_| sc.spawn(|| {
            // each thread its own kit and its own opponent (for the outside program, its own child process, killed when the thread is done)
            let kit = kit(); let other = opponent.make(); let mut v = vec![];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= games { break; }
                let seat = i % 2;
                let players: [&dyn Mover<R>; 2] = if seat == 0 { [&space, &*other] } else { [&*other, &space] };
                let p = cs_learn::cycle::player::play(&kit, players, 88_000 + first_game + i as u64, 2, most);
                let score = match &p.outcome { Some(o) if o[seat] > o[1 - seat] => 1.0, Some(o) if o[seat] < o[1 - seat] => 0.0, _ => 0.5 };
                let texts: Vec<String> = p.met.iter().chain(std::iter::once(&p.last)).map(|x| kit.game.state_text(x)).collect();
                v.push((i, score, p.outcome.is_some(), p.plies, seat, texts.join("|")));
            }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    played.sort_by_key(|x| x.0);
    // every game of the match, for reading afterwards: its number, our seat, our score, and the positions at which a side chose and the last, as the corpus words them
    std::fs::write(out.join("games.tsv"), played.iter().map(|x| format!("{}\t{}\t{}\t{}\n", x.0, x.4, x.1, x.5)).collect::<String>()).unwrap();
    // won, drawn or not ended, lost, and the score (a win 1, a draw or a game not ended 1/2) as a fraction of the games, of the games where our seat is `seat`
    // (None: all)
    let tally = |seat: Option<usize>| {
        let v: Vec<f64> = played.iter().filter(|x| seat.is_none_or(|s| x.0 % 2 == s)).map(|x| x.1).collect();
        let (w, d, lo) = (v.iter().filter(|x| **x == 1.0).count(), v.iter().filter(|x| **x == 0.5).count(), v.iter().filter(|x| **x == 0.0).count());
        (v.len(), w, d, lo, if v.is_empty() { f64::NAN } else { (w as f64 + d as f64 / 2.0) / v.len() as f64 })
    };
    let (n, wins, draws, losses, score) = tally(None);
    println!("OBS 88 games: the working space (`{}`; SP_FACTS={which_facts}, {} kept facts; the limits items {}, line_moves {}; the kinds: stake `{}`, near goal `{}`, threats `{}`, unread `{}`) against {}: {n} games, the first two plies at random, at most {most} plies; won {wins}, drawn or not ended {draws}, lost {losses}; ended by the rules {}; {:.0} plies a game; {:.1} s wall on {threads} threads",
        Mover::<R>::name(&space), kept.texts.len(), ws.items, ws.line_moves, kinds.stake, kinds.goal, kinds.threats, kinds.unread, opponent.card(), played.iter().filter(|x| x.2).count(), played.iter().map(|x| x.3 as f64).sum::<f64>() / played.len().max(1) as f64, t.elapsed().as_secs_f64());
    let by_seat = |seat: usize, word: &str| { let (n, w, d, lo, s) = tally(Some(seat)); format!("ours {word}: {n} games, won {w}, drawn or not ended {d}, lost {lo}, score {s:.3}") };
    println!("OBS 88 games, the score: {score:.3} = (won {wins} + drawn or not ended {draws} / 2) / {n} games (a game not ended within {most} plies counts a half); by seat: {}; {}",
        by_seat(0, "first"), by_seat(1, "second"));
    // PLAN 88 stage S16 (Kaveh 2026-12-17: measured at a fixed, small number of positions a decision): what our decisions read over the whole match, and the kinds
    let (decisions, positions, clock) = space.read_counts();
    let se = (score * (1.0 - score) / n.max(1) as f64).sqrt();
    println!("OBS 88 games, the reading: a decision's share {} positions (SP_LEFT {} over {} moves); {decisions} decisions of ours read {positions} positions, {:.0} a decision; the clock stopped {clock} of them ({:.1} in 100); the score {score:.3}, its standard error as a share of games {se:.3}; the kinds: first `{}`, order of levels `{}`, set of levels `{}`, unread `{}`, threats `{}`; lines of {} moves",
        space.share(), l.space_left, ws.moves_to_go, positions as f64 / decisions.max(1) as f64, 100.0 * clock as f64 / decisions.max(1) as f64, kinds.first, kinds.level_order, kinds.level_set, kinds.unread, kinds.threats, ws.line_moves);

    // ONE GAME PRINTED: the working space has the first seat, the other side is the opponent of the match; the record of every decision of ours goes to a file, the
    // moves to an OBS line.
    let t = Instant::now();
    let (g, goals_kit) = (&k.game, Arc::new(kit()));
    let marks = Marks::new(&k, &kept);
    let est = SpaceEstimate::new(model.clone(), &marks, &*source).unwrap();
    let facts = SpaceFacts { marks: &marks };
    let other = opponent.make();
    let other_seat = other.seat(&k);
    let (mut s, mut plies, mut names, mut text, mut stops) = (g.initial(), 0usize, vec![], String::new(), std::collections::BTreeMap::<String, usize>::new());
    let mut spent = 0u64;
    while g.outcome(&s).is_none() && plies < most {
        let moves = g.moves(&s);
        let salt = cs_learn::cycle::fnv(&[88_000u64.to_le_bytes(), (plies as u64).to_le_bytes()].concat());
        let i = if plies < 2 { at_random(moves.len(), salt) } else if g.turn(&s) != 0 { other_seat.choose(&s, &moves, salt) } else {
            let first = cs_learn::cycle::space::estimate_of(&est, &goals_kit, &kinds);
            let mut p = parts(&goals_kit, &facts, &*first, &ws, &kinds);
            let d = cs_workspace::decide(g, &s, 0, &mut p, &cs_workspace::Time { left: l.space_left, spent: 0, played: (plies / 2) as u32 }, &ws);
            text.push_str(&format!("===== ply {plies}, the position as the corpus words it: {}\n{}\n", g.state_text(&s), cs_workspace::record::record(g, &s, &d)));
            *stops.entry(format!("{:?}", d.stop)).or_default() += 1; spent += d.spent;
            moves.iter().position(|x| *x == d.played).unwrap_or(0)
        };
        names.push(g.move_name(&s, &moves[i]));
        s = g.apply(&s, &moves[i]); plies += 1;
    }
    let file = out.join("game_printed.txt");
    std::fs::write(&file, &text).unwrap();
    println!("OBS 88 games, one game printed (ours the first seat, the other side {}): {plies} plies; the outcome by the rules {:?}; our stops {stops:?}; positions read by our decisions {spent}; {:.1} s; the records in {}", opponent.card(), g.outcome(&s), t.elapsed().as_secs_f64(), file.display());
    println!("OBS 88 games, the moves: {}", names.join(" "));
    println!("OBS 88 games: {:.1} s in all", t_all.elapsed().as_secs_f64());
}

// ------------------------------------------------------------------------------------------------------------------------------------------ the paired games (stage S21)

/// PLAN 88 stage S21: THE DOOR OF A MATCH AS THE HARNESS FILLS IT (`cs_learn::cycle::paired::PlaysOpenings`). Each asking makes our mover as `the_games` makes
/// it (`SpaceMover` over the estimate handed, the kept facts, the far goals of the goals file handed and nothing else, the working space's limits, the kinds) and
/// plays the openings on `threads` threads, each thread its own kit and its own other side (for the outside program its own child process, killed when the
/// thread ends): our mover at the opening's seat, `player::play` from the seed with the random plies handed, at most `most` plies. It answers each game's
/// outcome and plies in the order asked, and the decisions of our mover over the asking with the positions they read.
struct HarnessMatch { kept: Arc<KeptFacts>, which_facts: String, ws: WsLimits, l: CycleLimits, kinds: Kinds, opponent: Opponent, most: usize, threads: usize }
impl PlaysOpenings for HarnessMatch {
    fn card(&self) -> String {
        format!("our engine: the working space's decision (SP_FACTS={}, {} kept facts: {}; the positions a side has for a game {} (SP_LEFT); the working space's limits {:?}; the kinds {:?}) against {}; at most {} plies a game",
            self.which_facts, self.kept.texts.len(), self.kept.texts.join(" | "), self.l.space_left, self.ws, self.kinds, self.opponent.card(), self.most)
    }
    fn play(&self, asked: &MatchAsked) -> Result<MatchPlayed, String> {
        let k = kit();
        let source: Arc<dyn GoalSource<R>> = Arc::new(HandGoals::of_text(&asked.goals.to_string(), &k.game)?);
        let space = SpaceMover::new(Arc::new(asked.model.clone()), self.kept.clone(), source, &make(), self.ws, &self.l)?.with_kinds(self.kinds.clone());
        let n = asked.openings.len();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut played: Vec<(usize, OpeningPlayed)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..self.threads.min(n.max(1))).map(|_| sc.spawn(|| {
                let kit = kit(); let other = self.opponent.make(); let mut v = vec![];
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; }
                    let o = asked.openings[i];
                    let players: [&dyn Mover<R>; 2] = if o.seat == 0 { [&space, &*other] } else { [&*other, &space] };
                    let p = cs_learn::cycle::player::play(&kit, players, o.seed, asked.random_plies, self.most);
                    v.push((i, OpeningPlayed { outcome: p.outcome, plies: p.plies }));
                }
                v
            })).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        played.sort_by_key(|x| x.0);
        let (decisions, positions, _) = space.read_counts();
        Ok(MatchPlayed { games: played.into_iter().map(|x| x.1).collect(), decisions, positions })
    }
}

/// What a far goal reads at the openings of a choosing set, for a person: each value with its count of positions, and the counting units in which it is not absent.
fn readings_at(c: &dyn Candidate<Opening>, choosing: &cs_learn::gate::Choosing<Opening>) -> String {
    let units = units_of(&choosing.games);
    let mut values: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut present = std::collections::BTreeSet::new();
    for (g, u) in choosing.games.iter().zip(&units) {
        for o in &g.positions {
            let r = c.read(o);
            if matches!(r, Ok(Reading::Value(_))) { present.insert(*u); }
            *values.entry(match r { Ok(Reading::Absent) => "absent".to_string(), Ok(Reading::Value(v)) => v.to_string(), Err(e) => format!("error: {e}") }).or_default() += 1;
        }
    }
    format!("values {values:?}; not absent in {} of {} units", present.len(), units.iter().max().map_or(0, |u| u + 1))
}

/// PLAN 88 stage S21 (SYSTEM_SPEC 11, the block "The keep of a far goal is the gate's, on the engine's own games", piece 3 (b) `PairedGames`; ignored): THE STEP
/// "PLAY AGAIN" OF THE LOOP. Does the engine that plays with the goals held at the start, the goals `SP_KEPT` and the goal `SP_SUBJECT` score more against a
/// fixed other side than the engine without `SP_SUBJECT`, at the same share of positions a decision? Nothing is replayed of the log: it is read once
/// (`SP_LOG`, a `log_candidates.jsonl` of `the_finder`, with `SP_GOALS` its `goals_candidates.json`, `SP_MEMORY` the teacher's memory, read only, never the
/// outside program; `SP_FIT_GAMES` its games numbered below that are fitted) and each assembly's estimate is fitted on it (`LogRows::fit_on`). The environment
/// besides: `SP_KEPT` (a comma list of goal names held besides the goal held at the start, `FINDER_START`; may be empty), `SP_SUBJECT` (one goal name),
/// `SP_MATCH` (openings, 20; each from both seats, so 2 x SP_MATCH games an assembly), `SP_FIRST_GAME` (0; the seeds are 88000 + SP_FIRST_GAME + j), `SP_PLIES`
/// (200), `SP_OPPONENT` (as `the_games`), `SP_LEFT`, `SP_LINE_MOVES`, `SP_ITEMS`, `SP_FACTS`, `SP_LEDGER` (the kept facts our engine reads, as `the_games`;
/// they must be the log's), the assembly's kinds (`kinds_of_env`), `SP_PROFILE` (the gate's, `core` by default), `SP_OUT` (no default; the gate ledger
/// `gate_ledger.jsonl` there, refused where it already holds rows). It asks `gate::runner::judge` and prints `OBS 88 paired` lines: what each candidate reads at
/// the openings; for each assembly played the games won, drawn, not ended, lost, the score, the positions read a decision and the seconds; every check's answer
/// and evidence; every stage timed.
#[test]
#[ignore]
fn the_paired_games() {
    let t_all = Instant::now();
    let l = CycleLimits { space_left: env_u("SP_LEFT", CycleLimits::default().space_left), ..CycleLimits::default() };
    let ws = WsLimits { items: env_u("SP_ITEMS", WsLimits::default().items as u64) as usize, line_moves: env_u("SP_LINE_MOVES", WsLimits::default().line_moves as u64) as u32, ..WsLimits::default() };
    let pl = PairedLimits::default();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let out = PathBuf::from(std::env::var("SP_OUT").expect("SP_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    // the gate does not judge a key again on the same terms (the decision is final), so a ledger left by an earlier run is refused here, before anything runs
    let gate_ledger = out.join("gate_ledger.jsonl");
    assert!(std::fs::metadata(&gate_ledger).map_or(true, |m| m.len() == 0), "{} holds the verdicts of an earlier run, and the gate does not judge a far goal again on the same terms (the decision is final); move it away or name another SP_OUT", gate_ledger.display());
    let ledger = out.join("ledger_read.jsonl");
    std::fs::copy(std::env::var("SP_LEDGER").expect("SP_LEDGER"), &ledger).unwrap();

    // THE INPUTS
    let t = Instant::now();
    let k = kit();
    let which_facts = std::env::var("SP_FACTS").unwrap_or_else(|_| "all".into());
    assert!(["all", "board"].contains(&which_facts.as_str()), "SP_FACTS: `all` or `board`, not `{which_facts}`");
    let kept_all = kept_of(&ledger, &l);
    let kept = Arc::new(if which_facts == "board" { board_facts(&kept_all) } else { kept_all });
    let log = PathBuf::from(std::env::var("SP_LOG").expect("SP_LOG"));
    let goals_file = PathBuf::from(std::env::var("SP_GOALS").expect("SP_GOALS"));
    let goals: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&goals_file).unwrap()).unwrap();
    let teacher = Remembered::open(&PathBuf::from(std::env::var("SP_MEMORY").expect("SP_MEMORY"))).unwrap();
    let fit_games: usize = std::env::var("SP_FIT_GAMES").expect("SP_FIT_GAMES").parse().expect("SP_FIT_GAMES is a whole number");
    println!("OBS 88 paired inputs: SP_FACTS={which_facts}: {} kept facts; the goals file {} ({} goals); the teacher's memory holds {} positions (read only); {threads} threads; {:.2} s",
        kept.texts.len(), goals_file.display(), goals["goals"].as_array().map_or(0, |a| a.len()), teacher.remembered(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let rows = LogRows::read(&log, &teacher, &FitKinds::default(), fit_games, &l).unwrap();
    println!("OBS 88 paired the log read once: {} far goals, {} kept facts, {} decisions held out of the fit (the games numbered {fit_games} and on), {} labelled decisions in all; {:.2} s",
        rows.far.len(), rows.facts.len(), rows.held_out, rows.labelled().iter().filter(|x| **x).count(), t.elapsed().as_secs_f64());
    for f in &rows.facts { assert!(kept.texts.contains(f), "the log's kept fact `{f}` is not among the kept facts our engine reads (SP_LEDGER, SP_FACTS={which_facts}); the estimates fitted on the log could not be read"); }

    // THE MEASURE, THE OPENINGS, THE CANDIDATES
    let t = Instant::now();
    let start = vec![candidate_name(FINDER_START, None)];
    let kept_names: Vec<String> = std::env::var("SP_KEPT").unwrap_or_default().split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    let subject_name = std::env::var("SP_SUBJECT").expect("SP_SUBJECT");
    assert!(!kept_names.contains(&subject_name) && !start.contains(&subject_name), "SP_SUBJECT `{subject_name}` is held already (the start {start:?}, SP_KEPT {kept_names:?})");
    let (openings_n, most) = (env_u("SP_MATCH", 20), env_u("SP_PLIES", 200) as usize);
    let first_game = env_u("SP_FIRST_GAME", 0);
    let seeds: Vec<u64> = (0..openings_n).map(|j| 88_000 + first_game + j).collect();
    let kinds = kinds_of_env();
    let opponent = Opponent::of_env();
    let door = HarnessMatch { kept: kept.clone(), which_facts: which_facts.clone(), ws, l, kinds: kinds.clone(), opponent, most, threads };
    let measure = PairedGames::new(&rows, &start, &goals, &door, &l, &pl).unwrap();
    let choosing = measure.choosing(&seeds).unwrap();
    let openings: Vec<Opening> = choosing.games.iter().flat_map(|g| g.positions.clone()).collect();
    let at_openings = |name: &str| FarGoalAtOpenings::of(&FarGoal::of(&rows, &goals, name).unwrap(), &goals, &k, &openings, &pl).unwrap();
    let kept_goals: Vec<FarGoalAtOpenings> = kept_names.iter().map(|n| at_openings(n)).collect();
    let subject = at_openings(&subject_name);
    println!("OBS 88 paired the match: {}", door.card());
    println!("OBS 88 paired the choosing set: {} ({} games, {} counting units); the goals held at the start {start:?}, kept {kept_names:?}, the subject `{subject_name}`; {:.2} s",
        choosing.name, choosing.games.len(), units_of(&choosing.games).iter().max().map_or(0, |u| u + 1), t.elapsed().as_secs_f64());
    for c in kept_goals.iter().chain(std::iter::once(&subject)) {
        println!("OBS 88 paired the reading at the openings (the goal's level for our seat, {} plies at random from the start) of `{}`: {}", pl.random_plies, c.name(), readings_at(c, &choosing));
    }

    // THE GATE: the matches are played inside it, when the check `gain` asks the measure
    let t = Instant::now();
    let profile_name = std::env::var("SP_PROFILE").unwrap_or_else(|_| "core".into());
    let profile: Profile<Opening> = profile_of(PROFILES.iter().find(|p| p.name == profile_name).unwrap_or_else(|| panic!("SP_PROFILE: no profile `{profile_name}`"))).unwrap();
    let mut gate = Ledger::open(&gate_ledger).unwrap();
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let kept_refs: Vec<&dyn Candidate<Opening>> = kept_goals.iter().map(|g| g as &dyn Candidate<Opening>).collect();
    let verdict = judge(&subject, &kept_refs, &choosing, &measure, &profile, &GateLimits::default(), &mut gate, &format!("the paired games, {since} s after 1970-01-01")).unwrap();
    println!("OBS 88 paired the gate: `{subject_name}`: {verdict:?} under the profile `{profile_name}`; {:.1} s (the matches played inside it)", t.elapsed().as_secs_f64());
    let assemblies = measure.assemblies();
    if assemblies.is_empty() { println!("OBS 88 paired: no game was played (the gate decided before the check of the gain asked the measure)"); }
    for a in &assemblies {
        println!("OBS 88 paired assembly {:?}: {} games, won {}, drawn {}, not ended {}, lost {}; the score {:.3}; {} decisions of ours read {} positions, {:.0} a decision; the fit {:.2} s, the play {:.1} s ({} askings of the door)",
            a.goals, a.games, a.won, a.drawn, a.not_ended, a.lost, a.score, a.decisions, a.positions, a.positions as f64 / a.decisions.max(1) as f64, a.fit_seconds, a.play_seconds, a.calls);
    }
    for row in gate.rows() {
        if let Row::Verdict { name, verdict, answers, profile, .. } = row {
            println!("OBS 88 paired the gate: `{name}`: {verdict:?} under the profile `{profile}`");
            for a in answers { println!("OBS 88 paired the gate: `{name}`, the check `{}` ({:?}): {:?}; evidence {}", a.check, a.state, a.answer, a.evidence); }
        }
    }
    println!("OBS 88 paired: {:.1} s in all", t_all.elapsed().as_secs_f64());
}
