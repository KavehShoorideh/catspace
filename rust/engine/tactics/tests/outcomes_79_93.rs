//! PLAN 79.93 STEP 2 (SYSTEM_SPEC 11 "What is at stake is said in the outcomes of the game" with its confirmation, "Attention goes where the search can produce results"; ledger rows 100, 99, 30, 60). Tests of the piece only: THE MIXTURE, THE CHANCE OF A GOAL UNREAD, THE WORTH DOOR'S ONE IMPLEMENTATION. This file names the game (a test source).
//! The three properties of the plan, each as numbers the mixture gives and no rule: an end at a small chance beside a unit won for certain gives the unit the greater score; a unit given up against their end at a high q gives the giving up the greater score; ours first against theirs first at equal chance.
use cs_game::kernel::KernelGame;
use cs_game::Game;
use cs_tactics::limits::{Limits, UNREAD_PER_MOVE};
use cs_tactics::subgoal::shell::{mixture, step_outcomes, ByUnits, Outcomes, Worth};
use cs_tactics::subgoal::{Chance, Hopeful};

/// The worth door's one implementation on main, its table the one fitted on game results that layer 3's fixture holds (the stored head of plan 78.59: read here, never written).
fn by_units() -> ByUnits { ByUnits::from_record(include_str!("../../value/tests/fixtures/value.fixture")).expect("the fitted table of layer 3's fixture") }

fn o(win: f64, draw: f64, loss: f64) -> Outcomes { Outcomes { win, draw, loss } }
fn sum(x: &Outcomes) -> f64 { x.win + x.draw + x.loss }

/// The state now and the states two steps leave: a unit won for certain (the state left has the unit), and the state now kept.
const NOW: (f64, f64, f64) = (0.40, 0.20, 0.40);
const WON: (f64, f64, f64) = (0.55, 0.20, 0.25);
const GIVEN_UP: (f64, f64, f64) = (0.25, 0.20, 0.55);

#[test]
fn a_mixture_sums_to_one_and_is_the_end_where_the_chance_is_one() {
    for (p, q, first) in [(0.0, 0.0, true), (0.3, 0.6, true), (0.3, 0.6, false), (1.0, 0.5, true), (0.5, 1.0, false), (1.0, 1.0, true), (1.0, 1.0, false)] {
        let m = mixture(p, q, first, o(NOW.0, NOW.1, NOW.2));
        assert!((sum(&m) - 1.0).abs() < 1e-12, "{p} {q} {first}: {m:?}");
    }
    assert_eq!(mixture(1.0, 0.9, true, o(NOW.0, NOW.1, NOW.2)), o(1.0, 0.0, 0.0), "our end first and certain: the game is won whatever the rest");
    assert_eq!(mixture(0.9, 1.0, false, o(NOW.0, NOW.1, NOW.2)), o(0.0, 0.0, 1.0), "their end first and certain: the game is lost whatever the rest");
    assert_eq!(mixture(0.0, 0.0, true, o(NOW.0, NOW.1, NOW.2)), o(NOW.0, NOW.1, NOW.2), "no end: the state left");
}

#[test]
fn an_end_at_a_small_chance_beside_a_unit_won_for_certain_gives_the_unit_the_greater_score() {
    let end = mixture(0.001, 0.0, true, o(NOW.0, NOW.1, NOW.2));
    let unit = mixture(0.0, 0.0, true, o(WON.0, WON.1, WON.2));
    println!("OBS 79.93 test: an end at one chance in a thousand scores {:.4}, a unit won for certain {:.4} (score = win + draw/2)", end.score(), unit.score());
    assert!(unit.score() > end.score(), "no threshold: the numbers decide");
    // and the end the other way: at a high chance the end is above the unit
    assert!(mixture(0.9, 0.0, true, o(NOW.0, NOW.1, NOW.2)).score() > unit.score());
}

#[test]
fn a_unit_given_up_against_their_end_at_a_high_chance_gives_the_giving_up_the_greater_score() {
    let kept = mixture(0.0, 0.9, false, o(NOW.0, NOW.1, NOW.2));
    let given_up = mixture(0.0, 0.0, false, o(GIVEN_UP.0, GIVEN_UP.1, GIVEN_UP.2));
    println!("OBS 79.93 test: the unit kept with their end at chance 0.9 scores {:.4}, the unit given up (their end stopped) {:.4}", kept.score(), given_up.score());
    assert!(given_up.score() > kept.score());
    // where their end is at a low chance the unit is kept
    assert!(mixture(0.0, 0.05, false, o(NOW.0, NOW.1, NOW.2)).score() > given_up.score(), "no rule: at a low chance the unit is not given up");
}

#[test]
fn ours_first_against_theirs_first_at_equal_chance_gives_ours_first_the_greater_score() {
    let left = o(NOW.0, NOW.1, NOW.2);
    let (ours, theirs) = (mixture(0.5, 0.5, true, left), mixture(0.5, 0.5, false, left));
    println!("OBS 79.93 test: p = q = 0.5: ours first {:.4}, theirs first {:.4}", ours.score(), theirs.score());
    assert!(ours.score() > theirs.score());
    assert!((ours.win - theirs.loss).abs() < 1e-12 || ours.score() > theirs.score());
}

#[test]
fn where_the_worth_is_not_had_a_step_has_outcomes_only_where_the_state_left_has_no_share() {
    assert!(step_outcomes(0.5, 0.0, true, None).is_none(), "never a number in the place of the worth");
    assert_eq!(step_outcomes(1.0, 0.0, true, None), Some(o(1.0, 0.0, 0.0)), "the end proven still answers");
    assert_eq!(step_outcomes(0.0, 1.0, true, None), Some(o(0.0, 0.0, 1.0)), "so does their end certain");
}

#[test]
fn the_chance_of_a_goal_unread_is_the_named_limit_to_the_power_of_the_own_moves() {
    assert_eq!(Limits::default().unread_per_move, UNREAD_PER_MOVE);
    assert_eq!(Hopeful.unread_by_near(0, 0.5), 1.0);
    assert_eq!(Hopeful.unread_by_near(3, 0.5), 0.125);
    assert!(Hopeful.unread_by_near(1, 0.5) > Hopeful.unread_by_near(2, 0.5), "the nearer is the likelier");
    use cs_tactics::subgoal::Outlook;
    assert_eq!(Hopeful.set_by(Outlook::Proven, 4, 0.5), 1.0);
    assert_eq!(Hopeful.set_by(Outlook::Refuted, 1, 0.5), 0.0);
    assert_eq!(Hopeful.set_by(Outlook::Unread, 2, 0.5), 0.25);
}

#[test]
fn the_worth_by_units_reads_the_table_fitted_on_game_results_and_the_rules_give_the_end() {
    let w = by_units();
    let (count, source) = w.fitted_on();
    println!("OBS 79.93 test: the table of by_units was fitted on {count} positions; {source}");
    assert!(count > 0 && source.contains("human games"), "a table fitted on results, with its source said");
    assert!(Worth::<KernelGame>::debt(&w).is_some_and(|d| d.contains("ledger row 94")), "the debt is in its doc line");
    let g = KernelGame::new("chess", 518).unwrap();
    let start = KernelGame::from_fen("chess", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap().initial();
    let no_queen = KernelGame::from_fen("chess", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1").unwrap().initial();
    let (a, b) = (w.of(&g, &start, 0).unwrap(), w.of(&g, &no_queen, 0).unwrap());
    println!("OBS 79.93 test: the start scores {:.4} for the side to move, without its queen {:.4}", a.score(), b.score());
    assert!(b.score() < a.score(), "a side that has lost its queen is worth less to it");
    assert!((sum(&a) - 1.0).abs() < 1e-9 && (sum(&b) - 1.0).abs() < 1e-9);
    let from_other_side = w.of(&g, &no_queen, 1).unwrap();
    assert!((from_other_side.win - b.loss).abs() < 1e-9, "the other side's chances are the same chances seen from the other side");
    // the end of the game is the state where it is: the result the rules give
    let mated = KernelGame::from_fen("chess", "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1").unwrap().initial();
    assert!(g.outcome(&mated).is_some(), "the position is an end of the game");
    assert_eq!(w.of(&g, &mated, 0).unwrap(), o(1.0, 0.0, 0.0));
    assert_eq!(w.of(&g, &mated, 1).unwrap(), o(0.0, 0.0, 1.0));
    let record_without_a_table = ByUnits::from_record("game\tchess\tx\n");
    assert!(record_without_a_table.is_err(), "no table, no number");
}
