//! PLAN 79.68 PART F, THE PRINT AND THE DRIVER OF THE CHAIN OF IMAGINED GOALS (SYSTEM_SPEC 11 block "An imagination layer: the leader imagined in its most likely end", the smallest set; ledger rows 68, 67, 66, 65; piece: tactical reasoner). TO BE TRIED: it may fail, and a failure with its
//! pictures printed is a result. This file names the game and the units of the smallest set (the leader and one long-moving unit against a lone leader); the loop it drives (cs_tactics::endchain) names none. The other side answers by the plain search of the wake
//! (`cs_decision::decide`, no prior) at a small fixed budget in seconds. No table of the ending and no outside engine.
//!   cargo run --release -p cs_decision --example endpicture_chain_print -- run <starts> <seed> <k> <ladder depth> [unit ...]      the counts for each unit named (default queen rook); ladder depth 0: no middle goal (the chain of 79.68)
//!   cargo run --release -p cs_decision --example endpicture_chain_print -- one <unit> <seed> <k> <ladder depth> [index]         the start of that number whose chain the loop plays, printed move by move
//! PLAN 79.69 PART D: the ladder of the set (the holder's leader and the unit against a lone leader, every placement the rules accept, both movers) is climbed to the depth given and handed to the chain as its middle goal.
//! Every number is an OBS line. A start is a random placement the rules accept (the asker's leader, the unit and the lone leader on three different places, the asker to move, the lone leader not attacked, the game not over).
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_decision::decide;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::StateText;
use cs_game::Game;
use cs_tactics::endchain::{run_chain_with, Chain, ChainExtras, ChainParams, How, Stop};
use cs_tactics::ladder::{climb, Ladder, LadderAsk};
use cs_tactics::endpicture::{Ask, Limits, Target};
use cs_tactics::sheet::base_graph::Static;
use cs_tactics::surround::read_side;
use driver::{GAME, judge, leader_kind, letter as kind_letter, listing, world};
use std::collections::BTreeMap;

const REPLY_SECONDS: f64 = 0.05;

fn letter(kind: &str) -> char { kind_letter(kind) }

/// The position text of the game for the asker's leader, the unit and the lone leader on the places given (place = file * 8 + rank, the kernel's numbering), the asker (the first side) to move.
fn text(unit: char, a: usize, u: usize, l: usize) -> String {
    let mut b = [' '; 64];
    b[a] = 'K'; b[u] = unit; b[l] = 'k';
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut gap = 0;
        for file in 0..8 {
            let c = b[file * 8 + rank];
            if c == ' ' { gap += 1; } else { if gap > 0 { out.push_str(&gap.to_string()); gap = 0; } out.push(c); }
        }
        if gap > 0 { out.push_str(&gap.to_string()); }
        if rank > 0 { out.push('/'); }
    }
    out + " w - - 0 1"
}

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } fn below(&mut self, n: u64) -> usize { (self.next() % n) as usize } }

fn start(rng: &mut Rng, unit: char) -> Option<(String, KernelGame)> {
    let (a, u, l) = (rng.below(64), rng.below(64), rng.below(64));
    if a == u || a == l || u == l { return None; }
    let t = text(unit, a, u, l);
    let g = KernelGame::from_fen(GAME, &t).ok()?;
    if g.outcome(&g.initial()).is_some() { return None; }
    Some((t, g))
}

fn names(st: &Static, m: u32) -> String {
    let v: Vec<&str> = (0..st.directions.len()).filter(|d| m >> d & 1 == 1).map(|d| st.directions[d].as_str()).collect();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

fn play(g: &KernelGame, st: &Static, text_: &str, k: u32, leader: u8, j: &cs_tactics::ledger::Worth, ladder: Option<&Ladder>) -> Chain<<KernelGame as Game>::State> {
    let game = KernelGame::from_fen(GAME, text_).unwrap();
    let s = game.initial();
    let p = ChainParams { limits: Limits { k, nodes: 400_000 }, ask_nodes: 5_000, ask_depth: 4, max_moves: 60, target: Target { side: 1, kind: leader, ask: Ask::Ended }, xray: true };
    let mut reply = |gg: &KernelGame, s: &<KernelGame as Game>::State| decide(gg, s, REPLY_SECONDS, j, false).map(|c| c.mv);
    run_chain_with(g, st, &s, 0, &p, &ChainExtras { ladder, cut_nodes: 400_000 }, j, &mut reply)
}

/// The picture of the lone leader where the chain stopped, as printed words.
fn picture(g: &KernelGame, st: &Static, leader: u8, s: &<KernelGame as Game>::State) -> String {
    match read_side(g, st, s, 1, leader) {
        Ok(p) => format!("absent[{}] own[{}] free[{}] borne {}", names(st, p.absent), names(st, p.own), names(st, p.free), p.borne),
        Err(e) => format!("picture unread ({})", e.word()),
    }
}

/// The ladder of the set (the holder's leader and `unit` against a lone leader) climbed `depth` levels from the end (None for depth 0).
fn ladder_of(g: &KernelGame, st: &Static, leader: u8, unit: &str, depth: usize) -> Option<Ladder> {
    if depth == 0 { return None; }
    let (states, _refused) = listing(&[kind_letter(&g.kind_names()[leader as usize]), letter(unit)]);
    Some(climb(&LadderAsk { game: g, board: st, asker: 0, target: Target { side: 1, kind: leader, ask: Ask::Ended }, states: &states, depth, xray: true }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (g, st) = world(GAME);
    let leader = leader_kind(&g, GAME);
    let j = judge(GAME);
    println!("OBS given: leader kind {} (rules/given/{GAME}/royal.json, origin GIVEN); the other side answers by cs_decision::decide at {REPLY_SECONDS} s a move, no prior; no table of the ending, no outside engine", g.kind_names()[leader as usize]);
    match args.first().map(|s| s.as_str()) {
        Some("run") => {
            let n: usize = args[1].parse().unwrap();
            let seed: u64 = args[2].parse().unwrap();
            let k: u32 = args[3].parse().unwrap();
            let depth: usize = args[4].parse().unwrap();
            let units: Vec<String> = if args.len() > 5 { args[5..].to_vec() } else { vec!["queen".into(), "rook".into()] };
            for unit in units {
                let ladder = ladder_of(&g, &st, leader, &unit, depth);
                println!("OBS 79.69 D {unit}: ladder depth {depth}{}", ladder.as_ref().map(|l| format!(" (pictures a level {:?})", l.levels.iter().map(|x| x.pictures.len()).collect::<Vec<_>>())).unwrap_or_default());
                let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
                let (mut done, mut tried) = (0usize, 0usize);
                let (mut ended, mut other, mut stuck, mut limit, mut noreply) = (0, 0, 0, 0, 0);
                let mut lengths: Vec<usize> = vec![];
                let mut pictures: BTreeMap<String, usize> = BTreeMap::new();
                let mut how: BTreeMap<&str, usize> = BTreeMap::new();
                let (mut carried_goals, mut cut_by_force, mut sound_agrees) = (0usize, 0usize, 0usize);
                let mut ends_seen: Vec<usize> = vec![];
                let t0 = std::time::Instant::now();
                while done < n && tried < n * 200 {
                    tried += 1;
                    let Some((t, _)) = start(&mut rng, letter(&unit)) else { continue };
                    done += 1;
                    let c = play(&g, &st, &t, k, leader, &j, ladder.as_ref());
                    for s in &c.steps { *how.entry(match s.how { How::ByForce => "by_force", How::NearestWay { .. } => "nearest_way", How::GoalByForce { .. } => "goal_by_force", How::GoalWay { .. } => "goal_way", How::Stuck => "stuck" }).or_insert(0) += 1; if s.goal_carried { carried_goals += 1; } if s.sound_on_cut.is_some() { cut_by_force += 1; if s.sound_on_cut.as_deref() == Some("by_force") { sound_agrees += 1; } } }
                    match c.stop {
                        Stop::Ended => { ended += 1; lengths.push(c.steps.len()); println!("OBS 79.68 F {unit}: start number {} reached the end in {} moves of the asker: {t}", done - 1, c.steps.len()); }
                        Stop::OtherEnd => { other += 1; println!("OBS 79.68 F {unit}: start number {} ended without a win after {} moves of the asker: {t} (last position {})", done - 1, c.steps.len(), KernelGame::from_fen(GAME, &t).unwrap().state_text(&c.last)); }
                        Stop::Stuck => { stuck += 1; *pictures.entry(picture(&g, &st, leader, &c.last)).or_insert(0) += 1; }
                        Stop::Limit => limit += 1,
                        Stop::NoReply => noreply += 1,
                    }
                }
                lengths.sort();
                println!("OBS 79.68 F {unit}: starts {done} (seed {seed}, k {k} own moves an end, {tried} placements tried); the rules declare the end (the other side's leader taken or unable to move while borne on) {ended}; over without a win {other}; STUCK {stuck}; move limit {limit}; no reply {noreply}; {:.1} s", t0.elapsed().as_secs_f64());
                if !lengths.is_empty() { println!("OBS 79.68 F {unit}: moves of the asker to the end: min {}, median {}, max {}", lengths[0], lengths[lengths.len() / 2], lengths[lengths.len() - 1]); }
                println!("OBS 79.68 F {unit}: how the moves were chosen over every step: {how:?}");
                println!("OBS 79.69 D {unit}: goals carried from the move before {carried_goals} steps; the cut reading said by force at {cut_by_force} goals, and the sound reading agreed at {sound_agrees}");
                let _ = &ends_seen;
                for (p, n) in &pictures { println!("OBS 79.68 F {unit}: STUCK in the picture {p}: {n}"); }
            }
        }
        Some("one") => {
            let unit = args[1].clone();
            let seed: u64 = args[2].parse().unwrap();
            let k: u32 = args[3].parse().unwrap();
            let depth: usize = args[4].parse().unwrap();
            let index: usize = args.get(5).and_then(|x| x.parse().ok()).unwrap_or(0);
            let ladder = ladder_of(&g, &st, leader, &unit, depth);
            let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let mut made = 0usize;
            let (t, _) = loop { if let Some(x) = start(&mut rng, letter(&unit)) { if made == index { break x; } made += 1; } };
            println!("start {t}");
            let c = play(&g, &st, &t, k, leader, &j, ladder.as_ref());
            let game = KernelGame::from_fen(GAME, &t).unwrap();
            let mut moves: Vec<String> = vec![];
            for (i, s) in c.steps.iter().enumerate() {
                println!("\nMOVE {} of the asker; position {}", i + 1, game.state_text(&s.state));
                println!("  the picture of the lone leader: {}", picture(&g, &st, leader, &s.state));
                println!("  imagined ends listed {} (left out: {:?}):", s.ends.len(), s.left.iter().map(|l| (l.at_name.as_str(), format!("{:?}", l.why))).collect::<Vec<_>>());
                for (e_i, e) in s.ends.iter().enumerate() {
                    println!("   {}{} at {} {} price {} absent[{}] own[{}] borne_by[{}] free[{}] borne {}; lacks {:?}; kept closed {:?}; first moves {:?} (safe {:?})", if s.chosen == Some(e_i) { "> " } else { "  " }, e_i, e.at_name,
                             e.step.as_ref().map(|x| format!("(the leader steps {} -> {})", x.from, x.to)).unwrap_or_else(|| "(the leader stays)".into()), e.price, names(&st, e.rows.absent), names(&st, e.rows.own), names(&st, e.rows.borne_by), names(&st, e.rows.free), e.rows.borne, e.lacks(), e.kept(), e.first_moves(), e.first_moves_safe());
                }
                if let Some((w, cause)) = &s.answer { println!("  the nearest end asked of the reading: {w}: {cause}"); }
                println!("  carry of the ends: kept {} remade {} new {}; rows changed {}", s.carry.kept, s.carry.remade, s.carry.new, s.carry.changed_places);
                if !s.goals.is_empty() { println!("  goals of the ladder listed {} (the carried goal: {}):", s.goals.len(), s.goal_carried); }
                for (gi, gl) in s.goals.iter().enumerate() {
                    let e = &gl.end;
                    println!("   {}goal {} level {} at {} {} price {}; picture absent[{}] own[{}] borne_by[{}] free[{}] borne {}; lacks {:?}; kept {:?}; first moves {:?} (safe {:?})", if s.goal_chosen == Some(gi) { "> " } else { "  " }, gi, gl.level, e.at_name,
                             e.step.as_ref().map(|x| format!("(the leader steps {} -> {})", x.from, x.to)).unwrap_or_else(|| "(the leader stays)".into()), e.price, names(&st, gl.pic.absent), names(&st, gl.pic.own), names(&st, gl.pic.borne_by), names(&st, gl.pic.free), gl.pic.borne, e.lacks(), e.kept(), e.first_moves(), e.first_moves_safe());
                }
                if let Some((w, c)) = &s.cut { println!("  the goal asked of the CUT reading: {w} (asker's moves read {} cut {}; replies read {} cut {}, passed {}; positions {}); the sound reading on it: {:?}", c.own_read, c.own_cut, c.replies_read, c.replies_cut, c.passed, c.positions, s.sound_on_cut); }
                for (m, r) in &s.tried { println!("  tried {m}: {}", r.as_ref().map(|r| format!("refuted by {r}")).unwrap_or_else(|| "not refuted within one reply".into())); }
                println!("  chosen by {:?}; played {:?}; the other side answered {:?}; positions spent {}", s.how, s.played, s.reply, s.nodes);
                moves.push(s.played.clone().unwrap_or_default());
                if let Some(r) = &s.reply { moves.push(r.clone()); }
            }
            println!("\nSTOP {:?} after {} moves of the asker; final position {}", c.stop, c.steps.len(), game.state_text(&c.last));
            if c.stop == Stop::Stuck { println!("STUCK picture: {}", picture(&g, &st, leader, &c.last)); }
        }
        _ => eprintln!("usage: endpicture_chain_print run <starts> <seed> <k> [unit...] | one <unit> <seed> <k>"),
    }
}
