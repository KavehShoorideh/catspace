//! PLAN 79.67 PART B, THE LISTING AND THE PRINT (SYSTEM_SPEC 11 "The reasoning about the end is local and free of place"; 5 first block, the given knowledge layer; ledger row 67; piece: tactical reasoner). THE GAME'S OWN DRIVER of cs_tactics::surround:
//! it lists every placement of a set of units (the holder's leader and the units named, against a lone leader to move) as a text of the game, lets the rules accept or refuse each, reads the picture of each accepted state and prints what the tally says.
//! Rules ingestion: this file names the game; the module it drives does not. What is GIVEN is read from rules/given/chess (the royal kind, the worths) and said as given in the print.
//!   cargo run --release -p cs_tactics --example surround_print -- rook queen bishop knight knight+knight bishop+knight bishop+bishop rook+rook
//! `--all` as the first argument prints every best failure; without it the one-sided ones are printed and the others counted.
//! THE MOVED ARRANGEMENT: for a best failure whose every step goes toward one end of the board, the example's units are all moved that way, place by place through the board's own steps (layer 1), until the places left free are absent, and the rules are asked
//! what stands there. That is "the move that forces the leader back, applied where there is no back".
//! Every number is an OBS line. A listing is every placement, so "none" is a statement about the whole class the rules accept, not about a sample.
#![allow(dead_code)]
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::serde_json::Value;
use cs_tactics::sheet::base_graph::Static;
use cs_tactics::sheet::Names;
use cs_tactics::surround::{closing, inside, read, toward, Mask, Tally};
use std::collections::HashMap;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../rules");

pub fn world() -> (KernelGame, Static) {
    let g = KernelGame::new("chess", 518).unwrap();
    let text = std::fs::read_to_string(format!("{ROOT}/chess.gdl")).unwrap();
    let steps = g.steps(&text, &["diagonal_of".to_string(), "step".to_string()], &[("square".to_string(), vec!["file".to_string(), "rank".to_string()])]).unwrap();
    let st = Static::new(&steps, &Names::new(g.place_names().into_owned(), g.kind_names(), g.roles())).unwrap();
    (g, st)
}

pub fn letter(kind: &str) -> char { match kind { "queen" => 'Q', "rook" => 'R', "bishop" => 'B', "knight" => 'N', "king" => 'K', _ => panic!("no letter for {kind}") } }

/// The text of the game for the holder's units on `at` (place = file * 8 + rank, the kernel's numbering) and the lone leader on `lone`, the lone leader to move.
pub fn text(units: &[(char, usize)], lone: usize) -> String {
    let mut b = [' '; 64];
    for &(c, p) in units { b[p] = c; }
    b[lone] = 'k';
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
    out + " b - - 0 1"
}

fn names(st: &Static, m: Mask) -> String {
    let v: Vec<&str> = (0..st.directions.len()).filter(|d| m >> d & 1 == 1).map(|d| st.directions[d].as_str()).collect();
    if v.is_empty() { "nothing".to_string() } else { v.join(",") }
}

/// The placement numbered `tag` of `kinds` (the holder's leader first) with the lone leader on `lone`.
pub fn placement(kinds: &[char], lone: usize, mut tag: u64) -> Vec<(char, usize)> {
    let _ = lone;
    kinds.iter().map(|&c| { let p = (tag % 64) as usize; tag /= 64; (c, p) }).collect()
}

pub fn listing(g: &KernelGame, st: &Static, leader: u8, kinds: &[char]) -> (Tally, u64, u64) {
    let per: u64 = 64u64.pow(kinds.len() as u32);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let parts: Vec<(Tally, u64, u64)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|t| sc.spawn(move || {
            let (mut tally, mut refused, mut unread) = (Tally::new(), 0u64, 0u64);
            for lone in (0..64usize).filter(|l| l % threads == t) {
                'next: for tag in 0..per {
                    let units = placement(kinds, lone, tag);
                    for i in 0..units.len() { if units[i].1 == lone { continue 'next; } for j in 0..i { if units[j].1 == units[i].1 { continue 'next; } } }
                    // two units of one kind: one order only
                    for i in 1..units.len() { for j in 1..i { if units[j].0 == units[i].0 && units[j].1 > units[i].1 { continue 'next; } } }
                    let Ok(game) = KernelGame::from_fen("chess", &text(&units, lone)) else { refused += 1; continue };
                    match read(&game, st, &game.initial(), leader) { Some(p) => tally.add(&p, lone as u64 * per + tag), None => unread += 1 }
                }
            }
            (tally, refused, unread)
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let _ = g;
    let mut all = (Tally::new(), 0, 0);
    for (t, r, u) in parts { all.0.merge(t); all.1 += r; all.2 += u; }
    all
}

fn main() {
    let (g, st) = world();
    let given = |f: &str| -> Value { cs_rep::serde_json::from_str(&std::fs::read_to_string(format!("{ROOT}/given/chess/{f}")).unwrap()).unwrap() };
    let royal = given("royal.json")["royal"].as_str().unwrap().to_string();
    let worth: HashMap<String, i64> = given("worth.json")["heads"]["odds_effect"]["kind_values"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect();
    let leader = g.kind_names().iter().position(|k| *k == royal).unwrap() as u8;
    println!("OBS given: royal kind {royal}; worths {:?} (rules/given/chess, origin GIVEN)", { let mut w: Vec<_> = worth.iter().collect(); w.sort(); w });
    println!("OBS board: {} directions {:?}", st.directions.len(), st.directions);
    let all = std::env::args().nth(1).as_deref() == Some("--all");
    let sets: Vec<Vec<String>> = std::env::args().skip(1).filter(|a| a != "--all").map(|a| a.split('+').map(|s| s.to_string()).collect()).collect();
    let per = |kinds: &Vec<char>| 64u64.pow(kinds.len() as u32);
    let show = |kinds: &Vec<char>, tag: u64| -> String { let p = per(kinds); text(&placement(kinds, (tag / p) as usize, tag % p), (tag / p) as usize) };
    let mut ends: HashMap<String, Vec<(usize, bool)>> = HashMap::new();
    for set in &sets {
        let name = format!("{royal}+{} against a lone {royal}", set.join("+"));
        let mut kinds = vec![letter(&royal)];
        kinds.extend(set.iter().map(|k| letter(k)));
        let lead: i64 = set.iter().map(|k| worth[k]).sum();
        let t0 = std::time::Instant::now();
        let (tally, refused, unread) = listing(&g, &st, leader, &kinds);
        println!("\nOBS SET {name}: states read {}, placements the rules refuse {refused}, pictures not readable {unread}, states with another unit's step {}, {:.1} s", tally.states, tally.others, t0.elapsed().as_secs_f64());
        let contexts = tally.contexts();
        let open: Mask = 0;
        let mut any_end = false;
        let mut by_size: Vec<(usize, bool)> = vec![];
        for &(c, places) in &contexts {
            let (n, distinct) = tally.same_everywhere(c);
            let cases = tally.cases(c);
            let e = tally.end(c);
            any_end |= e.is_some();
            by_size.push((c.count_ones() as usize, e.is_some()));
            let _ = n;
            println!("OBS   absent [{}] ({places} leader places): {} distinct pictures; among those places {} distinct sets of pictures and {} distinct conclusions (1 = the same wherever the leader stands); end stands: {}; stuck stands: {}",
                names(&st, c), cases.len(), distinct, tally.conclusions_same(c).1, e.map(|t| show(&kinds, t)).unwrap_or("NO".into()), tally.stuck(c).map(|t| show(&kinds, t)).unwrap_or("NO".into()));
        }
        ends.insert(set.join("+"), by_size);
        println!("OBS   GIVEN PREDICTION: the holder is ahead by {lead}, so the holder can end the game. READ: the end stands somewhere: {}. {}", if any_end { "YES" } else { "NO" },
            if lead > 0 && !any_end { "SURPRISE: ahead by the given worths and the end can stand nowhere" } else if any_end && tally.end(open).is_none() { "The end stands only where places are absent." } else { "" });
        for borne in [true, false] {
            if tally.end(open).is_some() && borne { println!("OBS   open board, leader borne on: the end stands, so there is no difference to close"); continue; }
            let fails: Vec<(Mask, u64, u64)> = tally.least_free(open, borne).into_iter().filter(|f| f.0 != 0).collect();
            let sided = fails.iter().filter(|f| !toward(&st, f.0).is_empty()).count();
            let mut sizes: Vec<u32> = fails.iter().filter(|f| toward(&st, f.0).is_empty()).map(|f| f.0.count_ones()).collect();
            sizes.sort();
            println!("OBS   open board, leader {}: {} best failures (free sets least by inclusion); {sided} one-sided (every step toward one end of the board), {} not, of sizes {:?}",
                if borne { "borne on (it must step)" } else { "not borne on (it must step, having no other unit)" }, fails.len(), fails.len() - sided, sizes);
            for (diff, n, tag) in fails {
                let to = toward(&st, diff);
                if to.is_empty() && !all { continue; }
                let closes = closing(&contexts, diff);
                let kept: Vec<String> = closes.iter().map(|&c| format!("[{}] {}", names(&st, c), if borne { if tally.end(c).is_some() { "end stands" } else { "END DOES NOT STAND" } } else if tally.stuck(c).is_some() { "stuck stands" } else { "stuck does not stand" })).collect();
                println!("OBS     leaves free [{}] ({n} states, e.g. {}); toward {:?}; absent under: {}", names(&st, diff), show(&kinds, tag), to.iter().map(|&e| st.directions[e].as_str()).collect::<Vec<_>>(), if kept.is_empty() { "no mask met".to_string() } else { kept.join("; ") });
                for &e in &to {
                    let p = per(&kinds);
                    let examples = tally.tags(open, diff, borne);
                    let mut verdicts: std::collections::BTreeMap<String, (usize, String)> = Default::default();
                    for &tg in &examples {
                        let (mut lone, mut units) = ((tg / p) as usize, placement(&kinds, 0, tg % p));
                        let verdict = loop {
                            if (0..st.directions.len()).filter(|d| diff >> d & 1 == 1).all(|d| st.next[d][lone].is_none()) {
                                break match KernelGame::from_fen("chess", &text(&units, lone)) {
                                    Err(_) => "the rules refuse the board".to_string(),
                                    Ok(game) => match read(&game, &st, &game.initial(), leader) { Some(pic) if pic.ended() => "THE END".to_string(), Some(pic) if pic.stuck() => "STUCK (no step, not borne on)".to_string(), Some(_) => "a place is still free".to_string(), None => "not readable".to_string() },
                                };
                            }
                            let step = |q: usize| st.next[e][q].map(|x| x as usize);
                            let (Some(l2), Some(u2)) = (step(lone), units.iter().map(|&(c, q)| step(q).map(|x| (c, x))).collect::<Option<Vec<_>>>()) else { break "a unit leaves the board first".to_string() };
                            lone = l2; units = u2;
                        };
                        let v = verdicts.entry(verdict).or_insert((0, text(&units, lone)));
                        v.0 += 1;
                    }
                    let said: Vec<String> = verdicts.iter().map(|(k, v)| format!("{k}: {} (e.g. {})", v.0, v.1)).collect();
                    println!("OBS       THE SAME ARRANGEMENT MOVED toward {} until those places are absent, {} examples (one a leader place): {}", st.directions[e], examples.len(), said.join("; "));
                }
            }
        }
    }
    // JOINING BRANCHES: what a wider kind cannot close a narrower kind cannot close
    let bare = KernelGame::from_fen("chess", "8/8/8/8/8/8/8/K6k b - - 0 1").unwrap();
    let kn = g.kind_names();
    for a in &sets { for b in &sets {
        if a.len() != 1 || b.len() != 1 || a == b { continue; }
        let (ka, kb) = (kn.iter().position(|k| *k == a[0]).unwrap() as u8, kn.iter().position(|k| *k == b[0]).unwrap() as u8);
        if !inside(&bare, &bare.initial(), 0, ka, kb) { continue; }
        let (ea, eb) = (&ends[&a[0]], &ends[&b[0]]);
        let predicted: Vec<bool> = eb.iter().map(|x| x.1).collect();
        let broken = ea.iter().zip(eb.iter()).filter(|(x, y)| x.1 && !y.1).count();
        println!("\nOBS JOIN: what a {} bears on lies inside what a {} bears on, from every place. So where the end cannot stand with the {} it cannot stand with the {}. Masks where the {} has no end: {}; of those the {} has an end at {broken} (0 = the joined statement holds on the listing)",
            a[0], b[0], b[0], a[0], b[0], predicted.iter().filter(|x| !**x).count(), a[0]);
    } }
}
