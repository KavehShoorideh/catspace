//! PLAN 79.77 STEP 1, THE PRINT OF THE PICTURES AND THEIR DISTANCES (SYSTEM_SPEC 11 block "The number that must fall is the distance to the nearest imagined end"; ledger rows 84, 83, 75). This file names the game and its units (a driver; the reasoning it drives, `cs_tactics::drive::picture_far`, names none).
//! For a position: every picture of the end set (`drive::end_set`) with `ours`, `farthest` and `total`, the nearest first; and the same after each own move named on the command line (`--after a1a4,a1c1,a1a5`: from place, to place), the other side then to move passed (as the drop reads a position).
//!   cargo run --release -p cs_decision --example picture_print -- "<position text>" <k> [--after f1t1,f2t2,...] [--nodes N]
//! Every number is an OBS line.
#![allow(dead_code)]
#[path = "../../tactics/examples/endpicture_print.rs"]
mod driver;
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::rules::{Ruled, StateText};
use cs_game::Game;
use cs_tactics::drive::{driven, pictures, picture_far};
use driver::{judge, leader_kind, world, GAME, ROOT};

type R = Ruled<KernelGame>;
fn ruled() -> R { Ruled::open(KernelGame::new(GAME, 518).unwrap(), GAME, std::path::Path::new(ROOT), "learned/chess/graph_vocabulary.json").unwrap() }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let (_, st) = world(GAME);
    let g = ruled();
    let j = judge(GAME);
    let leader = leader_kind(&KernelGame::new(GAME, 518).unwrap(), GAME);
    let places = g.place_names();
    let k: u32 = args[1].parse().unwrap();
    let nodes: u64 = flag("--nodes").and_then(|x| x.parse().ok()).unwrap_or(400_000);
    let mut s = KernelGame::from_fen(GAME, &args[0]).unwrap().initial();
    let mut steps: Vec<String> = vec!["start".into()];
    if let Some(a) = flag("--after") { steps.extend(a.split(',').map(|x| x.to_string())); }
    for label in steps {
        let state = if label == "start" { s.clone() } else {
            let (f, t) = label.split_at(2);
            let pf = places.iter().position(|p| p == f).expect("a place") as u16;
            let pt = places.iter().position(|p| p == t).expect("a place") as u16;
            let m = g.find_step(&s, pf, pt).expect("a legal step");
            g.apply(&s, &m)
        };
        let sm = state.clone();
        let pics = pictures(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, &sm);
        let drv = driven(&g, &j, 0, leader, &sm);
        println!("OBS 79.77 position after {label}: {}  ({} pictures readable, the driven unit's region {} places)", g.state_text(&state), pics.len(), drv.as_ref().map_or(0, |d| d.region.len()));
        let mut rows: Vec<(u32, u32, u32, String)> = vec![];
        let t0 = std::time::Instant::now();
        let mut none = 0usize;
        for p in &pics {
            match drv.as_ref().and_then(|d| picture_far(&mut cs_rep::working::WorkingMemory::new(), &g, &st, &j, 0, leader, p, &sm, d)) {
                Some(f) => rows.push((f.total, f.ours, f.farthest, places[p.place as usize].clone())),
                None => none += 1,
            }
        }
        println!("OBS 79.77   {} pictures have a distance, {} have none (our units cannot make them); {:.3} s for all", rows.len(), none, t0.elapsed().as_secs_f64());
        if let Some(w) = flag("--ways") {
            let a = cs_tactics::endpicture::EndAsk { game: &g, board: &st, state: &sm, asker: 0, target: cs_tactics::endpicture::Target { side: 1, kind: leader, ask: cs_tactics::endpicture::Ask::Ended }, limits: cs_tactics::endpicture::Limits { k, nodes }, judge: &j, prior: None, xray: true };
            let q = places.iter().position(|p| *p == w).unwrap() as u16;
            if let (Some(e), _) = cs_tactics::endpicture::imagine_at(&a, q, nodes) { println!("OBS 79.77 ways at {w}: price {} lacks {:?} kept {:?} ways {:?}", e.price, e.lacks(), e.kept(), e.ways.iter().map(|x| x.moves.clone()).collect::<Vec<_>>()); }
        }
        rows.sort();
        for (t, o, f, p) in rows.iter().take(12) { println!("OBS 79.77   picture at {p}: ours {o} farthest {f} total {t}"); }
        if let Some(r) = rows.first() { println!("OBS 79.77   nearest after {label}: {} total {} (ours {}, farthest {})", r.3, r.0, r.1, r.2); }
        let _ = &mut s;
    }
}

