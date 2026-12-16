//! PLAN 85, THE BONE `TEACHER` FILLED (SYSTEM_SPEC 9, "THE BONES OF THE LEARNING LOOP"; ledger row 137; Kaveh 2026-12-15: "yep" to the labels behind the
//! teacher's door with a memory, so that runs repeat). The question: which move is right here? The door is `line::Teacher` (its lines at a state, the best
//! first). LEARNING ONLY: nothing of a decision reads a teacher. Game-free: a game is read through `Game` and `StateText`; the program asked is named by the caller.
//! THE DEFECT THIS MENDS, traced (plan 85): the labels of fresh positions were made by a function of the harness that kept one engine a thread and asked it
//! position after position; the engine's own table of what it had searched carried over from one position to the next, the threads took positions in a racing
//! order, so the same position got a different label from run to run (two runs of one build: the same wake games, 287 and 294 misses). THE RULE: A LABEL IS A
//! FUNCTION OF THE POSITION AND OF THE TEACHER'S CARD, NOTHING ELSE. So the engine is told a new game before every position (it forgets), and every answer is
//! kept in a memory file and never asked twice.
//! INTERFACE.
//!   `OutsideEngine::open(program, memory file, depth, lines, end_score) -> Arc<OutsideEngine>`: `impl line::Teacher<G>` for every game with a text of its
//!       states. The memory: one position a line, `<the state's text><TAB><move> <score> <expected>;...` or `-`, read at the start and added to. One engine a
//!       thread. `clock()`: asked, of them answered from the memory, the engine's seconds summed over the threads. `card()`: what it is, for a printed line.
//!       THE MEMORY FILE BELONGS TO ONE CARD: the caller names the file by the depth and the count of lines.
//!   `label_of(teacher, kit, state, moves) -> Option<(accepted flags, the teacher's first move)>`: THE LABEL OF A DECISION, one rule for every kind of teacher:
//!       the accepted moves are the first moves of the lines whose score equals the best line's. None where the teacher cannot say or its first move is not legal.
//!   PLAN 88: `read_memory(text)` THE ONE READER OF A MEMORY FILE (the format above). `Remembered::open(memory file)`: A SECOND KIND OF TEACHER, THE MEMORY ALONE:
//!       what an `OutsideEngine` wrote, read once and never added to; it starts no program, so a position its memory does not hold has no answer (None).
//!       `told(text)` the lines held for a position by its text. For the harnesses that must not ask the engine (`cycle::space`).
//! Called by the harness (the wake's labels, the labels a measure asks for, the reader of lines).
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cs_game::rules::StateText;
use cs_game::Game;

use super::corpus::Kit;
use super::line::{Teacher, Told};
use crate::outside::Uci;

#[derive(Debug, Default, Clone, Copy)]
pub struct TeachClock { pub asked: u64, pub from_memory: u64, pub seconds: f64 }

thread_local! { static ENGINES: RefCell<HashMap<u64, Option<Uci>>> = RefCell::new(HashMap::new()); }
static NEXT: AtomicU64 = AtomicU64::new(0);

/// KIND OF TEACHER: an outside engine by its own search to a fixed depth, in its multi-line mode, with a memory.
pub struct OutsideEngine { id: u64, program: String, pub depth: u32, pub lines: u32, pub end_score: f64, map: Mutex<HashMap<String, Option<Vec<Told>>>>, file: Mutex<std::fs::File>, clock: Mutex<TeachClock> }

impl OutsideEngine {
    pub fn open(program: &str, memory: &std::path::Path, depth: u32, lines: u32, end_score: f64) -> Arc<OutsideEngine> {
        let map = read_memory(&std::fs::read_to_string(memory).unwrap_or_default());
        let file = std::fs::OpenOptions::new().create(true).append(true).open(memory).expect("the teacher's memory file opens");
        Arc::new(OutsideEngine { id: NEXT.fetch_add(1, Ordering::Relaxed), program: program.to_string(), depth, lines, end_score, map: Mutex::new(map), file: Mutex::new(file), clock: Mutex::new(TeachClock::default()) })
    }
    pub fn clock(&self) -> TeachClock { *self.clock.lock().unwrap() }
    pub fn card(&self) -> String { format!("the outside engine `{}` by its own search to depth {}, {} lines, told a new game before every position; a line that ends the game scores {}", self.program, self.depth, self.lines, self.end_score) }
    pub fn remembered(&self) -> usize { self.map.lock().unwrap().len() }
}

impl OutsideEngine {
    /// The lines at a position given by its text, ON DEMAND: from the memory where it holds the position, else asked of the engine now and written to the memory.
    pub fn told_text(&self, text: &str) -> Option<Vec<Told>> {
        use std::io::Write;
        let text = text.to_string();
        if let Some(x) = self.map.lock().unwrap().get(&text) { let mut c = self.clock.lock().unwrap(); c.asked += 1; c.from_memory += 1; return x.clone(); }
        let t = std::time::Instant::now();
        let got = ENGINES.with(|e| {
            let mut e = e.borrow_mut();
            let eng = e.entry(self.id).or_insert_with(|| Uci::start(&self.program, &[("Threads".into(), "1".into()), ("Hash".into(), "16".into()), ("MultiPV".into(), self.lines.to_string()), ("UCI_ShowWDL".into(), "true".into())]).ok());
            // the engine forgets what it searched before: the answer is then a function of the position alone
            eng.as_mut().and_then(|e| { e.send("ucinewgame").ok()?; e.lines_scored(&text, self.depth, self.end_score).ok() })
        });
        let told: Option<Vec<Told>> = got.filter(|v| !v.is_empty()).map(|v| v.into_iter().map(|(mv, score, expected)| Told { mv, score, expected }).collect());
        {
            // two threads may have asked the same position at once: the first answer written stands
            let mut m = self.map.lock().unwrap();
            if !m.contains_key(&text) {
                writeln!(self.file.lock().unwrap(), "{text}\t{}", told.as_ref().map(|v| v.iter().map(|l| format!("{} {} {}", l.mv, l.score, l.expected)).collect::<Vec<_>>().join(";")).unwrap_or_else(|| "-".into())).expect("the teacher's memory file is written");
                m.insert(text, told.clone());
            }
        }
        let mut c = self.clock.lock().unwrap(); c.asked += 1; c.seconds += t.elapsed().as_secs_f64();
        told
    }
}

impl<G: Game + StateText> Teacher<G> for OutsideEngine {
    fn lines(&self, k: &Kit<G>, s: &G::State) -> Option<Vec<Told>> { self.told_text(&k.game.state_text(s)) }
}

/// THE TEACHER ASKED BY THE TEXT OF A POSITION (plan 88; Kaveh 2026-12-16: "Labels should be on demand"). Two kinds: `OutsideEngine` answers from its memory and asks the
/// engine where the memory does not hold the position, then remembers; `Remembered` only reads a memory and never starts the engine (the tests' kind).
pub trait ByText: Send + Sync {
    fn told(&self, text: &str) -> Option<Vec<Told>>;
    fn held(&self) -> usize;
}
impl ByText for OutsideEngine {
    fn told(&self, text: &str) -> Option<Vec<Told>> { self.told_text(text) }
    fn held(&self) -> usize { self.remembered() }
}
impl ByText for Remembered {
    fn told(&self, text: &str) -> Option<Vec<Told>> { Remembered::told(self, text).map(|x| x.to_vec()) }
    fn held(&self) -> usize { self.remembered() }
}

/// Ask the teacher for every text on `threads` threads, so that what follows finds each in the memory; returns how many it was asked and the seconds of the wall.
pub fn ask_all(teacher: &dyn ByText, texts: &[String], threads: usize) -> (usize, f64) {
    let t = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| { for _ in 0..threads.clamp(1, texts.len().max(1)) { sc.spawn(|| loop { let i = next.fetch_add(1, Ordering::Relaxed); if i >= texts.len() { break; } let _ = teacher.told(&texts[i]); }); } });
    (texts.len(), t.elapsed().as_secs_f64())
}

/// THE ONE READER OF A MEMORY FILE: one position a line, `<the state's text><TAB><move> <score> <expected>;...`, or `-` where the engine said nothing.
pub fn read_memory(text: &str) -> HashMap<String, Option<Vec<Told>>> {
    let read = |v: &str| if v == "-" { None } else { Some(v.split(';').filter_map(|x| { let w: Vec<&str> = x.split(' ').collect(); Some(Told { mv: w.first()?.to_string(), score: w.get(1)?.parse().ok()?, expected: w.get(2)?.parse().ok()? }) }).collect()) };
    text.lines().filter_map(|l| l.split_once('\t').map(|(a, b)| (a.to_string(), read(b)))).collect()
}

/// KIND OF TEACHER: THE MEMORY ALONE (PLAN 88; see the head). Read only: nothing is written and no program is started.
pub struct Remembered { map: HashMap<String, Option<Vec<Told>>> }

impl Remembered {
    pub fn open(memory: &std::path::Path) -> Result<Remembered, String> {
        let text = std::fs::read_to_string(memory).map_err(|e| format!("the teacher's memory {}: {e}", memory.display()))?;
        Ok(Remembered::of_text(&text))
    }
    pub fn of_text(text: &str) -> Remembered { Remembered { map: read_memory(text) } }
    /// The lines held for a position by its text, best first; None where the memory does not hold it or holds that the engine said nothing.
    pub fn told(&self, text: &str) -> Option<&[Told]> { self.map.get(text).and_then(|x| x.as_deref()) }
    /// How many positions the memory holds.
    pub fn remembered(&self) -> usize { self.map.len() }
}

impl<G: Game + StateText> Teacher<G> for Remembered {
    fn lines(&self, k: &Kit<G>, s: &G::State) -> Option<Vec<Told>> { self.told(&k.game.state_text(s)).map(|x| x.to_vec()) }
}

/// THE LABEL OF A DECISION (see the head): which of `moves` the teacher accepts, and the teacher's first move among them.
pub fn label_of<G: Game>(teacher: &dyn Teacher<G>, kit: &Kit<G>, state: &G::State, moves: &[G::Move]) -> Option<(Vec<bool>, u16)> {
    let lines = teacher.lines(kit, state)?;
    let top = lines.first()?.score;
    let accepted: Vec<&str> = lines.iter().filter(|l| l.score == top).map(|l| l.mv.as_str()).collect();
    let names: Vec<String> = moves.iter().map(|m| kit.game.move_name(state, m)).collect();
    let best = names.iter().position(|n| n == accepted[0])?;
    Some((names.iter().map(|n| accepted.contains(&n.as_str())).collect(), best as u16))
}
