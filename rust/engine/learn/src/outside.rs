//! PLAN 79.23 PART C: THE UCI TEACHER, moved up out of the rules' crate (it is no part of the rules): an outside engine that speaks the chess family's engine protocol, driven over its pipes. TRAINING ONLY (see `watch::Teacher`):
//! nothing of the decision path may depend on it. Names the protocol's words, so it is one of the files the generic scan of tests/test_plan78.py allows.
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Uci { child: Child, input: ChildStdin, output: BufReader<ChildStdout> }

impl Uci {
    pub fn start(path: &str, options: &[(String, String)]) -> std::io::Result<Uci> {
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let input = child.stdin.take().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut u = Uci { child, input, output };
        u.send("uci")?;
        u.until("uciok")?;
        for (k, v) in options { u.send(&format!("setoption name {k} value {v}"))?; }
        u.send("isready")?;
        u.until("readyok")?;
        Ok(u)
    }
    pub fn send(&mut self, s: &str) -> std::io::Result<()> { writeln!(self.input, "{s}")?; self.input.flush() }
    fn until(&mut self, word: &str) -> std::io::Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 { return Err(std::io::Error::other("the engine closed its output")); }
            if line.starts_with(word) { return Ok(line.trim().to_string()); }
        }
    }
    /// The engine's move after `position <start> moves ...` within `movetime_ms`.
    pub fn best(&mut self, start: &str, moves: &[String], movetime_ms: u64) -> std::io::Result<String> {
        let ms = if moves.is_empty() { String::new() } else { format!(" moves {}", moves.join(" ")) };
        self.send(&format!("position {start}{ms}"))?;
        self.send(&format!("go movetime {movetime_ms}"))?;
        let l = self.until("bestmove")?;
        Ok(l.split_whitespace().nth(1).unwrap_or("0000").to_string())
    }
}

impl Uci {
    /// PLAN 81: THE ENGINE'S LINES at a position given as the game's own text of a state, at a fixed depth (multi-line mode, the count of lines set as the option
    /// `MultiPV` at the start): (the first move of a line, its score as the engine words it, `cp N` or `mate N`), the best line first. Only the last report of each
    /// line is kept.
    pub fn lines(&mut self, state_text: &str, depth: u32) -> std::io::Result<Vec<(String, String)>> {
        self.send(&format!("position fen {state_text}"))?;
        self.send(&format!("go depth {depth}"))?;
        let mut by: std::collections::BTreeMap<u32, (String, String)> = Default::default();
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 { return Err(std::io::Error::other("the engine closed its output")); }
            if line.starts_with("bestmove") { break; }
            if !line.starts_with("info") { continue; }
            let w: Vec<&str> = line.split_whitespace().collect();
            let at = |k: &str| w.iter().position(|x| *x == k);
            let (Some(s), Some(pv)) = (at("score"), at("pv")) else { continue };
            let n: u32 = at("multipv").and_then(|i| w.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(1);
            if let (Some(kind), Some(v), Some(m)) = (w.get(s + 1), w.get(s + 2), w.get(pv + 1)) { by.insert(n, (m.to_string(), format!("{kind} {v}"))); }
        }
        Ok(by.into_values().collect())
    }
}

impl Uci {
    /// PLAN 81: the engine's move at a position given as the game's own text of a state, at a fixed depth.
    pub fn best_at_depth(&mut self, state_text: &str, depth: u32) -> std::io::Result<String> {
        self.send(&format!("position fen {state_text}"))?;
        self.send(&format!("go depth {depth}"))?;
        let l = self.until("bestmove")?;
        Ok(l.split_whitespace().nth(1).unwrap_or("0000").to_string())
    }
}

impl Uci {
    /// PLAN 83: THE ENGINE'S LINES WITH THEIR SCORES AS NUMBERS, the best first: (the first move, the score for the side to move in the engine's own unit, the
    /// expected score of the game for the side to move from the engine's three chances). The options `MultiPV` and `UCI_ShowWDL true` are set at the start. A
    /// line the engine words as a forced end in N is given the score `end_score` with the sign of N. A line with no three chances is left out.
    pub fn lines_scored(&mut self, state_text: &str, depth: u32, end_score: f64) -> std::io::Result<Vec<(String, f64, f64)>> {
        self.send(&format!("position fen {state_text}"))?;
        self.send(&format!("go depth {depth}"))?;
        let mut by: std::collections::BTreeMap<u32, (String, f64, f64)> = Default::default();
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 { return Err(std::io::Error::other("the engine closed its output")); }
            if line.starts_with("bestmove") { break; }
            if !line.starts_with("info") { continue; }
            let w: Vec<&str> = line.split_whitespace().collect();
            let at = |k: &str| w.iter().position(|x| *x == k);
            let (Some(s), Some(pv), Some(c)) = (at("score"), at("pv"), at("wdl")) else { continue };
            let n: u32 = at("multipv").and_then(|i| w.get(i + 1)).and_then(|x| x.parse().ok()).unwrap_or(1);
            let num = |i: usize| w.get(i).and_then(|x| x.parse::<f64>().ok());
            let (Some(kind), Some(v), Some(m), Some(win), Some(draw), Some(loss)) = (w.get(s + 1), num(s + 2), w.get(pv + 1), num(c + 1), num(c + 2), num(c + 3)) else { continue };
            let score = if *kind == "mate" { end_score * v.signum() } else { v };
            by.insert(n, (m.to_string(), score, (win + draw / 2.0) / (win + draw + loss).max(1.0)));
        }
        Ok(by.into_values().collect())
    }
}

impl Drop for Uci {
    fn drop(&mut self) { let _ = self.send("quit"); let _ = self.child.wait(); }
}


/// TRAINING ONLY (see cs_learn::watch::Teacher): nothing of the decision path may depend on this module.
/// The UCI engine as a game's move source at a fixed move time (the learning layer's `Teacher`, implemented in cs_learn's terms by the caller).
pub struct UciTeacher { pub eng: Uci, pub movetime_ms: u64, pub start: String }

impl UciTeacher {
    pub fn new(path: &str, options: &[(String, String)], movetime_ms: u64) -> Option<UciTeacher> {
        Uci::start(path, options).ok().map(|eng| UciTeacher { eng, movetime_ms, start: "startpos".into() })
    }
    pub fn begin(&mut self, start: &str) { self.start = start.to_string(); let _ = self.eng.send("ucinewgame"); }
    pub fn answer(&mut self, moves: &[String]) -> Option<String> { self.eng.best(&self.start, moves, self.movetime_ms).ok() }
}
