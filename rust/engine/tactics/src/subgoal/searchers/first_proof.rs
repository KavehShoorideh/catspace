//! PLAN 79.103, THE SEARCHER THAT RETURNS THE FIRST PROOF, KEPT UNDER ITS NAME (SYSTEM_SPEC 11 block "A searcher answers in bounds; searchers are kinds behind one door; the proposer proposes threats", (b); ledger rows 107, 96; piece: tactical reasoner, layer 4). It is `ArenaSearcher` of plans 79.91 to 79.102, MOVED here and RENAMED, its behaviour unchanged: the held answers of main (`answers_79_85`, `lines_79_100`) are its test, asked through `--searcher first_proof`.
//! WHAT IT DOES. It answers a YES OR NO for a goal. The arena's plan and the stretch against every reply read the goal; where the stretch is FORCED (the end of the game, a gain) the first first step that settles is a proof and ends the reading, and that one step is what is given to the decider (`Found::Options` of one way, `bounds: None`). A plain reading of units (no stretch) gives each step of the plans it read, unbounded.
//! WHY IT IS NOT THE ONE USED. For a gain the proofs differ in size and "forced" was treated as "all alike": the first that settles is not the best. The traced failure: record 8jpRQ, a forced gain of 1 (the units of worth 9 exchanged) was returned before a forced gain of 7 (the record's step), because a forced stretch is a yes or no and its first yes ends the reading (`stretch.rs` `stretch_item`, `choose_stretch`); the decider was given one step and no amount, so the better step never became a candidate (`ANALYST_PLAN.md`, "A FAILING POSITION TRACED" and "79.102 READ"). The decider needs an amount, the stop needs a bound, and one currency lets the pieces be compared and learned: that is `by_bounds::BoundsSearcher`, which is the one used (`roots::STANDARD_SEARCHER`).
//! WHAT IT STAYS GOOD FOR. The end of the game, where one proof is as good as another but for its length and the first step given is the same; and the REFERENCE the searcher by bounds is tested against (the first steps of the two agree for the end, plan 79.103 check (i)). It is also the walk's searcher (`plantree.rs`), which asks for one whole plan of a goal and no amount.
//! PLAN 79.106, THE CONTRACT OF A READING KEPT (SYSTEM_SPEC 11 block "The goals take turns ...", step (a); ledger row 111; it holds for this kind and for `by_bounds`, which wraps it: ONE OWNER OF THE READING).
//!   A reading of a goal at a position for a side is KEPT by the searcher for the length of the decision, under the goal (its aim, whose it is, its ends: `RootsReading::goal_key`; the position and the side are the decision's), for the end of the game (`Making::End`) and, since PLAN 79.107, for a GAIN (`Making::Gain(w)`: the worth is in the aim, so a gain of another worth is another goal). ONE KEY, ONE `Arena::deepen`, ONE SWITCH (`Limits::continue_reading`) for both kinds; there is no second mechanism. An asking of the same goal at a greater count of own moves CONTINUES it (`Arena::deepen`, stretch.rs): the positions and steps settled by the rules or by a proof stay as they are; what the count of own moves alone had closed is opened again with the new count (the positions of the last own move level of the old count that are not proven, and what hangs above them is settled again from its children; what was let go under a step that lives again is put back in the heap); nothing else is read again. WHAT HANGS BELOW A POSITION OPENED AGAIN is LET GO (`Pos::gone`: nothing refers to it, it is never put in the heap, never opened, and no scan of the positions counts it). THE ANSWER OF A CONTINUED READING IS THE ANSWER OF A READING FROM THE START AT THE SAME COUNT (the tests of sameness, `decision/tests/continue_79_106.rs` for the end and `continue_79_107.rs` for a gain). The budget of positions of a turn counts the positions opened in that turn; `SearchRecord::opened` is the turn's own and `SearchRecord::continued` says it was continued.
//!   THE GAIN'S FUNCTIONS (PLAN 79.107): the arena of a gain owns the one function it calls after its start, the gains on offer at a position (`Arena::gain_at`, `Long::gain_at`: shared, made once by `Seat::gain_read` of the seat of the decision and the worth, nothing of the call); the pictures of the stretch are made again at each asking, as the end's are. WHICH ANSWERS FIRST for a gain: the working memory's settled first steps (`RootsReading::recalled`, plan 79.103) answer a gain asked at a count they were read to and read nothing; only where they do not suffice is the reading kept continued, and where none is kept it is made. Not kept: a reading that settled (a proof is not asked deeper), a reading that spent its budget (a deeper asking is not made of it). `Limits::continue_reading` (on by default) off makes every asking a reading from the start: for the sameness test and the comparison, not a default anyone turns off.
//! INTERFACE. `FirstProofSearcher { stretch, roots, gather, record }` implements `shell::Searcher` (the contract is in `shell.rs`); `ways_of_reading` and `record_of` are shared with `by_bounds::BoundsSearcher`, which reads with this one body (one owner of the reading; no second search).
use super::super::*;
use super::super::shell;
use super::super::record;

/// PLAN 79.104: the card of the first-proof kind (door `searcher`): REFERENCE; the assembly `before_79_103` keeps it.
pub const FIRST_PROOF_CARD: shell::KindCard = shell::KindCard { door: "searcher", name: "first_proof", why: "returns the first step that proves a goal: a yes or no, no amount", standing: shell::KindStanding::Reference, reason: "for a gain the proofs differ in size and the first that settles is not the best (a forced gain of 1 was returned before a forced gain of 7), so the decider was given one step and no amount; it stays right for the end of the game and is what the searcher by bounds is tested against", evidence: "docs/ANALYST_PLAN.md: 79.102 BUILT; 79.103 BUILT" };
use cs_rep::working::WorkingMemory;


/// THE SEARCHER THAT RETURNS THE FIRST PROOF (see the head of this file): the arena's plan and the stretch against every reply. `search` takes a made proposal and answers with the three answers of the shell and the reading they were taken from. A proposal that is a goal (the walk's) is read by `analyse` (the one arena, the one heap, the stretch asked of the nearer pictures the proposer gave); a proposal of roots (a root of `decide`) is read by `roots::RootsReading`. Rows: where the gatherer is on, one SIMULATION row is written when the searcher answers.
pub struct FirstProofSearcher<'g, 'r, 'p, G: Game + Placed, J: Judge> {
    /// the caller's stretch, whose pictures are the proposer's `below`
    pub stretch: Option<&'r Stretching<'p, G::State>>,
    /// the reading of roots (`decide` gives it; the walk does not)
    pub roots: Option<crate::roots::RootsReading<'r, G, J>>,
    pub gather: shell::Gathering<'g>,
    /// PLAN 79.102: the standard record of the last proposal answered (made only where `Limits::record` is on; taken by `Searcher::take_record`)
    pub record: Option<record::SearchRecord>,
}

/// The ways a reading of one goal gives: each whole plan of the goal (the cheapest first), its chance proven where a stretch was settled against every reply, else unread (nothing was read against the replies).
pub(crate) fn ways_of_reading(an: &Analysis) -> Vec<shell::Way> {
    let chance = if matches!(an.stretches.first(), Some(Some(Drop::Found(_)))) { Outlook::Proven } else { Outlook::Unread };
    let serves = an.root_ids.first().copied().unwrap_or(0);
    let mut plans: Vec<Vec<(Place, Place)>> = an.plans.clone();
    if plans.is_empty() { if let Some(p) = &an.plan { plans.push(p.steps.iter().map(|s| (s.from, s.to)).collect()); } }
    plans.into_iter().filter(|p| !p.is_empty()).map(|plan| shell::Way { first: plan[0], single_moves: single_moves(true, plan.len() as u32, false), gives_up: 0, chance, plan, serves, held: None, bounds: None }).collect()
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> FirstProofSearcher<'g, 'r, 'p, G, J> {
    /// PLAN 79.102: THE SEARCHER'S STANDARD RECORD of one answer (SYSTEM_SPEC 11 "Every functional piece of a decision gives a standard output ..."; ledger row 106). The goal and what it was asked to, the verdict the answer says, the first step given to the decider, and EVERY first step the reading met: those the stretch listed at the roots of its pictures (`DropStats::tried`, with the outcomes the worth gives the end of a settled step's worst line, asked here where the reading's door holds the worth) and then the first steps of the ways the answer gave that the stretch did not list, each with what became of it. Reads nothing the answer did not read (the worth, asked again of a line, is a measure: no decision reads it).
    pub(crate) fn record_of(&self, at: &shell::At<G, J>, p: &shell::Proposal<'p, G::State>, s: &shell::Searched) -> record::SearchRecord {
        use record::{step_name, Fate, SearchRecord, SearchVerdict, Tried};
        let places = at.g.place_names();
        let aim = format!("{:?} of {}", p.aim, if p.ours { "ours" } else { "theirs" });
        let goal = match p.aim { shell::Making::Whole => format!("{aim}: {}", shell::proposal_text(p, &places)), _ => aim };
        let ways: &[shell::Way] = match &s.found { shell::Found::Options(w) => w, _ => &[] };
        let verdict = match &s.found {
            shell::Found::Options(w) if w.iter().any(|x| x.chance == Outlook::Proven) => SearchVerdict::Proven,
            shell::Found::Options(w) if w.is_empty() => SearchVerdict::Refuted,
            shell::Found::Options(_) => SearchVerdict::Unread,
            shell::Found::TooFar(tf) => SearchVerdict::TooFar(tf.why.clone()),
            shell::Found::Uncertain { .. } => SearchVerdict::Unread,
        };
        let returned = ways.first().map(|w| step_name(&places, w.first));
        // the first steps the stretch met: kept by the roots' reading where the answer is a gain (a reading that failed keeps them too), else in the stretch's own verdict
        let from_gain = self.roots.as_ref().map(|r| std::mem::take(&mut *r.tried.borrow_mut())).unwrap_or_default();
        let from_read = || -> Vec<(Tried, Option<Strat>)> { match s.read.as_ref().and_then(|r| r.stretches.first()) { Some(Some(Drop::Found(f))) => f.stats.tried.clone(), Some(Some(Drop::Silent { stats, .. })) => stats.tried.clone(), _ => vec![] } };
        // PLAN 79.103: a gain answered from what the working memory kept read no stretch: what the earlier reading met is not this answer's
        let from_kept = matches!(p.aim, shell::Making::Gain(_)) && self.roots.as_ref().is_some_and(|r| r.from_kept.get());
        let met = if from_kept { vec![] } else if from_gain.is_empty() { from_read() } else { from_gain };
        let mut tried: Vec<Tried> = met.into_iter().map(|(mut t, strat)| {
            if let (Some(st), Some(r)) = (&strat, &self.roots) { t.left = r.cx.line_left(st); }
            t
        }).collect();
        for w in ways {
            let name = step_name(&places, w.first);
            if tried.iter().any(|t| t.first_step == name) { continue; }
            let mut t = Tried { first_step: name, ..Default::default() };
            match (&w.held, w.chance) {
                (Some(h), Outlook::Proven) => { t.became = Fate::Settled; t.why = format!("the reading kept the goal after every reply: {}", h.label); }
                (Some(h), Outlook::Refuted /* NATURAL: read, not written here */) => { t.became = Fate::Dead; t.why = format!("a reply leaves the goal not kept: {}", h.label); }
                (Some(h), Outlook::Unread) => { t.became = Fate::NotRead; t.why = format!("no reply was read against it (a way that bears on the goal): {}", h.label); }
                (None, c) => { t.became = if c == Outlook::Proven { Fate::Settled } else { Fate::NotRead }; t.why = "a step of a plan that serves no goal of ours as a way of its own".into(); }
            }
            t.bounds = w.bounds;
            if let Some(h) = &w.held { t.own_moves = Some(h.own_moves); t.worst = h.gain.map(|g| format!("gain {g:+.3} in score")).unwrap_or_else(|| "not had".into()); t.left = h.line; }
            tried.push(t);
        }
        // the step given to the decider: the stretch's own mark where it names that step, else the first of that name
        if let Some(r) = &returned {
            if !tried.iter().any(|t| t.returned && &t.first_step == r) { for t in tried.iter_mut() { t.returned = false; } if let Some(t) = tried.iter_mut().find(|t| &t.first_step == r) { t.returned = true; } }
        } else { for t in tried.iter_mut() { t.returned = false; } }
        // PLAN 79.103: the bounds of each way given, put on the first step it names (the steps the stretch listed carry them too); the kind that answered; the positions the stretch opened
        for w in ways { let name = step_name(&places, w.first); if let Some(t) = tried.iter_mut().find(|t| t.first_step == name) { if t.bounds.is_none() { t.bounds = w.bounds; } } }
        let kind = if self.roots.as_ref().is_some_and(|r| r.proof.is_some()) && matches!(p.aim, shell::Making::End) { "proof_number" } else if self.roots.as_ref().is_some_and(|r| r.bounds) { "by_bounds" } else { "first_proof" }.to_string();
        let gain_turn = if matches!(p.aim, shell::Making::Gain(_)) && !from_kept { self.roots.as_ref().and_then(|r| r.gain_turn.borrow_mut().take()) } else { None };
        let (opened, opened_keys) = if from_kept { (0, vec![]) } else { match (s.read.as_ref().and_then(|r| r.stretch_stats.as_ref()), gain_turn) { (Some(st), _) => (st.expanded, st.opened_keys.clone()), (None, Some(t)) => t, _ => (0, vec![]) } };
        SearchRecord { goal, asked_to: p.within, verdict, returned, tried, kind: kind.clone(), opened, opened_keys, from_kept, continued: self.roots.as_ref().is_some_and(|r| r.continued_last.get()) && matches!(p.aim, shell::Making::End | shell::Making::Gain(_)), stretch: if kind == "proof_number" { s.read.as_ref().and_then(|r| r.trace.clone()) } else { None } }
    }
}

impl<'g, 'r, 'p, G: Game + Placed, J: Judge> shell::Searcher<'p, G, J> for FirstProofSearcher<'g, 'r, 'p, G, J> {
    fn name(&self) -> &'static str { "first_proof" }
    fn card(&self) -> shell::KindCard { FIRST_PROOF_CARD }
    fn answers_in_bounds(&self) -> bool { false }
    fn why(&self) -> &'static str { "the reference, not the one used for a decision: it answers a yes or no and returns the first step that proves the goal, and for a gain the proofs differ in size (record 8jpRQ: a forced gain of 1 was returned before a forced gain of 7); it stays right for the end of the game, where a proof is a proof, and is the reference the searcher by bounds is tested against" }
    fn take_record(&mut self) -> Option<record::SearchRecord> { self.record.take() }
    fn search(&mut self, at: &shell::At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits) -> shell::Searched { self.search_until(at, mem, p, below, limits, None) }
    /// PLAN 79.98: a proposal of roots (the end's, the plain readings of units) is read by `RootsReading::read` through `analyse_until` and may be set aside; the arena is kept in the roots' reading (`RootsReading::kept`) under `p.id` and taken up again by the next call for the same proposal (no goal made twice). A goal of the walk (`Making::Whole`) and the stretch for a gain (their functions are local to the reading) are read in one run, as before.
    fn search_until(&mut self, at: &shell::At<G, J>, mem: &mut WorkingMemory, p: &shell::Proposal<'p, G::State>, below: &dyn Fn(&mut WorkingMemory, &G::State) -> Vec<shell::Proposal<'p, G::State>>, limits: &Limits, until: Option<Key>) -> shell::Searched {
        // the stretch of the caller, its pictures the nearer sub-goals the proposer gives where the arena asks for them
        let pictures = |m: &mut WorkingMemory, s: &G::State| -> Vec<PictureAsk<G::State>> { below(m, s).into_iter().filter_map(|q| q.ask).collect() };
        let st = self.stretch.map(|st| Stretching { key: st.key.clone(), goal_kind: st.goal_kind.clone(), target: st.target, technique: st.technique.clone(), measure: st.measure.clone(), pictures: &pictures, show: st.show, end_at: st.end_at, gain_at: st.gain_at });
        let searched = match p.aim {
            shell::Making::Whole => match &p.goal {
                Some(goal) => {
                    let an = analyse(at.g, at.board, at.state, at.side, std::slice::from_ref(goal), &HOPEFUL_PRIORITY, at.judge, *limits, mem, st.as_ref());
                    let found = shell::Found::of_reading(&an, ways_of_reading(&an), limits);
                    shell::Searched { aside: None, found, read: Some(an), deeper: None }
                }
                None => shell::Searched { aside: None, found: shell::Found::Options(vec![]), read: None, deeper: None },
            },
            _ => match &self.roots {
                Some(r) => {
                    // the functions of the caller's stretch that outlive this call (the arena kept holds them)
                    let long: Long<'r, G::State> = Long::of(self.stretch);
                    let yielding = matches!(p.aim, shell::Making::End | shell::Making::Safety | shell::Making::TheirUnits(_) | shell::Making::OwnUnits(_));
                    // PLAN 79.106: the end of the game is read with its reading KEPT for the decision (under its goal): a deeper asking of the same goal takes it and continues it
                    let goal_key = crate::roots::RootsReading::<G, J>::goal_key(p);
                    let keeps_reading = limits.continue_reading && matches!(p.aim, shell::Making::End | shell::Making::Gain(_));
                    let mut keep = match r.kept.borrow_mut().remove(&p.id) {
                        Some(k) => k,
                        None => {
                            let mut k = Keep::of(p.gain, p.ours);
                            if keeps_reading {
                                k.retain = true;
                                if let Some(mut old) = r.continued.borrow_mut().remove(&goal_key) { old.to_continue(); k = old; }
                            }
                            k
                        }
                    };
                    let s = r.read(mem, p, limits, st.as_ref(), long, if yielding { until } else { None }, &mut keep);
                    r.continued_last.set(keep.continued);
                    keep.continued = false;
                    if s.aside.is_some() { r.kept.borrow_mut().insert(p.id, keep); }
                    else if keeps_reading && s.deeper.is_some() && keep.is_set() { r.continued.borrow_mut().insert(goal_key, keep); }
                    s
                }
                None => shell::Searched { aside: None, found: shell::Found::Options(vec![]), read: None, deeper: None },
            },
        };
        if limits.record { self.record = Some(self.record_of(at, p, &searched)); }
        if !p.goals().is_empty() { let found = &searched.found; self.gather.write(|| shell::simulation_row(p, found, &at.g.place_names(), self.roots.as_ref().and_then(|r| r.moved(found)))); }
        searched
    }
}
