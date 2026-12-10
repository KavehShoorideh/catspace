//! PLAN 79.117 STAGE 1, THE KIND `end_first_hand_made` OF THE DOOR `setter` (a CANDIDATE, HAND-MADE, NOT PROVEN; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115; Kaveh's answer 2026-12-09: "this handwritten goal is one implementation"). INTERFACE: see `setter.rs`. Game-free: it names no object of a game; a unit is a kind and a place the game gave.
//! WHAT IT DOES. (1) THE TOP GOAL is the end against the other side's leader: `Cx::end_proposal` (the roots of the proposer `end_instances`: `win_roots`, `nearest_end`, `kept::imagined`, `endpicture`), its first end as one goal. None imagined: no sequence. (2) THE UNITS IN ITS WAY, from the reading that exists and no second reader: the goal is split into its parts (`reading::parse`); of each part that does not hold, ONE of the means the reading has (`reading::means_lazy`) is asked its defects (`reading::defects`; PLAN 79.118 (A), see below); a defect that shuts a line, takes a place, shuts the unit's own stay, or makes the stop lost by the exchange (`LineShut`, `PlaceTaken`, `ShutBy`, `StopLost`, `LetsFall`) holds units; of those, the units of the OTHER side that are not its leader stand in the way, the units in the order of the parts and of the defects (PLAN 79.118: no count of namings). (3) THE SEGMENTS. One segment "that unit taken away" for each unit in the way, read by the searcher of the assembly on a root of that unit of theirs (`Seat::their_roots`); the FIRST segment is the first unit whose reading on the REAL position is `Proven` (the units are asked in the order the defects gave them; where none is proven the first unit stands first and the sequence does not work); each later segment is read on the position with the earlier segments' units taken away (`Game::without`), where it is at most `Planned`; the LAST segment is the end itself, read on the position with all of them away (`Planned` at most), or on the real position where no unit stands in its way (then it may be `Proven`). (4) `shown`: `Proven` where every segment is, `Planned` where every segment is planned or better, else `NotShown`.
//! HOW A SEGMENT IS READ ON ANOTHER POSITION. The searcher of the assembly reads the decision's own position (its context `Cx`), so a position of the setter's own is read through a context of its own made the way `race::goals_of_side` makes one (`Seat::new`, `Cx::new`) and the doors of the assembly made on it (`Assembly::build`, the one maker); nothing is copied from the searcher. The same limits, the same clock instant and the same working memory are given. A reading that came back too far or uncertain is `Unread`.
//! PLAN 79.118 (SYSTEM_SPEC 11 "ONE WAY, THEN A BETTER ONE ONLY IF NEEDED"; Kaveh 2026-12-09: "we don't want to iterate through all the ways. we want to find one, then see if we can find better if we need to"). (A) ONE WAY: `in_the_way(.., attempt) -> InTheWay`: for each part of the goal that does not hold the means the reading gives are put in the order of their own moves (none for a unit that stays, one for a step, two for a far means; a stable sort, equal ones in the reading's order) and ONE is taken, number `attempt` (the last where the part has fewer); only the defects of that one means are read; the units of theirs those defects hold stand in the way, in the order of the parts and of the defects (no counting of namings). The setter builds the sequence on way 0; where its SHAPE fails (`setter::shape_works`) and `more` says another means exists, the next way is tried, at most `limits::SETTER_WAYS_MOST`, never after the clock of the move is spent; the first sequence whose shape passes is given (never traded), else the last one tried. (C) THE TOP GOAL BEYOND THE DECISION'S LIMIT: where `Cx::end_proposal` gives no end within the decision's own moves, `end_asked` asks it again with one own move more each time (`roots::nearest_end` through `win_roots`, the one maker), up to `limits::SETTER_END_OWN_MOVES_MOST`, stopping at the first end listed or when the clock is spent; the last segment on the imagined position is asked the same way. The searcher's limits are not changed: where it answers too far the segment is unread and says so.
//! WHAT IT IS NOT. Not a proof of anything: a segment read on an imagined position is a plan, and the whole is `Planned`; the units chosen as in the way are the reading's, and the choice of the end as the top goal is the hand-made part (the card says so). Only the asker's own sequence is set (a side that is not the asker gets none: stage 1).
use crate::assembly::Assembly;
use crate::ledger::Judge;
use crate::roots::{Cx, Doors, Params, Seat, Why};
use crate::limits::{SETTER_END_OWN_MOVES_MOST, SETTER_WAYS_MOST};
use crate::subgoal::aim::AimKind;
use crate::subgoal::entries::index_of;
use crate::subgoal::reading::{defects, means_lazy, parse, start_of, DefectKind, How};
use crate::subgoal::setter::{shape_works, FirstReading, GoalSetter, Segment, SegmentState, Sequence, Set, Shown, END_FIRST_HAND_MADE_CARD};
use crate::subgoal::shell::{At, Found, Gathering, KindCard, Making, Near, Proposal, Proposer, Way};
use crate::subgoal::{Goal, Outlook, Stretching};
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;

/// THE KIND (see the head). `cx`: the decision's context; `assembly`: the one that made it (the doors of a context of the setter's own are made from it); `stretch`: the driver's stretch, given to the readings of the end.
pub struct EndFirstHandMade<'d, 'p, G: Game + Placed, J: Judge> { pub cx: &'d Cx<'d, G, J>, pub assembly: Assembly, pub stretch: Option<&'d Stretching<'p, G::State>> }

/// What one reading of a segment gave, before it is a `Segment`.
struct ReadIn { state: SegmentState, first: Option<(Place, Place)>, own_moves: u32, goal: Option<Goal>, reading: Option<FirstReading>, seconds: f64 }

/// What a segment asks for.
#[derive(Clone, Copy)]
enum Pick { Unit(Place, Kind), End }

/// The defects that put a unit of the other side in the way of a means: it shuts a line, takes a place, shuts the unit's stay, or bears on the stop so that the stop is lost by the exchange, or on a unit the step leaves behind.
fn in_the_way_of_a_means(k: DefectKind) -> bool { matches!(k, DefectKind::LineShut | DefectKind::PlaceTaken | DefectKind::ShutBy | DefectKind::StopLost | DefectKind::LetsFall) }

/// PLAN 79.118 (A): WHAT `in_the_way` GIVES. `units`: the units of the other side that stand in the way of the way number `attempt`, kind and place, each once, the leader never, in the order of the parts and of the defects. `means_read`: the count of means whose defects were read (at most the count of parts that do not hold). `more`: some part has a means after number `attempt` (another way exists).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InTheWay { pub units: Vec<(Place, Kind)>, pub means_read: usize, pub more: bool }

/// The own moves a means is itself (the order the means are put in): a unit that stays makes none, a step one, a far means two (it first stands on the way-point, then steps).
fn own_moves_of(how: How) -> u32 { match how { How::Stay { .. } => 0, How::Step => 1, How::Far { .. } => 2 } }

/// THE UNITS OF THE OTHER SIDE THAT STAND IN THE WAY OF ONE WAY TO A GOAL of `side` at `s` (see the head, PLAN 79.118 (A)). Called by the setter only. Interface: takes the game, the board, the position with `side` to move, the side, its opponent's leader kind, the goal, the own moves allowed, the judge and the way number; gives `InTheWay`.
#[allow(clippy::too_many_arguments)]
pub fn in_the_way<G: Game + Placed, J: Judge>(g: &G, board: &cs_game::graph::Static, s: &G::State, side: Role, leader: Kind, goal: &Goal, k: u32, judge: &J, attempt: usize) -> InTheWay {
    let foe = g.other(side);
    let idx = index_of(g, board, s, &goal.says);
    let after = |x: &G::State| index_of(g, board, x, &goal.says);
    let mut out = InTheWay::default();
    for part in &parse(g, &goal.says).parts {
        if part.holds_in(g, &idx) { continue; }
        let mut ms = means_lazy(g, s, side, part, k, true);
        if ms.is_empty() { continue; }
        ms.sort_by_key(|m| own_moves_of(m.how));
        if ms.len() > attempt + 1 { out.more = true; }
        let m = ms[attempt.min(ms.len() - 1)];
        out.means_read += 1;
        for d in defects(g, s, &idx, side, part, &[], &m, judge, &after).into_iter().filter(|d| in_the_way_of_a_means(d.kind)) {
            for (role, kind, at) in d.held {
                if role != foe || kind == leader { continue; }
                if !out.units.contains(&(at, kind)) { out.units.push((at, kind)); }
            }
        }
    }
    out
}

impl<'d, 'p, G: Game + Placed, J: Judge> EndFirstHandMade<'d, 'p, G, J> {
    /// Whether the clock of the move is spent (the instant `Limits::read_until` gives; none: never).
    fn clock_spent(&self) -> bool { self.cx.limits.read_until.is_some_and(|t| std::time::Instant::now() >= t) }

    /// PLAN 79.118 (C): THE PROPOSAL OF OUR END at `state`, asked with the decision's own `k` first (what `Cx::end_proposal` gives) and, where no end is listed, again with one own move more each time, up to `limits::SETTER_END_OWN_MOVES_MOST`, stopping when the clock is spent. Gives the proposal and the own moves it was found with. The searcher's limits are the decision's (not changed).
    fn end_asked(&self, state: &G::State, mem: &mut WorkingMemory, by: &'static str) -> Option<(Proposal<'p, G::State>, u32)> {
        let cx = self.cx;
        let most = SETTER_END_OWN_MOVES_MOST.max(cx.p.k);
        let priority = self.assembly.priority(cx.worth.name());
        let aim = self.assembly.aim();
        let mut k = cx.p.k;
        loop {
            if k > cx.p.k && self.clock_spent() { return None; }
            let p2 = Params { k, ..*cx.p };
            let seat = Seat::new(cx.g, cx.board, state, cx.asker, cx.given, &p2, cx.judge)?;
            let now = cx.worth.of(cx.g, state, cx.asker).ok();
            let cx2 = Cx::new(cx.g, cx.board, state, cx.asker, cx.given, &p2, cx.judge, cx.limits, &seat, self.stretch.is_some(), cx.worth, now, &*priority, &*aim);
            if let Some(p) = cx2.end_proposal(mem, by) { return Some((p, k)); }
            if k >= most { return None; }
            k += 1;
        }
    }

    /// ONE READING of a segment on `state` (the real position or one with units taken away, `supposes`): a context of the setter's own, the doors of the assembly on it, the proposal of the pick, the searcher's one asking (no deepening, no proposer below).
    fn read_in(&self, state: &G::State, supposes: &[Place], mem: &mut WorkingMemory, pick: Pick) -> ReadIn {
        let cx = self.cx;
        let (g, asker) = (cx.g, cx.asker);
        let places = g.place_names();
        let kinds = g.kind_names();
        let words = match pick { Pick::Unit(p, k) => format!("their {} on {} taken away", kinds[k as usize], places[p as usize]), Pick::End => "the end against their leader".to_string() };
        let _m = cs_base::meter::span(&crate::meter_points::SETTER_SEGMENT);
        let _t = cs_base::meter::told(&crate::meter_points::SETTER_SEGMENT, || format!("a segment: {}{}", words, if supposes.is_empty() { String::new() } else { format!(" (read with {} units supposed away)", supposes.len()) }));
        let started = std::time::Instant::now();
        let blank = |why: String| ReadIn { state: SegmentState::Unread(why), first: None, own_moves: 0, goal: None, reading: None, seconds: started.elapsed().as_secs_f64() };
        let Some(seat) = Seat::new(g, cx.board, state, asker, cx.given, cx.p, cx.judge) else { return blank("the side cannot be given the move there".into()) };
        let now = cx.worth.of(g, state, asker).ok();
        let priority = self.assembly.priority(cx.worth.name());
        let aim = self.assembly.aim();
        let cx2 = Cx::new(g, cx.board, state, asker, cx.given, cx.p, cx.judge, cx.limits, &seat, self.stretch.is_some(), cx.worth, now, &*priority, &*aim);
        let Doors { mut searcher, .. } = self.assembly.build(&cx2, self.stretch, Gathering::Off);
        let by = "end_first_hand_made";
        let proposal: Proposal<'p, G::State> = match pick {
            Pick::Unit(at, kind) => {
                let Some(w) = cx.given.worths.iter().find(|x| x.0 == kind).map(|x| x.1) else { return blank("the unit has no given worth: no root of it is made".into()) };
                let roots: Vec<_> = seat.their_roots(w).into_iter().filter(|r| matches!(r.why, Why::TheirUnit { at: a, .. } if a == at)).collect();
                if roots.is_empty() { return blank("no root of the unit is made there".into()); }
                let mut p = Proposal::target(by, Making::TheirUnits(w), None, true, None, Near { moves: 1, read: false });
                p.roots = roots;
                p
            }
            Pick::End => match self.end_asked(state, mem, by) { Some((p, _)) => p, None => return blank("no end of their leader is imagined there".into()) },
        };
        let at2 = At { g, board: cx.board, judge: cx.judge, state, side: asker, left: cx.limits.k };
        let none = |_: &mut WorkingMemory, _: &G::State| -> Vec<Proposal<'p, G::State>> { vec![] };
        let searched = searcher.search(&at2, mem, &proposal, &none, &cx.limits);
        let goal = proposal.goals().first().map(|g| (*g).clone());
        let pick_way = |ways: &[Way]| -> (SegmentState, Option<Way>) {
            if let Some(w) = ways.iter().find(|w| w.chance == Outlook::Proven) { return (SegmentState::Proven, Some(w.clone())); }
            if let Some(w) = ways.iter().find(|w| w.chance == Outlook::Unread) { return (SegmentState::Planned, Some(w.clone())); }
            (SegmentState::Broken("every way read was refuted".into()), None)
        };
        let (state_read, way) = match &searched.found {
            Found::Options(ways) if ways.is_empty() => (SegmentState::Broken("every way was read and none had".into()), None),
            Found::Options(ways) => pick_way(ways),
            Found::TooFar(t) => (SegmentState::Unread(format!("too far: {}; the reading's verdicts: {}", t.why, searched.read.as_ref().map(|r| r.shown.iter().map(|x| format!("{:?}", x.verdict)).collect::<Vec<_>>().join(" | ")).unwrap_or_else(|| "no reading kept".into()))), None),
            Found::Uncertain { .. } => (SegmentState::Unread("uncertain: the budget of the reading ended".into()), None),
        };
        // the one place that says a reading on an imagined position is never proven
        let state_read = Segment::read_on_imagined(supposes, state_read);
        let first = way.as_ref().map(|w| w.first);
        let own_moves = way.as_ref().map(|w| w.held.as_ref().map(|h| h.own_moves).unwrap_or(w.plan.len() as u32).max(1)).unwrap_or(0);
        let reading = match (&way, searched.read) { (Some(w), Some(read)) if supposes.is_empty() => Some(FirstReading { roots: proposal.roots.clone(), read, serves: w.serves }), _ => None };
        ReadIn { state: state_read, first, own_moves, goal, reading, seconds: started.elapsed().as_secs_f64() }
    }
}

impl<'d, 'p, G: Game + Placed, J: Judge> EndFirstHandMade<'d, 'p, G, J> {
    /// THE SEQUENCE BUILT ON ONE WAY (see the head, (3)): the segments for the units `way` names, the first the first unit whose taking is proven on the real position, the later ones and the end on the position with the earlier units away.
    fn build(&self, base: &G::State, top: &Goal, way: &InTheWay, mem: &mut WorkingMemory) -> (Sequence, Option<FirstReading>) {
        let cx = self.cx;
        let g = cx.g;
        let units = way.units.clone();
        let (places, kinds) = (g.place_names(), g.kind_names());
        let unit_words = |p: Place, k: Kind| format!("their {} on {} taken away", kinds[k as usize], places[p as usize]);
        let mut segments: Vec<Segment> = vec![];
        let mut reading: Option<FirstReading> = None;
        let mut order: Vec<(Place, Kind)> = units.clone();
        // the FIRST segment: the first unit whose reading on the real position is proven (else the first unit stands first)
        let mut real: Vec<(usize, ReadIn)> = vec![];
        let mut chosen: Option<usize> = None;
        for (i, &(p, k)) in units.iter().enumerate() {
            let r = self.read_in(base, &[], mem, Pick::Unit(p, k));
            let proven = r.state == SegmentState::Proven;
            real.push((i, r));
            if proven { chosen = Some(i); break; }
        }
        if let Some(i) = chosen { let u = order.remove(i); order.insert(0, u); }
        if let Some(first_read) = real.into_iter().find(|(i, _)| *i == chosen.unwrap_or(0)).map(|x| x.1) {
            let (p, k) = order[0];
            reading = first_read.reading;
            segments.push(Segment { words: unit_words(p, k), goal: first_read.goal, supposes: vec![], state: first_read.state, first: first_read.first, own_moves: first_read.own_moves, seconds: first_read.seconds });
        }
        // the later segments, each on the position with the earlier segments' units away
        let mut away: Vec<Place> = order.first().map(|u| vec![u.0]).unwrap_or_default();
        let mut cur: Option<G::State> = order.first().and_then(|u| g.without(base, u.0));
        for &(p, k) in order.iter().skip(1) {
            let r = match &cur {
                Some(s) => self.read_in(s, &away, mem, Pick::Unit(p, k)),
                None => ReadIn { state: SegmentState::Broken("the position without the earlier units cannot be made".into()), first: None, own_moves: 0, goal: None, reading: None, seconds: 0.0 },
            };
            segments.push(Segment { words: unit_words(p, k), goal: r.goal, supposes: away.clone(), state: r.state, first: r.first, own_moves: r.own_moves, seconds: r.seconds });
            away.push(p);
            cur = cur.and_then(|s| g.without(&s, p));
        }
        // the last segment: the end itself, on the position with all of them away (the real one where none stands in the way)
        let r = match (&cur, order.is_empty()) {
            (_, true) => self.read_in(base, &[], mem, Pick::End),
            (Some(s), false) => self.read_in(s, &away, mem, Pick::End),
            (None, false) => ReadIn { state: SegmentState::Broken("the position without the units cannot be made".into()), first: None, own_moves: 0, goal: None, reading: None, seconds: 0.0 },
        };
        if order.is_empty() { reading = r.reading; }
        segments.push(Segment { words: "the end against their leader".into(), goal: r.goal.or_else(|| Some(top.clone())), supposes: if order.is_empty() { vec![] } else { away.clone() }, state: r.state, first: r.first, own_moves: r.own_moves, seconds: r.seconds });
        let shown = if segments.iter().all(|s| s.state == SegmentState::Proven) { Shown::Proven } else if segments.iter().all(|s| s.state.planned_or_better()) { Shown::Planned } else { Shown::NotShown };
        let top_words = top.says_words();
        (Sequence { by: "end_first_hand_made", top: Some(top.clone()), top_words, segments, shown, ways_tried: 0, means_read: 0, end_at: None }, reading)
    }
}

impl<'d, 'p, G: Game + Placed, J: Judge> GoalSetter<'p, G, J> for EndFirstHandMade<'d, 'p, G, J> {
    fn name(&self) -> &'static str { "end_first_hand_made" }
    fn card(&self) -> KindCard { END_FIRST_HAND_MADE_CARD }
    fn set(&self, _at: &At<G, J>, side: Role, aim: AimKind, mem: &mut WorkingMemory, _proposers: &dyn Proposer<'p, G, J>) -> Vec<Set<'p, G::State>> {
        match aim { AimKind::ToWin => {} }
        let cx = self.cx;
        if side != cx.asker { return vec![]; }
        let _m = cs_base::meter::span(&crate::meter_points::SETTER_SET);
        let _t = cs_base::meter::told(&crate::meter_points::SETTER_SET, || "which sequence of goals is there".into());
        let g = cx.g;
        let Some((end, end_at)) = self.end_asked(cx.state, mem, "end_first_hand_made") else { return vec![] };
        let Some(top) = end.roots.iter().filter(|r| r.ticked.is_none()).find_map(|r| r.ends.first().cloned()) else { return vec![] };
        let Some(base) = start_of(g, cx.state, cx.asker) else { return vec![] };
        // PLAN 79.118 (A): ONE WAY first; another only where the shape of the sequence built on it fails, never after the clock is spent, at most SETTER_WAYS_MOST
        let mut last: Option<Set<'p, G::State>> = None;
        for attempt in 0..SETTER_WAYS_MOST {
            let way = in_the_way(g, cx.board, &base, cx.asker, cx.given.leader, &top, cx.limits.k, cx.judge, attempt as usize);
            let (seq, reading) = self.build(&base, &top, &way, mem);
            let seq = Sequence { ways_tried: attempt + 1, means_read: way.means_read, end_at: Some(end_at), ..seq };
            let passes = shape_works(&seq).is_ok();
            last = Some(Set { sequence: seq, proposal: None, reading });
            if passes || !way.more || self.clock_spent() { break; }
        }
        last.into_iter().collect()
    }
    fn proposers_follow(&self) -> bool { true }
}
