//! PLAN 79.117 STAGE 1, THE KIND `end_first_hand_made` OF THE DOOR `setter` (a CANDIDATE, HAND-MADE, NOT PROVEN; SYSTEM_SPEC 11 part "ONE WORKING GOAL, HELD AS A SEQUENCE OF SEGMENTS"; ledger row 115; Kaveh's answer 2026-12-09: "this handwritten goal is one implementation"). INTERFACE: see `setter.rs`. Game-free: it names no object of a game; a unit is a kind and a place the game gave.
//! WHAT IT DOES. (1) THE TOP GOAL is the end against the other side's leader: `Cx::end_proposal` (the roots of the proposer `end_instances`: `win_roots`, `nearest_end`, `kept::imagined`, `endpicture`), its first end as one goal. None imagined: no sequence. (2) THE UNITS IN ITS WAY, from the reading that exists and no second reader: the goal is split into its parts (`reading::parse`); of each part that does not hold, ONE of the means the reading has (`reading::means_lazy`) is asked its defects (`reading::defects`; PLAN 79.118 (A), see below); a defect that shuts a line, takes a place, shuts the unit's own stay, or makes the stop lost by the exchange (`LineShut`, `PlaceTaken`, `ShutBy`, `StopLost`, `LetsFall`) holds units; of those, the units of the OTHER side that are not its leader stand in the way, the units in the order of the parts and of the defects (PLAN 79.118: no count of namings). (3) THE SEGMENTS. One segment "that unit taken away" for each unit in the way, read by the searcher of the assembly on a root of that unit of theirs (`Seat::their_roots`); the FIRST segment is the first unit whose reading on the REAL position is `Proven` (the units are asked in the order the defects gave them; where none is proven the first unit stands first and the sequence does not work); each later segment is read on the position with the earlier segments' units taken away (`Game::without`), where it is at most `Planned`; the LAST segment is the end itself, read on the position with all of them away (`Planned` at most), or on the real position where no unit stands in its way (then it may be `Proven`). (4) `shown`: `Proven` where every segment is, `Planned` where every segment is planned or better, else `NotShown`.
//! HOW A SEGMENT IS READ ON ANOTHER POSITION. The searcher of the assembly reads the decision's own position (its context `Cx`), so a position of the setter's own is read through a context of its own made the way `race::goals_of_side` makes one (`Seat::new`, `Cx::new`) and the doors of the assembly made on it (`Assembly::build`, the one maker); nothing is copied from the searcher. The same limits, the same clock instant and the same working memory are given. A reading that came back too far or uncertain is `Unread`.
//! PLAN 79.118 (SYSTEM_SPEC 11 "ONE WAY, THEN A BETTER ONE ONLY IF NEEDED"; Kaveh 2026-12-09: "we don't want to iterate through all the ways. we want to find one, then see if we can find better if we need to"). (A) ONE WAY: `in_the_way(.., attempt) -> InTheWay`: for each part of the goal that does not hold the means the reading gives are put in the order of their own moves (none for a unit that stays, one for a step, two for a far means; a stable sort, equal ones in the reading's order) and ONE is taken, number `attempt` (the last where the part has fewer); only the defects of that one means are read; the units of theirs those defects hold stand in the way, in the order of the parts and of the defects (no counting of namings). The setter builds the sequence on way 0; where its SHAPE fails (`setter::segments_serve`) and `more` says another means exists, the next way is tried, at most `limits::SETTER_WAYS_MOST`, never after the clock of the move is spent; the first sequence whose shape passes is given (never traded), else the last one tried. (C) THE TOP GOAL BEYOND THE DECISION'S LIMIT: where `Cx::end_proposal` gives no end within the decision's own moves, `end_asked` asks it again with one own move more each time (`roots::nearest_end` through `win_roots`, the one maker), up to `limits::SETTER_END_OWN_MOVES_MOST`, stopping at the first end listed or when the clock is spent; the last segment on the imagined position is asked the same way. The searcher's limits are not changed: where it answers too far the segment is unread and says so.
//! PLAN 79.119 (SYSTEM_SPEC 11 "THE ONE WAY IS A WAY TO THE WHOLE GOAL"; ledger row 115), WHICH REPLACES THE MEANS-PART-BY-PART WAY OF 79.118 (A) (`in_the_way` is removed, not kept beside). (A) THE ONE WAY is arrival's way to the whole end (`roots::nearest_end_ways`, asked with the own moves `end_asked` found the end with; those whose last landing loses nothing first, else arrival's own order); way number `attempt` is taken, `more` says another exists. (B) WHAT STANDS IN ITS WAY: `in_the_way_of` plays the moves of the way (`arrival::play_way`, the other side passing) and names, for move i, the unit of theirs it takes and the units of theirs that take on the place of a unit of ours the other side wins by the exchange there (`arrival::exchange`); never their leader. (C) WHERE THE SEARCHER DOES NOT REACH the end (answers too far) and arrival holds a way to it at that same position, the segment is `Planned` by that way (its own moves the way's count, its first step the way's first move; words say "planned by arrival's way, the replies unread"), never `Proven`; where arrival has none it stays `Unread` with the reading's verdicts. (D) is `setter::their_soonest`.
//! WHAT IT IS NOT. Not a proof of anything: a segment read on an imagined position is a plan, and the whole is `Planned`; the units chosen as in the way are the reading's, and the choice of the end as the top goal is the hand-made part (the card says so). Only the asker's own sequence is set (a side that is not the asker gets none: stage 1).
use crate::assembly::Assembly;
use crate::ledger::Judge;
use crate::roots::{Cx, Doors, Params, Seat, Why};
use crate::limits::{SETTER_END_OWN_MOVES_MOST, SETTER_WAYS_MOST};
use crate::subgoal::aim::AimKind;
use crate::arrival::{exchange, play_way, Way as ArrivalWay};
use crate::endpicture::Limits as EndLimits;
use crate::roots::nearest_end_ways;
use crate::subgoal::reading::start_of;
use crate::subgoal::setter::{segments_serve, FirstReading, GoalSetter, Segment, SegmentState, Sequence, Set, Shown, END_FIRST_HAND_MADE_CARD};
use crate::subgoal::shell::{At, Found, Gathering, KindCard, Making, Near, Proposal, Proposer, Way};
use crate::subgoal::{Goal, Outlook, Stretching};
use cs_game::placed::{Kind, Place, Placed};
use cs_game::{Game, Role};
use cs_rep::working::WorkingMemory;

/// THE KIND (see the head). `cx`: the decision's context; `assembly`: the one that made it (the doors of a context of the setter's own are made from it); `stretch`: the driver's stretch, given to the readings of the end.
pub struct EndFirstHandMade<'d, 'p, G: Game + Placed, J: Judge> { pub cx: &'d Cx<'d, G, J>, pub assembly: Assembly, pub stretch: Option<&'d Stretching<'p, G::State>> }

/// What one reading of a segment gave, before it is a `Segment`.
#[derive(Clone)]
struct ReadIn { state: SegmentState, first: Option<(Place, Place)>, own_moves: u32, goal: Option<Goal>, reading: Option<FirstReading>, seconds: f64, /** PLAN 79.119 (C): the words of the segment where they say more than the pick does */ words: Option<String> }

/// The readings of segments made in one asking of the setter: what was asked, the units supposed away, what it gave.
type Memo = Vec<(Pick, Vec<Place>, ReadIn)>;

/// What a segment asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick { Unit(Place, Kind), End }

/// PLAN 79.119 (B): WHAT `in_the_way_of` GIVES. `units`: the units of the other side that stand in the way of the way, kind and place, each once, the leader never, in the order of the moves of the way. `moves_read`: how many moves of the way were played. `more`: another way to the end exists (set by the caller, which holds the list of ways).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InTheWay { pub units: Vec<(Place, Kind)>, pub moves_read: usize, pub more: bool }

/// PLAN 79.119 (B): THE UNITS OF THE OTHER SIDE THAT STAND IN THE WAY OF ARRIVAL'S WAY (SYSTEM_SPEC 11 "THE ONE WAY IS A WAY TO THE WHOLE GOAL"). Interface: takes the game, the position the way starts from (`side` to move or to be passed to), the side, the other side's leader kind (never named), arrival's way to the end (`arrival::Way`, its moves played in order by `race::play_way`, the other side passing) and the judge; gives `InTheWay` (`more` left unset). Called by the setter only. For move number i: (i) where the move takes a unit of the other side that is not its leader, that unit stands in the way; (ii) on the position after the move, each unit of ours the other side wins by the exchange (`arrival::exchange` above nought, the one exchange) names the units of the other side that take on its place, not the leader: they stand in the way. Each unit once, in the order of the moves; no count, no second reader. Where a name of the way is no move of the position it was made on, no unit is named and no move is read.
pub fn in_the_way_of<G: Game + Placed, J: Judge>(g: &G, base: &G::State, side: Role, leader: Kind, way: &ArrivalWay, judge: &J) -> InTheWay {
    let mut out = InTheWay::default();
    let Some(played) = play_way(g, base, side, &way.moves) else { return out };
    let kinds = g.kind_names();
    let name = |out: &mut InTheWay, u: (Place, Kind)| if u.1 != leader && !out.units.contains(&u) { out.units.push(u); };
    for step in &played {
        out.moves_read += 1;
        if let (_, Some(taken)) = g.move_info(&step.before, &step.mv) { let (_, to) = g.move_ends(&step.before, &step.mv); name(&mut out, (to, taken)); }
        for c in g.cells(&step.after).into_iter().filter(|c| c.0 == side) {
            if exchange(g, &step.after, c.2, judge, &kinds) <= 0 { continue; }
            for m in g.moves(&step.after) {
                let (from, to) = g.move_ends(&step.after, &m);
                if to != c.2 || g.move_info(&step.after, &m).1.is_none() { continue; }
                name(&mut out, (from, g.move_info(&step.after, &m).0));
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

    /// A SEGMENT IS READ ONCE in one asking of the setter: the reading of a segment is a function of what it asks for and of the units supposed away, so a second way that asks the same of the same position takes the first way's reading (`memo`, made by `set`). Called by `build`.
    fn read_once(&self, memo: &mut Memo, state: &G::State, supposes: &[Place], mem: &mut WorkingMemory, pick: Pick) -> ReadIn {
        if let Some(x) = memo.iter().find(|x| x.0 == pick && x.1 == supposes) { return x.2.clone(); }
        let r = self.read_in(state, supposes, mem, pick);
        memo.push((pick, supposes.to_vec(), r.clone()));
        r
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
        let blank = |why: String| ReadIn { state: SegmentState::Unread(why), first: None, own_moves: 0, goal: None, reading: None, seconds: started.elapsed().as_secs_f64(), words: None };
        let Some(seat) = Seat::new(g, cx.board, state, asker, cx.given, cx.p, cx.judge) else { return blank("the side cannot be given the move there".into()) };
        let now = cx.worth.of(g, state, asker).ok();
        let priority = self.assembly.priority(cx.worth.name());
        let aim = self.assembly.aim();
        let cx2 = Cx::new(g, cx.board, state, asker, cx.given, cx.p, cx.judge, cx.limits, &seat, self.stretch.is_some(), cx.worth, now, &*priority, &*aim);
        let Doors { mut searcher, .. } = self.assembly.build(&cx2, self.stretch, Gathering::Off);
        let by = "end_first_hand_made";
        let mut end_k: Option<u32> = None;
        let proposal: Proposal<'p, G::State> = match pick {
            Pick::Unit(at, kind) => {
                let Some(w) = cx.given.worths.iter().find(|x| x.0 == kind).map(|x| x.1) else { return blank("the unit has no given worth: no root of it is made".into()) };
                let roots: Vec<_> = seat.their_roots(w).into_iter().filter(|r| matches!(r.why, Why::TheirUnit { at: a, .. } if a == at)).collect();
                if roots.is_empty() { return blank("no root of the unit is made there".into()); }
                let mut p = Proposal::target(by, Making::TheirUnits(w), None, true, None, Near { moves: 1, read: false });
                p.roots = roots;
                p
            }
            Pick::End => match self.end_asked(state, mem, by) { Some((p, k)) => { end_k = Some(k); p } None => return blank("no end of their leader is imagined there".into()) },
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
        // PLAN 79.119 (C): where the searcher answers too far for the end and arrival holds a way to the whole goal at that same position, the segment is PLANNED by that way (never proven, on the real position either)
        let mut by_arrival: Option<((Place, Place), u32)> = None;
        if let (Pick::End, Found::TooFar(_), Some(k)) = (pick, &searched.found, end_k) {
            by_arrival = self.arrival_plans_the_end(state, k, mem);
        }
        // the one place that says a reading on an imagined position is never proven
        let state_read = if by_arrival.is_some() { SegmentState::Planned } else { Segment::read_on_imagined(supposes, state_read) };
        let first = by_arrival.map(|a| a.0).or_else(|| way.as_ref().map(|w| w.first));
        let own_moves = by_arrival.map(|a| a.1).unwrap_or_else(|| way.as_ref().map(|w| w.held.as_ref().map(|h| h.own_moves).unwrap_or(w.plan.len() as u32).max(1)).unwrap_or(0));
        let said = by_arrival.map(|_| "the end against their leader (planned by arrival's way, the replies unread)".to_string());
        let reading = match (&way, searched.read) { (Some(w), Some(read)) if supposes.is_empty() => Some(FirstReading { roots: proposal.roots.clone(), read, serves: w.serves }), _ => None };
        ReadIn { state: state_read, first, own_moves, goal, reading, seconds: started.elapsed().as_secs_f64(), words: said }
    }

    /// PLAN 79.119 (C): ARRIVAL'S WAY TO THE WHOLE GOAL TO THE END AT A POSITION. Interface: takes the position, the own moves the end was found with (`end_asked`) and the memory; gives the first step (places) of the first way (one whose last landing loses nothing first, else arrival's order) and the own moves of that way, None where the end has no way listed or the way cannot be played. Called by `read_in` where the searcher answers too far for the end.
    fn arrival_plans_the_end(&self, state: &G::State, k: u32, mem: &mut WorkingMemory) -> Option<((Place, Place), u32)> {
        let cx = self.cx;
        let start = start_of(cx.g, state, cx.asker)?;
        let (_, _, _, mut ways) = nearest_end_ways(mem, cx.g, cx.board, &start, cx.asker, cx.given.leader, EndLimits { k, nodes: cx.p.end_nodes }, cx.judge)?;
        ways.sort_by_key(|w| w.price != 0);
        let w = ways.into_iter().find(|w| !w.moves.is_empty())?;
        let played = play_way(cx.g, &start, cx.asker, &w.moves[0..1])?;
        let first = played.first()?;
        Some((cx.g.move_ends(&first.before, &first.mv), w.moves.len() as u32))
    }
}

impl<'d, 'p, G: Game + Placed, J: Judge> EndFirstHandMade<'d, 'p, G, J> {
    /// THE SEQUENCE BUILT ON ONE WAY (see the head, (3)): the segments for the units `way` names, the first the first unit whose taking is proven on the real position, the later ones and the end on the position with the earlier units away.
    fn build(&self, base: &G::State, top: &Goal, way: &InTheWay, mem: &mut WorkingMemory, memo: &mut Memo) -> (Sequence, Option<FirstReading>) {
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
            let r = self.read_once(memo, base, &[], mem, Pick::Unit(p, k));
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
                Some(s) => self.read_once(memo, s, &away, mem, Pick::Unit(p, k)),
                None => ReadIn { state: SegmentState::Broken("the position without the earlier units cannot be made".into()), first: None, own_moves: 0, goal: None, reading: None, seconds: 0.0, words: None },
            };
            segments.push(Segment { words: unit_words(p, k), goal: r.goal, supposes: away.clone(), state: r.state, first: r.first, own_moves: r.own_moves, seconds: r.seconds });
            away.push(p);
            cur = cur.and_then(|s| g.without(&s, p));
        }
        // the last segment: the end itself, on the position with all of them away (the real one where none stands in the way)
        let r = match (&cur, order.is_empty()) {
            (_, true) => self.read_once(memo, base, &[], mem, Pick::End),
            (Some(s), false) => self.read_once(memo, s, &away, mem, Pick::End),
            (None, false) => ReadIn { state: SegmentState::Broken("the position without the units cannot be made".into()), first: None, own_moves: 0, goal: None, reading: None, seconds: 0.0, words: None },
        };
        if order.is_empty() { reading = r.reading; }
        segments.push(Segment { words: r.words.clone().unwrap_or_else(|| "the end against their leader".into()), goal: r.goal.or_else(|| Some(top.clone())), supposes: if order.is_empty() { vec![] } else { away.clone() }, state: r.state, first: r.first, own_moves: r.own_moves, seconds: r.seconds });
        let shown = if segments.iter().all(|s| s.state == SegmentState::Proven) { Shown::Proven } else if segments.iter().all(|s| s.state.planned_or_better()) { Shown::Planned } else { Shown::NotShown };
        let top_words = top.says_words();
        (Sequence { by: "end_first_hand_made", top: Some(top.clone()), top_words, segments, shown, ways_tried: 0, moves_read: 0, way: vec![], end_at: None }, reading)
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
        // PLAN 79.119 (A): the ways are arrival's ways to the whole goal to the end, those whose last landing loses nothing first (else arrival's own order); ONE WAY first, another only where the shape of the sequence built on it fails, never after the clock is spent, at most SETTER_WAYS_MOST
        let mut ways = nearest_end_ways(mem, g, cx.board, &base, cx.asker, cx.given.leader, EndLimits { k: end_at, nodes: cx.p.end_nodes }, cx.judge).map(|x| x.3).unwrap_or_default();
        ways.sort_by_key(|w| w.price != 0);
        let mut last: Option<Set<'p, G::State>> = None;
        let mut memo: Memo = vec![];
        for attempt in 0..SETTER_WAYS_MOST {
            let chosen = ways.get(attempt as usize);
            let mut way = chosen.map(|w| in_the_way_of(g, &base, cx.asker, cx.given.leader, w, cx.judge)).unwrap_or_default();
            way.more = (attempt as usize) + 1 < ways.len();
            let (seq, reading) = self.build(&base, &top, &way, mem, &mut memo);
            let seq = Sequence { ways_tried: attempt + 1, moves_read: way.moves_read, way: chosen.map(|w| w.moves.clone()).unwrap_or_default(), end_at: Some(end_at), ..seq };
            let passes = segments_serve(&seq).is_ok();
            last = Some(Set { sequence: seq, proposal: None, reading });
            if passes || !way.more || self.clock_spent() { break; }
        }
        last.into_iter().collect()
    }
    fn proposers_follow(&self) -> bool { true }
}
