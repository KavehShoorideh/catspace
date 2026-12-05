//! PLAN 79.75, THE ARENA READ OUT (SYSTEM_SPEC 11 "THE ANALYSIS CORE, ONE DESIGN"). `Shown` is a VIEW of what the one arena holds, made after the reading for a print or a test; it plans nothing and nothing is read from it. Verdicts are the ways the arena says a goal is carried out.
use super::arena::{Arena, Gs, Mn};
use super::reading::{DefectKind, How, Means};
use super::{Cause, CutWhy, Goal, Key, Leaf, Verdict};
use crate::ledger::Judge;
use cs_game::placed::{Place, Placed};
use cs_game::Game;
use cs_rep::working::HowFar;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status { Ok { cost: u32 }, No(Cause), Cut(CutWhy) }

#[derive(Debug, Clone)]
pub struct ShownDefect { pub defect: super::reading::Defect, pub alts: Vec<Shown>, pub chosen: Option<usize>, pub skipped: bool, /** the defect was never read (left in the heap) */ pub unread: bool }

#[derive(Debug, Clone)]
pub struct ShownMeans { pub means: Means, pub defects: Vec<ShownDefect>, pub status: Status, pub plan: Vec<(Place, Place)> }

#[derive(Debug, Clone)]
pub struct Shown {
    pub goal: Goal,
    pub words: String,
    pub left: u32,
    pub depth: u32,
    pub means: Vec<ShownMeans>,
    /// an 'and': its parts, had together
    pub parts: Vec<Shown>,
    pub verdict: Verdict,
    /// the means the verdict rests on (an index into `means`)
    pub best: Option<usize>,
    /// the steps of the verdict, in order, each playable on the board the ones before it leave
    pub plan: Vec<(Place, Place)>,
    /// the memory's how far for this goal
    pub far: Option<HowFar>,
    pub read_key: Option<Key>,
    pub read_order: usize,
}

impl Shown {
    pub fn cut(goal: Goal, left: u32, why: CutWhy) -> Shown { Shown { words: goal.says_words(), goal, left, depth: 0, means: vec![], parts: vec![], verdict: Verdict::Cut(why), best: None, plan: vec![], far: None, read_key: None, read_order: 0 } }
}

fn worse(a: &Cause, b: &Cause) -> bool { a.chain.len() > b.chain.len() }

impl<'a, G: Game + Placed, J: Judge> Arena<'a, G, J> {
    pub fn shown_g(&self, i: usize) -> Shown {
        let n = &self.gn[i];
        let mut t = Shown { goal: n.goal.clone(), words: n.goal.says_words(), left: n.left, depth: n.depth, means: vec![], parts: vec![], verdict: Verdict::Holds, best: None, plan: vec![], far: n.eid.and_then(|e| self.mem.far_of(e)), read_key: n.read_key, read_order: n.read_order };
        match n.state {
            Gs::Holds | Gs::Picture => {}
            Gs::CutLimit => t.verdict = Verdict::Cut(CutWhy::Limit),
            Gs::Unread => t.verdict = Verdict::Cut(CutWhy::Unread),
            Gs::Loop => t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::Loop }),
            Gs::NoMeans => t.verdict = Verdict::No(Cause { chain: vec![], leaf: Leaf::NoMeans }),
            Gs::Unexpanded => t.verdict = Verdict::Cut(CutWhy::Budget),
            Gs::Expanded => { t.means = n.means.iter().map(|&m| self.shown_m(m)).collect(); conclude(&mut t); }
            Gs::Parts => {
                t.parts = n.parts.iter().map(|&p| self.shown_g(p)).collect();
                match self.cands_g(i).into_iter().next() {
                    Some(c) => { t.verdict = Verdict::Needs { own_moves: c.cost }; t.plan = c.plan; }
                    None => t.verdict = match t.parts.iter().find_map(|p| if let Verdict::Cut(w) = p.verdict { Some(w) } else { None }) {
                        Some(w) => Verdict::Cut(w),
                        None => match t.parts.iter().find_map(|p| if let Verdict::No(c) = &p.verdict { Some(c.clone()) } else { None }) { Some(c) => Verdict::No(c), None => Verdict::No(Cause { chain: vec![], leaf: Leaf::NoJoint }) },
                    },
                }
            }
        }
        t
    }

    fn shown_m(&self, m: usize) -> ShownMeans {
        let n: &Mn = &self.mn[m];
        let mut nodes: Vec<ShownDefect> = vec![];
        let mut cut: Option<CutWhy> = if n.over { Some(CutWhy::Limit) } else { None };
        let mut cause: Option<Cause> = n.dead.clone();
        for &d in &n.defects {
            let dn = &self.dn[d];
            let mut node = ShownDefect { defect: dn.defect.clone(), alts: vec![], chosen: None, skipped: false, unread: false };
            if n.dead.is_some() || n.over { node.skipped = !dn.defect.alts.is_empty() || n.over; nodes.push(node); continue; }
            if !dn.read { node.unread = true; if cut.is_none() { cut = Some(CutWhy::Heap); } nodes.push(node); continue; }
            node.alts = dn.alts.iter().map(|&a| self.shown_g(a)).collect();
            let mut pick: Option<usize> = None;
            for (k, a) in node.alts.iter().enumerate() { if let Some(co) = a.verdict.cost() { if pick.is_none_or(|p| co < node.alts[p].verdict.cost().expect("said")) { pick = Some(k); } } }
            node.chosen = pick;
            if pick.is_none() {
                if let Some(w) = node.alts.iter().find_map(|a| if let Verdict::Cut(w) = a.verdict { Some(w) } else { None }) { if cut.is_none() { cut = Some(w); } }
                else {
                    let below = node.alts.iter().find_map(|a| if let Verdict::No(cs) = &a.verdict { Some(cs.clone()) } else { None });
                    let mut ch = vec![(node.defect.kind, node.defect.at.clone())];
                    let leaf = match below { Some(cs) => { ch.extend(cs.chain.iter().cloned()); cs.leaf } None => Leaf::NoRemedy };
                    let cs = Cause { chain: ch, leaf };
                    if cause.as_ref().is_none_or(|old| worse(old, &cs)) { cause = Some(cs); }
                }
            }
            nodes.push(node);
        }
        // the plan of the means is made on the boards its steps leave and its own step read again there
        let exact = if cause.is_none() && cut.is_none() { self.cand_m(m) } else { None };
        if cause.is_none() && cut.is_none() && exact.is_none() { cause = Some(Cause { chain: vec![(DefectKind::NotMended, vec![n.means.from])], leaf: Leaf::NoRemedy }); }
        let (status, plan) = match (cause, cut, exact) {
            (Some(c), _, _) => (Status::No(c), vec![]),
            (None, Some(w), _) => (Status::Cut(w), vec![]),
            (None, None, Some(c)) => (Status::Ok { cost: c.cost }, c.plan),
            (None, None, None) => unreachable!("a cause was made above"),
        };
        ShownMeans { means: n.means, defects: nodes, status, plan }
    }
}

/// THE VERDICT of a literal goal from its means: the cheapest means that is carried out; else cut where any was cut; else no, with the cause of the first means.
fn conclude(t: &mut Shown) {
    let mut best: Option<usize> = None;
    for (i, mn) in t.means.iter().enumerate() { if let Status::Ok { cost } = mn.status { if best.is_none_or(|b| matches!(t.means[b].status, Status::Ok { cost: bc } if cost < bc)) { best = Some(i); } } }
    t.best = best;
    t.verdict = match best {
        Some(b) => {
            let mn = &t.means[b];
            let Status::Ok { cost } = mn.status else { unreachable!() };
            t.plan = mn.plan.clone();
            if mn.defects.is_empty() && matches!(mn.means.how, How::Step) { Verdict::OneMove { from: mn.means.from, to: mn.means.stop } } else { Verdict::Needs { own_moves: cost } }
        }
        None => match t.means.iter().find_map(|m| if let Status::Cut(w) = m.status { Some(w) } else { None }) {
            Some(w) => Verdict::Cut(w),
            None => { let first = t.means.iter().find_map(|m| if let Status::No(c) = &m.status { Some(c.clone()) } else { None }).expect("every means is no"); Verdict::No(first) }
        },
    };
}

// ------------------------------------------------------------------------------------------------------------------------------ printing

fn pl(places: &[String], p: Place) -> &str { places[p as usize].as_str() }

fn says(v: &Verdict, places: &[String]) -> String {
    match v {
        Verdict::Holds => "HOLDS".into(),
        Verdict::OneMove { from, to } => format!("ONE MOVE ({} -> {})", pl(places, *from), pl(places, *to)),
        Verdict::Needs { own_moves } => format!("NEEDS {own_moves} own moves"),
        Verdict::No(c) => format!("NO ({})", c.words()),
        Verdict::Cut(w) => format!("CUT ({})", w.word()),
        Verdict::Drop { first, own_moves } => format!("DROP (first step {} -> {}, within {own_moves} own moves)", pl(places, first.0), pl(places, first.1)),
        Verdict::Silent { why } => format!("SILENT ({why})"),
        Verdict::Hold { first, why } => format!("HOLD (step {} -> {}: {why})", pl(places, first.0), pl(places, first.1)),
    }
}

/// The analysis of a goal as text: a goal with its verdict and how far it is, its parts (had together), its means (at most `max` per goal, the rest counted by status), the defects of each and the goals under them.
pub fn render(t: &Shown, places: &[String], kinds: &[String], roles: &[String], max: usize) -> String {
    let mut out = String::new();
    render_into(t, places, kinds, roles, max, 0, &mut out);
    out
}

fn render_into(t: &Shown, places: &[String], kinds: &[String], roles: &[String], max: usize, ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    let far = t.far.as_ref().map(|h| format!("  [how far {:.2}, at start {:.2}, best {:.2}]", h.progress, h.at_start, h.best)).unwrap_or_default();
    out.push_str(&format!("{pad}GOAL [{}] {}  left {}  =>  {}{far}\n", roles[t.goal.side], t.words, t.left, says(&t.verdict, places)));
    if !t.parts.is_empty() {
        out.push_str(&format!("{pad}  HAD TOGETHER, parts:\n"));
        for p in &t.parts { render_into(p, places, kinds, roles, max, ind + 2, out); }
        if !t.plan.is_empty() { out.push_str(&format!("{pad}  the steps in order: {}\n", t.plan.iter().map(|(f, to)| format!("{}->{}", pl(places, *f), pl(places, *to))).collect::<Vec<_>>().join(", "))); }
    }
    for (i, m) in t.means.iter().enumerate() {
        if i >= max {
            let rest = &t.means[max..];
            let mut by: Vec<(String, usize)> = vec![];
            for r in rest { let w = match &r.status { Status::Ok { cost } => format!("ok({cost})"), Status::No(_) => "no".into(), Status::Cut(w) => format!("cut({})", w.word()) }; match by.iter_mut().find(|b| b.0 == w) { Some(b) => b.1 += 1, None => by.push((w, 1)) } }
            by.sort();
            out.push_str(&format!("{pad}  ... {} more means not printed, by status {:?}\n", rest.len(), by));
            break;
        }
        let how = match m.means.how { How::Step => format!("{} {} -> {}", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, m.means.stop)), How::Far { via } => format!("{} {} -> {} -> {}", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, via), pl(places, m.means.stop)), How::Stay { shut_by } => format!("{} stays on {} (shut by {})", kinds[m.means.kind as usize], pl(places, m.means.from), pl(places, shut_by)) };
        let st = match &m.status { Status::Ok { cost } => format!("ok in {cost}"), Status::No(c) => format!("no: {}", c.words()), Status::Cut(w) => format!("cut: {}", w.word()) };
        out.push_str(&format!("{pad}  MEANS {how}   [{st}]{}\n", if t.best == Some(i) { "  <- the verdict rests here" } else { "" }));
        for d in &m.defects {
            let held: Vec<String> = d.defect.held.iter().map(|(o, k, p)| format!("{} {} on {}", roles[*o], kinds[*k as usize], pl(places, *p))).collect();
            let at: Vec<&str> = d.defect.at.iter().map(|p| pl(places, *p)).collect();
            out.push_str(&format!("{pad}    DEFECT {} at [{}]{}{}{}\n", d.defect.kind.word(), at.join(" "), if held.is_empty() { String::new() } else { format!(" held: {}", held.join(", ")) }, if d.defect.price > 0 { format!(" price {}", d.defect.price) } else { String::new() }, if d.skipped { "  (not expanded: an earlier defect of this means is no)" } else if d.defect.alts.is_empty() { "  (no row removes it)" } else if d.unread { "  (left in the heap, unread)" } else { "" }));
            for (j, a) in d.alts.iter().enumerate() {
                out.push_str(&format!("{pad}      {}removed by:\n", if d.chosen == Some(j) { "* " } else { "  " }));
                render_into(a, places, kinds, roles, max, ind + 4, out);
            }
        }
    }
}
