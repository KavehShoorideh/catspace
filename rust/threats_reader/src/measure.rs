//! THE MEASURE OF PROGRESS AT THE DOOR OF THE EXPERIMENT (branch `explain`, 2026-12-19; SYSTEM_SPEC 9, "A MEASURE OF PROGRESS BELONGS TO A CLASS"). NOTHING OF THE MEASURE IS WRITTEN HERE: the atoms, the terms and their reading are layer 3's (`cs_value::progress`, plan 79.17
//! and 79.24), the question "is there a line of at most d of our moves after which the term is lower against every reply" is the layer's (`cs_tactics::measure`), in its two kinds: by depth (`lowering`, kept) and by proof number (`lowering_by_proof`). The game is the
//! layered engine's own (`cs_game::kernel::KernelGame`), so the numbers of kinds and of line families are the ones the mined terms were written in.
//! INTERFACE: `Measure(variant, description, static_relations, objects)` built once; `kinds()`; `value(text, side, term) -> [i64]`;
//! `lowers(text, side, term, held, d, kind, fuse, seconds) -> (found, the plan, the game's end is what was found, decided, positions)`; THE PLAN: [(the moves from the position as one text, our proving move there)], for every reply (the kind by depth gives the first move only), `kind` "depth" or "proof".
//! WHY THE CONSTRUCTOR IS HERE AS WELL AS IN THE ENGINE'S BINDING (`rust/engine/py`): that binding is the shared install and is not rebuilt from a branch; six lines are said twice until the merge.
//! WHO CALLS: `catspace/incubator/analyst/experiments/threats/measure_goal.py`.
use cs_game::kernel::KernelGame;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_tactics::measure::{lower as _, lowering, lowering_by_proof, value, Geometry, Reader, Term};
use cs_tactics::sheet::base_graph::Static;
use cs_tactics::sheet::Names;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn bad<E: std::fmt::Display>(e: E) -> PyErr { PyValueError::new_err(e.to_string()) }

#[pyclass(unsendable)]
pub struct Measure { variant: String, geo: Geometry, kinds: Vec<String> }

#[pymethods]
impl Measure {
    #[new]
    fn new(variant: &str, description: &str, static_relations: Vec<String>, objects: Vec<(String, Vec<String>)>) -> PyResult<Measure> {
        let g = KernelGame::new(variant, 518).map_err(bad)?;
        let names = Names::new(g.place_names().into_owned(), g.kind_names(), g.roles());
        let steps = g.steps(description, &static_relations, &objects).map_err(bad)?;
        let st = Static::new(&steps, &names).map_err(bad)?;
        Ok(Measure { variant: variant.to_string(), geo: Geometry::new(&st), kinds: g.kind_names() })
    }

    fn kinds(&self) -> Vec<String> { self.kinds.clone() }

    fn value(&self, text: &str, side: usize, term: &str) -> PyResult<Vec<i64>> {
        let t = Term::parse(term).map_err(bad)?;
        let g = KernelGame::from_fen(&self.variant, text).map_err(bad)?;
        let s = g.initial();
        Ok(value(&t, &Reader::new(&g, &self.geo, &s, side)))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, side, term, held, d, kind, fuse, seconds=60.0))]
    fn lowers(&self, py: Python<'_>, text: &str, side: usize, term: &str, held: Vec<i64>, d: u32, kind: &str, fuse: u64, seconds: f64) -> PyResult<(bool, Vec<(String, String)>, bool, bool, u64)> {
        let t = Term::parse(term).map_err(bad)?;
        let g = KernelGame::from_fen(&self.variant, text).map_err(bad)?;
        let s = g.initial();
        let geo = &self.geo;
        match kind {
            "proof" => Ok(py.allow_threads(|| {
                let r = lowering_by_proof(&g, geo, &s, side, &t, &held, d, fuse);
                let name = |seq: &[<KernelGame as Game>::Move], last: Option<&<KernelGame as Game>::Move>| -> (String, String) {
                    let (mut at, mut names) = (s.clone(), vec![]);
                    for m in seq { names.push(g.move_name(&at, m)); at = g.apply(&at, m); }
                    (names.join(" "), last.map(|m| g.move_name(&at, m)).unwrap_or_default())
                };
                let mut plan: Vec<(String, String)> = r.plan.iter().map(|(seq, m)| name(seq, Some(m))).collect();
                if plan.is_empty() { if let Some(m) = r.line.first() { plan.push(name(&[], Some(m))); } }
                (r.proven, plan, r.game_end, r.decided, r.opened)
            })),
            "depth" => Ok(py.allow_threads(|| {
                let mut b = cs_tactics::Budget::new(seconds, fuse);
                let (f, cut) = lowering(&g, geo, &s, side, &t, &held, d, &Default::default(), &mut b);
                let plan = f.as_ref().map(|l| vec![(String::new(), g.move_name(&s, &g.moves(&s)[l.first]))]).unwrap_or_default();
                (f.is_some(), plan, f.as_ref().is_some_and(|l| l.game_end), !cut, b.nodes)
            })),
            o => Err(bad(format!("no kind {o}"))),
        }
    }
}
