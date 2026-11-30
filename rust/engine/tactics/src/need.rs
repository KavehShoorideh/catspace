//! PLAN 79.65 PART A, LAYER 4: THE NEED RECORD (SYSTEM_SPEC 11 block "A need is the rows a frame still lacks", (i); ledger rows 65, 50, 14; piece: the fact engine's frames and the means-ends reading over them). Game-free: it names no object of a game; a row is a literal of layer 1's language over the
//! relations of the graph (`unit`, `bear`, `may_move`, `tempo`, `on_line`, `on_edge`: see `cs_game::graph_facts`), places, kinds and sides are text the game gave.
//!
//! INTERFACE (written before the body).
//!   `Need`                   what a statement still lacks at a position: `side` (the side that wants the rows, by the game's name), `served` (the statement a frame or a goal says, with its standing and outcome as that record carries them, None for a need stated by its rows alone), `outcome` (text, where the
//!                            statement has one), `met` (rows of the statement that hold now, as literals with their binding), `unmet` (rows that do not hold yet: each a row of the graph with its places bound and the unit that fills it left open -- a row names a side and a kind where the statement names
//!                            one and no unit: a unit is its owner, its kind and its place, and the place is the row's own argument), `read` (what the statement read: the words of the relations and the places its rows name). A row of `unmet` with `neg` set is a row that must STOP holding (a place that must be empty
//!                            is the negated `unit` row with placeholders for the owner and the kind).
//!   `Need::to_json`, `Need::from_json`   the record written and read back identical (serde_json, through layer 1's `Statement` and `Lit` forms), so a fixture file can state one.
//!   `Need::holding(game, board, state) -> Holding`   whether the need is WELL FORMED at the position: every met row holds and no unmet row does (a negated row holds when no row unifies with it). `Holding` says which, row by row.
//!   `Need::unmet_statement()`, `Need::whole_statement()`   the unmet rows as ONE statement (a pattern: its negated rows are failures of the join), and the whole served statement (the served pattern, or the met and the unmet rows together when none is served), for part C.
//!   Called by: part B (`arrival`), part C (`needask`), the wake's door (cs_decision::wake, part F), the tests and the measure of 79.65. Nothing reads a need to decide a value: it is an order of moves (rule 7).
use cs_game::graph::Static;
use cs_game::graph_facts::FactReader;
use cs_game::keeper::GraphKeeper;
use cs_game::placed::Placed;
use cs_game::Game;
use cs_rep::lemma::{Lit, LitJson};
use cs_rep::matcher::{bindings_fused, Binding, FactIndex};
use cs_rep::serde_json::{json, Value};
use cs_rep::statement::{Holder, Says, Standing, Statement};

/// A need (see the header).
#[derive(Debug, Clone, PartialEq)]
pub struct Need {
    pub id: String,
    pub side: String,
    pub served: Option<Statement>,
    pub outcome: Option<String>,
    pub met: Vec<Lit>,
    pub unmet: Vec<Lit>,
    pub read: Vec<String>,
}

/// Whether the need is well formed at a position, row by row (`met_hold[i]` is for `met[i]`, `unmet_hold[i]` for `unmet[i]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holding { pub met_hold: Vec<bool>, pub unmet_hold: Vec<bool> }

impl Holding {
    /// The met rows all hold and no unmet row does.
    pub fn well_formed(&self) -> bool { self.met_hold.iter().all(|b| *b) && self.unmet_hold.iter().all(|b| !*b) }
}

/// The text of a row, for a printed need.
pub fn row_words(l: &Lit) -> String { format!("{}{}({})", if l.neg { "not " } else { "" }, l.relation, l.args.iter().map(|a| a.text()).collect::<Vec<_>>().join(" ")) }

fn statement_of(id: &str, pattern: Vec<Lit>) -> Statement { Statement { id: id.to_string(), pattern, says: Says::Holds, standing: Standing::Fact, holder: Holder::Ours, also: vec![] } }

impl Need {
    pub fn to_json(&self) -> Value {
        json!({"id": self.id, "side": self.side, "served": self.served.as_ref().map(|s| s.to_json()), "outcome": self.outcome,
               "met": self.met.iter().map(|l| l.to_json()).collect::<Vec<_>>(), "unmet": self.unmet.iter().map(|l| l.to_json()).collect::<Vec<_>>(), "read": self.read})
    }

    pub fn from_json(v: &Value) -> Result<Need, String> {
        let text = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string()).ok_or_else(|| format!("a need has {k}"));
        let lits = |k: &str| -> Result<Vec<Lit>, String> { v.get(k).and_then(|x| x.as_array()).ok_or_else(|| format!("a need has {k}"))?.iter().map(Lit::from_json).collect() };
        let served = match v.get("served") { Some(x) if !x.is_null() => Some(Statement::from_json(x)?), _ => None };
        let read = v.get("read").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        Ok(Need { id: text("id")?, side: text("side")?, served, outcome: v.get("outcome").and_then(|x| x.as_str()).map(|s| s.to_string()), met: lits("met")?, unmet: lits("unmet")?, read })
    }

    /// The rows of the position that the need's literals read.
    fn rows_at<G: Game + Placed>(&self, game: &G, board: &Static, state: &G::State) -> Vec<cs_game::Fact> {
        let keeper = GraphKeeper::new(board, game, state);
        let all: Vec<Lit> = self.met.iter().chain(self.unmet.iter()).cloned().collect();
        FactReader::new(board.board(), Some(&all)).rows(keeper.live())
    }

    /// Whether the need is well formed at the position.
    pub fn holding<G: Game + Placed>(&self, game: &G, board: &Static, state: &G::State) -> Holding {
        let rows = self.rows_at(game, board, state);
        let idx = FactIndex::new(&rows);
        let holds = |l: &Lit| { let mut steps = 0u64; !bindings_fused(std::slice::from_ref(l), &Binding::new(), &idx, 1, &mut steps, u64::MAX).0.is_empty() };
        Holding { met_hold: self.met.iter().map(holds).collect(), unmet_hold: self.unmet.iter().map(holds).collect() }
    }

    /// The unmet rows as one statement.
    pub fn unmet_statement(&self) -> Statement { statement_of(&format!("{}:unmet", self.id), self.unmet.clone()) }

    /// The whole served statement: its own pattern, or the met and unmet rows together when none is served.
    pub fn whole_statement(&self) -> Statement {
        match &self.served {
            Some(s) => Statement { id: format!("{}:whole", self.id), ..s.clone() },
            None => statement_of(&format!("{}:whole", self.id), self.met.iter().chain(self.unmet.iter()).cloned().collect()),
        }
    }

    /// The side of the need as a role of the game.
    pub fn role<G: Game>(&self, game: &G) -> Option<usize> { game.roles().iter().position(|r| *r == self.side) }
}
