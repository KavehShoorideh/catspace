//! PLAN 79.60 PARTS B AND C: THE TWO FIRST SIMPLE READINGS OF LAYER 3 (SYSTEM_SPEC 11 last block, "a given table of worths and the count of units as the first simple ones"; 5 the value, whose "no worth assumed" the given table departs from by name and
//! for now; 7 the measure of progress; ledger rows 60, 30, 35; piece: the value and the measure of progress). Game-free: a kind is a word the game reports (`Game::units`), read only by name; no kind is named here. Both are `Assess` (the trait is not changed)
//! and go in the list of `readings` like any other.
//!
//! INTERFACE (written before the bodies).
//!   `Material`      material by a TABLE of worths by kind name: the worth of the side asked less the other side's, on `worth::material`. It gives no chances (a difference is not a chance), no `sure`; the answer's `rank` is the difference (higher is better
//!                   for the side asked), its `read` says which record it read and that record's origin. A kind the table does not name is worth 0, as in `worth::material`.
//!     `Material::new(record, origin, table)`        Err when the origin is empty: a table says where it came from or it is not loaded.
//!     `Material::from_record(record, &Json)`        a record in the form the worth records are kept in: `heads.odds_effect.kind_values` (kind word -> whole number) and a top-level `origin` (a text: GIVEN for a table that was handed to us, or
//!                                                   what it was fitted on). Err when the origin is missing or empty, or a worth is not a whole number. `from_record_text` reads the same from text.
//!   `Units`         THE NUMBER OF UNITS on the board, both sides together and each side's own: `raw` is [total, the count of role 0, the count of role 1, ...] (the same for either side asked); lower is further gone; `rank` is [-total], the measure's
//!                   convention (a measure falls as the game goes on, its rank is its tuple negated, so higher is better for the end of the game's nearness). It names no kind and reads no table.
//!   Called by: the layer's list (`Readings`), its tests and its print.
use crate::{Answer, Assess, Question, Unanswered};
use crate::worth::material;
use cs_game::Game;
use cs_rep::serde_json::Value as Json;
use std::collections::HashMap;

/// the head of a worth record the kind worths are read from (the form the stored worth records have)
pub const RECORD_HEAD: &str = "odds_effect";

/// MATERIAL BY A TABLE (see the module doc).
#[derive(Debug, Clone, PartialEq)]
pub struct Material { pub table: HashMap<String, i64>, pub record: String, pub origin: String }

impl Material {
    /// A table with the record's name and its origin; the origin is not empty.
    pub fn new(record: &str, origin: &str, table: HashMap<String, i64>) -> Result<Material, String> {
        if origin.trim().is_empty() { return Err(format!("the record {record} has no origin: a table says where it came from or it is not loaded")); }
        Ok(Material { table, record: record.to_string(), origin: origin.to_string() })
    }

    /// A record in the stored form (see the module doc).
    pub fn from_record(record: &str, v: &Json) -> Result<Material, String> {
        let origin = v.get("origin").and_then(|x| x.as_str()).ok_or_else(|| format!("the record {record} has no origin: a table says where it came from or it is not loaded"))?;
        let kv = v.get("heads").and_then(|h| h.get(RECORD_HEAD)).and_then(|h| h.get("kind_values")).and_then(|k| k.as_object()).ok_or_else(|| format!("the record {record} holds no kind_values under heads.{RECORD_HEAD}"))?;
        let mut table = HashMap::new();
        for (k, w) in kv { table.insert(k.clone(), w.as_i64().ok_or_else(|| format!("the record {record}: the worth of {k} is not a whole number"))?); }
        Material::new(record, origin, table)
    }

    pub fn from_record_text(record: &str, text: &str) -> Result<Material, String> {
        let v: Json = cs_rep::serde_json::from_str(text).map_err(|e| format!("the record {record}: {e}"))?;
        Material::from_record(record, &v)
    }
}

impl<G: Game> Assess<G> for Material {
    fn name(&self) -> String { format!("material by the table of {} (origin {})", self.record, self.origin) }
    fn assess(&self, q: &Question<G>) -> Result<Answer, Unanswered> {
        let d = material(q.game, q.state, q.side, &self.table);
        Ok(Answer { rank: vec![d as f64], raw: None, chance: None, sure: None, read: vec![format!("record {}", self.record), format!("origin {}", self.origin), format!("material:{d:+}")] })
    }
}

/// THE NUMBER OF UNITS on the board (see the module doc).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Units;

impl<G: Game> Assess<G> for Units {
    fn name(&self) -> String { "number of units on the board".into() }
    fn assess(&self, q: &Question<G>) -> Result<Answer, Unanswered> {
        let mut by_role = vec![0i64; q.game.roles().len()];
        for (owner, _) in q.game.units(q.state) { if let Some(n) = by_role.get_mut(owner) { *n += 1; } }
        let total: i64 = by_role.iter().sum();
        let mut raw = vec![total];
        raw.extend(by_role.iter().copied());
        Ok(Answer { rank: vec![-(total as f64)], raw: Some(raw), chance: None, sure: None, read: vec![format!("units:{total}"), format!("by role:{by_role:?}")] })
    }
}
