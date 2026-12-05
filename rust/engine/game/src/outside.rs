//! PLAN 78.43 THE PLACED READING OF THE KERNEL, AND (plan 79.23) ITS TEXT DOOR AND THE DESCRIPTION'S NOTATION: rules ingestion beside the kernel (the outside engine's driver moved to cs_learn::outside).
use crate::kernel::KernelGame;
use crate::placed::{Kind, NoStep, Place, Placed};
use crate::rules::{DescriptionNames, StateText};
use crate::{Game, Role};
use crate::starts::Starts;
use shakmaty::variant::{Variant, VariantPosition};
use shakmaty::{Color, EnPassantMode, Move, Position};

// ------------------------------------------------------------------------------------------------------------------------------ the placed reading (plan 78.43)
// Rules ingestion for the question sheet's light reading, kept here beside the kernel (not in kernel.rs: the certificates of the kernel hash that file and this binding changes
// none of its rules). Places and kinds are numbers: the places by the text of their names (file by file), the kinds by the text of their words.

const KIND_NAMES: [&str; 6] = ["bishop", "king", "knight", "pawn", "queen", "rook"];

fn kind_of(r: shakmaty::Role) -> Kind {
    match r { shakmaty::Role::Bishop => 0, shakmaty::Role::King => 1, shakmaty::Role::Knight => 2, shakmaty::Role::Pawn => 3, shakmaty::Role::Queen => 4, shakmaty::Role::Rook => 5 }
}

fn role_of(k: Kind) -> shakmaty::Role {
    match k { 0 => shakmaty::Role::Bishop, 1 => shakmaty::Role::King, 2 => shakmaty::Role::Knight, 3 => shakmaty::Role::Pawn, 4 => shakmaty::Role::Queen, _ => shakmaty::Role::Rook }
}

fn place_of(sq: shakmaty::Square) -> Place { sq.file() as u16 * 8 + sq.rank() as u16 }

fn square_of(p: Place) -> shakmaty::Square { shakmaty::Square::from_coords(shakmaty::File::new(p as u32 / 8), shakmaty::Rank::new(p as u32 % 8)) }

fn colour_of(owner: Role) -> Color { if owner == 0 { Color::White } else { Color::Black } }

/// The places of a set of squares, ascending. PLAN 79.88: a place is file * 8 + rank and a square's own number is rank * 8 + file, so the set turned about its diagonal lists its squares in the order of the places: read once in that order, no sort.
fn places_of(bb: shakmaty::Bitboard) -> Vec<Place> {
    bb.flip_diagonal().into_iter().map(|sq| u32::from(sq) as Place).collect()
}

#[cfg(test)]
mod places_of_tests {
    use super::*;
    /// The places of any set of squares are those the squares name, ascending, as when they were sorted after being read.
    #[test]
    fn the_places_come_ascending_without_a_sort() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for round in 0..2000u32 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            let bb = match round { 0 => shakmaty::Bitboard(0), 1 => shakmaty::Bitboard(u64::MAX), r if r < 66 => shakmaty::Bitboard(1u64 << (r - 2)), _ => shakmaty::Bitboard(x) };
            let mut want: Vec<Place> = bb.into_iter().map(place_of).collect();
            want.sort_unstable();
            assert_eq!(places_of(bb), want);
        }
    }
}

/// PLAN 78.43 RULES INGESTION OF THE PLACED READING: the chess family's attack and step tables from shakmaty's bitboards, the board as it stands (a mirror of the codec's
/// `cells`, `bearing_from` and `reach_from` that the Python question sheet reads).
impl Placed for KernelGame {
    fn place_names(&self) -> std::borrow::Cow<'_, [String]> {
        static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        std::borrow::Cow::Borrowed(NAMES.get_or_init(|| {
            let mut v = vec![];
            for f in 0..8u32 { for r in 0..8u32 { v.push(shakmaty::Square::from_coords(shakmaty::File::new(f), shakmaty::Rank::new(r)).to_string()); } }
            v
        }))
    }
    fn kind_names(&self) -> Vec<String> { KIND_NAMES.iter().map(|s| s.to_string()).collect() }
    fn cells(&self, s: &VariantPosition) -> Vec<(Role, Kind, Place)> {
        s.board().iter().map(|(sq, p)| (if p.color == Color::White { 0 } else { 1 }, kind_of(p.role), place_of(sq))).collect()
    }
    fn bearing_from(&self, s: &VariantPosition, owner: Role, kind: Kind, at: Place) -> Vec<Place> {
        use shakmaty::attacks;
        let (role, sq) = (role_of(kind), square_of(at));
        let occ = s.board().occupied();
        let bb = match role {
            shakmaty::Role::Pawn => attacks::pawn_attacks(colour_of(owner), sq),
            shakmaty::Role::Knight => attacks::knight_attacks(sq),
            shakmaty::Role::King => attacks::king_attacks(sq),
            shakmaty::Role::Bishop => attacks::bishop_attacks(sq, occ),
            shakmaty::Role::Rook => attacks::rook_attacks(sq, occ),
            shakmaty::Role::Queen => attacks::queen_attacks(sq, occ),
        };
        places_of(bb)
    }
    fn reach_from(&self, s: &VariantPosition, owner: Role, kind: Kind, at: Place) -> Vec<Place> {
        use shakmaty::attacks;
        let (role, sq) = (role_of(kind), square_of(at));
        let colour = colour_of(owner);
        let board = s.board();
        // PLAN 79.35 (what `may_move` means): a leader of the other side may be taken only in a game where a leader is an ordinary unit or is taken by a removal (antichess, atomic); and in atomic a leader takes nothing
        let leader_takable = matches!(self.variant, Variant::Antichess | Variant::Atomic);
        let foes = if leader_takable { board.by_color(!colour) } else { board.by_color(!colour) & !board.kings() };
        let foes = if self.variant == Variant::Atomic && role == shakmaty::Role::King { shakmaty::Bitboard::EMPTY } else { foes };
        let empty = !board.occupied();
        let occ = board.occupied();
        let bits = match role {
            shakmaty::Role::Pawn => attacks::pawn_attacks(colour, sq),
            shakmaty::Role::Knight => attacks::knight_attacks(sq),
            shakmaty::Role::King => attacks::king_attacks(sq),
            shakmaty::Role::Bishop => attacks::bishop_attacks(sq, occ),
            shakmaty::Role::Rook => attacks::rook_attacks(sq, occ),
            shakmaty::Role::Queen => attacks::queen_attacks(sq, occ),
        };
        let mut reach = if role == shakmaty::Role::Pawn { bits & foes } else { bits & (empty | foes) };
        if role == shakmaty::Role::Pawn {
            if let Some(ahead) = sq.offset(if colour == Color::White { 8 } else { -8 }) {
                if empty.contains(ahead) {
                    reach = reach.with(ahead);
                    // PLAN 79.50: the move of two places the description gives (`move_by`) from a unit's start row (a game with a horde adds the first row for the side that has it), over two empty places
                    let start_row = if colour == Color::White { shakmaty::Rank::Second } else { shakmaty::Rank::Seventh };
                    let first_row = self.variant == Variant::Horde && colour == Color::White && sq.rank() == shakmaty::Rank::First;
                    if sq.rank() == start_row || first_row {
                        if let Some(beyond) = ahead.offset(if colour == Color::White { 8 } else { -8 }) {
                            if empty.contains(beyond) { reach = reach.with(beyond); }
                        }
                    }
                }
            }
        }
        places_of(reach)
    }
    fn move_ends(&self, _s: &VariantPosition, m: &Move) -> (Place, Place) {
        // PLAN 79.83: read from the move's own squares, not from its text (the text was formatted and parsed again on every call: the largest cost of a reading that asks a step of many positions); the same two places as before
        match m.to_uci(self.mode) {
            shakmaty::uci::UciMove::Normal { from, to, .. } => (place_of(from), place_of(to)),
            _ => (place_of(m.to()), place_of(m.to())),
        }
    }
    fn kind_at(&self, s: &VariantPosition, at: Place) -> Option<Kind> { s.board().role_at(square_of(at)).map(kind_of) }
    fn find_step(&self, s: &VariantPosition, from: Place, to: Place) -> Option<Move> {
        // the rules' own legal moves, a board the game calls over included (the Python codec asks the board, not the game's outcome; callers that need a live position test the outcome first)
        let mut found: Vec<Move> = s.legal_moves().into_iter().filter(|m| self.move_ends(s, m) == (from, to)).collect();
        found.sort_by_key(|m| m.promotion() != Some(shakmaty::Role::Queen));
        found.into_iter().next()
    }
    fn why_not(&self, s: &VariantPosition, from: Place, to: Place) -> (NoStep, Vec<Place>) {
        let (f, t) = (square_of(from), square_of(to));
        let board = s.board();
        let (p, occ) = (board.piece_at(f), board.piece_at(t));
        let Some(p) = p.filter(|p| p.color == s.turn()) else { return (NoStep::UnitGone, vec![]) };
        if occ.is_some_and(|o| o.color == p.color) { return (NoStep::PlaceTaken, vec![to]); }
        if p.role == shakmaty::Role::Pawn && occ.is_some() && f.file() == t.file() { return (NoStep::PlaceTaken, vec![to]); }
        if matches!(p.role, shakmaty::Role::Bishop | shakmaty::Role::Rook | shakmaty::Role::Queen) {
            let between = shakmaty::attacks::between(f, t) & board.occupied();
            if between.any() { return (NoStep::LineShut, between.into_iter().map(place_of).collect()); }
        }
        (NoStep::MayNotMove, vec![from])
    }
    fn line_shut(&self, s: &VariantPosition, from: Place, to: Place) -> bool {
        let (f, t) = (square_of(from), square_of(to));
        let board = s.board();
        let (p, occ) = (board.piece_at(f), board.piece_at(t));
        let Some(p) = p.filter(|p| p.color == s.turn()) else { return false };
        if occ.is_some_and(|o| o.color == p.color) { return false; }
        if p.role == shakmaty::Role::Pawn && occ.is_some() && f.file() == t.file() { return false; }
        matches!(p.role, shakmaty::Role::Bishop | shakmaty::Role::Rook | shakmaty::Role::Queen) && (shakmaty::attacks::between(f, t) & board.occupied()).any()
    }
    fn move_info(&self, _s: &VariantPosition, m: &Move) -> (Kind, Option<Kind>) { (kind_of(m.role()), m.capture().map(kind_of)) }
    fn strikes_place(&self, s: &VariantPosition, owner: Role, at: Place) -> bool {
        let board = s.board();
        board.attacks_to(square_of(at), colour_of(owner), board.occupied()).any()
    }
    fn without(&self, s: &VariantPosition, at: Place) -> Option<VariantPosition> {
        self.edited(s, |b| { b.discard_piece_at(square_of(at)); Some(()) })
    }
    fn relocate(&self, s: &VariantPosition, from: Place, to: Place) -> Option<VariantPosition> {
        self.edited(s, |b| { let p = b.remove_piece_at(square_of(from))?; b.set_piece_at(square_of(to), p); Some(()) })
    }
}

/// PLAN 79.35 PART B: the game with a start by number is the one named "chess960" (960 starts, Scharnagl's numbering, kernel.rs); every other game has one start.
impl Starts for KernelGame {
    fn start_count(&self) -> usize { if self.label == "chess960" { 960 } else { 1 } }
    fn with_start(&self, n: usize) -> Result<KernelGame, String> {
        if n >= self.start_count() { return Err(format!("{} has {} start(s), none numbered {n}", self.label, self.start_count())); }
        if self.start_count() == 1 { Ok(self.clone()) } else { KernelGame::new(&self.label, n as u32) }
    }
}

/// PLAN 79.23: the kernel's move name in the notation of the description (the binding kernel.rs keeps for the co-play).
impl DescriptionNames for KernelGame {
    fn description_name(&self, name: &str) -> String { spec_term(name) }
}

/// PLAN 79.35: the kernel's move name as the description's term, for every game the kernel plays: kernel.rs maps the four kinds a smallest unit may become; the kind it may become in antichess (the leader, written `k`) is added here (kernel.rs is not touched).
pub fn spec_term(uci: &str) -> String {
    let t = crate::kernel::uci_to_spec_term(uci);
    if uci.len() == 5 && uci.ends_with('k') { t.replace(" ?)", " king)") } else { t }
}

/// PLAN 79.23 THE TEXT DOOR OF THE KERNEL (rules ingestion): the state as the game's text form, keeping the square a unit passed over on a two-step advance after every such advance (the description's state holds it; the kernel's own writer drops it where no taking is legal), and read back.
impl StateText for KernelGame {
    fn state_text(&self, s: &VariantPosition) -> String { shakmaty::fen::Fen::from_setup(s.clone().into_setup(EnPassantMode::Always)).to_string() }
    fn read_state_text(&self, text: &str) -> Result<VariantPosition, String> {
        let f: shakmaty::fen::Fen = text.parse().map_err(|e| format!("text {text}: {e}"))?;
        VariantPosition::from_setup(self.variant, f.into_setup(), self.mode).map_err(|e| format!("position {text}: {e}"))
    }
}

impl KernelGame {
    /// PLAN 79.35: THE STATE AS THE DESCRIPTION'S FLUENTS FOR ANY GAME THE KERNEL PLAYS (rules ingestion beside the kernel; `Game::base_facts` of kernel.rs gives them for three games only and is not touched): the units, the side to move, the rights to the two-unit move
    /// of the leader, the passing square, the clock saturating at the limit. What a description of the game with another start needs to begin from a state shown (`rules::restart_delta`); the co-play compares the kernel's states with the description's by their moves and ends.
    pub fn state_facts(&self, s: &VariantPosition) -> Vec<crate::Fact> {
        use crate::Fact;
        use shakmaty::CastlingSide;
        let side = |c: Color| if c == Color::White { "white" } else { "black" };
        let mut out = vec![];
        for (sq, p) in s.board().iter() {
            let kind = KIND_NAMES[kind_of(p.role) as usize];
            out.push(Fact::new("cell", &[&sq.file().char().to_string(), &sq.rank().char().to_string(), side(p.color), kind]));
        }
        out.push(Fact { relation: "control".into(), args: vec![side(s.turn()).into()] });
        for c in [Color::White, Color::Black] {
            for (cs, wing) in [(CastlingSide::KingSide, "kingside"), (CastlingSide::QueenSide, "queenside")] {
                if s.castles().has(c, cs) { out.push(Fact { relation: "castling_right".into(), args: vec![side(c).into(), wing.into()] }); }
            }
        }
        if let Some(sq) = s.ep_square(EnPassantMode::Always) { out.push(Fact::new("ep_square", &[&sq.file().char().to_string(), &sq.rank().char().to_string()])); }
        out.push(Fact::new("halfmove", &[&s.halfmoves().min(crate::kernel::CLOCK_LIMIT).to_string()]));
        if self.variant == Variant::ThreeCheck {
            // 2026-11-24 (plan 79.47 part E): the checks each side has given, the fluent the description of three-check holds (as `base_facts` of kernel.rs gives them for the games it knows): the description counts a check one state late, so while
            // the checked side is to move the check just given is not yet in the count. Without it a state of that game could not be given to the description's module.
            if let Some(rc) = s.clone().into_setup(EnPassantMode::Always).remaining_checks {
                for (c, r) in [(Color::White, rc.white), (Color::Black, rc.black)] {
                    let left: u32 = r.into();
                    let pending = s.is_check() && s.turn() == !c;
                    out.push(Fact::new("checks", &[side(c), &3u32.saturating_sub(left + pending as u32).to_string()]));
                }
            }
        }
        out.sort();
        out
    }

    /// A hypothetical board: `s` with its pieces edited, the en passant right gone, the castling rights kept only where the king and the rook still stand, and the result
    /// accepted only if the kernel takes it as a position.
    fn edited(&self, s: &VariantPosition, f: impl FnOnce(&mut shakmaty::Board) -> Option<()>) -> Option<VariantPosition> {
        let mut setup = s.clone().into_setup(EnPassantMode::Always);
        f(&mut setup.board)?;
        setup.ep_square = None;
        setup.castling_rights = match shakmaty::Castles::from_setup(&setup, self.mode) { Ok(c) | Err(c) => c.castling_rights() };
        VariantPosition::from_setup(self.variant, setup, self.mode).ok()
    }
}
