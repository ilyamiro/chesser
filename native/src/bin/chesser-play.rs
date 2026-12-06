//! Plays games from the starting position, steered toward an image.
//!
//! Usage: chesser-play [--beam N] [--max-plies N] [--min-plies N] [--plausibility N]
//!                     [--max-promotions N] [--threads N] [--seed N] [--rich]  < tables
//!
//! stdin: u32 board count, then count * 64 * 13 f32 (little-endian) cost tables,
//! [board][square, a1 = 0][option: 0 empty, 1-6 white PNBRQK, 7-12 black].
//!
//! For each board a beam search over legal moves keeps the `beam` lines whose
//! positions match the table best, for up to `max_plies` half-moves. The best
//! position seen from `min_plies` on is printed with the moves reaching it:
//!
//!     board index \t cost \t UCI moves separated by spaces
//!
//! With `--rich`:
//!     board index \t cost \t w|b \t 64 option codes (hex nibbles) \t FEN \t SAN moves

use std::{
    env,
    io::{self, Read, Write},
    sync::LazyLock,
};

use rayon::prelude::*;
use shakmaty::{
    attacks, fen::Fen, san::SanPlus, uci::UciMove, Bitboard, CastlingMode, CastlingSide, Chess,
    Color, EnPassantMode, Move, MoveList, Position, Role, Square,
};

const OPTIONS: usize = 13;

struct Params {
    beam: usize,
    max_plies: usize,
    min_plies: usize,
    plausibility: u32,
    max_promotions: usize,
    seed: u64,
    rich: bool,
}

/// Deterministic Zobrist piece-square table for O(1) incremental board hashing.
static ZOBRIST: LazyLock<[[u64; 16]; 64]> = LazyLock::new(|| {
    let mut tbl = [[0u64; 16]; 64];
    let mut s = 0x243f6a8885a308d3u64;
    for sq in 0..64 {
        for c in 1..OPTIONS {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            tbl[sq][c] = z ^ (z >> 31);
        }
    }
    tbl
});

/// Fast open-addressing hash set with O(1) clear via generation counter.
struct FastSeen {
    keys: Vec<u64>,
    gens: Vec<u32>,
    mask: usize,
    epoch: u32,
    len: usize,
}

impl FastSeen {
    fn new(min_cap: usize) -> Self {
        let cap = (min_cap * 4).next_power_of_two().max(256);
        Self {
            keys: vec![0; cap],
            gens: vec![0; cap],
            mask: cap - 1,
            epoch: 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.gens.fill(0);
            self.epoch = 1;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_gens = vec![0u32; new_cap];
        let g = self.epoch;
        for (i, &eg) in self.gens.iter().enumerate() {
            if eg == g {
                let k = self.keys[i];
                let mut j = (k as usize) & new_mask;
                while new_gens[j] == g {
                    j = (j + 1) & new_mask;
                }
                new_gens[j] = g;
                new_keys[j] = k;
            }
        }
        self.keys = new_keys;
        self.gens = new_gens;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn insert(&mut self, key: u64) -> bool {
        if self.len * 2 >= self.keys.len() {
            self.grow();
        }
        let mut i = (key as usize) & self.mask;
        let g = self.epoch;
        loop {
            if self.gens[i] != g {
                self.gens[i] = g;
                self.keys[i] = key;
                self.len += 1;
                return true;
            }
            if self.keys[i] == key {
                return false;
            }
            i = (i + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn code(role: Role, color: Color) -> usize {
    role as usize + if color == Color::White { 0 } else { 6 }
}

fn board_hash(pos: &Chess, z: &[[u64; 16]; 64]) -> u64 {
    let mut h = 0u64;
    for (sq, piece) in pos.board().iter() {
        h ^= z[sq.to_usize()][code(piece.role, piece.color)];
    }
    h
}

/// Table cost of a position: the empty-board cost plus each piece's change to its square.
fn cost(pos: &Chess, table: &[[f32; 16]; 64], empty: f32) -> f32 {
    let mut c = empty;
    for (sq, piece) in pos.board().iter() {
        let s = sq.to_usize();
        c += table[s][code(piece.role, piece.color)] - table[s][0];
    }
    c
}

/// O(1) incremental cost delta for move `m`.
#[inline(always)]
fn delta_cost(turn: Color, m: Move, table: &[[f32; 16]; 64]) -> f32 {
    match m {
        Move::Normal { role, from, capture, to, promotion } => {
            let f = from.to_usize();
            let t = to.to_usize();
            let old_from = code(role, turn);
            let old_to = match capture {
                Some(cap) => code(cap, !turn),
                None => 0,
            };
            let new_to = code(promotion.unwrap_or(role), turn);
            (table[f][0] - table[f][old_from]) + (table[t][new_to] - table[t][old_to])
        }
        Move::EnPassant { from, to } => {
            let f = from.to_usize();
            let t = to.to_usize();
            let cap_sq = Square::from_coords(to.file(), from.rank()).to_usize();
            let p_us = code(Role::Pawn, turn);
            let p_them = code(Role::Pawn, !turn);
            (table[f][0] - table[f][p_us])
                + (table[t][p_us] - table[t][0])
                + (table[cap_sq][0] - table[cap_sq][p_them])
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let rank = king.rank();
            let k_from = king.to_usize();
            let r_from = rook.to_usize();
            let k_to = Square::from_coords(side.king_to_file(), rank).to_usize();
            let r_to = Square::from_coords(side.rook_to_file(), rank).to_usize();
            let kc = code(Role::King, turn);
            let rc = code(Role::Rook, turn);
            (table[k_from][0] - table[k_from][kc])
                + (table[r_from][0] - table[r_from][rc])
                + (table[k_to][kc] - table[k_to][0])
                + (table[r_to][rc] - table[r_to][0])
        }
        Move::Put { role, to } => {
            let t = to.to_usize();
            let c = code(role, turn);
            table[t][c] - table[t][0]
        }
    }
}

/// O(1) incremental Zobrist hash delta for move `m` (computed only on selected candidates).
#[inline(always)]
fn delta_hash(turn: Color, m: Move, z: &[[u64; 16]; 64]) -> u64 {
    match m {
        Move::Normal { role, from, capture, to, promotion } => {
            let f = from.to_usize();
            let t = to.to_usize();
            let old_from = code(role, turn);
            let old_to = match capture {
                Some(cap) => code(cap, !turn),
                None => 0,
            };
            let new_to = code(promotion.unwrap_or(role), turn);
            z[f][old_from] ^ z[t][old_to] ^ z[t][new_to]
        }
        Move::EnPassant { from, to } => {
            let f = from.to_usize();
            let t = to.to_usize();
            let cap_sq = Square::from_coords(to.file(), from.rank()).to_usize();
            let p_us = code(Role::Pawn, turn);
            let p_them = code(Role::Pawn, !turn);
            z[f][p_us] ^ z[t][p_us] ^ z[cap_sq][p_them]
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_queen_side(rook < king);
            let rank = king.rank();
            let k_from = king.to_usize();
            let r_from = rook.to_usize();
            let k_to = Square::from_coords(side.king_to_file(), rank).to_usize();
            let r_to = Square::from_coords(side.rook_to_file(), rank).to_usize();
            let kc = code(Role::King, turn);
            let rc = code(Role::Rook, turn);
            z[k_from][kc] ^ z[r_from][rc] ^ z[k_to][kc] ^ z[r_to][rc]
        }
        Move::Put { role, to } => z[to.to_usize()][code(role, turn)],
    }
}

#[inline(always)]
fn value(role: Role) -> u32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

#[inline(always)]
fn role_at_bb(board: &shakmaty::Board, sq: Square) -> Role {
    let bb = Bitboard::from_square(sq);
    if !(board.pawns() & bb).is_empty() {
        Role::Pawn
    } else if !(board.knights() & bb).is_empty() {
        Role::Knight
    } else if !(board.bishops() & bb).is_empty() {
        Role::Bishop
    } else if !(board.rooks() & bb).is_empty() {
        Role::Rook
    } else if !(board.queens() & bb).is_empty() {
        Role::Queen
    } else {
        Role::King
    }
}

/// Fast mate-in-one check: only clones & tests moves that give check, and skips
/// full `is_checkmate()` whenever the enemy king has an obvious safe flight square.
fn has_mate_in_one(pos: &Chess, moves: &MoveList) -> bool {
    let board = pos.board();
    let turn = pos.turn();
    let them = !turn;
    let Some(ek) = board.king_of(them) else { return false };
    let occ = board.occupied();

    let chk_pawn = attacks::pawn_attacks(them, ek);
    let chk_knight = attacks::knight_attacks(ek);
    let chk_bishop = attacks::bishop_attacks(ek, occ);
    let chk_rook = attacks::rook_attacks(ek, occ);
    let chk_queen = chk_bishop | chk_rook;

    let our = board.by_color(turn);
    let snipers = (attacks::bishop_attacks(ek, Bitboard::EMPTY) & (board.bishops() | board.queens()) & our)
        | (attacks::rook_attacks(ek, Bitboard::EMPTY) & (board.rooks() | board.queens()) & our);
    let mut dc_blockers = Bitboard::EMPTY;
    for s in snipers {
        let between = attacks::between(ek, s) & occ;
        if between.count() == 1 {
            dc_blockers |= between;
        }
    }

    let ek_ring = attacks::king_attacks(ek);

    for &m in moves {
        let gives_check = match m {
            Move::Normal { role, from, to, promotion, .. } => {
                let nr = promotion.unwrap_or(role);
                let direct = match nr {
                    Role::Pawn => chk_pawn.contains(to),
                    Role::Knight => chk_knight.contains(to),
                    Role::Bishop => chk_bishop.contains(to),
                    Role::Rook => chk_rook.contains(to),
                    Role::Queen => chk_queen.contains(to),
                    Role::King => false,
                };
                direct || (dc_blockers.contains(from) && !attacks::aligned(ek, from, to))
            }
            Move::EnPassant { .. } | Move::Castle { .. } | Move::Put { .. } => true,
        };
        if !gives_check {
            continue;
        }
        let mut p = pos.clone();
        p.play_unchecked(m);
        // Quick king-escape test before full legal-move generation inside is_checkmate().
        let pb = p.board();
        let occ_no_ek = pb.occupied().without(ek);
        let escapes = ek_ring & !pb.by_color(them);
        let mut has_escape = false;
        for esc in escapes {
            if pb.attacks_to(esc, turn, occ_no_ek).is_empty() {
                has_escape = true;
                break;
            }
        }
        if has_escape {
            continue;
        }
        if p.is_checkmate() {
            return true;
        }
    }
    false
}

#[inline(always)]
fn all_pawn_attacks(turn: Color, pawns: Bitboard) -> Bitboard {
    const NOT_A: u64 = 0xfefefefefefefefe;
    const NOT_H: u64 = 0x7f7f7f7f7f7f7f7f;
    let p = u64::from(pawns);
    let att = if turn == Color::White {
        ((p & NOT_A) << 7) | ((p & NOT_H) << 9)
    } else {
        ((p & NOT_H) >> 7) | ((p & NOT_A) >> 9)
    };
    Bitboard(att)
}

/// Forward bitboard check for whether `turn` has any legal capture winning a piece outright
/// (undefended or by a cheaper piece). Uses ~4 slider lookups instead of ~24.
fn piece_hangs(pos: &Chess, _last_to: Square) -> bool {
    if !pos.checkers().is_empty() || pos.ep_square(EnPassantMode::Legal).is_some() {
        let board = pos.board();
        let turn = pos.turn();
        let them = !turn;
        let occ = board.occupied();
        for m in pos.capture_moves() {
            let Some(captured) = m.capture() else { continue };
            if value(m.role()) < value(captured) {
                return true;
            }
            match m {
                Move::Normal { from, to, .. } => {
                    if board.attacks_to(to, them, occ.without(from)).is_empty() {
                        return true;
                    }
                }
                _ => {
                    let mut p = pos.clone();
                    p.play_unchecked(m);
                    if p.board().attacks_to(m.to(), p.turn(), p.board().occupied()).is_empty() {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    let board = pos.board();
    let turn = pos.turn();
    let them = !turn;
    let occ = board.occupied();
    let Some(our_k) = board.king_of(turn) else { return false };
    let our_k_bb = Bitboard::from_square(our_k);
    let our = board.by_color(turn);
    let enemy = board.by_color(them);
    let enemy_targets = enemy & !board.kings();
    if enemy_targets.is_empty() {
        return false;
    }

    // Compute our pieces pinned to our king.
    let enemy_snipers = (attacks::bishop_attacks(our_k, Bitboard::EMPTY) & (board.bishops() | board.queens()) & enemy)
        | (attacks::rook_attacks(our_k, Bitboard::EMPTY) & (board.rooks() | board.queens()) & enemy);
    let mut pinned = Bitboard::EMPTY;
    for s in enemy_snipers {
        let between = attacks::between(our_k, s) & occ;
        if between.count() == 1 {
            pinned |= between;
        }
    }

    let unpinned = our & !pinned & !our_k_bb;
    let enemy_non_pawns = enemy_targets & !board.pawns();
    let enemy_rq = enemy_targets & (board.rooks() | board.queens());
    let enemy_q = enemy_targets & board.queens();

    // 1. Unpinned pawn attacks: instant win against any enemy N/B/R/Q.
    let p_att = all_pawn_attacks(turn, unpinned & board.pawns());
    if !(p_att & enemy_non_pawns).is_empty() {
        return true;
    }

    // 2. Unpinned knight & bishop attacks: instant win against any enemy R/Q.
    let mut minor_att = Bitboard::EMPTY;
    for sq in unpinned & board.knights() {
        minor_att |= attacks::knight_attacks(sq);
    }
    for sq in unpinned & board.bishops() {
        minor_att |= attacks::bishop_attacks(sq, occ);
    }
    if !(minor_att & enemy_rq).is_empty() {
        return true;
    }

    // 3. Unpinned rook attacks: instant win against any enemy Q.
    let mut rook_att = Bitboard::EMPTY;
    for sq in unpinned & board.rooks() {
        rook_att |= attacks::rook_attacks(sq, occ);
    }
    if !(rook_att & enemy_q).is_empty() {
        return true;
    }

    // 4. Unpinned queen attacks.
    let mut queen_att = Bitboard::EMPTY;
    for sq in unpinned & board.queens() {
        queen_att |= attacks::queen_attacks(sq, occ);
    }

    // 5. Pinned pieces (rare): restrict attacks along the pin ray.
    let mut pin_att = Bitboard::EMPTY;
    let pinned_ours = pinned & our;
    if !pinned_ours.is_empty() {
        for from in pinned_ours {
            let ray = attacks::ray(our_k, from);
            let role = role_at_bb(board, from);
            let a = match role {
                Role::Pawn => attacks::pawn_attacks(turn, from) & ray,
                Role::Knight => Bitboard::EMPTY, // pinned knight can never move
                Role::Bishop => attacks::bishop_attacks(from, occ) & ray,
                Role::Rook => attacks::rook_attacks(from, occ) & ray,
                Role::Queen => attacks::queen_attacks(from, occ) & ray,
                Role::King => Bitboard::EMPTY,
            };
            let hit = a & enemy_targets;
            if !hit.is_empty() {
                let rval = value(role);
                for sq in hit {
                    if rval < value(role_at_bb(board, sq)) {
                        return true;
                    }
                }
                pin_att |= hit;
            }
        }
    }

    // 6. Check undefended captures ONLY on enemy squares actually attacked by us!
    let king_att = attacks::king_attacks(our_k);
    let hit = (p_att | minor_att | rook_att | queen_att | pin_att | king_att) & enemy_targets;
    for sq in hit {
        // Removing an attacker can only UNBLOCK defenders, never remove existing ones.
        if !board.attacks_to(sq, them, occ).is_empty() {
            continue;
        }
        // sq has zero current defenders; check if any legal attacker leaves it undefended (no x-ray defender behind `from`).
        let att = board.attacks_to(sq, turn, occ);
        for from in att & !our_k_bb {
            if pinned.contains(from) && !attacks::aligned(our_k, from, sq) {
                continue;
            }
            if board.attacks_to(sq, them, occ.without(from)).is_empty() {
                return true;
            }
        }
        if !(att & our_k_bb).is_empty() {
            if board.attacks_to(sq, them, occ.without(our_k)).is_empty() {
                return true;
            }
        }
    }
    false
}

fn promotions(pos: &Chess, color: Color) -> usize {
    let b = pos.board();
    let mine = b.by_color(color);
    let n = |bb: Bitboard| (bb & mine).count();
    let bishops = b.bishops() & mine;
    n(b.queens()).saturating_sub(1)
        + n(b.rooks()).saturating_sub(2)
        + n(b.knights()).saturating_sub(2)
        + (bishops & Bitboard::LIGHT_SQUARES).count().saturating_sub(1)
        + (bishops & Bitboard::DARK_SQUARES).count().saturating_sub(1)
}

/// Check plausibility and return the position's legal moves on success.
fn plausible_moves(pos: &Chess, p: &Params, is_promo: bool, mover: Color, last_to: Square) -> Option<MoveList> {
    if is_promo && promotions(pos, mover) > p.max_promotions {
        return None;
    }
    if p.plausibility >= 2 && piece_hangs(pos, last_to) {
        return None;
    }
    let moves = pos.legal_moves();
    if moves.is_empty() {
        return None; // checkmate or stalemate
    }
    if p.plausibility >= 1 && has_mate_in_one(pos, &moves) {
        return None;
    }
    Some(moves)
}

struct Node {
    pos: Chess,
    cost: f32,
    hash: u64,
    moves_start: u32,
    moves_len: u16,
    id: usize,
}

#[derive(Clone, Copy)]
struct Cand {
    key: u32, // sortable bits of non-negative f32 score
    cost: f32,
    m: Move,
    bi: u16,
}

#[inline(always)]
fn f32_sort_key(x: f32) -> u32 {
    let b = x.to_bits();
    if (b & 0x8000_0000) == 0 {
        b | 0x8000_0000
    } else {
        !b
    }
}

#[inline(always)]
fn xorshift(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

/// Best (cost, moves) for one board.
fn play(raw_table: &[f32], p: &Params, seed: u64) -> (f32, Vec<Move>) {
    let z = &*ZOBRIST;
    let mut table = [[0.0f32; 16]; 64];
    let mut empty = 0.0f32;
    for sq in 0..64 {
        let base = sq * OPTIONS;
        empty += raw_table[base];
        for o in 0..OPTIONS {
            table[sq][o] = raw_table[base + o];
        }
    }

    let start = Chess::default();
    let start_cost = cost(&start, &table, empty);
    let start_hash = board_hash(&start, z);
    let mut beam_moves: Vec<Move> = start.legal_moves().into_iter().collect();
    let mut next_moves: Vec<Move> = Vec::with_capacity(p.beam * 40);

    let mut history: Vec<(usize, Option<Move>)> = Vec::with_capacity(p.beam * p.max_plies + 1);
    history.push((0, None));
    let mut beam = vec![Node {
        pos: start,
        cost: start_cost,
        hash: start_hash,
        moves_start: 0,
        moves_len: beam_moves.len() as u16,
        id: 0,
    }];
    let mut next_beam: Vec<Node> = Vec::with_capacity(p.beam);

    let mut best = (f32::INFINITY, 0usize);
    let mut best_any = (f32::INFINITY, 0usize);
    let mut rng = seed | 1;

    let mut children: Vec<Cand> = Vec::with_capacity(p.beam * 40);
    let mut seen = FastSeen::new(p.beam * 4);
    let mut prev_used = p.beam * 2;

    for ply in 1..=p.max_plies {
        children.clear();
        for (bi, node) in beam.iter().enumerate() {
            let turn = node.pos.turn();
            let base_c = node.cost;
            let bi_u16 = bi as u16;
            let s = node.moves_start as usize;
            let e = s + node.moves_len as usize;
            for &m in &beam_moves[s..e] {
                let c = base_c + delta_cost(turn, m, &table);
                let score = c * (1.0 + 0.02 * (xorshift(&mut rng) - 0.5));
                children.push(Cand {
                    key: f32_sort_key(score),
                    cost: c,
                    m,
                    bi: bi_u16,
                });
            }
        }

        seen.clear();
        next_beam.clear();
        next_moves.clear();

        let total = children.len();
        let mut offset = 0usize;
        let mut inspected = 0usize;
        let mut batch_sz = (prev_used + prev_used / 4).max(p.beam * 2);
        while offset < total && next_beam.len() < p.beam {
            let rem = total - offset;
            let take = batch_sz.min(rem);
            let slice = &mut children[offset..total];
            if take < rem {
                slice.select_nth_unstable_by_key(take, |c| c.key);
            }
            let chunk = &mut slice[..take];
            chunk.sort_unstable_by_key(|c| c.key);

            for cand in chunk.iter() {
                if next_beam.len() == p.beam {
                    break;
                }
                inspected += 1;
                let parent = &beam[cand.bi as usize];
                let mover = parent.pos.turn();
                let child_hash = parent.hash ^ delta_hash(mover, cand.m, z);
                // Deduplicate BEFORE cloning Chess or playing the move!
                if !seen.insert(child_hash) {
                    continue;
                }
                let mut child = parent.pos.clone();
                child.play_unchecked(cand.m);
                let Some(moves) =
                    plausible_moves(&child, p, cand.m.promotion().is_some(), mover, cand.m.to())
                else {
                    continue;
                };
                history.push((parent.id, Some(cand.m)));
                let id = history.len() - 1;
                let c = cand.cost;
                if ply >= p.min_plies && c < best.0 {
                    best = (c, id);
                }
                if c < best_any.0 {
                    best_any = (c, id);
                }
                let m_start = next_moves.len() as u32;
                let m_len = moves.len() as u16;
                if ply < p.max_plies {
                    next_moves.extend_from_slice(&moves);
                }
                next_beam.push(Node {
                    pos: child,
                    cost: c,
                    hash: child_hash,
                    moves_start: m_start,
                    moves_len: m_len,
                    id,
                });
            }
            offset += take;
            batch_sz = (batch_sz * 2).min(rem);
        }
        prev_used = inspected;

        if next_beam.is_empty() {
            break;
        }
        std::mem::swap(&mut beam, &mut next_beam);
        std::mem::swap(&mut beam_moves, &mut next_moves);
    }

    if best.0.is_infinite() {
        best = best_any;
    }
    let mut moves = Vec::new();
    let mut id = best.1;
    while let (parent, Some(m)) = history[id] {
        moves.push(m);
        id = parent;
    }
    moves.reverse();
    let mut end = Chess::default();
    for &m in &moves {
        end.play_unchecked(m);
    }
    (cost(&end, &table, empty), moves)
}

fn format_rich(moves: &[Move]) -> (char, String, String, String) {
    let mut pos = Chess::default();
    let mut sans = Vec::with_capacity(moves.len());
    for &m in moves {
        let san = SanPlus::from_move_and_play_unchecked(&mut pos, m);
        sans.push(san.to_string());
    }
    let turn = if pos.turn() == Color::White { 'w' } else { 'b' };
    let mut opts = [0u8; 64];
    for (sq, piece) in pos.board().iter() {
        opts[sq.to_usize()] = code(piece.role, piece.color) as u8;
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut opts_hex = String::with_capacity(64);
    for &o in &opts {
        opts_hex.push(HEX[o as usize] as char);
    }
    let fen = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
    (turn, opts_hex, fen, sans.join(" "))
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut p = Params {
        beam: 256,
        max_plies: 120,
        min_plies: 20,
        plausibility: 2,
        max_promotions: 1,
        seed: 0,
        rich: false,
    };
    let mut threads = 0usize;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--rich" {
            p.rich = true;
            i += 1;
            continue;
        }
        let v: u64 = args[i + 1].parse().expect("numeric option value");
        match args[i].as_str() {
            "--beam" => p.beam = v as usize,
            "--max-plies" => p.max_plies = v as usize,
            "--min-plies" => p.min_plies = v as usize,
            "--plausibility" => p.plausibility = v as u32,
            "--max-promotions" => p.max_promotions = v as usize,
            "--threads" => threads = v as usize,
            "--seed" => p.seed = v,
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    }

    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let count = u32::from_le_bytes(input[..4].try_into().unwrap()) as usize;
    let floats: Vec<f32> = input[4..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(floats.len(), count * 64 * OPTIONS, "table size mismatch");

    let results: Vec<(f32, Vec<Move>)> = (0..count)
        .into_par_iter()
        .map(|b| {
            play(
                &floats[b * 64 * OPTIONS..(b + 1) * 64 * OPTIONS],
                &p,
                p.seed.wrapping_mul(1_000_003) + b as u64 + 1,
            )
        })
        .collect();

    let mut out = io::BufWriter::new(io::stdout().lock());
    if p.rich {
        let formatted: Vec<(char, String, String, String)> =
            results.par_iter().map(|(_, moves)| format_rich(moves)).collect();
        for (b, ((c, _), (turn, opts_hex, fen, sans))) in results.iter().zip(formatted.iter()).enumerate() {
            writeln!(out, "{b}\t{c}\t{turn}\t{opts_hex}\t{fen}\t{sans}")?;
        }
    } else {
        for (b, (c, moves)) in results.iter().enumerate() {
            let uci: Vec<String> =
                moves.iter().map(|m| UciMove::from_move(*m, CastlingMode::Standard).to_string()).collect();
            writeln!(out, "{b}\t{c}\t{}", uci.join(" "))?;
        }
    }
    Ok(())
}
