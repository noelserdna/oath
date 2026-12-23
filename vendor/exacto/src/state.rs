//! Canonical activation state between steps.
//!
//! Bytes: "TDS1" | t u16 | s u16 | next_step u16 | piece u16 | activations i16 LE [t][256]
//!        [ | k i16 LE [t][256] | v i8 [t][256] ]   (only inside a split attention half, see below)
//! Its Blake2b-256 hash is what each step publishes.
//!
//! `next_step` is the next half layer (0..24, 24 = done) and `piece` the next piece of it (see
//! [`crate::step::Plan`]); between whole half layers `piece` is 0, so a request that is never split has
//! exactly the bytes (and hashes) of version 0.2. Inside a split attention half (piece >= 1) the state also
//! carries the keys and values of every token, computed by the first pieces from the activations before the
//! half (rows not yet computed are zero); the last piece drops them.
use crate::step::{Plan, PLAN, STEPS};
use alloc::vec::Vec;

pub const HEADER: usize = 12;
pub const D: usize = 256;
/// In-memory rows are padded so that both input formats (3 or 4 tokens per word) see whole groups.
pub const PAD: usize = 12;
/// Longest sequence: state token + 127 message tokens + a question of up to 192 tokens.
pub const MAX_T: usize = 320;

/// Keys (12 bits) and values (8 bits) of every token for the attention half in progress, rows padded like x.
pub struct Kv {
    pub k: Vec<i16>,
    pub v: Vec<i16>,
}

impl Kv {
    pub fn zeros(t: usize) -> Kv {
        let n = t.div_ceil(PAD) * PAD * D;
        Kv { k: alloc::vec![0; n], v: alloc::vec![0; n] }
    }
}

pub struct State {
    pub t: usize,
    pub s: usize,
    pub step: u16,
    pub piece: u16,
    /// [t rounded up to a multiple of 12][256]; padding rows are zero and not serialized.
    pub x: Vec<i16>,
    pub kv: Option<Kv>,
}

/// Bytes of the activations part (header included).
pub fn main_len(t: usize) -> usize {
    HEADER + t * D * 2
}

/// Bytes of the key/value part.
pub fn kv_len(t: usize) -> usize {
    t * D * 3
}

/// Whether a state with this header carries keys and values (None: not a valid header).
pub fn header_needs_kv(b: &[u8], plan: &Plan) -> Option<bool> {
    let (t, _, step, piece) = header(b, plan)?;
    Some(needs_kv(t, step, piece, plan))
}

fn needs_kv(t: usize, step: u16, piece: u16, plan: &Plan) -> bool {
    step < STEPS && step.is_multiple_of(2) && piece >= 1 && plan.attn(t).is_some()
}

/// (t, s, step, piece) of a valid header.
fn header(b: &[u8], plan: &Plan) -> Option<(usize, usize, u16, u16)> {
    if b.len() < HEADER || &b[..4] != b"TDS1" {
        return None;
    }
    let u = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let (t, s, step, piece) = (u(4) as usize, u(6) as usize, u(8), u(10));
    if t == 0 || t > MAX_T || s == 0 || s > t || step > STEPS {
        return None;
    }
    let ok_piece = if step == STEPS { piece == 0 } else { piece < plan.pieces(t, !step.is_multiple_of(2)) };
    ok_piece.then_some((t, s, step, piece))
}

impl State {
    pub fn decode(b: &[u8]) -> Option<State> {
        Self::decode_with(b, &PLAN)
    }

    pub fn decode_with(b: &[u8], plan: &Plan) -> Option<State> {
        let (t, ..) = header(b, plan)?;
        let m = main_len(t).min(b.len());
        Self::decode_parts_with(&b[..m], &b[m..], plan)
    }

    /// The state from its activations part and its key/value part (empty when it has none), as the
    /// contract stores them.
    pub fn decode_parts(main: &[u8], kv: &[u8]) -> Option<State> {
        Self::decode_parts_with(main, kv, &PLAN)
    }

    pub fn decode_parts_with(main: &[u8], kv: &[u8], plan: &Plan) -> Option<State> {
        let (t, s, step, piece) = header(main, plan)?;
        let with_kv = needs_kv(t, step, piece, plan);
        if main.len() != main_len(t) || kv.len() != if with_kv { kv_len(t) } else { 0 } {
            return None;
        }
        let n = t.div_ceil(PAD) * PAD * D;
        let mut x = alloc::vec![0i16; n];
        // SAFETY: length checked above; little-endian target enforced in lib.rs; i16 accepts any bytes.
        unsafe { copy8(main.as_ptr().add(HEADER), x.as_mut_ptr() as *mut u8, t * D * 2) };
        let kv = with_kv.then(|| {
            let mut c = Kv::zeros(t);
            unsafe { copy8(kv.as_ptr(), c.k.as_mut_ptr() as *mut u8, t * D * 2) };
            for (o, &b) in c.v[..t * D].iter_mut().zip(&kv[t * D * 2..]) {
                *o = b as i8 as i16;
            }
            c
        });
        Some(State { t, s, step, piece, x, kv })
    }

    /// Canonical bytes; the activations part is the first [`main_len`] bytes.
    pub fn encode(&self) -> Vec<u8> {
        let n = self.t * D * 2;
        assert!(self.t >= 1 && self.t <= MAX_T && self.s >= 1 && self.s <= self.t && self.step <= STEPS);
        let extra = if self.kv.is_some() { kv_len(self.t) } else { 0 };
        let mut b = alloc::vec![0u8; HEADER + n + extra];
        b[..4].copy_from_slice(b"TDS1");
        b[4..6].copy_from_slice(&(self.t as u16).to_le_bytes());
        b[6..8].copy_from_slice(&(self.s as u16).to_le_bytes());
        b[8..10].copy_from_slice(&self.step.to_le_bytes());
        b[10..12].copy_from_slice(&self.piece.to_le_bytes());
        assert!(self.x.len() * 2 >= n);
        unsafe { copy8(self.x.as_ptr() as *const u8, b.as_mut_ptr().add(HEADER), n) };
        if let Some(c) = &self.kv {
            assert!(c.k.len() * 2 >= n && c.v.len() >= self.t * D);
            unsafe { copy8(c.k.as_ptr() as *const u8, b.as_mut_ptr().add(HEADER + n), n) };
            // values are 8-bit outputs (saturated by the kernel), so the cast keeps them
            for (o, &v) in b[HEADER + 2 * n..].iter_mut().zip(&c.v[..self.t * D]) {
                *o = v as i8 as u8;
            }
        }
        b
    }
}

/// Copy `n` bytes (a multiple of 64), 64 at a time: there is no bulk memory in the Radix Engine.
unsafe fn copy8(src: *const u8, dst: *mut u8, n: usize) {
    assert!(n.is_multiple_of(64));
    for i in 0..n / 64 {
        let (s, d) = ((src as *const u64).add(i * 8), (dst as *mut u64).add(i * 8));
        macro_rules! one { ($($k:literal)*) => { $( d.add($k).write_unaligned(s.add($k).read_unaligned()); )* } }
        one!(0 1 2 3 4 5 6 7);
    }
}
