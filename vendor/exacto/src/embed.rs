//! Step 0: token embedding (q4 word table, int8 positions, type vector), LayerNorm over 128 values and
//! the projection to 256, giving the initial state.
//!
//! raw[i] = (nibble - 8) * wm[id, block] + pos[p, i] * pm[p] + type[i], all in one integer unit chosen
//! at export so that |raw| <= 2^19; then c = 128 raw - sum keeps |c| <= 2^27 and sum c^2 < 2^62.
use crate::nonlinear::isqrt;
use crate::state::{State, MAX_T, PAD};
use crate::step::{has_header, make_header, shifts_ok, StepError, HEADER};
use crate::swar::Lut;
use crate::*;
use alloc::vec;

pub const E: usize = 128;
pub const VOCAB: usize = 16000;
pub const MAX_POS: usize = 512;
const D: usize = 256;
/// Bound on |raw| that the export guarantees and [`validate_embed`] checks.
pub const RAW_MAX: i64 = 1 << 19;

/// One word row: block multipliers i32 [4] | nibbles [4][16].
pub const ROW: usize = 80;
/// Word blob: header "TDW1" | 0 | 0 | 0 0 | rows [VOCAB][ROW]. On ledger it is stored in chunks of rows,
/// and a step reads only the chunks its tokens need (see [`Words`]).
pub const WORD_BYTES: usize = HEADER + VOCAB * ROW;

/// Access to the rows of the word table.
pub trait Words {
    /// The ROW bytes of token `id` (< VOCAB), or None if this table does not hold it.
    fn row(&self, id: usize) -> Option<&[u8]>;
}
/// The whole canonical word blob.
pub struct WordBlob<'a>(pub &'a [u8]);
impl Words for WordBlob<'_> {
    fn row(&self, id: usize) -> Option<&[u8]> {
        self.0.get(HEADER + id * ROW..HEADER + (id + 1) * ROW)
    }
}
/// Embedding blob: header "TDE1" | input bits | 0 | 0 0 | shifts u8 [eln, 0..] | type i32 [128] |
/// position multiplier i32 [512] | positions i8 [512][128] | eln w i32 [128] | eln bias i64 [128] |
/// proj Mat(256, 256): columns 128.. have zero multipliers.
pub const EMBED_BYTES: usize = HEADER + 8 + 4 * E + 4 * MAX_POS + MAX_POS * E + 12 * E + Mat::byte_len(D, D);

pub fn word_header() -> [u8; HEADER] {
    make_header(b"TDW1", 0, 0)
}
pub fn embed_header<F: Fmt>() -> [u8; HEADER] {
    make_header(b"TDE1", F::IN_BITS, 0)
}

struct Parts<'a> {
    shift: u32,
    typ: &'a [u8],
    pm: &'a [u8],
    pos: &'a [u8],
    w: &'a [u8],
    bias: &'a [u8],
    proj: Mat<'a>,
}

fn parts<F: Fmt>(p: &[u8]) -> Result<Parts<'_>, StepError> {
    if !has_header(p, EMBED_BYTES, b"TDE1", F::IN_BITS) {
        return Err(StepError::Blob);
    }
    let sh = &p[HEADER..HEADER + 8];
    if !shifts_ok(sh, 2) {
        return Err(StepError::Bounds);
    }
    fn take<'a>(c: &mut &'a [u8], n: usize) -> &'a [u8] {
        let (a, b) = c.split_at(n);
        *c = b;
        a
    }
    let c = &mut &p[HEADER + 8..];
    let typ = take(c, 4 * E);
    let pm = take(c, 4 * MAX_POS);
    let pos = take(c, MAX_POS * E);
    let w = take(c, 4 * E);
    let bias = take(c, 8 * E);
    let proj = Mat::parse(take(c, Mat::byte_len(D, D)), D, D, sh[1] as u32);
    Ok(Parts { shift: sh[0] as u32, typ, pm, pos, w, bias, proj })
}

/// Full check of the embedding and word blobs, run once when they are accepted.
pub fn validate_embed<F: Fmt>(p: &[u8], word: &[u8]) -> Result<(), StepError> {
    if !has_header(word, WORD_BYTES, b"TDW1", 0) {
        return Err(StepError::Blob);
    }
    validate_embed_rows::<F>(p, word_rows_max(&word[HEADER..]).ok_or(StepError::Blob)?)
}

/// Largest |multiplier| of a run of whole word-table rows (None if `rows` is not whole rows), so the table
/// can be checked piece by piece when it is uploaded in chunks.
pub fn word_rows_max(rows: &[u8]) -> Option<i64> {
    if !rows.len().is_multiple_of(ROW) {
        return None;
    }
    Some(rows.chunks(ROW).flat_map(|r| (0..4).map(move |i| (rd_i32(r, i) as i64).abs())).max().unwrap_or(0))
}

/// [`validate_embed`] with the word table summarized by [`word_rows_max`] over all its rows.
pub fn validate_embed_rows<F: Fmt>(p: &[u8], max_wm: i64) -> Result<(), StepError> {
    let x = parts::<F>(p)?;
    let max_pm = (0..MAX_POS).map(|i| (rd_i32(x.pm, i) as i64).abs()).max().unwrap_or(0);
    let max_t = (0..E).map(|i| (rd_i32(x.typ, i) as i64).abs()).max().unwrap_or(0);
    // |n| <= 2^24 (normalized value times 2^24 / sqrt(128)), |w| < 2^31
    let eln_ok = (0..E).all(|i| rd_i64(x.bias, i).unsigned_abs() < 1 << 61);
    let pad_ok = (0..D).all(|r| (4..8).all(|b| rd_i16(x.proj.m, r * 8 + b) == 0));
    if 8 * max_wm + 128 * max_pm + max_t <= RAW_MAX && eln_ok && pad_ok && x.proj.validate::<F>() {
        Ok(())
    } else {
        Err(StepError::Bounds)
    }
}

/// Initial state (step 0) of a request of t = ids.len() tokens whose first `s` tokens are the message.
/// The blobs must have passed [`validate_embed`].
pub fn embed<F: Fmt>(p: &[u8], word: &impl Words, ids: &[u16], pos: &[u16], s: usize) -> Result<State, StepError> {
    let x = parts::<F>(p)?;
    let t = ids.len();
    if t == 0 || t > MAX_T || pos.len() != t || s == 0 || s > t
        || ids.iter().any(|&i| i as usize >= VOCAB) || pos.iter().any(|&q| q as usize >= MAX_POS)
    {
        return Err(StepError::Input);
    }
    let (l, lane) = (F::L, F::LANE);
    let mut st = State { t, s, step: 0, piece: 0, x: vec![0i16; t.div_ceil(PAD) * PAD * D], kv: None };
    let mut lut = Lut::new(D);
    let mut x4 = [0u64; D];
    let mut out = vec![0i16; l * D];
    for g in 0..t.div_ceil(l) {
        x4.fill(0);
        for j in g * l..(g * l + l).min(t) {
            let (id, ps) = (ids[j] as usize, pos[j] as usize);
            let row = word.row(id).filter(|r| r.len() == ROW).ok_or(StepError::Input)?;
            let mut raw = [0i64; E];
            for b in 0..4 {
                let m = rd_i32(row, b) as i64;
                for i in 0..16 {
                    let v = row[16 + b * 16 + i];
                    raw[b * 32 + i] = ((v & 15) as i64 - 8) * m;
                    raw[b * 32 + i + 16] = ((v >> 4) as i64 - 8) * m;
                }
            }
            let pm = rd_i32(x.pm, ps) as i64;
            let mut sum = 0i64;
            for (i, r) in raw.iter_mut().enumerate() {
                *r += x.pos[ps * E + i] as i8 as i64 * pm + rd_i32(x.typ, i) as i64;
                sum += *r;
            }
            let mut sq = 0u64;
            for r in raw.iter_mut() {
                *r = *r * E as i64 - sum;
                sq = sq.wrapping_add((*r * *r) as u64);
            }
            let inv = ((1u64 << 44) / isqrt(sq).max(1)) as i64;
            let sh = lane * (j - g * l) as u32;
            for (i, &c) in raw.iter().enumerate() {
                let n = c.wrapping_mul(inv) >> 20;
                let q = n.wrapping_mul(rd_i32(x.w, i) as i64).wrapping_add(rd_i64(x.bias, i)) >> x.shift;
                x4[i] |= (q.clamp(0, F::QMAX) as u64) << sh;
            }
        }
        lut.build(&x4);
        F::apply::<16>(&lut, &x.proj, &mut out);
        let n = (t - g * l).min(l);
        st.x[g * l * D..(g * l + n) * D].copy_from_slice(&out[..n * D]);
    }
    Ok(st)
}
