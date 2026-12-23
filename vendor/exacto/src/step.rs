//! The two half-layer steps, as pure functions of (parameter blob, state).
//!
//! Half layer k of an inference (0 <= k < 24) is the attention half of layer k/2 when k is even, its
//! feed-forward half when k is odd. Every parameter blob names its kind, input format and layer, and a
//! step refuses a blob or state that does not match, so a dispute cannot replay weights in the wrong
//! format or order.
//!
//! A long request does not fit one half layer in one transaction, so [`piece_step`] runs a half layer in
//! pieces, as many as [`Plan`] says for the request's length t (one for short requests: the whole half, as
//! [`attn_step`] / [`ffn_step`]). Every piece is again a pure function of (blob, state) and computes each
//! token exactly as the whole half does: splitting changes the trace of states, never the arithmetic.
//! - Feed-forward: per token, so piece j takes the j-th run of tokens.
//! - Attention: the first pieces compute the keys and values of runs of tokens from the activations before
//!   the half and keep them in the state; the next pieces take runs of queries, read every key and value,
//!   and update their own rows only (the rows a later piece projects are still untouched).
use crate::attn::{attention, attention_rows, ScoreScale};
use crate::nonlinear::{add_norm, gelu, quant_pack, InMap};
use crate::state::{Kv, State, PAD};
use crate::swar::Lut;
use crate::*;
use alloc::vec;

const D: usize = 256;
const H: usize = 768;
const NORM: usize = D * 12;
pub const LAYERS: u16 = 12;
pub const STEPS: u16 = 2 * LAYERS;

/// Blob header: magic "TDA1" (attention) or "TDF1" (feed-forward) | input bits (8 or 12) | layer | 0 0
pub const HEADER: usize = 8;
/// Attention blob: header | shifts u8 [q,k,v,score,o,norm,0,0] | in map 8 | q | k | v | score mult i32[4] |
/// o-in map 8 | o | norm
pub const ATTN_BYTES: usize = HEADER + 8 + 96 + 4 * Mat::byte_len(D, D) + 16 + 96 + NORM;
/// Feed-forward blob: header | shifts u8 [fc,fc2,norm,0..] | in map 8 | fc | fc2-in map 24 | fc2 | norm
pub const FFN_BYTES: usize = HEADER + 8 + 96 + Mat::byte_len(H, D) + 288 + Mat::byte_len(D, H) + NORM;

/// How a half layer is split into pieces, as a function of the request length t only (known when the
/// request is made). Token runs are multiples of 12 so that groups of 3 or 4 tokens never straddle pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Longest t whose attention half runs whole.
    pub attn_whole: usize,
    /// Tokens per key/value piece, at most (a multiple of 12).
    pub kv_chunk: usize,
    /// Queries per piece: q_budget / (q_base + t), rounded down to a multiple of 12 (each query reads t keys).
    pub q_budget: usize,
    pub q_base: usize,
    /// Tokens per feed-forward piece, at most (a multiple of 12).
    pub ffn_chunk: usize,
}

/// The plan of the contract, fitted to the costs measured in the Radix Engine (docs/bench-results.md §10):
/// every piece stays under ~80 M execution units up to t = 320. A query piece of c queries costs about
/// 11.5 + 0.058 t + c (0.232 + 0.00134 t) M when every query reads all t keys (question tokens), hence
/// c <= 28900 / (62 + t); a key/value piece 9.8 + 0.042 t + 0.17 c; a feed-forward piece 21 + 0.52 c.
pub const PLAN: Plan = Plan { attn_whole: 108, kv_chunk: 288, q_budget: 28_900, q_base: 62, ffn_chunk: 96 };

/// Splits t tokens into runs of at most `chunk` (a multiple of 12): (run length, number of runs). The
/// runs are as even as multiples of 12 allow; the last one may be shorter.
pub fn runs(t: usize, chunk: usize) -> (usize, u16) {
    let n = t.div_ceil(chunk);
    let len = t.div_ceil(n).div_ceil(PAD) * PAD;
    (len, t.div_ceil(len) as u16)
}

impl Plan {
    /// Feed-forward runs.
    pub fn ffn(&self, t: usize) -> (usize, u16) {
        runs(t, self.ffn_chunk)
    }

    /// Attention: None when the half runs whole, else (key/value runs, query runs).
    pub fn attn(&self, t: usize) -> Option<((usize, u16), (usize, u16))> {
        if t <= self.attn_whole {
            return None;
        }
        let q = (self.q_budget / (self.q_base + t) / PAD * PAD).max(PAD);
        Some((runs(t, self.kv_chunk), runs(t, q)))
    }

    /// Pieces of one half layer.
    pub fn pieces(&self, t: usize, ffn: bool) -> u16 {
        if ffn {
            self.ffn(t).1
        } else {
            self.attn(t).map_or(1, |(kv, q)| kv.1 + q.1)
        }
    }

    /// Transactions of a whole inference: embedding, every piece of the 24 half layers, answer.
    pub fn steps(&self, t: usize) -> u16 {
        2 + LAYERS * (self.pieces(t, false) + self.pieces(t, true))
    }

    fn valid(&self) -> bool {
        let m = |c: usize| c >= PAD && c.is_multiple_of(PAD);
        m(self.kv_chunk) && m(self.ffn_chunk) && self.q_base > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepError {
    /// Wrong length, magic, format or padding bytes.
    Blob,
    /// The blob is for another layer or half than the state's next step.
    Order,
    /// The state has already gone through all steps.
    Done,
    /// A constant outside the bounds the kernels rely on.
    Bounds,
    /// A request outside the model's limits (token ids, positions, lengths, question layout).
    Input,
    /// The answer needs the state after the last step.
    NotDone,
}

/// Header for a blob of the given kind, format and layer.
pub fn header<F: Fmt>(ffn: bool, layer: u8) -> [u8; HEADER] {
    make_header(if ffn { b"TDF1" } else { b"TDA1" }, F::IN_BITS, layer)
}

pub fn make_header(magic: &[u8; 4], bits: u8, layer: u8) -> [u8; HEADER] {
    [magic[0], magic[1], magic[2], magic[3], bits, layer, 0, 0]
}

/// True when `p` has the given length, magic and input bits, and zero padding bytes.
pub fn has_header(p: &[u8], len: usize, magic: &[u8; 4], bits: u8) -> bool {
    p.len() == len && &p[..4] == magic && p[4] == bits && p[6] == 0 && p[7] == 0
}

fn check_blob<F: Fmt>(p: &[u8], ffn: bool) -> Result<u8, StepError> {
    let (len, magic) = if ffn { (FFN_BYTES, b"TDF1") } else { (ATTN_BYTES, b"TDA1") };
    if p.len() != len || &p[..4] != magic || p[4] != F::IN_BITS || p[5] as u16 >= LAYERS || p[6] != 0 || p[7] != 0 {
        return Err(StepError::Blob);
    }
    Ok(p[5])
}

fn check_order(st: &State, ffn: bool, layer: u8) -> Result<(), StepError> {
    if st.step >= STEPS {
        Err(StepError::Done)
    } else if st.step % 2 != ffn as u16 || st.step / 2 != layer as u16 {
        Err(StepError::Order)
    } else {
        Ok(())
    }
}

/// A whole half layer needs a state between half layers.
fn check_whole(st: &State, ffn: bool, layer: u8) -> Result<(), StepError> {
    check_order(st, ffn, layer)?;
    if st.piece != 0 || st.kv.is_some() {
        return Err(StepError::Order);
    }
    Ok(())
}

struct Cur<'a>(&'a [u8]);
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn mat(&mut self, rows: usize, cols: usize, sh: u8) -> Mat<'a> {
        Mat::parse(self.take(Mat::byte_len(rows, cols)), rows, cols, sh as u32)
    }
}

/// LayerNorm parameters: w i32 [256] | bias i64 [256]; |n| <= 2^24 and |w| < 2^31, so |bias| < 2^61 is safe.
pub(crate) fn norm_ok(p: &[u8]) -> bool {
    (0..D).all(|i| rd_i64(&p[4 * D..], i).unsigned_abs() < 1 << 61)
}

pub(crate) fn shifts_ok(sh: &[u8], used: usize) -> bool {
    sh[..used].iter().all(|&s| s < 63) && sh[used..].iter().all(|&s| s == 0)
}

/// Full check of an attention blob, run once when it is accepted.
pub fn validate_attn<F: Fmt>(p: &[u8]) -> Result<(), StepError> {
    check_blob::<F>(p, false)?;
    let mut c = Cur(&p[HEADER..]);
    let sh = c.take(8);
    if !shifts_ok(sh, 6) {
        return Err(StepError::Bounds);
    }
    let inm = InMap(c.take(96));
    let (q, k, v) = (c.mat(D, D, sh[0]), c.mat(D, D, sh[1]), c.mat(D, D, sh[2]));
    let sc = ScoreScale { mult: c.take(16), shift: sh[3] as u32 };
    let om = InMap(c.take(96));
    let o = c.mat(D, D, sh[4]);
    let ok = inm.validate() && q.validate::<F>() && k.validate::<F>() && v.validate::<F>() && sc.validate()
        && om.validate() && o.validate::<F>() && norm_ok(c.take(NORM));
    if ok { Ok(()) } else { Err(StepError::Bounds) }
}

/// Full check of a feed-forward blob, run once when it is accepted.
pub fn validate_ffn<F: Fmt>(p: &[u8]) -> Result<(), StepError> {
    check_blob::<F>(p, true)?;
    let mut c = Cur(&p[HEADER..]);
    let sh = c.take(8);
    if !shifts_ok(sh, 3) {
        return Err(StepError::Bounds);
    }
    let inm = InMap(c.take(96));
    let fc = c.mat(H, D, sh[0]);
    let gm = InMap(c.take(288));
    let fc2 = c.mat(D, H, sh[1]);
    let ok = inm.validate() && fc.validate::<F>() && gm.validate() && fc2.validate::<F>() && norm_ok(c.take(NORM));
    if ok { Ok(()) } else { Err(StepError::Bounds) }
}

/// The parts of an attention blob.
struct Attn<'a> {
    sh: &'a [u8],
    inm: InMap<'a>,
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    sc: ScoreScale<'a>,
    om: InMap<'a>,
    o: Mat<'a>,
    norm: &'a [u8],
}

fn attn_parts(p: &[u8]) -> Attn<'_> {
    let mut c = Cur(&p[HEADER..]);
    let sh = c.take(8);
    let inm = InMap(c.take(96));
    let (q, k, v) = (c.mat(D, D, sh[0]), c.mat(D, D, sh[1]), c.mat(D, D, sh[2]));
    let sc = ScoreScale { mult: c.take(16), shift: sh[3] as u32 };
    let om = InMap(c.take(96));
    let o = c.mat(D, D, sh[4]);
    let norm = c.take(NORM);
    Attn { sh, inm, q, k, v, sc, om, o, norm }
}

/// Attention half, whole. The blob must have passed [`validate_attn`].
pub fn attn_step<F: Fmt>(p: &[u8], st: &mut State) -> Result<(), StepError> {
    let layer = check_blob::<F>(p, false)?;
    check_whole(st, false, layer)?;
    let l = F::L;
    let a = attn_parts(p);
    let g = st.t.div_ceil(l);
    let n = g * l * D;
    let (mut q, mut k, mut v) = (vec![0i16; n], vec![0i16; n], vec![0i16; n]);
    let mut lut = Lut::new(D);
    let mut x4 = [0u64; D];
    for i in 0..g {
        let r = i * l * D..(i + 1) * l * D;
        quant_pack::<F>(&st.x[r.clone()], D, &a.inm, |v| v as i32, &mut x4);
        lut.build(&x4);
        F::apply::<12>(&lut, &a.q, &mut q[r.clone()]);
        F::apply::<12>(&lut, &a.k, &mut k[r.clone()]);
        F::apply::<8>(&lut, &a.v, &mut v[r]);
    }
    let mut y = vec![0u64; g * D];
    attention::<F>(&q, &k, &v, st.t, st.s, &a.sc, &a.om, &mut y);
    let o = &mut q[..l * D];
    for i in 0..g {
        lut.build(&y[i * D..(i + 1) * D]);
        F::apply::<16>(&lut, &a.o, o);
        norm_rows(l, st, i, o, a.norm, a.sh[5] as u32);
    }
    st.step += 1;
    Ok(())
}

/// Feed-forward half, whole. The blob must have passed [`validate_ffn`]. The fc output keeps 16 bits (1/256
/// units, |x| < 128) so that GELU sees its whole input range.
pub fn ffn_step<F: Fmt>(p: &[u8], st: &mut State) -> Result<(), StepError> {
    let layer = check_blob::<F>(p, true)?;
    check_whole(st, true, layer)?;
    ffn_rows::<F>(p, st, 0..st.t);
    st.step += 1;
    Ok(())
}

/// Feed-forward on the tokens `rows` (rows.start a multiple of L).
fn ffn_rows<F: Fmt>(p: &[u8], st: &mut State, rows: core::ops::Range<usize>) {
    let l = F::L;
    let mut c = Cur(&p[HEADER..]);
    let sh = c.take(8);
    let inm = InMap(c.take(96));
    let fc = c.mat(H, D, sh[0]);
    let gm = InMap(c.take(288));
    let fc2 = c.mat(D, H, sh[1]);
    let norm = c.take(NORM);
    let mut lut = Lut::new(H);
    let mut x4 = [0u64; D];
    let mut h = vec![0i16; l * H];
    let mut h4 = vec![0u64; H];
    let mut o = vec![0i16; l * D];
    for i in rows.start / l..rows.end.div_ceil(l) {
        quant_pack::<F>(&st.x[i * l * D..(i + 1) * l * D], D, &inm, |v| v as i32, &mut x4);
        lut.build(&x4);
        F::apply::<16>(&lut, &fc, &mut h);
        quant_pack::<F>(&h, H, &gm, gelu, &mut h4);
        lut.build(&h4);
        F::apply::<16>(&lut, &fc2, &mut o);
        norm_rows(l, st, i, &o, norm, sh[2] as u32);
    }
}

/// The next piece of the current half layer under [`PLAN`]: the whole half when the plan does not split
/// it. This is what one transaction of the contract runs.
pub fn piece_step<F: Fmt>(p: &[u8], st: &mut State) -> Result<(), StepError> {
    piece_step_with::<F>(&PLAN, p, st)
}

/// [`piece_step`] under any plan (tests split short requests this way).
pub fn piece_step_with<F: Fmt>(plan: &Plan, p: &[u8], st: &mut State) -> Result<(), StepError> {
    assert!(plan.valid());
    if st.step >= STEPS {
        return Err(StepError::Done);
    }
    let ffn = !st.step.is_multiple_of(2);
    let layer = check_blob::<F>(p, ffn)?;
    check_order(st, ffn, layer)?;
    let t = st.t;
    if st.piece >= plan.pieces(t, ffn) {
        return Err(StepError::Order);
    }
    if ffn {
        if st.kv.is_some() {
            return Err(StepError::Order);
        }
        let (len, n) = plan.ffn(t);
        if n == 1 {
            return ffn_step::<F>(p, st);
        }
        let j = st.piece as usize;
        ffn_rows::<F>(p, st, j * len..((j + 1) * len).min(t));
        next_piece(st, n);
        return Ok(());
    }
    let Some(((kv_len, kv_n), (q_len, q_n))) = plan.attn(t) else {
        return attn_step::<F>(p, st);
    };
    let l = F::L;
    let a = attn_parts(p);
    let mut lut = Lut::new(D);
    let mut x4 = [0u64; D];
    if st.piece < kv_n {
        // keys and values of one run of tokens, from the activations before the half
        if st.piece == 0 {
            if st.kv.is_some() {
                return Err(StepError::Order);
            }
            st.kv = Some(Kv::zeros(t));
        }
        let j = st.piece as usize;
        let (r0, r1) = (j * kv_len, ((j + 1) * kv_len).min(t));
        let kv = st.kv.as_mut().ok_or(StepError::Order)?;
        for i in r0 / l..r1.div_ceil(l) {
            let r = i * l * D..(i + 1) * l * D;
            quant_pack::<F>(&st.x[r.clone()], D, &a.inm, |v| v as i32, &mut x4);
            lut.build(&x4);
            F::apply::<12>(&lut, &a.k, &mut kv.k[r.clone()]);
            F::apply::<8>(&lut, &a.v, &mut kv.v[r]);
        }
        next_piece(st, kv_n + q_n);
        return Ok(());
    }
    // one run of queries against every key and value; updates only its own rows
    let j = (st.piece - kv_n) as usize;
    let (r0, r1) = (j * q_len, ((j + 1) * q_len).min(t));
    let g = r1.div_ceil(l) - r0 / l;
    let mut q = vec![0i16; g * l * D];
    for i in 0..g {
        let r = (r0 / l + i) * l * D..(r0 / l + i + 1) * l * D;
        quant_pack::<F>(&st.x[r], D, &a.inm, |v| v as i32, &mut x4);
        lut.build(&x4);
        F::apply::<12>(&lut, &a.q, &mut q[i * l * D..(i + 1) * l * D]);
    }
    let mut y = vec![0u64; g * D];
    {
        let kv = st.kv.as_ref().ok_or(StepError::Order)?;
        attention_rows::<F>(&q, r0..r1, &kv.k, &kv.v, t, st.s, &a.sc, &a.om, &mut y);
    }
    let o = &mut q[..l * D];
    for i in 0..g {
        lut.build(&y[i * D..(i + 1) * D]);
        F::apply::<16>(&lut, &a.o, o);
        norm_rows(l, st, r0 / l + i, o, a.norm, a.sh[5] as u32);
    }
    next_piece(st, kv_n + q_n);
    Ok(())
}

/// Advances to the next piece; after the last one, to the next half layer (dropping keys and values).
fn next_piece(st: &mut State, n: u16) {
    st.piece += 1;
    if st.piece == n {
        st.piece = 0;
        st.kv = None;
        st.step += 1;
    }
}

fn norm_rows(l: usize, st: &mut State, g: usize, o: &[i16], norm: &[u8], shift: u32) {
    for j in (g * l..g * l + l).take_while(|&j| j < st.t) {
        add_norm(&mut st.x[j * D..(j + 1) * D], &o[(j - g * l) * D..(j - g * l + 1) * D], norm, shift);
    }
}
