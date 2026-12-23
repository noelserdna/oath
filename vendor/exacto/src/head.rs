//! Answer heads on the final state, in integers: `noul` (yes/no probability), `choice`/`score`
//! (softmax over options) and `span` (start and end token of a piece of the message). Probabilities are
//! in Q16 (65536 = 1).
//!
//! hq = LayerNorm(x) of the answer token (and of each option marker) in i16, then
//!   noul:   z = (sum_i nw_i hq_i + nb) / 2^24, in natural-log units divided by the temperature;
//!   choice: qa = sat16(A hq * am >> s), ov = sat16(O hq_opt * om >> s), z_k = qa . ov * zm >> zs,
//! z in units of 1/256, then exp from the same table as attention.
//!   span:   start logit of message token t = hq_t . (sk^T (sq hq_ans)) and null logit snull . hq_ans; the end
//!           logit of t in the window [best, best + span_max) = hq_t . (ek^T (eq hq_ans + es hq_best)).
//!           Factoring the key projection out of the per-token loop is exact in i128 (one 128x256 product
//!           instead of one per token).
use crate::nonlinear::{add_norm, exp_neg};
use crate::state::State;
use crate::step::{has_header, make_header, norm_ok, shifts_ok, StepError, HEADER, STEPS};
use crate::*;
use alloc::vec::Vec;

const D: usize = 256;
const R: usize = 128;
pub const MAX_OPTS: usize = 32;
const SEL: usize = 2 * R * D + 8 * R + 8;
/// Span section: params u8 [start shift, end shift, span_max, 0 ..] | snull w i32 [256] | snull bias i64 |
/// sq | sk | eq | es | ek i8 [128][256] | cm i32 [128] | em1 i32 [128] | em2 i32 [128] | start zm i64 | end zm i64
pub const SPAN: usize = 8 + 4 * D + 8 + 5 * R * D + 12 * R + 16;
const SPAN_AT: usize = HEADER + 8 + D * 12 + 4 * D + 8 + 2 * SEL;
/// Head blob: header "TDH2" | 16 | 0 | 0 0 | shifts u8 [norm, a0, o0, z0, a1, o1, z1, 0] | norm (w i32[256],
/// bias i64[256]) | noul w i32 [256] | noul bias i64 | for choice then score: A i8 [128][256] | A mult i32 [128] |
/// O i8 [128][256] | O mult i32 [128] | z mult i64 | span section
pub const HEAD_BYTES: usize = SPAN_AT + SPAN;

pub fn head_header() -> [u8; HEADER] {
    make_header(b"TDH2", 16, 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Noul,
    Choice,
    Score,
    Span,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Answer {
    /// noul: [P(no), P(yes)]; choice and score: one per option. Q16.
    pub probs: Vec<u32>,
    /// noul: 1 when P(yes) >= 1/2; span: 1 when P(present) >= 1/2; otherwise the first option with the
    /// largest logit.
    pub pick: usize,
    /// span only: [start, end] message token (0 = the first token after the state marker), and its
    /// probs are [P(present), P(this span)]; [0, 0] with both probabilities 0 when the message is empty
    /// (as the official engine).
    pub span: Option<[u16; 2]>,
}

struct SpanP<'a> {
    ss: u32,
    se: u32,
    smax: usize,
    snw: &'a [u8],
    snb: i64,
    sq: &'a [u8],
    sk: &'a [u8],
    eq: &'a [u8],
    es: &'a [u8],
    ek: &'a [u8],
    cm: &'a [u8],
    em1: &'a [u8],
    em2: &'a [u8],
    zms: i64,
    zme: i64,
}

fn span_parts(p: &[u8]) -> SpanP<'_> {
    let b = &p[SPAN_AT..];
    let m = |k: usize| &b[8 + 4 * D + 8 + k * R * D..][..R * D];
    let v = &b[8 + 4 * D + 8 + 5 * R * D..];
    SpanP {
        ss: b[0] as u32,
        se: b[1] as u32,
        smax: b[2] as usize,
        snw: &b[8..8 + 4 * D],
        snb: rd_i64(&b[8 + 4 * D..], 0),
        sq: m(0),
        sk: m(1),
        eq: m(2),
        es: m(3),
        ek: m(4),
        cm: &v[..4 * R],
        em1: &v[4 * R..8 * R],
        em2: &v[8 * R..12 * R],
        zms: rd_i64(&v[12 * R..], 0),
        zme: rd_i64(&v[12 * R..], 1),
    }
}

/// Full check of a head blob, run once when it is accepted.
pub fn validate_head(p: &[u8]) -> Result<(), StepError> {
    if !has_header(p, HEAD_BYTES, b"TDH2", 16) {
        return Err(StepError::Blob);
    }
    let sh = &p[HEADER..HEADER + 8];
    // span: |w| <= 2^30 * 2^31 * 2, |u| <= 2^76, |hq . u| <= 2^99, times |zm| < 2^24 stays inside i128
    let sp = span_parts(p);
    let span_ok = (1..127).contains(&sp.ss) && (1..127).contains(&sp.se) && (1..=64).contains(&sp.smax)
        && p[SPAN_AT + 3..SPAN_AT + 8].iter().all(|&x| x == 0)
        && [sp.zms, sp.zme].iter().all(|z| (1..1 << 24).contains(z)) && sp.snb.unsigned_abs() < 1 << 60;
    // |A hq| <= 256 * 128 * 2^15 = 2^30, so |mult| <= 2^31 needs a shift below 62; z: |qa . ov| <= 2^37
    let zm_ok = (0..2).all(|s| rd_i64(&p[HEADER + 8 + D * 16 + 8 + s * SEL + 2 * R * D + 8 * R..], 0).unsigned_abs() < 1 << 24);
    let nb_ok = rd_i64(&p[HEADER + 8 + D * 16..], 0).unsigned_abs() < 1 << 60;
    if shifts_ok(sh, 7) && (1..7).all(|i| sh[i] >= 1) && norm_ok(&p[HEADER + 8..HEADER + 8 + D * 12]) && zm_ok && nb_ok && span_ok {
        Ok(())
    } else {
        Err(StepError::Bounds)
    }
}

fn hq(st: &State, j: usize, norm: &[u8], shift: u32) -> [i16; D] {
    let mut a = [0i16; D];
    a.copy_from_slice(&st.x[j * D..(j + 1) * D]);
    add_norm(&mut a, &[0i16; D], norm, shift);
    a
}

fn proj16(m: &[u8], mult: &[u8], shift: u32, h: &[i16; D]) -> [i64; R] {
    let mut out = [0i64; R];
    for (r, o) in out.iter_mut().enumerate() {
        let acc: i64 = (0..D).map(|i| m[r * D + i] as i8 as i64 * h[i] as i64).sum();
        let v = acc.wrapping_mul(rd_i32(mult, r) as i64).wrapping_add(1 << (shift - 1)) >> shift;
        *o = v.clamp(-32768, 32767);
    }
    out
}

fn row_dot(m: &[u8], r: usize, h: &[i16; D]) -> i64 {
    m[r * D..(r + 1) * D].iter().zip(h).map(|(&w, &x)| w as i8 as i64 * x as i64).sum()
}

/// u_i = sum_r m[r][i] w_r: the transposed product, exact in i128.
fn back(m: &[u8], w: &[i128; R]) -> [i128; D] {
    let mut u = [0i128; D];
    for (r, &wr) in w.iter().enumerate() {
        for (ui, &x) in u.iter_mut().zip(&m[r * D..(r + 1) * D]) {
            *ui += x as i8 as i128 * wr;
        }
    }
    u
}

fn dot128(h: &[i16; D], u: &[i128; D]) -> i128 {
    h.iter().zip(u).map(|(&x, &y)| x as i128 * y).sum()
}

/// Logit in units of 1/256 (already divided by the temperature): (v * zm) >> shift, rounded.
fn logit(v: i128, zm: i64, shift: u32) -> i64 {
    ((v * zm as i128 + (1i128 << (shift - 1))) >> shift).clamp(-(1 << 40), 1 << 40) as i64
}

/// First index of the largest value.
fn argmax(z: &[i64]) -> usize {
    let mx = *z.iter().max().unwrap();
    z.iter().position(|&v| v == mx).unwrap()
}

/// Softmax weights of z from the exp table: (weights, sum).
fn soft(z: &[i64]) -> (alloc::vec::Vec<u64>, u64) {
    let mx = *z.iter().max().unwrap();
    let e: alloc::vec::Vec<u64> = z.iter().map(|&v| exp_neg((mx - v).min(4095) as u32) as u64).collect();
    let sum = e.iter().sum();
    (e, sum)
}

fn q16(num: u64, den: u64) -> u32 {
    ((num * 65536 + den / 2) / den) as u32
}

fn span(p: &[u8], st: &State, norm: &[u8], nsh: u32, h: &[i16; D]) -> Answer {
    let sp = span_parts(p);
    let n = st.s - 1;
    if n == 0 {
        return Answer { probs: alloc::vec![0, 0], pick: 0, span: Some([0, 0]) };
    }
    let z0 = ((0..D).map(|i| rd_i32(sp.snw, i) as i64 * h[i] as i64).sum::<i64>() + sp.snb + (1 << 15)) >> 16;
    let mut w = [0i128; R];
    for (r, x) in w.iter_mut().enumerate() {
        *x = row_dot(sp.sq, r, h) as i128 * rd_i32(sp.cm, r) as i128;
    }
    let u = back(sp.sk, &w);
    let hs: Vec<[i16; D]> = (1..=n).map(|j| hq(st, j, norm, nsh)).collect();
    let mut z = alloc::vec![z0];
    z.extend(hs.iter().map(|x| logit(dot128(x, &u), sp.zms, sp.ss)));
    let best = argmax(&z[1..]);
    let (e, sum) = soft(&z);
    let p_present = 65536 - q16(e[0], sum);
    let hb = &hs[best];
    for (r, x) in w.iter_mut().enumerate() {
        *x = row_dot(sp.eq, r, h) as i128 * rd_i32(sp.em1, r) as i128 + row_dot(sp.es, r, hb) as i128 * rd_i32(sp.em2, r) as i128;
    }
    let u2 = back(sp.ek, &w);
    let ze: Vec<i64> = hs[best..n.min(best + sp.smax)].iter().map(|x| logit(dot128(x, &u2), sp.zme, sp.se)).collect();
    let k = argmax(&ze);
    let (ee, se) = soft(&ze);
    let p_span = ((q16(e[1 + best], sum) as u64 * q16(ee[k], se) as u64 + (1 << 15)) >> 16) as u32;
    Answer { probs: alloc::vec![p_present, p_span], pick: (p_present >= 32768) as usize, span: Some([best as u16, (best + k) as u16]) }
}

/// Probability in Q16 of a logit z (units of 1/256): 1 / (1 + e^-z).
pub fn sigmoid(z: i64) -> u32 {
    let e = exp_neg(z.unsigned_abs().min(4095) as u32) as u64; // round(16383 e^-|z|)
    let num = if z >= 0 { 16383 } else { e };
    ((num * 65536 + (16383 + e) / 2) / (16383 + e)) as u32
}

/// The answer for one question of a finished state. `ans`: index of its answer token; `opts`: indices of
/// its option markers (choice and score).
pub fn answer(p: &[u8], st: &State, kind: Kind, ans: usize, opts: &[usize]) -> Result<Answer, StepError> {
    if !has_header(p, HEAD_BYTES, b"TDH2", 16) {
        return Err(StepError::Blob);
    }
    if st.step != STEPS {
        return Err(StepError::NotDone);
    }
    let bad = |j: usize| j < st.s || j >= st.t;
    if bad(ans) || opts.iter().any(|&j| bad(j)) || matches!(kind, Kind::Noul | Kind::Span) != opts.is_empty() || opts.len() == 1 || opts.len() > MAX_OPTS {
        return Err(StepError::Input);
    }
    let sh = &p[HEADER..HEADER + 8];
    let norm = &p[HEADER + 8..HEADER + 8 + D * 12];
    let h = hq(st, ans, norm, sh[0] as u32);
    let rest = &p[HEADER + 8 + D * 12..];
    if kind == Kind::Noul {
        let z: i64 = (0..D).map(|i| rd_i32(rest, i) as i64 * h[i] as i64).sum::<i64>() + rd_i64(&rest[4 * D..], 0);
        let p = sigmoid((z + (1 << 15)) >> 16);
        return Ok(Answer { probs: alloc::vec![65536 - p, p], pick: (p >= 32768) as usize, span: None });
    }
    if kind == Kind::Span {
        return Ok(span(p, st, norm, sh[0] as u32, &h));
    }
    let s = (kind == Kind::Score) as usize;
    let b = &rest[4 * D + 8 + s * SEL..][..SEL];
    let (a, am, o, om) = (&b[..R * D], &b[R * D..R * D + 4 * R], &b[R * D + 4 * R..2 * R * D + 4 * R], &b[2 * R * D + 4 * R..2 * R * D + 8 * R]);
    let zm = rd_i64(b, (2 * R * D + 8 * R) / 8);
    let (sa, so, sz) = (sh[1 + 3 * s] as u32, sh[2 + 3 * s] as u32, sh[3 + 3 * s] as u32);
    let qa = proj16(a, am, sa, &h);
    let z: Vec<i64> = opts
        .iter()
        .map(|&j| {
            let ov = proj16(o, om, so, &hq(st, j, norm, sh[0] as u32));
            let dot: i64 = qa.iter().zip(&ov).map(|(x, y)| x * y).sum();
            dot.wrapping_mul(zm).wrapping_add(1 << (sz - 1)) >> sz
        })
        .collect();
    let mx = *z.iter().max().unwrap();
    let pick = z.iter().position(|&v| v == mx).unwrap();
    let e: Vec<u64> = z.iter().map(|&v| exp_neg((mx - v).min(4095) as u32) as u64).collect();
    let sum: u64 = e.iter().sum();
    Ok(Answer { probs: e.iter().map(|&v| ((v * 65536 + sum / 2) / sum) as u32).collect(), pick, span: None })
}
