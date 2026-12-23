//! Multi-head attention on integer q, k (up to 12 bits) and v (8 bits), one question per request:
//! the first `s` tokens (message) see only the message, the rest see everything.
use crate::nonlinear::{self, exp_neg, to_q, InMap};
use crate::*;
use alloc::vec;

pub const HEADS: usize = 4;
pub const DH: usize = 64;
const D: usize = 256;

/// Score rescale: s = (dot * mult[h]) >> shift, in units of 1/256 nat.
pub struct ScoreScale<'a> {
    pub mult: &'a [u8], // i32 [HEADS]
    pub shift: u32,
}
impl ScoreScale<'_> {
    /// |dot| <= 2^28, so 0 < mult <= 2^(shift-1) keeps |score| <= 2^27: inside i32 and far above the
    /// -2^28 used for padding keys.
    pub fn validate(&self) -> bool {
        self.mult.len() == 4 * HEADS
            && (1..63).contains(&self.shift)
            && (0..HEADS).all(|h| (1..=1i64 << (self.shift - 1)).contains(&(rd_i32(self.mult, h) as i64)))
    }
}

/// q, k, v: [t][256]. out: packed inputs of the `o` matrix, [ceil(t/L)][256] u64.
/// Output rescale per head/block: value = acc * (2^32 / sum) >> 16, i.e. v units in Q16, then `map`.
#[allow(clippy::too_many_arguments)]
pub fn attention<F: Fmt>(q: &[i16], k: &[i16], v: &[i16], t: usize, s: usize, sc: &ScoreScale, map: &InMap, out: &mut [u64]) {
    attention_rows::<F>(q, 0..t, k, v, t, s, sc, map, out)
}

/// [`attention`] for the queries `rows` only (rows.start a multiple of L): q holds their rows ([rows][256]),
/// out their packed groups ([ceil(len/L)][256]). Each query is computed exactly as in [`attention`].
#[allow(clippy::too_many_arguments)]
pub fn attention_rows<F: Fmt>(q: &[i16], rows: core::ops::Range<usize>, k: &[i16], v: &[i16], t: usize, s: usize, sc: &ScoreScale, map: &InMap, out: &mut [u64]) {
    let tp = t.div_ceil(16) * 16;
    let (r0, r1) = (rows.start, rows.end);
    assert!(r0.is_multiple_of(F::L) && r0 <= r1 && r1 <= t);
    assert!(q.len() >= (r1 - r0) * D && k.len() >= t * D && v.len() >= t * D && s <= t && out.len() >= (r1 - r0).div_ceil(F::L) * D);
    out.fill(0);
    // two keys per word; two value dims per word, contiguous over tokens
    let mut k2 = vec![0u64; tp / 2 * D];
    let mut v2 = vec![0u64; D / 2 * tp];
    let pair = |a: i16, b: i16| (a as i64 as u64).wrapping_add((b as i64 as u64) << 32);
    for j in 0..t.div_ceil(2) {
        let odd = 2 * j + 1 < t;
        let (a, b) = (&k[2 * j * D..][..D], if odd { &k[(2 * j + 1) * D..][..D] } else { &k[2 * j * D..][..D] });
        let dst = &mut k2[j * D..][..D];
        for c in 0..D / 8 {
            macro_rules! one { ($($i:literal)*) => { $( dst[c * 8 + $i] = pair(a[c * 8 + $i], b[c * 8 + $i]); )* } }
            one!(0 1 2 3 4 5 6 7);
        }
    }
    for j in 0..t {
        let src = &v[j * D..][..D];
        for c in 0..D / 16 {
            macro_rules! one { ($($i:literal)*) => { $(
                v2[(c * 8 + $i) * tp + j] = pair(src[c * 16 + 2 * $i], src[c * 16 + 2 * $i + 1]);
            )* } }
            one!(0 1 2 3 4 5 6 7);
        }
    }
    let mut score = vec![0i32; tp];
    let mut e = vec![0u64; tp];
    for h in 0..HEADS {
        let mult = rd_i32(sc.mult, h) as i64;
        for i in r0..r1 {
            let n = if i < s { s } else { t };
            let np = n.div_ceil(16) * 16;
            // dot products, two keys at a time: |dot| <= 64 * 2^11 * 2^11 = 2^28
            for j in 0..n.div_ceil(2) {
                unsafe {
                    let a = q.as_ptr().add((i - r0) * D + h * DH);
                    let b = k2.as_ptr().add(j * D + h * DH);
                    macro_rules! dot { ($($i:literal)*) => {
                        0u64 $( .wrapping_add((*a.add($i) as i64 as u64).wrapping_mul(*b.add($i))) )*
                    } }
                    let d = dot!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
                        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
                    let (d0, d1) = (d as i32 as i64, (d.wrapping_add(0x8000_0000) >> 32) as i32 as i64);
                    *score.get_unchecked_mut(2 * j) = (d0.wrapping_mul(mult) >> sc.shift) as i32;
                    *score.get_unchecked_mut(2 * j + 1) = (d1.wrapping_mul(mult) >> sc.shift) as i32;
                }
            }
            for x in &mut score[n..np] {
                *x = -(1 << 28);
            }
            let mut mx = i32::MIN;
            for c in score[..np].chunks_exact(8) {
                macro_rules! one { ($($i:literal)*) => { $( let v = c[$i]; mx = if v > mx { v } else { mx }; )* } }
                one!(0 1 2 3 4 5 6 7);
            }
            let mut sum = 0u32;
            for (c, o) in score[..np].chunks_exact(8).zip(e[..np].chunks_exact_mut(8)) {
                macro_rules! one { ($($i:literal)*) => { $(
                    let w = exp_neg(mx.wrapping_sub(c[$i]) as u32);
                    o[$i] = w as u64;
                    sum = sum.wrapping_add(w);
                )* } }
                one!(0 1 2 3 4 5 6 7);
            }
            let inv = ((1u64 << 32) + (sum as u64 >> 1)) / sum as u64; // sum >= 16383; rounded
            // weighted values, two dims at a time: |acc| <= 320 * 16383 * 128 < 2^30
            let (g, sh) = ((i - r0) / F::L * D, F::LANE * (i % F::L) as u32);
            for c in 0..DH / 2 {
                let dim = h * DH / 2 + c;
                let mut acc = 0u64;
                for j in 0..np / 16 {
                    unsafe {
                        let a = e.as_ptr().add(j * 16);
                        let b = v2.as_ptr().add(dim * tp + j * 16);
                        macro_rules! dot { ($($i:literal)*) => { $( acc = acc.wrapping_add((*a.add($i)).wrapping_mul(*b.add($i))); )* } }
                        dot!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                    }
                }
                let (m, bias) = map.get(dim * 2 / BLOCK);
                let y0 = (acc as i32 as i64).wrapping_mul(inv as i64).wrapping_add(1 << 15) >> 16;
                let y1 = ((acc.wrapping_add(0x8000_0000) >> 32) as i32 as i64).wrapping_mul(inv as i64).wrapping_add(1 << 15) >> 16;
                out[g + dim * 2] |= to_q::<F>(y0, m, bias) << sh;
                out[g + dim * 2 + 1] |= to_q::<F>(y1, m, bias) << sh;
            }
        }
    }
}

/// Naive version of [`attention`] for tests, in i128 so that it shares no wrapping with it; out: [t][256].
#[allow(clippy::too_many_arguments)]
pub fn attention_ref<F: Fmt>(q: &[i16], k: &[i16], v: &[i16], t: usize, s: usize, sc: &ScoreScale, map: &InMap, out: &mut [u16]) {
    for h in 0..HEADS {
        for i in 0..t {
            let n = if i < s { s } else { t };
            let score: alloc::vec::Vec<i128> = (0..n)
                .map(|j| {
                    let dot: i128 = (0..DH).map(|c| q[i * D + h * DH + c] as i128 * k[j * D + h * DH + c] as i128).sum();
                    (dot * rd_i32(sc.mult, h) as i128) >> sc.shift
                })
                .collect();
            let mx = *score.iter().max().unwrap();
            let e: alloc::vec::Vec<i128> = score.iter().map(|&x| exp_neg((mx - x).min(4095) as u32) as i128).collect();
            let sum: i128 = e.iter().sum();
            let inv = ((1i128 << 32) + sum / 2) / sum;
            for c in h * DH..(h + 1) * DH {
                let acc: i128 = (0..n).map(|j| e[j] * v[j * D + c] as i128).sum();
                let (m, b) = map.get(c / BLOCK);
                let y = (acc * inv + (1 << 15)) >> 16;
                let qv = ((y * m as i128 + b as i128) >> nonlinear::IN_SHIFT).clamp(0, F::QMAX as i128);
                out[i * D + c] = qv as u16;
            }
        }
    }
}
