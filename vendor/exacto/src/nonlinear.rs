//! Table lookups, integer LayerNorm and fixed-point rescaling.
use crate::*;

pub(crate) static GELU: &[u8; 8192] = include_bytes!("../tables/gelu.bin");
pub(crate) static EXP: &[u8; 8192] = include_bytes!("../tables/exp.bin");

/// GELU of y/256 for any i16 y (|y/256| < 128), in units of 1/2048. The table covers [-8, 8); outside it
/// GELU(x) is x (x >= 8) or 0 (x < -8) to within 1e-14.
#[inline(always)]
pub fn gelu(y: i16) -> i32 {
    let y = y as i32;
    if y >= 2048 {
        y << 3
    } else if y < -2048 {
        0
    } else {
        rd_i16(GELU, (y + 2048) as usize) as i32
    }
}

/// round(16383 * exp(-d/256)) for d >= 0, clamped to the table end (where it is 0).
#[inline(always)]
pub fn exp_neg(d: u32) -> u32 {
    let d = if d > 4095 { 4095 } else { d };
    rd_i16(EXP, d as usize) as u16 as u32
}

/// floor(sqrt(v))
pub fn isqrt(v: u64) -> u64 {
    if v < 2 {
        return v;
    }
    let mut x = 1u64 << ((64 - v.leading_zeros()).div_ceil(2)); // >= sqrt(v)
    loop {
        let y = (x + v / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

pub const IN_SHIFT: u32 = 24;

/// Per-block affine map i16 -> unsigned input: clamp((x * mult[b] + bias[b]) >> 24, 0, QMAX).
/// Bytes per block: mult i32 | bias i64 (bias holds the zero point and the rounding half).
pub struct InMap<'a>(pub &'a [u8]);
impl InMap<'_> {
    pub const BYTES: usize = 12;
    /// |bias| < 2^62: inputs are below 2^24 in magnitude (i16 values, GELU outputs < 2^18, attention
    /// outputs < 2^23), so x * mult + bias cannot wrap.
    pub fn validate(&self) -> bool {
        self.0.len().is_multiple_of(12) && (0..self.0.len() / 12).all(|b| self.get(b).1.unsigned_abs() < 1 << 62)
    }
    #[inline(always)]
    pub fn get(&self, b: usize) -> (i64, i64) {
        let s = &self.0[b * 12..b * 12 + 12];
        (rd_i32(s, 0) as i64, rd_i64(&s[4..], 0))
    }
}

#[inline(always)]
pub fn to_q<F: Fmt>(v: i64, mult: i64, bias: i64) -> u64 {
    let q = v.wrapping_mul(mult).wrapping_add(bias) >> IN_SHIFT;
    let q = if q > F::QMAX { F::QMAX } else { q };
    (if q < 0 { 0 } else { q }) as u64
}

/// Quantize one group of F::L tokens ([L][cols]) straight into packed form.
pub fn quant_pack<F: Fmt>(x: &[i16], cols: usize, map: &InMap, f: impl Fn(i16) -> i32 + Copy, out: &mut [u64]) {
    assert!(x.len() >= F::L * cols && out.len() == cols);
    for b in 0..cols / BLOCK {
        let (mult, bias) = map.get(b);
        for c in 0..8 {
            unsafe {
                let p = x.as_ptr().add(b * BLOCK + c * 4);
                let q = out.as_mut_ptr().add(b * BLOCK + c * 4);
                macro_rules! one { ($($i:literal)*) => { $(
                    let v = |k: usize| to_q::<F>(f(*p.add(k * cols + $i)) as i64, mult, bias);
                    let w = v(0) | (v(1) << F::LANE) | (v(2) << (2 * F::LANE));
                    *q.add($i) = if F::L == 4 { w | (v(3) << 48) } else { w };
                )* } }
                one!(0 1 2 3);
            }
        }
    }
}

/// LayerNorm over one row of `a + b`, in place into `a`.
/// p: w i32 [d] | bias i64 [d]; y = sat16((n * w + bias) >> shift), n = normalized value in Q20.
pub fn add_norm(a: &mut [i16], b: &[i16], p: &[u8], shift: u32) {
    let d = a.len();
    assert!(d == 256 && b.len() == 256 && p.len() == 256 * 12);
    let (w, bias) = p.split_at(1024);
    let mut s = [0i32; 256];
    let mut sum = 0i32;
    let mut i = 0;
    while i < 256 {
        macro_rules! one { ($($k:literal)*) => { $(
            let v = a[i + $k] as i32 + b[i + $k] as i32;
            s[i + $k] = v;
            sum = sum.wrapping_add(v);
        )* } }
        one!(0 1 2 3 4 5 6 7);
        i += 8;
    }
    // c = 256 x - sum, |c| < 2^25; sum c^2 < 2^58
    let mut sq = 0u64;
    let mut i = 0;
    while i < 256 {
        macro_rules! one { ($($k:literal)*) => { $(
            let c = (s[i + $k] << 8).wrapping_sub(sum);
            s[i + $k] = c;
            sq = sq.wrapping_add((c as i64).wrapping_mul(c as i64) as u64);
        )* } }
        one!(0 1 2 3 4 5 6 7);
        i += 8;
    }
    // std(x) * 256 = sqrt(sq / 256) = root / 16, so n = 16 c / root; inv = 2^44 / root
    let root = isqrt(sq).max(1);
    let inv = ((1u64 << 44) / root) as i64;
    let mut i = 0;
    while i < 256 {
        macro_rules! one { ($($k:literal)*) => { $(
            let n = (s[i + $k] as i64).wrapping_mul(inv) >> 20;
            a[i + $k] = sat::<16>(n.wrapping_mul(rd_i32(w, i + $k) as i64).wrapping_add(rd_i64(bias, i + $k)) >> shift);
        )* } }
        one!(0 1 2 3 4 5 6 7);
        i += 8;
    }
}
