//! Plain scalar kernel, unrolled by one block of 32 weights, unchecked indexing.
use crate::*;

macro_rules! r16 { ($f:ident) => { $f!(0); $f!(1); $f!(2); $f!(3); $f!(4); $f!(5); $f!(6); $f!(7);
    $f!(8); $f!(9); $f!(10); $f!(11); $f!(12); $f!(13); $f!(14); $f!(15); } }

pub fn matvec_scalar<const BITS: u32>(mat: &Mat, zp: &[i32], x: &[u16], t: usize, out: &mut [i16]) {
    let cols = mat.cols();
    assert!(x.len() >= t * cols && out.len() >= t * mat.rows && zp.len() >= mat.nb);
    for k in 0..t {
        for r in 0..mat.rows {
            let mut acc = 0i32;
            for b in 0..mat.nb {
                // SAFETY: lengths asserted above and in Mat::parse.
                unsafe {
                    let p = mat.nib.as_ptr().add((r * mat.nb + b) * 16);
                    let q = x.as_ptr().add(k * cols + b * BLOCK);
                    let mut s = 0i32;
                    let mut sx = 0i32;
                    macro_rules! one { ($i:literal) => {
                        let n = *p.add($i) as i32;
                        let (a, c) = (*q.add($i) as i32, *q.add($i + 16) as i32);
                        s = s.wrapping_add((n & 15).wrapping_mul(a)).wrapping_add((n >> 4).wrapping_mul(c));
                        sx = sx.wrapping_add(a).wrapping_add(c);
                    } }
                    r16!(one);
                    // sum (n-8)(q-zp) = sum n q - 8 sum q - zp sum w ; the last term is folded via stat
                    let m = rd_i16(mat.m, r * mat.nb + b) as i32;
                    acc = acc.wrapping_add(m.wrapping_mul(s.wrapping_sub(sx << 3).wrapping_add(65536)));
                }
            }
            let acc = acc.wrapping_sub(rd_i64(mat.stat, r) as i32);
            out[k * mat.rows + r] = requant::<BITS>(acc, rd_i32(mat.mult, r), rd_i64(mat.bias, r), mat.shift);
        }
    }
}
