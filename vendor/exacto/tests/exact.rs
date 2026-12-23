//! Every fast kernel must equal the naive reference bit for bit, on random and extreme inputs.
use tinydecide_int::{attn::*, nonlinear::*, reference::*, scalar::*, state::State, step::*, swar::*, *};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fill { Random, MaxPos, MaxNeg, NegScales }

fn blob<F: Fmt>(rng: &mut Rng, rows: usize, cols: usize, zp: &[i32], fill: Fill) -> Vec<u8> {
    let nb = cols / 32;
    let lim = if F::L == 3 { 32767 } else if nb > 8 { 1023 } else { 4095 };
    let mut b = Vec::new();
    for _ in 0..rows * nb * 16 {
        b.push(match fill { Fill::Random | Fill::NegScales => rng.next() as u8, _ => 0 }); // 0 = weights -8
    }
    for _ in 0..rows * nb {
        let m = match fill {
            Fill::Random => rng.range(-lim, lim),
            Fill::MaxPos => lim,
            Fill::MaxNeg | Fill::NegScales => -lim,
        };
        b.extend((m as i16).to_le_bytes());
    }
    for _ in 0..rows { b.extend((rng.range(1 << 18, if F::L == 3 { 1 << 22 } else { i32::MAX as i64 }) as i32).to_le_bytes()); }
    for _ in 0..rows { b.extend(rng.range(-(1 << 50), 1 << 50).to_le_bytes()); }
    let at = b.len();
    b.resize(at + rows * 8, 0);
    let st: Vec<i64> = { let m = Mat::parse(&b, rows, cols, 46); (0..rows).map(|r| stat::<F>(&m, zp, r)).collect() };
    for (r, s) in st.iter().enumerate() { b[at + r * 8..at + r * 8 + 8].copy_from_slice(&s.to_le_bytes()); }
    b
}

fn check<F: Fmt, const BITS: u32>(rows: usize, cols: usize, t: usize, fill: Fill, x_ext: Option<bool>, zp_ext: Option<bool>) {
    let mut rng = Rng(0x9E3779B97F4A7C15 ^ (rows * 31 + cols * 7 + t) as u64);
    let ext = |e: bool| if e { F::QMAX } else { 0 };
    let zp: Vec<i32> = (0..cols / 32).map(|_| zp_ext.map_or_else(|| rng.range(0, F::QMAX), ext) as i32).collect();
    let b = blob::<F>(&mut rng, rows, cols, &zp, fill);
    let mat = Mat::parse(&b, rows, cols, 46);
    assert!(mat.validate::<F>(), "test blob out of bounds");
    let x: Vec<u16> = (0..t * cols).map(|_| x_ext.map_or_else(|| rng.range(0, F::QMAX), ext) as u16).collect();
    let mut want = vec![0i16; t * rows];
    matvec_ref::<BITS>(&mat, &zp, &x, t, &mut want);
    let (l, g) = (F::L, t.div_ceil(F::L));
    let x4 = pack::<F>(&x, cols, t);
    let (mut a, mut c) = (vec![0i16; g * l * rows], vec![0i16; g * l * rows]);
    let mut lut = Lut::new(cols);
    for i in 0..g {
        lut.build(&x4[i * cols..(i + 1) * cols]);
        F::apply::<BITS>(&lut, &mat, &mut c[i * l * rows..]);
    }
    assert!(want == c[..t * rows], "lut {rows}x{cols} {fill:?}");
    if l == 4 {
        let mut got = vec![0i16; t * rows];
        matvec_scalar::<BITS>(&mat, &zp, &x, t, &mut got);
        assert!(want == got, "scalar {rows}x{cols} {fill:?}");
        let w = expand(&mat);
        for i in 0..g {
            matvec_swar::<BITS>(&mat, &w, &x4[i * cols..(i + 1) * cols], &mut a[i * l * rows..]);
        }
        assert!(want == a[..t * rows], "swar {rows}x{cols} {fill:?}");
    }
    if fill == Fill::Random && BITS == 16 && x_ext.is_none() {
        assert!(want.iter().collect::<std::collections::BTreeSet<_>>().len() > 100, "degenerate test data");
    }
}

#[test]
fn matvec_random() {
    for (r, c) in [(256, 256), (768, 256), (256, 768)] {
        for t in [1, 4, 7] {
            check::<Q8, 16>(r, c, t, Fill::Random, None, None);
            check::<Q12, 16>(r, c, t, Fill::Random, None, None);
        }
        check::<Q8, 12>(r, c, 4, Fill::Random, None, None);
        check::<Q12, 8>(r, c, 4, Fill::Random, None, None);
    }
}

#[test]
fn matvec_extremes() {
    for (r, c) in [(8, 256), (8, 768)] {
        for fill in [Fill::MaxPos, Fill::MaxNeg, Fill::NegScales, Fill::Random] {
            for x in [false, true] {
                for zp in [false, true] {
                    check::<Q8, 16>(r, c, 4, fill, Some(x), Some(zp));
                    check::<Q12, 16>(r, c, 4, fill, Some(x), Some(zp));
                    check::<Q8, 12>(r, c, 4, fill, Some(x), Some(zp));
                    check::<Q12, 12>(r, c, 3, fill, Some(x), Some(zp));
                    check::<Q12, 8>(r, c, 3, fill, Some(x), Some(zp));
                }
            }
        }
    }
}

fn map(rng: &mut Rng, n: usize, mult: i64) -> Vec<u8> {
    (0..n).flat_map(|_| {
        let mut b = (rng.range(mult / 2, mult) as i32).to_le_bytes().to_vec();
        b.extend(((rng.range(40, 200) << 24) + (1 << 23)).to_le_bytes());
        b
    }).collect()
}

fn attention_random<F: Fmt>() {
    let mut rng = Rng(77);
    for (t, s, lim) in [(1, 1, 2047), (9, 5, 2047), (33, 17, 300), (48, 48, 2047), (135, 128, 900)] {
        let mut mk = |l: i64| -> Vec<i16> { (0..t * 256).map(|_| rng.range(-l - 1, l) as i16).collect() };
        let (q, k, v) = (mk(lim), mk(lim), mk(127));
        let mult: Vec<u8> = [3000i32, 4000, 5000, 100].iter().flat_map(|m| m.to_le_bytes()).collect();
        let sc = ScoreScale { mult: &mult, shift: 24 };
        let m = map(&mut rng, 8, 400);
        let mut want = vec![0u16; t * 256];
        attention_ref::<F>(&q, &k, &v, t, s, &sc, &InMap(&m), &mut want);
        let mut got = vec![0u64; t.div_ceil(F::L) * 256];
        attention::<F>(&q, &k, &v, t, s, &sc, &InMap(&m), &mut got);
        assert!(pack::<F>(&want, 256, t) == got, "t={t} s={s}");
        assert!(want.iter().collect::<std::collections::BTreeSet<_>>().len() > 20 || t == 1);
    }
}

fn attention_extreme<F: Fmt>() {
    for (a, b) in [(-2048i16, -2048i16), (-2048, 2047), (2047, 2047)] {
        let (q, k, v) = (vec![a; 320 * 256], vec![b; 320 * 256], vec![-128i16; 320 * 256]);
        let mult: Vec<u8> = [1i32 << 14; 4].iter().flat_map(|m| m.to_le_bytes()).collect();
        let sc = ScoreScale { mult: &mult, shift: 24 };
        let m = map(&mut Rng(5), 8, 400);
        let (mut want, mut got) = (vec![0u16; 320 * 256], vec![0u64; 320usize.div_ceil(F::L) * 256]);
        attention_ref::<F>(&q, &k, &v, 320, 128, &sc, &InMap(&m), &mut want);
        attention::<F>(&q, &k, &v, 320, 128, &sc, &InMap(&m), &mut got);
        assert!(pack::<F>(&want, 256, 320) == got);
    }
}

#[test]
fn attention_equals_reference() {
    attention_random::<Q8>();
    attention_random::<Q12>();
    attention_extreme::<Q8>();
    attention_extreme::<Q12>();
}

#[test]
fn isqrt_exact() {
    let mut rng = Rng(3);
    for v in (0..2000).chain((0..20000).map(|i| rng.next() >> (6 + i % 50))) {
        let r = isqrt(v) as u128;
        assert!(r * r <= v as u128 && (r + 1) * (r + 1) > v as u128, "{v}");
    }
}

#[test]
fn norm_close_to_float() {
    let mut rng = Rng(11);
    for scale in [1, 50, 3000, 16000] {
        let a0: Vec<i16> = (0..256).map(|_| rng.range(-scale, scale) as i16).collect();
        let b: Vec<i16> = (0..256).map(|_| rng.range(-scale, scale) as i16).collect();
        let (w, c): (Vec<f64>, Vec<f64>) = (0..256).map(|_| (rng.range(1, 2000) as f64 / 1000., rng.range(-1000, 1000) as f64 / 1000.)).unzip();
        // out unit 1/1024, n in Q20, w in Q16 -> shift 26
        let mut p: Vec<u8> = w.iter().flat_map(|w| ((w * 65536.).round() as i32).to_le_bytes()).collect();
        p.extend(c.iter().flat_map(|c| ((c * 2f64.powi(36)) as i64 + (1 << 25)).to_le_bytes()));
        let x: Vec<f64> = a0.iter().zip(&b).map(|(a, b)| *a as f64 + *b as f64).collect();
        let mean = x.iter().sum::<f64>() / 256.;
        let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 256.).sqrt();
        let mut a = a0.clone();
        add_norm(&mut a, &b, &p, 26);
        for i in 0..256 {
            let want = ((x[i] - mean) / sd * w[i] + c[i]) * 1024.;
            // with +-1 inputs the integer root has only ~12 bits, so allow one more unit there
            let tol = if scale == 1 { 2.0 } else { 1.01 };
            assert!((a[i] as f64 - want).abs() <= tol, "{scale} {i}: {} vs {want}", a[i]);
        }
    }
}

#[test]
fn state_roundtrip() {
    let mut rng = Rng(9);
    let s = state::State { t: 7, s: 5, step: 3, piece: 0, x: (0..12 * 256).map(|i| if i < 7 * 256 { rng.next() as i16 } else { 0 }).collect(), kv: None };
    let b = s.encode();
    let d = state::State::decode(&b).unwrap();
    assert!(d.x == s.x && d.encode() == b && (d.t, d.s, d.step) == (7, 5, 3));
    assert!(state::State::decode(&b[1..]).is_none() && state::State::decode(&b[..b.len() - 1]).is_none());
}

/// Blobs past the documented bounds are refused; the i128 reference shows what they would break.
#[test]
fn validate_refuses_out_of_bounds() {
    let mut rng = Rng(21);
    let zp = vec![0i32; 8];
    let mut b = blob::<Q12>(&mut rng, 4, 256, &zp, Fill::Random);
    assert!(Mat::parse(&b, 4, 256, 46).validate::<Q12>());
    let mult_at = 4 * 8 * 16 + 4 * 8 * 2;
    b[mult_at..mult_at + 4].copy_from_slice(&(1i32 << 30).to_le_bytes());
    let mat = Mat::parse(&b, 4, 256, 46);
    assert!(!mat.validate::<Q12>());
    // Q8: sum |m| * 65280 must stay below 2^31
    let mut b8 = blob::<Q8>(&mut rng, 4, 768, &[0; 24], Fill::Random);
    for i in 0..24 { b8[4 * 24 * 16 + 2 * i..][..2].copy_from_slice(&4095i16.to_le_bytes()); }
    assert!(!Mat::parse(&b8, 4, 768, 46).validate::<Q8>());
    // score scales: positive and at most 2^(shift-1)
    let ok: Vec<u8> = [3000i32; 4].iter().flat_map(|m| m.to_le_bytes()).collect();
    let big: Vec<u8> = [1i32 << 25; 4].iter().flat_map(|m| m.to_le_bytes()).collect();
    let neg: Vec<u8> = [-1i32; 4].iter().flat_map(|m| m.to_le_bytes()).collect();
    assert!(ScoreScale { mult: &ok, shift: 24 }.validate());
    assert!(!ScoreScale { mult: &big, shift: 24 }.validate());
    assert!(!ScoreScale { mult: &neg, shift: 24 }.validate());
    assert!(!ScoreScale { mult: &ok, shift: 70 }.validate());
}

#[test]
fn gelu_whole_range() {
    let g = |x: f64| 0.5 * x * (1. + libm_erf(x / 2f64.sqrt()));
    for y in i16::MIN..=i16::MAX {
        let want = g(y as f64 / 256.) * 2048.;
        let got = gelu(y) as f64;
        assert!((got - want).abs() <= 1.0, "{y}: {got} vs {want}");
    }
}

/// erf to ~1e-7 (Abramowitz-Stegun 7.1.26 is too coarse; use a series/continued fraction split).
fn libm_erf(x: f64) -> f64 {
    let (s, x) = if x < 0. { (-1., -x) } else { (1., x) };
    if x < 3. {
        let (mut sum, mut term, mut n) = (x, x, 0.);
        while term.abs() > 1e-17 {
            n += 1.;
            term *= -x * x / n;
            sum += term / (2. * n + 1.);
        }
        s * sum * 2. / std::f64::consts::PI.sqrt()
    } else {
        // continued fraction for erfc
        let mut f = 0.;
        for k in (1..60).rev() { f = k as f64 / 2. / (x + f); }
        s * (1. - (-x * x).exp() / std::f64::consts::PI.sqrt() / (x + f))
    }
}

fn step_blob<F: Fmt>(ffn: bool, layer: u8) -> Vec<u8> {
    let mut rng = Rng(31 + layer as u64);
    let mut b = header::<F>(ffn, layer).to_vec();
    let norm = |b: &mut Vec<u8>| {
        b.extend((0..256).flat_map(|_| 65536i32.to_le_bytes()));
        b.extend((0..256).flat_map(|_| (1i64 << 25).to_le_bytes()));
    };
    if ffn {
        b.extend([46, 46, 26, 0, 0, 0, 0, 0]);
        b.extend(map(&mut rng, 8, 1 << 18));
        b.extend(blob::<F>(&mut rng, 768, 256, &[0; 8], Fill::Random));
        b.extend(map(&mut rng, 24, 1 << 14));
        b.extend(blob::<F>(&mut rng, 256, 768, &[0; 24], Fill::Random));
    } else {
        b.extend([46, 46, 46, 24, 46, 26, 0, 0]);
        b.extend(map(&mut rng, 8, 1 << 18));
        for _ in 0..3 { b.extend(blob::<F>(&mut rng, 256, 256, &[0; 8], Fill::Random)); }
        b.extend([3000i32, 4000, 5000, 100].iter().flat_map(|m| m.to_le_bytes()));
        b.extend(map(&mut rng, 8, 400));
        b.extend(blob::<F>(&mut rng, 256, 256, &[0; 8], Fill::Random));
    }
    norm(&mut b);
    b
}

fn st(t: usize, s: usize, step: u16) -> State {
    let mut rng = Rng(5);
    State { t, s, step, piece: 0, x: (0..t.div_ceil(12) * 12 * 256).map(|i| if i < t * 256 { (rng.next() as i16) >> 4 } else { 0 }).collect(), kv: None }
}

#[test]
fn steps_check_kind_format_and_order() {
    let (a0, f0, a1) = (step_blob::<Q12>(false, 0), step_blob::<Q12>(true, 0), step_blob::<Q12>(false, 1));
    assert_eq!(validate_attn::<Q12>(&a0), Ok(()));
    assert_eq!(validate_ffn::<Q12>(&f0), Ok(()));
    assert_eq!(validate_attn::<Q8>(&a0), Err(StepError::Blob), "12-bit blob read as 8-bit");
    let mut s = st(10, 6, 0);
    assert_eq!(ffn_step::<Q12>(&f0, &mut s), Err(StepError::Order));
    assert_eq!(attn_step::<Q12>(&a1, &mut s), Err(StepError::Order));
    assert_eq!(attn_step::<Q8>(&a0, &mut s), Err(StepError::Blob));
    assert_eq!(attn_step::<Q12>(&a0, &mut s), Ok(()));
    assert_eq!(attn_step::<Q12>(&a0, &mut s), Err(StepError::Order));
    assert_eq!(ffn_step::<Q12>(&f0, &mut s), Ok(()));
    assert_eq!(s.step, 2);
    assert_eq!(attn_step::<Q12>(&a1, &mut s), Ok(()));
    let mut done = st(10, 6, STEPS);
    assert_eq!(attn_step::<Q12>(&a0, &mut done), Err(StepError::Done));
    // a changed bound is caught by validation
    let mut bad = a0.clone();
    bad[HEADER + 3] = 70;
    assert_eq!(validate_attn::<Q12>(&bad), Err(StepError::Bounds));
    let mut bad = f0.clone();
    bad[6] = 1;
    assert_eq!(validate_ffn::<Q12>(&bad), Err(StepError::Blob));
}

#[test]
fn state_rejects_bad_headers() {
    let b = st(7, 5, 3).encode();
    let set = |i: usize, v: u16| { let mut c = b.clone(); c[i..i + 2].copy_from_slice(&v.to_le_bytes()); c };
    assert!(State::decode(&set(8, STEPS)).is_some());
    assert!(State::decode(&set(8, STEPS + 1)).is_none(), "step past the end");
    assert!(State::decode(&set(8, u16::MAX)).is_none());
    assert!(State::decode(&set(6, 0)).is_none() && State::decode(&set(6, 8)).is_none());
    assert!(State::decode(&set(4, 0)).is_none());
}

/// One layer (attention then feed-forward) whole and in pieces under several plans, both input formats:
/// identical states after each half layer; every piece's state survives encode/decode.
fn pieces_equal_whole<F: Fmt>() {
    let (a, f) = (step_blob::<F>(false, 0), step_blob::<F>(true, 0));
    let plans = [
        PLAN,
        Plan { attn_whole: 0, kv_chunk: 12, q_budget: 1, q_base: 1, ffn_chunk: 12 },
        Plan { attn_whole: 20, kv_chunk: 36, q_budget: 9_000, q_base: 50, ffn_chunk: 24 },
    ];
    for (t, s) in [(1, 1), (13, 7), (37, 30), (109, 100), (150, 128), (320, 128)] {
        let mut whole = st(t, s, 0);
        attn_step::<F>(&a, &mut whole).unwrap();
        let after_attn = whole.encode();
        ffn_step::<F>(&f, &mut whole).unwrap();
        let after_ffn = whole.encode();
        for plan in &plans {
            let mut p = st(t, s, 0);
            let mut n = 0;
            while p.step < 2 {
                let half = p.step;
                piece_step_with::<F>(plan, if half == 0 { &a } else { &f }, &mut p).unwrap();
                let b = p.encode();
                p = State::decode_with(&b, plan).expect("piece state refused");
                assert!(p.encode() == b);
                n += 1;
                if p.step != half {
                    assert!(p.piece == 0 && p.kv.is_none());
                    assert!(&b == if half == 0 { &after_attn } else { &after_ffn }, "t={t} {plan:?} half {half}");
                }
            }
            assert_eq!(n, plan.pieces(t, false) + plan.pieces(t, true), "t={t} {plan:?}");
        }
    }
}

#[test]
fn split_steps_equal_whole() {
    pieces_equal_whole::<Q12>();
    pieces_equal_whole::<Q8>();
}

#[test]
fn plan_shapes() {
    for t in 1..=state::MAX_T {
        let (len, n) = runs(t, 96);
        assert!(len.is_multiple_of(12) && len <= 96 && (n as usize - 1) * len < t && n as usize * len >= t);
        let short = t <= PLAN.attn_whole.min(PLAN.ffn_chunk);
        assert_eq!(PLAN.steps(t) == 26, short, "t={t}: short requests keep the 26 steps of version 0.2");
        if let Some(((kl, kn), (ql, qn))) = PLAN.attn(t) {
            assert!(kl <= PLAN.kv_chunk && ql >= 12 && ql.is_multiple_of(12) && (kn as usize) * kl >= t && (qn as usize) * ql >= t);
        }
        assert!(t == 1 || PLAN.steps(t) >= PLAN.steps(t - 1), "more tokens, never fewer steps");
    }
}

#[test]
fn split_order_and_state_checks() {
    let (a0, f0) = (step_blob::<Q12>(false, 0), step_blob::<Q12>(true, 0));
    let t = 150;
    assert!(PLAN.attn(t).is_some() && PLAN.pieces(t, true) > 1);
    let mut s = st(t, 128, 0);
    assert_eq!(piece_step::<Q12>(&f0, &mut s), Err(StepError::Blob), "feed-forward blob for an attention piece");
    assert_eq!(piece_step::<Q12>(&a0, &mut s), Ok(()));
    assert!(s.piece == 1 && s.kv.is_some());
    // a whole half layer cannot start from the middle of one
    assert_eq!(attn_step::<Q12>(&a0, &mut st_from(&s)), Err(StepError::Order));
    let b = s.encode();
    let m = state::main_len(t);
    assert_eq!(b.len(), m + state::kv_len(t));
    assert_eq!(state::header_needs_kv(&b, &PLAN), Some(true));
    assert!(State::decode_parts(&b[..m], &b[m..]).is_some());
    assert!(State::decode_parts(&b[..m], &[]).is_none(), "keys and values missing");
    assert!(State::decode_parts(&b[..m], &b[m + 1..]).is_none());
    let set = |b: &[u8], i: usize, v: u16| { let mut c = b.to_vec(); c[i..i + 2].copy_from_slice(&v.to_le_bytes()); c };
    let n = PLAN.pieces(t, false);
    assert!(State::decode(&set(&b, 10, n - 1)).is_some());
    assert!(State::decode(&set(&b, 10, n)).is_none(), "piece past the half");
    // between half layers there are no keys and values, and piece 0 of a split half has none either
    let z = set(&b, 10, 0);
    assert!(State::decode(&z).is_none() && State::decode(&z[..m]).is_some());
    let done = st(t, 128, STEPS).encode();
    assert!(State::decode(&set(&done, 10, 1)).is_none(), "piece after the last step");
    // run the rest of the half; then the state wants a feed-forward blob
    while s.step == 0 {
        piece_step::<Q12>(&a0, &mut s).unwrap();
    }
    assert!(s.kv.is_none() && s.piece == 0);
    assert_eq!(piece_step::<Q12>(&a0, &mut s), Err(StepError::Blob));
    piece_step::<Q12>(&f0, &mut s).unwrap();
    assert_eq!(s.piece, 1);
    assert_eq!(ffn_step::<Q12>(&f0, &mut st_from(&s)), Err(StepError::Order), "whole half from the middle");
}

fn st_from(s: &State) -> State {
    State::decode(&s.encode()).unwrap()
}
