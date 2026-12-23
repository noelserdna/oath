//! Embedding and answer heads: refusals, and agreement with naive i128 computations.
use tinydecide_int::{embed::*, head::*, nonlinear::{add_norm, exp_neg, isqrt}, reference::*, state::State, step::*, *};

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

fn le32(v: impl IntoIterator<Item = i64>) -> Vec<u8> {
    v.into_iter().flat_map(|x| (x as i32).to_le_bytes()).collect()
}
fn le64(v: impl IntoIterator<Item = i64>) -> Vec<u8> {
    v.into_iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Synthetic embedding and word blobs within the documented bounds; proj has zero point 0.
fn blobs(rng: &mut Rng) -> (Vec<u8>, Vec<u8>) {
    let mut word = word_header().to_vec();
    for _ in 0..VOCAB {
        word.extend(le32((0..4).map(|_| rng.range(-40000, 40000))));
        word.extend((0..64).map(|_| rng.next() as u8));
    }
    let mut p = embed_header::<Q12>().to_vec();
    p.extend([40, 30, 0, 0, 0, 0, 0, 0]);
    p.extend(le32((0..128).map(|_| rng.range(-20000, 20000))));
    p.extend(le32((0..512).map(|_| rng.range(1, 600))));
    p.extend((0..512 * 128).map(|_| rng.next() as u8));
    p.extend(le32((0..128).map(|_| rng.range(1 << 20, 1 << 24))));
    p.extend(le64((0..128).map(|_| (2048i64 << 40) + rng.range(-(1 << 40), 1 << 40))));
    let mut m = Vec::new();
    m.extend((0..256 * 8 * 16).map(|_| rng.next() as u8));
    for _ in 0..256 {
        for b in 0..8 {
            m.extend((if b < 4 { rng.range(-32767, 32767) } else { 0 } as i16).to_le_bytes());
        }
    }
    m.extend(le32((0..256).map(|_| rng.range(1 << 6, 1 << 10))));
    m.extend(le64((0..256).map(|_| rng.range(-(1 << 34), 1 << 34))));
    let at = m.len();
    m.resize(at + 256 * 8, 0);
    let st: Vec<i64> = { let x = Mat::parse(&m, 256, 256, 30); (0..256).map(|r| stat::<Q12>(&x, &[0; 8], r)).collect() };
    m[at..].copy_from_slice(&le64(st));
    p.extend(m);
    (p, word)
}

#[test]
fn embed_equals_naive() {
    let mut rng = Rng(41);
    let (p, word) = blobs(&mut rng);
    assert_eq!(validate_embed::<Q12>(&p, &word), Ok(()));
    let ids: Vec<u16> = (0..7).map(|_| rng.range(0, 15999) as u16).collect();
    let pos: Vec<u16> = vec![0, 1, 2, 3, 128, 129, 130];
    let st = embed::<Q12>(&p, &WordBlob(&word), &ids, &pos, 4).unwrap();
    assert_eq!((st.t, st.s, st.step), (7, 4, 0));
    // naive: raw, LayerNorm and quantization in i128, then the reference matvec
    let rd32 = |b: &[u8], i: usize| i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as i128;
    let rd64 = |b: &[u8], i: usize| i64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()) as i128;
    let o = 16;
    let (typ, pm, posb) = (&p[o..o + 512], &p[o + 512..o + 2560], &p[o + 2560..o + 2560 + 65536]);
    let (w, bias) = (&p[o + 68096..o + 68608], &p[o + 68608..o + 69632]);
    let mut x = vec![0u16; 7 * 256];
    for (j, (&id, &ps)) in ids.iter().zip(&pos).enumerate() {
        let (id, ps) = (id as usize, ps as usize);
        let raw: Vec<i128> = (0..128)
            .map(|i| {
                let byte = word[8 + id * ROW + 16 + (i / 32) * 16 + i % 16];
                let nib = if i % 32 < 16 { byte & 15 } else { byte >> 4 } as i128 - 8;
                nib * rd32(&word[8 + id * ROW..], i / 32) + posb[ps * 128 + i] as i8 as i128 * rd32(pm, ps) + rd32(typ, i)
            })
            .collect();
        let sum: i128 = raw.iter().sum();
        let c: Vec<i128> = raw.iter().map(|r| r * 128 - sum).collect();
        let root = isqrt(c.iter().map(|v| v * v).sum::<i128>() as u64).max(1) as i128;
        let inv = (1i128 << 44) / root;
        for i in 0..128 {
            let n = (c[i] * inv) >> 20;
            x[j * 256 + i] = ((n * rd32(w, i) + rd64(bias, i)) >> 40).clamp(0, 4095) as u16;
        }
    }
    let mat = Mat::parse(&p[o + 69632..], 256, 256, 30);
    let mut want = vec![0i16; 7 * 256];
    matvec_ref::<16>(&mat, &[0; 8], &x, 7, &mut want);
    let bad: Vec<_> = (0..7 * 256).filter(|&i| st.x[i] != want[i]).take(5).map(|i| (i, st.x[i], want[i], x[i])).collect();
    assert!(bad.is_empty(), "{bad:?}");
    assert!(want.iter().collect::<std::collections::BTreeSet<_>>().len() > 100);
}

#[test]
fn embed_refuses() {
    let mut rng = Rng(42);
    let (p, word) = blobs(&mut rng);
    let w = WordBlob(&word);
    assert_eq!(embed::<Q12>(&p, &w, &[16000], &[0], 1).err(), Some(StepError::Input));
    assert_eq!(embed::<Q12>(&p, &w, &[1], &[512], 1).err(), Some(StepError::Input));
    assert_eq!(embed::<Q12>(&p, &w, &[1, 2], &[0, 1], 3).err(), Some(StepError::Input));
    assert_eq!(embed::<Q8>(&p, &w, &[1], &[0], 1).err(), Some(StepError::Blob));
    assert_eq!(embed::<Q12>(&p, &WordBlob(&word[..8 + 80]), &[1], &[0], 1).err(), Some(StepError::Input), "row not held");
    let mut big = word.clone();
    big[8..12].copy_from_slice(&(1i32 << 17).to_le_bytes());
    assert_eq!(validate_embed::<Q12>(&p, &big), Err(StepError::Bounds), "raw past 2^19");
}

fn head_blob(rng: &mut Rng) -> Vec<u8> {
    let mut p = head_header().to_vec();
    p.extend([28, 20, 20, 20, 20, 20, 20, 0]); // hq ~ 2^13
    p.extend(le32((0..256).map(|_| rng.range(1 << 20, 1 << 22))));
    p.extend(le64((0..256).map(|_| rng.range(-(1 << 40), 1 << 40))));
    p.extend(le32((0..256).map(|_| rng.range(-4000, 4000))));
    p.extend(le64([rng.range(-(1 << 26), 1 << 26)]));
    for _ in 0..2 {
        for _ in 0..2 {
            p.extend((0..128 * 256).map(|_| rng.next() as u8));
            p.extend(le32((0..128).map(|_| rng.range(1 << 8, 1 << 12))));
        }
        p.extend(le64([rng.range(1, 1 << 6)]));
    }
    // span section
    p.extend([88, 88, 16, 0, 0, 0, 0, 0]);
    p.extend(le32((0..256).map(|_| rng.range(-4000, 4000))));
    p.extend(le64([rng.range(-(1 << 26), 1 << 26)]));
    p.extend((0..5 * 128 * 256).map(|_| rng.next() as u8));
    p.extend(le32((0..3 * 128).map(|_| rng.range(1 << 20, 1 << 24))));
    p.extend(le64([rng.range(1 << 20, 1 << 23), rng.range(1 << 20, 1 << 23)]));
    assert_eq!(p.len(), HEAD_BYTES);
    p
}

/// Span by the naive route: every message token gets its own key projection (sk hq_t), as in engine.py.
fn span_naive(p: &[u8], st: &State, ans: usize) -> Answer {
    let rd32 = |b: &[u8], i: usize| i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as i128;
    let rd64 = |b: &[u8], i: usize| i64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()) as i128;
    let norm = &p[16..16 + 256 * 12];
    let hq = |j: usize| {
        let mut a = [0i16; 256];
        a.copy_from_slice(&st.x[j * 256..(j + 1) * 256]);
        add_norm(&mut a, &[0i16; 256], norm, p[8] as u32);
        a
    };
    let b = &p[HEAD_BYTES - SPAN..];
    let (ss, se, smax) = (b[0] as u32, b[1] as u32, b[2] as usize);
    let snw = &b[8..8 + 1024];
    let snb = rd64(&b[8 + 1024..], 0);
    let mat = |k: usize| &b[8 + 1024 + 8 + k * 32768..][..32768];
    let v = &b[8 + 1024 + 8 + 5 * 32768..];
    let (zms, zme) = (rd64(&v[12 * 128..], 0), rd64(&v[12 * 128..], 1));
    let proj = |m: &[u8], h: &[i16; 256]| -> Vec<i128> {
        (0..128).map(|r| (0..256).map(|i| m[r * 256 + i] as i8 as i128 * h[i] as i128).sum()).collect()
    };
    let lg = |v: i128, zm: i128, sh: u32| ((v * zm + (1i128 << (sh - 1))) >> sh).clamp(-(1 << 40), 1 << 40) as i64;
    let h = hq(ans);
    let n = st.s - 1;
    let z0 = ((0..256).map(|i| rd32(snw, i) * h[i] as i128).sum::<i128>() + snb + (1 << 15)) >> 16;
    let a = proj(mat(0), &h);
    let mut z = vec![z0 as i64];
    for t in 1..=n {
        let ks = proj(mat(1), &hq(t));
        z.push(lg((0..128).map(|r| ks[r] * a[r] * rd32(v, r)).sum(), zms, ss));
    }
    let best = (1..=n).fold(1, |bi, t| if z[t] > z[bi] { t } else { bi }) - 1;
    let soft = |z: &[i64]| -> (Vec<u64>, u64) {
        let mx = *z.iter().max().unwrap();
        let e: Vec<u64> = z.iter().map(|&x| exp_neg((mx - x).min(4095) as u32) as u64).collect();
        let s = e.iter().sum();
        (e, s)
    };
    let q16 = |a: u64, b: u64| ((a * 65536 + b / 2) / b) as u32;
    let (e, sum) = soft(&z);
    let present = 65536 - q16(e[0], sum);
    let (a1, a2) = (proj(mat(2), &h), proj(mat(3), &hq(best + 1)));
    let qe: Vec<i128> = (0..128).map(|r| a1[r] * rd32(&v[512..], r) + a2[r] * rd32(&v[1024..], r)).collect();
    let ze: Vec<i64> = (best..n.min(best + smax))
        .map(|t| { let ks = proj(mat(4), &hq(t + 1)); lg((0..128).map(|r| ks[r] * qe[r]).sum(), zme, se) })
        .collect();
    let k = (0..ze.len()).fold(0, |bi, t| if ze[t] > ze[bi] { t } else { bi });
    let (ee, s2) = soft(&ze);
    let ps = ((q16(e[1 + best], sum) as u64 * q16(ee[k], s2) as u64 + (1 << 15)) >> 16) as u32;
    Answer { probs: vec![present, ps], pick: (present >= 32768) as usize, span: Some([best as u16, (best + k) as u16]) }
}

#[test]
fn span_equals_naive_route() {
    let mut rng = Rng(77);
    let p = head_blob(&mut rng);
    assert_eq!(validate_head(&p), Ok(()));
    let mut spread = std::collections::BTreeSet::new();
    for (t, s) in [(40usize, 30usize), (20, 17), (135, 128), (9, 2)] {
        for _ in 0..3 {
            let st = done_state(&mut rng, t, s);
            let got = answer(&p, &st, Kind::Span, t - 1, &[]).unwrap();
            assert_eq!(got, span_naive(&p, &st, t - 1), "t={t} s={s}");
            let [b, e] = got.span.unwrap();
            assert!(b <= e && (e as usize) < s - 1 && e - b < 16);
            spread.insert(got.span);
        }
    }
    assert!(spread.len() > 4, "degenerate spans: {spread:?}");
    // no message tokens besides the state marker: nothing to extract
    let st = done_state(&mut rng, 6, 1);
    assert_eq!(answer(&p, &st, Kind::Span, 5, &[]).unwrap(), Answer { probs: vec![0, 0], pick: 0, span: Some([0, 0]) });
    assert_eq!(answer(&p, &st, Kind::Span, 5, &[2, 3]).err(), Some(StepError::Input), "span takes no options");
    let mut bad = p.clone();
    bad[HEAD_BYTES - SPAN] = 127;
    assert_eq!(validate_head(&bad), Err(StepError::Bounds));
}

fn done_state(rng: &mut Rng, t: usize, s: usize) -> State {
    State { t, s, step: STEPS, piece: 0, x: (0..t.div_ceil(12) * 12 * 256).map(|i| if i < t * 256 { rng.range(-9000, 9000) as i16 } else { 0 }).collect(), kv: None }
}

#[test]
fn head_answers() {
    let mut rng = Rng(43);
    let p = head_blob(&mut rng);
    assert_eq!(validate_head(&p), Ok(()));
    let st = done_state(&mut rng, 10, 4);
    let a = answer(&p, &st, Kind::Noul, 9, &[]).unwrap();
    assert_eq!(a.probs[0] + a.probs[1], 65536);
    assert_eq!(a.pick, (a.probs[1] >= 32768) as usize);
    let c = answer(&p, &st, Kind::Choice, 9, &[5, 6, 7, 8]).unwrap();
    let total: u32 = c.probs.iter().sum();
    assert!((65534..=65538).contains(&total), "{total}");
    assert_eq!(c.probs[c.pick], *c.probs.iter().max().unwrap());
    let s = answer(&p, &st, Kind::Score, 9, &[5, 6, 7]).unwrap();
    assert_eq!(s.probs.len(), 3);
    assert_ne!(c.probs[..3], s.probs[..], "choice and score use their own weights");
    // refusals
    assert_eq!(answer(&p, &st, Kind::Noul, 2, &[]).err(), Some(StepError::Input), "answer token in the message");
    assert_eq!(answer(&p, &st, Kind::Noul, 10, &[]).err(), Some(StepError::Input));
    assert_eq!(answer(&p, &st, Kind::Choice, 9, &[5]).err(), Some(StepError::Input));
    assert_eq!(answer(&p, &st, Kind::Noul, 9, &[5, 6]).err(), Some(StepError::Input));
    let mut early = done_state(&mut rng, 10, 4);
    early.step = STEPS - 1;
    assert_eq!(answer(&p, &early, Kind::Noul, 9, &[]).err(), Some(StepError::NotDone));
}

#[test]
fn sigmoid_q16() {
    assert_eq!(sigmoid(0), 32768);
    let mut last = 0;
    for z in -5000..=5000 {
        let p = sigmoid(z);
        assert!(p >= last && p <= 65536);
        last = p;
        let want = 65536.0 / (1.0 + (-(z as f64) / 256.0).exp());
        assert!((p as f64 - want).abs() <= 3.0, "{z}: {p} vs {want}");
        assert_eq!(p + sigmoid(-z), 65536, "symmetric at {z}");
    }
}
