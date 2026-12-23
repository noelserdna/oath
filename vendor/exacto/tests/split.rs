//! Split steps on the real model: running every half layer in pieces gives, bit for bit, the states after
//! each half layer and the answers of the whole half layers (version 0.2), for the official conformance
//! requests, the held-out texts, tools/stokenet/requests*.json and long requests up to T = 318.
//! Needs models/int12 (tools/export_int.py) and models/int12/split_req.bin (tools/split_reqs.py).
//! Run with: cargo test --release --test split -- --nocapture
use blake2::{digest::consts::U32, Blake2b, Digest};
use tinydecide_int::head::{self, Answer, Kind};
use tinydecide_int::state::{self, State};
use tinydecide_int::step::{self, Plan, PLAN};
use tinydecide_int::{embed, Q12};

fn hash(b: &[u8]) -> [u8; 32] {
    Blake2b::<U32>::digest(b).into()
}

struct Req {
    s: usize,
    kind: Kind,
    ans: usize,
    opts: Vec<usize>,
    ids: Vec<u16>,
    pos: Vec<u16>,
}

fn requests(b: &[u8]) -> Vec<Req> {
    let mut o = 0;
    let mut take = |n: usize| -> Vec<u16> {
        let v = b[o..o + 2 * n].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        o += 2 * n;
        v
    };
    let n = { let v = take(2); v[0] as usize | (v[1] as usize) << 16 };
    (0..n)
        .map(|_| {
            let h = take(5);
            let opts = take(h[4] as usize).into_iter().map(|v| v as usize).collect();
            let (ids, pos) = (take(h[0] as usize), take(h[0] as usize));
            let kind = [Kind::Noul, Kind::Choice, Kind::Score, Kind::Span][h[2] as usize];
            Req { s: h[1] as usize, kind, ans: h[3] as usize, opts, ids, pos }
        })
        .collect()
}

struct Model {
    layers: Vec<Vec<u8>>,
    emb: Vec<u8>,
    word: Vec<u8>,
    hb: Vec<u8>,
}

impl Model {
    fn start(&self, q: &Req) -> State {
        embed::embed::<Q12>(&self.emb, &embed::WordBlob(&self.word), &q.ids, &q.pos, q.s).unwrap()
    }
    fn answer(&self, q: &Req, st: &State) -> Answer {
        head::answer(&self.hb, st, q.kind, q.ans, &q.opts).unwrap()
    }
    /// Version 0.2: whole half layers. Hashes after the embedding and after each half layer.
    fn whole(&self, q: &Req) -> (Vec<[u8; 32]>, Answer) {
        let mut st = self.start(q);
        let mut hs = vec![hash(&st.encode())];
        for (k, w) in self.layers.iter().enumerate() {
            if k % 2 == 0 { step::attn_step::<Q12>(w, &mut st) } else { step::ffn_step::<Q12>(w, &mut st) }.unwrap();
            hs.push(hash(&st.encode()));
        }
        let a = self.answer(q, &st);
        (hs, a)
    }
    /// In pieces under `plan`, every state through its canonical bytes (as the contract stores it). Returns
    /// the hashes after every piece, which of them end a half layer, and the answer.
    fn pieces(&self, q: &Req, plan: &Plan) -> (Vec<[u8; 32]>, Vec<bool>, Answer) {
        let mut st = self.start(q);
        let mut hs = vec![hash(&st.encode())];
        let mut ends = vec![true];
        while st.step < step::STEPS {
            let half = st.step;
            step::piece_step_with::<Q12>(plan, &self.layers[half as usize], &mut st).unwrap();
            let b = st.encode();
            let m = state::main_len(st.t);
            assert_eq!(state::header_needs_kv(&b, plan), Some(b.len() > m));
            let back = State::decode_parts_with(&b[..m], &b[m..], plan).expect("canonical state refused");
            assert!(back.encode() == b, "decode(encode) differs");
            st = back;
            hs.push(hash(&b));
            ends.push(st.step != half);
        }
        assert_eq!(hs.len(), plan.steps(q.ids.len()) as usize - 1, "pieces != plan");
        let a = self.answer(q, &st);
        (hs, ends, a)
    }
}

fn load() -> Option<(Model, Vec<Req>)> {
    let dir = std::path::Path::new("../../models/int12");
    if !dir.join("split_req.bin").exists() {
        println!("no models/int12/split_req.bin: run tools/export_int.py and tools/split_reqs.py first");
        return None;
    }
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let layers = (0..12).flat_map(|l| [rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin"))]).collect();
    let m = Model { layers, emb: rd("embed.bin"), word: rd("word.bin"), hb: rd("head.bin") };
    Some((m, requests(&rd("split_req.bin"))))
}

/// Splits as fine as possible: every half layer in runs of 12 tokens.
const FINE: Plan = Plan { attn_whole: 0, kv_chunk: 12, q_budget: 1, q_base: 1, ffn_chunk: 12 };
/// Uneven runs: 24-token key/value runs, query runs that depend on t, 36-token feed-forward runs.
const ODD: Plan = Plan { attn_whole: 30, kv_chunk: 24, q_budget: 20_000, q_base: 100, ffn_chunk: 36 };

/// Checks one request under its plans; returns whether PLAN splits it.
fn check(m: &Model, i: usize, q: &Req) -> bool {
    let t = q.ids.len();
    let (want, ans) = m.whole(q);
    let plans: &[&Plan] = if i % 8 == 0 || t > 200 { &[&PLAN, &FINE, &ODD] } else { &[&PLAN, &ODD] };
    let mut split = false;
    for plan in plans {
        let (hs, ends, a) = m.pieces(q, plan);
        let at_ends: Vec<[u8; 32]> = hs.iter().zip(&ends).filter(|e| *e.1).map(|e| *e.0).collect();
        assert!(at_ends == want, "request {i} (T = {t}), {plan:?}: state after a half layer differs");
        assert_eq!(a, ans, "request {i} (T = {t}), {plan:?}: answer differs");
        if **plan == PLAN {
            split = hs.len() > 25;
            if !split {
                assert!(hs == want, "unsplit request {i}: the trace must be that of version 0.2");
            }
        }
    }
    split
}

#[test]
fn split_equals_whole_on_real_requests() {
    let Some((m, reqs)) = load() else { return };
    let threads = 6;
    let split: usize = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                let (m, reqs) = (&m, &reqs);
                sc.spawn(move || reqs.iter().enumerate().skip(k).step_by(threads).filter(|(i, q)| check(m, *i, q)).count())
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    let max_t = reqs.iter().map(|q| q.ids.len()).max().unwrap();
    println!("{} requests (T up to {max_t}), {split} split by PLAN: same states after every half layer and same answers",
        reqs.len());
    assert!(split > 0 && max_t >= 300);
}
