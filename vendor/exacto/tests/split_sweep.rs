//! Review of ADR 013: every T from 1 to 320, with s = 1 (all question), s = T/2 and s = min(128, T), on the real
//! weights and token ids spread over the whole vocabulary: the contract plan (and, for s = 1, the finest plan)
//! gives bit for bit the state after every half layer of the whole steps, through canonical bytes.
//! Needs models/int12 (tools/export_int.py). Run with: cargo test --release --test split_sweep -- --nocapture
use blake2::{digest::consts::U32, Blake2b, Digest};
use tinydecide_int::head::{self, Kind};
use tinydecide_int::state::{self, State};
use tinydecide_int::step::{self, Plan, PLAN};
use tinydecide_int::{embed, Q12};

fn hash(b: &[u8]) -> [u8; 32] {
    Blake2b::<U32>::digest(b).into()
}

struct Model {
    layers: Vec<Vec<u8>>,
    emb: Vec<u8>,
    word: Vec<u8>,
    hb: Vec<u8>,
}

const FINE: Plan = Plan { attn_whole: 0, kv_chunk: 12, q_budget: 1, q_base: 1, ffn_chunk: 12 };

fn load() -> Option<Model> {
    let dir = std::path::Path::new("../../models/int12");
    if !dir.join("attn0.bin").exists() {
        println!("no models/int12");
        return None;
    }
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let layers = (0..12).flat_map(|l| [rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin"))]).collect();
    Some(Model { layers, emb: rd("embed.bin"), word: rd("word.bin"), hb: rd("head.bin") })
}

fn start(m: &Model, t: usize, s: usize) -> State {
    let ids: Vec<u16> = (0..t).map(|i| ((i * 1009 + 7 * s + 3) % embed::VOCAB) as u16).collect();
    let pos: Vec<u16> = (0..t).map(|i| if i < s { i as u16 } else { (128 + i - s) as u16 }).collect();
    embed::embed::<Q12>(&m.emb, &embed::WordBlob(&m.word), &ids, &pos, s).unwrap()
}

/// Hashes after the embedding and each whole half layer, and the final state.
fn whole(m: &Model, t: usize, s: usize) -> (Vec<[u8; 32]>, State) {
    let mut st = start(m, t, s);
    let mut hs = vec![hash(&st.encode())];
    for (k, w) in m.layers.iter().enumerate() {
        if k % 2 == 0 { step::attn_step::<Q12>(w, &mut st) } else { step::ffn_step::<Q12>(w, &mut st) }.unwrap();
        hs.push(hash(&st.encode()));
    }
    (hs, st)
}

/// Hashes at the end of each half layer under `plan`, every piece through its canonical bytes.
fn pieces(m: &Model, t: usize, s: usize, plan: &Plan) -> (Vec<[u8; 32]>, State, usize) {
    let mut st = start(m, t, s);
    let mut hs = vec![hash(&st.encode())];
    let mut n = 0;
    while st.step < step::STEPS {
        let half = st.step;
        step::piece_step_with::<Q12>(plan, &m.layers[half as usize], &mut st).unwrap();
        n += 1;
        let b = st.encode();
        let mm = state::main_len(t);
        assert_eq!(state::header_needs_kv(&b, plan), Some(b.len() > mm), "t={t} s={s}");
        st = State::decode_parts_with(&b[..mm], &b[mm..], plan).expect("canonical state refused");
        assert!(st.encode() == b);
        if st.step != half {
            hs.push(hash(&b));
        }
    }
    (hs, st, n)
}

fn check(m: &Model, t: usize) {
    let mut ss = vec![1, t.div_ceil(2), t.min(128)];
    ss.dedup();
    for s in ss {
        let (want, fin) = whole(m, t, s);
        let mut plans = vec![PLAN];
        if s == 1 && (t % 12 == 0 || t % 12 == 1 || t % 37 == 0) {
            plans.push(FINE);
        }
        for plan in &plans {
            let (hs, st, n) = pieces(m, t, s, plan);
            assert!(hs == want, "t={t} s={s} {plan:?}: state after a half layer differs");
            assert_eq!(n + 2, plan.steps(t) as usize, "t={t}");
            assert!(st.encode() == fin.encode());
            if *plan == PLAN && plan.steps(t) == 26 {
                assert_eq!(n, 24);
            }
        }
        // one answer of each kind from the final state (same state, so same answers; checks they run)
        if t > s && s >= 2 {
            let opts: Vec<usize> = (s..t).take(32).collect();
            let _ = head::answer(&m.hb, &fin, Kind::Noul, t - 1, &[]).unwrap();
            let _ = head::answer(&m.hb, &fin, Kind::Span, t - 1, &[]).unwrap();
            if opts.len() >= 2 {
                let _ = head::answer(&m.hb, &fin, Kind::Choice, t - 1, &opts).unwrap();
                let _ = head::answer(&m.hb, &fin, Kind::Score, t - 1, &opts).unwrap();
            }
        }
    }
}

#[test]
fn every_t_split_equals_whole() {
    let Some(m) = load() else { return };
    let threads = 6;
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                let m = &m;
                sc.spawn(move || {
                    // heavy (long) t spread over the threads
                    for t in (1..=state::MAX_T).rev().skip(k).step_by(threads) {
                        check(m, t);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    println!("every T in 1..=320, s in {{1, T/2, min(128, T)}}: split == whole");
}

/// A message of only the state marker (s = 1), which the contract accepts: do the answers run?
#[test]
fn answers_with_empty_message() {
    let Some(m) = load() else { return };
    let (_, fin) = whole(&m, 40, 1);
    for (name, kind, opts) in [("noul", Kind::Noul, vec![]), ("span", Kind::Span, vec![]), ("choice", Kind::Choice, vec![1usize, 2, 3])] {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| head::answer(&m.hb, &fin, kind, 39, &opts)));
        println!("s = 1, {name}: {:?}", r.as_ref().map(|a| a.as_ref().map(|a| (a.probs.clone(), a.span))));
    }
}

/// Review: prints the state hashes of the requests in target/review/v02.bin (tools/run_int.py `pack`), whole
/// steps and contract pieces, to compare with the hashes Stokenet published under version 0.2.
#[test]
fn print_v02_trace() {
    let Some(m) = load() else { return };
    let p = std::path::Path::new("../../target/review/v02.bin");
    if !p.exists() {
        return;
    }
    let b = std::fs::read(p).unwrap();
    let mut o = 0;
    let mut take = |n: usize| -> Vec<u16> {
        let v = b[o..o + 2 * n].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        o += 2 * n;
        v
    };
    let n = { let v = take(2); v[0] as usize | (v[1] as usize) << 16 };
    let hex = |h: &[u8; 32]| h.iter().map(|x| format!("{x:02x}")).collect::<String>();
    for i in 0..n {
        let h = take(5);
        let _opts = take(h[4] as usize);
        let (ids, pos) = (take(h[0] as usize), take(h[0] as usize));
        let s = h[1] as usize;
        let mut st = embed::embed::<Q12>(&m.emb, &embed::WordBlob(&m.word), &ids, &pos, s).unwrap();
        println!("TRACE {i} piece {} {}", 0, hex(&hash(&st.encode())));
        let mut k = 1;
        while st.step < step::STEPS {
            let half = st.step;
            step::piece_step::<Q12>(&m.layers[half as usize], &mut st).unwrap();
            println!("TRACE {i} piece {k} {} end={}", hex(&hash(&st.encode())), st.step != half);
            k += 1;
        }
    }
}
