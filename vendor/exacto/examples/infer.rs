//! Native reference run of the whole integer model.
//! args: blob directory [state dump file]
//! stdin: u32 n | per request: u16 t, s, kind (0 noul, 1 choice, 2 score, 3 span), ans, nopt | opts u16[nopt] |
//!        ids u16[t] | pos u16[t]
//! stdout: one line per request: "<hash after embed>,<hash after step 1>,...,<step 24> <pick> <p0> <p1> ..."
//! (span: p0 = P(present), p1 = P(span), then the start and end message token, or -1 -1)
//! (Blake2b-256 of each encoded state; probabilities in Q16). The dump file gets every encoded state.
use blake2::{digest::consts::U32, Blake2b, Digest};
use std::io::{Read, Write};
use tinydecide_int::{embed, head, step, Q12};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap_or_else(|e| panic!("{n}: {e}"));
    let (emb, word, hb) = (rd("embed.bin"), rd("word.bin"), rd("head.bin"));
    let layers: Vec<_> = (0..12).map(|l| (rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin")))).collect();
    embed::validate_embed::<Q12>(&emb, &word).expect("embed blob");
    head::validate_head(&hb).expect("head blob");
    for (l, (at, ff)) in layers.iter().enumerate() {
        step::validate_attn::<Q12>(at).unwrap_or_else(|e| panic!("attn{l}: {e:?}"));
        step::validate_ffn::<Q12>(ff).unwrap_or_else(|e| panic!("ffn{l}: {e:?}"));
    }
    let mut dump = a.get(2).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let mut b = vec![];
    std::io::stdin().read_to_end(&mut b).unwrap();
    let mut o = 0usize;
    let mut take = |n: usize| -> Vec<u16> {
        let v = b[o..o + 2 * n].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        o += 2 * n;
        v
    };
    let n = { let v = take(2); v[0] as usize | (v[1] as usize) << 16 };
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    for _ in 0..n {
        let h = take(5);
        let (t, s, kind, ans, nopt) = (h[0] as usize, h[1] as usize, h[2], h[3] as usize, h[4] as usize);
        let opts: Vec<usize> = take(nopt).into_iter().map(|v| v as usize).collect();
        let (ids, pos) = (take(t), take(t));
        let mut st = embed::embed::<Q12>(&emb, &embed::WordBlob(&word), &ids, &pos, s).expect("embed");
        let mut hashes = vec![];
        let mut note = |st: &tinydecide_int::state::State| {
            let e = st.encode();
            hashes.push(Blake2b::<U32>::digest(&e).iter().map(|x| format!("{x:02x}")).collect::<String>());
            if let Some(d) = dump.as_mut() {
                d.write_all(&e).unwrap();
            }
        };
        note(&st);
        for (at, ff) in &layers {
            step::attn_step::<Q12>(at, &mut st).expect("attn");
            note(&st);
            step::ffn_step::<Q12>(ff, &mut st).expect("ffn");
            note(&st);
        }
        let k = [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][kind as usize];
        let r = head::answer(&hb, &st, k, ans, &opts).expect("answer");
        let mut p: Vec<String> = r.probs.iter().map(|v| v.to_string()).collect();
        if k == head::Kind::Span {
            p.extend(r.span.map_or([-1, -1], |[b, e]| [b as i32, e as i32]).iter().map(|v| v.to_string()));
        }
        writeln!(out, "{} {} {}", hashes.join(","), r.pick, p.join(" ")).unwrap();
    }
}
