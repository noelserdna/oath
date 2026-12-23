//! Files for a Stokenet deployment (`oath deploy` reads target/stokenet: package.wasm, publish.rtm, words*.bin) and
//! the native trace of encoded requests. Not part of the normal test run:
//!   cargo test --release --test export -- --ignored --nocapture
use ::decision_engine::*;
use scrypto_test::prelude::*;
use std::fs;
use tinydecide_int::{embed, head, step, Q12};

const OUT: &str = "target/stokenet";

fn rd(name: &str) -> Vec<u8> {
    fs::read(format!("../../models/int12/{name}")).unwrap_or_else(|_| panic!("missing models/int12/{name}"))
}

#[test]
#[ignore]
fn package_and_weights() {
    fs::create_dir_all(OUT).unwrap();
    let (code, def) = Compile::compile(".", CompileProfile::Standard);
    fs::write(format!("{OUT}/package.wasm"), &code).unwrap();
    fs::write(format!("{OUT}/package.rpd"), manifest_encode(&def).unwrap()).unwrap();
    // The definition goes inline in the manifest (PUBLISH_PACKAGE takes a value, not a blob); the code as a blob.
    let m = ManifestBuilder::new().publish_package(code.clone(), def).build();
    let text = radix_transactions::manifest::decompile(&m, &NetworkDefinition::stokenet()).unwrap();
    fs::write(format!("{OUT}/publish.rtm"), text).unwrap();
    let word = rd("word.bin");
    let mut hs = vec![];
    for l in 0..12 {
        for n in [format!("attn{l}.bin"), format!("ffn{l}.bin")] {
            hs.push(hash(rd(&n)));
        }
    }
    hs.push(hash(rd("embed.bin")));
    hs.push(hash(rd("head.bin")));
    for c in 0..WORD_CHUNKS as usize {
        let rows = &word[8..][c * WORD_CHUNK * embed::ROW..(c + 1) * WORD_CHUNK * embed::ROW];
        fs::write(format!("{OUT}/words{c}.bin"), rows).unwrap();
        hs.push(hash(rows));
    }
    let id = hash(model_id_preimage(&hs));
    fs::write(format!("{OUT}/model_id.txt"), id.to_string()).unwrap();
    println!("package {} bytes, model_id {id}", code.len());
}

/// Reads target/stokenet/req.bin (the `requests` format of tests/engine.rs), writes req_native.json: for every request
/// the state hash after each step 0..steps (as StepExecuted reports them) and the answer.
#[test]
#[ignore]
fn native_trace() {
    let b = fs::read(format!("{OUT}/req.bin")).unwrap();
    let mut o = 0;
    let mut take = |n: usize| -> Vec<u16> {
        let v = b[o..o + 2 * n].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        o += 2 * n;
        v
    };
    let n = take(2)[0] as usize;
    let layers: Vec<Vec<u8>> = (0..12).flat_map(|l| [rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin"))]).collect();
    let (emb, word, hb) = (rd("embed.bin"), rd("word.bin"), rd("head.bin"));
    let mut out = vec![];
    for _ in 0..n {
        let h = take(5);
        let opts = take(h[4] as usize);
        let (ids, pos) = (take(h[0] as usize), take(h[0] as usize));
        let mut st = embed::embed::<Q12>(&emb, &embed::WordBlob(&word), &ids, &pos, h[1] as usize).unwrap();
        let mut hs = vec![hash(st.encode()).to_string()];
        while st.step < step::STEPS {
            step::piece_step::<Q12>(&layers[st.step as usize], &mut st).unwrap();
            hs.push(hash(st.encode()).to_string());
        }
        hs.push(hs.last().unwrap().clone());
        assert_eq!(hs.len(), steps(ids.len()) as usize);
        let kind = [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][h[2] as usize];
        let o: Vec<usize> = opts.iter().map(|&j| j as usize).collect();
        let a = head::answer(&hb, &st, kind, h[3] as usize, &o).unwrap();
        let span = a.span.map(|[b, e]| format!("[{b},{e}]")).unwrap_or("null".into());
        out.push(format!("{{\"hashes\":[{}],\"probs\":{:?},\"pick\":{},\"span\":{span}}}",
            hs.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(","), a.probs, a.pick));
    }
    fs::write(format!("{OUT}/req_native.json"), format!("[{}]", out.join(","))).unwrap();
    println!("{n} requests traced");
}
