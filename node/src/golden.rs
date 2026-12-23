//! Golden trace (node/golden/trace.json): ~56 requests with T from 2 to 320, the four question types, 2 to 32
//! options and edge inputs (extreme token ids and positions), each with the hash of every intermediate state and
//! the answer. It was generated once from the engine that matched every on-ledger hash of Stokenet 0.3-0.5, and is
//! checked against the contract's WASM in the simulator (blueprints/decision-engine/tests/engine.rs, golden_trace_on_ledger). The node runs
//! it at start and refuses to serve or watch if one bit differs: a different `tinydecide-int`, tables, plan, encoder
//! or weights than the ones the contract runs.
//!
//! T = 1 does not exist: the contract needs a message part (s >= 1) and a question part with the answer token
//! (s < t), so the shortest request has t = 2.
use crate::encode::{Encoded, Encoder, Kind};
use crate::model::Model;
use radix_common::crypto::blake2b_256_hash;
use serde_json::{json, Value};
use std::fs;
use tinydecide_int::{embed, head, identity, step};

pub const FORMAT: &str = "tinydecide-golden-1";

pub fn path() -> String {
    format!("{}/golden/trace.json", env!("CARGO_MANIFEST_DIR"))
}

fn enc_json(e: &Encoded) -> Value {
    json!({"ids": e.ids, "pos": e.pos, "s": e.s, "kind": e.kind, "ans": e.ans, "opts": e.opts})
}

fn u16s(v: &Value) -> Vec<u16> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect()
}

fn enc_of(v: &Value) -> Encoded {
    Encoded { ids: u16s(&v["ids"]), pos: u16s(&v["pos"]), s: v["s"].as_u64().unwrap() as u16, kind: v["kind"].as_u64().unwrap() as u8,
        ans: v["ans"].as_u64().unwrap() as u16, opts: u16s(&v["opts"]) }
}

/// The same validity rules as the contract's `check_input` (a golden request must be one the contract accepts).
fn valid(e: &Encoded) -> bool {
    let (t, s) = (e.ids.len(), e.s as usize);
    let inq = |j: u16| j as usize >= s && (j as usize) < t;
    let n = e.opts.len();
    t <= tinydecide_int::state::MAX_T && e.pos.len() == t && s >= 1 && s < t && s <= 128 && t - s <= 192
        && e.ids.iter().all(|&i| (i as usize) < embed::VOCAB) && e.pos.iter().all(|&p| (p as usize) < embed::MAX_POS)
        && e.kind <= 3 && inq(e.ans) && e.opts.iter().all(|&j| inq(j))
        && if e.kind == 0 || e.kind == 3 { n == 0 } else { (2..=head::MAX_OPTS).contains(&n) }
}

/// A synthetic request: t tokens, the first s the message; ids spread over the vocabulary (seeded), positions as
/// the encoder lays them out (message 0..s, question from 128), the answer last, options before it.
fn synth(t: usize, s: usize, kind: u8, nopts: usize, seed: usize) -> Encoded {
    let ids: Vec<u16> = (0..t).map(|i| ((i * 1009 + 3 + seed * 7919) % embed::VOCAB) as u16).collect();
    let pos: Vec<u16> = (0..t).map(|i| if i < s { i as u16 } else { (128 + i - s) as u16 }).collect();
    let opts: Vec<u16> = (t - 1 - nopts..t - 1).map(|j| j as u16).collect();
    Encoded { ids, pos, s: s as u16, kind, ans: (t - 1) as u16, opts }
}

/// The inputs of the golden trace: the real requests of the Stokenet runs (text and question, encoded with the
/// official tokenizer), a grid of synthetic ones over T, and edge inputs.
fn inputs(enc: &Encoder) -> Vec<(String, Option<Value>, Encoded)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
    let mut out = vec![];
    for f in ["requests.json", "requests_max.json", "requests_fast.json"] {
        let items: Vec<Value> = serde_json::from_str(&fs::read_to_string(format!("{root}/{f}")).unwrap()).unwrap();
        for (i, it) in items.into_iter().enumerate() {
            let q = &it["q"];
            let opts: Vec<String> = q["options"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect()).unwrap_or_default();
            let e = enc.encode(it["text"].as_str().unwrap(), Kind::parse(q["type"].as_str().unwrap()), q["text"].as_str().unwrap(), &opts).unwrap();
            out.push((format!("{f}#{i}"), Some(json!({"text": it["text"], "q": it["q"]})), e));
        }
    }
    // T grid: both sides of every change of the split plan (96/97, 107-109, 288/289), the message/question limits
    // (128, 192), and 320 = T_MAX. Kinds rotate; options 2..32 as the question part allows.
    let ts = [2usize, 3, 4, 8, 16, 31, 32, 63, 64, 95, 96, 97, 107, 108, 109, 127, 128, 129, 160, 191, 192, 193, 224, 256, 287, 288, 289,
        300, 319, 320];
    let nopts = [2usize, 3, 5, 8, 16, 32];
    for (k, &t) in ts.iter().enumerate() {
        let kind = (k % 4) as u8;
        // s: from 1 (every query reads all keys) to 128 (longest message), inside the contract's layout
        let s = match k % 3 {
            0 => t.saturating_sub(192).max(1),
            1 => (t / 2).clamp(1, 128),
            _ => (t - 1).min(128),
        }
        .max(t.saturating_sub(192));
        let room = t - s - 1; // question tokens besides the answer
        let n = if kind == 1 || kind == 2 { nopts[k % nopts.len()].min(room).max(2) } else { 0 };
        if n > room {
            // not enough question tokens for 2 options: make it a yes/no question
            out.push((format!("grid t={t} s={s} noul"), None, synth(t, s, 0, 0, k)));
            continue;
        }
        let name = format!("grid t={t} s={s} kind={kind} opts={n}");
        out.push((name, None, synth(t, s, kind, n, k)));
    }
    // edge inputs: the last and the first token id, the highest position, 32 options at T_MAX
    let mut e = synth(320, 128, 1, 32, 0);
    e.ids.iter_mut().for_each(|x| *x = (embed::VOCAB - 1) as u16);
    out.push(("edge ids=15999 t=320 choice32".into(), None, e));
    let mut e = synth(200, 100, 3, 0, 1);
    e.ids.iter_mut().for_each(|x| *x = 0);
    out.push(("edge ids=0 t=200 span".into(), None, e));
    let mut e = synth(64, 32, 2, 8, 2);
    for (i, p) in e.pos.iter_mut().enumerate() {
        *p = (embed::MAX_POS - 64 + i) as u16;
    }
    out.push(("edge pos=448..511 t=64 score8".into(), None, e));
    out
}

fn tables_json() -> Value {
    let mut m = serde_json::Map::new();
    for (n, b) in identity::tables() {
        m.insert(n.into(), json!(blake2b_256_hash(b).to_string()));
    }
    Value::Object(m)
}

/// Generates the golden trace with this build (node golden-gen).
pub fn generate(m: &Model, enc: &Encoder) -> Value {
    let mut reqs = vec![];
    for (name, source, e) in inputs(enc) {
        assert!(valid(&e), "golden input {name} is not one the contract accepts");
        let t = m.trace(&e).unwrap_or_else(|x| panic!("{name}: {x}"));
        reqs.push(json!({"name": name, "source": source, "t": e.ids.len(), "input": enc_json(&e), "steps": t.steps(),
            "hashes": t.hashes.iter().map(|h| h.to_string()).collect::<Vec<_>>(),
            "answer": {"kind": t.answer.kind, "probs": t.answer.probs, "pick": t.answer.pick, "span": t.answer.span}}));
    }
    json!({"format": FORMAT, "engine": String::from_utf8(identity::ENGINE.to_vec()).unwrap(), "model_id": m.model_id().to_string(),
        "tables": tables_json(), "plan_steps_t320": step::PLAN.steps(320), "requests": reqs})
}

/// Checks this build against the golden trace: engine string, model_id, tables, the encoder on the real requests,
/// and every state hash and answer. Ok(number of requests and steps checked) or the first difference.
pub fn verify(m: &Model, enc: Option<&Encoder>) -> Result<(usize, usize), String> {
    let text = fs::read_to_string(path()).map_err(|e| format!("golden trace {}: {e}", path()))?;
    verify_text(m, enc, &text)
}

pub fn verify_text(m: &Model, enc: Option<&Encoder>, text: &str) -> Result<(usize, usize), String> {
    let g: Value = serde_json::from_str(text).map_err(|e| format!("golden trace: {e}"))?;
    if g["format"] != FORMAT {
        return Err(format!("golden trace format {} (want {FORMAT})", g["format"]));
    }
    let engine = String::from_utf8(identity::ENGINE.to_vec()).unwrap();
    if g["engine"] != engine.as_str() {
        return Err(format!("ENGINE differs: golden {} vs this build {engine}", g["engine"]));
    }
    let id = m.model_id().to_string();
    if g["model_id"] != id.as_str() {
        return Err(format!("model_id differs: golden {} vs local weights {id}", g["model_id"]));
    }
    if g["tables"] != tables_json() {
        return Err(format!("lookup tables differ: golden {} vs this build {}", g["tables"], tables_json()));
    }
    let reqs = g["requests"].as_array().ok_or("golden trace without requests")?;
    if reqs.is_empty() {
        return Err("golden trace is empty".into());
    }
    // the encoder on the requests that come from text (cheap, in order)
    if let Some(enc) = enc {
        for r in reqs {
            let Some(src) = r["source"].as_object() else { continue };
            let q = &src["q"];
            let opts: Vec<String> = q["options"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect()).unwrap_or_default();
            let mine = enc.encode(src["text"].as_str().unwrap(), Kind::parse(q["type"].as_str().unwrap()), q["text"].as_str().unwrap(), &opts)?;
            if mine != enc_of(&r["input"]) {
                return Err(format!("{}: the encoder gives other tokens than the golden trace", r["name"]));
            }
        }
    }
    // the traces, on all cores (each request is independent; the first difference in request order is reported)
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8);
    let results: Vec<Result<usize, String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|w| sc.spawn(move || {
            reqs.iter().enumerate().filter(|(i, _)| i % threads == w).map(|(i, r)| (i, check_one(m, r))).collect::<Vec<_>>()
        })).collect();
        let mut all: Vec<(usize, Result<usize, String>)> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|x| x.0);
        all.into_iter().map(|x| x.1).collect()
    });
    let mut steps = 0;
    for r in results {
        steps += r?;
    }
    Ok((reqs.len(), steps))
}

fn check_one(m: &Model, r: &Value) -> Result<usize, String> {
    let name = r["name"].as_str().unwrap_or("?");
    let e = enc_of(&r["input"]);
    let t = m.trace(&e).map_err(|x| format!("{name}: {x}"))?;
    let want: Vec<&str> = r["hashes"].as_array().ok_or("no hashes")?.iter().map(|h| h.as_str().unwrap_or("")).collect();
    if t.steps() as u64 != r["steps"].as_u64().unwrap_or(0) || t.hashes.len() != want.len() {
        return Err(format!("{name}: {} steps, golden {}", t.steps(), r["steps"]));
    }
    if let Some(k) = (0..want.len()).find(|&k| t.hashes[k].to_string() != want[k]) {
        return Err(format!("{name}: state hash differs at step {k} (golden {}, this build {})", want[k], t.hashes[k]));
    }
    let a = &r["answer"];
    let got = json!({"kind": t.answer.kind, "probs": t.answer.probs, "pick": t.answer.pick, "span": t.answer.span});
    if &got != a {
        return Err(format!("{name}: answer differs (golden {a}, this build {got})"));
    }
    Ok(t.steps())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Option<Model> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/int12");
        std::path::Path::new(dir).exists().then(|| Model::load(dir))
    }

    /// The golden trace passes with this build, and any change in a hash, an answer or the weights is caught.
    #[test]
    fn golden_trace_catches_changes() {
        let Some(m) = model() else { return };
        let text = fs::read_to_string(path()).unwrap();
        let (n, _) = verify_text(&m, None, &text).unwrap();
        assert!(n >= 50);
        let mut g: Value = serde_json::from_str(&text).unwrap();
        // keep the test short: the four shortest grid requests and choice of 32 options at T = 320
        let keep: Vec<Value> = g["requests"].as_array().unwrap().iter().filter(|r| {
            let n = r["name"].as_str().unwrap();
            n.starts_with("grid t=2 ") || n.starts_with("grid t=3 ") || n.starts_with("grid t=4 ") || n.starts_with("grid t=8 ") || n.starts_with("edge ids=15999")
        }).cloned().collect();
        assert!(keep.len() == 5);
        g["requests"] = json!(keep);
        assert!(verify_text(&m, None, &g.to_string()).is_ok());
        let mut bad = g.clone();
        bad["requests"][4]["hashes"][7] = json!("00".repeat(32));
        assert!(verify_text(&m, None, &bad.to_string()).unwrap_err().contains("step 7"));
        let mut bad = g.clone();
        bad["requests"][1]["answer"]["pick"] = json!(99);
        assert!(verify_text(&m, None, &bad.to_string()).unwrap_err().contains("answer differs"));
        let mut bad = g.clone();
        bad["engine"] = json!("tinydecide-int 0.2");
        assert!(verify_text(&m, None, &bad.to_string()).unwrap_err().contains("ENGINE"));
        let mut bad = g.clone();
        bad["tables"]["gelu.bin"] = json!("00");
        assert!(verify_text(&m, None, &bad.to_string()).unwrap_err().contains("tables"));
        // other weights: a different model_id
        let mut m2 = model().unwrap();
        m2.flip_byte_for_test();
        assert!(verify_text(&m2, None, &g.to_string()).unwrap_err().contains("model_id"));
    }
}
