//! Oath: the optimistic inference node for DecisionEngine 0.5 on Stokenet. Everything off ledger runs the same
//! `tinydecide-int` code (Exacto) as the contract, natively. Keys: ~/.oath (Stokenet test keys, never printed).
//!
//!   oath model-id                     model_id of models/int12 (must equal the component's)
//!   oath identity                     the start checks of serve/watch, as a report: model_id, golden trace,
//!                                     deployed package code hash vs node/code-identity.json
//!   oath golden-check                 only the golden trace (node/golden/trace.json), offline
//!   oath golden-gen                   write the golden trace with this build (FORCE=1 to overwrite)
//!   oath encode <requests.json>       [{"text", "q": {"type", "text", "options"?}}] -> encoded requests (JSON)
//!   oath trace <requests.json>        state hashes and answer of each request, natively
//!   oath deploy                       publish, instantiate, set_fast, upload, seal (resumable; DEPLOY_STATE)
//!   oath serve                        answer the requests assigned to this node (NODE_KEY, default crank), and others'
//!                                     after their exclusive period; collect after the window;
//!                                     LIE=k,answer,none,... makes it lie at those steps, request after request
//!   oath watch                        verify every response and challenge the first false step (WATCH_KEY, crank2)
//!   oath request <requests.json>      send fast requests (key main; BOND, default the minimum)
//!   oath refund <request_id>          take back the fee (and half the bond after a rejection)
//!   oath finalize <request_id>        collect fee and bond by hand (serve does it on its own)
//!   oath challenge <request_id> <k>   challenge step k by hand with the honest state (BAD_STATE=1: altered)
//!   oath register <name>              lock min_stake and get a node badge (NODE_KEY); the id goes to
//!                                     <deployment>.node-<key>.json, next to the deployment file (not in git)
//!   oath leave | withdraw-stake       stop getting requests; take the stake back after the window
//!   oath report                       every fast request of the deployment, from the ledger (JSON lines)
//! DEPLOY_STATE: the deployment file, a name in deployments/ or a path (default deployments/stokenet-v0.5.json).
//! Logs (JSON lines) go to logs/{node,watch,request}_$LOG_TAG.jsonl (LOG_TAG, default v05). STOP_AFTER=n stops
//! serve/watch after n quiet minutes.
mod chain;
mod encode;
mod golden;
mod identity;
mod model;

use chain::*;
use encode::{Encoder, Kind};
use model::Model;
use radix_common::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::time::{Duration, Instant as Clock, SystemTime, UNIX_EPOCH};
use std::{env, fs, thread};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/..");

fn now_unix() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64
}

fn log(name: &str, v: Value) {
    fs::create_dir_all(format!("{ROOT}/logs")).unwrap();
    let p = format!("{ROOT}/logs/{name}_{}.jsonl", env::var("LOG_TAG").unwrap_or_else(|_| "v05".into()));
    let mut f = fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
    writeln!(f, "{v}").unwrap();
    println!("{v}");
}

fn load_requests(path: &str, enc: &Encoder) -> Vec<(Value, encode::Encoded)> {
    let items: Vec<Value> = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    items
        .into_iter()
        .map(|it| {
            let q = &it["q"];
            let opts: Vec<String> = q["options"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect()).unwrap_or_default();
            let e = enc.encode(it["text"].as_str().unwrap(), Kind::parse(q["type"].as_str().unwrap()), q["text"].as_str().unwrap(), &opts).unwrap();
            (it, e)
        })
        .collect()
}

/// The node id registered with a key, kept next to the deployment file (one per machine).
fn node_file(key: &str) -> std::path::PathBuf {
    let p = chain::state_path();
    p.with_file_name(format!("{}.node-{key}.json", p.file_stem().unwrap().to_string_lossy()))
}

fn node_id_of(key: &str) -> Option<u64> {
    let v: Value = serde_json::from_str(&fs::read_to_string(node_file(key)).ok()?).ok()?;
    v["node"].as_u64()
}

fn register_cmd(name: &str) {
    let st = load_state();
    let key_name = env::var("NODE_KEY").unwrap_or_else(|_| "crank".into());
    assert!(node_id_of(&key_name).is_none(), "this key already has a node ({})", node_file(&key_name).display());
    check_model(&st, &model());
    let key = stokenet::key(&key_name);
    let acc = stokenet::account(&key);
    let stake = Decimal::try_from(st["min_stake"].as_str().unwrap()).unwrap();
    let out = try_submit(register(acc, component(st["component"].as_str().unwrap()), name, stake), &key).unwrap();
    let id = out["events"].as_array().into_iter().flatten().find(|e| e["name"] == "NodeRegistered").and_then(|e| u64_of(&e["data"], "node"));
    log("node", json!({"event": "register", "name": name, "node": id, "register": brief(&out)}));
    let id = id.expect("register failed");
    fs::write(node_file(&key_name), json!({"node": id, "name": name, "account": stokenet::enc(acc)}).to_string()).unwrap();
}

fn node_method(method: &str) {
    let st = load_state();
    let key_name = env::var("NODE_KEY").unwrap_or_else(|_| "crank".into());
    let id = node_id_of(&key_name).expect("this key has no node");
    let key = stokenet::key(&key_name);
    let res = try_submit(node_call(stokenet::account(&key), component(st["component"].as_str().unwrap()), resource(st["nodes"].as_str().unwrap()), id, method), &key);
    log("node", json!({"event": method, "node": id, method: sent(&res)}));
}

fn encoder() -> Encoder {
    Encoder::load(&format!("{ROOT}/models/tinydecide"))
}

fn model() -> Model {
    Model::load(&format!("{ROOT}/models/int12"))
}

fn ok(out: &Value) -> bool {
    out["status"] == "CommittedSuccess"
}

fn brief(out: &Value) -> Value {
    json!({"tx": out["intent_hash"], "status": out["status"], "fee": out["fee_paid"], "exec": out["execution_cost_units"],
        "bytes": out["bytes"], "at": out["confirmed_at"], "error": out["error"]})
}

/// Before answering or verifying anything: the deployment's model_id is ours, this build reproduces the golden
/// trace bit for bit, and the component runs the expected package code (identity.rs). Refuses to go on otherwise.
fn check_model(st: &Value, m: &Model) {
    match identity::check_all(st, m, Some(&encoder())) {
        Ok(r) => eprintln!("identity ok: {r}"),
        Err(e) => {
            eprintln!("REFUSING TO START: {e}");
            std::process::exit(2);
        }
    }
}

/// What the node commits to: the honest trace, or a lie at step k (k = steps - 1: the answer).
fn commitment(t: &model::Trace, lie: Option<usize>) -> (model::Answer, Vec<Hash>) {
    let (mut a, mut hs) = (t.answer.clone(), t.hashes.clone());
    match lie {
        Some(k) if k + 1 >= t.steps() => a.probs[0] ^= 1,
        Some(k) => hs[k].0[0] ^= 1,
        None => {}
    }
    (a, hs)
}

fn lie_at(spec: &str, steps: usize) -> Option<usize> {
    match spec {
        "none" | "" => None,
        "answer" => Some(steps - 1),
        "last" => Some(steps - 2),
        "mid" => Some(steps / 2),
        k => Some(k.parse::<usize>().unwrap().min(steps - 1)),
    }
}

/// Outcome of a transaction for the logs; Err when it could not be sent at all.
fn sent(r: &Result<Value, String>) -> Value {
    match r {
        Ok(out) => brief(out),
        Err(e) => json!({"status": "NotSent", "error": e}),
    }
}

fn committed_error(r: &Result<Value, String>) -> String {
    match r {
        Ok(out) => out["error"].as_str().unwrap_or("").to_string() + out["status"].as_str().unwrap_or(""),
        Err(e) => e.clone(),
    }
}

/// Answers fast requests and collects fee and bond after each window. Rebuilds its state from the ledger (from the
/// deployment on, or FROM): open requests, its own unpaid responses.
fn serve() {
    let st = load_state();
    let m = model();
    check_model(&st, &m);
    let key = stokenet::key(&env::var("NODE_KEY").unwrap_or_else(|_| "crank".into()));
    let acc = stokenet::account(&key);
    let (comp_s, comp, nodes) = (st["component"].as_str().unwrap(), component(st["component"].as_str().unwrap()), resource(st["nodes"].as_str().unwrap()));
    let key_name = env::var("NODE_KEY").unwrap_or_else(|_| "crank".into());
    let node_id = node_id_of(&key_name).expect("this key has no node: run node register first");
    let me = format!("#{node_id}#");
    let lies: Vec<String> = env::var("LIE").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    let stop_after = env::var("STOP_AFTER").ok().map(|s| s.parse::<u64>().unwrap() * 60);
    let mut from = env::var("FROM").ok().map(|s| s.parse().unwrap()).unwrap_or_else(|| st["from_version"].as_u64().unwrap());
    let mut open: BTreeMap<u64, (FastRequest, String, String, u32)> = BTreeMap::new(); // request, tx, at, tries
    let mut pending: BTreeMap<u64, (i64, u32, i64)> = BTreeMap::new(); // challenge_by, tries, next try
    let (mut answered, mut quiet) = (0usize, Clock::now());
    eprintln!("serving {comp_s} as node {me} from state version {from}; lies {lies:?}");
    loop {
        for tx in stream(comp_s, from) {
            from = tx.state_version + 1;
            for (name, v) in &tx.events {
                let id = u64_of(v, "request_id");
                match name.as_str() {
                    "RequestCreated" => match fast_request(v) {
                        Some(r) => {
                            open.insert(r.id, (r, tx.intent.clone(), tx.confirmed_at.clone(), 0));
                        }
                        None if num_mode(v) != Some(0) => log("node", json!({"event": "skipped", "why": "malformed RequestCreated", "tx": tx.intent})),
                        None => {}
                    },
                    "ResponseSubmitted" => {
                        if let Some(r) = response_of(v) {
                            open.remove(&r.request_id);
                            if r.node == me {
                                pending.insert(r.request_id, (r.challenge_by, 0, 0));
                            }
                        }
                    }
                    "NodeSlashed" if u64_of(v, "node") == Some(node_id) => {
                        log("node", json!({"event": "slashed", "node": node_id, "request_id": u64_of(v, "request_id"), "tx": tx.intent}));
                    }
                    "ResponseRejected" | "DecisionReady" | "Refunded" => {
                        if let Some(id) = id {
                            open.remove(&id);
                            pending.remove(&id);
                        }
                    }
                    _ => {}
                }
            }
        }
        // respond to every open request still in time (the ledger clock rounds to the minute: keep a margin)
        let ids: Vec<u64> = open.keys().copied().collect();
        for id in ids {
            let (r, req_tx, req_at, tries) = open.get(&id).unwrap();
            // its own requests at once; another node's only after that node's exclusive period (+ a margin for the
            // clock rounding), as a fallback when it does not answer
            if r.assigned != node_id && now_unix() < r.exclusive_until + 5 {
                continue;
            }
            if r.respond_by < now_unix() + 30 || *tries >= 3 {
                log("node", json!({"event": "skipped", "request_id": id, "why": if *tries >= 3 { "3 failed tries" } else { "too late" }}));
                open.remove(&id);
                continue;
            }
            quiet = Clock::now();
            let t0 = Clock::now();
            let tr = match m.trace(&r.input) {
                Ok(t) => t,
                Err(e) => {
                    log("node", json!({"event": "skipped", "request_id": id, "why": format!("trace: {e}")}));
                    open.remove(&id);
                    continue;
                }
            };
            let ms = t0.elapsed().as_millis();
            let spec = if lies.is_empty() { "none".to_string() } else { lies[answered % lies.len()].clone() };
            let lie = lie_at(&spec, tr.steps());
            let (a, hs) = commitment(&tr, lie);
            let bond = Decimal::try_from(r.bond.as_str()).unwrap();
            let res = try_submit(respond(acc, comp, nodes, node_id, id, &a, &hs, bond), &key);
            log("node", json!({"event": "respond", "request_id": id, "t": r.input.ids.len(), "steps": tr.steps(), "trace_ms": ms,
                "lie": lie, "assigned": r.assigned, "fallback": r.assigned != node_id, "request_tx": req_tx, "request_at": req_at,
                "respond": sent(&res)}));
            match &res {
                Ok(out) if ok(out) => {
                    answered += 1;
                    open.remove(&id); // its ResponseSubmitted puts it in `pending`
                }
                Ok(_) => {
                    open.remove(&id); // refused by the contract (too late, already answered): nothing to retry
                }
                Err(_) => open.get_mut(&id).unwrap().3 += 1,
            }
        }
        // collect fee and bond once the window is over, with growing waits between failed tries
        let due: Vec<u64> = pending.iter().filter(|(_, &(cb, _, next))| now_unix() > cb + 70 && now_unix() >= next).map(|(&a, _)| a).collect();
        for id in due {
            let res = try_submit(finalize(acc, comp, nodes, node_id, id), &key);
            log("node", json!({"event": "finalize", "request_id": id, "finalize": sent(&res)}));
            let err = committed_error(&res);
            let p = pending.get_mut(&id).unwrap();
            p.1 += 1;
            p.2 = now_unix() + 30 * (1 << p.1.min(6)) as i64;
            if matches!(&res, Ok(o) if ok(o)) || err.contains("not payable") || p.1 >= 8 {
                pending.remove(&id);
            }
        }
        if let Some(s) = stop_after {
            if pending.is_empty() && open.is_empty() && quiet.elapsed().as_secs() > s {
                return;
            }
        }
        thread::sleep(Duration::from_secs(2));
    }
}

fn num_mode(v: &Value) -> Option<u8> {
    fld(v, "mode")?["value"].as_str()?.parse().ok()
}

/// Verifies every response and challenges the first false step; retries a challenge that could not be sent while
/// the window is open.
fn watch() {
    let st = load_state();
    let m = model();
    check_model(&st, &m);
    let key = stokenet::key(&env::var("WATCH_KEY").unwrap_or_else(|_| "crank2".into()));
    let acc = stokenet::account(&key);
    let (comp_s, comp) = (st["component"].as_str().unwrap(), component(st["component"].as_str().unwrap()));
    let stop_after = env::var("STOP_AFTER").ok().map(|s| s.parse::<u64>().unwrap() * 60);
    // the inputs come from RequestCreated: follow from the deployment on, so that no request is missed
    let mut from = env::var("FROM").ok().map(|s| s.parse().unwrap()).unwrap_or_else(|| st["from_version"].as_u64().unwrap());
    let mut inputs: BTreeMap<u64, encode::Encoded> = BTreeMap::new();
    // challenges to send: request -> (step, committed hashes, state before the step, window end, tries)
    let mut todo: BTreeMap<u64, (usize, Vec<Hash>, Vec<u8>, i64, u32)> = BTreeMap::new();
    let mut quiet = Clock::now();
    eprintln!("watching {comp_s} from state version {from}");
    loop {
        for tx in stream(comp_s, from) {
            from = tx.state_version + 1;
            for (name, v) in &tx.events {
                match name.as_str() {
                    "RequestCreated" => {
                        if let Some(r) = fast_request(v) {
                            inputs.insert(r.id, r.input);
                        }
                    }
                    "ResponseRejected" => {
                        if let Some(id) = u64_of(v, "request_id") {
                            todo.remove(&id);
                        }
                    }
                    "ResponseSubmitted" => {
                        quiet = Clock::now();
                        let Some(r) = response_of(v) else {
                            log("watch", json!({"event": "skipped", "why": "malformed ResponseSubmitted", "tx": tx.intent}));
                            continue;
                        };
                        let Some(e) = inputs.get(&r.request_id) else {
                            log("watch", json!({"event": "skipped", "request_id": r.request_id, "why": "no input seen for this request"}));
                            continue;
                        };
                        if r.challenge_by < now_unix() {
                            continue; // an old response whose window is over (watch started late)
                        }
                        let t0 = Clock::now();
                        let tr = match m.trace(e) {
                            Ok(t) => t,
                            Err(err) => {
                                log("watch", json!({"event": "skipped", "request_id": r.request_id, "why": format!("trace: {err}")}));
                                continue;
                            }
                        };
                        let ms = t0.elapsed().as_millis();
                        // the first false hash, or the answer
                        let first = (0..tr.hashes.len()).find(|&k| r.hashes.get(k) != Some(&tr.hashes[k]))
                            .or_else(|| (r.answer != tr.answer).then_some(tr.steps() - 1));
                        log("watch", json!({"event": "verify", "request_id": r.request_id, "t": e.ids.len(), "trace_ms": ms,
                            "respond_tx": tx.intent, "respond_at": tx.confirmed_at, "false_step": first}));
                        if let Some(k) = first {
                            let state_in = if k == 0 { vec![] } else { tr.states[k - 1].clone() };
                            todo.insert(r.request_id, (k, r.hashes.clone(), state_in, r.challenge_by, 0));
                        }
                    }
                    _ => {}
                }
            }
        }
        let ids: Vec<u64> = todo.keys().copied().collect();
        for id in ids {
            let (k, hs, sin, cb, tries) = todo.get(&id).unwrap().clone();
            if cb < now_unix() - 60 || tries >= 5 {
                log("watch", json!({"event": "gave_up", "request_id": id, "step": k, "tries": tries}));
                todo.remove(&id);
                continue;
            }
            let res = try_submit(challenge(acc, comp, id, k as u16, &hs, sin.clone()), &key);
            let reward = res.as_ref().ok().and_then(|o| o["events"].as_array().cloned()).into_iter().flatten()
                .find(|e| e["name"] == "ResponseRejected").and_then(|e| decimal_of(&e["data"], "reward"));
            log("watch", json!({"event": "challenge", "request_id": id, "step": k, "state_in_bytes": sin.len(), "try": tries + 1,
                "challenge": sent(&res), "reward": reward}));
            let err = committed_error(&res);
            if matches!(&res, Ok(o) if ok(o)) || err.contains("nothing to challenge") || err.contains("window closed") {
                todo.remove(&id);
            } else {
                todo.get_mut(&id).unwrap().4 += 1;
            }
        }
        if let Some(s) = stop_after {
            if todo.is_empty() && quiet.elapsed().as_secs() > s {
                return;
            }
        }
        thread::sleep(Duration::from_secs(2));
    }
}

/// Challenges step k of a response by hand with the honest state before it (WATCH_KEY, default crank2); with
/// BAD_STATE=1 sends that state with one byte changed. Against a true response it must fail.
fn challenge_cmd(id: u64, k: usize) {
    let st = load_state();
    let m = model();
    let key = stokenet::key(&env::var("WATCH_KEY").unwrap_or_else(|_| "crank2".into()));
    let acc = stokenet::account(&key);
    let comp_s = st["component"].as_str().unwrap();
    let (mut input, mut resp) = (None, None);
    for tx in stream(comp_s, st["from_version"].as_u64().unwrap()) {
        for (name, v) in &tx.events {
            match name.as_str() {
                "RequestCreated" => {
                    if let Some(r) = fast_request(v).filter(|r| r.id == id) {
                        input = Some(r.input);
                    }
                }
                "ResponseSubmitted" => {
                    if let Some(r) = response_of(v).filter(|r| r.request_id == id) {
                        resp = Some(r);
                    }
                }
                _ => {}
            }
        }
    }
    let (input, resp) = (input.expect("no such fast request"), resp.expect("no response"));
    let tr = m.trace(&input).unwrap();
    let mut sin = if k == 0 { vec![] } else { tr.states[k - 1].clone() };
    if env::var("BAD_STATE").is_ok() && !sin.is_empty() {
        let n = sin.len() - 1;
        sin[n] ^= 1;
    }
    let res = try_submit(challenge(acc, component(comp_s), id, k as u16, &resp.hashes, sin.clone()), &key);
    log("watch", json!({"event": "manual_challenge", "request_id": id, "step": k, "bad_state": env::var("BAD_STATE").is_ok(),
        "state_in_bytes": sin.len(), "challenge": sent(&res)}));
}

fn finalize_cmd(id: u64) {
    let st = load_state();
    let key = stokenet::key(&env::var("NODE_KEY").unwrap_or_else(|_| "crank".into()));
    let acc = stokenet::account(&key);
    let node = node_id_of(&env::var("NODE_KEY").unwrap_or_else(|_| "crank".into())).expect("this key has no node");
    let res = try_submit(finalize(acc, component(st["component"].as_str().unwrap()), resource(st["nodes"].as_str().unwrap()),
        node, id), &key);
    log("node", json!({"event": "finalize", "request_id": id, "finalize": sent(&res)}));
}

fn request(path: &str) {
    let st = load_state();
    let key = stokenet::key("main");
    let acc = stokenet::account(&key);
    let comp = component(st["component"].as_str().unwrap());
    let fee = Decimal::try_from(st["node_fee"].as_str().unwrap()).unwrap();
    let min_bond = Decimal::try_from(st["min_bond"].as_str().unwrap()).unwrap();
    let fixed = env::var("BOND").ok().map(|b| Decimal::try_from(b.as_str()).unwrap());
    let enc = encoder();
    for (it, e) in load_requests(path, &enc) {
        let bond = fixed.unwrap_or_else(|| default_bond(e.ids.len(), min_bond));
        let label = format!("{} || {}", it["text"].as_str().unwrap(), it["q"]);
        let out = stokenet::submit(request_fast(acc, comp, &e, &label, bond, fee), &key);
        let id = out["events"].as_array().into_iter().flatten().find(|e| e["name"] == "RequestCreated").and_then(|e| u64_of(&e["data"], "request_id"));
        log("request", json!({"request_id": id, "t": e.ids.len(), "text": it["text"], "q": it["q"], "bond": bond.to_string(), "request": brief(&out)}));
        assert!(ok(&out), "request failed");
    }
}

/// A bond whose half (the challenger's reward) covers twice the worst challenge of a request of t tokens: ~5 XRD of
/// execution plus ~0.1 XRD per KB of the largest state a challenge sends (activations, and keys/values when the
/// attention is split), measured in tests/engine.rs review_challenge_cost.
fn default_bond(t: usize, min_bond: Decimal) -> Decimal {
    use tinydecide_int::{state, step::PLAN};
    let kb = (state::main_len(t) + if PLAN.attn(t).is_some() { state::kv_len(t) } else { 0 }) / 1024;
    let worst = 5 + (kb as u64 * 11).div_ceil(100);
    Decimal::from(4 * worst).max(min_bond)
}

fn refund_cmd(id: u64) {
    let st = load_state();
    let key = stokenet::key("main");
    let acc = stokenet::account(&key);
    let out = stokenet::submit(refund(acc, component(st["component"].as_str().unwrap()), resource(st["tickets"].as_str().unwrap()), id), &key);
    let amount = out["events"].as_array().into_iter().flatten().find(|e| e["name"] == "Refunded").and_then(|e| decimal_of(&e["data"], "amount"));
    log("request", json!({"event": "refund", "request_id": id, "amount": amount, "refund": brief(&out)}));
}

/// Every fast request of the deployment as the ledger tells it: request, response, rejection, payment, refund.
fn report() {
    let st = load_state();
    let comp = st["component"].as_str().unwrap();
    let mut by: BTreeMap<u64, Value> = BTreeMap::new();
    for tx in stream(comp, st["from_version"].as_u64().unwrap()) {
        for (name, v) in &tx.events {
            let id = match name.as_str() {
                "RequestCreated" | "ResponseSubmitted" | "ResponseRejected" | "DecisionReady" | "Refunded" => match u64_of(v, "request_id") {
                    Some(i) => i,
                    None => continue,
                },
                _ => continue,
            };
            let g = |n: &str| fld(v, n).map(|x| x["value"].clone()).unwrap_or(Value::Null);
            let e = by.entry(id).or_insert_with(|| json!({"request_id": id}));
            match name.as_str() {
                "RequestCreated" => {
                    e["mode"] = g("mode");
                    e["t"] = g("t");
                    e["steps"] = g("steps");
                    e["requested_at"] = json!(tx.confirmed_at);
                }
                "ResponseSubmitted" => {
                    e["responded_at"] = json!(tx.confirmed_at);
                    e["answer"] = json!(format!("{:?}", fld(v, "answer").and_then(answer_of)));
                }
                "ResponseRejected" => {
                    e["rejected_at"] = json!(tx.confirmed_at);
                    e["rejected_step"] = g("step");
                    e["reward"] = json!(decimal_of(v, "reward"));
                }
                "DecisionReady" => e["final_at"] = json!(tx.confirmed_at),
                _ => {
                    e["refunded_at"] = json!(tx.confirmed_at);
                    e["refund"] = json!(decimal_of(v, "amount"));
                }
            }
        }
    }
    for v in by.values() {
        println!("{v}");
    }
}

// ------------------------------------------------------------------------------------------------ deploy

fn deploy() {
    let mut st: Value = if chain::state_path().exists() { load_state() } else { json!({"done": []}) };
    let key = stokenet::key("main");
    let out_dir = format!("{ROOT}/blueprints/decision-engine/target/stokenet");
    let int = format!("{ROOT}/models/int12");
    let run = |text: String, blobs: Vec<Vec<u8>>| -> Value {
        let mut defs = vec![];
        for (i, b) in blobs.iter().enumerate() {
            defs.push((format!("BLOB{i}"), hex::encode(radix_common::crypto::hash(b).0)));
        }
        let out = stokenet::submit(stokenet::manifest(&text, &key, &defs, blobs), &key);
        let mut f = fs::OpenOptions::new().create(true).append(true).open({
            fs::create_dir_all(format!("{ROOT}/logs")).unwrap();
            format!("{ROOT}/logs/deploy.jsonl")
        }).unwrap();
        writeln!(f, "{}", brief(&out)).unwrap();
        assert!(ok(&out), "deploy step failed: {}", out);
        out
    };
    let entity = |out: &Value, kind: &str| -> Vec<String> {
        out["new_entities"].as_array().unwrap().iter().filter(|e| e["entity_type"] == kind).map(|e| e["entity_address"].as_str().unwrap().to_string()).collect()
    };
    let fee = |n: u32| format!("CALL_METHOD Address(\"${{ACCOUNT}}\") \"lock_fee\" Decimal(\"{n}\");\n");
    let dep = "CALL_METHOD Address(\"${ACCOUNT}\") \"deposit_batch\" Expression(\"ENTIRE_WORKTOP\");\n";
    let (embed_fee, step_fee, ttl) = ("10", "5.5", 7200);
    let (node_fee, min_bond, respond_secs, window_secs, min_stake, assign_secs) = ("5", "100", 600, 300, "500", 20);
    if st.get("from_version").is_none() {
        st["from_version"] = json!(tip());
        save_state(&st);
    }
    if st.get("package").is_none() {
        // the exported package must be newer than the contract's source: a stale export once published 0.4 as 0.5
        let age = |p: &str| fs::metadata(p).and_then(|m| m.modified()).unwrap_or_else(|_| panic!("missing {p}"));
        assert!(age(&format!("{out_dir}/package.wasm")) > age(&format!("{ROOT}/blueprints/decision-engine/src/lib.rs")),
            "stale package export: run cargo test --release --test export in blueprints/decision-engine");
        // and it must be the code a clean reproducible build of the current source gives (tools/repro-build)
        let local = radix_common::crypto::blake2b_256_hash(fs::read(format!("{out_dir}/package.wasm")).unwrap()).to_string();
        let repro = fs::read_to_string(format!("{ROOT}/blueprints/decision-engine/target/repro/code_hash.txt"))
            .expect("no reproducible build: run tools/repro-build/build.sh decision-engine");
        assert_eq!(local, repro.trim(), "package.wasm is not the reproducible build of the current source");
        let publish = fs::read_to_string(format!("{out_dir}/publish.rtm")).unwrap();
        let o = run(fee(500) + &publish + dep, vec![fs::read(format!("{out_dir}/package.wasm")).unwrap()]);
        st["package"] = json!(entity(&o, "GlobalPackage")[0]);
        save_state(&st);
        println!("package {}", st["package"]);
        let h = radix_common::crypto::blake2b_256_hash(fs::read(format!("{out_dir}/package.wasm")).unwrap()).to_string();
        println!("add to node/code-identity.json: \"{}\": {{\"code_hash\": \"{h}\", ...}}", st["package"].as_str().unwrap());
    }
    if st.get("component").is_none() {
        let o = run(fee(50) + &format!("CALL_FUNCTION Address(\"{}\") \"DecisionEngine\" \"instantiate\" Decimal(\"{embed_fee}\") Decimal(\"{step_fee}\") {ttl}i64;\n", st["package"].as_str().unwrap()) + dep, vec![]);
        st["component"] = json!(entity(&o, "GlobalGenericComponent")[0]);
        st["badge"] = json!(entity(&o, "GlobalFungibleResource")[0]);
        // tell the ticket and node badge resources apart by their (locked) names
        for r in entity(&o, "GlobalNonFungibleResource") {
            let d = stokenet::post("/state/entity/details", json!({"addresses": [r], "opt_ins": {"explicit_metadata": ["name"]}}));
            let name = d["items"][0]["explicit_metadata"]["items"][0]["value"]["typed"]["value"].as_str().unwrap_or("").to_string();
            let slot = if name.ends_with("node") { "nodes" } else if name.ends_with("ticket") { "tickets" } else { panic!("unknown resource {name}") };
            st[slot] = json!(r);
        }
        save_state(&st);
        println!("component {}", st["component"]);
    }
    let comp = st["component"].as_str().unwrap().to_string();
    let proof = format!("CALL_METHOD Address(\"${{ACCOUNT}}\") \"create_proof_of_amount\" Address(\"{}\") Decimal(\"1\");\n", st["badge"].as_str().unwrap());
    let mut jobs: Vec<(String, String, String)> = (0..24)
        .map(|i| (format!("half{i}"), format!("\"put_half\" {i}u32"), format!("{int}/{}{}.bin", if i % 2 == 0 { "attn" } else { "ffn" }, i / 2)))
        .collect();
    jobs.push(("embed".into(), "\"put_embed\"".into(), format!("{int}/embed.bin")));
    jobs.push(("head".into(), "\"put_head\"".into(), format!("{int}/head.bin")));
    jobs.extend((0..16).map(|c| (format!("words{c}"), format!("\"put_words\" {c}u32"), format!("{out_dir}/words{c}.bin"))));
    for (name, call, blob) in jobs {
        if st["done"].as_array().unwrap().iter().any(|x| x == name.as_str()) {
            continue;
        }
        let o = run(fee(300) + &proof + &format!("CALL_METHOD Address(\"{comp}\") {call} Blob(\"${{BLOB0}}\");\n"), vec![fs::read(&blob).unwrap()]);
        st["done"].as_array_mut().unwrap().push(json!(name));
        save_state(&st);
        println!("{name} {}", o["fee_paid"]);
    }
    if st.get("fast").is_none() {
        run(fee(20) + &proof + &format!("CALL_METHOD Address(\"{comp}\") \"set_fast\" Decimal(\"{node_fee}\") Decimal(\"{min_bond}\") {respond_secs}i64 {window_secs}i64 Decimal(\"{min_stake}\") {assign_secs}i64;\n"), vec![]);
        st["fast"] = json!(true);
        st["node_fee"] = json!(node_fee);
        st["min_bond"] = json!(min_bond);
        st["respond_secs"] = json!(respond_secs);
        st["window_secs"] = json!(window_secs);
        st["min_stake"] = json!(min_stake);
        st["assign_secs"] = json!(assign_secs);
        save_state(&st);
    }
    if st.get("model_id").is_none() {
        let o = run(fee(100) + &proof + &format!("CALL_METHOD Address(\"{comp}\") \"seal\";\n"), vec![]);
        let h = o["output"].as_array().unwrap().last().unwrap()["hex"].as_str().unwrap();
        st["model_id"] = json!(&h[h.len() - 64..]);
        save_state(&st);
        println!("sealed {}", st["model_id"]);
    }
    println!("{}", serde_json::to_string_pretty(&st).unwrap());
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("model-id") => println!("{}", model().model_id()),
        Some("identity") => match identity::check_all(&load_state(), &model(), Some(&encoder())) {
            Ok(r) => println!("{}", serde_json::to_string_pretty(&r).unwrap()),
            Err(e) => {
                eprintln!("identity check failed: {e}");
                std::process::exit(2);
            }
        },
        Some("golden-check") => {
            let t0 = Clock::now();
            match golden::verify(&model(), Some(&encoder())) {
                Ok((n, steps)) => println!("golden trace ok: {n} requests, {steps} steps, {} ms", t0.elapsed().as_millis()),
                Err(e) => {
                    eprintln!("golden trace FAILED: {e}");
                    std::process::exit(2);
                }
            }
        }
        Some("golden-gen") => {
            let p = golden::path();
            assert!(!std::path::Path::new(&p).exists() || env::var("FORCE").as_deref() == Ok("1"), "{p} exists (FORCE=1 to overwrite)");
            let g = golden::generate(&model(), &encoder());
            fs::write(&p, serde_json::to_string(&g).unwrap() + "\n").unwrap();
            println!("wrote {p}: {} requests", g["requests"].as_array().unwrap().len());
        }
        Some("encode") => {
            let out: Vec<Value> = load_requests(&a[1], &encoder())
                .into_iter()
                .map(|(_, e)| json!({"ids": e.ids, "pos": e.pos, "s": e.s, "kind": e.kind, "ans": e.ans, "opts": e.opts}))
                .collect();
            println!("{}", serde_json::to_string(&out).unwrap());
        }
        Some("trace") => {
            let m = model();
            let out: Vec<Value> = load_requests(&a[1], &encoder())
                .into_iter()
                .map(|(_, e)| {
                    let t0 = Clock::now();
                    let t = m.trace(&e).unwrap();
                    json!({"t": e.ids.len(), "steps": t.steps(), "ms": t0.elapsed().as_millis(),
                        "hashes": t.hashes.iter().map(|h| h.to_string()).collect::<Vec<_>>(),
                        "probs": t.answer.probs, "pick": t.answer.pick, "span": t.answer.span})
                })
                .collect();
            println!("{}", serde_json::to_string(&out).unwrap());
        }
        Some("deploy") => deploy(),
        Some("serve") => serve(),
        Some("watch") => watch(),
        Some("request") => request(&a[1]),
        Some("refund") => refund_cmd(a[1].parse().unwrap()),
        Some("finalize") => finalize_cmd(a[1].parse().unwrap()),
        Some("challenge") => challenge_cmd(a[1].parse().unwrap(), a[2].parse().unwrap()),
        Some("register") => register_cmd(&a[1]),
        Some("leave") => node_method("leave"),
        Some("withdraw-stake") => node_method("withdraw_stake"),
        Some("report") => report(),
        _ => eprintln!("usage: oath <command>; see the README or the header of node/src/main.rs"),
    }
}
