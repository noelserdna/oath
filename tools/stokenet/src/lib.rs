//! Stokenet client for the project, as a library (the `stokenet` binary and the light node use it). Test keys live
//! in ~/.oath/ (mode 600), outside the repository, and are never printed. Stokenet only: the network is
//! fixed and there is no way to pass another one.
use radix_common::prelude::*;
use radix_transactions::manifest::{compile_manifest, BlobProvider};
use radix_transactions::prelude::*;
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf, thread, time::Duration};

pub use radix_common;
pub use radix_transactions;

/// The public Stokenet Gateway; GATEWAY=<url> points to another one (a third party, or a light gateway over your own
/// node: see docs/protocol.md).
pub const GATEWAY: &str = "https://stokenet.radixdlt.com";

pub fn gateway() -> String {
    env::var("GATEWAY").unwrap_or_else(|_| GATEWAY.to_string())
}

pub fn net() -> NetworkDefinition {
    NetworkDefinition::stokenet()
}

pub fn key_path(name: &str) -> PathBuf {
    let dir = PathBuf::from(env::var("HOME").unwrap()).join(".oath");
    if name == "main" { dir.join("stokenet.key") } else { dir.join(format!("stokenet-{name}.key")) }
}

pub fn key(name: &str) -> Ed25519PrivateKey {
    let p = key_path(name);
    let h = fs::read_to_string(&p).unwrap_or_else(|_| panic!("no key at {}: run keygen", p.display()));
    Ed25519PrivateKey::from_bytes(&hex::decode(h.trim()).unwrap()).unwrap()
}

pub fn account(k: &Ed25519PrivateKey) -> ComponentAddress {
    ComponentAddress::preallocated_account_from_public_key(&k.public_key())
}

pub fn enc(a: impl Into<GlobalAddress>) -> String {
    AddressBech32Encoder::new(&net()).encode(a.into().as_node_id().as_bytes()).unwrap()
}

/// POST to the Gateway, with retries on server and network errors.
pub fn post(path: &str, body: Value) -> Value {
    for i in 0..5 {
        match ureq::post(&format!("{}{path}", gateway())).timeout(Duration::from_secs(60)).send_json(body.clone()) {
            Ok(r) => return r.into_json().unwrap(),
            Err(ureq::Error::Status(code, r)) => {
                let t = r.into_string().unwrap_or_default();
                if code >= 500 && i < 4 {
                    thread::sleep(Duration::from_secs(3));
                    continue;
                }
                panic!("gateway {path} {code}: {}", &t[..t.len().min(600)]);
            }
            Err(e) => {
                if i < 4 {
                    thread::sleep(Duration::from_secs(3));
                    continue;
                }
                panic!("gateway {path}: {e}")
            }
        }
    }
    unreachable!()
}

pub fn well_known() -> Value {
    post("/status/network-configuration", json!({}))["well_known_addresses"].clone()
}

pub fn epoch() -> u64 {
    post("/status/gateway-status", json!({}))["ledger_state"]["epoch"].as_u64().unwrap()
}

pub fn compile(text: &str, blobs: Vec<Vec<u8>>) -> TransactionManifestV1 {
    compile_manifest(text, &net(), BlobProvider::new_with_blobs(blobs)).unwrap_or_else(|e| panic!("manifest: {e:?}"))
}

/// Replaces ${ACCOUNT} ${FAUCET} ${XRD} and the given placeholders, and compiles.
pub fn manifest(text: &str, k: &Ed25519PrivateKey, defs: &[(String, String)], blobs: Vec<Vec<u8>>) -> TransactionManifestV1 {
    let w = well_known();
    let mut text = text.to_string();
    let base = [("ACCOUNT".to_string(), enc(account(k))), ("FAUCET".into(), w["faucet"].as_str().unwrap().into()),
        ("XRD".into(), w["xrd"].as_str().unwrap().into())];
    for (n, v) in base.iter().chain(defs) {
        text = text.replace(&format!("${{{n}}}"), v);
    }
    assert!(!text.contains("${"), "unresolved placeholder in manifest");
    compile(&text, blobs)
}

/// Signs (the notary key is the signatory, so the account's owner badge is present), submits and waits.
/// The result has "status": CommittedSuccess, CommittedFailure or Rejected.
pub fn submit(manifest: TransactionManifestV1, k: &Ed25519PrivateKey) -> Value {
    let e = epoch();
    let mut nonce = [0u8; 4];
    getrandom::getrandom(&mut nonce).unwrap();
    let tx = TransactionBuilder::new()
        .header(TransactionHeaderV1 {
            network_id: net().id,
            start_epoch_inclusive: Epoch::of(e),
            end_epoch_exclusive: Epoch::of(e + 10),
            nonce: u32::from_le_bytes(nonce),
            notary_public_key: k.public_key().into(),
            notary_is_signatory: true,
            tip_percentage: 0,
        })
        .manifest(manifest)
        .notarize(k)
        .build();
    let raw = tx.to_raw().unwrap();
    let hash = tx.prepare(&PreparationSettings::latest()).unwrap().transaction_intent_hash();
    let id = TransactionHashBech32Encoder::new(&net()).encode(&hash).unwrap();
    eprintln!("submitting {id} ({} bytes)", raw.as_slice().len());
    post("/transaction/submit", json!({"notarized_transaction_hex": hex::encode(raw.as_slice())}));
    let mut out = wait(&id);
    out["bytes"] = json!(raw.as_slice().len());
    out
}

pub fn wait(id: &str) -> Value {
    for _ in 0..350 {
        let s = post("/transaction/status", json!({"intent_hash": id}));
        let st = s["intent_status"].as_str().unwrap_or("").to_string();
        if st.contains("Rejected") || s["status"].as_str() == Some("Rejected") {
            return json!({"intent_hash": id, "status": "Rejected", "detail": st, "error": s["error_message"]});
        }
        if st.starts_with("Committed") {
            let d = post("/transaction/committed-details", json!({"intent_hash": id,
                "opt_ins": {"receipt_fee_summary": true, "receipt_output": true, "receipt_state_changes": true, "receipt_events": true}}));
            let t = &d["transaction"];
            let r = &t["receipt"];
            let fee = &r["fee_summary"];
            return json!({"intent_hash": id, "status": st, "fee_paid": t["fee_paid"],
                "state_version": t["state_version"], "confirmed_at": t["confirmed_at"],
                "execution_cost_units": fee["execution_cost_units_consumed"],
                "finalization_cost_units": fee["finalization_cost_units_consumed"],
                "xrd_storage": fee["xrd_total_storage_cost"],
                "error": r["error_message"], "output": r["output"],
                "new_entities": r["state_updates"]["new_global_entities"],
                "events": r["events"].as_array().map(|v| v.iter().map(|e| json!({"name": e["name"], "data": e["data"]})).collect::<Vec<_>>())});
        }
        thread::sleep(Duration::from_millis(700));
    }
    panic!("timeout waiting for {id}")
}

pub fn balance(addr: &str) -> String {
    let d = post("/state/entity/details", json!({"addresses": [addr], "aggregation_level": "Global"}));
    let xrd = well_known()["xrd"].as_str().unwrap().to_string();
    let items = &d["items"][0]["fungible_resources"]["items"];
    let v = items.as_array().into_iter().flatten().find(|i| i["resource_address"] == xrd.as_str()).map(|i| i["amount"].clone());
    v.and_then(|x| x.as_str().map(String::from)).unwrap_or_else(|| "0".into())
}
