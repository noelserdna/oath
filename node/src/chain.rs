//! DecisionEngine 0.5 on Stokenet, seen through the Gateway: the deployment file, the transaction stream of the
//! component (events in SBOR programmatic JSON) and the manifests of the fast mode.
use crate::encode::Encoded;
use crate::model::Answer;
use radix_common::prelude::*;
use radix_transactions::prelude::*;
use serde_json::{json, Value};
use std::{fs, path::PathBuf};
use stokenet::post;

pub fn state_path() -> PathBuf {
    // a bare name is looked up in deployments/, anything with a slash is a path
    let name = std::env::var("DEPLOY_STATE").unwrap_or_else(|_| "stokenet-v0.5.json".into());
    if name.contains('/') {
        return PathBuf::from(name);
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../deployments")).join(name)
}

pub fn load_state() -> Value {
    serde_json::from_str(&fs::read_to_string(state_path()).expect("no deployment: run node deploy")).unwrap()
}

pub fn save_state(v: &Value) {
    fs::write(state_path(), serde_json::to_string_pretty(v).unwrap()).unwrap();
}

fn dec() -> AddressBech32Decoder {
    AddressBech32Decoder::new(&stokenet::net())
}

pub fn component(s: &str) -> ComponentAddress {
    ComponentAddress::try_from_bech32(&dec(), s).expect("bad component address")
}

pub fn resource(s: &str) -> ResourceAddress {
    ResourceAddress::try_from_bech32(&dec(), s).expect("bad resource address")
}

// ------------------------------------------------------------------------------------------------ stream

pub struct Tx {
    pub state_version: u64,
    pub intent: String,
    pub confirmed_at: String,
    pub events: Vec<(String, Value)>,
}

/// Committed successful transactions that emitted events from `comp`, from `from` (state version) on, in order,
/// with only the events `comp` itself emitted: a transaction that touches the component can also carry events of
/// other components with the same names and fields, which must not count.
pub fn stream(comp: &str, from: u64) -> Vec<Tx> {
    let mut out = vec![];
    let mut body = json!({"from_ledger_state": {"state_version": from}, "order": "Asc", "limit_per_page": 100,
        "event_global_emitters_filter": [comp], "opt_ins": {"receipt_events": true}});
    loop {
        let r = post("/stream/transactions", body.clone());
        for it in r["items"].as_array().into_iter().flatten() {
            let rc = &it["receipt"];
            let ok = rc["status"].as_str().or(it["transaction_status"].as_str()) == Some("CommittedSuccess");
            if !ok {
                continue;
            }
            let events = rc["events"].as_array().into_iter().flatten()
                .filter(|e| e["emitter"]["entity"]["entity_address"].as_str() == Some(comp))
                .map(|e| (e["name"].as_str().unwrap_or("").to_string(), e["data"].clone())).collect();
            out.push(Tx {
                state_version: it["state_version"].as_u64().unwrap(),
                intent: it["intent_hash"].as_str().unwrap_or("").to_string(),
                confirmed_at: it["confirmed_at"].as_str().unwrap_or("").to_string(),
                events,
            });
        }
        match r["next_cursor"].as_str() {
            Some(c) => {
                body["cursor"] = json!(c);
                body["at_ledger_state"] = json!({"state_version": r["ledger_state"]["state_version"]});
            }
            None => return out,
        }
    }
}

/// Current ledger state version (to start following from now).
pub fn tip() -> u64 {
    post("/status/gateway-status", json!({}))["ledger_state"]["state_version"].as_u64().unwrap()
}

// ------------------------------------------------------------------------------------------------ events

pub fn fld<'a>(v: &'a Value, name: &str) -> Option<&'a Value> {
    v["fields"].as_array()?.iter().find(|f| f["field_name"] == name)
}

fn num<T: std::str::FromStr>(v: &Value) -> Option<T> {
    v["value"].as_str()?.parse().ok()
}

pub fn u64_of(v: &Value, name: &str) -> Option<u64> {
    num(fld(v, name)?)
}

fn nums<T: std::str::FromStr>(v: &Value) -> Option<Vec<T>> {
    v["elements"].as_array()?.iter().map(num).collect()
}

fn hash_of(v: &Value) -> Option<Hash> {
    let b = hex::decode(v["hex"].as_str()?).ok()?;
    Some(Hash(b.try_into().ok()?))
}

pub fn instant_of(v: &Value, name: &str) -> Option<i64> {
    num(fld(v, name)?)
}

pub fn decimal_of(v: &Value, name: &str) -> Option<String> {
    Some(fld(v, name)?["value"].as_str()?.to_string())
}

pub struct FastRequest {
    pub id: u64,
    pub input: Encoded,
    pub bond: String,
    pub respond_by: i64,
    /// The node it is assigned to, alone allowed to respond until `exclusive_until`.
    pub assigned: u64,
    pub exclusive_until: i64,
}

/// The input of a fast request, from its RequestCreated event (None for crank requests or a malformed event).
pub fn fast_request(v: &Value) -> Option<FastRequest> {
    if num::<u8>(fld(v, "mode")?)? != 1 {
        return None;
    }
    let input = Encoded {
        ids: nums(fld(v, "ids")?)?,
        pos: nums(fld(v, "pos")?)?,
        s: num(fld(v, "s")?)?,
        kind: num(fld(v, "kind")?)?,
        ans: num(fld(v, "ans")?)?,
        opts: nums(fld(v, "opts")?)?,
    };
    Some(FastRequest { id: u64_of(v, "request_id")?, input, bond: decimal_of(v, "bond")?, respond_by: instant_of(v, "deadline")?,
        assigned: u64_of(v, "assigned")?, exclusive_until: instant_of(v, "exclusive_until")? })
}

pub fn answer_of(v: &Value) -> Option<Answer> {
    let span = fld(v, "span")?;
    let span = if span["variant_name"] == "Some" {
        let t = &span["fields"][0]["fields"];
        Some((num(&t[0])?, num(&t[1])?))
    } else {
        None
    };
    Some(Answer { kind: num(fld(v, "kind")?)?, probs: nums(fld(v, "probs")?)?, pick: num(fld(v, "pick")?)?, span })
}

pub struct Response {
    pub request_id: u64,
    /// The responding node's badge id ("#1#").
    pub node: String,
    pub answer: Answer,
    pub hashes: Vec<Hash>,
    pub challenge_by: i64,
}

pub fn response_of(v: &Value) -> Option<Response> {
    Some(Response {
        request_id: u64_of(v, "request_id")?,
        node: fld(v, "node")?["value"].as_str()?.to_string(),
        answer: answer_of(fld(v, "answer")?)?,
        hashes: fld(v, "hashes")?["elements"].as_array()?.iter().map(hash_of).collect::<Option<Vec<_>>>()?,
        challenge_by: instant_of(v, "challenge_by")?,
    })
}

/// Submits and waits; a Gateway or network failure (the client panics) becomes an Err instead of ending the node.
pub fn try_submit(m: TransactionManifestV1, k: &Ed25519PrivateKey) -> Result<Value, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stokenet::submit(m, k))).map_err(|e| {
        e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into())
    })
}

// ------------------------------------------------------------------------------------------------ manifests

pub fn respond(acc: ComponentAddress, comp: ComponentAddress, nodes: ResourceAddress, node: u64, id: u64, a: &Answer, hashes: &[Hash], bond: Decimal) -> TransactionManifestV1 {
    // DecisionAnswer in the manifest: the same tuple (kind, probs, pick, span)
    let (a, hs) = ((a.kind, a.probs.clone(), a.pick, a.span), hashes.to_vec());
    ManifestBuilder::new()
        .lock_fee(acc, 30)
        .create_proof_from_account_of_non_fungibles(acc, nodes, [NonFungibleLocalId::integer(node)])
        .pop_from_auth_zone("p")
        .withdraw_from_account(acc, XRD, bond)
        .take_all_from_worktop(XRD, "b")
        .call_method_with_name_lookup(comp, "respond", |l| (l.proof("p"), id, a, hs, l.bucket("b")))
        .deposit_entire_worktop(acc)
        .build()
}

/// A call that only needs the node's badge as proof (leave, withdraw_stake).
pub fn node_call(acc: ComponentAddress, comp: ComponentAddress, nodes: ResourceAddress, node: u64, method: &str) -> TransactionManifestV1 {
    ManifestBuilder::new()
        .lock_fee(acc, 20)
        .create_proof_from_account_of_non_fungibles(acc, nodes, [NonFungibleLocalId::integer(node)])
        .pop_from_auth_zone("p")
        .call_method_with_name_lookup(comp, method, |l| (l.proof("p"),))
        .deposit_entire_worktop(acc)
        .build()
}

pub fn register(acc: ComponentAddress, comp: ComponentAddress, name: &str, stake: Decimal) -> TransactionManifestV1 {
    let name = name.to_string();
    ManifestBuilder::new()
        .lock_fee(acc, 20)
        .withdraw_from_account(acc, XRD, stake)
        .take_all_from_worktop(XRD, "s")
        .call_method_with_name_lookup(comp, "register", |l| (name, l.bucket("s")))
        .deposit_entire_worktop(acc)
        .build()
}

pub fn finalize(acc: ComponentAddress, comp: ComponentAddress, nodes: ResourceAddress, node: u64, id: u64) -> TransactionManifestV1 {
    ManifestBuilder::new()
        .lock_fee(acc, 20)
        .create_proof_from_account_of_non_fungibles(acc, nodes, [NonFungibleLocalId::integer(node)])
        .pop_from_auth_zone("p")
        .call_method_with_name_lookup(comp, "finalize", |l| (l.proof("p"), id))
        .deposit_entire_worktop(acc)
        .build()
}

pub fn challenge(acc: ComponentAddress, comp: ComponentAddress, id: u64, k: u16, hashes: &[Hash], state_in: Vec<u8>) -> TransactionManifestV1 {
    // archiving the transaction costs ~0.1 XRD per KB: up to ~40 XRD with the largest state
    let fee = 30 + state_in.len() / 8000;
    ManifestBuilder::new()
        .lock_fee(acc, fee)
        .call_method_with_name_lookup(comp, "challenge", |_| (id, k, hashes.to_vec(), state_in))
        .deposit_entire_worktop(acc)
        .build()
}

pub fn request_fast(acc: ComponentAddress, comp: ComponentAddress, e: &Encoded, text: &str, bond: Decimal, fee: Decimal) -> TransactionManifestV1 {
    let e = e.clone();
    let text = text.chars().take(2000).collect::<String>();
    ManifestBuilder::new()
        .lock_fee(acc, 20)
        .withdraw_from_account(acc, XRD, fee)
        .take_all_from_worktop(XRD, "d")
        .call_method_with_name_lookup(comp, "request_fast", |l| (e.ids, e.pos, e.s, e.kind, e.ans, e.opts, text, bond, l.bucket("d")))
        .deposit_entire_worktop(acc)
        .build()
}

pub fn refund(acc: ComponentAddress, comp: ComponentAddress, tickets: ResourceAddress, id: u64) -> TransactionManifestV1 {
    ManifestBuilder::new()
        .lock_fee(acc, 20)
        .withdraw_non_fungible_from_account(acc, NonFungibleGlobalId::new(tickets, NonFungibleLocalId::integer(id)))
        .take_all_from_worktop(tickets, "t")
        .call_method_with_name_lookup(comp, "refund", |l| (l.bucket("t"),))
        .deposit_entire_worktop(acc)
        .build()
}
