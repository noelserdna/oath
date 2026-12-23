//! Identity of what the node checks against: model_id binds the weights, ENGINE and the plan, but not
//! the code the contract runs nor the tables compiled into it. Before serving or watching, the node checks:
//!   1. model_id of the deployment = model_id of the local weights (as before);
//!   2. the golden trace (node/golden/trace.json) with this build, bit for bit (crate::golden);
//!   3. the component's package, read from the Gateway, is the one of the deployment file, and the Blake2b-256 of
//!      its WASM code (computed here from the bytes, and equal to the CodeHash the engine stores) is the one listed
//!      for that package in node/code-identity.json (from the reproducible build, tools/repro-build,
//!      docs/reproducible-build.md).
//! Any failure stops the node: a node that runs other code than the contract would sign false answers.
use crate::golden;
use crate::model::Model;
use radix_common::crypto::blake2b_256_hash;
use serde_json::{json, Value};
use std::fs;

pub fn code_identity_path() -> String {
    format!("{}/code-identity.json", env!("CARGO_MANIFEST_DIR"))
}

/// The expected code hash of a package, from node/code-identity.json.
pub fn expected_code(package: &str) -> Result<String, String> {
    let ci: Value = serde_json::from_str(&fs::read_to_string(code_identity_path()).map_err(|e| format!("{}: {e}", code_identity_path()))?)
        .map_err(|e| format!("code-identity.json: {e}"))?;
    if let Some(why) = ci["known_bad"][package].as_str() {
        return Err(format!("package {package} is listed as known bad: {why}"));
    }
    ci["packages"][package]["code_hash"].as_str().map(String::from)
        .ok_or_else(|| format!("package {package} is not in node/code-identity.json: rebuild it with tools/repro-build and add it"))
}

/// The deployed code of the deployment's component: package address (from the component's details) and the
/// Blake2b-256 of the package's code, computed from the bytes the Gateway returns.
pub fn deployed_code(component: &str) -> Result<(String, String, usize), String> {
    let d = stokenet::post("/state/entity/details", json!({"addresses": [component]}));
    let pkg = d["items"][0]["details"]["package_address"].as_str().ok_or_else(|| format!("no package_address for {component}: {d}"))?.to_string();
    let p = stokenet::post("/state/entity/details", json!({"addresses": [pkg]}));
    let det = &p["items"][0]["details"];
    let codes = det["codes"]["items"].as_array().ok_or_else(|| format!("no codes for {pkg}"))?;
    if codes.len() != 1 {
        return Err(format!("package {pkg} has {} codes (want 1)", codes.len()));
    }
    let c = &codes[0];
    let code = hex::decode(c["code_hex"].as_str().ok_or("no code_hex")?).map_err(|e| format!("code_hex: {e}"))?;
    let h = blake2b_256_hash(&code).to_string();
    if c["code_hash_hex"].as_str() != Some(h.as_str()) {
        return Err(format!("the Gateway's code_hash_hex {} is not the hash of the code it returns ({h})", c["code_hash_hex"]));
    }
    Ok((pkg, h, code.len()))
}

/// Check 3: the deployed package is the deployment file's and its code is the expected one.
pub fn check_code(st: &Value) -> Result<Value, String> {
    let comp = st["component"].as_str().ok_or("deployment without component")?;
    let (pkg, h, len) = deployed_code(comp)?;
    if st["package"].as_str() != Some(pkg.as_str()) {
        return Err(format!("component {comp} runs package {pkg}, the deployment file says {}", st["package"]));
    }
    let want = expected_code(&pkg)?;
    if want != h {
        return Err(format!("package {pkg} code hash {h} is not the expected {want} (node/code-identity.json)"));
    }
    Ok(json!({"package": pkg, "code_hash": h, "code_len": len}))
}

/// All three checks; Ok(report) or the first failure. SKIP_CODE_CHECK=1 skips only check 3 (offline use, never for
/// serve/watch on a real deployment).
pub fn check_all(st: &Value, m: &Model, enc: Option<&crate::encode::Encoder>) -> Result<Value, String> {
    let mine = m.model_id().to_string();
    if st["model_id"].as_str() != Some(mine.as_str()) {
        return Err(format!("the deployment's model_id {} is not the local model's {mine}", st["model_id"]));
    }
    let t0 = std::time::Instant::now();
    let (n, steps) = golden::verify(m, enc)?;
    let golden_ms = t0.elapsed().as_millis();
    let code = if std::env::var("SKIP_CODE_CHECK").as_deref() == Ok("1") { json!("skipped (SKIP_CODE_CHECK=1)") } else { check_code(st)? };
    let gold = fs::read(golden::path()).map(|b| blake2b_256_hash(&b).to_string()).unwrap_or_default();
    Ok(json!({"model_id": mine, "golden": {"requests": n, "steps": steps, "ms": golden_ms, "file_hash": gold}, "code": code}))
}
