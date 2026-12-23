//! Identity of the engine: the one copy of what `model_id` hashes besides the weights. The contract
//! (blueprints/decision-engine) and the off-ledger node (node/) both take it from here, so that they cannot drift
//! apart (before, `ENGINE` was copied by hand into node/src/model.rs).
//!
//! `model_id` = Blake2b-256(ENGINE || Blake2b-256 of each of the 42 blobs in canonical order): 24 half layers,
//! embedding, head, 16 chunks of WORD_CHUNK rows of the word table. It binds the weights, the formats and the split
//! plan, but **not** the code that runs them nor the lookup tables compiled into it ([`tables`]): two builds
//! with different code and the same ENGINE string give the same model_id. That is checked apart, by the hash of
//! the deployed package code and by a golden trace (node/golden, docs/decisions-proposed/ADR-006-fix.md).
use alloc::vec::Vec;

/// Engine version, formats and the split plan (attn_whole, kv_chunk, q_budget, q_base, ffn_chunk): the plan fixes
/// which states a request goes through, so it is part of model_id. Changing a byte changes every model_id.
pub const ENGINE: &[u8] = b"tinydecide-int 0.3 Q12 TDA1 TDF1 TDE1 TDW1 TDH2 TDS1 plan 108 288 28900 62 96";

/// Rows of the word table per ledger entry (and per hashed chunk) and number of chunks.
pub const WORD_CHUNK: usize = 1000;
pub const WORD_CHUNKS: usize = 16;
/// Blobs model_id hashes: 24 half layers, embedding, head, WORD_CHUNKS word chunks.
pub const BLOBS: usize = 24 + 2 + WORD_CHUNKS;
const _: () = assert!(WORD_CHUNK * WORD_CHUNKS == crate::embed::VOCAB);

/// What model_id hashes, given the 32-byte hashes of the blobs in canonical order.
pub fn model_id_preimage<H: AsRef<[u8]>>(hashes: &[H]) -> Vec<u8> {
    let mut b = ENGINE.to_vec();
    for h in hashes {
        b.extend_from_slice(h.as_ref());
    }
    b
}

/// The lookup tables compiled into the engine (name, bytes). Not in model_id today; reported by the node.
pub fn tables() -> [(&'static str, &'static [u8]); 2] {
    [("gelu.bin", &crate::nonlinear::GELU[..]), ("exp.bin", &crate::nonlinear::EXP[..])]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ENGINE names the plan the steps run.
    #[test]
    fn engine_names_the_plan() {
        let p = crate::step::PLAN;
        let want = alloc::format!("plan {} {} {} {} {}", p.attn_whole, p.kv_chunk, p.q_budget, p.q_base, p.ffn_chunk);
        assert!(core::str::from_utf8(ENGINE).unwrap().ends_with(&want));
    }

    #[test]
    fn preimage_is_engine_then_hashes() {
        let hs = [[1u8; 32], [2u8; 32]];
        let b = model_id_preimage(&hs);
        assert_eq!(&b[..ENGINE.len()], ENGINE);
        assert_eq!(b.len(), ENGINE.len() + 64);
        assert_eq!(tables()[0].1.len(), 8192);
    }
}
