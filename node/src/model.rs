//! The integer model off ledger: the same blobs the contract holds (models/int12) and the same `tinydecide-int`
//! code it runs, natively. A trace is the canonical state after every step and the answer; their Blake2b-256
//! hashes are what the contract publishes in crank mode and what a node commits to in fast mode.
use crate::encode::Encoded;
use radix_common::crypto::{blake2b_256_hash, Hash};
use std::fs;
use tinydecide_int::identity::{model_id_preimage, WORD_CHUNK, WORD_CHUNKS};
use tinydecide_int::{embed, head, step, Q12};

pub struct Model {
    halves: Vec<Vec<u8>>,
    emb: Vec<u8>,
    word: Vec<u8>,
    head: Vec<u8>,
}

/// The answer as the contract stores it (`DecisionAnswer`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub kind: u8,
    pub probs: Vec<u32>,
    pub pick: u32,
    pub span: Option<(u16, u16)>,
}

pub struct Trace {
    /// Encoded state after steps 0..steps-2 (the last step, the answer, reads the last of them).
    pub states: Vec<Vec<u8>>,
    pub hashes: Vec<Hash>,
    pub answer: Answer,
}

impl Trace {
    /// Transactions the request takes in crank mode (embedding, pieces, answer).
    pub fn steps(&self) -> usize {
        self.states.len() + 1
    }
}

fn rd(dir: &str, n: &str) -> Vec<u8> {
    fs::read(format!("{dir}/{n}")).unwrap_or_else(|_| panic!("missing {dir}/{n}"))
}

impl Model {
    pub fn load(dir: &str) -> Model {
        let halves = (0..12).flat_map(|l| [rd(dir, &format!("attn{l}.bin")), rd(dir, &format!("ffn{l}.bin"))]).collect();
        Model { halves, emb: rd(dir, "embed.bin"), word: rd(dir, "word.bin"), head: rd(dir, "head.bin") }
    }

    /// model_id as `seal` computes it: Blake2b-256(ENGINE || hashes of the 24 halves, embedding, head, 16 word chunks),
    /// with ENGINE and the layout from `tinydecide_int::identity` (the contract's own copy).
    pub fn model_id(&self) -> Hash {
        let mut hs: Vec<Hash> = self.halves.iter().map(blake2b_256_hash).collect();
        hs.push(blake2b_256_hash(&self.emb));
        hs.push(blake2b_256_hash(&self.head));
        let rows = &self.word[8..];
        for c in 0..WORD_CHUNKS {
            hs.push(blake2b_256_hash(&rows[c * WORD_CHUNK * embed::ROW..(c + 1) * WORD_CHUNK * embed::ROW]));
        }
        blake2b_256_hash(model_id_preimage(&hs))
    }

    #[cfg(test)]
    pub fn flip_byte_for_test(&mut self) {
        let n = self.halves[3].len();
        self.halves[3][n - 1] ^= 1;
    }

    pub fn trace(&self, r: &Encoded) -> Result<Trace, String> {
        let e = |x: tinydecide_int::step::StepError| format!("{x:?}");
        let mut st = embed::embed::<Q12>(&self.emb, &embed::WordBlob(&self.word), &r.ids, &r.pos, r.s as usize).map_err(e)?;
        let mut states = vec![st.encode()];
        while st.step < step::STEPS {
            step::piece_step::<Q12>(&self.halves[st.step as usize], &mut st).map_err(e)?;
            states.push(st.encode());
        }
        let kind = [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][r.kind as usize];
        let opts: Vec<usize> = r.opts.iter().map(|&j| j as usize).collect();
        let a = head::answer(&self.head, &st, kind, r.ans as usize, &opts).map_err(e)?;
        let answer = Answer { kind: r.kind, probs: a.probs, pick: a.pick as u32, span: a.span.map(|[b, e]| (b, e)) };
        let hashes = states.iter().map(blake2b_256_hash).collect();
        Ok(Trace { states, hashes, answer })
    }
}
