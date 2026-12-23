//! DecisionEngine: TinyDecide inference inside the ledger, one step per transaction ("crank").
//!
//! - The owner uploads the integer weights once (24 half layers, embedding, answer head, 16 chunks of the
//!   word table). Every blob is checked when it is accepted and hashed; `seal` checks the word table
//!   against the embedding, fixes `model_id` (in the component metadata, locked) and closes the upload for
//!   good.
//! - `request` stores the tokens of one question and a deposit of embed_fee + (steps - 1) * step_fee XRD and
//!   hands back a ticket NFT. The number of steps is a function of the request length t only
//!   (`step::PLAN`): 26 (embedding, 24 half layers, answer) up to t = 96, more for longer requests, whose
//!   half layers run in pieces. What cannot fit (too many tokens, bad indices) is refused before any
//!   computation. The request also sizes the ledger entries its state needs, so their storage is paid by
//!   who asks, not by who cranks.
//! - `step` can be called by anyone: it runs the next step of the request (embedding, a piece of a half
//!   layer, answer), pays the caller a fixed fee from the deposit (embed_fee for the embedding, step_fee for
//!   the rest) and publishes the state hash. The caller computes nothing and chooses nothing: the step
//!   comes from the stored state.
//! - `refund` gives the rest of the deposit back to the ticket holder after the deadline when the request
//!   did not finish.
//!
//!
//! Fast mode (version 0.4, ADR 015; open registration in 0.5, ADR 016): `request_fast` pays `node_fee` and names the
//! bond it wants; anyone can `register` a node by locking `min_stake` (soulbound badge), and requests are assigned in
//! turn to the active nodes (the assigned node alone may answer for `assign_secs`, then any active node). A node
//! answers off ledger with `respond`, committing to the hashes of every intermediate state, and
//! locks the bond. Until `challenge_by` anyone can `challenge` one step: the contract runs that step alone (the state
//! before it comes as an argument and must match the committed hash) and, if the node's next hash or answer is
//! wrong, the response is rejected: half the bond to the challenger, the rest and the fee back to the requester (by
//! its ticket); the lying node loses its stake for good (locked in `slashed`) and is out. A challenge of a true
//! response fails and changes nothing. A node can `leave` and, after a window with no open responses,
//! `withdraw_stake`. After the window, `finalize` pays the node.
//! `result` returns only firm answers: a finished crank, or a response whose window passed unchallenged.
//!
//! Probabilities are integers in Q16 (65536 = 1). There is no Decimal in the inference, only in the fees.
// The blueprint macro generates the call stubs of `request`, which takes one argument per field of the question.
#![allow(clippy::too_many_arguments)]
use scrypto::prelude::*;
use tinydecide_int::{embed, head, state, state::State, step, step::PLAN, Q12};

/// Largest request (message plus question tokens) accepted: the model's own maximum, the state token, 127
/// message tokens and a question of 192. With the pieces of `step::PLAN` no step goes over ~80 M execution
/// units of the 100 M of one transaction (tests/engine.rs, docs/bench-results.md §10).
pub const T_MAX: usize = state::MAX_T;
/// Message part ([CLS] + 127 tokens) and question part the model reads (MAX_MSG + MAX_QUESTION = T_MAX).
pub const MAX_MSG: usize = 128;
pub const MAX_QUESTION: usize = 192;
const _: () = assert!(MAX_MSG + MAX_QUESTION == T_MAX);

/// Transactions of a request of t tokens: embedding, the pieces of the 24 half layers, answer.
pub fn steps(t: usize) -> u16 {
    PLAN.steps(t)
}
/// Rows of the word table per ledger entry and number of entries.
pub const WORD_CHUNK: usize = 1000;
pub const WORD_CHUNKS: u32 = 16;
/// Blob indices: 0..24 half layers (2l attention, 2l + 1 feed-forward), 24 embedding, 25 head,
/// 26..42 word table chunks. model_id = Blake2b-256(ENGINE || hash of blob 0 || ... || hash of blob 41).
pub const EMBED: u32 = 24;
pub const HEAD: u32 = 25;
pub const BLOBS: usize = 42;
/// Engine version, formats and split plan, part of model_id: the one copy is in tinydecide_int::identity (node/ too).
pub use tinydecide_int::identity::ENGINE; // (3 lines, as the old literal: panic locations below keep their line numbers)
const _: () = assert!(WORD_CHUNK == tinydecide_int::identity::WORD_CHUNK && WORD_CHUNKS as usize == tinydecide_int::identity::WORD_CHUNKS && BLOBS == tinydecide_int::identity::BLOBS);

/// What model_id hashes: ENGINE and the hashes of the 42 blobs in canonical order (off ledger, Blake2b-256
/// of this gives the same id).
pub fn model_id_preimage(hashes: &[Hash]) -> Vec<u8> {
    let mut b = ENGINE.to_vec();
    for h in hashes {
        b.extend_from_slice(h.as_slice());
    }
    b
}

/// The word rows one request needs.
struct Gathered(BTreeMap<usize, Vec<u8>>);
impl embed::Words for Gathered {
    fn row(&self, id: usize) -> Option<&[u8]> {
        self.0.get(&id).map(|v| &v[..])
    }
}

#[derive(ScryptoSbor, NonFungibleData)]
pub struct Ticket {
    pub request_id: u64,
}

/// Badge of a registered node (soulbound: it cannot leave the account that registered).
#[derive(ScryptoSbor, NonFungibleData)]
pub struct NodeBadge {
    pub name: String,
}

/// Fast request: Open (waiting for a node) -> Responded (in its challenge window, then firm) -> Paid (node paid);
/// Open past `respond_by` or Rejected (a challenge won) -> Refunded (by the ticket).
#[derive(ScryptoSbor, Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastStatus {
    Open,
    Responded,
    Rejected,
    Paid,
    Refunded,
}

#[derive(ScryptoSbor, Clone, Debug)]
pub struct Fast {
    pub status: FastStatus,
    /// node_fee paid by the requester, and the bond it asks a node to lock.
    pub fee: Decimal,
    pub bond: Decimal,
    pub respond_by: Instant,
    pub node: Option<NonFungibleLocalId>,
    pub answer: Option<DecisionAnswer>,
    /// Blake2b-256 of the committed state hashes, concatenated (the list itself is in ResponseSubmitted).
    pub root: Option<Hash>,
    pub challenge_by: Option<Instant>,
    /// The node the request was assigned to, alone allowed to respond until `exclusive_until`.
    pub assigned: u64,
    pub exclusive_until: Instant,
    /// What the ticket can take back after a rejection: the fee and the half of the bond not paid to the challenger.
    pub credit: Decimal,
}

/// A registered node: its stake, whether it may respond, responses not yet paid or rejected, and when it may take its
/// stake back after leaving.
#[derive(ScryptoSbor, Clone, Debug)]
pub struct NodeInfo {
    pub name: String,
    pub stake: Decimal,
    pub active: bool,
    pub slashed: bool,
    pub open: u32,
    pub leave_after: Option<Instant>,
}

/// Blake2b-256 of the hashes concatenated: what a response commits to.
pub fn trace_root(hashes: &[Hash]) -> Hash {
    let mut b = Vec::with_capacity(32 * hashes.len());
    for h in hashes {
        b.extend_from_slice(&h.0);
    }
    CryptoUtils::blake2b_256_hash(b)
}

/// kind: 0 noul, 1 choice, 2 score, 3 span. probs in Q16: noul [no, yes], choice/score one per option,
/// span [P(present), P(this span)] with `span` = (first, last) message token (0 = first after the marker).
#[derive(ScryptoSbor, Clone, Debug, PartialEq, Eq)]
pub struct DecisionAnswer {
    pub kind: u8,
    pub probs: Vec<u32>,
    pub pick: u32,
    pub span: Option<(u16, u16)>,
}

#[derive(ScryptoSbor, Clone)]
pub struct Request {
    pub ids: Vec<u16>,
    pub pos: Vec<u16>,
    pub s: u16,
    pub kind: u8,
    pub ans: u16,
    pub opts: Vec<u16>,
    /// Steps done (0..=steps).
    pub step: u16,
    pub steps: u16,
    pub slot: u32,
    pub deadline: Instant,
    pub remaining: Decimal,
    pub refunded: bool,
    /// Fast mode: no slot, no steps; its life is in `fast`.
    pub fast: bool,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct ModelSealed {
    pub model_id: Hash,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct RequestCreated {
    pub request_id: u64,
    pub t: u16,
    pub kind: u8,
    /// Transactions the inference takes (embedding, pieces, answer).
    pub steps: u16,
    /// Crank: until when steps run. Fast: until when a node can respond.
    pub deadline: Instant,
    /// The readable text, for people only: the contract never reads it.
    pub text: String,
    /// 0 crank, 1 fast. The whole input, so that a node needs nothing but the event.
    pub mode: u8,
    pub ids: Vec<u16>,
    pub pos: Vec<u16>,
    pub s: u16,
    pub ans: u16,
    pub opts: Vec<u16>,
    /// Fast: the bond a response must lock (0 in crank mode).
    pub bond: Decimal,
    /// Fast: the node it is assigned to (0 in crank mode), alone allowed to respond until `exclusive_until`.
    pub assigned: u64,
    pub exclusive_until: Instant,
}

/// A node's answer to a fast request: `hashes[k]` is the state after step k (0..steps-1, without the answer step).
#[derive(ScryptoSbor, ScryptoEvent)]
pub struct ResponseSubmitted {
    pub request_id: u64,
    pub node: NonFungibleLocalId,
    pub answer: DecisionAnswer,
    pub hashes: Vec<Hash>,
    pub challenge_by: Instant,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct NodeRegistered {
    pub node: u64,
    pub name: String,
    pub stake: Decimal,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct NodeLeft {
    pub node: u64,
}

/// A node caught lying (a challenge won): its stake is locked for good and it no longer gets requests.
#[derive(ScryptoSbor, ScryptoEvent)]
pub struct NodeSlashed {
    pub node: u64,
    pub request_id: u64,
    pub stake: Decimal,
}

/// A challenge of step `step` won: the response is void.
#[derive(ScryptoSbor, ScryptoEvent)]
pub struct ResponseRejected {
    pub request_id: u64,
    pub step: u16,
    pub reward: Decimal,
}

/// step: 0 embedding, 1..steps - 1 pieces of half layers, steps - 1 answer. state_hash: Blake2b-256 of the
/// encoded state after the step (for the answer, of the final state it read).
#[derive(ScryptoSbor, ScryptoEvent)]
pub struct StepExecuted {
    pub request_id: u64,
    pub step: u16,
    pub state_hash: Hash,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct DecisionReady {
    pub request_id: u64,
    pub model_id: Hash,
    pub answer: DecisionAnswer,
}

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct Refunded {
    pub request_id: u64,
    pub amount: Decimal,
}

fn kind_of(k: u8) -> head::Kind {
    [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][k as usize]
}

#[blueprint]
#[events(ModelSealed, RequestCreated, StepExecuted, DecisionReady, Refunded, ResponseSubmitted, ResponseRejected, NodeRegistered, NodeLeft, NodeSlashed)]
mod decision_engine {
    enable_method_auth! {
        methods {
            put_half => restrict_to: [OWNER];
            put_embed => restrict_to: [OWNER];
            put_head => restrict_to: [OWNER];
            put_words => restrict_to: [OWNER];
            seal => restrict_to: [OWNER];
            set_fast => restrict_to: [OWNER];
            register => PUBLIC;
            leave => PUBLIC;
            withdraw_stake => PUBLIC;
            node_info => PUBLIC;
            active_nodes => PUBLIC;
            request => PUBLIC;
            request_fast => PUBLIC;
            respond => PUBLIC;
            challenge => PUBLIC;
            finalize => PUBLIC;
            fast_status => PUBLIC;
            fast_config => PUBLIC;
            step => PUBLIC;
            refund => PUBLIC;
            result => PUBLIC;
            status => PUBLIC;
            model => PUBLIC;
            deposit => PUBLIC;
        }
    }

    struct DecisionEngine {
        /// 0..24 half layers, 24 embedding, 25 head.
        weights: KeyValueStore<u32, Vec<u8>>,
        /// Word table chunks (rows only, no header).
        words: KeyValueStore<u32, Vec<u8>>,
        hashes: Vec<Option<Hash>>,
        word_max: Vec<i64>,
        model_id: Option<Hash>,
        embed_fee: Decimal,
        step_fee: Decimal,
        ttl_seconds: i64,
        tickets: NonFungibleResourceManager,
        fees: Vault,
        requests: KeyValueStore<u64, Request>,
        results: KeyValueStore<u64, DecisionAnswer>,
        /// Inference states by slot; the slots of finished requests are reused.
        states: KeyValueStore<u32, Vec<u8>>,
        /// Keys and values of a split attention half in progress, by slot (the end of the canonical state).
        scratch: KeyValueStore<u32, Vec<u8>>,
        /// Bytes of the states and scratch entries of each slot, as last sized.
        sizes: Vec<(u32, u32)>,
        free: Vec<u32>,
        next_slot: u32,
        next_id: u64,
        // fast mode
        fast: KeyValueStore<u64, Fast>,
        nodes: NonFungibleResourceManager,
        next_node: u64,
        node_info: KeyValueStore<u64, NodeInfo>,
        active: Vec<u64>,
        stakes: Vault,
        /// Stakes of nodes caught lying: no method takes from this vault.
        slashed: Vault,
        min_stake: Decimal,
        assign_secs: i64,
        bonds: Vault,
        node_fee: Decimal,
        min_bond: Decimal,
        respond_secs: i64,
        window_secs: i64,
    }

    impl DecisionEngine {
        /// XRD paid to the caller of the embedding step and of each other step; time a request has to finish.
        pub fn instantiate(embed_fee: Decimal, step_fee: Decimal, ttl_seconds: i64) -> (Global<DecisionEngine>, FungibleBucket) {
            assert!(embed_fee > Decimal::ZERO && step_fee > Decimal::ZERO && ttl_seconds > 0, "bad configuration");
            let (reservation, me) = Runtime::allocate_component_address(DecisionEngine::blueprint_id());
            let badge = ResourceBuilder::new_fungible(OwnerRole::None)
                .divisibility(DIVISIBILITY_NONE)
                .metadata(metadata! { init { "name" => "DecisionEngine owner", locked; } })
                .mint_initial_supply(1);
            let tickets = ResourceBuilder::new_integer_non_fungible::<Ticket>(OwnerRole::None)
                .metadata(metadata! { init { "name" => "DecisionEngine request ticket", locked; } })
                .mint_roles(mint_roles! { minter => rule!(require(global_caller(me))); minter_updater => rule!(deny_all); })
                .burn_roles(burn_roles! { burner => rule!(require(global_caller(me))); burner_updater => rule!(deny_all); })
                .create_with_no_initial_supply();
            let nodes = ResourceBuilder::new_integer_non_fungible::<NodeBadge>(OwnerRole::None)
                .metadata(metadata! { init { "name" => "DecisionEngine node", locked; } })
                .mint_roles(mint_roles! { minter => rule!(require(global_caller(me))); minter_updater => rule!(deny_all); })
                .withdraw_roles(withdraw_roles! { withdrawer => rule!(deny_all); withdrawer_updater => rule!(deny_all); })
                .create_with_no_initial_supply();
            let c = Self {
                weights: KeyValueStore::new(),
                words: KeyValueStore::new(),
                hashes: vec![None; BLOBS],
                word_max: vec![0; WORD_CHUNKS as usize],
                model_id: None,
                embed_fee,
                step_fee,
                ttl_seconds,
                tickets,
                fees: Vault::new(XRD),
                requests: KeyValueStore::new(),
                results: KeyValueStore::new(),
                states: KeyValueStore::new(),
                scratch: KeyValueStore::new(),
                sizes: vec![],
                free: vec![],
                next_slot: 0,
                next_id: 0,
                fast: KeyValueStore::new(),
                nodes,
                next_node: 0,
                node_info: KeyValueStore::new(),
                active: vec![],
                stakes: Vault::new(XRD),
                slashed: Vault::new(XRD),
                min_stake: Decimal::ZERO,
                assign_secs: 0,
                bonds: Vault::new(XRD),
                node_fee: Decimal::ZERO,
                min_bond: Decimal::ZERO,
                respond_secs: 0,
                window_secs: 0,
            }
            .instantiate()
            .prepare_to_globalize(OwnerRole::Fixed(rule!(require(badge.resource_address()))))
            .metadata(metadata! {
                roles {
                    metadata_setter => rule!(require(global_caller(me)));
                    metadata_setter_updater => rule!(deny_all);
                    metadata_locker => rule!(require(global_caller(me)));
                    metadata_locker_updater => rule!(deny_all);
                },
                init {
                    "name" => "TinyDecide DecisionEngine", locked;
                    "engine" => String::from_utf8(ENGINE.to_vec()).unwrap(), locked;
                }
            })
            .with_address(reservation)
            .globalize();
            (c, badge)
        }

        fn open(&self) {
            assert!(self.model_id.is_none(), "model sealed");
        }

        fn keep(&mut self, index: u32, key: u32, blob: Vec<u8>) {
            self.hashes[index as usize] = Some(CryptoUtils::blake2b_256_hash(&blob));
            if index < 26 {
                self.weights.insert(key, blob);
            } else {
                self.words.insert(key, blob);
            }
        }

        /// Half layer i (0..24): attention of layer i / 2 when i is even, feed-forward when odd.
        pub fn put_half(&mut self, i: u32, blob: Vec<u8>) {
            self.open();
            assert!(i < 24 && blob.len() > 5 && blob[5] as u32 == i / 2, "wrong half layer");
            let ok = if i.is_multiple_of(2) { step::validate_attn::<Q12>(&blob) } else { step::validate_ffn::<Q12>(&blob) };
            ok.expect("half layer refused");
            self.keep(i, i, blob);
        }

        /// Structure only; the bounds that involve the word table are checked by `seal`.
        pub fn put_embed(&mut self, blob: Vec<u8>) {
            self.open();
            embed::validate_embed_rows::<Q12>(&blob, 0).expect("embedding refused");
            self.keep(EMBED, EMBED, blob);
        }

        pub fn put_head(&mut self, blob: Vec<u8>) {
            self.open();
            head::validate_head(&blob).expect("head refused");
            self.keep(HEAD, HEAD, blob);
        }

        /// Word table rows c * WORD_CHUNK .. (c + 1) * WORD_CHUNK (without the blob header).
        pub fn put_words(&mut self, c: u32, rows: Vec<u8>) {
            self.open();
            assert!(c < WORD_CHUNKS && rows.len() == WORD_CHUNK * embed::ROW, "wrong word chunk");
            self.word_max[c as usize] = embed::word_rows_max(&rows).unwrap();
            self.keep(26 + c, c, rows);
        }

        /// Checks that everything is there and consistent, fixes model_id and closes the upload.
        pub fn seal(&mut self) -> Hash {
            self.open();
            let hashes: Vec<Hash> = self.hashes.iter().map(|h| h.expect("missing weights")).collect();
            {
                let e = self.weights.get(&EMBED).unwrap();
                let max_wm = *self.word_max.iter().max().unwrap();
                embed::validate_embed_rows::<Q12>(&e, max_wm).expect("embedding and word table out of bounds");
            }
            let id = CryptoUtils::blake2b_256_hash(model_id_preimage(&hashes));
            self.model_id = Some(id);
            let me = Runtime::global_component();
            me.set_metadata("model_id", id.to_string());
            me.lock_metadata("model_id");
            Runtime::emit_event(ModelSealed { model_id: id });
            id
        }

        /// One question about one message, already tokenized off ledger (see tools/run_int.py `pack`):
        /// ids/pos of the t tokens, the first s of them the message (with the state marker); ans is the
        /// answer token, opts the option tokens (choice, score). The deposit must hold `deposit(t)` XRD; the
        /// rest comes back with the ticket.
        pub fn request(&mut self, ids: Vec<u16>, pos: Vec<u16>, s: u16, kind: u8, ans: u16, opts: Vec<u16>, text: String, mut deposit: Bucket) -> (NonFungibleBucket, Bucket) {
            let t = Self::check_input(self.model_id, &ids, &pos, s, kind, ans, &opts, &text);
            let (steps, need) = self.deposit(t as u16);
            assert!(deposit.resource_address() == XRD && deposit.amount() >= need, "deposit too small");
            self.fees.put(deposit.take(need));

            let id = self.next_id;
            self.next_id += 1;
            let slot = match self.free.pop() {
                Some(x) => x,
                None => {
                    self.next_slot += 1;
                    self.sizes.push((0, 0));
                    self.next_slot - 1
                }
            };
            // Size the entries now: a write that grows an entry pays storage, and that is for who asks. The
            // steps then rewrite them at exactly these sizes.
            let (main, kv) = (state::main_len(t) as u32, state::kv_len(t) as u32);
            let (had_main, had_kv) = self.sizes[slot as usize];
            if had_main < main {
                self.states.insert(slot, vec![0u8; main as usize]);
            }
            let split = PLAN.attn(t).is_some();
            if split && had_kv < kv {
                self.scratch.insert(slot, vec![0u8; kv as usize]);
            }
            self.sizes[slot as usize] = (main, if split { kv } else { had_kv });
            let deadline = Clock::current_time_rounded_to_seconds().add_seconds(self.ttl_seconds).unwrap();
            Runtime::emit_event(RequestCreated { request_id: id, t: t as u16, kind, steps, deadline, text, mode: 0,
                ids: ids.clone(), pos: pos.clone(), s, ans, opts: opts.clone(), bond: Decimal::ZERO, assigned: 0, exclusive_until: deadline });
            self.requests.insert(id, Request { ids, pos, s, kind, ans, opts, step: 0, steps, slot, deadline, remaining: need, refunded: false, fast: false });
            let ticket = self.tickets.mint_non_fungible(&NonFungibleLocalId::integer(id), Ticket { request_id: id });
            (ticket, deposit)
        }

        /// Everything `request` refuses before any computation; returns t.
        fn check_input(model_id: Option<Hash>, ids: &[u16], pos: &[u16], s: u16, kind: u8, ans: u16, opts: &[u16], text: &str) -> usize {
            assert!(model_id.is_some(), "model not sealed");
            let t = ids.len();
            assert!(t <= T_MAX, "request too long");
            // The model reads at most 128 message tokens ([CLS] + 127) and 192 question tokens.
            assert!(pos.len() == t && s >= 1 && (s as usize) < t && s as usize <= MAX_MSG && t - s as usize <= MAX_QUESTION, "bad layout");
            assert!(ids.iter().all(|&i| (i as usize) < embed::VOCAB), "bad token");
            assert!(pos.iter().all(|&p| (p as usize) < embed::MAX_POS), "bad position");
            let inq = |j: u16| j >= s && (j as usize) < t;
            assert!(kind <= 3 && inq(ans) && opts.iter().all(|&j| inq(j)), "bad question");
            let n = opts.len();
            assert!(if kind == 0 || kind == 3 { n == 0 } else { (2..=head::MAX_OPTS).contains(&n) }, "bad options");
            assert!(text.len() <= 2048, "text too long");
            t
        }

        /// The embedding of a request (step 0), encoded.
        fn embed_state(&self, r: &Request) -> Vec<u8> {
            let mut rows = Gathered(BTreeMap::new());
            let chunks: BTreeSet<u32> = r.ids.iter().map(|&i| i as u32 / WORD_CHUNK as u32).collect();
            for c in chunks {
                let data = self.words.get(&c).unwrap();
                for &i in r.ids.iter().filter(|&&i| i as u32 / WORD_CHUNK as u32 == c) {
                    let o = (i as usize % WORD_CHUNK) * embed::ROW;
                    rows.0.insert(i as usize, data[o..o + embed::ROW].to_vec());
                }
            }
            let p = self.weights.get(&EMBED).unwrap();
            embed::embed::<Q12>(&p, &rows, &r.ids, &r.pos, r.s as usize).expect("embedding refused").encode()
        }

        fn answer_of(&self, r: &Request, st: &State) -> DecisionAnswer {
            let p = self.weights.get(&HEAD).unwrap();
            let opts: Vec<usize> = r.opts.iter().map(|&j| j as usize).collect();
            let a = head::answer(&p, st, kind_of(r.kind), r.ans as usize, &opts).expect("answer refused");
            DecisionAnswer { kind: r.kind, probs: a.probs, pick: a.pick as u32, span: a.span.map(|[b, e]| (b, e)) }
        }

        // ------------------------------------------------------------------------------------------ fast mode

        /// Fast-mode parameters; only before `seal`, so they are fixed with the model.
        pub fn set_fast(&mut self, node_fee: Decimal, min_bond: Decimal, respond_secs: i64, window_secs: i64, min_stake: Decimal, assign_secs: i64) {
            self.open();
            assert!(node_fee > Decimal::ZERO && min_bond > Decimal::ZERO && respond_secs > 0 && window_secs > 0
                && min_stake > Decimal::ZERO && assign_secs > 0 && assign_secs < respond_secs, "bad configuration");
            (self.node_fee, self.min_bond, self.respond_secs, self.window_secs) = (node_fee, min_bond, respond_secs, window_secs);
            (self.min_stake, self.assign_secs) = (min_stake, assign_secs);
        }

        /// Anyone: locks `min_stake` and gets a node badge (soulbound) and the change back.
        pub fn register(&mut self, name: String, mut stake: Bucket) -> (NonFungibleBucket, Bucket) {
            assert!(self.window_secs > 0, "fast mode off");
            assert!(name.len() <= 64, "name too long");
            assert!(stake.resource_address() == XRD && stake.amount() >= self.min_stake, "stake too small");
            let amount = self.min_stake;
            self.stakes.put(stake.take(amount));
            self.next_node += 1;
            let id = self.next_node;
            self.node_info.insert(id, NodeInfo { name: name.clone(), stake: amount, active: true, slashed: false, open: 0, leave_after: None });
            self.active.push(id);
            Runtime::emit_event(NodeRegistered { node: id, name: name.clone(), stake: amount });
            (self.nodes.mint_non_fungible(&NonFungibleLocalId::integer(id), NodeBadge { name }), stake)
        }

        fn node_of(&self, node: Proof) -> u64 {
            match node.check_with_message(self.nodes.address(), "not a node").as_non_fungible().non_fungible_local_id() {
                NonFungibleLocalId::Integer(i) => i.value(),
                _ => panic!("not a node"),
            }
        }

        /// Stops getting requests; the stake can be taken back `window_secs` later, once no response is open.
        pub fn leave(&mut self, node: Proof) {
            let id = self.node_of(node);
            let mut n = self.node_info.get(&id).unwrap().clone();
            assert!(n.active, "not active");
            n.active = false;
            n.leave_after = Some(Clock::current_time_rounded_to_seconds().add_seconds(self.window_secs).unwrap());
            self.node_info.insert(id, n);
            self.active.retain(|&x| x != id);
            Runtime::emit_event(NodeLeft { node: id });
        }

        pub fn withdraw_stake(&mut self, node: Proof) -> Bucket {
            let id = self.node_of(node);
            let mut n = self.node_info.get(&id).unwrap().clone();
            assert!(!n.active && !n.slashed && n.open == 0, "stake locked");
            assert!(Clock::current_time_is_strictly_after(n.leave_after.expect("never left"), TimePrecision::Second), "too early");
            let amount = n.stake;
            n.stake = Decimal::ZERO;
            self.node_info.insert(id, n);
            self.stakes.take(amount)
        }

        pub fn node_info(&self, node: u64) -> NodeInfo {
            self.node_info.get(&node).expect("no such node").clone()
        }

        /// Active nodes, in the order requests are assigned to them.
        pub fn active_nodes(&self) -> Vec<u64> {
            self.active.clone()
        }

        /// Like `request`, answered off ledger by a node: pays `node_fee`; `bond` (at least `min_bond`) is what the
        /// answering node must lock. Nothing is sized: the ledger computes only in a challenge.
        pub fn request_fast(&mut self, ids: Vec<u16>, pos: Vec<u16>, s: u16, kind: u8, ans: u16, opts: Vec<u16>, text: String, bond: Decimal, mut payment: Bucket) -> (NonFungibleBucket, Bucket) {
            assert!(self.window_secs > 0, "fast mode off");
            let t = Self::check_input(self.model_id, &ids, &pos, s, kind, ans, &opts, &text);
            assert!(bond >= self.min_bond, "bond too small");
            let fee = self.node_fee;
            assert!(payment.resource_address() == XRD && payment.amount() >= fee, "payment too small");
            self.fees.put(payment.take(fee));
            let id = self.next_id;
            self.next_id += 1;
            let steps = steps(t);
            assert!(!self.active.is_empty(), "no active node");
            // in turn: request id modulo the active nodes (the order they registered in)
            let assigned = self.active[(id % self.active.len() as u64) as usize];
            let now = Clock::current_time_rounded_to_seconds();
            let respond_by = now.add_seconds(self.respond_secs).unwrap();
            let exclusive_until = now.add_seconds(self.assign_secs).unwrap();
            Runtime::emit_event(RequestCreated { request_id: id, t: t as u16, kind, steps, deadline: respond_by, text, mode: 1,
                ids: ids.clone(), pos: pos.clone(), s, ans, opts: opts.clone(), bond, assigned, exclusive_until });
            self.requests.insert(id, Request { ids, pos, s, kind, ans, opts, step: 0, steps, slot: u32::MAX, deadline: respond_by,
                remaining: Decimal::ZERO, refunded: false, fast: true });
            self.fast.insert(id, Fast { status: FastStatus::Open, fee, bond, respond_by, node: None, answer: None, root: None,
                challenge_by: None, assigned, exclusive_until, credit: Decimal::ZERO });
            let ticket = self.tickets.mint_non_fungible(&NonFungibleLocalId::integer(id), Ticket { request_id: id });
            (ticket, payment)
        }

        /// A node's answer: the answer and the hash of the state after each step 0..steps-1 (the trace of
        /// `tinydecide-int`, as the crank would publish it), with the bond. The first response is the only one.
        pub fn respond(&mut self, node: Proof, request_id: u64, answer: DecisionAnswer, hashes: Vec<Hash>, mut bond: Bucket) -> Bucket {
            let id = self.node_of(node);
            let mut info = self.node_info.get(&id).unwrap().clone();
            assert!(info.active, "node not active");
            let r = self.requests.get(&request_id).expect("no such request").clone();
            let mut f = self.fast.get(&request_id).expect("not a fast request").clone();
            assert!(f.status == FastStatus::Open, "already answered");
            assert!(Clock::current_time_is_at_or_before(f.respond_by, TimePrecision::Second), "too late");
            assert!(id == f.assigned || Clock::current_time_is_strictly_after(f.exclusive_until, TimePrecision::Second), "assigned to another node");
            // the shape of an answer the head can give (its values are checked by a challenge of the last step)
            let n_probs = if r.kind == 0 || r.kind == 3 { 2 } else { r.opts.len() };
            let shape = answer.kind == r.kind && answer.probs.len() == n_probs && (answer.pick as usize) < n_probs
                && answer.span.is_some() == (r.kind == 3);
            assert!(hashes.len() + 1 == r.steps as usize && shape, "bad response");
            assert!(bond.resource_address() == XRD && bond.amount() >= f.bond, "bond too small");
            self.bonds.put(bond.take(f.bond));
            let challenge_by = Clock::current_time_rounded_to_seconds().add_seconds(self.window_secs).unwrap();
            let node = NonFungibleLocalId::integer(id);
            info.open += 1;
            self.node_info.insert(id, info);
            f.status = FastStatus::Responded;
            f.node = Some(node.clone());
            f.answer = Some(answer.clone());
            f.root = Some(trace_root(&hashes));
            f.challenge_by = Some(challenge_by);
            self.fast.insert(request_id, f);
            Runtime::emit_event(ResponseSubmitted { request_id, node, answer, hashes, challenge_by });
            bond
        }

        /// Runs step k of a responded request alone. `hashes` is the committed list (from ResponseSubmitted) and
        /// `state_in` the state before step k (empty for k = 0, which starts from the request): its hash must be
        /// hashes[k - 1]. Wins if the step's result differs from hashes[k] (or, for the last step, from the
        /// answer): half the bond to the caller, the response rejected. Otherwise fails, changing nothing.
        pub fn challenge(&mut self, request_id: u64, k: u16, hashes: Vec<Hash>, state_in: Vec<u8>) -> Bucket {
            let r = self.requests.get(&request_id).expect("no such request").clone();
            let f = self.fast.get(&request_id).expect("not a fast request").clone();
            assert!(f.status == FastStatus::Responded, "nothing to challenge");
            assert!(Clock::current_time_is_at_or_before(f.challenge_by.unwrap(), TimePrecision::Second), "window closed");
            assert!(f.root == Some(trace_root(&hashes)), "not the committed hashes");
            let n = r.steps;
            assert!(k < n, "no such step");
            let wrong = if k == 0 {
                CryptoUtils::blake2b_256_hash(self.embed_state(&r)) != hashes[0]
            } else {
                assert!(CryptoUtils::blake2b_256_hash(&state_in) == hashes[k as usize - 1], "state does not match the commitment");
                let mut st = State::decode(&state_in).expect("bad state");
                assert!(st.t == r.ids.len() && st.s == r.s as usize, "state of another request");
                if k + 1 < n {
                    let w = self.weights.get(&(st.step as u32)).unwrap();
                    step::piece_step::<Q12>(&w, &mut st).expect("step refused");
                    CryptoUtils::blake2b_256_hash(st.encode()) != hashes[k as usize]
                } else {
                    Some(self.answer_of(&r, &st)) != f.answer
                }
            };
            assert!(wrong, "response holds");
            let bond = f.bond;
            let reward = bond / Decimal::from(2);
            let mut e = f.clone();
            e.status = FastStatus::Rejected;
            e.credit = f.fee + bond - reward;
            self.fast.insert(request_id, e);
            Runtime::emit_event(ResponseRejected { request_id, step: k, reward });
            // the liar is out and its stake locked for good (so that challenging itself does not pay)
            let id = match f.node.unwrap() {
                NonFungibleLocalId::Integer(i) => i.value(),
                _ => unreachable!(),
            };
            let mut n = self.node_info.get(&id).unwrap().clone();
            n.open -= 1;
            if !n.slashed {
                let stake = n.stake;
                self.slashed.put(self.stakes.take(stake));
                (n.stake, n.slashed, n.active) = (Decimal::ZERO, true, false);
                self.active.retain(|&x| x != id);
                Runtime::emit_event(NodeSlashed { node: id, request_id, stake });
            }
            self.node_info.insert(id, n);
            self.bonds.take(reward)
        }

        /// After the window, the node that answered takes the fee and its bond; the answer is firm.
        pub fn finalize(&mut self, node: Proof, request_id: u64) -> Bucket {
            let id = self.node_of(node);
            let mut f = self.fast.get(&request_id).expect("not a fast request").clone();
            assert!(f.status == FastStatus::Responded, "not payable");
            assert!(Clock::current_time_is_strictly_after(f.challenge_by.unwrap(), TimePrecision::Second), "window open");
            assert!(f.node == Some(NonFungibleLocalId::integer(id)), "not the responder");
            let mut n = self.node_info.get(&id).unwrap().clone();
            n.open -= 1;
            self.node_info.insert(id, n);
            f.status = FastStatus::Paid;
            let answer = f.answer.clone().unwrap();
            let (fee, bond) = (f.fee, f.bond);
            self.fast.insert(request_id, f);
            Runtime::emit_event(DecisionReady { request_id, model_id: self.model_id.unwrap(), answer: answer.clone() });
            self.results.insert(request_id, answer);
            let mut out = self.fees.take(fee);
            out.put(self.bonds.take(bond));
            out
        }

        /// (node_fee, min_bond, respond_secs, window_secs, node badge resource, min_stake, assign_secs)
        pub fn fast_config(&self) -> (Decimal, Decimal, i64, i64, ResourceAddress, Decimal, i64) {
            (self.node_fee, self.min_bond, self.respond_secs, self.window_secs, self.nodes.address(), self.min_stake, self.assign_secs)
        }

        pub fn fast_status(&self, request_id: u64) -> Fast {
            self.fast.get(&request_id).expect("not a fast request").clone()
        }

        /// The next step of a request, by anyone; pays step_fee to the caller.
        pub fn step(&mut self, request_id: u64) -> Bucket {
            let mut r = self.requests.get(&request_id).expect("no such request").clone();
            assert!(!r.fast, "fast request");
            assert!(!r.refunded && r.step < r.steps, "request finished");
            assert!(Clock::current_time_is_at_or_before(r.deadline, TimePrecision::Second), "request expired");
            let k = r.step;
            let fee = if k == 0 { self.embed_fee } else { self.step_fee };
            let state_hash = match k {
                0 => {
                    let out = self.embed_state(&r);
                    let h = CryptoUtils::blake2b_256_hash(&out);
                    self.states.insert(r.slot, out);
                    h
                }
                _ if k + 1 < r.steps => {
                    // the next piece of the current half layer, as the stored state says
                    let (mut out, kv_piece) = {
                        let main = self.states.get(&r.slot).unwrap();
                        let mut st = if state::header_needs_kv(&main, &PLAN).expect("bad state") {
                            State::decode_parts(&main, &self.scratch.get(&r.slot).unwrap())
                        } else {
                            State::decode_parts(&main, &[])
                        }
                        .expect("bad state");
                        // only the key/value pieces change the keys and values; the query pieces just read them
                        let kv_piece = st.step.is_multiple_of(2) && PLAN.attn(st.t).is_some_and(|((_, n), _)| st.piece < n);
                        let w = self.weights.get(&(st.step as u32)).unwrap();
                        step::piece_step::<Q12>(&w, &mut st).expect("step refused");
                        (st.encode(), kv_piece)
                    };
                    let h = CryptoUtils::blake2b_256_hash(&out);
                    let m = state::main_len(r.ids.len());
                    if kv_piece {
                        self.scratch.insert(r.slot, out.split_off(m));
                    } else {
                        out.truncate(m);
                    }
                    self.states.insert(r.slot, out);
                    h
                }
                _ => {
                    let (h, answer) = {
                        let e = self.states.get(&r.slot).unwrap();
                        let st = State::decode_parts(&e, &[]).expect("bad state");
                        (CryptoUtils::blake2b_256_hash(&*e), self.answer_of(&r, &st))
                    };
                    Runtime::emit_event(DecisionReady { request_id, model_id: self.model_id.unwrap(), answer: answer.clone() });
                    self.results.insert(request_id, answer);
                    self.free.push(r.slot);
                    h
                }
            };
            Runtime::emit_event(StepExecuted { request_id, step: k, state_hash });
            r.step += 1;
            r.remaining -= fee;
            self.requests.insert(request_id, r);
            self.fees.take(fee)
        }

        /// After the deadline, the rest of the deposit of an unfinished request, for its ticket.
        pub fn refund(&mut self, ticket: NonFungibleBucket) -> Bucket {
            assert!(ticket.resource_address() == self.tickets.address() && ticket.amount() == Decimal::ONE, "not one ticket");
            let request_id = match ticket.non_fungible_local_id() {
                NonFungibleLocalId::Integer(i) => i.value(),
                _ => panic!("not a ticket"),
            };
            let mut r = self.requests.get(&request_id).expect("no such request").clone();
            if r.fast {
                let mut f = self.fast.get(&request_id).unwrap().clone();
                // the fee is in `fees`; after a rejection, the requester's half of the bond is in `bonds`
                let (from_fees, from_bonds) = match f.status {
                    FastStatus::Open => {
                        assert!(Clock::current_time_is_strictly_after(f.respond_by, TimePrecision::Second), "deadline not reached");
                        (f.fee, Decimal::ZERO)
                    }
                    FastStatus::Rejected => (f.fee, f.credit - f.fee),
                    _ => panic!("request finished"),
                };
                f.status = FastStatus::Refunded;
                f.credit = Decimal::ZERO;
                self.fast.insert(request_id, f);
                ticket.burn();
                Runtime::emit_event(Refunded { request_id, amount: from_fees + from_bonds });
                let mut out = self.fees.take(from_fees);
                if from_bonds > Decimal::ZERO {
                    out.put(self.bonds.take(from_bonds));
                }
                return out;
            }
            assert!(!r.refunded && r.step < r.steps, "request finished");
            assert!(Clock::current_time_is_strictly_after(r.deadline, TimePrecision::Second), "deadline not reached");
            let amount = r.remaining;
            r.remaining = Decimal::ZERO;
            r.refunded = true;
            self.free.push(r.slot);
            self.requests.insert(request_id, r);
            ticket.burn();
            Runtime::emit_event(Refunded { request_id, amount });
            self.fees.take(amount)
        }

        /// Only firm answers: a finished crank, or a fast response whose challenge window passed.
        pub fn result(&self, request_id: u64) -> Option<DecisionAnswer> {
            if let Some(a) = self.results.get(&request_id) {
                return Some(a.clone());
            }
            let f = self.fast.get(&request_id)?;
            let firm = f.status == FastStatus::Responded
                && Clock::current_time_is_strictly_after(f.challenge_by.unwrap(), TimePrecision::Second);
            if firm { f.answer.clone() } else { None }
        }

        /// (steps done, steps of the request, refunded)
        pub fn status(&self, request_id: u64) -> (u16, u16, bool) {
            let r = self.requests.get(&request_id).expect("no such request");
            assert!(!r.fast, "fast request: see fast_status");
            (r.step, r.steps, r.refunded)
        }

        /// (model_id once sealed, embed_fee, step_fee, ticket resource)
        pub fn model(&self) -> (Option<Hash>, Decimal, Decimal, ResourceAddress) {
            (self.model_id, self.embed_fee, self.step_fee, self.tickets.address())
        }

        /// (steps, XRD to deposit) for a request of t tokens: what its steps pay.
        pub fn deposit(&self, t: u16) -> (u16, Decimal) {
            assert!(t >= 2 && t as usize <= T_MAX, "bad length");
            let n = steps(t as usize);
            (n, self.embed_fee + self.step_fee * Decimal::from(n - 1))
        }
    }
}
