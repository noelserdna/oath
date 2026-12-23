//! DecisionEngine end to end in the Radix Engine with the real weights (models/int12, from tools/fetch-model.sh):
//! upload, seal, requests, the crank by another account, payments, refunds, refusals, a request sent as a
//! pre-authorization (a signed subintent whose transaction is paid and sent by another account), and the fast mode
//! (honest answers, lies of every step kind and their challenges). Every state hash must equal the native engine's.
//! The bench requests (noul, choice, span; already encoded) are in tests/data/bench_req.bin. Without the weights
//! the tests that need them print a note and pass.
//! Run with: cargo test --release --test engine -- --nocapture --test-threads 4
use ::decision_engine::*;
use radix_engine::transaction::TransactionReceipt;
use scrypto_test::prelude::*;
use tinydecide_int::{embed, head, state::State, step, Q12};

type Sim = LedgerSimulator<NoExtension, InMemorySubstateDatabase>;

struct Acc {
    pk: Secp256k1PublicKey,
    sk: Secp256k1PrivateKey,
    addr: ComponentAddress,
}

impl Acc {
    fn new(sim: &mut Sim) -> Self {
        let (pk, sk, addr) = sim.new_allocated_account();
        Acc { pk, sk, addr }
    }
    fn sig(&self) -> Vec<NonFungibleGlobalId> {
        vec![NonFungibleGlobalId::from_public_key(self.pk)]
    }
}

fn xrd(c: Decimal) -> String {
    format!("{:.2}", c.to_string().parse::<f64>().unwrap())
}

fn cu(r: &TransactionReceipt) -> String {
    let f = &r.fee_summary;
    format!("exec {:6.2} M, final {:5.2} M, {} XRD", f.total_execution_cost_units_consumed as f64 / 1e6,
        f.total_finalization_cost_units_consumed as f64 / 1e6, xrd(f.total_cost()))
}

fn exec_m(r: &TransactionReceipt) -> f64 {
    r.fee_summary.total_execution_cost_units_consumed as f64 / 1e6
}

fn fails(r: &TransactionReceipt, needle: &str) {
    let why = match &r.result {
        TransactionResult::Commit(c) => match &c.outcome {
            TransactionOutcome::Failure(e) => format!("{e:?}"),
            TransactionOutcome::Success(_) => panic!("expected failure '{needle}', got success"),
        },
        other => format!("{other:?}"),
    };
    assert!(why.contains(needle), "expected '{needle}', got {}", &why[..why.len().min(300)]);
}

fn events<T: ScryptoDecode>(r: &TransactionReceipt, name: &str) -> Vec<T> {
    r.expect_commit_success().application_events.iter().filter(|e| e.0 .1 == name).map(|e| scrypto_decode(&e.1).unwrap()).collect()
}

#[derive(Clone)]
struct Req { s: u16, kind: u8, ans: u16, opts: Vec<u16>, ids: Vec<u16>, pos: Vec<u16> }

fn requests(b: &[u8]) -> Vec<Req> {
    let mut o = 0;
    let mut take = |n: usize| -> Vec<u16> {
        let v = b[o..o + 2 * n].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        o += 2 * n;
        v
    };
    let n = take(2)[0] as usize;
    (0..n).map(|_| {
        let h = take(5);
        let opts = take(h[4] as usize);
        let (ids, pos) = (take(h[0] as usize), take(h[0] as usize));
        Req { s: h[1], kind: h[2] as u8, ans: h[3], opts, ids, pos }
    }).collect()
}

struct Model { layers: Vec<Vec<u8>>, emb: Vec<u8>, word: Vec<u8>, hb: Vec<u8> }

impl Model {
    fn chunk(&self, c: usize) -> &[u8] {
        &self.word[8..][c * WORD_CHUNK * embed::ROW..(c + 1) * WORD_CHUNK * embed::ROW]
    }
    /// The state hash every step reports (embedding, each piece, answer), natively.
    fn native(&self, q: &Req) -> (Vec<Hash>, DecisionAnswer) {
        let mut st = embed::embed::<Q12>(&self.emb, &embed::WordBlob(&self.word), &q.ids, &q.pos, q.s as usize).unwrap();
        let mut hs = vec![hash(st.encode())];
        while st.step < step::STEPS {
            step::piece_step::<Q12>(&self.layers[st.step as usize], &mut st).unwrap();
            hs.push(hash(st.encode()));
        }
        hs.push(*hs.last().unwrap());
        assert_eq!(hs.len(), steps(q.ids.len()) as usize);
        let kind = [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][q.kind as usize];
        let opts: Vec<usize> = q.opts.iter().map(|&j| j as usize).collect();
        let a = head::answer(&self.hb, &st, kind, q.ans as usize, &opts).unwrap();
        let _ = State::decode(&st.encode()).unwrap();
        (hs, DecisionAnswer { kind: q.kind, probs: a.probs, pick: a.pick as u32, span: a.span.map(|[b, e]| (b, e)) })
    }
}

struct Env { sim: Sim, comp: ComponentAddress, tickets: ResourceAddress }

impl Env {
    fn call(&mut self, who: &Acc, method: &str, args: impl ResolvableArguments) -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).call_method(self.comp, method, args).deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, who.sig())
    }
    fn request(&mut self, who: &Acc, q: &Req, deposit: Decimal) -> TransactionReceipt {
        let (comp, q) = (self.comp, q.clone());
        let m = ManifestBuilder::new()
            .lock_fee(who.addr, 100) // a request that sizes new entries pays their storage
            .withdraw_from_account(who.addr, XRD, deposit)
            .take_all_from_worktop(XRD, "d")
            .call_method_with_name_lookup(comp, "request", |l| (q.ids, q.pos, q.s, q.kind, q.ans, q.opts, "a question".to_string(), l.bucket("d")))
            .deposit_entire_worktop(who.addr)
            .build();
        self.sim.execute_manifest(m, who.sig())
    }
    fn balance(&mut self, a: &Acc, r: ResourceAddress) -> Decimal {
        self.sim.get_component_balance(a.addr, r)
    }
    /// Runs every remaining step from `from`, checks the hashes; returns the receipts.
    fn crank(&mut self, who: &Acc, id: u64, from: u16, want: &[Hash]) -> Vec<TransactionReceipt> {
        self.crank_range(who, id, from, want.len() as u16, want)
    }
    fn now_ms(&mut self) -> i64 {
        self.sim.get_current_proposer_timestamp_ms()
    }
    fn advance(&mut self, ms: i64) {
        let round = self.sim.get_consensus_manager_state().round;
        let t = self.now_ms() + ms;
        self.sim.advance_to_round_at_timestamp(Round::of(round.number() + 1), t).expect_commit_success();
    }
}

const DIR: &str = "../../models/int12";
/// Encoded test requests that ship with the repository (token ids, not weights).
const DATA: &str = "tests/data";

fn load_model() -> Option<Model> {
    let dir = std::path::Path::new(DIR);
    if !dir.join("embed.bin").exists() {
        println!("no exported weights in models/int12: run tools/fetch-model.sh first");
        return None;
    }
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let mut layers = vec![];
    for l in 0..12 {
        layers.push(rd(&format!("attn{l}.bin")));
        layers.push(rd(&format!("ffn{l}.bin")));
    }
    Some(Model { layers, emb: rd("embed.bin"), word: rd("word.bin"), hb: rd("head.bin") })
}

fn read_reqs(name: &str) -> Vec<Req> {
    let p = std::path::Path::new(DATA).join(name);
    let p = if p.exists() { p } else { std::path::Path::new(DIR).join(name) };
    requests(&std::fs::read(p).unwrap())
}

/// Fees of the tests, chosen from the costs measured below: embedding <= 2.1 XRD (its entry is sized by the
/// request), every other step <= 5 XRD.
fn fees() -> (Decimal, Decimal) {
    (dec!(10), dec!(5.5))
}

fn dep(t: usize) -> Decimal {
    let (efee, fee) = fees();
    efee + fee * Decimal::from(steps(t) - 1)
}

#[test]
fn engine() {
    let Some(model) = load_model() else { return };
    let reqs = read_reqs("bench_req.bin");
    assert_eq!(reqs.iter().map(|q| q.kind).collect::<Vec<_>>(), vec![0, 1, 3], "bench requests: noul, choice, span");

    // ---------------------------------------------------------------- deploy
    let mut sim: Sim = LedgerSimulatorBuilder::new().without_kernel_trace().build();
    let owner = Acc::new(&mut sim);
    let (alice, bob, carol, mallory) = (Acc::new(&mut sim), Acc::new(&mut sim), Acc::new(&mut sim), Acc::new(&mut sim));
    let r = sim.try_publish_package(Compile::compile(".", CompileProfile::Standard));
    let mut deploy = r.fee_summary.total_cost();
    println!("publish: {}", cu(&r));
    let package = r.expect_commit(true).new_package_addresses()[0];
    let (efee, fee) = fees();
    let m = ManifestBuilder::new().lock_fee(owner.addr, 50)
        .call_function(package, "DecisionEngine", "instantiate", manifest_args!(efee, fee, 3600i64))
        .deposit_entire_worktop(owner.addr).build();
    let r = sim.execute_manifest(m, owner.sig());
    deploy += r.fee_summary.total_cost();
    println!("instantiate: {}", cu(&r));
    let comp = r.expect_commit(true).new_component_addresses()[0];
    let mut env = Env { sim, comp, tickets: XRD };
    let out: (Option<Hash>, Decimal, Decimal, ResourceAddress) = env.call(&owner, "model", manifest_args!()).expect_commit(true).output(1);
    assert_eq!((out.1, out.2), (efee, fee));
    env.tickets = out.3;
    let quote: (u16, Decimal) = env.call(&owner, "deposit", manifest_args!(318u16)).expect_commit(true).output(1);
    assert_eq!(quote, (steps(318), dep(318)));
    let badge = env.sim.get_component_resources(owner.addr).keys().copied().find(|&a| a != XRD).unwrap();

    let put = |env: &mut Env, who: &Acc, method: &str, args: ManifestArgs| -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 500).create_proof_from_account_of_amount(who.addr, badge, 1)
            .call_method(env.comp, method, args).build();
        env.sim.execute_manifest(m, who.sig())
    };
    let put_free = |env: &mut Env, who: &Acc, method: &str, args: ManifestArgs| -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 500).call_method(env.comp, method, args).build();
        env.sim.execute_manifest(m, who.sig())
    };

    // only the owner uploads; blobs are checked when accepted; no request before the seal
    fails(&put_free(&mut env, &mallory, "put_head", manifest_args!(model.hb.clone())), "Unauthorized");
    let mut bad = model.hb.clone();
    bad[head::HEAD_BYTES - head::SPAN] = 127; // start shift out of range
    fails(&put(&mut env, &owner, "put_head", manifest_args!(bad)), "head refused");
    fails(&put(&mut env, &owner, "put_half", manifest_args!(1u32, model.layers[0].clone())), "half layer refused");
    fails(&put(&mut env, &owner, "put_half", manifest_args!(2u32, model.layers[0].clone())), "wrong half layer");
    fails(&env.request(&alice, &reqs[1], dep(60)), "model not sealed");
    fails(&put(&mut env, &owner, "seal", manifest_args!()), "missing weights");

    let (mut upload, mut ntx) = (Decimal::ZERO, 0);
    let mut note = |r: &TransactionReceipt, what: &str| {
        r.expect_commit_success();
        upload += r.fee_summary.total_cost();
        ntx += 1;
        if ["half 1", "embed", "head", "words 0"].contains(&what) { println!("put {what}: {}", cu(r)); }
    };
    for (i, b) in model.layers.iter().enumerate() {
        let r = put(&mut env, &owner, "put_half", manifest_args!(i as u32, b.clone()));
        note(&r, &format!("half {i}"));
    }
    let r = put(&mut env, &owner, "put_embed", manifest_args!(model.emb.clone()));
    note(&r, "embed");
    let r = put(&mut env, &owner, "put_head", manifest_args!(model.hb.clone()));
    note(&r, "head");
    for c in 0..WORD_CHUNKS as usize {
        let r = put(&mut env, &owner, "put_words", manifest_args!(c as u32, model.chunk(c).to_vec()));
        note(&r, &format!("words {c}"));
    }
    let r = put(&mut env, &owner, "seal", manifest_args!());
    note(&r, "seal");
    println!("seal: {}", cu(&r));
    let sealed: Hash = r.expect_commit(true).output(2); // lock_fee, proof, call
    let mut hs: Vec<Hash> = model.layers.iter().map(hash).collect();
    hs.push(hash(&model.emb));
    hs.push(hash(&model.hb));
    hs.extend((0..WORD_CHUNKS as usize).map(|c| hash(model.chunk(c))));
    assert_eq!(sealed, hash(model_id_preimage(&hs)), "model_id: ledger != native");
    assert_eq!(env.sim.get_metadata(comp.into(), "model_id"), Some(MetadataValue::String(sealed.to_string())));
    println!("model_id {sealed}");
    println!("weights: {ntx} transactions, {} XRD; with publish and instantiate {} XRD", xrd(upload), xrd(upload + deploy));
    fails(&put(&mut env, &owner, "put_head", manifest_args!(model.hb.clone())), "model sealed");

    // ---------------------------------------------------------------- refusals before any computation
    // (the longest requests run whole in `long_requests`)
    let mut long = reqs[0].clone();
    while long.ids.len() <= T_MAX {
        long.ids.insert(long.s as usize, 1000);
        long.pos.insert(long.s as usize, 128);
        long.ans += 1;
    }
    let r = env.request(&alice, &long, dep(T_MAX));
    fails(&r, "request too long");
    println!("refused request (T = {}): {}", T_MAX + 1, cu(&r));
    let mut q = reqs[1].clone();
    q.ans = 0;
    fails(&env.request(&alice, &q, dep(60)), "bad question");
    let mut q = reqs[1].clone();
    q.opts.truncate(1);
    fails(&env.request(&alice, &q, dep(60)), "bad options");
    fails(&env.request(&alice, &reqs[1], dep(reqs[1].ids.len()) - 1), "deposit too small");
    fails(&env.call(&bob, "step", manifest_args!(99u64)), "no such request");

    // ---------------------------------------------------------------- a whole inference: alice asks, bob cranks
    let (want0, ans0) = model.native(&reqs[0]);
    let dep0 = dep(reqs[0].ids.len());
    let a0 = env.balance(&alice, XRD);
    let r = env.request(&alice, &reqs[0], dec!(1000));
    let req_cost = r.fee_summary.total_cost();
    println!("request (T = {}): {}", reqs[0].ids.len(), cu(&r));
    let created: Vec<RequestCreated> = events(&r, "RequestCreated");
    let id0 = created[0].request_id;
    assert_eq!(a0 - env.balance(&alice, XRD), dep0 + req_cost, "deposit taken exactly, change returned");
    assert_eq!(env.balance(&alice, env.tickets), Decimal::ONE);
    let b0 = env.balance(&bob, XRD);
    let rs = env.crank(&bob, id0, 0, &want0);
    let costs: Vec<Decimal> = rs.iter().map(|r| r.fee_summary.total_cost()).collect();
    let total: Decimal = costs.iter().copied().fold(Decimal::ZERO, |a, b| a + b);
    assert_eq!(env.balance(&bob, XRD) - b0, dep0 - total, "bob paid the network fees and got the step fees");
    let ready: Vec<DecisionReady> = events(rs.last().unwrap(), "DecisionReady");
    assert_eq!((ready[0].request_id, ready[0].model_id), (id0, sealed));
    assert_eq!(ready[0].answer, ans0, "answer: ledger != native");
    let got: Option<DecisionAnswer> = env.call(&carol, "result", manifest_args!(id0)).expect_commit(true).output(1);
    assert_eq!(got, Some(ans0.clone()));
    println!("per step (T = {}):", reqs[0].ids.len());
    for (k, r) in rs.iter().enumerate() {
        println!("  step {k:2}: {}", cu(r));
    }
    let worst = rs.iter().map(exec_m).fold(0f64, f64::max);
    let worst_cost = costs.iter().copied().max().unwrap();
    println!("inference T = {}: {} steps {} XRD + request {} = {} XRD of network fees; worst step exec {worst:.2} M, {} XRD; \
              the requester pays {} XRD (deposit) + {}; answer {:?}",
        reqs[0].ids.len(), rs.len(), xrd(total), xrd(req_cost), xrd(total + req_cost), xrd(worst_cost), xrd(dep0), xrd(req_cost), ans0);
    println!("bob, who cranked: +{} XRD", xrd(dep0 - total));
    assert!(worst < 82.0, "worst step too close to the limit");
    let worst_layer = costs[1..].iter().copied().max().unwrap();
    assert!(costs[0] < efee && worst_layer < fee, "the fees must cover the steps");
    // no step after the last, for anyone
    fails(&env.call(&bob, "step", manifest_args!(id0)), "request finished");

    // ---------------------------------------------------------------- reuse of state entries; refund after the deadline
    let (want1, ans1) = model.native(&reqs[1]);
    let dep1 = dep(reqs[1].ids.len());
    let rx = env.request(&alice, &reqs[1], dep1);
    println!("request T = {}, reused entries: {}", reqs[1].ids.len(), cu(&rx));
    let idx = events::<RequestCreated>(&rx, "RequestCreated")[0].request_id;
    let ry = env.request(&alice, &reqs[1], dep1);
    println!("request T = {}, new entries: {}", reqs[1].ids.len(), cu(&ry));
    let idy = events::<RequestCreated>(&ry, "RequestCreated")[0].request_id;
    let ex = env.crank_one(&bob, idx, &want1);
    let ey = env.crank_one(&bob, idy, &want1);
    println!("embedding T = {}: reused entry {} / new entry {}", reqs[1].ids.len(), cu(&ex), cu(&ey));
    let sx = env.crank_one(&bob, idx, &want1);
    let sy = env.crank_one(&bob, idy, &want1);
    println!("half step: reused entry {} / new entry {}", cu(&sx), cu(&sy));
    let rs1 = env.crank(&bob, idx, 2, &want1);
    assert_eq!(events::<DecisionReady>(rs1.last().unwrap(), "DecisionReady")[0].answer, ans1);
    let t1: Decimal = rs1.iter().chain([&ex, &sx]).map(|r| r.fee_summary.total_cost()).fold(Decimal::ZERO, |a, b| a + b);
    let w1 = rs1.iter().chain([&ex, &sx]).map(exec_m).fold(0f64, f64::max);
    println!("inference T = {} (choice): {} steps {} XRD, worst step exec {w1:.2} M", reqs[1].ids.len(), rs1.len() + 2, xrd(t1));
    assert_eq!(rs1.len() + 2, 26, "a short request keeps the 26 steps");
    let refund = |env: &mut Env, id: u64| {
        let (comp, tickets) = (env.comp, env.tickets);
        let m = ManifestBuilder::new().lock_fee(alice.addr, 20)
            .withdraw_non_fungibles_from_account(alice.addr, tickets, [NonFungibleLocalId::integer(id)])
            .take_all_from_worktop(tickets, "t")
            .call_method_with_name_lookup(comp, "refund", |l| (l.bucket("t"),))
            .deposit_entire_worktop(alice.addr).build();
        env.sim.execute_manifest(m, alice.sig())
    };
    fails(&refund(&mut env, idy), "deadline not reached");
    fails(&refund(&mut env, idx), "request finished");
    env.advance(3_601_000);
    fails(&env.call(&bob, "step", manifest_args!(idy)), "request expired");
    let tk = env.balance(&alice, env.tickets);
    let r = refund(&mut env, idy);
    let back: Vec<Refunded> = events(&r, "Refunded");
    assert_eq!((back[0].request_id, back[0].amount), (idy, dep1 - efee - fee), "two steps were paid");
    assert_eq!(env.balance(&alice, env.tickets), tk - 1, "ticket burned");
    fails(&env.call(&bob, "step", manifest_args!(idy)), "request finished");
    println!("refund: {}", cu(&r));

    // ---------------------------------------------------------------- pre-authorization: carol signs, bob sends and pays
    let (want2, ans2) = model.native(&reqs[2]);
    let q = reqs[2].clone();
    let preauth = |env: &mut Env, seconds: i64, disc: u64| {
        let (comp, q) = (env.comp, q.clone());
        let now = env.sim.get_current_time(TimePrecision::Second);
        let epoch = env.sim.get_current_epoch();
        let child = env.sim.v2_partial_transaction_builder()
            .intent_header(IntentHeaderV2 {
                network_id: NetworkDefinition::simulator().id,
                start_epoch_inclusive: epoch,
                end_epoch_exclusive: epoch.next().unwrap(),
                min_proposer_timestamp_inclusive: None,
                max_proposer_timestamp_exclusive: Some(now.add_seconds(seconds).unwrap()),
                intent_discriminator: disc,
            })
            .manifest_builder(|b| b
                .withdraw_from_account(carol.addr, XRD, dec!(400))
                .take_all_from_worktop(XRD, "d")
                .call_method_with_name_lookup(comp, "request", |l| (q.ids, q.pos, q.s, q.kind, q.ans, q.opts, "signed by carol".to_string(), l.bucket("d")))
                .deposit_entire_worktop(carol.addr)
                .yield_to_parent(()))
            .sign(&carol.sk)
            .build();
        let notary = env.sim.default_notary();
        let tx = env.sim.v2_transaction_builder()
            .add_signed_child("c1", child)
            .manifest_builder(|b| b.lock_fee(bob.addr, 20).yield_to_child("c1", ()))
            .sign(&bob.sk)
            .notarize(&notary)
            .build();
        env.sim.execute_notarized_transaction(&tx)
    };
    let c0 = env.balance(&carol, XRD);
    let r = preauth(&mut env, 600, 1);
    println!("pre-authorized request (T = {}): {}", q.ids.len(), cu(&r));
    let id2 = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
    assert_eq!(c0 - env.balance(&carol, XRD), dep(q.ids.len()), "carol paid the deposit and no fee");
    assert_eq!(env.balance(&carol, env.tickets), Decimal::ONE);
    // a pre-authorization past its time limit is rejected
    // (its time limit already passed when it is sent)
    let r = preauth(&mut env, -10, 3);
    assert!(r.is_rejection(), "expired pre-authorization must be rejected");
    let rs2 = env.crank(&bob, id2, 0, &want2);
    let ans: Vec<DecisionReady> = events(rs2.last().unwrap(), "DecisionReady");
    assert_eq!(ans[0].answer, ans2, "span answer: ledger != native");
    let t2: Decimal = rs2.iter().map(|r| r.fee_summary.total_cost()).fold(Decimal::ZERO, |a, b| a + b);
    println!("inference T = {} (span {:?}): {} steps {} XRD, answer step {}", q.ids.len(), ans2.span, rs2.len(), xrd(t2), cu(rs2.last().unwrap()));
}

impl Env {
    fn crank_one(&mut self, who: &Acc, id: u64, want: &[Hash]) -> TransactionReceipt {
        let (k, n, _): (u16, u16, bool) = self.call(who, "status", manifest_args!(id)).expect_commit(true).output(1);
        assert_eq!(n as usize, want.len());
        let mut rs = self.crank_range(who, id, k, k + 1, want);
        rs.pop().unwrap()
    }
    fn crank_range(&mut self, who: &Acc, id: u64, from: u16, to: u16, want: &[Hash]) -> Vec<TransactionReceipt> {
        (from..to).map(|k| {
            let r = self.call(who, "step", manifest_args!(id));
            let ev: Vec<StepExecuted> = events(&r, "StepExecuted");
            assert_eq!((ev[0].request_id, ev[0].step), (id, k));
            assert_eq!(ev[0].state_hash, want[k as usize], "step {k}: native != ledger");
            r
        }).collect()
    }
}

/// What each step of a request of t tokens runs.
fn labels(t: usize) -> Vec<String> {
    let plan = step::PLAN;
    let mut v = vec!["embedding".to_string()];
    for l in 0..12 {
        match plan.attn(t) {
            None => v.push(format!("attn {l}")),
            Some(((_, kn), (_, qn))) => {
                v.extend((0..kn).map(|j| format!("attn {l} k/v {j}")));
                v.extend((0..qn).map(|j| format!("attn {l} queries {j}")));
            }
        }
        let n = plan.pieces(t, true);
        v.extend((0..n).map(|j| if n == 1 { format!("ffn {l}") } else { format!("ffn {l} part {j}") }));
    }
    v.push("answer".into());
    v
}

/// Publish, instantiate, upload and seal; returns the environment and the owner.
fn deploy(model: &Model) -> (Env, Acc) {
    let mut sim: Sim = LedgerSimulatorBuilder::new().without_kernel_trace().build();
    let owner = Acc::new(&mut sim);
    let r = sim.try_publish_package(Compile::compile(".", CompileProfile::Standard));
    let package = r.expect_commit(true).new_package_addresses()[0];
    let (efee, fee) = fees();
    let m = ManifestBuilder::new().lock_fee(owner.addr, 50)
        .call_function(package, "DecisionEngine", "instantiate", manifest_args!(efee, fee, 3600i64))
        .deposit_entire_worktop(owner.addr).build();
    let r = sim.execute_manifest(m, owner.sig());
    let comp = r.expect_commit(true).new_component_addresses()[0];
    let mut env = Env { sim, comp, tickets: XRD };
    let out: (Option<Hash>, Decimal, Decimal, ResourceAddress) = env.call(&owner, "model", manifest_args!()).expect_commit(true).output(1);
    env.tickets = out.3;
    let badge = env.sim.get_component_resources(owner.addr).keys().copied().find(|&a| a != XRD).unwrap();
    let put = |env: &mut Env, method: &str, args: ManifestArgs| {
        let m = ManifestBuilder::new().lock_fee(owner.addr, 500).create_proof_from_account_of_amount(owner.addr, badge, 1)
            .call_method(env.comp, method, args).build();
        env.sim.execute_manifest(m, owner.sig()).expect_commit_success();
    };
    for (i, b) in model.layers.iter().enumerate() {
        put(&mut env, "put_half", manifest_args!(i as u32, b.clone()));
    }
    put(&mut env, "put_embed", manifest_args!(model.emb.clone()));
    put(&mut env, "put_head", manifest_args!(model.hb.clone()));
    for c in 0..WORD_CHUNKS as usize {
        put(&mut env, "put_words", manifest_args!(c as u32, model.chunk(c).to_vec()));
    }
    let (nf, mb, rs, ws) = fast_params();
    put(&mut env, "set_fast", manifest_args!(nf, mb, rs, ws, MIN_STAKE, ASSIGN_SECS));
    put(&mut env, "seal", manifest_args!());
    (env, owner)
}

/// One whole inference measured step by step; returns (worst execution in M).
fn measured(env: &mut Env, model: &Model, alice: &Acc, bob: &Acc, q: &Req, what: &str) -> f64 {
    let t = q.ids.len();
    let (want, ans) = model.native(q);
    let r = env.request(alice, q, dep(t));
    let req_cost = r.fee_summary.total_cost();
    println!("{what}: request T = {t}: {}", cu(&r));
    let created: Vec<RequestCreated> = events(&r, "RequestCreated");
    assert_eq!(created[0].steps, steps(t));
    let b0 = env.balance(bob, XRD);
    let rs = env.crank(bob, created[0].request_id, 0, &want);
    let ready: Vec<DecisionReady> = events(rs.last().unwrap(), "DecisionReady");
    assert_eq!(ready[0].answer, ans, "answer: ledger != native");
    let names = labels(t);
    assert_eq!(names.len(), rs.len());
    for (k, (r, n)) in rs.iter().zip(&names).enumerate() {
        println!("  step {k:3} {n:20} {}", cu(r));
    }
    let total = rs.iter().map(|r| r.fee_summary.total_cost()).fold(Decimal::ZERO, |a, b| a + b);
    let worst = rs.iter().map(exec_m).fold(0f64, f64::max);
    let worst_fin = rs.iter().map(|r| r.fee_summary.total_finalization_cost_units_consumed as f64 / 1e6).fold(0f64, f64::max);
    let worst_xrd = rs.iter().map(|r| r.fee_summary.total_cost()).max().unwrap();
    let (efee, fee) = fees();
    assert!(rs[0].fee_summary.total_cost() < efee && rs[1..].iter().all(|r| r.fee_summary.total_cost() < fee), "the fees must cover the steps");
    assert_eq!(env.balance(bob, XRD) - b0, dep(t) - total);
    println!("SUMMARY {what}: T = {t}, {} steps (attention {} + feed-forward {} pieces per layer), worst step exec {worst:.2} M, \
              worst finalization {worst_fin:.2} M, most expensive step {} XRD; network {} XRD (steps) + {} (request) = {} XRD; \
              deposit {} XRD; answer {:?}",
        rs.len(), step::PLAN.pieces(t, false), step::PLAN.pieces(t, true), xrd(worst_xrd), xrd(total), xrd(req_cost),
        xrd(total + req_cost), xrd(dep(t)), ans);
    worst
}

/// The 127-token message with long questions, up to T = 318 (a question of 190 tokens): every step under
/// ~80 M, hashes and answers equal to the native engine.
#[test]
fn long_requests() {
    let Some(model) = load_model() else { return };
    if !std::path::Path::new(DIR).join("bench_long.bin").exists() {
        println!("no models/int12/bench_long.bin (long requests are not shipped): skipped");
        return;
    }
    let reqs = read_reqs("bench_long.bin");
    let (mut env, _owner) = deploy(&model);
    let (alice, bob) = (Acc::new(&mut env.sim), Acc::new(&mut env.sim));
    let mut worst = 0f64;
    for (i, q) in reqs.iter().enumerate() {
        let what = format!("long {i} ({})", ["noul", "choice", "score", "span"][q.kind as usize]);
        worst = worst.max(measured(&mut env, &model, &alice, &bob, q, &what));
    }
    // the same request again: the entries of the freed slot are reused, the request pays no storage
    let w = measured(&mut env, &model, &alice, &bob, &reqs[reqs.len() - 1], "long again (reused entries)");
    worst = worst.max(w);
    println!("worst step of all long requests: {worst:.2} M");
    assert!(worst < 82.0, "a step goes over ~80 M");
}

/// Requests of every length class, for the cost table.
#[test]
fn cost_table() {
    let Some(model) = load_model() else { return };
    let reqs = read_reqs("bench_req.bin");
    let (mut env, _owner) = deploy(&model);
    let (alice, bob) = (Acc::new(&mut env.sim), Acc::new(&mut env.sim));
    // T = 40 and T = 130 from the bench noul request (T = 128): drop or add question filler tokens
    let base = &reqs[0];
    // the longest point keeps the base message and fills the question part to its limit of 192 tokens
    let longest = base.s as usize + 192;
    for t in [40usize, 96, 97, 108, 109, 130, 160, 200, 250, longest] {
        let mut q = base.clone();
        if t < q.ids.len() {
            // keep the answer token: cut the message
            let cut = q.ids.len() - t;
            assert!(q.s as usize > cut + 1);
            q.ids.drain(1..1 + cut);
            q.pos.drain(1..1 + cut);
            for p in q.pos[1..q.s as usize - cut].iter_mut().enumerate() {
                *p.1 = p.0 as u16 + 1;
            }
            q.s -= cut as u16;
            q.ans -= cut as u16;
        }
        while q.ids.len() < t {
            q.ids.insert(q.s as usize, 1000);
            q.pos.insert(q.s as usize, 128);
            q.ans += 1;
        }
        // the slot is reused: each longer request pays only the growth of its entries
        measured(&mut env, &model, &alice, &bob, &q, &format!("table T = {t}"));
    }
}

/// model_id binds the split plan: ENGINE must name the plan the contract runs.
#[test]
fn engine_names_the_plan() {
    let p = step::PLAN;
    let want = format!("plan {} {} {} {} {}", p.attn_whole, p.kv_chunk, p.q_budget, p.q_base, p.ffn_chunk);
    assert!(std::str::from_utf8(ENGINE).unwrap().ends_with(&want), "ENGINE does not name {want}");
}

// ------------------------------------------------------------------------------------------------ review

/// A synthetic request of t tokens: the first s the message (state marker included), the rest the question;
/// ids spread over the 16 word-table chunks (the most the embedding reads).
fn synth(t: usize, s: usize, kind: u8, nopts: usize) -> Req {
    let ids: Vec<u16> = (0..t).map(|i| ((i * 1009 + 3) % embed::VOCAB) as u16).collect();
    let pos: Vec<u16> = (0..t).map(|i| if i < s { i as u16 } else { (128 + i - s) as u16 }).collect();
    let opts: Vec<u16> = (s..t).take(nopts).map(|j| j as u16).collect();
    Req { s: s as u16, kind, ans: (t - 1) as u16, opts, ids, pos }
}

/// Review: the worst piece of each plan region (the last t before the plan changes, and the first after),
/// with s = 1 so that every query reads all t keys; layer 0 only (the cost does not depend on the layer).
/// Every state hash equals the native engine's.
#[test]
#[ignore]
fn review_cost_sweep() {
    let Some(model) = load_model() else { return };
    let (mut env, _owner) = deploy(&model);
    let bob = Acc::new(&mut env.sim);
    let mut pts: Vec<usize> = vec![];
    let mut prev = None;
    for t in 1..=T_MAX {
        let key = (step::PLAN.attn(t), step::PLAN.ffn(t));
        if prev.is_some() && Some(key) != prev && t >= 96 {
            pts.push(t - 1);
            pts.push(t);
        }
        prev = Some(key);
    }
    pts.push(T_MAX);
    pts.dedup();
    println!("REVIEW sweep points: {pts:?}");
    let mut worst: Vec<(f64, f64, usize, String)> = vec![];
    for &t in &pts {
        // s as small as the contract accepts (question part <= 192), so that queries read as many keys as possible
        let q = synth(t, t.saturating_sub(192).max(1), 0, 0);
        let (want, _) = model.native(&q);
        let alice = Acc::new(&mut env.sim);
        let r = env.request(&alice, &q, dep(t));
        let id = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
        let names = labels(t);
        let n0 = 1 + step::PLAN.pieces(t, false) + step::PLAN.pieces(t, true);
        let rs = env.crank_range(&bob, id, 0, n0, &want);
        for (r, n) in rs.iter().zip(&names) {
            let fin = r.fee_summary.total_finalization_cost_units_consumed as f64 / 1e6;
            println!("REVIEW t={t:3} s=1 {n:20} {}", cu(r));
            worst.push((exec_m(r), fin, t, n.clone()));
        }
    }
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for w in worst.iter().take(15) {
        println!("REVIEW WORST exec {:.2} M final {:.2} M t={} {}", w.0, w.1, w.2, w.3);
    }
    let wf = worst.iter().map(|w| w.1).fold(0f64, f64::max);
    println!("REVIEW worst finalization {wf:.2} M");
}

/// Review: whole inferences at T = 320 that the contract accepts but the measured ones did not cover:
/// choice of 32 options, a span answer over the
/// longest message (s = 128), and score of 32 options with s = 128.
#[test]
#[ignore]
fn review_full_320() {
    let Some(model) = load_model() else { return };
    let (mut env, _owner) = deploy(&model);
    let bob = Acc::new(&mut env.sim);
    for (what, q) in [
        ("choice32 s=128", synth(320, 128, 1, 32)),
        ("span s=128", synth(320, 128, 3, 0)),
        ("score32 s=128", synth(320, 128, 2, 32)),
    ] {
        let alice = Acc::new(&mut env.sim);
        let w = measured(&mut env, &model, &alice, &bob, &q, &format!("REVIEW {what}"));
        println!("REVIEW full {what}: worst {w:.2} M");
    }
}

/// The contract rejects layouts the model does not read: a message part over 128 tokens or a question part over 192.
#[test]
fn rejects_layout_outside_the_model() {
    let Some(model) = load_model() else { return };
    let (mut env, _owner) = deploy(&model);
    let alice = Acc::new(&mut env.sim);
    for (t, s) in [(140usize, 129usize), (200, 7), (320, 1)] {
        let r = env.request(&alice, &synth(t, s, 0, 0), dep(t));
        fails(&r, "bad layout");
    }
}

// ------------------------------------------------------------------------------------------------ fast mode

const MIN_STAKE: Decimal = dec!(500);
const ASSIGN_SECS: i64 = 30;

/// node_fee, min_bond, respond_secs, window_secs of the tests.
fn fast_params() -> (Decimal, Decimal, i64, i64) {
    (dec!(20), dec!(100), 600, 600)
}

impl Model {
    /// The state after each step 0..steps-2 (what a node commits to) and the answer, natively.
    fn states(&self, q: &Req) -> (Vec<Vec<u8>>, Vec<Hash>, DecisionAnswer) {
        let mut st = embed::embed::<Q12>(&self.emb, &embed::WordBlob(&self.word), &q.ids, &q.pos, q.s as usize).unwrap();
        let mut v = vec![st.encode()];
        while st.step < step::STEPS {
            step::piece_step::<Q12>(&self.layers[st.step as usize], &mut st).unwrap();
            v.push(st.encode());
        }
        let (_, a) = self.native(q);
        let hs = v.iter().map(hash).collect();
        (v, hs, a)
    }
}

struct Node { acc: Acc, id: u64, res: ResourceAddress }

impl Env {
    /// A new account registers a node (locks MIN_STAKE); `_owner` is not needed: registration is open.
    fn add_node(&mut self, _owner: &Acc, name: &str) -> Node {
        let acc = Acc::new(&mut self.sim);
        let comp = self.comp;
        let m = ManifestBuilder::new().lock_fee(acc.addr, 20).withdraw_from_account(acc.addr, XRD, MIN_STAKE + 1)
            .take_all_from_worktop(XRD, "s")
            .call_method_with_name_lookup(comp, "register", |l| (name.to_string(), l.bucket("s")))
            .deposit_entire_worktop(acc.addr).build();
        let r = self.sim.execute_manifest(m, acc.sig());
        let id = events::<NodeRegistered>(&r, "NodeRegistered")[0].node;
        let cfg: (Decimal, Decimal, i64, i64, ResourceAddress, Decimal, i64) = self.call(&acc, "fast_config", manifest_args!()).expect_commit(true).output(1);
        assert_eq!(self.sim.get_component_balance(acc.addr, cfg.4), dec!(1));
        Node { acc, id, res: cfg.4 }
    }
    fn node_call(&mut self, node: &Node, method: &str) -> TransactionReceipt {
        let comp = self.comp;
        let m = ManifestBuilder::new().lock_fee(node.acc.addr, 20)
            .create_proof_from_account_of_non_fungibles(node.acc.addr, node.res, [NonFungibleLocalId::integer(node.id)])
            .pop_from_auth_zone("p")
            .call_method_with_name_lookup(comp, method, |l| (l.proof("p"),))
            .deposit_entire_worktop(node.acc.addr).build();
        self.sim.execute_manifest(m, node.acc.sig())
    }
    fn info(&mut self, who: &Acc, id: u64) -> NodeInfo {
        self.call(who, "node_info", manifest_args!(id)).expect_commit(true).output(1)
    }
    fn assigned(&mut self, who: &Acc, id: u64) -> u64 {
        self.call(who, "fast_status", manifest_args!(id)).expect_commit(true).output::<Fast>(1).assigned
    }
    fn request_fast(&mut self, who: &Acc, q: &Req, bond: Decimal) -> TransactionReceipt {
        let (comp, q) = (self.comp, q.clone());
        let m = ManifestBuilder::new().lock_fee(who.addr, 20).withdraw_from_account(who.addr, XRD, fast_params().0)
            .take_all_from_worktop(XRD, "d")
            .call_method_with_name_lookup(comp, "request_fast", |l| (q.ids, q.pos, q.s, q.kind, q.ans, q.opts, "a question".to_string(), bond, l.bucket("d")))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, who.sig())
    }
    fn respond(&mut self, node: &Node, id: u64, answer: &DecisionAnswer, hashes: &[Hash], bond: Decimal) -> TransactionReceipt {
        // DecisionAnswer is a Scrypto type: in the manifest, the same tuple
        let a = (answer.kind, answer.probs.clone(), answer.pick, answer.span);
        let (comp, hs) = (self.comp, hashes.to_vec());
        let m = ManifestBuilder::new().lock_fee(node.acc.addr, 20)
            .create_proof_from_account_of_non_fungibles(node.acc.addr, node.res, [NonFungibleLocalId::integer(node.id)])
            .pop_from_auth_zone("p")
            .withdraw_from_account(node.acc.addr, XRD, bond).take_all_from_worktop(XRD, "b")
            .call_method_with_name_lookup(comp, "respond", |l| (l.proof("p"), id, a, hs, l.bucket("b")))
            .deposit_entire_worktop(node.acc.addr).build();
        self.sim.execute_manifest(m, node.acc.sig())
    }
    fn finalize(&mut self, node: &Node, id: u64) -> TransactionReceipt {
        let comp = self.comp;
        let m = ManifestBuilder::new().lock_fee(node.acc.addr, 20)
            .create_proof_from_account_of_non_fungibles(node.acc.addr, node.res, [NonFungibleLocalId::integer(node.id)])
            .pop_from_auth_zone("p")
            .call_method_with_name_lookup(comp, "finalize", |l| (l.proof("p"), id))
            .deposit_entire_worktop(node.acc.addr).build();
        self.sim.execute_manifest(m, node.acc.sig())
    }
    fn challenge(&mut self, who: &Acc, id: u64, k: u16, hashes: &[Hash], state_in: &[u8]) -> TransactionReceipt {
        let m = ManifestBuilder::new().lock_fee(who.addr, 100)
            .call_method(self.comp, "challenge", manifest_args!(id, k, hashes.to_vec(), state_in.to_vec()))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, who.sig())
    }
    fn refund_fast(&mut self, who: &Acc, id: u64) -> TransactionReceipt {
        let (comp, tickets) = (self.comp, self.tickets);
        let m = ManifestBuilder::new().lock_fee(who.addr, 20)
            .withdraw_non_fungible_from_account(who.addr, NonFungibleGlobalId::new(tickets, NonFungibleLocalId::integer(id)))
            .take_all_from_worktop(tickets, "t")
            .call_method_with_name_lookup(comp, "refund", |l| (l.bucket("t"),))
            .deposit_entire_worktop(who.addr).build();
        self.sim.execute_manifest(m, who.sig())
    }
    fn result(&mut self, who: &Acc, id: u64) -> Option<DecisionAnswer> {
        self.call(who, "result", manifest_args!(id)).expect_commit(true).output(1)
    }
}

fn state_in(states: &[Vec<u8>], k: usize) -> Vec<u8> {
    if k == 0 { vec![] } else { states[k - 1].clone() }
}

/// An honest response: every challenge fails, the answer is firm after the window, the node is paid; plus the
/// refusals around it.
#[test]
fn fast_honest() {
    let Some(model) = load_model() else { return };
    let reqs = read_reqs("bench_req.bin");
    let (mut env, owner) = deploy(&model);
    let (alice, carol) = (Acc::new(&mut env.sim), Acc::new(&mut env.sim));
    let node = env.add_node(&owner, "node 1");
    let other = env.add_node(&owner, "node 2");
    let (fee, min_bond, _, window) = fast_params();
    let q = &reqs[1];
    let (states, hs, ans) = model.states(q);
    let n = hs.len() + 1;
    fails(&env.request_fast(&alice, q, min_bond - 1), "bond too small");
    let r = env.request_fast(&alice, q, dec!(150));
    println!("FAST request T = {}: {}", q.ids.len(), cu(&r));
    let c: Vec<RequestCreated> = events(&r, "RequestCreated");
    let id = c[0].request_id;
    assert_eq!((c[0].mode, c[0].steps as usize, c[0].ids.clone(), c[0].bond), (1, n, q.ids.clone(), dec!(150)));
    fails(&env.call(&carol, "step", manifest_args!(id)), "fast request");
    // a response from someone without a node badge cannot even be built: the proof check fails
    let fake = Node { acc: Acc::new(&mut env.sim), id: node.id, res: node.res };
    assert!(!env.respond(&fake, id, &ans, &hs, dec!(150)).is_commit_success());
    fails(&env.respond(&node, id, &ans, &hs[1..], dec!(150)), "bad response");
    let mut shape = ans.clone();
    shape.probs.push(0);
    fails(&env.respond(&node, id, &shape, &hs, dec!(150)), "bad response");
    let mut shape = ans.clone();
    shape.span = Some((0, 0));
    fails(&env.respond(&node, id, &shape, &hs, dec!(150)), "bad response");
    // the request is assigned to one node: the other may not respond during the exclusive period
    let assigned = env.assigned(&alice, id);
    let (node, other) = if assigned == node.id { (node, other) } else { (other, node) };
    fails(&env.respond(&other, id, &ans, &hs, dec!(150)), "assigned to another node");
    let b0 = env.balance(&node.acc, XRD);
    let r = env.respond(&node, id, &ans, &hs, dec!(150));
    println!("FAST respond ({} hashes): {}", hs.len(), cu(&r));
    let sub: Vec<ResponseSubmitted> = events(&r, "ResponseSubmitted");
    assert_eq!(sub[0].hashes, hs);
    let respond_cost = r.fee_summary.total_cost();
    assert_eq!(env.balance(&node.acc, XRD), b0 - dec!(150) - respond_cost);
    env.advance(ASSIGN_SECS * 1000 + 2000);
    fails(&env.respond(&other, id, &ans, &hs, dec!(150)), "already answered");
    fails(&env.call(&carol, "status", manifest_args!(id)), "fast request");
    assert_eq!(env.result(&alice, id), None, "not firm inside the window");
    // every challenge of a true response fails
    for k in 0..n {
        let r = env.challenge(&carol, id, k as u16, &hs, &state_in(&states, k));
        if k < 3 || k + 1 == n {
            println!("FAST challenge of a true step {k}: {}", cu(&r));
        }
        fails(&r, "response holds");
    }
    // a state that is not the committed one, the wrong list, a step out of range
    fails(&env.challenge(&carol, id, 5, &hs, &states[5]), "state does not match");
    let mut bad = hs.clone();
    bad[3] = Hash([7; 32]);
    fails(&env.challenge(&carol, id, 4, &bad, &states[3]), "not the committed hashes");
    fails(&env.challenge(&carol, id, n as u16, &hs, &states[n - 2]), "no such step");
    fails(&env.finalize(&node, id), "window open");
    env.advance(window * 1000 + 2000);
    fails(&env.challenge(&carol, id, 3, &hs, &states[2]), "window closed");
    assert_eq!(env.result(&alice, id), Some(ans.clone()), "firm after the window");
    fails(&env.finalize(&other, id), "not the responder");
    let b1 = env.balance(&node.acc, XRD);
    let r = env.finalize(&node, id);
    let paid = env.balance(&node.acc, XRD) - b1 + r.fee_summary.total_cost();
    assert_eq!(paid, fee + dec!(150));
    assert_eq!(events::<DecisionReady>(&r, "DecisionReady")[0].answer, ans);
    fails(&env.finalize(&node, id), "not payable");
    fails(&env.refund_fast(&alice, id), "request finished");
    assert_eq!(env.result(&alice, id), Some(ans.clone()));
    assert_eq!(env.info(&alice, node.id).open, 0);
    // leaving: no more requests; the stake comes back after the window, once no response is open
    let r = env.request_fast(&alice, q, dec!(100));
    let id3 = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
    let to = env.assigned(&alice, id3);
    let (n3, n4) = if to == node.id { (&node, &other) } else { (&other, &node) };
    env.respond(n3, id3, &ans, &hs, dec!(100)).expect_commit_success();
    env.node_call(n3, "leave").expect_commit_success();
    fails(&env.node_call(n3, "leave"), "not active");
    let r = env.request_fast(&alice, q, dec!(100));
    let id4 = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
    assert_eq!(env.assigned(&alice, id4), n4.id, "a node that left gets no requests");
    env.advance(ASSIGN_SECS * 1000 + 2000);
    fails(&env.respond(n3, id4, &ans, &hs, dec!(100)), "node not active");
    fails(&env.node_call(n3, "withdraw_stake"), "stake locked"); // a response still open
    env.advance(window * 1000 + 2000);
    env.finalize(n3, id3).expect_commit_success();
    let s0 = env.balance(&n3.acc, XRD);
    let r = env.node_call(n3, "withdraw_stake");
    assert_eq!(env.balance(&n3.acc, XRD) - s0 + r.fee_summary.total_cost(), MIN_STAKE);
    // the badge is soulbound: it cannot be withdrawn from the node's account
    let m = ManifestBuilder::new().lock_fee(n4.acc.addr, 20)
        .withdraw_non_fungibles_from_account(n4.acc.addr, n4.res, [NonFungibleLocalId::integer(n4.id)])
        .deposit_entire_worktop(alice.addr).build();
    assert!(!env.sim.execute_manifest(m, n4.acc.sig()).is_commit_success(), "a node badge moved");
    // no response in time: the requester takes the fee back, a late response is refused
    let r = env.request_fast(&alice, q, dec!(100));
    let id2 = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
    fails(&env.refund_fast(&alice, id2), "deadline not reached");
    env.advance(fast_params().2 * 1000 + 2000);
    fails(&env.respond(&node, id2, &ans, &hs, dec!(100)), "too late");
    let a0 = env.balance(&alice, XRD);
    let r = env.refund_fast(&alice, id2);
    assert_eq!(env.balance(&alice, XRD) - a0 + r.fee_summary.total_cost(), fee);
    println!("SUMMARY fast honest: T = {}, request {} XRD, respond {} XRD, finalize {} XRD (crank: {} steps)",
        q.ids.len(), xrd(dec!(0)), xrd(respond_cost), xrd(r.fee_summary.total_cost()), n);
}

/// A node that lies at one step (or in the answer): the challenge of that step with the honest state before it
/// wins; half the bond to the challenger, the fee and the other half back to the requester.
#[test]
fn fast_lies() {
    let Some(model) = load_model() else { return };
    let mut reqs = read_reqs("bench_req.bin");
    if std::path::Path::new(DIR).join("bench_long.bin").exists() {
        reqs.extend(read_reqs("bench_long.bin"));
    }
    let (mut env, owner) = deploy(&model);
    let (alice, carol) = (Acc::new(&mut env.sim), Acc::new(&mut env.sim));
    let (fee, _, _, _) = fast_params();
    let bond = dec!(200);
    for q in [&reqs[0], reqs.last().unwrap()] {
        let t = q.ids.len();
        let (states, hs, ans) = model.states(q);
        let n = hs.len() + 1;
        let names = labels(t);
        // the embedding, the first piece of each kind in layer 0, a middle step, the last state, the answer
        let mut ks: Vec<usize> = vec![0, 1, 2, names.iter().position(|x| x.starts_with("ffn 0")).unwrap(), n / 2, n - 2, n - 1];
        if let Some(p) = names.iter().position(|x| x.contains("queries")) {
            ks.push(p);
        }
        ks.sort();
        ks.dedup();
        for &k in &ks {
            let (mut hs2, mut a2) = (hs.clone(), ans.clone());
            if k + 1 == n {
                a2.probs[0] ^= 1;
            } else {
                hs2[k].0[0] ^= 1;
            }
            // each lie costs a node its stake: a new liar each time (the only active node, so it gets the request)
            let node = env.add_node(&owner, "liar");
            let r = env.request_fast(&alice, q, bond);
            let id = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
            env.respond(&node, id, &a2, &hs2, bond).expect_commit_success();
            // the step after the lie cannot be challenged with the honest state: it does not match the commitment
            if k + 2 < n {
                fails(&env.challenge(&carol, id, k as u16 + 1, &hs2, &states[k]), "state does not match");
            }
            let c0 = env.balance(&carol, XRD);
            let r = env.challenge(&carol, id, k as u16, &hs2, &state_in(&states, k));
            let rej: Vec<ResponseRejected> = events(&r, "ResponseRejected");
            assert_eq!((rej[0].step as usize, rej[0].reward), (k, bond / 2));
            let sl: Vec<NodeSlashed> = events(&r, "NodeSlashed");
            assert_eq!((sl[0].node, sl[0].stake), (node.id, MIN_STAKE));
            let info = env.info(&alice, node.id);
            assert!(info.slashed && !info.active && info.stake == Decimal::ZERO && info.open == 0);
            fails(&env.node_call(&node, "withdraw_stake"), "stake locked");
            assert_eq!(env.balance(&carol, XRD) - c0 + r.fee_summary.total_cost(), bond / 2);
            println!("FAST lie T = {t} at step {k:3} {:22} challenge {} ({} KB in)", names[k], cu(&r), state_in(&states, k).len() / 1024);
            fails(&env.challenge(&carol, id, k as u16, &hs2, &state_in(&states, k)), "nothing to challenge");
            fails(&env.finalize(&node, id), "not payable");
            assert_eq!(env.result(&alice, id), None);
            let a0 = env.balance(&alice, XRD);
            let r = env.refund_fast(&alice, id);
            assert_eq!(env.balance(&alice, XRD) - a0 + r.fee_summary.total_cost(), fee + bond / 2);
        }
    }
}

/// Review: the cost of challenging every step of layer 0 and the answer, at the boundaries of the split plan
/// (s as small as the contract accepts) and at T = 320 with the longest message. The challenges are of a true
/// response, so they fail after running the step: their cost is the worst a challenger pays.
#[test]
#[ignore]
fn review_challenge_cost() {
    let Some(model) = load_model() else { return };
    let (mut env, owner) = deploy(&model);
    let (alice, carol) = (Acc::new(&mut env.sim), Acc::new(&mut env.sim));
    let node = env.add_node(&owner, "node");
    let mut pts: Vec<(usize, usize)> = vec![];
    let mut prev = None;
    for t in 1..=T_MAX {
        let key = (step::PLAN.attn(t), step::PLAN.ffn(t));
        if prev.is_some() && Some(key) != prev && t >= 96 {
            pts.push((t - 1, (t - 1).saturating_sub(192).max(1)));
            pts.push((t, t.saturating_sub(192).max(1)));
        }
        prev = Some(key);
    }
    pts.push((T_MAX, T_MAX - 192));
    pts.push((T_MAX, 128));
    pts.dedup();
    let mut worst: Vec<(f64, usize, String, usize)> = vec![];
    for (t, s) in pts {
        let q = synth(t, s, 3, 0);
        let (states, hs, ans) = model.states(&q);
        let n = hs.len() + 1;
        let r = env.request_fast(&alice, &q, dec!(100));
        let id = events::<RequestCreated>(&r, "RequestCreated")[0].request_id;
        env.respond(&node, id, &ans, &hs, dec!(100)).expect_commit_success();
        let names = labels(t);
        let n0 = 1 + step::PLAN.pieces(t, false) as usize + step::PLAN.pieces(t, true) as usize;
        for k in (0..n0).chain([n - 1]) {
            let sin = state_in(&states, k);
            let r = env.challenge(&carol, id, k as u16, &hs, &sin);
            fails(&r, "response holds");
            println!("REVIEW challenge t={t:3} s={s:3} {:22} {} ({} KB)", names[k], cu(&r), sin.len() / 1024);
            worst.push((exec_m(&r), t, names[k].clone(), sin.len()));
        }
    }
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for w in worst.iter().take(10) {
        println!("REVIEW WORST challenge exec {:.2} M t={} {} ({} KB in)", w.0, w.1, w.2, w.3 / 1024);
    }
    assert!(worst[0].0 < 100.0);
}

// ------------------------------------------------------------------------------------------------ golden trace

/// The golden trace of node/ (node/golden/trace.json: ~56 requests, T = 2..320, the four kinds, 2-32 options, edge
/// ids and positions) through the contract's WASM in the Radix Engine: every StepExecuted hash and the answer must
/// equal the file, which the node checks at start. Long: ~3.400 steps.
///   cargo test --release --test engine golden_trace_on_ledger -- --ignored --nocapture   (GOLDEN_LIMIT=n: first n)
#[test]
#[ignore]
fn golden_trace_on_ledger() {
    let Some(model) = load_model() else { return };
    let g: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("../../node/golden/trace.json").unwrap()).unwrap();
    assert_eq!(g["engine"].as_str().unwrap().as_bytes(), ENGINE);
    let limit = std::env::var("GOLDEN_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let (mut env, _owner) = deploy(&model);
    let bob = Acc::new(&mut env.sim);
    let u16s = |v: &serde_json::Value| -> Vec<u16> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect() };
    let (mut n, mut nsteps) = (0, 0);
    let t0 = std::time::Instant::now();
    for r in g["requests"].as_array().unwrap().iter().take(limit) {
        let i = &r["input"];
        let q = Req { s: i["s"].as_u64().unwrap() as u16, kind: i["kind"].as_u64().unwrap() as u8, ans: i["ans"].as_u64().unwrap() as u16,
            opts: u16s(&i["opts"]), ids: u16s(&i["ids"]), pos: u16s(&i["pos"]) };
        // StepExecuted of the answer step repeats the last state hash
        let mut want: Vec<Hash> = r["hashes"].as_array().unwrap().iter().map(|h| Hash::from_str(h.as_str().unwrap()).unwrap()).collect();
        want.push(*want.last().unwrap());
        let alice = Acc::new(&mut env.sim);
        let t = q.ids.len();
        let rq = env.request(&alice, &q, dep(t));
        let id = events::<RequestCreated>(&rq, "RequestCreated")[0].request_id;
        env.crank(&bob, id, 0, &want);
        let got: Option<DecisionAnswer> = env.call(&bob, "result", manifest_args!(id)).expect_commit(true).output(1);
        let got = got.expect("no answer");
        let a = &r["answer"];
        let span = a["span"].as_array().map(|s| (s[0].as_u64().unwrap() as u16, s[1].as_u64().unwrap() as u16));
        let probs: Vec<u32> = a["probs"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!((got.kind, got.probs, got.pick, got.span), (a["kind"].as_u64().unwrap() as u8, probs, a["pick"].as_u64().unwrap() as u32, span),
            "{}: answer differs", r["name"]);
        n += 1;
        nsteps += want.len();
        println!("GOLDEN ok {} ({} steps, {:.0} s so far)", r["name"].as_str().unwrap(), want.len(), t0.elapsed().as_secs_f64());
    }
    println!("GOLDEN on ledger: {n} requests, {nsteps} steps, all equal to node/golden/trace.json");
}
