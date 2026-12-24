<p align="center">
  <img src="assets/banner.jpg" alt="An amber wax seal on an ink-blue contract, with a row of steps and exactly one step checked" width="100%">
  <br><img src="assets/banner.svg" alt="Oath: fast AI answers on Radix, sworn on a bond. Trust, but verify one step." width="100%">
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-151821?style=flat-square">
  <img alt="Network: Stokenet" src="https://img.shields.io/badge/network-Stokenet-E9A426?style=flat-square">
  <img alt="Scrypto 1.4.0" src="https://img.shields.io/badge/Scrypto-1.4.0-151821?style=flat-square">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/Rust-1.92-151821?style=flat-square">
  <img alt="Model: TinyDecide 10.4M" src="https://img.shields.io/badge/model-TinyDecide%2010.4M-E9A426?style=flat-square">
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-8C8F9C?style=flat-square">
</p>

<p align="center"><a href="README.es.md">Leer en español</a></p>

# Oath

**Fast AI answers on Radix, sworn on a bond.**

Oath is an optimistic inference node for Radix. A smart contract asks a question about a piece of text; an Oath node
answers in seconds and puts up a bond behind the answer. Anyone may challenge it, and the ledger then re-runs
**one step** of the model to settle the dispute. If the node lied, it loses its bond and its stake.

The model is [TinyDecide](https://huggingface.co/TheREZOR/TinyDecide) (10.4 M parameters, Apache-2.0), executed with
integer-only arithmetic so that the node and the contract compute the same bits. The contract is `DecisionEngine`
v0.5, live on Stokenet.

> *Trust, but verify one step.*


> **Live on Radix mainnet.** A sentiment classifier runs *inside* a smart contract on Radix mainnet, in one
> transaction (~0.35 XRD), with the same integer approach as this engine. Try it with your Radix Wallet:
> **[ia.aprendescrypto.com](https://ia.aprendescrypto.com)** · the paper (EN/ES) is linked there.

## Why

Running a model inside a contract is possible: `DecisionEngine` does it with a *crank*, one model step per
transaction. But a full crank costs what it costs:

| | Crank (the ledger computes everything) | Oath (optimistic) |
|---|---|---|
| Time to an answer | 2 to 11 minutes | **2 to 3 seconds** after the request |
| Network cost per request | 35 to 435 XRD | **2 to 4 XRD** (request, response and payout) |
| Transactions | 26 to 134 | 3 |
| Who computes | the ledger, every step | one node, off ledger; the ledger only on a challenge |

Oath keeps the guarantee and drops the bill. The ledger stays the judge, but it only works when someone disputes an
answer, and then only on the step in dispute.

## What for

For contracts that need an **AI decision they can verify**, rather than an oracle they must believe:

- route or tag a message (`choice`: 2 to 32 options);
- a yes/no judgement with a probability (`noul`: "this message is negative");
- a score on an ordered scale (`score`: "how urgent is this?");
- extract a span (`span`: "the time or date").

One request carries one message (up to 127 tokens, English) and one question. The answer is final when the challenge
window closes, and `result` only ever returns final answers.

Oath makes an answer **verifiable**, not **wise**. TinyDecide is a small model: on some questions it ties a keyword
rule, and anyone holding the public weights can search for inputs that fool it. Use it where a wrong answer is
bounded, and choose a bond that matches what is at stake.

## How it works

```mermaid
sequenceDiagram
    autonumber
    participant R as Requester
    participant C as DecisionEngine (Stokenet)
    participant N as Oath node (assigned)
    participant M as Another Oath node
    participant W as Watcher (anyone)

    Note over N,M: register(name, 500 XRD stake): open to anyone,<br/>soulbound node badge, joins the active list
    R->>C: request_fast(message, question, bond ≥ 100 XRD) + 5 XRD fee
    C-->>N: RequestCreated: assigned = active[id mod n]
    Note over N: computes the full trace off ledger<br/>(same integer engine as the contract)
    N->>C: respond(answer, hash of every intermediate state) + bond
    Note over C: stores Blake2b(trace) and locks the bond
    alt assigned node silent for 20 s
        M->>C: respond(...) (relay: any active node may answer)
    end
    C-->>W: ResponseSubmitted (answer + hashes)
    W->>W: recomputes the trace, compares hash by hash
    alt every hash matches
        Note over C: challenge window (300 s) closes
        N->>C: finalize: fee + bond back to the node
        R->>C: result(id): the answer, now final
    else first false hash at step k
        W->>C: challenge(id, k, hashes, state before k)
        Note over C: checks the state against hash k−1,<br/>re-runs step k alone, finds a different hash
        C->>W: half the bond
        Note over C: the node's whole stake is locked in `slashed`,<br/>the node leaves the active list
        R->>C: refund(ticket): the other half of the bond + the 5 XRD fee
    end
    opt nobody answers within 600 s
        R->>C: refund: the fee comes back
    end
```

**Open registration.** Anyone may run a node by locking `min_stake` (500 XRD on the v0.5 deployment). The node badge
cannot be withdrawn from its account, so badges cannot be traded or moved.

**Turns and relay.** Requests are assigned in turn (`id mod n` over the active nodes, in order of registration).
The assigned node answers alone for 20 s; after that, any active node may answer. No races, no wasted transactions,
and a node that is down does not block a request.

**One step is enough.** The node commits to the hash of the state after every step (embedding, each piece of the 24
half layers, answer). If the answer is false, there is a first false hash; the state before it is correct and anyone
can compute it. The contract re-runs that single step (the largest fits in one transaction, 85.7 M of the 100 M
execution units) and the lie is proven. If every hash is right, a challenge cannot win: the engine is deterministic and
the state encoding is canonical.

**What lying costs.** The whole stake (at least 500 XRD) plus half the bond. A node that challenges itself still loses
its stake.

**Before it serves, the node checks itself.** `oath serve` and `oath watch` refuse to start unless:

1. the component's `model_id` is the hash of the local weights (`a16fd5ab…` for v0.5);
2. this build reproduces the golden trace bit for bit (56 requests, T = 2 to 320, every question type; `node/golden`);
3. the code of the deployed package hashes to the value in `node/code-identity.json` (`91783df8…caae` for v0.5).

## Results

Measured on Stokenet in December 2026, with figures as recorded.

**Honest answers** (v0.4, one node):

| Request length (T) | Crank steps | Answer after the request | Native trace | Network: request + response + payout | Crank |
|---|---|---|---|---|---|
| 25-41 | 26 | **2.3-2.8 s** alone; 5-9 s queued | 45-67 ms | 2.2 XRD | 35-90 XRD, ~2 min |
| 127 | 50 | 9 s (queued) | 221 ms | 2.5 XRD | ~150 XRD, ~4 min |
| 151-152 | 62 | 9-12 s (queued) | 263-271 ms | 2.7 XRD | 166-185 XRD, ~5 min |
| 318 | 134 | 13-17 s (queued) | 640-680 ms | 3.5 XRD | 414-435 XRD, ~11 min |

The requester also pays the node's 5 XRD fee (a payment to the node, not a network cost).

**Lies.** The node was told to lie at six different kinds of step. The watcher challenged **all six successfully**,
6 to 16 s after each lie:

| T | False step | Challenge: execution | Tx size | Challenge cost | Reward | Back to requester |
|---|---|---|---|---|---|---|
| 26 | 0 (embedding) | 19.1 M | 1.2 KB | 1.1 XRD | 50 | 55 |
| 127 | 25 | 38.1 M | 67 KB | 8.4 XRD | 50 | 55 |
| 152 | 61 (answer) | 15.0 M | 80 KB | 8.5 XRD | 52 | 57 |
| 318 | 3 (queries, with K/V) | 68.9 M | **412 KB** | 42.8 XRD | 98 | 103 |
| 318 | 1 (K/V) | 52.3 M | 168 KB | 18.7 XRD | 98 | 103 |
| 318 | 132 (last state) | 62.0 M | 168 KB | 19.2 XRD | 98 | 103 |

Challenging true steps, altered input states, answering without a badge and early refunds all failed on the ledger
with the expected reason.

**Two nodes, open registration** (v0.5, nodes on two different machines and accounts, one watcher):

| Test | Result |
|---|---|
| 8 requests in a row | 4 to each node by turn, answered in 2.5-4.5 s, **no failed transaction**; all verified and paid |
| Relay (one node stopped) | its request answered by the other node 25 s after creation (20 s exclusive + 5 s) |
| Lie at step 13 | challenged 4 s after the response (29.6 M, 3.6 XRD); 500 XRD stake locked for good; the node left the turn |
| Leaving | `withdraw_stake` before the window: refused; after it: 500 XRD back |

**On our own gateway.** The same node and watcher ran against **Periscope**, a light gateway of our own over a full
Stokenet node, instead of the public Gateway: three requests answered and verified (4.8, 7.8 and 9.2 s from confirmed
request to confirmed response, sent back to back), and the ledger report identical to the public Gateway's on 14 of
14 requests.

## Quick start

Requirements: Linux or macOS, Rust 1.92.0 with `wasm32-unknown-unknown` (picked up from `rust-toolchain.toml`),
Python 3 with `numpy`, `curl`. On macOS the blueprint needs a `clang` with a wasm32 target (Homebrew LLVM:
`export CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang`).

```bash
# 1. Weights: download TinyDecide at a pinned commit, check SHA-256, export the integer blobs, check them again
tools/fetch-model.sh

# 2. Build the node
cd node && cargo build --release && cd ..
alias oath="$PWD/node/target/release/oath"

# 3. Offline checks
oath model-id          # a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c
oath golden-check      # 56 requests, every state hash equal to the golden trace
oath trace examples/requests_fast.json   # state hashes and answers, natively

# 4. Read-only checks against Stokenet (no transaction)
oath identity          # model_id, golden trace and the deployed package's code hash
oath report            # every fast request of the v0.5 deployment, from the ledger
```

Commands that **submit transactions** (Stokenet test XRD only; keys live in `~/.oath/`, mode 600, and are never
printed):

```bash
cd tools/stokenet && cargo build --release && cd ../..
STOKENET_KEY=crank tools/stokenet/target/release/stokenet keygen    # a node key
STOKENET_KEY=crank tools/stokenet/target/release/stokenet faucet    # test XRD

NODE_KEY=crank  oath register my-node     # locks 500 XRD, gets the node badge
NODE_KEY=crank  oath serve                # answer assigned requests, collect after the window
WATCH_KEY=crank2 oath watch               # verify every answer, challenge the first false step
oath request examples/requests_fast.json  # ask (key "main"; BOND=... to choose the bond)
```

`GATEWAY=<url>` points the node at another gateway. A watcher should not read from the same source as the node it
watches. `DEPLOY_STATE=<file>` selects another deployment (`oath deploy` publishes a new one from
`blueprints/decision-engine`).

## Security model

What Oath guarantees: a final answer is the one the model gives on that input, or someone was paid to prove it is not.

What that rests on:

- **At least one honest watcher online during the window** (300 s on v0.5). Anyone can watch; nothing stops you
  from watching your own requests.
- **The bond covers what is at stake.** The requester chooses the bond (at least `min_bond`). A challenge costs mostly
  the transaction's size (about 0.1 XRD per KB; the largest state is ~410 KB, about 43 XRD), so `oath request`
  defaults to 4 × the worst challenge for that length.
- **A source of ledger data the watcher trusts.** Radix has no light client and the Gateway serves no inclusion
  proofs. Run your own gateway (as with Periscope) or cross-check several.
- **Determinism.** Node and contract run the same integer engine (Exacto), and the node checks the deployed code hash
  and the golden trace before it starts.

Known costs and edges:

- A challenge pays for its transaction even if another challenger wins the race. With one watcher per request this
  does not arise.
- Only badge holders may respond, so nobody can copy a node's answer from the mempool and collect its fee.
- A node that answers garbage only delays the request: it loses its stake, and the requester gets the fee and half the
  bond back and can ask again.
- Integrity is not quality: the weights are public, so inputs that fool the model can be searched offline.

## Limits

- Stokenet only. Mainnet is out of scope for now.
- Demonstrated at small scale: two nodes and one watcher, run by the same team.
- English only; up to 127 message tokens plus the question (T ≤ 320 in total).
- The v0.5 parameters (`node_fee` 5, `min_bond` 100, `min_stake` 500 XRD, 20 s turn, 300 s window, 600 s to respond)
  are fixed when the model is sealed; a new deployment can choose others.

## Repository

| Path | What |
|---|---|
| `node/` | the Oath node and watcher (`oath` binary), golden trace and expected code hashes |
| `blueprints/decision-engine/` | the `DecisionEngine` v0.5 blueprint (crank + optimistic mode + open registration) and its simulator tests |
| `tools/stokenet/` | minimal Stokenet client: keys, faucet, manifests, submit, Gateway |
| `tools/repro-build/` | reproducible build and code hash of the blueprint |
| `tools/fetch-model.sh`, `tools/export_int.py` | weights: download, check, export to integer blobs |
| `deployments/` | public addresses of the v0.5 deployment |
| `examples/` | sample requests (also the real requests of the golden trace) |
| `vendor/exacto/` | pinned copy of Exacto, the integer engine (crate `tinydecide-int`) |
| `vendor/tinydecide/` | the official TinyDecide Rust runtime, for its tokenizer |
| `docs/` | protocol reference and reproducible build |

Public addresses of the v0.5 deployment on Stokenet:

- component `component_tdx_2_1cpfmgc3jpmqemunr0vtrsvzzfmksx727c2sjje3trsxuvfcur20u5y`
- package `package_tdx_2_1ph09ngjsm4purxm0jh87eyhaupyqf9kk7m5794k6xa7y8wyvhlzngj` (code hash `91783df8…caae`)

## Build and test

```bash
(cd node && cargo test --release)                         # node, incl. the golden trace if the weights are there
(cd blueprints/decision-engine && cargo test --release)   # the blueprint in the Radix Engine simulator
(cd vendor/exacto && cargo test --release)                # the integer engine
tools/repro-build/build.sh portable                       # code hash, path-independent
```

The deployed package can be rebuilt bit for bit; [docs/reproducible-build.md](docs/reproducible-build.md) explains
how, and why the deployed hash depends on the build machine's paths.

## Roadmap

- **DecisionEngine v0.6** (in progress, not in this repository): an exposure cap per node, a bond that grows with the
  request length, a bounty for challengers paid from slashed stakes, deadlines by epoch and time, `finalize` callable
  by anyone, and a `model_id` that also binds the engine's tables. It passes its simulator tests but has not been
  deployed, so Oath ships the v0.5 contract it was tested against on the ledger.
- Portable builds for every new deployment, so anyone can check the code hash from any machine.
- More watchers, on independent data sources.

## The name

An oath is a promise with something at stake. An Oath node swears to every answer with a bond, and the ledger holds
it to its word, one step at a time.

## License

Apache-2.0, see [LICENSE](LICENSE). TinyDecide belongs to its authors and is used under Apache-2.0; see
[NOTICE](NOTICE). The weights are not part of this repository.
