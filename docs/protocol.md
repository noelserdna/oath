# Protocol reference: DecisionEngine v0.5, fast mode

The contract in `blueprints/decision-engine` runs TinyDecide inside the ledger in two ways. The **crank** computes
every step on the ledger, one transaction each. The **fast mode** is what Oath serves: a node answers off ledger and
the ledger only computes the one step in dispute. Both share the sealed weights and the step plan.

## Steps and commitments

A request of `t` tokens (message `s` + question) runs `steps(t)` steps: the embedding, the 24 half layers (in pieces
for long requests, so that every step fits in one transaction), and the answer. Up to T = 96 that is 26 steps; at
T = 318, 134. The state after each step has a canonical byte encoding (`State::encode`, and
`decode(b).encode() == b`). A response commits to `hashes[0..steps-1]`, the Blake2b-256 of the state after every step
but the last, plus the answer; the contract stores only `trace_root = Blake2b-256(hashes concatenated)`, and the list
travels in the `ResponseSubmitted` event.

## Methods (fast mode and nodes)

| Method | Who | What |
|---|---|---|
| `set_fast(node_fee, min_bond, respond_secs, window_secs, min_stake, assign_secs)` | owner, before `seal` | fixes the fast-mode parameters with the model |
| `register(name, stake)` | anyone | locks `min_stake`, mints a soulbound node badge, joins `active` |
| `leave(proof)` / `withdraw_stake(proof)` | node | stop taking requests; after `window_secs` with no open responses, take the stake back |
| `request_fast(ids, pos, s, kind, ans, opts, text, bond, payment)` | anyone | pays `node_fee`, names the bond (≥ `min_bond`), gets a ticket; assigned to `active[id mod n]` |
| `respond(proof, id, answer, hashes, bond)` | node with badge | the assigned node until `exclusive_until` (creation + `assign_secs`), then any active node, until `respond_by` |
| `challenge(id, k, hashes, state_in)` | anyone, until `challenge_by` | re-runs step k; wins if the result differs from `hashes[k]` (or from the answer, for the last step) |
| `finalize(proof, id)` | the responding node, after the window | fee + bond to the node; the answer becomes firm |
| `refund(ticket)` | requester | no response by `respond_by`: the fee; after a rejection: fee + half the bond |
| `result(id)` | anyone | only firm answers |

States: `Open → Responded → Paid | Rejected → Refunded`, and `Open` (past `respond_by`) `→ Refunded`. Deadlines for
`respond` and `challenge` are inclusive (`at_or_before`); `finalize` and `refund` need the deadline strictly passed.

## Challenge

- `k = 0`: the contract recomputes the embedding from the stored request.
- `k > 0`: `Blake2b(state_in)` must equal `hashes[k-1]`, and the state must belong to that request (`t`, `s`). The
  contract runs step `k` (`piece_step`, or the answer head for the last step).
- If the result matches, the transaction fails with "response holds" and nothing changes. If it differs: half the
  bond goes to the challenger; the fee and the other half are credited to the requester's ticket; the node's whole
  stake moves to `slashed` (a vault with no way out) and the node leaves `active`.

Completeness: a false response has a first false hash j, and the state before it (`hashes[j-1]`) is correct, so
anyone with the engine can build `state_in`. Soundness: with every hash correct, winning needs a second preimage of
Blake2b-256 or a non-deterministic engine.

## Events

`RequestCreated` (the full input and the mode, so that nodes need not read component state), `ResponseSubmitted`
(answer and hashes), `ResponseRejected`, `NodeRegistered`, `NodeLeft`, `NodeSlashed`, `DecisionReady`, `Refunded`,
plus `StepExecuted` for the crank. Oath only counts events emitted by the component itself: another component in the
same transaction can emit events with the same names.

## v0.5 parameters on Stokenet

`node_fee` 5 XRD, `min_bond` 100 XRD, `min_stake` 500 XRD, `assign_secs` 20, `window_secs` 300, `respond_secs` 600,
`model_id` `a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c`. Addresses in
`deployments/stokenet-v0.5.json`.

## Source comments

`blueprints/decision-engine/src/lib.rs` and `vendor/exacto/src` are kept byte-identical to the sources the deployed
package was built from (see `reproducible-build.md`). Their comments refer to design records (ADR numbers, bench
sections) of the research project Oath grew out of; this page and the README summarise what they decided.
