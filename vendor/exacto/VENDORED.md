# vendor/exacto — pinned copy of Exacto

**Exacto** is the integer-only, `no_std`, bit-exact TinyDecide engine (crate `tinydecide-int`). It is published on
its own, in a separate (private) repository. Oath keeps a pinned copy here so that the node and the blueprint build
on their own, without network access to that repository.

| | |
|---|---|
| Crate | `tinydecide-int` 0.1.0 (the crate name is kept: it is part of the deployed code) |
| Upstream | Exacto, private repository (crate `tinydecide-int`) |
| Pinned state | the sources the DecisionEngine v0.5 package on Stokenet was built from (`ENGINE` in `src/identity.rs`) |
| License | Apache-2.0 |
| Local changes | **none**. Every file under `src/` and `tables/` is byte-identical to upstream at that state |

Why no changes, not even to comments: the deployed package embeds the source path, **line and column** of every
panic location of this crate. Moving one line changes the contract's code hash, and the node would then refuse a
contract it was not built for. See `docs/reproducible-build.md`.

The tests under `tests/` that need exported weights look for them at `../../models/int12` relative to this
directory (the upstream layout) and print a note and pass when they are absent. `cargo test` here runs the
self-contained ones; the node's golden trace covers the rest with the real weights.

To update: replace this directory with the new upstream state, rebuild with `tools/repro-build/build.sh portable`,
publish, and add the new code hash to `node/code-identity.json`.
