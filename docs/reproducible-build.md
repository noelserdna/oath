# Reproducible build and code identity

Oath answers for a contract it did not compile. Before it serves or watches, it reads the deployed package's code from
the Gateway, hashes it (Blake2b-256, the `CodeHash` the Radix Engine stores), and compares it with
`node/code-identity.json`. That file is only worth something if anyone can rebuild the contract from this repository
and get the same hash. This page explains how.

## The hashes

| | Code hash | Size | Built |
|---|---|---|---|
| Deployed v0.5 (`package_tdx_2_1ph09ngj…`) | `91783df8672cf16eb10515835fa6e27835b01706792b96cace12668efb67caae` | 420,022 B | as deployed (path-dependent) |
| Portable reference (same sources) | `6af8e1c23a97c86e0e073ff1e1d8b47a15c79c54b874c5e88faaed8e5b134631` | 419,028 B | `build.sh portable` |

Both come from the same sources: `blueprints/decision-engine/src/lib.rs`, `blueprints/decision-engine/Cargo.lock`
and `vendor/exacto` (crate `tinydecide-int`), with Rust 1.92.0 and scrypto-compiler 1.4.0, through the same
compiler options and `wasm-opt` passes as `scrypto build`.

## Why the deployed hash depends on paths

The v0.5 package was built without path remapping. Its WASM therefore contains, in the messages of panic locations:

- the absolute path of each registry crate under `$CARGO_HOME` (`…/registry/src/index.crates.io-…/scrypto-1.4.0/…`);
- the absolute path of the engine, a path dependency (`<root>/crates/tinydecide-int/src/…`);
- the toolchain's `std` (`$RUSTUP_HOME/toolchains/1.92.0-x86_64-unknown-linux-gnu/…`);
- the **line and column** of every panic, `assert!`, `expect` and `unwrap`.

On top of that, Cargo hashes the absolute path of a path dependency outside the package's workspace into its crate
metadata. That changes symbol names and, with them, the order of functions in the WASM: two checkouts at different
paths give the same strings but tens of kilobytes of different bytes.

Two consequences for this repository:

1. `lib.rs` and `vendor/exacto/src` are **byte-identical** to the deployed sources, comments included. Moving one line
   above a panic changes the code.
2. Oath keeps the engine in `vendor/exacto`, but the deployed build had it at `crates/tinydecide-int`. The build tool
   **stages** the sources in the original layout before compiling:

   ```
   <root>/blueprints/decision-engine/   (Cargo.toml pointed back at ../../crates/tinydecide-int)
   <root>/crates/tinydecide-int/        (vendor/exacto)
   <root>/rust-toolchain.toml
   ```

## Modes

```bash
tools/repro-build/build.sh portable              # stage at /tmp/radix-repro/src, remap paths; expect 6af8e1c2…
tools/repro-build/build.sh as-deployed <root>    # stage at <root>, no remapping; expect 91783df8… at the original paths
tools/repro-build/build.sh in-place              # quick local build, path-dependent
```

Output: `blueprints/decision-engine/target/repro/{package.wasm, package.rpd, code_hash.txt}`. The script prints `MATCH`
or `DIFFERENT` against the expected hash. `oath deploy` refuses to publish a `package.wasm` that is not this build.

**Portable** proves, from any machine and any user (x86_64 Linux, Rust 1.92.0), that this repository holds the same
sources as the build of reference. It is the mode new deployments should use: their hash is then the same for
everyone.

**As deployed** proves that this repository's sources are exactly the code running on Stokenet. It needs the
original paths. They are not secret, since they are inside the deployed code, and you can read them from there:

```bash
# the deployed code, from the public Gateway
curl -s https://stokenet.radixdlt.com/state/entity/details -H 'content-type: application/json' \
  -d '{"addresses":["package_tdx_2_1ph09ngjsm4purxm0jh87eyhaupyqf9kk7m5794k6xa7y8wyvhlzngj"]}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0]["details"]["codes"]["items"][0]["code_hex"])' \
  | xxd -r -p > deployed.wasm
b2sum -l 256 deployed.wasm                                   # 91783df8…caae
strings deployed.wasm | grep -oE '/[^ ]*/crates/tinydecide-int/' | sort -u   # <root>/crates/tinydecide-int/
strings deployed.wasm | grep -oE '/[^ ]*/registry/src/' | sort -u            # $CARGO_HOME/registry/src/
strings deployed.wasm | grep -oE '/[^ ]*/toolchains/[^/]*/' | sort -u        # $RUSTUP_HOME/toolchains/…
```

Then recreate those paths and build there, for example in a container (x86_64 Linux) whose `HOME`, `CARGO_HOME` and
`RUSTUP_HOME` are the ones you read, with Rust 1.92.0 and `wasm32-unknown-unknown` installed, and an empty directory
at `<root>`:

```bash
tools/repro-build/build.sh as-deployed <root>
```

On the original build machine itself, where `$HOME`, `$CARGO_HOME` and the toolchain are already at those paths but
`<root>` is taken by another checkout, a private mount namespace lends the path without touching what is there:

```bash
mkdir -p /tmp/stage-root
unshare --user --map-root-user --mount bash -c \
  'mount --bind /tmp/stage-root <root> && tools/repro-build/build.sh as-deployed <root>'
```

## Verified

On 23-12-2026, on an x86_64 Linux machine (WSL2), from a fresh checkout of this repository:

- `build.sh portable` → `6af8e1c2…4631`, 419,028 B: **MATCH** with the portable reference.
- `build.sh as-deployed <root>` (original paths, through the mount namespace above) → `91783df8…caae`, 420,022 B:
  **MATCH** with the code of the v0.5 package on Stokenet.

## Adding a deployment

1. `tools/repro-build/build.sh portable` and keep `code_hash.txt`.
2. `cd blueprints/decision-engine && cargo test --release --test export -- --ignored` writes `target/stokenet`
   (package, publish manifest, word chunks); replace `target/stokenet/package.wasm` with the portable
   `target/repro/package.wasm` if you deploy the portable build.
3. `DEPLOY_STATE=<new>.json oath deploy`. It refuses a package that is not the reproducible build, and prints the line
   to add to `node/code-identity.json`.
