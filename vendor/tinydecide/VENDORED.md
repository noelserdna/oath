# vendor/tinydecide — official TinyDecide Rust runtime (tokenizer only)

Copy of `rust/` (Cargo.toml, Cargo.lock, README.md, src/) from the official model repository
[TheREZOR/TinyDecide](https://huggingface.co/TheREZOR/TinyDecide), commit
`aa745b73a2db9a43bce731f0e8e5c90a6899fe2c`, licensed Apache-2.0 by its authors. Unmodified; the examples, tests and
everything else in that repository are not copied.

Oath uses only its WordPiece tokenizer and the `Meta` type of `meta.json`, to encode requests exactly as the
official engines do (`node/src/encode.rs`). The weights and `meta.json` are not here: `tools/fetch-model.sh` downloads
them from the same commit and checks their SHA-256.
