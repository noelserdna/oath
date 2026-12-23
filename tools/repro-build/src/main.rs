//! Reproducible build of a Scrypto package: the same compiler, options and wasm-opt passes as `scrypto build` and
//! `Compile::compile(.., CompileProfile::Standard)` (scrypto-compiler 1.4.0), in a clean target directory of its own,
//! and the Blake2b-256 of the code: the CodeHash the engine stores for the package, which the Gateway returns as
//! `code_hash_hex` and Oath checks against node/code-identity.json.
//!
//!   repro-build <package dir> <out dir> --portable
//!   repro-build <package dir> <out dir> --stage-root <dir>
//!   repro-build <package dir> <out dir>                      (in place: path-dependent, for local checks only)
//!
//! Writes <out dir>/package.wasm, package.rpd (definition, manifest SBOR) and code_hash.txt, and prints the hash.
//!
//! Both staged modes first lay the sources out as they were when the deployed package was built:
//!   <root>/blueprints/<package>, <root>/crates/tinydecide-int (from vendor/exacto), <root>/rust-toolchain.toml,
//! with the path dependency in the staged Cargo.toml pointed back at crates/tinydecide-int. Cargo hashes the absolute
//! path of a path dependency outside the package's workspace into its crate metadata, which changes symbol names and
//! so the order of functions in the WASM: the layout and the root must be the same string on every machine.
//!
//! --portable stages at a fixed root (/tmp/radix-repro/src) and adds --remap-path-prefix for that root, $CARGO_HOME
//! and the toolchain, so that the code is the same for any checkout, user and host.
//!
//! --stage-root <dir> stages at <dir> and builds without remapping, exactly as the packages on Stokenet were built:
//! their code embeds the absolute source paths of panic locations (registry crates under $CARGO_HOME, the path
//! dependency, the toolchain's std), so it only reproduces when <dir>, $CARGO_HOME and the toolchain are at the
//! paths of the original build machine (docs/reproducible-build.md explains how to read them from the deployed code).
use radix_common::prelude::*;
use scrypto_compiler::*;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    let (Some(dir), Some(out)) = (a.first(), a.get(1)) else {
        eprintln!("usage: repro-build <package dir> <out dir> [--portable | --stage-root <dir>]");
        std::process::exit(1);
    };
    let portable = a.iter().any(|x| x == "--portable");
    let stage_root = a.iter().position(|x| x == "--stage-root").map(|i| PathBuf::from(a.get(i + 1).expect("--stage-root <dir>")));
    let mut dir = fs::canonicalize(dir).expect("package dir");
    let repo = env::var("REPRO_ROOT").map(PathBuf::from).unwrap_or_else(|_| dir.parent().unwrap().parent().unwrap().to_path_buf());
    let staged_root = if portable { Some(PathBuf::from(STAGE)) } else { stage_root };
    if let Some(root) = &staged_root {
        dir = stage(&repo, &dir, root);
    }
    let out = PathBuf::from(out);
    fs::create_dir_all(&out).unwrap();
    let out = fs::canonicalize(out).unwrap();
    let mut b = ScryptoCompiler::builder();
    b.manifest_path(dir.join("Cargo.toml"));
    // a clean target directory of its own, nothing left over from earlier builds; without --portable it is
    // <package>/target/repro/target, where the deployed packages were built (build scripts see this path)
    let target = if portable { PathBuf::from("/tmp/radix-repro/target") } else { dir.join("target/repro/target") };
    let _ = fs::remove_dir_all(&target);
    b.target_directory(&target);
    if portable {
        let mut f = RustFlags::for_scrypto_compilation();
        for (from, to) in remaps(&dir) {
            f.push_flag(format!("--remap-path-prefix={}={to}", from.display()));
        }
        b.env("RUSTFLAGS", EnvironmentVariableAction::Set(f.encode_as_rust_flags()));
        b.env("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS", EnvironmentVariableAction::Set(f.encode_as_rust_flags()));
        b.env("CARGO_ENCODED_RUSTFLAGS", EnvironmentVariableAction::Set(f.encode_as_cargo_encoded_rust_flags()));
    }
    let arts = b.compile().unwrap_or_else(|e| panic!("build failed: {e:?}"));
    assert_eq!(arts.len(), 1, "one package per directory");
    let code = &arts[0].wasm.content;
    let h = hash(code).to_string();
    fs::write(out.join("package.wasm"), code).unwrap();
    fs::write(out.join("package.rpd"), manifest_encode(&arts[0].package_definition.content).unwrap()).unwrap();
    fs::write(out.join("code_hash.txt"), format!("{h}\n")).unwrap();
    let _ = fs::remove_dir_all(&target);
    let mode = if portable { " (portable)" } else if staged_root.is_some() { " (staged, as deployed)" } else { " (in place)" };
    println!("{} {} bytes code_hash {h}{mode}", dir.display(), code.len());
}

/// Fixed root where --portable builds.
const STAGE: &str = "/tmp/radix-repro/src";

/// Where Oath keeps the engine, and where the deployed build had it (relative to the root).
const VENDORED: &str = "vendor/exacto";
const ORIGINAL: &str = "crates/tinydecide-int";

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let name = e.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let (src, dst) = (e.path(), to.join(&name));
        if e.file_type().unwrap().is_dir() {
            copy_dir(&src, &dst);
        } else {
            fs::copy(&src, &dst).unwrap();
        }
    }
}

/// Lays out <root>/blueprints/<package>, <root>/crates/tinydecide-int and <root>/rust-toolchain.toml from the
/// repository and returns the staged package directory (not canonicalized: on macOS /tmp is a link to /private/tmp,
/// and the path cargo sees must be the same string everywhere). <root> must be empty, absent, or an earlier stage.
fn stage(repo: &Path, dir: &Path, root: &Path) -> PathBuf {
    let repo = fs::canonicalize(repo).unwrap();
    let rel = dir.strip_prefix(&repo).expect("package outside the repository").to_path_buf();
    assert!(root.is_absolute(), "the stage root must be an absolute path");
    if root.exists() {
        // the fixed portable root belongs to this tool; a root given by the user is only reused if empty or ours
        let earlier = root.join(".repro-stage").exists() || root == Path::new(STAGE);
        let empty = fs::read_dir(root).map(|mut d| d.next().is_none()).unwrap_or(false);
        assert!(earlier || empty, "{} is not empty and not an earlier stage: refusing to overwrite it", root.display());
        for e in fs::read_dir(root).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() { fs::remove_dir_all(&p).unwrap() } else { fs::remove_file(&p).unwrap() }
        }
    }
    fs::create_dir_all(root).unwrap();
    fs::write(root.join(".repro-stage"), "staged by tools/repro-build; safe to delete\n").unwrap();
    let pkg = root.join(&rel);
    copy_dir(dir, &pkg);
    copy_dir(&repo.join(VENDORED), &root.join(ORIGINAL));
    for f in ["rust-toolchain.toml"] {
        if repo.join(f).exists() {
            fs::copy(repo.join(f), root.join(f)).unwrap();
        }
    }
    // the staged Cargo.toml points at the original location of the engine, as in the deployed build
    let toml = fs::read_to_string(pkg.join("Cargo.toml")).unwrap();
    let depth = "../".repeat(rel.components().count());
    let (from, to) = (format!("path = \"{depth}{VENDORED}\""), format!("path = \"{depth}{ORIGINAL}\""));
    assert!(toml.contains(&from), "{} does not depend on {VENDORED}", pkg.join("Cargo.toml").display());
    fs::write(pkg.join("Cargo.toml"), toml.replace(&from, &to)).unwrap();
    env::set_var("REPRO_ROOT", root);
    pkg
}

/// Path prefixes that end up in the code, longest first, and what they become: the staged root (the path
/// dependency), $CARGO_HOME (registry crates) and the toolchain sysroot (std).
fn remaps(dir: &Path) -> Vec<(PathBuf, &'static str)> {
    let mut v = vec![];
    let root = env::var("REPRO_ROOT").ok().map(PathBuf::from).unwrap_or_else(|| dir.to_path_buf());
    v.push((root, "/src"));
    let cargo_home = env::var("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env::var("HOME").unwrap()).join(".cargo"));
    v.push((cargo_home, "/cargo"));
    let sysroot = Command::new("rustc").current_dir(dir).args(["--print", "sysroot"]).output().expect("rustc");
    v.push((PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim().to_string()), "/rustc-sysroot"));
    v
}
