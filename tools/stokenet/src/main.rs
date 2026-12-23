//! Stokenet client for Oath (see lib.rs). The test key lives in ~/.oath/stokenet.key (mode 600),
//! outside the repository, and is never printed. Stokenet only.
//!
//! stokenet keygen | address | balance | faucet
//! stokenet run <manifest.rtm> [-D NAME=value]... [--blob file]...   (placeholders ${ACCOUNT} ${FAUCET} ${XRD}
//!   ${BLOB0}.. are replaced; the notary key signs, so the account's owner badge is present)
use radix_common::prelude::*;
use stokenet::*;
use std::{env, fs};

fn print_and_exit(out: serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    if out["status"] == "Rejected" {
        std::process::exit(2);
    }
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    let who = env::var("STOKENET_KEY").unwrap_or_else(|_| "main".into());
    match a.first().map(|s| s.as_str()) {
        Some("keygen") => {
            let p = key_path(&who);
            if !p.exists() {
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                let mut b = [0u8; 32];
                getrandom::getrandom(&mut b).unwrap();
                fs::write(&p, hex::encode(b)).unwrap();
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
            }
            println!("{}", enc(account(&key(&who))));
        }
        Some("address") => println!("{}", enc(account(&key(&who)))),
        Some("pubkey") => println!("{}", hex::encode(key(&who).public_key().0)),
        Some("balance") => println!("{}", balance(&enc(account(&key(&who))))),
        Some("faucet") => {
            let k = key(&who);
            let m = "CALL_METHOD Address(\"${FAUCET}\") \"lock_fee\" Decimal(\"10\");\nCALL_METHOD Address(\"${FAUCET}\") \"free\";\n\
                CALL_METHOD Address(\"${ACCOUNT}\") \"try_deposit_batch_or_abort\" Expression(\"ENTIRE_WORKTOP\") None;\n";
            print_and_exit(submit(manifest(m, &k, &[], vec![]), &k));
        }
        Some("run") => {
            let k = key(&who);
            let text = fs::read_to_string(&a[1]).unwrap();
            let mut defs = vec![];
            let mut blobs = vec![];
            let mut i = 2;
            while i < a.len() {
                match a[i].as_str() {
                    "-D" => {
                        let (n, v) = a[i + 1].split_once('=').unwrap();
                        defs.push((n.to_string(), v.to_string()));
                        i += 2;
                    }
                    "--blob" => {
                        let b = fs::read(&a[i + 1]).unwrap();
                        defs.push((format!("BLOB{}", blobs.len()), hex::encode(hash(&b).0)));
                        blobs.push(b);
                        i += 2;
                    }
                    x => panic!("unknown argument {x}"),
                }
            }
            print_and_exit(submit(manifest(&text, &k, &defs, blobs), &k));
        }
        _ => eprintln!("usage: stokenet keygen|address|pubkey|balance|faucet|run <manifest> [-D N=v] [--blob f]"),
    }
}
