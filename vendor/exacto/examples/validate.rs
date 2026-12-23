//! Check every exported blob in a directory against the bounds the kernels rely on.
use tinydecide_int::{embed, head, step, Q12};

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("blob directory"));
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let mut bad = 0;
    let mut show = |name: &str, r: Result<(), step::StepError>| {
        println!("{name:10} {r:?}");
        bad += r.is_err() as u32;
    };
    show("embed", embed::validate_embed::<Q12>(&rd("embed.bin"), &rd("word.bin")));
    for l in 0..12 {
        show(&format!("attn{l}"), step::validate_attn::<Q12>(&rd(&format!("attn{l}.bin"))));
        show(&format!("ffn{l}"), step::validate_ffn::<Q12>(&rd(&format!("ffn{l}.bin"))));
    }
    show("head", head::validate_head(&rd("head.bin")));
    std::process::exit(bad as i32);
}
