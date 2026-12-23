//! stdin: u32 rows, cols, t, shift | Mat blob | inputs u16 [t][cols]; stdout: i16 [t][rows] (12-bit format).
use std::io::{Read, Write};
use tinydecide_int::{swar, Fmt, Mat, Q12};

fn main() {
    let mut b = vec![];
    std::io::stdin().read_to_end(&mut b).unwrap();
    let u = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
    let (rows, cols, t, shift) = (u(0), u(1), u(2), u(3) as u32);
    let n = Mat::byte_len(rows, cols);
    let mat = Mat::parse(&b[16..16 + n], rows, cols, shift);
    let x: Vec<u16> = b[16 + n..].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let x4 = swar::pack::<Q12>(&x, cols, t);
    let mut out = vec![0i16; t.div_ceil(3) * 3 * rows];
    let mut lut = swar::Lut::new(cols);
    for g in 0..t.div_ceil(3) {
        lut.build(&x4[g * cols..(g + 1) * cols]);
        Q12::apply::<16>(&lut, &mat, &mut out[g * 3 * rows..]);
    }
    let o: Vec<u8> = out[..t * rows].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::io::stdout().write_all(&o).unwrap();
}
