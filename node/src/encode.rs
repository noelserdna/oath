//! Request encoding: the token ids, positions and question indices the contract takes. Port of
//! `TinyDecide::encode_request` (vendor/tinydecide/src/engine.rs, TinyDecide, Apache-2.0) for one question,
//! with the official WordPiece tokenizer (it matched the official Python engine on 149/149 requests).
use std::fs;
use tinydecide::tokenizer::WordPiece;
use tinydecide::Meta;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Noul = 0,
    Choice = 1,
    Score = 2,
    Span = 3,
}

impl Kind {
    pub fn parse(s: &str) -> Kind {
        match s {
            "noul" => Kind::Noul,
            "choice" => Kind::Choice,
            "score" => Kind::Score,
            "span" => Kind::Span,
            _ => panic!("unknown question type {s}"),
        }
    }
}

/// What `request` / `request_fast` take: ids and positions of the t tokens, the first s the message (with the
/// state marker), the answer token and the option tokens (indices into ids).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    pub ids: Vec<u16>,
    pub pos: Vec<u16>,
    pub s: u16,
    pub kind: u8,
    pub ans: u16,
    pub opts: Vec<u16>,
}

pub struct Encoder {
    tok: WordPiece,
    meta: Meta,
}

impl Encoder {
    pub fn load(model_dir: &str) -> Encoder {
        let mut meta: Meta = serde_json::from_str(&fs::read_to_string(format!("{model_dir}/meta.json")).unwrap()).unwrap();
        let tk = &meta.tokenizer;
        let tok = WordPiece::new(&tk.vocab, &tk.unk, &tk.prefix, tk.max_chars).unwrap();
        meta.tokenizer.vocab = Vec::new();
        Encoder { tok, meta }
    }

    fn sp(&self, n: &str) -> u32 {
        *self.meta.specials.get(n).unwrap_or_else(|| panic!("missing special token {n}"))
    }

    pub fn encode(&self, text: &str, kind: Kind, question: &str, options: &[String]) -> Result<Encoded, String> {
        let f = &self.meta.format;
        let st = self.tok.encode_until(text, f.ts_max - 1);
        let n = st.ids.len().min(f.ts_max - 1);
        let mut ids: Vec<u32> = vec![self.sp("<|state|>")];
        ids.extend_from_slice(&st.ids[..n]);
        let mut pos: Vec<usize> = (0..ids.len()).collect();
        let s = ids.len();
        let n_opt = options.len();
        let k_max = f.k_max.unwrap_or(usize::MAX);
        match kind {
            Kind::Choice | Kind::Score if n_opt < 2 || n_opt > k_max => return Err(format!("needs 2 to {k_max} options")),
            Kind::Noul | Kind::Span if n_opt > 0 => return Err("takes no options".into()),
            _ => {}
        }
        let ti = ["<|choice|>", "<|noul|>", "<|score|>", "<|span|>"][match kind {
            Kind::Choice => 0,
            Kind::Noul => 1,
            Kind::Score => 2,
            Kind::Span => 3,
        }];
        let mut b: Vec<u32> = vec![self.sp(ti)];
        b.extend(self.tok.encode(question).ids);
        let mut opt_local = vec![];
        if !options.is_empty() {
            b.push(self.sp("<|sep|>"));
            let mk = if kind == Kind::Choice { self.sp("<|o|>") } else { self.sp("<|lv|>") };
            for o in options {
                b.extend(self.tok.encode(o).ids);
                opt_local.push(b.len());
                b.push(mk);
            }
        }
        let ans_local = b.len();
        b.push(self.sp("<|ans|>"));
        if b.len() > f.q_max {
            return Err(format!("question too long ({} tokens, max {})", b.len(), f.q_max));
        }
        for (j, &id) in b.iter().enumerate() {
            ids.push(id);
            pos.push(f.p_q + j);
        }
        Ok(Encoded {
            ids: ids.iter().map(|&x| x as u16).collect(),
            pos: pos.iter().map(|&x| x as u16).collect(),
            s: s as u16,
            kind: kind as u8,
            ans: (s + ans_local) as u16,
            opts: opt_local.iter().map(|&j| (s + j) as u16).collect(),
        })
    }
}
