"""Export TinyDecide to the integer blobs of Exacto (`tinydecide-int`): 12-bit inputs, fixed calibrated scales.

By default the calibration is read from tools/calibration.json (the value ranges recorded once with the official
float forward pass on 300 texts: 150 SMS + 150 DAO proposals, seed 7, 3 questions each, margin 1.05). From those
ranges and the official weights the export is pure element-wise arithmetic, so it gives the same bytes on any
machine: tools/fetch-model.sh checks them against tools/int12.sha256 and Oath checks the resulting model_id.

  python3 tools/export_int.py                         # frozen calibration (what the deployed contract holds)
  python3 tools/export_int.py --calibrate SMS DAO     # recalibrate from your own texts (a different model_id!)
     SMS: JSON list of {"text"}; DAO: JSON list of {"title", "body"}; writes tools/calibration.json first

Writes models/int12/{embed,word,head,attn0..11,ffn0..11}.bin and units.json (the real value of one integer unit of
each state, for comparisons).

Fixed-point conventions (all checked by the crate's validate_* functions):
  * state after a step: i16 in a per-step unit; the two operands of each residual sum share that unit
    (LayerNorm is scale-free, so only resolution matters): R = max(|x|, |sublayer out|) * margin / 32767
  * matvec inputs: 12-bit affine, scale and zero point per tensor; outputs: q, k 12 bits and v 8 bits
    with one unit per head, o and fc2 16 bits in the residual unit, fc 16 bits in units of 1/256 (GELU)
  * attention scores in units of 1/256 nat; attention output in Q16 of the v unit
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/tinydecide"
OUT = ROOT / "models/int12"
sys.path.insert(0, str(MODEL / "python"))
from tinydecide import TinyDecide            # noqa: E402
from tinydecide import engine as E           # noqa: E402

f32, f64 = np.float32, np.float64
MARGIN, HMARGIN = 1.05, 1.5
L, D, HID = 12, 256, 768
OFFSET12, QMAX = 1 << 20, 4095

QS_CAL = [
    {"type": "noul", "text": "This message is a sincere apology"},
    {"type": "noul", "text": "This proposal requests funds"},
    {"type": "noul", "text": "This is spam or not a genuine proposal"},
    {"type": "choice", "text": "Which category does this proposal belong to?",
     "options": ["treasury", "technical", "governance", "community"]},
    {"type": "score", "text": "How urgent is this message?", "options": ["not urgent", "somewhat urgent", "very urgent"]},
    {"type": "span", "text": "Extract the time or date."},
    {"type": "choice", "text": "What is the tone?", "options": ["friendly", "neutral", "angry", "sad", "excited"]},
    {"type": "noul", "text": "The sender is asking a question"},
    {"type": "choice", "text": "Which app should handle this?",
     "options": ["calendar", "restaurants", "maps", "music", "messages", "weather", "banking"]},
]


CALIBRATION = ROOT / "tools/calibration.json"


def texts(sms_path, dao_path):
    sms = [r["text"] for r in json.loads(Path(sms_path).read_text())]
    dao = [r["title"] + ". " + r["body"] for r in json.loads(Path(dao_path).read_text())]
    rng = np.random.default_rng(7)
    sms, dao = [sms[i] for i in rng.permutation(len(sms))], [dao[i] for i in rng.permutation(len(dao))]
    return sms[:150] + dao[:150], sms[150:210] + dao[150:210]


class Cap(TinyDecide):
    """The official float forward pass, recording value ranges and the state after every step."""

    def setup(self):
        self.stats, self.trace = {}, []
        return self

    def see(self, key, x):
        x = np.asarray(x, dtype=f64).reshape(-1, np.asarray(x).shape[-1])
        lo, hi = x.min(axis=0), x.max(axis=0)
        if key in self.stats:
            a, b = self.stats[key]
            lo, hi = np.minimum(a, lo), np.maximum(b, hi)
        self.stats[key] = (lo, hi)

    def hidden(self, enc):
        cfg = self.cfg
        ids, pos = np.asarray(enc["ids"]), np.asarray(enc["pos"])
        mask = E._allowed(enc["blk"], E._continues(enc["kind"], cfg["fusion"]), True)
        raw = (self.w("m.word.weight")[ids].astype(f64) + self.w("m.posemb.weight")[pos].astype(f64)
               + self.w("m.type0").astype(f64)).astype(f32)
        n = E._layernorm(raw, self.w("m.eln.weight"), self.w("m.eln.bias"), cfg["ln_eps"])
        self.see("eln", n)
        x = E._linear(n, self.w("m.proj.weight"), self.w("m.proj.bias"))
        trace = [x]
        for l in range(cfg["layers"]):
            p = f"m.blocks.{l}."
            self.see(f"{l}.x", x)
            q, k, v = (E._linear(x, self.w(p + a + ".weight"), self.w(p + a + ".bias")) for a in "qkv")
            for a, z in zip("qkv", (q, k, v)):
                self.see(f"{l}.{a}", z)
            y = self._attend(q, k, v, mask, cfg["heads"], 1 / math.sqrt(cfg["d"] / cfg["heads"]))
            self.see(f"{l}.y", y)
            ol = E._linear(y, self.w(p + "o.weight"), self.w(p + "o.bias"))
            self.see(f"{l}.o", ol)
            x = E._layernorm(ol + x, self.w(p + "ln1.weight"), self.w(p + "ln1.bias"), cfg["ln_eps"])
            self.see(f"{l}.m", x)
            trace.append(x)
            h = E._linear(x, self.w(p + "fc.weight"), self.w(p + "fc.bias"))
            self.see(f"{l}.fc", h)
            g = E._gelu(h)
            self.see(f"{l}.g", g)
            f2 = E._linear(g, self.w(p + "fc2.weight"), self.w(p + "fc2.bias"))
            self.see(f"{l}.f2", f2)
            x = E._layernorm(f2 + x, self.w(p + "ln2.weight"), self.w(p + "ln2.bias"), cfg["ln_eps"])
            trace.append(x)
        self.see("final", x)
        self.trace = trace
        return x

    def calibrate_heads(self, enc, x):
        hq = E._layernorm(x, self.w("h.norm.weight"), self.w("h.norm.bias"), 1e-5)
        self.see("hq", hq)
        for q in enc["qs"]:
            if q["type"] in ("choice", "score"):
                s = int(q["type"] == "score")
                self.see(f"qa{s}", E._linear(hq[q["ans"]][None], self.w(f"h.A.{s}.weight")))
                self.see(f"ov{s}", E._linear(hq[q["opt"]], self.w(f"h.O.{s}.weight")))


def raw_q4(meta, buf, name):
    e = next(t for t in meta["tensors"] if t["name"] == name)
    rows, cols = e["shape"]
    nb = cols // 32
    nib = np.frombuffer(buf, np.uint8, rows * nb * 16, e["offset"]).reshape(rows, nb, 16)
    sc = (np.frombuffer(buf, "<u2", rows * nb, e["scale_offset"]).astype(np.uint32) << 16).view(f32)
    return nib, sc.reshape(rows, nb).astype(f64)


def raw_i8(meta, buf, name):
    e = next(t for t in meta["tensors"] if t["name"] == name)
    rows = e["shape"][0]
    q = np.frombuffer(buf, np.int8, int(np.prod(e["shape"])), e["offset"]).reshape(rows, -1)
    return q, np.frombuffer(buf, "<f4", rows, e["scale_offset"]).astype(f64)


def i32(a):
    a = np.asarray(np.round(a), dtype=np.int64)
    assert np.abs(a).max(initial=0) < 2 ** 31, "i32 overflow"
    return a.astype("<i4").tobytes()


def i64(a):
    return np.asarray(a, dtype=np.int64).astype("<i8").tobytes()


def header(magic, bits, layer):
    return magic.encode() + bytes([bits, layer, 0, 0])


class Export:
    def __init__(self, m, buf):
        self.m, self.meta, self.buf, self.st = m, m.meta, buf, m.stats

    def maxabs(self, key, cols=None):
        lo, hi = self.st[key]
        if cols is not None:
            lo, hi = lo[cols], hi[cols]
        return float(max(-lo.min(), hi.max()))

    def affine(self, key):
        lo, hi = self.st[key]
        lo, hi = min(lo.min() * MARGIN, 0.0), max(hi.max() * MARGIN, 1e-6)
        s = (hi - lo) / QMAX
        return s, int(round(-lo / s))

    def imap(self, units, s, zp):
        """per block: q = clamp((x * mult + bias) >> 24, 0, 4095) for x in `units` (one per block)"""
        units = np.asarray(units, dtype=f64)
        mult = np.round(units / s * 2 ** 24)
        return b"".join(i32([m]) + i64([zp * 2 ** 24 + 2 ** 23]) for m in mult)

    def mat(self, name, s_in, zp, u_out, bias, pad_nb=None, max_mult=2 ** 21):
        nib, sc = raw_q4(self.meta, self.buf, name)
        rows, nb = sc.shape
        M = sc * s_in
        U = np.abs(M).max(axis=1) / 32767
        U[U == 0] = 1e-30
        m = np.round(M / U[:, None]).astype(np.int64)
        ratio = U / np.broadcast_to(np.asarray(u_out, dtype=f64), U.shape)
        shift = int(math.floor(math.log2(max_mult / ratio.max())))
        assert 1 <= shift < 63, shift
        mult = np.round(ratio * 2 ** shift)
        B = np.round(np.asarray(bias, f64) / u_out * 2 ** shift).astype(np.int64) + (1 << (shift - 1))
        w = np.concatenate([(nib & 15).astype(np.int64) - 8, (nib >> 4).astype(np.int64) - 8], axis=2)
        stat = (m * (OFFSET12 + zp * w.sum(axis=2))).sum(axis=1)
        if pad_nb:
            extra = pad_nb - nb
            nib = np.concatenate([nib, np.full((rows, extra, 16), 0x88, np.uint8)], axis=1)
            m = np.concatenate([m, np.zeros((rows, extra), np.int64)], axis=1)
        blob = nib.tobytes() + m.astype("<i2").tobytes() + i32(mult) + i64(B) + i64(stat)
        return blob, shift

    def norm(self, prefix, u_out, scale=1.0, nbits=20):
        """LayerNorm output (n * w + bias) >> S, n = normalized value * 2^nbits / scale"""
        g, b = self.m.w(prefix + ".weight").astype(f64), self.m.w(prefix + ".bias").astype(f64)
        r = g * scale / u_out
        S = nbits + int(math.floor(math.log2(2 ** 30 / np.abs(r).max())))
        return i32(r * 2 ** (S - nbits)) + i64(np.round(b / u_out * 2 ** S) + 2 ** (S - 1)), S

    def run(self):
        meta, m = self.meta, self.m
        R_a = [max(self.maxabs(f"{l}.x"), self.maxabs(f"{l}.o")) * MARGIN / 32767 for l in range(L)]
        R_f = [max(self.maxabs(f"{l}.m"), self.maxabs(f"{l}.f2")) * MARGIN / 32767 for l in range(L)]
        R_end = self.maxabs("final") * MARGIN / 32767
        units = [R_a[0]]
        OUT.mkdir(parents=True, exist_ok=True)
        heads = [slice(h * 64, (h + 1) * 64) for h in range(4)]
        for l in range(L):
            p = f"m.blocks.{l}."
            s_x, zp_x = self.affine(f"{l}.x")
            uq = [self.maxabs(f"{l}.q", c) * MARGIN / 2047 for c in heads]
            uk = [self.maxabs(f"{l}.k", c) * MARGIN / 2047 for c in heads]
            uv = [self.maxabs(f"{l}.v", c) * MARGIN / 127 for c in heads]
            row = lambda u: np.repeat(u, 64)                       # noqa: E731
            q, sq = self.mat(p + "q.weight", s_x, zp_x, row(uq), m.w(p + "q.bias"))
            k, sk = self.mat(p + "k.weight", s_x, zp_x, row(uk), m.w(p + "k.bias"))
            v, sv = self.mat(p + "v.weight", s_x, zp_x, row(uv), m.w(p + "v.bias"))
            ratio = np.array(uq) * np.array(uk) / 8 * 256
            ssc = int(math.floor(math.log2(2 ** 30 / ratio.max())))
            score = i32(ratio * 2 ** ssc)
            s_y, zp_y = self.affine(f"{l}.y")
            om = self.imap(np.repeat(uv, 2) / 65536, s_y, zp_y)
            o, so = self.mat(p + "o.weight", s_y, zp_y, R_a[l], m.w(p + "o.bias"))
            nrm, sn = self.norm(p + "ln1", R_f[l])
            blob = (header("TDA1", 12, l) + bytes([sq, sk, sv, ssc, so, sn, 0, 0]) + self.imap([R_a[l]] * 8, s_x, zp_x)
                    + q + k + v + score + om + o + nrm)
            (OUT / f"attn{l}.bin").write_bytes(blob)
            units.append(R_f[l])
            # feed-forward
            s_m, zp_m = self.affine(f"{l}.m")
            fc, sfc = self.mat(p + "fc.weight", s_m, zp_m, 1 / 256, m.w(p + "fc.bias"))
            assert self.maxabs(f"{l}.fc") < 120, "fc output past the 16-bit range of 1/256 units"
            s_g, zp_g = self.affine(f"{l}.g")
            gm = self.imap([1 / 2048] * 24, s_g, zp_g)
            fc2, sf2 = self.mat(p + "fc2.weight", s_g, zp_g, R_f[l], m.w(p + "fc2.bias"))
            u_next = R_a[l + 1] if l + 1 < L else R_end
            nrm, sn = self.norm(p + "ln2", u_next)
            blob = (header("TDF1", 12, l) + bytes([sfc, sf2, sn, 0, 0, 0, 0, 0]) + self.imap([R_f[l]] * 8, s_m, zp_m)
                    + fc + gm + fc2 + nrm)
            (OUT / f"ffn{l}.bin").write_bytes(blob)
            units.append(u_next)
        self.embed(R_a[0])
        self.head()
        (OUT / "units.json").write_text(json.dumps({"state": units}))
        return units

    def embed(self, u_out):
        nib, sc = raw_q4(self.meta, self.buf, "m.word.weight")
        pq, ps = raw_i8(self.meta, self.buf, "m.posemb.weight")
        t0 = self.m.w("m.type0").astype(f64)
        bound = 8 * np.abs(sc).max() + 128 * np.abs(ps).max() + np.abs(t0).max()
        u_e = bound / (2 ** 19 - 256)
        wm = np.frombuffer(i32(sc / u_e), np.uint8).reshape(-1, 16)
        word = header("TDW1", 0, 0) + np.concatenate([wm, nib.reshape(-1, 64)], axis=1).tobytes()
        (OUT / "word.bin").write_bytes(word)
        s_e, zp_e = self.affine("eln")
        nrm, sn = self.norm("m.eln", s_e, scale=math.sqrt(128), nbits=24)
        # fold the zero point into the bias: q = y / s_e + zp
        w, b = nrm[:4 * 128], np.frombuffer(nrm[4 * 128:], "<i8") + zp_e * (1 << sn)
        proj, sp = self.mat("m.proj.weight", s_e, zp_e, u_out, self.m.w("m.proj.bias"), pad_nb=8)
        blob = (header("TDE1", 12, 0) + bytes([sn, sp, 0, 0, 0, 0, 0, 0]) + i32(t0 / u_e) + i32(ps / u_e)
                + pq.tobytes() + w + i64(b) + proj)
        (OUT / "embed.bin").write_bytes(blob)

    def head(self):
        m, meta = self.m, self.meta
        u_h = self.maxabs("hq") * MARGIN / 32767
        nrm, sn = self.norm("h.norm", u_h)
        T = meta["temp"]
        nw = m.w("h.noul.weight").astype(f64).reshape(-1)
        out = nrm + i32(nw * u_h / T[1] * 2 ** 24) + i64([round(float(m.w("h.noul.bias")[0]) / T[1] * 2 ** 24)])
        shifts = [sn]
        for s in (0, 1):
            u_qa = self.maxabs(f"qa{s}") * HMARGIN / 32767
            u_ov = self.maxabs(f"ov{s}") * HMARGIN / 32767
            parts = []
            for nm, u in ((f"h.A.{s}.weight", u_qa), (f"h.O.{s}.weight", u_ov)):
                q, rs = raw_i8(meta, self.buf, nm)
                r = rs * u_h / u
                sh = int(math.floor(math.log2(2 ** 28 / r.max())))
                parts += [q.tobytes() + i32(r * 2 ** sh)]
                shifts.append(sh)
            tz = T[2] if s == 1 else T[0]
            zr = u_qa * u_ov * math.exp(float(m.w("h.scale")[s])) / math.sqrt(meta["cfg"]["dh_head"]) / tz * 256
            zs = int(math.floor(math.log2(2 ** 23 / zr)))
            shifts.append(zs)
            out += parts[0] + parts[1] + i64([round(zr * 2 ** zs)])
        out += self.span(u_h)
        (OUT / "head.bin").write_bytes(header("TDH2", 16, 0) + bytes(shifts + [0]) + out)

    def span(self, u_h):
        """span section: logits in 1/256 units already divided by temp[3], see head.rs"""
        m, meta = self.m, self.meta
        T3, dh = meta["temp"][3], meta["cfg"]["dh_head"]
        q = {n: raw_i8(meta, self.buf, f"h.{n}.weight") for n in ("sq", "sk", "eq", "es", "ek")}
        const = u_h * u_h * 256 / (math.sqrt(dh) * T3)
        zs0 = int(math.floor(math.log2(2 ** 23 / const)))
        zm = round(const * 2 ** zs0)
        cm = q["sk"][1] * q["sq"][1]
        sc = int(math.floor(math.log2(2 ** 30 / np.abs(cm).max())))
        em1, em2 = q["eq"][1] * q["ek"][1], q["es"][1] * q["ek"][1]
        se = int(math.floor(math.log2(2 ** 30 / max(np.abs(em1).max(), np.abs(em2).max()))))
        ss, es = zs0 + sc, zs0 + se
        assert 1 <= ss < 127 and 1 <= es < 127, (ss, es)
        smax = meta["format"]["span_max"]
        snw = m.w("h.snull.weight").astype(f64).reshape(-1)
        out = bytes([ss, es, smax, 0, 0, 0, 0, 0]) + i32(snw * u_h / T3 * 2 ** 24)
        out += i64([round(float(m.w("h.snull.bias")[0]) / T3 * 2 ** 24)])
        out += b"".join(q[n][0].tobytes() for n in ("sq", "sk", "eq", "es", "ek"))
        out += i32(cm * 2 ** sc) + i32(em1 * 2 ** se) + i32(em2 * 2 ** se) + i64([zm, zm])
        return out


def calibrated_model(sms_path, dao_path):
    m = Cap.load(MODEL).setup()
    cal, _ = texts(sms_path, dao_path)
    for i, t in enumerate(cal):
        qs = [QS_CAL[(i + j) % len(QS_CAL)] for j in range(3)]
        enc = E.encode_request(m.tok, m.meta, t, qs)
        m.calibrate_heads(enc, m.hidden(enc))
    return m


def save_calibration(stats):
    """Only what Export reads: the global min and max of every recorded value, and per head for q, k and v."""
    st = {}
    for k, (lo, hi) in stats.items():
        e = {"lo": float(lo.min()).hex(), "hi": float(hi.max()).hex()}
        if k.split(".")[-1] in ("q", "k", "v"):
            e["lo_heads"] = [float(lo[h * 64:(h + 1) * 64].min()).hex() for h in range(4)]
            e["hi_heads"] = [float(hi[h * 64:(h + 1) * 64].max()).hex() for h in range(4)]
        st[k] = e
    CALIBRATION.write_text(json.dumps({"format": "oath-calibration-1", "stats": st}, indent=0, sort_keys=True))


def load_calibration():
    """Rebuilds (lo, hi) arrays that give Export exactly the reductions it was calibrated with."""
    c = json.loads(CALIBRATION.read_text())
    assert c["format"] == "oath-calibration-1", c["format"]
    stats = {}
    for k, e in c["stats"].items():
        if "lo_heads" in e:
            lo = np.repeat([float.fromhex(x) for x in e["lo_heads"]], 64)
            hi = np.repeat([float.fromhex(x) for x in e["hi_heads"]], 64)
            assert lo.min() == float.fromhex(e["lo"]) and hi.max() == float.fromhex(e["hi"])
        else:
            lo, hi = np.array([float.fromhex(e["lo"])]), np.array([float.fromhex(e["hi"])])
        stats[k] = (lo, hi)
    return stats


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--calibrate":
        m = calibrated_model(sys.argv[2], sys.argv[3])
        save_calibration(m.stats)
        print("wrote", CALIBRATION)
    m = TinyDecide.load(MODEL)
    m.stats = load_calibration()
    units = Export(m, (MODEL / "model.bin").read_bytes()).run()
    print("units of the state after each step:", " ".join(f"{u:.3g}" for u in units))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
