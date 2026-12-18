"""NumPy (CPU, float32) reference forward of Muse Glimmer 1.5 30B: the parity oracle for the engine's muse_glimmer port.

The formulas are those of Meta's modeling_muse_glimmer.py (Apache-2.0 code; the weights have their own license), written as
plain float32 ops: centered RMS sandwich norms (input and pre-FFN with rms_norm_eps, post-attention and post-FFN with
post_norm_eps), gated grouped-query attention with the weightless q/k RMS norms and qk_scale_factor on the query, NoPE on
the full-attention layers, a sliding window on the sliding ones, the sigmoid attention gate on its own projection, the dense
SwiGLU FFN, the weightless embedding norm, and `softcap * tanh(logits * output_multiplier / softcap)`.

Weights come from a .basalt pack (`--pack`: NVFP4_PLANES dequantized to float32, the centered norms' "+1" already folded
in) or from the release itself (`--checkpoint`: ModelOpt NVFP4 codes, E4M3 scales and FP32 tensor scale, norms widened with
their "+1"), one layer at a time so the whole model is never float32 in host memory.

    python tools/muse_glimmer_reference.py --pack M.basalt --tokens 1,2,3 --generate 8      # greedy tokens
    python tools/muse_glimmer_reference.py --pack M.basalt --tokens ... --logits-out L.npy  # every row's logits
    python tools/muse_glimmer_reference.py --pack M.basalt --tokens ... --dump DIR         # per-layer streams
    python tools/muse_glimmer_reference.py --pack M.basalt --checkpoint DIR --tokens ...   # the release's weights

Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys

# --threads sets the BLAS pool before numpy loads it
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[_v] = sys.argv[_i + 1]

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "convert"))

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e4m3_table() -> np.ndarray:
    """The E4M3FN byte -> float32 table (0x7F and 0xFF NaN): exp 4 bits bias 7, mantissa 3 bits, subnormals scale 2^-6."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        sign, exp, man = (b >> 7) & 1, (b >> 3) & 15, b & 7
        if exp == 15 and man == 7:
            t[b] = np.nan
            continue
        v = (man / 8.0) * 2.0 ** -6 if exp == 0 else (1.0 + man / 8.0) * 2.0 ** (exp - 7)
        t[b] = -v if sign else v
    return t


E4M3 = _e4m3_table()


def planes_dequant(raw: np.ndarray, total_rows: int, row0: int, rows: int, K: int, scale: float) -> np.ndarray:
    """Rows [row0, row0 + rows) of an NVFP4_PLANES matrix (include/basalt/kernels/nvfp4_planes.hpp) as float32 [rows, K]:
    the E2M1 codes times their UE4M3 group scale (per 16 values) times the matrix's FP32 tensor scale."""
    b_codes = raw[:total_rows * (K // 2)].reshape(total_rows, K // 2)
    scales = raw[total_rows * (K // 2):].reshape(-1)
    idx = np.empty((rows, K), np.uint8)
    c = b_codes[row0:row0 + rows]
    idx[:, 0::2] = c & 0x0F
    idx[:, 1::2] = c >> 4
    x = E2M1[idx]
    r = np.arange(row0, row0 + rows, dtype=np.int64)[:, None]
    g = np.arange(K // 16, dtype=np.int64)[None, :]
    si = ((r // 128) * (K // 64) + g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
    x = x.reshape(rows, K // 16, 16)
    x *= E4M3[scales[si]][:, :, None]
    x *= np.float32(scale)
    return x.reshape(rows, K)


class PackWeights:
    """Tensors of a .basalt pack by Basalt name (`model/muse_glimmer/pack.cpp`), dequantized to float32 per call.
    Centered norms come with their "+1" already folded in (as the pack stores them)."""

    def __init__(self, path: str):
        from model_file import ModelFile
        self.mf = ModelFile(path)
        self.meta = json.loads(self.mf.read("meta"))
        self.kv = self.meta["gguf_kv"]
        self.tens = self.meta["tensors"]
        self.gpath, self.goff, _ = self.mf.at("gguf")
        self.gmap = np.memmap(self.gpath, dtype=np.uint8, mode="r")

    def _raw(self, name: str) -> np.ndarray:
        t = self.tens[name]
        return self.gmap[self.goff + t["offset"]:self.goff + t["offset"] + t["bytes"]]

    def _rows_cols(self, name: str):
        shp = self.tens[name]["shape"]      # gguf [K, rows]
        return shp[1], shp[0]

    def norm(self, name: str) -> np.ndarray:
        t = self.tens[name]
        if t["type"] != "F32":
            raise ValueError(f"{name}: type {t['type']}, expected F32")
        return np.asarray(self._raw(name)).view("<f4").astype(np.float32)

    def linear(self, name: str) -> np.ndarray:
        rows, K = self._rows_cols(name + ".weight")
        t = self.tens[name + ".weight"]
        if t["type"] == "NVFP4_PLANES":
            scale = float(np.asarray(self._raw(name + ".scale")).view("<f4")[0])
            return planes_dequant(self._raw(name + ".weight"), rows, 0, rows, K, scale)
        raise ValueError(f"{name}.weight: type {t['type']}")

    def embed_rows(self, ids) -> np.ndarray:
        return self._rows("token_embd", [int(i) for i in ids])

    def _rows(self, base: str, ids) -> np.ndarray:
        rows, K = self._rows_cols(base + ".weight")
        raw = self._raw(base + ".weight")
        scale = float(np.asarray(self._raw(base + ".scale")).view("<f4")[0])
        b_codes = raw[:rows * (K // 2)].reshape(rows, K // 2)
        scales = raw[rows * (K // 2):].reshape(-1)
        ri = np.asarray(ids, dtype=np.int64)
        c = b_codes[ri]
        idx = np.empty((len(ids), K), np.uint8)
        idx[:, 0::2] = c & 0x0F
        idx[:, 1::2] = c >> 4
        x = E2M1[idx].reshape(len(ids), K // 16, 16)
        r = ri[:, None]
        g = np.arange(K // 16, dtype=np.int64)[None, :]
        si = ((r // 128) * (K // 64) + g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
        x *= E4M3[scales[si]][:, :, None]
        x *= np.float32(scale)
        return x.reshape(len(ids), K)

    def head_logits(self, x: np.ndarray, n_vocab: int) -> np.ndarray:
        rows, K = self._rows_cols("output.weight")
        scale = float(np.asarray(self._raw("output.scale")).view("<f4")[0])
        raw = self._raw("output.weight")
        out = np.empty((x.shape[0], n_vocab), np.float32)
        for r0 in range(0, n_vocab, 4096):
            n = min(4096, n_vocab - r0)
            w = planes_dequant(raw, rows, r0, n, K, scale)
            out[:, r0:r0 + n] = x @ w.T
        return out


class CheckpointWeights(PackWeights):
    """The same names read from the release's NVFP4 safetensors (ModelOpt layout: codes [rows, K/2], E4M3 scales
    [rows, K/16], FP32 tensor scale); the norms widened with their "+1" added, the logits taken over the real vocabulary
    (the pack's extra rows are zero)."""

    LAYER = {
        "attn_norm": "input_layernorm",
        "post_attention_norm": "post_attention_layernorm",
        "ffn_norm": "pre_feedforward_layernorm",
        "post_ffw_norm": "post_feedforward_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_gate": "self_attn.gate_proj",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    }
    GLOBAL = {
        "token_embd": "model.language_model.embed_tokens",
        "output": "lm_head",
        "output_norm": "model.language_model.norm",
    }

    def __init__(self, path: str, pack: str):
        super().__init__(pack)
        self.ck = pathlib.Path(path)
        idx = json.loads((self.ck / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.files = {}
        self.map = idx

    def _file(self, shard: str):
        if shard not in self.files:
            p = self.ck / shard
            with p.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            self.files[shard] = (np.memmap(p, dtype=np.uint8, mode="r"), header, 8 + n)
        return self.files[shard]

    def _tensor(self, name: str) -> np.ndarray:
        if name not in self.map:
            raise KeyError(name)
        m, header, base = self._file(self.map[name])
        h = header[name]
        a, b = h["data_offsets"]
        return m[base + a:base + b], h["dtype"], h["shape"]

    @staticmethod
    def _as(x, dtype: str) -> np.ndarray:
        if dtype == "F32":
            return np.asarray(x).view("<f4")
        if dtype == "BF16":
            return (np.asarray(x).view("<u2").astype(np.uint32) << 16).view(np.float32)
        if dtype == "U8":
            return np.asarray(x)
        raise ValueError(f"dtype {dtype}")

    def _name(self, base: str) -> str:
        if base in self.GLOBAL:
            return self.GLOBAL[base]
        blk, _, rest = base.partition(".")
        if blk == "blk":
            l, _, key = rest.partition(".")
            return f"model.language_model.layers.{l}." + self.LAYER[key]
        raise KeyError(base)

    def norm(self, name: str) -> np.ndarray:
        raw, dt, _ = self._tensor(self._name(name[:-len(".weight")]) + ".weight")
        w = self._as(raw, dt).astype(np.float32)
        return (w + np.float32(1.0)) if name.startswith("blk.") else w

    def _mat_parts(self, base: str, K: int):
        """(codes [rows, K/2], E4M3 scales [rows, K/16], FP32 tensor scale) of an NVFP4 matrix in the release."""
        codes, dt, shp = self._tensor(base + ".weight")
        if dt != "U8":
            raise ValueError(f"{base}.weight: {dt} {shp}, expected U8")
        sc, sdt, sshp = self._tensor(base + ".weight_scale")
        if sdt != "F8_E4M3":
            raise ValueError(f"{base}.weight_scale: {sdt} {sshp}")
        s2, dt2, _ = self._tensor(base + ".weight_scale_2")
        scale = float(self._as(s2, dt2)[0])
        rows = shp[0]
        return np.asarray(codes).reshape(rows, shp[1]), np.asarray(sc).reshape(rows, sshp[1]), scale

    @staticmethod
    def _unpack(c: np.ndarray, scales: np.ndarray, K: int, scale: float) -> np.ndarray:
        n = c.shape[0]
        idx = np.empty((n, K), np.uint8)
        idx[:, 0::2] = c & 0x0F
        idx[:, 1::2] = c >> 4
        x = E2M1[idx].reshape(n, K // 16, 16)
        x *= E4M3[scales][:, :, None]
        x *= np.float32(scale)
        return x.reshape(n, K)

    def _matrix(self, base: str, pack_rows: int, K: int) -> np.ndarray:
        codes, sc, scale = self._mat_parts(base, K)
        if codes.shape != (pack_rows, K // 2):
            raise ValueError(f"{base}.weight: [{codes.shape[0]}, {codes.shape[1] * 2}] vs [{pack_rows}, {K}]")
        return self._unpack(codes, sc, K, scale)

    def linear(self, name: str) -> np.ndarray:
        rows, K = self._rows_cols(name + ".weight")
        return self._matrix(self._name(name), rows, K)

    def embed_rows(self, ids) -> np.ndarray:
        base = self._name("token_embd")
        _, _, shp = self._tensor(base + ".weight_scale")
        K = shp[1] * 16
        codes, sc, scale = self._mat_parts(base, K)
        ri = np.asarray(ids, dtype=np.int64)
        return self._unpack(codes[ri], sc[ri], K, scale)

    def head_logits(self, x: np.ndarray, n_vocab: int) -> np.ndarray:
        _, _, shp = self._tensor(self._name("output") + ".weight_scale")
        K = shp[1] * 16
        out = np.empty((x.shape[0], n_vocab), np.float32)
        base = self._name("output")
        codes, sc, scale = self._mat_parts(base, K)
        for r0 in range(0, n_vocab, 4096):
            n = min(4096, n_vocab - r0)
            w = self._unpack(codes[r0:r0 + n], sc[r0:r0 + n], K, scale)
            out[:, r0:r0 + n] = x @ w.T
        return out


class Config:
    def __init__(self, kv: dict):
        A = "muse_glimmer."
        self.n_layers = int(kv[A + "block_count"])
        self.H = int(kv[A + "embedding_length"])
        self.n_ff = int(kv[A + "feed_forward_length"])
        self.n_head = int(kv[A + "attention.head_count"])
        self.n_kv = int(kv[A + "attention.head_count_kv"])
        self.head_dim = int(kv[A + "attention.key_length"])
        self.eps = float(kv[A + "attention.layer_norm_rms_epsilon"])
        self.post_eps = float(kv[A + "attention.post_norm_epsilon"])
        self.qk_scale = float(kv[A + "attention.qk_scale_factor"])
        self.window = int(kv[A + "attention.sliding_window"])
        self.sliding = [bool(x) for x in kv[A + "attention.sliding_window_pattern"]]
        self.rope_layers = [bool(x) for x in kv[A + "attention.rope_layers"]]
        self.theta = float(kv[A + "rope.freq_base"])
        self.vocab = int(kv[A + "vocab_size"])
        self.softcap = float(kv[A + "final_logit_softcapping"])
        self.multiplier = float(kv[A + "output_multiplier"])
        assert len(self.sliding) == self.n_layers and len(self.rope_layers) == self.n_layers


def rms(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    v = (x * x).mean(-1, keepdims=True)
    y = x * np.power(v + np.float32(eps), np.float32(-0.5))
    return y * w if w is not None else y


def centered(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Centered RMS norm whose (1 + weight) is `w` (folded in the pack, added by the checkpoint source)."""
    return rms(x, w, eps)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


class Cache:
    def __init__(self, n_layers: int):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.pos = 0


class Reference:
    def __init__(self, w: PackWeights):
        self.w = w
        self.c = Config(w.kv)
        self.dump = None
        self._rope = {}

    def rope(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = (int(positions[0]), len(positions))
        if key not in self._rope:
            inv = 1.0 / (np.float32(self.c.theta) ** (np.arange(0, self.c.head_dim, 2, dtype=np.float32) / self.c.head_dim))
            ang = positions.astype(np.float32)[:, None] * inv[None, :]
            emb = np.concatenate([ang, ang], -1)
            self._rope[key] = (np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32))
        return self._rope[key]

    @staticmethod
    def rotate_half(x: np.ndarray) -> np.ndarray:
        h = x.shape[-1] // 2
        return np.concatenate([-x[..., h:], x[..., :h]], -1)

    def layer(self, b: str, x: np.ndarray, pos: np.ndarray, cache: Cache, l: int) -> np.ndarray:
        c = self.c
        w = self.w
        T = x.shape[0]
        A = c.n_head * c.head_dim

        xn = centered(x, w.norm(f"blk.{l}.attn_norm.weight"), c.eps)
        q = (xn @ w.linear(f"blk.{l}.attn_q").T).reshape(T, c.n_head, c.head_dim)
        k = (xn @ w.linear(f"blk.{l}.attn_k").T).reshape(T, c.n_kv, c.head_dim)
        v = (xn @ w.linear(f"blk.{l}.attn_v").T).reshape(T, c.n_kv, c.head_dim)
        gate = xn @ w.linear(f"blk.{l}.attn_gate").T

        q = rms(q, None, c.eps) * np.float32(c.qk_scale)
        k = rms(k, None, c.eps)
        if c.rope_layers[l]:
            cos, sin = self.rope(pos)
            cos, sin = cos[:, None, :], sin[:, None, :]
            q = q * cos + self.rotate_half(q) * sin
            k = k * cos + self.rotate_half(k) * sin

        ck = k if cache.k[l] is None else np.concatenate([cache.k[l], k], 0)
        cv = v if cache.v[l] is None else np.concatenate([cache.v[l], v], 0)
        cache.k[l], cache.v[l] = ck, cv

        S = ck.shape[0]
        group = c.n_head // c.n_kv
        kexp = np.repeat(ck, group, axis=1)
        vexp = np.repeat(cv, group, axis=1)
        scores = np.einsum("thd,shd->hts", q, kexp) * np.float32(c.head_dim ** -0.5)
        qt = pos[:, None]
        ks = np.arange(S)[None, :]
        allowed = ks <= qt
        if c.sliding[l]:
            allowed &= ks > qt - c.window
        scores = np.where(allowed[None], scores, np.float32(-1e30))
        out = np.einsum("hts,shd->thd", softmax(scores), vexp)
        out = out.reshape(T, A) * (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate)))
        o = out @ w.linear(f"blk.{l}.attn_output").T
        x = x + centered(o, w.norm(f"blk.{l}.post_attention_norm.weight"), c.post_eps)

        xn2 = centered(x, w.norm(f"blk.{l}.ffn_norm.weight"), c.eps)
        g = xn2 @ w.linear(f"blk.{l}.ffn_gate").T
        u = xn2 @ w.linear(f"blk.{l}.ffn_up").T
        down = (silu(g) * u) @ w.linear(f"blk.{l}.ffn_down").T
        x = x + centered(down, w.norm(f"blk.{l}.post_ffw_norm.weight"), c.post_eps)
        return x

    def forward(self, ids, cache: Cache):
        c = self.c
        T = len(ids)
        pos = np.arange(cache.pos, cache.pos + T, dtype=np.int64)
        x = rms(self.w.embed_rows(ids), None, c.eps)
        for l in range(c.n_layers):
            x = self.layer(f"blk.{l}.", x, pos, cache, l)
            if self.dump is not None:
                self.dump[f"layer{l}"] = x.copy()
        h = rms(x, self.w.norm("output_norm.weight"), c.eps)
        if self.dump is not None:
            self.dump["hidden"] = h.copy()
        logits = self.w.head_logits(h, c.vocab)
        logits = logits * np.float32(c.multiplier)
        logits = np.float32(c.softcap) * np.tanh(logits / np.float32(c.softcap))
        if self.dump is not None:
            self.dump["logits"] = logits.copy()
        cache.pos += T
        return logits


def greedy(ref: Reference, prompt, n, logits_out=None, dump=None):
    """`n` greedy ids after the prompt; `logits_out` (a list) takes the prompt's rows' logits then each step's."""
    cache = Cache(ref.c.n_layers)
    ref.dump = {} if dump else None
    lg = ref.forward(prompt, cache)
    if logits_out is not None:
        logits_out.append(lg.copy())
    out = []
    for _ in range(n):
        tok = int(np.argmax(lg[-1]))
        out.append(tok)
        lg = ref.forward([tok], cache)
        if logits_out is not None:
            logits_out.append(lg.copy())
    if dump:
        pathlib.Path(dump).mkdir(parents=True, exist_ok=True)
        np.savez(pathlib.Path(dump) / "streams.npz", **ref.dump)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--checkpoint", help="the release directory: the weights from it instead of the pack's")
    ap.add_argument("--tokens", help="comma-separated prompt ids")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--logits-out", help="the prompt's rows' logits (with --tokens), or the generated rows' (with --generate)")
    ap.add_argument("--dump", help="directory: per-layer streams of the prompt (npz)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    w = CheckpointWeights(a.checkpoint, a.pack) if a.checkpoint else PackWeights(a.pack)
    ref = Reference(w)
    if a.tokens is None:
        ap.error("--tokens is required")
    ids = [int(x) for x in a.tokens.split(",")]
    logs = []
    out = greedy(ref, ids, a.generate, logs, a.dump)
    if a.logits_out:
        np.save(a.logits_out, np.concatenate(logs, 0))
    print(json.dumps({"generated": out}))


if __name__ == "__main__":
    main()
