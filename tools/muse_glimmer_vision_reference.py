"""NumPy (CPU, float32) reference forward of Muse Glimmer 1.5's vision tower (50 layers, projector muse_glimmerv).

It reads the checkpoint's `vision/mmproj` section directly from a .basalt pack and runs the same picture/video path as
the engine's CudaEncoder/CpuEncoder: patch embedding over two temporal taps (a still repeats its frame), 32 x 32
position table resampled in the 1.5 `use_ij_pos_encoding` order (or the swapped 1.0 order), 50 ViT layers (16 heads
of 96, axial 2D RoPE, 32 x 32 patch windows on 3 of 4 layers and full attention on every fourth plus the last, exact
erf GELU), ln_post, optional 2 x 2 spatial pool before pixel shuffle 2 for video, the 2-layer erf-GELU adapter and the
weightless perception RMS norm.  All math is float32 (BF16 weights widened once), so this is the high-precision
reference the engine's BF16/FP16 stack is compared against.

    python tools/muse_glimmer_vision_reference.py --pack PACK --image photo.png --out photo.npy
    python tools/muse_glimmer_vision_reference.py --pack PACK --pattern 112x56 --out picture.npy
    python tools/muse_glimmer_vision_reference.py --pack PACK --pattern 112x56 --video --out video.npy
    python tools/muse_glimmer_vision_reference.py --pack PACK --pattern 112x56 --dump /tmp/ref  # all taps

Needs numpy (Pillow for --image).
"""
from __future__ import annotations

import argparse
import math
import pathlib
import struct

# --threads sets the BLAS pool before numpy loads it
import os
import sys

for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[_v] = sys.argv[_i + 1]

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_file import ModelFile  # noqa: E402

MPATCH = 14
MTEMPORAL = 2
MPV = MTEMPORAL * 3 * MPATCH * MPATCH
MPOS = 32
MROPE_PAIRS = 48


def _read_value(fh, t: int):
    names = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if t == 8:
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n).decode("utf-8", "replace")
    if t == 9:
        et, count = struct.unpack("<IQ", fh.read(12))
        if et == 8:
            return [_read_value(fh, 8) for _ in range(count)]
        fmt = names[et]
        size = struct.calcsize("<" + fmt)
        raw = fh.read(size * count)
        return list(struct.unpack(f"<{count}{fmt}", raw))
    fmt = names[t]
    return struct.unpack("<" + fmt, fh.read(struct.calcsize("<" + fmt)))[0]


class Mmproj:
    """The pack's `vision/mmproj` GGUF section, parsed in place; weights are widened to float32 on each read."""

    def __init__(self, pack: str):
        mf = ModelFile(pack)
        path, off, size = mf.at("vision/mmproj")
        self.map = np.memmap(path, dtype=np.uint8, mode="r")
        self.base = int(off)
        self.size = int(size)
        with open(path, "rb") as fh:
            fh.seek(self.base)
            magic = struct.unpack("<I", fh.read(4))[0]
            if magic != 0x46554747:
                raise ValueError("vision/mmproj: not a GGUF file")
            version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if version != 3:
                raise ValueError(f"vision/mmproj: GGUF v{version}")
            self.meta = {}
            for _ in range(n_kv):
                (kn,) = struct.unpack("<Q", fh.read(8))
                key = fh.read(kn).decode("utf-8", "replace")
                (t,) = struct.unpack("<I", fh.read(4))
                self.meta[key] = _read_value(fh, t)
            self.tensors = {}
            for _ in range(n_tensors):
                (nn,) = struct.unpack("<Q", fh.read(8))
                name = fh.read(nn).decode("utf-8", "replace")
                (nd,) = struct.unpack("<I", fh.read(4))
                shape = list(struct.unpack(f"<{nd}Q", fh.read(8 * nd)))
                type_id, rel = struct.unpack("<IQ", fh.read(12))
                self.tensors[name] = (shape, type_id, rel)
            align = int(self.meta.get("general.alignment", 32) or 32)
            hdr = fh.tell() - self.base
            self.data0 = (hdr + align - 1) // align * align
        if self.meta.get("clip.vision.projector_type") != "muse_glimmerv":
            raise ValueError("vision/mmproj: not a muse_glimmerv projector")

    def _raw(self, name: str) -> np.ndarray:
        shape, type_id, rel = self.tensors[name]
        elems = 1
        for d in shape:
            elems *= int(d)
        bytes_per = 4 if type_id == 0 else 2
        start = self.base + self.data0 + rel
        if type_id not in (0, 30):
            raise ValueError(f"{name}: unsupported type {type_id}")
        return self.map[start:start + elems * bytes_per]

    def vector(self, name: str) -> np.ndarray:
        shape, type_id, _ = self.tensors[name]
        if len(shape) != 1:
            raise ValueError(f"{name}: not a vector ({shape})")
        raw = self._raw(name)
        if type_id == 0:
            return np.asarray(raw).view("<f4").astype(np.float32)
        u = np.asarray(raw).view("<u2").astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float32)

    def matrix(self, name: str) -> np.ndarray:
        """[rows, cols] float32 (GGUF shape is [cols, rows], data row-major [rows, cols])."""
        shape, type_id, _ = self.tensors[name]
        if len(shape) != 2:
            raise ValueError(f"{name}: not a matrix ({shape})")
        rows, cols = int(shape[1]), int(shape[0])
        raw = self._raw(name)
        if type_id == 0:
            return np.asarray(raw).view("<f4").astype(np.float32).reshape(rows, cols)
        u = np.asarray(raw).view("<u2").astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float32).reshape(rows, cols)


def fit_size_ratio(w: int, h: int, patch: int, merge: int, max_tokens: int) -> tuple[int, int]:
    f = patch * merge
    ih, iw = h / f, w / f
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = math.sqrt(max_tokens / ratio)
        iw = ih * ratio
    best = None
    for ch in {math.floor(ih), math.ceil(ih)}:
        for cw in {math.floor(iw), math.ceil(iw)}:
            if ch < 1 or cw < 1 or ch * cw > max_tokens:
                continue
            d = abs(ch / cw - h / w)
            if best is None or d < best[0] or (d == best[0] and ch < best[1]):
                best = (d, ch, cw)
    if best is None:
        best = (0.0, max(1, round(ih)), max(1, round(iw)))
    return int(best[2] * f), int(best[1] * f)


def pattern_image(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    out = np.empty((h, w, 3), np.uint8)
    for c in range(3):
        out[:, :, c] = ((xx * 7 + yy * 13 + c * 53) % 256).astype(np.uint8)
    return out


def load_image(path: str, patch: int, merge: int, max_tokens: int) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    tw, th = fit_size_ratio(im.width, im.height, patch, merge, max_tokens)
    if (im.width, im.height) != (tw, th):
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def patch_rows(img: np.ndarray, gx: int, gy: int) -> np.ndarray:
    """[n, 1176] float32 in raster patch order, layout temporal, channel, row, column; each still repeats both taps."""
    h, w = img.shape[:2]
    norm = ((img.astype(np.float32) / np.float32(255.0)) - np.float32(0.5)) / np.float32(0.5)
    out = np.empty((gy * gx, MTEMPORAL, 3, MPATCH, MPATCH), np.float32)
    k = 0
    for py in range(gy):
        for px in range(gx):
            block = norm[py * MPATCH:(py + 1) * MPATCH, px * MPATCH:(px + 1) * MPATCH, :]
            c_h_w = np.transpose(block, (2, 0, 1))
            out[k, 0] = c_h_w
            out[k, 1] = c_h_w
            k += 1
    return out.reshape(gy * gx, MPV)


def gelu_erf(x: np.ndarray) -> np.ndarray:
    # GELU(x) = x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2))); erf via Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    a1, a2, a3, a4, a5, p = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429, 0.3275911
    z = x * np.float32(0.7071067811865475)
    s = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + p * az)
    erf = s * (1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-az * az))
    return (0.5 * x * (1.0 + erf)).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True, dtype=np.float32)
    return ((x - mean) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def hat_taps(S: int, size: int, i: int):
    src = (float(i) + 0.5) * float(S) / float(size) - 0.5
    fl = math.floor(src)
    a = int(fl)
    w0 = max(1.0 - abs(src - fl), 0.0)
    w1 = max(1.0 - abs(src - fl - 1.0), 0.0)
    if a < 0 or a >= S:
        w0 = 0.0
    if a + 1 < 0 or a + 1 >= S:
        w1 = 0.0
    return min(max(a, 0), S - 1), min(max(a + 1, 0), S - 1), np.float32(w0), np.float32(w1)


class Reference:
    def __init__(self, mp: Mmproj):
        v = mp.meta
        self.patch = int(v["clip.vision.patch_size"])
        self.merge = int(v["clip.vision.spatial_merge_size"])
        self.embd = int(v["clip.vision.embedding_length"])
        self.ffn = int(v["clip.vision.feed_forward_length"])
        self.layers = int(v["clip.vision.block_count"])
        self.heads = int(v["clip.vision.attention.head_count"])
        self.proj = int(v["clip.vision.projection_dim"])
        self.merge = int(v["clip.vision.spatial_merge_size"])
        self.pos_h = int(v.get("clip.vision.pos_emb_height", 32))
        self.pos_w = int(v.get("clip.vision.pos_emb_width", 32))
        self.eps = float(v.get("clip.vision.attention.layer_norm_epsilon", 1e-5))
        self.perceps = float(v.get("clip.vision.perception_norm_epsilon", 1e-5))
        self.max_image_tokens = int(v.get("clip.vision.max_image_tokens", 4096))
        self.use_ij = bool(v.get("clip.vision.use_ij_pos_encoding", False))
        self.ratio = int(v.get("clip.vision.video_compression_ratio", 1))
        self.pool = math.isqrt(self.ratio) if self.ratio >= 1 else 0
        if self.pool * self.pool != self.ratio:
            raise ValueError("video_compression_ratio must be a positive perfect square")
        self.win = list(v.get("clip.vision.window_attention_pattern", [0] * self.layers))
        self.window_grid = int(v.get("clip.vision.window_grid", 32))
        if (self.patch, self.embd, self.heads, self.layers, self.proj, self.pos_h, self.pos_w) != (14, 1536, 16, 50, 6656, 32, 32):
            raise ValueError("unexpected Muse Glimmer vision dimensions")
        self.mp = mp
        self.wpatch = mp.matrix("v.patch_embd.weight")
        self.pos = mp.matrix("v.position_embd.weight").reshape(self.pos_h * self.pos_w, self.embd)
        self.pre_w = mp.vector("v.ln_pre.weight")
        self.pre_b = mp.vector("v.ln_pre.bias")
        self.post_w = mp.vector("v.ln_post.weight")
        self.post_b = mp.vector("v.ln_post.bias")

    def _embed(self, patches: np.ndarray, gx: int, gy: int, use_ij: bool) -> np.ndarray:
        n = gx * gy
        x = (patches @ self.wpatch.T).astype(np.float32)
        S = MPOS
        for t in range(n):
            if use_ij:
                row, col, ny, nx = t // gx, t % gx, gy, gx
            else:
                row, col, ny, nx = t // gy, t % gy, gx, gy
            y0, y1, wy0, wy1 = hat_taps(S, ny, row)
            x0, x1, wx0, wx1 = hat_taps(S, nx, col)
            p00 = self.pos[y0 * S + x0]
            p01 = self.pos[y0 * S + x1]
            p10 = self.pos[y1 * S + x0]
            p11 = self.pos[y1 * S + x1]
            x[t] += p00 * (wy0 * wx0) + p01 * (wy0 * wx1) + p10 * (wy1 * wx0) + p11 * (wy1 * wx1)
        return x

    def _attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, gx: int, gy: int, windowed: bool) -> np.ndarray:
        n = gx * gy
        H = self.heads
        D = self.embd // H
        scale = np.float32(1.0 / math.sqrt(D))
        out = np.empty((n, H, D), np.float32)

        def block(idx: np.ndarray) -> None:
            if idx.size == 0:
                return
            qi = q[idx]
            ki = k[idx]
            vi = v[idx]
            # query chunks keep the temporary score matrix bounded for large pictures
            step = 256
            for q0 in range(0, idx.size, step):
                qb = qi[q0:q0 + step]
                sc = np.einsum("qhd,khd->hqk", qb, ki, optimize=True) * scale
                sc -= sc.max(axis=-1, keepdims=True)
                e = np.exp(sc)
                e /= e.sum(axis=-1, keepdims=True)
                out[idx[q0:q0 + step]] = np.einsum("hqk,khd->qhd", e, vi, optimize=True)

        if not windowed:
            block(np.arange(n, dtype=np.int64))
        else:
            win = self.window_grid if self.window_grid > 0 else 32
            for wy in range((gy + win - 1) // win):
                for wx in range((gx + win - 1) // win):
                    ys = slice(wy * win, min(gy, (wy + 1) * win))
                    xs = slice(wx * win, min(gx, (wx + 1) * win))
                    idx = np.arange(n, dtype=np.int64).reshape(gy, gx)[ys, xs].ravel()
                    block(idx)
        return out.reshape(n, self.embd)

    def forward(self, patches: np.ndarray, gx: int, gy: int, video: bool = False, taps: dict | None = None) -> np.ndarray:
        E, H = self.embd, self.heads
        D = E // H
        n = gx * gy
        x = self._embed(patches, gx, gy, self.use_ij)
        if taps is not None:
            taps["embed"] = x.copy()
        x = layer_norm(x, self.pre_w, self.pre_b, self.eps)
        # axial 2D RoPE: pairs d and d + 48; d < 24 uses patch column + 1, d >= 24 row + 1
        pairs = np.arange(MROPE_PAIRS)
        f = np.where(pairs < 24, pairs, pairs - 24)
        inv = (10000.0 ** (-f.astype(np.float64) / 24.0)).astype(np.float32)
        py = np.repeat(np.arange(gy), gx)
        px = np.tile(np.arange(gx), gy)
        theta = np.where(pairs[None, :] < 24, (px + 1)[:, None], (py + 1)[:, None]).astype(np.float32) * inv[None, :]
        cos = np.cos(theta).astype(np.float32)
        sin = np.sin(theta).astype(np.float32)
        for l in range(self.layers):
            p = f"v.blk.{l}."
            h = layer_norm(x, self.mp.vector(p + "ln1.weight"), self.mp.vector(p + "ln1.bias"), self.eps)
            q = (h @ self.mp.matrix(p + "attn_q.weight").T + self.mp.vector(p + "attn_q.bias")).reshape(n, H, D)
            k = (h @ self.mp.matrix(p + "attn_k.weight").T + self.mp.vector(p + "attn_k.bias")).reshape(n, H, D)
            v = (h @ self.mp.matrix(p + "attn_v.weight").T + self.mp.vector(p + "attn_v.bias")).reshape(n, H, D)
            c = cos[:, None, :]
            s = sin[:, None, :]
            for arr in (q, k):
                lo, hi = arr[:, :, :48], arr[:, :, 48:]
                new_lo = lo * c - hi * s
                new_hi = hi * c + lo * s
                arr[:, :, :48] = new_lo
                arr[:, :, 48:] = new_hi
            windowed = l < len(self.win) and int(self.win[l]) != 0
            att = self._attention(q, k, v, gx, gy, windowed)
            x = x + (att @ self.mp.matrix(p + "attn_out.weight").T + self.mp.vector(p + "attn_out.bias")).astype(np.float32)
            h2 = layer_norm(x, self.mp.vector(p + "ln2.weight"), self.mp.vector(p + "ln2.bias"), self.eps)
            up = h2 @ self.mp.matrix(p + "ffn_up.weight").T + self.mp.vector(p + "ffn_up.bias")
            ffn = gelu_erf(up)
            x = x + (ffn @ self.mp.matrix(p + "ffn_down.weight").T + self.mp.vector(p + "ffn_down.bias")).astype(np.float32)
            if taps is not None:
                taps[f"layer_out.{l}"] = x.copy()
        h = layer_norm(x, self.post_w, self.post_b, self.eps)
        if taps is not None:
            taps["post_ln"] = h.copy()
        p = self.pool if video else 1
        if p < 1 or gx % (2 * p) != 0 or gy % (2 * p) != 0:
            raise ValueError("video patch grid is not divisible by the compression pool")
        pgx, pgy = gx // p, gy // p
        if p > 1:
            h = h.reshape(pgy, p, pgx, p, E).mean(axis=(1, 3), dtype=np.float32).reshape(pgy * pgx, E)
        # pixel shuffle 2: fields interleaved e * 4 + q, q = dy * 2 + dx
        act = h.reshape(pgy // 2, 2, pgx // 2, 2, E).transpose(0, 2, 4, 1, 3).reshape((pgy // 2) * (pgx // 2), 4 * E)
        mid = gelu_erf(act @ self.mp.matrix("mm.adapter.fc1.weight").T)
        mid = gelu_erf(mid @ self.mp.matrix("mm.adapter.fc2.weight").T)
        out = mid @ self.mp.matrix("mm.input_projection.weight").T
        # weightless perception RMS norm
        out = out / np.sqrt((out * out).mean(axis=-1, keepdims=True, dtype=np.float32) + np.float32(self.perceps))
        out = out.astype(np.float32)
        if taps is not None:
            taps["out"] = out.copy()
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="an image file (Pillow decodes and resizes it to the model's canvas)")
    src.add_argument("--pattern", help="WxH deterministic RGB pattern (e.g. 112x56)")
    ap.add_argument("--video", action="store_true", help="run the two-frame video path (2x2 pool before pixel shuffle)")
    ap.add_argument("--out", help="write the output rows as a .npy file")
    ap.add_argument("--dump", help="directory: write embed/layer_out.N/post_ln/out .npy taps")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    mp = Mmproj(a.pack)
    ref = Reference(mp)
    if a.pattern:
        try:
            w, h = (int(v) for v in a.pattern.lower().split("x", 1))
        except ValueError:
            ap.error("--pattern expects WxH (e.g. 112x56)")
        img = pattern_image(w, h)
        canvas = (w, h)
        if w % (ref.patch * ref.merge) or h % (ref.patch * ref.merge):
            tw, th = fit_size_ratio(w, h, ref.patch, ref.merge, ref.max_image_tokens)
            if (tw, th) != (w, h):
                from PIL import Image
                img = np.asarray(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), dtype=np.uint8)
            canvas = (tw, th)
    else:
        img = load_image(a.image, ref.patch, ref.merge, ref.max_image_tokens)
        canvas = (img.shape[1], img.shape[0])
    gx, gy = canvas[0] // ref.patch, canvas[1] // ref.patch
    if gx <= 0 or gy <= 0 or (gx & 1) or (gy & 1):
        raise ValueError("canvas is not a whole even patch grid")
    patches = patch_rows(img, gx, gy)
    taps = {} if a.dump else None
    out = ref.forward(patches, gx, gy, video=a.video, taps=taps)
    if a.out:
        np.save(a.out, np.ascontiguousarray(out, dtype=np.float32))
    if a.dump:
        d = pathlib.Path(a.dump)
        d.mkdir(parents=True, exist_ok=True)
        for name, val in taps.items():
            np.save(d / f"{name}.npy", np.ascontiguousarray(val, dtype=np.float32))
    print(f"{'video' if a.video else 'picture'}: canvas {canvas[0]}x{canvas[1]}, rows {out.shape[0]} x {out.shape[1]}, "
          f"mean {float(out.mean()):.6f}, max {float(out.max()):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
