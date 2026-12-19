"""A muse_glimmer pack (Meta Muse Glimmer 1.5 30B, ModelOpt NVFP4 checkpoint) straight from the official checkpoint, for
tools/convert/convert.py.

  gguf                every language-model tensor in GGUF names:
                        NVFP4 projections (embedding, attention q / k / v / o / output gate, MLP gate / up / down, head):
                          NVFP4_PLANES (type 45): the E2M1 code plane as stored, then the UE4M3 scales in 128-row x
                          4-group tiles (values unchanged); the FP32 tensor scale as `<name>.scale` (F32 [1], from
                          weight_scale_2). The MLP's `input_scale` (the checkpoint's calibrated W4A4 activation scales)
                          is left out: decode never runs 4-bit activations. The embedding and head rows are padded
                          with zeros to a multiple of 128 (202048 -> 202112); `muse_glimmer.vocab_size` names the real
                          vocabulary.
                        norms F32: the four per-layer centered RMS norms with the "+1" offset folded in (exact, F32);
                          the final norm as stored (a plain RMSNorm). The weightless q / k RMS norms and the
                          embedding norm have no tensors: their scale factor and epsilons are in the metadata.
  vision/mmproj       the vision tower (ViT-G/14, 50 layers, window / full attention, 2D axial RoPE, pixel shuffle 2,
                        2-layer GELU adapter and projection) as a clip GGUF (projector muse_glimmerv): the MXFP8
                        attention and fc2 matrices decoded to BF16, the NVFP4 fc1 decoded to BF16 (rounded once),
                        the BF16 patch embedder / adapter / projection as stored, norms, biases and the position
                        table F32
  tokenizer/*, meta   from config.json, generation_config.json, the tokenizer files, the chat template and the model
                        card

`--drafter DIR` adds a DFlash 2 assistant as `dflash.*` tensors (the names z-lab's DFlash2DraftModel uses): from the
NVFP4 assistant (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) the projections keep their NVFP4 bits as
NVFP4_PLANES (the feature projection fc split per target layer) with `<name>.scale` from weight_scale_2; from the BF16
assistant (meta-models/Muse-Glimmer-1.5-30B-assistant) the projections become Q8_0. The convolution projections Q8_0,
the convolution base kernels and the norms F32, the selector BF16.

Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "muse_glimmer"
TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4_PLANES": 45}
TEXT = "model.language_model."
VISION = "model.vision_tower."
CHUNK_BYTES = 8 << 20
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
E4M3 = S.fp8_e4m3_table()
# the o200k split of the checkpoint's tokenizer.json (the `inkling2` pre-tokenizer)
GLIMMER_HF_SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# checkpoint tensor after `model.language_model.layers.N.` -> (GGUF name after `blk.N.`, form, how)
#   forms: NVFP4 (NVFP4_PLANES kept, tensor scale from weight_scale_2), F32 (widened, offset folded for `centered`)
LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32", "centered"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32", "centered"),
    "pre_feedforward_layernorm.weight": ("ffn_norm.weight", "F32", "centered"),
    "post_feedforward_layernorm.weight": ("post_ffw_norm.weight", "F32", "centered"),
    "self_attn.q_proj.weight": ("attn_q.weight", "NVFP4", "id"),
    "self_attn.k_proj.weight": ("attn_k.weight", "NVFP4", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "NVFP4", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "NVFP4", "id"),
    "self_attn.gate_proj.weight": ("attn_gate.weight", "NVFP4", "id"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "NVFP4", "id"),
    "mlp.up_proj.weight": ("ffn_up.weight", "NVFP4", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "NVFP4", "id"),
}
GLOBAL = {
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "NVFP4", "pad"),
    "model.language_model.norm.weight": ("output_norm.weight", "F32", "id"),
    "lm_head.weight": ("output.weight", "NVFP4", "pad"),
}
# the checkpoint's quantized side tensors: weight_scale and weight_scale_2 are read for every NVFP4 matrix, the MLP's
# input_scale is not kept
QUANT_SIDE = re.compile(r"\.(weight_scale|weight_scale_2|input_scale)$")


class Tensor:
    def __init__(self, name, form, src, how, ne, extra=None):
        self.name, self.form, self.src, self.how, self.ne, self.extra = name, form, src, how, ne, extra or {}
        self.type_name = "NVFP4_PLANES" if form == "NVFP4" else form
        self.type_id = TYPE_ID[self.type_name]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "NVFP4_PLANES": n // 64 * 36}[self.type_name]


def scaled_planes(n: int, m: int = 128) -> int:
    return (n + m - 1) // m * m


def nvfp4_scale_tiles(sc: np.ndarray) -> np.ndarray:
    """UE4M3 scales [rows, K/16] (rows in 128s) -> the NVFP4_PLANES scale tiles: per 128 rows and 4 groups a 512-byte
    tile (tiles row-block major), byte (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4."""
    rows, groups = sc.shape
    return np.ascontiguousarray(sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)).reshape(-1)


def _job(args):
    op = args[0]
    if op in ("codes", "scales"):
        _, path, off, row_bytes, have_rows, row0, rows = args
        have = max(0, min(rows, have_rows - row0))
        out = np.zeros((rows, row_bytes), np.uint8)
        if have:
            got = np.fromfile(path, dtype=np.uint8, count=have * row_bytes, offset=off + row0 * row_bytes)
            if got.size != have * row_bytes:
                return "a short read"
            out[:have] = got.reshape(have, row_bytes)
        if op == "codes":
            return out.tobytes()
        if (out & 0x80).any() or (out == 0x7F).any():
            return "a UE4M3 scale with the sign bit set or NaN"
        return nvfp4_scale_tiles(out).tobytes()
    raise ValueError(f"unknown job {op}")


def _job_dispatch(args):
    try:
        return _job(args)
    except ValueError as e:
        return str(e)


# ------------------------------------------------------------------ the dense tensors
class Plan:
    """The pack's `gguf` tensors: the language model's."""

    def __init__(self, ck: C.Checkpoint):
        tc = ck.text
        if ck.config.get("model_type") != ARCH or tc.get("model_type") != "muse_glimmer_text":
            raise S.ConvertError(f"config.json: model_type {ck.config.get('model_type')} / {tc.get('model_type')}, "
                                 f"expected {ARCH} / muse_glimmer_text")
        for k, want in (("attention_bias", False), ("tie_word_embeddings", False), ("hidden_activation", "silu"),
                        ("head_dim", 128), ("num_attention_heads", 32), ("num_key_value_heads", 2),
                        ("hidden_size", 6656), ("intermediate_size", 19968), ("num_hidden_layers", 52),
                        ("sliding_window", 2048), ("vocab_size", 202048)):
            if tc.get(k) != want:
                raise S.ConvertError(f"config.json: text_config.{k} = {tc.get(k)!r}; this converter handles {want!r}")
        if tc.get("layer_types") != ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13:
            raise S.ConvertError("config.json: text_config.layer_types is not the (local, local, local, global) pattern")
        if len(tc.get("layer_rope_theta", [])) != 52 or any(
                bool(tc["layer_rope_theta"][l]) != (tc["layer_types"][l] == "sliding_attention") for l in range(52)):
            raise S.ConvertError("config.json: text_config.layer_rope_theta is not nonzero on the local layers alone")
        if tc.get("rope_parameters", {}).get("rope_type") not in (None, "default"):
            raise S.ConvertError("config.json: text_config.rope_parameters is not the default RoPE")
        self.ck = ck
        self.n_layers = 52
        self.h = 6656
        self.ff = 19968
        self.n_vocab = 202048
        self.tensors: dict[str, Tensor] = {}
        self.scales: dict[str, tuple[str, str]] = {}   # NVFP4 gname -> (weight_scale, weight_scale_2)
        self.skipped = []
        unknown = []
        for k in ck.order:
            if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
                continue
            if QUANT_SIDE.search(k):
                self.skipped.append(k)
                continue
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)", k)
            if m:
                rule = LAYER.get(m.group(2))
                gname = f"blk.{m.group(1)}.{rule[0]}" if rule else None
            else:
                rule = GLOBAL.get(k)
                gname = rule[0] if rule else None
            if rule is None:
                unknown.append(k)
                continue
            _, form, how = rule
            _, _, dt, shape, _ = ck.t[k]
            if gname in self.tensors:
                raise S.ConvertError(f"two checkpoint tensors map to {gname}")
            if form == "NVFP4":
                if dt != "U8" or len(shape) != 2:
                    raise S.ConvertError(f"{k} is {dt} {shape}; NVFP4 codes are U8 [rows, K/2]")
                rows, K = int(shape[0]), int(shape[1]) * 2
                if K % 64:
                    raise S.ConvertError(f"{k}: K = {K} is not a multiple of 64")
                pad = how == "pad"
                rows_pad = scaled_planes(rows) if pad else rows
                if rows_pad % 128:
                    raise S.ConvertError(f"{k}: {rows} rows are not a multiple of 128")
                base = k[:-len(".weight")]
                ck.need(base + ".weight_scale", "F8_E4M3", [rows, K // 16])
                ws2 = ck.t.get(base + ".weight_scale_2")
                if ws2 is None or ws2[2] != "F32" or ws2[3] not in ([1], []):
                    raise S.ConvertError(f"{k}: weight_scale_2 is not an F32 tensor scale")
                self.tensors[gname] = Tensor(gname, form, k, how, [K, rows_pad],
                                             {"rows": rows, "K": K, "padded_rows": rows_pad})
                self.scales[gname] = (base + ".weight_scale", base + ".weight_scale_2")
            else:
                if dt != "BF16" or list(shape) != [self.h]:
                    raise S.ConvertError(f"{k} is {dt} {shape}, expected BF16 [{self.h}]")
                self.tensors[gname] = Tensor(gname, "F32", k, how, [self.h])
        if unknown:
            raise S.ConvertError("checkpoint tensors with no pack counterpart: " + ", ".join(unknown[:8]))
        for k in self.skipped:
            base = k.rsplit(".", 1)[0]
            if base + ".weight" not in ck.t:
                raise S.ConvertError(f"{k}: a quantized side tensor with no matrix")
        # place each NVFP4 tensor's F32 [1] tensor scale right after it
        ordered: dict[str, Tensor] = {}
        for n, t in self.tensors.items():
            ordered[n] = t
            if t.form == "NVFP4":
                ordered[n[:-len(".weight")] + ".scale"] = Tensor(n[:-len(".weight")] + ".scale", "F32", None, "scale", [1])
        self.tensors = ordered
        self._check_complete()

    def _check_complete(self):
        need = [f"blk.{l}.{r[0]}" for l in range(self.n_layers) for r in LAYER.values()]
        need += [r[0] for r in GLOBAL.values()]
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the engine reads: " + ", ".join(missing[:8]))

    def float_bytes(self, name) -> bytes:
        t = self.tensors[name]
        if t.how == "scale":
            src = next(s[1] for n, s in self.scales.items() if n[:-len(".weight")] + ".scale" == name)
            v = np.asarray(self.ck.values(src), dtype=np.float32).reshape(1)
            if not (np.isfinite(v).all() and v[0] > 0):
                raise S.ConvertError(f"{src} is not finite and positive")
            return v.astype("<f4").tobytes()
        x = self.ck.values(t.src)
        if t.how == "centered":
            x = x + np.float32(1.0)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return np.ascontiguousarray(x, dtype="<f4").tobytes()

    def jobs(self, name):
        t = self.tensors[name]
        info = t.extra
        K, rows, rows_pad = info["K"], info["rows"], info["padded_rows"]
        wp, woff = self.ck.t[t.src][:2]
        sp, soff = self.ck.t[self.scales[name][0]][:2]
        row_bytes_c = K // 2
        step = max(128, CHUNK_BYTES // max(row_bytes_c, K // 16) // 128 * 128)
        for r in range(0, rows_pad, step):
            yield ("codes", str(wp), woff, row_bytes_c, rows, r, min(step, rows_pad - r))
        for r in range(0, rows_pad, step):
            yield ("scales", str(sp), soff, K // 16, rows, r, min(step, rows_pad - r))

    def chunks(self, name, pool, depth: int = 32):
        for b in S.bounded_imap(pool, _job_dispatch, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


# ------------------------------------------------------------------ metadata
def model_kv(ck: C.Checkpoint, name: str | None) -> dict:
    c, tc = ck.config, ck.text
    A = ARCH + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    kinds = tc["layer_types"]
    rope = tc["rope_parameters"]
    hd = int(tc["head_dim"])
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    bases = card.get("base_model") or []
    bases = [bases] if isinstance(bases, str) else bases
    if bases:
        kv["general.base_model.count"] = len(bases)
        for i, b in enumerate(bases):
            org, _, repo = b.rpartition("/")
            kv[f"general.base_model.{i}.name"] = repo.replace("-", " ")
            if org:
                kv[f"general.base_model.{i}.organization"] = org
            kv[f"general.base_model.{i}.repo_url"] = f"https://huggingface.co/{b}"
    kv.update({
        A + "block_count": int(tc["num_hidden_layers"]),
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": int(tc["hidden_size"]),
        A + "vocab_size": int(tc["vocab_size"]),
        A + "vocab_size_padded": scaled_planes(int(tc["vocab_size"])),
        A + "feed_forward_length": int(tc["intermediate_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "attention.key_length": hd,
        A + "attention.value_length": hd,
        A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
        A + "attention.post_norm_epsilon": C.f32(tc["post_norm_eps"]),
        A + "attention.qk_scale_factor": C.f32(tc["qk_scale_factor"]),
        A + "attention.sliding_window": int(tc["sliding_window"]),
        A + "attention.sliding_window_pattern": [k == "sliding_attention" for k in kinds],
        A + "attention.rope_layers": [bool(x) for x in tc["layer_rope_theta"]],
        A + "rope.freq_base": C.f32(tc["layer_rope_theta"][0] or rope["rope_theta"]),
        A + "rope.dimension_count": hd,
        A + "final_logit_softcapping": C.f32(tc["final_logit_softcapping"]),
        A + "output_multiplier": C.f32(tc["output_multiplier"]),
        A + "embedding_norm": True,
        A + "attention.qk_norm": True,
        A + "image_token_id": int(c["image_token_id"]),
        A + "video_token_id": int(c["video_token_id"]),
        "general.file_type": 40,
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(ck, "inkling2", GLIMMER_HF_SPLIT, int(tc["vocab_size"])))
    return kv


# ------------------------------------------------------------------ the vision tower
def _bf16_matrix_from_mxfp8(path, off, wshape, spath, soff, sshape) -> bytes:
    """E4M3 codes [rows, cols] x 2^(E8M0 scale - 127) per 32 values -> BF16 (exact: the product fits BF16's mantissa)."""
    rows, cols = wshape
    if sshape != (rows, cols // 32):
        raise S.ConvertError(f"MXFP8 scales of shape {sshape} beside codes of shape {wshape}")
    wm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(rows, cols))
    sm = np.memmap(spath, dtype=np.uint8, mode="r", offset=soff, shape=(rows, cols // 32))
    out = bytearray()
    step = max(1, (8 << 20) // max(cols * 2, 1))
    for r in range(0, rows, step):
        n = min(step, rows - r)
        codes = np.ascontiguousarray(wm[r:r + n])
        sc = np.ascontiguousarray(sm[r:r + n])
        if ((codes & 0x7F) == 0x7F).any():
            raise S.ConvertError("a vision MXFP8 tensor has an E4M3 NaN code")
        x = E4M3[codes].astype(np.float64) * np.repeat(np.exp2(sc.astype(np.float64) - 127.0), 32, axis=1)
        if not np.isfinite(x).all():
            raise S.ConvertError("a vision MXFP8 tensor has a non-finite value")
        out += _f32_to_bf16_bytes(x.astype(np.float32))
    return bytes(out)


def _bf16_matrix_from_nvfp4(path, off, wshape, spath, soff, sshape, gpath, goff) -> bytes:
    """NVFP4 codes x E4M3 block scale per 16 x FP32 tensor scale -> BF16 (rounded once after the tensor scale)."""
    rows, cols = wshape
    if sshape != (rows, cols // 16):
        raise S.ConvertError(f"NVFP4 scales of shape {sshape} beside codes of shape {wshape}")
    wm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(rows, cols // 2))
    sm = np.memmap(spath, dtype=np.uint8, mode="r", offset=soff, shape=(rows, cols // 16))
    g = float(np.fromfile(gpath, dtype="<f4", count=1, offset=goff)[0])
    if not (np.isfinite(g) and g > 0):
        raise S.ConvertError("a vision NVFP4 tensor scale is not finite and positive")
    out = bytearray()
    step = max(1, (8 << 20) // max(cols * 2, 1))
    for r in range(0, rows, step):
        n = min(step, rows - r)
        codes = np.ascontiguousarray(wm[r:r + n])
        sc = np.ascontiguousarray(sm[r:r + n])
        if (sc & 0x80).any() or (sc == 0x7F).any():
            raise S.ConvertError("a vision NVFP4 scale with the sign bit set or NaN")
        v = np.empty((n, cols), np.float64)
        v[:, 0::2] = E2M1[codes & 15]
        v[:, 1::2] = E2M1[codes >> 4]
        x = v * np.repeat(E4M3[sc], 16, axis=1) * g
        if not np.isfinite(x).all():
            raise S.ConvertError("a vision NVFP4 tensor has a non-finite value")
        out += _f32_to_bf16_bytes(x.astype(np.float32))
    return bytes(out)


def _f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """float32 -> BF16 bits, to nearest with ties to even."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype("<u2").tobytes()


def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str) -> None:
    """The vision tower as the clip GGUF the engine's encoder reads (projector muse_glimmerv)."""
    vc = ck.config["vision_config"]
    pp = json.loads((ck.dir / "processor_config.json").read_text(encoding="utf-8"))
    ip = pp.get("image_processor", {})
    if vc.get("model_type") != "muse_glimmer_vision":
        raise S.ConvertError(f"config.json: vision_config model_type {vc.get('model_type')!r}")
    use_ij = vc.get("use_ij_pos_encoding", False)
    if not isinstance(use_ij, bool):
        raise S.ConvertError("config.json: vision_config.use_ij_pos_encoding is not a boolean")
    video_ratio = vc.get("video_compression_ratio", 1)
    if not isinstance(video_ratio, int) or isinstance(video_ratio, bool) or video_ratio < 1:
        raise S.ConvertError("config.json: vision_config.video_compression_ratio is not a positive perfect square")
    pool_factor = math.isqrt(video_ratio)
    if pool_factor * pool_factor != video_ratio:
        raise S.ConvertError("config.json: vision_config.video_compression_ratio is not a positive perfect square")
    for k, want in (("hidden_size", 1536), ("intermediate_size", 8960), ("num_hidden_layers", 50),
                    ("num_attention_heads", 16), ("patch_size", 14), ("patch_temporal", 2), ("merge_size", 2),
                    ("pos_emb_height", 32), ("pos_emb_width", 32), ("hidden_act", "gelu"),
                    ("layer_norm_eps", 1e-5), ("rope_parameters", {"rope_theta": 10000.0, "rope_type": "default"})):
        if vc.get(k) != want:
            raise S.ConvertError(f"config.json: vision_config.{k} = {vc.get(k)!r}; this converter handles {want!r}")
    kinds = vc["layer_types"]
    want_kinds = ["full_attention" if (i % 4 == 3 or i == 49) else "window_attention" for i in range(50)]
    if kinds != want_kinds:
        raise S.ConvertError("config.json: vision_config.layer_types is not the (window x3, full) pattern with a "
                             "full final layer")
    if int(ip.get("patch_size", 14)) != 14 or int(ip.get("temporal_patch_size", 2)) != 2 or \
            int(ip.get("merge_size", 2)) != 2 or int(ip.get("max_image_tokens", 4096)) != 4096:
        raise S.ConvertError("processor_config.json: an image processor other than patch 14, temporal 2, merge 2, 4096 tokens")
    if ip.get("do_normalize") is not True or ip.get("do_rescale") is not True:
        raise S.ConvertError("processor_config.json: the image processor does not rescale and normalise")
    if ip.get("resample") != 1 or ip.get("image_mean") != [0.5, 0.5, 0.5] or ip.get("image_std") != [0.5, 0.5, 0.5]:
        raise S.ConvertError("processor_config.json: the image processor is not LANCZOS with mean/std 0.5")
    vp = pp.get("video_processor", {})
    if (int(vp.get("patch_size", 0)) != 14 or int(vp.get("temporal_patch_size", 0)) != 2 or
            int(vp.get("merge_size", 0)) != 2 or int(vp.get("max_video_frame_tokens", 0)) != 256 or
            int(vp.get("num_frames", 0)) != 600 or float(vp.get("fps", 0)) != 2.0 or
            int(vp.get("video_compression_ratio", 0)) != video_ratio or
            vp.get("do_normalize") is not True or vp.get("do_rescale") is not True or vp.get("do_sample_frames") is not True or
            vp.get("resample") != 1 or vp.get("image_mean") != [0.5, 0.5, 0.5] or vp.get("image_std") != [0.5, 0.5, 0.5]):
        raise S.ConvertError("processor_config.json: the video processor is not patch 14, temporal 2, merge 2, "
                             "256 tokens, 600 frames at 2 fps, ratio 4, LANCZOS mean/std 0.5")
    h, ff, patch, temporal, merge = 1536, 8960, 14, 2, 2
    grid_side = 32
    window_side = int(vc["pos_emb_height"])     # patches across a window (32 x 32 patches = 448 px)
    c = ck.config
    out_dim, proj_dim = int(c["out_hidden_size"]), int(c["projector_hidden_size"])
    if (out_dim, proj_dim, c.get("projector_hidden_act")) != (6144, 4096, "gelu"):
        raise S.ConvertError(f"config.json: adapter {out_dim} -> {proj_dim} ({c.get('projector_hidden_act')!r})")
    tdim = int(ck.text["hidden_size"])
    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (mmproj)", "string"), ("clip.has_vision_encoder", True, "bool"),
                    ("clip.vision.projector_type", "muse_glimmerv", "string"),
                    ("clip.vision.projection_dim", tdim, "u32"),
                    ("clip.vision.image_size", grid_side * patch, "u32"),
                    ("clip.vision.patch_size", patch, "u32"),
                    ("clip.vision.patch_temporal", temporal, "u32"),
                    ("clip.vision.embedding_length", h, "u32"),
                    ("clip.vision.feed_forward_length", ff, "u32"),
                    ("clip.vision.block_count", 50, "u32"),
                    ("clip.vision.attention.head_count", 16, "u32"),
                    ("clip.vision.attention.layer_norm_epsilon", C.f32(vc["layer_norm_eps"]), "f32"),
                    ("clip.vision.spatial_merge_size", merge, "u32"),
                    ("clip.vision.pos_emb_height", int(vc["pos_emb_height"]), "u32"),
                    ("clip.vision.pos_emb_width", int(vc["pos_emb_width"]), "u32"),
                    ("clip.vision.use_ij_pos_encoding", use_ij, "bool"),
                    ("clip.vision.video_compression_ratio", video_ratio, "u32"),
                    ("clip.vision.video_max_frame_tokens", int(vp["max_video_frame_tokens"]), "u32"),
                    ("clip.vision.video_max_frames", int(vp["num_frames"]), "u32"),
                    ("clip.vision.video_fps", C.f32(float(vp["fps"])), "f32"),
                    ("clip.vision.window_grid", window_side, "u32"),
                    ("clip.vision.rope.freq_base", C.f32(vc["rope_parameters"]["rope_theta"]), "f32"),
                    ("clip.vision.adapter.hidden_size", proj_dim, "u32"),
                    ("clip.vision.adapter.in_size", out_dim, "u32"),
                    ("clip.vision.perception_norm_epsilon", C.f32(ck.text["rms_norm_eps"]), "f32")):
        w.add(k, v, t)
    w.add("clip.vision.window_attention_pattern", [1 if k == "window_attention" else 0 for k in kinds], "array:u8")
    w.add("clip.vision.image_mean", [float(x) for x in ip.get("image_mean", [0.5] * 3)], "array:f32")
    w.add("clip.vision.image_std", [float(x) for x in ip.get("image_std", [0.5] * 3)], "array:f32")
    w.add("clip.vision.max_image_tokens", int(ip.get("max_image_tokens", 4096)), "u32")

    def put_f32(gname, x):
        a = np.ascontiguousarray(x, dtype="<f4")
        w.add_raw(gname, list(reversed(a.shape)), "F32", a.tobytes())

    def put_bf16(gname, x):
        a = np.ascontiguousarray(x, dtype="<f4")
        w.add_raw(gname, list(reversed(a.shape)), "BF16", _f32_to_bf16_bytes(a))

    def bf16(name_):
        return ck.values(name_).astype(np.float32)

    def mx(name_):
        p, o, _, wsh, _ = ck.t[name_ + ".weight"]
        sp, so, _, ssh, _ = ck.t[name_ + ".weight_scale_inv"]
        return _bf16_matrix_from_mxfp8(p, o, tuple(wsh), sp, so, tuple(ssh))

    def fc1(name_):
        p, o, _, wsh, _ = ck.t[name_ + ".weight"]
        sp, so, _, ssh, _ = ck.t[name_ + ".weight_scale"]
        gp, go, _, _, _ = ck.t[name_ + ".weight_scale_2"]
        return _bf16_matrix_from_nvfp4(p, o, (wsh[0], wsh[1] * 2), sp, so, tuple(ssh), gp, go)

    used = set()
    for l in range(50):
        L = f"{VISION}layers.{l}."
        B = f"v.blk.{l}."
        for src, dst in (("norm1", "ln1"), ("norm2", "ln2")):
            put_f32(B + dst + ".weight", bf16(L + src + ".weight"))
            put_f32(B + dst + ".bias", bf16(L + src + ".bias"))
            used |= {L + src + ".weight", L + src + ".bias"}
        for src, dst in (("attn.q_proj", "attn_q"), ("attn.k_proj", "attn_k"), ("attn.v_proj", "attn_v"),
                         ("attn.proj", "attn_out")):
            w.add_raw(B + dst + ".weight", list(reversed(ck.t[L + src + ".weight"][3])), "BF16", mx(L + src))
            put_f32(B + dst + ".bias", bf16(L + src + ".bias"))
            used |= {L + src + ".weight", L + src + ".weight_scale_inv", L + src + ".bias"}
        fc1_shape = ck.t[L + "mlp.fc1.weight"][3]
        w.add_raw(B + "ffn_up.weight", [fc1_shape[1] * 2, fc1_shape[0]], "BF16", fc1(L + "mlp.fc1"))
        put_f32(B + "ffn_up.bias", bf16(L + "mlp.fc1.bias"))
        used |= {L + "mlp.fc1.weight", L + "mlp.fc1.weight_scale", L + "mlp.fc1.weight_scale_2", L + "mlp.fc1.bias"}
        w.add_raw(B + "ffn_down.weight", list(reversed(ck.t[L + "mlp.fc2.weight"][3])), "BF16", mx(L + "mlp.fc2"))
        put_f32(B + "ffn_down.bias", bf16(L + "mlp.fc2.bias"))
        used |= {L + "mlp.fc2.weight", L + "mlp.fc2.weight_scale_inv", L + "mlp.fc2.bias"}

    patch_w = ck.values(VISION + "patch_embedder.patch_embedding.weight")
    if patch_w.shape != (h, temporal * 3 * patch * patch):
        raise S.ConvertError(f"the vision patch embedding has shape {list(patch_w.shape)}")
    put_bf16("v.patch_embd.weight", patch_w.astype(np.float32))
    pos = ck.values(VISION + "patch_embedder.position_embedding_table.weight")
    if pos.shape != (grid_side * grid_side, h):
        raise S.ConvertError(f"the vision position table has shape {list(pos.shape)}")
    put_f32("v.position_embd.weight", pos.astype(np.float32))
    for k in ("ln_pre", "ln_post"):
        put_f32(f"v.{k}.weight", bf16(VISION + k + ".weight"))
        put_f32(f"v.{k}.bias", bf16(VISION + k + ".bias"))
    used |= {VISION + "patch_embedder.patch_embedding.weight",
             VISION + "patch_embedder.position_embedding_table.weight"}
    used |= {VISION + k + s for k in ("ln_pre", "ln_post") for s in (".weight", ".bias")}

    for src, dst in (("model.vision_adapter.fc1.weight", "mm.adapter.fc1.weight"),
                     ("model.vision_adapter.fc2.weight", "mm.adapter.fc2.weight"),
                     ("model.vision_projection.weight", "mm.input_projection.weight")):
        put_bf16(dst, bf16(src))
        used.add(src)
    left = [k for k in ck.t if k.startswith(("model.vision_tower.", "model.vision_adapter.",
                                             "model.vision_projection.")) and k not in used]
    if left:
        raise S.ConvertError("vision tensors with no pack counterpart: " + ", ".join(left[:8]))
    w.write(out)


# ------------------------------------------------------------------ the pack
LICENSE = {"apache-2.0": "Apache License 2.0"}


# assistant tensor (after `layers.N.`) -> (GGUF name after `dflash.blk.N.`, form); `LIN` is the projections' form:
# NVFP4 (NVFP4_PLANES kept, name.scale from weight_scale_2) for the NVFP4 assistant, Q8 (Q8_0 from BF16) otherwise
DRAFTER_LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32"),
    "self_attn.q_proj.weight": ("attn_q.weight", "LIN"),
    "self_attn.k_proj.weight": ("attn_k.weight", "LIN"),
    "self_attn.v_proj.weight": ("attn_v.weight", "LIN"),
    "self_attn.o_proj.weight": ("attn_output.weight", "LIN"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "LIN"),
    "mlp.up_proj.weight": ("ffn_up.weight", "LIN"),
    "mlp.down_proj.weight": ("ffn_down.weight", "LIN"),
    "attention_conv.base_kernel": ("attn_conv.base", "F32"),
    "attention_conv.kernel_projection.weight": ("attn_conv.weight", "Q8"),
    "mlp_conv.base_kernel": ("ffn_conv.base", "F32"),
    "mlp_conv.kernel_projection.weight": ("ffn_conv.weight", "Q8"),
}
DRAFTER_GLOBAL = {
    "hidden_norm.weight": ("hidden_norm.weight", "F32"),
    "norm.weight": ("norm.weight", "F32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden.weight", "BF16"),
    "candidate_selector.predecessor_codebook": ("selector.pred", "BF16"),
    "candidate_selector.successor_codebook": ("selector.succ", "BF16"),
}


class DTensor:
    def __init__(self, name, form, src, how, ne, extra=None):
        self.name, self.form, self.src, self.how, self.ne, self.extra = name, form, src, how, ne, extra or {}
        self.type_name = {"NVFP4": "NVFP4_PLANES", "Q8": "Q8_0"}.get(form, form)
        self.type_id = TYPE_ID[self.type_name] if self.type_name in TYPE_ID else 8

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34, "NVFP4_PLANES": n // 64 * 36}[self.type_name]


def _drafter_job(args):
    op = args[0]
    if op == "dcode":
        _, path, off, rows_total, src_row_bytes, c0, take, row0, rows = args
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(rows_total, src_row_bytes))
        return np.ascontiguousarray(mm[row0:row0 + rows, c0:c0 + take]).tobytes()
    if op == "dscale":
        _, path, off, rows_total, src_groups, g0, take, row0, rows = args
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(rows_total, src_groups))
        sc = np.ascontiguousarray(mm[row0:row0 + rows, g0:g0 + take])
        if (sc & 0x80).any() or (sc == 0x7F).any():
            return "a UE4M3 scale with the sign bit set or NaN"
        return nvfp4_scale_tiles(sc).tobytes()
    raise ValueError(f"unknown job {op}")


def _drafter_job_dispatch(args):
    try:
        return _drafter_job(args)
    except ValueError as e:
        return str(e)


class GlimmerDrafter:
    """A Muse Glimmer DFlash 2 assistant (config architectures DFlash2DraftModel) as `dflash.*` tensors: the NVFP4
    assistant's projections keep their E2M1 codes and UE4M3 scales as NVFP4_PLANES with weight_scale_2 as
    `<name>.scale` (fc split per target layer); a BF16 assistant's projections become Q8_0. Convolution projections
    Q8_0, base kernels and norms F32, selector BF16."""

    def __init__(self, d, ck: C.Checkpoint):
        self.dir = pathlib.Path(d)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        c = self.config
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{self.dir}: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        if int(c["hidden_size"]) != int(ck.text["hidden_size"]) or int(c["vocab_size"]) != int(ck.text["vocab_size"]):
            raise S.ConvertError(f"{self.dir}: the drafter's width or vocabulary differs from the model's")
        if any(t < 0 or t >= int(ck.text["num_hidden_layers"]) for t in dc.get("target_layer_ids", [])):
            raise S.ConvertError(f"{self.dir}: a target layer past the model's layers")
        if c.get("is_causal") is not False or set(c.get("layer_types", [])) != {"sliding_attention"}:
            raise S.ConvertError(f"{self.dir}: only the non-causal sliding-window drafter is converted")
        if int(dc.get("conv_kernel_size", 0)) != 2 or int(dc.get("conv_group_size", 0)) != 16:
            raise S.ConvertError(f"{self.dir}: a convolution other than kernel 2, group 16")
        self.n_target = len(dc["target_layer_ids"])
        self.n_layers = int(c["num_hidden_layers"])
        self.H = int(c["hidden_size"])
        self.files = sorted(self.dir.glob("*.safetensors"))
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no safetensors")
        self.t = {}
        for f in self.files:
            head, base = S.read_safetensors_header(f)
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"),
                               key=lambda kv: kv[1]["data_offsets"][0]):
                a_, b_ = v["data_offsets"]
                self.t[k] = (f, base + a_, v["dtype"], list(v["shape"]), b_ - a_)
        self.quantized = "fc.weight_scale_2" in self.t
        if self.quantized and ("fc.weight_scale" not in self.t or self.t["fc.weight"][2] != "U8"):
            raise S.ConvertError(f"{self.dir}: an NVFP4 assistant without fc weight_scale")
        self.tensors: dict[str, DTensor] = {}
        self.lin_form = "NVFP4" if self.quantized else "Q8"
        self.q8_jobs: dict[str, tuple] = {}
        self.nv4: dict[str, dict] = {}
        self.scale_src: dict[str, str] = {}
        for k, (f, off, dt, shape, n) in self.t.items():
            if k.endswith((".weight_scale", ".weight_scale_2")):
                continue
            if k == "fc.weight":
                if self.quantized:
                    if dt != "U8" or len(shape) != 2 or shape[0] != self.H or shape[1] * 2 != self.H * self.n_target:
                        raise S.ConvertError(f"{self.dir}: fc.weight is {dt} {shape}")
                    for j in range(self.n_target):
                        self._add_nv4(f"dflash.fc.{j}.weight", f, off, self.H, self.H * self.n_target, j * self.H, self.H,
                                      "fc.weight_scale", "fc.weight_scale_2", f"fc.slice{j}")
                    continue
                if dt != "BF16" or shape != [self.H, self.H * self.n_target]:
                    raise S.ConvertError(f"{self.dir}: fc.weight is {dt} {shape}")
                for j in range(self.n_target):
                    name = f"dflash.fc.{j}.weight"
                    self.tensors[name] = DTensor(name, "Q8", k, "slice", [self.H, self.H])
                    self.q8_jobs[name] = ("slice", str(f), off, shape[1], j * self.H)
                continue
            m = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
            rule = DRAFTER_LAYER.get(m.group(2)) if m else DRAFTER_GLOBAL.get(k)
            if rule is None:
                raise S.ConvertError(f"{self.dir}: drafter tensor {k} has no counterpart")
            gname = "dflash." + (f"blk.{m.group(1)}.{rule[0]}" if m else rule[0])
            form = rule[1]
            if form == "LIN":
                form = self.lin_form
            if form == "NVFP4":
                if dt != "U8" or len(shape) != 2:
                    raise S.ConvertError(f"{k} is {dt} {shape}; NVFP4 codes are U8 [rows, K/2]")
                rows, K = shape[0], shape[1] * 2
                base = k[:-len(".weight")]
                self._add_nv4(gname, f, off, rows, K, 0, K, base + ".weight_scale", base + ".weight_scale_2", k)
            elif form == "Q8":
                if dt != "BF16" or len(shape) != 2:
                    raise S.ConvertError(f"{k} is {dt} {shape}, expected BF16")
                ne = [shape[1], shape[0]]
                if ne[0] % 32:
                    raise S.ConvertError(f"{k}: rows of {shape[1]} values cannot be Q8_0")
                self.tensors[gname] = DTensor(gname, "Q8", k, "id", ne)
                self.q8_jobs[gname] = ("q8", str(f), off)
            else:
                if dt != "BF16":
                    raise S.ConvertError(f"{k} is {dt}, expected BF16")
                form2 = "BF16" if form == "BF16" else "F32"
                name = gname
                if form == "BF16":
                    self.tensors[name] = DTensor(name, "BF16", k, "raw", list(reversed(shape)))
                else:
                    self.tensors[name] = DTensor(name, "F32", k, "widen", [int(np.prod(shape))])
        missing = [k for k in DRAFTER_GLOBAL if k not in self.t]
        for l in range(self.n_layers):
            missing += [f"layers.{l}.{k}" for k in DRAFTER_LAYER if f"layers.{l}.{k}" not in self.t]
        if missing:
            raise S.ConvertError(f"{self.dir}: the drafter lacks {len(missing)} tensors: " + ", ".join(missing[:8]))

    def _add_nv4(self, gname, f, off, rows, K_total, col0, take, scale_name, scale2_name, src):
        if rows % 128 or take % 64 or K_total % 64:
            raise S.ConvertError(f"{self.dir}: {src}: NVFP4_PLANES need rows in 128s and 64-value groups")
        _, aoff, _, ashape, _ = self.t[scale_name]
        _, goff, gdt, gshape, _ = self.t[scale2_name]
        if ashape != [rows, K_total // 16] or gdt != "F32" or gshape not in ([1], []):
            raise S.ConvertError(f"{self.dir}: {scale_name} / {scale2_name} shapes")
        self.tensors[gname] = DTensor(gname, "NVFP4", src, "id", [take, rows], {"rows": rows, "K": take})
        self.nv4[gname] = {"file": f, "code_off": off, "src_row_bytes": K_total // 2, "c0": col0 // 2,
                           "src_groups": K_total // 16, "g0": col0 // 16, "take": take, "scale_off": aoff,
                           "rows_total": rows, "scale2_off": goff}
        sname = gname[:-len(".weight")] + ".scale"
        self.tensors[sname] = DTensor(sname, "F32", None, "scale", [1])
        self.scale_src[sname] = scale2_name

    def kv(self) -> dict:
        c, dc = self.config, self.config["dflash_config"]
        A = ARCH + ".dflash."
        return {A + "block_count": int(c["num_hidden_layers"]), A + "block_size": int(dc["block_size"]),
                A + "mask_token_id": int(dc["mask_token_id"]),
                A + "target_layers": [int(x) for x in dc["target_layer_ids"]],
                A + "conv_kernel": int(dc["conv_kernel_size"]), A + "conv_group": int(dc["conv_group_size"]),
                A + "selector_rank": int(dc["selector_rank"]), A + "selector_top_k": int(dc["selector_top_k"]),
                A + "sliding_window": int(c["sliding_window"]),
                A + "attention.head_count": int(c["num_attention_heads"]),
                A + "attention.head_count_kv": int(c["num_key_value_heads"]),
                A + "attention.key_length": int(c["head_dim"]),
                A + "feed_forward_length": int(c["intermediate_size"]),
                A + "rope.freq_base": C.f32(c["rope_parameters"]["rope_theta"]),
                A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"]),
                **({A + "output_multiplier": C.f32(dc["output_multiplier"])}
                   if "output_multiplier" in dc else {}),
                **({A + "final_logit_softcapping": C.f32(dc["final_logit_softcapping"])}
                   if dc.get("final_logit_softcapping") else {})}

    def float_bytes(self, name) -> bytes:
        t = self.tensors[name]
        if t.how == "scale":
            src = self.scale_src[name]
            f_, off, dt, shape, n = self.t[src]
            v = np.fromfile(f_, dtype="<f4", count=1, offset=off).astype(np.float32)
            if not (np.isfinite(v).all() and v[0] > 0):
                raise S.ConvertError(f"{self.dir}: {src} is not finite and positive")
            return v.tobytes()
        if t.how == "raw":
            f_, off, dt, shape, n = self.t[t.src]
            return np.fromfile(f_, dtype=np.uint8, count=n, offset=off).tobytes()
        f_, off, dt, shape, n = self.t[t.src]
        u = np.fromfile(f_, dtype="<u2", count=n // 2, offset=off)
        x = S._bf16_to_f32(u).reshape(-1)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{self.dir}: {t.src} has a non-finite value")
        return np.ascontiguousarray(x, dtype="<f4").tobytes()

    def chunks(self, name, pool, depth: int = 32):
        t = self.tensors[name]
        if t.form == "NVFP4":
            v = self.nv4[name]
            rows = v["rows_total"]
            con = v["take"] // 2
            step = max(128, CHUNK_BYTES // max(con, 1) // 128 * 128)
            codes = (("dcode", str(v["file"]), v["code_off"], rows, v["src_row_bytes"], v["c0"], con, r,
                      min(step, rows - r)) for r in range(0, rows, step))
            for b in S.bounded_imap(pool, _drafter_job_dispatch, codes, depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"{name}: {b}")
                yield b
            g = v["take"] // 16
            scales = (("dscale", str(v["file"]), v["scale_off"], rows, v["src_groups"], v["g0"], g, r,
                       min(step, rows - r)) for r in range(0, rows, step))
            for b in S.bounded_imap(pool, _drafter_job_dispatch, scales, depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"{name}: {b}")
                yield b
            return
        kind, f, off, *rest = self.q8_jobs[name]
        ne0, ne1 = t.ne
        step = max(1, Q.ROWS_PER_JOB // ne0)
        if kind == "slice":
            width, c0 = rest
            jobs = (("slice", f, off, width, c0, ne0, r, min(step, ne1 - r)) for r in range(0, ne1, step))
        else:
            jobs = (("q8", f, off, "BF16", None, ne0, ne1, r, min(step, ne1 - r), None, 0, S.GDN_V_HEADS)
                    for r in range(0, ne1, step))
        for b in S.bounded_imap(pool, Q._job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


def build(a, Job, fingerprint, die) -> None:
    def source_entry(p):
        return {"path": p.name, "size": p.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}

    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint)
        plan = Plan(ck)
        drafter = GlimmerDrafter(a.drafter, ck) if getattr(a, "drafter", None) else None
        name = a.name or "Muse Glimmer 1.5 30B NVFP4"
        kv = model_kv(ck, name)
        if drafter:
            kv.update(drafter.kv())
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                if info.form == "NVFP4":
                    parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
                else:
                    parts.append(plan.float_bytes(n))
                names.append(n)
            for n, info in (drafter.tensors.items() if drafter else []):
                parts.append(Stream(info.expected_bytes(), drafter.chunks(n, pool))
                             if info.type_name in ("Q8_0", "NVFP4_PLANES") else drafter.float_bytes(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            mp = pathlib.Path(tmp) / "mmproj.gguf"
            mmproj(ck, mp, name)
            job.file("vision/mmproj", mp)
            tens = {}
            every = dict(plan.tensors, **(drafter.tensors if drafter else {}))
            for n, off in zip(names, offs):
                t_ = every[n]
                tens[n] = {"type": t_.type_name, "type_id": t_.type_id, "shape": [int(x) for x in t_.ne],
                           "bytes": t_.expected_bytes(), "offset": off}
            lic = kv.get("general.license", "")
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [source_entry(p) for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": LICENSE.get(lic, lic)},
                "hf_config": ck.config,
                "vision": {"projector": "muse_glimmerv",
                           "source": "the checkpoint's vision tower: MXFP8 and NVFP4 decoded to BF16, the rest as stored"},
                "dflash": ({"source": pathlib.Path(a.drafter).name,
                            "files": [source_entry(p) for p in drafter.files],
                            "form": ("projections NVFP4_PLANES as stored (weight_scale_2 as <name>.scale; fc split per "
                                     "target layer), conv projections Q8_0, norms and conv base kernels F32, selector BF16"
                                     if drafter.quantized else
                                     "projections Q8_0 from BF16, norms and conv base kernels F32, selector BF16")}
                           if drafter else None),
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "nvfp4": "NVFP4_PLANES: weight (E2M1 pairs) as stored, then weight_scale (UE4M3 per 16) in "
                             "128-row x 4-group tiles, values unchanged; weight_scale_2 as <name>.scale (F32 [1]); "
                             "input_scale (the checkpoint's W4A4 MLP activation scales) left out",
                    "padded_rows": "token_embd and output rows padded with zeros to 202112 (a multiple of 128); "
                                   "muse_glimmer.vocab_size is 202048",
                    "norms": "the four per-layer centered RMS norms with +1 folded in; output_norm as stored (a plain "
                             "RMSNorm); the q / k / embedding RMS norms are weightless (metadata only)",
                    "transforms": {"centered": "centered RMSNorm weight + 1 (exact in F32)"}},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


if __name__ == "__main__":
    import argparse
    import convert as _conv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, metavar="DIR", help="Muse Glimmer 1.5 NVFP4 checkpoint directory")
    ap.add_argument("--out", required=True, help="the .basalt file to write")
    ap.add_argument("--drafter", metavar="DIR",
                    help="Meta's DFlash 2 assistant checkpoint (Muse-Glimmer-1.5-30B-assistant) added as dflash.* tensors")
    ap.add_argument("--name")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not pathlib.Path(a.checkpoint).is_dir():
        _conv.die(f"missing input: {a.checkpoint}")
    if a.drafter and not pathlib.Path(a.drafter).is_dir():
        _conv.die(f"missing input: {a.drafter}")
    build(a, _conv.Job, _conv.fingerprint, _conv.die)
