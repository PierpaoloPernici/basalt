# Muse Glimmer 1.5 30B

Meta's **Muse Glimmer 1.5 30B** ([Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Apache-2.0): a
dense 30B multimodal model (text, image and video) with quantization-aware-trained NVFP4 weights and an optional
DFlash-2 assistant drafter. The text model, the DFlash-2 drafter, the Atem serve dialect and the vision tower
(`vision/mmproj`, projector `muse_glimmerv`) run on one card, for images and video.

## Pack

Built from Meta's NVFP4 release and its NVFP4 assistant:

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./Muse-Glimmer-1.5-30B-NVFP4-assistant
python3 tools/convert/convert.py \
  --checkpoint ./Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter ./Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --out models/Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --workers 16
```

- Projections and the embedding and head: NVFP4 (`NVFP4_PLANES`, the release's E2M1 codes and E4M3 scales, the FP32
  tensor scale as `<name>.scale`). The embedding and head rows are zero-padded to 202,112 (vocabulary 202,048). The
  calibrated W4A4 activation scales are left out: decode never runs 4-bit activations.
- Centered RMS norms: F32 with the "+1" folded in. The final norm: F32 as stored.
- Vision tower (`vision/mmproj`, projector `muse_glimmerv`): the release's MXFP8 and NVFP4 matrices decoded to BF16.
- Drafter (`--drafter`): the assistant's projections NVFP4, its convolution projections Q8_0, the base kernels and
  norms F32, the selector BF16, as `dflash.*` tensors.

## Architecture

The `muse_glimmer` architecture (code in `src/models/muse_glimmer`):

- **Layers:** 52. Sliding-window attention (window 2,048) on 39 of them, full attention on the 13 global ones (3, 7, ...,
  51), which carry no rotary positions (NoPE). 32 query heads and 2 KV heads of 128.
- **Attention:** weightless q/k RMS norms, the query scaled by `qk_scale_factor` (3.87), and an output gate on its own
  projection, `sigmoid(gate_proj(x))`.
- **Norms:** centered RMS sandwich norms, input and pre-FFN at `1e-5`, post-attention and post-FFN at `1e-8`. The token
  embedding gets a weightless RMS norm of its own.
- **FFN:** dense SwiGLU of 19,968.
- **Head:** final norm at `1e-5`, untied head, logits scaled by `output_multiplier` (0.196116) and softcapped
  `20 * tanh(x / 20)`.
- **Drafter:** DFlash-2: blocks of 16 (15 drafts and an anchor), 5 non-causal layers reading target layers 1, 13, 25, 37
  and 49, selector rank 256 top-16, sliding window 2,048, convolution kernel 2 over groups of 16.
- **Vision:** ViT-G/14, 50 layers of 1,536 wide (16 heads, 8,960 GELU), window attention over 32 x 32 patches on 3 of 4
  layers and full attention on the rest with a full final layer, 2D axial rotary positions, a 32 x 32 position table
  resampled bilinearly, pixel shuffle 2, at most 4,096 tokens a picture. A 2-layer GELU adapter (1,536 to 6,144)
  projects to the text width and a weightless RMS norm closes it. The learned 32 x 32 position table is resampled
  with the 1.5 `use_ij_pos_encoding` row/column order. Pictures and video frames are resized with Pillow's Lanczos-3
  filter (`processor_config.json` `resample = 1`). Video: 2 fps, up to 600 frames, 2-frame temporal patches,
  spatial compression ratio 4 (a 2 x 2 average over the patch grid before pixel shuffle), at most 256 compressed
  tokens a group after a canvas on 56-pixel compressed cells (`patch 14 * merge 2 * pool 2`).

## Prompt and decode

- Recommended sampling (the pack's `general.sampling.*`): temperature 1.0, top p 0.95, top k 64.
- Reply length: Basalt has no server-side default `max_tokens`; a request that omits `max_tokens` and
  `max_completion_tokens` may use the remaining context. Meta's serving default is 16,384 tokens: the client can send
  `max_tokens: 16384` (an explicit value always wins; `0` or `-1` keeps the remaining context).
- Reasoning effort: `low`, `medium`, `high`, `xhigh` (the template's default is `xhigh`). The template has no switch
  off; thinking off renders as `low`, its least level. Common client spellings: `max` is `xhigh`, and `minimal` is off.
- The serve dialect is `muse_glimmer`: the pack's Atem template, `to=self` reasoning blocks, `to=user` / `to=commentary`
  answers and one Atem `<atem:function_calls>` tool call per assistant message.
- KV cache: `--kv fp16` (default), or the hybrid `--kv int8` / `--kv nvfp4`: the 39 sliding-window layers stay fp16
  in a ring of window + prompt-chunk cells (2,048 + 4,096) and only the 13 full layers are quantized. With NVFP4 on
  the full layers, 1M context fits a 32 GB card (about 3.7 KiB/position plus ~240 MiB of rings). `--kv-resident N`
  streams the cells past N of the 13 full layers from page-locked host memory (read over the bus by decode windows and
  staged for prompt chunks); the 39 sliding-window rings stay on the card. `fp16`, `int8` and `nvfp4` streamed runs
  give the resident cache's greedy tokens and their checkpoints round-trip.
- KV quality against the BF16 reference (`basalt-bench --quality
  refs/muse-glimmer-1.5-30b/ref_glimmer15_bf16_assistant.safetensors --quality-max-context 36864`, all 417
  conversations / 322,164 rows, `role=assistant`, top 256, bootstrap 2000):

  | KV | KLD mean | KLD p99 | Top-1 | ln(PPL/base) | PPL ratio |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | fp16 | 0.0493 ± 0.0012 | 0.557 | 93.10 ± 0.16% | 0.06836 ± 0.00177 | 1.0708 ± 0.0019 |
  | int8 hybrid | 0.0492 ± 0.0012 | 0.556 | 93.08 ± 0.16% | 0.06844 ± 0.00177 | 1.0708 ± 0.0019 |
  | nvfp4 hybrid | 0.0538 ± 0.0013 | 0.609 | 92.78 ± 0.17% | 0.07322 ± 0.00184 | 1.0760 ± 0.0020 |

  int8 is indistinguishable from fp16. nvfp4 is a small but measurable degradation (+0.0045 KLD, -0.32 pp top-1,
  +0.5% PPL ratio) for about half the KV memory (4.0 GiB vs 7.2 GiB at 1M, both fitting one 32 GB card).
- Drafter: the pack's DFlash-2 block drafts with `--spec 16` (15 drafts and the anchor); `--spec 0` turns it off. The
  assistant config carries no `output_multiplier` or `final_logit_softcapping` (SGLang parses those as 1.0 and none
  for this draft), so the drafter's block logits are not scaled or softcapped; the pack's optional metadata keys are
  supported when another assistant specifies them.
- Images: `--vision dynamic` starts the in-engine CUDA encoder. An image is resized with Lanczos-3 to its
  aspect-ratio patch grid (28-pixel merged cells, at most 4,096 merged tokens) and encoded on the card by the 50-layer
  vision tower; the text model then reads its rows at the `<|patch|>` positions. `--vision cpu` runs the same tower in
  `CpuEncoder` through the `basalt-vision` sidecar (the engine skips its own encoder with `--vision-external`); its
  outputs match the GPU path at cosine 0.994 for pictures and 0.997 for a video group (the late BF16/FP16 layers'
  norm amplification, as against the float reference), and it is much slower but needs no VRAM.
- Video: `--vision dynamic` decodes/samples at 2 fps (up to 600 frames, even count rounded down), resizes each frame
  to its aspect-ratio canvas on 56-pixel compressed cells (patch 14 x merge 2 x pool 2) under 256 compressed tokens
  per group, cuts frames into two-frame temporal groups, encodes each group with both temporal taps, averages the
  2 x 2 spatial patch blocks before pixel shuffle (compression ratio 4) and emits the `<|video|>` pad rows with one
  `Time: X.Xs` per group (the first frame's time). `--video-max-tokens` overrides that per-group budget.
  `tools/convert/checkpoint_glimmer.py` validates the checkpoint's `video_processor` block (256 tokens, 600 frames at
  2 fps, ratio 4, Lanczos, mean/std 0.5) and writes `clip.vision.video_max_frame_tokens`,
  `clip.vision.video_max_frames` and `clip.vision.video_fps` into the projector metadata; the loader reads them when
  present and falls back to the 1.5 defaults (256, 600, 2.0) for older packs.
- Known limit: multi-GPU is not wired yet (`--gpu-mode` has no mode on this model).

## Verification

`tests/models/muse_glimmer/adapter_test` checks the pack metadata, the 39 sliding-window / 13 NoPE layer flags and the
DFlash-2 shape. `tests/models/muse_glimmer/forward_parity_test` (a pack and its GPU) compares the prompt rows' logits
against `tools/muse_glimmer_reference.py --logits-out` and the reference's greedy tokens: `13796, 26, 589, 7963` on
`The capital of France is`, with the logits within 0.64 max absolute of the float32 reference (a BF16/FP16 simulation of
the same forward is 0.69). `muse_glimmer_parity` checks the shared kernels at the model's geometry (head width 128,
window 2048, NoPE, the separate gate and the logits' cap), and `tests/kernels` runs its microbench lines.

`tests/models/muse_glimmer/draft_parity_test` (a pack and its GPU) checks the DFlash-2 drafter against
`tools/muse_glimmer_reference.py --draft-out D.npy --draft-logits-out L.npy` on the five-token prompt: the 15 draft ids
match exactly (`26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721`), the confidences
within 0.018, the block head logits (15 rows x 202,048) within 0.294 max absolute (RMS 0.054) and every row's top-1
token matches; a second call on the same anchor gives bit-identical ids and confidences. With greedy decoding the
fixed prompt `954,7963,323,11698,373` (`basalt --model ... --tokens 954,7963,323,11698,373 --max-context 4096
--max-new 128 --spec 16 --temperature 0`) accepts 118 of 135 drafts (87.4%) over 9 windows, 14.11 tokens per window
(draft 2.75 ms, verify 17.16 ms). Live chat at temperature 1 with top-k 64 accepts about 39-40%.

`tools/muse_glimmer_vision_reference.py` is the committed 50-layer float32 NumPy oracle of the vision tower. It reads
`vision/mmproj` from the pack in place and runs the complete picture/video path (patch embedding, 1.5 position order,
50 ViT layers with window/full attention and axial RoPE, `ln_post`, optional 2x2 video pool, pixel shuffle, adapter
and perception norm):

```sh
python tools/muse_glimmer_vision_reference.py --pack models/Muse-Glimmer-1.5-30B-NVFP4.basalt \
    --pattern 112x56 --dump /tmp/muse_vis_ref --out /tmp/muse_vis_ref/out.npy
python tools/muse_glimmer_vision_reference.py --pack models/Muse-Glimmer-1.5-30B-NVFP4.basalt \
    --pattern 112x56 --video --out /tmp/muse_vis_ref/video.npy
build/muse_glimmer_vision_parity /abs/path/Muse-Glimmer-1.5-30B-NVFP4.basalt /tmp/muse_vis_ref
```

On that 112 x 56 pattern the engine matches the oracle at embed cosine 0.9999998, post-ln cosine 0.9971 (relative L2
0.076), picture rows cosine 0.9981 (relative L2 0.062) and video rows cosine 0.9997 (relative L2 0.024); all 50
`layer_out.N` taps were checked with minimum cosine 0.977 and worst relative L2 0.214 (the late BF16/FP16 norm
amplification). `--image photo.png` decodes and resizes an image with Pillow before the same forward.

The vision tower was also checked against a NumPy reference built from the pack's `vision/mmproj`: on a 56 x 56 picture the
position-embedding + patch rows match to 1e-6 and early layers to the BF16/FP16 rounding of the stack (cosine
> 0.999998); a 476 x 28 picture crosses two 32-patch windows; with the 1.5 `use_ij_pos_encoding` row/column order its
resampled position embeddings match to 2e-4 and early layers to cosine > 0.999998 (the 1.0 swapped order used before
this check did not). For video, a 56 x 56 still looped as a video is compressed to one row (not four) and the live
server's prompt loses the corresponding pad tokens; the pooled output follows the reference 2 x 2 average and pixel
shuffle. The live server with `--vision dynamic` answers image requests (a 64 x 64 four-quadrant picture is read as
red, green, blue, yellow top-left to bottom-right) and video requests; `--vision cpu` answers the same image and video
requests through the CPU sidecar. `tests/vision/video_test` checks the Muse sampling, 56-pixel compressed frame
sizing, temporal-outer raster patch layout and first-frame timestamps. `tests/models/muse_glimmer/vision_parity_test`
also runs `CpuEncoder` on a picture and a two-frame group and compares them with the GPU rows (cosine 0.994 / 0.997,
relative L2 0.113 / 0.076); `kv_state_test` checks `--kv-resident 512` against resident tokens and its checkpoint
round-trip for `int8` and `nvfp4`. The picture
patch kernel and `patchify_video` now normalize in the same float order `(v * (1/255) - 0.5) * 2`, so a still image and
a two-frame video group of the same bytes produce identical patch rows.

`tests/vision/muse_vision_kernels_test` runs on the GPU without a pack: the 1.5 `use_ij` position resampling against the
host formula on an 8 x 4 non-square grid (exact; the old swapped order differs) and the 2 x 2 pool against the host BF16
average (bit for bit), both on a non-square grid. `tests/vision/mmproj_meta_test` opens a metadata-only projector with and without the optional
`clip.vision.video_max_frame_tokens` / `video_max_frames` / `video_fps` keys: present keys are read (and a negative fps
is refused), missing keys stay 0 for the model defaults. `tests/vision/preprocess_test` checks `resize_lanczos_to` against
Pillow 12.3's LANCZOS pixels byte for byte (the same 13 x 7 -> 6 x 10 case as the bicubic test), and
`tests/vision/video_test` checks the Muse video options on the 96 x 64 clip: truncating 4-frame sampling, a 112 x 56
canvas on the 56-pixel compressed grid, first-frame times and the 56-pixel cap. `tests/models/muse_glimmer/kv_state_test`
(a pack and its GPU) prefills 6,600 tokens with `--kv nvfp4` and the DFlash-2 drafter on so the 39 sliding-window rings
wrap past their 6,144-cell cap, asks the drafter for 15 drafts, saves and restores the conversation state (same bytes,
same 24 greedy tokens after restore), then fills to 12 positions before the 8,192 context end and checks drafting
falls back to plain decode while the last tokens still decode. `tests/models/muse_glimmer/vision_parity_test` (a pack and its GPU)
checks that the pack carries `clip.vision.use_ij_pos_encoding = 1` and `clip.vision.video_compression_ratio = 4`, then
takes a constant 112 x 56 picture and compares the embed tap's spatial deltas against the projector's 32 x 32 position
table in the 1.5 ij order (7e-9 max); for a patterned 112 x 56 still looped as a two-frame group it checks the video
path emits 2 x 6656 rows and matches an independent CPU reference of the 2 x 2 pool, pixel shuffle and error-function
GELU adapter built from the picture path's post-ln tap and the pack's adapter weights (relative L2 3.9e-4, max 0.019).

## Performance

On the RTX 5090 (NVFP4 pack, hybrid KV, one session):
- Prompt read of 16,383 tokens: 1,256 ms before the prompt-path tuning, 1,150 ms after (-8.4%, 13.0 -> 14.2k
  tok/s). The chunk path now sends the full attention layers through the BF16 NVFP4 products, keeps the 128-wide
  full-attention prompt kernel on a 16-position query tile (G >= 8), writes the post-norm products as BF16, and
  fuses each post-norm with its residual add (bitwise equal to the separate kernels).
- Decode verify window of 16 rows: 13.15 ms before, 12.91 ms after (-1.8%); the attention gate on its own projection
  and its BF16 activation pack are one kernel (bitwise equal). The rest of decode is weight-bandwidth bound: the target
  reads ~15.6 GB of weights per window and the DFlash-2 drafter ~2.2 GB; both already run near the card's streaming rate
  with PDL overlap between layers. Drafting stays ~1.96 ms per block.

## Reference

`tools/muse_glimmer_reference.py` is the NumPy (CPU, float32) forward of the text model, from the pack or from the
release's NVFP4 safetensors. On the five-token prompt `The capital of France is` the pack's and the release's logits
match to the bit and the model predicts ` Paris`.
