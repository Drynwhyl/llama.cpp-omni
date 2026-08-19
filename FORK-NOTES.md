# voxcpm2-gfx9-optimized

Local Vulkan performance work for **VoxCPM2 TTS** on **Vega 10 / gfx900**
(MI25-class cards) with Mesa RADV, carried on top of
[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni).

Measured on a Radeon Pro WX 9100 (= MI25, 16 GB HBM2, PCIe 3.0 x8),
RADV 26.1.7, `timesteps=10`, seed 42.

## Results

| stage | RTF |
|---|---|
| stock omni master, Vulkan | ~1.69 |
| + nohvv (`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`) | 1.38 |
| + Phase 1: decode state in device buffers | 1.29 |
| + Phase 2: qkv + MLP weight-concat fusions | 1.09 |
| + VAE convT v3 + im2col v2 | ~0.99 |
| + Phase 6: skinny-N mmq tile (BN=24) | 0.94 |
| + MUL_MAT+ADD split-k bias fusion | 0.85 |
| + VAE convT GEMM+col2im (CUDA technique port) | **0.75–0.79** |

DiT 3.44 s, VAE 0.51 s (was 1.47 s). Audio validated at every step:
bit-identical (class A) where stated in commit messages; class B changes
gated on PCM correlation ≥ 0.99999 vs baseline.

## Build / run

```sh
cmake -B build -DGGML_VULKAN=ON
cmake --build build -j24 --target voxcpm2-cli
```

```sh
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 \
RADV_EXPERIMENTAL=transfer_queue \
GGML_VK_VISIBLE_DEVICES=0 \
build/bin/voxcpm2-cli -t 'текст' -r ref16k.wav \
  --timesteps 10 --cfg 2.0 --seed 42 <base.gguf> <acoustic.gguf>
```

## Highlights

- `GGML_OP_SILU_MUL` fused op (`silu_mul.comp`) — silu(gate)*up in one
  dispatch on the fused gate|up matmul output (bit-exact).
- Skinny-N mmq tile (`BM32xBN24`, n ≤ 24 selector) for Q8_0 matmuls at
  N=22 — additive pipelines only, big-N path untouched.
- `MUL_MAT+ADD` fusion for n>1 with split-k bias reduce (occupancy win
  on gfx900: forced split_k=2 fills 64 CUs).
- `conv_transpose_1d` GEMM+col2im — port of the CUDA occupancy technique
  (columns = input × kernelᵀ, then trivial scatter).
  `GGML_VK_CONVT_GEMM=0` falls back to the bit-identical 1-thread path.
- Phase 3: env-gated Vulkan command-buffer replay
  (`GGML_VK_GRAPH_REPLAY=1`) — kept for CPU-bound schedules; on gfx900
  the wall is GPU-side dispatch, replay does not help (~0.4%).

## Known upstream findings (not fixed upstream)

- ggml-vulkan **unary** shaders (`silu.comp` & co) index linearly and
  ignore `nb[]` strides — wrong values on strided-view inputs.
  Worked around at graph level; genuine bug in current master.
- RADV segfaults on `NULL pInheritanceInfo` for compute-only secondary
  command buffers (VUID-vkBeginCommandBuffer-00051).
- Vulkan spec: no implicit memory visibility between commands —
  per-node barriers in ggml-vulkan are mandatory (skip → NaN).

## Status

Local homelab work-in-progress. Branches: `voxcpm2-gfx9-optimized`
(this one), `hip-port` (same graph on HIP/gfx900 — Vulkan wins).
Upstream-PR-friendly by default; no AI-generated code was contributed
to ggml-org/llama.cpp from here.
