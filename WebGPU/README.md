# WebGPU work log

This directory is a work log for the WebGPU experiments. The prototype source
and package manifest are intentionally excluded from PLeX 1.0.0. This directory
does not currently provide an installable Compatibilities package.

## Implemented in the local prototype

The prototype explored operation and codec compatibility for IREE's
WebGPU/SPIR-V target:

- declared a set of portable graph operations that can use the ordinary IREE
  lowering;
- expanded semantic Attention and requested F32 accumulation for its dot
  product while retaining F16 model storage;
- tiled large reductions to bound workgroup scratch, and selected a finite
  identity for ReduceMax;
- added a Q4K MatMul compatibility path for quantized weights, including
  contraction and output tiling;
- allowed Q4K packed rows to be gathered before decode for embedding lookup
  and tied projection use.

The experiments were intended to keep model math generic and express
target-specific behavior through the existing operation and codec
compatibility interfaces. They did not modify the pinned IREE source.

## Browser and Qwen3.5 experiments

The workspace also contains a local browser host, JavaScript binding,
tokenizer experiment, Qwen3.5 WebGPU manifests, and generated .mln files.
These are development artifacts, not part of the 1.0.0 release.

The current Qwen3.5 orchestration imports Native tokenizer and vision
providers. A browser build therefore needs a validated browser implementation
for those boundaries, as well as a clean build using the pinned IREE revision
and a browser runtime. The local PWA README claims a successful inference,
while its plan and current package imports describe unresolved browser
integration. Until that discrepancy is resolved by a reproducible clean build
and run, browser inference is considered unverified.

## Requirements before a future release

1. Restore the compatibility source and manifest as a normal package.
2. Build it from a clean checkout against the pinned IREE revision.
3. Resolve Qwen3.5 tokenizer and image preparation without Linux Native
   providers.
4. Build the .mln and browser host from source; do not rely on generated local
   artifacts.
5. Validate text and image prompts, streaming, repeated calls, numerical
   output, browser memory use, and supported GPU capabilities.

Until those steps pass, WebGPU remains experimental and is not a supported
PLeX deployment target.
