---
license: apache-2.0
language:
- en
library_name: onnx
pipeline_tag: robotics
base_model: __SOURCE_REPO__
base_model_relation: quantized
tags:
- onnx
- webgpu
- computer-use
- gui-agent
- vla
---

# Dexter-1 0.8B, ONNX for WebGPU

Dexter-1 0.8B by Steelman Labs (Hugging Face: __SOURCE_REPO__, revision `__SOURCE_REVISION__`) is a
vision-language-action model that drives a mouse cursor from one short instruction. This repository holds it as
ONNX graphs that run in a browser tab with onnxruntime-web on WebGPU, plus a JavaScript reference client for the
host side. The authors' own server and client (GitHub: Steelman-Labs/dexter) are not needed.

Dexter-1 controls a cursor. Run it only against screens you are willing to have clicked: a sandboxed page, a
virtual desktop, or a VM.

## Files

| Variant | Vision | Step (decoder and heads) | Size |
| --- | --- | --- | --: |
__VARIANT_ROWS__

- `onnx/embed_tokens_fp16.bin`: the text embedding table, `[248320, 1024]` little-endian float16, one 2048-byte row
  per token id. Clients read the rows they need with HTTP range requests.
- `processor/`: tokenizer and processor configuration of the source model.
- `dexter.json`: every constant the host needs (prompt and timestamp formats, grids, history, projection, heads).
- `policy_config.json`, `model_settings.json`, `LICENSE`: copied from the source repository.
- `host/dexter.js`: the reference host client in plain JavaScript (tokenizer from `@huggingface/tokenizers`).
- `export/`: the recipe that made this repository.

q4 is not offered: on the parity screens it changed a gesture decision and moved the pointer by several pixels.

## One step

Dexter-1 keeps no state between steps. Each step reads one sequence of about 1,100 tokens:

1. The prompt `Device: pc. Screen: WxH. Task: <instruction>\n`, tokenized.
2. `<vision_start>`, the frame tokens, `<vision_end>`: the newest capture and the one at least 200 ms older, resized
   with antialiased bilinear filtering to the smart-resize grid (at most 518,400 pixels; 896x544 for a 1280x800
   capture), read as one temporal patch pair.
3. `<vision_start>`, the fovea tokens, `<vision_end>`: a 224 px crop of the newest capture around the cursor,
   upscaled to 672 px (441 tokens). Their m-RoPE positions are those of the frame patch under each crop patch.
4. 60 cursor states (2 s at 30 Hz) as rows `[x, y, left, right, scroll]`, projected to pixels and embedded by the
   graph; a timestamp string `<0.07 seconds>` before every fourth row (the rows 2, 6, 10, ... before the newest).
5. 4 learned head tokens.

`vision_fp16.onnx` takes the two captures as RGBA bytes and does the resize, the crop, the normalization and the
patching on the GPU:

- `frames` u8 `[2, H, W, 4]` (older, newest), `resize_w` f32 `[W, W']`, `resize_h` f32 `[H', H]` (antialiased
  bilinear weights), `fovea_origin` i64 `[2]` (crop x, y), `fovea_resize_w` f32 `[224, 672]`, `fovea_resize_h` f32
  `[672, 224]`;
- `{frame,fovea}_pos_index` i64 `[4, n]`, `{frame,fovea}_pos_weight` f32 `[4, n]` (bilinear position embedding),
  `{frame,fovea}_cos`, `{frame,fovea}_sin` f32 `[n, 64]` (vision rotary tables), n the patch count;
- outputs `frame_tokens` f32 `[1, n/4, 1024]` and `fovea_tokens` f32 `[1, 441, 1024]`.

`step_*.onnx` assembles the sequence with a gather and runs the 24-layer decoder and the three heads:

- `text_embeds` f32 `[1, 256, 1024]` (embedding rows of the text ids in order of appearance), `projection` f32
  `[1, 60, 5]`, `fovea_tokens`, `frame_tokens`, `gather_index` i64 `[1, L]` (row of the bank
  `[text 256 | state 60 | fovea | head 4 | frame | zero]` for every position), `position_ids` i64 `[3, 1, L]`,
  `image_positions` f32 `[1, L, 2]` and `image_sizes` f32 `[1, L, 2]` (patch centres and sizes in unit
  coordinates, zero elsewhere), `crop_mask` bool `[1, L]` (fovea tokens), `prompt_mask` bool `[1, L]` (prompt
  tokens), `valid_length` i64 `[]` (L);
- outputs `pointer_xy` f32 `[1, 2]` (unit coordinates), `status_logits` f32 `[1, 3]` (in progress, complete,
  impossible), `gesture_logits` f32 `[1, 7]` (move, hold, click, double click, right click, scroll up, scroll
  down), `heatmap` f32 `[1, L]`.

The host masks right click and both scrolls while the left button is held, takes the argmax gesture and plays it as
4 cursor rows 33 ms apart. Like the authors' player, it starts a step on the first control frame that has not been
played once the answer arrives (or when the previous step ends), not at a fixed offset from the frame it read; the
`action_offset` of 2 only sets when the next step is requested. `host/dexter.js` implements all of it and the
client loop of the authors' player.

The decoder uses com.microsoft `LinearAttention`, `LinearAttentionGate`, `CausalConvWithState`, `GatedRMSNorm`,
`RotaryEmbedding` and `SkipSimplifiedLayerNormalization`; it needs onnxruntime 1.31 or newer (web, node or Python).

## Speed

One step at 1280x800 in Chrome 158 on an Apple M4 Max, onnxruntime-web 1.31.1, WebGPU, median of 15:

| | Time |
| --- | --: |
| q8 (vision fp16, decoder q8), end to end in the page | 346 ms |
| of which vision | about 150 ms |
| of which decoder and heads | about 195 ms |
| the same machine, the authors' MLX server path (bf16) | 223 ms |

## Parity

Against the authors' PyTorch code in fp32 on __CASES__ deterministic synthetic screens (sign-up form, file list,
article; 1280x800 and 1366x768), with onnxruntime on CPU:

| Variant | Pointer error | Gesture agrees | Status agrees | Gesture logit delta | Status logit delta |
| --- | --: | --: | --: | --: | --: |
__PARITY_ROWS__

The reference itself hits the intended target on __ON_TARGET__ of the __TARGETED__ screens that name one. The
JavaScript host builds the same token layout as the reference on every screen; its CPU image path matches torch's
uint8 resize to within one level.

## License

Apache-2.0, like the source model. Dexter-1 0.8B is a fine-tune of Hcompany/Holo-3.1-0.8B (Apache-2.0), which is
built on Qwen/Qwen3.5-0.8B (Apache-2.0). See `LICENSE`.
