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
ONNX graphs that run in a browser tab with onnxruntime-web on WebGPU. The JavaScript client also has a standalone WebGPU path for Q8. The authors' own server and client (GitHub: Steelman-Labs/dexter) are not needed.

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

## Standalone WebGPU

`host/webgpu.js` runs the Q8 model directly in WebGPU. It uses the same full-resolution inputs and the same
weights as the ONNX graphs. `onnx/webgpu.json` indexes both `.onnx_data` files and contains the small inline weights.
Keep the index and data files from the same export together.

Serve the export over HTTPS or loopback with HTTP byte ranges enabled for the embedding table. In a browser
module, use the processor's tokenizer and the same frames, instruction and history as above.

```js
import { Tokenizer } from '@huggingface/tokenizers';
import { DexterWebGPU } from './host/webgpu.js';

const json = async name => (await fetch('./processor/' + name + '.json')).json();
const tokenizer = new Tokenizer(await json('tokenizer'), await json('tokenizer_config'));
const model = await DexterWebGPU.load('./onnx/', tokenizer);
const prediction = await model.predict({ frames, width, height, task, states, times });
```

Pass two RGBA byte arrays, oldest first, and 60 rows of `[x, y, left, right, scroll]` with timestamps in seconds.
The result includes `pointer`, `gestureName`, status probabilities, `verdict`, the heatmap and four action `rows`.
Await each prediction before the next one and call `model.release()` when done.

This path requires `Float16Array`, `shader-f16`, subgroups that can reduce a 32-thread workgroup, and at least
ten storage bindings per shader stage. Use the ONNX graphs on devices that lack these capabilities. The client
expands Q8 matrices to fp16 once at load time (fp32 for the pointer projections), trading about 0.5 GiB of
extra GPU weight storage for faster steps. It reuses vision pipelines and bindings for the current capture size.
It recomputes all tokens and recurrent states on every request.

## Speed

Chrome 158 on an Apple M4 Max, 1280×800 synthetic form, 896×544 frame and 672×672 crop. Each entry is
the median of 15 warm sequential predictions from RGBA input through the final CPU decision, with cached
embedding rows. No experimental WebGPU flags were enabled.

| Q8 path | Time per step |
| --- | --: |
| onnxruntime-web 1.31.1 | 356 ms |
| Standalone WebGPU | 214 ms |
| Authors' MLX server path on the same machine (bf16, separate run) | 223 ms |

To repeat the browser check after conversion, serve the recipe's `fixtures/` directory on the same origin.
The checker compares all eight synthetic cases with PyTorch, requires a maximum pointer error of 3 pixels
and exact gesture and status agreement, then times 15 predictions on the first case.

```js
import { checkWebGPU } from './host/webgpu_check.js';
const { rows, times, median_ms } = await checkWebGPU(model, './fixtures/');
```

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
