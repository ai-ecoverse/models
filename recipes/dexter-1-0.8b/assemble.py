import argparse
import json
import os
import shutil

import numpy as np
from safetensors import safe_open

EMBED = "model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"
PROCESSOR = ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "processor"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "host"), exist_ok=True)
    for f in PROCESSOR:
        shutil.copy(os.path.join(a.src, "processor", f), os.path.join(a.out, "processor", f))
    for f in ("LICENSE", "model_settings.json"):
        shutil.copy(os.path.join(a.src, f), os.path.join(a.out, f))
    shutil.copy(os.path.join(a.src, "pretrained_model", "config.json"), os.path.join(a.out, "policy_config.json"))
    clients = ["dexter.js"]
    if "q8" in a.variants:
        clients.extend(["webgpu.js", "kernels.js", "decoder.js", "vision.js", "heads.js", "webgpu_check.js"])
    for filename in clients:
        shutil.copy(os.path.join(a.recipe, "host", filename), os.path.join(a.out, "host", filename))
    with safe_open(os.path.join(a.src, "pretrained_model", "model.safetensors"), "np") as f:
        table = f.get_slice(EMBED)
        rows, hidden = table.get_shape()
        with open(os.path.join(a.out, "onnx", "embed_tokens_fp16.bin"), "wb") as dst:
            for s in range(0, rows, 8192):
                dst.write(np.ascontiguousarray(table[s : min(rows, s + 8192)].astype("<f2")).tobytes())
    policy = json.load(open(os.path.join(a.src, "pretrained_model", "config.json")))
    processor = json.load(open(os.path.join(a.src, "processor", "config.json")))
    variants = {v: {"vision": "onnx/vision_fp16.onnx", "step": f"onnx/step_{v}.onnx"} for v in a.variants}
    dexter = {
        "model": "dexter-1-0.8b",
        "default_variant": "q8" if "q8" in variants else a.variants[0],
        "variants": variants,
        "embed_tokens": {"file": "onnx/embed_tokens_fp16.bin", "dtype": "float16", "byte_order": "little", "shape": [rows, hidden]},
        "tokenizer": "processor/tokenizer.json",
        "prompt": "Device: pc. Screen: {width}x{height}. Task: {instruction}\n",
        "timestamp": "<{seconds:.2f} seconds>",
        "vision_start_token_id": processor["vision_start_token_id"],
        "vision_end_token_id": processor["vision_end_token_id"],
        "text_slots": 256,
        "head_tokens": 4,
        "segments": {"text": 0, "state": 1, "fovea": 2, "head": 4, "frame": 5},
        "image": {"factor": 32, "patch": 16, "merge": 2, "temporal": 2, "min_pixels": 65536,
                  "max_pixels": policy["max_image_pixels"], "mean": 0.5, "std": 0.5, "resize": "bilinear, antialiased, uint8 between passes"},
        "fovea": {"crop_px": policy["fovea_crop_px"], "render_px": policy["fovea_render_px"]},
        "vision_position": {"side": 48, "head_dim": 64, "theta": 10000.0},
        "history": {"rows": policy["n_history_cursor_states"], "control_hz": policy["control_hz"],
                    "input_frame_stride_ms": policy["input_frame_stride_ms"], "timestamp_every": policy["chunk_size"],
                    "timestamp_offset": policy["action_offset"], "click_hold_ms": policy["click_hold_ms"]},
        "state": {"columns": ["x", "y", "left", "right", "scroll"], "mean": 0.5, "std": 0.5},
        "projection": {"pixel_mean_xy": policy["pixel_mean_xy"], "pixel_scale_px": policy["pixel_scale_px"]},
        "actions": {"rows": policy["chunk_size"], "action_offset": policy["action_offset"],
                    "gestures": ["move", "hold", "click", "double_click", "right_click", "scroll_up", "scroll_down"],
                    "not_while_left_held": [4, 5, 6]},
        "status": {"names": ["in_progress", "complete", "impossible"], "complete_threshold": 0.9, "impossible_threshold": 0.9},
        "served_capture_sizes": [[1366, 768], [1280, 800], [1512, 982], [1024, 768]],
    }
    json.dump(dexter, open(os.path.join(a.out, "dexter.json"), "w"), indent=1)
    print("assembled")


if __name__ == "__main__":
    main()
