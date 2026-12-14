import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import onnx
import torch
from onnx import TensorProto
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graphs
from heads import Heads
from webgpu import export_webgpu

SUFFIX = {"fp16": "_fp16", "q8": "_q8"}


def export_heads(sd, path):
    heads = Heads(sd).eval()
    n = 1152
    args = (torch.randn(1, n, 1024), torch.tensor(n - 10), torch.rand(1, n, 2), torch.rand(1, n, 2),
            torch.rand(1, n) > 0.5, torch.rand(1, n) > 0.9)
    length = torch.export.Dim("length", min=64, max=8192)
    dyn = {"hidden": {1: length}, "valid_length": None, "image_positions": {1: length}, "image_sizes": {1: length},
           "crop_mask": {1: length}, "prompt_mask": {1: length}}
    with torch.no_grad():
        torch.onnx.export(heads, args, str(path), input_names=list(dyn), dynamic_shapes=dyn,
                          output_names=["pointer_xy", "status_logits", "gesture_logits", "heatmap"],
                          dynamo=True, opset_version=21, external_data=False, optimize=True)
    return onnx.load(str(path))


def quantize(model, dst):
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

    cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=None, bits=8)
    q = MatMulNBitsQuantizer(model, algo_config=cfg)
    q.process()
    graphs.save(q.model.model, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=["fp16", "q8"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(Path(a.model) / "pretrained_model" / "model.safetensors"))
    types = json.loads((Path(a.model) / "processor" / "config.json").read_text())["text_config"]["layer_types"]
    t0 = time.time()
    graphs.save(graphs.build_vision(sd, TensorProto.FLOAT16), out / "vision_fp16.onnx")
    print(f"vision_fp16 in {time.time() - t0:.1f} s", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        heads = export_heads(sd, Path(tmp) / "heads.onnx")
    t0 = time.time()
    step = graphs.build_step(sd, types, TensorProto.FLOAT16, heads)
    del sd
    if "fp16" in a.variants:
        graphs.save(step, out / "step_fp16.onnx")
        step = onnx.load(str(out / "step_fp16.onnx"))
    print(f"step_fp16 in {time.time() - t0:.1f} s", flush=True)
    if "q8" in a.variants:
        t0 = time.time()
        quantize(step, str(out / "step_q8.onnx"))
        export_webgpu(out)
        print(f"step_q8 in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
