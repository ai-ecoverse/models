import base64
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import onnx
from onnx import TensorProto


def index_weights(graph, data_file):
    size = data_file.stat().st_size
    weights = defaultdict(list)
    names = {}
    for node in graph.node:
        if node.op_type == "LinearAttentionGate":
            names[node.input[1]] = "dt_bias"
            names[node.input[2]] = "decay_scale"
        if node.op_type != "MatMulNBits":
            continue
        attrs = {a.name: a.i for a in node.attribute}
        if attrs["bits"] != 8 or attrs["block_size"] != 32 or len(node.input) != 3:
            raise ValueError(f"{node.name} must use symmetric Q8 with blocks of 32")
        if not node.name.startswith("heads/"):
            continue
        key = {1024: "prompt", 1026: "key"}[attrs["K"]]
        names[node.input[1]] = key + "_Q8"
        names[node.input[2]] = key + "_scales"

    def sequence(tensor):
        match = re.search(r"_(\d+)(?:_Q8|_scales)?$", tensor.name)
        return int(match[1]) if match else -1

    for tensor in sorted(graph.initializer, key=sequence):
        name = tensor.name
        if name in names:
            key = names[name]
        elif name.startswith(("heads/pointer.", "heads/gesture.", "heads/status.")):
            key = name.removeprefix("heads/").removeprefix("pointer.").replace("prompt_query", "prompt").replace(".", "_")
        elif name.startswith("heads/") or tensor.data_type == TensorProto.INT64:
            continue
        else:
            key = re.sub(r"_\d+(?=_|$)", "", name)
        if key in {"zero_row", "qs", "l2s", "neg", "scale", "f"}:
            continue
        head = key.startswith(("status_", "gesture_", "query_", "prompt_", "key_"))
        expected = TensorProto.UINT8 if key.endswith("_Q8") else (
            TensorProto.FLOAT if head or key in {"dt_bias", "decay_scale"} else TensorProto.FLOAT16)
        if tensor.data_type != expected:
            raise ValueError(f"Unexpected data type for {name}")
        item_size = {TensorProto.UINT8: 1, TensorProto.FLOAT16: 2, TensorProto.FLOAT: 4}[expected]
        expected_length = math.prod(tensor.dims) * item_size
        if tensor.external_data:
            record = {item.key: item.value for item in tensor.external_data}
            offset, length = int(record["offset"]), int(record["length"])
            if (record["location"] != data_file.name or offset < 0 or offset + length > size
                    or length != expected_length):
                raise ValueError(f"Invalid WebGPU weight range for {name}")
            location = [offset, length]
        else:
            if len(tensor.raw_data) != expected_length:
                raise ValueError(f"Invalid WebGPU inline weight for {name}")
            location = base64.b64encode(tensor.raw_data).decode("ascii")
        weights[key].append([list(tensor.dims), location])
    return weights


def validate(index):
    image = index["vision_fp16"]
    step = index["step_q8"]

    def expect(group, keys, count, shape):
        for key in keys.split():
            entries = group.get(key, [])
            if len(entries) != count or any(dims != shape for dims, _ in entries):
                raise ValueError(f"Unexpected WebGPU weights for {key}")

    expect(image, "pos_embed", 1, [2304, 768])
    expect(image, "patch", 1, [1536, 768])
    expect(image, "patch_b", 1, [768])
    expect(image, "m1", 1, [3072, 3072])
    expect(image, "m1_b", 1, [3072])
    expect(image, "m2", 1, [3072, 1024])
    expect(image, "m2_b", 1, [1024])
    expect(image, "hw", 36, [12, 768, 64])
    expect(image, "hb", 36, [12, 1, 64])
    expect(image, "proj", 12, [768, 768])
    expect(image, "proj_b fc2_b", 12, [768])
    expect(image, "fc1", 12, [768, 3072])
    expect(image, "fc1_b", 12, [3072])
    expect(image, "fc2", 12, [3072, 768])
    expect(image, "ln ln_b", 25, [768])
    expect(step, "head_tokens", 1, [1, 4, 1024])
    expect(step, "state_proj_b", 1, [1024])
    expect(step, "key_bias prompt_bias", 1, [256])
    for key, width in (("query", 256), ("gesture", 7), ("status", 3)):
        expect(step, key + "_weight", 1, [width, 2048])
        expect(step, key + "_bias", 1, [width])
    expect(step, "conv", 18, [6144, 1, 4])
    expect(step, "gnorm", 18, [128])
    expect(step, "dt_bias decay_scale", 18, [16])
    norms = [[1024]]
    for layer in range(24):
        if layer % 4 == 3:
            norms.extend([[256], [256]])
        norms.extend([[1024], [1024]])
    if [dims for dims, _ in step["ln"]] != norms:
        raise ValueError("Unexpected decoder normalization order")
    for key, count, n, blocks in (
        ("state_proj", 1, 1024, 1), ("key", 1, 256, 33), ("prompt", 1, 256, 32),
        ("la_qkv", 18, 6144, 32), ("la_z", 18, 2048, 32), ("la_a", 18, 16, 32),
        ("la_b", 18, 16, 32), ("la_out", 18, 1024, 64), ("mgate", 24, 3584, 32),
        ("up", 24, 3584, 32), ("down", 24, 1024, 112), ("q", 6, 2048, 32),
        ("gate", 6, 2048, 32), ("k", 6, 512, 32), ("v", 6, 512, 32), ("o", 6, 1024, 64),
    ):
        expect(step, key + "_Q8", count, [n, blocks, 32])
        expect(step, key + "_scales", count, [n, blocks])


def export_webgpu(directory):
    root = Path(directory)
    index = {}
    for name in ("vision_fp16", "step_q8"):
        model = onnx.load(root / f"{name}.onnx", load_external_data=False)
        index[name] = index_weights(model.graph, root / f"{name}.onnx_data")
    validate(index)
    (root / "webgpu.json").write_text(json.dumps(index, separators=(",", ":")))
