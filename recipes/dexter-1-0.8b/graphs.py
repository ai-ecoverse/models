import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

VISION = "model.vlm_with_expert.vlm.model.visual."
TEXT = "model.vlm_with_expert.vlm.model.language_model."
HEADS = "model."
MS = "com.microsoft"
NP = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16}
F32, I64, U8, BOOL = TensorProto.FLOAT, TensorProto.INT64, TensorProto.UINT8, TensorProto.BOOL


class Graph:
    def __init__(self, dtype):
        self.dtype = dtype
        self.np = NP[dtype]
        self.nodes = []
        self.inits = {}
        self.inputs = []
        self.outputs = []
        self.count = 0

    def name(self, hint):
        self.count += 1
        return f"{hint}_{self.count}"

    def const(self, value, hint="c", dtype=None):
        arr = np.asarray(value, dtype=dtype if dtype is not None else self.np)
        name = self.name(hint)
        self.inits[name] = numpy_helper.from_array(np.ascontiguousarray(arr), name)
        return name

    def f32(self, value, hint="f"):
        return self.const(value, hint, np.float32)

    def i64(self, value, hint="i"):
        return self.const(value, hint, np.int64)

    def op(self, op_type, inputs, outputs=1, domain="", **attrs):
        names = [self.name(op_type.lower()) for _ in range(outputs)]
        self.nodes.append(helper.make_node(op_type, inputs, names, name=self.name(op_type), domain=domain, **attrs))
        return names[0] if outputs == 1 else names

    def input(self, name, elem, shape):
        self.inputs.append(helper.make_tensor_value_info(name, elem, shape))
        return name

    def output(self, value, name, elem, shape):
        self.nodes.append(helper.make_node("Identity", [value], [name], name=self.name("out")))
        self.outputs.append(helper.make_tensor_value_info(name, elem, shape))

    def cast(self, x, to):
        return self.op("Cast", [x], to=to)

    def to_dt(self, x):
        return x if self.dtype == F32 else self.cast(x, self.dtype)

    def to_f32(self, x):
        return x if self.dtype == F32 else self.cast(x, F32)

    def reshape(self, x, shape):
        return self.op("Reshape", [x, self.i64(shape, "shape")])

    def linear(self, x, w, b=None, hint="w"):
        y = self.op("MatMul", [x, self.const(w.T, hint)])
        return y if b is None else self.op("Add", [y, self.const(b, hint + "_b")])

    def model(self):
        g = helper.make_graph(self.nodes, "graph", self.inputs, self.outputs, list(self.inits.values()))
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)])
        m.ir_version = 10
        return m

    def inline(self, sub, prefix, rename):
        if len(sub.functions):
            raise ValueError("the heads graph has local functions")
        mapping = dict(rename)
        for init in sub.graph.initializer:
            new = prefix + init.name
            mapping[init.name] = new
            tensor = onnx.TensorProto()
            tensor.CopyFrom(init)
            tensor.name = new
            self.inits[new] = tensor
        for node in sub.graph.node:
            n = onnx.NodeProto()
            n.CopyFrom(node)
            n.name = prefix + (node.name or node.op_type)
            for i, v in enumerate(n.input):
                if v:
                    n.input[i] = mapping.get(v, prefix + v)
            for i, v in enumerate(n.output):
                n.output[i] = mapping.get(v, prefix + v)
            self.nodes.append(n)
        return {o.name: mapping.get(o.name, prefix + o.name) for o in sub.graph.output}


def t(sd, key):
    return sd[key].float().numpy()


def mrope_select(rotary=64, section=(11, 11, 10)):
    sel = np.zeros((3, rotary // 2), np.float32)
    sel[0] = 1
    for row, offset in ((1, 1), (2, 2)):
        idx = np.arange(offset, section[row] * 3, 3)
        sel[0, idx] = 0
        sel[row, idx] = 1
    return sel


def build_step(sd, layer_types, dtype, heads_model, theta=1e7, rotary=64):
    g = Graph(dtype)
    g.input("text_embeds", F32, [1, "text", 1024])
    g.input("projection", F32, [1, 60, 5])
    g.input("fovea_tokens", F32, [1, "fovea", 1024])
    g.input("frame_tokens", F32, [1, "frame", 1024])
    g.input("gather_index", I64, [1, "length"])
    g.input("position_ids", I64, [3, 1, "length"])
    g.input("image_positions", F32, [1, "length", 2])
    g.input("image_sizes", F32, [1, "length", 2])
    g.input("crop_mask", BOOL, [1, "length"])
    g.input("prompt_mask", BOOL, [1, "length"])
    g.input("valid_length", I64, [])

    state = g.linear(g.to_dt("projection"), t(sd, HEADS + "state_proj.weight"), t(sd, HEADS + "state_proj.bias"), "state_proj")
    head_tokens = g.const(t(sd, HEADS + "head_tokens.weight")[None], "head_tokens")
    zero = g.const(np.zeros((1, 1, 1024)), "zero_row")
    bank = g.op("Concat", [g.to_dt("text_embeds"), state, g.to_dt("fovea_tokens"), head_tokens, g.to_dt("frame_tokens"), zero], axis=1)
    index = g.op("Squeeze", ["gather_index", g.i64([0])])
    x = g.op("Gather", [bank, index], axis=1)

    inv = (1.0 / (theta ** (np.arange(0, rotary, 2, dtype=np.int64).astype(np.float32) / rotary))).astype(np.float32)
    pos = g.op("Unsqueeze", [g.cast("position_ids", F32), g.i64([3])])
    freqs = g.op("Mul", [g.op("Mul", [pos, g.f32(inv)]), g.f32(mrope_select(rotary)[:, None, None, :])])
    freqs = g.op("ReduceSum", [freqs, g.i64([0, 1])], keepdims=0)
    cos = g.to_dt(g.op("Cos", [freqs]))
    sin = g.to_dt(g.op("Sin", [freqs]))
    shape = g.op("Shape", [index])
    ones = g.op("ConstantOfShape", [g.op("Concat", [shape, shape], axis=0)], value=helper.make_tensor("v", dtype, [1], [1.0]))
    causal = g.op("Mul", [g.op("Trilu", [ones, g.i64(1)], upper=1), g.const(-10000.0, "neg")])
    pos_ids = g.op("Unsqueeze", [g.op("Range", [g.i64(0), g.op("Squeeze", [shape, g.i64([0])]), g.i64(1)]), g.i64([0])])
    l2_scale = g.const(np.full(128, 1 / math.sqrt(128)), "l2s")

    def norm_w(key):
        return g.const(1.0 + t(sd, key), "ln")

    def l2(y):
        n = g.op("SimplifiedLayerNormalization", [g.reshape(y, [1, -1, 16, 128]), l2_scale], axis=-1, epsilon=1e-6 / 128, stash_type=1)
        return g.reshape(n, [1, -1, 2048])

    def linear_attention(h, p):
        qkv = g.linear(h, t(sd, p + "in_proj_qkv.weight"), hint="la_qkv")
        z = g.linear(h, t(sd, p + "in_proj_z.weight"), hint="la_z")
        b = g.linear(h, t(sd, p + "in_proj_b.weight"), hint="la_b")
        a = g.linear(h, t(sd, p + "in_proj_a.weight"), hint="la_a")
        mixed = g.op("CausalConvWithState", [qkv, g.const(t(sd, p + "conv1d.weight"), "conv")], outputs=2, domain=MS,
                     activation="silu", channels_last=1)[0]
        q, k, v = g.op("Split", [mixed, g.i64([2048, 2048, 2048])], outputs=3, axis=-1)
        decay, beta = g.op("LinearAttentionGate", [a, g.f32(t(sd, p + "dt_bias")), g.f32(-np.exp(t(sd, p + "A_log"))), b],
                           outputs=2, domain=MS)
        core = g.op("LinearAttention", [l2(q), l2(k), v, "", decay, beta], outputs=2, domain=MS, q_num_heads=16,
                    kv_num_heads=16, update_rule="gated_delta", chunk_size=64)[0]
        core = g.op("GatedRMSNorm", [core, g.const(t(sd, p + "norm.weight"), "gnorm"), z], domain=MS, epsilon=1e-6, activation="silu")
        return g.linear(core, t(sd, p + "out_proj.weight"), hint="la_out")

    def attention(h, p):
        wq = t(sd, p + "q_proj.weight").reshape(8, 512, -1)
        q = g.reshape(g.linear(h, wq[:, :256].reshape(2048, -1), hint="q"), [1, -1, 8, 256])
        gate = g.linear(h, wq[:, 256:].reshape(2048, -1), hint="gate")
        k = g.reshape(g.linear(h, t(sd, p + "k_proj.weight"), hint="k"), [1, -1, 2, 256])
        v = g.linear(h, t(sd, p + "v_proj.weight"), hint="v")
        q = g.op("SimplifiedLayerNormalization", [q, norm_w(p + "q_norm.weight")], axis=-1, epsilon=1e-6, stash_type=1)
        k = g.op("SimplifiedLayerNormalization", [k, norm_w(p + "k_norm.weight")], axis=-1, epsilon=1e-6, stash_type=1)
        qr = g.op("RotaryEmbedding", [g.reshape(q, [1, -1, 2048]), pos_ids, cos, sin], domain=MS, num_heads=8, rotary_embedding_dim=rotary, interleaved=0)
        kr = g.op("RotaryEmbedding", [g.reshape(k, [1, -1, 512]), pos_ids, cos, sin], domain=MS, num_heads=2, rotary_embedding_dim=rotary, interleaved=0)
        qh = g.reshape(g.op("Transpose", [g.reshape(qr, [-1, 2, 4, 256])], perm=[1, 2, 0, 3]), [2, -1, 256])
        kt = g.op("Transpose", [g.reshape(kr, [-1, 2, 256])], perm=[1, 2, 0])
        vh = g.op("Transpose", [g.reshape(v, [-1, 2, 256])], perm=[1, 0, 2])
        scores = g.op("MatMul", [g.op("Mul", [qh, g.const(1 / 16.0, "qs")]), kt])
        scores = g.op("Add", [g.op("Reshape", [scores, g.op("Concat", [g.i64([2, 4]), shape, shape], axis=0)]), causal])
        probs = g.op("Softmax", [scores], axis=-1)
        out = g.op("MatMul", [g.op("Reshape", [probs, g.op("Concat", [g.i64([2, -1]), shape], axis=0)]), vh])
        out = g.reshape(g.op("Transpose", [g.reshape(out, [2, 4, -1, 256])], perm=[2, 0, 1, 3]), [1, -1, 2048])
        out = g.op("Mul", [out, g.op("Sigmoid", [gate])])
        return g.linear(out, t(sd, p + "o_proj.weight"), hint="o")

    def mlp(h, p):
        gate = g.linear(h, t(sd, p + "mlp.gate_proj.weight"), hint="mgate")
        up = g.linear(h, t(sd, p + "mlp.up_proj.weight"), hint="up")
        act = g.op("Mul", [g.op("Mul", [gate, g.op("Sigmoid", [gate])]), up])
        return g.linear(act, t(sd, p + "mlp.down_proj.weight"), hint="down")

    h = g.op("SimplifiedLayerNormalization", [x, norm_w(f"{TEXT}layers.0.input_layernorm.weight")], axis=-1, epsilon=1e-6, stash_type=1)
    for i, kind in enumerate(layer_types):
        p = f"{TEXT}layers.{i}."
        mix = attention(h, p + "self_attn.") if kind == "full_attention" else linear_attention(h, p + "linear_attn.")
        h, _, _, x = g.op("SkipSimplifiedLayerNormalization", [mix, x, norm_w(p + "post_attention_layernorm.weight")], outputs=4, domain=MS, epsilon=1e-6)
        nxt = f"{TEXT}layers.{i + 1}.input_layernorm.weight" if i + 1 < len(layer_types) else TEXT + "norm.weight"
        h, _, _, x = g.op("SkipSimplifiedLayerNormalization", [mlp(h, p), x, norm_w(nxt)], outputs=4, domain=MS, epsilon=1e-6)
    names = g.inline(heads_model, "heads/", {
        "hidden": g.to_f32(h), "valid_length": "valid_length", "image_positions": "image_positions",
        "image_sizes": "image_sizes", "crop_mask": "crop_mask", "prompt_mask": "prompt_mask"})
    g.output(names["pointer_xy"], "pointer_xy", F32, [1, 2])
    g.output(names["status_logits"], "status_logits", F32, [1, 3])
    g.output(names["gesture_logits"], "gesture_logits", F32, [1, 7])
    g.output(names["heatmap"], "heatmap", F32, [1, "length"])
    return g.model()


def pixel_patches(g):
    g.input("frames", U8, [2, "height", "width", 4])
    g.input("resize_w", F32, ["width", "resized_width"])
    g.input("resize_h", F32, ["resized_height", "height"])
    g.input("fovea_origin", I64, [2])
    g.input("fovea_resize_w", F32, [224, "fovea_px"])
    g.input("fovea_resize_h", F32, ["fovea_px", 224])
    rgb = g.op("Slice", [g.cast("frames", F32), g.i64([0]), g.i64([3]), g.i64([3])])
    chw = g.op("Transpose", [rgb], perm=[0, 3, 1, 2])

    def resize(x, rw, rh):
        x = g.op("Clip", [g.op("Round", [g.op("MatMul", [x, rw])]), g.f32(0.0), g.f32(255.0)])
        return g.op("Clip", [g.op("Round", [g.op("MatMul", [rh, x])]), g.f32(0.0), g.f32(255.0)])

    def patches(img):
        shape = g.op("Shape", [img])
        gh = g.op("Div", [g.op("Slice", [shape, g.i64([2]), g.i64([3]), g.i64([0])]), g.i64([32])])
        gw = g.op("Div", [g.op("Slice", [shape, g.i64([3]), g.i64([4]), g.i64([0])]), g.i64([32])])
        target = g.op("Concat", [g.i64([2, 3]), gh, g.i64([2, 16]), gw, g.i64([2, 16])], axis=0)
        grid = g.op("Transpose", [g.op("Reshape", [img, target])], perm=[2, 5, 3, 6, 1, 0, 4, 7])
        return g.op("Sub", [g.op("Mul", [g.reshape(grid, [-1, 1536]), g.f32(1.0 / 127.5)]), g.f32(1.0)])

    frame = patches(resize(chw, "resize_w", "resize_h"))
    newest = g.op("Slice", [chw, g.i64([1]), g.i64([2]), g.i64([0])])
    x0 = g.op("Slice", ["fovea_origin", g.i64([0]), g.i64([1]), g.i64([0])])
    y0 = g.op("Slice", ["fovea_origin", g.i64([1]), g.i64([2]), g.i64([0])])
    starts = g.op("Concat", [y0, x0], axis=0)
    crop = g.op("Slice", [newest, starts, g.op("Add", [starts, g.i64([224, 224])]), g.i64([2, 3])])
    fovea = resize(crop, "fovea_resize_w", "fovea_resize_h")
    fovea = g.op("Expand", [fovea, g.op("Concat", [g.i64([2]), g.op("Shape", [fovea], start=1)], axis=0)])
    return [frame, patches(fovea)]


def build_vision(sd, dtype, depth=12, heads=12):
    g = Graph(dtype)
    names = ["frame", "fovea"]
    sources = pixel_patches(g)
    for n in names:
        g.input(f"{n}_pos_index", I64, [4, f"{n}_n"])
        g.input(f"{n}_pos_weight", F32, [4, f"{n}_n"])
        g.input(f"{n}_cos", F32, [f"{n}_n", 64])
        g.input(f"{n}_sin", F32, [f"{n}_n", 64])
    w = t(sd, VISION + "patch_embed.proj.weight")
    table = g.const(t(sd, VISION + "pos_embed.weight"), "pos_embed")
    x = g.linear(g.to_dt(g.op("Concat", sources, axis=0)), w.reshape(w.shape[0], -1), t(sd, VISION + "patch_embed.proj.bias"), "patch")
    pos_parts, sizes, rope = [], [], []
    for n in names:
        weighted = g.op("Mul", [g.op("Gather", [table, f"{n}_pos_index"], axis=0), g.to_dt(g.op("Unsqueeze", [f"{n}_pos_weight", g.i64([2])]))])
        pos_parts.append(g.op("ReduceSum", [weighted, g.i64([0])], keepdims=0))
        size = g.op("Shape", [f"{n}_pos_weight"], start=1, end=2)
        sizes.append(size)
        ids = g.op("Unsqueeze", [g.op("Range", [g.i64(0), g.op("Squeeze", [size, g.i64([0])]), g.i64(1)]), g.i64([0])])
        half = [g.to_dt(g.op("Slice", [f"{n}_{k}", g.i64([0]), g.i64([32]), g.i64([1])])) for k in ("cos", "sin")]
        rope.append((ids, *half))
    x = g.op("Unsqueeze", [g.op("Add", [x, g.op("Concat", pos_parts, axis=0)]), g.i64([0])])
    split = g.op("Concat", sizes, axis=0)
    scale = g.const(1.0 / math.sqrt(64), "scale")
    p0 = VISION + "blocks.0."
    h = g.op("LayerNormalization", [x, g.const(t(sd, p0 + "norm1.weight"), "ln"), g.const(t(sd, p0 + "norm1.bias"), "ln_b")], axis=-1, epsilon=1e-6)
    for i in range(depth):
        p = f"{VISION}blocks.{i}."
        wqkv = t(sd, p + "attn.qkv.weight").reshape(3, heads, 64, 768)
        bqkv = t(sd, p + "attn.qkv.bias").reshape(3, heads, 1, 64)
        wq, wk, wv = (g.const(wqkv[j].transpose(0, 2, 1), "hw") for j in range(3))
        bq, bk, bv = (g.const(bqkv[j], "hb") for j in range(3))
        outs = []
        for part, (ids, cos, sin) in zip(g.op("Split", [h, split], outputs=2, axis=1), rope):
            q, k, v = (g.op("Unsqueeze", [g.op("Add", [g.op("MatMul", [part, wt]), bt]), g.i64([0])]) for wt, bt in ((wq, bq), (wk, bk), (wv, bv)))
            q = g.op("RotaryEmbedding", [q, ids, cos, sin], domain=MS, interleaved=0)
            k = g.op("RotaryEmbedding", [k, ids, cos, sin], domain=MS, interleaved=0)
            scores = g.op("MatMul", [g.op("Mul", [q, scale]), g.op("Transpose", [k], perm=[0, 1, 3, 2])])
            o = g.op("MatMul", [g.op("Softmax", [scores], axis=-1), v])
            outs.append(g.reshape(g.op("Transpose", [o], perm=[0, 2, 1, 3]), [1, -1, heads * 64]))
        att = g.linear(g.op("Concat", outs, axis=1), t(sd, p + "attn.proj.weight"), t(sd, p + "attn.proj.bias"), "proj")
        h, _, _, x = g.op("SkipLayerNormalization", [att, x, g.const(t(sd, p + "norm2.weight"), "ln"), g.const(t(sd, p + "norm2.bias"), "ln_b")], outputs=4, domain=MS, epsilon=1e-6)
        f1 = g.op("FastGelu", [g.op("MatMul", [h, g.const(t(sd, p + "mlp.linear_fc1.weight").T, "fc1")]), g.const(t(sd, p + "mlp.linear_fc1.bias"), "fc1_b")], domain=MS)
        f2 = g.linear(f1, t(sd, p + "mlp.linear_fc2.weight"), t(sd, p + "mlp.linear_fc2.bias"), "fc2")
        nxt = f"{VISION}blocks.{i + 1}.norm1." if i + 1 < depth else VISION + "merger.norm."
        h, _, _, x = g.op("SkipLayerNormalization", [f2, x, g.const(t(sd, nxt + "weight"), "ln"), g.const(t(sd, nxt + "bias"), "ln_b")], outputs=4, domain=MS, epsilon=1e-6)
    m1 = g.op("MatMul", [g.reshape(h, [-1, 4 * 768]), g.const(t(sd, VISION + "merger.linear_fc1.weight").T, "m1")])
    m1 = g.op("BiasGelu", [m1, g.const(t(sd, VISION + "merger.linear_fc1.bias"), "m1_b")], domain=MS)
    tokens = g.to_f32(g.linear(m1, t(sd, VISION + "merger.linear_fc2.weight"), t(sd, VISION + "merger.linear_fc2.bias"), "m2"))
    frame, fovea = g.op("Split", [tokens, g.op("Div", [split, g.i64([4])])], outputs=2, axis=0)
    g.output(g.op("Unsqueeze", [frame, g.i64([0])]), "frame_tokens", F32, [1, "frame_tokens_n", 1024])
    g.output(g.op("Unsqueeze", [fovea, g.i64([0])]), "fovea_tokens", F32, [1, "fovea_tokens_n", 1024])
    return g.model()


def save(model, path):
    path = Path(path)
    for f in (path, Path(str(path) + "_data")):
        if f.exists():
            f.unlink()
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + "_data", size_threshold=1024)
