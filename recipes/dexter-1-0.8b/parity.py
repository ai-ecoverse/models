import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from host import decide, step_feeds, vision_feeds

EMBED = "model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"
GATES = {
    "fp32": dict(pointer_px=1.0, gesture=1.0, status=1.0),
    "fp16": dict(pointer_px=3.0, gesture=1.0, status=1.0),
    "q8": dict(pointer_px=3.0, gesture=1.0, status=1.0),
}


class EmbedRows:
    def __init__(self, path):
        self.file = safe_open(path, "np")
        self.table = self.file.get_slice(EMBED)
        self.shape = tuple(self.table.get_shape())

    def __getitem__(self, ids):
        return np.stack([self.table[int(i) : int(i) + 1][0] for i in np.asarray(ids)]).astype(np.float16).astype(np.float32)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def run_case(case, vision, step, embed):
    frame_grid = case["frame_grid"]
    t0 = time.perf_counter()
    vf = vision_feeds(list(case["frames"]), case["states_raw"][-1, :2], (int(frame_grid[0]) * 16, int(frame_grid[1]) * 16))
    frame_tokens, fovea_tokens = vision.run(["frame_tokens", "fovea_tokens"], {i.name: vf[i.name] for i in vision.get_inputs()})
    t1 = time.perf_counter()
    xy, status, gesture, heatmap = step.run(None, step_feeds(case, embed, fovea_tokens, frame_tokens))
    t2 = time.perf_counter()
    size = case["size"].astype(np.float64)
    ref_heat = case["ref_heatmap"]
    finite = np.isfinite(ref_heat)
    return dict(
        pointer_px=float(np.abs((xy[0] - case["ref_pointer"]) * size).max()),
        pointer=[float(v) for v in xy[0]],
        heatmap_argmax_same=bool(np.argmax(np.where(finite, heatmap[0], -np.inf)) == np.argmax(np.where(finite, ref_heat, -np.inf))),
        status_logit_max_abs=float(np.abs(status[0] - case["ref_status"]).max()),
        status_prob_max_abs=float(np.abs(softmax(status[0]) - softmax(case["ref_status"])).max()),
        status_same=bool(np.argmax(status[0]) == np.argmax(case["ref_status"])),
        gesture_logit_max_abs=float(np.abs(gesture[0] - case["ref_gesture"]).max()),
        gesture_same=bool(decide(gesture[0], case["state"]) == int(case["ref_decision"])),
        vision_ms=(t1 - t0) * 1000,
        step_ms=(t2 - t1) * 1000,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import onnxruntime as ort

    embed = EmbedRows(os.path.join(a.model, "pretrained_model", "model.safetensors"))
    cases = [dict(np.load(p)) for p in sorted(glob.glob(os.path.join(a.refs, "case_*.npz")), key=lambda p: int(p.split("_")[-1][:-4]))]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    vision = ort.InferenceSession(os.path.join(a.onnx, "vision_fp16.onnx"), so, providers=["CPUExecutionProvider"])
    result = dict(cases=len(cases), variants={})
    failed = []
    for variant in a.variants:
        step = ort.InferenceSession(os.path.join(a.onnx, f"step_{variant}.onnx"), so, providers=["CPUExecutionProvider"])
        rows = []
        for i, case in enumerate(cases):
            row = dict(case=i, **run_case(case, vision, step, embed))
            rows.append(row)
            print(variant, json.dumps(row), flush=True)
        n = len(rows)
        summary = dict(
            pointer_px=max(r["pointer_px"] for r in rows),
            gesture_same=sum(r["gesture_same"] for r in rows),
            status_same=sum(r["status_same"] for r in rows),
            heatmap_argmax_same=sum(r["heatmap_argmax_same"] for r in rows),
            gesture_logit_max_abs=max(r["gesture_logit_max_abs"] for r in rows),
            status_logit_max_abs=max(r["status_logit_max_abs"] for r in rows),
            status_prob_max_abs=max(r["status_prob_max_abs"] for r in rows),
        )
        gate = GATES[variant]
        ok = summary["pointer_px"] <= gate["pointer_px"] and summary["gesture_same"] >= gate["gesture"] * n and summary["status_same"] >= gate["status"] * n
        summary["gate"] = dict(gate, passed=ok)
        result["variants"][variant] = dict(summary=summary, rows=rows)
        print(variant, json.dumps(summary), flush=True)
        if not ok:
            failed.append(variant)
        del step
    json.dump(result, open(a.out, "w"), indent=1)
    if failed:
        raise SystemExit(f"parity gate failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
