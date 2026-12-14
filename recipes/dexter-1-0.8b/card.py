import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--variants", nargs="+", required=True)
a = ap.parse_args()
e = os.environ
parity = json.load(open(f"{a.results}/parity.json"))
reference = json.load(open(f"{a.results}/reference.json"))


def size(stem):
    folder = f"{a.out}/onnx"
    return sum(os.path.getsize(f"{folder}/{f}") for f in os.listdir(folder) if f.startswith(stem + "."))


rows = []
for v in a.variants:
    total = size("vision_fp16") + size(f"step_{v}")
    rows.append(f"| {v} | `onnx/vision_fp16.onnx` | `onnx/step_{v}.onnx` | {total / 1e6:,.0f} MB |")
n = parity["cases"]
prow = []
for v in a.variants:
    s = parity["variants"][v]["summary"]
    prow.append(f"| {v} | {s['pointer_px']:.2f} px | {s['gesture_same']}/{n} | {s['status_same']}/{n} "
                f"| {s['gesture_logit_max_abs']:.3f} | {s['status_logit_max_abs']:.3f} |")
targeted = [r for r in reference if r["target"]]
card = (open(a.template).read()
        .replace("__SOURCE_REPO__", e["RECIPE_SOURCE_REPO"])
        .replace("__SOURCE_REVISION__", e["RECIPE_SOURCE_REVISION"][:7])
        .replace("__VARIANT_ROWS__", "\n".join(rows))
        .replace("__PARITY_ROWS__", "\n".join(prow))
        .replace("__CASES__", str(n))
        .replace("__ON_TARGET__", str(sum(r["on_target"] for r in targeted)))
        .replace("__TARGETED__", str(len(targeted))))
open(f"{a.out}/README.md", "w").write(card)
print("card written")
