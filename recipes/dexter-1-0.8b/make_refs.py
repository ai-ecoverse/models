import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref import Reference, export_inputs
from synth import CASES, make_case

GESTURES = ["move", "hold", "click", "double_click", "right_click", "scroll_up", "scroll_down"]
STATUS = ["in_progress", "complete", "impossible"]


def inside(xy, box, size, slack=8):
    x, y = xy[0] * size[0], xy[1] * size[1]
    return box[0] - slack <= x <= box[2] + slack and box[1] - slack <= y <= box[3] + slack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    ref = Reference("cpu", "float32")
    rows = []
    for i in range(len(CASES)):
        case = make_case(i)
        prepared, task = ref.prepare(case)
        parts = ref.parts(prepared)
        actions, _, _, pointer, _ = ref.run(prepared)
        data = export_inputs(ref, prepared, parts)
        data["frames"] = np.stack(case["frames"]).astype(np.uint8)
        data["states_raw"] = case["states"].astype(np.float32)
        data["times"] = case["times"].astype(np.float64)
        data["size"] = np.array(case["size"], np.int64)
        np.savez(os.path.join(a.out, f"case_{i}.npz"), **data)
        xy = data["ref_pointer"]
        target = next((k for k in case["boxes"] if k.lower() in case["task"].lower() or k.split(".")[0].lower() in case["task"].lower()), None)
        rows.append(dict(
            case=i, task=task, page=case["page"], size=list(case["size"]), tokens=int(len(data["segment"])),
            pointer_px=[round(float(xy[0] * case["size"][0]), 1), round(float(xy[1] * case["size"][1]), 1)],
            target=target, on_target=bool(target and inside(xy, case["boxes"][target], case["size"])),
            gesture=GESTURES[int(data["ref_decision"])], status=STATUS[int(np.argmax(data["ref_status"]))],
            run_pointer_matches=bool(np.allclose(pointer[0], np.clip(xy, 0, 1), atol=1e-5)),
            actions=np.asarray(actions[0]).round(4).tolist(),
        ))
        print(json.dumps(rows[-1]), flush=True)
    if not all(r["run_pointer_matches"] for r in rows):
        raise SystemExit("the reference's run_inference pointer differs from its own heads")
    json.dump(rows, open(a.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
