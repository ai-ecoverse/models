import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from host import vision_feeds


def fixtures(refs, out):
    os.makedirs(out, exist_ok=True)
    meta = []
    for path in sorted(glob.glob(os.path.join(refs, "case_*.npz")), key=lambda p: int(p.split("_")[-1][:-4])):
        i = int(os.path.basename(path)[5:-4])
        c = np.load(path)
        for k in range(2):
            np.ascontiguousarray(c["frames"][k]).tofile(os.path.join(out, f"case_{i}_frame{k}.bin"))
        w, h = (int(v) for v in c["size"])
        meta.append(dict(case=i, width=w, height=h, task=str(c["task"]) if "task" in c else None,
                         pointer=c["ref_pointer"].tolist(), gesture=int(c["ref_decision"]), status=int(np.argmax(c["ref_status"])),
                         states=c["states_raw"].tolist(), times=c["times"].tolist()))
    return meta


def compare(refs, js):
    rows = []
    for path in sorted(glob.glob(os.path.join(refs, "case_*.npz")), key=lambda p: int(p.split("_")[-1][:-4])):
        i = int(os.path.basename(path)[5:-4])
        ref = dict(np.load(path))
        got = json.load(open(os.path.join(js, f"js_{i}.json")))
        load = lambda name, dtype, shape: np.fromfile(os.path.join(js, f"js_{i}_{name}.bin"), dtype).reshape(shape)
        frame = load("frame", np.float32, ref["frame_patches"].shape)
        fovea = load("fovea", np.float32, ref["fovea_patches"].shape)
        gh, gw = (int(v) * 16 for v in ref["frame_grid"])
        feeds = vision_feeds(list(ref["frames"]), ref["states_raw"][-1, :2], (gh, gw))
        same = lambda key, value: bool(np.array_equal(np.asarray(got[key]), value))
        table_err = 0.0
        table_same = True
        for n in ("frame", "fovea"):
            for key, dtype in (("pos_index", np.int64), ("pos_weight", np.float32), ("cos", np.float32), ("sin", np.float32)):
                want = feeds[f"{n}_{key}"]
                have = load(f"{n}_{key}", dtype, want.shape)
                if dtype == np.int64:
                    table_same &= bool(np.array_equal(have, want))
                else:
                    table_err = max(table_err, float(np.abs(have - want).max()))
        rw = load("resize_w", np.float32, feeds["resize_w"].shape)
        rh = load("resize_h", np.float32, feeds["resize_h"].shape)
        diff_f = np.abs(frame - ref["frame_patches"])
        diff_v = np.abs(fovea - ref["fovea_patches"])
        rows.append(dict(
            case=i,
            token_ids=same("token_ids", ref["token_ids"]),
            segment=same("segment", ref["segment"]),
            index=same("index", ref["index"]),
            positions=bool(np.array_equal(np.asarray(got["positions"]), ref["positions"])),
            prompt_length=got["prompt_length"] == int(ref["prompt_length"]),
            image_positions_max_abs=float(np.abs(np.asarray(got["image_positions"]) - ref["image_positions"]).max()),
            image_sizes_max_abs=float(np.abs(np.asarray(got["image_sizes"]) - ref["image_sizes"]).max()),
            projection_max_abs=float(np.abs(np.asarray(got["projection"]).reshape(ref["projection"].shape) - ref["projection"]).max()),
            fovea_origin=bool(np.array_equal(np.asarray(got["fovea_origin"]), feeds["fovea_origin"])),
            index_tables=table_same,
            float_tables_max_abs=table_err,
            resize_max_abs=float(max(np.abs(rw - feeds["resize_w"]).max(), np.abs(rh - feeds["resize_h"]).max())),
            cpu_frame_patch_levels=float(diff_f.max() * 127.5),
            cpu_frame_patch_mismatch=float((diff_f > 1e-3).mean()),
            cpu_fovea_patch_levels=float(diff_v.max() * 127.5),
            cpu_fovea_patch_mismatch=float((diff_v > 1e-3).mean()),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--fixtures")
    ap.add_argument("--summary")
    ap.add_argument("--js")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.fixtures:
        summary = {r["case"]: r["task"] for r in json.load(open(a.summary))}
        meta = fixtures(a.refs, a.fixtures)
        for m in meta:
            task = summary[m["case"]]
            m["task"] = task.split("Task: ", 1)[1]
        json.dump(meta, open(os.path.join(a.fixtures, "cases.json"), "w"))
        return
    rows = compare(a.refs, a.js)
    exact = all(r[k] for r in rows for k in ("token_ids", "segment", "index", "positions", "prompt_length", "fovea_origin", "index_tables"))
    close = all(r["image_positions_max_abs"] < 1e-6 and r["image_sizes_max_abs"] < 1e-6 and r["projection_max_abs"] < 1e-5
                and r["float_tables_max_abs"] < 1e-4 and r["resize_max_abs"] < 1e-6 for r in rows)
    pixels = all(r["cpu_frame_patch_levels"] <= 1.01 and r["cpu_fovea_patch_levels"] <= 1.01
                 and r["cpu_frame_patch_mismatch"] < 0.05 and r["cpu_fovea_patch_mismatch"] < 0.05 for r in rows)
    result = dict(layout_exact=exact, values_close=close, cpu_pixels_within_one_level=pixels, rows=rows)
    json.dump(result, open(a.out, "w"), indent=1)
    for r in rows:
        print(json.dumps(r))
    if not (exact and close and pixels):
        raise SystemExit(f"JavaScript host check failed: layout_exact={exact} values_close={close} pixels={pixels}")


if __name__ == "__main__":
    main()
