import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

DEXTER = Path(os.environ["DEXTER"])
MODEL_DIR = Path(os.environ["DEXTER_MODEL"])
sys.path.insert(0, str(DEXTER / "server" / "src"))

from dexter_model.episode import format_task_prompt, obs_frame_dt
from dexter_model.inference import (
    PyTorchBackend,
    load_checkpoint_stats,
    load_preprocessor,
    run_inference,
)
from dexter_model.policy import GuiVLAConfig, GuiVLAPolicy, flag_not_while_left_held
from dexter_model.prefix import (
    Segment,
    build_batch_layout,
    flat_patchify_qwen_vision,
    read_layout_spec,
)

PRETRAINED = "pretrained_model"
PROCESSOR = "processor"
CONFIG = "config.json"


def set_dtype(node, dtype):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "dtype":
                node[key] = dtype
            else:
                set_dtype(value, dtype)


def staged_checkpoint(scratch: Path, vlm_dtype: str) -> Path:
    processor = scratch / PROCESSOR
    shutil.copytree(MODEL_DIR / PROCESSOR, processor)
    vlm = json.loads((processor / CONFIG).read_text())
    set_dtype(vlm, vlm_dtype)
    (processor / CONFIG).write_text(json.dumps(vlm))
    pretrained = scratch / PRETRAINED
    pretrained.mkdir()
    config = json.loads((MODEL_DIR / PRETRAINED / CONFIG).read_text())
    config["vlm_model_name"] = str(processor.resolve())
    config["load_vlm_weights"] = False
    (pretrained / CONFIG).write_text(json.dumps(config))
    for name in ("model.safetensors", "policy_preprocessor_step_5_normalizer_processor.safetensors"):
        (pretrained / name).symlink_to((MODEL_DIR / PRETRAINED / name).resolve())
    return pretrained


class Reference:
    def __init__(self, device="cpu", vlm_dtype="float32"):
        self.scratch = tempfile.TemporaryDirectory(prefix="dexter_ref_")
        pretrained = staged_checkpoint(Path(self.scratch.name), vlm_dtype)
        config = GuiVLAConfig.from_pretrained(pretrained)
        policy = GuiVLAPolicy.from_pretrained(pretrained, config=config)
        policy.eval()
        policy.to(device)
        policy.config.device = device
        policy.config.pad_language_to = "max_length"
        stats = load_checkpoint_stats(pretrained)
        preprocessor = load_preprocessor(policy.config, stats)
        self.backend = PyTorchBackend(policy, preprocessor, stats["action"])
        policy.model.pointer_head.use_fp32()
        self.policy = policy
        self.stats = stats
        self.device = torch.device(device)

    def prepare(self, case):
        w, h = case["size"]
        frames = [torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1).contiguous() for f in case["frames"]]
        states = [torch.from_numpy(row.copy()) for row in case["states"]]
        task = format_task_prompt(case["task"], "pc", w, h)
        return self.backend.prepare_batch([frames], [states], [task], obs_times_B=[list(case["times"])]), task

    def move(self, prepared):
        from dexter_model.inference import move_to_device

        return {key: move_to_device(value, self.device) for key, value in prepared.batch.items()}

    def run(self, prepared):
        batch = self.move(prepared)
        actions, timings, raw, pointer, status = run_inference(
            self.policy, batch, self.stats["action"], prepared.layout
        )
        return actions, timings, raw, pointer, status

    @torch.inference_mode()
    def parts(self, prepared):
        policy, model, config = self.policy, self.policy.model, self.policy.config
        batch = self.move(prepared)
        images = policy.prepare_images(batch)
        fovea = policy.prepare_fovea_native(batch)
        state = policy.prepare_state(batch)
        source_wh = batch.get("observation.source_screen_wh")
        projection = config.action_coordinates.encode(state, source_wh)
        prefix = model.embed_prefix(images, projection, prepared.layout, fovea_images=fovea)
        hidden = model.encode_prefix(prefix)
        heads = model.predict_heads(hidden, prefix)
        return dict(
            images=images,
            fovea=fovea,
            state=state,
            projection=projection,
            prefix=prefix,
            hidden=hidden,
            heads=heads,
            source_wh=source_wh,
        )


def gesture_decision(logits, state):
    held = state[:, -1, 2] > 0
    masked = logits.masked_fill(
        held[:, None] & flag_not_while_left_held(torch.arange(logits.shape[-1], device=logits.device)), -torch.inf
    )
    return int(masked.argmax(-1)[0])


def export_inputs(ref, prepared, parts):
    vision = ref.policy.model.vlm_with_expert.vlm.config.vision_config
    layout = prepared.layout
    frame = parts["images"][0]
    fovea = parts["fovea"][0]
    frame_flat, frame_grid = flat_patchify_qwen_vision(
        frame.unsqueeze(0).float(), vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size
    )
    fovea_flat, fovea_grid = flat_patchify_qwen_vision(
        fovea.unsqueeze(0).float(), vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size
    )
    prefix = parts["prefix"]
    seg = layout.segment[0].cpu().numpy()
    idx = layout.index[0].cpu().numpy()
    heads = parts["heads"]
    return dict(
        frame_patches=frame_flat.cpu().numpy().astype(np.float32),
        frame_grid=np.array([int(frame_grid[0, 1]), int(frame_grid[0, 2])], np.int64),
        fovea_patches=fovea_flat.cpu().numpy().astype(np.float32),
        fovea_grid=np.array([int(fovea_grid[0, 1]), int(fovea_grid[0, 2])], np.int64),
        token_ids=layout.token_ids[0].cpu().numpy().astype(np.int64),
        segment=seg.astype(np.int64),
        index=idx.astype(np.int64),
        positions=layout.positions[0].cpu().numpy().T.astype(np.int64),
        image_positions=layout.image_positions[0].cpu().numpy().astype(np.float32),
        image_sizes=layout.image_sizes[0].cpu().numpy().astype(np.float32),
        prompt_length=np.array(int(layout.prompt_lengths[0]), np.int64),
        projection=parts["projection"][0].float().cpu().numpy().astype(np.float32),
        state=parts["state"][0].float().cpu().numpy().astype(np.float32),
        source_wh=parts["source_wh"][0].float().cpu().numpy().astype(np.float32),
        ref_pointer=heads.pointer.xy[0].float().cpu().numpy(),
        ref_heatmap=heads.pointer.heatmap[0].float().cpu().numpy(),
        ref_status=heads.status[0].float().cpu().numpy(),
        ref_gesture=heads.gesture[0].float().cpu().numpy(),
        ref_decision=np.array(gesture_decision(heads.gesture.float(), parts["state"].float()), np.int64),
        segments=np.array([int(Segment.TEXT), int(Segment.STATE), int(Segment.FOVEA), int(Segment.HEAD), int(Segment.FRAME)], np.int64),
    )
