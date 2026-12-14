import numpy as np
import torch

TEXT_SLOTS = 256
STATE_ROWS = 60
HEAD_TOKENS = 4
POSITION_SIDE = 48
MERGE = 2
VISION_HEAD_DIM = 64
FOVEA_CROP = 224
FOVEA_RENDER = 672
SEGMENT_START = {0: 0, 1: TEXT_SLOTS, 2: TEXT_SLOTS + STATE_ROWS}


def aa_matrix(src, dst):
    scale = src / dst
    fs = max(scale, 1.0)
    m = np.zeros((dst, src), np.float64)
    for i in range(dst):
        center = (i + 0.5) * scale
        lo = max(int(center - fs + 0.5), 0)
        hi = min(int(center + fs + 0.5), src)
        w = np.array([max(0.0, 1 - abs((j - center + 0.5) / fs)) for j in range(lo, hi)])
        if w.sum():
            m[i, lo:hi] = w / w.sum()
    return m.astype(np.float32)


def merge_order(values, gh, gw):
    grid = values.reshape(*values.shape[:-1], gh // MERGE, MERGE, gw // MERGE, MERGE)
    axes = tuple(range(values.ndim - 1))
    return grid.transpose(*axes, -4, -2, -3, -1).reshape(*values.shape[:-1], -1)


def vision_tables(gh, gw):
    rows = torch.linspace(0, POSITION_SIDE - 1, gh)
    cols = torch.linspace(0, POSITION_SIDE - 1, gw)
    rf, cf = rows.int(), cols.int()
    rc = (rf + 1).clip(max=POSITION_SIDE - 1)
    cc = (cf + 1).clip(max=POSITION_SIDE - 1)
    dh, dw = rows - rf, cols - cf
    base, base_c = rf * POSITION_SIDE, rc * POSITION_SIDE
    index = torch.stack([
        (base[:, None] + cf[None]).flatten(),
        (base[:, None] + cc[None]).flatten(),
        (base_c[:, None] + cf[None]).flatten(),
        (base_c[:, None] + cc[None]).flatten(),
    ]).numpy().astype(np.int64)
    weight = torch.stack([
        ((1 - dh)[:, None] * (1 - dw)[None]).flatten(),
        ((1 - dh)[:, None] * dw[None]).flatten(),
        (dh[:, None] * (1 - dw)[None]).flatten(),
        (dh[:, None] * dw[None]).flatten(),
    ]).numpy().astype(np.float32)
    dim = VISION_HEAD_DIM // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    table = torch.outer(torch.arange(max(gh, gw), dtype=torch.float), inv)
    r = np.repeat(np.arange(gh)[:, None], gw, 1)
    c = np.repeat(np.arange(gw)[None], gh, 0)
    coords = merge_order(np.stack([r, c]).reshape(2, -1), gh, gw).T
    emb = table[torch.from_numpy(coords)].reshape(len(coords), -1)
    emb = torch.cat([emb, emb], -1)
    return dict(
        pos_index=merge_order(index, gh, gw),
        pos_weight=merge_order(weight, gh, gw),
        cos=emb.cos().numpy().astype(np.float32),
        sin=emb.sin().numpy().astype(np.float32),
    )


def fovea_origin(width, height, cursor):
    scale = np.array([width, height], np.float32)
    center = np.round(np.asarray(cursor, np.float32) * scale).astype(np.int64)
    slack = np.array([width - FOVEA_CROP, height - FOVEA_CROP])
    lo, hi = np.minimum(slack, 0), np.maximum(slack, 0)
    return np.clip(center - FOVEA_CROP // 2, lo, hi).astype(np.int64)


def vision_feeds(frames, cursor, resized_hw):
    height, width = frames[0].shape[:2]
    rh, rw = resized_hw
    rgba = np.full((2, height, width, 4), 255, np.uint8)
    rgba[..., :3] = np.stack(frames)
    feeds = dict(
        frames=rgba,
        resize_w=np.ascontiguousarray(aa_matrix(width, rw).T),
        resize_h=aa_matrix(height, rh),
        fovea_origin=fovea_origin(width, height, cursor),
        fovea_resize_w=np.ascontiguousarray(aa_matrix(FOVEA_CROP, FOVEA_RENDER).T),
        fovea_resize_h=aa_matrix(FOVEA_CROP, FOVEA_RENDER),
    )
    for name, (gh, gw) in (("frame", (rh // 16, rw // 16)), ("fovea", (FOVEA_RENDER // 16, FOVEA_RENDER // 16))):
        for key, value in vision_tables(gh, gw).items():
            feeds[f"{name}_{key}"] = value
    return feeds


def step_feeds(case, embed, fovea_tokens, frame_tokens):
    seg, idx = case["segment"], case["index"]
    fovea, frame = fovea_tokens.shape[1], frame_tokens.shape[1]
    starts = dict(SEGMENT_START)
    starts[4] = TEXT_SLOTS + STATE_ROWS + fovea
    starts[5] = starts[4] + HEAD_TOKENS
    length = len(seg)
    if len(case["token_ids"]) > TEXT_SLOTS:
        raise ValueError(f"{len(case['token_ids'])} text ids do not fit {TEXT_SLOTS} slots")
    gather = (np.array([starts[int(s)] for s in seg]) + idx)[None].astype(np.int64)
    text = np.zeros((1, TEXT_SLOTS, embed.shape[1]), np.float32)
    text[0, : len(case["token_ids"])] = embed[case["token_ids"]]
    prompt = np.zeros((1, length), bool)
    prompt[0, : int(case["prompt_length"])] = True
    return dict(
        text_embeds=text,
        projection=case["projection"][None].astype(np.float32),
        fovea_tokens=fovea_tokens.astype(np.float32),
        frame_tokens=frame_tokens.astype(np.float32),
        gather_index=gather,
        position_ids=case["positions"][:, None, :].astype(np.int64),
        image_positions=case["image_positions"][None].astype(np.float32),
        image_sizes=case["image_sizes"][None].astype(np.float32),
        crop_mask=(seg == 2)[None],
        prompt_mask=prompt,
        valid_length=np.array(length, np.int64),
    )


def decide(gesture_logits, state):
    logits = np.asarray(gesture_logits, np.float64).copy()
    if state[-1, 2] > 0:
        logits[[4, 5, 6]] = -np.inf
    return int(np.argmax(logits))
