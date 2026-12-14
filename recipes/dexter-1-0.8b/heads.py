import math

import torch
import torch.nn.functional as F
from torch import nn

HEADS = "model."
POINTER_NEAR = 1.5
NEG = -1e30
POS = 1e30


class Linear(nn.Module):
    def __init__(self, sd, name, dtype, bias=True):
        super().__init__()
        self.weight = nn.Parameter(sd[name + ".weight"].to(dtype), requires_grad=False)
        key = name + ".bias"
        self.bias = nn.Parameter(sd[key].to(dtype), requires_grad=False) if bias and key in sd else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class PointerHead(nn.Module):
    def __init__(self, sd):
        super().__init__()
        p = HEADS + "pointer_head."
        self.query = Linear(sd, p + "query", torch.float32)
        self.key = Linear(sd, p + "key", torch.float32)
        self.prompt_query = Linear(sd, p + "prompt_query", torch.float32)

    def forward(self, vector, hidden, image_mask, prompt_mask, crop_mask, positions, sizes):
        def ln(x):
            return F.layer_norm(x, x.shape[-1:], eps=1e-5)

        query = self.query(ln(vector))
        images = ln(hidden.masked_fill(~image_mask[..., None], 0))
        pos = positions.masked_fill(~image_mask[..., None], 0)
        key = self.key(torch.cat([images, pos], -1))
        prompt = self.prompt_query(ln(hidden))
        queries = torch.cat([query[:, None], prompt], 1)
        valid = torch.cat([torch.ones_like(prompt_mask[:, :1]), prompt_mask], 1)
        scores = (queries @ key.transpose(-1, -2)) / math.sqrt(key.shape[-1])
        scores = scores.masked_fill(~valid[..., None], NEG)
        top = scores.amax(1, keepdim=True)
        scores = (top + torch.log(torch.exp(scores - top).sum(1, keepdim=True)))[:, 0]
        heatmap = scores.masked_fill(~image_mask, NEG)
        return global_first(heatmap, pos, sizes, image_mask, crop_mask), heatmap


def pick(x, index):
    return torch.gather(x, 1, index[:, None, None].expand(-1, 1, x.shape[-1]))[:, 0]


def neighbourhood(positions, size, centre):
    return ((positions - centre[:, None]).abs() <= POINTER_NEAR * size[:, None]).all(-1)


def global_first(heatmap, positions, sizes, image_mask, crop_mask):
    full = image_mask & ~crop_mask
    best = heatmap.masked_fill(~full, NEG).argmax(-1)
    centre = pick(positions, best)
    size = pick(sizes, best)
    crop = image_mask & crop_mask
    half = sizes / 2
    low = (positions - half).masked_fill(~crop[..., None], POS).amin(1)
    high = (positions + half).masked_fill(~crop[..., None], NEG).amax(1)
    covered = ((centre >= low) & (centre < high)).all(-1)
    nearby = crop & neighbourhood(positions, size, centre)
    use_crop = (covered & nearby.any(-1))[:, None]
    mask = (use_crop & nearby) | (~use_crop & full)
    local = heatmap.masked_fill(~mask, NEG)
    best = local.argmax(-1)
    centre = pick(positions, best)
    size = pick(sizes, best)
    near = neighbourhood(positions, size, centre)
    same = (sizes == size[:, None]).all(-1)
    weights = local.masked_fill(~(near & same & mask), NEG).softmax(-1)
    return (weights[..., None] * positions).sum(1)


class Heads(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.pointer = PointerHead(sd)
        self.status = Linear(sd, HEADS + "task_status_head.projection", torch.float32)
        self.gesture = Linear(sd, HEADS + "step_expert.projection", torch.float32)

    def forward(self, hidden, valid_length, image_positions, image_sizes, crop_mask, prompt_mask):
        offsets = valid_length - torch.arange(4, 0, -1)
        heads = torch.index_select(hidden, 1, offsets)
        status_vec = heads[:, :2].reshape(1, -1)
        action_vec = heads[:, 2:].reshape(1, -1)
        image_mask = (image_sizes > 0).all(-1)
        xy, heatmap = self.pointer(action_vec, hidden, image_mask, prompt_mask, crop_mask, image_positions, image_sizes)
        return xy, self.status(status_vec), self.gesture(action_vec), heatmap
