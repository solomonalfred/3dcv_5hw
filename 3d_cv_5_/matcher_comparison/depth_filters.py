"""Filter measured depths and transfer independently observed samples across cameras."""

import numpy as np
import torch
import torch.nn.functional as F

from match import DEVICE


@torch.inference_mode()
def refine(views, maps, links, transfer):
    torch.set_num_threads(3)
    dev = torch.device(DEVICE)

    def tensor(arr):
        return torch.as_tensor(np.asarray(arr).copy(), device=dev, dtype=torch.float32)

    filtered = []
    for v, depth in zip(views, maps):
        z = tensor(np.where(v.valid, depth, 0))
        neighbors = (
            F.pad(z[None, None], (1, 1, 1, 1))
            .unfold(2, 3, 1)
            .unfold(3, 3, 1)[0, 0]
            .flatten(-2)
        )
        agreed = (neighbors > 0) & (
            (neighbors - z[..., None]).abs() < (0.012 + 0.025 * z[..., None])
        )
        count = agreed.sum(-1)
        ordered = neighbors.masked_fill(~agreed, torch.inf).sort(-1).values
        med = ordered.gather(-1, ((count - 1).clamp(min=0) // 2)[..., None])[..., 0]
        smooth = torch.where(count >= 5, 0.5 * z + 0.5 * med, z)
        filtered.append(torch.where((count >= 3) & (z > 0), smooth, 0))
    if not transfer:
        return [v.cpu().numpy() for v in filtered], 0

    centers = [tensor(v.center) for v in views]
    rot = [tensor(v.R) for v in views]
    K = [tensor(v.K) for v in views]
    rgb = [tensor(v.image) for v in views]
    valid = [torch.as_tensor(v.valid.copy(), device=dev) for v in views]
    neighbors = [[] for _ in views]
    for i, j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
    clouds = []
    for i, z in enumerate(filtered):
        y, x = torch.where(z > 0)
        ray = (
            torch.stack([x, y, torch.ones_like(x)], 1).float()
            @ torch.linalg.inv(K[i]).T
        )
        xyz = (ray * z[y, x, None]) @ rot[i] + centers[i]
        clouds.append((xyz, rgb[i][y, x]))
    result = []
    added = 0
    for i, (js, z) in enumerate(zip(neighbors, filtered)):
        if len(js) < 2:
            result.append(z.cpu().numpy())
            continue
        h, w = z.shape
        layers = []
        for j in js:
            xyz, color = clouds[j]
            cam = (xyz - centers[i]) @ rot[i].T
            projected = cam @ K[i].T
            uv = (projected[:, :2] / projected[:, 2:].clamp(min=0.001)).round().long()
            x, y = uv.T
            depth = cam[:, 2]
            inside = (depth > 0.12) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            x, y, depth, color = x[inside], y[inside], depth[inside], color[inside]
            ids = y * w + x
            front = torch.full((h * w,), torch.inf, device=dev)
            front.scatter_reduce_(0, ids, depth, reduce="amin", include_self=True)
            # A background sample cannot contribute through a foreground pixel.
            accept = (depth - front[ids] < 0.007 * depth + 0.005) & (
                (color - rgb[i][y, x]).abs().mean(1) < 25
            )
            layer = torch.full((h * w,), torch.inf, device=dev)
            layer.scatter_reduce_(
                0, ids[accept], depth[accept], reduce="amin", include_self=True
            )
            layers.append(layer.view(h, w))
        stack = torch.stack(layers)
        best_count = torch.zeros_like(z, dtype=torch.int32)
        best = torch.zeros_like(z)
        for anchor in layers:
            votes = torch.isfinite(stack) & (
                (stack - anchor).abs() < 0.012 + 0.022 * anchor
            )
            count = votes.sum(0)
            take = (count > best_count) & torch.isfinite(anchor)
            mean = stack.masked_fill(~votes, 0).sum(0) / count.clamp(min=1)
            best = torch.where(take, mean, best)
            best_count = torch.where(take, count.to(torch.int32), best_count)
        use = (z == 0) & valid[i] & (best_count >= 2)
        added += int(use.sum().item())
        result.append(torch.where(use, best, z).cpu().numpy())
    return result, added
