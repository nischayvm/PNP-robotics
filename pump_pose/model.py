import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import STRIDE, model_input, pixel_rays


def block(in_channels, width):
    return nn.Sequential(
        nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
        nn.GroupNorm(4, width),
        nn.SiLU(),
        nn.Conv2d(width, width, 3, padding=1, bias=False),
        nn.GroupNorm(4, width),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, output_channels):
        super().__init__()
        self.high = block(5, 24)
        self.mid = block(24, 48)
        self.low = block(48, 96)
        self.up_mid = block(144, 48)
        self.up_high = block(72, 24)
        self.output = nn.Conv2d(24, output_channels, 1)

    def forward(self, image):
        high = self.high(image)
        mid = self.mid(F.max_pool2d(high, 2))
        low = self.low(F.max_pool2d(mid, 2))
        mid_out = self.up_mid(torch.cat((mid, F.interpolate(low, size=mid.shape[-2:], mode="nearest")), 1))
        high_out = self.up_high(torch.cat((high, F.interpolate(mid_out, size=high.shape[-2:], mode="nearest")), 1))
        return self.output(high_out)


class PumpModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.segment = UNet(1)
        self.coordinates = UNet(3)

    def forward(self, image, mask=None, threshold=0.5):
        logits = self.segment(image)
        selected = logits.sigmoid() >= threshold if mask is None else mask
        xyz = self.coordinates(image.masked_fill(~selected, 0))
        return logits, xyz


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment. Install a CUDA-enabled PyTorch build.")
        (torch.ones(1, device=device) + 1).item()
    return device


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported pump model checkpoint version.")
    model = PumpModel().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["geometry"]


def rigid_fit(source, target):
    source_center = source.mean(0)
    target_center = target.mean(0)
    u, singular, vh = np.linalg.svd((source - source_center).T @ (target - target_center))
    if singular[1] <= max(singular[0] * 1e-5, 1e-12):
        return None
    rotation = vh.T @ u.T
    if np.linalg.det(rotation) < 0:
        vh[-1] *= -1
        rotation = vh.T @ u.T
    return rotation, target_center - rotation @ source_center


def estimate_transform(source, target, tolerance_mm=15, minimum_inliers=30):
    if len(source) < minimum_inliers:
        return {"status": "insufficient_points", "pose": None, "points": len(source)}
    rng = np.random.default_rng(0)
    if len(source) > 4096:
        sample = rng.choice(len(source), 4096, replace=False)
        source, target = source[sample], target[sample]
    tolerance = tolerance_mm / 1000
    best_count = 0
    best_inliers = None
    for _ in range(128):
        sample = rng.choice(len(source), 3, replace=False)
        fit = rigid_fit(source[sample], target[sample])
        if fit is None:
            continue
        rotation, translation = fit
        inliers = np.linalg.norm(source @ rotation.T + translation - target, axis=1) <= tolerance
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
            if count >= len(source) * 0.90:
                break
    minimum = max(minimum_inliers, int(np.ceil(0.20 * len(source))))
    if best_count < minimum:
        return {"status": "weak_fit", "pose": None, "points": len(source), "inliers": best_count}
    fit = rigid_fit(source[best_inliers], target[best_inliers])
    if fit is None:
        return {"status": "degenerate_fit", "pose": None, "points": len(source), "inliers": best_count}
    rotation, translation = fit
    errors = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
    inliers = errors <= tolerance
    count = int(inliers.sum())
    if count < minimum:
        return {"status": "weak_fit", "pose": None, "points": len(source), "inliers": count}
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    return {
        "status": "ok", "pose": pose.tolist(), "points": len(source),
        "inliers": count, "median_error_mm": float(np.median(errors[inliers]) * 1000),
    }


@torch.inference_mode()
def predict_frame(model, geometry, device, rgb, depth, intrinsics, *, threshold=0.5,
                  tolerance_mm=15, region=None, base_mask=None):
    image = torch.from_numpy(model_input(rgb, depth))[None].to(device)
    logits = model.segment(image)
    detected = (logits[0, 0].sigmoid() >= threshold).cpu().numpy()
    selected = detected if base_mask is None else base_mask.copy()
    if region is not None:
        selected = selected & region[::STRIDE, ::STRIDE]
    mask_tensor = torch.from_numpy(selected)[None, None].to(device)
    coords = model.coordinates(image.masked_fill(~mask_tensor, 0))[0].permute(1, 2, 0).cpu().numpy()
    z = depth[::STRIDE, ::STRIDE]
    finite = selected & (z > 0) & np.isfinite(coords).all(axis=-1)
    v, u = np.nonzero(finite)
    camera = pixel_rays(intrinsics, u * STRIDE, v * STRIDE) * z[finite, None]
    points = coords[finite] * geometry["scale_m"] + np.asarray(geometry["center_m"])
    return estimate_transform(points, camera, tolerance_mm), selected
