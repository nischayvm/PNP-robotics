import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import STRIDE, Sequence, model_input, project, write_json
from .model import PumpModel, load_model, predict_frame, resolve_device


class Prepared(Dataset):
    def __init__(self, path, split=None):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["stride"] != STRIDE:
            raise ValueError("Prepared labels use a different model stride.")
        self.sequence = Sequence(self.manifest["sequence"], self.manifest["depth_dir"])
        if (
            list(self.sequence.shape) != self.manifest["shape"]
            or not np.allclose(self.sequence.k, self.manifest["intrinsics"])
        ):
            raise ValueError("Sequence dimensions or intrinsics changed since label preparation.")
        self.entries = [entry for entry in self.manifest["frames"] if split is None or entry["split"] == split]
        if not self.entries or not any(entry["base_pixels"] for entry in self.entries):
            raise ValueError(f"No labeled base pixels in the {split or 'selected'} frames.")
        self.geometry = {key: self.manifest[key] for key in ("center_m", "scale_m")}

    def __len__(self):
        return len(self.entries)

    def labels(self, index):
        with np.load(self.path / "labels" / f"{index:06d}.npz") as data:
            return data["mask"], data["xyz"].astype(np.float32)

    def __getitem__(self, offset):
        index = self.entries[offset]["id"]
        mask, xyz = self.labels(index)
        image = model_input(self.sequence.rgb(index), self.sequence.depth(index))
        return image, mask[None], xyz.transpose(2, 0, 1)


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    training = Prepared(args.prepared, "train")
    validation = training if args.smoke else Prepared(args.prepared, "validation")
    args.out.mkdir(parents=True, exist_ok=False)
    train_loader = DataLoader(training, args.batch_size, shuffle=True, pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation, args.batch_size, pin_memory=device.type == "cuda")
    model = PumpModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history, best = [], float("inf")
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        losses = {}
        for name, loader in (("train", train_loader), ("validation", val_loader)):
            updating = name == "train"
            model.train(updating)
            totals = []
            with torch.set_grad_enabled(updating):
                for image, mask, xyz in loader:
                    image, mask, xyz = (value.to(device, non_blocking=True) for value in (image, mask, xyz))
                    logits, coords = model(image, mask)
                    probability = logits.sigmoid()
                    overlap = (probability * mask).sum(dim=(1, 2, 3)) * 2
                    union = (probability + mask).sum(dim=(1, 2, 3))
                    dice = 1 - ((overlap + 1) / (union + 1)).mean()
                    coord_loss = F.smooth_l1_loss(coords, xyz, reduction="none", beta=0.05)
                    coord_loss = (coord_loss * mask).sum() / (mask.sum() * 3).clamp_min(1)
                    loss = F.binary_cross_entropy_with_logits(logits, mask.float()) + dice + coord_loss
                    if not torch.isfinite(loss).item():
                        raise ValueError("Training loss is not finite.")
                    if updating:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    totals.append((float(loss.detach()), image.shape[0]))
                    if args.smoke and len(totals) >= 2:
                        break
            losses[name] = sum(loss * size for loss, size in totals) / sum(size for _, size in totals)
        row = {"epoch": epoch, **losses}
        history.append(row)
        print(f"Epoch {epoch}: train={losses['train']:.4f} validation={losses['validation']:.4f}", flush=True)
        if losses["validation"] < best:
            best = losses["validation"]
            pending = args.out / "best.pt.partial"
            torch.save({"version": 1, "weights": model.state_dict(), "geometry": training.geometry,
                        "epoch": epoch, "smoke": args.smoke}, pending)
            pending.replace(args.out / "best.pt")
        write_json(args.out / "history.json", history)


def pose_errors(result, truth, points, k):
    estimate = np.asarray(result)
    relative = estimate[:3, :3] @ truth[:3, :3].T
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    estimated = points @ estimate[:3, :3].T + estimate[:3, 3]
    actual = points @ truth[:3, :3].T + truth[:3, 3]
    valid = (estimated[:, 2] > 0) & (actual[:, 2] > 0)
    reprojection = np.linalg.norm(project(k, estimated[valid]) - project(k, actual[valid]), axis=1)
    return {
        "translation_mm": float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]) * 1000),
        "rotation_deg": float(np.degrees(np.arccos(cosine))),
        "reprojection_px": float(np.mean(reprojection)) if len(reprojection) else None,
    }


def summarize(rows, field):
    scores = [row[field] for row in rows if row[field] is not None]
    keys = ("translation_mm", "rotation_deg", "reprojection_px")
    result = {"valid_frames": len(scores), "coverage": len(scores) / len(rows)}
    for key in keys:
        values = [score[key] for score in scores if score[key] is not None]
        result[key] = {"median": float(np.median(values)), "p90": float(np.percentile(values, 90))} if values else None
    return result


def evaluate(args):
    data = Prepared(args.prepared, args.split)
    device = resolve_device(args.device)
    model, geometry = load_model(args.checkpoint, device)
    if geometry != data.geometry:
        raise ValueError("Checkpoint and prepared labels use different base coordinates.")
    sequence = data.sequence
    rows, fixed, isolation = [], None, None
    for entry in data.entries:
        index = entry["id"]
        rgb, depth, truth = sequence.rgb(index), sequence.depth(index), sequence.pose(index)
        expected, xyz = data.labels(index)
        result, predicted = predict_frame(model, geometry, device, rgb, depth, sequence.k,
                                          threshold=args.threshold, tolerance_mm=args.fit_mm)
        oracle, _ = predict_frame(model, geometry, device, rgb, depth, sequence.k,
                                  tolerance_mm=args.fit_mm, base_mask=expected)
        if isolation is None and expected.any():
            image = torch.from_numpy(model_input(rgb, depth))[None].to(device)
            mask = torch.from_numpy(expected)[None, None].to(device)
            with torch.inference_mode():
                changed_background = torch.where(mask, image, 1 - image)
                original = model.coordinates(image.masked_fill(~mask, 0))
                changed = model.coordinates(changed_background.masked_fill(~mask, 0))
                delta = float((original - changed).abs().max())
            if not np.isfinite(delta) or delta > 1e-5:
                raise ValueError("Pose coordinates changed after modifying pixels outside the base mask.")
            isolation = {"frame": index, "max_coordinate_delta": delta}
        if fixed is None and result["pose"] is not None:
            fixed = result["pose"]
        points = xyz[expected]
        points = points[::max(1, len(points) // 1024)][:1024] * geometry["scale_m"] + geometry["center_m"]
        union = np.count_nonzero(expected | predicted)
        rows.append({
            "frame": index, "status": result["status"],
            "mask_iou": float(np.count_nonzero(expected & predicted) / union) if union else None,
            "prediction": pose_errors(result["pose"], truth, points, sequence.k) if result["pose"] is not None else None,
            "mesh_mask": pose_errors(oracle["pose"], truth, points, sequence.k) if oracle["pose"] is not None else None,
            "fixed_pose": pose_errors(fixed, truth, points, sequence.k) if fixed is not None else None,
        })
    args.out.mkdir(parents=True, exist_ok=False)
    iou = [row["mask_iou"] for row in rows if row["mask_iou"] is not None]
    write_json(args.out / "report.json", {
        "split": args.split, "frames": len(rows),
        "mean_mask_iou": float(np.mean(iou)) if iou else None,
        "background_isolation_check": isolation,
        **{key: summarize(rows, key) for key in ("prediction", "mesh_mask", "fixed_pose")},
        "per_frame": rows,
    })
