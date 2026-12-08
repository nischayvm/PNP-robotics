from pathlib import Path

import cv2
import numpy as np

from .data import SPLITS, STRIDE, make_overlay, pixel_rays, write_image, write_json


def prepare(sequence, mesh_path, output, frame_ids, tolerance_mm):
    import open3d as o3d

    output.mkdir(parents=True, exist_ok=False)
    labels = output / "labels"
    overlays = output / "overlays"
    labels.mkdir()
    overlays.mkdir()

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices)
    if not mesh.has_triangles() or not np.isfinite(vertices).all():
        raise ValueError(f"Expected an OBJ with finite triangulated geometry: {mesh_path}")
    lower, upper = vertices.min(0), vertices.max(0)
    center = (lower + upper) / 2
    scale = float(np.max(upper - lower))
    if scale <= 0:
        raise ValueError("The base mesh has zero extent.")

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v, u = np.mgrid[:sequence.shape[0]:STRIDE, :sequence.shape[1]:STRIDE]
    directions = pixel_rays(sequence.k, u, v)
    entries = []
    examples = set(frame_ids[::max(1, len(frame_ids) // 8)][:8]) | {frame_ids[-1]}
    for index in frame_ids:
        pose = sequence.pose(index)
        rotation, translation = pose[:3, :3], pose[:3, 3]
        depth = sequence.depth(index)[::STRIDE, ::STRIDE]
        origin = -rotation.T @ translation
        rays = np.concatenate((np.broadcast_to(origin, directions.shape), directions @ rotation), axis=-1)
        hits = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        mask = (depth > 0) & np.isfinite(hits) & (np.abs(hits - depth) <= tolerance_mm / 1000)
        xyz = np.zeros((*depth.shape, 3), dtype=np.float32)
        xyz[mask] = ((rays[..., 3:][mask] * hits[mask, None] + origin) - center) / scale
        np.savez_compressed(labels / f"{index:06d}.npz", mask=mask, xyz=xyz.astype(np.float16))
        split = next((name for name, (start, end) in SPLITS.items() if start <= index <= end), "gap")
        entries.append({"id": index, "split": split, "base_pixels": int(mask.sum())})
        if index in examples:
            rgb = sequence.rgb(index)[::STRIDE, ::STRIDE]
            overlay = make_overlay(rgb, mask)
            write_image(overlays / f"{index:06d}.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if len(entries) % 25 == 0 or len(entries) == len(frame_ids):
            print(f"Prepared {len(entries)}/{len(frame_ids)} frames", flush=True)
    write_json(output / "manifest.json", {
        "sequence": str(sequence.path),
        "depth_dir": str(next(iter(sequence.depth_paths.values())).resolve().parent),
        "mesh": str(Path(mesh_path).resolve()),
        "center_m": center.tolist(), "scale_m": scale, "stride": STRIDE,
        "shape": list(sequence.shape), "intrinsics": sequence.k.tolist(),
        "depth_tolerance_mm": tolerance_mm, "frames": entries,
    })
    if not any(entry["base_pixels"] for entry in entries):
        raise ValueError("No base pixels aligned with depth. Check the saved overlays and the OBJ units and axes.")
