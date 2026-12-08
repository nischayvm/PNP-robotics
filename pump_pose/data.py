from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

FRAME_NAME = re.compile(r"\d{6}")
SPLITS = {"train": (0, 359), "validation": (380, 459), "test": (480, 599)}
STRIDE = 2


def numbered_files(folder, suffix):
    return {
        int(path.stem): path
        for path in folder.glob(f"*{suffix}")
        if FRAME_NAME.fullmatch(path.stem)
    }


def read_image(path, flags):
    # imdecode also works with non-ASCII Windows paths.
    try:
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, flags) if data.size else None
    except OSError as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_image(path, image):
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    data.tofile(path)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def frame_range(value):
    try:
        start, end = (int(part) for part in value.split(":"))
    except ValueError as error:
        raise ValueError("Frame range must be START:END, inclusive.") from error
    if start < 0 or end < start:
        raise ValueError("Frame range must satisfy 0 <= START <= END.")
    return start, end


def validate_pose(pose, source):
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"Expected a finite 4x4 pose in {source}")
    rotation = pose[:3, :3]
    if not (
        np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError(f"Expected a rigid pump-root-to-camera transform in {source}")
    return pose


def decode_depth(sequence, destination):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ValueError("Install FFmpeg and FFprobe, or supply the 16-bit depth PNG folder.")
    source = sequence / "depth.mkv"
    if not source.is_file():
        raise ValueError(f"Metric depth video is missing: {source}")
    if destination.exists():
        raise ValueError(f"Depth output already exists: {destination}")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height", "-of", "json", str(source)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if len(streams) != 1 or streams[0].get("codec_name") != "ffv1" or streams[0].get("pix_fmt") not in (
        "gray16le", "gray16be",
    ):
        raise ValueError("Expected a lossless FFV1 16-bit grayscale metric depth stream.")
    rgb = numbered_files(sequence / "rgb", ".png")
    if not rgb or sorted(rgb) != list(range(len(rgb))):
        raise ValueError("Video depth requires RGB frame IDs contiguous from 000000.")
    from tempfile import TemporaryDirectory

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pump-depth-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "depth"
        staging.mkdir()
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(source),
             "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "gray16be",
             "-start_number", "0", str(staging / "%06d.png")], check=True,
        )
        decoded = numbered_files(staging, ".png")
        if decoded.keys() != rgb.keys():
            raise ValueError(f"Decoded {len(decoded)} depth frames for {len(rgb)} RGB frames.")
        for index in (0, len(rgb) - 1):
            shape = read_image(rgb[index], cv2.IMREAD_COLOR).shape[:2]
            depth = read_image(decoded[index], cv2.IMREAD_UNCHANGED)
            if depth.dtype != np.uint16 or depth.shape != shape:
                raise ValueError(f"Decoded depth at frame {index:06d} does not match RGB.")
        staging.rename(destination)


class Sequence:
    def __init__(self, path, depth_dir=None, *, require_depth=True):
        self.path = Path(path).resolve()
        self.rgb_paths = numbered_files(self.path / "rgb", ".png")
        if not self.rgb_paths:
            raise ValueError(f"No six-digit PNG frames found in {self.path / 'rgb'}")
        self.ids = sorted(self.rgb_paths)
        self.depth_paths = numbered_files(Path(depth_dir) if depth_dir else self.path / "depth", ".png")
        self.color_paths = numbered_files(self.path / "depth_color", ".png")
        self.pose_paths = numbered_files(self.path / "poses", ".txt")
        self.k = np.loadtxt(self.path / "cam_K.txt", dtype=np.float64)
        if (
            self.k.shape != (3, 3) or not np.isfinite(self.k).all()
            or self.k[0, 0] <= 0 or self.k[1, 1] <= 0
            or not np.allclose(self.k[2], [0, 0, 1])
            or not np.isclose(self.k[0, 1], 0) or not np.isclose(self.k[1, 0], 0)
        ):
            raise ValueError("cam_K.txt must contain valid zero-skew camera intrinsics.")
        self.shape = self.rgb(self.ids[0]).shape[:2]
        if require_depth:
            self.require_depth()

    def require_depth(self):
        missing = sorted(set(self.ids) - self.depth_paths.keys())
        if missing:
            raise ValueError(
                f"Missing metric depth for {len(missing)} RGB frames "
                f"(first: {missing[0]:06d}). Decode depth.mkv or select its extracted PNG folder."
            )

    def rgb(self, index):
        image = read_image(self.rgb_paths[index], cv2.IMREAD_COLOR)
        if hasattr(self, "shape") and image.shape[:2] != self.shape:
            raise ValueError(f"Unexpected RGB dimensions at frame {index:06d}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def depth(self, index):
        if index not in self.depth_paths:
            raise ValueError(f"Metric depth is missing at frame {index:06d}")
        depth = read_image(self.depth_paths[index], cv2.IMREAD_UNCHANGED)
        if depth.shape != self.shape or depth.dtype != np.uint16:
            raise ValueError(f"Frame {index:06d} requires aligned uint16 depth.")
        return depth.astype(np.float32) * 0.001

    def pose(self, index):
        if index not in self.pose_paths:
            raise ValueError(f"Ground-truth pose is missing for frame {index:06d}")
        return validate_pose(np.loadtxt(self.pose_paths[index]), self.pose_paths[index])

    def colors(self, index, depth=None):
        if index in self.color_paths:
            image = read_image(self.color_paths[index], cv2.IMREAD_COLOR)
            if image.shape[:2] == self.shape:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if depth is None:
            return None
        ramp = np.clip((1.60 - depth) / (1.60 - 0.55), 0, 1)
        image = cv2.applyColorMap((ramp * 255).astype(np.uint8), cv2.COLORMAP_JET)
        image[depth <= 0] = 0
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def pixel_rays(k, u, v):
    return np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)


def project(k, xyz):
    return xyz[..., :2] / xyz[..., 2:3] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]


def model_input(rgb, depth):
    rgb = rgb[::STRIDE, ::STRIDE].astype(np.float32) / 255
    z = depth[::STRIDE, ::STRIDE]
    return np.ascontiguousarray(np.dstack((rgb, z, z > 0)).transpose(2, 0, 1), dtype=np.float32)


def make_overlay(rgb, mask):
    color = np.array([28, 220, 175], dtype=np.float32)
    image = rgb.copy()
    image[mask] = (image[mask] * 0.60 + color * 0.40).astype(np.uint8)
    return image
