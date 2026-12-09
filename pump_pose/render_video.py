"""Export the viewer's pump-pose overlays without opening Tk."""

from bisect import bisect_left
from itertools import chain
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .data import STRIDE, pixel_rays, read_image
from .overlay import AXIS_LENGTH_MM, anchor_triad, compose_overlay, pose_readout
from .viewer_geometry import blend_pose_neighbors


def image_paths(folder, extensions):
    paths = sorted(path for path in folder.iterdir()
                   if path.is_file() and path.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No image frames found in {folder}")
    if not all(path.stem.isascii() and path.stem.isdecimal() for path in paths):
        return dict(enumerate(paths))
    numbered = {int(path.stem): path for path in paths}
    if len(numbered) != len(paths):
        raise ValueError(f"Duplicate numeric frame IDs in {folder}")
    return numbered


class RGBFrames:
    def __init__(self, path, start, end):
        if (start is not None and start < 0) or (end is not None and end < 0):
            raise ValueError("Frame IDs must be nonnegative.")
        self.path = path.resolve()
        if self.path.is_dir():
            self.paths = image_paths(self.path, {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
            available = sorted(self.paths)
        elif self.path.is_file():
            self.paths = None
            video = self.open_video()
            try:
                count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                video.release()
            if count <= 0 and end is None:
                raise ValueError("Unable to determine the video length. Supply --end.")
            available = range(count if count > 0 else end + 1)
        else:
            raise ValueError(f"RGB source does not exist: {path}")
        if start is None:
            start = available[0]
        if end is None:
            end = available[-1]
        if start < available[0] or end > available[-1] or start > end:
            raise ValueError(f"Invalid frame range {start}:{end}. Available: {available[0]}:{available[-1]}.")
        self.ids = [index for index in available if start <= index <= end]
        if not self.ids:
            raise ValueError("The selected range has no RGB frames.")

    def open_video(self):
        video = cv2.VideoCapture(str(self.path))
        if not video.isOpened():
            video.release()
            raise ValueError(f"Cannot open RGB video: {self.path}")
        return video

    def __iter__(self):
        if self.paths is not None:
            for index in self.ids:
                bgr = read_image(self.paths[index], cv2.IMREAD_COLOR)
                yield index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return
        video = self.open_video()
        try:
            for index in range(self.ids[-1] + 1):
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"Cannot decode RGB video frame {index:06d}")
                if index >= self.ids[0]:
                    yield index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            video.release()


def depth_paths(rgb_source, override, ids):
    if override is None:
        roots = (rgb_source, rgb_source.parent) if rgb_source.is_dir() else (rgb_source.parent,)
        candidates = [root / name for root in roots for name in ("depth", "metric_depth")]
        override = next((folder for folder in candidates if folder.is_dir()), None)
    if override is None or not override.is_dir():
        raise ValueError("Provide --depth-dir with aligned uint16 PNGs. Use decode-depth first for depth.mkv.")
    paths = image_paths(override, {".png"})
    missing = [index for index in ids if index not in paths]
    if missing:
        raise ValueError(f"Missing metric depth for {len(missing)} selected frames (first: {missing[0]:06d}).")
    return paths


def read_depth(path, shape):
    depth = read_image(path, cv2.IMREAD_UNCHANGED)
    if depth.dtype != np.uint16 or depth.shape != shape:
        raise ValueError(f"Expected aligned single-channel uint16 metric depth: {path}")
    return depth.astype(np.float32) * 0.001


def read_intrinsics(path):
    k = np.loadtxt(path)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose(k[[0, 1], [1, 0]], 0)):
        raise ValueError(f"Expected a finite 3x3 zero-skew camera matrix: {path}")
    return k


class MeshTint:
    def __init__(self, path, scale, k, shape):
        import open3d as o3d

        mesh = o3d.io.read_triangle_mesh(str(path))
        if not mesh.has_triangles() or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise ValueError(f"Expected a finite triangle mesh in {path}")
        mesh.scale(scale, center=(0, 0, 0))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.as_tensor = o3d.core.Tensor
        v, u = np.mgrid[:shape[0]:STRIDE, :shape[1]:STRIDE]
        self.directions = pixel_rays(k, u, v).astype(np.float32)
        self.rows = np.arange(shape[0]) // STRIDE
        self.columns = np.arange(shape[1]) // STRIDE

    def mask(self, pose, depth):
        rotation, translation = pose[:3, :3], pose[:3, 3]
        origin = -rotation.T @ translation
        rays = np.concatenate((np.broadcast_to(origin, self.directions.shape),
                               self.directions @ rotation), axis=-1).astype(np.float32)
        hits = self.scene.cast_rays(self.as_tensor(rays))["t_hit"].numpy()
        measured = depth[::STRIDE, ::STRIDE]
        visible = np.isfinite(hits) & (hits > 0) & ((measured <= 0) | (hits <= measured + 0.015))
        return visible[self.rows][:, self.columns]


def progress(label, current, total):
    width = 24
    count = current * width // total
    end = "\n" if current == total or not sys.stderr.isatty() else "\r"
    if sys.stderr.isatty() or current in (1, total):
        print(f"{label:<9} [{'#' * count}{'-' * (width - count)}] {current}/{total}",
              file=sys.stderr, end=end, flush=True)


def draw_text(image, lines, x, y):
    for offset, line in enumerate(lines):
        point = (x, y + 20 * offset)
        cv2.putText(image, line, point, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 23, 34), 4, cv2.LINE_AA)
        cv2.putText(image, line, point, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 249), 1, cv2.LINE_AA)


def render_frames(source, depths, k, outcomes, args, log):
    measured = {index: np.asarray(row["pose"]) for index, row in outcomes.items()
                if row["status"] == "ok" and row["pose"] is not None}
    valid = sorted(measured)
    mesh = None
    for count, (index, rgb) in enumerate(source, 1):
        depth = read_depth(depths[index], rgb.shape[:2])
        if count == 1 and not args.no_mesh:
            mesh = MeshTint(args.mesh, args.mesh_scale, k, rgb.shape[:2])
        pose = measured.get(index)
        estimate = None
        if pose is None:
            offset = bisect_left(valid, index)
            before = (valid[offset - 1], measured[valid[offset - 1]]) if offset else None
            after = (valid[offset], measured[valid[offset]]) if offset < len(valid) else None
            fill = blend_pose_neighbors(index, before, after)
            if fill is not None:
                pose, estimate = fill
        source_name = estimate or ("measured" if pose is not None else "unavailable")
        triad = None if args.no_axes else anchor_triad(k, pose, np.asarray(args.anchor),
                                                       AXIS_LENGTH_MM / 1000, depth.shape, depth)
        mask = mesh.mask(pose, depth) if mesh is not None and pose is not None else None
        rendered = compose_overlay(rgb, mask=mask, triad=triad, estimated=estimate is not None)
        lines = [f"Estimated ({estimate})"] if estimate is not None else []
        if not args.no_axes:
            if triad is None:
                lines.append("Anchor out of view" if pose is not None else "Anchor pose unavailable")
            elif triad[2]:
                lines.append("Anchor occluded")
        if not args.no_readout:
            lines.append(f"Frame {index:06d}  |  {source_name}")
            lines.extend(pose_readout(pose).replace("—", "-").splitlines())
            if outcomes[index]["status"] != "ok":
                lines.append(outcomes[index]["status"])
        draw_text(rendered, lines, 12, 20)
        log.write(f"frame {index:06d}: {outcomes[index]['status']} | displayed {source_name}\n")
        yield rendered
        progress("Encoding", count, len(source.ids))


def write_mp4(ffmpeg, output, frames, fps, log):
    iterator = iter(frames)
    first = next(iterator)
    height, width = first.shape[:2]
    log.flush()
    with TemporaryDirectory(prefix="pump-video-", dir=output.parent) as directory:
        staging = Path(directory) / "video.mp4"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staging),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log) as process:
            try:
                for frame in chain((first,), iterator):
                    if frame.shape != first.shape or frame.dtype != np.uint8:
                        raise ValueError("Video frames must be RGB uint8 with consistent dimensions.")
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                if process.wait() != 0:
                    raise ValueError("FFmpeg encoding failed. See the export log.")
            except BrokenPipeError as error:
                raise ValueError("FFmpeg closed the input pipe. See the export log.") from error
            except BaseException:
                process.kill()
                raise
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        staging.rename(output)


def render_video(args):
    from .model import load_model, predict_frame, resolve_device

    if args.out.suffix.lower() != ".mp4" or args.out.exists():
        raise ValueError("--out must be a new .mp4 file.")
    if not np.isfinite(args.anchor).all():
        raise ValueError("--anchor requires three finite pump-root coordinates in meters.")
    if not args.no_mesh and (args.mesh is None or not args.mesh.is_file()):
        raise ValueError("Choose a valid --mesh or use --no-mesh.")
    ffmpeg = shutil.which(args.ffmpeg or "ffmpeg")
    if ffmpeg is None:
        raise ValueError("FFmpeg is required. Set --ffmpeg or add it to PATH.")
    source = RGBFrames(args.frames, args.start, args.end)
    depths = depth_paths(source.path, args.depth_dir, source.ids)
    k = read_intrinsics(args.intrinsics)
    device = resolve_device(args.device)
    model, geometry = load_model(args.checkpoint, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".log")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"Rendering {len(source.ids)} frames at {args.fps:g} fps to {args.out}\n")
        try:
            outcomes = {}
            for count, (index, rgb) in enumerate(source, 1):
                depth = read_depth(depths[index], rgb.shape[:2])
                result, _ = predict_frame(model, geometry, device, rgb, depth, k,
                                          threshold=args.threshold, tolerance_mm=args.fit_mm)
                outcomes[index] = result
                progress("Inference", count, len(source.ids))
            write_mp4(ffmpeg, args.out, render_frames(source, depths, k, outcomes, args, log), args.fps, log)
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            log.write(f"Error: {error}\n")
            raise
        log.write(f"Finished: {len(outcomes)} frames\n")
    print(f"Wrote {args.out} and {log_path}")
