import argparse
import math
import subprocess
import sys
from pathlib import Path

from .data import Sequence, decode_depth, frame_range, write_json


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number.")
    return parsed


def confidence(value):
    parsed = positive_float(value)
    if parsed > 1:
        raise argparse.ArgumentTypeError("Expected a confidence between 0 and 1.")
    return parsed


def select_ids(sequence, bounds):
    if bounds is None:
        return sequence.ids
    start, end = bounds
    if not set(range(start, end + 1)).issubset(sequence.rgb_paths):
        raise ValueError("The selected range contains unavailable RGB frames.")
    return list(range(start, end + 1))


def prepare_command(args):
    from .prepare import prepare

    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    sequence = Sequence(args.sequence, args.depth_dir, require_depth=False)
    if not sequence.depth_paths and args.depth_dir is None:
        depth_dir = args.out.parent / f"{args.out.name}-depth"
        decode_depth(sequence.path, depth_dir)
        sequence = Sequence(sequence.path, depth_dir)
    else:
        sequence.require_depth()
    prepare(sequence, args.mesh, args.out, select_ids(sequence, args.frames), args.depth_tolerance_mm)


def predict_command(args):
    from .model import load_model, predict_frame, resolve_device

    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    sequence = Sequence(args.sequence, args.depth_dir)
    device = resolve_device(args.device)
    model, geometry = load_model(args.checkpoint, device)
    rows = []
    for index in select_ids(sequence, args.frames):
        result, _ = predict_frame(model, geometry, device, sequence.rgb(index), sequence.depth(index),
                                  sequence.k, threshold=args.threshold, tolerance_mm=args.fit_mm)
        rows.append({"frame": index, **result})
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "poses.json", {"pose_convention": "pump_root_to_opencv_camera_m", "frames": rows})


def add_sequence(parser):
    parser.add_argument("--sequence", required=True, type=Path, help="Folder containing rgb and cam_K.txt")
    parser.add_argument("--depth-dir", type=Path, help="Override the aligned metric depth PNG folder")
    parser.add_argument("--frames", type=frame_range, metavar="START:END", help="Inclusive frame IDs")


def add_inference(parser):
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threshold", type=confidence, default=0.5)
    parser.add_argument("--fit-mm", type=positive_float, default=15)


def parser():
    root = argparse.ArgumentParser(description="Prepare, train and inspect RGB-D pump-base poses.")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Generate base training labels and overlays")
    add_sequence(prepare)
    prepare.add_argument("--mesh", required=True, type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--depth-tolerance-mm", type=positive_float, default=5)

    decode = commands.add_parser("decode-depth", help="Extract lossless metric PNGs from depth.mkv")
    decode.add_argument("--sequence", required=True, type=Path)
    decode.add_argument("--out", required=True, type=Path)

    train = commands.add_parser("train", help="Train the segmentation and pose correspondence networks")
    train.add_argument("--prepared", required=True, type=Path)
    train.add_argument("--out", required=True, type=Path)
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train.add_argument("--epochs", type=positive_int, default=40)
    train.add_argument("--batch-size", type=positive_int, default=4)
    train.add_argument("--learning-rate", type=positive_float, default=0.001)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", action="store_true", help="Run up to two train and validation batches on prepared captures")

    evaluate = commands.add_parser("evaluate", help="Evaluate pose estimates and the base segmentation")
    evaluate.add_argument("--prepared", required=True, type=Path)
    evaluate.add_argument("--out", required=True, type=Path)
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    add_inference(evaluate)

    predict = commands.add_parser("predict", help="Estimate poses without saved pose labels")
    add_sequence(predict)
    predict.add_argument("--out", required=True, type=Path)
    add_inference(predict)

    viewer = commands.add_parser("viewer", help="Open the Windows desktop workspace")
    viewer.add_argument("--sequence", type=Path)
    viewer.add_argument("--depth-dir", type=Path)
    viewer.add_argument("--checkpoint", type=Path)

    video = commands.add_parser("render-video", help="Export the viewer overlay as a headless H.264 MP4")
    video.add_argument("--frames", required=True, type=Path, help="RGB image folder or video file")
    video.add_argument("--depth-dir", type=Path, help="Aligned 16-bit metric PNGs (auto-detects depth or metric_depth)")
    video.add_argument("--intrinsics", required=True, type=Path, help="3x3 camera intrinsics text file")
    video.add_argument("--mesh", type=Path, help="Object mesh for the tint (required unless --no-mesh)")
    video.add_argument("--mesh-scale", type=positive_float, default=0.001, help="Convert mesh units to meters (default: 0.001)")
    video.add_argument("--anchor", required=True, type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="Pump-root anchor in meters")
    video.add_argument("--start", type=int, help="First frame ID, inclusive")
    video.add_argument("--end", type=int, help="Last frame ID, inclusive")
    video.add_argument("--out", required=True, type=Path, help="Output MP4")
    video.add_argument("--fps", type=positive_float, default=30)
    video.add_argument("--ffmpeg", help="FFmpeg executable (defaults to PATH)")
    video.add_argument("--no-mesh", action="store_true")
    video.add_argument("--no-axes", action="store_true")
    video.add_argument("--no-readout", action="store_true")
    add_inference(video)
    return root


def main():
    cli = parser()
    try:
        args = cli.parse_args()
        if args.command == "viewer":
            from .viewer import launch

            launch(args)
        elif args.command == "prepare":
            prepare_command(args)
        elif args.command == "decode-depth":
            decode_depth(args.sequence.resolve(), args.out.resolve())
        elif args.command == "predict":
            predict_command(args)
        elif args.command == "render-video":
            from .render_video import render_video

            render_video(args)
        else:
            from .training import evaluate, train

            (train if args.command == "train" else evaluate)(args)
    except (ValueError, OSError, ImportError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
