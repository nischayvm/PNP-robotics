"""Shared RGB overlays for the desktop viewer and video export."""

import cv2
import numpy as np

from .data import make_overlay
from .viewer_geometry import display_quaternion, minimum_axis_tip, project_triad


AXIS_COLORS = ((255, 77, 88), (83, 227, 120), (69, 146, 255))
AXIS_OUTLINE = (16, 23, 34)
AXIS_LENGTH_MM = 80
AXIS_SHIFT = 4
AXIS_SCALE = 1 << AXIS_SHIFT


def anchor_triad(intrinsics, pose, anchor, length_m, image_shape, depth=None):
    if anchor is None or pose is None:
        return None
    pixels, depths = project_triad(intrinsics, pose, anchor, length_m)
    if not np.isfinite(pixels[0]).all():
        return None
    u, v = (int(round(value)) for value in pixels[0])
    height, width = image_shape
    if not (0 <= u < width and 0 <= v < height):
        return None
    occluded = depth is not None and 0 < depth[v, u] < depths[0] - 0.015
    return pixels, depths, occluded


def draw_triad(image, anchor, image_shape, estimated):
    pixels, depths, occluded = anchor
    height, width = image.shape[:2]
    ih, iw = image_shape
    positions = pixels * [width / iw, height / ih]
    origin = positions[0]
    view = 0, 0, width * AXIS_SCALE, height * AXIS_SCALE
    origin_fixed = tuple(np.rint(origin * AXIS_SCALE).astype(int))
    overlay = image.copy() if occluded or estimated else image
    for axis in np.argsort(-depths[1:]):
        endpoint = positions[axis + 1]
        if not np.isfinite(endpoint).all():
            continue
        endpoint = minimum_axis_tip(origin, endpoint)
        target = tuple(np.rint(np.clip(endpoint * AXIS_SCALE, -10**8, 10**8)).astype(int))
        visible, first, last = cv2.clipLine(view, origin_fixed, target)
        if not visible or first == last:
            continue
        color = AXIS_COLORS[axis]
        if target == last:
            delta = endpoint - origin
            length = np.hypot(*delta)
            for ink, stroke in ((AXIS_OUTLINE, 5), (color, 3)):
                cv2.arrowedLine(overlay, first, last, ink, stroke, cv2.LINE_AA, AXIS_SHIFT, 9 / length)
            label = "XYZ"[axis]
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)
            label_center = endpoint + delta / length * 10
            label_origin = tuple(np.rint(label_center + [-label_size[0] / 2, label_size[1] / 2]).astype(int))
            draw_axis_text(overlay, label, label_origin, color)
        else:
            for ink, stroke in ((AXIS_OUTLINE, 5), (color, 3)):
                cv2.line(overlay, first, last, ink, stroke, cv2.LINE_AA, AXIS_SHIFT)
    cv2.circle(overlay, origin_fixed, 5 * AXIS_SCALE, AXIS_OUTLINE, -1, cv2.LINE_AA, AXIS_SHIFT)
    cv2.circle(overlay, origin_fixed, 4 * AXIS_SCALE, (255, 255, 255), -1, cv2.LINE_AA, AXIS_SHIFT)
    if occluded:
        point = tuple(np.rint(origin + [7, 15]).astype(int))
        draw_axis_text(overlay, "hidden", point, (255, 255, 255))
    if overlay is not image:
        cv2.addWeighted(overlay, 0.55, image, 0.45, 0, dst=image)

def draw_axis_text(image, text, origin, color):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, AXIS_OUTLINE, 4, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 2, cv2.LINE_AA)

def pose_readout(pose):
    quaternion = display_quaternion(pose[:3, :3]) if pose is not None else [None] * 4
    translation = pose[:3, 3] * 1000 if pose is not None else [None] * 3
    values = [f"{value:+.6f}" if value is not None else "—" for value in quaternion]
    lengths = [f"{value:+.3f}" if value is not None else "—" for value in translation]
    return (
        f"qw {values[0]:>9}  qx {values[1]:>9}\n"
        f"qy {values[2]:>9}  qz {values[3]:>9}\n"
        f"tx {lengths[0]:>9}  ty {lengths[1]:>9}\n"
        f"tz {lengths[2]:>9}  (mm)"
    )


def compose_overlay(image, *, size=None, mask=None, triad=None, estimated=False):
    """Render a pane in RGB without depending on the desktop toolkit."""
    shape = image.shape[:2]
    if mask is not None:
        image = make_overlay(image, mask)
    if size is not None:
        shrinking = size[0] < image.shape[1]
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    elif mask is None:
        image = image.copy()
    if estimated:
        image = cv2.convertScaleAbs(image, alpha=0.64)
    if triad is not None:
        draw_triad(image, triad, shape, estimated)
    return image
