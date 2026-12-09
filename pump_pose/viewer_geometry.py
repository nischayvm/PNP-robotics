"""Projection and interpolation used only by the desktop viewer."""

import cv2
import numpy as np

from .data import project


def project_triad(intrinsics, pose, anchor, length_m):
    """Project the origin and X, Y, Z endpoints, in that order."""
    points = np.vstack((anchor, anchor + length_m * np.eye(3)))
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    depths = camera[:, 2]
    pixels = np.full((4, 2), np.nan)
    visible = depths > 0
    pixels[visible] = project(intrinsics, camera[visible])
    return pixels, depths


def rotation_quaternion(rotation):
    vector = cv2.Rodrigues(rotation)[0].ravel()
    angle = np.linalg.norm(vector)
    # np.sinc also handles the zero-angle limit.
    xyz = vector * (0.5 * np.sinc(angle / (2 * np.pi)))
    return np.r_[np.cos(angle / 2), xyz]


def display_quaternion(rotation):
    """Return a unit quaternion with a nonnegative scalar part."""
    quaternion = rotation_quaternion(rotation)
    quaternion /= np.linalg.norm(quaternion)
    return -quaternion if quaternion[0] < 0 else quaternion


def minimum_axis_tip(origin, tip, minimum=36):
    """Extend a short projected axis without changing its screen direction."""
    delta = tip - origin
    length = np.hypot(*delta)
    if 0 < length < minimum:
        return origin + (delta / length) * minimum
    return tip


def slerp(first, second, fraction):
    """Interpolate quaternions in (w, x, y, z) order on the shorter arc."""
    dot = float(first @ second)
    if dot < 0:
        second, dot = -second, -dot
    if dot > 0.9995:
        result = (1 - fraction) * first + fraction * second
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        result = (np.sin((1 - fraction) * angle) * first + np.sin(fraction * angle) * second) / np.sin(angle)
    return result / np.linalg.norm(result)


def interpolate_pose(first, second, fraction):
    if fraction == 0:
        return first.copy()
    if fraction == 1:
        return second.copy()
    quaternion = slerp(rotation_quaternion(first[:3, :3]), rotation_quaternion(second[:3, :3]), fraction)
    w, vector = quaternion[0], quaternion[1:]
    sine = np.linalg.norm(vector)
    rotation = np.eye(3)
    if sine > 0:
        rotation = cv2.Rodrigues(vector * (2 * np.arctan2(sine, w) / sine))[0]
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = (1 - fraction) * first[:3, 3] + fraction * second[:3, 3]
    return result


def fill_pose(frame_ids, position, get_pose, cancelled):
    """Find the nearest actual pose in each direction, even across unvisited frames."""
    neighbors = []
    for positions in (range(position - 1, -1, -1), range(position + 1, len(frame_ids))):
        neighbor = None
        for offset in positions:
            if cancelled():
                return None
            frame = frame_ids[offset]
            pose = get_pose(frame)
            if pose is not None:
                neighbor = (frame, pose)
                break
        neighbors.append(neighbor)
    return blend_pose_neighbors(frame_ids[position], *neighbors)


def blend_pose_neighbors(frame, before, after):
    if before is not None and after is not None:
        fraction = (frame - before[0]) / (after[0] - before[0])
        return interpolate_pose(before[1], after[1], fraction), "interpolated"
    available = before if before is not None else after
    return (available[1].copy(), "held") if available is not None else None
