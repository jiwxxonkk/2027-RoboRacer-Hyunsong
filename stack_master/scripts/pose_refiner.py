"""Snap a hand-clicked initial pose onto the map with one laser scan."""
import os
import re
import subprocess
import tempfile

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt


def load_raw_map(pbstream):
    """
    Draw the localization map itself from its .pbstream.

    The .png race map is cleaned by hand (walls redrawn 5-15 cm inside, everything
    off track black), so scans do not fit it well enough to refine a pose.
    Returns (occupied [row, col] from the origin up, resolution, origin_xy).
    """
    from ament_index_python.packages import get_package_prefix
    exe = os.path.join(get_package_prefix('cartographer_ros'), 'lib', 'cartographer_ros', 'cartographer_pbstream_to_ros_map')
    with tempfile.TemporaryDirectory() as folder:
        stem = os.path.join(folder, 'map')
        subprocess.run([exe, '-pbstream_filename', pbstream, '-map_filestem', stem, '-resolution', '0.05'],
                       check=True, timeout=60, capture_output=True)
        with open(stem + '.yaml') as f:
            meta = yaml.safe_load(f)
        with open(stem + '.pgm', 'rb') as f:
            data = f.read()
    magic, width, height, _, pixels = re.match(rb'(P5)\s+(?:#.*\n)*(\d+)\s+(\d+)\s+(\d+)\s(.*)', data, re.S).groups()
    image = np.frombuffer(pixels, np.uint8, int(width) * int(height)).reshape(int(height), int(width))
    return np.flipud(image) < 90, float(meta['resolution']), meta['origin'][:2]


class PoseRefiner:
    """
    Brute-force scan-to-map search around a guess.

    Every scan point is scored by its distance to the nearest mapped wall, capped
    at `cap` so that opponents or moved objects cannot dominate. The search is
    exhaustive on a coarse grid and then refined, so it cannot get stuck in the
    nearest local optimum the way a gradient matcher does.
    """

    def __init__(self, occupied, resolution, origin_xy, cap=0.4):
        """occupied: bool array [row, col] with row 0 at the map origin (OccupancyGrid order)."""
        self.dist = np.minimum(distance_transform_edt(~occupied) * resolution, cap).astype(np.float32)
        self.res, self.ox, self.oy, self.cap = resolution, origin_xy[0], origin_xy[1], cap

    def cost(self, points, x, y, yaw):
        """Mean capped wall distance [m] of points for arrays of x, y at a single yaw."""
        c, s = np.cos(yaw), np.sin(yaw)
        px, py = c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]
        col = np.floor((np.asarray(x)[..., None] + px - self.ox) / self.res).astype(np.int32)
        row = np.floor((np.asarray(y)[..., None] + py - self.oy) / self.res).astype(np.int32)
        h, w = self.dist.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        d = np.where(inside, self.dist[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)], self.cap)
        return d.mean(axis=-1)

    def _grid(self, points, center, win, step, yaw_win, yaw_step):
        n, m = int(round(win / step)), int(round(yaw_win / yaw_step))
        dx, dy = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(-n, n + 1) * step, indexing='ij')
        yaws = center[2] + np.arange(-m, m + 1) * yaw_step
        costs = np.stack([self.cost(points, center[0] + dx, center[1] + dy, a) for a in yaws])
        return costs, center[0] + dx, center[1] + dy, yaws

    def refine(self, points, guess, win=1.2, yaw_win=np.radians(30)):
        """
        points: Nx2 scan points in base_link; guess: (x, y, yaw).
        Returns (pose, cost, cost_at_guess, margin, at_edge). margin is how much
        worse the best clearly different place (> 0.4 m away) fits; a small one means
        the scan fits several places and the result should not be trusted. at_edge:
        the best place touches the border of the search window, so the real one is
        probably outside it.
        """
        coarse = points[::max(1, len(points) // 90)]
        costs, gx, gy, yaws = self._grid(coarse, guess, win, 0.08, yaw_win, np.radians(3))
        k, i, j = np.unravel_index(np.argmin(costs), costs.shape)
        far = np.hypot(gx - gx[i, j], gy - gy[i, j]) > 0.4
        margin = float(costs[:, far].min() - costs[k, i, j]) if far.any() else self.cap
        pose = (gx[i, j], gy[i, j], yaws[k])
        for win_, step, yw, ys in ((0.08, 0.02, np.radians(3), np.radians(1)), (0.02, 0.01, np.radians(1), np.radians(0.25))):
            costs, gx, gy, yaws = self._grid(points, pose, win_, step, yw, ys)
            k, i, j = np.unravel_index(np.argmin(costs), costs.shape)
            pose = (gx[i, j], gy[i, j], yaws[k])
        pose = (float(pose[0]), float(pose[1]), float((pose[2] + np.pi) % (2 * np.pi) - np.pi))
        at_guess = float(self.cost(points, np.array(guess[0]), np.array(guess[1]), guess[2]))
        turned = abs((pose[2] - guess[2] + np.pi) % (2 * np.pi) - np.pi)
        at_edge = max(abs(pose[0] - guess[0]), abs(pose[1] - guess[1])) > win - 0.05 or turned > yaw_win - np.radians(1.5)
        return pose, float(costs.min()), at_guess, margin, bool(at_edge)
