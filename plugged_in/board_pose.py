"""Task board pose from the magenta logo seen by the wrist cameras.

The board base is near-symmetric under a 180 deg turn and cropped at the start pose, so its
outline alone can flip the rail order. The logo is asymmetric: fitting its shape gives the
board's x, y and yaw on the board-top plane with no flip ambiguity.

Pure numpy and OpenCV (no ROS). The logo template is the logo's own geometry: the MAGENTA4
triangles of aic_assets/models/Task Board Base/base_visual.glb, in the task_board frame (the base mesh sits at the board frame's origin), on the board top.
"""

import math

import cv2
import numpy as np

# Magenta in OpenCV HSV (hue 0-180).
HSV_LO = (135, 120, 60)
HSV_HI = (165, 255, 255)
# With fewer logo points or a larger residual, the logo counts as not visible.
MIN_LOGO_PIXELS = 2500
MAX_RESIDUAL_M = 0.0001
GRID_M = 0.001

# Logo triangles in the task_board frame (m), from base_visual.glb (node 6 transform applied).
LOGO_VERTS = [
    (-0.1175, 0.1175), (-0.1225, 0.1025), (-0.1075, 0.1025), (-0.1075, 0.1175),
    (-0.1225, 0.1975), (-0.1175, 0.1925), (-0.0325, 0.1175), (-0.0975, 0.1175),
    (-0.0975, 0.1025), (-0.0275, 0.1025), (-0.0275, 0.1975), (-0.0325, 0.1925),
]
LOGO_TRIS = [(0, 1, 2), (3, 0, 2), (4, 0, 5), (4, 1, 0), (6, 7, 8), (6, 8, 9), (10, 11, 6), (10, 6, 9),
             (10, 4, 11), (11, 4, 5)]
LOGO_Z = 0.011  # logo surface above the task_board frame


def logo_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(HSV_LO, np.uint8), np.array(HSV_HI, np.uint8))


def backproject(mask, K, cam_h, plane_z, stride=2):
    """Pixels of mask -> points (N, 2) on the plane z = plane_z of base_link."""
    v, u = np.nonzero(mask[::stride, ::stride])
    if len(u) == 0:
        return np.zeros((0, 2))
    u, v = u * stride, v * stride
    K = np.asarray(K, float).reshape(3, 3)
    rays_cam = np.linalg.inv(K) @ np.vstack([u, v, np.ones_like(u)]).astype(float)
    rays = cam_h[:3, :3] @ rays_cam
    origin = cam_h[:3, 3]
    t = (plane_z - origin[2]) / rays[2]
    keep = t > 0
    pts = origin[:, None] + rays[:, keep] * t[keep]
    return pts[:2].T


def observe(images, cameras, plane_z):
    """Logo points on the board-top plane from every camera, in base_link xy."""
    pts = [backproject(logo_mask(images[c]), cameras[c]["K"], cameras[c]["h"], plane_z) for c in images]
    pts = [p for p in pts if len(p)]
    return np.vstack(pts) if pts else np.zeros((0, 2))


def se2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def apply(T, pts):
    return pts @ T[:2, :2].T + T[:2, 2]


class Template:
    """Logo points in the board frame, rasterised for chamfer matching."""

    def __init__(self, pts_board):
        self.pts = np.asarray(pts_board, float)
        lo = self.pts.min(0) - 0.02
        hi = self.pts.max(0) + 0.02
        self.lo = lo
        shape = np.ceil((hi - lo) / GRID_M).astype(int) + 1
        grid = np.ones((shape[1], shape[0]), np.uint8)
        ij = np.round((self.pts - lo) / GRID_M).astype(int)
        grid[ij[:, 1], ij[:, 0]] = 0
        self.dist = cv2.distanceTransform(grid, cv2.DIST_L2, 5) * GRID_M
        self.centroid = self.pts.mean(0)

    def chamfer(self, pts_board):
        """Mean distance from pts_board to the logo, with points off the grid capped at 2 cm."""
        ij = np.round((pts_board - self.lo) / GRID_M).astype(int)
        h, w = self.dist.shape
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        d = np.full(len(pts_board), 0.02)
        d[inside] = np.minimum(self.dist[ij[inside, 1], ij[inside, 0]], 0.02)
        return float(d.mean())

    @staticmethod
    def from_cad():
        """Points filling the logo triangles, every GRID_M."""
        v = np.array(LOGO_VERTS)
        lo, hi = v.min(0), v.max(0)
        xs = np.arange(lo[0], hi[0] + GRID_M / 2, GRID_M / 2)
        ys = np.arange(lo[1], hi[1] + GRID_M / 2, GRID_M / 2)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        inside = np.zeros(len(pts), bool)
        for a, b, c in LOGO_TRIS:
            inside |= _in_triangle(pts, v[a], v[b], v[c])
        return Template(pts[inside])

    @staticmethod
    def build(samples):
        """samples: list of (logo points in base_link xy, known board SE(2) in base_link)."""
        pts = [apply(np.linalg.inv(T_board), p) for p, T_board in samples if len(p)]
        return Template(np.vstack(pts))


def _in_triangle(p, a, b, c):
    def cross(o, u, w):
        return (u[0] - o[0]) * (w[:, 1] - o[1]) - (u[1] - o[1]) * (w[:, 0] - o[0])
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    neg = (d1 < -1e-12) | (d2 < -1e-12) | (d3 < -1e-12)
    pos = (d1 > 1e-12) | (d2 > 1e-12) | (d3 > 1e-12)
    return ~(neg & pos)


def fit(template, obs, yaw_seeds=24, iters=60):
    """Board SE(2) in base_link that maps the template onto the observed logo points.

    Returns (T, residual_m, n_points), or None when too few logo points are visible or the best fit
    leaves points off the logo (MAX_RESIDUAL_M). The search turns the template about its own
    centroid (the board origin is far from the logo, so turning about it couples yaw with
    translation). Each yaw seed is refined by coordinate descent on the
    chamfer distance; the best residual wins, so a 180 deg turn of the asymmetric logo scores worse
    rather than tying.
    """
    if len(obs) < MIN_LOGO_PIXELS:
        return None
    rng = np.random.default_rng(0)
    if len(obs) > 3000:
        obs = obs[rng.choice(len(obs), 3000, replace=False)]
    to_centroid = se2(-template.centroid[0], -template.centroid[1], 0.0)

    def board(params):
        return se2(*params) @ to_centroid

    def cost_of(params):
        return template.chamfer(apply(np.linalg.inv(board(params)), obs))

    best = None
    c_obs = obs.mean(0)
    for k in range(yaw_seeds):
        params = np.array([c_obs[0], c_obs[1], 2 * math.pi * k / yaw_seeds])
        steps = np.array([0.004, 0.004, math.radians(4)])
        cost = cost_of(params)
        for _ in range(iters):
            improved = False
            for i in range(3):
                for sgn in (1, -1):
                    trial = params.copy()
                    trial[i] += sgn * steps[i]
                    c = cost_of(trial)
                    if c < cost:
                        params, cost, improved = trial, c, True
            if not improved:
                steps /= 2
                if steps[0] < 5e-5:
                    break
        if best is None or cost < best[1]:
            best = (params, cost)
    params, cost = best
    if cost > MAX_RESIDUAL_M:
        return None
    return board(params), cost, len(obs)
