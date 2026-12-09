"""The target port's entrance pose from the wrist cameras, given the board pose.

Each camera's gradient-magnitude image (features) is rectified onto a hypothesised entrance plane
and correlated with a template of that port in its own entrance frame. Gradients rather than
intensity: the card's shading changes with the view, its edges much less. Templates are the mean
rectified appearance over simulated views with known port poses (build_templates), one per port
kind and index, wide enough to include the bracket ends so that port 0 and port 1 differ.

Hypotheses come from the board pose: the target rail fixes a line, the module slides along it
(translation) and turns about its origin (yaw, NIC cards), and a small offset across the rail
absorbs board-pose error. Pure numpy and OpenCV (no ROS).
"""

import math

import cv2
import numpy as np

STEP_M = 0.0005
HALF_X_M = 0.035
HALF_Y_M = 0.02

# Board-frame geometry of each rail's module and port entrance (mm), measured in simulation:
# module origin = ORIGIN(rail) + (1000 * translation, 0, 0); module orientation = Rz(YAW0 + configured
# yaw) Rx(ROLL0), as in task_board.urdf.xacro (SC ports are mounted rolled by 90 deg).
# t_range is each module's full travel in its slot (task_board.urdf.xacro). A NIC card's two ports
# look alike, so a pose shifted by the port spacing can match almost as well as the true one: a
# pose outside t_documented, the range the challenge documents for scenes, is kept only when it
# outscores the best pose inside it by out_margin. A NIC pose's score averages over all three
# cameras (a camera that does not see the entrance plane counts as 0), so a match seen by one
# camera does not outrank one seen by several.
NIC = {"origin": lambda r: (-81.42, -174.5 + 40.0 * r, 12.0), "yaw0": 0.0, "roll0": 0.0,
       "entrance": {0: (10.95, -12.29, 167.27), 1: (-12.25, -12.29, 167.27)},
       "t_range": (-0.048, 0.036), "t_documented": (-0.0215, 0.0234), "out_margin": 0.10,
       "all_cameras": True, "yaw_range_deg": 10.0, "cross_range": 0.003}
SC = {"origin": lambda r: (-75.0, 29.5 + 41.0 * r, 16.5), "yaw0": math.pi / 2, "roll0": math.pi / 2,
      "entrance": {0: (0.0, 13.64, 0.0)},
      "t_range": (-0.06, 0.055), "yaw_range_deg": 1.0,
      # Across the SC rail is along the SC insertion axis, the entrance plane's normal, which a
      # planar template barely observes; the board pose's own error there is about 1 mm.
      "cross_range": 0.001}
KIND = {"nic": NIC, "sc": SC}


def se3(x, y, z, yaw):
    h = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    h[:2, :2] = [[c, -s], [s, c]]
    h[:3, 3] = (x, y, z)
    return h


def grid():
    xs = np.arange(-HALF_X_M, HALF_X_M + 1e-9, STEP_M)
    ys = np.arange(-HALF_Y_M, HALF_Y_M + 1e-9, STEP_M)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size), np.ones(X.size)]), X.shape


GRID, SHAPE = grid()


def features(gray):
    """Smoothed gradient magnitude of a grayscale image (float32)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (5, 5), 0)


def rectify(gray, K, cam_h, entrance_h, stride=1):
    """Samples of gray on the entrance plane grid (every stride-th point in each direction); NaN
    where the plane is off-image or behind."""
    grid, shape = strided(stride)
    p = np.linalg.inv(cam_h) @ entrance_h @ grid
    z = p[2]
    uv = (np.asarray(K, float).reshape(3, 3) @ p[:3]) / np.where(z > 0, z, np.nan)
    u, v = uv[0].astype(np.float32), uv[1].astype(np.float32)
    h, w = gray.shape
    ok = (z > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    out = np.full(grid.shape[1], np.nan, np.float32)
    if ok.any():
        out[ok] = cv2.remap(gray, u[ok][None], v[ok][None], cv2.INTER_LINEAR)[0]
    return out.reshape(shape)


_STRIDED = {}


def strided(stride):
    """GRID and SHAPE keeping every stride-th point in each direction."""
    if stride not in _STRIDED:
        idx = np.arange(GRID.shape[1]).reshape(SHAPE)[::stride, ::stride]
        _STRIDED[stride] = (GRID[:, idx.ravel()], idx.shape)
    return _STRIDED[stride]


# Rotation of the entrance frame within the module frame, measured in simulation. Its z is the insertion axis.
ENTRANCE_ROT = {
    "nic": np.array([[1.0, 0.0, 0.0], [0.0, -0.99992, -0.0126], [0.0, 0.0126, -0.99992]]),
    "sc": np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
}


def entrance_pose(board_h, kind, rail, port_index, t, yaw, cross=0.0):
    """Entrance frame in base_link for the module at translation t and yaw, shifted `cross` metres
    across its rail (absorbing board-pose error)."""
    g = KIND[kind]
    ox, oy, oz = g["origin"](rail)
    module = se3(ox / 1000 + t, oy / 1000 + cross, oz / 1000, g["yaw0"] + yaw)
    c, s = math.cos(g["roll0"]), math.sin(g["roll0"])
    roll = np.eye(4)
    roll[1:3, 1:3] = [[c, -s], [s, c]]
    module = module @ roll
    entrance = np.eye(4)
    entrance[:3, :3] = ENTRANCE_ROT[kind]
    entrance[:3, 3] = np.array(g["entrance"][port_index]) / 1000
    return board_h @ module @ entrance


def ncc(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 0.3 * a.size:
        return None
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else None


def score(images, cameras, entrance_h, template, stride=1, all_cameras=False):
    """Mean NCC over the cameras that see the plane, or over all cameras with 0 for those that do
    not (all_cameras); template already strided like the grid."""
    vals = []
    for c, gray in images.items():
        r = rectify(gray, cameras[c]["K"], cameras[c]["h"], entrance_h, stride)
        s = ncc(r, template)
        if s is not None:
            vals.append(s)
    if not vals:
        return (-1.0, 0)
    return (float(np.sum(vals)) / len(images) if all_cameras else float(np.mean(vals)), len(vals))


def build_templates(samples):
    """samples: (images {cam: gray}, cameras {cam: {K, h}}, kind, port_index, true entrance_h).

    Returns {"<kind>_<index>": mean rectified appearance} over the samples that see the port."""
    sums, counts = {}, {}
    for images, cameras, kind, index, entrance_h in samples:
        key = f"{kind}_{index}"
        for c, gray in images.items():
            r = rectify(gray, cameras[c]["K"], cameras[c]["h"], entrance_h)
            ok = ~np.isnan(r)
            if ok.mean() < 0.3:
                continue
            sums.setdefault(key, np.zeros(SHAPE))[ok] += r[ok]
            counts.setdefault(key, np.zeros(SHAPE))[ok] += 1
    return {k: np.where(counts[k] > 0, sums[k] / np.maximum(counts[k], 1), np.nan).astype(np.float32) for k in sums}


def search(images, cameras, board_h, kind, rail, port_index, template,
           coarse=(0.002, math.radians(2.0), 0.0005), stride=1, top_k=1):
    """Best entrance pose near the board-pose prior: coarse grid, then pattern search, both within
    the module's translation and yaw ranges and the cross-rail range.

    The coarse grid scores every stride-th template point in each direction; the top_k coarse
    poses are each refined by the pattern search at full resolution and the best kept.

    Returns (entrance_h, score, n_cameras, (t, yaw, cross)); the score is the mean over the cameras
    that see the entrance plane."""
    g = KIND[kind]
    t_lo, t_hi = g["t_range"]
    y_rng = math.radians(g["yaw_range_deg"])
    cross_range = g["cross_range"]
    coarse_template = template[::stride, ::stride]
    all_cams = g.get("all_cameras", False)
    ranked = []
    for t in np.arange(t_lo, t_hi + 1e-9, coarse[0]):
        for yaw in np.arange(-y_rng, y_rng + 1e-9, coarse[1]) if y_rng > coarse[1] else [0.0]:
            for cross in np.arange(-cross_range, cross_range + 1e-9, coarse[2]):
                s, _ = score(images, cameras, entrance_pose(board_h, kind, rail, port_index, t, yaw, cross),
                             coarse_template, stride, all_cams)
                ranked.append((s, np.array([t, yaw, cross])))
    ranked.sort(key=lambda r: -r[0])

    def best_of(starts):
        best = None
        for start in starts:
            s, n = score(images, cameras, entrance_pose(board_h, kind, rail, port_index, *start), template,
                         all_cameras=all_cams)
            refined = refine(images, cameras, board_h, kind, rail, port_index, template, coarse, (s, n, start))
            if best is None or refined[0] > best[0]:
                best = refined
        return best

    best = best_of([start for _, start in ranked[:top_k]])
    doc = g.get("t_documented")
    if doc is not None and not doc[0] <= best[2][0] <= doc[1]:
        inside = best_of([start for _, start in ranked if doc[0] <= start[0] <= doc[1]][:top_k])
        if inside is not None and best[0] < inside[0] + g["out_margin"]:
            best = inside
    s, n, params = best
    entrance = entrance_pose(board_h, kind, rail, port_index, *params)
    if all_cams:
        s, n = score(images, cameras, entrance, template)
    return entrance, s, n, tuple(params)


def refine(images, cameras, board_h, kind, rail, port_index, template, coarse, start):
    """Pattern search from start = (score, n_cameras, params) within the module's ranges."""
    g = KIND[kind]
    t_lo, t_hi = g["t_range"]
    y_rng = math.radians(g["yaw_range_deg"])
    cross_range = g["cross_range"]
    s, n, params = start
    lo = np.array([t_lo, -y_rng, -cross_range])
    hi = np.array([t_hi, y_rng, cross_range])
    steps = np.array([coarse[0] / 2, coarse[1] / 2, coarse[2] / 2])
    while steps[0] > 5e-5:
        improved = False
        for i in range(3):
            for sgn in (1, -1):
                trial = params.copy()
                trial[i] = np.clip(trial[i] + sgn * steps[i], lo[i], hi[i])
                if trial[i] == params[i]:
                    continue
                ts, tn = score(images, cameras, entrance_pose(board_h, kind, rail, port_index, *trial), template,
                               all_cameras=g.get("all_cameras", False))
                if ts > s:
                    s, n, params, improved = ts, tn, trial, True
        if not improved:
            steps /= 2
    return s, n, params
