"""Where the plug tip sits in the gripper, from the wrist cameras.

The plug is held below the cameras, in view of all three. For each camera the nominal tip
projects to a pixel; a window around it is matched (normalised cross-correlation of gradient
images) against a template of the plug tip. Each camera's pixel shift constrains the tip's 3D
offset through that camera's projection Jacobian, and least squares over the cameras gives the
tip position in the TCP frame. When three cameras disagree, the pair that agrees best is used.
"""

import cv2
import numpy as np

CAMS = ("left", "center", "right")


def features(bgr):
    """Smoothed gradient magnitude of a BGR image (float32)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (3, 3), 0)


def project(K, cam_in_tcp, p_tcp):
    p = np.linalg.inv(cam_in_tcp) @ np.append(p_tcp, 1.0)
    uv = np.asarray(K, float).reshape(3, 3) @ p[:3]
    return uv[:2] / uv[2]


def jacobian(K, cam_in_tcp, p_tcp, eps=1e-4):
    J = np.zeros((2, 3))
    u0 = project(K, cam_in_tcp, p_tcp)
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        J[:, i] = (project(K, cam_in_tcp, p_tcp + d) - u0) / eps
    return J, u0


def window(img, uv, half):
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = img.shape
    if u - half < 0 or v - half < 0 or u + half >= w or v + half >= h:
        return None
    return img[v - half:v + half, u - half:u + half]


def _solve(A, b, max_px):
    def fit(idx):
        AA = np.vstack([A[i] for i in idx])
        bb = np.concatenate([b[i] for i in idx])
        d, *_ = np.linalg.lstsq(AA, bb, rcond=None)
        return d, float(np.sqrt(np.mean((AA @ d - bb) ** 2)))

    d, r = fit(range(len(A)))
    if len(A) == 3 and r > max_px:
        d, r = min((fit(pair) for pair in ((0, 1), (0, 2), (1, 2))), key=lambda x: x[1])
    return d, r


def estimate(images, cameras, tip_nominal, templates, plug, search_px=40, min_score=0.3, max_px=3.0):
    """Tip position in the TCP frame, or None when fewer than two cameras find the plug or the
    cameras that do disagree by more than max_px.

    images: {cam: BGR}; cameras: {cam: {"K", "in_tcp"}}; tip_nominal: 3-vector in the TCP frame;
    templates: {"<plug>_<cam>": gradient template centred on the tip}. Returns (tip, info)."""
    A, b, info = [], [], {}
    for cam in CAMS:
        t = templates.get(f"{plug}_{cam}")
        if t is None or cam not in images:
            continue
        half = t.shape[0] // 2
        J, u0 = jacobian(cameras[cam]["K"], cameras[cam]["in_tcp"], tip_nominal)
        big = window(features(images[cam]), u0, half + search_px)
        if big is None:
            continue
        res = cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        info[cam] = round(float(score), 3)
        if score < min_score:
            continue
        A.append(J)
        b.append(np.array([loc[0] - search_px, loc[1] - search_px], float))
    if len(A) < 2:
        return None, info
    d, r = _solve(A, b, max_px)
    info["residual_px"] = round(r, 2)
    if r > max_px:
        return None, info
    return tip_nominal + d, info
