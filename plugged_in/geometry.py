"""Homogeneous transforms and the fixed plug grasps."""

import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion

# Plug tip (cable/<plug>_tip_link) in gripper/tcp: the nominal grasp of each plug type, measured in
# simulation (the SFP offset varies by under 0.4 mm between grasps).
TIP_IN_TCP = {
    "sfp": {"xyz": (0.00001, -0.02070, 0.05411), "quat_xyzw": (0.17786, 0.00503, -0.02738, 0.98366)},
    "sc": {"xyz": (-0.00040, -0.01312, 0.01634), "quat_xyzw": (0.15926, -0.16614, 0.69455, 0.68164)},
}

# Port entrance along the port frame's +z (the insertion direction), from the board model.
ENTRANCE_Z = {"sfp": -0.0458, "sc": -0.01564}


def quat_to_mat(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(r):
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x = np.copysign(x, r[2, 1] - r[1, 2])
    y = np.copysign(y, r[0, 2] - r[2, 0])
    z = np.copysign(z, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def h_from(xyz, quat_xyzw):
    h = np.eye(4)
    h[:3, :3] = quat_to_mat(quat_xyzw)
    h[:3, 3] = xyz
    return h


def h_from_tf(tf):
    t, r = tf.transform.translation, tf.transform.rotation
    return h_from((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))


def trans(x=0.0, y=0.0, z=0.0):
    h = np.eye(4)
    h[:3, 3] = (x, y, z)
    return h


def tip_in_tcp(plug_type):
    g = TIP_IN_TCP[plug_type]
    return h_from(g["xyz"], g["quat_xyzw"])


def pose_msg(h):
    q = mat_to_quat(h[:3, :3])
    return Pose(
        position=Point(x=float(h[0, 3]), y=float(h[1, 3]), z=float(h[2, 3])),
        orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])),
    )


def tcp_for_tip(port_h, tip_offset_in_port, plug_type):
    """TCP pose in base_link that puts the plug tip at tip_offset_in_port (a 4x4 in the port frame)."""
    return port_h @ tip_offset_in_port @ np.linalg.inv(tip_in_tcp(plug_type))
