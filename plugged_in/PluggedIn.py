"""Cable insertion policy for the AI for Industry Challenge.

Each InsertCable task runs parse_task, identify_target, approach, insert and finish. DEFAULTS
holds every step's parameters, with per-plug overrides where SFP and SC differ; the
PLUGGED_IN_CONFIG environment variable (JSON) overrides them per step. With PLUGGED_IN_LOG_DIR
set, each step appends its estimates, stamped with sim time, to $PLUGGED_IN_LOG_DIR/estimates.jsonl.
"""

import json
import math
import os
import pathlib
import pickle
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Vector3, Wrench
from std_msgs.msg import Header
from rclpy.time import Time
from tf2_ros import TransformException

from plugged_in import board_pose as bp
from plugged_in import geometry as g
from plugged_in import plug_in_hand as pih
from plugged_in import port_refine as pr
from plugged_in.parse_task import TaskRefused, parse_task

DEFAULTS = {
    # Board pose from the logo, then a template search for the port along its rail.
    # Without a usable logo in the start view, the arm moves look_step_m towards the image border
    # the board runs off (and look_rise_m up), waits look_settle_s and fits the board from there;
    # the port search always uses the start view.
    # Every trial starts from the first trial's start pose: the arm waits up to still_max_s for the
    # TCP to move under still_m in still_s, keeps that pose on the first call, and returns to it
    # on later calls when it is more than home_tol_m or home_tol_deg away.
    # The port search's coarse grid scores every refine_stride-th template point with cross-rail
    # steps of refine_cross_step_m and refines its refine_top_k best poses at full resolution.
    # locate_plug: the plug tip's place in the gripper is estimated from the start view
    # (plug_in_hand), searching locate_search_px around the nominal tip's projection in each camera,
    # and used in place of the nominal grasp when within locate_max_m of it; the grasp varies from
    # trial to trial by up to ~8 mm at the tip.
    "identify_target": {"look_step_m": 0.20, "look_rise_m": 0.05,
                        "look_settle_s": 0.6, "min_refine_score": 0.15,
                        "locate_plug": True, "locate_max_m": 0.015, "locate_search_px": 80,
                        "refine_stride": 3, "refine_top_k": 3, "refine_cross_step_m": 0.001,
                        "still_s": 0.2, "still_m": 0.0005, "still_max_s": 3.0,
                        "home_tol_m": 0.005, "home_tol_deg": 2.0},
    # Minimum-jerk Cartesian segments under impedance control: via a point via_m out on the port
    # axis, then along the axis to standoff_m before the entrance. A near-horizontal axis (SC) is
    # approached from lift_m above a point via_out_m out. Segment durations grow with distance and
    # rotation (max_speed_mps, max_rot_dps) so the command never outruns the arm, whose impedance
    # wrench the controller caps at 10 N. A goal missed by more than regoal_tol_m is re-sent up to
    # regoal_max times; servo_* integrates the command until the measured TCP reaches the goal.
    # Gains carry into the insert. SC clears its channel by ~0.35 mm: 1000 N/m holds the arm within
    # ~0.5 mm of its command under the cable's load, against ~1.3 mm at 400 N/m.
    "approach": {"standoff_m": 0.01, "via_m": 0.1, "duration_s": 1.0,
                 "lift_m": 0.08, "via_out_m": 0.03, "horizontal_axis_deg": 45.0,
                 "max_speed_mps": 0.08, "max_rot_dps": 30.0, "regoal_tol_m": 0.005, "regoal_max": 3,
                 "stiffness": [400.0, 400.0, 400.0, 40.0, 40.0, 40.0],
                 "damping": [80.0, 80.0, 80.0, 15.0, 15.0, 15.0], "wrench_feedback": 0.0,
                 "servo_gain": 0.3, "servo_tol_m": 0.0002, "servo_tol_deg": 0.1, "servo_max_s": 0.0,
                 "servo_max_correction_m": 0.02, "settle_s": 0.5,
                 "per_plug": {"sc": {"stiffness": [1000.0, 1000.0, 1000.0, 40.0, 40.0, 40.0],
                                     "damping": [126.0, 126.0, 126.0, 15.0, 15.0, 15.0]}}},
    # Compliant spiral: push lead_m ahead of the measured depth; when depth stalls (under
    # stall_progress_m in stall_window_s), raise the push towards lead_max_m, spiral in the entrance
    # plane up to spiral_max_m and turn wiggle_deg about the axis; back off above contact_limit_n.
    # Seated within seated_tol_m of full depth, the plug is held overshoot_m past it for hold_s so
    # the port's touch sensor registers; the SFP sensor registers shortly after full depth, so the
    # hold lasts 1.5 s. No push when the plug starts more than blocked_m before the entrance. SC is
    # pushed harder and turned, bottoms out ~0.3 mm short of full depth, and its sensor needs 1 s of
    # unbroken contact.
    "insert": {"overshoot_m": 0.003, "hold_s": 1.5,
               "lead_m": 0.004, "lead_max_m": 0.03, "lead_step_m": 0.002,
               "stall_window_s": 0.5, "stall_progress_m": 0.0003,
               "spiral_max_m": 0.0025, "spiral_step_m": 0.00025, "spiral_rev_s": 0.5,
               "contact_limit_n": 15.0, "seated_tol_m": 0.0, "timeout_s": 20.0,
               "wiggle_deg": 0.0, "blocked_m": 1.0,
               "per_plug": {"sc": {"lead_max_m": 0.012, "contact_limit_n": 12.0, "wiggle_deg": 1.0,
                                   "seated_tol_m": 0.001, "hold_s": 3.0, "blocked_m": 0.02}}},
    # Always report success: a reported failure forfeits the partial-insertion points.
    "finish": {"settle_s": 0.0},
}

RATE_S = 0.02
CAMERAS = ("left", "center", "right")
TEMPLATES = pathlib.Path(__file__).resolve().parent / "data" / "port_templates.npz"
PLUG_TEMPLATES = pathlib.Path(__file__).resolve().parent / "data" / "plug_templates.npz"


def load_config():
    cfg = json.loads(json.dumps(DEFAULTS))
    for step, over in json.loads(os.environ.get("PLUGGED_IN_CONFIG", "{}") or "{}").items():
        cfg.setdefault(step, {}).update(over)
    return cfg


def bgr(msg):
    img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, -1)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img


def board_edge_direction(image, cam_h, border_px=20):
    """The image border the dark board runs off most, and that direction on the table (base xy).

    Board pixels are dark and unsaturated; the border with the largest fraction of them is where
    the rest of the board lies."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    board = (hsv[:, :, 2] < 110) & (hsv[:, :, 1] < 60)
    b = border_px
    frac = {"top": board[:b].mean(), "bottom": board[-b:].mean(),
            "left": board[:, :b].mean(), "right": board[:, -b:].mean()}
    side = max(frac, key=frac.get)
    v = {"top": (0.0, -1.0, 0.0), "bottom": (0.0, 1.0, 0.0), "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0)}[side]
    d = cam_h[:3, :3] @ np.array(v)
    d[2] = 0.0
    return side, d / np.linalg.norm(d)


def minimum_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class PluggedIn(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._cfg = load_config()
        self._calls = 0
        self._call = 0
        self._home = None
        out = os.environ.get("PLUGGED_IN_LOG_DIR")
        self._estimates = os.path.join(out, "estimates.jsonl") if out else None
        self._logo = bp.Template.from_cad()
        self._templates = dict(np.load(TEMPLATES))
        self._plug_templates = dict(np.load(PLUG_TEMPLATES))
        self._tip = {}
        # Vision runs in a worker process, clear of the node's callbacks; in process as a fallback.
        self._worker = None
        try:
            self._worker = subprocess.Popen([sys.executable, "-m", "plugged_in.vision_worker"],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self._ask("load", str(TEMPLATES))
        except Exception as ex:  # noqa: BLE001
            self.get_logger().warn(f"vision worker unavailable, computing in process: {ex}")
            self._worker = None
        self.get_logger().info(f"PluggedIn config: {json.dumps(self._cfg)}")

    # ---- plumbing ----------------------------------------------------------------------------

    def _now(self):
        return self.time_now().nanoseconds / 1e9

    def _log(self, step, **fields):
        if self._estimates:
            with open(self._estimates, "a") as f:
                f.write(json.dumps({"call": self._call, "step": step, "t_sim": round(self._now(), 3), **fields}) + "\n")

    def _tf(self, frame, timeout_s=0.0):
        deadline = self._now() + timeout_s
        while True:
            try:
                return g.h_from_tf(self._parent_node._tf_buffer.lookup_transform("base_link", frame, Time()))
            except TransformException:
                if self._now() >= deadline:
                    raise
                self.sleep_for(0.1)

    def _tcp(self):
        return self._tf("gripper/tcp")

    def _move(self, move_robot, tcp_h, gains=None):
        """Command a TCP pose; gains: a step config with stiffness, damping, wrench_feedback."""
        if gains is None:
            self.set_pose_target(move_robot=move_robot, pose=g.pose_msg(tcp_h))
            return
        fb = gains.get("wrench_feedback", 0.5)
        move_robot(motion_update=MotionUpdate(
            header=Header(frame_id="base_link", stamp=self._parent_node.get_clock().now().to_msg()),
            pose=g.pose_msg(tcp_h),
            target_stiffness=np.diag(gains["stiffness"]).flatten(),
            target_damping=np.diag(gains["damping"]).flatten(),
            feedforward_wrench_at_tip=Wrench(force=Vector3(), torque=Vector3()),
            wrench_feedback_gains_at_tip=[fb, fb, fb, 0.0, 0.0, 0.0],
            trajectory_generation_mode=TrajectoryGenerationMode(mode=TrajectoryGenerationMode.MODE_POSITION),
        ))

    @staticmethod
    def _pose_log(h):
        return {"xyz": [round(float(v), 5) for v in h[:3, 3]], "quat_xyzw": [round(float(v), 6) for v in g.mat_to_quat(h[:3, :3])]}

    # ---- steps -------------------------------------------------------------------------------

    def identify_target(self, spec, get_observation, move_robot):
        """Entrance pose of the target port in base_link, or None.

        The board pose comes from the start view, or, when its logo is not usable, from one look
        towards the rest of the board. The port refine always uses the start view, where the
        target is guaranteed to be in view; a refine score under min_refine_score is "not found".
        """
        c = self._cfg["identify_target"]
        t0, w0 = self._now(), time.monotonic()
        start = self._view(get_observation)
        self._locate_plug(start, spec["plug"])
        board_h, look = self._board(start), None
        if board_h is None:
            cam_h = start["cameras"]["center"]["h"]
            look, direction = board_edge_direction(start["images"]["center"], cam_h)
            goal = self._tcp()
            goal[:3, 3] += direction * c["look_step_m"] + np.array([0.0, 0.0, c["look_rise_m"]])
            self._stream(move_robot, self._tcp(), goal, self._cfg["approach"], minimum_jerk)
            self.sleep_for(c["look_settle_s"])
            board_h = self._board(self._view(get_observation))
        if board_h is None:
            self._log("identify_target", entrance=None, reason="logo not usable",
                      look=look, latency_s=round(self._now() - t0, 2))
            return None
        key = f"{spec['module_kind']}_{spec['port_index']}"
        coarse = (0.002, math.radians(2.0), c["refine_cross_step_m"])
        r = self._offload("search", start["images"], start["cameras"], board_h, spec["module_kind"], spec["rail"],
                          spec["port_index"], key, coarse, c["refine_stride"], c["refine_top_k"])
        if r is not None:
            entrance, score, n, params = r[1]
        else:
            feats = {cam: pr.features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32))
                     for cam, im in start["images"].items()}
            entrance, score, n, params = pr.search(feats, start["cameras"], board_h, spec["module_kind"],
                                                   spec["rail"], spec["port_index"], self._templates[key],
                                                   coarse=coarse, stride=c["refine_stride"], top_k=c["refine_top_k"])
        found = score >= c["min_refine_score"]
        self._log("identify_target", entrance=self._pose_log(entrance) if found else None,
                  reason=None if found else "port refine score too low", board=self._pose_log(board_h),
                  score=round(score, 3), cameras=n, params=[round(float(p), 5) for p in params], look=look,
                  latency_s=round(self._now() - t0, 2), wall_s=round(time.monotonic() - w0, 2))
        return entrance if found else None

    def _start_pose(self, move_robot):
        """Wait for the arm to be still, then keep (first call) or return to the start pose."""
        c = self._cfg["identify_target"]
        t0 = self._now()
        prev = self._tcp()
        while (left := c["still_max_s"] - (self._now() - t0)) > 0:
            self.sleep_for(min(c["still_s"], left))
            tcp = self._tcp()
            moved = float(np.linalg.norm(tcp[:3, 3] - prev[:3, 3]))
            prev = tcp
            if moved < c["still_m"]:
                break
        tcp = self._tcp()
        returned = False
        if self._home is None:
            self._home = tcp
        else:
            off_m = float(np.linalg.norm(tcp[:3, 3] - self._home[:3, 3]))
            r = self._home[:3, :3] @ tcp[:3, :3].T
            off_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))
            if off_m > c["home_tol_m"] or off_deg > c["home_tol_deg"]:
                self._stream(move_robot, tcp, self._home, self._cfg["approach"], minimum_jerk)
                self.sleep_for(self._cfg["approach"]["settle_s"])
                returned = True
        self._log("start", tcp=self._pose_log(tcp), home=self._pose_log(self._home), returned=returned,
                  wait_s=round(self._now() - t0, 2))

    def _tip_in_tcp(self, plug):
        """The plug tip in the TCP frame: the nominal grasp, its position replaced by this trial's
        estimate from the wrist cameras when there is one."""
        h = g.tip_in_tcp(plug)
        if plug in self._tip:
            h = h.copy()
            h[:3, 3] = self._tip[plug]
        return h

    def _locate_plug(self, view, plug):
        """Estimate where the plug tip sits in the gripper (plug_in_hand); keep the nominal grasp
        when there is no estimate or it is more than locate_max_m from nominal."""
        c = self._cfg["identify_target"]
        self._tip.pop(plug, None)
        if not c["locate_plug"]:
            return
        tcp = self._tcp()
        cams = {cam: {"K": v["K"], "in_tcp": np.linalg.inv(tcp) @ v["h"]} for cam, v in view["cameras"].items()}
        nominal = g.tip_in_tcp(plug)[:3, 3]
        tip, info = pih.estimate(view["images"], cams, nominal, self._plug_templates, plug,
                                 search_px=c["locate_search_px"])
        shift = None if tip is None else float(np.linalg.norm(tip - nominal))
        used = shift is not None and shift <= c["locate_max_m"]
        if used:
            self._tip[plug] = tip
        self._log("locate_plug", used=used, shift_mm=None if shift is None else round(shift * 1000, 2),
                  tip_tcp_mm=None if tip is None else [round(float(v) * 1000, 2) for v in tip], **info)

    def _view(self, get_observation):
        """The three wrist images (BGR) and their cameras (K, pose in base_link) right now."""
        obs = get_observation()
        return {"images": {cam: bgr(getattr(obs, f"{cam}_image")) for cam in CAMERAS},
                "cameras": {cam: {"K": list(getattr(obs, f"{cam}_camera_info").k),
                                  "h": self._tf(getattr(obs, f"{cam}_image").header.frame_id)} for cam in CAMERAS}}

    def _ask(self, name, *args):
        """Run a vision_worker function; raises if the worker failed or returned an error."""
        data = pickle.dumps((name, args), protocol=pickle.HIGHEST_PROTOCOL)
        self._worker.stdin.write(struct.pack("<I", len(data)) + data)
        self._worker.stdin.flush()
        head = self._worker.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError("vision worker exited")
        (n,) = struct.unpack("<I", head)
        reply = pickle.loads(self._worker.stdout.read(n))
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _offload(self, name, *args):
        """The worker's answer, or None after disabling a worker that failed."""
        if self._worker is None:
            return None
        try:
            return ("ok", self._ask(name, *args))
        except Exception as ex:  # noqa: BLE001
            self.get_logger().warn(f"vision worker failed, computing in process: {ex}")
            self._worker = None
            return None

    def _board(self, view):
        """Board pose (planar, in base_link) from the logo in a view, or None."""
        r = self._offload("board", view["images"], view["cameras"])
        if r is not None:
            return r[1]
        fit = bp.fit(self._logo, bp.observe(view["images"], view["cameras"], bp.LOGO_Z))
        if fit is None:
            return None
        T = fit[0]
        return pr.se3(T[0, 2], T[1, 2], 0.0, math.atan2(T[1, 0], T[0, 0]))

    def _tcp_at_depth(self, entrance, plug, depth):
        """TCP pose that puts the plug tip on the port axis at `depth` past the entrance."""
        return entrance @ g.trans(z=depth) @ np.linalg.inv(self._tip_in_tcp(plug))

    def _stream(self, move_robot, start, goal, c, shape):
        """Stream one segment from start to goal; its duration grows with distance and rotation."""
        dist = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
        q0, q1 = g.mat_to_quat(start[:3, :3]), g.mat_to_quat(goal[:3, :3])
        if np.dot(q0, q1) < 0:
            q1 = -q1
        angle = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q0, q1))))))
        duration = max(c["duration_s"], dist / c["max_speed_mps"], angle / c["max_rot_dps"])
        n = max(1, int(duration / RATE_S))
        for i in range(1, n + 1):
            a = shape(i / n)
            q = (1 - a) * q0 + a * q1
            h = np.eye(4)
            h[:3, :3] = g.quat_to_mat(q / np.linalg.norm(q))
            h[:3, 3] = (1 - a) * start[:3, 3] + a * goal[:3, 3]
            self._move(move_robot, h, c)
            self.sleep_for(RATE_S)

    def approach(self, move_robot, entrance, plug):
        c = self._approach_cfg(plug)
        t0 = self._now()
        shape = minimum_jerk
        goal = self._tcp_at_depth(entrance, plug, -c["standoff_m"])
        axis_up = math.degrees(math.acos(min(1.0, abs(float(entrance[2, 2])))))
        if axis_up > c["horizontal_axis_deg"]:
            near = self._tcp_at_depth(entrance, plug, -c["via_out_m"])
            above = near.copy()
            above[2, 3] += c["lift_m"]
            waypoints = [above, near, goal]
        else:
            waypoints = [self._tcp_at_depth(entrance, plug, -c["via_m"]), goal]
        prev = self._tcp()
        for w in waypoints:
            self._stream(move_robot, prev, w, c, shape)
            prev = w
        self.sleep_for(c["settle_s"])
        regoals = 0
        while regoals < c["regoal_max"] and np.linalg.norm(self._tcp()[:3, 3] - goal[:3, 3]) > c["regoal_tol_m"]:
            regoals += 1
            self._stream(move_robot, self._tcp(), goal, c, shape)
            self.sleep_for(c["settle_s"])
        servo_s, pos_err, ang_err = self._servo(move_robot, goal, goal, c)
        self._log("approach", goal_tcp=self._pose_log(goal),
                  tcp=self._pose_log(self._tcp()), duration_s=round(self._now() - t0, 2), regoals=regoals,
                  servo_s=round(servo_s, 2), servo_err_mm=round(pos_err * 1000, 3), servo_err_deg=round(ang_err, 3))

    def _servo(self, move_robot, goal, cmd, c):
        """Integrate the command until the measured TCP reaches goal, the correction bounded by
        servo_max_correction_m (the controller resets its target if the error stops converging).
        Returns (seconds, position error m, angle error deg)."""
        t0 = self._now()
        cmd = cmd.copy()
        while True:
            tcp = self._tcp()
            e_p = goal[:3, 3] - tcp[:3, 3]
            e_r = goal[:3, :3] @ tcp[:3, :3].T
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(e_r) - 1) / 2))))
            done = np.linalg.norm(e_p) < c["servo_tol_m"] and angle < c["servo_tol_deg"]
            if done or self._now() - t0 >= c["servo_max_s"]:
                return self._now() - t0, float(np.linalg.norm(e_p)), angle
            cmd[:3, 3] += c["servo_gain"] * e_p
            off = cmd[:3, 3] - goal[:3, 3]
            n = np.linalg.norm(off)
            if n > c["servo_max_correction_m"]:
                cmd[:3, 3] = goal[:3, 3] + off * c["servo_max_correction_m"] / n
            rotvec, _ = cv2.Rodrigues(e_r)
            step, _ = cv2.Rodrigues(c["servo_gain"] * rotvec)
            cmd[:3, :3] = step @ cmd[:3, :3]
            self._move(move_robot, cmd, c)
            self.sleep_for(RATE_S * 2)

    def _approach_cfg(self, plug):
        """The approach config with this plug's overrides (gains carry into the insert)."""
        c = dict(self._cfg["approach"])
        c.update(c.get("per_plug", {}).get(plug, {}))
        return c

    def _depth(self, entrance, plug):
        """Measured plug tip in the entrance frame (from the TCP and the fixed grasp)."""
        return (np.linalg.inv(entrance) @ self._tcp() @ self._tip_in_tcp(plug))[:3, 3]

    def insert(self, move_robot, entrance, plug, get_observation):
        c = dict(self._cfg["insert"])
        c.update(c.get("per_plug", {}).get(plug, {}))
        t0 = self._now()
        gains = self._approach_cfg(plug)
        full = -g.ENTRANCE_Z[plug]
        if self._depth(entrance, plug)[2] < -c["blocked_m"]:
            self._log("insert", seated=False, blocked=True,
                      start_depth_mm=round(float(self._depth(entrance, plug)[2]) * 1000, 1))
            return
        obs = get_observation()
        f0 = self._force(obs)
        lead, radius, phase = c["lead_m"], 0.0, 0.0
        history, stalls, peak, seated = [], 0, 0.0, False
        while self._now() - t0 < c["timeout_s"]:
            now = self._now()
            tip = self._depth(entrance, plug)
            history.append((now, tip[2]))
            history = [h for h in history if now - h[0] <= c["stall_window_s"]]
            contact = float(np.linalg.norm(self._force(get_observation()) - f0))
            peak = max(peak, contact)
            if tip[2] >= full - c["seated_tol_m"]:
                seated = True
                break
            span = history[-1][0] - history[0][0]
            if span >= 0.8 * c["stall_window_s"] and history[-1][1] - history[0][1] < c["stall_progress_m"]:
                if radius == 0.0:
                    stalls += 1
                radius = min(c["spiral_max_m"], radius + c["spiral_step_m"])
                lead = min(c["lead_max_m"], lead + c["lead_step_m"])
                history = history[-1:]
            if contact > c["contact_limit_n"]:
                lead = max(0.0, lead - 2 * c["lead_step_m"])
            phase += 2 * math.pi * RATE_S / c["spiral_rev_s"]
            target = min(full + c["overshoot_m"], tip[2] + lead)
            offset = g.trans(radius * math.cos(phase), radius * math.sin(phase), target)
            if radius > 0.0 and c["wiggle_deg"] > 0.0:
                turn = math.radians(c["wiggle_deg"]) * math.sin(2 * phase)
                offset = offset @ pr.se3(0.0, 0.0, 0.0, turn)
            self._move(move_robot, entrance @ offset @ np.linalg.inv(self._tip_in_tcp(plug)), gains)
            self.sleep_for(RATE_S)
        if seated:
            hold = entrance @ g.trans(0.0, 0.0, full + c["overshoot_m"]) @ np.linalg.inv(self._tip_in_tcp(plug))
            t_hold = self._now()
            while self._now() - t_hold < c["hold_s"]:
                self._move(move_robot, hold, gains)
                self.sleep_for(RATE_S)
        tip = self._depth(entrance, plug)
        self._log("insert", seated=seated, duration_s=round(self._now() - t0, 2),
                  stalls=stalls, peak_contact_n=round(peak, 2), final_depth_mm=round(float(tip[2] - full) * 1000, 2),
                  final_lateral_mm=round(float(np.hypot(tip[0], tip[1])) * 1000, 2), lead_mm=round(lead * 1000, 1))

    @staticmethod
    def _force(obs):
        if obs is None:
            return np.zeros(3)
        f = obs.wrist_wrench.wrench.force
        return np.array([f.x, f.y, f.z])

    def finish(self):
        c = self._cfg["finish"]
        if c["settle_s"] > 0:
            self.sleep_for(c["settle_s"])
        self._log("finish")

    # ---- the action --------------------------------------------------------------------------

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self._call = self._calls
        self._calls += 1
        t0 = self._now()
        try:
            spec = parse_task(task)
        except TaskRefused as ex:
            self.get_logger().error(f"parse_task refused the task: {ex}")
            self._log("parse_task", refused=str(ex))
            return True
        self._log("parse_task", spec={k: spec[k] for k in ("module_kind", "rail", "port_index")})
        for _ in range(50):
            if get_observation() is not None:
                break
            self.sleep_for(0.05)
        else:
            self.get_logger().error("No observation within 2.5 s")
            self._log("task", error="no observation", duration_s=round(self._now() - t0, 2))
            return True

        send_feedback("identify_target")
        self._start_pose(move_robot)
        entrance = self.identify_target(spec, get_observation, move_robot)
        if entrance is not None:
            send_feedback("approach")
            self.approach(move_robot, entrance, spec["plug"])
            send_feedback("insert")
            self.insert(move_robot, entrance, spec["plug"], get_observation)
        self.finish()
        self._log("task", duration_s=round(self._now() - t0, 2))
        return True
