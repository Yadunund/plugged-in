<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
    <img src="docs/media/banner.svg" width="900" alt="plugged-in: vision-guided cable insertion for a UR5e">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://docs.ros.org/en/kilted/"><img src="https://img.shields.io/badge/ROS%202-Kilted-22314E?logo=ros" alt="ROS 2 Kilted"></a>
  <img src="https://img.shields.io/badge/python-numpy%20%2B%20OpenCV-3776AB?logo=python&logoColor=white" alt="Python: numpy and OpenCV">
  <a href="#results"><img src="https://img.shields.io/badge/eval__config-293%20%2F%20300-brightgreen" alt="eval_config score 293 of 300"></a>
</p>

<p align="center">
  <img src="docs/media/hero.gif" width="800" alt="The UR5e inserting an SFP plug into a NIC card port">
</p>

A policy for the [AI for Industry Challenge](https://github.com/intrinsic-dev/aic): a UR5e finds
the target port with its three wrist cameras and seats an SFP or SC plug under impedance control.

- 🎯 **Sub-millimetre port pose from cameras alone.** Logo fit, then gradient template search:
  port position error 0.14–0.46 mm on `eval_config`.
- 🔌 **9 / 9 full insertions** on `eval_config`, with no excess force and no off-limit contact.
- 🧮 **No learned weights, no ground truth, no per-scene tuning.** 1072 lines of Python on numpy and OpenCV.

## Try it

In the challenge toolkit's evaluation container (see its getting-started guide):

```bash
git clone https://github.com/Yadunund/plugged-in.git
PYTHONPATH=$PWD/plugged-in${PYTHONPATH:+:$PYTHONPATH} \
  ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=plugged_in.PluggedIn
```

## What the robot sees

| | |
|:---:|:---:|
| <img src="docs/media/camera.png" width="400" alt="Wrist camera view with the fitted logo outline and the found port axis"> | <img src="docs/media/logo-fit.png" width="400" alt="Logo points from three cameras on the board plane, with the fitted CAD logo"> |
| Center wrist camera: fitted logo (amber), found port axis (green) | Logo pixels back-projected onto the board plane, CAD logo fitted |
| <img src="docs/media/port-match.png" width="400" alt="Rectified gradient image beside the port template"> | <img src="docs/media/port-search.png" width="400" alt="Search score over module slide and yaw"> |
| Gradients rectified onto the entrance plane, against the port template | Search score over slide and yaw; chosen pose, 0.59 mm position error |

*One simulated frame, drawn with this repo's `board_pose` and `port_refine`.*

## Results

<p align="center">
  <img src="docs/media/montage.gif" width="100%" alt="Three randomised scenes: an SC port, an SFP port and an SFP port on a crowded board">
</p>

`eval_config`: three trials of 100 points each, three independent runs. Totals are the scorer's;
trial cells are rounded.

| Run | Trial 1 (SFP) | Trial 2 (SFP) | Trial 3 (SC) | Total |
|---|---|---|---|---|
| 1 | 97.8 · 13.1 s | 97.2 · 16.1 s | 98.1 · 12.1 s | **293.1** |
| 2 | 97.8 · 13.1 s | 97.5 · 15.1 s | 98.1 · 12.1 s | **293.3** |
| 3 | 97.5 · 14.1 s | 97.4 · 15.1 s | 98.1 · 12.1 s | **293.0** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/score-dark.png">
  <img src="docs/media/score-light.png" width="800" alt="Points lost per trial: 1.5 to 2.3 to task time, 0.3 to 0.5 to jerk, nothing else">
</picture>

## How it works

```mermaid
flowchart LR
    T([InsertCable task]) --> P[parse_task<br/><sub>module, rail, port</sub>]
    P --> B[board pose<br/><sub>logo fit, 3 cameras</sub>]
    B --> R[port search<br/><sub>gradient templates</sub>]
    R --> A[approach<br/><sub>minimum-jerk, impedance</sub>]
    A --> I[insert<br/><sub>compliant spiral</sub>]
    I --> F([finish])
```

The board's asymmetric logo fixes the board pose; a template search along the target rail fixes
the port. The arm approaches on minimum-jerk segments and pushes in, spiralling when it stalls.
Every step, with its algorithm and parameters: **[docs/how-it-works.md](docs/how-it-works.md)**.

## Specs

| | |
|---|---|
| Robot | UR5e, Cartesian impedance control (400 N/m; 1000 N/m for SC) |
| Sensors used | 3 wrist RGB cameras, TCP pose, wrist force/torque |
| Targets | SFP into NIC card ports (5 rails × 2 ports), SC into SC ports (2 rails) |
| Stack | ROS 2 Kilted, the toolkit's `aic_model` policy interface |
| Dependencies | `numpy`, `opencv` (both in the toolkit image) |
| Vision time | ~0.5 s board fit, ~1.4 s port search (one CPU process) |

<details>
<summary><b>Submission image</b></summary>

`docker/Dockerfile` adds this package to the toolkit's `aic_model` image. `docker/build.sh` builds
it from a clean export of both repositories (the toolkit checkout defaults to `../aic`):

```bash
docker/build.sh my-solution:v1
```

Check the image with the toolkit's `docker compose` setup before uploading, as its submission
guide describes.
</details>

<details>
<summary><b>Configuration</b></summary>

`DEFAULTS` in `PluggedIn.py` lists every parameter, with a comment per step. `PLUGGED_IN_CONFIG`
(JSON) overrides them per step:

```bash
PLUGGED_IN_CONFIG='{"insert": {"hold_s": 2.0}}'
```

With `PLUGGED_IN_LOG_DIR` set, each step appends its estimates, stamped with sim time, to
`estimates.jsonl` in that directory.
</details>

<details>
<summary><b>Layout</b></summary>

| File | Contents |
|---|---|
| `plugged_in/PluggedIn.py` | The policy and its steps |
| `plugged_in/parse_task.py` | Task name grammar |
| `plugged_in/board_pose.py` | Board pose from the logo |
| `plugged_in/port_refine.py` | Port search on rectified gradient images |
| `plugged_in/plug_in_hand.py` | Where the plug sits in the gripper |
| `plugged_in/vision_worker.py` | Worker process for the board fit and port search |
| `plugged_in/geometry.py` | Frames, the plug grasps, conversions |
| `plugged_in/data/port_templates.npz` | Port templates (mean rectified gradients per port) |
| `plugged_in/data/plug_templates.npz` | Plug tip templates per plug and camera |
</details>

## License

[Apache-2.0](LICENSE)
