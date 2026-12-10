# How plugged-in works

Each `insert_cable` call runs the steps below. Every parameter named here is in `DEFAULTS` in
[`PluggedIn.py`](../plugged_in/PluggedIn.py).

```mermaid
flowchart LR
    T([InsertCable task]) --> P[parse_task]
    P --> S[start pose]
    S --> B[board pose]
    B --> R[port search]
    R --> A[approach]
    A --> I[insert]
    I --> F([finish])
```

## parse_task

Reads the target module, rail and port from the task (`nic_card_mount_<rail>` / `sfp_port_<i>`,
`sc_port_<rail>` / `sc_port_base`). A name outside that grammar raises `TaskRefused`; the policy
never guesses a target.

## Start pose

The arm waits until the TCP moves less than `still_m` over `still_s`, for at most `still_max_s`
(3 s). The first trial keeps that pose; later trials return to it when they start more than
`home_tol_m` or `home_tol_deg` away, so every port search sees the board from the same height.

## Board pose ([`board_pose.py`](../plugged_in/board_pose.py))

<img src="media/logo-fit.png" width="420" align="right" alt="Logo points from three cameras with the fitted CAD logo">

1. **Segment.** Magenta pixels in HSV (hue 135–165 on OpenCV's 0–180 scale) in each wrist image.
2. **Back-project.** Each pixel's ray, `R·K⁻¹[u v 1]ᵀ` from the camera centre, meets the
   horizontal plane of the logo's surface, z = `LOGO_Z` (11 mm) in `base_link`; the board is
   assumed to sit at z = 0. All three cameras feed one point cloud in
   `base_link` x-y.
3. **Fit.** The logo template is the MAGENTA triangles of the board's CAD mesh, rasterised at 1 mm.
   A distance transform of that raster gives each point's distance to the logo; the cost is the
   mean distance, each point capped at 2 cm. Coordinate descent over (x, y, yaw) starts from 24
   headings, halving its steps on each failed sweep, and turns about the logo's centroid so that
   yaw and translation stay decoupled. The logo is asymmetric, so a 180° turn scores worse rather
   than tying.

A fit needs 2500 logo points and a residual under 0.1 mm. Otherwise the arm moves 20 cm towards
the image border the board runs off, rises 5 cm and fits again.

<br clear="right">

## Plug in the gripper ([`plug_in_hand.py`](../plugged_in/plug_in_hand.py))

The plug does not sit exactly where the nominal grasp says: up to ~8 mm off at the tip. From the
start view, a gradient template of the plug tip is matched around the nominal tip's projection in
each camera; each camera's pixel shift constrains the tip's 3D offset through that camera's
projection Jacobian, and least squares over the cameras gives the tip in the TCP frame (0.25 mm
median error on simulated views with known poses). An estimate within 15 mm of nominal replaces
the nominal tip for the approach, the push and the depth measurement; when the cameras disagree by
more than 3 px, the nominal grasp is kept.

## Port search ([`port_refine.py`](../plugged_in/port_refine.py))

<img src="media/port-search.png" width="420" align="right" alt="Search score over module slide and yaw">

The board pose fixes the target rail. The module's unknowns are its slide along the rail (its full travel in the slot:
−48 to +36 mm for NIC cards, −60 to +55 mm for SC ports), its yaw (NIC cards, ±10°) and a small
offset across the rail that absorbs board-pose error.

- **Rectify.** For each hypothesis, a 70 × 40 mm grid at 0.5 mm (141 × 81 points) on the entrance
  plane is projected into every camera and sampled with `cv2.remap`.
- **Features.** Sobel gradient magnitude, blurred: card edges survive lighting changes that move
  raw intensity.
- **Score.** Normalised cross-correlation (NCC) with a per-port template (the mean rectified
  appearance over simulated views with known port poses), averaged over the cameras that see the
  plane. For NIC cards the ranking averages over all three cameras, a camera that misses the plane
  counting as 0, so a match seen by one camera does not outrank one seen by several.
- **Search.** A coarse grid (2 mm, 2°, 1 mm; every third template point) scores 3311 NIC or 174
  SC hypotheses. A full-resolution pattern search refines the best three. Scores under 0.15 count
  as not found.
- **Documented range first.** A card's two ports look alike, so a pose shifted by the port spacing
  (23.2 mm) can match almost as well as the true one. A pose outside the slide range the challenge
  documents (−21.5 to +23.4 mm) is kept only when it beats the best pose inside it by 0.10.

The search runs in a separate process ([`vision_worker.py`](../plugged_in/vision_worker.py),
length-prefixed pickle over stdin/stdout), so it never holds the ROS node's interpreter lock.

<br clear="right">

## Approach

Minimum-jerk Cartesian segments, `s(τ) = 10τ³ − 15τ⁴ + 6τ⁵`, streamed to the impedance
controller. Each segment lasts `max(1 s, distance / 0.08 m/s, rotation / 30°/s)`, so the command
never outruns a controller whose impedance wrench is capped at 10 N.

- **SFP:** to a point 10 cm out on the port axis, then along the axis to 10 mm before the entrance.
- **SC** (near-horizontal axis): from 8 cm above a point 3 cm out, then in along the axis.

A goal missed by more than 5 mm is re-sent, up to three times.

## Impedance and the cable's weight

The controller applies `F = K·e + D·ė`. A steady load `F` leaves the TCP `F / K` short of its
command: about 0.5 N of cable is ~1.3 mm at 400 N/m. SC's plug clears its channel by ~0.35 mm, so
the SC path uses 1000 N/m (damping 126 N·s/m), which holds the error near 0.5 mm.

## Insert

- **Push.** Command the plug `lead_m` (4 mm) deeper than its measured depth; the spring turns that
  lead into `K × lead` of force.
- **Stall.** Less than 0.3 mm of progress in 0.5 s counts as a stall: the lead grows by 2 mm
  (up to 30 mm, 12 mm for SC) and a spiral in the entrance plane grows by 0.25 mm (up to 2.5 mm, 2 turns/s). SC
  also turns ±1° about its axis.
- **Back off** above 15 N of contact (12 N for SC).
- **Seat.** Within tolerance of full depth, hold 3 mm past it for 1.5 s (SFP) or 3 s (SC): the
  port's touch sensor registers after 1 s of unbroken contact, and the SFP contact begins slightly
  after full depth.
- **Blocked.** An SC plug that starts more than 20 mm before the entrance is not pushed.

## Scoring

Per trial, out of 100: 1 for a valid model, 75 for a full insertion, up to 6 for smoothness
(`6·(1 − jerk/50)`), 6 for path efficiency and 12 for duration (full marks at 5 s or less, zero at
60 s). Force above 20 N for over 1 s costs 12 points; off-limit contact costs 24.
