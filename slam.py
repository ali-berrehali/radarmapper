"""Phase 1: persistent 2D occupancy grid map + ICP scan matching.

Approach (deliberately simple and dependency-light, NumPy only):
- OccupancyGrid: log-odds grid, 0.05 m cells, 24 m x 24 m, centred on
  the rig start pose. A LiDAR ray marks the cells it passes through
  as free and the endpoint cell as occupied.
- Correlative scan matching (Hector-style grid search): each new
  scan is scored against the map over a window of candidate poses
  around the previous pose (+/-0.30 m, +/-20 deg) and the global
  best wins. This is the primary matcher because plain ICP fails
  in symmetric rooms: nearest-neighbour association can pull the
  pose into a 180-degree flipped alignment that still "matches"
  the walls, and the map then stays flipped.
- ICP refinement (point-to-point, Kabsch SVD, 3 iterations): polishes
  the correlative result to sub-cell precision. No wheel odometry
  and no IMU exist on this rig, so the previous pose is the initial
  guess; this works because the rig moves slowly between scans
  (10 Hz LiDAR, < 0.3 m/s, turns under 60 deg/s).
- A scan is only fused into the map when it matched well enough,
  so one bad scan cannot corrupt the persistent map. If a scan is
  rejected, rotated retry guesses are attempted before giving up.

Loop closure (Phase 2) is deliberately simple and honest: a
keyframe is stored every 100 fused scans (pose + the scan points
in map frame). When the rig comes back within 0.8 m of an old
keyframe after at least 150 scans, the current scan is matched
against that keyframe's points with ICP. If the match is strong
and the correction is small but real (1 cm - 30 cm, 0.5 - 15 deg),
the pose is corrected to the keyframe-anchored pose and the
correction is recorded. This is pose correction only: the map is
NOT re-optimised and past scans are NOT re-fused, so this is not
a full pose-graph bundle adjustment. See README.md for the
measured results and the stated limit.
"""

import math

import numpy as np

CELL_SIZE_M = 0.05
MAP_SIZE_M = 24.0
GRID_N = int(MAP_SIZE_M / CELL_SIZE_M)  # 480 cells per side

LOG_ODDS_HIT = 0.85
LOG_ODDS_MISS = -0.12
LOG_ODDS_MIN = -4.0
LOG_ODDS_MAX = 4.0
OCCUPIED_THRESHOLD = 0.65  # log-odds above this counts as occupied

ICP_MAX_POINTS = 150       # scan points used per ICP run (subsampled)
ICP_MAX_MAP_POINTS = 2500  # map points used per ICP run (subsampled)
ICP_MAX_ITERATIONS = 10
ICP_MAX_PAIR_DIST_M = 0.5
ICP_MIN_MATCH_FRACTION = 0.5  # below this, the scan is not fused

# Loop closure (Phase 2): a keyframe every N fused scans; a loop
# is a revisit of a keyframe pose after a gap of at least this
# many scans, within this distance. Corrections outside the
# [min, max] window are ignored: too small means nothing to fix,
# too large means a false match.
LOOP_KEYFRAME_EVERY = 100
LOOP_MIN_GAP_SCANS = 150
LOOP_MAX_DIST_M = 0.8
LOOP_CHECK_EVERY = 20
LOOP_MIN_MATCH_FRACTION = 0.7
LOOP_MAX_ERROR_M = 0.08
LOOP_MIN_CORRECTION_M = 0.01
LOOP_MAX_CORRECTION_M = 0.30
LOOP_MIN_CORRECTION_DEG = 0.5
LOOP_MAX_CORRECTION_DEG = 15.0
LOOP_KEYFRAME_MAX_POINTS = 400


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pose_to_matrix(pose):
    """Pose (x, y, heading_rad) -> 3x3 homogeneous transform.

    Heading convention (matches the LD19 and the simulator): 0 means
    facing +y (north), positive angles turn CLOCKWISE, so the sensor
    forward vector in the world is (sin(theta), cos(theta)) and the
    rotation is [[cos, sin], [-sin, cos]] — NOT the standard
    counter-clockwise matrix. Getting this wrong mirrors every
    turn (a +6 deg turn is applied as -6 deg) and the map flips
    180 degrees at the first corner of a symmetric room.
    """
    x, y, theta = pose
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s, x], [-s, c, y], [0.0, 0.0, 1.0]], dtype=float)


def matrix_to_pose(matrix):
    """3x3 homogeneous transform -> pose (x, y, heading_rad)."""
    x = float(matrix[0, 2])
    y = float(matrix[1, 2])
    theta = math.atan2(-float(matrix[1, 0]), float(matrix[0, 0]))
    return (x, y, theta)


def transform_points(points, pose):
    """Transform (N, 2) points from sensor frame to map frame."""
    if len(points) == 0:
        return points
    matrix = pose_to_matrix(pose)
    rotated = points @ matrix[:2, :2].T
    return rotated + matrix[:2, 2]


def _nearest_neighbours(source, target):
    """Brute-force nearest neighbour (NumPy only).

    source: (N, 2), target: (M, 2). Returns (indices, distances).
    N and M are kept small by subsampling, so this stays fast.
    """
    diff = source[:, None, :] - target[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    indices = np.argmin(dist_sq, axis=1)
    distances = np.sqrt(dist_sq[np.arange(len(source)), indices])
    return indices, distances


def correlative_match(scan_points, grid, initial_pose):
    """Coarse-to-fine grid search over poses (Hector-style).

    Scores each candidate pose by the map value at the scan
    endpoints: occupied cells score high, free/unknown cells score
    zero. Unlike ICP, this has no nearest-neighbour step, so it
    cannot be pulled into a wrong (e.g. 180-degree symmetric)
    alignment: it picks the global best inside a bounded window
    around the previous pose.

    Search windows: translation +/-0.30 m, rotation +/-20 deg.
    Coarse step 0.10 m / 5 deg, then a fine step of 0.025 m / 1 deg
    around the coarse winner.

    Returns (pose, mean_score) with mean_score in [0, 1].
    """
    if len(scan_points) == 0:
        return initial_pose, 0.0
    if len(scan_points) > 120:
        idx = np.linspace(0, len(scan_points) - 1, 120).astype(int)
        points = scan_points[idx]
    else:
        points = scan_points
    score_map = np.clip(grid.log_odds, 0.0, 1.0).astype(np.float32)
    n = grid.n
    half = grid.half
    cell = grid.cell_size

    def score_pose(pose):
        mapped = transform_points(points, pose)
        cols = ((mapped[:, 0] + half) / cell).astype(int)
        rows = ((mapped[:, 1] + half) / cell).astype(int)
        valid = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
        if not valid.any():
            return 0.0
        return float(score_map[rows[valid], cols[valid]].mean())

    def search(centre, dxy, dtheta, step_xy, step_theta):
        best_pose, best_score = centre, -1.0
        steps_xy = int(round(2 * dxy / step_xy))
        steps_th = int(round(2 * dtheta / step_theta))
        for ix in range(steps_xy + 1):
            for iy in range(steps_xy + 1):
                for it in range(steps_th + 1):
                    pose = (
                        centre[0] - dxy + ix * step_xy,
                        centre[1] - dxy + iy * step_xy,
                        centre[2] - dtheta + it * step_theta,
                    )
                    score = score_pose(pose)
                    if score > best_score:
                        best_pose, best_score = pose, score
        return best_pose, best_score

    coarse_pose, _ = search(initial_pose, 0.30, math.radians(20),
                            0.10, math.radians(5))
    fine_pose, fine_score = search(coarse_pose, 0.10, math.radians(5),
                                   0.025, math.radians(1))
    return fine_pose, fine_score


def icp_align(scan_points, map_points, initial_pose, max_iterations=ICP_MAX_ITERATIONS):
    """Align a scan (sensor frame) to the map points (map frame).

    scan_points: (N, 2) in sensor frame.
    map_points:  (M, 2) in map frame.
    initial_pose: pose guess (x, y, heading) of the sensor in map frame.

    Returns (pose, matched_fraction, mean_error_m).
    """
    if len(scan_points) == 0 or len(map_points) == 0:
        return initial_pose, 0.0, float("inf")
    if len(scan_points) > ICP_MAX_POINTS:
        idx = np.linspace(0, len(scan_points) - 1, ICP_MAX_POINTS).astype(int)
        scan_points = scan_points[idx]
    if len(map_points) > ICP_MAX_MAP_POINTS:
        idx = np.random.choice(len(map_points), ICP_MAX_MAP_POINTS, replace=False)
        map_points = map_points[idx]

    pose = initial_pose
    matched_fraction = 0.0
    mean_error = float("inf")
    for _ in range(max_iterations):
        mapped = transform_points(scan_points, pose)
        indices, distances = _nearest_neighbours(mapped, map_points)
        valid = distances < ICP_MAX_PAIR_DIST_M
        if valid.sum() < 10:
            break
        matched_fraction = float(valid.mean())
        mean_error = float(distances[valid].mean())
        src = mapped[valid]
        dst = map_points[indices[valid]]
        src_mean = src.mean(axis=0)
        dst_mean = dst.mean(axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        h = src_c.T @ dst_c
        u, _, vt = np.linalg.svd(h)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:  # keep a proper rotation, no mirror
            vt[-1, :] *= -1
            rotation = vt.T @ u.T
        translation = dst_mean - rotation @ src_mean
        correction = np.eye(3)
        correction[:2, :2] = rotation
        correction[:2, 2] = translation
        # The Kabsch transform maps the already-mapped points onto the
        # map points, so it pre-multiplies the current pose transform.
        pose = matrix_to_pose(correction @ pose_to_matrix(pose))
        rotation_step = abs(math.atan2(rotation[1, 0], rotation[0, 0]))
        if np.linalg.norm(translation) < 1e-3 and rotation_step < 2e-3:
            break  # converged
    return pose, matched_fraction, mean_error


class OccupancyGrid:
    """Log-odds occupancy grid, centred on the start pose (0, 0)."""

    def __init__(self, cell_size_m=CELL_SIZE_M, size_m=MAP_SIZE_M):
        self.cell_size = cell_size_m
        self.size_m = size_m
        # round(), not int(): a float32 cell size of 0.05 is really
        # 0.0500000007, so 24.0 / 0.05 truncates to 479 cells and the
        # grid no longer matches a 480x480 saved log-odds array.
        self.n = int(round(size_m / cell_size_m))
        self.half = size_m / 2.0
        self.log_odds = np.zeros((self.n, self.n), dtype=np.float32)

    def world_to_cell(self, x, y):
        """World (x, y) in metres -> (row, col) cell indices, or None."""
        col = int((x + self.half) / self.cell_size)
        row = int((y + self.half) / self.cell_size)
        if 0 <= row < self.n and 0 <= col < self.n:
            return row, col
        return None

    def update(self, pose, scan_points_map):
        """Fuse one scan (already in map frame) into the grid.

        Free cells along each ray are sampled with NumPy (one vector
        per ray) and deduplicated for the whole scan, so a scan costs
        milliseconds instead of tens of thousands of Python steps.
        """
        rx, ry, _ = pose
        free_rows, free_cols, ends = [], [], []
        for px, py in scan_points_map:
            end = self.world_to_cell(px, py)
            if end is None:
                continue
            ends.append(end)
            length = math.hypot(px - rx, py - ry)
            steps = max(1, int(length / self.cell_size))
            ts = np.linspace(0.0, 1.0, steps, endpoint=False)
            xs = rx + (px - rx) * ts
            ys = ry + (py - ry) * ts
            cols = ((xs + self.half) / self.cell_size).astype(int)
            rows = ((ys + self.half) / self.cell_size).astype(int)
            valid = (rows >= 0) & (rows < self.n) & (cols >= 0) & (cols < self.n)
            free_rows.append(rows[valid])
            free_cols.append(cols[valid])
        if free_rows:
            rows = np.concatenate(free_rows)
            cols = np.concatenate(free_cols)
            keys = np.unique(rows * self.n + cols)
            r, c = keys // self.n, keys % self.n
            self.log_odds[r, c] = np.maximum(
                LOG_ODDS_MIN, self.log_odds[r, c] + LOG_ODDS_MISS
            )
        for row, col in ends:
            self.log_odds[row, col] = min(
                LOG_ODDS_MAX, self.log_odds[row, col] + LOG_ODDS_HIT
            )

    def occupied_points(self):
        """(N, 2) world coordinates of occupied cell centres."""
        rows, cols = np.where(self.log_odds > OCCUPIED_THRESHOLD)
        xs = cols * self.cell_size - self.half + self.cell_size / 2.0
        ys = rows * self.cell_size - self.half + self.cell_size / 2.0
        return np.column_stack((xs, ys))

    @property
    def occupied_cells(self):
        return int(np.sum(self.log_odds > OCCUPIED_THRESHOLD))

    @property
    def observed_cells(self):
        return int(np.sum(np.abs(self.log_odds) > 0.05))

    def as_image(self):
        """Grid as a uint8 image: 0 = unknown, 128 = free, 255 = occupied."""
        img = np.full((self.n, self.n), 0, dtype=np.uint8)
        img[self.log_odds < -0.05] = 128
        img[self.log_odds > OCCUPIED_THRESHOLD] = 255
        return np.flipud(img)  # row 0 (y = -half) at the bottom


class Mapper:
    """Holds the grid and the rig pose; one method per scan."""

    def __init__(self, loop_closure=True):
        self.grid = OccupancyGrid()
        self.pose = (0.0, 0.0, 0.0)  # rig start pose in map frame
        self.scans_fused = 0
        self.scans_rejected = 0
        self.last_match_fraction = 0.0
        self.last_mean_error = float("inf")
        # Loop closure (Phase 2): keyframes and applied corrections.
        self.loop_closure_enabled = loop_closure
        self.keyframes = []  # {"scan_index", "pose", "points", "used"}
        self.loop_closures = []  # applied corrections, see below
        self._last_keyframe_scan = -LOOP_KEYFRAME_EVERY
        self._last_loop_check_scan = 0

    def _add_keyframe(self, scan_points_sensor):
        """Store the current scan (in map frame) as a keyframe."""
        mapped = transform_points(scan_points_sensor, self.pose)
        if len(mapped) > LOOP_KEYFRAME_MAX_POINTS:
            idx = np.linspace(0, len(mapped) - 1,
                              LOOP_KEYFRAME_MAX_POINTS).astype(int)
            mapped = mapped[idx]
        self.keyframes.append(
            {
                "scan_index": self.scans_fused,
                "pose": self.pose,
                "points": mapped,
                "used": False,
            }
        )
        self._last_keyframe_scan = self.scans_fused

    def attempt_loop_closure(self, scan_points_sensor):
        """Check for a loop and correct the pose if one is found.

        Returns the applied correction dict, or None. Only one
        correction per call, and one per keyframe.
        """
        if not self.loop_closure_enabled or len(scan_points_sensor) == 0:
            return None
        for keyframe in self.keyframes:
            if keyframe["used"]:
                continue
            if self.scans_fused - keyframe["scan_index"] < LOOP_MIN_GAP_SCANS:
                continue
            dist = math.hypot(
                self.pose[0] - keyframe["pose"][0],
                self.pose[1] - keyframe["pose"][1],
            )
            if dist > LOOP_MAX_DIST_M:
                continue
            corrected, fraction, error = icp_align(
                scan_points_sensor, keyframe["points"], self.pose,
                max_iterations=10,
            )
            if fraction < LOOP_MIN_MATCH_FRACTION or error > LOOP_MAX_ERROR_M:
                continue
            correction_m = math.hypot(
                corrected[0] - self.pose[0], corrected[1] - self.pose[1]
            )
            correction_deg = abs(
                math.degrees(_wrap_angle(corrected[2] - self.pose[2]))
            )
            if correction_m < LOOP_MIN_CORRECTION_M and (
                correction_deg < LOOP_MIN_CORRECTION_DEG
            ):
                continue  # nothing worth fixing
            if correction_m > LOOP_MAX_CORRECTION_M or (
                correction_deg > LOOP_MAX_CORRECTION_DEG
            ):
                continue  # too large: almost certainly a false match
            closure = {
                "scan_index": self.scans_fused,
                "keyframe_scan_index": keyframe["scan_index"],
                "old_pose": self.pose,
                "new_pose": corrected,
                "correction_m": float(correction_m),
                "correction_deg": float(correction_deg),
                "match_fraction": float(fraction),
                "mean_error_m": float(error),
            }
            keyframe["used"] = True
            self.pose = corrected
            self.loop_closures.append(closure)
            return closure
        return None

    def process_scan(self, scan_points_sensor):
        """Match one scan and fuse it. Returns (pose, accepted, info)."""
        if len(scan_points_sensor) == 0:
            return self.pose, False, "empty scan"
        if self.scans_fused == 0:
            # First scan defines the map: no matching possible yet.
            mapped = transform_points(scan_points_sensor, self.pose)
            self.grid.update(self.pose, mapped)
            self.scans_fused += 1
            self.last_match_fraction = 1.0
            self.last_mean_error = 0.0
            self._add_keyframe(scan_points_sensor)
            return self.pose, True, "first scan, map initialised"
        map_points = self.grid.occupied_points()
        # Step 1: correlative match (global best in a window around
        # the previous pose) — robust against symmetric rooms.
        # Step 2: a few ICP iterations refine it to sub-cell precision.
        coarse_pose, _ = correlative_match(
            scan_points_sensor, self.grid, self.pose
        )
        pose, fraction, error = icp_align(
            scan_points_sensor, map_points, coarse_pose, max_iterations=3
        )
        if fraction < ICP_MIN_MATCH_FRACTION:
            # Recovery: the pose guess may be wrong after a fast turn
            # or a tracking loss. Retry ICP from rotated guesses and
            # keep the best one instead of freezing at the old pose.
            best = (pose, fraction, error)
            for dtheta_deg in (30, -30, 60, -60, 90, -90, 180):
                guess = (
                    self.pose[0],
                    self.pose[1],
                    self.pose[2] + math.radians(dtheta_deg),
                )
                cand = icp_align(scan_points_sensor, map_points, guess)
                if cand[1] > best[1]:
                    best = cand
            pose, fraction, error = best
        self.last_match_fraction = fraction
        self.last_mean_error = error
        if fraction < ICP_MIN_MATCH_FRACTION:
            self.scans_rejected += 1
            return self.pose, False, (
                f"rejected: matched {fraction:.2f} < {ICP_MIN_MATCH_FRACTION}"
            )
        self.pose = pose
        mapped = transform_points(scan_points_sensor, self.pose)
        self.grid.update(self.pose, mapped)
        self.scans_fused += 1
        # Keyframe every 100 fused scans; loop check every 20 scans.
        # The check runs on the scan just fused: it re-anchors the
        # pose to an old keyframe if the rig has come back to a
        # place it visited long ago. It corrects the pose only;
        # the scan itself stays fused at the pre-correction pose
        # (the correction is centimetres, and re-fusing would
        # double-count the scan).
        if self.scans_fused - self._last_keyframe_scan >= LOOP_KEYFRAME_EVERY:
            self._add_keyframe(scan_points_sensor)
        closure = None
        if (
            self.loop_closure_enabled
            and self.scans_fused - self._last_loop_check_scan >= LOOP_CHECK_EVERY
        ):
            self._last_loop_check_scan = self.scans_fused
            closure = self.attempt_loop_closure(scan_points_sensor)
        info = f"matched {fraction:.2f}, mean error {error * 100:.1f} cm"
        if closure is not None:
            info += (
                f"; loop closed vs scan {closure['keyframe_scan_index']}: "
                f"corrected {closure['correction_m'] * 100:.1f} cm, "
                f"{closure['correction_deg']:.1f} deg"
            )
        return self.pose, True, info
