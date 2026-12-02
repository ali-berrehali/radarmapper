"""Simulated LD19 + RD-03D data for testing without hardware.

The room and the rig motion are fixed and deterministic (seeded),
so a test run is repeatable. The simulator produces exactly the
same data structures the live UDP receiver produces:
- one LiDAR scan: list of (angle_deg, distance_m, intensity)
- one radar frame: list of {"x", "y", "speed"} in the sensor frame

Room (world frame, metres, x right, y up):
- Outer rectangle 10 m x 7 m (walls at x = +/-5, y = +/-3.5).
- One interior wall: vertical segment x = 1.5, y from -3.5 to +0.5
  (a doorway gap above y = 0.5).
- One box obstacle: 1.2 m x 0.8 m centred at (-2.5, 1.5).

Rig motion: the rig drives a rectangular loop through the room at
0.25 m/s, heading along the path, scans at 10 Hz. Total loop is
about 24 m, so a full loop is ~960 scans.

LiDAR model: 360 rays, 1 degree steps, clockwise from forward,
range up to 12 m (LD19 datasheet), Gaussian noise sigma = 0.02 m.
A ray that hits nothing within range returns no point, exactly
like the real sensor (distance 0 is skipped by the sender).

Radar model: two moving targets, reported in the sensor frame with
radial speed, as the RD-03D does (Doppler: only the radial speed
component is measured, and only moving targets are reported).
"""

import math

import numpy as np

SCAN_HZ = 10.0
RIG_SPEED_M_S = 0.25
TURN_RATE_DEG_S = 60.0  # max turn rate; a real rig cannot turn 90 deg in one scan
LD19_MAX_RANGE_M = 12.0
LD19_NOISE_SIGMA_M = 0.02
RADAR_NOISE_SIGMA_M = 0.03
RADAR_NOISE_SIGMA_SPEED = 0.05

# Room walls as segments ((x1, y1), (x2, y2)).
_WALLS = [
    ((-5.0, -3.5), (5.0, -3.5)),   # south
    ((5.0, -3.5), (5.0, 3.5)),    # east
    ((5.0, 3.5), (-5.0, 3.5)),    # north
    ((-5.0, 3.5), (-5.0, -3.5)),  # west
    ((1.5, -3.5), (1.5, 0.5)),    # interior wall (door gap above y=0.5)
    ((-3.1, 1.1), (-1.9, 1.1)),   # box, south edge
    ((-1.9, 1.1), (-1.9, 1.9)),   # box, east edge
    ((-1.9, 1.9), (-3.1, 1.9)),   # box, north edge
    ((-3.1, 1.9), (-3.1, 1.1)),   # box, west edge
]

# Rectangular loop, in order. The first leg runs straight north (+y)
# so the rig's initial heading (0 deg) matches the map frame, which
# is defined by the first scan at pose (0, 0, 0). Without this, the
# map frame and the ground-truth frame would start rotated apart.
_WAYPOINTS = [
    (0.0, 0.0),
    (0.0, 2.5),
    (3.0, 2.5),
    (3.0, -2.0),
    (-3.0, -2.0),
    (-3.0, 2.5),
    (0.0, 2.5),
    (0.0, 0.0),
]


def _ray_segment_distance(origin, direction, seg_a, seg_b):
    """Distance along a ray to a wall segment, or None if no hit."""
    ox, oy = origin
    dx, dy = direction
    ax, ay = seg_a
    bx, by = seg_b
    ex, ey = bx - ax, by - ay
    denom = dx * ey - dy * ex
    if abs(denom) < 1e-9:
        return None
    t = ((ax - ox) * ey - (ay - oy) * ex) / denom
    u = ((ax - ox) * dy - (ay - oy) * dx) / denom
    if t > 0.0 and 0.0 <= u <= 1.0:
        return t
    return None


def _cast_ray(origin, angle_rad):
    """Nearest wall distance along a ray, or None."""
    direction = (math.sin(angle_rad), math.cos(angle_rad))
    best = None
    for seg_a, seg_b in _WALLS:
        dist = _ray_segment_distance(origin, direction, seg_a, seg_b)
        if dist is not None and (best is None or dist < best):
            best = dist
    return best


class RadarTargetSim:
    """One moving target: straight-line motion, bouncing at the walls."""

    def __init__(self, x, y, vx, vy):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy

    def step(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.x > 4.5 or self.x < -4.5:
            self.vx = -self.vx
            self.x = max(-4.5, min(4.5, self.x))
        if self.y > 3.0 or self.y < -3.0:
            self.vy = -self.vy
            self.y = max(-3.0, min(3.0, self.y))


class Simulator:
    """Deterministic rig + sensors. One step() = one 10 Hz scan."""

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.time_s = 0.0
        self.scan_index = 0
        self.waypoint_index = 1  # heading for waypoint 1
        self.pos = np.array(_WAYPOINTS[0], dtype=float)
        self.heading = 0.0  # radians, 0 = +y (north), clockwise positive
        self.radar_targets = [
            RadarTargetSim(-4.0, 0.5, 0.5, 0.0),   # crosses east, 0.5 m/s
            RadarTargetSim(-2.0, -2.5, 0.0, 0.4),  # crosses north, 0.4 m/s
        ]

    @property
    def ground_truth_pose(self):
        return (float(self.pos[0]), float(self.pos[1]), float(self.heading))

    def _move_rig(self, dt):
        target = np.array(_WAYPOINTS[self.waypoint_index], dtype=float)
        to_target = target - self.pos
        dist = float(np.linalg.norm(to_target))
        step = RIG_SPEED_M_S * dt
        if dist <= step:
            self.pos = target
            self.waypoint_index = (self.waypoint_index + 1) % len(_WAYPOINTS)
            target = np.array(_WAYPOINTS[self.waypoint_index], dtype=float)
            to_target = target - self.pos
            dist = float(np.linalg.norm(to_target))
        if dist > 1e-9:
            direction = to_target / dist
            self.pos = self.pos + direction * min(step, dist)
            # Heading: 0 = +y, clockwise positive, so heading = atan2(x, y).
            # Turn gradually (limited turn rate) instead of snapping:
            # a real rig turns over several scans, and an instant 90 deg
            # jump is unrecoverable for scan matching with no odometry.
            desired = math.atan2(float(direction[0]), float(direction[1]))
            diff = (desired - self.heading + math.pi) % (2.0 * math.pi) - math.pi
            max_turn = math.radians(TURN_RATE_DEG_S) * dt
            self.heading += max(-max_turn, min(max_turn, diff))

    def _lidar_scan(self):
        """360 rays, 1 degree steps, clockwise from forward."""
        points = []
        for angle_deg in range(360):
            angle_world = self.heading + math.radians(angle_deg)
            dist = _cast_ray(self.pos, angle_world)
            if dist is None or dist > LD19_MAX_RANGE_M:
                continue
            noisy = dist + float(self.rng.normal(0.0, LD19_NOISE_SIGMA_M))
            if noisy <= 0.05:
                continue
            intensity = 200 if noisy < 6.0 else 120
            points.append((float(angle_deg), float(noisy), intensity))
        return points

    def _radar_frame(self, dt):
        """Targets in the sensor frame, with radial speed."""
        frame = []
        for target in self.radar_targets:
            target.step(dt)
            dx = target.x - self.pos[0]
            dy = target.y - self.pos[1]
            # Sensor frame: forward = +y, right = +x, rotated by heading.
            c, s = math.cos(self.heading), math.sin(self.heading)
            x_s = dx * c - dy * s
            y_s = dx * s + dy * c
            # Radial speed: velocity projected on the line of sight.
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                continue
            radial = (target.vx * dx + target.vy * dy) / dist
            if abs(radial) < 0.05:
                continue  # Doppler radar: near-zero radial speed = invisible
            frame.append(
                {
                    "x": float(x_s + self.rng.normal(0.0, RADAR_NOISE_SIGMA_M)),
                    "y": float(y_s + self.rng.normal(0.0, RADAR_NOISE_SIGMA_M)),
                    "speed": float(radial + self.rng.normal(0.0, RADAR_NOISE_SIGMA_SPEED)),
                }
            )
        return frame

    def step(self):
        """Advance one 10 Hz scan. Returns (lidar_points, radar_frame)."""
        dt = 1.0 / SCAN_HZ
        self._move_rig(dt)
        scan = self._lidar_scan()
        frame = self._radar_frame(dt)
        self.time_s += dt
        self.scan_index += 1
        return scan, frame
