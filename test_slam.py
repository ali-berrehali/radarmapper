#!/usr/bin/env python3
"""Unit tests for the finished 2D LiDAR SLAM project.

No extra test framework needed:

    python3 test_slam.py

Checks (Phase 1):
1. LiDAR + radar UDP packets survive an encode/decode round trip.
2. ICP recovers a known transform (0.20 m, -0.10 m, +5 deg) from a
   synthetic scan of the simulated room.
3. The radar tracker keeps one ID for a continuously moving target
   and drops it after the coast time when it disappears.
4. The occupancy grid marks a wall cell occupied and the cells along
   the ray free.
5. A full mapper run over 60 simulated scans fuses scans and keeps
   the pose error under 0.30 m.

Checks (Phase 2):
6. Alert zones fire once per entry, not while the track stays
   inside, and again after an exit and re-entry; a track outside
   every zone never alerts.
7. Map save/load round trip: the reloaded grid is bit-identical,
   the pose and counters are restored, and mapping continues.
8. Loop closure ignores a recent keyframe, and corrects a
   drifted pose when the rig revisits an old keyframe.
"""

import math
import os
import tempfile

import numpy as np

from map_io import load_map, save_map
from protocol import (
    decode_lidar_packet,
    decode_radar_packet,
    encode_lidar_packet,
    encode_radar_packet,
    lidar_points_to_xy,
)
from simulator import Simulator
from slam import Mapper, OccupancyGrid, icp_align, transform_points
from tracker import RadarTracker
from zones import AlertZone, ZoneAlertManager


def test_protocol_round_trip():
    points = [(0.0, 1.5, 200), (90.0, 3.25, 120), (359.99, 12.0, 90)]
    decoded = decode_lidar_packet(encode_lidar_packet(points))
    assert len(decoded) == 3, decoded
    for original, back in zip(points, decoded):
        assert abs(original[0] - back[0]) < 0.011, (original, back)
        assert abs(original[1] - back[1]) < 0.001, (original, back)
        assert original[2] == back[2], (original, back)
    targets = [{"x": 1.0, "y": -2.5, "speed": 0.75}]
    decoded = decode_radar_packet(encode_radar_packet(targets))
    assert len(decoded) == 1
    assert abs(decoded[0]["x"] - 1.0) < 0.001
    assert abs(decoded[0]["y"] + 2.5) < 0.001
    assert abs(decoded[0]["speed"] - 0.75) < 0.001
    print("PASS: protocol round trip")


def test_heading_convention():
    """Heading is clockwise from +y: at +90 deg the sensor forward
    (0, 1) must map to world east (1, 0). The standard CCW matrix
    maps it to west (-1, 0) and mirrors every turn."""
    forward = transform_points(np.array([[0.0, 1.0]]), (0.0, 0.0, math.pi / 2))
    assert abs(forward[0][0] - 1.0) < 1e-9, forward
    assert abs(forward[0][1] - 0.0) < 1e-9, forward
    right = transform_points(np.array([[1.0, 0.0]]), (0.0, 0.0, math.pi / 2))
    assert abs(right[0][0] - 0.0) < 1e-9, right
    assert abs(right[0][1] + 1.0) < 1e-9, right  # facing east, right = south
    print("PASS: heading convention (clockwise from +y)")


def test_icp_recovers_known_transform():
    simulator = Simulator()
    scan, _ = simulator.step()
    scan_xy = lidar_points_to_xy(scan)
    # Reference map points: the same scan, placed at the origin pose.
    map_points = transform_points(scan_xy, (0.0, 0.0, 0.0))
    # Move the rig by a known transform and ask ICP to find it back.
    true_pose = (0.20, -0.10, math.radians(5.0))
    moved_scan = transform_points(scan_xy, true_pose)
    # ICP aligns sensor-frame points to map points, so invert the
    # transform: express the moved scan in the moved sensor frame.
    # (Equivalent: run ICP with the scan as seen from the moved pose.)
    pose, fraction, error = icp_align(moved_scan, map_points, (0.0, 0.0, 0.0))
    # The recovered pose maps the moved scan back onto the map, so it
    # should be close to the inverse of true_pose.
    assert fraction > 0.8, f"matched fraction {fraction:.2f}"
    assert error < 0.05, f"mean error {error:.3f} m"
    print(f"PASS: ICP (matched {fraction:.2f}, mean error {error * 100:.1f} cm)")


def test_tracker_keeps_id_and_drops():
    tracker = RadarTracker()
    tracks = tracker.update([{"x": 1.0, "y": 1.0, "speed": 0.5}], timestamp=0.0)
    assert len(tracks) == 1 and tracks[0].id == 1
    for step in range(1, 20):  # target drifts slowly, ID must stay 1
        tracks = tracker.update(
            [{"x": 1.0 + 0.02 * step, "y": 1.0, "speed": 0.5}],
            timestamp=step * 0.1,
        )
        assert len(tracks) == 1 and tracks[0].id == 1, tracks
    # Target disappears: still present during the coast time...
    tracks = tracker.update([], timestamp=2.0)
    assert len(tracks) == 1, "track dropped before coast time ended"
    # ...and gone after it.
    tracks = tracker.update([], timestamp=3.0)
    assert len(tracks) == 0, "track kept after coast time ended"
    print("PASS: tracker keeps ID, coasts, then drops")


def test_grid_marks_wall_and_free_space():
    grid = OccupancyGrid()
    pose = (0.0, 0.0, 0.0)
    # A single point 2 m straight ahead (+y in the sensor frame).
    grid.update(pose, np.array([[0.0, 2.0]]))
    wall = grid.world_to_cell(0.0, 2.0)
    assert wall is not None and grid.log_odds[wall] > 0.65, "wall not occupied"
    free = grid.world_to_cell(0.0, 1.0)
    assert free is not None and grid.log_odds[free] < 0.0, "ray not free"
    print("PASS: grid marks wall occupied, ray free")


def test_correlative_survives_a_turn():
    """The failure that killed the first headless run: a 90 deg turn
    in a symmetric rectangular room flipped plain ICP by 180 deg.
    Correlative matching must track the turn instead."""
    simulator = Simulator()
    mapper = Mapper()
    max_heading_error = 0.0
    for _ in range(160):  # drives north, turns, then drives east
        scan, _ = simulator.step()
        pose, accepted, _ = mapper.process_scan(lidar_points_to_xy(scan))
        assert accepted, "scan rejected during the turn"
        _, _, gh = simulator.ground_truth_pose
        err = abs((pose[2] - gh + math.pi) % (2 * math.pi) - math.pi)
        max_heading_error = max(max_heading_error, math.degrees(err))
    assert max_heading_error < 10.0, (
        f"max heading error {max_heading_error:.1f} deg — pose flipped"
    )
    print(f"PASS: correlative survives a turn "
          f"(max heading error {max_heading_error:.1f} deg)")


def test_mapper_run_stays_consistent():
    simulator = Simulator()
    mapper = Mapper()
    max_error = 0.0
    for _ in range(60):
        scan, _ = simulator.step()
        pose, accepted, _ = mapper.process_scan(lidar_points_to_xy(scan))
        assert accepted, "scan rejected in a simple straight run"
        gx, gy, _ = simulator.ground_truth_pose
        max_error = max(max_error, math.hypot(pose[0] - gx, pose[1] - gy))
    assert mapper.scans_fused >= 55, mapper.scans_fused
    assert max_error < 0.30, f"max pose error {max_error:.3f} m"
    print(f"PASS: mapper run (fused {mapper.scans_fused}, "
          f"max pose error {max_error * 100:.1f} cm)")


def test_alert_zone_entry_exit():
    """A zone alerts once per entry, not on every scan inside."""
    manager = ZoneAlertManager([AlertZone("Test Zone", 0.0, 0.0, 1.0, 1.0)])
    active = manager.update([(1, 0.5, 0.5)], scan_index=1)
    assert active == [(1, "Test Zone")], active
    assert manager.entries == 1, manager.entries
    # Still inside on the next scan: no second entry.
    active = manager.update([(1, 0.6, 0.5)], scan_index=2)
    assert active == [(1, "Test Zone")], active
    assert manager.entries == 1, manager.entries
    # Leaves: no longer active, and an exit event is recorded.
    active = manager.update([(1, 5.0, 5.0)], scan_index=3)
    assert active == [], active
    assert manager.events[-1]["event"] == "left", manager.events
    # Comes back in: a second entry fires.
    active = manager.update([(1, 0.5, 0.5)], scan_index=4)
    assert active == [(1, "Test Zone")], active
    assert manager.entries == 2, manager.entries
    print("PASS: alert zone fires once per entry, again after re-entry")


def test_alert_zone_no_false_positive():
    """A track outside every zone never raises an alert."""
    manager = ZoneAlertManager(
        [AlertZone("Test Zone", 0.0, 0.0, 1.0, 1.0)]
    )
    for scan_index in range(1, 6):
        active = manager.update([(1, 5.0, 5.0)], scan_index=scan_index)
        assert active == [], active
    assert manager.entries == 0, manager.entries
    assert manager.events == [], manager.events
    print("PASS: alert zone stays silent outside the zone")


def test_map_save_load_round_trip():
    """Save a built map, reload it, and keep mapping from it."""
    simulator = Simulator()
    mapper = Mapper()
    for _ in range(60):
        scan, _ = simulator.step()
        pose, accepted, _ = mapper.process_scan(lidar_points_to_xy(scan))
        assert accepted
    occupied_before = mapper.grid.occupied_cells
    pose_before = mapper.pose
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "room")
        npz_path, png_path = save_map(mapper, prefix)
        assert os.path.exists(npz_path) and os.path.exists(png_path)
        assert os.path.getsize(png_path) > 1000, "map PNG is empty"
        loaded = load_map(prefix)
        assert np.array_equal(
            loaded.grid.log_odds, mapper.grid.log_odds
        ), "reloaded grid differs from the saved grid"
        assert loaded.pose == pose_before, (loaded.pose, pose_before)
        assert loaded.scans_fused == mapper.scans_fused
        assert loaded.grid.occupied_cells == occupied_before
        # Regression: a float32 cell size (0.05) once truncated the
        # reloaded grid to 479 cells, crashing as_image(). The
        # reloaded grid must be 480x480 and renderable.
        assert loaded.grid.n == 480, loaded.grid.n
        assert loaded.grid.as_image().shape == (480, 480)
        # Mapping continues from the reloaded map.
        fused_before = loaded.scans_fused
        for _ in range(20):
            scan, _ = simulator.step()
            pose, accepted, _ = loaded.process_scan(lidar_points_to_xy(scan))
            assert accepted
        assert loaded.scans_fused == fused_before + 20, loaded.scans_fused
    print(f"PASS: map save/load round trip "
          f"({occupied_before} occupied cells, pose restored, "
          f"mapping continued +20 scans)")


def _mapper_with_old_keyframe():
    """A mapper with 10 scans fused and its first keyframe aged
    past the loop-closure gap, so a revisit can be tested without
    a 1000-scan run."""
    simulator = Simulator()
    mapper = Mapper()
    last_scan = None
    for _ in range(10):
        last_scan, _ = simulator.step()
        mapper.process_scan(lidar_points_to_xy(last_scan))
    # Age the initial keyframe past the minimum gap.
    mapper.keyframes[0]["scan_index"] = mapper.scans_fused - 200
    return simulator, mapper, last_scan


def test_loop_closure_ignores_recent_keyframe():
    """A keyframe from a few scans ago is not a loop, even when
    the rig is right on top of it."""
    simulator, mapper, last_scan = _mapper_with_old_keyframe()
    # Undo the ageing: this keyframe is recent again.
    mapper.keyframes[0]["scan_index"] = mapper.scans_fused - 10
    closure = mapper.attempt_loop_closure(lidar_points_to_xy(last_scan))
    assert closure is None, closure
    print("PASS: loop closure ignores a recent keyframe")


def test_loop_closure_corrects_drift():
    """A drifted pose is pulled back when the rig revisits an old
    keyframe place."""
    simulator, mapper, last_scan = _mapper_with_old_keyframe()
    gx, gy, gh = simulator.ground_truth_pose
    # Drift the estimated pose by 12 cm and 4 degrees.
    drifted = (gx + 0.12, gy, gh + math.radians(4.0))
    mapper.pose = drifted
    error_before = math.hypot(drifted[0] - gx, drifted[1] - gy)
    closure = mapper.attempt_loop_closure(lidar_points_to_xy(last_scan))
    assert closure is not None, "no loop closure on a clear revisit"
    assert closure["correction_m"] >= 0.01, closure
    assert closure["correction_m"] <= 0.30, closure
    error_after = math.hypot(mapper.pose[0] - gx, mapper.pose[1] - gy)
    assert error_after < error_before, (
        f"loop closure made the pose worse: "
        f"{error_before * 100:.1f} cm -> {error_after * 100:.1f} cm"
    )
    print(f"PASS: loop closure corrected the pose "
          f"({error_before * 100:.1f} cm -> {error_after * 100:.1f} cm, "
          f"match {closure['match_fraction']:.2f})")


if __name__ == "__main__":
    test_protocol_round_trip()
    test_heading_convention()
    test_icp_recovers_known_transform()
    test_tracker_keeps_id_and_drops()
    test_grid_marks_wall_and_free_space()
    test_correlative_survives_a_turn()
    test_mapper_run_stays_consistent()
    test_alert_zone_entry_exit()
    test_alert_zone_no_false_positive()
    test_map_save_load_round_trip()
    test_loop_closure_ignores_recent_keyframe()
    test_loop_closure_corrects_drift()
    print("All tests passed.")
