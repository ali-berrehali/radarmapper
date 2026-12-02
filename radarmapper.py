#!/usr/bin/env python3
"""2D LiDAR SLAM — finished version (Phases 1 + 2).

What it does:
- Reads LD19 LiDAR scans and RD-03D radar frames, either from the
  live ESP32-S3 rig over UDP (ports 5005/5006, same binary format as
  the rig's receiver) or from the built-in simulator.
- Builds a persistent 2D occupancy grid map by scan matching
  (see slam.py). The map never resets: new scans are fused into it.
- Shows the rig pose on the map and tracks radar targets with
  persistent IDs (see tracker.py).
- Alert zones (see zones.py): a radar target entering a named
  zone raises a visible alert in the UI and in headless output.
- Map save/load (see map_io.py): a built map can be saved
  (NPZ state + PNG image) and reloaded to keep mapping.
- Loop closure (see slam.py): revisiting a keyframed place
  re-anchors the pose. Pose correction only, no map rebuild.

Modes:
    python3 radarmapper.py --mode sim --scans 400 --headless
        Simulated room, no window, saves map_output.png and prints
        a verification summary (pose error vs ground truth).
    python3 radarmapper.py --mode sim
        Same, with a live Pygame window. ESC or window close quits.
    python3 radarmapper.py --mode live
        Real hardware: join the ESP32 WiFi access point first
        (see README.md), then run. Untested without hardware.
    python3 radarmapper.py --mode sim --scans 400 --headless \
        --save-map saved_room
        Same as the first mode, plus saves saved_room.npz/.png.
    python3 radarmapper.py --mode sim --scans 50 --headless \
        --load-map saved_room
        Continues mapping from a previously saved map.

All labels, comments and output are in English by design.
"""

import argparse
import math
import os
import queue
import socket
import struct
import sys
import threading
import time

import numpy as np

from map_io import load_map, save_map
from protocol import (
    LIDAR_PORT,
    RADAR_PORT,
    decode_lidar_packet,
    decode_radar_packet,
    encode_lidar_packet,
    encode_radar_packet,
    lidar_points_to_xy,
)
from simulator import SCAN_HZ, Simulator
from slam import Mapper, transform_points
from tracker import RadarTracker
from zones import ZoneAlertManager

MAP_PANEL_PX = 760
WINDOW_W, WINDOW_H = 1000, 800
BG = (12, 14, 12)
TEXT = (170, 210, 170)
ACCENT = (90, 220, 140)
TARGET_COLOR = (255, 160, 40)
ZONE_COLOR = (255, 80, 80)
ALERT_COLOR = (255, 60, 60)


def tracks_to_world(tracks, pose):
    """Radar tracks (sensor frame) -> list of (id, x, y) in map frame."""
    if not tracks:
        return []
    sensor_xy = np.array([[track.x, track.y] for track in tracks])
    world_xy = transform_points(sensor_xy, pose)
    return [
        (track.id, float(world_xy[i][0]), float(world_xy[i][1]))
        for i, track in enumerate(tracks)
    ]


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class UdpReceiver:
    """Live UDP receiver, same ports and format as the rig's sender."""

    def __init__(self, host="0.0.0.0"):
        self.lidar_queue = queue.Queue(maxsize=4)
        self.radar_queue = queue.Queue(maxsize=4)
        self.running = True
        self.lidar_packets = 0
        self.radar_packets = 0
        self._threads = []
        for port, q, decoder, counter in (
            (LIDAR_PORT, self.lidar_queue, decode_lidar_packet, "lidar"),
            (RADAR_PORT, self.radar_queue, decode_radar_packet, "radar"),
        ):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.settimeout(0.2)
            thread = threading.Thread(
                target=self._loop, args=(sock, q, decoder, counter), daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def _loop(self, sock, q, decoder, counter):
        while self.running:
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                items = decoder(data)
            except (struct.error, IndexError):
                continue
            if counter == "lidar":
                self.lidar_packets += 1
            else:
                self.radar_packets += 1
            try:
                q.put_nowait(items)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                q.put_nowait(items)

    def latest(self):
        """Return (scan_points_or_None, radar_targets_or_None)."""
        scan = None
        while True:
            try:
                scan = self.lidar_queue.get_nowait()
            except queue.Empty:
                break
        targets = None
        while True:
            try:
                targets = self.radar_queue.get_nowait()
            except queue.Empty:
                break
        return scan, targets

    def stop(self):
        self.running = False


def render_frame(pygame, mapper, scan_xy_map, tracks, mode_label, stats,
                 zones=None, active_alerts=None):
    """Draw one frame onto a Pygame surface and return it.

    zones: a ZoneAlertManager (or None). active_alerts: list of
    (track_id, zone_name) pairs currently inside a zone.
    """
    surface = pygame.Surface((WINDOW_W, WINDOW_H))
    surface.fill(BG)
    grid = mapper.grid
    img = grid.as_image()  # (n, n) uint8, row 0 = top (y = +half)
    rgb = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    rgb[img == 0] = (18, 20, 18)       # unknown
    rgb[img == 128] = (48, 60, 48)     # free
    rgb[img == 255] = (225, 225, 225)  # occupied
    map_surf = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))
    map_surf = pygame.transform.scale(map_surf, (MAP_PANEL_PX, MAP_PANEL_PX))
    surface.blit(map_surf, (10, 30))

    def world_to_px(x, y):
        px = 10 + (x + grid.half) / grid.size_m * MAP_PANEL_PX
        py = 30 + (grid.half - y) / grid.size_m * MAP_PANEL_PX
        return int(px), int(py)

    # Alert zones: red rectangles + names. A zone with a track
    # inside it is drawn with a thick border.
    active_alerts = active_alerts or []
    alerted_zones = {zone for _, zone in active_alerts}
    if zones is not None:
        zone_font = pygame.font.SysFont("monospace", 13)
        for zone in zones.zones:
            x0, y0 = world_to_px(zone.x_min, zone.y_max)
            x1, y1 = world_to_px(zone.x_max, zone.y_min)
            width = 3 if zone.name in alerted_zones else 1
            pygame.draw.rect(surface, ZONE_COLOR, (x0, y0, x1 - x0, y1 - y0),
                             width)
            label = zone_font.render(zone.name, True, ZONE_COLOR)
            surface.blit(label, (x0 + 3, y0 + 3))

    # Current scan points (green dots).
    for px, py in scan_xy_map:
        sx, sy = world_to_px(px, py)
        if 10 <= sx < 10 + MAP_PANEL_PX and 30 <= sy < 30 + MAP_PANEL_PX:
            pygame.draw.circle(surface, (90, 220, 140), (sx, sy), 2)

    # Rig pose: triangle pointing along the heading.
    rx, ry, heading = mapper.pose
    cx, cy = world_to_px(rx, ry)
    nose = (cx + int(14 * math.sin(heading)), cy - int(14 * math.cos(heading)))
    left = (
        cx + int(9 * math.sin(heading + 2.6)),
        cy - int(9 * math.cos(heading + 2.6)),
    )
    right = (
        cx + int(9 * math.sin(heading - 2.6)),
        cy - int(9 * math.cos(heading - 2.6)),
    )
    pygame.draw.polygon(surface, ACCENT, [nose, left, right])
    pygame.draw.circle(surface, (255, 255, 255), (cx, cy), 3)

    # Radar tracks: orange ring + "T<id>  <speed> m/s".
    font = pygame.font.SysFont("monospace", 14)
    for track in tracks:
        wx, wy = transform_points(
            np.array([[track.x, track.y]]), mapper.pose
        )[0]
        sx, sy = world_to_px(float(wx), float(wy))
        pygame.draw.circle(surface, TARGET_COLOR, (sx, sy), 12, 2)
        pygame.draw.circle(surface, TARGET_COLOR, (sx, sy), 4)
        label = font.render(
            f"T{track.id} {track.speed:+.2f} m/s", True, (255, 190, 100)
        )
        surface.blit(label, (sx + 14, sy - 8))

    # HUD (right panel + top line).
    font_big = pygame.font.SysFont("monospace", 16, bold=True)
    lines = [
        f"Mode: {mode_label}",
        "",
        f"Pose: x={rx:+.2f} m  y={ry:+.2f} m",
        f"Heading: {math.degrees(heading):+.1f} deg",
        "",
        f"Scans fused: {mapper.scans_fused}",
        f"Scans rejected: {mapper.scans_rejected}",
        f"Last match: {mapper.last_match_fraction:.2f}",
        f"Last error: {mapper.last_mean_error * 100:.1f} cm",
        f"Loop closures: {len(mapper.loop_closures)}",
        "",
        f"Occupied cells: {grid.occupied_cells}",
        f"Observed cells: {grid.observed_cells}",
        "",
        f"Radar tracks: {len(tracks)}",
    ]
    for track in tracks:
        lines.append(f"  T{track.id}: {track.distance_m:.2f} m")
    if zones is not None:
        lines.append("")
        lines.append(f"Alert zones: {len(zones.zones)}")
        if active_alerts:
            for track_id, zone_name in active_alerts:
                lines.append(f"  ALERT: T{track_id} in {zone_name}")
        else:
            lines.append("  No active alerts")
    for key, value in stats.items():
        lines.append(f"{key}: {value}")
    x0 = MAP_PANEL_PX + 30
    y0 = 30
    for line in lines:
        color = ALERT_COLOR if line.startswith("  ALERT") else TEXT
        text = font.render(line, True, color)
        surface.blit(text, (x0, y0))
        y0 += 20
    title = font_big.render("2D LiDAR SLAM", True, TEXT)
    surface.blit(title, (10, 8))
    if active_alerts:
        banner = font_big.render(
            "ALERT: " + ", ".join(
                f"T{track_id} in {zone_name}"
                for track_id, zone_name in active_alerts
            ),
            True, ALERT_COLOR,
        )
        surface.blit(banner, (10, WINDOW_H - 24))
    else:
        hint = font.render("ESC to quit", True, (100, 130, 100))
        surface.blit(hint, (WINDOW_W - 110, WINDOW_H - 24))
    return surface


def run_headless(mapper, tracker, simulator, scans, save_png,
                 zones=None, save_map_prefix=None):
    """Run N simulated scans without a window; print a summary."""
    import pygame

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    pos_errors = []
    heading_errors = []
    last_scan_map = np.zeros((0, 2))
    active_alerts = []
    for step in range(scans):
        scan, radar = simulator.step()
        scan_xy = lidar_points_to_xy(scan)
        pose, accepted, _ = mapper.process_scan(scan_xy)
        tracks = tracker.update(radar, timestamp=simulator.time_s)
        last_scan_map = transform_points(scan_xy, pose)
        if zones is not None:
            active_alerts = zones.update(
                tracks_to_world(tracks, pose), mapper.scans_fused
            )
        gx, gy, gh = simulator.ground_truth_pose
        pos_errors.append(math.hypot(pose[0] - gx, pose[1] - gy))
        heading_errors.append(abs(_wrap_angle(pose[2] - gh)))
    tracks = tracker.update([], timestamp=simulator.time_s)
    if zones is not None:
        active_alerts = zones.update(
            tracks_to_world(tracks, mapper.pose), mapper.scans_fused
        )
    frame = render_frame(
        pygame, mapper, last_scan_map, tracks, "SIMULATED (headless)",
        {"Ground truth": "simulated room"},
        zones=zones, active_alerts=active_alerts,
    )
    if save_png:
        pygame.image.save(frame, save_png)
    pos_errors = np.array(pos_errors)
    heading_errors = np.degrees(np.array(heading_errors))
    print(f"scans_processed={scans}")
    print(f"scans_fused={mapper.scans_fused}")
    print(f"scans_rejected={mapper.scans_rejected}")
    print(f"occupied_cells={mapper.grid.occupied_cells}")
    print(f"observed_cells={mapper.grid.observed_cells}")
    print(f"mean_pose_error_m={pos_errors.mean():.3f}")
    print(f"max_pose_error_m={pos_errors.max():.3f}")
    print(f"mean_heading_error_deg={heading_errors.mean():.2f}")
    print(f"max_heading_error_deg={heading_errors.max():.2f}")
    print(f"radar_track_ids_created={tracker.next_id - 1}")
    print(f"radar_tracks_active={len(tracks)}")
    print(f"final_pose=({mapper.pose[0]:.2f}, {mapper.pose[1]:.2f}, "
          f"{math.degrees(mapper.pose[2]):.1f} deg)")
    gx, gy, gh = simulator.ground_truth_pose
    print(f"ground_truth_pose=({gx:.2f}, {gy:.2f}, {math.degrees(gh):.1f} deg)")
    if zones is not None:
        print(f"alert_zones={len(zones.zones)}")
        print(f"alert_entries={zones.entries}")
        for event in zones.events:
            print(f"alert: scan {event['scan']}: "
                  f"T{event['track_id']} {event['event']} {event['zone']}")
        print(f"active_alerts={len(active_alerts)}")
        for track_id, zone_name in active_alerts:
            print(f"active_alert: T{track_id} in {zone_name}")
    print(f"loop_closures={len(mapper.loop_closures)}")
    for closure in mapper.loop_closures:
        print(f"loop_closure: scan {closure['scan_index']} vs keyframe "
              f"scan {closure['keyframe_scan_index']}: "
              f"corrected {closure['correction_m'] * 100:.1f} cm, "
              f"{closure['correction_deg']:.1f} deg "
              f"(match {closure['match_fraction']:.2f})")
    if save_map_prefix:
        npz_path, png_path = save_map(mapper, save_map_prefix)
        print(f"saved_map={npz_path}")
        print(f"saved_map_image={png_path}")
    if save_png:
        print(f"map_image={save_png}")
    pygame.quit()
    return {
        "mean_pose_error_m": float(pos_errors.mean()),
        "max_pose_error_m": float(pos_errors.max()),
        "alert_entries": zones.entries if zones is not None else 0,
        "loop_closures": len(mapper.loop_closures),
    }


def run_display(mapper, tracker, simulator, receiver, mode, max_scans,
                zones=None, save_map_prefix=None):
    """Live Pygame window: simulator or live UDP feed."""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("2D LiDAR SLAM")
    clock = pygame.time.Clock()
    last_scan_map = np.zeros((0, 2))
    tracks = []
    active_alerts = []
    scans_done = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        if max_scans and scans_done >= max_scans:
            running = False
            continue
        scan = None
        radar = None
        if mode == "sim":
            scan, radar = simulator.step()
            scans_done += 1
        else:
            scan, radar = receiver.latest()
            if scan is not None:
                scans_done += 1
        if scan is not None:
            scan_xy = lidar_points_to_xy(scan)
            pose, _, _ = mapper.process_scan(scan_xy)
            last_scan_map = transform_points(scan_xy, pose)
        if radar is not None:
            tracks = tracker.update(radar)
            if zones is not None:
                active_alerts = zones.update(
                    tracks_to_world(tracks, mapper.pose), mapper.scans_fused
                )
        stats = {}
        if mode == "sim":
            stats["Ground truth"] = "simulated room"
        else:
            stats["LiDAR packets"] = str(receiver.lidar_packets)
            stats["Radar packets"] = str(receiver.radar_packets)
        frame = render_frame(
            pygame, mapper, last_scan_map, tracks,
            "SIMULATED" if mode == "sim" else "LIVE - ESP32-S3", stats,
            zones=zones, active_alerts=active_alerts,
        )
        screen.blit(frame, (0, 0))
        pygame.display.flip()
        clock.tick(int(SCAN_HZ))
    if receiver is not None:
        receiver.stop()
    if save_map_prefix:
        save_map(mapper, save_map_prefix)
    pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description="2D LiDAR SLAM")
    parser.add_argument("--mode", choices=["sim", "live"], default="sim")
    parser.add_argument("--scans", type=int, default=0,
                        help="stop after N scans (0 = run until quit)")
    parser.add_argument("--headless", action="store_true",
                        help="no window; simulated run + summary + PNG")
    parser.add_argument("--save-png", default="map_output.png",
                        help="map image path for --headless")
    parser.add_argument("--save-map", default=None,
                        help="save the built map as <prefix>.npz + <prefix>.png")
    parser.add_argument("--load-map", default=None,
                        help="continue mapping from a saved map <prefix>")
    parser.add_argument("--no-zones", action="store_true",
                        help="disable alert zones")
    parser.add_argument("--no-loop-closure", action="store_true",
                        help="disable loop closure")
    args = parser.parse_args(argv)
    np.random.seed(42)  # reproducible ICP subsampling between runs

    if args.load_map:
        mapper = load_map(args.load_map)
        print(f"Loaded map from {args.load_map}.npz "
              f"({mapper.scans_fused} scans fused, "
              f"{mapper.grid.occupied_cells} occupied cells).")
    else:
        mapper = Mapper(loop_closure=not args.no_loop_closure)
    tracker = RadarTracker()
    zones = None if args.no_zones else ZoneAlertManager()
    simulator = Simulator() if args.mode == "sim" else None
    receiver = None
    if args.mode == "live":
        receiver = UdpReceiver()
        print("Listening for UDP on ports 5005 (LiDAR) and 5006 (radar).")
        print("Join the ESP32 WiFi access point first (see README.md).")

    if args.headless:
        if args.mode != "sim":
            print("Headless mode only works with --mode sim (no hardware here).")
            return 2
        scans = args.scans if args.scans > 0 else 400
        run_headless(mapper, tracker, simulator, scans, args.save_png,
                     zones=zones, save_map_prefix=args.save_map)
        return 0
    run_display(mapper, tracker, simulator, receiver, args.mode, args.scans,
                zones=zones, save_map_prefix=args.save_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
