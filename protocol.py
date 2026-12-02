"""Binary UDP protocol for the FHL-LD19 LiDAR and RD-03D radar.

This module implements exactly the wire format used by the ESP32-S3
sender:

LiDAR packets, UDP port 5005
    Byte 0:       point count N (uint8)
    Per point (5 bytes, little-endian):
        uint16 angle,  centidegrees (0.01 degree), 0..35999
               (the ESP32 writes this as int16, so angles above
               327.67 deg wrap negative on the wire; read as uint16)
        uint16 distance, millimetres (0 = invalid measurement, skip)
        uint8  intensity

Radar packets, UDP port 5006
    Byte 0:       target count N (uint8, 0..3)
    Per target (6 bytes, little-endian):
        int16 x,      millimetres, sensor frame (forward = +y, right = +x)
        int16 y,      millimetres
        int16 speed,  millimetres/second (radial speed, Doppler)

Notes on the rig hardware, kept here so the format is not
misread later:
- The LD19 reports angles clockwise from its forward mark. The
  receiver added a fixed ANGLE_OFFSET_DEG = 90 as a mounting
  calibration. This project uses ANGLE_OFFSET_DEG = 0 by default:
  raw angle 0 means "straight ahead". If the sensor is mounted
  rotated, set the offset in ``radarmapper.py`` instead of changing
  this module.
- The RD-03D is a Doppler radar: it only sees moving targets.
  A target that stops moving disappears from the packets. It also
  has no persistent target ID: targets in one frame are unrelated
  to targets in the previous frame. ``tracker.py`` adds the IDs.
- The RD-03D serial frame on the ESP32 uses a sign-bit encoding
  for x/y/speed; the ESP32 already decodes that before sending UDP,
  so the UDP values here are plain signed integers.
"""

import struct

LIDAR_PORT = 5005
RADAR_PORT = 5006

LD19_MAX_RANGE_M = 12.0   # LD19 datasheet range, metres
RD03D_MAX_RANGE_M = 8.0   # RD-03D datasheet range, metres
RD03D_MAX_TARGETS = 3

# Angle is stored as a 16-bit value, 0..35999 centidegrees. The ESP32
# sender writes it with an int16 cast, so angles above 327.67 deg wrap
# to negative values on the wire. The two bytes are identical either
# way, so this module reads/writes the field as uint16 ("H"): the
# value 35999 then decodes back to exactly 359.99 deg instead of
# wrapping to -295.37 deg. Same bytes, correct angle.
_LIDAR_POINT = struct.Struct("<HHB")   # angle centideg, distance mm, intensity
_RADAR_TARGET = struct.Struct("<hhh")  # x mm, y mm, speed mm/s


def decode_lidar_packet(data):
    """Decode one LD19 UDP packet.

    Returns a list of (angle_deg, distance_m, intensity) tuples.
    Malformed trailing bytes are ignored; an empty packet returns [].
    """
    if not data:
        return []
    count = data[0]
    points = []
    offset = 1
    for _ in range(count):
        if offset + _LIDAR_POINT.size > len(data):
            break
        angle_u, dist_mm, intensity = _LIDAR_POINT.unpack_from(data, offset)
        offset += _LIDAR_POINT.size
        if dist_mm == 0:
            continue  # invalid measurement, the LD19 sends 0 for no return
        points.append((angle_u / 100.0, dist_mm / 1000.0, intensity))
    return points


def encode_lidar_packet(points):
    """Encode a list of (angle_deg, distance_m, intensity) into UDP bytes.

    Used by the simulator and the loopback sender. Points beyond the
    255-point packet limit are truncated, matching the ESP32 sender.
    """
    points = list(points)[:255]
    out = bytearray([len(points)])
    for angle_deg, dist_m, intensity in points:
        out += _LIDAR_POINT.pack(
            int(round(angle_deg * 100.0)) % 36000,  # uint16: no wrap error
            max(0, min(65535, int(round(dist_m * 1000.0)))),
            max(0, min(255, int(intensity))),
        )
    return bytes(out)


def decode_radar_packet(data):
    """Decode one RD-03D UDP packet.

    Returns a list of dicts: {"x": m, "y": m, "speed": m/s}.
    """
    if not data:
        return []
    count = data[0]
    targets = []
    offset = 1
    for _ in range(count):
        if offset + _RADAR_TARGET.size > len(data):
            break
        x_mm, y_mm, speed_mm_s = _RADAR_TARGET.unpack_from(data, offset)
        offset += _RADAR_TARGET.size
        targets.append(
            {"x": x_mm / 1000.0, "y": y_mm / 1000.0, "speed": speed_mm_s / 1000.0}
        )
    return targets


def encode_radar_packet(targets):
    """Encode a list of {"x": m, "y": m, "speed": m/s} into UDP bytes."""
    targets = list(targets)[:RD03D_MAX_TARGETS]
    out = bytearray([len(targets)])
    for target in targets:
        out += _RADAR_TARGET.pack(
            int(round(target["x"] * 1000.0)),
            int(round(target["y"] * 1000.0)),
            int(round(target["speed"] * 1000.0)),
        )
    return bytes(out)


def lidar_points_to_xy(points, angle_offset_deg=0.0):
    """Convert (angle_deg, distance_m, intensity) to sensor-frame (x, y).

    Sensor frame: forward = +y, right = +x. Angle is clockwise from
    forward, so x = d * sin(angle), y = d * cos(angle).
    Returns an (N, 2) float array of (x, y) in metres.
    """
    import numpy as np

    if not points:
        return np.zeros((0, 2), dtype=float)
    angles = np.radians(
        np.array([p[0] + angle_offset_deg for p in points], dtype=float)
    )
    dists = np.array([p[1] for p in points], dtype=float)
    return np.column_stack((dists * np.sin(angles), dists * np.cos(angles)))
