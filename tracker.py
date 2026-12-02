"""Persistent IDs for RD-03D radar targets.

The RD-03D reports up to 3 moving targets per frame with NO ID:
targets in one frame are unrelated to targets in the previous frame.
This tracker links detections across frames by nearest neighbour
(in the sensor frame, which is what the radar reports) and gives
each track a stable integer ID while it is seen.

Rules:
- A detection within GATE_M of a track's last position joins it.
- A track with no detection is kept ("coasting") for COAST_SECONDS,
  because the Doppler radar drops a target for a frame or two when
  its radial speed is near zero. After that it is dropped.
- A detection with no nearby track starts a new track with a new ID.
- Tracked targets also carry a smoothed speed (exponential average).

Known hardware limit, not a bug in this code: the RD-03D only sees
MOVING targets. A target that stops moving disappears from the
packets entirely, so its track is dropped after the coast time and
it gets a NEW ID if it starts moving again.
"""

import math
import time

GATE_M = 0.6            # max jump between frames to keep the same ID
COAST_SECONDS = 0.5     # keep a lost track this long (matches RADAR_HOLD)
SPEED_SMOOTHING = 0.5   # exponential average factor for displayed speed


class Track:
    def __init__(self, track_id, x, y, speed, timestamp):
        self.id = track_id
        self.x = x
        self.y = y
        self.speed = speed
        self.last_seen = timestamp
        self.age_frames = 1
        self.missed_frames = 0

    @property
    def distance_m(self):
        return math.hypot(self.x, self.y)

    def as_dict(self):
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "speed": self.speed,
            "distance_m": self.distance_m,
            "age_frames": self.age_frames,
            "missed_frames": self.missed_frames,
        }


class RadarTracker:
    def __init__(self, gate_m=GATE_M, coast_seconds=COAST_SECONDS):
        self.gate_m = gate_m
        self.coast_seconds = coast_seconds
        self.tracks = {}  # id -> Track
        self.next_id = 1
        self.id_switches = 0  # diagnostic counter, see README

    def update(self, detections, timestamp=None):
        """Feed one frame of detections (list of {"x","y","speed"}).

        Returns the list of live Track objects after the update.
        """
        now = time.time() if timestamp is None else timestamp
        used_tracks = set()
        for det in detections:
            best_id = None
            best_dist = self.gate_m
            for track_id, track in self.tracks.items():
                if track_id in used_tracks:
                    continue
                dist = math.hypot(det["x"] - track.x, det["y"] - track.y)
                if dist < best_dist:
                    best_dist = dist
                    best_id = track_id
            if best_id is not None:
                track = self.tracks[best_id]
                track.x = det["x"]
                track.y = det["y"]
                track.speed = (
                    SPEED_SMOOTHING * det["speed"]
                    + (1.0 - SPEED_SMOOTHING) * track.speed
                )
                track.last_seen = now
                track.age_frames += 1
                track.missed_frames = 0
                used_tracks.add(best_id)
            else:
                track = Track(self.next_id, det["x"], det["y"], det["speed"], now)
                self.tracks[self.next_id] = track
                used_tracks.add(self.next_id)
                self.next_id += 1
        # Age out tracks that have coasted too long.
        for track_id in list(self.tracks):
            track = self.tracks[track_id]
            if track_id not in used_tracks:
                track.missed_frames += 1
                if now - track.last_seen > self.coast_seconds:
                    del self.tracks[track_id]
        return list(self.tracks.values())

    def active_ids(self):
        return sorted(self.tracks.keys())
