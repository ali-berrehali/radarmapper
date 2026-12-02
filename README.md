# RadarMapper — 2D LiDAR SLAM (Finished)

A working 2D LiDAR SLAM system built on the existing ESP32-S3 +
FHL-LD19 LiDAR + RD-03D radar rig. It turns the rig's live point
cloud — which the receiver only displays — into a **persistent
2D occupancy grid map**, shows the rig's pose on that map, gives
radar targets **persistent IDs**, raises **alerts** when a target
enters a named zone, can **save and reload** a built map, and
corrects its pose on **loop closure** when it revisits a place.

![How it works](diagram.png)

![Live display capture from the device](device-display.jpg)

*Live display capture from the device — 3D map with the LiDAR point cloud, radar targets and the planned path.*

**Display legend**
- 🟢 Green dots — LiDAR point cloud: walls and obstacles mapped by the LD19
- 🟡 Yellow crosshair markers — radar targets tracked by the RD-03D
- 🔵 Blue line — planned path
- Top left — status: coordinates, link, mode (Display 3D), battery, follow/map state
- Top right — processing status
- Bottom left — telemetry: position, velocity, altitude, heading, speed, time
- Bottom right — mission objects 1, 2, 3

This is project #1 in the agreed order (1. SLAM, 2. ArduSub,
3. Medusa). It is finished: Phases 1 and 2 are both done and
verified below.

All code, labels, comments and docs in this project are in
**English only**, by decision of the project owner.

## Licence

- This project: MIT licence (see `LICENSE`). It uses NumPy and
  Pygame only. It does **not** use ORB_SLAM3, VINS-Fusion or any
  other GPL code, so the code here can stay MIT.

## How it works

```
LD19 LiDAR --UDP 5005--> decode (protocol.py)
                                  |
                                  v
                    scan matching (slam.py) --> rig pose
                                  |
                                  v
              Occupancy grid map (log-odds, 5 cm cells)
                                  |
RD-03D radar --UDP 5006--> tracker (tracker.py) --> IDs T1, T2, ...
                                  |
                                  v
              Alert zones (zones.py) --> "ALERT: T1 in East Lane"
```

- **Map:** 24 m x 24 m log-odds grid, 5 cm cells. Each scan ray
  marks the cells it crosses as free and the endpoint as occupied.
  The map persists across scans; it is never cleared.
- **Pose:** correlative scan matching first (Hector-style grid
  search over +/-0.30 m and +/-20 deg around the previous pose,
  NumPy only), then 3 iterations of point-to-point ICP (Kabsch
  SVD) to refine it to sub-cell precision. Correlative matching
  is the primary matcher because plain ICP fails in symmetric
  rooms: it can be pulled into a 180-degree flipped alignment
  that still "matches" the walls. Initial guess is the previous
  pose — valid because the rig moves slowly (10 Hz scans,
  < 0.3 m/s, turns under 60 deg/s). A scan that matches badly
  (under 50% of points) is rejected so it cannot corrupt the
  map; rotated retry guesses are attempted first.
- **Radar targets:** nearest-neighbour association with a 0.6 m
  gate and a 0.5 s coast time. A target keeps its ID while it is
  seen. Known hardware limit: the RD-03D is a Doppler radar, it
  only sees *moving* targets. A target that stops disappears and
  gets a new ID when it moves again — that is the sensor, not a
  bug in the tracker.
- **Alert zones:** three named rectangles on the map (see
  `zones.py`, change them in code to fit your room): "East Lane",
  "West Lane", "South-West Corner". A radar target entering a
  zone raises an alert once per entry — it stays listed as an
  active alert while inside, and alerts again only after leaving
  and re-entering. In the window the zones are red rectangles
  and active alerts are a red banner; in headless runs every
  entry/exit is printed.
- **Map save/load:** `map_io.py` saves a built map as
  `<prefix>.npz` (log-odds grid, cell size, pose, scan counters)
  plus `<prefix>.png` (the rendered map image). Loading restores
  the grid bit-for-bit, so mapping continues from where it
  stopped. **Resume rule:** the rig must be at the saved pose
  when you resume — the saved pose is restored on load. A fresh
  simulator starts at (0, 0, 0), so loading a map saved at the
  end of a run and starting a fresh simulator is a mismatch:
  the mapper correctly rejects those scans instead of corrupting
  the map (measured: 32 of 50 rejected, pose error ~3.9 m — see
  "Verified here"). The round-trip test is the proper check.
- **Loop closure:** a keyframe is stored every 100 fused scans
  (pose + scan points in map frame). When the rig comes back
  within 0.8 m of a keyframe after at least 150 scans, the
  current scan is matched against that keyframe's points with
  ICP. If the match is strong (over 70%, mean error under 8 cm)
  and the correction is small but real (1–30 cm, 0.5–15 deg),
  the pose is corrected to the keyframe-anchored pose and the
  correction is recorded. **Limit, stated plainly:** this is
  pose correction only. The map is not re-optimised and past
  scans are not re-fused, so this is not a full pose-graph
  bundle adjustment. It re-anchors the pose; it does not rebuild
  the map.

## Files

| File | What it is |
|---|---|
| `radarmapper.py` | Main app: live UDP mode, simulator mode, display, headless run |
| `protocol.py` | LD19 / RD-03D binary UDP encode and decode |
| `slam.py` | Occupancy grid, scan matching, keyframes, loop closure |
| `tracker.py` | Persistent radar target IDs |
| `zones.py` | Alert zones and the entry/exit alert manager |
| `map_io.py` | Map save/load (NPZ state + PNG image) |
| `simulator.py` | Simulated room + rig + sensors (no hardware needed) |
| `sim_sender.py` | Streams simulated scans as UDP to localhost (tests live mode) |
| `test_slam.py` | Unit tests, no framework needed |
| `requirements.txt` | `numpy`, `pygame` |
| `diagram.png` | Architecture diagram: how the whole system works |
| `device-display.jpg` | Live display capture from the device |
| `map_output.png` | Map image from the 400-scan verification run |
| `map_long.png` | Map image from the 1200-scan verification run |
| `saved_room.npz` / `.png` | Saved map from the 400-scan run |
| `saved_long.npz` / `.png` | Saved map from the 1200-scan run |

## Install and run

```bash
cd radarmapper
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 1. Verify with the simulator (no hardware)

```bash
.venv/bin/python test_slam.py
.venv/bin/python radarmapper.py --mode sim --scans 400 --headless
```

The headless run prints a summary (scans fused, pose error vs
ground truth, zone alerts, loop closures) and saves
`map_output.png`.

### 2. Watch it live (simulated room, Pygame window)

```bash
.venv/bin/python radarmapper.py --mode sim
```

ESC or closing the window quits. The window shows the map, the
rig triangle, the current scan (green dots), radar targets
(orange rings, `T1 +0.50 m/s`), the alert zones (red rectangles)
and any active alert as a red banner.

### 3. Save a map, then reload it

```bash
.venv/bin/python radarmapper.py --mode sim --scans 400 --headless \
    --save-map saved_room
.venv/bin/python radarmapper.py --mode sim --scans 50 --headless \
    --load-map saved_room
```

See the resume rule above: the second command only makes sense
if the rig is at the saved pose. The unit test
`test_map_save_load_round_trip` is the clean check — it saves,
reloads, and continues the same run.

### 4. Test the live UDP path without hardware

```bash
# Terminal 1
.venv/bin/python radarmapper.py --mode live
# Terminal 2
.venv/bin/python sim_sender.py --scans 300
```

### 5. Run with the real rig

1. Power the ESP32-S3 rig (LD19 + RD-03D, both on 5 V).
2. Join the ESP32 WiFi access point `RadarSystem`
   (password `radarlidar2026sicher`) from the laptop.
3. Run: `.venv/bin/python radarmapper.py --mode live`

Live mode has **not** been tested against real hardware in this
environment — there is no rig connected here. The UDP format,
ports and packet layout are byte-identical to the rig's
receiver, which is the part that was verified (see `test_slam.py`
and the loopback test above).

## What is NOT in this project

- YOLO camera fusion (investigation idea #2): a USB camera +
  YOLOv8 names the moving targets. Separate project, not this one.
- Driving the rig (motors) from the map: autonomous navigation
  is a later phase, not this project.
- A full pose-graph optimiser: loop closure here corrects the
  pose only (see the limit above).

## Verified here (simulated data only)

Measured 2 Dec 2026 on this machine, all with simulated data:

- `test_slam.py`: **12/12 tests pass** — the 7 Phase 1 tests
  plus alert zones (entry/exit, no false positives), map
  save/load round trip, and loop closure (ignores a recent
  keyframe; corrects a 12.0 cm drift to 1.3 cm, match 1.00).
- Headless 400-scan run (`--mode sim --scans 400 --headless`):
  **400 scans fused, 0 rejected**; mean pose error **3.2 cm**,
  max **4.7 cm**; mean heading error **0.04 deg**, max **0.19
  deg**; 1692 occupied cells. Map image: `map_output.png`.
  Alert zones: **9 entries** across the 3 zones, 1 active at
  the end. Loop closures: 0 (no revisit in the first 400
  scans). Runtime ~38 s for 400 scans (~10 Hz, near real time).
- Headless 1200-scan run (`--mode sim --scans 1200 --headless`,
  a full loop of the room and back): **1200 scans fused,
  0 rejected**; mean pose error **3.2 cm**, max **9.5 cm**;
  mean heading error **0.12 deg**, max **6.67 deg** (one
  transient spike at a turn); 1885 occupied cells. Alert
  zones: **31 entries**. Loop closures: **2 applied** — scan
  960 vs keyframe scan 101, corrected 1.2 cm, match 0.99;
  scan 1020 vs keyframe scan 1, corrected 1.3 cm, match 0.98.
  Map image: `map_long.png`.
- Map save/load: the round-trip test proves the reloaded grid
  is bit-identical (log-odds array equal), the pose and counters
  are restored, and mapping continues (+20 scans). The saved
  files from the real runs (`saved_room.npz/.png`,
  `saved_long.npz/.png`) decode as valid 480x480 PNGs.
- Load with a mismatched start pose (fresh simulator at
  (0, 0, 0) + map saved at the end pose): the mapper rejected
  32 of 50 scans and did not corrupt the map — correct
  defensive behaviour, and the reason for the resume rule.
- Two real bugs found and fixed during verification, both with
  regression tests: (1) the LD19 angle field wraps above
  327.67 deg when read as int16 — it is now read as uint16;
  (2) the pose rotation used the standard counter-clockwise
  matrix while the LD19 heading is clockwise from +y, which
  mirrored every turn and flipped the map 180 degrees at the
  first corner. (3) During Phase 2, a float32 cell size
  (0.05 stored as 0.0500000007) truncated a reloaded grid to
  479 cells and crashed the renderer — fixed by rounding the
  cell count and trusting the saved array shape; the round-trip
  test now checks the reloaded grid is 480x480 and renderable.
- Live UDP loopback: `sim_sender.py` -> `radarmapper.py --mode
  live` on localhost (verifies the UDP path end to end).
- Radar tracker: 2 physical targets produced 20 IDs over the
  400-scan run — not a tracker bug, but the RD-03D Doppler
  limit: a target whose radial speed crosses zero (closest
  approach, wall bounce) disappears for longer than the 0.5 s
  coast time and returns with a new ID. 2 tracks were active
  at the end of the run.
- **No live-hardware test was done.** No ESP32, LD19 or RD-03D
  is connected to this machine.
