"""Map save/load: persist a built map and reload it later.

A saved map is two files sharing a path prefix:
    <prefix>.npz   log-odds grid, cell size, map size, rig pose,
                   scans fused/rejected, loop closures applied
    <prefix>.png   rendered map image (same image the UI shows:
                   0 = unknown, 128 = free, 255 = occupied)

The .npz is the state; the .png is the human-readable picture of
the same state. Loading restores the grid bit-for-bit (the test
checks exact equality of the log-odds array) so mapping can
continue from where it stopped instead of starting over.

The PNG writer is pure standard library (zlib): no extra
dependency, and it works in headless mode without Pygame.
"""

import os
import struct
import zlib

import numpy as np

from slam import Mapper, OccupancyGrid


def _write_png_grayscale(path, img):
    """Write a 2D uint8 array as a grayscale PNG (colour type 0)."""
    height, width = img.shape
    raw = b"".join(b"\x00" + img[row].tobytes() for row in range(height))

    def chunk(kind, data):
        out = struct.pack(">I", len(data)) + kind + data
        out += struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return out

    header = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = header + chunk(b"IHDR", ihdr)
    png += chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as handle:
        handle.write(png)


def save_map(mapper, path_prefix):
    """Save mapper state to <prefix>.npz + <prefix>.png.

    Returns (npz_path, png_path).
    """
    npz_path = path_prefix + ".npz"
    png_path = path_prefix + ".png"
    np.savez(
        npz_path,
        log_odds=mapper.grid.log_odds,
        cell_size=np.float32(mapper.grid.cell_size),
        size_m=np.float32(mapper.grid.size_m),
        pose=np.array(mapper.pose, dtype=float),
        scans_fused=np.int64(mapper.scans_fused),
        scans_rejected=np.int64(mapper.scans_rejected),
        loop_closures=np.int64(len(mapper.loop_closures)),
    )
    _write_png_grayscale(png_path, mapper.grid.as_image())
    return npz_path, png_path


def load_map(path_prefix):
    """Load a map saved by save_map(). Returns a Mapper.

    Raises FileNotFoundError if <prefix>.npz does not exist.
    """
    npz_path = path_prefix + ".npz"
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"no saved map at {npz_path}")
    data = np.load(npz_path)
    grid = OccupancyGrid(
        cell_size_m=float(data["cell_size"]), size_m=float(data["size_m"])
    )
    grid.log_odds = np.array(data["log_odds"], dtype=np.float32)
    # Trust the saved array, not the recomputed size: if the stored
    # cell size was float32, int() truncation could give 479 cells
    # for a 480x480 array (see OccupancyGrid).
    grid.n = grid.log_odds.shape[0]
    grid.half = grid.n * grid.cell_size / 2.0
    mapper = Mapper()
    mapper.grid = grid
    mapper.pose = (
        float(data["pose"][0]),
        float(data["pose"][1]),
        float(data["pose"][2]),
    )
    mapper.scans_fused = int(data["scans_fused"])
    mapper.scans_rejected = int(data["scans_rejected"])
    # Keyframes are not saved: they describe the run that built this
    # map, and a reloaded map starts a fresh keyframe history from
    # the restored pose. Loop closures already applied stay applied
    # because they are baked into the pose and the grid.
    mapper.keyframes = []
    mapper.loop_closures = []
    mapper._last_keyframe_scan = mapper.scans_fused
    mapper._last_loop_check_scan = mapper.scans_fused
    return mapper
