"""Alert zones: named rectangles on the map.

A radar target (in world/map coordinates) entering a zone raises an
alert. Alerts fire once per entry: while a track stays inside a
zone it is listed as an active alert, and a new entry alert is only
raised after the track has left the zone and comes back in.

Zones are defined in world coordinates (metres, same frame as the
map). The defaults cover places the simulated radar targets cross:
"East Lane" and "West Lane" are crossed by the two moving targets,
"South-West Corner" is crossed by the northbound target at the
start of its run. A zone nobody enters simply never alerts, which
is the correct behaviour, not a bug.
"""


class AlertZone:
    """One rectangular zone, in world coordinates (metres)."""

    def __init__(self, name, x_min, y_min, x_max, y_max):
        self.name = name
        self.x_min = min(x_min, x_max)
        self.x_max = max(x_min, x_max)
        self.y_min = min(y_min, y_max)
        self.y_max = max(y_min, y_max)

    def contains(self, x, y):
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def as_dict(self):
        return {
            "name": self.name,
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
        }


DEFAULT_ZONES = [
    AlertZone("East Lane", 2.0, 0.0, 4.0, 1.0),
    AlertZone("West Lane", -2.5, 1.0, -1.5, 2.5),
    AlertZone("South-West Corner", -2.5, -3.0, -1.5, -2.0),
]


class ZoneAlertManager:
    """Tracks which radar tracks are inside which zones.

    Feed it the tracks in world coordinates once per scan with
    update(). It returns the list of active alerts as
    (track_id, zone_name) pairs, and records every entry/exit in
    self.events. self.entries counts entries only.
    """

    def __init__(self, zones=None):
        self.zones = list(zones if zones is not None else DEFAULT_ZONES)
        self.active = {}  # (track_id, zone_name) -> entry scan_index
        self.events = []  # {"scan", "track_id", "zone", "event"}
        self.entries = 0

    def update(self, tracks_world, scan_index):
        """tracks_world: list of (track_id, x, y) in world coordinates.

        Returns the active alerts as a sorted list of
        (track_id, zone_name) pairs.
        """
        current = set()
        for track_id, x, y in tracks_world:
            for zone in self.zones:
                if zone.contains(x, y):
                    key = (track_id, zone.name)
                    current.add(key)
                    if key not in self.active:
                        self.active[key] = scan_index
                        self.events.append(
                            {
                                "scan": scan_index,
                                "track_id": track_id,
                                "zone": zone.name,
                                "event": "entered",
                            }
                        )
                        self.entries += 1
        for key in list(self.active):
            if key not in current:
                del self.active[key]
                self.events.append(
                    {
                        "scan": scan_index,
                        "track_id": key[0],
                        "zone": key[1],
                        "event": "left",
                    }
                )
        return sorted(self.active.keys())

    def active_alerts(self):
        """Active alerts as a sorted list of (track_id, zone_name)."""
        return sorted(self.active.keys())
