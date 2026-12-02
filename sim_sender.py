#!/usr/bin/env python3
"""Loopback sender: stream simulated scans as UDP packets to localhost.

Use this to test the live UDP path (``radarmapper.py --mode live``)
without the ESP32 hardware:

    Terminal 1: python3 radarmapper.py --mode live
    Terminal 2: python3 sim_sender.py --scans 300

The sender encodes the simulator output with exactly the same
binary format the ESP32 uses (see protocol.py).
"""

import argparse
import socket
import time

from protocol import LIDAR_PORT, RADAR_PORT, encode_lidar_packet, encode_radar_packet
from simulator import SCAN_HZ, Simulator


def main():
    parser = argparse.ArgumentParser(description="Simulated UDP sender")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--scans", type=int, default=300)
    args = parser.parse_args()

    simulator = Simulator()
    lidar_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    radar_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / SCAN_HZ
    for _ in range(args.scans):
        scan, radar = simulator.step()
        lidar_sock.sendto(encode_lidar_packet(scan), (args.host, LIDAR_PORT))
        radar_sock.sendto(encode_radar_packet(radar), (args.host, RADAR_PORT))
        time.sleep(interval)
    print(f"Sent {args.scans} scans to {args.host}:{LIDAR_PORT}/{RADAR_PORT}.")


if __name__ == "__main__":
    main()
