#!/usr/bin/env python3
"""Minimal subscriber for cube_pose.py --pub: prints the live cube pose (use it as a template).

uv run --no-project --with pyzmq python deploy/vision/live/pose_listen.py --endpoint tcp://127.0.0.1:5557
"""

import argparse
import math

import zmq


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--endpoint", default="tcp://127.0.0.1:5557")
  a = p.parse_args()
  sock = zmq.Context.instance().socket(zmq.SUB)
  sock.setsockopt(zmq.SUBSCRIBE, b"")
  sock.setsockopt(zmq.CONFLATE, 1)  # keep only the newest message
  sock.connect(a.endpoint)
  print(f"listening on {a.endpoint}")
  while True:
    m = sock.recv_json()
    if not m["valid"]:
      print(f"t={m['t']:.3f}  cube not tracked")
      continue
    x, y, z = (1000 * v for v in m["pos"])
    print(
      f"t={m['t']:.3f}  frame={m['frame']}  pos=({x:+.1f}, {y:+.1f}, {z:+.1f}) mm  "
      f"yaw_accum={math.degrees(m['yaw_accum']):+.1f} deg  tags={m['tags']}  err={m['reproj_px']:.2f}px"
    )


if __name__ == "__main__":
  main()
