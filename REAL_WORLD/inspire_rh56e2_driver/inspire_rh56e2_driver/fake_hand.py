"""Software RH56E2 that speaks the RS485 register protocol over a pseudo-terminal.

For testing the driver, CLI and ROS node without hardware:

    python -m inspire_rh56e2_driver.fake_hand          # prints the pty path to use as --port

Dynamics: each DOF moves toward ANGLE_SET at a speed set by SPEED_SET
(1000 -> full 0..1000 stroke in 0.6 s), as described in the manual.
"""
from __future__ import annotations

import os
import pty
import select
import struct
import threading
import time
import tty

from . import protocol as P


class FakeHand:
    def __init__(self, hand_id: int = 1):
        self.hand_id = hand_id
        self.mem = bytearray(6000)
        self._set("ANGLE_ACT", [1000] * 6)
        self._set("ANGLE_SET", [1000] * 6)
        self._set("SPEED_SET", [1000] * 6)
        self._set("FORCE_SET", [1000] * 6)
        self._set("POS_ACT", [0] * 6)
        self.mem[1618:1624] = bytes([32] * 6)       # temperature
        self.mem[1000] = hand_id
        self._pos = [1000.0] * 6
        self._t = time.monotonic()
        self.inject_error: dict[int, int] = {}      # dof index -> error bits (for tests)
        self.writes: list[tuple[int, bytes]] = []   # log of (address, data)
        # simulated object: None, or {"palm": bool, "contact": [6 raw angles or None]} in HW DOF order.
        # A finger touching the object gets tactile signal and cannot close past contact-15.
        self.object = None
        self.tactile_noise = 10
        self.master, slave = pty.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self._slave = slave
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _get(self, name):
        a, n, kind = P.REGISTERS[name]
        return list(struct.unpack("<6h", self.mem[a:a + 12]))

    def _set(self, name, values):
        a, n, kind = P.REGISTERS[name]
        self.mem[a:a + 12] = struct.pack("<6h", *[int(v) for v in values])

    def _step(self):
        now = time.monotonic()
        dt, self._t = now - self._t, now
        target = self._get("ANGLE_SET")
        speed = self._get("SPEED_SET")
        for i in range(6):
            if target[i] < 0:
                continue
            v = max(speed[i], 0) / 0.6  # raw units per second
            d = target[i] - self._pos[i]
            self._pos[i] += max(-v * dt, min(v * dt, d))
            c = self._contact(i)
            if c is not None and self._pos[i] < c - 15:
                self._pos[i] = c - 15  # rigid object blocks the finger
        self._set("ANGLE_ACT", [round(p) for p in self._pos])
        self._set("POS_ACT", [round(2 * (1000 - p)) for p in self._pos])
        force = [0] * 6
        for i in range(6):
            c = self._contact(i)
            if c is not None and self._pos[i] <= c:
                force[i] = int(20 * (c - self._pos[i]))  # grams, grows with squeeze
        self._set("FORCE_ACT", force)
        self._update_tactile()
        for i in range(6):
            self.mem[1606 + i] = self.inject_error.get(i, 0)
        if self.mem[1004] == 1:  # CLEAR_ERROR
            self.inject_error.clear()
            self.mem[1004] = 0

    def _contact(self, i):
        if not self.object:
            return None
        return self.object.get("contact", [None] * 6)[i]

    def _write_patch(self, name, value_fn):
        addr, regions = P.TACTILE[name]
        n = sum(k for _, k in regions)
        vals = [max(0, min(4095, value_fn(j))) for j in range(n)]
        self.mem[addr:addr + 2 * n] = struct.pack(f"<{n}H", *vals)

    def _update_tactile(self):
        import random
        noise = lambda j: random.randint(0, self.tactile_noise) if j % 17 == 0 else 0
        palm_on = bool(self.object and self.object.get("palm"))
        self._write_patch("palm", lambda j: (600 if palm_on and 30 <= j < 60 else 0) + noise(j))
        for i, dof in enumerate(P.HW_DOF):
            patch = P.TACTILE_OF_DOF.get(dof)
            if not patch:
                continue
            c = self._contact(i)
            touching = c is not None and self._pos[i] <= c + 5 and self.object.get("tactile", True)
            self._write_patch(patch, lambda j: (700 if touching and 110 <= j < 130 else 0) + noise(j))

    def _reply(self, cmd, addr, data):
        body = bytes((self.hand_id, len(data) + 3, cmd, addr & 0xFF, addr >> 8)) + data
        os.write(self.master, P.RSP_HEADER + body + bytes((P.checksum(body),)))

    def _handle(self, frame: P.Frame):
        if frame.hand_id != self.hand_id:
            return  # a real bus: other IDs stay silent
        self._step()
        if frame.command == P.CMD_READ:
            n = frame.data[0]
            self._reply(P.CMD_READ, frame.address, bytes(self.mem[frame.address:frame.address + n]))
        elif frame.command == P.CMD_WRITE:
            self.mem[frame.address:frame.address + len(frame.data)] = frame.data
            self.writes.append((frame.address, bytes(frame.data)))
            self._reply(P.CMD_WRITE, frame.address, b"\x01")

    def _run(self):
        buf = bytearray()
        while not self._stop.is_set():
            r, _, _ = select.select([self.master], [], [], 0.05)
            if not r:
                continue
            try:
                buf += os.read(self.master, 4096)
            except OSError:
                return
            while True:
                i = buf.find(P.REQ_HEADER)
                if i < 0:
                    del buf[:-1]  # keep a possible trailing 0xEB
                    break
                del buf[:i]
                if len(buf) < 4 or len(buf) < 4 + buf[3] + 1:
                    break
                n = 4 + buf[3] + 1
                raw, buf = bytes(buf[:n]), buf[n:]
                try:
                    self._handle(P.parse_frame(raw, header=P.REQ_HEADER))
                except P.ProtocolError:
                    pass  # real hand ignores bad frames

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)
        os.close(self.master)
        os.close(self._slave)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fake RH56E2 on a pty")
    ap.add_argument("--hand-id", type=int, default=1)
    ap.add_argument("--link", default=None, help="also create a symlink (e.g. /tmp/ttyFAKEHAND)")
    args = ap.parse_args()
    fh = FakeHand(args.hand_id).start()
    port = fh.port
    if args.link:
        if os.path.islink(args.link):
            os.unlink(args.link)
        os.symlink(fh.port, args.link)
        port = args.link
    print(f"Fake RH56E2 (id {args.hand_id}) on {port}  (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        fh.stop()
