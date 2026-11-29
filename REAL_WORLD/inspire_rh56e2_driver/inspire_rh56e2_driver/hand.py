"""RS485 transport and register access for one Inspire RH56E2 hand.

`RH56E2` is the low-level, *unarmed* interface: it can read every register but only
writes the registers in protocol.WRITABLE. Motion goes through `SafeHand`
(safety.py), which adds arming, clipping, rate limiting and fault handling.
"""
from __future__ import annotations

import termios
import threading
import time
from dataclasses import dataclass, field

import serial  # pyserial

from . import protocol as P


@dataclass
class HandState:
    stamp: float
    angle: list[int]          # ANGLE_ACT, hardware DOF order, 0..1000 (1000 = open)
    position: list[int]       # POS_ACT, 0..2000 actuator stroke
    force: list[int]          # FORCE_ACT, grams
    current: list[int]        # CURRENT
    error: list[int]          # ERROR bitfields
    status: list[int]         # STATUS (raw)
    temperature: list[int]    # TEMP, deg C
    faults: dict[str, list[str]] = field(default_factory=dict)

    @property
    def has_fault(self) -> bool:
        return any(self.error)


class RH56E2:
    def __init__(self, port: str = "/dev/ttyUSB0", baud: int = 115200, hand_id: int = 1,
                 timeout_s: float = 0.05, retries: int = 2, log=None):
        self.hand_id = int(hand_id)
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        self.log = log or (lambda msg: None)
        self._lock = threading.Lock()
        self._port, self._baud = port, baud
        self.ser = self._open()
        self.link_lost: str | None = None   # set on serial failure; every later call fails fast
        self.stats = {"tx": 0, "rx_ok": 0, "rx_fail": 0}

    def _open(self):
        # exclusive=True takes an flock on the port: a second driver/node on the same bus
        # fails to open instead of interleaving frames with this one.
        return serial.Serial(self._port, baudrate=self._baud, bytesize=8, parity="N", stopbits=1,
                             timeout=self.timeout_s, write_timeout=self.timeout_s, exclusive=True)

    def close(self):
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- transport
    def _read_exact(self, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            if time.monotonic() > deadline:
                raise P.ProtocolError(f"timeout waiting for {n} bytes (got {len(buf)})")
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf += chunk
        return bytes(buf)

    def _read_frame(self, deadline: float) -> P.Frame:
        # resynchronise on the 0x90 0xEB response header
        prev = None
        while True:
            b = self._read_exact(1, deadline)[0]
            if prev == 0x90 and b == 0xEB:
                break
            prev = b
        hand_id, length = self._read_exact(2, deadline)
        rest = self._read_exact(length + 1, deadline)
        return P.parse_frame(P.RSP_HEADER + bytes((hand_id, length)) + rest)

    def _transact(self, request: bytes, command: int, address: int) -> P.Frame:
        if self.link_lost:
            raise P.ProtocolError(f"serial link lost earlier ({self.link_lost}); reconnect and restart")
        last_err = None
        with self._lock:
            for _ in range(self.retries + 1):
                try:
                    self.ser.reset_input_buffer()
                    self.ser.write(request)
                    self.ser.flush()
                    self.stats["tx"] += 1
                    deadline = time.monotonic() + self.timeout_s
                    while True:
                        frame = self._read_frame(deadline)
                        if (frame.hand_id == self.hand_id and frame.command == command
                                and frame.address == address):
                            self.stats["rx_ok"] += 1
                            return frame
                        self.log(f"ignoring unrelated frame {frame}")
                except P.ProtocolError as exc:
                    self.stats["rx_fail"] += 1
                    last_err = exc
                except (serial.SerialException, OSError, termios.error) as exc:
                    # Link lost (USB unplugged, bridge died). Report it as a communication failure
                    # (callers disarm on feedback loss) instead of crashing. No automatic reopen:
                    # a vanished pty name can be reused by an unrelated terminal. Restart the
                    # node / CLI after reconnecting.
                    self.stats["rx_fail"] += 1
                    self.link_lost = str(exc)
                    try:
                        self.ser.close()
                    except Exception:
                        pass
                    raise P.ProtocolError(f"serial link lost: {exc}") from exc
        raise P.ProtocolError(f"no valid reply from hand {self.hand_id} @ {address}: {last_err}")

    # ---------------------------------------------------------------- registers
    def read_register(self, address: int, nbytes: int) -> bytes:
        frame = self._transact(P.build_read(self.hand_id, address, nbytes), P.CMD_READ, address)
        if len(frame.data) != nbytes:
            raise P.ProtocolError(f"asked {nbytes} bytes at {address}, got {len(frame.data)}")
        return frame.data

    def _write_register(self, address: int, data: bytes) -> None:
        frame = self._transact(P.build_write(self.hand_id, address, data), P.CMD_WRITE, address)
        if frame.data[:1] != b"\x01":
            raise P.ProtocolError(f"hand rejected write at {address}: ack={frame.data.hex()}")

    def read(self, name: str):
        address, nbytes, kind = P.REGISTERS[name]
        data = self.read_register(address, nbytes)
        if kind == "s16x6":
            return P.unpack_s16x6(data)
        if kind == "u8x6":
            return list(data)
        return data[0]

    def write(self, name: str, value) -> None:
        if name not in P.WRITABLE:
            raise PermissionError(f"driver refuses to write {name} (not in WRITABLE)")
        address, nbytes, kind = P.REGISTERS[name]
        if kind == "s16x6":
            data = P.pack_s16x6(value)
        elif kind == "u8":
            data = bytes((int(value) & 0xFF,))
        else:
            raise ValueError(f"cannot write register kind {kind}")
        self._write_register(address, data)

    # ---------------------------------------------------------------- state
    def read_state(self) -> HandState:
        # Two block reads covering only documented registers:
        #   1534..1557 POS_ACT + ANGLE_ACT ; 1582..1623 FORCE_ACT CURRENT ERROR STATUS TEMP
        a = self.read_register(1534, 24)
        b = self.read_register(1582, 42)
        error = list(b[24:30])
        return HandState(
            stamp=time.time(),
            position=P.unpack_s16x6(a[0:12]),
            angle=P.unpack_s16x6(a[12:24]),
            force=P.unpack_s16x6(b[0:12]),
            current=P.unpack_s16x6(b[12:24]),
            error=error,
            status=list(b[30:36]),
            temperature=list(b[36:42]),
            faults={P.HW_DOF[i]: P.decode_errors(e) for i, e in enumerate(error) if e},
        )

    def read_tactile(self, name: str) -> list[int]:
        """All taxels of one tactile patch (P.TACTILE), read in <=240-byte chunks (read-only)."""
        address, _ = P.TACTILE[name]
        total = P.tactile_nbytes(name)
        data = bytearray()
        while len(data) < total:
            n = min(240, total - len(data))
            data += self.read_register(address + len(data), n)
        return P.unpack_u16(bytes(data))

    def read_angles(self) -> list[int]:
        return self.read("ANGLE_ACT")

    def ping(self) -> bool:
        try:
            self.read("ANGLE_ACT")
            return True
        except P.ProtocolError:
            return False
