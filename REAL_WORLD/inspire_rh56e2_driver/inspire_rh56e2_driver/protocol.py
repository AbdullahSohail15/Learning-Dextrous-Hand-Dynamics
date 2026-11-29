"""Inspire RH56 RS485 register protocol (frame building / parsing only, no I/O).

Source: Inspire-Robots "The Dexterous Hand RH56DFTP User Manual" (PRJ-02-TS-U-010),
section 2.2 "Register reading/writing of RS485" and 2.6 "Register description",
distributed as the RH56E2 user manual.

Link: 115200 bps, 8 data bits, 1 stop bit, no parity (default; REDU_RATIO changes it).

Read request : EB 90 | ID | 0x04 | 0x11 | ADDR_L | ADDR_H | NBYTES | CHK
Read reply   : 90 EB | ID | NBYTES+3 | 0x11 | ADDR_L | ADDR_H | DATA... | CHK
Write request: EB 90 | ID | NBYTES+3 | 0x12 | ADDR_L | ADDR_H | DATA... | CHK
Write reply  : 90 EB | ID | 0x04 | 0x12 | ADDR_L | ADDR_H | 0x01 | CHK
CHK = low byte of the sum of every byte after the 2-byte header.
Multi-byte values are little-endian; 6-DOF groups are signed 16-bit shorts.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

REQ_HEADER = b"\xEB\x90"
RSP_HEADER = b"\x90\xEB"
CMD_READ = 0x11
CMD_WRITE = 0x12

# Hardware DOF order used by every 6-element register group.
HW_DOF = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotation")

# name: (address, length_bytes, kind) ; kind: "u8" single byte, "s16x6" 6 shorts, "u8x6" 6 bytes
REGISTERS = {
    "HAND_ID": (1000, 1, "u8"),
    "REDU_RATIO": (1002, 1, "u8"),          # baud: 0=115200 1=57600 2=19200 3=921600
    "CLEAR_ERROR": (1004, 1, "u8"),
    "SAVE": (1005, 1, "u8"),
    "RESET_PARA": (1006, 1, "u8"),
    "GESTURE_FORCE_CLB": (1009, 1, "u8"),
    "DEFAULT_SPEED_SET": (1032, 12, "s16x6"),
    "DEFAULT_FORCE_SET": (1044, 12, "s16x6"),
    "POS_SET": (1474, 12, "s16x6"),
    "ANGLE_SET": (1486, 12, "s16x6"),      # -1 (no action) or 0..1000 ; 1000 = open, 0 = closed
    "FORCE_SET": (1498, 12, "s16x6"),      # 0..3000 (grams at fingertip)
    "SPEED_SET": (1522, 12, "s16x6"),      # 0..1000 (1000 = full range in ~600 ms unloaded)
    "POS_ACT": (1534, 12, "s16x6"),        # 0..2000 actuator stroke
    "ANGLE_ACT": (1546, 12, "s16x6"),      # 0..1000
    "FORCE_ACT": (1582, 12, "s16x6"),      # grams
    "CURRENT": (1594, 12, "s16x6"),
    "ERROR": (1606, 6, "u8x6"),
    "STATUS": (1612, 6, "u8x6"),
    "TEMP": (1618, 6, "u8x6"),             # deg C
}

# Registers this driver will ever write. Everything else (HAND_ID, REDU_RATIO, SAVE,
# RESET_PARA, POS_SET, DEFAULT_*) is deliberately excluded: changing them can brick
# communication or persist unsafe defaults in flash.
WRITABLE = frozenset({"ANGLE_SET", "FORCE_SET", "SPEED_SET", "CLEAR_ERROR"})

# Tactile arrays (manual §2.6.20). Each taxel is an unsigned 16-bit little-endian value.
# name -> (start address, [(sub-region, taxel count), ...]) ; sub-regions are contiguous in this order.
TACTILE = {
    "little": (3000, [("tip", 9), ("nail", 96), ("pad", 80)]),
    "ring": (3370, [("tip", 9), ("nail", 96), ("pad", 80)]),
    "middle": (3740, [("tip", 9), ("nail", 96), ("pad", 80)]),
    "index": (4110, [("tip", 9), ("nail", 96), ("pad", 80)]),
    "thumb": (4480, [("tip", 9), ("nail", 96), ("middle", 9), ("pad", 96)]),
    "palm": (4900, [("palm", 112)]),
}
# which tactile patch belongs to which actuated DOF (thumb_rotation has none)
TACTILE_OF_DOF = {"little": "little", "ring": "ring", "middle": "middle", "index": "index", "thumb_bend": "thumb"}


def tactile_nbytes(name: str) -> int:
    return 2 * sum(n for _, n in TACTILE[name][1])


def unpack_u16(data: bytes) -> list[int]:
    if len(data) % 2:
        raise ProtocolError("odd tactile byte count")
    return list(struct.unpack(f"<{len(data) // 2}H", data))


ERROR_BITS = {
    0: "locked_rotor",
    1: "over_temperature",
    2: "overcurrent",
    3: "motor_abnormal",
    4: "communication",
}


class ProtocolError(RuntimeError):
    pass


def checksum(body: bytes) -> int:
    return sum(body) & 0xFF


def _addr(address: int) -> bytes:
    if not 0 <= address <= 0xFFFF:
        raise ValueError(f"address out of range: {address}")
    return bytes((address & 0xFF, (address >> 8) & 0xFF))


def build_read(hand_id: int, address: int, nbytes: int) -> bytes:
    if not 1 <= hand_id <= 254:
        raise ValueError("hand_id must be 1..254")
    if not 1 <= nbytes <= 252:
        raise ValueError("nbytes must be 1..252")
    body = bytes((hand_id, 0x04, CMD_READ)) + _addr(address) + bytes((nbytes,))
    return REQ_HEADER + body + bytes((checksum(body),))


def build_write(hand_id: int, address: int, data: bytes) -> bytes:
    if not 1 <= hand_id <= 254:
        raise ValueError("hand_id must be 1..254")
    if not 1 <= len(data) <= 252:
        raise ValueError("data must be 1..252 bytes")
    body = bytes((hand_id, len(data) + 3, CMD_WRITE)) + _addr(address) + bytes(data)
    return REQ_HEADER + body + bytes((checksum(body),))


@dataclass(frozen=True)
class Frame:
    hand_id: int
    command: int
    address: int
    data: bytes


def parse_frame(raw: bytes, header: bytes = RSP_HEADER) -> Frame:
    """Parse one complete frame (header included). Raises ProtocolError if malformed."""
    if len(raw) < 9 or raw[:2] != header:
        raise ProtocolError(f"bad header/length: {raw.hex(' ')}")
    length = raw[3]
    if len(raw) != 4 + length + 1:
        raise ProtocolError(f"length byte {length} does not match frame size {len(raw)}")
    body = raw[2:-1]
    if checksum(body) != raw[-1]:
        raise ProtocolError(f"checksum mismatch: {raw.hex(' ')}")
    return Frame(
        hand_id=raw[2],
        command=raw[4],
        address=raw[5] | (raw[6] << 8),
        data=bytes(raw[7:-1]),
    )


def pack_s16x6(values) -> bytes:
    vals = [int(v) for v in values]
    if len(vals) != 6:
        raise ValueError("need exactly 6 values")
    if any(v < -32768 or v > 32767 for v in vals):
        raise ValueError("value outside int16")
    return struct.pack("<6h", *vals)


def unpack_s16x6(data: bytes) -> list[int]:
    if len(data) != 12:
        raise ProtocolError(f"expected 12 bytes, got {len(data)}")
    return list(struct.unpack("<6h", data))


def decode_errors(code: int) -> list[str]:
    return [name for bit, name in ERROR_BITS.items() if code & (1 << bit)]
