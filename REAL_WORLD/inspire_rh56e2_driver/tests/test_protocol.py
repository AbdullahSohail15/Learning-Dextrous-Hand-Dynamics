"""Protocol tests against the byte-exact examples in the Inspire manual (section 2.2)."""
import pytest
from inspire_rh56e2_driver import protocol as P


def test_read_request_matches_manual():
    # manual: read ANGLE_ACT (1546, 12 bytes) from ID 1 -> EB 90 01 04 11 0A 06 0C 32
    assert P.build_read(1, 1546, 12) == bytes.fromhex("EB90 01 04 11 0A 06 0C 32")


def test_write_request_matches_manual():
    # manual: ANGLE_SET = 100,100,100,100,2000,0 on ID 1 -> checksum 0x5C
    frame = P.build_write(1, 1486, P.pack_s16x6([100, 100, 100, 100, 2000, 0]))
    assert frame == bytes.fromhex("EB90 01 0F 12 CE 05 6400 6400 6400 6400 D007 0000 5C")


def test_read_reply_parse_matches_manual():
    raw = bytes.fromhex("90EB 01 0F 11 0A 06 6400 6400 6400 6400 D007 0000 98")
    f = P.parse_frame(raw)
    assert (f.hand_id, f.command, f.address) == (1, P.CMD_READ, 1546)
    assert P.unpack_s16x6(f.data) == [100, 100, 100, 100, 2000, 0]


def test_write_ack_parse():
    body = bytes.fromhex("01 04 12 CE 05 01")
    f = P.parse_frame(P.RSP_HEADER + body + bytes([P.checksum(body)]))
    assert f.command == P.CMD_WRITE and f.address == 1486 and f.data == b"\x01"


def test_bad_checksum_rejected():
    with pytest.raises(P.ProtocolError):
        P.parse_frame(bytes.fromhex("90EB 01 0F 11 0A 06 6400 6400 6400 6400 D007 0000 99"))


def test_negative_one_encodes():
    assert P.pack_s16x6([-1] * 6) == b"\xff\xff" * 6


def test_error_decode():
    assert P.decode_errors(0x06) == ["over_temperature", "overcurrent"]  # manual example
