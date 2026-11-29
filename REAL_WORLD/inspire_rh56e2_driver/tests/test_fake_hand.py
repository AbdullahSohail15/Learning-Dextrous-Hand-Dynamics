"""End-to-end driver tests against the simulated hand over a real pty."""
import json
import time
from pathlib import Path

import pytest

from inspire_rh56e2_driver import RH56E2, DriverConfig, SafeHand, HandFault, NotArmed
from inspire_rh56e2_driver.fake_hand import FakeHand

CFG = Path(__file__).resolve().parent.parent / "config" / "rh56e2_driver.json"


@pytest.fixture
def rig():
    fake = FakeHand(1).start()
    cfg = DriverConfig.load(CFG)
    cfg.speed_set = [1000] * 6
    cfg.max_raw_rate_per_s = 3000
    hand = RH56E2(fake.port, 115200, 1, 0.2)
    yield fake, cfg, hand
    hand.close()
    fake.stop()


def test_read_state(rig):
    fake, cfg, hand = rig
    st = hand.read_state()
    assert st.angle == [1000] * 6 and not st.has_fault and st.temperature == [32] * 6


def test_wrong_id_times_out(rig):
    fake, cfg, hand = rig
    hand.hand_id = 7
    assert not hand.ping()


def test_second_driver_on_same_port_refused(rig):
    fake, cfg, hand = rig
    import serial
    with pytest.raises(serial.SerialException):
        RH56E2(fake.port, 115200, 1, 0.2)


def test_refuses_forbidden_register(rig):
    fake, cfg, hand = rig
    with pytest.raises(PermissionError):
        hand.write("HAND_ID", 5)


def test_unarmed_cannot_move(rig):
    fake, cfg, hand = rig
    safe = SafeHand(hand, cfg, log=lambda m: None)
    with pytest.raises(NotArmed):
        safe.command_raw([0] * 6)
    with pytest.raises(NotArmed):
        safe.arm()  # no confirm
    assert not any(a == 1486 for a, _ in fake.writes)


def test_arm_writes_limits_and_holds(rig):
    fake, cfg, hand = rig
    safe = SafeHand(hand, cfg, log=lambda m: None)
    safe.arm(confirm=True)
    addrs = [a for a, _ in fake.writes]
    assert addrs[:3] == [1522, 1498, 1486]  # SPEED_SET, FORCE_SET, ANGLE_SET(hold)
    assert hand.read("FORCE_SET") == [int(v) for v in cfg.force_set]


def test_rate_limit_and_clip(rig):
    fake, cfg, hand = rig
    cfg.max_raw_rate_per_s = 100.0
    cfg.raw_min = [200] * 6
    safe = SafeHand(hand, cfg, log=lambda m: None)
    safe.arm(confirm=True)
    time.sleep(0.05)
    out = safe.command_raw([0] * 6)
    assert all(v >= 1000 - 100 * 0.1 - 1 for v in out)  # step bounded by rate * MAX_DT_S
    for _ in range(200):
        out = safe.command_raw([0] * 6)
        time.sleep(0.01)
    assert min(out) >= 200  # never below raw_min


def test_move_and_open(rig):
    fake, cfg, hand = rig
    safe = SafeHand(hand, cfg, log=lambda m: None)
    safe.arm(confirm=True)
    st = safe.move_raw_blocking([500, 500, 500, 500, 500, 500], timeout_s=5)
    assert all(abs(a - 500) <= 10 for a in st.angle)
    st = safe.open_hand(timeout_s=5)
    assert all(a >= 990 for a in st.angle)


def test_joint_mapping_order(rig):
    fake, cfg, hand = rig
    safe = SafeHand(hand, cfg, log=lambda m: None)
    j = safe.jmap
    # close only index_joint fully -> HW index DOF (3) = 0, others open (1000)
    q = list(j.lower); q[2] = j.upper[2]
    assert j.rad_to_hw_raw(q) == [1000, 1000, 1000, 0, 1000, 1000]
    q = list(j.lower); q[0] = j.upper[0]   # thumb_joint1 -> thumb_rotation (HW 5)
    assert j.rad_to_hw_raw(q) == [1000, 1000, 1000, 1000, 1000, 0]
    assert all(abs(a - b) < 1e-9 for a, b in zip(j.hw_raw_to_rad(j.rad_to_hw_raw(j.lower)), j.lower))


def test_fault_disarms(rig):
    fake, cfg, hand = rig
    safe = SafeHand(hand, cfg, log=lambda m: None)
    safe.arm(confirm=True)
    fake.inject_error[3] = 0x04  # index overcurrent
    with pytest.raises(HandFault):
        safe.read_state()
    assert not safe.armed
    with pytest.raises(HandFault):
        safe.arm(confirm=True)  # refuses while fault latched
    safe.clear_errors()
    hand.read_state()
    safe.arm(confirm=True)
    assert safe.armed


def test_link_loss_is_a_protocol_error_not_a_crash():
    from inspire_rh56e2_driver import protocol as P
    fake = FakeHand(1).start()
    hand = RH56E2(fake.port, 115200, 1, 0.2)
    assert hand.ping()
    fake.stop()                      # "USB unplugged": the other end of the pty disappears
    with pytest.raises(P.ProtocolError):
        hand.read_state()
    assert hand.link_lost
    with pytest.raises(P.ProtocolError):   # later calls fail fast, no reopen
        hand.read_state()
    hand.close()
