"""Tactile grasp state machine against the simulated hand + simulated object."""
import time
from pathlib import Path

import pytest

from inspire_rh56e2_driver import RH56E2, HandFault
from inspire_rh56e2_driver import protocol as P
from inspire_rh56e2_driver.fake_hand import FakeHand
from inspire_rh56e2_driver.grasp import GraspConfig, TactileGrasp

CFG = Path(__file__).resolve().parent.parent / "config" / "rh56e2_grasp.json"
TR = P.HW_DOF.index("thumb_rotation")


@pytest.fixture
def rig():
    fake = FakeHand(1).start()
    hand = RH56E2(fake.port, 115200, 1, 0.3)
    g = GraspConfig.load(CFG)
    g.tare_samples = 1
    # faster sim (same logic): higher speeds so tests finish quickly
    g.speed_set = [1000] * 6
    g.approach_speed, g.thumb_rotation_speed, g.closing_speed = 600, 600, 300
    grasp = TactileGrasp(hand, g, log=lambda m: None)
    yield fake, hand, grasp
    hand.close()
    fake.stop()


def run_until(grasp, state, timeout=20.0, trace=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        st = grasp.step()
        if trace is not None:
            trace.append((st["state"], list(st["angle"])))
        if st["state"] == state:
            return st
        time.sleep(0.005)
    raise AssertionError(f"did not reach {state}; at {grasp.state}: {grasp.status()}")


def angle_set_writes(fake):
    return sum(1 for a, _ in fake.writes if a == 1486)


def test_thumb_raw_from_degrees():
    g = GraspConfig.load(CFG)
    assert g.grasp_thumb_rotation_raw == 67  # 70 of 75 deg


def test_tactile_read_sizes(rig):
    fake, hand, grasp = rig
    for name in P.TACTILE:
        assert len(hand.read_tactile(name)) == P.tactile_nbytes(name) // 2


def test_waits_without_palm_contact(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    for _ in range(20):
        assert grasp.step()["state"] == "READY"


def test_thumb_rotates_before_fingers_close(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [600, 550, 500, 450, 650, None]}
    trace = []
    run_until(grasp, "HOLDING", timeout=30, trace=trace)
    target = grasp.g.grasp_thumb_rotation_raw
    first_finger_motion = next(k for k, (_, a) in enumerate(trace) if min(a[:5]) < 830 - 20)
    assert abs(trace[first_finger_motion][1][TR] - target) <= 20, trace[first_finger_motion]
    first_closing = next(k for k, (s, _) in enumerate(trace) if s == "CLOSING")
    assert abs(trace[first_closing][1][TR] - target) <= 20   # fingers only start once the thumb is there
    assert any(s == "ROTATING_THUMB" for s, _ in trace[:first_closing])


def test_smooth_closing_each_finger_stops_at_its_contact(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    contact = [600, 550, 500, 450, 650, None]
    fake.object = {"palm": True, "contact": contact}
    run_until(grasp, "CLOSING", timeout=10)
    writes0 = angle_set_writes(fake)
    st = run_until(grasp, "HOLDING", timeout=30)
    # smooth: no streaming — one write per lock event at most (5 fingers)
    assert angle_set_writes(fake) - writes0 <= 5
    for dof, c in zip(P.HW_DOF[:5], contact[:5]):
        f = st["fingers"][dof]
        assert f["locked"] and f["reason"] == "contact", (dof, f)
        assert c - 15 <= f["lock_raw"] - grasp.g.lock_backoff_raw <= c + 40, (dof, f, c)
    time.sleep(0.3)
    before = hand.read_angles()
    for _ in range(10):
        grasp.step()
    after = hand.read_angles()
    assert all(abs(a - b) <= 3 for a, b in zip(before[:5], after[:5]))
    assert abs(after[TR] - grasp.g.grasp_thumb_rotation_raw) <= 20


def test_contact_without_tactile_stops_by_force_or_stall(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [500] * 5 + [None], "tactile": False}
    st = run_until(grasp, "HOLDING", timeout=30)
    for dof in P.HW_DOF[:5]:
        f = st["fingers"][dof]
        assert f["reason"] in ("force", "stall"), (dof, f)
        assert f["lock_raw"] >= 500 - 15  # never driven past the blocking object


def test_no_object_on_fingers_stops_at_limit(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [None] * 6}
    st = run_until(grasp, "HOLDING", timeout=40)
    for dof in P.HW_DOF[:5]:
        assert st["fingers"][dof]["reason"] == "limit"
        i = P.HW_DOF.index(dof)
        assert st["angle"][i] >= grasp.g.closed_raw[i] - 5


def test_hold_relief_when_squeezing(rig):
    fake, hand, grasp = rig
    grasp.g.hold_force_max_g = 50
    grasp.g.force_backstop_g = 1000   # let the stall detector lock while the finger still pushes
    grasp.g.lock_backoff_raw = 0
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [500] * 5 + [None], "tactile": False}
    run_until(grasp, "HOLDING", timeout=30)
    end = time.monotonic() + 4
    while time.monotonic() < end:
        grasp.step()
        time.sleep(0.01)
    assert any(f["reliefs"] > 0 for f in grasp.status()["fingers"].values())


def test_release_waits_for_palm_clear(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [600, 600, 600, 600, 700, None]}
    run_until(grasp, "HOLDING", timeout=30)
    grasp.release()
    t_end = time.monotonic() + 4
    while time.monotonic() < t_end:
        assert grasp.step()["state"] == "RELEASING"
    fake.object = None
    run_until(grasp, "READY", timeout=10)


def test_fault_during_closing_disarms(rig):
    fake, hand, grasp = rig
    grasp.arm()
    run_until(grasp, "READY")
    fake.object = {"palm": True, "contact": [300] * 5 + [None]}
    run_until(grasp, "CLOSING", timeout=10)
    fake.inject_error[2] = 0x01
    with pytest.raises(HandFault):
        for _ in range(50):
            grasp.step()
    assert not grasp.safe.armed
    assert grasp.step()["state"] == "DISARMED"
