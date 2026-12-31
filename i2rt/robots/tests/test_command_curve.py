import threading
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple, cast

import numpy as np
import pytest

from i2rt.robots import motor_chain_robot
from i2rt.robots.command_curve import CommandCurve, CommandCurveConfig
from i2rt.robots.motor_chain_robot import JointCommands, MotorChainRobot

CONFIG = CommandCurveConfig(delay_s=0.015, carry_s=0.05, fade_s=0.025, timeout_s=0.1)
PERIOD = 0.01


def _ramp(curve: CommandCurve, count: int, speed: float = 1.0, lag: float = 0.002) -> float:
    """Push ``count`` stamped commands of a steady ramp, 10 ms apart; returns the last arrival time."""
    now = 0.0
    for i in range(count):
        stamp = 100.0 + i * PERIOD
        now = stamp - 100.0 + lag
        curve.push(np.array([speed * i * PERIOD]), np.array([speed]), now, stamp)
    return now


def test_nothing_to_send_before_the_first_command() -> None:
    assert CommandCurve(CONFIG).sample(0.0) is None


def test_first_command_is_held_as_sent() -> None:
    curve = CommandCurve(CONFIG)
    curve.push(np.array([0.4, -0.2]), np.array([0.0, 0.0]), now=5.0, stamp=100.0)
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(5.003))
    assert np.allclose(pos, [0.4, -0.2])
    assert np.allclose(vel, 0.0)


def test_a_steady_ramp_is_followed_delay_behind() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30)
    for dt in (0.0, 0.002, 0.0043, 0.0069, 0.0099):
        pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + dt))
        sender_time = last + dt - 0.002  # seconds since the first stamp, on the sender's clock
        assert pos[0] == pytest.approx(sender_time - CONFIG.delay_s, abs=1e-6)
        assert vel[0] == pytest.approx(1.0, abs=1e-6)


def test_the_curve_passes_through_the_commands_and_stays_between_them() -> None:
    curve = CommandCurve(CommandCurveConfig(delay_s=0.015, carry_s=0.0, fade_s=0.025, timeout_s=0.1))
    targets = [0.0, 0.004, 0.012, 0.014, 0.013, 0.02]
    speeds = [0.2, 0.6, 0.5, 0.0, 0.3, 0.9]
    for i, (p, v) in enumerate(zip(targets, speeds, strict=True)):
        curve.push(np.array([p]), np.array([v]), i * PERIOD, 100.0 + i * PERIOD)
    # Played 15 ms behind, the path is at command k at k * 10 ms + 15 ms.
    for k in (3, 4):
        pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(k * PERIOD + 0.015))
        assert pos[0] == pytest.approx(targets[k], abs=1e-9)
        assert vel[0] == pytest.approx(speeds[k], abs=1e-9)
    for step in range(1, 10):
        pos, _ = cast(Tuple[np.ndarray, np.ndarray], curve.sample(3 * PERIOD + 0.015 + step * 0.001))
        assert min(targets[3], targets[4]) - 1e-12 <= pos[0] <= max(targets[3], targets[4]) + 1e-12


def test_the_velocity_is_the_slope_of_the_position() -> None:
    curve = CommandCurve(CONFIG)
    for i in range(12):
        t = i * PERIOD
        curve.push(np.array([0.3 * np.sin(4.0 * t)]), np.array([1.2 * np.cos(4.0 * t)]), t + 0.001, 100.0 + t)
    base, h = 11 * PERIOD + 0.001, 1e-5
    for dt in (0.001, 0.004, 0.008):
        before = cast(Tuple[np.ndarray, np.ndarray], curve.sample(base + dt - h))[0]
        _, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(base + dt))
        after = cast(Tuple[np.ndarray, np.ndarray], curve.sample(base + dt + h))[0]
        assert vel[0] == pytest.approx((after[0] - before[0]) / (2 * h), abs=1e-3)


def test_a_late_command_is_carried_then_fades_to_rest() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30, speed=1.0, lag=0.0)
    newest = 29 * PERIOD
    # The played clock passes the newest command delay_s after it arrived.
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + CONFIG.delay_s + 0.03))
    assert pos[0] == pytest.approx(newest + 0.03, abs=1e-6)
    assert vel[0] == pytest.approx(1.0, abs=1e-6)
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + CONFIG.delay_s + CONFIG.carry_s + 0.025))
    assert vel[0] == pytest.approx(np.exp(-1.0), abs=1e-6)
    assert pos[0] < newest + CONFIG.carry_s + CONFIG.fade_s


def test_silence_past_the_timeout_holds_where_the_curve_is() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30, lag=0.0)
    before = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + CONFIG.timeout_s))[0]
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + CONFIG.timeout_s + 0.001))
    later = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 5.0))[0]
    assert vel[0] == 0.0
    assert pos[0] == pytest.approx(before[0], abs=1e-3)
    assert later[0] == pos[0]


def test_a_command_after_the_timeout_is_reached_without_a_step() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30, lag=0.0)
    held = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 1.0))[0]
    curve.push(np.array([0.1]), np.array([0.0]), last + 1.0, 200.0)
    pos, _ = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 1.0))
    assert pos[0] == pytest.approx(held[0], abs=1e-9)
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 1.0 + 0.4))
    assert pos[0] == pytest.approx(0.1, abs=1e-5)
    assert vel[0] == pytest.approx(0.0, abs=1e-3)


def test_a_repeated_command_changes_nothing() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30)
    expected = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.004))
    again = CommandCurve(CONFIG)
    last = _ramp(again, 30)
    assert again.push(np.array([29 * PERIOD]), np.array([1.0]), last + 0.003, 100.0 + 29 * PERIOD) is False
    got = cast(Tuple[np.ndarray, np.ndarray], again.sample(last + 0.004))
    assert np.array_equal(got[0], expected[0])
    assert np.array_equal(got[1], expected[1])


def test_a_repeated_stamp_with_a_new_target_moves_the_newest_command() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30, lag=0.0)
    before = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.003))[0]
    assert curve.push(np.array([0.25]), np.array([0.0]), last + 0.003, 100.0 + 29 * PERIOD) is True
    after = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.003))[0]
    assert after[0] == pytest.approx(before[0], abs=1e-9)
    settled = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.099))
    assert settled[0][0] == pytest.approx(0.25, abs=1e-3)


def test_an_unstamped_stop_ends_the_carry_at_its_target() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30, lag=0.0)
    target = 29 * PERIOD
    curve.push(np.array([target]), np.array([0.0]), last + 0.012)
    seen: List[float] = []
    for step in range(1, 90):
        pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.012 + step * 0.001))
        seen.append(pos[0])
    assert max(seen) <= target + 1e-9
    assert np.all(np.diff(seen) >= -1e-9)
    assert seen[-1] == pytest.approx(target, abs=2e-3)
    assert abs(vel[0]) < 0.1


def test_joints_sent_without_velocity_move_in_a_straight_line() -> None:
    curve = CommandCurve(CONFIG)
    # Long enough for the glide that absorbs the ramp's sudden start to die out.
    for i in range(60):
        curve.push(np.array([0.5 * i * PERIOD]), np.array([0.0]), i * PERIOD, 100.0 + i * PERIOD)
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(59 * PERIOD + 0.002))
    assert vel[0] == pytest.approx(0.5, abs=1e-6)
    assert pos[0] == pytest.approx(0.5 * (59 * PERIOD + 0.002 - CONFIG.delay_s), abs=1e-6)


def test_passthrough_slots_take_the_newest_command() -> None:
    curve = CommandCurve(CONFIG, passthrough=[1])
    for i in range(10):
        pos = np.array([i * PERIOD, 0.1 * i])
        curve.push(pos, np.array([1.0, 0.7]), i * PERIOD, 100.0 + i * PERIOD)
    pos, vel = cast(Tuple[np.ndarray, np.ndarray], curve.sample(9 * PERIOD + 0.001))
    assert pos[1] == pytest.approx(0.9)
    assert vel[1] == pytest.approx(0.7)
    assert pos[0] < 9 * PERIOD


def test_a_stamp_out_of_order_starts_the_path_over() -> None:
    curve = CommandCurve(CONFIG)
    last = _ramp(curve, 30)
    held = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.002))[0]
    curve.push(np.array([0.2]), np.array([0.0]), last + 0.002, 50.0)
    pos, _ = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.002))
    assert pos[0] == pytest.approx(held[0], abs=1e-9)
    pos, _ = cast(Tuple[np.ndarray, np.ndarray], curve.sample(last + 0.4))
    assert pos[0] == pytest.approx(0.2, abs=1e-5)


def _stream(curve: Optional[CommandCurve], seed: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """A reach as the driver would send it and the motor loop read it; (times, positions, velocities, overruns).

    The source makes a stamped command every 10 ms; a sender at an unsynchronised, jittered 98 Hz forwards
    the newest one, so stamps repeat and skip; the motor loop reads every 4 to 8 ms.
    """
    rng = np.random.default_rng(seed)

    def source(t: float) -> Tuple[float, float]:
        # A smooth reach of 0.6 rad that ends at rest after 1.2 s.
        s = min(max(t / 1.2, 0.0), 1.0)
        return 0.6 * (10 * s**3 - 15 * s**4 + 6 * s**5), 0.6 * (30 * s**2 - 60 * s**3 + 30 * s**4) / 1.2

    sends: List[Tuple[float, float, float, float]] = []
    t = 0.0037
    while t < 1.5:
        stamp = np.floor((t - 0.002) / PERIOD) * PERIOD  # the newest command, 2 ms in transit
        pos, vel = source(stamp)
        sends.append((t, pos, vel, 1000.0 + stamp))
        t += 1.0 / 98.0 + rng.uniform(-0.0015, 0.0015)

    times, positions, velocities, overruns = [], [], [], 0
    held, t, i = (0.0, 0.0), 0.0, 0
    while t < 1.5:
        while i < len(sends) and sends[i][0] <= t:
            at, pos, vel, stamp = sends[i]
            held = (pos, vel)
            if curve is not None:
                curve.push(np.array([pos]), np.array([vel]), at, stamp)
            i += 1
        point = curve.sample(t) if curve is not None else None
        if point is not None and curve is not None:
            held = (float(point[0][0]), float(point[1][0]))
            overruns += int(t - curve._clock_lag > curve._points[-1].t and 0.05 < t < 1.2)
        times.append(t)
        positions.append(held[0])
        velocities.append(held[1])
        t += rng.choice([0.0043, 0.0043, 0.0043, 0.005, 0.0076])
    return np.array(times), np.array(positions), np.array(velocities), overruns


def test_a_reach_read_by_the_motor_loop_is_smooth() -> None:
    times, raw, _, _ = _stream(None)
    _, smooth, velocities, _ = _stream(CommandCurve(CONFIG))
    dt = np.diff(times)
    moving = (times[1:] > 0.1) & (times[1:] < 1.1)
    # Speed between consecutive reads: steps of 0 and of two commands without the curve, near the true speed with it.
    raw_rate = np.diff(raw)[moving] / dt[moving]
    smooth_rate = np.diff(smooth)[moving] / dt[moving]
    # No reversal on the way, and the end is passed by less than a tenth of a milliradian.
    assert np.all(np.diff(smooth) >= -1e-5)
    assert np.max(smooth) <= 0.6 + 1e-4
    assert smooth[-1] == pytest.approx(0.6, abs=1e-4)
    assert np.max(smooth_rate) <= 0.94 * 1.08  # the reach peaks at 0.94 rad/s
    assert np.max(raw_rate) > 2.0
    assert np.min(raw_rate) == 0.0
    assert np.min(smooth_rate) > 0.0
    # The velocity sent is the speed the position is moving at.
    assert np.max(np.abs(velocities[1:][moving] - smooth_rate)) < 0.08
    jerkiness = np.std(np.diff(smooth_rate)) / np.std(np.diff(raw_rate))
    assert jerkiness < 0.05


def _make_robot(n_joints: int, gripper_index: Optional[int]) -> Tuple[Any, List[JointCommands]]:
    """A MotorChainRobot wired just enough for command_joint_state() and update(), without a CAN bus."""
    robot = cast(Any, MotorChainRobot.__new__(MotorChainRobot))
    robot._command_lock = threading.Lock()
    robot._state_lock = threading.Lock()
    robot.motor_chain = [None] * n_joints
    robot._kp = np.full(n_joints, 80.0)
    robot._kd = np.full(n_joints, 5.0)
    robot._commands = JointCommands.init_all_zero(n_joints)
    robot._coulomb_friction = np.zeros(n_joints)
    robot.use_coulomb_friction = False
    robot.gravity_comp_factor = np.ones(n_joints)
    robot._transmissions = {}
    robot._clip_motor_torque = np.inf
    robot._gripper_index = None  # update()'s gripper force logic is not under test
    robot._last_motor_torques = None
    robot._motor_command_callback = None
    robot._compute_gravity_compensation = lambda _state: np.zeros(n_joints)
    robot._joint_state = SimpleNamespace(pos=np.zeros(n_joints), vel=np.zeros(n_joints), timestamp=0.0)
    robot._clip_robot_joint_pos_command = lambda pos: np.clip(pos, -1.0, 1.0)
    robot.remapper = SimpleNamespace(
        to_robot_joint_pos_space=lambda pos: np.asarray(pos, dtype=float),
        to_robot_joint_vel_space=lambda vel: np.asarray(vel, dtype=float),
    )
    robot._command_curve = CommandCurve(CONFIG, [] if gripper_index is None else [gripper_index])
    sent: List[JointCommands] = []
    robot._update_joint_state = lambda _torques, commands: sent.append(commands)
    return robot, sent


def test_update_sends_the_curve_and_not_the_newest_command(monkeypatch: pytest.MonkeyPatch) -> None:
    robot, sent = _make_robot(3, gripper_index=2)
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(motor_chain_robot.time, "monotonic", lambda: clock.now)
    for i in range(20):
        clock.now = 10.0 + i * PERIOD
        pos = np.array([i * PERIOD, -0.5 * i * PERIOD, 0.05 * i])
        MotorChainRobot.command_joint_state(robot, {"pos": pos, "vel": np.array([1.0, -0.5, 0.0])}, 100.0 + i * PERIOD)
    clock.now = 10.0 + 19 * PERIOD + 0.004
    MotorChainRobot.update(robot)
    behind = 19 * PERIOD + 0.004 - CONFIG.delay_s
    assert sent[-1].pos == pytest.approx([behind, -0.5 * behind, 0.95], abs=1e-6)
    assert sent[-1].vel == pytest.approx([1.0, -0.5, 0.0], abs=1e-6)
    assert np.array_equal(sent[-1].kp, np.full(3, 80.0))


def test_update_leaves_other_commands_alone_and_the_curve_starts_over_after_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, sent = _make_robot(2, gripper_index=None)
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(motor_chain_robot.time, "monotonic", lambda: clock.now)
    for i in range(20):
        clock.now = 10.0 + i * PERIOD
        state = {"pos": np.array([i * PERIOD, 0.0]), "vel": np.array([1.0, 0.0])}
        MotorChainRobot.command_joint_state(robot, state, 100.0 + i * PERIOD)
    # Any other writer swaps the command object, as command_joint_pos and the gravity modes do.
    other = JointCommands.init_all_zero(2)
    other.pos = np.array([0.7, 0.7])
    robot._commands = other
    MotorChainRobot.update(robot)
    assert np.array_equal(sent[-1].pos, [0.7, 0.7])

    clock.now += 0.002
    MotorChainRobot.command_joint_state(robot, {"pos": np.array([0.3, 0.1]), "vel": np.zeros(2)})
    MotorChainRobot.update(robot)
    assert sent[-1].pos == pytest.approx([0.3, 0.1])


def test_without_a_curve_update_sends_the_newest_command() -> None:
    robot, sent = _make_robot(2, gripper_index=None)
    robot._command_curve = None
    MotorChainRobot.command_joint_state(robot, {"pos": np.array([0.2, 0.4]), "vel": np.array([0.1, 0.0])}, 100.0)
    MotorChainRobot.update(robot)
    assert np.array_equal(sent[-1].pos, [0.2, 0.4])
    assert np.array_equal(sent[-1].vel, [0.1, 0.0])
